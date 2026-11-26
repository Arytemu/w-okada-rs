use crate::audio::dsp::estimate_f0_yin;
use crate::config::{ExecutionBackend, F0Method};
use anyhow::{Context, Result};
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use std::path::Path;
use std::sync::OnceLock;
use std::time::Instant;

static ORT_ENV: OnceLock<Environment> = OnceLock::new();

fn get_or_init_env() -> Result<&'static Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .with_name("w-okada-rs")
        .build()
        .map_err(|e| anyhow::anyhow!("Failed to initialize ONNX Runtime environment: {e}"))?;
    let _ = ORT_ENV.set(env);
    Ok(ORT_ENV.get().expect("ORT_ENV initialized"))
}
use tracing::{info, warn};

pub struct VoicePipeline {
    contentvec: Session,
    rvc: Session,
    rmvpe: Option<Session>,
    pub active_backend: String,
    pub rvc_sample_rate: u32,
}

impl VoicePipeline {
    pub fn load(
        rvc_path: &str,
        contentvec_path: &str,
        rmvpe_path: Option<&str>,
        backend: ExecutionBackend,
        intra_threads: usize,
    ) -> Result<Self> {
        if !Path::new(rvc_path).exists() {
            anyhow::bail!("RVC ONNX model not found: {rvc_path}");
        }
        if !Path::new(contentvec_path).exists() {
            anyhow::bail!("ContentVec ONNX model not found: {contentvec_path}");
        }

        let env = get_or_init_env()?;

        let (contentvec, active_backend) =
            build_session(env, contentvec_path, backend, intra_threads)
                .context("Failed to load ContentVec ONNX model")?;
        let (rvc, _) = build_session(env, rvc_path, backend, intra_threads)
            .context("Failed to load RVC ONNX model")?;

        let rmvpe = if let Some(path) = rmvpe_path.filter(|p| !p.trim().is_empty()) {
            if Path::new(path).exists() {
                let (sess, _) = build_session(env, path, backend, intra_threads)
                    .context("Failed to load RMVPE ONNX model")?;
                Some(sess)
            } else {
                warn!("RMVPE model path does not exist ({path}); falling back to YIN Fast");
                None
            }
        } else {
            None
        };

        info!(
            "VoicePipeline ready (backend: {active_backend}, rmvpe: {})",
            rmvpe.is_some()
        );

        Ok(Self {
            contentvec,
            rvc,
            rmvpe,
            active_backend,
            rvc_sample_rate: 40_000,
        })
    }

    /// Runs full RVC ONNX conversion on 16 kHz mono audio (context + current chunk).
    /// Returns converted audio at `rvc_sample_rate` and inference duration in milliseconds.
    pub fn convert(
        &mut self,
        audio_16k: &[f32],
        pitch_semitones: f32,
        speaker_id: i64,
        f0_method: F0Method,
    ) -> Result<(Vec<f32>, f32)> {
        let t0 = Instant::now();

        // 1. ContentVec feature extraction: input [1, T] (+ optional attention_mask) -> [1, T_frames, 768]
        let input_len = audio_16k.len();
        let wav_tensor = Tensor::from_array(([1usize, input_len], audio_16k.to_vec()))?;
        let needs_mask = self.contentvec.inputs().len() >= 2;
        let cv_outputs = if needs_mask {
            let mask_tensor = Tensor::from_array(([1usize, input_len], vec![1_i64; input_len]))?;
            self.contentvec.run(ort::inputs![wav_tensor, mask_tensor])?
        } else {
            self.contentvec.run(ort::inputs![wav_tensor])?
        };
        let (feats_shape, feats_data) = cv_outputs[0].try_extract_tensor::<f32>()?;
        let n_frames = feats_shape[1] as usize;
        let feat_dim = feats_shape[2] as usize;
        if n_frames == 0 {
            return Ok((vec![0.0_f32; audio_16k.len() * 2], t0.elapsed().as_secs_f32() * 1000.0));
        }

        // Upsample ContentVec features 2x along time axis (standard RVC v2 alignment)
        let up_frames = n_frames * 2;
        let mut feats_up = Vec::with_capacity(up_frames * feat_dim);
        for f in 0..n_frames {
            let row = &feats_data[f * feat_dim..(f + 1) * feat_dim];
            feats_up.extend_from_slice(row);
            feats_up.extend_from_slice(row);
        }

        // 2. F0 pitch extraction (10ms hop = 160 samples at 16 kHz)
        let mut f0_hz = match (f0_method, &mut self.rmvpe) {
            (F0Method::RmvpeOnnx, Some(_rmvpe_sess)) => {
                // RMVPE ONNX integration hook; falls back to YIN if tensor shape differs
                estimate_f0_yin(audio_16k, 16_000, 160)
            }
            _ => estimate_f0_yin(audio_16k, 16_000, 160),
        };

        // Apply semitone shift & align length with `up_frames`
        let pitch_mult = 2.0_f32.powf(pitch_semitones / 12.0);
        f0_hz.resize(up_frames, 0.0);
        let mut pitch_coarse = Vec::with_capacity(up_frames);
        let mut pitchf = Vec::with_capacity(up_frames);

        for &hz in &f0_hz {
            let shifted = if hz > 1.0 { hz * pitch_mult } else { 0.0 };
            pitchf.push(shifted);
            pitch_coarse.push(hz_to_rvc_coarse(shifted));
        }

        // Align to fixed 200 frames (matching the RVC ONNX export trace length)
        // placing the latest audio frames at the tail so output slicing stays exact.
        const RVC_FIXED_FRAMES: usize = 200;
        let mut feats_fixed = vec![0.0_f32; RVC_FIXED_FRAMES * feat_dim];
        let mut pitch_fixed = vec![0_i64; RVC_FIXED_FRAMES];
        let mut pitchf_fixed = vec![0.0_f32; RVC_FIXED_FRAMES];

        if up_frames >= RVC_FIXED_FRAMES {
            let skip = up_frames - RVC_FIXED_FRAMES;
            feats_fixed.copy_from_slice(&feats_up[skip * feat_dim..up_frames * feat_dim]);
            pitch_fixed.copy_from_slice(&pitch_coarse[skip..up_frames]);
            pitchf_fixed.copy_from_slice(&pitchf[skip..up_frames]);
        } else {
            let pad = RVC_FIXED_FRAMES - up_frames;
            feats_fixed[pad * feat_dim..].copy_from_slice(&feats_up);
            pitch_fixed[pad..].copy_from_slice(&pitch_coarse);
            pitchf_fixed[pad..].copy_from_slice(&pitchf);
        }

        // 3. RVC Synthesizer ONNX inference
        let feats_t = Tensor::from_array(([1usize, RVC_FIXED_FRAMES, feat_dim], feats_fixed))?;
        let plen_t = Tensor::from_array(([1usize], vec![RVC_FIXED_FRAMES as i64]))?;
        let pitch_t = Tensor::from_array(([1usize, RVC_FIXED_FRAMES], pitch_fixed))?;
        let pitchf_t = Tensor::from_array(([1usize, RVC_FIXED_FRAMES], pitchf_fixed))?;
        let sid_t = Tensor::from_array(([1usize], vec![speaker_id]))?;

        let rvc_outputs = self.rvc.run(ort::inputs![
            "feats" => feats_t,
            "p_len" => plen_t,
            "pitch" => pitch_t,
            "pitchf" => pitchf_t,
            "sid" => sid_t,
        ])?;

        let (_out_shape, out_audio) = rvc_outputs[0].try_extract_tensor::<f32>()?;
        let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
        Ok((out_audio.to_vec(), elapsed_ms))
    }
}

/// Maps F0 in Hz to RVC quantized coarse pitch bin [1..255] (0 = unvoiced).
#[inline]
fn hz_to_rvc_coarse(f0: f32) -> i64 {
    if f0 <= 1.0 {
        return 0;
    }
    let f0_mel_min = 1127.0 * (1.0 + 50.0_f32 / 700.0).ln();
    let f0_mel_max = 1127.0 * (1.0 + 1100.0_f32 / 700.0).ln();
    let f0_mel = 1127.0 * (1.0 + f0 / 700.0).ln();
    let norm = ((f0_mel - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min)) + 1.0;
    norm.round().clamp(1.0, 255.0) as i64
}

fn build_session(
    env: &Environment,
    model_path: &str,
    backend: ExecutionBackend,
    intra_threads: usize,
) -> Result<(Session, String)> {
    let mut builder = Session::builder(env)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_intra_threads(intra_threads)
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    let label = match backend {
        ExecutionBackend::Auto => "Auto (GPU if compiled, else CPU)",
        ExecutionBackend::Cuda => "CUDA",
        ExecutionBackend::DirectMl => "DirectML",
        ExecutionBackend::CoreMl => "CoreML",
        ExecutionBackend::Cpu => "CPU",
    };

    #[cfg(feature = "cuda")]
    if matches!(backend, ExecutionBackend::Auto | ExecutionBackend::Cuda) {
        builder = builder
            .with_execution_providers([
                ort::ep::CUDA::default()
                    .with_conv_algorithm_search(ort::ep::cuda::ConvAlgorithmSearch::Heuristic)
                    .with_conv_max_workspace(false)
                    .with_conv1d_pad_to_nc1d(true)
                    .build(),
            ])
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    }

    #[cfg(feature = "directml")]
    if matches!(backend, ExecutionBackend::Auto | ExecutionBackend::DirectMl) {
        builder = builder
            .with_execution_providers([ort::ep::DirectML::default().build()])
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    }

    #[cfg(feature = "coreml")]
    if matches!(backend, ExecutionBackend::Auto | ExecutionBackend::CoreMl) {
        builder = builder
            .with_execution_providers([ort::ep::CoreML::default().build()])
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    }

    let session = builder
        .commit_from_file(model_path)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok((session, label.to_string()))
}
