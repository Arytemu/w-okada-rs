use crate::audio::dsp::{
    db_to_gain, resample_linear, rms_db, soft_limit_in_place, Crossfader, NoiseGate,
};
use crate::audio::{start_audio_streams, AudioStreams};
use crate::config::{AppConfig, F0Method};
use crate::inference::VoicePipeline;
use anyhow::Result;
use parking_lot::RwLock;
use ringbuf::traits::{Consumer, Observer, Producer};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;
use tracing::{error, info};

#[derive(Debug, Clone)]
pub struct LiveParams {
    pub bypass: bool,
    pub muted: bool,
    pub pitch_semitones: f32,
    pub speaker_id: i64,
    pub f0_method: F0Method,
    pub noise_gate_db: f32,
    pub input_gain_db: f32,
    pub output_gain_db: f32,
}

impl From<&AppConfig> for LiveParams {
    fn from(cfg: &AppConfig) -> Self {
        Self {
            bypass: false,
            muted: false,
            pitch_semitones: cfg.voice.pitch_semitones,
            speaker_id: cfg.voice.speaker_id,
            f0_method: cfg.voice.f0_method,
            noise_gate_db: cfg.audio.noise_gate_db,
            input_gain_db: cfg.audio.input_gain_db,
            output_gain_db: cfg.audio.output_gain_db,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct TelemetrySnapshot {
    pub running: bool,
    pub passthrough_only: bool,
    pub input_db: f32,
    pub output_db: f32,
    pub inference_ms: f32,
    pub budget_ms: f32,
    pub underrun_count: u64,
    pub backend_label: String,
    pub last_error: Option<String>,
}

pub struct VoiceEngine {
    stop_flag: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
    _streams: Option<AudioStreams>,
    pub live: Arc<RwLock<LiveParams>>,
    pub telemetry: Arc<RwLock<TelemetrySnapshot>>,
}

impl VoiceEngine {
    pub fn new(cfg: &AppConfig) -> Self {
        Self {
            stop_flag: Arc::new(AtomicBool::new(false)),
            worker: None,
            _streams: None,
            live: Arc::new(RwLock::new(LiveParams::from(cfg))),
            telemetry: Arc::new(RwLock::new(TelemetrySnapshot {
                input_db: -96.0,
                output_db: -96.0,
                budget_ms: cfg.latency.chunk_ms,
                ..Default::default()
            })),
        }
    }

    pub fn start(&mut self, cfg: &AppConfig, passthrough_only: bool) -> Result<()> {
        self.stop();

        let monitor = if cfg.audio.monitor_enabled && !cfg.audio.monitor_device.is_empty() {
            Some(cfg.audio.monitor_device.as_str())
        } else {
            None
        };

        let (streams, mut handles) = start_audio_streams(
            &cfg.audio.input_device,
            &cfg.audio.output_device,
            monitor,
            cfg.audio.monitor_volume,
        )?;

        let mut pipeline = if passthrough_only {
            None
        } else {
            Some(VoicePipeline::load(
                &cfg.voice.rvc_model_path,
                &cfg.voice.contentvec_model_path,
                Some(&cfg.voice.rmvpe_model_path),
                cfg.inference.backend,
                cfg.inference.intra_threads,
            )?)
        };

        let backend_label = pipeline
            .as_ref()
            .map(|p| p.active_backend.clone())
            .unwrap_or_else(|| "Passthrough (No AI)".to_string());

        let sample_rate = streams.sample_rate;
        let chunk_samples = ((cfg.latency.chunk_ms / 1000.0) * sample_rate as f32).round() as usize;
        let context_samples =
            ((cfg.latency.context_ms / 1000.0) * sample_rate as f32).round() as usize;
        let crossfade_samples =
            ((cfg.latency.crossfade_ms / 1000.0) * sample_rate as f32).round() as usize;

        self.stop_flag.store(false, Ordering::SeqCst);
        let stop_flag = self.stop_flag.clone();
        let live = self.live.clone();
        let telemetry = self.telemetry.clone();
        let budget_ms = cfg.latency.chunk_ms;

        {
            let mut t = telemetry.write();
            t.running = true;
            t.passthrough_only = passthrough_only;
            t.budget_ms = budget_ms;
            t.backend_label = backend_label;
            t.last_error = None;
            t.underrun_count = 0;
        }

        let handle = thread::Builder::new()
            .name("vox-inference-worker".into())
            .spawn(move || {
                let mut gate = NoiseGate::new(-45.0);
                let mut crossfader = Crossfader::new();
                let mut context_ring: VecDeque<f32> =
                    VecDeque::with_capacity(context_samples + chunk_samples);
                context_ring.resize(context_samples, 0.0);

                let mut chunk_buf = vec![0.0_f32; chunk_samples];
                let mut underruns: u64 = 0;

                info!(
                    "Worker started: sr={sample_rate}Hz, chunk={chunk_samples} ({budget_ms}ms), context={context_samples}"
                );

                while !stop_flag.load(Ordering::Relaxed) {
                    if handles.input_cons.occupied_len() < chunk_samples {
                        thread::sleep(Duration::from_millis(2));
                        continue;
                    }

                    let popped = handles.input_cons.pop_slice(&mut chunk_buf);
                    if popped < chunk_samples {
                        continue;
                    }

                    let params = live.read().clone();
                    let in_gain = db_to_gain(params.input_gain_db);
                    for s in &mut chunk_buf {
                        *s *= in_gain;
                    }

                    let in_db = rms_db(&chunk_buf);
                    gate.set_threshold_db(params.noise_gate_db);
                    let voice_active = gate.process(&mut chunk_buf);

                    // Update rolling context window
                    for &s in &chunk_buf {
                        if context_ring.len() >= context_samples + chunk_samples {
                            context_ring.pop_front();
                        }
                        context_ring.push_back(s);
                    }

                    let mut inf_ms = 0.0_f32;
                    let mut out_chunk = if params.muted {
                        vec![0.0_f32; chunk_samples]
                    } else if params.bypass || passthrough_only || !voice_active {
                        if voice_active {
                            chunk_buf.clone()
                        } else {
                            vec![0.0_f32; chunk_samples]
                        }
                    } else if let Some(ref mut pipe) = pipeline {
                        let full_ctx: Vec<f32> = context_ring.iter().copied().collect();
                        let audio_16k = resample_linear(&full_ctx, sample_rate, 16_000);

                        match pipe.convert(
                            &audio_16k,
                            params.pitch_semitones,
                            params.speaker_id,
                            params.f0_method,
                        ) {
                            Ok((converted_rvc, ms)) => {
                                inf_ms = ms;
                                let converted_sr = resample_linear(
                                    &converted_rvc,
                                    pipe.rvc_sample_rate,
                                    sample_rate,
                                );
                                // Take the tail corresponding to the new chunk + crossfade
                                let take_len =
                                    (chunk_samples + crossfade_samples).min(converted_sr.len());
                                let slice = &converted_sr[converted_sr.len() - take_len..];
                                crossfader.process(slice, crossfade_samples)
                            }
                            Err(e) => {
                                error!("Inference error: {e}");
                                telemetry.write().last_error = Some(e.to_string());
                                chunk_buf.clone()
                            }
                        }
                    } else {
                        chunk_buf.clone()
                    };

                    let out_gain = db_to_gain(params.output_gain_db);
                    for s in &mut out_chunk {
                        *s *= out_gain;
                    }
                    soft_limit_in_place(&mut out_chunk);
                    let out_db = rms_db(&out_chunk);

                    let _ = handles.output_prod.push_slice(&out_chunk);
                    if let Some(ref mut mon_prod) = handles.monitor_prod {
                        let _ = mon_prod.push_slice(&out_chunk);
                    }

                    if handles.underrun_flag.swap(false, Ordering::Relaxed) {
                        underruns += 1;
                    }

                    let mut t = telemetry.write();
                    t.input_db = in_db;
                    t.output_db = out_db;
                    t.inference_ms = inf_ms;
                    t.underrun_count = underruns;
                }

                telemetry.write().running = false;
                info!("Worker stopped");
            })?;

        self._streams = Some(streams);
        self.worker = Some(handle);
        Ok(())
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        self._streams = None;
        self.telemetry.write().running = false;
    }
}

impl Drop for VoiceEngine {
    fn drop(&mut self) {
        self.stop();
    }
}
