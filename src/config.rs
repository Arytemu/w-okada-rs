use directories::ProjectDirs;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use tracing::{info, warn};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LatencyPreset {
    UltraLow,
    Balanced,
    HighQuality,
    SafeGpu,
    Custom,
}

impl LatencyPreset {
    pub fn apply(&self, cfg: &mut LatencyConfig) {
        match self {
            LatencyPreset::UltraLow => {
                cfg.chunk_ms = 35.0;
                cfg.context_ms = 100.0;
                cfg.crossfade_ms = 10.0;
            }
            LatencyPreset::Balanced => {
                cfg.chunk_ms = 60.0;
                cfg.context_ms = 160.0;
                cfg.crossfade_ms = 12.0;
            }
            LatencyPreset::HighQuality => {
                cfg.chunk_ms = 100.0;
                cfg.context_ms = 220.0;
                cfg.crossfade_ms = 16.0;
            }
            LatencyPreset::SafeGpu => {
                cfg.chunk_ms = 150.0;
                cfg.context_ms = 220.0;
                cfg.crossfade_ms = 18.0;
            }
            LatencyPreset::Custom => {}
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum F0Method {
    YinFast,
    RmvpeOnnx,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExecutionBackend {
    Auto,
    Cuda,
    DirectMl,
    CoreMl,
    Cpu,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioConfig {
    pub input_device: String,
    pub output_device: String,
    pub monitor_device: String,
    pub monitor_enabled: bool,
    pub monitor_volume: f32,
    pub input_gain_db: f32,
    pub output_gain_db: f32,
    pub noise_gate_db: f32,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            input_device: String::new(),
            output_device: String::new(),
            monitor_device: String::new(),
            monitor_enabled: false,
            monitor_volume: 0.7,
            input_gain_db: 0.0,
            output_gain_db: 0.0,
            noise_gate_db: -75.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatencyConfig {
    pub preset: LatencyPreset,
    pub chunk_ms: f32,
    pub context_ms: f32,
    pub crossfade_ms: f32,
}

impl Default for LatencyConfig {
    fn default() -> Self {
        Self {
            preset: LatencyPreset::SafeGpu,
            chunk_ms: 150.0,
            context_ms: 220.0,
            crossfade_ms: 18.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceConfig {
    pub rvc_model_path: String,
    pub contentvec_model_path: String,
    pub rmvpe_model_path: String,
    pub pitch_semitones: f32,
    pub speaker_id: i64,
    pub f0_method: F0Method,
}

impl Default for VoiceConfig {
    fn default() -> Self {
        Self {
            rvc_model_path: String::new(),
            contentvec_model_path: String::new(),
            rmvpe_model_path: String::new(),
            pitch_semitones: 0.0,
            speaker_id: 0,
            f0_method: F0Method::YinFast,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceConfig {
    pub backend: ExecutionBackend,
    pub intra_threads: usize,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            backend: ExecutionBackend::Auto,
            intra_threads: 4,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AppConfig {
    pub audio: AudioConfig,
    pub latency: LatencyConfig,
    pub voice: VoiceConfig,
    pub inference: InferenceConfig,
}

impl AppConfig {
    pub fn config_path() -> Option<PathBuf> {
        ProjectDirs::from("io", "voxshift", "w-okada-rs")
            .map(|dirs| dirs.config_dir().join("config.toml"))
    }

    pub fn load_or_default() -> Self {
        let Some(path) = Self::config_path() else {
            return Self::default();
        };
        if !path.exists() {
            return Self::default();
        }
        match fs::read_to_string(&path) {
            Ok(raw) => match toml::from_str(&raw) {
                Ok(cfg) => {
                    info!("Loaded config from {}", path.display());
                    cfg
                }
                Err(e) => {
                    warn!("Invalid config at {}: {e}; using defaults", path.display());
                    Self::default()
                }
            },
            Err(e) => {
                warn!("Could not read {}: {e}; using defaults", path.display());
                Self::default()
            }
        }
    }

    pub fn save(&self) -> anyhow::Result<PathBuf> {
        let path = Self::config_path()
            .ok_or_else(|| anyhow::anyhow!("Could not resolve OS config directory"))?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let content = toml::to_string_pretty(self)?;
        fs::write(&path, content)?;
        info!("Saved config to {}", path.display());
        Ok(path)
    }
}
