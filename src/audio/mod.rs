pub mod dsp;
pub mod pipewire;

use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, SampleFormat, Stream, StreamConfig};
use ringbuf::traits::{Consumer, Producer, Split};
use ringbuf::HeapRb;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tracing::{error, info, warn};

#[derive(Debug, Clone)]
pub struct AudioDeviceInfo {
    pub name: String,
    pub is_virtual_cable: bool,
    pub is_default: bool,
}

pub struct DeviceInventory {
    pub inputs: Vec<AudioDeviceInfo>,
    pub outputs: Vec<AudioDeviceInfo>,
}

fn looks_like_virtual_cable(name: &str) -> bool {
    let lower = name.to_lowercase();
    lower.contains("vb-audio")
        || lower.contains("cable input")
        || lower.contains("blackhole")
        || lower.contains("voicemeeter")
        || lower.contains("voxshift")
        || lower.contains("virtual")
        || lower.contains("null-sink")
}

pub fn list_audio_devices() -> Result<DeviceInventory> {
    let host = cpal::default_host();
    let default_in = host
        .default_input_device()
        .and_then(|d| d.name().ok())
        .unwrap_or_default();
    let default_out = host
        .default_output_device()
        .and_then(|d| d.name().ok())
        .unwrap_or_default();

    let mut inputs = Vec::new();
    if let Ok(devs) = host.input_devices() {
        for dev in devs {
            if let Ok(name) = dev.name() {
                inputs.push(AudioDeviceInfo {
                    is_virtual_cable: looks_like_virtual_cable(&name),
                    is_default: name == default_in,
                    name,
                });
            }
        }
    }

    let mut outputs = Vec::new();
    if let Ok(devs) = host.output_devices() {
        for dev in devs {
            if let Ok(name) = dev.name() {
                outputs.push(AudioDeviceInfo {
                    is_virtual_cable: looks_like_virtual_cable(&name),
                    is_default: name == default_out,
                    name,
                });
            }
        }
    }

    Ok(DeviceInventory { inputs, outputs })
}

pub struct AudioStreams {
    _input_stream: Stream,
    _output_stream: Stream,
    _monitor_stream: Option<Stream>,
    pub sample_rate: u32,
}

pub struct AudioRingHandles {
    pub input_cons: ringbuf::HeapCons<f32>,
    pub output_prod: ringbuf::HeapProd<f32>,
    pub monitor_prod: Option<ringbuf::HeapProd<f32>>,
    pub underrun_flag: Arc<AtomicBool>,
}

fn find_input_device(name: &str) -> Result<Device> {
    let host = cpal::default_host();
    if name.is_empty() {
        return host
            .default_input_device()
            .context("No default audio input device found");
    }
    for dev in host.input_devices()? {
        if dev.name().map(|n| n == name).unwrap_or(false) {
            return Ok(dev);
        }
    }
    anyhow::bail!("Input device '{name}' not found")
}

fn find_output_device(name: &str) -> Result<Device> {
    let host = cpal::default_host();
    if name.is_empty() {
        return host
            .default_output_device()
            .context("No default audio output device found");
    }
    for dev in host.output_devices()? {
        if dev.name().map(|n| n == name).unwrap_or(false) {
            return Ok(dev);
        }
    }
    anyhow::bail!("Output device '{name}' not found")
}

/// Starts non-blocking, allocation-free cpal audio streams connected via lock-free SPSC ring buffers.
pub fn start_audio_streams(
    input_name: &str,
    output_name: &str,
    monitor_name: Option<&str>,
    monitor_volume: f32,
) -> Result<(AudioStreams, AudioRingHandles)> {
    let in_dev = find_input_device(input_name)?;
    let out_dev = find_output_device(output_name)?;

    let in_cfg = in_dev.default_input_config()?;
    let out_cfg = out_dev.default_output_config()?;

    let sample_rate = in_cfg.sample_rate().0;
    let in_channels = in_cfg.channels() as usize;
    let out_channels = out_cfg.channels() as usize;

    info!(
        "Starting audio: in='{}' ({}Hz, {}ch) -> out='{}' ({}Hz, {}ch)",
        in_dev.name().unwrap_or_default(),
        sample_rate,
        in_channels,
        out_dev.name().unwrap_or_default(),
        out_cfg.sample_rate().0,
        out_channels
    );

    // 2 seconds of mono float32 ring buffer capacity
    let rb_cap = (sample_rate as usize) * 2;
    let (mut in_prod, in_cons) = HeapRb::<f32>::new(rb_cap).split();
    let (out_prod, mut out_cons) = HeapRb::<f32>::new(rb_cap).split();
    let underrun_flag = Arc::new(AtomicBool::new(false));
    let underrun_clone = underrun_flag.clone();

    let in_stream_cfg: StreamConfig = in_cfg.clone().into();
    let out_stream_cfg: StreamConfig = out_cfg.clone().into();

    let err_fn = |err| error!("Audio stream error: {err}");

    let input_stream = match in_cfg.sample_format() {
        SampleFormat::F32 => in_dev.build_input_stream(
            &in_stream_cfg,
            move |data: &[f32], _| {
                // Downmix to mono inside callback without heap allocation
                for frame in data.chunks(in_channels) {
                    let mono = frame.iter().sum::<f32>() / in_channels as f32;
                    let _ = in_prod.try_push(mono);
                }
            },
            err_fn,
            None,
        )?,
        SampleFormat::I16 => in_dev.build_input_stream(
            &in_stream_cfg,
            move |data: &[i16], _| {
                for frame in data.chunks(in_channels) {
                    let mono = frame.iter().map(|&s| s as f32 / 32768.0).sum::<f32>()
                        / in_channels as f32;
                    let _ = in_prod.try_push(mono);
                }
            },
            err_fn,
            None,
        )?,
        fmt => anyhow::bail!("Unsupported input sample format: {fmt:?}"),
    };

    let output_stream = match out_cfg.sample_format() {
        SampleFormat::F32 => out_dev.build_output_stream(
            &out_stream_cfg,
            move |data: &mut [f32], _| {
                for frame in data.chunks_mut(out_channels) {
                    let sample = match out_cons.try_pop() {
                        Some(s) => s,
                        None => {
                            underrun_clone.store(true, Ordering::Relaxed);
                            0.0
                        }
                    };
                    frame.fill(sample);
                }
            },
            err_fn,
            None,
        )?,
        SampleFormat::I16 => out_dev.build_output_stream(
            &out_stream_cfg,
            move |data: &mut [i16], _| {
                for frame in data.chunks_mut(out_channels) {
                    let sample = out_cons.try_pop().unwrap_or_else(|| {
                        underrun_clone.store(true, Ordering::Relaxed);
                        0.0
                    });
                    let s16 = (sample.clamp(-1.0, 1.0) * 32767.0) as i16;
                    frame.fill(s16);
                }
            },
            err_fn,
            None,
        )?,
        fmt => anyhow::bail!("Unsupported output sample format: {fmt:?}"),
    };

    let mut monitor_stream = None;
    let mut monitor_prod = None;

    if let Some(mon_name) = monitor_name {
        if let Ok(mon_dev) = find_output_device(mon_name) {
            if let Ok(mon_cfg) = mon_dev.default_output_config() {
                let (m_prod, mut m_cons) = HeapRb::<f32>::new(rb_cap).split();
                let m_ch = mon_cfg.channels() as usize;
                let m_stream_cfg: StreamConfig = mon_cfg.clone().into();
                if mon_cfg.sample_format() == SampleFormat::F32 {
                    if let Ok(stream) = mon_dev.build_output_stream(
                        &m_stream_cfg,
                        move |data: &mut [f32], _| {
                            for frame in data.chunks_mut(m_ch) {
                                let s = m_cons.try_pop().unwrap_or(0.0) * monitor_volume;
                                frame.fill(s);
                            }
                        },
                        err_fn,
                        None,
                    ) {
                        if stream.play().is_ok() {
                            monitor_stream = Some(stream);
                            monitor_prod = Some(m_prod);
                        }
                    }
                } else {
                    warn!("Monitor device uses non-f32 format; skipping monitor stream");
                }
            }
        }
    }

    input_stream.play()?;
    output_stream.play()?;

    Ok((
        AudioStreams {
            _input_stream: input_stream,
            _output_stream: output_stream,
            _monitor_stream: monitor_stream,
            sample_rate,
        },
        AudioRingHandles {
            input_cons: in_cons,
            output_prod: out_prod,
            monitor_prod,
            underrun_flag,
        },
    ))
}
