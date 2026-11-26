use std::f32::consts::PI;

/// Convert decibels to linear amplitude multiplier.
#[inline]
pub fn db_to_gain(db: f32) -> f32 {
    10.0_f32.powf(db / 20.0)
}

/// Compute RMS level in dBFS for a slice of normalized [-1.0, 1.0] samples.
#[inline]
pub fn rms_db(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return -96.0;
    }
    let sum_sq: f32 = samples.iter().map(|&s| s * s).sum();
    let rms = (sum_sq / samples.len() as f32).sqrt().max(1e-6);
    20.0 * rms.log10()
}

/// Soft clipper using tanh to prevent harsh digital clipping on peaks.
#[inline]
pub fn soft_limit_in_place(samples: &mut [f32]) {
    for s in samples.iter_mut() {
        if s.abs() > 0.95 {
            *s = s.tanh();
        }
    }
}

/// Simple RMS noise gate with smooth attack/release envelope.
pub struct NoiseGate {
    threshold_db: f32,
    envelope: f32,
}

impl NoiseGate {
    pub fn new(threshold_db: f32) -> Self {
        Self {
            threshold_db,
            envelope: 0.0,
        }
    }

    pub fn set_threshold_db(&mut self, threshold_db: f32) {
        self.threshold_db = threshold_db;
    }

    /// Returns true if the frame is above the gate (voice active).
    pub fn process(&mut self, samples: &mut [f32]) -> bool {
        let level_db = rms_db(samples);
        let target = if level_db >= self.threshold_db {
            1.0
        } else {
            0.0
        };
        let coeff = if target > self.envelope { 0.35 } else { 0.08 };
        self.envelope += (target - self.envelope) * coeff;

        if self.envelope < 0.01 {
            samples.fill(0.0);
            false
        } else {
            for s in samples.iter_mut() {
                *s *= self.envelope;
            }
            true
        }
    }
}

/// Hann-windowed crossfade stitcher to eliminate clicks between consecutive chunks.
pub struct Crossfader {
    tail: Vec<f32>,
}

impl Crossfader {
    pub fn new() -> Self {
        Self { tail: Vec::new() }
    }

    /// Crossfades the beginning of `current` with the saved tail of the previous chunk,
    /// returning the ready-to-play output slice and saving the new tail.
    pub fn process(&mut self, current: &[f32], crossfade_samples: usize) -> Vec<f32> {
        let fade_len = crossfade_samples.min(current.len() / 2);
        if fade_len == 0 || self.tail.len() != fade_len {
            if fade_len > 0 && current.len() >= fade_len {
                self.tail = current[current.len() - fade_len..].to_vec();
                return current[..current.len() - fade_len].to_vec();
            }
            return current.to_vec();
        }

        let mut out = Vec::with_capacity(current.len() - fade_len);
        for i in 0..fade_len {
            let t = i as f32 / fade_len as f32;
            let fade_in = 0.5 * (1.0 - (PI * t).cos());
            let fade_out = 1.0 - fade_in;
            out.push(self.tail[i] * fade_out + current[i] * fade_in);
        }
        out.extend_from_slice(&current[fade_len..current.len() - fade_len]);
        self.tail = current[current.len() - fade_len..].to_vec();
        out
    }
}

/// Fast linear resampler for real-time audio rate conversion (e.g., 48kHz <-> 16kHz).
pub fn resample_linear(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if src_rate == dst_rate || input.is_empty() {
        return input.to_vec();
    }
    let ratio = src_rate as f64 / dst_rate as f64;
    let out_len = ((input.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = pos.floor() as usize;
        let frac = (pos - idx as f64) as f32;
        let s0 = input.get(idx).copied().unwrap_or(0.0);
        let s1 = input.get(idx + 1).copied().unwrap_or(s0);
        out.push(s0 + (s1 - s0) * frac);
    }
    out
}

/// Fast pure-Rust YIN F0 pitch estimator (in Hz) over 16 kHz audio frames.
/// Returns a vector of F0 values (one per hop_size samples, e.g., 160 samples = 10ms).
pub fn estimate_f0_yin(audio_16k: &[f32], sample_rate: u32, hop_size: usize) -> Vec<f32> {
    let frame_len = 640usize; // 40ms window at 16kHz
    let min_lag = (sample_rate as usize / 800).max(4); // 800 Hz max
    let max_lag = (sample_rate as usize / 50).min(frame_len / 2); // 50 Hz min

    let num_frames = (audio_16k.len() / hop_size).max(1);
    let mut f0_out = Vec::with_capacity(num_frames);

    for frame_idx in 0..num_frames {
        let start = frame_idx * hop_size;
        let end = (start + frame_len).min(audio_16k.len());
        if end - start < max_lag * 2 {
            f0_out.push(0.0);
            continue;
        }
        let frame = &audio_16k[start..end];
        let mut diff = vec![0.0_f32; max_lag + 1];
        for tau in 1..=max_lag {
            let mut sum = 0.0_f32;
            let limit = frame.len() - max_lag;
            for j in 0..limit {
                let d = frame[j] - frame[j + tau];
                sum += d * d;
            }
            diff[tau] = sum;
        }

        // Cumulative mean normalized difference
        let mut cmnd = vec![1.0_f32; max_lag + 1];
        let mut running_sum = 0.0_f32;
        for tau in 1..=max_lag {
            running_sum += diff[tau];
            if running_sum > 1e-8 {
                cmnd[tau] = diff[tau] * (tau as f32) / running_sum;
            }
        }

        // Absolute threshold search
        let threshold = 0.15_f32;
        let mut best_tau = 0usize;
        for tau in min_lag..max_lag {
            if cmnd[tau] < threshold {
                let mut t = tau;
                while t + 1 < max_lag && cmnd[t + 1] < cmnd[t] {
                    t += 1;
                }
                best_tau = t;
                break;
            }
        }

        if best_tau > 0 {
            f0_out.push(sample_rate as f32 / best_tau as f32);
        } else {
            f0_out.push(0.0);
        }
    }

    f0_out
}
