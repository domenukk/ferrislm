//! `rustfft`-powered inverse Short-Time Fourier Transform (`iSTFT`) with periodic Hann window
//! overlap-add synthesis for `LiquidCodecDecoder` (`Track L207.D`).

#![forbid(unsafe_code)]

use flm_common::{Error, Result};
use rustfft::{FftPlanner, num_complex::Complex};

/// Canonical `LFM3-Omni-2B` STFT FFT size (`1280`).
pub const LIQUID_CODEC_N_FFT: usize = 1280;
/// Canonical `LFM3-Omni-2B` STFT hop length (`320` samples = `13.33 ms` at `24 kHz`).
pub const LIQUID_CODEC_HOP_LENGTH: usize = 320;
/// Canonical `LFM3-Omni-2B` STFT window length (`1280`).
pub const LIQUID_CODEC_WIN_LENGTH: usize = 1280;
/// Number of consecutive STFT frames predicted per codec frame (`6 * 320 = 1920` samples).
pub const LIQUID_CODEC_STFT_FRAME_STACK: usize = 6;
/// Output PCM samples per codec frame (`1920` = `80 ms` at `24 kHz` = `12.5 Hz`).
pub const LIQUID_CODEC_FRAME_SAMPLES: usize = 1920;
/// Canonical `LFM3-Omni-2B` output audio sample rate (`24,000 Hz`).
pub const LIQUID_CODEC_SAMPLE_RATE_HZ: u32 = 24_000;

const TWO_PI_F32: f32 = 2.0 * std::f32::consts::PI;
const HANN_HALF: f32 = 0.5;
const MIN_LOG_MAG: f32 = -12.0;
const MAX_LOG_MAG: f32 = 10.0;
const MIN_PHASE_NORM: f32 = 1e-6;
const MIN_WINDOW_ENVELOPE: f32 = 1e-8;
const U16_MAX_F32: f32 = 65_535.0;

#[inline]
fn usize_to_f32_clamped(val: usize) -> f32 {
    u16::try_from(val).map_or(U16_MAX_F32, f32::from)
}

/// Build a periodic Hann analysis/synthesis window of length `win_length`, centered inside `n_fft`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `win_length == 0` or `win_length > n_fft`.
pub fn build_hann_window(n_fft: usize, win_length: usize) -> Result<Vec<f32>> {
    if win_length == 0 || win_length > n_fft {
        return Err(Error::InvalidShape(format!(
            "Invalid Hann window parameters: win_length={win_length}, n_fft={n_fft}"
        )));
    }
    let mut win = vec![0.0_f32; n_fft];
    let pad_left = n_fft.saturating_sub(win_length).div_euclid(2);
    let denom = usize_to_f32_clamped(win_length);
    for idx in 0..win_length {
        let w = HANN_HALF * (1.0_f32 - (TWO_PI_F32 * usize_to_f32_clamped(idx) / denom).cos());
        if let Some(slot) = win.get_mut(pad_left.saturating_add(idx)) {
            *slot = w;
        }
    }
    Ok(win)
}

/// Reconstruct a real mono PCM waveform from `(log_mag, phase_cos, phase_sin)` STFT triples.
///
/// Expects stacked half-spectrum frames `[num_stft_frames, n_bins]` (`n_bins = n_fft / 2 + 1`)
/// and synthesizes the output via `rustfft` inverse FFT with Hann overlap-add normalization.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if parameters or buffer lengths mismatch.
pub fn istft_log_mag_unit_phase(
    stft_triples: &[f32],
    num_stft_frames: usize,
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
) -> Result<Vec<f32>> {
    if n_fft < 2 || !n_fft.is_multiple_of(2) || hop_length == 0 || win_length == 0 {
        return Err(Error::InvalidShape(format!(
            "Invalid iSTFT params: n_fft={n_fft}, hop_length={hop_length}, win_length={win_length}"
        )));
    }
    if num_stft_frames == 0 {
        return Ok(Vec::new());
    }
    let n_bins = n_fft.div_euclid(2).saturating_add(1);
    let expected_len = num_stft_frames.saturating_mul(n_bins).saturating_mul(3);
    if stft_triples.len() != expected_len {
        return Err(Error::InvalidShape(format!(
            "iSTFT input len {} != expected {expected_len} ({num_stft_frames} frames x {n_bins} bins x 3)",
            stft_triples.len()
        )));
    }

    let window = build_hann_window(n_fft, win_length)?;
    let mut planner = FftPlanner::<f32>::new();
    let ifft = planner.plan_fft_inverse(n_fft);
    let inv_n_fft = 1.0_f32 / usize_to_f32_clamped(n_fft);

    let full_len = num_stft_frames
        .saturating_sub(1)
        .saturating_mul(hop_length)
        .saturating_add(n_fft);
    let mut output = vec![0.0_f32; full_len];
    let mut win_sq_acc = vec![0.0_f32; full_len];
    let mut spectrum = vec![Complex::new(0.0_f32, 0.0_f32); n_fft];

    for frame_idx in 0..num_stft_frames {
        spectrum.fill(Complex::new(0.0_f32, 0.0_f32));
        let frame_base = frame_idx.saturating_mul(n_bins).saturating_mul(3);

        for bin in 0..n_bins {
            let off = frame_base.saturating_add(bin.saturating_mul(3));
            let (Some(&raw_log_mag), Some(&raw_re), Some(&raw_im)) = (
                stft_triples.get(off),
                stft_triples.get(off.saturating_add(1)),
                stft_triples.get(off.saturating_add(2)),
            ) else {
                return Err(Error::InvalidShape(
                    "iSTFT triple slice out of bounds".to_owned(),
                ));
            };
            let mag = raw_log_mag.clamp(MIN_LOG_MAG, MAX_LOG_MAG).exp();
            let norm = raw_re.hypot(raw_im);
            let (unit_re, unit_im) = if norm > MIN_PHASE_NORM {
                (raw_re / norm, raw_im / norm)
            } else {
                (1.0_f32, 0.0_f32)
            };
            let c = if bin == 0 || bin == n_bins.saturating_sub(1) {
                Complex::new(mag * unit_re, 0.0_f32)
            } else {
                Complex::new(mag * unit_re, mag * unit_im)
            };
            if let Some(slot) = spectrum.get_mut(bin) {
                *slot = c;
            }
            if bin > 0 && bin < n_bins.saturating_sub(1) {
                let mirror_bin = n_fft.saturating_sub(bin);
                if let Some(mirror_slot) = spectrum.get_mut(mirror_bin) {
                    *mirror_slot = c.conj();
                }
            }
        }

        ifft.process(&mut spectrum);

        let pos_base = frame_idx.saturating_mul(hop_length);
        for (i, (&c_val, &w_val)) in spectrum.iter().zip(window.iter()).enumerate() {
            let sample = c_val.re * inv_n_fft * w_val;
            let dst_idx = pos_base.saturating_add(i);
            if let (Some(o_slot), Some(e_slot)) =
                (output.get_mut(dst_idx), win_sq_acc.get_mut(dst_idx))
            {
                *o_slot += sample;
                *e_slot += w_val * w_val;
            }
        }
    }

    for (sample, &env) in output.iter_mut().zip(win_sq_acc.iter()) {
        if env > MIN_WINDOW_ENVELOPE {
            *sample /= env;
        }
    }

    // Center-crop to exact `num_stft_frames * hop_length` samples matching PyTorch/LiquidCodec iSTFT.
    let target_len = num_stft_frames.saturating_mul(hop_length);
    let pad = n_fft.div_euclid(2);
    let end = pad.saturating_add(target_len).min(output.len());
    let cropped = output
        .get(pad..end)
        .ok_or_else(|| Error::InvalidShape("iSTFT center-crop range out of bounds".to_owned()))?;
    let mut pcm = Vec::with_capacity(target_len);
    pcm.extend_from_slice(cropped);
    if pcm.len() < target_len {
        pcm.resize(target_len, 0.0_f32);
    }
    for s in &mut pcm {
        *s = if s.is_finite() {
            s.clamp(-1.0_f32, 1.0_f32)
        } else {
            0.0_f32
        };
    }
    Ok(pcm)
}

/// Reconstruct a real mono PCM waveform from polar `(log_mag, phase)` STFT frames.
///
/// Expects stacked `[num_stft_frames, 2 * n_bins]` frames (`[log_mag[0..n_bins], phase[0..n_bins]]`)
/// from official `LiquidCodecModel` (`decoder.lin`) with its explicit synthesis `window`
/// (`decoder.istft.window`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if window, FFT, or input lengths mismatch.
pub fn istft_log_mag_phase_with_window(
    log_mag_and_phase: &[f32],
    num_stft_frames: usize,
    n_fft: usize,
    hop_length: usize,
    window: &[f32],
) -> Result<Vec<f32>> {
    if n_fft < 2 || !n_fft.is_multiple_of(2) || hop_length == 0 || window.len() != n_fft {
        return Err(Error::InvalidShape(format!(
            "Invalid iSTFT polar params: n_fft={n_fft}, hop_length={hop_length}, window_len={}",
            window.len()
        )));
    }
    if num_stft_frames == 0 {
        return Ok(Vec::new());
    }
    let n_bins = n_fft.div_euclid(2).saturating_add(1);
    let frame_width = n_bins.saturating_mul(2);
    let expected_len = num_stft_frames.saturating_mul(frame_width);
    if log_mag_and_phase.len() != expected_len {
        return Err(Error::InvalidShape(format!(
            "iSTFT polar input len {} != expected {expected_len} ({num_stft_frames} frames x {frame_width})",
            log_mag_and_phase.len()
        )));
    }

    let mut planner = FftPlanner::<f32>::new();
    let ifft = planner.plan_fft_inverse(n_fft);
    let inv_n_fft = 1.0_f32 / usize_to_f32_clamped(n_fft);

    let full_len = num_stft_frames
        .saturating_sub(1)
        .saturating_mul(hop_length)
        .saturating_add(n_fft);
    let mut output = vec![0.0_f32; full_len];
    let mut win_sq_acc = vec![0.0_f32; full_len];
    let mut spectrum = vec![Complex::new(0.0_f32, 0.0_f32); n_fft];

    for frame_idx in 0..num_stft_frames {
        spectrum.fill(Complex::new(0.0_f32, 0.0_f32));
        let frame_base = frame_idx.saturating_mul(frame_width);
        let phase_base = frame_base.saturating_add(n_bins);

        for bin in 0..n_bins {
            let (Some(&raw_log_mag), Some(&phase)) = (
                log_mag_and_phase.get(frame_base.saturating_add(bin)),
                log_mag_and_phase.get(phase_base.saturating_add(bin)),
            ) else {
                return Err(Error::InvalidShape(
                    "iSTFT polar slice out of bounds".to_owned(),
                ));
            };
            let mag = raw_log_mag.clamp(MIN_LOG_MAG, 7.0_f32).exp();
            let (sin_p, cos_p) = phase.sin_cos();
            let c = if bin == 0 || bin == n_bins.saturating_sub(1) {
                Complex::new(mag * cos_p, 0.0_f32)
            } else {
                Complex::new(mag * cos_p, mag * sin_p)
            };
            if let Some(slot) = spectrum.get_mut(bin) {
                *slot = c;
            }
            if bin > 0 && bin < n_bins.saturating_sub(1) {
                let mirror_bin = n_fft.saturating_sub(bin);
                if let Some(mirror_slot) = spectrum.get_mut(mirror_bin) {
                    *mirror_slot = c.conj();
                }
            }
        }

        ifft.process(&mut spectrum);

        let pos_base = frame_idx.saturating_mul(hop_length);
        for (i, (&c_val, &w_val)) in spectrum.iter().zip(window.iter()).enumerate() {
            let sample = c_val.re * inv_n_fft * w_val;
            let dst_idx = pos_base.saturating_add(i);
            if let (Some(o_slot), Some(e_slot)) =
                (output.get_mut(dst_idx), win_sq_acc.get_mut(dst_idx))
            {
                *o_slot += sample;
                *e_slot += w_val * w_val;
            }
        }
    }

    for (sample, &env) in output.iter_mut().zip(win_sq_acc.iter()) {
        if env > MIN_WINDOW_ENVELOPE {
            *sample /= env;
        }
    }

    let target_len = num_stft_frames.saturating_mul(hop_length);
    let pad = n_fft.div_euclid(2);
    let end = pad.saturating_add(target_len).min(output.len());
    let cropped = output
        .get(pad..end)
        .ok_or_else(|| Error::InvalidShape("iSTFT polar center-crop out of bounds".to_owned()))?;
    let mut pcm = Vec::with_capacity(target_len);
    pcm.extend_from_slice(cropped);
    if pcm.len() < target_len {
        pcm.resize(target_len, 0.0_f32);
    }
    for s in &mut pcm {
        *s = if s.is_finite() {
            s.clamp(-1.0_f32, 1.0_f32)
        } else {
            0.0_f32
        };
    }
    Ok(pcm)
}

/// Forward real-to-complex STFT producing `(log_mag, unit_cos, unit_sin)` triples (useful for
/// roundtrip verification tests against [`istft_log_mag_unit_phase`]).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if FFT/window parameters are invalid.
pub fn stft_to_log_mag_unit_phase(
    pcm: &[f32],
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
) -> Result<(Vec<f32>, usize)> {
    if n_fft < 2 || !n_fft.is_multiple_of(2) || hop_length == 0 || win_length == 0 {
        return Err(Error::InvalidShape(format!(
            "Invalid STFT params: n_fft={n_fft}, hop_length={hop_length}, win_length={win_length}"
        )));
    }
    if pcm.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let window = build_hann_window(n_fft, win_length)?;
    let pad = n_fft.div_euclid(2);
    let mut padded = vec![0.0_f32; pad.saturating_mul(2).saturating_add(pcm.len())];
    if let Some(mid) = padded.get_mut(pad..pad.saturating_add(pcm.len())) {
        mid.copy_from_slice(pcm);
    }
    let num_frames = pcm.len().div_ceil(hop_length);
    let n_bins = n_fft.div_euclid(2).saturating_add(1);
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n_fft);
    let mut buf = vec![Complex::new(0.0_f32, 0.0_f32); n_fft];
    let mut out = Vec::with_capacity(num_frames.saturating_mul(n_bins).saturating_mul(3));

    for frame_idx in 0..num_frames {
        let start = frame_idx.saturating_mul(hop_length);
        for (i, (slot, &w_val)) in buf.iter_mut().zip(window.iter()).enumerate() {
            let s = padded.get(start.saturating_add(i)).copied().unwrap_or(0.0);
            *slot = Complex::new(s * w_val, 0.0_f32);
        }
        fft.process(&mut buf);
        for bin in 0..n_bins {
            let c = buf.get(bin).copied().unwrap_or(Complex::new(0.0, 0.0));
            let mag = c.re.hypot(c.im);
            let log_mag = mag.max(1e-6).ln().clamp(MIN_LOG_MAG, MAX_LOG_MAG);
            let (u_re, u_im) = if mag > MIN_PHASE_NORM {
                (c.re / mag, c.im / mag)
            } else {
                (1.0_f32, 0.0_f32)
            };
            out.push(log_mag);
            out.push(u_re);
            out.push(u_im);
        }
    }
    Ok((out, num_frames))
}
