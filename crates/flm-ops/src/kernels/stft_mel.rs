//! Short-Time Fourier Transform (STFT) and Mel filterbank projection kernel (`stft_mel`).
//!
//! Performs framing, Hann windowing, 512-point radix-2 FFT in workgroup shared memory,
//! power spectrum estimation, Mel filterbank matrix multiplication, and log10 energy scaling.

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, Result};
use gpu_compute::{
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    layout::ShaderType,
};

use crate::tensor::GpuTensor;

/// Kernel identifier for STFT Mel feature extraction.
pub const ID_STFT_MEL: KernelId = KernelId::new("stft_mel");

/// WGSL entry point for STFT Mel feature extraction.
pub const STFT_MEL_ENTRY: &str = "stft_mel_kernel";

/// Workgroup size for `stft_mel.tmpl.wgsl` (256 threads, processing one frame per workgroup).
pub const STFT_MEL_WORKGROUP_SIZE: u32 = 256;

/// Standard radix-2 FFT size for Whisper-style audio frontend.
pub const STFT_MEL_N_FFT: u32 = 512;

/// Standard number of positive frequency bins for $N_{fft} = 512$ ($N_{fft} / 2 + 1$).
pub const STFT_MEL_N_FREQS: u32 = 257;

/// Minimum energy floor applied before taking `log10` of Mel filterbank sums.
pub const MIN_MEL_ENERGY: f32 = 1e-10;

const TWO_PI: f32 = 2.0 * std::f32::consts::PI;
const INV_LN10: f32 = std::f32::consts::LOG10_E;

const ERR_AUDIO_TOO_SHORT: &str = "audio buffer smaller than num_samples";
const ERR_FILTERS_LEN: &str = "mel filterbank length mismatch";
const ERR_OUT_MEL_LEN: &str = "output mel buffer length mismatch";
const ERR_ZERO_FRAMES: &str = "num_frames must be greater than zero";
const ERR_INVALID_FFT: &str = "n_fft must be 512 for radix-2 shared memory STFT";
const ERR_INVALID_FREQS: &str = "n_freqs must be n_fft / 2 + 1";
const ERR_HOP_ZERO: &str = "hop_length must be greater than zero";
const ERR_WINDOW_ZERO: &str = "window_size must be greater than zero";
const ERR_N_MELS_ZERO: &str = "n_mels must be greater than zero";

/// Push constant parameters for `stft_mel_kernel`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
pub struct StftMelParams {
    /// Total number of PCM audio waveform samples.
    pub num_samples: u32,
    /// Number of output mel frames (one workgroup per frame).
    pub num_frames: u32,
    /// FFT size (typically 512).
    pub n_fft: u32,
    /// Number of frequency bins ($N_{fft} / 2 + 1$, typically 257).
    pub n_freqs: u32,
    /// STFT hop length in samples (e.g. 160).
    pub hop_length: u32,
    /// Window size in samples (e.g. 400).
    pub window_size: u32,
    /// Number of mel frequency bins (e.g. 80 or 128).
    pub n_mels: u32,
    /// Padding for 16-byte push constant alignment.
    pub pad: u32,
}

impl StftMelParams {
    /// Create new parameters for STFT Mel feature extraction.
    #[must_use]
    pub const fn new(
        num_samples: u32,
        num_frames: u32,
        hop_length: u32,
        window_size: u32,
        n_mels: u32,
    ) -> Self {
        Self {
            num_samples,
            num_frames,
            n_fft: STFT_MEL_N_FFT,
            n_freqs: STFT_MEL_N_FREQS,
            hop_length,
            window_size,
            n_mels,
            pad: 0,
        }
    }
}

/// Mel scale frequency warping formula variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MelScale {
    /// Slaney style: linear below 1000 Hz, logarithmic above 1000 Hz, area normalized (librosa / Whisper default).
    #[default]
    Slaney,
    /// HTK style: logarithmic throughout ($2595 \cdot \log_{10}(1 + f / 700)$).
    Htk,
}

fn hz_to_mel_slaney(hz: f32) -> f32 {
    let f_min = 0.0f32;
    let f_sp = 200.0f32 / 3.0f32;
    let min_log_hz = 1000.0f32;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4f32).ln() / 27.0f32;
    if hz >= min_log_hz {
        min_log_mel + (hz / min_log_hz).ln() / logstep
    } else {
        (hz - f_min) / f_sp
    }
}

fn mel_to_hz_slaney(mel: f32) -> f32 {
    let f_min = 0.0f32;
    let f_sp = 200.0f32 / 3.0f32;
    let min_log_hz = 1000.0f32;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4f32).ln() / 27.0f32;
    if mel >= min_log_mel {
        min_log_hz * ((mel - min_log_mel) * logstep).exp()
    } else {
        f_min + mel * f_sp
    }
}

fn hz_to_mel_htk(hz: f32) -> f32 {
    2595.0f32 * (1.0f32 + hz / 700.0f32).log10()
}

fn mel_to_hz_htk(mel: f32) -> f32 {
    700.0f32 * (10.0f32.powf(mel / 2595.0f32) - 1.0f32)
}

#[inline]
fn usize_to_f32(v: usize) -> f32 {
    let hi = match u16::try_from(v.div_euclid(65_536)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let lo = match u16::try_from(v.rem_euclid(65_536)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    f32::from(hi) * 65_536.0 + f32::from(lo)
}

/// Precomputes a triangular Mel filterbank matrix of shape `[n_mels, n_fft / 2 + 1]`.
///
/// # Arguments
/// * `sample_rate`: Audio sampling rate in Hz (e.g. 16000).
/// * `n_fft`: FFT size (e.g. 512).
/// * `n_mels`: Number of Mel bins (e.g. 80 or 128).
/// * `f_min`: Minimum frequency cutoff in Hz (e.g. 0.0).
/// * `f_max`: Maximum frequency cutoff in Hz (e.g. 8000.0).
/// * `scale`: Warping formula (`Slaney` or `Htk`).
#[must_use]
pub fn create_mel_filterbank(
    sample_rate: u32,
    n_fft: usize,
    n_mels: usize,
    f_min: f32,
    f_max: f32,
    scale: MelScale,
) -> Vec<f32> {
    let n_freqs = (n_fft >> 1).saturating_add(1);
    let mut filterbank = vec![0.0f32; n_mels.saturating_mul(n_freqs)];

    let mel_min = match scale {
        MelScale::Slaney => hz_to_mel_slaney(f_min),
        MelScale::Htk => hz_to_mel_htk(f_min),
    };
    let mel_max = match scale {
        MelScale::Slaney => hz_to_mel_slaney(f_max),
        MelScale::Htk => hz_to_mel_htk(f_max),
    };

    let num_points = n_mels.saturating_add(2);
    let denom_f32 = usize_to_f32(n_mels.saturating_add(1));
    let mut hz_points = Vec::with_capacity(num_points);
    for i in 0..num_points {
        let t = usize_to_f32(i) / denom_f32;
        let mel = mel_min + t * (mel_max - mel_min);
        let hz = match scale {
            MelScale::Slaney => mel_to_hz_slaney(mel),
            MelScale::Htk => mel_to_hz_htk(mel),
        };
        hz_points.push(hz);
    }

    let fft_bin_freq_step = usize_to_f32(sample_rate as usize) / usize_to_f32(n_fft);

    for m in 0..n_mels {
        let f_left = hz_points.get(m).copied().unwrap_or(0.0);
        let f_center = hz_points.get(m + 1).copied().unwrap_or(0.0);
        let f_right = hz_points.get(m + 2).copied().unwrap_or(0.0);

        let row_offset = m.saturating_mul(n_freqs);

        for k in 0..n_freqs {
            let freq = usize_to_f32(k) * fft_bin_freq_step;
            let weight = if freq >= f_left && freq <= f_center && f_center > f_left {
                (freq - f_left) / (f_center - f_left)
            } else if freq > f_center && freq <= f_right && f_right > f_center {
                (f_right - freq) / (f_right - f_center)
            } else {
                0.0f32
            };

            let normalized_weight = match scale {
                MelScale::Slaney => {
                    let norm = 2.0f32 / (f_right - f_left).max(1e-7);
                    weight * norm
                }
                MelScale::Htk => weight,
            };

            if let Some(slot) = filterbank.get_mut(row_offset.saturating_add(k)) {
                *slot = normalized_weight;
            }
        }
    }

    filterbank
}

/// Exact CPU reference for STFT Mel feature extraction.
///
/// Executes framing, Hann windowing, 512-point radix-2 FFT bit-reversal and butterfly stages,
/// power spectrum, and Mel filterbank projection identical to `stft_mel_kernel`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if buffer lengths do not match parameter requirements,
/// or if `n_fft != 512`.
pub fn stft_mel_cpu(
    audio: &[f32],
    mel_filters: &[f32],
    params: &StftMelParams,
    out_mel: &mut [f32],
) -> Result<()> {
    if params.num_frames == 0 {
        return Err(Error::InvalidShape(ERR_ZERO_FRAMES.to_owned()));
    }
    if params.n_fft != STFT_MEL_N_FFT {
        return Err(Error::InvalidShape(ERR_INVALID_FFT.to_owned()));
    }
    if params.n_freqs != STFT_MEL_N_FREQS {
        return Err(Error::InvalidShape(ERR_INVALID_FREQS.to_owned()));
    }
    if params.hop_length == 0 {
        return Err(Error::InvalidShape(ERR_HOP_ZERO.to_owned()));
    }
    if params.window_size == 0 {
        return Err(Error::InvalidShape(ERR_WINDOW_ZERO.to_owned()));
    }
    if params.n_mels == 0 {
        return Err(Error::InvalidShape(ERR_N_MELS_ZERO.to_owned()));
    }

    let min_audio_len = params.num_samples as usize;
    if audio.len() < min_audio_len {
        return Err(Error::InvalidShape(format!(
            "{ERR_AUDIO_TOO_SHORT}: audio len {} < {min_audio_len}",
            audio.len()
        )));
    }

    let expected_filters_len = (params.n_mels as usize).saturating_mul(params.n_freqs as usize);
    if mel_filters.len() != expected_filters_len {
        return Err(Error::InvalidShape(format!(
            "{ERR_FILTERS_LEN}: got {}, expected {expected_filters_len}",
            mel_filters.len()
        )));
    }

    let expected_out_len = (params.num_frames as usize).saturating_mul(params.n_mels as usize);
    if out_mel.len() != expected_out_len {
        return Err(Error::InvalidShape(format!(
            "{ERR_OUT_MEL_LEN}: got {}, expected {expected_out_len}",
            out_mel.len()
        )));
    }

    let hop = params.hop_length as usize;
    let win_size = params.window_size as usize;
    let win_size_f32 = usize_to_f32(win_size);
    let n_mels = params.n_mels as usize;
    let n_freqs = params.n_freqs as usize;

    let mut s_real = [0.0f32; 512];
    let mut s_imag = [0.0f32; 512];
    let mut s_power = [0.0f32; 257];

    for frame_idx in 0..params.num_frames as usize {
        let sample_base = frame_idx.saturating_mul(hop);

        // 1. Framing + Hann window + Bit-reversal placement
        for i_u16 in 0..512u16 {
            let i = usize::from(i_u16);
            let rev_i = usize::from(i_u16.reverse_bits() >> 7);
            let s_idx = sample_base.saturating_add(i);
            let real_val = if i < win_size && s_idx < min_audio_len {
                let win = 0.5f32 * (1.0f32 - (TWO_PI * f32::from(i_u16) / win_size_f32).cos());
                audio.get(s_idx).copied().unwrap_or(0.0) * win
            } else {
                0.0f32
            };
            if let Some(slot) = s_real.get_mut(rev_i) {
                *slot = real_val;
            }
            if let Some(slot) = s_imag.get_mut(rev_i) {
                *slot = 0.0f32;
            }
        }

        // 2. Cooley-Tukey Radix-2 FFT: 9 stages for N_FFT = 512
        for s in 1..=9u32 {
            let m = 1usize << s;
            let m_f32 = usize_to_f32(m);
            let half_m = m >> 1;
            let num_groups = 512usize >> s;

            for group in 0..num_groups {
                for j in 0..half_m {
                    let idx_u = group.saturating_mul(m).saturating_add(j);
                    let idx_v = idx_u.saturating_add(half_m);

                    let theta = -TWO_PI * usize_to_f32(j) / m_f32;
                    let wr = theta.cos();
                    let wi = theta.sin();

                    let ur = s_real.get(idx_u).copied().unwrap_or(0.0);
                    let ui = s_imag.get(idx_u).copied().unwrap_or(0.0);
                    let vr = s_real.get(idx_v).copied().unwrap_or(0.0);
                    let vi = s_imag.get(idx_v).copied().unwrap_or(0.0);

                    let tr = wr * vr - wi * vi;
                    let ti = wr * vi + wi * vr;

                    if let Some(slot) = s_real.get_mut(idx_u) {
                        *slot = ur + tr;
                    }
                    if let Some(slot) = s_imag.get_mut(idx_u) {
                        *slot = ui + ti;
                    }
                    if let Some(slot) = s_real.get_mut(idx_v) {
                        *slot = ur - tr;
                    }
                    if let Some(slot) = s_imag.get_mut(idx_v) {
                        *slot = ui - ti;
                    }
                }
            }
        }

        // 3. Power spectrum: |X[k]|^2 for k in [0, 256]
        for (k, power_slot) in s_power.iter_mut().enumerate() {
            let r = s_real.get(k).copied().unwrap_or(0.0);
            let im = s_imag.get(k).copied().unwrap_or(0.0);
            *power_slot = r * r + im * im;
        }

        // 4. Mel filterbank projection and log10
        let out_base = frame_idx.saturating_mul(n_mels);
        for m in 0..n_mels {
            let filter_base = m.saturating_mul(n_freqs);
            let mut acc = 0.0f32;
            for k in 0..n_freqs {
                let p = s_power.get(k).copied().unwrap_or(0.0);
                let f = mel_filters
                    .get(filter_base.saturating_add(k))
                    .copied()
                    .unwrap_or(0.0);
                acc += p * f;
            }
            let energy = acc.max(MIN_MEL_ENERGY);
            let log_mel = energy.ln() * INV_LN10;
            if let Some(target) = out_mel.get_mut(out_base.saturating_add(m)) {
                *target = log_mel;
            }
        }
    }

    Ok(())
}

/// Executes STFT Mel feature extraction on the GPU.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if tensor dimensions do not match parameter requirements.
pub fn stft_mel_gpu(
    kernel: &dyn ComputeKernel,
    in_audio: &GpuTensor,
    mel_filters: &GpuTensor,
    out_mel: &GpuTensor,
    params: &StftMelParams,
) -> Result<()> {
    if params.num_frames == 0 {
        return Err(Error::InvalidShape(ERR_ZERO_FRAMES.to_owned()));
    }
    let grid = Dispatch::new(params.num_frames, 1, 1);
    crate::kernels::dispatch_kernel_sync(
        in_audio.device().as_ref(),
        kernel,
        grid,
        &[in_audio, mel_filters, out_mel],
        params,
    )
}

/// Uploads `audio` and `mel_filters` to `device`, dispatches `stft_mel_gpu`, and reads back `out_mel`.
///
/// # Errors
/// Returns [`Error`] if dimensions are invalid or GPU dispatch/readback fails.
pub fn stft_mel_gpu_slice(
    device: &std::sync::Arc<dyn gpu_compute::ComputeDevice>,
    kernel: &dyn ComputeKernel,
    audio: &[f32],
    mel_filters: &[f32],
    params: &StftMelParams,
    out_mel: &mut [f32],
) -> Result<()> {
    if params.num_frames == 0 {
        return Err(Error::InvalidShape(ERR_ZERO_FRAMES.to_owned()));
    }
    let min_audio_len = params.num_samples as usize;
    if audio.len() < min_audio_len {
        return Err(Error::InvalidShape(format!(
            "{ERR_AUDIO_TOO_SHORT}: audio len {} < {min_audio_len}",
            audio.len()
        )));
    }
    let expected_filters_len = (params.n_mels as usize).saturating_mul(params.n_freqs as usize);
    if mel_filters.len() != expected_filters_len {
        return Err(Error::InvalidShape(format!(
            "{ERR_FILTERS_LEN}: got {}, expected {expected_filters_len}",
            mel_filters.len()
        )));
    }
    let expected_out_len = (params.num_frames as usize).saturating_mul(params.n_mels as usize);
    if out_mel.len() != expected_out_len {
        return Err(Error::InvalidShape(format!(
            "{ERR_OUT_MEL_LEN}: got {}, expected {expected_out_len}",
            out_mel.len()
        )));
    }
    let in_audio_tensor = GpuTensor::from_f32(
        std::sync::Arc::clone(device),
        flm_common::Shape::new(&[audio.len().max(1)])?,
        if audio.is_empty() { &[0.0f32] } else { audio },
    )?;
    let mel_filters_tensor = GpuTensor::from_f32(
        std::sync::Arc::clone(device),
        flm_common::Shape::new(&[params.n_mels as usize, params.n_freqs as usize])?,
        mel_filters,
    )?;
    let out_mel_tensor = GpuTensor::alloc_f32(
        std::sync::Arc::clone(device),
        flm_common::Shape::new(&[params.num_frames as usize, params.n_mels as usize])?,
    )?;
    stft_mel_gpu(
        kernel,
        &in_audio_tensor,
        &mel_filters_tensor,
        &out_mel_tensor,
        params,
    )?;
    let readback = out_mel_tensor.read_f32()?;
    out_mel.copy_from_slice(&readback);
    Ok(())
}
