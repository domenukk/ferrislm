//! Authentic `LFM3-Audio` (`lfm3a`) 8x `Conv2D` Downsampler + Causal Hybrid LFM2 Audio Encoder +
//! MLP Projector matching `llama.cpp/tools/mtmd/models/lfm3a.cpp` and `mtmd_audio_preprocessor_lfm3a`.

#![forbid(unsafe_code)]

use flm_common::{Error, Result};
use flm_ops::kernels::elementwise::vec_dot_f32_cpu;
use flm_safetensors::{GgufMappedStore, GgufMetadataValue};

use super::Lfm3SwiGluMlp;
use crate::{
    modules::Linear,
    vision::native_ops::{
        NativeMelScale, apply_rope_neox_slice, build_native_mel_filterbank,
        compute_stft_magnitudes_rustfft, decode_audio_to_16khz_mono_checked, gelu_erf_f32,
        layernorm_rows_f32, linear_rows_simd, load_gguf_linear, load_gguf_tensor_f32_exact,
        rmsnorm_rows_f32, rmsnorm_slice_inplace, silu_f32, softmax_inplace_f32,
        usize_to_f32_clamped,
    },
};

/// Canonical `LFM3-Audio` sample rate (`16,000 Hz`).
pub const LFM3_AUDIO_SAMPLE_RATE_HZ: u32 = 16_000;
/// Canonical `LFM3-Audio` FFT length (`400`).
pub const LFM3_AUDIO_N_FFT: usize = 400;
/// Canonical `LFM3-Audio` Hann window length (`400`).
pub const LFM3_AUDIO_WIN_LEN: usize = 400;
/// Canonical `LFM3-Audio` hop length (`160`).
pub const LFM3_AUDIO_HOP_LEN: usize = 160;
/// Canonical `LFM3-Audio` Mel filterbank bin count (`128`).
pub const LFM3_AUDIO_DEFAULT_MEL_BINS: usize = 128;
/// Default `LFM3-Audio` causal attention window size (`32`).
pub const LFM3_AUDIO_DEFAULT_WINDOW: usize = 32;
/// Default `LFM3-Audio` `RMSNorm` epsilon (`1e-5`).
pub const LFM3_AUDIO_DEFAULT_EPS: f32 = 1e-5;
/// Default `LFM3-Audio` 1D `NeoX` `RoPE` base frequency (`1_000_000.0`).
pub const LFM3_AUDIO_DEFAULT_ROPE_THETA: f32 = 1_000_000.0;

const LFM3_AUDIO_MEL_FLOOR: f32 = 1e-12;
const LFM3_AUDIO_STFT_PREPEND_ZEROS: usize = 120;
const LFM3_AUDIO_STFT_SKIP_FRAMES: usize = 2;
const CONV_DOWNSAMPLE_K: usize = 3;
const CONV_DOWNSAMPLE_STRIDE: usize = 2;
const CONV_DOWNSAMPLE_PAD: usize = 1;
const SHORT_CONV1D_K: usize = 3;
const PROJECTOR_LN_EPS: f32 = 1e-5;

/// Strongly-typed configuration for [`Lfm3AudioEncoder`].
#[derive(Debug, Clone, PartialEq)]
pub struct Lfm3AudioConfig {
    /// Input Mel spectrogram bin count (`128`).
    pub num_mel_bins: usize,
    /// Downsampler Conv2d channel width (`256`).
    pub conv_channels: usize,
    /// Conformer/LFM2 hidden dimension (`768`).
    pub hidden_size: usize,
    /// SwiGLU intermediate dimension (`1792`).
    pub intermediate_size: usize,
    /// Number of hybrid causal audio layers (`17`).
    pub num_layers: usize,
    /// Number of query attention heads (`8`).
    pub num_heads: usize,
    /// Number of key/value attention heads (`4`).
    pub num_kv_heads: usize,
    /// Causal sliding attention window size (`32`).
    pub window_size: usize,
    /// Output LLM projection dimension (`2048`).
    pub projection_dim: usize,
    /// Encoder `RMSNorm` epsilon (`1e-5`).
    pub layer_norm_eps: f32,
    /// 1D `NeoX` `RoPE` theta (`1_000_000.0`).
    pub rope_theta: f32,
}

impl Lfm3AudioConfig {
    /// Validate structural dimensions.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if any parameter is invalid.
    pub fn validate(&self) -> Result<()> {
        if self.num_mel_bins == 0
            || !self.num_mel_bins.is_multiple_of(8)
            || self.conv_channels == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_layers == 0
            || self.num_heads == 0
            || self.num_kv_heads == 0
            || self.window_size == 0
            || self.projection_dim == 0
        {
            return Err(Error::Config(format!(
                "Invalid Lfm3AudioConfig dimensions: {self:?}"
            )));
        }
        if !self.hidden_size.is_multiple_of(self.num_heads)
            || !self.num_heads.is_multiple_of(self.num_kv_heads)
        {
            return Err(Error::Config(format!(
                "Invalid Lfm3Audio head config: hidden={}, heads={}, kv_heads={}",
                self.hidden_size, self.num_heads, self.num_kv_heads
            )));
        }
        Ok(())
    }

    /// Head dimension (`hidden_size / num_heads`).
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.hidden_size.div_euclid(if self.num_heads == 0 {
            1
        } else {
            self.num_heads
        })
    }
}

/// Token-mixing operator in a single [`Lfm3AudioLayer`].
#[derive(Debug, Clone)]
pub enum Lfm3AudioOperator {
    /// Causal gated short-convolution (`conv_pw1 -> b*x -> causal dw k=3 -> c*conv -> conv_pw2`).
    ShortConv1d {
        /// Pointwise projection `[d -> 3 * d]` split into `(b, c, x)`.
        pw1: Linear,
        /// Causal depthwise kernel `[d, 3]` (GGUF `[3, d]`).
        dw: Vec<f32>,
        /// Output projection `[d -> d]`.
        pw2: Linear,
    },
    /// Causal sliding-window GQA attention with QK-RMSNorm and 1D `NeoX` RoPE.
    Attention {
        /// Query projection `[d -> d]`.
        q_proj: Linear,
        /// Key projection `[d -> kv_dim]`.
        k_proj: Linear,
        /// Value projection `[d -> kv_dim]`.
        v_proj: Linear,
        /// Output projection `[d -> d]`.
        o_proj: Linear,
        /// Query head `RMSNorm` `[head_dim]`.
        q_norm: Vec<f32>,
        /// Key head `RMSNorm` `[head_dim]`.
        k_norm: Vec<f32>,
    },
}

/// Single hybrid layer in [`Lfm3AudioEncoder`].
#[derive(Debug, Clone)]
pub struct Lfm3AudioLayer {
    /// Pre-operator `RMSNorm` `[hidden_size]`.
    pub ln1: Vec<f32>,
    /// Either causal short-conv or causal sliding-window GQA.
    pub operator: Lfm3AudioOperator,
    /// Pre-FFN `RMSNorm` `[hidden_size]`.
    pub ln2: Vec<f32>,
    /// SwiGLU feed-forward network.
    pub mlp: Lfm3SwiGluMlp,
}

/// Encoded output from [`Lfm3AudioEncoder`].
#[derive(Debug, Clone, PartialEq)]
pub struct Lfm3EncodedAudio {
    /// Row-major audio embeddings `[num_tokens, projection_dim]`.
    pub embeddings: Vec<f32>,
    /// Number of emitted audio tokens (`8x` temporal downsampling of Mel frames).
    pub num_tokens: usize,
    /// Number of Mel frames extracted from input audio.
    pub num_mel_frames: usize,
    /// Output projection dimension (`2048`).
    pub projection_dim: usize,
}

/// Authentic pure-Rust `LFM3-Audio` (`lfm3a`) Encoder + MLP Projector.
#[derive(Debug, Clone)]
pub struct Lfm3AudioEncoder {
    config: Lfm3AudioConfig,
    /// `a.conv1d.0`: dense `Conv2d(1 -> C, 3x3, s=2, p=1)` (`[C, 1, 3 (kf), 3 (kt)]`) + bias.
    ds0_w: Vec<f32>,
    ds0_b: Vec<f32>,
    /// `a.conv1d.2`: depthwise `Conv2d(C, 3x3, s=2, p=1)` (`[C, 3 (kf), 3 (kt)]`) + bias.
    ds1_dw_w: Vec<f32>,
    ds1_dw_b: Vec<f32>,
    /// `a.conv1d.3`: pointwise `1x1 Conv2d(C -> C)` (`[C, C]`) + bias.
    ds1_pw: Linear,
    /// `a.conv1d.5`: depthwise `Conv2d(C, 3x3, s=2, p=1)` (`[C, 3 (kf), 3 (kt)]`) + bias.
    ds2_dw_w: Vec<f32>,
    ds2_dw_b: Vec<f32>,
    /// `a.conv1d.6`: pointwise `1x1 Conv2d(C -> C)` (`[C, C]`) + bias.
    ds2_pw: Linear,
    /// `a.pre_encode.out`: `[C * (n_mel / 8) -> hidden_size]` (with bias).
    pre_encode_out: Linear,
    /// 17 causal hybrid LFM2 layers.
    layers: Vec<Lfm3AudioLayer>,
    /// `a.post_ln.weight` (`RMSNorm`).
    post_ln: Vec<f32>,
    /// Projector `LayerNorm` (`mm.a.mlp.0.{weight,bias}`).
    proj_ln_w: Vec<f32>,
    proj_ln_b: Vec<f32>,
    /// Projector first linear (`mm.a.mlp.1`, `[hidden_size -> projection_dim]`).
    proj_fc1: Linear,
    /// Projector second linear (`mm.a.mlp.3`, `[projection_dim -> projection_dim]`).
    proj_fc2: Linear,
    /// Precomputed 128-bin Slaney area-normalized Mel filterbank (`[128, 201]`).
    mel_filters: Vec<f32>,
}

impl Lfm3AudioEncoder {
    /// Borrow [`Lfm3AudioConfig`].
    #[must_use]
    pub const fn config(&self) -> &Lfm3AudioConfig {
        &self.config
    }

    /// Compute `LFM3-Audio` 128-bin normalized log10-Mel spectrogram `[num_frames, 128]` from
    /// `16 kHz` mono PCM samples matching `mtmd_audio_preprocessor_lfm3a`.
    ///
    /// # Errors
    /// Returns [`Error`] if PCM is empty or STFT fails.
    pub fn extract_log_mel_16khz(&self, pcm_16k: &[f32]) -> Result<(Vec<f32>, usize)> {
        if pcm_16k.is_empty() {
            return Err(Error::InvalidArgument(
                "Lfm3Audio input PCM cannot be empty".to_owned(),
            ));
        }
        let win = LFM3_AUDIO_WIN_LEN;
        let hop = LFM3_AUDIO_HOP_LEN;
        let n_padded = if pcm_16k.len() <= win {
            win
        } else {
            let rem = pcm_16k.len().saturating_sub(win).rem_euclid(hop);
            let add = if rem == 0 { 0 } else { hop.saturating_sub(rem) };
            pcm_16k.len().saturating_add(add)
        };
        let mut padded = Vec::with_capacity(n_padded);
        padded.extend_from_slice(pcm_16k);
        padded.resize(n_padded, 0.0_f32);
        let num_frames = n_padded
            .saturating_sub(win)
            .div_euclid(hop)
            .saturating_add(1);
        let mags = compute_stft_magnitudes_rustfft(
            &padded,
            LFM3_AUDIO_N_FFT,
            hop,
            win,
            LFM3_AUDIO_STFT_PREPEND_ZEROS,
            LFM3_AUDIO_STFT_SKIP_FRAMES,
            num_frames,
        )?;
        let n_bins = LFM3_AUDIO_N_FFT.div_euclid(2).saturating_add(1);
        let n_mels = self.config.num_mel_bins;
        let mut mel = vec![0.0_f32; num_frames.saturating_mul(n_mels)];
        let mut power = vec![0.0_f32; n_bins];
        for (f_idx, mel_row) in mel.chunks_exact_mut(n_mels).enumerate() {
            let mag_row = mags
                .get(f_idx.saturating_mul(n_bins)..f_idx.saturating_add(1).saturating_mul(n_bins))
                .ok_or_else(|| Error::InvalidShape("Lfm3Audio STFT mag OOB".to_owned()))?;
            for (p_slot, &m_val) in power.iter_mut().zip(mag_row.iter()) {
                *p_slot = m_val * m_val;
            }
            for (m, dst) in mel_row.iter_mut().enumerate() {
                let flt_row = self
                    .mel_filters
                    .get(m.saturating_mul(n_bins)..m.saturating_add(1).saturating_mul(n_bins))
                    .ok_or_else(|| Error::InvalidShape("Lfm3Audio mel filter OOB".to_owned()))?;
                let energy = vec_dot_f32_cpu(&power, flt_row);
                let log10_v = energy.max(LFM3_AUDIO_MEL_FLOOR).log10();
                *dst = (log10_v + 4.0_f32) * 0.25_f32;
            }
        }
        Ok((mel, num_frames))
    }

    /// Decode raw audio container bytes (`WAV`/`FLAC`/`MP3`/`OGG`/`M4A`/`PCM16`) and encode into
    /// `[num_tokens, projection_dim]` `LFM3-Omni` audio embeddings.
    ///
    /// # Errors
    /// Returns [`Error`] on malformed audio or shape mismatch.
    pub fn encode_audio_bytes(&self, raw_bytes: &[u8]) -> Result<Lfm3EncodedAudio> {
        let pcm_16k = decode_audio_to_16khz_mono_checked(raw_bytes)?;
        self.encode_pcm_16khz(&pcm_16k)
    }

    /// Encode `16 kHz` mono PCM samples into `LFM3-Omni` audio embeddings.
    ///
    /// # Errors
    /// Returns [`Error`] if PCM is empty or encoding fails.
    pub fn encode_pcm_16khz(&self, pcm_16k: &[f32]) -> Result<Lfm3EncodedAudio> {
        let (mel, num_mel_frames) = self.extract_log_mel_16khz(pcm_16k)?;
        self.encode_mel_frames(&mel, num_mel_frames)
    }

    /// Encode precomputed `[num_mel_frames, 128]` normalized Mel frames into `[num_tokens, projection_dim]`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if dimensions mismatch.
    pub fn encode_mel_frames(
        &self,
        mel: &[f32],
        num_mel_frames: usize,
    ) -> Result<Lfm3EncodedAudio> {
        let n_mels = self.config.num_mel_bins;
        if num_mel_frames == 0 || mel.len() != num_mel_frames.saturating_mul(n_mels) {
            return Err(Error::InvalidShape(format!(
                "Lfm3Audio mel len {} != num_mel_frames ({num_mel_frames}) * n_mels ({n_mels})",
                mel.len()
            )));
        }

        // Convert `[T, F]` into channel-first `[C=1, F, T]` matching GGML `[ne0=T, ne1=F, ne2=C]`.
        let mut x0 = vec![0.0_f32; num_mel_frames.saturating_mul(n_mels)];
        for t in 0..num_mel_frames {
            for f in 0..n_mels {
                let src_v = mel
                    .get(t.saturating_mul(n_mels).saturating_add(f))
                    .copied()
                    .ok_or_else(|| Error::InvalidShape("Lfm3Audio mel transpose OOB".to_owned()))?;
                if let Some(slot) = x0.get_mut(f.saturating_mul(num_mel_frames).saturating_add(t)) {
                    *slot = src_v;
                }
            }
        }

        let c_ch = self.config.conv_channels;
        // Stage 0: dense Conv2d(1 -> C, k=3x3, s=2, p=1) + SiLU
        let (mut cur, t1, f1) = conv2d_dense_cft(
            &x0,
            (1, n_mels, num_mel_frames),
            &self.ds0_w,
            &self.ds0_b,
            c_ch,
        )?;
        for v in &mut cur {
            *v = silu_f32(*v);
        }

        // Stage 1: depthwise Conv2d(C, 3x3, s=2, p=1) -> pointwise 1x1(C->C) + SiLU
        let (dw1, t2, f2) = conv2d_dw_cft(&cur, (c_ch, f1, t1), &self.ds1_dw_w, &self.ds1_dw_b)?;
        let mut cur = conv2d_pw1x1_cft(&dw1, (c_ch, f2, t2), &self.ds1_pw)?;
        for v in &mut cur {
            *v = silu_f32(*v);
        }

        // Stage 2: depthwise Conv2d(C, 3x3, s=2, p=1) -> pointwise 1x1(C->C) + SiLU
        let (dw2, t3, f3) = conv2d_dw_cft(&cur, (c_ch, f2, t2), &self.ds2_dw_w, &self.ds2_dw_b)?;
        let mut cur = conv2d_pw1x1_cft(&dw2, (c_ch, f3, t3), &self.ds2_pw)?;
        for v in &mut cur {
            *v = silu_f32(*v);
        }

        // Transpose `[C, F3, T3]` -> `[T3, C * F3]` where feature index is `c * F3 + f`
        let feat_dim = c_ch.saturating_mul(f3);
        let mut pre_in = vec![0.0_f32; t3.saturating_mul(feat_dim)];
        for c in 0..c_ch {
            for f in 0..f3 {
                let feat_idx = c.saturating_mul(f3).saturating_add(f);
                let src_base = feat_idx.saturating_mul(t3);
                for t in 0..t3 {
                    let val = cur
                        .get(src_base.saturating_add(t))
                        .copied()
                        .ok_or_else(|| {
                            Error::InvalidShape("Lfm3Audio pre_encode src OOB".to_owned())
                        })?;
                    if let Some(slot) =
                        pre_in.get_mut(t.saturating_mul(feat_dim).saturating_add(feat_idx))
                    {
                        *slot = val;
                    }
                }
            }
        }

        let d = self.config.hidden_size;
        let eps = self.config.layer_norm_eps;
        let mut hidden = vec![0.0_f32; t3.saturating_mul(d)];
        linear_rows_simd(&self.pre_encode_out, &pre_in, t3, &mut hidden)?;

        // 17 causal hybrid LFM2 blocks
        let (rope_cos, rope_sin) = self.build_1d_rope(t3);
        let mut scratch = Lfm3AudioScratch::new(
            t3,
            d,
            self.config
                .num_kv_heads
                .saturating_mul(self.config.head_dim()),
            self.config.intermediate_size,
            self.config.window_size,
        );
        for layer in &self.layers {
            self.run_layer(layer, &mut hidden, t3, &rope_cos, &rope_sin, &mut scratch)?;
        }

        // a.post_ln (RMSNorm) -> mm.a.mlp.0 (LayerNorm) -> mm.a.mlp.1 -> GELU(erf) -> mm.a.mlp.3
        let mut post_normed = vec![0.0_f32; t3.saturating_mul(d)];
        rmsnorm_rows_f32(&hidden, Some(&self.post_ln), eps, t3, d, &mut post_normed)?;
        let mut proj_ln = vec![0.0_f32; t3.saturating_mul(d)];
        layernorm_rows_f32(
            &post_normed,
            &self.proj_ln_w,
            Some(&self.proj_ln_b),
            PROJECTOR_LN_EPS,
            t3,
            &mut proj_ln,
        )?;
        let mut mid = vec![0.0_f32; t3.saturating_mul(self.proj_fc1.out_features)];
        linear_rows_simd(&self.proj_fc1, &proj_ln, t3, &mut mid)?;
        for v in &mut mid {
            *v = gelu_erf_f32(*v);
        }
        let mut embeddings = vec![0.0_f32; t3.saturating_mul(self.config.projection_dim)];
        linear_rows_simd(&self.proj_fc2, &mid, t3, &mut embeddings)?;

        Ok(Lfm3EncodedAudio {
            embeddings,
            num_tokens: t3,
            num_mel_frames,
            projection_dim: self.config.projection_dim,
        })
    }

    fn build_1d_rope(&self, seq_len: usize) -> (Vec<f32>, Vec<f32>) {
        let head_dim = self.config.head_dim();
        let half_dim = head_dim.div_euclid(2);
        let head_dim_f = usize_to_f32_clamped(head_dim);
        let inv_freq: Vec<f32> = (0..half_dim)
            .map(|i| {
                let exp = usize_to_f32_clamped(i.saturating_mul(2)) / head_dim_f;
                1.0_f32 / self.config.rope_theta.powf(exp)
            })
            .collect();
        let mut cos_tbl = Vec::with_capacity(seq_len.saturating_mul(half_dim));
        let mut sin_tbl = Vec::with_capacity(seq_len.saturating_mul(half_dim));
        for pos in 0..seq_len {
            let pf = usize_to_f32_clamped(pos);
            for &inv_f in &inv_freq {
                let ang = pf * inv_f;
                cos_tbl.push(ang.cos());
                sin_tbl.push(ang.sin());
            }
        }
        (cos_tbl, sin_tbl)
    }

    fn run_layer(
        &self,
        layer: &Lfm3AudioLayer,
        hidden: &mut [f32],
        seq_len: usize,
        rope_cos: &[f32],
        rope_sin: &[f32],
        scratch: &mut Lfm3AudioScratch,
    ) -> Result<()> {
        let d = self.config.hidden_size;
        let eps = self.config.layer_norm_eps;

        rmsnorm_rows_f32(
            hidden,
            Some(&layer.ln1),
            eps,
            seq_len,
            d,
            &mut scratch.norm_buf,
        )?;
        match &layer.operator {
            Lfm3AudioOperator::ShortConv1d { pw1, dw, pw2 } => {
                run_lfm3_causal_short_conv1d(pw1, dw, pw2, seq_len, d, scratch)?;
            }
            Lfm3AudioOperator::Attention {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
            } => {
                self.run_causal_window_gqa(
                    (q_proj, k_proj, v_proj, o_proj),
                    (q_norm, k_norm),
                    seq_len,
                    rope_cos,
                    rope_sin,
                    scratch,
                )?;
            }
        }
        for (h_val, &op_val) in hidden.iter_mut().zip(scratch.op_out.iter()) {
            *h_val += op_val;
        }

        rmsnorm_rows_f32(
            hidden,
            Some(&layer.ln2),
            eps,
            seq_len,
            d,
            &mut scratch.norm_buf,
        )?;
        layer.mlp.forward_rows(
            &scratch.norm_buf,
            seq_len,
            &mut scratch.mlp_gate,
            &mut scratch.mlp_up,
            &mut scratch.op_out,
        )?;
        for (h_val, &m_val) in hidden.iter_mut().zip(scratch.op_out.iter()) {
            *h_val += m_val;
        }
        Ok(())
    }

    fn run_causal_window_gqa(
        &self,
        projs: (&Linear, &Linear, &Linear, &Linear),
        qk_norms: (&[f32], &[f32]),
        seq_len: usize,
        rope_cos: &[f32],
        rope_sin: &[f32],
        scratch: &mut Lfm3AudioScratch,
    ) -> Result<()> {
        let (q_proj, k_proj, v_proj, o_proj) = projs;
        let (q_norm, k_norm) = qk_norms;
        let d = self.config.hidden_size;
        let n_heads = self.config.num_heads;
        let n_kv = self.config.num_kv_heads;
        let kv_group = n_heads.div_euclid(n_kv.max(1)).max(1);
        let head_dim = self.config.head_dim();
        let half_dim = head_dim.div_euclid(2);
        let kv_stride = n_kv.saturating_mul(head_dim);
        let eps = self.config.layer_norm_eps;
        let window = self.config.window_size;

        linear_rows_simd(q_proj, &scratch.norm_buf, seq_len, &mut scratch.q)?;
        linear_rows_simd(k_proj, &scratch.norm_buf, seq_len, &mut scratch.k)?;
        linear_rows_simd(v_proj, &scratch.norm_buf, seq_len, &mut scratch.v)?;

        for t in 0..seq_len {
            let rope_off = t.saturating_mul(half_dim);
            let (Some(cos_t), Some(sin_t)) = (
                rope_cos.get(rope_off..rope_off.saturating_add(half_dim)),
                rope_sin.get(rope_off..rope_off.saturating_add(half_dim)),
            ) else {
                return Err(Error::InvalidShape("Lfm3Audio RoPE OOB".to_owned()));
            };
            for h in 0..n_heads {
                let off = t
                    .saturating_mul(d)
                    .saturating_add(h.saturating_mul(head_dim));
                if let Some(qh) = scratch.q.get_mut(off..off.saturating_add(head_dim)) {
                    rmsnorm_slice_inplace(qh, Some(q_norm), eps);
                    apply_rope_neox_slice(qh, cos_t, sin_t);
                }
            }
            for kh_idx in 0..n_kv {
                let off = t
                    .saturating_mul(kv_stride)
                    .saturating_add(kh_idx.saturating_mul(head_dim));
                if let Some(kh) = scratch.k.get_mut(off..off.saturating_add(head_dim)) {
                    rmsnorm_slice_inplace(kh, Some(k_norm), eps);
                    apply_rope_neox_slice(kh, cos_t, sin_t);
                }
            }
        }

        let scale = 1.0_f32 / usize_to_f32_clamped(head_dim).sqrt();
        scratch.attn_out.fill(0.0_f32);
        for h in 0..n_heads {
            let kvh = h.div_euclid(kv_group);
            let qh_off = h.saturating_mul(head_dim);
            let kvh_off = kvh.saturating_mul(head_dim);
            for qi in 0..seq_len {
                let q_start = qi.saturating_mul(d).saturating_add(qh_off);
                let q_vec = scratch
                    .q
                    .get(q_start..q_start.saturating_add(head_dim))
                    .ok_or_else(|| Error::InvalidShape("Lfm3Audio Q OOB".to_owned()))?;
                let k_start_idx = qi.saturating_sub(window.saturating_sub(1));
                let k_count = qi.saturating_sub(k_start_idx).saturating_add(1);
                for offset in 0..k_count {
                    let ki = k_start_idx.saturating_add(offset);
                    let k_off = ki.saturating_mul(kv_stride).saturating_add(kvh_off);
                    let k_vec = scratch
                        .k
                        .get(k_off..k_off.saturating_add(head_dim))
                        .ok_or_else(|| Error::InvalidShape("Lfm3Audio K OOB".to_owned()))?;
                    if let Some(slot) = scratch.scores.get_mut(offset) {
                        *slot = vec_dot_f32_cpu(q_vec, k_vec) * scale;
                    }
                }
                let active_scores = scratch
                    .scores
                    .get_mut(..k_count)
                    .ok_or_else(|| Error::InvalidShape("Lfm3Audio scores OOB".to_owned()))?;
                softmax_inplace_f32(active_scores);
                let out_start = qi.saturating_mul(d).saturating_add(qh_off);
                let out_head = scratch
                    .attn_out
                    .get_mut(out_start..out_start.saturating_add(head_dim))
                    .ok_or_else(|| Error::InvalidShape("Lfm3Audio attn_out OOB".to_owned()))?;
                for offset in 0..k_count {
                    let prob = scratch.scores.get(offset).copied().unwrap_or(0.0_f32);
                    let ki = k_start_idx.saturating_add(offset);
                    let v_off = ki.saturating_mul(kv_stride).saturating_add(kvh_off);
                    let v_vec = scratch
                        .v
                        .get(v_off..v_off.saturating_add(head_dim))
                        .ok_or_else(|| Error::InvalidShape("Lfm3Audio V OOB".to_owned()))?;
                    for (dst_elem, &v_val) in out_head.iter_mut().zip(v_vec.iter()) {
                        *dst_elem = prob.mul_add(v_val, *dst_elem);
                    }
                }
            }
        }
        linear_rows_simd(o_proj, &scratch.attn_out, seq_len, &mut scratch.op_out)
    }
}

fn run_lfm3_causal_short_conv1d(
    pw1: &Linear,
    dw: &[f32],
    pw2: &Linear,
    seq_len: usize,
    d: usize,
    scratch: &mut Lfm3AudioScratch,
) -> Result<()> {
    linear_rows_simd(pw1, &scratch.norm_buf, seq_len, &mut scratch.conv_bcx)?;
    for t in 0..seq_len {
        let base = t.saturating_mul(d.saturating_mul(3));
        let dst_off = t.saturating_mul(d);
        let (Some(b_slice), Some(x_slice), Some(bx_dst)) = (
            scratch.conv_bcx.get(base..base.saturating_add(d)),
            scratch.conv_bcx.get(
                base.saturating_add(d.saturating_mul(2))..base.saturating_add(d.saturating_mul(3)),
            ),
            scratch.conv_bx.get_mut(dst_off..dst_off.saturating_add(d)),
        ) else {
            return Err(Error::InvalidShape(
                "Lfm3Audio short_conv1d split OOB".to_owned(),
            ));
        };
        for ((dst, &b), &x) in bx_dst.iter_mut().zip(b_slice.iter()).zip(x_slice.iter()) {
            *dst = b * x;
        }
    }

    let left_pad = SHORT_CONV1D_K.saturating_sub(1);
    scratch.conv_mid.fill(0.0_f32);
    for t in 0..seq_len {
        let dst_row = scratch
            .conv_mid
            .get_mut(t.saturating_mul(d)..t.saturating_add(1).saturating_mul(d))
            .ok_or_else(|| Error::InvalidShape("Lfm3Audio conv_mid OOB".to_owned()))?;
        for ki in 0..SHORT_CONV1D_K {
            if let Some(src_t) = t.saturating_add(ki).checked_sub(left_pad)
                && src_t < seq_len
            {
                let src_row = scratch
                    .conv_bx
                    .get(src_t.saturating_mul(d)..src_t.saturating_add(1).saturating_mul(d))
                    .ok_or_else(|| Error::InvalidShape("Lfm3Audio conv_bx OOB".to_owned()))?;
                for (c, (dst, &sv)) in dst_row.iter_mut().zip(src_row.iter()).enumerate() {
                    let w = dw
                        .get(c.saturating_mul(SHORT_CONV1D_K).saturating_add(ki))
                        .copied()
                        .ok_or_else(|| Error::InvalidShape("Lfm3Audio dw weight OOB".to_owned()))?;
                    *dst = sv.mul_add(w, *dst);
                }
            }
        }
        let c_base = t.saturating_mul(d.saturating_mul(3)).saturating_add(d);
        let c_row = scratch
            .conv_bcx
            .get(c_base..c_base.saturating_add(d))
            .ok_or_else(|| Error::InvalidShape("Lfm3Audio c gate OOB".to_owned()))?;
        for (dst, &cv) in dst_row.iter_mut().zip(c_row.iter()) {
            *dst *= cv;
        }
    }
    linear_rows_simd(pw2, &scratch.conv_mid, seq_len, &mut scratch.op_out)
}

/// Dense `Conv2d(in_c -> out_c, k=3x3, s=2, p=1)` over `[in_c, in_f, in_t]` with GGUF weight
/// layout `[out_c, in_c, kf=3, kt=3]`.
fn conv2d_dense_cft(
    input: &[f32],
    (in_c, in_f, in_t): (usize, usize, usize),
    weight: &[f32],
    bias: &[f32],
    out_c: usize,
) -> Result<(Vec<f32>, usize, usize)> {
    let out_f = in_f
        .saturating_add(CONV_DOWNSAMPLE_PAD.saturating_mul(2))
        .saturating_sub(CONV_DOWNSAMPLE_K)
        .div_euclid(CONV_DOWNSAMPLE_STRIDE)
        .saturating_add(1);
    let out_t = in_t
        .saturating_add(CONV_DOWNSAMPLE_PAD.saturating_mul(2))
        .saturating_sub(CONV_DOWNSAMPLE_K)
        .div_euclid(CONV_DOWNSAMPLE_STRIDE)
        .saturating_add(1);
    let mut out = vec![0.0_f32; out_c.saturating_mul(out_f).saturating_mul(out_t)];
    for oc in 0..out_c {
        let b = bias.get(oc).copied().unwrap_or(0.0_f32);
        for of in 0..out_f {
            let f_base = of.saturating_mul(CONV_DOWNSAMPLE_STRIDE);
            for ot in 0..out_t {
                let t_base = ot.saturating_mul(CONV_DOWNSAMPLE_STRIDE);
                let mut acc = b;
                for ic in 0..in_c {
                    let w_base = oc.saturating_mul(in_c).saturating_add(ic).saturating_mul(9);
                    for kf in 0..CONV_DOWNSAMPLE_K {
                        let Some(src_f) =
                            f_base.saturating_add(kf).checked_sub(CONV_DOWNSAMPLE_PAD)
                        else {
                            continue;
                        };
                        if src_f >= in_f {
                            continue;
                        }
                        for kt in 0..CONV_DOWNSAMPLE_K {
                            let Some(src_t) =
                                t_base.saturating_add(kt).checked_sub(CONV_DOWNSAMPLE_PAD)
                            else {
                                continue;
                            };
                            if src_t >= in_t {
                                continue;
                            }
                            let x_idx = (ic.saturating_mul(in_f).saturating_add(src_f))
                                .saturating_mul(in_t)
                                .saturating_add(src_t);
                            let w_idx = w_base
                                .saturating_add(kf.saturating_mul(CONV_DOWNSAMPLE_K))
                                .saturating_add(kt);
                            let xv = input.get(x_idx).copied().ok_or_else(|| {
                                Error::InvalidShape("Lfm3Audio dense conv x OOB".to_owned())
                            })?;
                            let wv = weight.get(w_idx).copied().ok_or_else(|| {
                                Error::InvalidShape("Lfm3Audio dense conv w OOB".to_owned())
                            })?;
                            acc = xv.mul_add(wv, acc);
                        }
                    }
                }
                let out_idx = (oc.saturating_mul(out_f).saturating_add(of))
                    .saturating_mul(out_t)
                    .saturating_add(ot);
                if let Some(slot) = out.get_mut(out_idx) {
                    *slot = acc;
                }
            }
        }
    }
    Ok((out, out_t, out_f))
}

/// Depthwise `Conv2d(ch, k=3x3, s=2, p=1)` over `[ch, in_f, in_t]` with GGUF weight `[ch, kf=3, kt=3]`.
fn conv2d_dw_cft(
    input: &[f32],
    (ch, in_f, in_t): (usize, usize, usize),
    weight: &[f32],
    bias: &[f32],
) -> Result<(Vec<f32>, usize, usize)> {
    let out_f = in_f
        .saturating_add(CONV_DOWNSAMPLE_PAD.saturating_mul(2))
        .saturating_sub(CONV_DOWNSAMPLE_K)
        .div_euclid(CONV_DOWNSAMPLE_STRIDE)
        .saturating_add(1);
    let out_t = in_t
        .saturating_add(CONV_DOWNSAMPLE_PAD.saturating_mul(2))
        .saturating_sub(CONV_DOWNSAMPLE_K)
        .div_euclid(CONV_DOWNSAMPLE_STRIDE)
        .saturating_add(1);
    let mut out = vec![0.0_f32; ch.saturating_mul(out_f).saturating_mul(out_t)];
    for c in 0..ch {
        let b = bias.get(c).copied().unwrap_or(0.0_f32);
        let w_base = c.saturating_mul(9);
        for of in 0..out_f {
            let f_base = of.saturating_mul(CONV_DOWNSAMPLE_STRIDE);
            for ot in 0..out_t {
                let t_base = ot.saturating_mul(CONV_DOWNSAMPLE_STRIDE);
                let mut acc = b;
                for kf in 0..CONV_DOWNSAMPLE_K {
                    let Some(src_f) = f_base.saturating_add(kf).checked_sub(CONV_DOWNSAMPLE_PAD)
                    else {
                        continue;
                    };
                    if src_f >= in_f {
                        continue;
                    }
                    for kt in 0..CONV_DOWNSAMPLE_K {
                        let Some(src_t) =
                            t_base.saturating_add(kt).checked_sub(CONV_DOWNSAMPLE_PAD)
                        else {
                            continue;
                        };
                        if src_t >= in_t {
                            continue;
                        }
                        let x_idx = (c.saturating_mul(in_f).saturating_add(src_f))
                            .saturating_mul(in_t)
                            .saturating_add(src_t);
                        let w_idx = w_base
                            .saturating_add(kf.saturating_mul(CONV_DOWNSAMPLE_K))
                            .saturating_add(kt);
                        let xv = input.get(x_idx).copied().ok_or_else(|| {
                            Error::InvalidShape("Lfm3Audio dw conv x OOB".to_owned())
                        })?;
                        let wv = weight.get(w_idx).copied().ok_or_else(|| {
                            Error::InvalidShape("Lfm3Audio dw conv w OOB".to_owned())
                        })?;
                        acc = xv.mul_add(wv, acc);
                    }
                }
                let out_idx = (c.saturating_mul(out_f).saturating_add(of))
                    .saturating_mul(out_t)
                    .saturating_add(ot);
                if let Some(slot) = out.get_mut(out_idx) {
                    *slot = acc;
                }
            }
        }
    }
    Ok((out, out_t, out_f))
}

/// Pointwise `1x1 Conv2d(in_c -> out_c)` over `[in_c, f, t]` using SIMD linear rows.
fn conv2d_pw1x1_cft(
    input: &[f32],
    (in_c, f_len, t_len): (usize, usize, usize),
    pw: &Linear,
) -> Result<Vec<f32>> {
    let out_c = pw.out_features;
    let spatial = f_len.saturating_mul(t_len);
    let mut rows_in = vec![0.0_f32; spatial.saturating_mul(in_c)];
    for c in 0..in_c {
        let src_plane = c.saturating_mul(spatial);
        for s in 0..spatial {
            let val = input
                .get(src_plane.saturating_add(s))
                .copied()
                .ok_or_else(|| Error::InvalidShape("Lfm3Audio pw1x1 in OOB".to_owned()))?;
            if let Some(slot) = rows_in.get_mut(s.saturating_mul(in_c).saturating_add(c)) {
                *slot = val;
            }
        }
    }
    let mut rows_out = vec![0.0_f32; spatial.saturating_mul(out_c)];
    linear_rows_simd(pw, &rows_in, spatial, &mut rows_out)?;
    let mut out = vec![0.0_f32; out_c.saturating_mul(spatial)];
    for s in 0..spatial {
        let row_base = s.saturating_mul(out_c);
        for oc in 0..out_c {
            let val = rows_out
                .get(row_base.saturating_add(oc))
                .copied()
                .ok_or_else(|| Error::InvalidShape("Lfm3Audio pw1x1 out OOB".to_owned()))?;
            if let Some(slot) = out.get_mut(oc.saturating_mul(spatial).saturating_add(s)) {
                *slot = val;
            }
        }
    }
    Ok(out)
}

struct Lfm3AudioScratch {
    norm_buf: Vec<f32>,
    conv_bcx: Vec<f32>,
    conv_bx: Vec<f32>,
    conv_mid: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    op_out: Vec<f32>,
    mlp_gate: Vec<f32>,
    mlp_up: Vec<f32>,
    scores: Vec<f32>,
}

impl Lfm3AudioScratch {
    fn new(seq_len: usize, d: usize, kv_stride: usize, inter: usize, window: usize) -> Self {
        let td = seq_len.saturating_mul(d);
        Self {
            norm_buf: vec![0.0_f32; td],
            conv_bcx: vec![0.0_f32; td.saturating_mul(3)],
            conv_bx: vec![0.0_f32; td],
            conv_mid: vec![0.0_f32; td],
            q: vec![0.0_f32; td],
            k: vec![0.0_f32; seq_len.saturating_mul(kv_stride)],
            v: vec![0.0_f32; seq_len.saturating_mul(kv_stride)],
            attn_out: vec![0.0_f32; td],
            op_out: vec![0.0_f32; td],
            mlp_gate: vec![0.0_f32; seq_len.saturating_mul(inter)],
            mlp_up: vec![0.0_f32; seq_len.saturating_mul(inter)],
            scores: vec![0.0_f32; window.saturating_add(2)],
        }
    }
}

fn meta_usize_opt(store: &GgufMappedStore, key: &str) -> Option<usize> {
    match store.metadata().get(key) {
        Some(GgufMetadataValue::U32(v)) => match usize::try_from(*v) {
            Ok(n) => Some(n),
            Err(err) => {
                tracing::debug!(key, error = %err, "Lfm3Audio U32 metadata overflow");
                None
            }
        },
        Some(GgufMetadataValue::U64(v)) => match usize::try_from(*v) {
            Ok(n) => Some(n),
            Err(err) => {
                tracing::debug!(key, error = %err, "Lfm3Audio U64 metadata overflow");
                None
            }
        },
        Some(GgufMetadataValue::I32(v)) if *v >= 0 => match usize::try_from(*v) {
            Ok(n) => Some(n),
            Err(err) => {
                tracing::debug!(key, error = %err, "Lfm3Audio I32 metadata overflow");
                None
            }
        },
        _ => None,
    }
}

fn meta_f32_opt(store: &GgufMappedStore, key: &str) -> Option<f32> {
    match store.metadata().get(key) {
        Some(GgufMetadataValue::F32(v)) => Some(*v),
        _ => None,
    }
}

/// Load a complete [`Lfm3AudioEncoder`] from an `lfm3a` GGUF `mmproj` store.
///
/// # Errors
/// Returns [`Error`] if metadata or any required tensor is missing or mismatched.
pub fn load_lfm3_audio_from_gguf(store: &GgufMappedStore) -> Result<Lfm3AudioEncoder> {
    let num_mel_bins =
        meta_usize_opt(store, "clip.audio.num_mel_bins").unwrap_or(LFM3_AUDIO_DEFAULT_MEL_BINS);
    let hidden_size = meta_usize_opt(store, "clip.audio.embedding_length").ok_or_else(|| {
        Error::Config("Missing clip.audio.embedding_length in lfm3a mmproj".to_owned())
    })?;
    let intermediate_size =
        meta_usize_opt(store, "clip.audio.feed_forward_length").ok_or_else(|| {
            Error::Config("Missing clip.audio.feed_forward_length in lfm3a mmproj".to_owned())
        })?;
    let num_layers = meta_usize_opt(store, "clip.audio.block_count").ok_or_else(|| {
        Error::Config("Missing clip.audio.block_count in lfm3a mmproj".to_owned())
    })?;
    let num_heads = meta_usize_opt(store, "clip.audio.attention.head_count").ok_or_else(|| {
        Error::Config("Missing clip.audio.attention.head_count in lfm3a mmproj".to_owned())
    })?;
    let num_kv_heads =
        meta_usize_opt(store, "clip.audio.attention.head_count_kv").unwrap_or(num_heads);
    let window_size =
        meta_usize_opt(store, "clip.audio.window_size").unwrap_or(LFM3_AUDIO_DEFAULT_WINDOW);
    let projection_dim = meta_usize_opt(store, "clip.audio.projection_dim").ok_or_else(|| {
        Error::Config("Missing clip.audio.projection_dim in lfm3a mmproj".to_owned())
    })?;
    let layer_norm_eps = meta_f32_opt(store, "clip.audio.attention.layer_norm_epsilon")
        .unwrap_or(LFM3_AUDIO_DEFAULT_EPS);
    let ds0_desc = store
        .tensors()
        .get("a.conv1d.0.weight")
        .ok_or_else(|| Error::MissingTensor("a.conv1d.0.weight".to_owned()))?;
    let conv_channels_raw = ds0_desc
        .dimensions
        .get(3)
        .copied()
        .ok_or_else(|| Error::InvalidShape("a.conv1d.0.weight missing dim 3".to_owned()))?;
    let conv_channels = usize::try_from(conv_channels_raw)
        .map_err(|err| Error::InvalidShape(format!("a.conv1d.0.weight dim 3 overflow: {err}")))?;

    let config = Lfm3AudioConfig {
        num_mel_bins,
        conv_channels,
        hidden_size,
        intermediate_size,
        num_layers,
        num_heads,
        num_kv_heads,
        window_size,
        projection_dim,
        layer_norm_eps,
        rope_theta: LFM3_AUDIO_DEFAULT_ROPE_THETA,
    };
    config.validate()?;

    let ds0_w =
        load_gguf_tensor_f32_exact(store, "a.conv1d.0.weight", conv_channels.saturating_mul(9))?;
    let ds0_b = load_gguf_tensor_f32_exact(store, "a.conv1d.0.bias", conv_channels)?;
    let ds1_dw_w =
        load_gguf_tensor_f32_exact(store, "a.conv1d.2.weight", conv_channels.saturating_mul(9))?;
    let ds1_dw_b = load_gguf_tensor_f32_exact(store, "a.conv1d.2.bias", conv_channels)?;
    let ds1_pw = load_gguf_linear(store, "a.conv1d.3", conv_channels, conv_channels)?;
    let ds2_dw_w =
        load_gguf_tensor_f32_exact(store, "a.conv1d.5.weight", conv_channels.saturating_mul(9))?;
    let ds2_dw_b = load_gguf_tensor_f32_exact(store, "a.conv1d.5.bias", conv_channels)?;
    let ds2_pw = load_gguf_linear(store, "a.conv1d.6", conv_channels, conv_channels)?;

    let pre_in_dim = conv_channels.saturating_mul(num_mel_bins.div_euclid(8));
    let pre_encode_out = load_gguf_linear(store, "a.pre_encode.out", pre_in_dim, hidden_size)?;

    let d = hidden_size;
    let inter = intermediate_size;
    let head_dim = config.head_dim();
    let kv_dim = num_kv_heads.saturating_mul(head_dim);
    let mut layers = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let bp = format!("a.blk.{l}");
        let ln1 = load_gguf_tensor_f32_exact(store, &format!("{bp}.ln1.weight"), d)?;
        let ln2 = load_gguf_tensor_f32_exact(store, &format!("{bp}.ln2.weight"), d)?;
        let operator = if store
            .tensors()
            .contains_key(&format!("{bp}.conv_dw.weight"))
        {
            let pw1 = load_gguf_linear(store, &format!("{bp}.conv_pw1"), d, d.saturating_mul(3))?;
            let dw = load_gguf_tensor_f32_exact(
                store,
                &format!("{bp}.conv_dw.weight"),
                d.saturating_mul(SHORT_CONV1D_K),
            )?;
            let pw2 = load_gguf_linear(store, &format!("{bp}.conv_pw2"), d, d)?;
            Lfm3AudioOperator::ShortConv1d { pw1, dw, pw2 }
        } else {
            let q_proj = load_gguf_linear(store, &format!("{bp}.attn_q"), d, d)?;
            let k_proj = load_gguf_linear(store, &format!("{bp}.attn_k"), d, kv_dim)?;
            let v_proj = load_gguf_linear(store, &format!("{bp}.attn_v"), d, kv_dim)?;
            let o_proj = load_gguf_linear(store, &format!("{bp}.attn_out"), d, d)?;
            let q_norm =
                load_gguf_tensor_f32_exact(store, &format!("{bp}.attn_q_norm.weight"), head_dim)?;
            let k_norm =
                load_gguf_tensor_f32_exact(store, &format!("{bp}.attn_k_norm.weight"), head_dim)?;
            Lfm3AudioOperator::Attention {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
            }
        };
        let mlp = Lfm3SwiGluMlp {
            gate: load_gguf_linear(store, &format!("{bp}.ffn_gate"), d, inter)?,
            up: load_gguf_linear(store, &format!("{bp}.ffn_up"), d, inter)?,
            down: load_gguf_linear(store, &format!("{bp}.ffn_down"), inter, d)?,
        };
        layers.push(Lfm3AudioLayer {
            ln1,
            operator,
            ln2,
            mlp,
        });
    }

    let post_ln = load_gguf_tensor_f32_exact(store, "a.post_ln.weight", d)?;
    let proj_ln_w = load_gguf_tensor_f32_exact(store, "mm.a.mlp.0.weight", d)?;
    let proj_ln_b = load_gguf_tensor_f32_exact(store, "mm.a.mlp.0.bias", d)?;
    let proj_fc1 = load_gguf_linear(store, "mm.a.mlp.1", d, projection_dim)?;
    let proj_fc2 = load_gguf_linear(store, "mm.a.mlp.3", projection_dim, projection_dim)?;
    let mel_filters = build_native_mel_filterbank(
        num_mel_bins,
        LFM3_AUDIO_N_FFT,
        LFM3_AUDIO_SAMPLE_RATE_HZ,
        0.0,
        f64::from(LFM3_AUDIO_SAMPLE_RATE_HZ) * 0.5,
        NativeMelScale::SlaneyAreaNormalized,
    );

    Ok(Lfm3AudioEncoder {
        config,
        ds0_w,
        ds0_b,
        ds1_dw_w,
        ds1_dw_b,
        ds1_pw,
        ds2_dw_w,
        ds2_dw_b,
        ds2_pw,
        pre_encode_out,
        layers,
        post_ln,
        proj_ln_w,
        proj_ln_b,
        proj_fc1,
        proj_fc2,
        mel_filters,
    })
}
