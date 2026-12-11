//! `Mimi` 2-layer causal transformer and 3-stage `SEANet` transposed-convolution `24,000 Hz`
//! waveform decoder for `PocketTTS` (`kyutai/pocket-tts`).

use flm_common::{Error, Result};
use flm_safetensors::SafeTensors;

use crate::tensors::{load_tensor_as_f32, vec_dot_f32_cpu};

const MIMI_D_MODEL: usize = 512;
const MIMI_NUM_HEADS: usize = 8;
const MIMI_HEAD_DIM: usize = 64;
const MIMI_FFN_DIM: usize = 2048;
const MIMI_TFM_CONTEXT: usize = 250;
const MIMI_UPSAMPLE_STRIDE: usize = 16;
const MIMI_UPSAMPLE_KERNEL: usize = 32;
const MIMI_ROPE_THETA: f32 = 10_000.0;
const MIMI_LN_EPS: f32 = 1e-5;
const SEANET_STRIDES: [usize; 3] = [6, 5, 4];

const MAX_U16_F32: f32 = 65_535.0;

#[inline]
pub(super) fn usize_to_f32_lossless(val: usize) -> f32 {
    u16::try_from(val).map_or(MAX_U16_F32, f32::from)
}

#[inline]
fn elu(x: f32) -> f32 {
    if x >= 0.0 { x } else { x.exp_m1() }
}

#[inline]
pub(super) fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

#[inline]
pub(super) fn layer_norm(
    x: &[f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let inv_n = 1.0 / usize_to_f32_lossless(n);
    let mean = x.iter().copied().sum::<f32>() * inv_n;
    let var = x
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        * inv_n;
    let inv_std = 1.0 / (var + eps).sqrt();
    for (i, (&x_i, slot)) in x.iter().zip(out.iter_mut()).enumerate() {
        let norm = (x_i - mean) * inv_std;
        let w = weight.and_then(|ws| ws.get(i)).copied().unwrap_or(1.0);
        let b = bias.and_then(|bs| bs.get(i)).copied().unwrap_or(0.0);
        *slot = norm.mul_add(w, b);
    }
}

#[inline]
pub(super) fn apply_rope_normal_in_place(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    pos: usize,
    theta: f32,
) {
    let half = head_dim >> 1;
    let pos_f = usize_to_f32_lossless(pos);
    let head_dim_f = usize_to_f32_lossless(head_dim).max(1.0);
    for k in 0..half {
        let freq = 1.0 / theta.powf(usize_to_f32_lossless(2 * k) / head_dim_f);
        let angle = pos_f * freq;
        let (sin_a, cos_a) = angle.sin_cos();
        for h in 0..num_heads {
            let base = h * head_dim + 2 * k;
            if let Some([x0, x1, ..]) = vec.get_mut(base..) {
                let v0 = *x0;
                let v1 = *x1;
                *x0 = v0.mul_add(cos_a, -v1 * sin_a);
                *x1 = v0.mul_add(sin_a, v1 * cos_a);
            }
        }
    }
}

#[inline]
pub(super) fn linear_forward(
    weight: &[f32],
    bias: Option<&[f32]>,
    x: &[f32],
    out_dim: usize,
    in_dim: usize,
    out: &mut [f32],
) {
    if in_dim == 0 {
        return;
    }
    for (o, (slot, row)) in out
        .iter_mut()
        .take(out_dim)
        .zip(weight.chunks_exact(in_dim))
        .enumerate()
    {
        let b = bias.and_then(|bs| bs.get(o)).copied().unwrap_or(0.0);
        *slot = vec_dot_f32_cpu(row, x) + b;
    }
}

/// Transposes `Conv1d` weights from `[out_ch, in_ch, k_size]` to `[out_ch, k_size, in_ch]`
/// so `in_ch` is contiguous for SIMD `vec_dot_f32_cpu`.
fn transpose_conv1d_weights(w: &[f32], out_ch: usize, in_ch: usize, k_size: usize) -> Vec<f32> {
    if k_size <= 1 {
        return w.to_vec();
    }
    let mut out = vec![0.0_f32; out_ch * k_size * in_ch];
    for oc in 0..out_ch {
        for ic in 0..in_ch {
            for k in 0..k_size {
                if let (Some(&val), Some(dst)) = (
                    w.get((oc * in_ch + ic) * k_size + k),
                    out.get_mut((oc * k_size + k) * in_ch + ic),
                ) {
                    *dst = val;
                }
            }
        }
    }
    out
}

/// Transposes `ConvTranspose1d` weights from `[in_ch, out_ch, k_size]` to `[in_ch, k_size, out_ch]`
/// so `out_ch` is contiguous for stride-1 vectorizable scatter-add.
fn transpose_convtr1d_weights(w: &[f32], in_ch: usize, out_ch: usize, k_size: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; in_ch * k_size * out_ch];
    for ic in 0..in_ch {
        for oc in 0..out_ch {
            for k in 0..k_size {
                if let (Some(&val), Some(dst)) = (
                    w.get((ic * out_ch + oc) * k_size + k),
                    out.get_mut((ic * k_size + k) * out_ch + oc),
                ) {
                    *dst = val;
                }
            }
        }
    }
    out
}

/// One layer of `mimi.decoder_transformer.transformer.layers.{0..1}`.
#[derive(Debug, Clone)]
pub struct MimiDecoderTfmLayer {
    pub(super) norm1_w: Vec<f32>,
    pub(super) norm1_b: Vec<f32>,
    pub(super) in_proj_w: Vec<f32>,
    pub(super) out_proj_w: Vec<f32>,
    pub(super) ls1: Vec<f32>,
    pub(super) norm2_w: Vec<f32>,
    pub(super) norm2_b: Vec<f32>,
    pub(super) linear1_w: Vec<f32>,
    pub(super) linear2_w: Vec<f32>,
    pub(super) ls2: Vec<f32>,
}

impl MimiDecoderTfmLayer {
    /// Loads a single `MimiDecoderTfmLayer` at layer index `idx` from `st`.
    ///
    /// # Errors
    /// Returns [`Error`] if any required layer tensor is missing or malformed in `st`.
    pub fn load(st: &SafeTensors, idx: usize) -> Result<Self> {
        let p = format!("mimi.decoder_transformer.transformer.layers.{idx}");
        Ok(Self {
            norm1_w: load_tensor_as_f32(st, &format!("{p}.norm1.weight"))?,
            norm1_b: load_tensor_as_f32(st, &format!("{p}.norm1.bias"))?,
            in_proj_w: load_tensor_as_f32(st, &format!("{p}.self_attn.in_proj.weight"))?,
            out_proj_w: load_tensor_as_f32(st, &format!("{p}.self_attn.out_proj.weight"))?,
            ls1: load_tensor_as_f32(st, &format!("{p}.layer_scale_1.scale"))?,
            norm2_w: load_tensor_as_f32(st, &format!("{p}.norm2.weight"))?,
            norm2_b: load_tensor_as_f32(st, &format!("{p}.norm2.bias"))?,
            linear1_w: load_tensor_as_f32(st, &format!("{p}.linear1.weight"))?,
            linear2_w: load_tensor_as_f32(st, &format!("{p}.linear2.weight"))?,
            ls2: load_tensor_as_f32(st, &format!("{p}.layer_scale_2.scale"))?,
        })
    }

    /// Runs banded causal self-attention (`context = 250`) + `LayerScale` + GELU FFN over `[n_frames, 512]`.
    pub fn forward(&self, x: &mut [f32], n_frames: usize) {
        let d = MIMI_D_MODEL;
        let mut q_all = vec![0.0_f32; n_frames * d];
        let mut k_all = vec![0.0_f32; n_frames * d];
        let mut v_all = vec![0.0_f32; n_frames * d];
        let mut norm_buf = vec![0.0_f32; d];
        let mut qkv_buf = vec![0.0_f32; 3 * d];

        for t in 0..n_frames {
            let Some(row) = x.get(t * d..(t + 1) * d) else {
                continue;
            };
            layer_norm(
                row,
                Some(&self.norm1_w),
                Some(&self.norm1_b),
                MIMI_LN_EPS,
                &mut norm_buf,
            );
            linear_forward(&self.in_proj_w, None, &norm_buf, 3 * d, d, &mut qkv_buf);
            if let (Some(q_slice), Some(q_src)) =
                (q_all.get_mut(t * d..(t + 1) * d), qkv_buf.get(0..d))
            {
                q_slice.copy_from_slice(q_src);
                apply_rope_normal_in_place(
                    q_slice,
                    MIMI_NUM_HEADS,
                    MIMI_HEAD_DIM,
                    t,
                    MIMI_ROPE_THETA,
                );
            }
            if let (Some(k_slice), Some(k_src)) =
                (k_all.get_mut(t * d..(t + 1) * d), qkv_buf.get(d..2 * d))
            {
                k_slice.copy_from_slice(k_src);
                apply_rope_normal_in_place(
                    k_slice,
                    MIMI_NUM_HEADS,
                    MIMI_HEAD_DIM,
                    t,
                    MIMI_ROPE_THETA,
                );
            }
            if let (Some(v_slice), Some(v_src)) =
                (v_all.get_mut(t * d..(t + 1) * d), qkv_buf.get(2 * d..3 * d))
            {
                v_slice.copy_from_slice(v_src);
            }
        }

        let scale = 1.0 / usize_to_f32_lossless(MIMI_HEAD_DIM).sqrt();
        let mut ctx = vec![0.0_f32; d];
        let mut attn_out = vec![0.0_f32; d];
        let mut ffn_mid = vec![0.0_f32; MIMI_FFN_DIM];
        let mut ffn_out = vec![0.0_f32; d];
        let mut scores = Vec::with_capacity(MIMI_TFM_CONTEXT);

        for t in 0..n_frames {
            let k_start = t.saturating_sub(MIMI_TFM_CONTEXT - 1);
            let win_len = t - k_start + 1;
            ctx.fill(0.0);
            for h in 0..MIMI_NUM_HEADS {
                let h_off = h * MIMI_HEAD_DIM;
                let Some(q_h) = q_all.get(t * d + h_off..t * d + h_off + MIMI_HEAD_DIM) else {
                    continue;
                };
                scores.clear();
                let mut max_s = f32::NEG_INFINITY;
                for tau in k_start..=t {
                    if let Some(k_h) = k_all.get(tau * d + h_off..tau * d + h_off + MIMI_HEAD_DIM) {
                        let s = vec_dot_f32_cpu(q_h, k_h) * scale;
                        if s > max_s {
                            max_s = s;
                        }
                        scores.push(s);
                    }
                }
                let mut sum_exp = 0.0_f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_exp += *s;
                }
                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                let Some(ctx_h) = ctx.get_mut(h_off..h_off + MIMI_HEAD_DIM) else {
                    continue;
                };
                for (w_idx, &prob) in scores.iter().take(win_len).enumerate() {
                    let tau = k_start + w_idx;
                    let w = prob * inv_sum;
                    if let Some(v_h) = v_all.get(tau * d + h_off..tau * d + h_off + MIMI_HEAD_DIM) {
                        for (c_val, &v_val) in ctx_h.iter_mut().zip(v_h.iter()) {
                            *c_val = w.mul_add(v_val, *c_val);
                        }
                    }
                }
            }
            linear_forward(&self.out_proj_w, None, &ctx, d, d, &mut attn_out);
            let Some(x_row) = x.get_mut(t * d..(t + 1) * d) else {
                continue;
            };
            for ((x_val, &a_val), &ls_val) in
                x_row.iter_mut().zip(attn_out.iter()).zip(self.ls1.iter())
            {
                *x_val = a_val.mul_add(ls_val, *x_val);
            }
            layer_norm(
                x_row,
                Some(&self.norm2_w),
                Some(&self.norm2_b),
                MIMI_LN_EPS,
                &mut norm_buf,
            );
            linear_forward(
                &self.linear1_w,
                None,
                &norm_buf,
                MIMI_FFN_DIM,
                d,
                &mut ffn_mid,
            );
            for v in &mut ffn_mid {
                *v = gelu_exact(*v);
            }
            linear_forward(
                &self.linear2_w,
                None,
                &ffn_mid,
                d,
                MIMI_FFN_DIM,
                &mut ffn_out,
            );
            for ((x_val, &f_val), &ls_val) in
                x_row.iter_mut().zip(ffn_out.iter()).zip(self.ls2.iter())
            {
                *x_val = f_val.mul_add(ls_val, *x_val);
            }
        }
    }
}

/// One stage of `mimi.decoder.model` (`convtr` upsampler + residual dilated `Conv1d` unit).
#[derive(Debug, Clone)]
pub struct SeanetStage {
    pub(crate) in_ch: usize,
    pub(crate) out_ch: usize,
    pub(crate) mid_ch: usize,
    pub(crate) convtr_k: usize,
    pub(crate) stride: usize,
    /// Pre-transposed `[in_ch, convtr_k, out_ch]` weights.
    pub(crate) convtr_w: Vec<f32>,
    pub(crate) convtr_b: Vec<f32>,
    /// Pre-transposed `[mid_ch, 3, out_ch]` weights.
    pub(crate) res1_w: Vec<f32>,
    pub(crate) res1_b: Vec<f32>,
    pub(crate) res2_w: Vec<f32>,
    pub(crate) res2_b: Vec<f32>,
}

/// Complete `Mimi` decoder (`quantizer.output_proj` + depthwise `upsample` + 2-layer transformer + 3-stage `SEANet`).
#[derive(Debug, Clone)]
pub struct MimiWaveDecoder {
    pub(crate) emb_mean: Vec<f32>,
    pub(crate) emb_std: Vec<f32>,
    pub(crate) quant_out_w: Vec<f32>,
    pub(crate) upsample_w: Vec<f32>,
    pub(crate) tfm_layers: Vec<MimiDecoderTfmLayer>,
    /// Pre-transposed `[in_ch, 7, in_ch]` (`[512, 7, 512]` in stock `Mimi`) weights.
    pub(crate) conv_in_w: Vec<f32>,
    pub(crate) conv_in_b: Vec<f32>,
    pub(crate) stages: Vec<SeanetStage>,
    /// Pre-transposed `[1, 3, last_out_ch]` (`[1, 3, 64]` in stock `Mimi`) weights.
    pub(crate) conv_out_w: Vec<f32>,
    pub(crate) conv_out_b: Vec<f32>,
}

impl MimiWaveDecoder {
    /// Loads the `MimiWaveDecoder` weights from `st`.
    ///
    /// # Errors
    /// Returns [`Error`] if any required decoder weight tensor is missing or malformed in `st`.
    pub fn load(st: &SafeTensors) -> Result<Self> {
        let emb_mean = load_tensor_as_f32(st, "flow_lm.emb_mean")?;
        let emb_std = load_tensor_as_f32(st, "flow_lm.emb_std")?;
        let quant_out_w = load_tensor_as_f32(st, "mimi.quantizer.output_proj.weight")?;
        let upsample_w = load_tensor_as_f32(st, "mimi.upsample.convtr.convtr.weight")?;
        let tfm_layers = vec![
            MimiDecoderTfmLayer::load(st, 0)?,
            MimiDecoderTfmLayer::load(st, 1)?,
        ];
        let raw_conv_in_w = load_tensor_as_f32(st, "mimi.decoder.model.0.conv.weight")?;
        let conv_in_w = transpose_conv1d_weights(&raw_conv_in_w, MIMI_D_MODEL, MIMI_D_MODEL, 7);
        let conv_in_b = load_tensor_as_f32(st, "mimi.decoder.model.0.conv.bias")?;

        let stage_specs = [
            (
                0usize, 2usize, 3usize, 512usize, 256usize, 128usize, 12usize,
            ),
            (1usize, 5usize, 6usize, 256usize, 128usize, 64usize, 10usize),
            (2usize, 8usize, 9usize, 128usize, 64usize, 32usize, 8usize),
        ];
        let mut stages = Vec::with_capacity(3);
        for (s_idx, up_idx, res_idx, in_ch, out_ch, mid_ch, convtr_k) in stage_specs {
            let raw_convtr_w =
                load_tensor_as_f32(st, &format!("mimi.decoder.model.{up_idx}.convtr.weight"))?;
            let raw_res1_w = load_tensor_as_f32(
                st,
                &format!("mimi.decoder.model.{res_idx}.block.1.conv.weight"),
            )?;
            stages.push(SeanetStage {
                in_ch,
                out_ch,
                mid_ch,
                convtr_k,
                stride: SEANET_STRIDES.get(s_idx).copied().unwrap_or(1),
                convtr_w: transpose_convtr1d_weights(&raw_convtr_w, in_ch, out_ch, convtr_k),
                convtr_b: load_tensor_as_f32(
                    st,
                    &format!("mimi.decoder.model.{up_idx}.convtr.bias"),
                )?,
                res1_w: transpose_conv1d_weights(&raw_res1_w, mid_ch, out_ch, 3),
                res1_b: load_tensor_as_f32(
                    st,
                    &format!("mimi.decoder.model.{res_idx}.block.1.conv.bias"),
                )?,
                res2_w: load_tensor_as_f32(
                    st,
                    &format!("mimi.decoder.model.{res_idx}.block.3.conv.weight"),
                )?,
                res2_b: load_tensor_as_f32(
                    st,
                    &format!("mimi.decoder.model.{res_idx}.block.3.conv.bias"),
                )?,
            });
        }
        let raw_conv_out_w = load_tensor_as_f32(st, "mimi.decoder.model.11.conv.weight")?;
        let conv_out_w = transpose_conv1d_weights(&raw_conv_out_w, 1, 64, 3);
        let conv_out_b = load_tensor_as_f32(st, "mimi.decoder.model.11.conv.bias")?;
        if conv_out_b.is_empty() {
            return Err(Error::InvalidShape("mimi conv_out_b is empty".to_owned()));
        }
        Ok(Self {
            emb_mean,
            emb_std,
            quant_out_w,
            upsample_w,
            tfm_layers,
            conv_in_w,
            conv_in_b,
            stages,
            conv_out_w,
            conv_out_b,
        })
    }

    /// Runs denormalization, `quantizer.output_proj`, depthwise `16x` upsampling, and the 2-layer
    /// banded causal transformer prefix prior to `SEANet`.
    fn run_transformer_prefix(&self, latents: &[f32], n_frames: usize) -> (Vec<f32>, usize) {
        if n_frames == 0 || latents.len() < n_frames * 32 {
            return (Vec::new(), 0);
        }
        let mut quant_proj = vec![0.0_f32; n_frames * MIMI_D_MODEL];
        let mut denorm = [0.0_f32; 32];
        for (src, dst) in latents
            .as_chunks::<32>()
            .0
            .iter()
            .take(n_frames)
            .zip(quant_proj.as_chunks_mut::<MIMI_D_MODEL>().0.iter_mut())
        {
            for (((d_slot, &s_val), &std_val), &mean_val) in denorm
                .iter_mut()
                .zip(src.iter())
                .zip(self.emb_std.iter())
                .zip(self.emb_mean.iter())
            {
                *d_slot = s_val.mul_add(std_val, mean_val);
            }
            linear_forward(&self.quant_out_w, None, &denorm, MIMI_D_MODEL, 32, dst);
        }

        let up_frames = n_frames * MIMI_UPSAMPLE_STRIDE;
        let full_up_frames = up_frames + (MIMI_UPSAMPLE_KERNEL - MIMI_UPSAMPLE_STRIDE);
        let mut up_buf = vec![0.0_f32; full_up_frames * MIMI_D_MODEL];
        for (t, src) in quant_proj
            .as_chunks::<MIMI_D_MODEL>()
            .0
            .iter()
            .take(n_frames)
            .enumerate()
        {
            let base_t = t * MIMI_UPSAMPLE_STRIDE;
            for k in 0..MIMI_UPSAMPLE_KERNEL {
                if let Some(dst) =
                    up_buf.get_mut((base_t + k) * MIMI_D_MODEL..(base_t + k + 1) * MIMI_D_MODEL)
                {
                    for (c, (d_val, &s_val)) in dst.iter_mut().zip(src.iter()).enumerate() {
                        if let Some(&u_w) = self.upsample_w.get(c * MIMI_UPSAMPLE_KERNEL + k) {
                            *d_val = s_val.mul_add(u_w, *d_val);
                        }
                    }
                }
            }
        }
        up_buf.truncate(up_frames * MIMI_D_MODEL);

        for layer in &self.tfm_layers {
            layer.forward(&mut up_buf, up_frames);
        }
        (up_buf, up_frames)
    }

    /// Runs the 11-pass `SEANet` convolutional stack (`conv_in`, stages, `conv_out` + `[-1, 1]`
    /// clamp) on the CPU using `self.conv_in_b.len()` as the authoritative input channel count.
    #[must_use]
    pub(crate) fn decode_seanet_cpu(&self, up_buf: &[f32], up_frames: usize) -> Vec<f32> {
        let in_ch = self.conv_in_b.len();
        if up_frames == 0 || in_ch == 0 || up_buf.len() < up_frames.saturating_mul(in_ch) {
            return Vec::new();
        }
        let mut cur = causal_conv1d_transposed(
            up_buf,
            up_frames,
            in_ch,
            in_ch,
            7,
            &self.conv_in_w,
            &self.conv_in_b,
        );
        let mut cur_t = up_frames;
        let mut cur_c = in_ch;

        for stage in &self.stages {
            for v in &mut cur {
                *v = elu(*v);
            }
            cur = causal_conv_transpose1d_transposed(&cur, cur_t, stage);
            cur_t *= stage.stride;
            cur_c = stage.out_ch;

            let mut h = cur.clone();
            for v in &mut h {
                *v = elu(*v);
            }
            h = causal_conv1d_transposed(
                &h,
                cur_t,
                cur_c,
                stage.mid_ch,
                3,
                &stage.res1_w,
                &stage.res1_b,
            );
            for v in &mut h {
                *v = elu(*v);
            }
            h = causal_conv1d_transposed(
                &h,
                cur_t,
                stage.mid_ch,
                cur_c,
                1,
                &stage.res2_w,
                &stage.res2_b,
            );
            for (dst, &hv) in cur.iter_mut().zip(h.iter()) {
                *dst += hv;
            }
        }

        for v in &mut cur {
            *v = elu(*v);
        }
        let mut out_pcm =
            causal_conv1d_transposed(&cur, cur_t, cur_c, 1, 3, &self.conv_out_w, &self.conv_out_b);
        for s in &mut out_pcm {
            *s = s.clamp(-1.0, 1.0);
        }
        out_pcm
    }

    /// Decodes `[n_frames, 32]` `FlowLM` latents into `24,000 Hz` mono `f32` PCM (`n_frames * 1920` samples).
    #[must_use]
    pub fn decode_latents(&self, latents: &[f32], n_frames: usize) -> Vec<f32> {
        let (up_buf, up_frames) = self.run_transformer_prefix(latents, n_frames);
        self.decode_seanet_cpu(&up_buf, up_frames)
    }

    /// Decodes `[n_frames, 32]` `FlowLM` latents into `24,000 Hz` mono `f32` PCM using `gpu` for
    /// the 11-pass `SEANet` convolutional stack.
    ///
    /// # Errors
    /// Returns [`Error`] if GPU allocation, submission, or readback fails.
    #[cfg(feature = "gpu")]
    pub fn decode_latents_with_gpu(
        &self,
        latents: &[f32],
        n_frames: usize,
        gpu: &crate::gpu::GpuSeanetDecoder,
    ) -> Result<Vec<f32>> {
        let (up_buf, up_frames) = self.run_transformer_prefix(latents, n_frames);
        if up_frames == 0 {
            return Ok(Vec::new());
        }
        gpu.decode_seanet(&up_buf, up_frames)
    }
}

/// Causal 1D convolution with pre-transposed `[out_ch, k_size, in_ch]` weights using SIMD `vec_dot_f32_cpu`.
fn causal_conv1d_transposed(
    x: &[f32],
    t_len: usize,
    in_ch: usize,
    out_ch: usize,
    k_size: usize,
    w_transposed: &[f32],
    b: &[f32],
) -> Vec<f32> {
    let mut out = vec![0.0_f32; t_len * out_ch];
    if k_size == 1 {
        for (x_row, out_row) in x
            .chunks_exact(in_ch)
            .take(t_len)
            .zip(out.chunks_exact_mut(out_ch))
        {
            linear_forward(w_transposed, Some(b), x_row, out_ch, in_ch, out_row);
        }
        return out;
    }

    let pad_left = k_size - 1;
    for (t, out_row) in out.chunks_exact_mut(out_ch).take(t_len).enumerate() {
        for (oc, dst) in out_row.iter_mut().enumerate() {
            let mut acc = b.get(oc).copied().unwrap_or(0.0);
            if let Some(w_oc) = w_transposed.get(oc * k_size * in_ch..(oc + 1) * k_size * in_ch) {
                for k in 0..k_size {
                    if t + k >= pad_left {
                        let t_in = t + k - pad_left;
                        if let (Some(x_row), Some(w_tap)) = (
                            x.get(t_in * in_ch..(t_in + 1) * in_ch),
                            w_oc.get(k * in_ch..(k + 1) * in_ch),
                        ) {
                            acc += vec_dot_f32_cpu(x_row, w_tap);
                        }
                    }
                }
            }
            *dst = acc;
        }
    }
    out
}

/// Causal 1D transposed convolution with pre-transposed `[in_ch, k_size, out_ch]` weights.
fn causal_conv_transpose1d_transposed(x: &[f32], t_len: usize, stage: &SeanetStage) -> Vec<f32> {
    let in_ch = stage.in_ch;
    let out_ch = stage.out_ch;
    let k_size = stage.convtr_k;
    let stride = stage.stride;
    let emit_len = t_len * stride;
    let full_len = emit_len + k_size.saturating_sub(stride);
    let mut full = vec![0.0_f32; full_len * out_ch];

    for (t, x_row) in x.chunks_exact(in_ch).take(t_len).enumerate() {
        let base_t = t * stride;
        for (ic, &x_val) in x_row.iter().enumerate() {
            if x_val == 0.0 {
                continue;
            }
            if let Some(w_ic) = stage
                .convtr_w
                .get(ic * k_size * out_ch..(ic + 1) * k_size * out_ch)
            {
                for k in 0..k_size {
                    if let (Some(dst), Some(w_tap)) = (
                        full.get_mut((base_t + k) * out_ch..(base_t + k + 1) * out_ch),
                        w_ic.get(k * out_ch..(k + 1) * out_ch),
                    ) {
                        for (d, &wv) in dst.iter_mut().zip(w_tap.iter()) {
                            *d = x_val.mul_add(wv, *d);
                        }
                    }
                }
            }
        }
    }

    full.truncate(emit_len * out_ch);
    for row in full.chunks_exact_mut(out_ch).take(emit_len) {
        for (oc, val) in row.iter_mut().enumerate() {
            *val += stage.convtr_b.get(oc).copied().unwrap_or(0.0);
        }
    }
    full
}
