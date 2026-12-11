//! Official `LiquidAI/LFM3-Omni-2B` (`LiquidCodecModel`) decoder forward pass and `SafeTensors` loader.
//!
//! Architecture matching the 203-tensor `audio_tokenizer/model.safetensors`:
//! - `FSQ([8, 7, 6, 6], n_q=12)` -> concatenated `48`-dim coords -> `quantizer.project_out` (`48 -> 256`)
//! - `from_quantizer` (`256 -> 512`) -> `repeat_interleave(stft_frame_stack = 6)` (`12.5 Hz -> 75 Hz`)
//! - 8-layer `decoder.lfm` hybrid backbone (`conv_L_cache = 7` gated depthwise `ShortConv` +
//!   causal sliding-window `GQA` with `q_norm`, `k_norm`, `RoPE`, and per-head `gate_proj` +
//!   sandwich `RMSNorm`s + `SwiGLU` FFN + final `embedding_norm`)
//! - `decoder.lin` (`512 -> 1282 = 2 * 641` log-magnitude + phase) -> `rustfft` iSTFT with
//!   `decoder.istft.window` (`[1280]`) -> `24 kHz` mono PCM waveform.

#![forbid(unsafe_code)]

use flm_common::{Error, Result};
use flm_safetensors::SafeTensors;

use super::{
    LiquidCodecConfig,
    fsq::{dequantize_fsq_code, fsq_codebook_size},
    istft::istft_log_mag_phase_with_window,
};
use crate::tensors::{
    CausalGqaDims, apply_rope_neox_rows, causal_sliding_gqa_forward, linear_forward_rows,
    load_tensor_f32_exact, load_tensor_f32_with_shape, rmsnorm_rows, sigmoid_f32, silu_f32,
};

pub(super) const TENSOR_OFFICIAL_MARKER: &str = "decoder.lfm.embedding_norm.weight";
const TENSOR_QUANTIZER_PROJECT_OUT_W: &str = "quantizer.project_out.weight";
const TENSOR_QUANTIZER_PROJECT_OUT_B: &str = "quantizer.project_out.bias";
const TENSOR_FROM_QUANTIZER_W: &str = "from_quantizer.weight";
const TENSOR_FROM_QUANTIZER_B: &str = "from_quantizer.bias";
const TENSOR_DECODER_LIN_W: &str = "decoder.lin.weight";
const TENSOR_DECODER_LIN_B: &str = "decoder.lin.bias";
const TENSOR_DECODER_ISTFT_WIN: &str = "decoder.istft.window";

const LIQUID_LFM_RMS_EPS: f32 = 1e-5;
const LIQUID_LFM_ROPE_THETA: f64 = 10_000.0;
const DEFAULT_DECODER_WINDOW: usize = 30;
/// Hard ceiling on codec frames per decode call matching server `MAX_SPEECH_RVQ_FRAMES` (`P1-3`).
const MAX_OFFICIAL_LIQUID_DECODE_FRAMES: usize = 1_500;

#[derive(Debug, Clone)]
struct LfmShortConvBlock {
    in_proj_w: Vec<f32>,
    conv_w: Vec<f32>,
    out_proj_w: Vec<f32>,
    kernel: usize,
}

#[derive(Debug, Clone)]
struct LfmGqaBlock {
    q_proj_w: Vec<f32>,
    k_proj_w: Vec<f32>,
    v_proj_w: Vec<f32>,
    o_proj_w: Vec<f32>,
    q_norm_w: Vec<f32>,
    k_norm_w: Vec<f32>,
    gate_proj_w: Option<Vec<f32>>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

#[derive(Debug, Clone)]
enum LfmOperator {
    ShortConv(LfmShortConvBlock),
    Gqa(LfmGqaBlock),
}

#[derive(Debug, Clone)]
struct LfmDecoderLayer {
    operator_norm_w: Vec<f32>,
    operator: LfmOperator,
    post_operator_norm_w: Vec<f32>,
    ffn_norm_w: Vec<f32>,
    ffn_w1: Vec<f32>,
    ffn_w2: Vec<f32>,
    ffn_w3: Vec<f32>,
    ffn_inter: usize,
    post_ffn_norm_w: Vec<f32>,
}

/// Official `LiquidCodecModel` decoder loaded directly from HF `audio_tokenizer/model.safetensors`.
#[derive(Debug, Clone)]
pub(super) struct OfficialLiquidCodecDecoder {
    pub(super) config: LiquidCodecConfig,
    codebook_size: usize,
    encoder_dim: usize,
    decoder_window: usize,
    project_out_w: Vec<f32>,
    project_out_b: Vec<f32>,
    from_quantizer_w: Vec<f32>,
    from_quantizer_b: Vec<f32>,
    layers: Vec<LfmDecoderLayer>,
    embedding_norm_w: Vec<f32>,
    lin_w: Vec<f32>,
    lin_b: Vec<f32>,
    istft_window: Vec<f32>,
}

fn load_lfm_decoder_layer(
    st: &SafeTensors,
    layer_idx: usize,
    dim: usize,
) -> Result<LfmDecoderLayer> {
    let pfx = format!("decoder.lfm.layers.{layer_idx}");
    let operator_norm_w =
        load_tensor_f32_exact(st, &format!("{pfx}.operator_norm.weight"), &[dim])?;
    let post_operator_norm_w =
        load_tensor_f32_exact(st, &format!("{pfx}.post_operator_norm.weight"), &[dim])?;
    let ffn_norm_w = load_tensor_f32_exact(st, &format!("{pfx}.ffn_norm.weight"), &[dim])?;
    let post_ffn_norm_w =
        load_tensor_f32_exact(st, &format!("{pfx}.post_ffn_norm.weight"), &[dim])?;

    let (w1_shape, ffn_w1) =
        load_tensor_f32_with_shape(st, &format!("{pfx}.feed_forward.w1.weight"))?;
    let [ffn_inter, w1_in] = w1_shape.as_slice() else {
        return Err(Error::InvalidShape(format!(
            "Expected 2D {pfx}.feed_forward.w1.weight, got {w1_shape:?}"
        )));
    };
    if *w1_in != dim || *ffn_inter == 0 {
        return Err(Error::InvalidShape(format!(
            "{pfx}.feed_forward.w1.weight shape {w1_shape:?} incompatible with dim {dim}"
        )));
    }
    let ffn_inter = *ffn_inter;
    let ffn_w3 = load_tensor_f32_exact(
        st,
        &format!("{pfx}.feed_forward.w3.weight"),
        &[ffn_inter, dim],
    )?;
    let ffn_w2 = load_tensor_f32_exact(
        st,
        &format!("{pfx}.feed_forward.w2.weight"),
        &[dim, ffn_inter],
    )?;

    let conv_name = format!("{pfx}.conv.conv.weight");
    let operator = if st.desc(&conv_name).is_some() {
        let (conv_shape, conv_w) = load_tensor_f32_with_shape(st, &conv_name)?;
        let [c_out, c_groups, kernel] = conv_shape.as_slice() else {
            return Err(Error::InvalidShape(format!(
                "Expected 3D {conv_name}, got {conv_shape:?}"
            )));
        };
        if *c_out != dim || *c_groups != 1 || *kernel == 0 {
            return Err(Error::InvalidShape(format!(
                "{conv_name} shape {conv_shape:?} incompatible with depthwise dim {dim}"
            )));
        }
        let in_proj_w = load_tensor_f32_exact(
            st,
            &format!("{pfx}.conv.in_proj.weight"),
            &[dim.saturating_mul(3), dim],
        )?;
        let out_proj_w =
            load_tensor_f32_exact(st, &format!("{pfx}.conv.out_proj.weight"), &[dim, dim])?;
        LfmOperator::ShortConv(LfmShortConvBlock {
            in_proj_w,
            conv_w,
            out_proj_w,
            kernel: *kernel,
        })
    } else {
        let (q_shape, q_proj_w) =
            load_tensor_f32_with_shape(st, &format!("{pfx}.self_attn.q_proj.weight"))?;
        let (k_shape, k_proj_w) =
            load_tensor_f32_with_shape(st, &format!("{pfx}.self_attn.k_proj.weight"))?;
        let (norm_shape, q_norm_w) =
            load_tensor_f32_with_shape(st, &format!("{pfx}.self_attn.q_norm.weight"))?;
        let ([q_dim, q_in], [kv_dim, k_in], [head_dim]) = (
            q_shape.as_slice(),
            k_shape.as_slice(),
            norm_shape.as_slice(),
        ) else {
            return Err(Error::InvalidShape(format!(
                "Invalid attention shapes at {pfx}: q={q_shape:?}, k={k_shape:?}, q_norm={norm_shape:?}"
            )));
        };
        if *q_in != dim
            || *k_in != dim
            || *head_dim == 0
            || !q_dim.is_multiple_of(*head_dim)
            || !kv_dim.is_multiple_of(*head_dim)
        {
            return Err(Error::InvalidShape(format!(
                "Incompatible GQA dims at {pfx}: q={q_shape:?}, k={k_shape:?}, head_dim={head_dim}"
            )));
        }
        let num_heads = q_dim.div_euclid(*head_dim);
        let num_kv_heads = kv_dim.div_euclid(*head_dim);
        let v_proj_w = load_tensor_f32_exact(
            st,
            &format!("{pfx}.self_attn.v_proj.weight"),
            &[*kv_dim, dim],
        )?;
        let o_proj_w = load_tensor_f32_exact(
            st,
            &format!("{pfx}.self_attn.o_proj.weight"),
            &[dim, *q_dim],
        )?;
        let k_norm_w =
            load_tensor_f32_exact(st, &format!("{pfx}.self_attn.k_norm.weight"), &[*head_dim])?;
        let gate_name = format!("{pfx}.self_attn.gate_proj.weight");
        let gate_proj_w = if st.desc(&gate_name).is_some() {
            Some(load_tensor_f32_exact(st, &gate_name, &[num_heads, dim])?)
        } else {
            None
        };
        LfmOperator::Gqa(LfmGqaBlock {
            q_proj_w,
            k_proj_w,
            v_proj_w,
            o_proj_w,
            q_norm_w,
            k_norm_w,
            gate_proj_w,
            num_heads,
            num_kv_heads,
            head_dim: *head_dim,
        })
    };

    Ok(LfmDecoderLayer {
        operator_norm_w,
        operator,
        post_operator_norm_w,
        ffn_norm_w,
        ffn_w1,
        ffn_w2,
        ffn_w3,
        ffn_inter,
        post_ffn_norm_w,
    })
}

fn forward_short_conv(
    block: &LfmShortConvBlock,
    h_norm: &[f32],
    num_steps: usize,
    dim: usize,
) -> Result<Vec<f32>> {
    let proj = linear_forward_rows(
        h_norm,
        num_steps,
        dim,
        dim.saturating_mul(3),
        &block.in_proj_w,
        None,
    )?;
    let mut bx = vec![0.0_f32; num_steps.saturating_mul(dim)];
    let mut c_gate = vec![0.0_f32; num_steps.saturating_mul(dim)];
    let stride3 = dim.saturating_mul(3);
    for t in 0..num_steps {
        let p_off = t.saturating_mul(stride3);
        let d_off = t.saturating_mul(dim);
        let (Some(b_slice), Some(c_slice), Some(x_slice)) = (
            proj.get(p_off..p_off.saturating_add(dim)),
            proj.get(p_off.saturating_add(dim)..p_off.saturating_add(dim.saturating_mul(2))),
            proj.get(p_off.saturating_add(dim.saturating_mul(2))..p_off.saturating_add(stride3)),
        ) else {
            return Err(Error::InvalidShape(
                "LiquidCodec ShortConv projection slice OOB".to_owned(),
            ));
        };
        if let Some(bx_dst) = bx.get_mut(d_off..d_off.saturating_add(dim)) {
            for ((dst, &bv), &xv) in bx_dst.iter_mut().zip(b_slice.iter()).zip(x_slice.iter()) {
                *dst = bv * xv;
            }
        }
        if let Some(c_dst) = c_gate.get_mut(d_off..d_off.saturating_add(dim)) {
            c_dst.copy_from_slice(c_slice);
        }
    }

    let mut conv_out = vec![0.0_f32; num_steps.saturating_mul(dim)];
    for t in 0..num_steps {
        let dst_off = t.saturating_mul(dim);
        let Some(dst_row) = conv_out.get_mut(dst_off..dst_off.saturating_add(dim)) else {
            continue;
        };
        for k in 0..block.kernel {
            let lag = block.kernel.saturating_sub(1).saturating_sub(k);
            let Some(src_t) = t.checked_sub(lag) else {
                continue;
            };
            let src_off = src_t.saturating_mul(dim);
            let Some(src_row) = bx.get(src_off..src_off.saturating_add(dim)) else {
                continue;
            };
            for (ch, (dst, &sv)) in dst_row.iter_mut().zip(src_row.iter()).enumerate() {
                let w_idx = ch.saturating_mul(block.kernel).saturating_add(k);
                if let Some(&w) = block.conv_w.get(w_idx) {
                    *dst = sv.mul_add(w, *dst);
                }
            }
        }
        if let Some(c_row) = c_gate.get(dst_off..dst_off.saturating_add(dim)) {
            for (dst, &cv) in dst_row.iter_mut().zip(c_row.iter()) {
                *dst *= cv;
            }
        }
    }
    linear_forward_rows(&conv_out, num_steps, dim, dim, &block.out_proj_w, None)
}

fn forward_gqa(
    block: &LfmGqaBlock,
    h_norm: &[f32],
    num_steps: usize,
    dim: usize,
    sliding_window: usize,
) -> Result<Vec<f32>> {
    let q_dim = block.num_heads.saturating_mul(block.head_dim);
    let kv_dim = block.num_kv_heads.saturating_mul(block.head_dim);
    let q_raw = linear_forward_rows(h_norm, num_steps, dim, q_dim, &block.q_proj_w, None)?;
    let k_raw = linear_forward_rows(h_norm, num_steps, dim, kv_dim, &block.k_proj_w, None)?;
    let v = linear_forward_rows(h_norm, num_steps, dim, kv_dim, &block.v_proj_w, None)?;

    let mut q = rmsnorm_rows(&q_raw, &block.q_norm_w, block.head_dim, LIQUID_LFM_RMS_EPS)?;
    let mut k = rmsnorm_rows(&k_raw, &block.k_norm_w, block.head_dim, LIQUID_LFM_RMS_EPS)?;
    apply_rope_neox_rows(
        &mut q,
        num_steps,
        block.num_heads,
        block.head_dim,
        LIQUID_LFM_ROPE_THETA,
    )?;
    apply_rope_neox_rows(
        &mut k,
        num_steps,
        block.num_kv_heads,
        block.head_dim,
        LIQUID_LFM_ROPE_THETA,
    )?;

    let mut attn_out = causal_sliding_gqa_forward(
        &q,
        &k,
        &v,
        CausalGqaDims {
            num_steps,
            num_heads: block.num_heads,
            num_kv_heads: block.num_kv_heads,
            head_dim: block.head_dim,
            sliding_window,
        },
    )?;

    if let Some(ref gate_w) = block.gate_proj_w {
        let gate_logits =
            linear_forward_rows(h_norm, num_steps, dim, block.num_heads, gate_w, None)?;
        for t in 0..num_steps {
            let step_off = t.saturating_mul(q_dim);
            let gate_off = t.saturating_mul(block.num_heads);
            for h in 0..block.num_heads {
                let g = sigmoid_f32(
                    gate_logits
                        .get(gate_off.saturating_add(h))
                        .copied()
                        .unwrap_or(0.0_f32),
                );
                let h_off = step_off.saturating_add(h.saturating_mul(block.head_dim));
                if let Some(head_slice) =
                    attn_out.get_mut(h_off..h_off.saturating_add(block.head_dim))
                {
                    for val in head_slice {
                        *val *= g;
                    }
                }
            }
        }
    }

    linear_forward_rows(&attn_out, num_steps, q_dim, dim, &block.o_proj_w, None)
}

impl OfficialLiquidCodecDecoder {
    pub(super) fn from_safetensors(
        st: &SafeTensors,
        mut config: LiquidCodecConfig,
    ) -> Result<Self> {
        config.validate()?;
        let codebook_size = fsq_codebook_size(&config.fsq_levels)?;
        let fsq_total_dim = config.n_q.saturating_mul(config.fsq_levels.len());

        let (proj_shape, project_out_w) =
            load_tensor_f32_with_shape(st, TENSOR_QUANTIZER_PROJECT_OUT_W)?;
        let [q_dim, in_fsq] = proj_shape.as_slice() else {
            return Err(Error::InvalidShape(format!(
                "Expected 2D {TENSOR_QUANTIZER_PROJECT_OUT_W}, got {proj_shape:?}"
            )));
        };
        if *in_fsq != fsq_total_dim {
            return Err(Error::InvalidShape(format!(
                "{TENSOR_QUANTIZER_PROJECT_OUT_W} in_features {in_fsq} != n_q*fsq_dim ({fsq_total_dim})"
            )));
        }
        let q_dim = *q_dim;
        config.quantizer_dim = q_dim;
        let project_out_b = load_tensor_f32_exact(st, TENSOR_QUANTIZER_PROJECT_OUT_B, &[q_dim])?;

        let (fq_shape, from_quantizer_w) = load_tensor_f32_with_shape(st, TENSOR_FROM_QUANTIZER_W)?;
        let [encoder_dim, fq_in] = fq_shape.as_slice() else {
            return Err(Error::InvalidShape(format!(
                "Expected 2D {TENSOR_FROM_QUANTIZER_W}, got {fq_shape:?}"
            )));
        };
        if *fq_in != q_dim {
            return Err(Error::InvalidShape(format!(
                "{TENSOR_FROM_QUANTIZER_W} shape {fq_shape:?} incompatible with quantizer_dim {q_dim}"
            )));
        }
        let encoder_dim = *encoder_dim;
        config.hidden_dim = encoder_dim;
        let from_quantizer_b = load_tensor_f32_exact(st, TENSOR_FROM_QUANTIZER_B, &[encoder_dim])?;

        let mut layers = Vec::new();
        let mut layer_idx = 0usize;
        while st
            .desc(&format!(
                "decoder.lfm.layers.{layer_idx}.operator_norm.weight"
            ))
            .is_some()
        {
            layers.push(load_lfm_decoder_layer(st, layer_idx, encoder_dim)?);
            layer_idx = layer_idx.saturating_add(1);
        }
        if layers.is_empty() {
            return Err(Error::Tensor(
                "Official LiquidCodecModel contains zero decoder.lfm.layers.* blocks".to_owned(),
            ));
        }
        config.num_conv_layers = layers.len();

        let embedding_norm_w = load_tensor_f32_exact(st, TENSOR_OFFICIAL_MARKER, &[encoder_dim])?;

        let (win_shape, istft_window) = load_tensor_f32_with_shape(st, TENSOR_DECODER_ISTFT_WIN)?;
        let [win_n_fft] = win_shape.as_slice() else {
            return Err(Error::InvalidShape(format!(
                "Expected 1D {TENSOR_DECODER_ISTFT_WIN}, got {win_shape:?}"
            )));
        };
        if *win_n_fft == 0 || !win_n_fft.is_multiple_of(2) {
            return Err(Error::InvalidShape(format!(
                "{TENSOR_DECODER_ISTFT_WIN} length {win_n_fft} must be a positive even integer"
            )));
        }
        config.n_fft = *win_n_fft;
        config.win_length = *win_n_fft;
        let n_bins = config.n_freq_bins();
        let lin_out_dim = n_bins.saturating_mul(2);
        let lin_w = load_tensor_f32_exact(st, TENSOR_DECODER_LIN_W, &[lin_out_dim, encoder_dim])?;
        let lin_b = load_tensor_f32_exact(st, TENSOR_DECODER_LIN_B, &[lin_out_dim])?;

        Ok(Self {
            config,
            codebook_size,
            encoder_dim,
            decoder_window: DEFAULT_DECODER_WINDOW,
            project_out_w,
            project_out_b,
            from_quantizer_w,
            from_quantizer_b,
            layers,
            embedding_norm_w,
            lin_w,
            lin_b,
            istft_window,
        })
    }

    pub(super) fn decode_frames_to_pcm(&self, frames: &[Vec<u32>]) -> Result<Vec<f32>> {
        if frames.len() > MAX_OFFICIAL_LIQUID_DECODE_FRAMES {
            return Err(Error::InvalidArgument(format!(
                "LiquidCodec frame count ({}) exceeds maximum {MAX_OFFICIAL_LIQUID_DECODE_FRAMES}",
                frames.len()
            )));
        }
        let fsq_dim = self.config.fsq_levels.len();
        let fsq_total_dim = self.config.n_q.saturating_mul(fsq_dim);
        let mut fsq_vecs = Vec::with_capacity(frames.len().saturating_mul(fsq_total_dim));
        let mut decoded_frames = 0usize;

        for frame in frames {
            if frame.first().copied() == Some(self.config.eos_code) {
                break;
            }
            let base = fsq_vecs.len();
            fsq_vecs.resize(base.saturating_add(fsq_total_dim), 0.0_f32);
            for (q_idx, &code) in frame.iter().take(self.config.n_q).enumerate() {
                if code == self.config.eos_code {
                    continue;
                }
                let code_usize = usize::try_from(code).map_err(|err| {
                    Error::InvalidArgument(format!("LiquidCodec FSQ code overflow: {err}"))
                })?;
                if code_usize >= self.codebook_size {
                    return Err(Error::InvalidArgument(format!(
                        "LiquidCodec FSQ code {code} out of range 0..{}",
                        self.codebook_size
                    )));
                }
                let coords = dequantize_fsq_code(code, &self.config.fsq_levels)?;
                let dst_start = base.saturating_add(q_idx.saturating_mul(fsq_dim));
                if let Some(dst) = fsq_vecs.get_mut(dst_start..dst_start.saturating_add(fsq_dim)) {
                    dst.copy_from_slice(&coords);
                }
            }
            decoded_frames = decoded_frames.saturating_add(1);
        }
        if decoded_frames == 0 {
            return Ok(Vec::new());
        }

        let q_latents = linear_forward_rows(
            &fsq_vecs,
            decoded_frames,
            fsq_total_dim,
            self.config.quantizer_dim,
            &self.project_out_w,
            Some(&self.project_out_b),
        )?;
        let dec_in = linear_forward_rows(
            &q_latents,
            decoded_frames,
            self.config.quantizer_dim,
            self.encoder_dim,
            &self.from_quantizer_w,
            Some(&self.from_quantizer_b),
        )?;

        let stack = self.config.stft_frame_stack;
        let total_stft_frames = decoded_frames.saturating_mul(stack);
        let mut hidden = Vec::with_capacity(total_stft_frames.saturating_mul(self.encoder_dim));
        for row in dec_in.chunks_exact(self.encoder_dim) {
            for _ in 0..stack {
                hidden.extend_from_slice(row);
            }
        }

        for layer in &self.layers {
            let op_in = rmsnorm_rows(
                &hidden,
                &layer.operator_norm_w,
                self.encoder_dim,
                LIQUID_LFM_RMS_EPS,
            )?;
            let op_raw = match &layer.operator {
                LfmOperator::ShortConv(sc) => {
                    forward_short_conv(sc, &op_in, total_stft_frames, self.encoder_dim)?
                }
                LfmOperator::Gqa(gqa) => forward_gqa(
                    gqa,
                    &op_in,
                    total_stft_frames,
                    self.encoder_dim,
                    self.decoder_window,
                )?,
            };
            let op_normed = rmsnorm_rows(
                &op_raw,
                &layer.post_operator_norm_w,
                self.encoder_dim,
                LIQUID_LFM_RMS_EPS,
            )?;
            for (dst, &delta) in hidden.iter_mut().zip(op_normed.iter()) {
                *dst += delta;
            }

            let ffn_in = rmsnorm_rows(
                &hidden,
                &layer.ffn_norm_w,
                self.encoder_dim,
                LIQUID_LFM_RMS_EPS,
            )?;
            let mut gate = linear_forward_rows(
                &ffn_in,
                total_stft_frames,
                self.encoder_dim,
                layer.ffn_inter,
                &layer.ffn_w1,
                None,
            )?;
            let up = linear_forward_rows(
                &ffn_in,
                total_stft_frames,
                self.encoder_dim,
                layer.ffn_inter,
                &layer.ffn_w3,
                None,
            )?;
            for (g, &u) in gate.iter_mut().zip(up.iter()) {
                *g = silu_f32(*g) * u;
            }
            let ffn_raw = linear_forward_rows(
                &gate,
                total_stft_frames,
                layer.ffn_inter,
                self.encoder_dim,
                &layer.ffn_w2,
                None,
            )?;
            let ffn_normed = rmsnorm_rows(
                &ffn_raw,
                &layer.post_ffn_norm_w,
                self.encoder_dim,
                LIQUID_LFM_RMS_EPS,
            )?;
            for (dst, &delta) in hidden.iter_mut().zip(ffn_normed.iter()) {
                *dst += delta;
            }
        }

        let normed_out = rmsnorm_rows(
            &hidden,
            &self.embedding_norm_w,
            self.encoder_dim,
            LIQUID_LFM_RMS_EPS,
        )?;
        let lin_out_dim = self.config.n_freq_bins().saturating_mul(2);
        let polar_spec = linear_forward_rows(
            &normed_out,
            total_stft_frames,
            self.encoder_dim,
            lin_out_dim,
            &self.lin_w,
            Some(&self.lin_b),
        )?;

        istft_log_mag_phase_with_window(
            &polar_spec,
            total_stft_frames,
            self.config.n_fft,
            self.config.hop_length,
            &self.istft_window,
        )
    }
}
