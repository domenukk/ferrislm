//! Official `Qwen/Qwen3-TTS-12Hz` (`Qwen3TTSTokenizerV2Model`) decoder forward pass and `SafeTensors` loader.
//!
//! Architecture matching `speech_tokenizer/model.safetensors`:
//! - `decoder.quantizer`: `rvq_first` (1 semantic EMA codebook + `output_proj`) + `rvq_rest`
//!   (15 acoustic EMA codebooks + `output_proj`), normalized via `embedding_sum / cluster_usage`
//! - `decoder.pre_conv`: causal 1D conv (`512 -> 1024`, k=3)
//! - `decoder.pre_transformer`: 8-layer causal sliding-window (`72`) Transformer with `NeoX` `RoPE`,
//!   `SwiGLU`, and `layer_scale` (`1024 -> 512 -> 1024`)
//! - `decoder.upsample`: 2 stages (`[2, 2]`) of causal `ConvTranspose1d` + causal `ConvNeXt`
//! - `decoder.decoder`: `BigVGAN`-style `SnakeBeta` + 4 causal `ConvTranspose1d` stages (`[8, 5, 4, 3]`)
//!   with `[1, 3, 9]` dilated residual units -> `1920` samples/frame at `24 kHz`.

#![forbid(unsafe_code)]

use flm_common::{Error, Result};
use flm_safetensors::SafeTensors;

use super::Qwen3TtsConfig;
use crate::tensors::{
    CausalConv1dDims, CausalGqaDims, PhasePackedConvTranspose1d, apply_rope_neox_rows,
    causal_conv1d_oki_forward, causal_sliding_gqa_forward, gelu_f32, layernorm_rows,
    linear_forward_rows, load_tensor_f32_exact, load_tensor_f32_with_shape, rmsnorm_rows, silu_f32,
    snake_beta_f32, transpose_conv1d_oik_to_oki,
};

pub(super) const TENSOR_OFFICIAL_MARKER: &str = "decoder.pre_transformer.norm.weight";
const TENSOR_RVQ_FIRST_OUT_PROJ: &str = "decoder.quantizer.rvq_first.output_proj.weight";
const TENSOR_RVQ_REST_OUT_PROJ: &str = "decoder.quantizer.rvq_rest.output_proj.weight";
const TENSOR_PT_IN_PROJ_W: &str = "decoder.pre_transformer.input_proj.weight";
const TENSOR_PT_IN_PROJ_B: &str = "decoder.pre_transformer.input_proj.bias";
const TENSOR_PT_OUT_PROJ_W: &str = "decoder.pre_transformer.output_proj.weight";
const TENSOR_PT_OUT_PROJ_B: &str = "decoder.pre_transformer.output_proj.bias";

const EMA_USAGE_EPS: f32 = 1e-7;
/// Hard ceiling on codec frames per decode call matching server `MAX_SPEECH_RVQ_FRAMES` (`P1-3`).
const MAX_OFFICIAL_QWEN3_DECODE_FRAMES: usize = 1_500;
const PRE_TF_RMS_EPS: f32 = 1e-5;
const PRE_TF_ROPE_THETA: f64 = 10_000.0;
const PRE_TF_SLIDING_WINDOW: usize = 72;
const PRE_TF_HEAD_DIM: usize = 64;
const CONVNEXT_LN_EPS: f32 = 1e-6;
const BIGVGAN_RES_DILATIONS: [usize; 3] = [1, 3, 9];

#[derive(Debug, Clone)]
struct SnakeBetaParams {
    alpha: Vec<f32>,
    beta: Vec<f32>,
}

impl SnakeBetaParams {
    fn load(st: &SafeTensors, prefix: &str, channels: usize) -> Result<Self> {
        let alpha = load_tensor_f32_exact(st, &format!("{prefix}.alpha"), &[channels])?;
        let beta = load_tensor_f32_exact(st, &format!("{prefix}.beta"), &[channels])?;
        Ok(Self { alpha, beta })
    }

    fn apply_out(&self, input: &[f32]) -> Vec<f32> {
        let ch = self.alpha.len();
        let mut out = vec![0.0_f32; input.len()];
        for (src_row, dst_row) in input.chunks_exact(ch).zip(out.chunks_exact_mut(ch)) {
            for (((dst, &x), &a), &b) in dst_row
                .iter_mut()
                .zip(src_row.iter())
                .zip(self.alpha.iter())
                .zip(self.beta.iter())
            {
                *dst = snake_beta_f32(x, a, b);
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
struct CausalConv1dOki {
    in_ch: usize,
    out_ch: usize,
    kernel: usize,
    dilation: usize,
    weight_oki: Vec<f32>,
    bias: Vec<f32>,
}

impl CausalConv1dOki {
    fn load(st: &SafeTensors, prefix: &str, dilation: usize) -> Result<Self> {
        let (shape, raw_w) = load_tensor_f32_with_shape(st, &format!("{prefix}.weight"))?;
        let [out_ch, in_ch, kernel] = shape.as_slice() else {
            return Err(Error::InvalidShape(format!(
                "Expected 3D Conv1d weight at {prefix}.weight, got {shape:?}"
            )));
        };
        let bias = load_tensor_f32_exact(st, &format!("{prefix}.bias"), &[*out_ch])?;
        let weight_oki = transpose_conv1d_oik_to_oki(&raw_w, *out_ch, *in_ch, *kernel)?;
        Ok(Self {
            in_ch: *in_ch,
            out_ch: *out_ch,
            kernel: *kernel,
            dilation: dilation.max(1),
            weight_oki,
            bias,
        })
    }

    fn forward(&self, input: &[f32], num_steps: usize) -> Result<Vec<f32>> {
        causal_conv1d_oki_forward(
            input,
            CausalConv1dDims {
                num_steps,
                in_ch: self.in_ch,
                out_ch: self.out_ch,
                kernel: self.kernel,
                dilation: self.dilation,
            },
            &self.weight_oki,
            &self.bias,
        )
    }
}

#[derive(Debug, Clone)]
struct PreTransformerLayer {
    in_norm: Vec<f32>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    attn_scale: Vec<f32>,
    post_attn_norm: Vec<f32>,
    gate_proj: Vec<f32>,
    up_proj: Vec<f32>,
    down_proj: Vec<f32>,
    mlp_scale: Vec<f32>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    inter_dim: usize,
}

#[derive(Debug, Clone)]
struct PreUpsampleStage {
    conv_t: PhasePackedConvTranspose1d,
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    dw_kernel: usize,
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    pw1_w: Vec<f32>,
    pw1_b: Vec<f32>,
    pw2_w: Vec<f32>,
    pw2_b: Vec<f32>,
    pw_hidden: usize,
    gamma: Vec<f32>,
    channels: usize,
}

#[derive(Debug, Clone)]
struct BigVganResUnit {
    act1: SnakeBetaParams,
    conv1: CausalConv1dOki,
    act2: SnakeBetaParams,
    conv2: CausalConv1dOki,
}

#[derive(Debug, Clone)]
struct BigVganStage {
    pre_act: SnakeBetaParams,
    upsample: PhasePackedConvTranspose1d,
    res_units: Vec<BigVganResUnit>,
}

/// Official `Qwen/Qwen3-TTS-12Hz` (`Qwen3TTSTokenizerV2Model`) waveform decoder.
#[derive(Debug, Clone)]
pub(super) struct OfficialQwen3TtsDecoder {
    pub(super) config: Qwen3TtsConfig,
    codebook_dim: usize,
    vq_hidden_dim: usize,
    semantic_codebook: Vec<f32>,
    semantic_vocab: usize,
    rvq_first_out_proj: Vec<f32>,
    acoustic_codebooks: Vec<Vec<f32>>,
    acoustic_vocab: usize,
    rvq_rest_out_proj: Vec<f32>,
    pre_conv: CausalConv1dOki,
    pt_hidden: usize,
    pt_in_proj_w: Vec<f32>,
    pt_in_proj_b: Vec<f32>,
    pt_layers: Vec<PreTransformerLayer>,
    pt_norm_w: Vec<f32>,
    pt_out_proj_w: Vec<f32>,
    pt_out_proj_b: Vec<f32>,
    pre_upsamples: Vec<PreUpsampleStage>,
    dec_in_conv: CausalConv1dOki,
    dec_stages: Vec<BigVganStage>,
    dec_final_act: SnakeBetaParams,
    dec_final_conv: CausalConv1dOki,
}

fn load_normalized_ema_codebook(
    st: &SafeTensors,
    prefix: &str,
) -> Result<(usize, usize, Vec<f32>)> {
    let (sum_shape, mut emb) =
        load_tensor_f32_with_shape(st, &format!("{prefix}._codebook.embedding_sum"))?;
    let [vocab, dim] = sum_shape.as_slice() else {
        return Err(Error::InvalidShape(format!(
            "Expected 2D EMA embedding_sum at {prefix}, got {sum_shape:?}"
        )));
    };
    let usage = load_tensor_f32_exact(st, &format!("{prefix}._codebook.cluster_usage"), &[*vocab])?;
    let dim = *dim;
    for (row, &u) in emb.chunks_exact_mut(dim).zip(usage.iter()) {
        let inv_u = 1.0_f32 / u.max(EMA_USAGE_EPS);
        for val in row {
            *val *= inv_u;
        }
    }
    Ok((*vocab, dim, emb))
}

fn load_pre_transformer_layer(
    st: &SafeTensors,
    idx: usize,
    hidden: usize,
) -> Result<PreTransformerLayer> {
    let pfx = format!("decoder.pre_transformer.layers.{idx}");
    let in_norm = load_tensor_f32_exact(st, &format!("{pfx}.input_layernorm.weight"), &[hidden])?;
    let (q_shape, q_proj) =
        load_tensor_f32_with_shape(st, &format!("{pfx}.self_attn.q_proj.weight"))?;
    let (k_shape, k_proj) =
        load_tensor_f32_with_shape(st, &format!("{pfx}.self_attn.k_proj.weight"))?;
    let ([q_dim, q_in], [kv_dim, k_in]) = (q_shape.as_slice(), k_shape.as_slice()) else {
        return Err(Error::InvalidShape(format!(
            "Expected 2D q/k_proj at {pfx}: q={q_shape:?}, k={k_shape:?}"
        )));
    };
    if *q_in != hidden
        || *k_in != hidden
        || *q_dim == 0
        || *kv_dim == 0
        || !q_dim.is_multiple_of(PRE_TF_HEAD_DIM)
        || !kv_dim.is_multiple_of(PRE_TF_HEAD_DIM)
    {
        return Err(Error::InvalidShape(format!(
            "Incompatible pre_transformer attention dims at {pfx}: q={q_shape:?}, k={k_shape:?}"
        )));
    }
    let num_heads = q_dim.div_euclid(PRE_TF_HEAD_DIM);
    let num_kv_heads = kv_dim.div_euclid(PRE_TF_HEAD_DIM);
    if num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
        return Err(Error::InvalidShape(format!(
            "Incompatible pre_transformer GQA heads at {pfx}: num_heads={num_heads}, num_kv_heads={num_kv_heads}"
        )));
    }
    let v_proj = load_tensor_f32_exact(
        st,
        &format!("{pfx}.self_attn.v_proj.weight"),
        &[*kv_dim, hidden],
    )?;
    let o_proj = load_tensor_f32_exact(
        st,
        &format!("{pfx}.self_attn.o_proj.weight"),
        &[hidden, *q_dim],
    )?;
    let attn_scale =
        load_tensor_f32_exact(st, &format!("{pfx}.self_attn_layer_scale.scale"), &[hidden])?;
    let post_attn_norm = load_tensor_f32_exact(
        st,
        &format!("{pfx}.post_attention_layernorm.weight"),
        &[hidden],
    )?;

    let (g_shape, gate_proj) =
        load_tensor_f32_with_shape(st, &format!("{pfx}.mlp.gate_proj.weight"))?;
    let [inter_dim, g_in] = g_shape.as_slice() else {
        return Err(Error::InvalidShape(format!(
            "Expected 2D mlp.gate_proj at {pfx}, got {g_shape:?}"
        )));
    };
    if *g_in != hidden {
        return Err(Error::InvalidShape(format!(
            "mlp.gate_proj shape {g_shape:?} incompatible with hidden {hidden}"
        )));
    }
    let inter_dim = *inter_dim;
    let up_proj = load_tensor_f32_exact(
        st,
        &format!("{pfx}.mlp.up_proj.weight"),
        &[inter_dim, hidden],
    )?;
    let down_proj = load_tensor_f32_exact(
        st,
        &format!("{pfx}.mlp.down_proj.weight"),
        &[hidden, inter_dim],
    )?;
    let mlp_scale = load_tensor_f32_exact(st, &format!("{pfx}.mlp_layer_scale.scale"), &[hidden])?;

    Ok(PreTransformerLayer {
        in_norm,
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        attn_scale,
        post_attn_norm,
        gate_proj,
        up_proj,
        down_proj,
        mlp_scale,
        num_heads,
        num_kv_heads,
        head_dim: PRE_TF_HEAD_DIM,
        inter_dim,
    })
}

fn load_pre_upsample_stage(st: &SafeTensors, idx: usize) -> Result<PreUpsampleStage> {
    let pfx = format!("decoder.upsample.{idx}");
    let (ct_shape, ct_w) = load_tensor_f32_with_shape(st, &format!("{pfx}.0.conv.weight"))?;
    let [in_ch, out_ch, kernel] = ct_shape.as_slice() else {
        return Err(Error::InvalidShape(format!(
            "Expected 3D ConvTranspose1d weight at {pfx}.0.conv.weight, got {ct_shape:?}"
        )));
    };
    let ct_b = load_tensor_f32_exact(st, &format!("{pfx}.0.conv.bias"), &[*out_ch])?;
    let conv_t = PhasePackedConvTranspose1d::from_pytorch_iok(
        *in_ch, *out_ch, *kernel, *kernel, &ct_w, ct_b,
    )?;

    let ch = *out_ch;
    let (dw_shape, dw_w) = load_tensor_f32_with_shape(st, &format!("{pfx}.1.dwconv.conv.weight"))?;
    let [dw_ch, dw_groups, dw_kernel] = dw_shape.as_slice() else {
        return Err(Error::InvalidShape(format!(
            "Expected 3D dwconv at {pfx}.1, got {dw_shape:?}"
        )));
    };
    if *dw_ch != ch || *dw_groups != 1 {
        return Err(Error::InvalidShape(format!(
            "dwconv shape {dw_shape:?} incompatible with channels {ch}"
        )));
    }
    let dw_b = load_tensor_f32_exact(st, &format!("{pfx}.1.dwconv.conv.bias"), &[ch])?;
    let norm_w = load_tensor_f32_exact(st, &format!("{pfx}.1.norm.weight"), &[ch])?;
    let norm_b = load_tensor_f32_exact(st, &format!("{pfx}.1.norm.bias"), &[ch])?;
    let (pw1_shape, pw1_w) = load_tensor_f32_with_shape(st, &format!("{pfx}.1.pwconv1.weight"))?;
    let [pw_hidden, pw1_in] = pw1_shape.as_slice() else {
        return Err(Error::InvalidShape(format!(
            "Expected 2D pwconv1 at {pfx}.1, got {pw1_shape:?}"
        )));
    };
    if *pw1_in != ch {
        return Err(Error::InvalidShape(format!(
            "pwconv1 shape {pw1_shape:?} incompatible with channels {ch}"
        )));
    }
    let pw_hidden = *pw_hidden;
    let pw1_b = load_tensor_f32_exact(st, &format!("{pfx}.1.pwconv1.bias"), &[pw_hidden])?;
    let pw2_w = load_tensor_f32_exact(st, &format!("{pfx}.1.pwconv2.weight"), &[ch, pw_hidden])?;
    let pw2_b = load_tensor_f32_exact(st, &format!("{pfx}.1.pwconv2.bias"), &[ch])?;
    let gamma = load_tensor_f32_exact(st, &format!("{pfx}.1.gamma"), &[ch])?;

    Ok(PreUpsampleStage {
        conv_t,
        dw_w,
        dw_b,
        dw_kernel: *dw_kernel,
        norm_w,
        norm_b,
        pw1_w,
        pw1_b,
        pw2_w,
        pw2_b,
        pw_hidden,
        gamma,
        channels: ch,
    })
}

fn load_bigvgan_stage(
    st: &SafeTensors,
    stage_idx: usize,
    expected_in_ch: usize,
) -> Result<BigVganStage> {
    let pfx = format!("decoder.decoder.{stage_idx}.block");
    let pre_act = SnakeBetaParams::load(st, &format!("{pfx}.0"), expected_in_ch)?;
    let (ct_shape, ct_w) = load_tensor_f32_with_shape(st, &format!("{pfx}.1.conv.weight"))?;
    let [in_ch, out_ch, kernel] = ct_shape.as_slice() else {
        return Err(Error::InvalidShape(format!(
            "Expected 3D ConvTranspose1d at {pfx}.1.conv.weight, got {ct_shape:?}"
        )));
    };
    if *in_ch != expected_in_ch || !kernel.is_multiple_of(2) || *kernel == 0 {
        return Err(Error::InvalidShape(format!(
            "Invalid BigVGAN ConvTranspose1d at {pfx}.1: shape={ct_shape:?}, expected in_ch={expected_in_ch}"
        )));
    }
    let stride = kernel.div_euclid(2);
    let ct_b = load_tensor_f32_exact(st, &format!("{pfx}.1.conv.bias"), &[*out_ch])?;
    let upsample = PhasePackedConvTranspose1d::from_pytorch_iok(
        *in_ch, *out_ch, stride, *kernel, &ct_w, ct_b,
    )?;

    let mut res_units = Vec::with_capacity(BIGVGAN_RES_DILATIONS.len());
    for (r_idx, &dil) in BIGVGAN_RES_DILATIONS.iter().enumerate() {
        let block_num = r_idx.saturating_add(2);
        let rp = format!("{pfx}.{block_num}");
        let act1 = SnakeBetaParams::load(st, &format!("{rp}.act1"), *out_ch)?;
        let conv1 = CausalConv1dOki::load(st, &format!("{rp}.conv1.conv"), dil)?;
        let act2 = SnakeBetaParams::load(st, &format!("{rp}.act2"), *out_ch)?;
        let conv2 = CausalConv1dOki::load(st, &format!("{rp}.conv2.conv"), 1)?;
        res_units.push(BigVganResUnit {
            act1,
            conv1,
            act2,
            conv2,
        });
    }
    Ok(BigVganStage {
        pre_act,
        upsample,
        res_units,
    })
}

fn forward_pre_upsample_stage(
    stage: &PreUpsampleStage,
    input: &[f32],
    in_steps: usize,
) -> Result<(Vec<f32>, usize)> {
    let mut x = stage.conv_t.forward(input, in_steps)?;
    let steps = in_steps.saturating_mul(stage.conv_t.stride());
    let ch = stage.channels;
    let mut dw_out = vec![0.0_f32; steps.saturating_mul(ch)];
    for t in 0..steps {
        let dst_off = t.saturating_mul(ch);
        let Some(dst_row) = dw_out.get_mut(dst_off..dst_off.saturating_add(ch)) else {
            continue;
        };
        dst_row.copy_from_slice(&stage.dw_b);
        for k in 0..stage.dw_kernel {
            let lag = stage.dw_kernel.saturating_sub(1).saturating_sub(k);
            let Some(src_t) = t.checked_sub(lag) else {
                continue;
            };
            let src_off = src_t.saturating_mul(ch);
            let Some(src_row) = x.get(src_off..src_off.saturating_add(ch)) else {
                continue;
            };
            for (c, (dst, &sv)) in dst_row.iter_mut().zip(src_row.iter()).enumerate() {
                let w_idx = c.saturating_mul(stage.dw_kernel).saturating_add(k);
                if let Some(&w) = stage.dw_w.get(w_idx) {
                    *dst = sv.mul_add(w, *dst);
                }
            }
        }
    }
    let normed = layernorm_rows(&dw_out, &stage.norm_w, &stage.norm_b, ch, CONVNEXT_LN_EPS)?;
    let mut mid = linear_forward_rows(
        &normed,
        steps,
        ch,
        stage.pw_hidden,
        &stage.pw1_w,
        Some(&stage.pw1_b),
    )?;
    for v in &mut mid {
        *v = gelu_f32(*v);
    }
    let projected = linear_forward_rows(
        &mid,
        steps,
        stage.pw_hidden,
        ch,
        &stage.pw2_w,
        Some(&stage.pw2_b),
    )?;
    for (x_row, p_row) in x.chunks_exact_mut(ch).zip(projected.chunks_exact(ch)) {
        for ((dst, &p), &g) in x_row.iter_mut().zip(p_row.iter()).zip(stage.gamma.iter()) {
            *dst = p.mul_add(g, *dst);
        }
    }
    Ok((x, steps))
}

fn forward_pre_transformer_layer(
    layer: &PreTransformerLayer,
    hidden: &mut [f32],
    num_steps: usize,
    pt_hidden: usize,
) -> Result<()> {
    let q_dim = layer.num_heads.saturating_mul(layer.head_dim);
    let kv_dim = layer.num_kv_heads.saturating_mul(layer.head_dim);
    let normed = rmsnorm_rows(hidden, &layer.in_norm, pt_hidden, PRE_TF_RMS_EPS)?;
    let mut q = linear_forward_rows(&normed, num_steps, pt_hidden, q_dim, &layer.q_proj, None)?;
    let mut k = linear_forward_rows(&normed, num_steps, pt_hidden, kv_dim, &layer.k_proj, None)?;
    let v = linear_forward_rows(&normed, num_steps, pt_hidden, kv_dim, &layer.v_proj, None)?;
    apply_rope_neox_rows(
        &mut q,
        num_steps,
        layer.num_heads,
        layer.head_dim,
        PRE_TF_ROPE_THETA,
    )?;
    apply_rope_neox_rows(
        &mut k,
        num_steps,
        layer.num_kv_heads,
        layer.head_dim,
        PRE_TF_ROPE_THETA,
    )?;
    let attn = causal_sliding_gqa_forward(
        &q,
        &k,
        &v,
        CausalGqaDims {
            num_steps,
            num_heads: layer.num_heads,
            num_kv_heads: layer.num_kv_heads,
            head_dim: layer.head_dim,
            sliding_window: PRE_TF_SLIDING_WINDOW,
        },
    )?;
    let attn_out = linear_forward_rows(&attn, num_steps, q_dim, pt_hidden, &layer.o_proj, None)?;
    for (h_row, a_row) in hidden
        .chunks_exact_mut(pt_hidden)
        .zip(attn_out.chunks_exact(pt_hidden))
    {
        for ((dst, &a), &s) in h_row
            .iter_mut()
            .zip(a_row.iter())
            .zip(layer.attn_scale.iter())
        {
            *dst = a.mul_add(s, *dst);
        }
    }

    let mlp_in = rmsnorm_rows(hidden, &layer.post_attn_norm, pt_hidden, PRE_TF_RMS_EPS)?;
    let mut gate = linear_forward_rows(
        &mlp_in,
        num_steps,
        pt_hidden,
        layer.inter_dim,
        &layer.gate_proj,
        None,
    )?;
    let up = linear_forward_rows(
        &mlp_in,
        num_steps,
        pt_hidden,
        layer.inter_dim,
        &layer.up_proj,
        None,
    )?;
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        *g = silu_f32(*g) * u;
    }
    let mlp_out = linear_forward_rows(
        &gate,
        num_steps,
        layer.inter_dim,
        pt_hidden,
        &layer.down_proj,
        None,
    )?;
    for (h_row, m_row) in hidden
        .chunks_exact_mut(pt_hidden)
        .zip(mlp_out.chunks_exact(pt_hidden))
    {
        for ((dst, &m), &s) in h_row
            .iter_mut()
            .zip(m_row.iter())
            .zip(layer.mlp_scale.iter())
        {
            *dst = m.mul_add(s, *dst);
        }
    }
    Ok(())
}

impl OfficialQwen3TtsDecoder {
    pub(super) fn from_safetensors(st: &SafeTensors, mut config: Qwen3TtsConfig) -> Result<Self> {
        config.validate()?;
        let (semantic_vocab, codebook_dim, semantic_codebook) =
            load_normalized_ema_codebook(st, "decoder.quantizer.rvq_first.vq.layers.0")?;
        let (first_proj_shape, rvq_first_out_proj) =
            load_tensor_f32_with_shape(st, TENSOR_RVQ_FIRST_OUT_PROJ)?;
        let [vq_hidden_dim, first_proj_in, k1] = first_proj_shape.as_slice() else {
            return Err(Error::InvalidShape(format!(
                "Expected 3D {TENSOR_RVQ_FIRST_OUT_PROJ}, got {first_proj_shape:?}"
            )));
        };
        if *first_proj_in != codebook_dim || *k1 != 1 {
            return Err(Error::InvalidShape(format!(
                "{TENSOR_RVQ_FIRST_OUT_PROJ} shape {first_proj_shape:?} incompatible with codebook_dim={codebook_dim} kernel=1"
            )));
        }
        let vq_hidden_dim = *vq_hidden_dim;
        let rvq_rest_out_proj = load_tensor_f32_exact(
            st,
            TENSOR_RVQ_REST_OUT_PROJ,
            &[vq_hidden_dim, codebook_dim, 1],
        )?;

        let mut acoustic_codebooks = Vec::new();
        let mut acoustic_vocab = 0usize;
        let mut r_idx = 0usize;
        while st
            .desc(&format!(
                "decoder.quantizer.rvq_rest.vq.layers.{r_idx}._codebook.embedding_sum"
            ))
            .is_some()
        {
            let (vocab, dim, cb) = load_normalized_ema_codebook(
                st,
                &format!("decoder.quantizer.rvq_rest.vq.layers.{r_idx}"),
            )?;
            if dim != codebook_dim {
                return Err(Error::InvalidShape(format!(
                    "rvq_rest layer {r_idx} dim {dim} != {codebook_dim}"
                )));
            }
            if acoustic_vocab == 0 {
                acoustic_vocab = vocab;
            } else if vocab != acoustic_vocab {
                return Err(Error::InvalidShape(format!(
                    "rvq_rest layer {r_idx} vocab {vocab} != expected uniform acoustic_vocab {acoustic_vocab}"
                )));
            }
            acoustic_codebooks.push(cb);
            r_idx = r_idx.saturating_add(1);
        }
        if acoustic_codebooks.is_empty() {
            return Err(Error::Tensor(
                "Official Qwen3TTSTokenizerV2Model missing rvq_rest codebooks".to_owned(),
            ));
        }

        config.num_quantizers = 1usize.saturating_add(acoustic_codebooks.len());
        config.semantic_codebook_size = semantic_vocab;
        config.acoustic_codebook_size = acoustic_vocab;

        let pre_conv = CausalConv1dOki::load(st, "decoder.pre_conv.conv", 1)?;
        let latent_dim = pre_conv.out_ch;
        config.latent_dim = latent_dim;

        let (pt_in_shape, pt_in_proj_w) = load_tensor_f32_with_shape(st, TENSOR_PT_IN_PROJ_W)?;
        let [pt_hidden, pt_in_dim] = pt_in_shape.as_slice() else {
            return Err(Error::InvalidShape(format!(
                "Expected 2D {TENSOR_PT_IN_PROJ_W}, got {pt_in_shape:?}"
            )));
        };
        if *pt_in_dim != latent_dim {
            return Err(Error::InvalidShape(format!(
                "{TENSOR_PT_IN_PROJ_W} shape {pt_in_shape:?} != latent_dim {latent_dim}"
            )));
        }
        let pt_hidden = *pt_hidden;
        let pt_in_proj_b = load_tensor_f32_exact(st, TENSOR_PT_IN_PROJ_B, &[pt_hidden])?;
        let mut pt_layers = Vec::new();
        let mut l_idx = 0usize;
        while st
            .desc(&format!(
                "decoder.pre_transformer.layers.{l_idx}.input_layernorm.weight"
            ))
            .is_some()
        {
            pt_layers.push(load_pre_transformer_layer(st, l_idx, pt_hidden)?);
            l_idx = l_idx.saturating_add(1);
        }
        let pt_norm_w = load_tensor_f32_exact(st, TENSOR_OFFICIAL_MARKER, &[pt_hidden])?;
        let pt_out_proj_w =
            load_tensor_f32_exact(st, TENSOR_PT_OUT_PROJ_W, &[latent_dim, pt_hidden])?;
        let pt_out_proj_b = load_tensor_f32_exact(st, TENSOR_PT_OUT_PROJ_B, &[latent_dim])?;

        let mut pre_upsamples = Vec::new();
        let mut u_idx = 0usize;
        while st
            .desc(&format!("decoder.upsample.{u_idx}.0.conv.weight"))
            .is_some()
        {
            pre_upsamples.push(load_pre_upsample_stage(st, u_idx)?);
            u_idx = u_idx.saturating_add(1);
        }
        if let [u0, u1] = pre_upsamples.as_slice() {
            config.pre_upsample_ratios = [u0.conv_t.stride(), u1.conv_t.stride()];
        }

        let dec_in_conv = CausalConv1dOki::load(st, "decoder.decoder.0.conv", 1)?;
        let mut cur_ch = dec_in_conv.out_ch;
        config.initial_channels = cur_ch;

        let mut dec_stages = Vec::new();
        let mut s_idx = 1usize;
        while st
            .desc(&format!("decoder.decoder.{s_idx}.block.0.alpha"))
            .is_some()
        {
            let stage = load_bigvgan_stage(st, s_idx, cur_ch)?;
            cur_ch = stage.upsample.out_channels();
            dec_stages.push(stage);
            s_idx = s_idx.saturating_add(1);
        }
        if let [s0, s1, s2, s3] = dec_stages.as_slice() {
            config.upsample_rates = [
                s0.upsample.stride(),
                s1.upsample.stride(),
                s2.upsample.stride(),
                s3.upsample.stride(),
            ];
        }

        let dec_final_act = SnakeBetaParams::load(st, &format!("decoder.decoder.{s_idx}"), cur_ch)?;
        let dec_final_conv = CausalConv1dOki::load(
            st,
            &format!("decoder.decoder.{}.conv", s_idx.saturating_add(1)),
            1,
        )?;

        Ok(Self {
            config,
            codebook_dim,
            vq_hidden_dim,
            semantic_codebook,
            semantic_vocab,
            rvq_first_out_proj,
            acoustic_codebooks,
            acoustic_vocab,
            rvq_rest_out_proj,
            pre_conv,
            pt_hidden,
            pt_in_proj_w,
            pt_in_proj_b,
            pt_layers,
            pt_norm_w,
            pt_out_proj_w,
            pt_out_proj_b,
            pre_upsamples,
            dec_in_conv,
            dec_stages,
            dec_final_act,
            dec_final_conv,
        })
    }

    pub(super) fn decode_frames_to_pcm(&self, frames: &[Vec<u32>]) -> Result<Vec<f32>> {
        if frames.len() > MAX_OFFICIAL_QWEN3_DECODE_FRAMES {
            return Err(Error::InvalidArgument(format!(
                "Qwen3Tts frame count ({}) exceeds maximum {MAX_OFFICIAL_QWEN3_DECODE_FRAMES}",
                frames.len()
            )));
        }
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let num_frames = frames.len();
        let cb_dim = self.codebook_dim;
        let mut first_raw = vec![0.0_f32; num_frames.saturating_mul(cb_dim)];
        let mut rest_raw = vec![0.0_f32; num_frames.saturating_mul(cb_dim)];

        for (t, codes) in frames.iter().enumerate() {
            let off = t.saturating_mul(cb_dim);
            if let Some(&sem_tok) = codes.first() {
                let idx = usize::try_from(sem_tok)
                    .map_err(|err| Error::InvalidArgument(format!("RVQ token overflow: {err}")))?;
                if idx >= self.semantic_vocab {
                    return Err(Error::InvalidArgument(format!(
                        "Qwen3Tts semantic token {sem_tok} out of range 0..{}",
                        self.semantic_vocab
                    )));
                }
                let row_off = idx.saturating_mul(cb_dim);
                if let (Some(src), Some(dst)) = (
                    self.semantic_codebook
                        .get(row_off..row_off.saturating_add(cb_dim)),
                    first_raw.get_mut(off..off.saturating_add(cb_dim)),
                ) {
                    dst.copy_from_slice(src);
                }
            }
            if let Some(rest_dst) = rest_raw.get_mut(off..off.saturating_add(cb_dim)) {
                for (r_idx, &ac_tok) in codes
                    .iter()
                    .skip(1)
                    .take(self.acoustic_codebooks.len())
                    .enumerate()
                {
                    let idx = usize::try_from(ac_tok).map_err(|err| {
                        Error::InvalidArgument(format!("RVQ acoustic token overflow: {err}"))
                    })?;
                    if idx >= self.acoustic_vocab {
                        return Err(Error::InvalidArgument(format!(
                            "Qwen3Tts quantizer {} token {ac_tok} out of range 0..{}",
                            r_idx.saturating_add(1),
                            self.acoustic_vocab
                        )));
                    }
                    let cb = self.acoustic_codebooks.get(r_idx).ok_or_else(|| {
                        Error::InvalidShape(format!("Missing acoustic codebook {r_idx}"))
                    })?;
                    let row_off = idx.saturating_mul(cb_dim);
                    if let Some(src) = cb.get(row_off..row_off.saturating_add(cb_dim)) {
                        for (acc, &val) in rest_dst.iter_mut().zip(src.iter()) {
                            *acc += val;
                        }
                    }
                }
            }
        }

        let mut quantized = linear_forward_rows(
            &first_raw,
            num_frames,
            cb_dim,
            self.vq_hidden_dim,
            &self.rvq_first_out_proj,
            None,
        )?;
        let rest_proj = linear_forward_rows(
            &rest_raw,
            num_frames,
            cb_dim,
            self.vq_hidden_dim,
            &self.rvq_rest_out_proj,
            None,
        )?;
        for (dst, &val) in quantized.iter_mut().zip(rest_proj.iter()) {
            *dst += val;
        }

        let pre_conv_out = self.pre_conv.forward(&quantized, num_frames)?;
        let mut pt_h = linear_forward_rows(
            &pre_conv_out,
            num_frames,
            self.config.latent_dim,
            self.pt_hidden,
            &self.pt_in_proj_w,
            Some(&self.pt_in_proj_b),
        )?;
        for layer in &self.pt_layers {
            forward_pre_transformer_layer(layer, &mut pt_h, num_frames, self.pt_hidden)?;
        }
        let pt_normed = rmsnorm_rows(&pt_h, &self.pt_norm_w, self.pt_hidden, PRE_TF_RMS_EPS)?;
        let mut hidden = linear_forward_rows(
            &pt_normed,
            num_frames,
            self.pt_hidden,
            self.config.latent_dim,
            &self.pt_out_proj_w,
            Some(&self.pt_out_proj_b),
        )?;

        let mut steps = num_frames;
        for up in &self.pre_upsamples {
            let (next_h, next_steps) = forward_pre_upsample_stage(up, &hidden, steps)?;
            hidden = next_h;
            steps = next_steps;
        }

        hidden = self.dec_in_conv.forward(&hidden, steps)?;
        for stage in &self.dec_stages {
            let act_in = stage.pre_act.apply_out(&hidden);
            hidden = stage.upsample.forward(&act_in, steps)?;
            steps = steps.saturating_mul(stage.upsample.stride());
            for unit in &stage.res_units {
                let a1 = unit.act1.apply_out(&hidden);
                let c1 = unit.conv1.forward(&a1, steps)?;
                let a2 = unit.act2.apply_out(&c1);
                let c2 = unit.conv2.forward(&a2, steps)?;
                for (dst, &delta) in hidden.iter_mut().zip(c2.iter()) {
                    *dst += delta;
                }
            }
        }

        let final_act = self.dec_final_act.apply_out(&hidden);
        let mut pcm = self.dec_final_conv.forward(&final_act, steps)?;
        for sample in &mut pcm {
            *sample = if sample.is_finite() {
                sample.clamp(-1.0_f32, 1.0_f32)
            } else {
                0.0_f32
            };
        }
        Ok(pcm)
    }
}
