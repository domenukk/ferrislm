// verification-level: V2
//! Shared synthetic `inkling2_loop` GGUF fixture builders, GPU device collectors, and `WHT-KV4`
//! `dc_mean` cartridge helpers for `test_l200_inkling_gpu_runner_parity`.

use std::{error::Error, sync::Arc};

use flm_common::{
    Error as FlmError, Result, SparseKvPolicy,
    policy::{wht_kv4_words_for_elements, wht_sketch_2bit_words_for_elements},
};
use flm_model::{
    arch::inkling::{
        GGUF_ARCH_INKLING2_LOOP, GGUF_KEY_ATTN_RES_BLOCK_SIZE, GGUF_KEY_BLOCK_COUNT,
        GGUF_KEY_CONTEXT_LENGTH, GGUF_KEY_EMBEDDING_LENGTH, GGUF_KEY_EXPERT_COUNT,
        GGUF_KEY_EXPERT_FEED_FORWARD_LENGTH, GGUF_KEY_EXPERT_USED_COUNT,
        GGUF_KEY_EXPERT_WEIGHTS_SCALE, GGUF_KEY_FEED_FORWARD_LENGTH,
        GGUF_KEY_FINAL_LOGIT_SOFTCAPPING, GGUF_KEY_GENERAL_ARCHITECTURE, GGUF_KEY_HEAD_COUNT,
        GGUF_KEY_HEAD_COUNT_KV, GGUF_KEY_KEY_LENGTH, GGUF_KEY_LOG_SCALE_ALPHA,
        GGUF_KEY_LOG_SCALE_FLOOR, GGUF_KEY_LOOP_COUNT, GGUF_KEY_LOOP_END, GGUF_KEY_LOOP_GATE_RANK,
        GGUF_KEY_LOOP_START, GGUF_KEY_LOOP_VARYING, GGUF_KEY_QK_CLIP, GGUF_KEY_RELATIVE_CLIP,
        GGUF_KEY_RELATIVE_EXTENT, GGUF_KEY_RELATIVE_LENGTH, GGUF_KEY_RMS_EPSILON,
        GGUF_KEY_ROPE_DIMENSION_COUNT, GGUF_KEY_SHORTCONV_L_CACHE, GGUF_KEY_SITU_BETA,
        GGUF_KEY_SITU_LINEAR_BETA, GGUF_KEY_SLIDING_WINDOW, GGUF_KEY_VOCAB_SIZE,
    },
    modules::sparse_kv::FlmKvCartridge,
};
use flm_quant::{
    f32_to_bf16_bits, f32_to_f16_bits, quantize_nvfp4_row_to_vec,
    strata::quantize_q8_0_row_raw,
    wht_kv::{WhtKeyDcMean, pack_wht_2bit_sketch_row, pack_wht_kv4_row, unpack_wht_kv4_row},
};
use flm_safetensors::{
    GGUF_DEFAULT_ALIGNMENT, GgufMetadataValue, GgufTensorType, build_gguf_v3_bytes,
};
use gpu_compute::{ComputeDevice, WgpuShaderBoundsPolicy};

pub(crate) type TestResult = std::result::Result<(), Box<dyn Error>>;
type TensorEntry = (String, Vec<u64>, GgufTensorType, Vec<u8>);
type FloatBytesEncoder = fn(&[f32]) -> Vec<u8>;

const LAYERS: usize = 6;
const CORE_START: usize = 2;
const CORE_END: usize = 4;
const PASSES: usize = 3;
const ATTN_RES_BLOCK: usize = 2;
pub(crate) const HIDDEN: usize = 128;
pub(crate) const INTER: usize = 64;
const Q_HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 64;
const D_REL: usize = 16;
const REL_EXTENT: usize = 4;
const SWA_WIN: usize = 4;
const EXPERTS: usize = 6;
pub(crate) const TOP_K: usize = 2;
const GATE_RANK: usize = 8;
const SCONV: usize = 4;
const VOCAB: usize = 16;
pub(crate) const UNPADDED_VOCAB: usize = 13;
const CONTEXT_LEN: usize = 128;
const SWA_PATTERN_KEY: &str = "inkling2_loop.attention.sliding_window_pattern";
const UNPADDED_VOCAB_KEY: &str = "inkling2_loop.vocab_size_unpadded";
const EXPERT_SCALES: [f32; EXPERTS] = [0.15, 0.25, 0.10, 0.30, 0.20, 0.35];

#[derive(Clone, Copy)]
pub(crate) enum SyntheticExpertKind {
    MixedNvfp4Q8,
    UnalignedF32Bf16,
}

#[derive(Clone, Copy)]
pub(crate) struct SyntheticSpec {
    pub(crate) hidden: usize,
    pub(crate) inter: usize,
    pub(crate) q_heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) d_rel: usize,
    pub(crate) vocab: usize,
    pub(crate) unpadded_vocab: usize,
    pub(crate) output_dtype: GgufTensorType,
    pub(crate) spine_f32: bool,
    pub(crate) experts: SyntheticExpertKind,
}

impl SyntheticSpec {
    pub(crate) const fn default_mixed() -> Self {
        Self {
            hidden: HIDDEN,
            inter: INTER,
            q_heads: Q_HEADS,
            kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            d_rel: D_REL,
            vocab: VOCAB,
            unpadded_vocab: UNPADDED_VOCAB,
            output_dtype: GgufTensorType::Q8_0,
            spine_f32: false,
            experts: SyntheticExpertKind::MixedNvfp4Q8,
        }
    }
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    out
}

fn f16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    out
}

fn meta_u32(key: &'static str, val: usize) -> Result<(&'static str, GgufMetadataValue)> {
    let val_u32 = u32::try_from(val)
        .map_err(|err| FlmError::InvalidShape(format!("{key} u32 overflow: {err}")))?;
    Ok((key, GgufMetadataValue::U32(val_u32)))
}

fn meta_i32_repeat(
    key: &'static str,
    val: usize,
    count: usize,
) -> Result<(&'static str, GgufMetadataValue)> {
    let val_i32 = i32::try_from(val)
        .map_err(|err| FlmError::InvalidShape(format!("{key} i32 overflow: {err}")))?;
    Ok((key, GgufMetadataValue::I32Array(vec![val_i32; count])))
}

fn seeded_vec(len: usize, seed: f32, amp: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let [r0, ..] = (i % 101).to_le_bytes();
            let [r1, ..] = (i.div_euclid(101) % 73).to_le_bytes();
            ((f32::from(r0) * 0.13 + f32::from(r1) * 0.29 + seed) * 1.17).sin() * amp
        })
        .collect()
}

fn push_tensor(
    ts: &mut Vec<TensorEntry>,
    name: String,
    dims: &[usize],
    dt: GgufTensorType,
    raw: Vec<u8>,
) {
    ts.push((name, dims.iter().map(|&d| d as u64).collect(), dt, raw));
}

fn build_synthetic_meta(spec: SyntheticSpec) -> Result<Vec<(&'static str, GgufMetadataValue)>> {
    Ok(vec![
        (
            GGUF_KEY_GENERAL_ARCHITECTURE,
            GgufMetadataValue::String(GGUF_ARCH_INKLING2_LOOP.to_owned()),
        ),
        meta_u32(GGUF_KEY_BLOCK_COUNT, LAYERS)?,
        meta_u32(GGUF_KEY_CONTEXT_LENGTH, CONTEXT_LEN)?,
        meta_u32(GGUF_KEY_EMBEDDING_LENGTH, spec.hidden)?,
        meta_u32(GGUF_KEY_FEED_FORWARD_LENGTH, spec.inter)?,
        meta_u32(GGUF_KEY_EXPERT_FEED_FORWARD_LENGTH, spec.inter)?,
        meta_i32_repeat(GGUF_KEY_HEAD_COUNT, spec.q_heads, LAYERS)?,
        meta_i32_repeat(GGUF_KEY_HEAD_COUNT_KV, spec.kv_heads, LAYERS)?,
        meta_u32(GGUF_KEY_KEY_LENGTH, spec.head_dim)?,
        (GGUF_KEY_RMS_EPSILON, GgufMetadataValue::F32(1.0e-6)),
        meta_u32(GGUF_KEY_EXPERT_COUNT, EXPERTS)?,
        meta_u32(GGUF_KEY_EXPERT_USED_COUNT, TOP_K)?,
        meta_u32(GGUF_KEY_LOOP_COUNT, PASSES)?,
        meta_u32(GGUF_KEY_LOOP_START, CORE_START)?,
        meta_u32(GGUF_KEY_LOOP_END, CORE_END)?,
        meta_u32(GGUF_KEY_LOOP_GATE_RANK, GATE_RANK)?,
        (GGUF_KEY_LOOP_VARYING, GgufMetadataValue::Bool(false)),
        meta_u32(GGUF_KEY_VOCAB_SIZE, spec.vocab)?,
        meta_u32(UNPADDED_VOCAB_KEY, spec.unpadded_vocab)?,
        (GGUF_KEY_ROPE_DIMENSION_COUNT, GgufMetadataValue::U32(0)),
        meta_u32(GGUF_KEY_SLIDING_WINDOW, SWA_WIN)?,
        (
            SWA_PATTERN_KEY,
            GgufMetadataValue::BoolArray(vec![true, false, true, false, true, false]),
        ),
        meta_u32(GGUF_KEY_SHORTCONV_L_CACHE, SCONV)?,
        (GGUF_KEY_EXPERT_WEIGHTS_SCALE, GgufMetadataValue::F32(8.0)),
        (GGUF_KEY_SITU_BETA, GgufMetadataValue::F32(4.0)),
        (GGUF_KEY_SITU_LINEAR_BETA, GgufMetadataValue::F32(25.0)),
        meta_u32(GGUF_KEY_ATTN_RES_BLOCK_SIZE, ATTN_RES_BLOCK)?,
        (
            GGUF_KEY_FINAL_LOGIT_SOFTCAPPING,
            GgufMetadataValue::F32(30.0),
        ),
        meta_u32(GGUF_KEY_RELATIVE_LENGTH, spec.d_rel)?,
        meta_u32(GGUF_KEY_RELATIVE_EXTENT, REL_EXTENT)?,
        (GGUF_KEY_QK_CLIP, GgufMetadataValue::F32(12.0)),
        (GGUF_KEY_RELATIVE_CLIP, GgufMetadataValue::F32(6.0)),
        (GGUF_KEY_LOG_SCALE_FLOOR, GgufMetadataValue::U32(2)),
        (GGUF_KEY_LOG_SCALE_ALPHA, GgufMetadataValue::F32(0.2)),
    ])
}

fn push_layer_experts(
    spec: SyntheticSpec,
    layer: usize,
    s: f32,
    ts: &mut Vec<TensorEntry>,
) -> Result<()> {
    let (h, inter) = (spec.hidden, spec.inter);
    let p = |sfx: &str| format!("blk.{layer}.{sfx}");
    match spec.experts {
        SyntheticExpertKind::MixedNvfp4Q8 if layer < 4 => {
            let dn_raw =
                quantize_nvfp4_row_to_vec(&seeded_vec(inter * h * EXPERTS, 21.0 + s, 0.25))?;
            let gu_raw =
                quantize_nvfp4_row_to_vec(&seeded_vec(2 * inter * h * EXPERTS, 22.0 + s, 0.25))?;
            let scales = f32_bytes(&EXPERT_SCALES);
            push_tensor(
                ts,
                p("ffn_down_exps.scale"),
                &[EXPERTS],
                GgufTensorType::F32,
                scales.clone(),
            );
            push_tensor(
                ts,
                p("ffn_down_exps.weight"),
                &[inter, h, EXPERTS],
                GgufTensorType::Nvfp4,
                dn_raw,
            );
            push_tensor(
                ts,
                p("ffn_gate_up_exps.scale"),
                &[EXPERTS],
                GgufTensorType::F32,
                scales,
            );
            push_tensor(
                ts,
                p("ffn_gate_up_exps.weight"),
                &[2 * inter, h, EXPERTS],
                GgufTensorType::Nvfp4,
                gu_raw,
            );
        }
        SyntheticExpertKind::MixedNvfp4Q8 => {
            push_tensor(
                ts,
                p("ffn_down_exps.weight"),
                &[inter, h, EXPERTS],
                GgufTensorType::Q8_0,
                quantize_q8_0_row_raw(&seeded_vec(inter * h * EXPERTS, 23.0 + s, 0.2)),
            );
            push_tensor(
                ts,
                p("ffn_gate_up_exps.weight"),
                &[2 * inter, h, EXPERTS],
                GgufTensorType::Q8_0,
                quantize_q8_0_row_raw(&seeded_vec(2 * inter * h * EXPERTS, 24.0 + s, 0.2)),
            );
        }
        SyntheticExpertKind::UnalignedF32Bf16 => {
            let dt = if layer < 3 {
                GgufTensorType::F32
            } else {
                GgufTensorType::BF16
            };
            let encode: FloatBytesEncoder = if layer < 3 { f32_bytes } else { bf16_bytes };
            push_tensor(
                ts,
                p("ffn_down_exps.weight"),
                &[inter, h, EXPERTS],
                dt,
                encode(&seeded_vec(inter * h * EXPERTS, 23.0 + s, 0.2)),
            );
            push_tensor(
                ts,
                p("ffn_gate_up_exps.weight"),
                &[2 * inter, h, EXPERTS],
                dt,
                encode(&seeded_vec(2 * inter * h * EXPERTS, 24.0 + s, 0.2)),
            );
        }
    }
    Ok(())
}

fn push_layer_tensors(spec: SyntheticSpec, layer: usize, ts: &mut Vec<TensorEntry>) -> Result<()> {
    let h = spec.hidden;
    let q_dim = spec.q_heads * spec.head_dim;
    let kv_dim = spec.kv_heads * spec.head_dim;
    let rel_dim = spec.q_heads * spec.d_rel;
    let layer_u16 = u16::try_from(layer)
        .map_err(|err| FlmError::InvalidShape(format!("layer u16 overflow: {err}")))?;
    let s = (f32::from(layer_u16) + 1.0) * 3.1;
    let p = |sfx: &str| format!("blk.{layer}.{sfx}");
    let spine_dt = if spec.spine_f32 {
        GgufTensorType::F32
    } else {
        GgufTensorType::Q8_0
    };
    for (sfx, d0, d1, seed) in [
        ("attn_q.weight", h, q_dim, 4.0),
        ("attn_k.weight", h, kv_dim, 5.0),
        ("attn_v.weight", h, kv_dim, 6.0),
        ("attn_gate.weight", h, q_dim, 7.0),
        ("attn_output.weight", q_dim, h, 8.0),
        ("attn_rel.weight", h, rel_dim, 13.0),
    ] {
        let vals = seeded_vec(d0 * d1, seed + s, 0.18);
        let raw = if spec.spine_f32 {
            f32_bytes(&vals)
        } else {
            quantize_q8_0_row_raw(&vals)
        };
        push_tensor(ts, p(sfx), &[d0, d1], spine_dt, raw);
    }
    for (sfx, dims, seed, amp) in [
        ("attn_k_conv.weight", vec![SCONV, kv_dim], 9.0, 0.2),
        ("attn_v_conv.weight", vec![SCONV, kv_dim], 10.0, 0.2),
        ("attn_post_conv.weight", vec![SCONV, h], 11.0, 0.2),
        (
            "attn_q_clip.weight",
            vec![spec.head_dim, spec.q_heads],
            12.0,
            1.1,
        ),
        (
            "attn_rel_bias.weight",
            vec![spec.d_rel, REL_EXTENT],
            14.0,
            0.25,
        ),
        (
            "attn_rel_clip.weight",
            vec![spec.d_rel, spec.q_heads],
            15.0,
            1.1,
        ),
        ("exp_probs_b.bias", vec![EXPERTS], 17.0, 0.35),
        ("ffn_gate_inp.weight", vec![h, EXPERTS], 18.0, 0.4),
        ("ffn_post_conv.weight", vec![SCONV, h], 19.0, 0.2),
        ("ffn_res_query.weight", vec![h], 20.0, 0.3),
    ] {
        let numel: usize = dims.iter().product();
        push_tensor(
            ts,
            p(sfx),
            &dims,
            GgufTensorType::F32,
            f32_bytes(&seeded_vec(numel, seed + s, amp)),
        );
    }
    push_tensor(
        ts,
        p("attn_sink_proj.weight"),
        &[h, spec.q_heads],
        GgufTensorType::BF16,
        bf16_bytes(&seeded_vec(h * spec.q_heads, 16.0 + s, 0.25)),
    );
    push_tensor(
        ts,
        p("ffn_norm.weight"),
        &[h],
        GgufTensorType::F32,
        f32_bytes(&vec![1.0f32; h]),
    );
    push_layer_experts(spec, layer, s, ts)?;

    if layer.is_multiple_of(2) {
        push_tensor(
            ts,
            p("attn_norm.weight"),
            &[h],
            GgufTensorType::F32,
            f32_bytes(&vec![1.0f32; h]),
        );
        if layer > 0 {
            push_tensor(
                ts,
                p("attn_res_query.weight"),
                &[h],
                GgufTensorType::F32,
                f32_bytes(&seeded_vec(h, 25.0 + s, 0.3)),
            );
        }
    } else {
        let dyn_out = SCONV * spec.kv_heads;
        for (sfx, seed) in [
            ("attn_q_inp_norm.weight", 26.0),
            ("attn_k_inp_norm.weight", 27.0),
            ("attn_v_inp_norm.weight", 28.0),
        ] {
            let norm: Vec<f32> = seeded_vec(h, seed + s, 0.1)
                .into_iter()
                .map(|x| 1.0 + x)
                .collect();
            push_tensor(ts, p(sfx), &[h], GgufTensorType::F32, f32_bytes(&norm));
        }
        push_tensor(
            ts,
            p("attn_k_conv_proj.weight"),
            &[h, dyn_out],
            GgufTensorType::BF16,
            bf16_bytes(&seeded_vec(h * dyn_out, 29.0 + s, 0.2)),
        );
        push_tensor(
            ts,
            p("attn_v_conv_proj.weight"),
            &[h, dyn_out],
            GgufTensorType::BF16,
            bf16_bytes(&seeded_vec(h * dyn_out, 30.0 + s, 0.2)),
        );
        push_tensor(
            ts,
            p("attn_res_query.weight"),
            &[h, 3],
            GgufTensorType::F32,
            f32_bytes(&seeded_vec(h * 3, 31.0 + s, 0.3)),
        );
    }

    if (CORE_START..CORE_END).contains(&layer) {
        push_tensor(
            ts,
            p("loop_msg_query.weight"),
            &[h, 4],
            GgufTensorType::F32,
            f32_bytes(&seeded_vec(h * 4, 32.0 + s, 0.3)),
        );
        for (ti, target) in ["q", "k", "v", "ffn"].iter().enumerate() {
            let ti_u16 = u16::try_from(ti)
                .map_err(|err| FlmError::InvalidShape(format!("loop target index: {err}")))?;
            let ts_off = s + f32::from(ti_u16) * 0.7;
            push_tensor(
                ts,
                format!("blk.{layer}.loop_{target}_ctrl_down.weight"),
                &[2 * h, GATE_RANK],
                GgufTensorType::F32,
                f32_bytes(&seeded_vec(2 * h * GATE_RANK, 33.0 + ts_off, 0.2)),
            );
            push_tensor(
                ts,
                format!("blk.{layer}.loop_{target}_ctrl_forget.weight"),
                &[GATE_RANK, h],
                GgufTensorType::F32,
                f32_bytes(&seeded_vec(GATE_RANK * h, 34.0 + ts_off, 0.2)),
            );
            push_tensor(
                ts,
                format!("blk.{layer}.loop_{target}_ctrl_gain.weight"),
                &[GATE_RANK, h],
                GgufTensorType::F32,
                f32_bytes(&seeded_vec(GATE_RANK * h, 35.0 + ts_off, 0.2)),
            );
        }
    }
    Ok(())
}

pub(crate) fn build_synthetic_looped_gguf_with(spec: SyntheticSpec) -> Result<Vec<u8>> {
    let meta = build_synthetic_meta(spec)?;
    let (h, v) = (spec.hidden, spec.vocab);
    let mut ts: Vec<TensorEntry> = Vec::new();
    push_tensor(
        &mut ts,
        "token_embd.weight".to_owned(),
        &[h, v],
        GgufTensorType::F16,
        f16_bytes(&seeded_vec(h * v, 0.5, 0.5)),
    );
    push_tensor(
        &mut ts,
        "token_embd_norm.weight".to_owned(),
        &[h],
        GgufTensorType::F32,
        f32_bytes(&vec![1.0f32; h]),
    );
    let out_vals = seeded_vec(h * v, 1.7, 0.25);
    let out_raw = if spec.output_dtype == GgufTensorType::F32 {
        f32_bytes(&out_vals)
    } else {
        quantize_q8_0_row_raw(&out_vals)
    };
    push_tensor(
        &mut ts,
        "output.weight".to_owned(),
        &[h, v],
        spec.output_dtype,
        out_raw,
    );
    push_tensor(
        &mut ts,
        "output_norm.weight".to_owned(),
        &[h],
        GgufTensorType::F32,
        f32_bytes(&vec![1.0f32; h]),
    );
    push_tensor(
        &mut ts,
        "output_res_query.weight".to_owned(),
        &[h],
        GgufTensorType::F32,
        f32_bytes(&seeded_vec(h, 2.3, 0.3)),
    );
    for layer in 0..LAYERS {
        push_layer_tensors(spec, layer, &mut ts)?;
    }
    let refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = ts
        .iter()
        .map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.as_slice()))
        .collect();
    build_gguf_v3_bytes(&meta, &refs, GGUF_DEFAULT_ALIGNMENT)
}

pub(crate) fn collect_gpu_devices() -> Vec<(String, Arc<dyn ComputeDevice>)> {
    let mut out: Vec<(String, Arc<dyn ComputeDevice>)> = Vec::new();
    #[cfg(feature = "vulkan")]
    match gpu_compute::vulkan::Context::new() {
        Ok(vk_ctx) => {
            let label = format!("vulkan:{}", vk_ctx.device_name());
            let dev: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
            out.push((label, dev));
        }
        Err(err) => tracing::warn!(error = %err, "Vulkan unavailable"),
    }
    #[cfg(feature = "wgpu")]
    {
        match gpu_compute::wgpu::WgpuDevice::new() {
            Ok(dev) => {
                let arc: Arc<dyn ComputeDevice> = Arc::new(dev);
                out.push((format!("wgpu-default:{:?}", arc.caps().architecture), arc));
            }
            Err(err) => tracing::warn!(error = %err, "wgpu-default unavailable"),
        }
        let opts = gpu_compute::wgpu::WgpuDeviceOptions {
            shader_bounds_policy: WgpuShaderBoundsPolicy::Checked,
            ..Default::default()
        };
        match gpu_compute::wgpu::WgpuDevice::new_with_options(opts) {
            Ok(dev) => {
                let arc: Arc<dyn ComputeDevice> = Arc::new(dev);
                out.push((format!("wgpu-checked:{:?}", arc.caps().architecture), arc));
            }
            Err(err) => tracing::warn!(error = %err, "wgpu-checked unavailable"),
        }
    }
    out
}

pub(crate) fn assert_vec_close(
    label: &str,
    got: &[f32],
    want: &[f32],
    max_tol: f32,
    rel_tol: f32,
) -> TestResult {
    if got.len() != want.len() {
        return Err(format!("[{label}] len {} != {}", got.len(), want.len()).into());
    }
    let mut max_abs = 0.0f32;
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&g, &w) in got.iter().zip(want.iter()) {
        if !g.is_finite() || !w.is_finite() {
            return Err(format!("[{label}] non-finite: got={g}, want={w}").into());
        }
        max_abs = max_abs.max((g - w).abs());
        let d = f64::from(g - w);
        diff_sq += d * d;
        ref_sq += f64::from(w) * f64::from(w);
    }
    let rel_l2 = diff_sq.sqrt() / ref_sq.sqrt().max(1.0e-12);
    if max_abs > max_tol || rel_l2 > f64::from(rel_tol) {
        return Err(format!(
            "[{label}] max_abs={max_abs:.6e} (tol {max_tol:.6e}), rel_l2={rel_l2:.6e} (tol {rel_tol:.6e})\ngot={got:?}\nwant={want:?}"
        )
        .into());
    }
    Ok(())
}

pub(crate) fn test_sparse_policy() -> SparseKvPolicy {
    SparseKvPolicy::default()
}

pub(crate) fn apply_dc_mean_to_cartridge(cart: &mut FlmKvCartridge) -> Result<()> {
    for gl in &mut cart.global_layers {
        let groups = gl.num_kv_groups as usize;
        let dim = gl.head_dim as usize;
        let row_dim = groups * dim;
        let wph = wht_kv4_words_for_elements(dim);
        let wpt = groups * wph;
        let sk_w = wht_sketch_2bit_words_for_elements(dim);
        let layer_idx_u16 = u16::try_from(gl.layer_idx)
            .map_err(|err| FlmError::InvalidShape(format!("layer_idx u16 overflow: {err}")))?;
        let dc_vals = seeded_vec(row_dim, 0.7 + f32::from(layer_idx_u16) * 0.11, 0.35);
        let dc = WhtKeyDcMean::from_keys(&dc_vals, row_dim)
            .map_err(|err| FlmError::Quant(err.to_string()))?;
        let mut tmp_f32 = vec![0.0f32; dim];
        let mut tmp_kv4 = vec![0u32; wph];
        let mut tmp_sk = vec![0u32; sk_w];
        for page in &mut gl.pages {
            let chunk = page.token_count as usize;
            let mut repacked_kv4 = vec![0u32; chunk * wpt];
            let mut repacked_sketches = Vec::with_capacity(groups * chunk * sk_w);
            for g in 0..groups {
                let mu = dc
                    .head_slice(g, dim)
                    .map_err(|err| FlmError::Quant(err.to_string()))?;
                for t in 0..chunk {
                    let hoff = t * wpt + g * wph;
                    let src_kv4 = page.k_kv4_words.get(hoff..hoff + wph).ok_or_else(|| {
                        FlmError::InvalidShape("k_kv4_words slice OOB".to_owned())
                    })?;
                    unpack_wht_kv4_row(src_kv4, None, dim, dim, &mut tmp_f32)
                        .map_err(|err| FlmError::Quant(err.to_string()))?;
                    pack_wht_kv4_row(&tmp_f32, Some(mu), dim, &mut tmp_kv4)
                        .map_err(|err| FlmError::Quant(err.to_string()))?;
                    repacked_kv4
                        .get_mut(hoff..hoff + wph)
                        .ok_or_else(|| FlmError::InvalidShape("repacked_kv4 slice OOB".to_owned()))?
                        .copy_from_slice(&tmp_kv4);
                    pack_wht_2bit_sketch_row(&tmp_f32, Some(mu), dim, &mut tmp_sk)
                        .map_err(|err| FlmError::Quant(err.to_string()))?;
                    repacked_sketches.extend_from_slice(&tmp_sk);
                }
            }
            page.k_kv4_words = repacked_kv4;
            page.sketches_group_major = repacked_sketches;
        }
        gl.dc_mean = Some(dc);
    }
    Ok(())
}
