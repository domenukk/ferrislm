// verification-level: V2
//! Gate R integration tests for native `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`)
//! `SafeTensors` + `modelopt` (`NVFP4` + `MXFP8` + `BF16`) loading and CPU vs GPU parity
//! (`Track L202`).

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    error::Error as StdError,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_common::{DType, Error as FlmError, Shape};
use flm_model::modules::looped_core::{
    InklingGgufRunner, InklingGpuOptions, InklingGpuResidencyMode, InklingGpuRunner,
    InklingSafetensorsReader, is_inkling_safetensors_checkpoint,
    safetensors_loader::quant::{
        MXFP8_BLOCK_ELEMS, dequant_modelopt_mxfp8_expert_f32, dequant_modelopt_nvfp4_expert_f32,
        repack_modelopt_nvfp4_expert,
    },
};
use flm_quant::{
    NVFP4_SUBBLOCK_ELEMS, dequant_nvfp4_row_scaled, f32_to_bf16_bits, f32_to_fp8_e4m3,
    f32_to_ue4m3, fp8_e4m3_to_f32, ue4m3_to_f32,
};
use flm_safetensors::{DeclaredTensor, SafeTensorsWriter};
use gpu_compute::ComputeDevice;
#[cfg(feature = "wgpu")]
use gpu_compute::WgpuShaderBoundsPolicy;
use serde::Serialize;

type TestResult = Result<(), Box<dyn StdError>>;

const LAYERS: usize = 6;
const CORE_START: usize = 2;
const CORE_END: usize = 4;
const PASSES: usize = 3;
const ATTN_RES_BLOCK: usize = 2;
const HIDDEN: usize = 128;
const INTER: usize = 64;
const Q_HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 64;
const D_REL: usize = 16;
const REL_EXTENT: usize = 4;
const SWA_WIN: usize = 4;
const EXPERTS: usize = 6;
const TOP_K: usize = 2;
const GATE_RANK: usize = 8;
const SCONV: usize = 4;
const VOCAB: usize = 16;
const UNPADDED_VOCAB: usize = 13;
const CONTEXT_LEN: usize = 128;
const MIN_COSINE_SIMILARITY: f64 = 0.999;
const NVFP4_OUTER_DENOM: f32 = 4.0;
const NVFP4_AMAX_BY_EXPERT: [f32; EXPERTS] = [0.6, 1.0, 0.4, 1.2, 0.8, 1.4];

#[derive(Serialize)]
struct SynthLoopConfig {
    core_start: usize,
    core_end: usize,
    num_passes: usize,
    gate_rank: usize,
    is_varloop: bool,
}

#[derive(Serialize)]
struct SynthTextConfig {
    model_type: &'static str,
    model_max_length: usize,
    torch_dtype: &'static str,
    hidden_size: usize,
    num_hidden_layers: usize,
    vocab_size: usize,
    unpadded_vocab_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    swa_num_attention_heads: usize,
    swa_num_key_value_heads: usize,
    swa_head_dim: usize,
    d_rel: usize,
    rel_extent: usize,
    q_bias: bool,
    o_bias: bool,
    log_scaling_n_floor: usize,
    log_scaling_alpha: f32,
    rms_norm_eps: f64,
    use_value_norm_no_gamma: bool,
    qk_l2_clip_threshold: f32,
    rel_l2_clip_threshold: f32,
    local_layer_ids: Vec<usize>,
    sconv_kernel_size: usize,
    final_logit_softcapping: f32,
    sliding_window_size: usize,
    n_layers_per_attn_res_block: usize,
    attn_res_normalize_values: bool,
    n_routed_experts: usize,
    num_experts_per_tok: usize,
    n_shared_experts: usize,
    intermediate_size: usize,
    mlp_gate_softcap: f32,
    mlp_up_softcap: f32,
    route_scale: f32,
    use_gate_bias: bool,
    loop_config: SynthLoopConfig,
}

#[derive(Serialize)]
struct SynthTopConfig {
    dtype: &'static str,
    architectures: [&'static str; 1],
    model_type: &'static str,
    eos_token_id: u32,
    text_config: SynthTextConfig,
}

#[derive(Serialize)]
struct SynthQuantGroup {
    weight_transform: &'static str,
    tensors: Vec<String>,
}

#[derive(Serialize)]
struct SynthQuantModel {
    parameter_groups: Vec<SynthQuantGroup>,
}

#[derive(Serialize)]
struct SynthQuantConfig {
    model: SynthQuantModel,
}

#[derive(Serialize)]
struct SynthShardIndex {
    weight_map: BTreeMap<String, String>,
}

struct TensorBlob {
    name: String,
    dtype: DType,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Result<Self, Box<dyn StdError>> {
        let dir = std::env::temp_dir().join(format!(
            "flm_l202_inkling2_{label}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self { path: dir })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.path) {
            tracing::debug!(path = %self.path.display(), error = %err, "cleanup temp dir failed");
        }
    }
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

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    out
}

fn best_e2m1_code(val: f32) -> u8 {
    let sign = if val < 0.0 { 0x08u8 } else { 0x00u8 };
    let mag = val.abs();
    let code = if mag < 0.25 {
        0
    } else if mag < 0.75 {
        1
    } else if mag < 1.25 {
        2
    } else if mag < 1.75 {
        3
    } else if mag < 2.5 {
        4
    } else if mag < 3.5 {
        5
    } else if mag < 5.0 {
        6
    } else {
        7
    };
    if code == 0 { 0 } else { sign | code }
}

/// Encodes `vals` (`[experts, rows, cols]`) into `modelopt` `NVFP4` (`U8` interleaved nibbles +
/// `F8_E4M3` per-16 scales).
fn encode_modelopt_nvfp4(
    vals: &[f32],
    experts: usize,
    rows: usize,
    cols: usize,
    outer_scales: &[f32],
) -> (Vec<u8>, Vec<u8>) {
    let mut packed = Vec::with_capacity(experts * rows * cols.div_euclid(2));
    let mut scales = Vec::with_capacity(experts * rows * cols.div_euclid(NVFP4_SUBBLOCK_ELEMS));
    for (expert_slice, raw_outer) in vals
        .chunks_exact(rows * cols)
        .zip(outer_scales.iter().copied())
    {
        let outer = raw_outer.max(1.0e-6);
        for sub in expert_slice.as_chunks::<NVFP4_SUBBLOCK_ELEMS>().0 {
            let max_abs = sub.iter().fold(0.0f32, |m, &v| m.max((v / outer).abs()));
            let raw_scale = (max_abs / 6.0).max(1.0 / 512.0);
            let sc_byte = f32_to_ue4m3(raw_scale);
            let eff_scale = ue4m3_to_f32(sc_byte).max(1.0 / 512.0);
            scales.push(sc_byte);
            for &[v0, v1] in sub.as_chunks::<2>().0 {
                let lo = best_e2m1_code(v0 / (outer * eff_scale));
                let hi = best_e2m1_code(v1 / (outer * eff_scale));
                packed.push((lo & 0x0F) | ((hi & 0x0F) << 4));
            }
        }
    }
    (packed, scales)
}

/// Encodes `vals` (`[experts, rows, cols]`) into `modelopt` `MXFP8` (`F8_E4M3` weights + `U8`
/// `UE8M0` per-32 power-of-two scales).
fn encode_modelopt_mxfp8(
    vals: &[f32],
    experts: usize,
    rows: usize,
    cols: usize,
) -> (Vec<u8>, Vec<u8>) {
    let mut weights = Vec::with_capacity(experts * rows * cols);
    let mut scales = Vec::with_capacity(experts * rows * cols.div_euclid(MXFP8_BLOCK_ELEMS));
    for blk in vals.as_chunks::<MXFP8_BLOCK_ELEMS>().0 {
        let max_abs = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let exp_code: u8 = if max_abs <= 1.0e-12 {
            127
        } else {
            let needed = (max_abs / 224.0).log2().ceil();
            let biased = (needed + 127.0).clamp(1.0, 254.0);
            let parsed = format!("{biased:.0}").parse::<u8>().unwrap_or(127);
            parsed.clamp(1, 254)
        };
        let scale = f32::from_bits(u32::from(exp_code) << 23);
        scales.push(exp_code);
        for &v in blk {
            weights.push(f32_to_fp8_e4m3(v / scale));
        }
    }
    (weights, scales)
}

fn build_synth_config_json() -> Result<String, Box<dyn StdError>> {
    let cfg = SynthTopConfig {
        dtype: "bfloat16",
        architectures: ["Inkling2LoopForConditionalGeneration"],
        model_type: "inkling2_loop",
        eos_token_id: 200_006,
        text_config: SynthTextConfig {
            model_type: "inkling2_loop_text",
            model_max_length: CONTEXT_LEN,
            torch_dtype: "bfloat16",
            hidden_size: HIDDEN,
            num_hidden_layers: LAYERS,
            vocab_size: VOCAB,
            unpadded_vocab_size: UNPADDED_VOCAB,
            num_attention_heads: Q_HEADS,
            num_key_value_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            swa_num_attention_heads: Q_HEADS,
            swa_num_key_value_heads: KV_HEADS,
            swa_head_dim: HEAD_DIM,
            d_rel: D_REL,
            rel_extent: REL_EXTENT,
            q_bias: false,
            o_bias: false,
            log_scaling_n_floor: 2,
            log_scaling_alpha: 0.2,
            rms_norm_eps: 1.0e-6,
            use_value_norm_no_gamma: true,
            qk_l2_clip_threshold: 12.0,
            rel_l2_clip_threshold: 6.0,
            local_layer_ids: vec![0, 2, 4],
            sconv_kernel_size: SCONV,
            final_logit_softcapping: 30.0,
            sliding_window_size: SWA_WIN,
            n_layers_per_attn_res_block: ATTN_RES_BLOCK,
            attn_res_normalize_values: true,
            n_routed_experts: EXPERTS,
            num_experts_per_tok: TOP_K,
            n_shared_experts: 0,
            intermediate_size: INTER,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            route_scale: 8.0,
            use_gate_bias: true,
            loop_config: SynthLoopConfig {
                core_start: CORE_START,
                core_end: CORE_END,
                num_passes: PASSES,
                gate_rank: GATE_RANK,
                is_varloop: false,
            },
        },
    };
    Ok(serde_json::to_string_pretty(&cfg)?)
}

fn push_blob(
    blobs: &mut Vec<TensorBlob>,
    name: impl Into<String>,
    dtype: DType,
    shape: Vec<usize>,
    bytes: Vec<u8>,
) {
    blobs.push(TensorBlob {
        name: name.into(),
        dtype,
        shape,
        bytes,
    });
}

fn push_synth_trunk(blobs: &mut Vec<TensorBlob>) {
    push_blob(
        blobs,
        "model.llm.embed.weight",
        DType::BF16,
        vec![VOCAB, HIDDEN],
        bf16_bytes(&seeded_vec(VOCAB * HIDDEN, 1.0, 0.35)),
    );
    push_blob(
        blobs,
        "model.llm.embed_norm.weight",
        DType::F32,
        vec![HIDDEN],
        f32_bytes(&vec![1.0f32; HIDDEN]),
    );
    push_blob(
        blobs,
        "model.llm.norm.weight",
        DType::F32,
        vec![HIDDEN],
        f32_bytes(&vec![1.0f32; HIDDEN]),
    );
    push_blob(
        blobs,
        "model.llm.unembed.weight",
        DType::BF16,
        vec![VOCAB, HIDDEN],
        bf16_bytes(&seeded_vec(VOCAB * HIDDEN, 2.0, 0.30)),
    );
    push_blob(
        blobs,
        "model.llm.attn_res.output_query",
        DType::F32,
        vec![HIDDEN],
        f32_bytes(&seeded_vec(HIDDEN, 3.0, 0.25)),
    );
    let core_len = CORE_END - CORE_START;
    push_blob(
        blobs,
        "model.llm.middle_cycle_cross_pass_queries",
        DType::F32,
        vec![2 * core_len, HIDDEN],
        f32_bytes(&seeded_vec(2 * core_len * HIDDEN, 4.0, 0.20)),
    );
    push_blob(
        blobs,
        "model.llm.middle_cycle_cross_pass_kv_queries",
        DType::F32,
        vec![2 * core_len, HIDDEN],
        f32_bytes(&seeded_vec(2 * core_len * HIDDEN, 5.0, 0.20)),
    );
    // Ignored vision + MTP tensors must be skipped without error.
    push_blob(
        blobs,
        "model.visual.proj_in.weight",
        DType::BF16,
        vec![8, 8],
        bf16_bytes(&seeded_vec(64, 99.0, 0.1)),
    );
    push_blob(
        blobs,
        "mtp.norm.weight",
        DType::F32,
        vec![HIDDEN],
        f32_bytes(&vec![1.0f32; HIDDEN]),
    );
}

fn push_synth_layer_attn(blobs: &mut Vec<TensorBlob>, layer: usize, s: f32, lp: &str) {
    let q_dim = Q_HEADS * HEAD_DIM;
    let kv_dim = KV_HEADS * HEAD_DIM;
    let rel_dim = Q_HEADS * D_REL;
    let dyn_conv_out = SCONV * KV_HEADS;
    let is_local = layer.is_multiple_of(2);

    push_blob(
        blobs,
        format!("{lp}.attn.wq_du.weight"),
        DType::BF16,
        vec![q_dim, HIDDEN],
        bf16_bytes(&seeded_vec(q_dim * HIDDEN, s + 0.1, 0.18)),
    );
    push_blob(
        blobs,
        format!("{lp}.attn.wk_dv.weight"),
        DType::BF16,
        vec![kv_dim, HIDDEN],
        bf16_bytes(&seeded_vec(kv_dim * HIDDEN, s + 0.2, 0.18)),
    );
    push_blob(
        blobs,
        format!("{lp}.attn.wv_dv.weight"),
        DType::BF16,
        vec![kv_dim, HIDDEN],
        bf16_bytes(&seeded_vec(kv_dim * HIDDEN, s + 0.3, 0.18)),
    );
    push_blob(
        blobs,
        format!("{lp}.attn.wo_ud.weight"),
        DType::BF16,
        vec![HIDDEN, q_dim],
        bf16_bytes(&seeded_vec(HIDDEN * q_dim, s + 0.4, 0.18)),
    );
    push_blob(
        blobs,
        format!("{lp}.attn.gate_attn.weight"),
        DType::BF16,
        vec![q_dim, HIDDEN],
        bf16_bytes(&seeded_vec(q_dim * HIDDEN, s + 0.5, 0.18)),
    );
    push_blob(
        blobs,
        format!("{lp}.attn.wr_du.weight"),
        DType::BF16,
        vec![rel_dim, HIDDEN],
        bf16_bytes(&seeded_vec(rel_dim * HIDDEN, s + 0.6, 0.18)),
    );
    push_blob(
        blobs,
        format!("{lp}.attn.attn_sink_proj.weight"),
        DType::BF16,
        vec![Q_HEADS, HIDDEN],
        bf16_bytes(&seeded_vec(Q_HEADS * HIDDEN, s + 0.7, 0.15)),
    );
    push_blob(
        blobs,
        format!("{lp}.attn.q_l2_clip.scale"),
        DType::F32,
        vec![Q_HEADS, HEAD_DIM],
        f32_bytes(&vec![1.0f32; Q_HEADS * HEAD_DIM]),
    );
    push_blob(
        blobs,
        format!("{lp}.attn.rel_l2_clip.scale"),
        DType::F32,
        vec![Q_HEADS, D_REL],
        f32_bytes(&vec![1.0f32; Q_HEADS * D_REL]),
    );
    push_blob(
        blobs,
        format!("{lp}.attn.rel_logits_proj.proj"),
        DType::F32,
        vec![D_REL, REL_EXTENT],
        f32_bytes(&seeded_vec(D_REL * REL_EXTENT, s + 0.8, 0.15)),
    );
    push_blob(
        blobs,
        format!("{lp}.attn_sconv.weight"),
        DType::F32,
        vec![HIDDEN, 1, SCONV],
        f32_bytes(&seeded_vec(HIDDEN * SCONV, s + 0.9, 0.2)),
    );

    if is_local {
        push_blob(
            blobs,
            format!("{lp}.attn_norm.weight"),
            DType::F32,
            vec![HIDDEN],
            f32_bytes(&vec![1.0f32; HIDDEN]),
        );
        push_blob(
            blobs,
            format!("{lp}.attn.k_sconv.weight"),
            DType::F32,
            vec![kv_dim, 1, SCONV],
            f32_bytes(&seeded_vec(kv_dim * SCONV, s + 1.0, 0.2)),
        );
        push_blob(
            blobs,
            format!("{lp}.attn.v_sconv.weight"),
            DType::F32,
            vec![kv_dim, 1, SCONV],
            f32_bytes(&seeded_vec(kv_dim * SCONV, s + 1.1, 0.2)),
        );
        if layer > 0 {
            push_blob(
                blobs,
                format!("model.llm.attn_res.attn_queries.{}", layer - 1),
                DType::F32,
                vec![HIDDEN],
                f32_bytes(&seeded_vec(HIDDEN, s + 1.2, 0.2)),
            );
        }
    } else {
        for norm in ["q_input_norm", "k_input_norm", "v_input_norm"] {
            push_blob(
                blobs,
                format!("{lp}.{norm}.weight"),
                DType::F32,
                vec![HIDDEN],
                f32_bytes(&vec![1.0f32; HIDDEN]),
            );
        }
        push_blob(
            blobs,
            format!("{lp}.attn.k_sconv.static_w"),
            DType::F32,
            vec![SCONV, kv_dim],
            f32_bytes(&seeded_vec(SCONV * kv_dim, s + 1.3, 0.2)),
        );
        push_blob(
            blobs,
            format!("{lp}.attn.v_sconv.static_w"),
            DType::F32,
            vec![SCONV, kv_dim],
            f32_bytes(&seeded_vec(SCONV * kv_dim, s + 1.4, 0.2)),
        );
        push_blob(
            blobs,
            format!("{lp}.attn.k_sconv.weight_proj"),
            DType::BF16,
            vec![dyn_conv_out, HIDDEN],
            bf16_bytes(&seeded_vec(dyn_conv_out * HIDDEN, s + 1.5, 0.15)),
        );
        push_blob(
            blobs,
            format!("{lp}.attn.v_sconv.weight_proj"),
            DType::BF16,
            vec![dyn_conv_out, HIDDEN],
            bf16_bytes(&seeded_vec(dyn_conv_out * HIDDEN, s + 1.6, 0.15)),
        );
        push_blob(
            blobs,
            format!("model.llm.attn_res.attn_queries.{}", layer - 1),
            DType::F32,
            vec![3, HIDDEN],
            f32_bytes(&seeded_vec(3 * HIDDEN, s + 1.7, 0.2)),
        );
    }
}

fn push_synth_layer_moe(
    blobs: &mut Vec<TensorBlob>,
    nvfp4_names: &mut Vec<String>,
    mxfp8_names: &mut Vec<String>,
    layer: usize,
    s: f32,
    lp: &str,
) {
    push_blob(
        blobs,
        format!("{lp}.mlp_norm.weight"),
        DType::F32,
        vec![HIDDEN],
        f32_bytes(&vec![1.0f32; HIDDEN]),
    );
    push_blob(
        blobs,
        format!("{lp}.mlp_sconv.weight"),
        DType::F32,
        vec![HIDDEN, 1, SCONV],
        f32_bytes(&seeded_vec(HIDDEN * SCONV, s + 1.8, 0.2)),
    );
    push_blob(
        blobs,
        format!("model.llm.attn_res.mlp_queries.{layer}"),
        DType::F32,
        vec![HIDDEN],
        f32_bytes(&seeded_vec(HIDDEN, s + 1.9, 0.2)),
    );
    push_blob(
        blobs,
        format!("{lp}.mlp.gate.weight"),
        DType::F32,
        vec![EXPERTS, HIDDEN],
        f32_bytes(&seeded_vec(EXPERTS * HIDDEN, s + 2.0, 0.3)),
    );
    push_blob(
        blobs,
        format!("{lp}.mlp.gate.bias"),
        DType::F32,
        vec![EXPERTS],
        f32_bytes(&seeded_vec(EXPERTS, s + 2.1, 0.05)),
    );

    let w13_name = format!("{lp}.mlp.experts.w13_weight");
    let w2_name = format!("{lp}.mlp.experts.w2_weight");
    let w13_vals = seeded_vec(EXPERTS * 2 * INTER * HIDDEN, s + 3.0, 0.25);
    let w2_vals = seeded_vec(EXPERTS * HIDDEN * INTER, s + 4.0, 0.25);

    if layer <= 3 {
        let with_outer = layer <= 2;
        let outer_scales: [f32; EXPERTS] = if with_outer {
            NVFP4_AMAX_BY_EXPERT.map(|a| a / NVFP4_OUTER_DENOM)
        } else {
            [1.0; EXPERTS]
        };
        let (w13_p, w13_s) =
            encode_modelopt_nvfp4(&w13_vals, EXPERTS, 2 * INTER, HIDDEN, &outer_scales);
        let (w2_p, w2_s) = encode_modelopt_nvfp4(&w2_vals, EXPERTS, HIDDEN, INTER, &outer_scales);
        nvfp4_names.push(w13_name.clone());
        nvfp4_names.push(w2_name.clone());
        push_blob(
            blobs,
            &w13_name,
            DType::U8,
            vec![EXPERTS, 2 * INTER, HIDDEN.div_euclid(2)],
            w13_p,
        );
        push_blob(
            blobs,
            format!("{w13_name}_scale"),
            DType::F8E4M3,
            vec![EXPERTS, 2 * INTER, HIDDEN.div_euclid(NVFP4_SUBBLOCK_ELEMS)],
            w13_s,
        );
        push_blob(
            blobs,
            &w2_name,
            DType::U8,
            vec![EXPERTS, HIDDEN, INTER.div_euclid(2)],
            w2_p,
        );
        push_blob(
            blobs,
            format!("{w2_name}_scale"),
            DType::F8E4M3,
            vec![EXPERTS, HIDDEN, INTER.div_euclid(NVFP4_SUBBLOCK_ELEMS)],
            w2_s,
        );
        if with_outer {
            push_blob(
                blobs,
                format!("{w13_name}_amax"),
                DType::F32,
                vec![EXPERTS],
                f32_bytes(&NVFP4_AMAX_BY_EXPERT),
            );
            push_blob(
                blobs,
                format!("{w13_name}_outer_scale_denominator"),
                DType::F32,
                vec![1],
                f32_bytes(&[NVFP4_OUTER_DENOM]),
            );
            push_blob(
                blobs,
                format!("{w2_name}_amax"),
                DType::F32,
                vec![EXPERTS],
                f32_bytes(&NVFP4_AMAX_BY_EXPERT),
            );
            push_blob(
                blobs,
                format!("{w2_name}_outer_scale_denominator"),
                DType::F32,
                vec![1],
                f32_bytes(&[NVFP4_OUTER_DENOM]),
            );
        }
    } else if layer == 4 {
        let (w13_q, w13_s) = encode_modelopt_mxfp8(&w13_vals, EXPERTS, 2 * INTER, HIDDEN);
        let (w2_q, w2_s) = encode_modelopt_mxfp8(&w2_vals, EXPERTS, HIDDEN, INTER);
        mxfp8_names.push(w13_name.clone());
        mxfp8_names.push(w2_name.clone());
        push_blob(
            blobs,
            &w13_name,
            DType::F8E4M3,
            vec![EXPERTS, 2 * INTER, HIDDEN],
            w13_q,
        );
        push_blob(
            blobs,
            format!("{w13_name}_scale"),
            DType::U8,
            vec![EXPERTS, 2 * INTER, HIDDEN.div_euclid(MXFP8_BLOCK_ELEMS)],
            w13_s,
        );
        push_blob(
            blobs,
            &w2_name,
            DType::F8E4M3,
            vec![EXPERTS, HIDDEN, INTER],
            w2_q,
        );
        push_blob(
            blobs,
            format!("{w2_name}_scale"),
            DType::U8,
            vec![EXPERTS, HIDDEN, INTER.div_euclid(MXFP8_BLOCK_ELEMS)],
            w2_s,
        );
    } else {
        push_blob(
            blobs,
            &w13_name,
            DType::BF16,
            vec![EXPERTS, 2 * INTER, HIDDEN],
            bf16_bytes(&w13_vals),
        );
        push_blob(
            blobs,
            &w2_name,
            DType::BF16,
            vec![EXPERTS, HIDDEN, INTER],
            bf16_bytes(&w2_vals),
        );
    }
}

fn push_synth_layer_controllers(blobs: &mut Vec<TensorBlob>, s: f32, lp: &str) {
    for (ci_u16, target) in [(0u16, "attn"), (1, "k"), (2, "v"), (3, "mlp")] {
        let cs = s + 5.0 + f32::from(ci_u16) * 0.1;
        push_blob(
            blobs,
            format!("{lp}.controllers.{target}.down_weight"),
            DType::F32,
            vec![GATE_RANK, 2 * HIDDEN],
            f32_bytes(&seeded_vec(GATE_RANK * 2 * HIDDEN, cs, 0.15)),
        );
        push_blob(
            blobs,
            format!("{lp}.controllers.{target}.forget_weight"),
            DType::F32,
            vec![HIDDEN, GATE_RANK],
            f32_bytes(&seeded_vec(HIDDEN * GATE_RANK, cs + 0.03, 0.15)),
        );
        push_blob(
            blobs,
            format!("{lp}.controllers.{target}.gain_weight"),
            DType::F32,
            vec![HIDDEN, GATE_RANK],
            f32_bytes(&seeded_vec(HIDDEN * GATE_RANK, cs + 0.06, 0.15)),
        );
    }
}

fn build_synth_tensors() -> (Vec<TensorBlob>, SynthQuantConfig) {
    let mut blobs = Vec::new();
    let mut nvfp4_names = Vec::new();
    let mut mxfp8_names = Vec::new();

    push_synth_trunk(&mut blobs);
    for layer_u16 in 0u16..6u16 {
        let layer = usize::from(layer_u16);
        let s = f32::from(layer_u16) * 1.7 + 10.0;
        let lp = format!("model.llm.layers.{layer}");
        push_synth_layer_attn(&mut blobs, layer, s, &lp);
        push_synth_layer_moe(
            &mut blobs,
            &mut nvfp4_names,
            &mut mxfp8_names,
            layer,
            s,
            &lp,
        );
        if (CORE_START..CORE_END).contains(&layer) {
            push_synth_layer_controllers(&mut blobs, s, &lp);
        }
    }

    let quant_cfg = SynthQuantConfig {
        model: SynthQuantModel {
            parameter_groups: vec![
                SynthQuantGroup {
                    weight_transform: "nvfp4_nearest",
                    tensors: nvfp4_names,
                },
                SynthQuantGroup {
                    weight_transform: "mxfp8_nearest",
                    tensors: mxfp8_names,
                },
            ],
        },
    };
    (blobs, quant_cfg)
}

fn write_safetensors_file(path: &Path, blobs: &[TensorBlob]) -> TestResult {
    let mut decls = Vec::with_capacity(blobs.len());
    for b in blobs {
        decls.push(DeclaredTensor::new(
            b.name.clone(),
            b.dtype,
            Shape::new(&b.shape)?,
        )?);
    }
    let file = fs::File::create(path)?;
    let mut writer = SafeTensorsWriter::new(file, decls, BTreeMap::new())?;
    for b in blobs {
        writer.write_tensor(&b.name, &b.bytes)?;
    }
    let (_file, _receipt) = writer.finish_into_inner()?;
    Ok(())
}

fn write_single_checkpoint(dir: &Path) -> TestResult {
    let (blobs, quant_cfg) = build_synth_tensors();
    fs::write(dir.join("config.json"), build_synth_config_json()?)?;
    fs::write(
        dir.join("hf_quant_config.json"),
        serde_json::to_string_pretty(&quant_cfg)?,
    )?;
    write_safetensors_file(&dir.join("model-00001-of-00001.safetensors"), &blobs)?;
    Ok(())
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1.0e-12)
}

fn collect_gpu_devices() -> Vec<(String, Arc<dyn ComputeDevice>)> {
    let mut out: Vec<(String, Arc<dyn ComputeDevice>)> = Vec::new();
    #[cfg(feature = "vulkan")]
    match gpu_compute::vulkan::Context::new() {
        Ok(vk_ctx) => {
            let label = format!("vulkan:{}", vk_ctx.device_name());
            out.push((label, Arc::new(vk_ctx)));
        }
        Err(err) => {
            tracing::debug!(error = %err, "Vulkan GPU device unavailable in this environment");
        }
    }
    #[cfg(feature = "wgpu")]
    {
        let opts = gpu_compute::wgpu::WgpuDeviceOptions {
            shader_bounds_policy: WgpuShaderBoundsPolicy::Checked,
            ..Default::default()
        };
        match gpu_compute::wgpu::WgpuDevice::new_with_options(opts) {
            Ok(dev) => {
                let arc: Arc<dyn ComputeDevice> = Arc::new(dev);
                out.push((format!("wgpu-checked:{:?}", arc.caps().architecture), arc));
            }
            Err(err) => {
                tracing::debug!(error = %err, "wgpu GPU device unavailable in this environment");
            }
        }
    }
    out
}

#[test]
fn test_inkling2_safetensors_nvfp4_and_mxfp8_cpu_vs_gpu_parity() -> TestResult {
    let dir = TempDirGuard::new("parity")?;
    write_single_checkpoint(dir.path())?;
    assert!(is_inkling_safetensors_checkpoint(dir.path()));

    let reader = InklingSafetensorsReader::open(dir.path())?;
    assert_eq!(reader.header().nvfp4_tensor_count, 8);
    assert_eq!(reader.header().mxfp8_tensor_count, 2);
    assert_eq!(reader.unpadded_vocab_size(), UNPADDED_VOCAB);

    // Verify lossless NVFP4 repack matches exact direct modelopt NVFP4 dequantization bit-for-bit.
    let (repacked_raw, elems) = reader.read_expert_raw_bytes("blk.0.ffn_gate_up_exps.weight", 1)?;
    let outer_scale = reader.read_nvfp4_expert_scale("blk.0.ffn_gate_up_exps.weight", 1)?;
    assert!((outer_scale - NVFP4_AMAX_BY_EXPERT[1] / NVFP4_OUTER_DENOM).abs() < 1.0e-6);
    let mut from_repack = vec![0.0f32; elems];
    dequant_nvfp4_row_scaled(&repacked_raw, outer_scale, &mut from_repack)?;
    let direct_f32 = reader.read_expert_slice_f32("blk.0.ffn_gate_up_exps.weight", 1)?;
    assert_eq!(from_repack, direct_f32);

    // Verify layer 3 (NVFP4 without amax/outer_scale_denominator) defaults outer_scale to 1.0.
    let default_outer = reader.read_nvfp4_expert_scale("blk.3.ffn_down_exps.weight", 0)?;
    assert!((default_outer - 1.0).abs() < 1.0e-6);

    // Verify layer 4 MXFP8 expert decodes finite non-zero values.
    let mxfp8_slice = reader.read_expert_slice_f32("blk.4.ffn_gate_up_exps.weight", 2)?;
    assert_eq!(mxfp8_slice.len(), 2 * INTER * HIDDEN);
    assert!(mxfp8_slice.iter().all(|v| v.is_finite()));
    assert!(mxfp8_slice.iter().any(|&v| v.abs() > 1.0e-4));

    // Execute CPU runner (`InklingGgufRunner::open` auto-detects SafeTensors).
    let cpu_runner = InklingGgufRunner::open(dir.path())?;
    assert!(cpu_runner.weight_reader().is_safetensors());
    assert_eq!(cpu_runner.unpadded_vocab_size(), UNPADDED_VOCAB);
    let mut cpu_state = cpu_runner.new_f32_state()?;
    let prompt = [1u32, 4, 7, 2];
    let cpu_prefill = cpu_runner.prefill_prompt(&prompt, &mut cpu_state)?;
    assert_eq!(cpu_prefill.len(), UNPADDED_VOCAB);
    assert!(cpu_prefill.iter().all(|v| v.is_finite()));
    let mut tok = InklingGgufRunner::argmax_token(&cpu_prefill)?;
    let mut cpu_steps = Vec::new();
    let mut cpu_toks = vec![tok];
    for _ in 0..3 {
        let logits = cpu_runner.step_token(tok, &mut cpu_state)?;
        assert!(logits.iter().all(|v| v.is_finite()));
        tok = InklingGgufRunner::argmax_token(&logits)?;
        cpu_toks.push(tok);
        cpu_steps.push(logits);
    }

    // Verify GPU (`wgpu` Vulkan / Lavapipe) parity in both `AllResident` and `StreamedExperts`.
    let gpu_devices = collect_gpu_devices();
    assert!(
        !gpu_devices.is_empty(),
        "Expected at least one wgpu device (hardware Vulkan or Lavapipe) for GPU parity verification"
    );
    for (label, dev) in gpu_devices {
        for mode in [
            InklingGpuResidencyMode::AllResident,
            InklingGpuResidencyMode::StreamedExperts,
        ] {
            let gpu_runner = InklingGpuRunner::open(
                dir.path(),
                Arc::clone(&dev),
                InklingGpuOptions {
                    residency: mode,
                    streamed_expert_slots: (mode == InklingGpuResidencyMode::StreamedExperts)
                        .then_some(3),
                    ..InklingGpuOptions::default()
                },
            )?;
            let mut gpu_state = gpu_runner.new_f32_state()?;
            let gpu_prefill = gpu_runner.prefill_prompt(&prompt, &mut gpu_state)?;
            let prefill_cos = cosine_similarity(&cpu_prefill, &gpu_prefill);
            assert!(
                prefill_cos >= MIN_COSINE_SIMILARITY,
                "[{label}/{mode:?}] prefill cos_sim={prefill_cos} < {MIN_COSINE_SIMILARITY}"
            );
            assert_eq!(
                InklingGgufRunner::argmax_token(&gpu_prefill)?,
                cpu_toks[0],
                "[{label}/{mode:?}] prefill argmax mismatch"
            );
            for (step_idx, want_logits) in cpu_steps.iter().enumerate() {
                let got_logits = gpu_runner.step_token(cpu_toks[step_idx], &mut gpu_state)?;
                let step_cos = cosine_similarity(want_logits, &got_logits);
                assert!(
                    step_cos >= MIN_COSINE_SIMILARITY,
                    "[{label}/{mode:?}] step {step_idx} cos_sim={step_cos} < {MIN_COSINE_SIMILARITY}"
                );
                assert_eq!(
                    InklingGgufRunner::argmax_token(&got_logits)?,
                    cpu_toks[step_idx + 1],
                    "[{label}/{mode:?}] step {step_idx} argmax mismatch"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_inkling2_safetensors_sharded_index_matches_single_file() -> TestResult {
    let single_dir = TempDirGuard::new("single")?;
    write_single_checkpoint(single_dir.path())?;

    let sharded_dir = TempDirGuard::new("sharded")?;
    let (blobs, quant_cfg) = build_synth_tensors();
    fs::write(
        sharded_dir.path().join("config.json"),
        build_synth_config_json()?,
    )?;
    fs::write(
        sharded_dir.path().join("hf_quant_config.json"),
        serde_json::to_string_pretty(&quant_cfg)?,
    )?;
    let mid = blobs.len().div_euclid(2);
    let shard1_name = "model-00001-of-00002.safetensors";
    let shard2_name = "model-00002-of-00002.safetensors";
    write_safetensors_file(&sharded_dir.path().join(shard1_name), &blobs[..mid])?;
    write_safetensors_file(&sharded_dir.path().join(shard2_name), &blobs[mid..])?;
    // Write a standalone mtp.safetensors that must never interfere with text loading.
    write_safetensors_file(
        &sharded_dir.path().join("mtp.safetensors"),
        &[TensorBlob {
            name: "mtp.mask_embed".to_owned(),
            dtype: DType::F32,
            shape: vec![HIDDEN],
            bytes: f32_bytes(&vec![0.5f32; HIDDEN]),
        }],
    )?;
    let mut weight_map = BTreeMap::new();
    for b in &blobs[..mid] {
        weight_map.insert(b.name.clone(), shard1_name.to_owned());
    }
    for b in &blobs[mid..] {
        weight_map.insert(b.name.clone(), shard2_name.to_owned());
    }
    fs::write(
        sharded_dir.path().join("model.safetensors.index.json"),
        serde_json::to_string_pretty(&SynthShardIndex { weight_map })?,
    )?;

    assert!(is_inkling_safetensors_checkpoint(sharded_dir.path()));
    let single_runner = InklingGgufRunner::open_safetensors(single_dir.path())?;
    let sharded_runner = InklingGgufRunner::open_safetensors(sharded_dir.path())?;
    let mut s_state = single_runner.new_f32_state()?;
    let mut m_state = sharded_runner.new_f32_state()?;
    let prompt = [2u32, 5, 9];
    let single_logits = single_runner.prefill_prompt(&prompt, &mut s_state)?;
    let sharded_logits = sharded_runner.prefill_prompt(&prompt, &mut m_state)?;
    assert_eq!(single_logits, sharded_logits);
    Ok(())
}

#[test]
fn test_inkling2_safetensors_rejects_nan_scales_and_corrupt_companions() -> TestResult {
    // 1. Direct codec guards: UE8M0 NaN (255), E4M3 NaN (0x7F), signed NVFP4 scale (0x80).
    let zero_w = vec![0u8; 32];
    let nan_ue8m0 = vec![255u8; 1];
    assert!(matches!(
        dequant_modelopt_mxfp8_expert_f32(&zero_w, &nan_ue8m0, 1, 32, false, "test_mxfp8"),
        Err(FlmError::Tensor(_))
    ));
    let mut nan_e4m3_w = vec![0u8; 32];
    nan_e4m3_w[0] = 0x7F;
    let valid_ue8m0 = vec![127u8; 1];
    assert!(matches!(
        dequant_modelopt_mxfp8_expert_f32(&nan_e4m3_w, &valid_ue8m0, 1, 32, false, "test_mxfp8"),
        Err(FlmError::Tensor(_))
    ));
    let packed_64 = vec![0u8; 32];
    let neg_nvfp4_scale = vec![0x80u8, 0x38, 0x38, 0x38];
    assert!(matches!(
        repack_modelopt_nvfp4_expert(&packed_64, &neg_nvfp4_scale, 1, 64, false, "test_nvfp4"),
        Err(FlmError::Tensor(_))
    ));
    assert!(matches!(
        dequant_modelopt_nvfp4_expert_f32(
            &packed_64,
            &neg_nvfp4_scale,
            1.0,
            1,
            64,
            false,
            "test_nvfp4"
        ),
        Err(FlmError::Tensor(_))
    ));
    // Valid E4M3 byte 0x38 = 1.0, UE8M0 code 0 = 2^-127 (finite subnormal, not NaN).
    let valid_w = vec![0x38u8; 32];
    let exp0_vals = dequant_modelopt_mxfp8_expert_f32(&valid_w, &[0u8], 1, 32, false, "test_exp0")?;
    assert!(exp0_vals.iter().all(|&v| v.to_bits() == 0x0040_0000));
    assert!((fp8_e4m3_to_f32(0x38) - 1.0).abs() < 1.0e-6);

    // 2. Half-missing NVFP4 outer scale (amax present without outer_scale_denominator) fails loudly.
    let bad_dir = TempDirGuard::new("bad_companion")?;
    let (mut blobs, quant_cfg) = build_synth_tensors();
    blobs.retain(|b| b.name != "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator");
    fs::write(
        bad_dir.path().join("config.json"),
        build_synth_config_json()?,
    )?;
    fs::write(
        bad_dir.path().join("hf_quant_config.json"),
        serde_json::to_string_pretty(&quant_cfg)?,
    )?;
    write_safetensors_file(&bad_dir.path().join("model.safetensors"), &blobs)?;
    assert!(matches!(
        InklingSafetensorsReader::open(bad_dir.path()),
        Err(FlmError::MissingTensor(_))
    ));
    Ok(())
}
