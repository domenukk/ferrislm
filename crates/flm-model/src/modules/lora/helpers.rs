//! Canonical PEFT tensor-name parsing, float decoding, multi-adapter block fusion, and
//! architecture-specific (`GQA` output-gate & `Qwen3.5` `KDA`) `LoRA` shape/layout helpers.

use flm_common::{DType, Error, Result};

use super::{LoraDelta, PagedExpertLoraBank};
use crate::{
    loader::constants::{
        PREFIX_BARE_LAYERS, PREFIX_LAYERS, PROJ_B, PROJ_DENSE, PROJ_DOWN, PROJ_F, PROJ_G,
        PROJ_GATE, PROJ_IN_A, PROJ_IN_B, PROJ_IN_QKV, PROJ_IN_Z, PROJ_K, PROJ_KV_B, PROJ_O,
        PROJ_OUT, PROJ_Q, PROJ_Q_B, PROJ_ROUTER_GATE, PROJ_UP, PROJ_V, SUBSTR_ROUTED_EXPERTS,
    },
    model::{AttentionModule, DecoderLayer, MlpModule},
    modules::{
        dense_mlp::DenseMlp, gqa::GqaAttention, kda::KdaAttention, mla::MlaAttention, moe::MoeBlock,
    },
};

/// Hugging Face PEFT base-model tensor prefix (`"base_model.model."`).
pub const PEFT_BASE_MODEL_PREFIX: &str = "base_model.model.";
/// Canonical decoder layer tensor prefix (`"model.layers."`).
pub const MODEL_LAYERS_PREFIX: &str = PREFIX_LAYERS;
/// Bare decoder layer tensor prefix (`"layers."`).
pub const BARE_LAYERS_PREFIX: &str = PREFIX_BARE_LAYERS;
/// Canonical language-model output head target identifier (`"lm_head"`).
pub const CANONICAL_LM_HEAD_TARGET: &str = "lm_head";
/// Accepted PEFT / GGUF target aliases mapping to [`CANONICAL_LM_HEAD_TARGET`].
pub const LM_HEAD_TARGET_ALIASES: [&str; 4] =
    ["lm_head", "model.lm_head", "output", "model.output"];
/// Forbidden routed/shared expert path substring for resident inference `LoRA` deltas.
pub const FORBIDDEN_EXPERTS_SUBSTR: &str = SUBSTR_ROUTED_EXPERTS;

/// `SafeTensors` metadata key for `LoRA` scaling numerator (`"lora_alpha"`).
pub const META_KEY_LORA_ALPHA: &str = "lora_alpha";
/// Alternate `SafeTensors` metadata key for `LoRA` scaling numerator (`"alpha"`).
pub const META_KEY_ALPHA: &str = "alpha";
/// `SafeTensors` metadata key for `LoRA` rank (`"r"`).
pub const META_KEY_R: &str = "r";
/// Alternate `SafeTensors` metadata key for `LoRA` rank (`"rank"`).
pub const META_KEY_RANK: &str = "rank";

/// PEFT uppercase `lora_A.weight` suffix.
pub const SUFFIX_LORA_A_WEIGHT: &str = ".lora_A.weight";
/// PEFT uppercase `lora_B.weight` suffix.
pub const SUFFIX_LORA_B_WEIGHT: &str = ".lora_B.weight";
/// Lowercase `lora_a.weight` suffix.
pub const SUFFIX_LORA_A_LOWER_WEIGHT: &str = ".lora_a.weight";
/// Lowercase `lora_b.weight` suffix.
pub const SUFFIX_LORA_B_LOWER_WEIGHT: &str = ".lora_b.weight";
/// Uppercase `.lora_A` suffix.
pub const SUFFIX_LORA_A_UPPER: &str = ".lora_A";
/// Uppercase `.lora_B` suffix.
pub const SUFFIX_LORA_B_UPPER: &str = ".lora_B";
/// Lowercase `.lora_a` suffix.
pub const SUFFIX_LORA_A_LOWER: &str = ".lora_a";
/// Lowercase `.lora_b` suffix.
pub const SUFFIX_LORA_B_LOWER: &str = ".lora_b";

/// Bare single-head `lora_A` tensor keys normalizing to [`CANONICAL_LM_HEAD_TARGET`].
pub const BARE_LORA_A_KEYS: [&str; 4] = ["lora_A.weight", "lora_A", "lora_a.weight", "lora_a"];
/// Bare single-head `lora_B` tensor keys normalizing to [`CANONICAL_LM_HEAD_TARGET`].
pub const BARE_LORA_B_KEYS: [&str; 4] = ["lora_B.weight", "lora_B", "lora_b.weight", "lora_b"];

/// Number of interleaved `(query, gate)` halves per head on gated `GQA` `q_proj`.
pub const GATE_INTERLEAVE_FACTOR: usize = 2;
/// Number of `Q` and `K` segments packed ahead of `V` inside fused `KDA` `in_proj_qkv`.
pub const FUSED_QK_SPLITS: usize = 2;

const F32_ELEM_BYTES: usize = 4;
const F16_ELEM_BYTES: usize = 2;
const UNIT_FUSED_SCALE: f32 = 1.0;

/// Matrix role of a parsed `LoRA` tensor within a low-rank `(A, B)` pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoraMatrixRole {
    /// Down-projection matrix `lora_A` of shape `[rank, in_features]`.
    DownA,
    /// Up-projection matrix `lora_B` of shape `[out_features, rank]`.
    UpB,
}

/// Element byte width for supported `LoRA` floating-point `SafeTensors` dtypes (`F32`, `F16`, `BF16`).
///
/// # Errors
/// Returns [`Error::Config`] if `dtype` is not one of `"F32"`, `"F16"`, or `"BF16"`.
pub fn lora_safetensors_dtype_bytes(dtype: &str) -> Result<usize> {
    match dtype {
        "F32" => Ok(F32_ELEM_BYTES),
        "F16" | "BF16" => Ok(F16_ELEM_BYTES),
        other => Err(Error::Config(format!(
            "Unsupported LoRA tensor dtype '{other}': expected F32, F16, or BF16"
        ))),
    }
}

/// Decode raw little-endian `F32`, `BF16`, or `F16` `LoRA` tensor bytes into `Vec<f32>`.
///
/// # Errors
/// Returns [`Error::Config`] if `dtype` is unsupported or `raw.len()` is not aligned to the dtype width.
pub fn decode_lora_float_bytes(tensor_name: &str, dtype: DType, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        DType::F32 => {
            let (chunks, rem) = raw.as_chunks::<F32_ELEM_BYTES>();
            if !rem.is_empty() {
                return Err(Error::Config(format!(
                    "LoRA F32 tensor '{tensor_name}' byte length {} is not a multiple of {F32_ELEM_BYTES}",
                    raw.len()
                )));
            }
            Ok(chunks.iter().map(|&c| f32::from_le_bytes(c)).collect())
        }
        DType::BF16 => {
            let (chunks, rem) = raw.as_chunks::<F16_ELEM_BYTES>();
            if !rem.is_empty() {
                return Err(Error::Config(format!(
                    "LoRA BF16 tensor '{tensor_name}' byte length {} is not a multiple of {F16_ELEM_BYTES}",
                    raw.len()
                )));
            }
            Ok(chunks
                .iter()
                .map(|&c| half::bf16::from_le_bytes(c).to_f32())
                .collect())
        }
        DType::F16 => {
            let (chunks, rem) = raw.as_chunks::<F16_ELEM_BYTES>();
            if !rem.is_empty() {
                return Err(Error::Config(format!(
                    "LoRA F16 tensor '{tensor_name}' byte length {} is not a multiple of {F16_ELEM_BYTES}",
                    raw.len()
                )));
            }
            Ok(chunks
                .iter()
                .map(|&c| half::f16::from_le_bytes(c).to_f32())
                .collect())
        }
        other => Err(Error::Config(format!(
            "Unsupported LoRA tensor dtype {other:?} for '{tensor_name}'"
        ))),
    }
}

/// Parse a raw `SafeTensors` / PEFT tensor key into `(canonical_target, LoraMatrixRole)`.
///
/// Normalizes `base_model.model.*`, bare `layers.*`, and `lm_head` aliases (`model.lm_head`,
/// `output`, `model.output`, and bare `lora_A`/`lora_B`).
///
/// # Errors
/// Returns [`Error::Config`] if `raw_name` does not end with a recognized `lora_A`/`lora_B` suffix.
pub fn parse_peft_lora_tensor_name(raw_name: &str) -> Result<(String, LoraMatrixRole)> {
    let stripped = raw_name
        .strip_prefix(PEFT_BASE_MODEL_PREFIX)
        .unwrap_or(raw_name);
    if BARE_LORA_A_KEYS.contains(&stripped) {
        return Ok((CANONICAL_LM_HEAD_TARGET.to_owned(), LoraMatrixRole::DownA));
    }
    if BARE_LORA_B_KEYS.contains(&stripped) {
        return Ok((CANONICAL_LM_HEAD_TARGET.to_owned(), LoraMatrixRole::UpB));
    }
    let suffix_table: [(&str, LoraMatrixRole); 8] = [
        (SUFFIX_LORA_A_WEIGHT, LoraMatrixRole::DownA),
        (SUFFIX_LORA_B_WEIGHT, LoraMatrixRole::UpB),
        (SUFFIX_LORA_A_LOWER_WEIGHT, LoraMatrixRole::DownA),
        (SUFFIX_LORA_B_LOWER_WEIGHT, LoraMatrixRole::UpB),
        (SUFFIX_LORA_A_UPPER, LoraMatrixRole::DownA),
        (SUFFIX_LORA_B_UPPER, LoraMatrixRole::UpB),
        (SUFFIX_LORA_A_LOWER, LoraMatrixRole::DownA),
        (SUFFIX_LORA_B_LOWER, LoraMatrixRole::UpB),
    ];
    for (suffix, role) in suffix_table {
        if let Some(base) = stripped.strip_suffix(suffix) {
            if base.is_empty() {
                return Err(Error::Config(format!(
                    "LoRA tensor '{raw_name}' has empty target prefix"
                )));
            }
            let canonical = if base.starts_with(BARE_LAYERS_PREFIX) {
                format!("model.{base}")
            } else if LM_HEAD_TARGET_ALIASES.contains(&base) {
                CANONICAL_LM_HEAD_TARGET.to_owned()
            } else {
                base.to_owned()
            };
            return Ok((canonical, role));
        }
    }
    Err(Error::Config(format!(
        "Unrecognized LoRA tensor name '{raw_name}': expected paired '*.lora_A[.weight]' and '*.lora_B[.weight]'"
    )))
}

/// Deinterleave per-head `[q_h, gate_h]` rows of a gated-`GQA` `q_proj` `lora_B` matrix into
/// planar `[q_0..q_{H-1}, gate_0..gate_{H-1}]` layout matching `GqaAttention::q_proj`.
#[must_use]
pub fn deinterleave_gate_lora_b(
    lora_b: &[f32],
    num_heads: usize,
    head_dim: usize,
    rank: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(lora_b.len());
    let head_stride = head_dim.saturating_mul(GATE_INTERLEAVE_FACTOR);
    for head in 0..num_heads {
        let start = head.saturating_mul(head_stride).saturating_mul(rank);
        let end = start.saturating_add(head_dim.saturating_mul(rank));
        if let Some(slice) = lora_b.get(start..end) {
            out.extend_from_slice(slice);
        }
    }
    for head in 0..num_heads {
        let start = head
            .saturating_mul(head_stride)
            .saturating_add(head_dim)
            .saturating_mul(rank);
        let end = start.saturating_add(head_dim.saturating_mul(rank));
        if let Some(slice) = lora_b.get(start..end) {
            out.extend_from_slice(slice);
        }
    }
    out
}

/// Replicate each of `num_blocks` row blocks (of `block_rows * rank` floats) `repeats` times to
/// match head-expanded `Qwen3.5` `KDA` projection rows.
#[must_use]
pub fn replicate_lora_b_blocks(
    src: &[f32],
    num_blocks: usize,
    block_rows: usize,
    repeats: usize,
    rank: usize,
) -> Vec<f32> {
    let block_floats = block_rows.saturating_mul(rank);
    let mut out = Vec::with_capacity(
        num_blocks
            .saturating_mul(repeats)
            .saturating_mul(block_floats),
    );
    for block in src.chunks_exact(block_floats).take(num_blocks) {
        for _ in 0..repeats {
            out.extend_from_slice(block);
        }
    }
    out
}

/// Validated `Qwen3.5` `KDA` `in_proj_qkv` grouped-key head geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KdaQkvLoraShape {
    /// Stored key/query head count (`key_heads <= value_heads`, `value_heads % key_heads == 0`).
    pub key_heads: usize,
    /// Per-head channel width (`expanded_rows / value_heads`).
    pub head_dim: usize,
    /// Replication factor per key/query head (`value_heads / key_heads`).
    pub expand_factor: usize,
    /// Unexpanded row count for each of `Q` and `K` (`key_heads * head_dim`).
    pub stored_qk_rows: usize,
    /// Expanded row count for `Q`, `K`, and `V` (`value_heads * head_dim`).
    pub expanded_rows: usize,
}

/// Split and head-expanded `(q_b, k_b, v_b)` matrices derived from a fused `KDA` `in_proj_qkv` `lora_B`.
#[derive(Debug, Clone)]
pub struct ExpandedKdaQkvLoraB {
    /// Expanded `q_proj` up-projection matrix `[expanded_rows, rank]`.
    pub q_b: Vec<f32>,
    /// Expanded `k_proj` up-projection matrix `[expanded_rows, rank]`.
    pub k_b: Vec<f32>,
    /// `v_proj` up-projection matrix `[expanded_rows, rank]`.
    pub v_b: Vec<f32>,
    /// Expanded row count of each output matrix.
    pub expanded_rows: usize,
}

/// Validate `(in_features, fused_out_rows)` for a `Qwen3.5` / `KDA` fused `in_proj_qkv` `LoRA`
/// target, supporting both `key_heads == value_heads` and grouped `key_heads < value_heads`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on any `in_features`, `head_dim`, or `key_heads` mismatch.
pub fn validate_kda_in_proj_qkv_dims(
    kda: &KdaAttention,
    target: &str,
    in_features: usize,
    fused_out_rows: usize,
) -> Result<KdaQkvLoraShape> {
    let expected_in = kda.q_proj.in_features;
    if in_features != expected_in {
        return Err(Error::InvalidShape(format!(
            "LoRA '{target}' input dimension mismatch: got {in_features}, expected {expected_in}"
        )));
    }
    let expanded_rows = kda.q_proj.out_features;
    let value_heads = kda.b_proj.out_features;
    if expanded_rows == 0
        || value_heads == 0
        || !expanded_rows.is_multiple_of(value_heads)
        || kda.k_proj.out_features != expanded_rows
        || kda.v_proj.out_features != expanded_rows
    {
        return Err(Error::InvalidShape(format!(
            "LoRA '{target}' targets KDA layer with incompatible Q/K/V/B dims ({expanded_rows}, {}, {}, {value_heads})",
            kda.k_proj.out_features, kda.v_proj.out_features
        )));
    }
    let head_dim = expanded_rows.div_euclid(value_heads);
    if fused_out_rows <= expanded_rows {
        return Err(Error::InvalidShape(format!(
            "LoRA '{target}' fused in_proj_qkv out_features {fused_out_rows} must exceed value rows {expanded_rows}"
        )));
    }
    let qk_total = fused_out_rows - expanded_rows;
    if !qk_total.is_multiple_of(FUSED_QK_SPLITS) {
        return Err(Error::InvalidShape(format!(
            "LoRA '{target}' fused in_proj_qkv Q+K rows {qk_total} is not divisible by {FUSED_QK_SPLITS}"
        )));
    }
    let stored_qk_rows = qk_total.div_euclid(FUSED_QK_SPLITS);
    if stored_qk_rows == 0
        || stored_qk_rows > expanded_rows
        || !stored_qk_rows.is_multiple_of(head_dim)
    {
        return Err(Error::InvalidShape(format!(
            "LoRA '{target}' in_proj_qkv Q/K rows {stored_qk_rows} invalid for expanded_rows={expanded_rows}, head_dim={head_dim}"
        )));
    }
    let key_heads = stored_qk_rows.div_euclid(head_dim);
    if key_heads == 0 || !value_heads.is_multiple_of(key_heads) {
        return Err(Error::InvalidShape(format!(
            "LoRA '{target}' in_proj_qkv key_heads {key_heads} does not divide value_heads {value_heads}"
        )));
    }
    let expand_factor = value_heads.div_euclid(key_heads);
    Ok(KdaQkvLoraShape {
        key_heads,
        head_dim,
        expand_factor,
        stored_qk_rows,
        expanded_rows,
    })
}

/// Split and replicate a fused `Qwen3.5` `KDA` `in_proj_qkv` `lora_B` tensor into `(q_b, k_b, v_b)`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions or buffer lengths are invalid.
pub fn expand_kda_in_proj_qkv_lora_b(
    kda: &KdaAttention,
    target: &str,
    in_features: usize,
    rank: usize,
    lora_b: &[f32],
) -> Result<ExpandedKdaQkvLoraB> {
    if rank == 0 || !lora_b.len().is_multiple_of(rank) {
        return Err(Error::InvalidShape(format!(
            "LoRA '{target}' in_proj_qkv B length {} is not a positive multiple of rank {rank}",
            lora_b.len()
        )));
    }
    let fused_rows = lora_b.len().div_euclid(rank);
    let shape = validate_kda_in_proj_qkv_dims(kda, target, in_features, fused_rows)?;
    let qk_floats = shape.stored_qk_rows.saturating_mul(rank);
    let qk_pair_floats = qk_floats.saturating_mul(FUSED_QK_SPLITS);
    let total_floats = qk_pair_floats.saturating_add(shape.expanded_rows.saturating_mul(rank));
    let (Some(q_src), Some(k_src), Some(v_src)) = (
        lora_b.get(..qk_floats),
        lora_b.get(qk_floats..qk_pair_floats),
        lora_b.get(qk_pair_floats..total_floats),
    ) else {
        return Err(Error::InvalidShape(format!(
            "LoRA '{target}' in_proj_qkv B slice length {} shorter than {total_floats}",
            lora_b.len()
        )));
    };
    let q_b = if shape.expand_factor == 1 {
        q_src.to_vec()
    } else {
        replicate_lora_b_blocks(
            q_src,
            shape.key_heads,
            shape.head_dim,
            shape.expand_factor,
            rank,
        )
    };
    let k_b = if shape.expand_factor == 1 {
        k_src.to_vec()
    } else {
        replicate_lora_b_blocks(
            k_src,
            shape.key_heads,
            shape.head_dim,
            shape.expand_factor,
            rank,
        )
    };
    Ok(ExpandedKdaQkvLoraB {
        q_b,
        k_b,
        v_b: v_src.to_vec(),
        expanded_rows: shape.expanded_rows,
    })
}

/// Validate `(in_features, out_rows)` for `Qwen3.5` `KDA` `in_proj_a`.
///
/// Returns the per-row repetition factor `head_dim` when `out_rows == value_heads`, or `1` when
/// already expanded to `f_proj.out_features`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `in_features` or `out_rows` is incompatible with `kda`.
pub fn validate_kda_in_proj_a_dims(
    kda: &KdaAttention,
    target: &str,
    in_features: usize,
    out_rows: usize,
) -> Result<usize> {
    let expected_in = kda.f_proj.in_features;
    if in_features != expected_in {
        return Err(Error::InvalidShape(format!(
            "LoRA '{target}' input dimension mismatch: got {in_features}, expected {expected_in}"
        )));
    }
    let expanded_rows = kda.f_proj.out_features;
    let value_heads = kda.b_proj.out_features;
    if out_rows == expanded_rows && expanded_rows > 0 {
        return Ok(1);
    }
    if value_heads > 0
        && expanded_rows > 0
        && out_rows == value_heads
        && expanded_rows.is_multiple_of(value_heads)
    {
        return Ok(expanded_rows.div_euclid(value_heads));
    }
    Err(Error::InvalidShape(format!(
        "LoRA '{target}' in_proj_a output dimension mismatch: got {out_rows}, expected value_heads={value_heads} or expanded_rows={expanded_rows}"
    )))
}

/// Expand a `Qwen3.5` `KDA` `in_proj_a` `lora_B` matrix (`[value_heads, rank]` or
/// `[f_proj.out_features, rank]`) to `[f_proj.out_features, rank]`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions or buffer lengths mismatch `kda`.
pub fn expand_kda_in_proj_a_lora_b(
    kda: &KdaAttention,
    target: &str,
    in_features: usize,
    rank: usize,
    lora_b: &[f32],
) -> Result<Vec<f32>> {
    if rank == 0 || !lora_b.len().is_multiple_of(rank) {
        return Err(Error::InvalidShape(format!(
            "LoRA '{target}' in_proj_a B length {} is not a positive multiple of rank {rank}",
            lora_b.len()
        )));
    }
    let out_rows = lora_b.len().div_euclid(rank);
    let repeats = validate_kda_in_proj_a_dims(kda, target, in_features, out_rows)?;
    if repeats == 1 {
        Ok(lora_b.to_vec())
    } else {
        Ok(replicate_lora_b_blocks(lora_b, out_rows, 1, repeats, rank))
    }
}

/// Borrowed descriptor for installing or block-fusing a scaled low-rank delta into a module slot.
#[derive(Debug, Clone, Copy)]
pub struct ScaledLoraSlice<'a> {
    /// Canonical target identifier for diagnostics.
    pub target: &'a str,
    /// Input feature width (`lora_a` columns).
    pub in_features: usize,
    /// Output feature width (`lora_b` rows).
    pub out_features: usize,
    /// Low-rank bottleneck width `r`.
    pub rank: usize,
    /// Row-major down-projection matrix `A: [rank, in_features]`.
    pub lora_a: &'a [f32],
    /// Row-major up-projection matrix `B: [out_features, rank]`.
    pub lora_b: &'a [f32],
    /// Effective scalar multiplier `(alpha / r) * request_scale`.
    pub effective_scale: f32,
}

/// Install `input` into `slot`, or block-fuse it with an existing [`LoraDelta`].
///
/// Fusion stacks `A` rows (`[r1 + r2, in]`) and concatenates pre-scaled `B` columns
/// (`[out, r1 + r2]`, `scale = 1.0`), preserving linearity:
/// `s1 * B1 * (A1 * x) + s2 * B2 * (A2 * x) == [s1 * B1, s2 * B2] * [A1; A2] * x`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::Tensor`] on dimension mismatch, rank overflow, or
/// forbidden target path.
pub fn fuse_or_set_lora_delta(
    slot: &mut Option<LoraDelta>,
    input: ScaledLoraSlice<'_>,
) -> Result<()> {
    if input.effective_scale == 0.0 {
        return Ok(());
    }
    let Some(prev) = slot.take() else {
        let delta = LoraDelta::new_with_scale(
            input.target,
            input.in_features,
            input.out_features,
            input.effective_scale,
            input.lora_a.to_vec(),
            input.lora_b.to_vec(),
        )?;
        *slot = Some(delta);
        return Ok(());
    };
    if prev.in_features != input.in_features || prev.out_features != input.out_features {
        return Err(Error::InvalidShape(format!(
            "Cannot fuse LoRA deltas on '{}' with mismatched dims ({}, {}) vs ({}, {})",
            input.target,
            prev.in_features,
            prev.out_features,
            input.in_features,
            input.out_features
        )));
    }
    let combined_rank = prev.rank.checked_add(input.rank).ok_or_else(|| {
        Error::InvalidShape(format!("Combined LoRA rank overflow on '{}'", input.target))
    })?;
    let down_elems = combined_rank
        .checked_mul(input.in_features)
        .ok_or_else(|| {
            Error::InvalidShape(format!("Combined LoRA A overflow on '{}'", input.target))
        })?;
    let up_elems = input
        .out_features
        .checked_mul(combined_rank)
        .ok_or_else(|| {
            Error::InvalidShape(format!("Combined LoRA B overflow on '{}'", input.target))
        })?;
    let mut fused_down = Vec::with_capacity(down_elems);
    fused_down.extend_from_slice(&prev.lora_a);
    fused_down.extend_from_slice(input.lora_a);

    let mut fused_up = Vec::with_capacity(up_elems);
    for (prev_row, new_row) in prev
        .lora_b
        .chunks_exact(prev.rank)
        .zip(input.lora_b.chunks_exact(input.rank))
    {
        for &val in prev_row {
            fused_up.push(val * prev.scale);
        }
        for &val in new_row {
            fused_up.push(val * input.effective_scale);
        }
    }
    let fused = LoraDelta::new_with_scale(
        input.target,
        input.in_features,
        input.out_features,
        UNIT_FUSED_SCALE,
        fused_down,
        fused_up,
    )?;
    *slot = Some(fused);
    Ok(())
}

fn check_exact_io(
    target: &str,
    in_features: usize,
    out_features: usize,
    expected_in: usize,
    expected_out: usize,
) -> Result<()> {
    if in_features != expected_in {
        return Err(Error::InvalidShape(format!(
            "LoRA '{target}' input dimension mismatch: got {in_features}, expected {expected_in}"
        )));
    }
    if out_features != expected_out {
        return Err(Error::InvalidShape(format!(
            "LoRA '{target}' output dimension mismatch: got {out_features}, expected {expected_out}"
        )));
    }
    Ok(())
}

/// Validate that `(in_features, out_features)` match `module` on decoder `layer`.
///
/// Supports grouped-key `Qwen3.5` `KDA` `in_proj_qkv` (`key_heads <= value_heads`) and `in_proj_a`
/// (`value_heads` or `value_heads * head_dim`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `module` is unsupported on `layer` or dimensions mismatch.
pub fn validate_layer_lora_proj_dims(
    layer: &DecoderLayer,
    target: &str,
    module: &str,
    in_features: usize,
    out_features: usize,
) -> Result<()> {
    let layer_idx = layer.layer_idx.get();
    let expected: Option<(usize, usize)> = match module {
        PROJ_GATE | PROJ_UP => match &layer.mlp {
            MlpModule::Dense(d) => Some((d.gate_proj.in_features, d.gate_proj.out_features)),
            MlpModule::Moe(_) => None,
        },
        PROJ_DOWN => match &layer.mlp {
            MlpModule::Dense(d) => Some((d.down_proj.in_features, d.down_proj.out_features)),
            MlpModule::Moe(_) => None,
        },
        PROJ_ROUTER_GATE => match &layer.mlp {
            MlpModule::Moe(moe) => Some((moe.hidden_size, moe.num_experts)),
            MlpModule::Dense(_) => None,
        },
        attn_mod => match &layer.attention {
            AttentionModule::Gqa(gqa) => match attn_mod {
                PROJ_Q => Some((gqa.q_proj.in_features, gqa.q_proj.out_features)),
                PROJ_K => Some((gqa.k_proj.in_features, gqa.k_proj.out_features)),
                PROJ_V => Some((gqa.v_proj.in_features, gqa.v_proj.out_features)),
                PROJ_O => Some((gqa.o_proj.in_features, gqa.o_proj.out_features)),
                _ => None,
            },
            AttentionModule::Mla(mla) => match attn_mod {
                PROJ_Q_B => Some((mla.q_b_proj.in_features, mla.q_b_proj.out_features)),
                PROJ_KV_B => Some((mla.kv_b_proj.in_features, mla.kv_b_proj.out_features)),
                PROJ_G => mla.g_proj.as_ref().map(|g| (g.in_features, g.out_features)),
                PROJ_DENSE | PROJ_O => Some((mla.dense.in_features, mla.dense.out_features)),
                _ => None,
            },
            AttentionModule::Kda(kda) => match attn_mod {
                PROJ_IN_QKV => {
                    validate_kda_in_proj_qkv_dims(kda, target, in_features, out_features)?;
                    return Ok(());
                }
                PROJ_IN_A => {
                    validate_kda_in_proj_a_dims(kda, target, in_features, out_features)?;
                    return Ok(());
                }
                PROJ_Q => Some((kda.q_proj.in_features, kda.q_proj.out_features)),
                PROJ_K => Some((kda.k_proj.in_features, kda.k_proj.out_features)),
                PROJ_V => Some((kda.v_proj.in_features, kda.v_proj.out_features)),
                PROJ_F => Some((kda.f_proj.in_features, kda.f_proj.out_features)),
                PROJ_B | PROJ_IN_B => Some((kda.b_proj.in_features, kda.b_proj.out_features)),
                PROJ_G | PROJ_IN_Z => Some((kda.g_proj.in_features, kda.g_proj.out_features)),
                PROJ_O | PROJ_OUT => Some((kda.o_proj.in_features, kda.o_proj.out_features)),
                _ => None,
            },
            AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => None,
        },
    };
    let (exp_in, exp_out) = expected.ok_or_else(|| {
        Error::InvalidShape(format!(
            "LoRA '{target}' targets unsupported projection '{module}' on layer {layer_idx}"
        ))
    })?;
    check_exact_io(target, in_features, out_features, exp_in, exp_out)
}

/// Attach or block-fuse a validated [`ScaledLoraSlice`] onto `layer`'s `module` projection.
///
/// Performs gated-`GQA` `q_proj` deinterleaving and `Qwen3.5` `KDA` `in_proj_qkv` / `in_proj_a`
/// head replication transparently.
///
/// # Errors
/// Returns [`Error::InvalidShape`] or [`Error::Tensor`] if `module` or shapes are incompatible.
pub fn attach_scaled_lora_to_layer(
    layer: &mut DecoderLayer,
    module: &str,
    input: ScaledLoraSlice<'_>,
) -> Result<()> {
    if matches!(module, PROJ_GATE | PROJ_UP | PROJ_DOWN) {
        let MlpModule::Dense(dense) = &mut layer.mlp else {
            return Err(Error::InvalidShape(format!(
                "LoRA target '{}' targets dense MLP on an MoE layer",
                input.target
            )));
        };
        return attach_to_dense(dense, module, input);
    }
    if module == PROJ_ROUTER_GATE {
        let MlpModule::Moe(moe) = &mut layer.mlp else {
            return Err(Error::InvalidShape(format!(
                "LoRA target '{}' targets MoE router gate on a dense MLP layer",
                input.target
            )));
        };
        return attach_to_moe_router_gate(moe, input);
    }
    match &mut layer.attention {
        AttentionModule::Gqa(gqa) => attach_to_gqa(gqa, module, input),
        AttentionModule::Mla(mla) => attach_to_mla(mla, module, input),
        AttentionModule::Kda(kda) => attach_to_kda(kda, module, input),
        AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => {
            Err(Error::InvalidShape(format!(
                "LoRA target '{}' cannot attach to Mamba2/Rwkv7 recurrent layer {}",
                input.target,
                layer.layer_idx.get()
            )))
        }
    }
}

fn attach_to_dense(dense: &mut DenseMlp, module: &str, input: ScaledLoraSlice<'_>) -> Result<()> {
    let slot = match module {
        PROJ_GATE => &mut dense.gate_lora,
        PROJ_UP => &mut dense.up_lora,
        PROJ_DOWN => &mut dense.down_lora,
        other => {
            return Err(Error::InvalidShape(format!(
                "Unsupported DenseMlp LoRA module '{other}' for '{}'",
                input.target
            )));
        }
    };
    fuse_or_set_lora_delta(slot, input)
}

fn attach_to_moe_router_gate(moe: &mut MoeBlock, input: ScaledLoraSlice<'_>) -> Result<()> {
    check_exact_io(
        input.target,
        input.in_features,
        input.out_features,
        moe.hidden_size,
        moe.num_experts,
    )?;
    if let Some(ref mut bank) = moe.paged_lora_bank {
        let mut slot = Some(bank.router_gate_lora.clone());
        fuse_or_set_lora_delta(&mut slot, input)?;
        if let Some(fused) = slot {
            bank.router_gate_lora = fused;
        }
        return Ok(());
    }
    let mut slot = None;
    fuse_or_set_lora_delta(&mut slot, input)?;
    let router_gate_lora = slot.ok_or_else(|| {
        Error::InvalidShape(format!(
            "Failed to construct MoE router gate LoRA delta for '{}'",
            input.target
        ))
    })?;
    moe.paged_lora_bank = Some(PagedExpertLoraBank {
        layer_idx: moe.layer_id.get(),
        hidden_size: moe.hidden_size,
        num_experts: moe.num_experts,
        top_k: moe.top_k,
        router_gate_lora,
        expert_adapters: Vec::new(),
    });
    Ok(())
}

fn attach_to_gqa(gqa: &mut GqaAttention, module: &str, input: ScaledLoraSlice<'_>) -> Result<()> {
    if module == PROJ_Q && gqa.attn_output_gate {
        let reordered =
            deinterleave_gate_lora_b(input.lora_b, gqa.num_heads, gqa.head_dim, input.rank);
        return fuse_or_set_lora_delta(
            &mut gqa.q_lora,
            ScaledLoraSlice {
                lora_b: &reordered,
                ..input
            },
        );
    }
    let slot = match module {
        PROJ_Q => &mut gqa.q_lora,
        PROJ_K => &mut gqa.k_lora,
        PROJ_V => &mut gqa.v_lora,
        PROJ_O => &mut gqa.o_lora,
        other => {
            return Err(Error::InvalidShape(format!(
                "Unsupported GQA LoRA module '{other}' for '{}'",
                input.target
            )));
        }
    };
    fuse_or_set_lora_delta(slot, input)
}

fn attach_to_mla(mla: &mut MlaAttention, module: &str, input: ScaledLoraSlice<'_>) -> Result<()> {
    let slot = match module {
        PROJ_Q_B => &mut mla.q_b_lora,
        PROJ_KV_B => &mut mla.kv_b_lora,
        PROJ_G => &mut mla.g_lora,
        PROJ_DENSE | PROJ_O => &mut mla.dense_lora,
        other => {
            return Err(Error::InvalidShape(format!(
                "Unsupported MLA LoRA module '{other}' for '{}'",
                input.target
            )));
        }
    };
    fuse_or_set_lora_delta(slot, input)
}

fn attach_to_kda(kda: &mut KdaAttention, module: &str, input: ScaledLoraSlice<'_>) -> Result<()> {
    if module == PROJ_IN_QKV {
        let expanded = expand_kda_in_proj_qkv_lora_b(
            kda,
            input.target,
            input.in_features,
            input.rank,
            input.lora_b,
        )?;
        for (slot, sub_b) in [
            (&mut kda.q_lora, expanded.q_b.as_slice()),
            (&mut kda.k_lora, expanded.k_b.as_slice()),
            (&mut kda.v_lora, expanded.v_b.as_slice()),
        ] {
            fuse_or_set_lora_delta(
                slot,
                ScaledLoraSlice {
                    out_features: expanded.expanded_rows,
                    lora_b: sub_b,
                    ..input
                },
            )?;
        }
        return Ok(());
    }
    if module == PROJ_IN_A {
        let expanded_b = expand_kda_in_proj_a_lora_b(
            kda,
            input.target,
            input.in_features,
            input.rank,
            input.lora_b,
        )?;
        return fuse_or_set_lora_delta(
            &mut kda.f_lora,
            ScaledLoraSlice {
                out_features: kda.f_proj.out_features,
                lora_b: &expanded_b,
                ..input
            },
        );
    }
    let slot = match module {
        PROJ_Q => &mut kda.q_lora,
        PROJ_K => &mut kda.k_lora,
        PROJ_V => &mut kda.v_lora,
        PROJ_F => &mut kda.f_lora,
        PROJ_B | PROJ_IN_B => &mut kda.b_lora,
        PROJ_G | PROJ_IN_Z => &mut kda.g_lora,
        PROJ_O | PROJ_OUT => &mut kda.o_lora,
        other => {
            return Err(Error::InvalidShape(format!(
                "Unsupported KDA LoRA module '{other}' for '{}'",
                input.target
            )));
        }
    };
    fuse_or_set_lora_delta(slot, input)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ModelConfig,
        loader::make_dummy_model,
        modules::{
            kda::{KdaAttention, KdaCpuWeights, KdaProjections},
            linear::QuantLinear,
            lora::LoraActivation,
            norm::RmsNorm,
        },
    };

    fn make_qwen_kda(hidden: usize, value_heads: usize, head_dim: usize) -> KdaAttention {
        let proj = value_heads * head_dim;
        let gs = crate::constants::QUANT_GROUP_SIZE;
        let ql = |i, o| QuantLinear::zeros_with_group_size(i, o, gs);
        let mut kda = KdaAttention::new(
            KdaProjections {
                q_proj: ql(hidden, proj),
                k_proj: ql(hidden, proj),
                v_proj: ql(hidden, proj),
                f_proj: ql(hidden, proj),
                b_proj: ql(hidden, value_heads),
                g_proj: ql(hidden, proj),
                o_proj: ql(proj, hidden),
            },
            KdaCpuWeights {
                q_conv_weight: vec![0.1_f32; proj * 4],
                k_conv_weight: vec![0.1_f32; proj * 4],
                v_conv_weight: vec![0.1_f32; proj * 4],
                a_log: vec![0.0_f32; value_heads],
                dt_bias: vec![0.0_f32; proj],
                o_norm: RmsNorm::new(head_dim, 1e-6, vec![1.0_f32; head_dim]),
            },
        );
        kda.is_qwen = true;
        kda
    }

    #[test]
    fn kda_qwen_in_proj_qkv_and_in_proj_a_expand_grouped_heads_and_reject_invalid() {
        let kda = make_qwen_kda(128, 4, 64);
        let rank = 2_usize;
        let shape =
            validate_kda_in_proj_qkv_dims(&kda, "l0.in_proj_qkv", 128, 512).expect("valid 2<4");
        assert_eq!(
            (shape.key_heads, shape.expand_factor, shape.expanded_rows),
            (2, 2, 256)
        );
        assert!(validate_kda_in_proj_qkv_dims(&kda, "l0.in_proj_qkv", 128, 640).is_err());

        let mut fused_b = vec![0.0_f32; 512 * rank];
        for r_idx in 0..64 * rank {
            fused_b[r_idx] = 1.25;
            fused_b[64 * rank + r_idx] = -2.5;
            fused_b[128 * rank + r_idx] = 0.75;
            fused_b[192 * rank + r_idx] = -0.5;
        }
        for (i, slot) in fused_b[256 * rank..].iter_mut().enumerate() {
            *slot = 0.01 * f32::from(u16::try_from(i).expect("u16"));
        }
        let expanded =
            expand_kda_in_proj_qkv_lora_b(&kda, "l0.in_proj_qkv", 128, rank, &fused_b).expect("ok");
        assert_eq!(expanded.q_b.len(), 256 * rank);
        assert!(
            expanded.q_b[..128 * rank]
                .iter()
                .all(|&v| v.to_bits() == 1.25_f32.to_bits())
        );
        assert!(
            expanded.q_b[128 * rank..]
                .iter()
                .all(|&v| v.to_bits() == (-2.5_f32).to_bits())
        );
        assert!(
            expanded.k_b[..128 * rank]
                .iter()
                .all(|&v| v.to_bits() == 0.75_f32.to_bits())
        );
        assert!(
            expanded.k_b[128 * rank..]
                .iter()
                .all(|&v| v.to_bits() == (-0.5_f32).to_bits())
        );
        assert_eq!(expanded.v_b, fused_b[256 * rank..]);

        let a_b: Vec<f32> = vec![1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0];
        let exp_a = expand_kda_in_proj_a_lora_b(&kda, "l0.in_proj_a", 128, rank, &a_b).expect("ok");
        assert_eq!(exp_a.len(), 256 * rank);
        for h in 0..4 {
            let head_val = f32::from(u8::try_from(h + 1).expect("u8"));
            for d in 0..64 {
                let idx = (h * 64 + d) * rank;
                assert_eq!(
                    (exp_a[idx].to_bits(), exp_a[idx + 1].to_bits()),
                    (head_val.to_bits(), (-head_val).to_bits())
                );
            }
        }
        assert!(validate_kda_in_proj_a_dims(&kda, "l0.in_proj_a", 128, 3).is_err());

        let dev: std::sync::Arc<dyn gpu_compute::ComputeDevice> =
            std::sync::Arc::new(flm_ops::CpuDevice::new());
        let cfg =
            ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
                .expect("cfg");
        let m1 = make_dummy_model(std::sync::Arc::clone(&dev), &cfg);
        let m2 = make_dummy_model(dev, &cfg);
        assert_ne!(m1.instance_id(), m2.instance_id());
        assert!(
            LoraActivation::AfterInvocation {
                invocation_tokens: vec![10, 20, 30],
            }
            .is_active_after_appending(&[5, 10, 20], 30)
        );
        assert!(
            !LoraActivation::AfterInvocation {
                invocation_tokens: vec![10, 20, 30],
            }
            .is_active_after_appending(&[5, 10, 20], 31)
        );
    }
}
