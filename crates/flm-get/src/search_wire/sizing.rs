//! Disk-size and mixed-precision MLX affine footprint estimation for Hugging Face Hub models (`HIGH-6`).

#![forbid(unsafe_code)]

use super::{
    HubModelConfigWire, HubModelSafetensorsWire, HubSiblingWire, QuantOverrideEntry, compat,
};
use crate::search::{
    FP16_BYTES_PER_PARAM, QUANT_4BIT_BYTES_NUM, QUANT_8BIT_BYTES_NUM, QUANT_BYTES_DENOM,
};

const QUANT_1BIT_BYTES_NUM: u64 = 20;
const QUANT_2BIT_BYTES_NUM: u64 = 31;
const QUANT_3BIT_BYTES_NUM: u64 = 44;
const QUANT_5BIT_BYTES_NUM: u64 = 69;
const QUANT_6BIT_BYTES_NUM: u64 = 81;
const BYTES_PER_64BIT_ELEM: u64 = 8;
const BYTES_PER_32BIT_ELEM: u64 = 4;
const BYTES_PER_16BIT_ELEM: u64 = 2;
const SUBBYTE_4BIT_ELEMS_PER_BYTE: u64 = 2;
const MIN_MULTI_DTYPE_SAFETENSORS_COUNT: usize = 2;
const DEFAULT_PACKED_U32_BITS: u8 = 4;
const MLX_AFFINE_SCALE_BIAS_BITS_PER_GROUP: u64 = 32;
const BITS_PER_BYTE: u64 = 8;
const EXT_SAFETENSORS: &str = "safetensors";
const GGUF_SIZING_DIAG_OWNER: &str = "hub";
const GGUF_SIZING_DIAG_REPO: &str = "sizing";
/// Maximum ratio between Hugging Face `usedStorage` (which sums all historical Git LFS commits)
/// and the quantized parameter footprint estimate before `usedStorage` is rejected as bloated.
const MAX_USED_STORAGE_ESTIMATE_MULTIPLIER: u64 = 2;

const DTYPE_F64: &str = "F64";
const DTYPE_I64: &str = "I64";
const DTYPE_U64: &str = "U64";
const DTYPE_F32: &str = "F32";
const DTYPE_I32: &str = "I32";
const DTYPE_U32: &str = "U32";
const DTYPE_BF16: &str = "BF16";
const DTYPE_F16: &str = "F16";
const DTYPE_I16: &str = "I16";
const DTYPE_U16: &str = "U16";
const DTYPE_F8_E4M3: &str = "F8_E4M3";
const DTYPE_F8_E5M2: &str = "F8_E5M2";
const DTYPE_I8: &str = "I8";
const DTYPE_U8: &str = "U8";
const DTYPE_BOOL: &str = "BOOL";
const DTYPE_I4: &str = "I4";
const DTYPE_U4: &str = "U4";

const FLOAT_SCALE_DTYPES: &[&str] = &[DTYPE_BF16, DTYPE_F16, DTYPE_F32];

const MODULE_LM_HEAD: &str = "lm_head";
const MODULE_EMBED_TOKENS: &str = "embed_tokens";
const MODULE_SHARED_EXPERTS: &str = "shared_experts";
const MODULE_INDEXER: &str = "indexer";
const MODULE_GATE_PROJ: &str = "gate_proj";
const MODULE_UP_PROJ: &str = "up_proj";
const MODULE_DOWN_PROJ: &str = "down_proj";
const MODULE_IN_PROJ_QKVZ: &str = "in_proj_qkvz";
const MODULE_IN_PROJ_BA: &str = "in_proj_ba";
const MODULE_OUT_PROJ: &str = "out_proj";
const MODULE_Q_A_PROJ: &str = "q_a_proj";
const MODULE_Q_B_PROJ: &str = "q_b_proj";
const MODULE_KV_A_PROJ_MQA: &str = "kv_a_proj_with_mqa";
const MODULE_KV_B_PROJ: &str = "kv_b_proj";
const MODULE_EMBED_Q: &str = "embed_q";
const MODULE_UNEMBED_OUT: &str = "unembed_out";
const MODULE_O_PROJ: &str = "o_proj";
const MODULE_Q_PROJ: &str = "q_proj";
const MODULE_K_PROJ: &str = "k_proj";
const MODULE_V_PROJ: &str = "v_proj";
const MODULE_WQ_B: &str = "wq_b";
const MODULE_WK: &str = "wk";
const MODULE_WEIGHTS_PROJ: &str = "weights_proj";
const MODULE_SELF_ATTN: &str = "self_attn";

/// Exact MLX affine byte footprint for `params` elements at `(bits, group_size)`:
/// `ceil(params * (bits * group_size + 32) / (8 * group_size))` (weights + FP16/BF16 scale & bias per group).
#[must_use]
pub(crate) const fn estimate_mlx_affine_param_bytes(params: u64, bits: u8, group_size: u32) -> u64 {
    if group_size == 0 || bits == 0 {
        return params.saturating_mul(FP16_BYTES_PER_PARAM);
    }
    let gs = group_size as u64;
    let num = (bits as u64)
        .saturating_mul(gs)
        .saturating_add(MLX_AFFINE_SCALE_BIAS_BITS_PER_GROUP);
    let denom = BITS_PER_BYTE.saturating_mul(gs);
    let full_chunks = params.div_euclid(denom);
    let rem = params.rem_euclid(denom);
    full_chunks
        .saturating_mul(num)
        .saturating_add(rem.saturating_mul(num).div_ceil(denom))
}

const UNSET_DIM: u64 = 0;

const fn opt_dim(value: Option<u64>) -> u64 {
    match value {
        Some(v) => v,
        None => UNSET_DIM,
    }
}

fn estimate_override_tensor_params(key: &str, cfg: &HubModelConfigWire) -> u64 {
    let Some(hidden) = cfg.hidden_size else {
        return UNSET_DIM;
    };
    let leaf = match key.rsplit('.').next() {
        Some(part) => part,
        None => key,
    };
    if leaf == MODULE_LM_HEAD || leaf == MODULE_EMBED_TOKENS {
        return opt_dim(cfg.vocab_size).saturating_mul(hidden);
    }
    if key.contains(MODULE_INDEXER) {
        let idx_heads = opt_dim(cfg.index_n_heads);
        let idx_dim = opt_dim(cfg.index_head_dim);
        let q_rank = match cfg.q_lora_rank {
            Some(v) => v,
            None => hidden,
        };
        return match leaf {
            MODULE_WQ_B => idx_heads.saturating_mul(idx_dim).saturating_mul(q_rank),
            MODULE_WK => idx_dim.saturating_mul(hidden),
            MODULE_WEIGHTS_PROJ => idx_heads.saturating_mul(hidden),
            _ => UNSET_DIM,
        };
    }
    if key.contains(MODULE_SHARED_EXPERTS)
        && matches!(leaf, MODULE_GATE_PROJ | MODULE_UP_PROJ | MODULE_DOWN_PROJ)
    {
        let inter = opt_dim(cfg.moe_intermediate_size.or(cfg.intermediate_size));
        let shared = match cfg.n_shared_experts {
            Some(v) if v > 0 => v,
            _ => 1,
        };
        return inter.saturating_mul(hidden).saturating_mul(shared);
    }
    if key.contains(MODULE_SELF_ATTN) {
        let n_heads = opt_dim(cfg.num_attention_heads);
        let n_kv = match cfg.num_key_value_heads {
            Some(v) => v,
            None => n_heads,
        };
        let head_dim = opt_dim(
            cfg.head_dim
                .or_else(|| (n_heads > 0).then(|| hidden.div_euclid(n_heads))),
        );
        let v_dim = match cfg.v_head_dim {
            Some(v) => v,
            None => head_dim,
        };
        let q_lora = opt_dim(cfg.q_lora_rank);
        let kv_lora = opt_dim(cfg.kv_lora_rank);
        let nope_dim = opt_dim(cfg.qk_nope_head_dim);
        let rope_dim = opt_dim(cfg.qk_rope_head_dim);
        let qk_head = match cfg.qk_head_dim {
            Some(v) => v,
            None => nope_dim.saturating_add(rope_dim),
        };
        let key_heads = opt_dim(cfg.linear_num_key_heads);
        let key_dim = opt_dim(cfg.linear_key_head_dim);
        let val_heads = opt_dim(cfg.linear_num_value_heads);
        let val_dim = opt_dim(cfg.linear_value_head_dim);
        return match leaf {
            MODULE_IN_PROJ_QKVZ => key_heads
                .saturating_mul(key_dim)
                .saturating_mul(2)
                .saturating_add(val_heads.saturating_mul(val_dim).saturating_mul(2))
                .saturating_mul(hidden),
            MODULE_IN_PROJ_BA => val_heads.saturating_mul(2).saturating_mul(hidden),
            MODULE_OUT_PROJ => val_heads.saturating_mul(val_dim).saturating_mul(hidden),
            MODULE_Q_A_PROJ => q_lora.saturating_mul(hidden),
            MODULE_Q_B_PROJ => n_heads.saturating_mul(qk_head).saturating_mul(q_lora),
            MODULE_KV_A_PROJ_MQA => kv_lora.saturating_add(rope_dim).saturating_mul(hidden),
            MODULE_KV_B_PROJ => n_heads
                .saturating_mul(nope_dim.saturating_add(v_dim))
                .saturating_mul(kv_lora),
            MODULE_EMBED_Q => n_heads.saturating_mul(nope_dim).saturating_mul(kv_lora),
            MODULE_UNEMBED_OUT => n_heads.saturating_mul(v_dim).saturating_mul(kv_lora),
            MODULE_O_PROJ | MODULE_GATE_PROJ => {
                n_heads.saturating_mul(v_dim).saturating_mul(hidden)
            }
            MODULE_Q_PROJ => n_heads.saturating_mul(head_dim).saturating_mul(hidden),
            MODULE_K_PROJ | MODULE_V_PROJ => n_kv.saturating_mul(head_dim).saturating_mul(hidden),
            _ => UNSET_DIM,
        };
    }
    if matches!(leaf, MODULE_GATE_PROJ | MODULE_UP_PROJ | MODULE_DOWN_PROJ) {
        return opt_dim(cfg.intermediate_size).saturating_mul(hidden);
    }
    UNSET_DIM
}

pub(crate) fn estimate_quantized_param_bytes_with_config(
    params: u64,
    quant_bits: Option<u8>,
    config: Option<&HubModelConfigWire>,
) -> u64 {
    if let Some(cfg) = config
        && let Some(q) = cfg.active_quantization()
        && let Some(base_bits) = q.bits.or(quant_bits)
        && let Some(base_gs) = q.group_size
        && compat::is_valid_mlx_affine_params(base_bits, base_gs)
    {
        let mut remaining_base = params;
        let mut override_bytes = 0u64;
        for (key, entry) in &q.overrides {
            let QuantOverrideEntry::Layer(layer) = entry else {
                continue;
            };
            let eff_bits = layer.bits.unwrap_or(base_bits);
            let eff_gs = layer.group_size.unwrap_or(base_gs);
            if eff_bits == base_bits && eff_gs == base_gs {
                continue;
            }
            let tensor_params = estimate_override_tensor_params(key, cfg).min(remaining_base);
            if tensor_params > 0 {
                remaining_base = remaining_base.saturating_sub(tensor_params);
                override_bytes = override_bytes.saturating_add(estimate_mlx_affine_param_bytes(
                    tensor_params,
                    eff_bits,
                    eff_gs,
                ));
            }
        }
        return estimate_mlx_affine_param_bytes(remaining_base, base_bits, base_gs)
            .saturating_add(override_bytes);
    }
    estimate_quantized_param_bytes(params, quant_bits)
}

pub(crate) const fn estimate_quantized_param_bytes(params: u64, quant_bits: Option<u8>) -> u64 {
    match quant_bits {
        Some(1) => params
            .saturating_mul(QUANT_1BIT_BYTES_NUM)
            .div_ceil(QUANT_BYTES_DENOM),
        Some(2) => params
            .saturating_mul(QUANT_2BIT_BYTES_NUM)
            .div_ceil(QUANT_BYTES_DENOM),
        Some(3) => params
            .saturating_mul(QUANT_3BIT_BYTES_NUM)
            .div_ceil(QUANT_BYTES_DENOM),
        Some(4) => params
            .saturating_mul(QUANT_4BIT_BYTES_NUM)
            .div_ceil(QUANT_BYTES_DENOM),
        Some(5) => params
            .saturating_mul(QUANT_5BIT_BYTES_NUM)
            .div_ceil(QUANT_BYTES_DENOM),
        Some(6) => params
            .saturating_mul(QUANT_6BIT_BYTES_NUM)
            .div_ceil(QUANT_BYTES_DENOM),
        Some(8) => params
            .saturating_mul(QUANT_8BIT_BYTES_NUM)
            .div_ceil(QUANT_BYTES_DENOM),
        _ => params.saturating_mul(FP16_BYTES_PER_PARAM),
    }
}

const fn sibling_effective_size(sibling: &HubSiblingWire) -> u64 {
    if let Some(sz) = sibling.size
        && sz > 0
    {
        return sz;
    }
    if let Some(lfs) = &sibling.lfs
        && let Some(sz) = lfs.size
    {
        return sz;
    }
    0
}

pub(crate) fn param_estimate_for_summary(
    parameter_count: Option<u64>,
    quantization_hint: Option<&str>,
) -> Option<u64> {
    let quant_bits = compat::quant_bits_from_hint(quantization_hint);
    let is_mxfp4 = compat::is_mxfp4_hint(quantization_hint);
    parameter_count.map(|params| {
        if is_mxfp4 {
            crate::gguf_header::ggml_mxfp4_byte_len(params)
        } else {
            estimate_quantized_param_bytes(params, quant_bits)
        }
    })
}

fn select_gguf_for_sizing(
    gguf_entries: &[crate::types::RepoTreeEntry],
    diag_repo: &crate::types::RepoId,
    recommended_quant: Option<&str>,
) -> Option<crate::hub::SelectedGguf> {
    match crate::hub::select_gguf_candidates_or_default(gguf_entries, diag_repo, recommended_quant)
    {
        Ok(sel) => return Some(sel),
        Err(err) => {
            tracing::debug!(
                error = %err,
                quant = ?recommended_quant,
                "Requested GGUF quant hint did not match tree during exact shard sizing"
            );
        }
    }
    recommended_quant?;
    match crate::hub::select_gguf_candidates_or_default(gguf_entries, diag_repo, None) {
        Ok(sel) => Some(sel),
        Err(fallback_err) => {
            tracing::debug!(
                error = %fallback_err,
                "Default GGUF quant selection failed during exact shard sizing"
            );
            None
        }
    }
}

/// Exact selected GGUF shard sizing and canonical quantization tag resolved from a repository tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SelectedGgufTreeEstimate {
    /// Total download footprint in bytes (selected model shards plus optional paired `mmproj`).
    pub(crate) disk_bytes: u64,
    /// Text-only resident weight bytes excluding unloaded lazy `mmproj` projectors.
    pub(crate) text_ram_bytes: u64,
    /// Selected canonical GGUF quantization tag (e.g. `"Q4_K_M"`, `"UD-Q4_K_XL"`), when canonical.
    pub(crate) canonical_quant_tag: Option<String>,
}

pub(crate) fn estimate_selected_gguf_tree_bytes(
    entries: &[crate::types::RepoTreeEntry],
    recommended_quant: Option<&str>,
) -> Option<SelectedGgufTreeEstimate> {
    let gguf_entries: Vec<crate::types::RepoTreeEntry> = entries
        .iter()
        .filter(|entry| {
            compat::is_base_gguf_path(&entry.path) || crate::hub::is_mmproj_file(&entry.path)
        })
        .cloned()
        .collect();
    if gguf_entries.is_empty() {
        return None;
    }
    let diag_repo = match crate::types::RepoId::new(GGUF_SIZING_DIAG_OWNER, GGUF_SIZING_DIAG_REPO) {
        Ok(id) => id,
        Err(err) => {
            tracing::debug!(error = %err, "Failed constructing diagnostic RepoId for GGUF sizing");
            return None;
        }
    };
    let canonical_hint = recommended_quant.filter(|tag| super::is_canonical_gguf_quant_tag(tag));
    let selected = select_gguf_for_sizing(&gguf_entries, &diag_repo, canonical_hint)?;
    if selected.model_files.is_empty()
        || selected
            .model_files
            .iter()
            .any(|entry| entry.effective_size() == 0)
    {
        return None;
    }
    let text_ram_bytes: u64 = selected
        .model_files
        .iter()
        .map(crate::types::RepoTreeEntry::effective_size)
        .sum();
    let mmproj_bytes = selected
        .mmproj_file
        .as_ref()
        .map_or(0, crate::types::RepoTreeEntry::effective_size);
    let disk_bytes = text_ram_bytes.saturating_add(mmproj_bytes);
    let canonical_quant_tag =
        super::is_canonical_gguf_quant_tag(&selected.quant_tag).then_some(selected.quant_tag);
    Some(SelectedGgufTreeEstimate {
        disk_bytes,
        text_ram_bytes,
        canonical_quant_tag,
    })
}

fn estimate_selected_gguf_siblings_bytes(
    siblings: &[HubSiblingWire],
    recommended_quant: Option<&str>,
    include_lazy_mmproj: bool,
) -> u64 {
    let entries: Vec<crate::types::RepoTreeEntry> = siblings
        .iter()
        .filter(|s| compat::is_base_gguf_sibling(s) || crate::hub::is_mmproj_file(&s.rfilename))
        .map(|s| crate::types::RepoTreeEntry {
            entry_type: crate::types::TreeEntryType::File,
            oid: String::new(),
            size: sibling_effective_size(s),
            path: s.rfilename.clone(),
            lfs: None,
        })
        .collect();
    match estimate_selected_gguf_tree_bytes(&entries, recommended_quant) {
        Some(estimate) if include_lazy_mmproj => estimate.disk_bytes,
        Some(estimate) => estimate.text_ram_bytes,
        None => 0,
    }
}

/// Estimates text-only GGUF weight bytes excluding lazy `mmproj-*.gguf` projectors so text-mode
/// device RAM fit budgets are not falsely inflated by unloaded vision encoders.
pub(crate) fn infer_estimated_text_ram_bytes(
    siblings: &[HubSiblingWire],
    quantization_hint: Option<&str>,
    estimated_disk_bytes: Option<u64>,
) -> Option<u64> {
    let is_gguf_repo =
        !compat::has_base_safetensors_sibling(siblings) && compat::has_base_gguf_sibling(siblings);
    if is_gguf_repo {
        let text_gguf_bytes =
            estimate_selected_gguf_siblings_bytes(siblings, quantization_hint, false);
        if text_gguf_bytes > 0 {
            return Some(text_gguf_bytes);
        }
    }
    estimated_disk_bytes
}

fn estimate_safetensors_parameters_bytes(
    st: &HubModelSafetensorsWire,
    quant_bits: Option<u8>,
    config: Option<&HubModelConfigWire>,
) -> Option<u64> {
    if st.parameters.len() < MIN_MULTI_DTYPE_SAFETENSORS_COUNT {
        return None;
    }
    let has_float_scales = st.parameters.keys().any(|k| {
        let u = k.trim().to_ascii_uppercase();
        FLOAT_SCALE_DTYPES.contains(&u.as_str())
    });
    let mut exact_bytes = 0u64;
    for (dtype, &count) in &st.parameters {
        let upper = dtype.trim().to_ascii_uppercase();
        let term = match upper.as_str() {
            DTYPE_F64 | DTYPE_I64 | DTYPE_U64 => count.saturating_mul(BYTES_PER_64BIT_ELEM),
            DTYPE_U32 if has_float_scales => {
                let bits = quant_bits.unwrap_or(DEFAULT_PACKED_U32_BITS);
                estimate_quantized_param_bytes_with_config(count, Some(bits), config)
            }
            DTYPE_F32 | DTYPE_I32 | DTYPE_U32 => count.saturating_mul(BYTES_PER_32BIT_ELEM),
            DTYPE_BF16 | DTYPE_F16 | DTYPE_I16 | DTYPE_U16 => {
                count.saturating_mul(BYTES_PER_16BIT_ELEM)
            }
            DTYPE_F8_E4M3 | DTYPE_F8_E5M2 | DTYPE_I8 | DTYPE_U8 | DTYPE_BOOL => count,
            DTYPE_I4 | DTYPE_U4 => count.div_ceil(SUBBYTE_4BIT_ELEMS_PER_BYTE),
            _ => 0,
        };
        exact_bytes = exact_bytes.saturating_add(term);
    }
    (exact_bytes > 0).then_some(exact_bytes)
}

pub(crate) fn infer_estimated_disk_bytes(
    siblings: &[HubSiblingWire],
    safetensors: Option<&HubModelSafetensorsWire>,
    used_storage: Option<u64>,
    parameter_count: Option<u64>,
    quantization_hint: Option<&str>,
    config: Option<&HubModelConfigWire>,
) -> Option<u64> {
    let safetensors_bytes: u64 = siblings
        .iter()
        .filter(|s| {
            std::path::Path::new(&s.rfilename)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case(EXT_SAFETENSORS))
        })
        .map(sibling_effective_size)
        .sum();

    if safetensors_bytes > 0 {
        return Some(safetensors_bytes);
    }

    let is_gguf_repo =
        !compat::has_base_safetensors_sibling(siblings) && compat::has_base_gguf_sibling(siblings);
    if is_gguf_repo {
        let gguf_bytes = estimate_selected_gguf_siblings_bytes(siblings, quantization_hint, true);
        if gguf_bytes > 0 {
            return Some(gguf_bytes);
        }
    }

    let quant_bits = compat::quant_bits_from_hint(quantization_hint);
    if let Some(exact_bytes) =
        safetensors.and_then(|st| estimate_safetensors_parameters_bytes(st, quant_bits, config))
    {
        return Some(exact_bytes);
    }

    let active_quant = config.and_then(HubModelConfigWire::active_quantization);
    let is_mxfp4 = compat::is_mxfp4_hint(quantization_hint)
        || active_quant.is_some_and(compat::is_mxfp4_quant_wire);
    let param_estimate = parameter_count.map(|params| {
        if is_mxfp4 && active_quant.and_then(|q| q.group_size).is_none() {
            crate::gguf_header::ggml_mxfp4_byte_len(params)
        } else {
            estimate_quantized_param_bytes_with_config(params, quant_bits, config)
        }
    });

    if !is_gguf_repo && let Some(storage) = used_storage.filter(|&b| b > 0) {
        let is_bloated_history = param_estimate.is_some_and(|est| {
            est > 0 && storage > est.saturating_mul(MAX_USED_STORAGE_ESTIMATE_MULTIPLIER)
        });
        if is_bloated_history {
            return param_estimate;
        }
        return Some(storage);
    }

    param_estimate
}
