#![forbid(unsafe_code)]
//! Unified `ModelCard` re-exports, `ModelSpec` / `.safetensors` header geometry computers,
//! and per-message `ModelBinding` (`L100.B.1`, `L100.C.1`, `L100.C.2`, `L168.A.3`).

use std::{collections::BTreeMap, path::Path};

use flm_agent::{BranchId, ConfigFingerprint, MessageId, RoutingReason};
use flm_common::{
    DType, ModelSpec, SAFETENSORS_HEADER_LEN_PREFIX_BYTES, SafetensorsHeaderPrefix,
    spec::{AttentionSpec, MlpSpec},
};
use serde::{Deserialize, Serialize};

pub use crate::catalogue::{
    Fitness, IntoModelResidency, ModelCard, ModelCardBackendKind, ModelGeometry, ModelMeasurements,
    ModelSizeClass, ResidencyClass, RoleFitness, derive_role_fitness, model_card_from_directory,
};

/// Minimum resident RAM required for streamed MoE execution (non-expert weights + slot pool resident ~1.1-1.2 GiB min).
pub const STREAMED_MOE_MIN_RESIDENT_BYTES: u64 = 1_200 * 1024 * 1024;

const EMBED_PROJECTION_COUNT: u64 = 2;
const MLP_PROJECTION_COUNT: u64 = 3;
const MAX_SAFETENSORS_HEADER_READ_BYTES: usize = 64 * 1024 * 1024;
const KEY_METADATA: &str = "__metadata__";
const FILE_MODEL_SAFETENSORS_NAME: &str = "model.safetensors";
const FILE_SAFETENSORS_INDEX_NAME: &str = "model.safetensors.index.json";
const EXT_SAFETENSORS_STR: &str = "safetensors";
const SUBSTR_EXPERTS: &str = ".experts.";
const SUBSTR_SWITCH_MLP: &str = ".switch_mlp.";
const SUFFIX_SCALES: &str = ".scales";
const SUFFIX_BIASES: &str = ".biases";
const SUFFIX_QZEROS: &str = ".qzeros";
const SUFFIX_SCALE: &str = "_scale";

fn clamp_kv_bytes_to_u32(bytes: usize) -> u32 {
    match u32::try_from(bytes) {
        Ok(val) => val,
        Err(overflow) => {
            tracing::debug!(%overflow, bytes, "KV cache bytes per token exceeded u32::MAX; clamping");
            u32::MAX
        }
    }
}

/// Computes KV cache bytes per token directly from [`ModelSpec`] (`L168.A.3`).
#[must_use]
pub fn compute_spec_kv_bytes_per_tok(spec: &ModelSpec) -> u32 {
    let from_layers = spec.kv_cache_bytes_per_token(flm_common::policy::KvPrecision::Bf16);
    if from_layers > 0 {
        return clamp_kv_bytes_to_u32(from_layers);
    }
    let elem_bytes = flm_common::policy::KvPrecision::Bf16.size_bytes();
    let layers = spec.dims.num_hidden_layers.max(spec.layers.len());
    if let Some(first_attn) = spec.attn_cfgs.first() {
        let per_layer = match first_attn {
            AttentionSpec::Gqa(gqa) => gqa
                .kv_heads
                .get()
                .saturating_mul(gqa.head_dim)
                .saturating_mul(2)
                .saturating_mul(elem_bytes),
            AttentionSpec::Mla(mla) => mla
                .kv_lora_rank
                .saturating_add(mla.qk_rope_head_dim)
                .saturating_mul(elem_bytes),
            AttentionSpec::Kda(_) | AttentionSpec::Mamba2(_) | AttentionSpec::Rwkv7(_) => 0,
        };
        let total = per_layer.saturating_mul(layers);
        if total > 0 {
            return clamp_kv_bytes_to_u32(total);
        }
    }
    let fallback = layers
        .saturating_mul(spec.dims.hidden_size)
        .saturating_mul(elem_bytes);
    clamp_kv_bytes_to_u32(fallback)
}

/// Computes `(total_params, active_params, weight_bytes)` directly from a [`ModelSpec`] (`L168.A.3`).
#[must_use]
pub fn estimate_spec_geometry(spec: &ModelSpec) -> (u64, u64, u64) {
    let hidden = spec.dims.hidden_size as u64;
    let layers = spec.dims.num_hidden_layers as u64;
    let vocab = spec.dims.vocab_size as u64;

    let embed_mult = if spec.dims.tie_word_embeddings {
        1
    } else {
        EMBED_PROJECTION_COUNT
    };
    let embed_params = vocab.saturating_mul(hidden).saturating_mul(embed_mult);
    let attn_params = estimate_spec_attention_params(spec, hidden, layers);

    let mut moe_total = 0u64;
    let mut moe_active = 0u64;
    let mut dense_total = 0u64;
    let fallback_layers = layers.div_euclid(spec.mlp_cfgs.len().max(1) as u64);

    for (idx, mlp) in spec.mlp_cfgs.iter().enumerate() {
        let mlp_layers = if spec.layers.is_empty() {
            fallback_layers
        } else {
            spec.layers
                .iter()
                .filter(|l| usize::from(l.mlp_cfg) == idx)
                .count() as u64
        };
        match mlp {
            MlpSpec::Moe(moe) => {
                let n_routed = moe.n_routed.get() as u64;
                let top_k = moe.top_k.get() as u64;
                let inter = moe.intermediate as u64;
                let per_expert = MLP_PROJECTION_COUNT
                    .saturating_mul(hidden)
                    .saturating_mul(inter);
                moe_total = moe_total.saturating_add(
                    mlp_layers
                        .saturating_mul(n_routed)
                        .saturating_mul(per_expert),
                );
                moe_active = moe_active
                    .saturating_add(mlp_layers.saturating_mul(top_k).saturating_mul(per_expert));
                if let Some(ref shared) = moe.shared {
                    let shared_inter = shared.intermediate as u64;
                    let shared_per = MLP_PROJECTION_COUNT
                        .saturating_mul(hidden)
                        .saturating_mul(shared_inter);
                    moe_total = moe_total.saturating_add(mlp_layers.saturating_mul(shared_per));
                    moe_active = moe_active.saturating_add(mlp_layers.saturating_mul(shared_per));
                }
            }
            MlpSpec::Dense(dense) => {
                let inter = dense.intermediate as u64;
                let per_layer = MLP_PROJECTION_COUNT
                    .saturating_mul(hidden)
                    .saturating_mul(inter);
                dense_total = dense_total.saturating_add(mlp_layers.saturating_mul(per_layer));
            }
        }
    }

    let total_params = embed_params
        .saturating_add(attn_params)
        .saturating_add(moe_total)
        .saturating_add(dense_total);
    let active_params = embed_params
        .saturating_add(attn_params)
        .saturating_add(moe_active)
        .saturating_add(dense_total);
    let weight_bytes = total_params.div_euclid(2);
    (total_params, active_params, weight_bytes)
}

fn estimate_spec_attention_params(spec: &ModelSpec, hidden: u64, layers: u64) -> u64 {
    if spec.attn_cfgs.is_empty() {
        return layers
            .saturating_mul(4)
            .saturating_mul(hidden)
            .saturating_mul(hidden);
    }
    let fallback_layers = layers.div_euclid(spec.attn_cfgs.len().max(1) as u64);
    let mut attn_params = 0u64;
    for (idx, attn) in spec.attn_cfgs.iter().enumerate() {
        let attn_layers = if spec.layers.is_empty() {
            fallback_layers
        } else {
            spec.layers
                .iter()
                .filter(|l| usize::from(l.attn_cfg) == idx)
                .count() as u64
        };
        let per_layer = match attn {
            AttentionSpec::Gqa(gqa) => {
                let q_dim = (gqa.q_heads.get() as u64).saturating_mul(gqa.head_dim as u64);
                let kv_dim = (gqa.kv_heads.get() as u64).saturating_mul(gqa.head_dim as u64);
                hidden.saturating_mul(
                    q_dim
                        .saturating_mul(2)
                        .saturating_add(kv_dim.saturating_mul(2)),
                )
            }
            AttentionSpec::Mla(mla) => {
                let q_nope_rope =
                    (mla.qk_nope_head_dim as u64).saturating_add(mla.qk_rope_head_dim as u64);
                let q_b_dim = (mla.num_heads.get() as u64).saturating_mul(q_nope_rope);
                let dim_kv_a =
                    (mla.kv_lora_rank as u64).saturating_add(mla.qk_rope_head_dim as u64);
                let dim_kv_b = (mla.num_heads.get() as u64).saturating_mul(
                    (mla.qk_nope_head_dim as u64).saturating_add(mla.v_head_dim as u64),
                );
                let v_total = (mla.num_heads.get() as u64).saturating_mul(mla.v_head_dim as u64);
                let q_lora = mla.q_lora_rank as u64;
                let kv_lora = mla.kv_lora_rank as u64;
                q_lora
                    .saturating_mul(hidden)
                    .saturating_add(q_b_dim.saturating_mul(q_lora))
                    .saturating_add(dim_kv_a.saturating_mul(hidden))
                    .saturating_add(dim_kv_b.saturating_mul(kv_lora))
                    .saturating_add(hidden.saturating_mul(v_total))
            }
            AttentionSpec::Kda(kda) => {
                let conv_dim = kda.conv_dim as u64;
                hidden.saturating_mul(conv_dim).saturating_mul(5)
            }
            AttentionSpec::Mamba2(m2) => {
                let n_heads = m2.num_heads.get() as u64;
                let d_inner = n_heads.saturating_mul(m2.head_dim as u64);
                let conv_dim = d_inner.saturating_add((m2.d_state as u64).saturating_mul(2));
                let in_dim = d_inner.saturating_add(conv_dim).saturating_add(n_heads);
                hidden.saturating_mul(in_dim.saturating_add(d_inner))
            }
            AttentionSpec::Rwkv7(rwkv) => {
                let v_dim = (rwkv.num_heads.get() as u64).saturating_mul(rwkv.head_dim as u64);
                hidden.saturating_mul(v_dim).saturating_mul(5)
            }
        };
        attn_params = attn_params.saturating_add(attn_layers.saturating_mul(per_layer));
    }
    attn_params
}

#[derive(Debug, Deserialize)]
struct RawSafetensorsTensorEntry {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: (u64, u64),
}

/// Inspects `.safetensors` shard headers in `dir` without reading tensor payload bytes,
/// returning `(params_total, params_active, total_tensor_bytes)` (`L168.A.3`).
#[must_use]
pub fn inspect_safetensors_headers_in_dir(
    dir: &Path,
    spec: Option<&ModelSpec>,
) -> Option<(u64, u64, u64)> {
    let shard_paths = collect_safetensors_shards_in_dir(dir)?;
    let mut non_expert_params: u64 = 0;
    let mut routed_expert_params: u64 = 0;
    let mut total_bytes: u64 = 0;

    for shard_path in shard_paths {
        let (s_non_exp, s_exp, s_bytes) = inspect_single_safetensors_header(&shard_path)?;
        non_expert_params = non_expert_params.saturating_add(s_non_exp);
        routed_expert_params = routed_expert_params.saturating_add(s_exp);
        total_bytes = total_bytes.saturating_add(s_bytes);
    }

    let params_total = non_expert_params.saturating_add(routed_expert_params);
    if params_total == 0 && total_bytes == 0 {
        return None;
    }
    let active_routed = if routed_expert_params > 0 {
        let (top_k, n_routed) = spec.map_or((1u64, 3u64), |s| {
            let k = u64::try_from(s.num_experts_per_tok().max(1)).unwrap_or(1);
            let n = u64::try_from(s.n_routed().max(1)).unwrap_or(3).max(k);
            (k, n)
        });
        routed_expert_params
            .saturating_mul(top_k)
            .div_euclid(n_routed)
    } else {
        0
    };
    let params_active = non_expert_params.saturating_add(active_routed);
    Some((params_total, params_active, total_bytes))
}

/// Probes total `.safetensors` weight bytes in `dir` from shard headers (`L168.A.3`).
#[must_use]
pub fn probe_weight_bytes_from_safetensors_dir(dir: &Path) -> Option<u64> {
    let (_tot, _act, bytes) = inspect_safetensors_headers_in_dir(dir, None)?;
    (bytes > 0).then_some(bytes)
}

fn collect_safetensors_shards_in_dir(dir: &Path) -> Option<Vec<std::path::PathBuf>> {
    if !dir.is_dir() {
        return None;
    }
    let index_path = dir.join(FILE_SAFETENSORS_INDEX_NAME);
    if index_path.is_file()
        && let Ok(index_bytes) = std::fs::read(&index_path)
        && let Ok(shard_names) = flm_common::hf_manifest::discover_shards_from_index(&index_bytes)
    {
        let paths: Vec<std::path::PathBuf> = shard_names
            .into_iter()
            .map(|name| dir.join(name))
            .filter(|p| p.is_file())
            .collect();
        if !paths.is_empty() {
            return Some(paths);
        }
    }
    let single = dir.join(FILE_MODEL_SAFETENSORS_NAME);
    if single.is_file() {
        return Some(vec![single]);
    }
    let entries = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::trace!(error = %err, path = %dir.display(), "read_dir failed in collect_safetensors_shards_in_dir");
            return None;
        }
    };
    let mut shards = Vec::new();
    for entry_res in entries {
        match entry_res {
            Ok(entry) => {
                let path = entry.path();
                if path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case(EXT_SAFETENSORS_STR))
                {
                    shards.push(path);
                }
            }
            Err(err) => {
                tracing::trace!(error = %err, "dir entry error in collect_safetensors_shards_in_dir");
            }
        }
    }
    (!shards.is_empty()).then_some(shards)
}

fn inspect_single_safetensors_header(path: &Path) -> Option<(u64, u64, u64)> {
    use std::io::Read as _;
    let mut file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(err) => {
            tracing::trace!(error = %err, path = %path.display(), "open safetensors shard failed");
            return None;
        }
    };
    let mut prefix_buf = [0u8; SAFETENSORS_HEADER_LEN_PREFIX_BYTES];
    if let Err(err) = file.read_exact(&mut prefix_buf) {
        tracing::trace!(error = %err, path = %path.display(), "read safetensors prefix failed");
        return None;
    }
    let prefix = match SafetensorsHeaderPrefix::parse_prefix(&prefix_buf) {
        Ok(p) => p,
        Err(err) => {
            tracing::trace!(error = %err, path = %path.display(), "parse safetensors prefix failed");
            return None;
        }
    };
    let header_len = match usize::try_from(prefix.header_json_len()) {
        Ok(len) if len > 0 && len <= MAX_SAFETENSORS_HEADER_READ_BYTES => len,
        _ => return None,
    };
    let mut header_bytes = vec![0u8; header_len];
    if let Err(err) = file.read_exact(&mut header_bytes) {
        tracing::trace!(error = %err, path = %path.display(), "read safetensors header json failed");
        return None;
    }
    let raw_map: BTreeMap<String, serde_json::Value> = match serde_json::from_slice(&header_bytes) {
        Ok(m) => m,
        Err(err) => {
            tracing::trace!(error = %err, path = %path.display(), "parse safetensors header json failed");
            return None;
        }
    };
    let has_quant_scales = raw_map.keys().any(|k| k.ends_with(SUFFIX_SCALES));
    let mut non_expert_params: u64 = 0;
    let mut routed_expert_params: u64 = 0;
    let mut max_end_offset: u64 = 0;

    for (name, val) in &raw_map {
        if name == KEY_METADATA {
            continue;
        }
        let entry: RawSafetensorsTensorEntry = match serde_json::from_value(val.clone()) {
            Ok(e) => e,
            Err(err) => {
                tracing::trace!(error = %err, tensor = %name, "skipping malformed tensor entry");
                continue;
            }
        };
        max_end_offset = max_end_offset.max(entry.data_offsets.1);
        if name.ends_with(SUFFIX_SCALES)
            || name.ends_with(SUFFIX_BIASES)
            || name.ends_with(SUFFIX_QZEROS)
            || name.ends_with(SUFFIX_SCALE)
        {
            continue;
        }
        let numel: u64 = entry.shape.iter().copied().fold(1u64, u64::saturating_mul);
        let pack_factor: u64 = match DType::from_safetensors_str(&entry.dtype) {
            Some(DType::U32 | DType::I32) => 8,
            Some(DType::U8) if has_quant_scales => 2,
            _ => 1,
        };
        let logical_params = numel.saturating_mul(pack_factor);
        if name.contains(SUBSTR_EXPERTS) || name.contains(SUBSTR_SWITCH_MLP) {
            routed_expert_params = routed_expert_params.saturating_add(logical_params);
        } else {
            non_expert_params = non_expert_params.saturating_add(logical_params);
        }
    }
    let shard_total_bytes = prefix.data_section_offset().saturating_add(max_end_offset);
    Some((non_expert_params, routed_expert_params, shard_total_bytes))
}

/// Immutable per-message model provenance and session-key binding (`L100.C.1`, `docs/design/multi_model_orchestration.md` §6.1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelBinding {
    /// Model that generated (or is pinned to generate) this message.
    #[serde(alias = "model")]
    pub model_id: String,
    /// Execution backend kind (`LocalMmap` vs `RemoteApi`).
    #[serde(alias = "backend")]
    pub backend_kind: ModelCardBackendKind,
    /// Configuration fingerprint contributing to `SessionId(ConversationId, BranchId, ConfigFingerprint)`.
    pub fingerprint: ConfigFingerprint,
    /// Explicit routing reason explaining why this model was selected.
    pub reason: RoutingReason,
    /// Timestamp (Unix milliseconds) when the binding was resolved.
    #[serde(alias = "resolved_at")]
    pub resolved_at_ms: u64,
}

impl ModelBinding {
    /// Creates a new [`ModelBinding`].
    #[must_use]
    pub fn new(
        model_id: impl Into<String>,
        backend_kind: ModelCardBackendKind,
        fingerprint: ConfigFingerprint,
        reason: RoutingReason,
        resolved_at_ms: u64,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            backend_kind,
            fingerprint,
            reason,
            resolved_at_ms,
        }
    }

    /// Model identifier string accessor matching §6.1.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model_id
    }

    /// Backend kind accessor matching §6.1.
    #[must_use]
    pub const fn backend(&self) -> ModelCardBackendKind {
        self.backend_kind
    }

    /// Timestamp accessor matching §6.1.
    #[must_use]
    pub const fn resolved_at(&self) -> u64 {
        self.resolved_at_ms
    }

    /// Derives the inherited [`ModelBinding`] for a `Tool` observation message resulting from an
    /// assistant tool call (`L100.C.1`: tool results inherit the calling assistant's `ModelBinding`
    /// so `(BranchId, ConfigFingerprint)` remains contiguous across the tool-call round-trip).
    #[must_use]
    pub fn inherit_for_tool_result(&self, resolved_at_ms: u64) -> Self {
        Self {
            model_id: self.model_id.clone(),
            backend_kind: self.backend_kind,
            fingerprint: self.fingerprint,
            reason: self.reason,
            resolved_at_ms,
        }
    }
}

/// Chat message record paired with an immutable [`ModelBinding`] (`L100.C.1`, `L100.C.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundChatMessage {
    /// Unique message identifier.
    pub id: MessageId,
    /// Branch identifier this message belongs to.
    pub branch_id: BranchId,
    /// Message role (`"system"`, `"user"`, `"assistant"`, `"tool"`).
    pub role: String,
    /// Text content of the message.
    pub content: String,
    /// Immutable model binding recorded when the message was created.
    pub binding: ModelBinding,
}

/// Parses a leading `@<model-id> <prompt>` single-message pin from the composer (`L100.C.2`).
#[must_use]
pub fn parse_composer_model_pin(raw_input: &str) -> (Option<String>, String) {
    let trimmed = raw_input.trim();
    if let Some(rest) = trimmed.strip_prefix('@')
        && let Some((candidate_model, remainder)) = rest.split_once(char::is_whitespace)
    {
        let model = candidate_model.trim();
        let body = remainder.trim();
        if !model.is_empty()
            && !body.is_empty()
            && model
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | ':'))
        {
            return (Some(model.to_owned()), body.to_owned());
        }
    }
    (None, trimmed.to_owned())
}

/// Regenerates `target_msg_id` using a different [`ModelBinding`] by forking a sibling [`BranchId`] (`L100.C.2`).
///
/// # Errors
/// Returns an error string if `target_msg_id` is not found in `messages`.
pub fn fork_branch_for_regenerate(
    original_branch: &BranchId,
    messages: &[BoundChatMessage],
    target_msg_id: &MessageId,
    new_binding: ModelBinding,
    regenerated_content: impl Into<String>,
) -> Result<(BranchId, Vec<BoundChatMessage>), String> {
    let target_idx = messages
        .iter()
        .position(|m| &m.id == target_msg_id && &m.branch_id == original_branch)
        .ok_or_else(|| {
            format!(
                "target message '{}' not found on branch '{}'",
                target_msg_id.as_str(),
                original_branch.as_str()
            )
        })?;

    let sanitized_model: String = new_binding
        .model_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let new_branch = BranchId::new(format!(
        "{}_regen_{}",
        original_branch.as_str(),
        sanitized_model
    ));

    let mut forked_messages = Vec::with_capacity(target_idx + 1);
    for msg in messages.get(..target_idx).unwrap_or(&[]) {
        forked_messages.push(BoundChatMessage {
            id: msg.id.clone(),
            branch_id: new_branch.clone(),
            role: msg.role.clone(),
            content: msg.content.clone(),
            binding: msg.binding.clone(),
        });
    }

    let target_orig = messages.get(target_idx).ok_or_else(|| {
        format!(
            "target message '{}' not found on branch '{}'",
            target_msg_id.as_str(),
            original_branch.as_str()
        )
    })?;
    forked_messages.push(BoundChatMessage {
        id: MessageId::new(format!("{}_fork", target_orig.id.as_str())),
        branch_id: new_branch.clone(),
        role: target_orig.role.clone(),
        content: regenerated_content.into(),
        binding: new_binding,
    });

    Ok((new_branch, forked_messages))
}

#[cfg(test)]
mod tests {
    use flm_common::{
        AttentionKind, LayerIdx, LayerPlan, MlpKind,
        spec::{
            ActKind, ArchId, ArchQuirks, CfgIdx, DenseMlpSpec, Dims, ExpertLayout, MlpSpec,
            ModelSpec, MoeSpec, NormKind, NormSpec, QuantScheme, ResidencyPolicy, RopeScaling,
            RopeSpec, RopeStyle, RoutingSpec, SoftmaxTopKSpec,
        },
        types::ExpertCount,
    };

    use super::*;

    #[test]
    fn estimate_spec_geometry_counts_hybrid_layers_and_respects_tie_word_embeddings() {
        let dense_spec = MlpSpec::Dense(DenseMlpSpec {
            intermediate: 200,
            act: ActKind::Silu,
        });
        let moe_spec = MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(4),
            top_k: ExpertCount::new(2),
            shared: None,
            intermediate: 100,
            act: ActKind::Silu,
            routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk: true })),
            layout: ExpertLayout::Stacked,
        });
        let layers = vec![
            LayerPlan::new(
                LayerIdx::new(0),
                AttentionKind::Gqa,
                CfgIdx::new(0),
                MlpKind::Dense,
                CfgIdx::new(0),
            ),
            LayerPlan::new(
                LayerIdx::new(1),
                AttentionKind::Gqa,
                CfgIdx::new(0),
                MlpKind::Moe,
                CfgIdx::new(1),
            ),
            LayerPlan::new(
                LayerIdx::new(2),
                AttentionKind::Gqa,
                CfgIdx::new(0),
                MlpKind::Moe,
                CfgIdx::new(1),
            ),
            LayerPlan::new(
                LayerIdx::new(3),
                AttentionKind::Gqa,
                CfgIdx::new(0),
                MlpKind::Moe,
                CfgIdx::new(1),
            ),
        ];

        let mut spec = ModelSpec {
            arch: ArchId::DEEPSEEK_V3,
            dims: Dims {
                hidden_size: 64,
                vocab_size: 1_000,
                num_hidden_layers: 4,
                max_position_embeddings: 4096,
                tie_word_embeddings: true,
            },
            layers,
            attn_cfgs: Vec::new(),
            mlp_cfgs: vec![dense_spec, moe_spec],
            rope: RopeSpec {
                theta: 10_000.0,
                style: RopeStyle::Neox,
                partial_rotary_factor: 1.0,
                scaling: RopeScaling::None,
            },
            norm: NormSpec {
                eps: 1e-5,
                kind: NormKind::RmsNorm,
            },
            quant: QuantScheme::Affine4Bit { group_size: 64 },
            residency: ResidencyPolicy::Resident,
            quirks: ArchQuirks::default(),
        };

        let (tied_total, tied_active, _) = estimate_spec_geometry(&spec);
        spec.dims.tie_word_embeddings = false;
        let (untied_total, untied_active, _) = estimate_spec_geometry(&spec);

        let single_embed = 1_000u64 * 64;
        assert_eq!(untied_total - tied_total, single_embed);
        assert_eq!(untied_active - tied_active, single_embed);

        let attn = 4u64 * 4 * 64 * 64;
        let dense = 3u64 * 64 * 200;
        let moe_tot = 3u64 * 4 * (3 * 64 * 100);
        let moe_act = 3u64 * 2 * (3 * 64 * 100);
        assert_eq!(tied_total, single_embed + attn + dense + moe_tot);
        assert_eq!(tied_active, single_embed + attn + dense + moe_act);
    }
}
