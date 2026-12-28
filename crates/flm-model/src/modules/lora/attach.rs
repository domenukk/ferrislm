//! Model-level `LoRA` adapter attachment and directory discovery helpers.

use std::path::Path;

use flm_common::Result;
use flm_safetensors::SafeTensors;

use super::{
    AttentionModule, DenseMlp, GqaAttention, LM_HEAD_TARGET_ALIASES, MlpModule, Model, PREFIX_ATTN,
    PREFIX_LAYERS, PREFIX_MLP, PREFIX_SELF_ATTN, PROJ_DOWN, PROJ_GATE, PROJ_K, PROJ_O, PROJ_Q,
    PROJ_UP, PROJ_V, attach_lora_to_kda, attach_lora_to_mla, deinterleave_gate_lora_b,
    load_lora_delta, load_lora_raw_pair, try_attach_proj,
};

fn attach_lora_to_gqa(gqa: &mut GqaAttention, st: &SafeTensors, l: usize) -> Result<usize> {
    let mut count = 0;
    let p_self = format!("{PREFIX_LAYERS}{l}{PREFIX_SELF_ATTN}");
    let p_attn = format!("{PREFIX_LAYERS}{l}{PREFIX_ATTN}");
    let p = if load_lora_raw_pair(st, &format!("{p_self}{PROJ_Q}"))?.is_some() {
        p_self
    } else {
        p_attn
    };

    if let Some(mut d) = load_lora_delta(
        st,
        &format!("{p}{PROJ_Q}"),
        gqa.q_proj.in_features,
        gqa.q_proj.out_features,
    )? {
        if gqa.attn_output_gate {
            d.lora_b = deinterleave_gate_lora_b(&d.lora_b, gqa.num_heads, gqa.head_dim, d.rank);
        }
        gqa.q_lora = Some(d);
        count += 1;
    }
    try_attach_proj(
        &mut gqa.k_lora,
        st,
        &p,
        PROJ_K,
        gqa.k_proj.in_features,
        gqa.k_proj.out_features,
        &mut count,
    )?;
    try_attach_proj(
        &mut gqa.v_lora,
        st,
        &p,
        PROJ_V,
        gqa.v_proj.in_features,
        gqa.v_proj.out_features,
        &mut count,
    )?;
    try_attach_proj(
        &mut gqa.o_lora,
        st,
        &p,
        PROJ_O,
        gqa.o_proj.in_features,
        gqa.o_proj.out_features,
        &mut count,
    )?;
    Ok(count)
}

fn attach_lora_to_dense(dense: &mut DenseMlp, st: &SafeTensors, l: usize) -> Result<usize> {
    let mut count = 0;
    let p = format!("{PREFIX_LAYERS}{l}{PREFIX_MLP}");
    let in_feat = dense.gate_proj.in_features;
    let out_feat = dense.gate_proj.out_features;
    try_attach_proj(
        &mut dense.gate_lora,
        st,
        &p,
        PROJ_GATE,
        in_feat,
        out_feat,
        &mut count,
    )?;
    try_attach_proj(
        &mut dense.up_lora,
        st,
        &p,
        PROJ_UP,
        in_feat,
        out_feat,
        &mut count,
    )?;
    try_attach_proj(
        &mut dense.down_lora,
        st,
        &p,
        PROJ_DOWN,
        out_feat,
        in_feat,
        &mut count,
    )?;
    Ok(count)
}

/// Attach Low-Rank Adaptation (`LoRA`) delta weights from an open safetensors archive to the model.
///
/// # Errors
/// Returns an error if any `LoRA` delta target fails dimension checks or touches forbidden weights.
pub fn attach_lora_adapters(model: &mut Model, lora_st: &SafeTensors) -> Result<usize> {
    let activation = parse_lora_activation_from_safetensors(lora_st)?;
    if let LoraActivation::AfterInvocation {
        ref invocation_tokens,
    } = activation
    {
        tracing::debug!(
            invocation_tokens = ?invocation_tokens,
            "Attached aLoRA adapter with AfterInvocation token sequence"
        );
    }
    let mut total_attached = 0;

    let stack_loop = model.unrolled_stack_loop().copied();
    for layer in &mut model.layers {
        if !layer.is_active() {
            continue;
        }
        let l = match stack_loop {
            Some(stack) => stack.physical_layer(layer.layer_idx.get()),
            None => layer.layer_idx.get(),
        };
        match &mut layer.attention {
            AttentionModule::Kda(kda) => {
                total_attached += attach_lora_to_kda(kda, lora_st, l)?;
            }
            AttentionModule::Mla(mla) => {
                total_attached += attach_lora_to_mla(mla, lora_st, l)?;
            }
            AttentionModule::Gqa(gqa) => {
                total_attached += attach_lora_to_gqa(gqa, lora_st, l)?;
            }
            AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => {}
        }
        if let MlpModule::Dense(dense) = &mut layer.mlp {
            total_attached += attach_lora_to_dense(dense, lora_st, l)?;
        }
    }

    if model.lm_head.in_features > 0 && model.lm_head.out_features > 0 {
        for alias in LM_HEAD_TARGET_ALIASES {
            if let Some(delta) = load_lora_delta(
                lora_st,
                alias,
                model.lm_head.in_features,
                model.lm_head.out_features,
            )? {
                model.lm_head_lora = Some(delta);
                total_attached += 1;
                break;
            }
        }
    }

    Ok(total_attached)
}

/// Activation mode for a `LoRA` or `aLoRA` (Activated `LoRA`) adapter (`L145.D.2`).
///
/// Normative reference: `docs/design/llama_cpp_parity_ecosystem.md` §6.1–§6.3.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
pub enum LoraActivation {
    /// Classic `LoRA`: active across all prompt and generated token positions.
    #[default]
    Always,
    /// Activated `LoRA` (`aLoRA`): positions strictly before the first occurrence of
    /// `invocation_tokens` run base weights (`scale = 0.0`) so their prefix-cache entries
    /// are shared with the base model (`AdapterIdentity::None`); positions at and after
    /// the start of `invocation_tokens` apply the adapter delta.
    AfterInvocation {
        /// Contiguous token ID sequence that triggers adapter activation.
        invocation_tokens: Vec<u32>,
    },
}

impl LoraActivation {
    /// Returns the invocation token sequence if this adapter uses `AfterInvocation`.
    #[must_use]
    pub const fn invocation_tokens(&self) -> Option<&[u32]> {
        match self {
            Self::Always => None,
            Self::AfterInvocation { invocation_tokens } => Some(invocation_tokens.as_slice()),
        }
    }

    /// Returns `true` when this activation mode requires an invocation sequence (`AfterInvocation` with non-empty tokens).
    #[must_use]
    pub const fn is_after_invocation(&self) -> bool {
        matches!(
            self,
            Self::AfterInvocation { invocation_tokens } if !invocation_tokens.is_empty()
        )
    }

    /// Find the starting token index in `tokens` where this adapter becomes active.
    ///
    /// - For [`Self::Always`] (or an empty `invocation_tokens` slice), returns `Some(0)`.
    /// - For [`Self::AfterInvocation`], returns `Some(idx)` for the first contiguous match of
    ///   `invocation_tokens` in `tokens`, or `None` if the invocation sequence has not occurred.
    #[must_use]
    pub fn activation_start_pos(&self, tokens: &[u32]) -> Option<usize> {
        match self {
            Self::Always => Some(0),
            Self::AfterInvocation { invocation_tokens } => {
                if invocation_tokens.is_empty() {
                    return Some(0);
                }
                if tokens.len() < invocation_tokens.len() {
                    return None;
                }
                tokens
                    .windows(invocation_tokens.len())
                    .position(|window| window == invocation_tokens.as_slice())
            }
        }
    }

    /// Returns `true` if the adapter is active at token index `pos` within `tokens`.
    #[must_use]
    pub fn is_active_at(&self, tokens: &[u32], pos: usize) -> bool {
        self.activation_start_pos(tokens)
            .is_some_and(|start| pos >= start)
    }

    /// Returns `true` when this adapter is active over `prior_tokens ++ [next_token]` without
    /// allocating a combined token buffer (`L179.A`).
    #[must_use]
    pub fn is_active_after_appending(&self, prior_tokens: &[u32], next_token: u32) -> bool {
        match self {
            Self::Always => true,
            Self::AfterInvocation { invocation_tokens } => {
                let Some((&inv_last, inv_prefix)) = invocation_tokens.split_last() else {
                    return true;
                };
                self.activation_start_pos(prior_tokens).is_some()
                    || (inv_last == next_token && prior_tokens.ends_with(inv_prefix))
            }
        }
    }

    /// Split `prompt_tokens` into `(pre_invocation_base_tokens, post_invocation_adapter_tokens)`.
    ///
    /// Pre-invocation tokens run purely on base weights (`scale = 0.0`) and share `AdapterIdentity::None`
    /// in the prefix cache; post-invocation tokens run with the adapter active.
    #[must_use]
    pub fn split_prompt_tokens<'a>(&self, prompt_tokens: &'a [u32]) -> (&'a [u32], &'a [u32]) {
        match self.activation_start_pos(prompt_tokens) {
            Some(0) => (&[], prompt_tokens),
            Some(idx) => prompt_tokens.split_at(idx.min(prompt_tokens.len())),
            None => (prompt_tokens, &[]),
        }
    }
}

const META_ALORA_KEYS: &[&str] = &[
    "adapter.alora.invocation_tokens",
    "alora_invocation_tokens",
    "invocation_tokens",
];

/// Parse a string representation of invocation token IDs (e.g. `"[101, 102]"` or `"101, 102"`).
///
/// # Errors
/// Returns [`flm_common::Error::Tensor`] if any token cannot be parsed as a `u32`.
pub fn parse_invocation_tokens_str(raw: &str) -> Result<Vec<u32>> {
    let trimmed = raw.trim();
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed)
        .trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let mut tokens = Vec::new();
    for part in inner.split([',', ' ', '\t', '\n', '\r']) {
        let piece = part.trim();
        if piece.is_empty() {
            continue;
        }
        let token_id = piece.parse::<u32>().map_err(|err| {
            flm_common::Error::Tensor(format!(
                "Invalid aLoRA invocation token '{piece}' in '{raw}': {err}"
            ))
        })?;
        tokens.push(token_id);
    }
    Ok(tokens)
}

/// Resolve [`LoraActivation`] from a string key-value metadata map (`safetensors` `__metadata__`).
///
/// # Errors
/// Returns [`flm_common::Error::Tensor`] if an invocation token entry is present but malformed.
pub fn parse_lora_activation_from_metadata<S: std::hash::BuildHasher>(
    meta: &std::collections::HashMap<String, String, S>,
) -> Result<LoraActivation> {
    for &key in META_ALORA_KEYS {
        if let Some(raw) = meta.get(key) {
            let invocation_tokens = parse_invocation_tokens_str(raw)?;
            if invocation_tokens.is_empty() {
                return Ok(LoraActivation::Always);
            }
            return Ok(LoraActivation::AfterInvocation { invocation_tokens });
        }
    }
    Ok(LoraActivation::Always)
}

/// Resolve [`LoraActivation`] from an open [`SafeTensors`] archive.
///
/// # Errors
/// Returns [`flm_common::Error::Tensor`] if the invocation metadata is malformed.
pub fn parse_lora_activation_from_safetensors(st: &SafeTensors) -> Result<LoraActivation> {
    let meta = st.metadata();
    for &key in META_ALORA_KEYS {
        if let Some(raw) = meta.get(key) {
            let invocation_tokens = parse_invocation_tokens_str(raw)?;
            if invocation_tokens.is_empty() {
                return Ok(LoraActivation::Always);
            }
            return Ok(LoraActivation::AfterInvocation { invocation_tokens });
        }
    }
    Ok(LoraActivation::Always)
}

/// Resolve [`LoraActivation`] from a [`flm_safetensors::GgufMappedStore`].
///
/// # Errors
/// Returns [`flm_common::Error::Tensor`] if the GGUF invocation token metadata is malformed.
pub fn parse_lora_activation_from_gguf(
    store: &flm_safetensors::GgufMappedStore,
) -> Result<LoraActivation> {
    use flm_safetensors::GgufMetadataValue;
    for &key in META_ALORA_KEYS {
        if let Some(val) = store.metadata().get(key) {
            let invocation_tokens = match val {
                GgufMetadataValue::String(s) => parse_invocation_tokens_str(s)?,
                GgufMetadataValue::StringArray(items) => {
                    let mut out = Vec::with_capacity(items.len());
                    for item in items {
                        out.extend(parse_invocation_tokens_str(item)?);
                    }
                    out
                }
                GgufMetadataValue::U32(v) => vec![*v],
                GgufMetadataValue::I32(v) => {
                    let token = u32::try_from(*v).map_err(|err| {
                        flm_common::Error::Tensor(format!(
                            "Negative GGUF aLoRA invocation token {v}: {err}"
                        ))
                    })?;
                    vec![token]
                }
                GgufMetadataValue::U64(v) => {
                    let token = u32::try_from(*v).map_err(|err| {
                        flm_common::Error::Tensor(format!(
                            "Overflowing GGUF aLoRA invocation token {v}: {err}"
                        ))
                    })?;
                    vec![token]
                }
                other => {
                    return Err(flm_common::Error::Tensor(format!(
                        "Unsupported GGUF metadata type for '{key}': {other:?}"
                    )));
                }
            };
            if invocation_tokens.is_empty() {
                return Ok(LoraActivation::Always);
            }
            return Ok(LoraActivation::AfterInvocation { invocation_tokens });
        }
    }
    Ok(LoraActivation::Always)
}

/// Resolve [`LoraActivation`] from a Hugging Face PEFT `adapter_config.json` payload.
///
/// # Errors
/// Returns [`flm_common::Error::Tensor`] if the JSON is malformed or contains invalid token IDs.
pub fn parse_lora_activation_from_adapter_config_json(json_bytes: &[u8]) -> Result<LoraActivation> {
    let value: serde_json::Value = serde_json::from_slice(json_bytes).map_err(|err| {
        flm_common::Error::Tensor(format!("Failed to parse adapter_config.json: {err}"))
    })?;
    let Some(obj) = value.as_object() else {
        return Ok(LoraActivation::Always);
    };
    for &key in META_ALORA_KEYS {
        if let Some(field) = obj.get(key) {
            let invocation_tokens = match field {
                serde_json::Value::Null => Vec::new(),
                serde_json::Value::String(s) => parse_invocation_tokens_str(s)?,
                serde_json::Value::Array(arr) => {
                    let mut tokens = Vec::with_capacity(arr.len());
                    for item in arr {
                        let Some(num) = item.as_u64() else {
                            return Err(flm_common::Error::Tensor(format!(
                                "Non-integer token ID in '{key}' array: {item}"
                            )));
                        };
                        let token_id = u32::try_from(num).map_err(|err| {
                            flm_common::Error::Tensor(format!(
                                "Token ID overflow in '{key}': {num} ({err})"
                            ))
                        })?;
                        tokens.push(token_id);
                    }
                    tokens
                }
                other => {
                    return Err(flm_common::Error::Tensor(format!(
                        "Unsupported JSON type for '{key}' in adapter_config.json: {other}"
                    )));
                }
            };
            if invocation_tokens.is_empty() {
                return Ok(LoraActivation::Always);
            }
            return Ok(LoraActivation::AfterInvocation { invocation_tokens });
        }
    }
    Ok(LoraActivation::Always)
}

const ADAPTER_CONFIG_JSON_FILE: &str = "adapter_config.json";

/// Inspect an adapter path (directory, `.safetensors`, `.gguf`, or `adapter_config.json`)
/// to determine its [`LoraActivation`] mode (`L145.D.2`).
///
/// # Errors
/// Returns [`flm_common::Error`] if an existing metadata file contains malformed invocation tokens.
pub fn read_lora_activation_from_path(path: &Path) -> Result<LoraActivation> {
    if !path.exists() {
        return Ok(LoraActivation::Always);
    }
    if path.is_dir() {
        let cfg_path = path.join(ADAPTER_CONFIG_JSON_FILE);
        if cfg_path.is_file() {
            let bytes = std::fs::read(&cfg_path).map_err(|err| {
                flm_common::Error::Io(std::io::Error::new(
                    err.kind(),
                    format!("Failed to read '{}': {err}", cfg_path.display()),
                ))
            })?;
            let act = parse_lora_activation_from_adapter_config_json(&bytes)?;
            if act.is_after_invocation() {
                return Ok(act);
            }
        }
        if let Some(st_path) = find_lora_path(path) {
            let st = SafeTensors::open(&st_path)?;
            return parse_lora_activation_from_safetensors(&st);
        }
        return Ok(LoraActivation::Always);
    }

    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    if ext.eq_ignore_ascii_case("json") {
        let bytes = std::fs::read(path).map_err(|err| {
            flm_common::Error::Io(std::io::Error::new(
                err.kind(),
                format!("Failed to read '{}': {err}", path.display()),
            ))
        })?;
        return parse_lora_activation_from_adapter_config_json(&bytes);
    }
    if ext.eq_ignore_ascii_case("gguf") {
        let store = flm_safetensors::GgufMappedStore::open(path)?;
        return parse_lora_activation_from_gguf(&store);
    }
    if ext.eq_ignore_ascii_case("safetensors") {
        match SafeTensors::open(path) {
            Ok(st) => {
                let act = parse_lora_activation_from_safetensors(&st)?;
                if act.is_after_invocation() {
                    return Ok(act);
                }
            }
            Err(err) => {
                tracing::debug!(
                    path = %path.display(),
                    error = %err,
                    "Failed to open safetensors while probing LoRA activation; checking sibling adapter_config.json"
                );
            }
        }
    }
    if let Some(parent) = path.parent() {
        let sibling_cfg = parent.join(ADAPTER_CONFIG_JSON_FILE);
        if sibling_cfg.is_file() {
            let bytes = std::fs::read(&sibling_cfg).map_err(|err| {
                flm_common::Error::Io(std::io::Error::new(
                    err.kind(),
                    format!("Failed to read '{}': {err}", sibling_cfg.display()),
                ))
            })?;
            return parse_lora_activation_from_adapter_config_json(&bytes);
        }
    }
    Ok(LoraActivation::Always)
}

const LORA_CANDIDATE_FILES: &[&str] = &[
    "lora_edge0_8b.safetensors",
    "lora_edge0_35b.safetensors",
    "lora.safetensors",
    "adapter_model.safetensors",
];
const LORA_PREFIX_PRIMARY: &str = "lora";
const LORA_PREFIX_ADAPTER: &str = "adapter";
const SAFETENSORS_EXT_SUFFIX: &str = ".safetensors";

/// Locate a `LoRA` adapter checkpoint file within a model directory, if present.
#[must_use]
pub fn find_lora_path(dir: &Path) -> Option<std::path::PathBuf> {
    for candidate in LORA_CANDIDATE_FILES {
        let c = dir.join(candidate);
        if c.exists() {
            return Some(c);
        }
    }
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) => {
            tracing::trace!(error = %err, "Failed to read directory for LoRA adapter");
            return None;
        }
    };
    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                tracing::debug!(error = %err, "failed reading directory entry while scanning for LoRA adapter");
                continue;
            }
        };
        let path = entry.path();
        if let Some(file_name) = path.file_name().and_then(|n| n.to_str())
            && (file_name.starts_with(LORA_PREFIX_PRIMARY)
                || file_name.starts_with(LORA_PREFIX_ADAPTER))
            && file_name.ends_with(SAFETENSORS_EXT_SUFFIX)
        {
            return Some(path);
        }
    }
    None
}
