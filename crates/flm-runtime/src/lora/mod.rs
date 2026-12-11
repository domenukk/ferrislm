//! `LoRA` adapter hot-swap manager and validated low-rank execution (`L76.C.3`, `L85.B.2`, `L179.A`).

mod layer_attach;
mod low_rank;
mod model_bind;
mod parse;

use std::{
    collections::{BTreeMap, HashMap},
    path::PathBuf,
    sync::{Arc, RwLock},
    time::{SystemTime, UNIX_EPOCH},
};

use flm_common::{Error, Result};
pub use flm_model::{
    LoraActivation, parse_invocation_tokens_str, parse_lora_activation_from_adapter_config_json,
    parse_lora_activation_from_gguf, parse_lora_activation_from_metadata,
    parse_lora_activation_from_safetensors, read_lora_activation_from_path,
};
pub use layer_attach::validate_resolved_for_model;
pub use low_rank::{
    DEFAULT_BASE_LORA_SCALE, LoraEvalScratch, LoraLowRankPair, LoraLowRankSpec, LoraProjectionKind,
    MAX_STACK_LORA_RANK, rank_to_f32,
};
use model_bind::ModelLoraCache;
pub use model_bind::{
    ActiveLoraModel, AdapterSubsetScope, LoraPrefillChunk, LoraTurnBinding,
    adapter_identity_for_resolved, compute_subset_identity,
};
use parse::{compute_adapter_content_digest, parse_adapter_safetensors};
use serde::{Deserialize, Serialize};

use crate::prefix_cache::{AdapterIdentity, AdapterSetDigest, hex_encode_32};

const DEFAULT_ADAPTER_SCALE: f32 = 1.0;
const ADAPTER_MODEL_FILENAME: &str = "adapter_model.safetensors";
const MS_PER_SEC: u64 = 1_000;

const fn default_adapter_scale() -> f32 {
    DEFAULT_ADAPTER_SCALE
}

/// Identifier for a per-request `LoRA` adapter override (`L145.D.2`).
///
/// Accepts either a zero-based slot index (`{"id": 0, "scale": 0.5}`) matching `llama-server`
/// or an explicit adapter name (`{"id": "my_adapter", "scale": 0.5}`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RequestLoraId {
    /// Zero-based index into [`AdapterHotSwapManager::list_adapters`].
    Index(usize),
    /// Explicit adapter name.
    Name(String),
}

/// Per-request `LoRA` adapter scale specification (`{ id, scale }`, `L145.D.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestLoraAdapter {
    /// Adapter index or name.
    pub id: RequestLoraId,
    /// Per-request scaling factor overriding the global `/lora-adapters` scale (`0.0` disables the adapter).
    pub scale: f32,
}

impl RequestLoraAdapter {
    /// Create a per-request `LoRA` override by zero-based slot index.
    #[must_use]
    pub const fn by_index(id: usize, scale: f32) -> Self {
        Self {
            id: RequestLoraId::Index(id),
            scale,
        }
    }

    /// Create a per-request `LoRA` override by adapter name.
    #[must_use]
    pub fn by_name(name: impl Into<String>, scale: f32) -> Self {
        Self {
            id: RequestLoraId::Name(name.into()),
            scale,
        }
    }
}

/// Metadata and validated low-rank `(lora_A, lora_B)` matrices of an installed `LoRA` adapter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdapterInfo {
    /// Unique identifier for the adapter.
    pub name: String,
    /// Filesystem path to the adapter `.safetensors` artifact.
    pub path: PathBuf,
    /// Decoder layers targeted by this adapter (empty means all layers present in [`Self::pairs`]).
    pub target_layers: Vec<usize>,
    /// Milliseconds since UNIX epoch when the adapter was loaded.
    pub loaded_at_ms: u64,
    /// Whether the adapter is currently active for inference.
    pub is_active: bool,
    /// Global scaling factor configured via `/lora-adapters` (defaults to `1.0`, `L145.D.2`).
    #[serde(default = "default_adapter_scale")]
    pub scale: f32,
    /// Activation policy (`Always` or `AfterInvocation`, `L145.D.2`).
    #[serde(default)]
    pub activation: LoraActivation,
    /// Canonical 32-byte SHA-256 content/configuration digest invalidating caches on hot-reload.
    #[serde(default)]
    pub content_digest_sha256: [u8; 32],
    /// Lowercase 64-char hex representation of [`Self::content_digest_sha256`].
    #[serde(default)]
    pub content_digest_hex: String,
    /// Raw `.safetensors` SHA-256 digest retained for recomputing [`Self::content_digest_sha256`]
    /// when [`Self::activation`] is updated.
    #[serde(skip)]
    raw_file_sha256: [u8; 32],
    /// Validated low-rank `(A: [r, in_features], B: [out_features, r])` matrix pairs (shared `Arc`).
    #[serde(skip)]
    pairs: Arc<[LoraLowRankPair]>,
    /// Total retained raw weight bytes across all paired tensors in the adapter.
    #[serde(default)]
    pub total_weight_bytes: usize,
    /// Euclidean ($`L_2`$) norm across all decoded `f32` tensor elements.
    #[serde(default)]
    pub tensor_l2_norm: f64,
    /// Resolved `LoRA` bottleneck rank `r`.
    #[serde(default)]
    pub rank: usize,
    /// Resolved `LoRA` scaling numerator `alpha` (`base_scale = alpha / r`).
    #[serde(default)]
    pub lora_alpha: f32,
    /// Resolved target module identifiers (e.g. `["q_proj", "v_proj"]` or `["lm_head"]`).
    #[serde(default)]
    pub target_modules: Vec<String>,
    /// Alias of `target_modules` for `/v1/lora/list` inspection.
    #[serde(default)]
    pub targets: Vec<String>,
}

impl AdapterInfo {
    /// Validated low-rank `(lora_A, lora_B)` matrix pairs stored by this adapter.
    #[must_use]
    pub fn pairs(&self) -> &[LoraLowRankPair] {
        &self.pairs
    }

    /// Lookup a validated low-rank pair by canonical target name (e.g. `"lm_head"` or
    /// `"model.layers.0.self_attn.q_proj"`).
    #[must_use]
    pub fn pair_for_target(&self, target: &str) -> Option<&LoraLowRankPair> {
        self.pairs.iter().find(|pair| pair.target == target)
    }

    /// Canonical 32-byte content/configuration [`AdapterSetDigest`] for this loaded version.
    #[must_use]
    pub const fn content_digest(&self) -> AdapterSetDigest {
        AdapterSetDigest::from_raw(self.content_digest_sha256)
    }

    /// Returns `true` when `layer_idx` is enabled by [`Self::target_layers`].
    #[must_use]
    pub fn applies_to_layer(&self, layer_idx: usize) -> bool {
        self.target_layers.is_empty() || self.target_layers.contains(&layer_idx)
    }

    /// Returns `true` when this adapter contains at least one enabled decoder layer projection.
    #[must_use]
    pub fn has_layer_projections(&self) -> bool {
        self.pairs.iter().any(|pair| match &pair.kind {
            LoraProjectionKind::LayerProjection { layer_idx, .. } => {
                self.applies_to_layer(*layer_idx)
            }
            LoraProjectionKind::LmHead => false,
        })
    }

    /// Returns `true` when this adapter contains at least one `lm_head` projection pair.
    #[must_use]
    pub fn has_lm_head_projections(&self) -> bool {
        self.pairs
            .iter()
            .any(|pair| matches!(pair.kind, LoraProjectionKind::LmHead))
    }

    /// Apply this adapter's `lm_head` low-rank delta `output += scale * (alpha / r) * B(A * input)`
    /// using caller-provided `rank_scratch` (zero heap allocation in steady state).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `input`/`output` lengths do not match the `lm_head`
    /// `(in_features, out_features)`, or [`Error::Config`] if `scale` is non-finite.
    pub fn apply_lm_head_scaled_with_scratch(
        &self,
        input: &[f32],
        output: &mut [f32],
        scale: f32,
        rank_scratch: &mut [f32],
    ) -> Result<()> {
        if !scale.is_finite() {
            return Err(Error::Config(format!(
                "LoRA adapter '{}' scale must be finite, got {scale}",
                self.name
            )));
        }
        for pair in self.pairs.iter() {
            if matches!(pair.kind, LoraProjectionKind::LmHead) {
                pair.apply_scaled_with_scratch(input, output, scale, rank_scratch)?;
            }
        }
        Ok(())
    }

    /// Apply a named target's low-rank delta `output += scale * (alpha / r) * B(A * input)` with
    /// strict shape validation and zero heap allocation (for `rank <= MAX_STACK_LORA_RANK`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `target` is absent or `scale` is non-finite, or
    /// [`Error::InvalidShape`] if `input`/`output` dimensions mismatch `(in_features, out_features)`.
    pub fn apply_target_scaled(
        &self,
        target: &str,
        input: &[f32],
        output: &mut [f32],
        scale: f32,
    ) -> Result<()> {
        let pair = self.pair_for_target(target).ok_or_else(|| {
            Error::Config(format!(
                "LoRA adapter '{}' does not contain target '{target}'",
                self.name
            ))
        })?;
        pair.apply_scaled(input, output, scale)
    }

    /// Apply this adapter's `lm_head` low-rank delta gated by [`Self::activation`] over
    /// `context_tokens`.
    ///
    /// # Errors
    /// Returns [`Error`] on non-finite `scale` or dimension mismatch.
    pub fn apply_lm_head_for_tokens(
        &self,
        input: &[f32],
        output: &mut [f32],
        scale: f32,
        context_tokens: &[u32],
        rank_scratch: &mut [f32],
    ) -> Result<()> {
        if self
            .activation
            .activation_start_pos(context_tokens)
            .is_some()
        {
            self.apply_lm_head_scaled_with_scratch(input, output, scale, rank_scratch)?;
        }
        Ok(())
    }
}

/// Thread-safe manager for dynamic `LoRA` adapter hot-swapping during runtime serving.
#[derive(Debug, Default)]
pub struct AdapterHotSwapManager {
    adapters: RwLock<HashMap<String, AdapterInfo>>,
    model_cache: Arc<ModelLoraCache>,
}

impl AdapterHotSwapManager {
    /// Create a new empty adapter hot-swap manager.
    #[must_use]
    pub fn new() -> Self {
        Self {
            adapters: RwLock::new(HashMap::new()),
            model_cache: Arc::new(ModelLoraCache::default()),
        }
    }

    /// Load or hot-swap a validated low-rank `LoRA` adapter into the active manager (`L85.B.2`, `L179.A`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] or [`Error::InvalidShape`] if `name` is empty, the artifact cannot
    /// be read, `.safetensors` headers/offsets are truncated, any `lora_A`/`lora_B` tensor is
    /// unpaired or non-2D, ranks disagree, or weights contain non-finite values.
    pub fn load_adapter(
        &self,
        name: String,
        path: PathBuf,
        target_layers: Vec<usize>,
    ) -> Result<AdapterInfo> {
        self.load_adapter_with_options(name, path, target_layers, None, DEFAULT_ADAPTER_SCALE)
    }

    /// Load an adapter and atomically publish it with explicit optional [`LoraActivation`] and
    /// initial `scale` so concurrent readers never observe an unscaled intermediate adapter (`L180.F`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] or [`Error::InvalidShape`] if validation or `.safetensors` parsing fails.
    pub fn load_adapter_with_options(
        &self,
        name: String,
        path: PathBuf,
        target_layers: Vec<usize>,
        activation_override: Option<LoraActivation>,
        initial_scale: f32,
    ) -> Result<AdapterInfo> {
        if name.trim().is_empty() {
            return Err(Error::Config("Adapter name cannot be empty".to_owned()));
        }
        if !initial_scale.is_finite() {
            return Err(Error::Config(format!(
                "LoRA adapter scale for '{name}' must be finite"
            )));
        }
        let resolved_path = if path.is_dir() {
            path.join(ADAPTER_MODEL_FILENAME)
        } else {
            path
        };

        let parsed = parse_adapter_safetensors(&resolved_path, target_layers)?;
        let effective_activation = activation_override.unwrap_or(parsed.activation);
        let content_digest_sha256 = compute_adapter_content_digest(
            &parsed.raw_file_sha256,
            parsed.rank,
            parsed.lora_alpha,
            &parsed.target_layers,
            &effective_activation,
        );
        let content_digest_hex = hex_encode_32(&content_digest_sha256);
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |dur| {
                dur.as_secs()
                    .saturating_mul(MS_PER_SEC)
                    .saturating_add(u64::from(dur.subsec_millis()))
            });

        let info = AdapterInfo {
            name: name.clone(),
            path: resolved_path,
            target_layers: parsed.target_layers,
            loaded_at_ms: now_ms,
            is_active: true,
            scale: initial_scale,
            activation: effective_activation,
            content_digest_sha256,
            content_digest_hex,
            raw_file_sha256: parsed.raw_file_sha256,
            pairs: Arc::from(parsed.pairs),
            total_weight_bytes: parsed.total_weight_bytes,
            tensor_l2_norm: parsed.tensor_l2_norm,
            rank: parsed.rank,
            lora_alpha: parsed.lora_alpha,
            target_modules: parsed.target_modules.clone(),
            targets: parsed.target_modules,
        };

        let replaced = {
            let mut lock = self.adapters.write().map_err(|err| {
                Error::Compute(format!("AdapterHotSwapManager lock poisoned: {err}"))
            })?;
            lock.insert(name, info.clone()).is_some()
        };
        if replaced {
            self.model_cache.clear();
        }
        Ok(info)
    }

    /// Load an adapter and explicitly set its [`LoraActivation`] policy (`L145.D.2`).
    ///
    /// # Errors
    /// Returns [`Error`] if loading fails or lock acquisition fails.
    pub fn load_adapter_with_activation(
        &self,
        name: String,
        path: PathBuf,
        target_layers: Vec<usize>,
        activation: LoraActivation,
    ) -> Result<AdapterInfo> {
        self.load_adapter_with_options(
            name,
            path,
            target_layers,
            Some(activation),
            DEFAULT_ADAPTER_SCALE,
        )
    }

    /// Update the global `/lora-adapters` scaling factor for a loaded adapter (`L145.D.2`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `scale` is non-finite or the adapter does not exist.
    pub fn set_adapter_scale(&self, name: &str, scale: f32) -> Result<AdapterInfo> {
        if !scale.is_finite() {
            return Err(Error::Config(format!(
                "LoRA adapter scale for '{name}' must be finite"
            )));
        }
        self.adapters
            .write()
            .map_err(|err| Error::Compute(format!("AdapterHotSwapManager lock poisoned: {err}")))?
            .get_mut(name)
            .map(|adapter| {
                adapter.scale = scale;
                adapter.clone()
            })
            .ok_or_else(|| Error::Config(format!("Adapter '{name}' not found")))
    }

    /// Return the global `/lora-adapters` scale for `name`, if loaded (`L145.D.2`).
    #[must_use]
    pub fn adapter_scale(&self, name: &str) -> Option<f32> {
        self.get_adapter(name).map(|adapter| adapter.scale)
    }

    /// Update the [`LoraActivation`] mode for a loaded adapter and recompute its content digest (`L145.D.2`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if the adapter does not exist.
    pub fn set_adapter_activation(
        &self,
        name: &str,
        activation: LoraActivation,
    ) -> Result<AdapterInfo> {
        let updated = self
            .adapters
            .write()
            .map_err(|err| Error::Compute(format!("AdapterHotSwapManager lock poisoned: {err}")))?
            .get_mut(name)
            .map(|adapter| {
                adapter.activation = activation;
                adapter.content_digest_sha256 = compute_adapter_content_digest(
                    &adapter.raw_file_sha256,
                    adapter.rank,
                    adapter.lora_alpha,
                    &adapter.target_layers,
                    &adapter.activation,
                );
                adapter.content_digest_hex = hex_encode_32(&adapter.content_digest_sha256);
                adapter.clone()
            })
            .ok_or_else(|| Error::Config(format!("Adapter '{name}' not found")))?;
        self.model_cache.clear();
        Ok(updated)
    }

    /// Resolve the effective `(AdapterInfo, scale)` list for a request (`L145.D.2`).
    ///
    /// - When `request_lora` is `None`, returns all loaded active adapters with their global `/lora-adapters` scales.
    /// - When `request_lora` is `Some(overrides)`, validates every `{ id, scale }` entry and returns
    ///   the resolved adapters with their per-request scales (an empty slice disables all adapters).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if any per-request `scale` is non-finite or references an unknown adapter.
    pub fn resolve_effective_adapters(
        &self,
        request_lora: Option<&[RequestLoraAdapter]>,
    ) -> Result<Vec<(AdapterInfo, f32)>> {
        let adapters = self.list_adapters();
        let Some(overrides) = request_lora else {
            return Ok(adapters
                .into_iter()
                .filter(|adapter| adapter.is_active)
                .map(|adapter| {
                    let scale = adapter.scale;
                    (adapter, scale)
                })
                .collect());
        };

        let mut scale_by_idx: BTreeMap<usize, f32> = BTreeMap::new();
        for entry in overrides {
            if !entry.scale.is_finite() {
                return Err(Error::Config(
                    "Per-request LoRA scale must be finite".to_owned(),
                ));
            }
            let idx = match &entry.id {
                RequestLoraId::Index(i) => {
                    if *i >= adapters.len() {
                        return Err(Error::Config(format!(
                            "LoRA adapter id {i} out of range (loaded adapters: {})",
                            adapters.len()
                        )));
                    }
                    *i
                }
                RequestLoraId::Name(name) => adapters
                    .iter()
                    .position(|adapter| adapter.name == *name)
                    .ok_or_else(|| Error::Config(format!("LoRA adapter '{name}' not found")))?,
            };
            scale_by_idx.insert(idx, entry.scale);
        }

        let mut resolved = Vec::with_capacity(scale_by_idx.len());
        for (idx, scale) in scale_by_idx {
            if let Some(adapter) = adapters.get(idx) {
                resolved.push((adapter.clone(), scale));
            }
        }
        Ok(resolved)
    }

    /// Resolve and bind a request's effective adapters against `base_model`, validating all low-rank
    /// projection dimensions and caching any shallow layer-bound [`flm_model::Model`] view (`L179.A`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] on unknown adapter / non-finite scale or [`Error::InvalidShape`]
    /// if any targeted projection mismatches `base_model`.
    pub fn bind_for_request(
        &self,
        base_model: &flm_model::Model,
        request_lora: Option<&[RequestLoraAdapter]>,
    ) -> Result<LoraTurnBinding> {
        let resolved = self.resolve_effective_adapters(request_lora)?;
        if resolved.is_empty() {
            return Ok(LoraTurnBinding::empty());
        }
        LoraTurnBinding::build(base_model, resolved, Arc::clone(&self.model_cache))
    }

    /// Compute the [`AdapterIdentity`] (incorporating 32-byte content/version SHA-256 digests and
    /// scales) for a request's effective adapter set (`L145.D.2`, `L179.A`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `request_lora` contains unknown adapter IDs or non-finite scales.
    pub fn compute_adapter_identity(
        &self,
        request_lora: Option<&[RequestLoraAdapter]>,
        context_tokens: Option<&[u32]>,
    ) -> Result<AdapterIdentity> {
        let resolved = self.resolve_effective_adapters(request_lora)?;
        Ok(adapter_identity_for_resolved(&resolved, context_tokens))
    }

    /// Return the slice of `prompt_tokens` strictly preceding the earliest active `LoRA` invocation
    /// point (`L145.D.2`).
    ///
    /// - If no adapter is active (`scale == 0.0` or no adapters loaded), returns `prompt_tokens`.
    /// - If any active adapter uses [`LoraActivation::Always`], returns `&[]`.
    /// - If active adapters use [`LoraActivation::AfterInvocation`], returns `&prompt_tokens[..earliest_start]`
    ///   (or all of `prompt_tokens` if not triggered), which runs on base weights and shares
    ///   [`AdapterIdentity::None`] prefix-cache blocks.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `request_lora` is invalid.
    pub fn pre_invocation_base_tokens<'a>(
        &self,
        prompt_tokens: &'a [u32],
        request_lora: Option<&[RequestLoraAdapter]>,
    ) -> Result<&'a [u32]> {
        let resolved = self.resolve_effective_adapters(request_lora)?;
        let mut earliest_start: Option<usize> = None;
        let mut any_non_zero = false;
        for (adapter, scale) in resolved {
            if !adapter.is_active || scale == 0.0 || !scale.is_finite() {
                continue;
            }
            any_non_zero = true;
            if let Some(pos) = adapter.activation.activation_start_pos(prompt_tokens) {
                earliest_start = Some(earliest_start.map_or(pos, |prev| prev.min(pos)));
            }
        }
        if !any_non_zero {
            return Ok(prompt_tokens);
        }
        match earliest_start {
            Some(0) => Ok(&[]),
            Some(idx) => {
                let (pre, _) = prompt_tokens.split_at(idx.min(prompt_tokens.len()));
                Ok(pre)
            }
            None => Ok(prompt_tokens),
        }
    }

    /// Apply a request's effective `lm_head` `LoRA` / `aLoRA` low-rank adapters to `logits` given
    /// the normalized hidden state `normed_hidden` and `context_tokens`, without heap allocation.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `request_lora` references an unknown adapter or non-finite scale,
    /// or [`Error::InvalidShape`] if `normed_hidden`/`logits` dimensions mismatch the adapter.
    pub fn apply_request_lm_head_adapters(
        &self,
        request_lora: Option<&[RequestLoraAdapter]>,
        context_tokens: &[u32],
        normed_hidden: &[f32],
        logits: &mut [f32],
        scratch: &mut LoraEvalScratch,
    ) -> Result<()> {
        let resolved = self.resolve_effective_adapters(request_lora)?;
        for (adapter, scale) in resolved {
            if adapter.is_active {
                adapter.apply_lm_head_for_tokens(
                    normed_hidden,
                    logits,
                    scale,
                    context_tokens,
                    scratch.rank_slice_mut(),
                )?;
            }
        }
        Ok(())
    }

    /// Fetch a loaded adapter by name (`L85.B.2`).
    #[must_use]
    pub fn get_adapter(&self, name: &str) -> Option<AdapterInfo> {
        match self.adapters.read() {
            Ok(guard) => guard.get(name).cloned(),
            Err(err) => {
                tracing::warn!(name, error = %err, "adapters RwLock poisoned in get_adapter");
                None
            }
        }
    }

    /// Unload an adapter by name and drop any cached bound-model views containing it.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if adapter does not exist or lock is poisoned.
    pub fn unload_adapter(&self, name: &str) -> Result<()> {
        let removed = {
            let mut lock = self.adapters.write().map_err(|err| {
                Error::Compute(format!("AdapterHotSwapManager lock poisoned: {err}"))
            })?;
            lock.remove(name).is_some()
        };
        if removed {
            self.model_cache.clear();
            Ok(())
        } else {
            Err(Error::Config(format!("Adapter '{name}' not found")))
        }
    }

    /// Return a snapshot list of all loaded adapters sorted deterministically by `(loaded_at_ms, name)`.
    #[must_use]
    pub fn list_adapters(&self) -> Vec<AdapterInfo> {
        match self.adapters.read() {
            Ok(lock) => {
                let mut list: Vec<AdapterInfo> = lock.values().cloned().collect();
                list.sort_by(|a, b| {
                    a.loaded_at_ms
                        .cmp(&b.loaded_at_ms)
                        .then_with(|| a.name.cmp(&b.name))
                });
                list
            }
            Err(err) => {
                tracing::warn!(error = %err, "adapters RwLock poisoned in list_adapters");
                Vec::new()
            }
        }
    }

    /// Return the count of currently loaded adapters.
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.adapters.read().map_or(0, |lock| lock.len())
    }

    /// Returns `true` when at least one loaded adapter is active with a finite non-zero global scale.
    #[must_use]
    pub fn has_effective_active_adapters(&self) -> bool {
        match self.adapters.read() {
            Ok(lock) => lock
                .values()
                .any(|a| a.is_active && a.scale.is_finite() && a.scale != 0.0),
            Err(err) => {
                tracing::warn!(error = %err, "adapters RwLock poisoned in has_effective_active_adapters");
                false
            }
        }
    }

    /// Return the number of live cached bound-model entries currently retained in `ModelLoraCache` (`L179.A`).
    #[must_use]
    pub fn cached_bound_model_count(&self) -> usize {
        self.model_cache.live_entry_count()
    }
}

/// Returns `true` if two decode requests with `adapter_a` and `adapter_b` can be coalesced
/// into the same decode batch (`L145.D.2`).
#[must_use]
pub fn can_coalesce_adapter_sets(
    adapter_a: &AdapterIdentity,
    adapter_b: &AdapterIdentity,
    mixed_sets_supported: bool,
) -> bool {
    mixed_sets_supported || adapter_a == adapter_b
}

/// Partition request [`AdapterIdentity`]s into isolated decode batches (`L145.D.2`).
#[must_use]
pub fn partition_into_isolated_adapter_batches(
    identities: &[AdapterIdentity],
    max_batch: usize,
    mixed_sets_supported: bool,
) -> Vec<Vec<usize>> {
    let cap = max_batch.max(1);
    let mut batches: Vec<(AdapterIdentity, Vec<usize>)> = Vec::new();
    for (idx, &identity) in identities.iter().enumerate() {
        if let Some((_, group)) = batches.iter_mut().find(|(group_id, group)| {
            group.len() < cap
                && can_coalesce_adapter_sets(group_id, &identity, mixed_sets_supported)
        }) {
            group.push(idx);
        } else {
            batches.push((identity, vec![idx]));
        }
    }
    batches.into_iter().map(|(_, group)| group).collect()
}
