//! Strongly-typed `LoRA` adapter-digest cache keys and session state guards (`L179.A`).
//!
//! Ensures `radix_caches`, `chunk_caches`, `session_states`, `session_histories`, and cached-token
//! counters never leak KV state or reuse counts across distinct adapters, across base vs. adapter
//! turns, or across hot-reloaded versions of an adapter registered under the same name.

#![forbid(unsafe_code)]

use flm_runtime::{AdapterIdentity, AdapterSetDigest, TenantId};

use super::sampler_exec::active_lora_context;

/// Partition key scoping `RadixKvCache` and `ChunkCache` instances to `(TenantId, AdapterSetDigest)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AdapterCacheKey {
    /// Owning tenant identifier.
    pub tenant_id: TenantId,
    /// Canonical 32-byte SHA-256 content + scale digest of the effective active `LoRA` set
    /// ([`AdapterSetDigest::EMPTY`] for base weights and pre-invocation `aLoRA` spans).
    pub adapter_digest: AdapterSetDigest,
}

impl AdapterCacheKey {
    /// Construct a cache key scoped to `(tenant_id, adapter_digest)`.
    #[must_use]
    pub const fn new(tenant_id: TenantId, adapter_digest: AdapterSetDigest) -> Self {
        Self {
            tenant_id,
            adapter_digest,
        }
    }

    /// Construct the base-model (`AdapterSetDigest::EMPTY`) cache key for `tenant_id`.
    #[must_use]
    pub const fn base(tenant_id: TenantId) -> Self {
        Self {
            tenant_id,
            adapter_digest: AdapterSetDigest::EMPTY,
        }
    }
}

/// Cached `SessionState` paired with the exact [`AdapterSetDigest`] that produced its KV tensors.
#[derive(Debug)]
pub(crate) struct ScopedSessionState {
    pub(crate) adapter_digest: AdapterSetDigest,
    pub(crate) state: flm_engine::SessionState,
    pub(crate) last_logits: Vec<f32>,
}

impl ScopedSessionState {
    pub(crate) const fn new(
        adapter_digest: AdapterSetDigest,
        state: flm_engine::SessionState,
        last_logits: Vec<f32>,
    ) -> Self {
        Self {
            adapter_digest,
            state,
            last_logits,
        }
    }
}

/// Counter-backed incremental execution telemetry recorded by [`super::RuntimeBackend::write_session_rolling_checkpoint`] (`L180.F`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RollingCheckpointWriteStats {
    /// Rolling checkpoint ring chunk index.
    pub chunk_idx: usize,
    /// Prefix tokens reused from cached `SessionState` without re-prefilling (`0` on cold Turn 1).
    pub reused_prefix_tokens: usize,
    /// Newly evaluated delta tokens (`committed_seq_len - reused_prefix_tokens`, $O(\Delta T)$ on Turn $k > 1$).
    pub prefilled_delta_tokens: usize,
    /// Total sequence length committed in this rolling checkpoint.
    pub committed_seq_len: usize,
    /// On-disk `.flmprefix.slot{0,1}` file path written.
    pub path: std::path::PathBuf,
}

/// Convert serving-layer [`flm_tokenizer::chat_template::ToolSpec`] declarations into a request-scoped
/// immutable `Arc<[flm_agent::ToolSpec]>` (`0` global static tool-map retention, `L180.F`).
#[must_use]
pub fn convert_serve_tools_to_scoped_arc(
    tools: &[flm_tokenizer::chat_template::ToolSpec],
) -> std::sync::Arc<[flm_agent::ToolSpec]> {
    if tools.is_empty() {
        return std::sync::Arc::from([]);
    }
    let converted: Vec<flm_agent::ToolSpec> = tools
        .iter()
        .map(|spec| {
            flm_agent::ToolSpec::new(
                flm_agent::ToolName::new(spec.name.clone()),
                spec.description.clone(),
                spec.parameters.clone(),
            )
        })
        .collect();
    std::sync::Arc::from(converted.into_boxed_slice())
}

/// Adapter-scoped session history entry binding tenant ownership and token history to the exact
/// [`AdapterSetDigest`] active when the session turn was committed (`L179.A`).
#[derive(Debug, Clone)]
pub(crate) struct SessionHistoryEntry {
    pub(crate) tenant_id: TenantId,
    pub(crate) tenant_label: String,
    pub(crate) adapter_digest: AdapterSetDigest,
    pub(crate) tokens: Vec<u32>,
}

impl SessionHistoryEntry {
    #[must_use]
    pub(crate) const fn new(
        tenant_id: TenantId,
        tenant_label: String,
        adapter_digest: AdapterSetDigest,
        tokens: Vec<u32>,
    ) -> Self {
        Self {
            tenant_id,
            tenant_label,
            adapter_digest,
            tokens,
        }
    }
}

/// Adapter-scoped cached-prefix token count for a single session (`L179.A`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScopedCachedCount {
    pub(crate) adapter_digest: AdapterSetDigest,
    pub(crate) cached_tokens: usize,
}

impl ScopedCachedCount {
    #[must_use]
    pub(crate) const fn new(adapter_digest: AdapterSetDigest, cached_tokens: usize) -> Self {
        Self {
            adapter_digest,
            cached_tokens,
        }
    }

    #[must_use]
    pub(crate) fn count_if_matching(self, expected: AdapterSetDigest) -> Option<usize> {
        (self.adapter_digest == expected).then_some(self.cached_tokens)
    }
}

/// Resolve the active [`AdapterIdentity`] from the current thread-local `ActiveLoraContext`
/// (failing on unknown adapters or non-finite scales), or fall back to `runtime`'s global state.
///
/// # Errors
/// Returns an error string if the active `request_lora` references an unregistered adapter or a
/// non-finite scaling factor.
pub(crate) fn resolve_effective_adapter_identity(
    runtime: Option<&flm_runtime::Runtime>,
    context_tokens: Option<&[u32]>,
) -> Result<AdapterIdentity, String> {
    if let Some(ctx) = active_lora_context() {
        return ctx
            .manager
            .compute_adapter_identity(ctx.request_lora.as_deref(), context_tokens)
            .map_err(|err| err.to_string());
    }
    if let Some(rt) = runtime {
        return rt
            .lora_manager()
            .compute_adapter_identity(None, context_tokens)
            .map_err(|err| err.to_string());
    }
    Ok(AdapterIdentity::none())
}

/// Infallible lookup helper returning the currently active [`AdapterSetDigest`] when probing
/// cached-prefix counters or snapshots outside error-returning call sites.
#[must_use]
pub(crate) fn current_effective_adapter_digest(
    runtime: Option<&flm_runtime::Runtime>,
) -> Option<AdapterSetDigest> {
    match resolve_effective_adapter_identity(runtime, None) {
        Ok(identity) => Some(identity.digest()),
        Err(err) => {
            tracing::debug!(
                error = %err,
                "Active LoRA context invalid during cache digest lookup; treating as miss"
            );
            None
        }
    }
}
