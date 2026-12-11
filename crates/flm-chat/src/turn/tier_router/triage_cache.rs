#![forbid(unsafe_code)]
//! Content-addressed Zone 0 prefix cache and dynamic few-shot calibration examples
//! for pre-agent tier triage (`L194.A`).
//!
//! Splits pre-agent triage into:
//! - A radix-page-aligned (`256 B`) static `Role::System` Zone 0 warmed ONCE per
//!   `(model_id, sha256_16hex(aligned_system_prompt))` via `max_tokens = Some(0)`.
//! - A minimal per-turn `Role::User` message forked from the warm Zone 0 session via
//!   `InferenceBackend::fork_session_prefix` into a unique `tcall_<seq>` session so
//!   turns never leak user prompts across turns while reusing the static Zone 0 KV/KDA state.

use std::{
    collections::{HashMap, VecDeque},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

use flm_agent::{
    BranchId, ConfigFingerprint, ConversationId, ExecutionPath, GenerateRequest, InferenceBackend,
    Message, Role, SessionId, TokenCount, TokenEvent,
};
use flm_config::tiers::ModelTierSlot;
use sha2::{Digest, Sha256};

use super::TRIAGE_REPETITION_PENALTY;

/// Stable conversation identifier scoping cached Zone-0 pre-agent triage sessions (`L194.A`).
pub const TRIAGE_ZONE0_CONVERSATION_ID: &str = "flm_triage_zone0";

/// Maximum `(model_id, zone0_hash16)` entries retained in [`TriagePrefixCache`].
pub const MAX_CACHED_TRIAGE_KEYS: usize = 16;

/// Maximum 1-line dynamic calibration examples injected into the Zone-0 triage prompt.
pub const MAX_TRIAGE_CALIBRATION_EXAMPLES: usize = 4;

/// Number of leading SHA-256 bytes encoded into the content-addressed triage Zone-0 key (`16` hex chars).
const TRIAGE_ZONE0_HASH_BYTES: usize = 8;

/// Number of lowercase hex characters extracted from `SHA-256(aligned_system_prompt)`.
const TRIAGE_ZONE0_HASH_HEX_LEN: usize = TRIAGE_ZONE0_HASH_BYTES * 2;

/// Maximum events drained from a `max_tokens = 0` Zone-0 warmup handle if a backend ignores `max_tokens = 0`.
const MAX_WARMUP_DRAIN_EVENTS: usize = 64;

const fn nibble_to_hex(nibble: u8) -> char {
    match nibble & 0x0f {
        0 => '0',
        1 => '1',
        2 => '2',
        3 => '3',
        4 => '4',
        5 => '5',
        6 => '6',
        7 => '7',
        8 => '8',
        9 => '9',
        10 => 'a',
        11 => 'b',
        12 => 'c',
        13 => 'd',
        14 => 'e',
        _ => 'f',
    }
}

/// Content-addressed key for a warmed pre-agent triage Zone 0 prefix (`L194.A`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TriagePrefixCacheKey {
    /// Model identifier serving the pre-agent triage prompt.
    pub model_id: String,
    /// First 16 lowercase hex characters of `SHA-256(aligned_system_prompt)`.
    pub zone0_hash16: String,
}

impl TriagePrefixCacheKey {
    /// Constructs a canonical key for `(model_id, zone0_hash16)`.
    #[must_use]
    pub fn new(model_id: &str, zone0_hash16: &str) -> Self {
        Self {
            model_id: model_id.trim().to_ascii_lowercase(),
            zone0_hash16: zone0_hash16.to_owned(),
        }
    }
}

/// Prepared session handles for executing one pre-agent triage turn against a cached Zone 0 prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedTriageSession {
    /// Content-addressed Zone 0 `SessionId` (`flm_triage_zone0:tz0_<hash16>:0000000000000000`).
    pub zone0_session_id: SessionId,
    /// Content hash (`16` lowercase hex chars) of the aligned `Role::System` Zone 0 prompt.
    pub zone0_hash16: String,
    /// Fresh unique per-turn `SessionId` (`flm_triage_zone0:tcall_<seq>:0000000000000000`).
    pub call_session_id: SessionId,
    /// `true` if this call warmed `zone0_session_id` via `max_tokens = Some(0)`.
    pub warmed_now: bool,
    /// `true` if `backend.fork_session_prefix(&zone0_session_id, &call_session_id)` returned `true`.
    pub forked_from_zone0: bool,
    /// `true` if the backend supports stateful local Zone-0 prefix warmup.
    pub warmup_capable_backend: bool,
}

/// Computes the deterministic 16-character lowercase hex prefix of `SHA-256(aligned_system_prompt)`.
#[must_use]
pub fn triage_zone0_hash16(aligned_system_prompt: &str) -> String {
    let digest = Sha256::digest(aligned_system_prompt.as_bytes());
    let mut out = String::with_capacity(TRIAGE_ZONE0_HASH_HEX_LEN);
    for &byte in digest.iter().take(TRIAGE_ZONE0_HASH_BYTES) {
        out.push(nibble_to_hex(byte >> 4));
        out.push(nibble_to_hex(byte));
    }
    out
}

/// Builds the deterministic content-addressed Zone 0 [`SessionId`] for `hash16`.
#[must_use]
pub fn triage_zone0_session_id(hash16: &str) -> SessionId {
    SessionId::scoped(
        &ConversationId::new(TRIAGE_ZONE0_CONVERSATION_ID),
        &BranchId::new(format!("tz0_{hash16}")),
        &ConfigFingerprint::empty(),
    )
}

/// Returns `true` when `backend` executes on a local runtime execution path (`GpuVulkan`, `WebGpu`, or `CpuReference`).
#[must_use]
pub fn is_local_triage_backend(backend: &dyn InferenceBackend) -> bool {
    matches!(
        backend.caps().execution_path,
        ExecutionPath::GpuVulkan | ExecutionPath::WebGpu | ExecutionPath::CpuReference
    )
}

/// Returns `true` when `backend` is a stateful local runtime capable of retaining a warmed
/// `max_tokens = 0` Zone 0 KV/recurrent prefix across calls.
///
/// Checking `create_yield_handler(zone0_sid).is_some()` cleanly separates real local runtimes
/// (`LocalBackend`, `FailoverBackend` wrapping `LocalBackend`, and stateful prefix-caching
/// backends) from stateless test mocks that advertise `ExecutionPath::GpuVulkan` without session
/// state and would otherwise pop scripted responses on a `max_tokens = 0` warmup call.
#[must_use]
pub fn supports_local_triage_zone0_warmup(
    backend: &dyn InferenceBackend,
    zone0_sid: &SessionId,
) -> bool {
    is_local_triage_backend(backend) && backend.create_yield_handler(zone0_sid).is_some()
}

/// Builds up to `3` ultra-compact 1-line JSON few-shot calibration examples strictly from the tier
/// slots actually present in `available_higher_tiers` (`L194.A`).
///
/// Guarantees that no disallowed or unconfigured tier slot is ever mentioned in any example.
#[must_use]
pub fn format_triage_calibration_examples(
    available_higher_tiers: &[(ModelTierSlot, String)],
) -> String {
    let has_slot = |target: ModelTierSlot| {
        available_higher_tiers
            .iter()
            .any(|(slot, _)| *slot == target)
    };
    let has_small = has_slot(ModelTierSlot::Small);
    let has_medium = has_slot(ModelTierSlot::Medium);
    let has_large = has_slot(ModelTierSlot::Large);
    let has_frontier_xl = has_slot(ModelTierSlot::XLarge);
    let has_small_cloud = has_slot(ModelTierSlot::SmallCloud);
    let has_large_cloud = has_slot(ModelTierSlot::LargeCloud);

    let mut examples: Vec<&'static str> = Vec::with_capacity(MAX_TRIAGE_CALIBRATION_EXAMPLES);

    if has_small {
        examples.push(
            r#"- "Summarize this note in 2 bullet points" -> {"action":"route_to_tier","complexity":"low","target_tier":"small","thinking_mode":"off"}"#,
        );
    }
    if has_medium {
        examples.push(
            r#"- "Write a Rust parser function with unit tests" -> {"action":"route_to_tier","complexity":"moderate","target_tier":"medium","thinking_mode":"normal"}"#,
        );
    }
    if has_large {
        examples.push(
            r#"- "Build a multi-file web app with backend API, subagents, and integration tests" -> {"action":"route_to_tier","complexity":"high","target_tier":"large","thinking_mode":"deep"}"#,
        );
    } else if has_small_cloud {
        examples.push(
            r#"- "Refactor and debug this multi-file web and server module" -> {"action":"route_to_tier","complexity":"high","target_tier":"small_cloud","thinking_mode":"normal"}"#,
        );
    }
    if has_frontier_xl {
        examples.push(
            r#"- "Write a TLA+ safety proof for distributed consensus" -> {"action":"route_to_tier","complexity":"frontier","target_tier":"xlarge","thinking_mode":"deep"}"#,
        );
    } else if has_large_cloud {
        examples.push(
            r#"- "Write a TLA+ safety proof for distributed consensus" -> {"action":"route_to_tier","complexity":"frontier","target_tier":"large_cloud","thinking_mode":"deep"}"#,
        );
    }

    if examples.len() < MAX_TRIAGE_CALIBRATION_EXAMPLES && has_small_cloud && has_large {
        examples.push(
            r#"- "Refactor and debug this multi-file module" -> {"action":"route_to_tier","complexity":"high","target_tier":"small_cloud","thinking_mode":"normal"}"#,
        );
    }

    examples.truncate(MAX_TRIAGE_CALIBRATION_EXAMPLES);
    examples.join("\n")
}

#[derive(Debug, Default)]
struct BoundedTriageKeyRing {
    order: VecDeque<TriagePrefixCacheKey>,
    warmed: HashMap<TriagePrefixCacheKey, SessionId>,
}

impl BoundedTriageKeyRing {
    fn contains(&self, key: &TriagePrefixCacheKey) -> bool {
        self.warmed.contains_key(key)
    }

    fn insert(&mut self, key: TriagePrefixCacheKey, session_id: SessionId, max_entries: usize) {
        let cap = max_entries.max(1);
        if let Some(existing) = self.warmed.get_mut(&key) {
            *existing = session_id;
            return;
        }
        while self.order.len() >= cap {
            if let Some(evicted) = self.order.pop_front() {
                self.warmed.remove(&evicted);
            } else {
                break;
            }
        }
        self.order.push_back(key.clone());
        self.warmed.insert(key, session_id);
    }

    fn remove(&mut self, key: &TriagePrefixCacheKey) -> bool {
        let removed = self.warmed.remove(key).is_some();
        if removed {
            self.order.retain(|existing| existing != key);
        }
        removed
    }

    fn clear(&mut self) {
        self.order.clear();
        self.warmed.clear();
    }

    fn len(&self) -> usize {
        self.warmed.len()
    }
}

/// Bounded thread-safe cache tracking warmed static Zone 0 prefixes for pre-agent triage (`L194.A`).
#[derive(Debug)]
pub struct TriagePrefixCache {
    max_entries: usize,
    entries: Mutex<BoundedTriageKeyRing>,
    next_call_seq: AtomicU64,
}

impl Default for TriagePrefixCache {
    fn default() -> Self {
        Self::new()
    }
}

impl TriagePrefixCache {
    /// Creates a new bounded [`TriagePrefixCache`] with capacity [`MAX_CACHED_TRIAGE_KEYS`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(MAX_CACHED_TRIAGE_KEYS)
    }

    /// Creates a new bounded [`TriagePrefixCache`] retaining at most `max_entries` warmed keys.
    #[must_use]
    pub fn with_capacity(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            entries: Mutex::new(BoundedTriageKeyRing::default()),
            next_call_seq: AtomicU64::new(1),
        }
    }

    /// Returns the number of currently warmed `(model_id, zone0_hash16)` entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns `true` when no Zone 0 triage prefix is currently recorded as warmed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` if `(model_id, zone0_hash16)` is currently tracked as warmed.
    #[must_use]
    pub fn contains(&self, model_id: &str, zone0_hash16: &str) -> bool {
        let key = TriagePrefixCacheKey::new(model_id, zone0_hash16);
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&key)
    }

    /// Removes `(model_id, zone0_hash16)` from the cache (e.g. if the underlying runtime evicted
    /// or remounted the session registry).
    pub fn invalidate(&self, model_id: &str, zone0_hash16: &str) -> bool {
        let key = TriagePrefixCacheKey::new(model_id, zone0_hash16);
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&key)
    }

    /// Clears all warmed entries from the cache.
    pub fn clear(&self) {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    /// Mints a fresh unique per-call [`SessionId`] (`flm_triage_zone0:tcall_<seq>:0000000000000000`).
    #[must_use]
    pub fn next_call_session_id(&self) -> SessionId {
        let seq = self.next_call_seq.fetch_add(1, Ordering::Relaxed);
        SessionId::scoped(
            &ConversationId::new(TRIAGE_ZONE0_CONVERSATION_ID),
            &BranchId::new(format!("tcall_{seq}")),
            &ConfigFingerprint::empty(),
        )
    }

    /// Ensures the content-addressed Zone 0 session for `(model_id, aligned_system_prompt)` is
    /// warmed ONCE on local stateful backends via `max_tokens = Some(0)`, then forks it into a
    /// fresh unique per-call [`SessionId`] via [`InferenceBackend::fork_session_prefix`].
    pub async fn prepare_call_session(
        &self,
        backend: &Arc<dyn InferenceBackend>,
        model_id: &str,
        aligned_system_prompt: &str,
    ) -> PreparedTriageSession {
        let hash16 = triage_zone0_hash16(aligned_system_prompt);
        let zone0_sid = triage_zone0_session_id(&hash16);
        let call_sid = self.next_call_session_id();
        let warmup_capable = supports_local_triage_zone0_warmup(backend.as_ref(), &zone0_sid);

        let mut warmed_now = false;
        if warmup_capable {
            let key = TriagePrefixCacheKey::new(model_id, &hash16);
            let already_warm = self
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains(&key);
            if !already_warm
                && warm_triage_zone0_prefix(backend, &zone0_sid, aligned_system_prompt).await
            {
                let mut guard = self
                    .entries
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.insert(key, zone0_sid.clone(), self.max_entries);
                drop(guard);
                warmed_now = true;
            }
        }

        let forked_from_zone0 = backend.fork_session_prefix(&zone0_sid, &call_sid);
        PreparedTriageSession {
            zone0_session_id: zone0_sid,
            zone0_hash16: hash16,
            call_session_id: call_sid,
            warmed_now,
            forked_from_zone0,
            warmup_capable_backend: warmup_capable,
        }
    }
}

/// Process-wide [`TriagePrefixCache`] shared across pre-agent triage calls (`L194.A`).
#[must_use]
pub fn global_triage_prefix_cache() -> &'static TriagePrefixCache {
    static CACHE: OnceLock<TriagePrefixCache> = OnceLock::new();
    CACHE.get_or_init(TriagePrefixCache::new)
}

async fn warm_triage_zone0_prefix(
    backend: &Arc<dyn InferenceBackend>,
    zone0_sid: &SessionId,
    aligned_system_prompt: &str,
) -> bool {
    let warmup_req = GenerateRequest {
        messages: vec![Message::new(Role::System, aligned_system_prompt.to_owned())],
        temperature: 0.0,
        top_p: 1.0,
        repetition_penalty: Some(TRIAGE_REPETITION_PENALTY),
        top_k: None,
        min_p: None,
        max_tokens: Some(TokenCount::new(0)),
        session_id: Some(zone0_sid.clone()),
        priority: flm_config::RunPriority::Interactive,
        mode: flm_config::SessionExecutionMode::Standard,
        enable_thinking: Some(false),
        reasoning_budget: None,
        seed: None,
        partial_token_ids: None,
        tools: Vec::new(),
        tool_choice: None,
        grammar_schema: None,
    };

    match backend.generate(warmup_req).await {
        Ok(mut handle) => {
            let mut drained = 0usize;
            while let Some(ev) = handle.next_event().await {
                drained = drained.saturating_add(1);
                match ev {
                    TokenEvent::Finish => return true,
                    TokenEvent::Error(err) => {
                        tracing::debug!(
                            error = %err,
                            zone0_sid = %zone0_sid,
                            "pre-agent triage Zone-0 prefill warmup stream reported error"
                        );
                        return false;
                    }
                    TokenEvent::Content(_)
                    | TokenEvent::Reasoning(_)
                    | TokenEvent::Queued { .. }
                    | TokenEvent::Prefill { .. } => {
                        if drained >= MAX_WARMUP_DRAIN_EVENTS {
                            handle.abort();
                            break;
                        }
                    }
                }
            }
            true
        }
        Err(err) => {
            tracing::debug!(
                error = %err,
                zone0_sid = %zone0_sid,
                "pre-agent triage Zone-0 prefill warmup skipped after generate error"
            );
            false
        }
    }
}
