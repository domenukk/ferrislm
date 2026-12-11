#![forbid(unsafe_code)]
//! Session registry managing per-session KV and KDA recurrent states with lifecycle tiering.
//!
//! ### Measured Memory Cost and Session Sizing (DESIGN.md §8.3, `docs/design/serve.md` §16.4, §16.4.4, §16.4.7)
//! In the Flm-8B architecture, each session occupies:
//! - **Hot Tier (f32)**: 18 layers × 16 heads × 128 × 128 f32 elements = **18.87 MiB** + 1.265 MiB conv = **~20.2 MiB**.
//! - **Warm Tier (bf16)**: 18 layers × 16 heads × 128 × 128 bf16 elements = **9.44 MiB** + 1.265 MiB conv = **~10.7 MiB**.
//! - **Cold Tier (disk spill)**: Serialized and spilled to content-addressed temp file on disk (~0 B RAM).
//! - **Evicted Tier**: In-memory state and disk file dropped, rolling prefix hash retained for re-prefill.
//!
//! When limits or memory pressure are reached, sessions are automatically demoted along the ladder:
//! `Hot -> Warm -> Cold -> Evicted` in LRU order.

pub mod anchor;
pub mod entry;
mod matching;
pub mod parking;
pub mod registry;

pub use anchor::{AnchorSnapshot, PrefixIndexEntry};
pub use entry::SessionEntry;
pub use parking::{ParentYieldGuard, ParkedModelSessions, SessionRegistryYieldHandler};
pub use registry::SessionRegistry;

/// Compute memory required per session given context length according to the memory law (`docs/design/serve.md` §16.9.3).
#[must_use]
pub const fn session_memory_requirement_bytes(context_tokens: usize) -> u64 {
    const ACTIVATION_ARENA_BYTES: u64 = 1024 * 1024; // 1.0 MB
    const MLA_CACHE_BYTES_PER_TOKEN: u64 = 14_336; // ~14 KB / token

    (crate::config::KDA_RECURRENT_STATE_BYTES as u64)
        .saturating_add(crate::config::KDA_CONV_STATE_BYTES as u64)
        .saturating_add(ACTIVATION_ARENA_BYTES)
        .saturating_add((context_tokens as u64).saturating_mul(MLA_CACHE_BYTES_PER_TOKEN))
}

/// Derive dynamic `max_sessions` capacity from the available memory budget (`docs/design/serve.md` §16.9.3).
#[must_use]
pub fn derive_max_sessions(available_memory_bytes: u64, max_context_tokens: usize) -> usize {
    let per_session = session_memory_requirement_bytes(max_context_tokens);
    if per_session == 0 {
        return 1;
    }
    let derived = match available_memory_bytes.checked_div(per_session) {
        Some(v) => match usize::try_from(v) {
            Ok(count) => count,
            Err(e) => {
                tracing::warn!(error = %e, "Overflow converting memory session capacity to usize");
                1
            }
        },
        None => 1,
    };
    derived.max(1)
}

/// Compute session memory requirement in bytes from `ModelSpec` and context length (`L80.C.5`).
#[must_use]
pub fn session_memory_requirement_for_spec(
    spec: &flm_common::ModelSpec,
    context_tokens: usize,
) -> u64 {
    const ACTIVATION_ARENA_BYTES: u64 = 1_048_576; // 1.0 MB
    (spec.session_state_bytes(context_tokens) as u64).saturating_add(ACTIVATION_ARENA_BYTES)
}

/// Derive dynamic `max_sessions` capacity from the available memory budget and spec (`L80.C.5`).
#[must_use]
pub fn derive_max_sessions_for_spec(
    spec: &flm_common::ModelSpec,
    available_memory_bytes: u64,
    max_context_tokens: usize,
) -> usize {
    let per_session = session_memory_requirement_for_spec(spec, max_context_tokens);
    if per_session == 0 {
        return 1;
    }
    let derived = match available_memory_bytes.checked_div(per_session) {
        Some(v) => match usize::try_from(v) {
            Ok(count) => count,
            Err(e) => {
                tracing::warn!(error = %e, "Overflow converting memory session capacity to usize");
                1
            }
        },
        None => 1,
    };
    derived.max(1)
}
