//! Default capacity and lookahead prefetch depth constants (`docs/design/gpu_and_streaming.md` §7.2–§7.5).

pub use flm_common::HARD_CEILING_BYTES;

use crate::store::BUNDLE_BYTES;

/// Minimum assignable slot capacity per `docs/design/target_model.md` §2.11.3, `docs/design/gpu_and_streaming.md` §7.2, §7.8.
pub const MIN_SLOTS: usize = flm_common::MIN_SLOTS;

/// Maximum assignable slot capacity (supports up to 4096 slots on 12-16 GB devices).
pub const MAX_SLOTS: usize = 4096;

/// Default expert LRU slot capacity matching reference engine (64 slots, ~81 MB).
pub const DEFAULT_SLOTS: usize = 64;

/// Minimum lookahead prefetch depth in tokens.
pub const MIN_PREFETCH_DEPTH: usize = 1;

/// Maximum lookahead prefetch depth in tokens.
pub const MAX_PREFETCH_DEPTH: usize = 2;

/// Default lookahead prefetch depth (1 token of lead from prerouter).
pub const DEFAULT_PREFETCH_DEPTH: usize = 1;

/// Default non-LRU budget in bytes (resident weights, activations, MLA/KDA state) per `docs/design/target_model.md` §2.7.
pub const DEFAULT_NON_LRU_BUDGET_BYTES: u64 = 810_827_776;

/// Bytes per expert bundle slice: 1,327,104 bytes (1.266 MiB) per `docs/design/target_model.md` §2.7 and [`crate::store::BUNDLE_BYTES`].
pub const EXPERT_BUNDLE_BYTES: u64 = BUNDLE_BYTES as u64;

/// Memory deliberately left unclaimed when auto-sizing the expert LRU (1.0 GB).
pub const AUTO_SLOT_SAFETY_HEADROOM_BYTES: u64 = 1_000_000_000;
