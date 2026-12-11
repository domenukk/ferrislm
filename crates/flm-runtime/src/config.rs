//! Configuration, defaults, and scheduling policies for `Runtime`.

#![forbid(unsafe_code)]

use std::{path::PathBuf, time::Duration};

use serde::{Deserialize, Serialize};

use crate::types::PrefixCacheOptions;

/// Default maximum number of concurrent sessions resident in memory.
pub const DEFAULT_MAX_SESSIONS: usize = 4;

/// Default maximum depth of the request admission queue.
pub const DEFAULT_MAX_QUEUE_DEPTH: usize = 64;

/// Default idle timeout after which inactive sessions are evicted (in seconds).
pub const DEFAULT_SESSION_IDLE_TTL_SECS: u64 = 86_400;

/// Default telemetry stats emission frequency in Hertz (2 Hz per `docs/design/application_surface.md` §19.7).
pub const DEFAULT_STATS_HZ: u32 = 2;

/// Default token quantum for round-robin scheduling.
pub const DEFAULT_QUANTUM_TOKENS: usize = 16;

/// Default maximum new tokens generated per turn when unspecified.
pub const DEFAULT_MAX_NEW_TOKENS: usize = 128;

/// Default canonical model name served by `LocalBackend`.
pub const DEFAULT_MODEL_NAME: &str = "edge0-8b";

/// Canonical subdirectory name under the application `store_dir` for persistent session state spills and `.flmprefix` anchors.
pub const SESSION_SPILL_DIR_NAME: &str = "session_spill";

/// Default subdirectory name under the system temporary directory when no explicit `spill_dir` is configured.
pub const DEFAULT_TEMP_SPILL_DIR_NAME: &str = "flm_session_spill";

/// Filename prefix for per-session warm anchor `.flmprefix` files in `ColdSpillStore`.
pub const ANCHOR_SPILL_FILE_PREFIX: &str = "anchor_";

/// Filename prefix for content-addressed cold session spill `.flmprefix` files in `ColdSpillStore`.
pub const COLD_SPILL_FILE_PREFIX: &str = "spill_";

/// File extension for `.flmprefix` safetensors session spill containers.
pub const SPILL_FILE_EXT: &str = ".flmprefix";

/// File extension for JSON-serialized context checkpoint envelopes on disk.
pub const CHECKPOINT_JSON_FILE_EXT: &str = ".anchor.json";

/// Default safety margin multiplier for residency-aware admission gating (`docs/design/serve.md` §16.4).
pub const DEFAULT_RESIDENCY_SAFETY_MARGIN: usize = 2;

/// Default minimum Jaccard overlap threshold for residency-affinity scheduling (`docs/design/serve.md` §16.4.2).
pub const DEFAULT_MIN_JACCARD_OVERLAP: f32 = 0.5;

/// Default maximum concurrent streams for residency-affinity scheduling.
pub const DEFAULT_MAX_CONCURRENT_AFFINITY: usize = 4;

/// Default maximum number of hot sessions (f32) resident in memory.
pub const DEFAULT_MAX_HOT_SESSIONS: usize = 4;

/// Default maximum number of warm sessions (bf16) resident in memory.
pub const DEFAULT_MAX_WARM_SESSIONS: usize = 8;

/// Default maximum number of cold sessions spilled to disk.
pub const DEFAULT_MAX_COLD_SESSIONS: usize = 16;

/// Default maximum recurrent state checkpoints (anchors) stored per session.
pub const DEFAULT_MAX_ANCHORS_PER_SESSION: usize = 4;

/// Default periodic context checkpoints (`ctx_checkpoints`) stored per session (`0` = disabled, `L145.A.2`).
pub const DEFAULT_CTX_CHECKPOINTS: usize = 0;

/// Default token interval between periodic context checkpoints (`L145.A.2`).
pub const DEFAULT_CTX_CHECKPOINT_INTERVAL_TOKENS: usize = 64;

/// Default maximum entries maintained in the rolling prefix hash index.
pub const DEFAULT_MAX_PREFIX_INDEX_ENTRIES: usize = 1024;

/// Default minimum prompt tokens reused threshold before taking prefix cache hit.
pub const DEFAULT_MIN_REUSED_TOKENS: u32 = 1;

/// Default maximum wait time when emitting token events over a bounded client channel under backpressure.
pub const DEFAULT_CLIENT_SEND_TIMEOUT: Duration = Duration::from_millis(500);

/// 64-bit FNV-1a offset basis constant for prefix rolling hash.
pub const FNV_OFFSET_BASIS_64: u64 = 0xcbf2_9ce4_8422_2325;

/// 64-bit FNV-1a prime multiplier constant for prefix rolling hash.
pub const FNV_PRIME_64: u64 = 0x0100_0000_01b3;

/// Number of KDA layers in the reference model architecture (DESIGN §8.3).
pub const KDA_RECURRENT_LAYERS: usize = 18;

/// Number of recurrent heads per KDA layer.
pub const KDA_RECURRENT_HEADS: usize = 16;

/// Head dimension for KDA recurrent state (128x128 state matrix per head).
pub const KDA_RECURRENT_HEAD_DIM: usize = 128;

/// Bytes per float element in recurrent state (f32 = 4 bytes).
pub const KDA_RECURRENT_BYTES_PER_ELEM: usize = 4;

/// Fixed memory footprint of the KDA recurrent state per session (f32):
/// 18 layers * 16 heads * 128 * 128 * 4 bytes = 18,874,368 bytes (~18.0 MiB).
///
/// This fixed recurrent state dominates the per-session cost and dictates `max_sessions` (`docs/design/serve.md` §16.4).
pub const KDA_RECURRENT_STATE_BYTES: usize = KDA_RECURRENT_LAYERS
    * KDA_RECURRENT_HEADS
    * KDA_RECURRENT_HEAD_DIM
    * KDA_RECURRENT_HEAD_DIM
    * KDA_RECURRENT_BYTES_PER_ELEM;

/// Fixed memory footprint of the KDA recurrent state in Warm tier (bf16):
/// 18 layers * 16 heads * 128 * 128 * 2 bytes = 9,437,184 bytes (~9.0 MiB).
pub const KDA_RECURRENT_WARM_BYTES: usize = KDA_RECURRENT_STATE_BYTES >> 1;

/// Number of 1D depthwise convolution projections per KDA layer (Q, K, V).
pub const KDA_CONV_PROJECTIONS: usize = 3;

/// Intermediate channel dimension per KDA convolution projection.
pub const KDA_CONV_DIM: usize = 2048;

/// Short convolution kernel width (`short_conv_kernel_size: 4` in `models/edge0-8b/config.json`).
pub const KDA_CONV_KERNEL_SIZE: usize = 4;

/// Number of causal history frames stored in `KdaConvState` (`KDA_CONV_KERNEL_SIZE - 1 = 3` frames, `docs/runtime.md` §3.1).
pub const KDA_CONV_STATE_FRAMES: usize = KDA_CONV_KERNEL_SIZE - 1;

/// Fixed memory footprint of KDA 1D convolution states per session:
///
/// 18 layers * 3 conv projections (Q, K, V) * 2048 intermediate dim * 3 history frames * 4 bytes = 1,327,104 bytes (~1.265 MiB).
pub const KDA_CONV_STATE_BYTES: usize = KDA_RECURRENT_LAYERS
    * KDA_CONV_PROJECTIONS
    * KDA_CONV_DIM
    * KDA_CONV_STATE_FRAMES
    * KDA_RECURRENT_BYTES_PER_ELEM;

/// Total estimated baseline state memory per hot session (recurrent SSM + 3-frame conv state = 20,201,472 bytes, ~19.265 MiB).
pub const ESTIMATED_SESSION_STATE_BYTES: usize = KDA_RECURRENT_STATE_BYTES + KDA_CONV_STATE_BYTES;

/// Total estimated baseline state memory per warm session (bf16 SSM + 3-frame conv state = 10,764,288 bytes, ~10.265 MiB).
pub const ESTIMATED_WARM_STATE_BYTES: usize = KDA_RECURRENT_WARM_BYTES + KDA_CONV_STATE_BYTES;

/// Compute the KDA recurrent state size in bytes (f32) for a single [`flm_common::spec::KdaSpec`] layer (`L75.H.2`).
#[must_use]
pub const fn kda_recurrent_state_bytes_for_spec(kda: &flm_common::spec::KdaSpec) -> usize {
    kda.num_heads
        .get()
        .saturating_mul(kda.head_dim)
        .saturating_mul(kda.head_dim)
        .saturating_mul(KDA_RECURRENT_BYTES_PER_ELEM)
}

/// Compute the KDA 1D convolution state size in bytes (f32) for a single [`flm_common::spec::KdaSpec`] layer (`L75.H.2`, `L76.F.5`).
#[must_use]
pub const fn kda_conv_state_bytes_for_spec(kda: &flm_common::spec::KdaSpec) -> usize {
    KDA_CONV_PROJECTIONS
        .saturating_mul(kda.conv_dim)
        .saturating_mul(kda.conv_kernel_size.saturating_sub(1))
        .saturating_mul(KDA_RECURRENT_BYTES_PER_ELEM)
}

/// Compute the total baseline state memory per hot session (in bytes) from a [`flm_common::spec::ModelSpec`] (`L75.H.2`).
#[must_use]
pub fn estimate_session_state_bytes_for_model(model: &flm_common::spec::ModelSpec) -> usize {
    model.attn_cfgs.iter().fold(0usize, |acc, attn| match attn {
        flm_common::spec::AttentionSpec::Kda(kda) => acc
            .saturating_add(kda_recurrent_state_bytes_for_spec(kda))
            .saturating_add(kda_conv_state_bytes_for_spec(kda)),
        _ => acc,
    })
}

/// Compute the total baseline state memory per warm session (in bytes) from a [`flm_common::spec::ModelSpec`] (`L75.H.2`).
#[must_use]
pub fn estimate_warm_state_bytes_for_model(model: &flm_common::spec::ModelSpec) -> usize {
    model.attn_cfgs.iter().fold(0usize, |acc, attn| match attn {
        flm_common::spec::AttentionSpec::Kda(kda) => acc
            .saturating_add(kda_recurrent_state_bytes_for_spec(kda) >> 1)
            .saturating_add(kda_conv_state_bytes_for_spec(kda)),
        _ => acc,
    })
}

/// Scheduling policy across concurrent inference requests (`docs/design/serve.md` §16.4.6).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum Scheduling {
    /// Exclusive scheduling: one generation completes fully before the worker starts the next.
    #[default]
    Exclusive,
    /// Round-robin time-slicing at a fixed token quantum.
    RoundRobin {
        /// Number of tokens generated per slice.
        quantum_tokens: usize,
    },
    /// Residency-affinity scheduling co-scheduling overlapping expert working sets.
    ResidencyAffinity {
        /// Number of tokens generated per slice.
        quantum_tokens: usize,
        /// Minimum Jaccard overlap of residency signatures before interleaving is allowed.
        min_jaccard: f32,
        /// Maximum concurrent active streams.
        max_concurrent: usize,
    },
}

/// Which waiting requests may join an already-running generation under a time-sliced
/// [`Scheduling`] policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum InterleaveAdmission {
    /// Every eligible waiting request may interleave (multi-session serving).
    #[default]
    Any,
    /// Single-user local engines: only a short, tool-free request (a quick question asked while
    /// an agent works) may join one running generation. Its prefill runs at the next decode-slice
    /// boundary and its decode is time-sliced with the running turn; every other request waits
    /// for the running generation to finish, exactly as under [`Scheduling::Exclusive`].
    ShortToolFree {
        /// Upper bound on the request's message text, in bytes (prompt-size proxy).
        max_prompt_bytes: usize,
    },
}

/// Prompt-size bound for [`InterleaveAdmission::ShortToolFree`] on local engines (~1K tokens).
pub const DEFAULT_INTERLEAVE_MAX_PROMPT_BYTES: usize = 4096;

/// Decode-token quantum for local interactive interleaving (a slice is `priority weight x quantum`).
///
/// A background agent slice is 8 tokens (~1.4 s at the 8B model's ~5.7 tok/s on an iPhone 16
/// Pro), which bounds how long a quick question waits for the running turn to yield; per-slice
/// bookkeeping is microseconds, so a lone stream loses nothing measurable.
pub const LOCAL_INTERLEAVE_QUANTUM_TOKENS: usize = 4;

/// Warm and cold tier demotion thresholds for session state (`docs/design/serve.md` §16.4.4, §16.4.6).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateTieringConfig {
    /// Maximum active sessions kept in the Hot (f32) tier.
    pub max_hot_sessions: usize,
    /// Maximum active sessions kept in the Warm (bf16) tier.
    pub max_warm_sessions: usize,
    /// Maximum active sessions kept in the Cold (disk spill) tier.
    pub max_cold_sessions: usize,
    /// Optional custom directory for cold state disk spills (defaults to system temp).
    pub spill_dir: Option<PathBuf>,
}

impl Default for StateTieringConfig {
    fn default() -> Self {
        Self {
            max_hot_sessions: DEFAULT_MAX_HOT_SESSIONS,
            max_warm_sessions: DEFAULT_MAX_WARM_SESSIONS,
            max_cold_sessions: DEFAULT_MAX_COLD_SESSIONS,
            spill_dir: None,
        }
    }
}

/// Pressure and thermal response options (`docs/design/serve.md` §16.4.5, §16.4.6).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PressurePolicyConfig {
    /// Whether memory pressure automatically triggers LRU demotion across tiers.
    pub auto_demote_on_pressure: bool,
    /// Whether thermal throttling automatically restricts concurrency towards 1.
    pub throttle_concurrency_on_thermal: bool,
    /// Safety margin multiplier for residency gating (`slots_free >= layers * topk * safety_margin`).
    pub safety_margin: usize,
}

impl Default for PressurePolicyConfig {
    fn default() -> Self {
        Self {
            auto_demote_on_pressure: true,
            throttle_concurrency_on_thermal: true,
            safety_margin: DEFAULT_RESIDENCY_SAFETY_MARGIN,
        }
    }
}

/// Default concurrent prefill execution slots (`docs/design/serve.md` §16.4, `L76.F.1`).
pub const DEFAULT_MAX_ACTIVE_PREFILL_SLOTS: usize = 1;

/// Default concurrent prefill execution slots for multi-session serving (`docs/design/serve.md` §16.4, `L76.F.1`).
pub const DEFAULT_CONCURRENT_PREFILL_SLOTS: usize = 2;

/// Runtime configuration options.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuntimeOptions {
    /// Optional hard ceiling on total retained sessions (`None` = arbitrary / infinite sessions via `Hot -> Warm -> Cold` tiering; `L76.F.1`).
    pub max_sessions: Option<usize>,
    /// Maximum concurrent active prefill execution slots (`docs/design/serve.md` §16.4, `L76.F.1`).
    pub max_active_prefill_slots: usize,
    /// Maximum pending requests admitted before rejecting with queue full.
    pub max_queue_depth: usize,
    /// Scheduling policy.
    pub scheduling: Scheduling,
    /// Duration of inactivity before a session is evicted.
    pub session_idle_ttl: Duration,
    /// Frequency (in Hz) at which `StatsFrame` telemetry events are emitted (0 = off).
    pub stats_hz: u32,
    /// Use the tool-execution gap to run queued work (`docs/design/serve.md` §16.4.3).
    pub schedule_in_tool_gap: bool,
    /// Warm/cold demotion thresholds for session state (`docs/design/serve.md` §16.4.4).
    pub state_tiering: StateTieringConfig,
    /// Pressure and thermal response options (`docs/design/serve.md` §16.4.5).
    pub pressure_policy: PressurePolicyConfig,
    /// Prefix cache configuration options (`docs/design/serve.md` §16.4.6, §16.4.7).
    pub prefix_cache: PrefixCacheOptions,
    /// Cross-layer speculative MoE expert prefetch strategy (`none | depth-1 | adaptive`, `L103.H.3`).
    #[serde(default)]
    pub moe_prefetch_strategy: flm_stream::MoePrefetchStrategy,
    /// Optional explicit MoE slot budget in MiB (`--slot-budget-mb`, `L103.H.3`).
    #[serde(default)]
    pub slot_budget_mb: Option<usize>,
    /// Which waiting requests may interleave with a running generation (time-sliced policies).
    #[serde(default)]
    pub interleave_admission: InterleaveAdmission,
}

impl Default for RuntimeOptions {
    fn default() -> Self {
        Self {
            max_sessions: None,
            max_active_prefill_slots: DEFAULT_MAX_ACTIVE_PREFILL_SLOTS,
            max_queue_depth: DEFAULT_MAX_QUEUE_DEPTH,
            scheduling: Scheduling::default(),
            session_idle_ttl: Duration::from_secs(DEFAULT_SESSION_IDLE_TTL_SECS),
            stats_hz: DEFAULT_STATS_HZ,
            schedule_in_tool_gap: true,
            state_tiering: StateTieringConfig::default(),
            pressure_policy: PressurePolicyConfig::default(),
            prefix_cache: PrefixCacheOptions::default(),
            moe_prefetch_strategy: flm_stream::MoePrefetchStrategy::default(),
            slot_budget_mb: None,
            interleave_admission: InterleaveAdmission::default(),
        }
    }
}

impl RuntimeOptions {
    /// Effective total session retention limit (`usize::MAX` when `max_sessions` is `None`, delegating to `Hot -> Warm -> Cold` tiering; `L76.F.1`).
    #[must_use]
    pub const fn effective_max_sessions(&self) -> usize {
        match self.max_sessions {
            Some(cap) => {
                if cap == 0 {
                    1
                } else {
                    cap
                }
            }
            None => usize::MAX,
        }
    }

    /// Effective concurrency ceiling for round-robin decode interleaving (`L76.F.1`).
    #[must_use]
    pub const fn effective_round_robin_concurrency(&self) -> usize {
        match self.max_sessions {
            Some(cap) => {
                if cap == 0 {
                    1
                } else {
                    cap
                }
            }
            None => self.state_tiering.max_hot_sessions,
        }
    }

    /// Effective number of concurrent active prefill slots (`>= 1`; `L76.F.1`).
    #[must_use]
    pub const fn effective_prefill_slots(&self) -> usize {
        if self.max_active_prefill_slots == 0 {
            1
        } else {
            self.max_active_prefill_slots
        }
    }

    /// Derive [`RuntimeOptions`] honestly from an [`flm_common::ExecutionPlan`] (`L80.C.4`).
    #[must_use]
    pub fn from_plan(plan: &flm_common::ExecutionPlan) -> Self {
        let (scheduling, max_hot_sessions) = match plan.policy.scheduling {
            flm_common::policy::Scheduling::Exclusive => (Scheduling::Exclusive, 1),
            flm_common::policy::Scheduling::RoundRobin => (
                Scheduling::RoundRobin {
                    quantum_tokens: DEFAULT_QUANTUM_TOKENS,
                },
                DEFAULT_MAX_HOT_SESSIONS,
            ),
        };
        let mut opts = Self {
            scheduling,
            ..Self::default()
        };
        opts.state_tiering.max_hot_sessions = max_hot_sessions;
        opts
    }

    /// Let a short, tool-free question interleave with one running generation on a single-user
    /// local engine instead of waiting for the whole generation to finish.
    ///
    /// Only an [`Scheduling::Exclusive`] plan is converted (explicit multi-session policies are
    /// kept): it becomes [`Scheduling::RoundRobin`] at [`LOCAL_INTERLEAVE_QUANTUM_TOKENS`] with
    /// [`InterleaveAdmission::ShortToolFree`], so every other request still waits exactly as under
    /// `Exclusive`. Two sessions stay hot so the two interleaved streams never ping-pong through
    /// the warm tier, and prefill slots stay at one (no batched lockstep decode).
    #[must_use]
    pub fn with_local_interactive_interleave(mut self) -> Self {
        if matches!(self.scheduling, Scheduling::Exclusive) {
            self.scheduling = Scheduling::RoundRobin {
                quantum_tokens: LOCAL_INTERLEAVE_QUANTUM_TOKENS,
            };
            self.interleave_admission = InterleaveAdmission::ShortToolFree {
                max_prompt_bytes: DEFAULT_INTERLEAVE_MAX_PROMPT_BYTES,
            };
            self.state_tiering.max_hot_sessions = self.state_tiering.max_hot_sessions.max(2);
        }
        self
    }

    /// Construct runtime options tuned for multi-session concurrent chats, agents, and API serving.
    ///
    /// Uses [`Scheduling::ResidencyAffinity`] to interleave concurrent generations at
    /// [`DEFAULT_QUANTUM_TOKENS`] slices while co-scheduling sessions whose MoE expert working
    /// sets overlap (`ResidencySignature` Jaccard affinity) and sharing the `PrefixCache`.
    #[must_use]
    pub fn concurrent() -> Self {
        Self {
            max_active_prefill_slots: DEFAULT_CONCURRENT_PREFILL_SLOTS,
            scheduling: Scheduling::ResidencyAffinity {
                quantum_tokens: DEFAULT_QUANTUM_TOKENS,
                min_jaccard: DEFAULT_MIN_JACCARD_OVERLAP,
                max_concurrent: DEFAULT_MAX_CONCURRENT_AFFINITY,
            },
            ..Self::default()
        }
    }

    /// Convert `slot_budget_mb` (`--slot-budget-mb`) into an explicit expert slot count (`L103.H.3`).
    #[must_use]
    pub const fn slot_budget_slots(&self) -> Option<usize> {
        match self.slot_budget_mb {
            Some(mb) => Some(slot_budget_from_mib(mb)),
            None => None,
        }
    }

    /// Apply configured `moe_prefetch_strategy` and `slot_budget_mb` to `engine` (`L103.H.3`).
    pub const fn apply_to_engine(&self, engine: &mut flm_engine::Engine) {
        if let Some(slots) = self.slot_budget_slots() {
            engine.stream_options.slots = slots;
        }
    }
}

/// Bytes per MiB (`1024 * 1024`).
pub const BYTES_PER_MIB: usize = 1024 * 1024;

/// Convert a MiB budget (`--slot-budget-mb`) into an explicit expert slot count (`L103.H.3`).
#[must_use]
pub const fn slot_budget_from_mib(mib: usize) -> usize {
    let Some(slots) = mib
        .saturating_mul(BYTES_PER_MIB)
        .checked_div(flm_stream::BUNDLE_BYTES)
    else {
        return 1;
    };
    if slots == 0 { 1 } else { slots }
}
