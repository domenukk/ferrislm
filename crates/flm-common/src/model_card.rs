#![forbid(unsafe_code)]
//! Core domain model for model cards, size classification, residency, and throughput measurements (`L100.B.1`).

use std::fmt;

use serde::{Deserialize, Serialize};

/// Number of tokens in a sequence or context window (`L100.B.1`).
#[derive(
    Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct TokenCount(pub u32);

impl TokenCount {
    /// Creates a new [`TokenCount`].
    #[must_use]
    pub const fn new(count: u32) -> Self {
        Self(count)
    }

    /// Returns the raw token count.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for TokenCount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// One gibibyte in bytes (`1024^3`).
pub const ONE_GIB_BYTES: u64 = 1024 * 1024 * 1024;

/// Active parameter threshold separating Large from Flagship models (`32B`).
pub const FLAGSHIP_ACTIVE_PARAMS_THRESHOLD: u64 = 32_000_000_000;

/// Disk footprint threshold separating Large from Flagship models (`16 GiB`).
pub const FLAGSHIP_DISK_BYTES_THRESHOLD: u64 = 16 * ONE_GIB_BYTES;

/// Active parameter threshold separating Standard from Large models (`14B`).
pub const LARGE_ACTIVE_PARAMS_THRESHOLD: u64 = 14_000_000_000;

/// Disk footprint threshold separating Standard from Large models (`7 GiB`).
pub const LARGE_DISK_BYTES_THRESHOLD: u64 = 7 * ONE_GIB_BYTES;

/// Active parameter threshold separating Compact from Standard models (`4.5B`).
pub const STANDARD_ACTIVE_PARAMS_THRESHOLD: u64 = 4_500_000_000;

/// Disk footprint threshold separating Compact from Standard models (`3 GiB`).
pub const STANDARD_DISK_BYTES_THRESHOLD: u64 = 3 * ONE_GIB_BYTES;

/// Active parameter threshold separating Nano from Compact models (`1.5B`).
pub const COMPACT_ACTIVE_PARAMS_THRESHOLD: u64 = 1_500_000_000;

/// Disk footprint threshold separating Nano from Compact models (`1 GiB`).
pub const COMPACT_DISK_BYTES_THRESHOLD: u64 = ONE_GIB_BYTES;

/// Derived size class for a model (`L100.B.1`, `docs/design/multi_model_orchestration.md` §7.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelSizeClass {
    /// `< 1 GiB` active footprint or `<= 1.5B` active parameters.
    Nano,
    /// `1..3 GiB` active footprint (`2B..4B` dense or `E2B..E4B`).
    Compact,
    /// `3..7 GiB` active footprint (`7B..9B` dense or `3B`-active MoE).
    Standard,
    /// `7..16 GiB` active footprint (`14B..32B`).
    Large,
    /// `> 16 GiB` or cloud frontier model.
    Flagship,
}

impl ModelSizeClass {
    /// Canonical lowercase string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nano => "nano",
            Self::Compact => "compact",
            Self::Standard => "standard",
            Self::Large => "large",
            Self::Flagship => "flagship",
        }
    }

    /// Derives [`ModelSizeClass`] as a pure function of active parameters and disk bytes (`L100.B.1`).
    #[must_use]
    pub const fn derive(active_params: u64, disk_bytes: u64, is_remote: bool) -> Self {
        if is_remote && disk_bytes == 0 && active_params == 0 {
            return Self::Flagship;
        }
        if disk_bytes > FLAGSHIP_DISK_BYTES_THRESHOLD
            || active_params > FLAGSHIP_ACTIVE_PARAMS_THRESHOLD
        {
            Self::Flagship
        } else if disk_bytes >= LARGE_DISK_BYTES_THRESHOLD
            || active_params >= LARGE_ACTIVE_PARAMS_THRESHOLD
        {
            Self::Large
        } else if disk_bytes >= STANDARD_DISK_BYTES_THRESHOLD
            || active_params > STANDARD_ACTIVE_PARAMS_THRESHOLD
        {
            Self::Standard
        } else if disk_bytes >= COMPACT_DISK_BYTES_THRESHOLD
            || active_params > COMPACT_ACTIVE_PARAMS_THRESHOLD
        {
            Self::Compact
        } else {
            Self::Nano
        }
    }
}

impl fmt::Display for ModelSizeClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Live residency state of a model (`L100.B.1`, `L100.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelResidency {
    /// Active on GPU/compute device (`0 ms` switch cost).
    Active,
    /// Parked in `mmap` page cache with Warm/Cold session state.
    Parked,
    /// Unloaded on disk (`cold`).
    Unloaded,
    /// Remote HTTP/cloud endpoint (`0 B` local RAM).
    Remote,
}

impl ModelResidency {
    /// Canonical lowercase string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Parked => "parked",
            Self::Unloaded => "unloaded",
            Self::Remote => "remote",
        }
    }
}

impl fmt::Display for ModelResidency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Worker fitness verdict for a model (`L100.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "state", content = "reason")]
pub enum WorkerFitness {
    /// Model lacks a required capability or exceeds the budget.
    Unsuitable(String),
    /// Model satisfies all requirements for the role.
    Usable,
    /// Model is in the sweet spot for the role.
    Preferred,
}

impl WorkerFitness {
    /// Returns `true` if the model can execute worker tasks (`Usable` or `Preferred`).
    #[must_use]
    pub const fn is_usable(&self) -> bool {
        matches!(self, Self::Usable | Self::Preferred)
    }

    /// Canonical compact label.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Preferred => "preferred".to_owned(),
            Self::Usable => "usable".to_owned(),
            Self::Unsuitable(reason) => format!("unsuitable({reason})"),
        }
    }
}

impl fmt::Display for WorkerFitness {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.label())
    }
}

/// Empirical speed and swap measurement for [`ModelCard`] (`L100.B.1`).
///
/// Unbenchmarked models MUST remain [`Self::Unmeasured`] — never defaulted to fabricated speeds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "state")]
pub enum DecodeSpeedMeasurement {
    /// Model has not been benchmarked on this device yet.
    Unmeasured,
    /// Empirical decode throughput and swap latency measured on this device.
    Measured {
        /// Empirical decode throughput in tokens/second.
        decode_tokens_per_s: f32,
        /// Empirical cold/parked swap-in latency in milliseconds.
        swap_ms: u32,
    },
}

impl DecodeSpeedMeasurement {
    /// Returns `true` if empirical measurements have been recorded.
    #[must_use]
    pub const fn is_measured(&self) -> bool {
        matches!(self, Self::Measured { .. })
    }

    /// Formats the speed cell for roster display tables.
    #[must_use]
    pub fn format_cell(self, residency: ModelResidency) -> String {
        match self {
            Self::Unmeasured => "unmeasured".to_owned(),
            Self::Measured {
                decode_tokens_per_s,
                swap_ms,
            } => {
                let effective_swap = if residency == ModelResidency::Active {
                    0
                } else {
                    swap_ms
                };
                format!("{decode_tokens_per_s:.0} tok/s (swap ~{effective_swap}ms)")
            }
        }
    }
}

/// Core domain model card struct representing an installed or remote model (`L100.B.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelCard {
    /// Canonical model identifier (e.g. `"edge0-8b"`, `"minicpm5-2b"`, `"gemma-4-e4b"`).
    pub id: String,
    /// Derived size class (`Nano`, `Compact`, `Standard`, `Large`, `Flagship`).
    pub size_class: ModelSizeClass,
    /// Current residency state (`Active`, `Parked`, `Unloaded`, `Remote`).
    pub residency: ModelResidency,
    /// Empirical measured decode speed (or `Unmeasured`).
    pub measured_decode_speed: DecodeSpeedMeasurement,
    /// Maximum context window in tokens.
    pub context_window: TokenCount,
    /// Fitness verdict for worker execution.
    pub worker_fitness: WorkerFitness,
}

impl ModelCard {
    /// Creates a new [`ModelCard`].
    #[must_use]
    pub const fn new(
        id: String,
        size_class: ModelSizeClass,
        residency: ModelResidency,
        measured_decode_speed: DecodeSpeedMeasurement,
        context_window: TokenCount,
        worker_fitness: WorkerFitness,
    ) -> Self {
        Self {
            id,
            size_class,
            residency,
            measured_decode_speed,
            context_window,
            worker_fitness,
        }
    }

    /// Returns `true` if the model has empirical measurements recorded.
    #[must_use]
    pub const fn is_measured(&self) -> bool {
        self.measured_decode_speed.is_measured()
    }

    /// Returns `true` if the model is usable for subagent worker waves.
    #[must_use]
    pub const fn is_worker_usable(&self) -> bool {
        self.worker_fitness.is_usable()
    }
}
