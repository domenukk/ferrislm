//! Execution plan types for layers (MLA vs KDA, Dense vs `MoE`).

mod caps;
mod execution;
pub mod fleet;
mod metrics;

use std::fmt;

pub use caps::{
    HostCapabilities, KV_RING_CAPACITY_ALIGNMENT, compute_kv_budget_bytes,
    gqa_combined_kv_bytes_per_token, gqa_q4_combined_kv_bytes_per_token,
    gqa_q8_0_combined_kv_bytes_per_token, host_capabilities, max_required_single_binding_bytes,
    max_required_single_buffer_bytes, max_single_kv_buffer_bytes_for_context,
    max_single_kv_buffer_bytes_per_token, min_nonzero_u64,
};
pub use execution::{
    ExecutionPlan, build_device_profile_from_caps, build_device_profile_from_caps_with_total_ram,
};
pub use fleet::{
    ANDROID_SDK_LARGE_SSBO_MIN, AndroidSdkSsboTier, DEFAULT_FLEET_MAX_PARALLEL_PUSHES,
    DEFAULT_USB_BUS_MAX_PARALLEL_PUSHES, FleetNodeRankInput, VULKAN_SSBO_LIMIT_LEGACY_SDK_BYTES,
    VULKAN_SSBO_LIMIT_SDK37_BYTES, android_sdk_vulkan_ssbo_limit_bytes, extract_usb_bus_from_port,
    rank_fleet_node_indices,
};
pub use metrics::{Dispersion, MeasuredHitRateDistribution, OperatingPoint};
use serde::{Deserialize, Serialize};

pub use crate::parallelism::Parallelism;
use crate::{spec::CfgIdx, types::LayerIdx};

/// Display string for Grouped-Query Attention.
pub const STR_ATTN_GQA: &str = "GQA";
/// Display string for Multi-head Latent Attention.
pub const STR_ATTN_MLA: &str = "MLA";
/// Display string for Kimi Delta Attention.
pub const STR_ATTN_KDA: &str = "KDA";
/// Display string for `Mamba-2` State Space Duality (`SSD`).
pub const STR_ATTN_MAMBA2: &str = "Mamba2";
/// Display string for `RWKV-7` generalized delta-rule recurrent attention.
pub const STR_ATTN_RWKV7: &str = "RWKV7";
/// Display string for Dense MLP.
pub const STR_MLP_DENSE: &str = "Dense";
/// Display string for Mixture of Experts MLP.
pub const STR_MLP_MOE: &str = "MoE";

/// Attention mechanism family for a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AttentionKind {
    /// Grouped-Query Attention (softmax attention with separate Q and KV head counts; MHA and MQA are degenerate GQA).
    Gqa,
    /// Multi-head Latent Attention (softmax attention with compressed KV cache).
    Mla,
    /// Kimi Delta Attention (gated-delta linear attention with fixed recurrent state).
    Kda,
    /// `Mamba-2` State Space Duality (`SSD`) recurrent layer (`L179.C`).
    Mamba2,
    /// `RWKV-7` generalized delta-rule WKV + token-shift recurrent layer (`L179.C`).
    Rwkv7,
}

impl AttentionKind {
    /// Returns the static string slice representing this attention kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gqa => STR_ATTN_GQA,
            Self::Mla => STR_ATTN_MLA,
            Self::Kda => STR_ATTN_KDA,
            Self::Mamba2 => STR_ATTN_MAMBA2,
            Self::Rwkv7 => STR_ATTN_RWKV7,
        }
    }

    /// Returns `true` when this layer uses fixed-size recurrent state (`Kda`, `Mamba2`, or `Rwkv7`).
    #[must_use]
    pub const fn is_recurrent(self) -> bool {
        matches!(self, Self::Kda | Self::Mamba2 | Self::Rwkv7)
    }
}

impl fmt::Display for AttentionKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// MLP mechanism family for a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MlpKind {
    /// Dense `SwiGLU` MLP.
    Dense,
    /// Mixture of Experts with routed experts and shared expert.
    Moe,
}

impl MlpKind {
    /// Returns the static string slice representing this MLP kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dense => STR_MLP_DENSE,
            Self::Moe => STR_MLP_MOE,
        }
    }
}

impl fmt::Display for MlpKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Execution plan for a single transformer layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LayerPlan {
    /// Strongly-typed zero-based layer index.
    pub layer_idx: LayerIdx,
    /// Attention type used by this layer.
    pub attention: AttentionKind,
    /// Deduplicated attention specification index.
    pub attn_cfg: CfgIdx,
    /// MLP type used by this layer.
    pub mlp: MlpKind,
    /// Deduplicated MLP specification index.
    pub mlp_cfg: CfgIdx,
}

impl LayerPlan {
    /// Create a new execution plan for a layer.
    #[must_use]
    pub const fn new(
        layer_idx: LayerIdx,
        attention: AttentionKind,
        attn_cfg: CfgIdx,
        mlp: MlpKind,
        mlp_cfg: CfgIdx,
    ) -> Self {
        Self {
            layer_idx,
            attention,
            attn_cfg,
            mlp,
            mlp_cfg,
        }
    }
}

impl fmt::Display for LayerPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Layer {:2}: {} + {}",
            self.layer_idx, self.attention, self.mlp
        )
    }
}

/// Display string for Class S (Streamed `MoE`).
pub const STR_CLASS_STREAMED_MOE: &str = "StreamedMoe";
/// Display string for Class R (Resident `MoE`).
pub const STR_CLASS_RESIDENT_MOE: &str = "ResidentMoe";
/// Display string for Class D (Dense).
pub const STR_CLASS_DENSE: &str = "Dense";
/// Display string for Class T (`TrainLora`, `docs/design/training_and_quant.md` §4.8, `L74.D.4`).
pub const STR_CLASS_TRAIN_LORA: &str = "TrainLora";

/// Single-character code for Class S (`DESIGN.md` §1.6.1).
pub const STR_CODE_CLASS_S: &str = "S";
/// Single-character code for Class R (`DESIGN.md` §1.6.1).
pub const STR_CODE_CLASS_R: &str = "R";
/// Single-character code for Class D (`DESIGN.md` §1.6.1).
pub const STR_CODE_CLASS_D: &str = "D";
/// Single-character code for Class T (`TrainLora`, `docs/design/training_and_quant.md` §4.8).
pub const STR_CODE_CLASS_T: &str = "T";

/// Primary model execution class derived from model topology and measured host capacity (`DESIGN.md` §1.6.1, `docs/design/training_and_quant.md` §4.8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExecutionClass {
    /// **Class S — Streamed `MoE`**: Routed experts live on storage and stage into a bounded `SlotPool` via LRU + prefetch.
    StreamedMoe,
    /// **Class R — Resident `MoE`**: Every routed expert is pinned in device memory (`slot_pool_size == total_routed_experts`); zero eviction and zero streaming I/O after load.
    ResidentMoe,
    /// **Class D — Dense**: Ordinary dense weights per layer; routing disabled (`slot_pool_size == 0`).
    Dense,
    /// **Class T — `TrainLora`**: `QLoRA` / Recover-LoRA adapter fine-tuning over frozen base weights (`docs/design/training_and_quant.md` §4.8, `L74.D.4`).
    TrainLora,
}

impl ExecutionClass {
    /// Short aliases (`S`, `R`, `D`, `T`) matching `DESIGN.md` §1.6.1.
    pub const S: Self = Self::StreamedMoe;
    /// Class R (`ResidentMoe`) alias.
    pub const R: Self = Self::ResidentMoe;
    /// Class D (`Dense`) alias.
    pub const D: Self = Self::Dense;
    /// Class T (`TrainLora`) alias.
    pub const T: Self = Self::TrainLora;

    /// Returns the canonical identifier string for this execution class.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StreamedMoe => STR_CLASS_STREAMED_MOE,
            Self::ResidentMoe => STR_CLASS_RESIDENT_MOE,
            Self::Dense => STR_CLASS_DENSE,
            Self::TrainLora => STR_CLASS_TRAIN_LORA,
        }
    }

    /// Returns the single-letter class code (`"S"`, `"R"`, `"D"`, or `"T"` per `DESIGN.md` §1.6.1 and `training_and_quant.md` §4.8).
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::StreamedMoe => STR_CODE_CLASS_S,
            Self::ResidentMoe => STR_CODE_CLASS_R,
            Self::Dense => STR_CODE_CLASS_D,
            Self::TrainLora => STR_CODE_CLASS_T,
        }
    }
}

impl fmt::Display for ExecutionClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Upper threshold for `HostTier::T0` device weight memory budget (4.0 GiB = 4,294,967,296 bytes).
pub const HOST_TIER_T0_MAX_BYTES: u64 = 4_294_967_296;
/// Upper threshold for `HostTier::T1` device weight memory budget (8.0 GiB = 8,589,934,592 bytes).
pub const HOST_TIER_T1_MAX_BYTES: u64 = 8_589_934_592;
/// Upper threshold for `HostTier::T2` device weight memory budget (16.0 GiB = 17,179,869,184 bytes).
pub const HOST_TIER_T2_MAX_BYTES: u64 = 17_179_869_184;

/// Representative device memory budget for `HostTier::T0` overrides (2.0 GiB = 2,147,483,648 bytes).
pub const HOST_TIER_T0_REPRESENTATIVE_BYTES: u64 = 2_147_483_648;
/// Representative device memory budget for `HostTier::T1` overrides (6.0 GiB = 6,442,450,944 bytes).
pub const HOST_TIER_T1_REPRESENTATIVE_BYTES: u64 = 6_442_450_944;
/// Representative device memory budget for `HostTier::T2` overrides (12.0 GiB = 12,884,901,888 bytes).
pub const HOST_TIER_T2_REPRESENTATIVE_BYTES: u64 = 12_884_901_888;
/// Representative device memory budget for `HostTier::T3` overrides (32.0 GiB = 34,359,738,368 bytes).
pub const HOST_TIER_T3_REPRESENTATIVE_BYTES: u64 = 34_359_738_368;

/// Display string for `HostTier::T0`.
pub const STR_HOST_TIER_T0: &str = "T0";
/// Display string for `HostTier::T1`.
pub const STR_HOST_TIER_T1: &str = "T1";
/// Display string for `HostTier::T2`.
pub const STR_HOST_TIER_T2: &str = "T2";
/// Display string for `HostTier::T3`.
pub const STR_HOST_TIER_T3: &str = "T3";

/// Host hardware tier classified by measured device memory budget for weights (`DESIGN.md` §1.6.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum HostTier {
    /// **T0**: `≤ 4 GiB` device memory budget for weights (entry/constrained phones, browser targets).
    T0,
    /// **T1**: `4 – 8 GiB` device memory budget for weights (mainstream 8–12 GB phones, integrated GPUs).
    T1,
    /// **T2**: `8 – 16 GiB` device memory budget for weights (flagship 16 GB phones e.g. Pixel 9 Pro, 16–24 GB laptops).
    T2,
    /// **T3**: `> 16 GiB` device memory budget for weights (workstations and high-VRAM desktops holding full resident models).
    T3,
}

impl HostTier {
    /// Classify a host tier from measured available device memory in bytes (`DESIGN.md` §1.6.3).
    #[must_use]
    pub const fn from_weight_memory_bytes(device_memory_bytes: u64) -> Self {
        if device_memory_bytes < HOST_TIER_T0_MAX_BYTES {
            Self::T0
        } else if device_memory_bytes <= HOST_TIER_T1_MAX_BYTES {
            Self::T1
        } else if device_memory_bytes <= HOST_TIER_T2_MAX_BYTES {
            Self::T2
        } else {
            Self::T3
        }
    }

    /// Representative device memory budget in bytes for testing and CI tier simulation (`L41.7`).
    #[must_use]
    pub const fn representative_memory_bytes(self) -> u64 {
        match self {
            Self::T0 => HOST_TIER_T0_REPRESENTATIVE_BYTES,
            Self::T1 => HOST_TIER_T1_REPRESENTATIVE_BYTES,
            Self::T2 => HOST_TIER_T2_REPRESENTATIVE_BYTES,
            Self::T3 => HOST_TIER_T3_REPRESENTATIVE_BYTES,
        }
    }

    /// Returns the static string identifier (`"T0"`, `"T1"`, `"T2"`, `"T3"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::T0 => STR_HOST_TIER_T0,
            Self::T1 => STR_HOST_TIER_T1,
            Self::T2 => STR_HOST_TIER_T2,
            Self::T3 => STR_HOST_TIER_T3,
        }
    }
}

impl fmt::Display for HostTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests;
