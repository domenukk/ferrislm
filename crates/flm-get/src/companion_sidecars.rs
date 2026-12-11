//! Hugging Face `DFlash` / `DSpark` / `MTP` companion sidecar auto-discovery (`Track L120.E.1`).
//!
//! Maps base model repository IDs and aliases (`Qwen3-4B`, `Qwen3-8B`, `gemma-4-31B`,
//! `edge0-35b`, `edge0-8b`) to curated speculative decoding sidecar checkpoints
//! (`DFlash`, `DSpark`, and `MTP`) with default block sizes and confidence thresholds.

use serde::{Deserialize, Serialize};

/// Default pre-verification confidence threshold (`dflash.conf_min`) for `DFlash` sidecars.
pub const DEFAULT_DFLASH_CONF_MIN: f32 = 0.60;

/// Default pre-verification confidence threshold (`dflash.conf_min`) for `DSpark` Markov-selected sidecars.
pub const DEFAULT_DSPARK_CONF_MIN: f32 = 0.65;

/// Default pre-verification confidence threshold (`dflash.conf_min`) for `Class S` MoE `DSpark` sidecars.
pub const DEFAULT_EDGE0_DSPARK_CONF_MIN: f32 = 0.68;

/// Default block size $B$ for `DFlash` block-diffusion sidecars.
pub const DEFAULT_DFLASH_BLOCK_SIZE: usize = 8;

/// Default block size $B$ for `DSpark` block-diffusion sidecars.
pub const DEFAULT_DSPARK_BLOCK_SIZE: usize = 7;

/// Default draft depth $D$ for 1-layer `MTP` sidecars.
pub const DEFAULT_MTP_BLOCK_SIZE: usize = 2;

/// Speculative companion sidecar architecture kind (`L120.E.1`, `docs/design/ollama_comparison.md` §10.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpeculativeCompanionKind {
    /// Block-diffusion `DFlash` sidecar (`[anchor_token, MASK x (B - 1)]`).
    DFlash,
    /// Block-diffusion `DSpark` sidecar with low-rank bilinear Markov lattice selector and confidence gate.
    DSpark,
    /// 1-layer Multi-Token Prediction (`MTP`) module (`eh_proj`, `enorm`, `hnorm`, `shared_head_norm`).
    Mtp,
}

impl SpeculativeCompanionKind {
    /// Return the canonical CLI / config string identifier (`"dflash"`, `"dspark"`, or `"mtp"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DFlash => "dflash",
            Self::DSpark => "dspark",
            Self::Mtp => "mtp",
        }
    }
}

/// Static descriptor linking a base model pattern to a Hugging Face speculative sidecar repository (`L120.E.1`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeCompanionDescriptor {
    /// Normalized lowercase substring pattern matching the base model ID or repository name.
    pub base_model_pattern: &'static str,
    /// Hugging Face repository ID (`owner/repo`) or canonical sidecar alias.
    pub companion_repo_id: &'static str,
    /// Speculative drafter architecture kind (`DFlash`, `DSpark`, or `Mtp`).
    pub kind: SpeculativeCompanionKind,
    /// Default draft block size $B \in [1, 15]$.
    pub default_block_size: usize,
    /// Minimum per-position acceptance confidence threshold $\tau_{\text{conf}} \in (0, 1)$.
    pub conf_min: f32,
}

/// Curated registry of known Hugging Face and self-hosted `DFlash` / `DSpark` / `MTP` companion sidecars (`L120.E.1`).
pub const KNOWN_SPECULATIVE_COMPANIONS: &[SpeculativeCompanionDescriptor] = &[
    SpeculativeCompanionDescriptor {
        base_model_pattern: "qwen3-4b",
        companion_repo_id: "z-lab/Qwen3-4B-DFlash",
        kind: SpeculativeCompanionKind::DFlash,
        default_block_size: DEFAULT_DFLASH_BLOCK_SIZE,
        conf_min: DEFAULT_DFLASH_CONF_MIN,
    },
    SpeculativeCompanionDescriptor {
        base_model_pattern: "qwen3-4b",
        companion_repo_id: "deepseek-ai/dspark_qwen3_4b_block7",
        kind: SpeculativeCompanionKind::DSpark,
        default_block_size: DEFAULT_DSPARK_BLOCK_SIZE,
        conf_min: DEFAULT_DSPARK_CONF_MIN,
    },
    SpeculativeCompanionDescriptor {
        base_model_pattern: "qwen3-4b",
        companion_repo_id: "Victoryang00/dspark_qwen3_4b_block7",
        kind: SpeculativeCompanionKind::DSpark,
        default_block_size: DEFAULT_DSPARK_BLOCK_SIZE,
        conf_min: DEFAULT_DSPARK_CONF_MIN,
    },
    SpeculativeCompanionDescriptor {
        base_model_pattern: "qwen3-8b",
        companion_repo_id: "z-lab/Qwen3-8B-DFlash",
        kind: SpeculativeCompanionKind::DFlash,
        default_block_size: DEFAULT_DFLASH_BLOCK_SIZE,
        conf_min: DEFAULT_DFLASH_CONF_MIN,
    },
    SpeculativeCompanionDescriptor {
        base_model_pattern: "gemma-4-31b",
        companion_repo_id: "RedHatAI/gemma-4-31B-it-speculator.dspark",
        kind: SpeculativeCompanionKind::DSpark,
        default_block_size: DEFAULT_DSPARK_BLOCK_SIZE,
        conf_min: DEFAULT_DSPARK_CONF_MIN,
    },
    SpeculativeCompanionDescriptor {
        base_model_pattern: "qwen3.8-27b",
        companion_repo_id: "mlx-community/Qwen3.8-27B-MTP-4bit",
        kind: SpeculativeCompanionKind::Mtp,
        default_block_size: DEFAULT_MTP_BLOCK_SIZE,
        conf_min: DEFAULT_DFLASH_CONF_MIN,
    },
    SpeculativeCompanionDescriptor {
        base_model_pattern: "edge0-35b",
        companion_repo_id: "edge0-35b-dspark",
        kind: SpeculativeCompanionKind::DSpark,
        default_block_size: DEFAULT_DSPARK_BLOCK_SIZE,
        conf_min: DEFAULT_EDGE0_DSPARK_CONF_MIN,
    },
    SpeculativeCompanionDescriptor {
        base_model_pattern: "edge0-8b",
        companion_repo_id: "edge0-8b-dspark",
        kind: SpeculativeCompanionKind::DSpark,
        default_block_size: DEFAULT_DSPARK_BLOCK_SIZE,
        conf_min: DEFAULT_EDGE0_DSPARK_CONF_MIN,
    },
];

fn normalize_model_key(raw: &str) -> String {
    raw.trim().to_ascii_lowercase().replace(['_', ':'], "-")
}

/// Discover all compatible `DFlash` / `DSpark` / `MTP` companion sidecars for `model_id_or_repo` (`L120.E.1`).
///
/// Matches case-insensitively across canonical aliases (`Qwen3-4B`, `Qwen3-8B`, `gemma-4-31B`,
/// `edge0-35b`, `edge0-8b`) as well as full Hugging Face repository paths (`Qwen/Qwen3-4B-Instruct`,
/// `google/gemma-4-31B-it`, etc.).
#[must_use]
pub fn discover_companion_sidecars_for_model(
    model_id_or_repo: &str,
) -> Vec<SpeculativeCompanionDescriptor> {
    let normalized = normalize_model_key(model_id_or_repo);
    if normalized.is_empty() {
        return Vec::new();
    }
    KNOWN_SPECULATIVE_COMPANIONS
        .iter()
        .copied()
        .filter(|desc| normalized.contains(desc.base_model_pattern))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_discover_companion_sidecars_for_known_models() {
        let q4b = discover_companion_sidecars_for_model("Qwen3-4B");
        assert_eq!(q4b.len(), 3);
        assert!(
            q4b.iter()
                .any(|d| d.companion_repo_id == "z-lab/Qwen3-4B-DFlash"
                    && d.kind == SpeculativeCompanionKind::DFlash)
        );
        assert!(q4b.iter().any(|d| {
            d.companion_repo_id == "deepseek-ai/dspark_qwen3_4b_block7"
                && d.kind == SpeculativeCompanionKind::DSpark
        }));
        assert!(q4b.iter().any(|d| {
            d.companion_repo_id == "Victoryang00/dspark_qwen3_4b_block7"
                && d.kind == SpeculativeCompanionKind::DSpark
        }));

        let q8b = discover_companion_sidecars_for_model("Qwen/Qwen3-8B");
        assert_eq!(q8b.len(), 1);
        assert_eq!(q8b[0].companion_repo_id, "z-lab/Qwen3-8B-DFlash");

        let gemma = discover_companion_sidecars_for_model("gemma-4-31B");
        assert_eq!(gemma.len(), 1);
        assert_eq!(
            gemma[0].companion_repo_id,
            "RedHatAI/gemma-4-31B-it-speculator.dspark"
        );

        let edge35 = discover_companion_sidecars_for_model("edge0-35b");
        assert_eq!(edge35.len(), 1);
        assert_eq!(edge35[0].companion_repo_id, "edge0-35b-dspark");
    }
}
