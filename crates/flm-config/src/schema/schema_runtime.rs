#![forbid(unsafe_code)]
//! Speculative decoding configuration types (`[speculative]`).

use serde::{Deserialize, Serialize};

/// Speculative decoding and drafting configuration (`[speculative]`, `L140.C.1`, `L140.C.2`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeculativeConfig {
    /// Path to a persistent static n-gram corpus cache (`FLMNGRM1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ngram_static: Option<String>,
    /// Path or model identifier of a companion draft model (`L140.C.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_model: Option<String>,
    /// Maximum draft tokens proposed per round (`L140.C.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_max: Option<usize>,
    /// Minimum draft tokens proposed before checking `draft_p_min` (`L140.C.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_min: Option<usize>,
    /// Minimum greedy softmax probability required to continue drafting beyond `draft_min` (`L140.C.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_p_min: Option<crate::sampling::FiniteF64>,
}

impl SpeculativeConfig {
    /// Returns true if this configuration has default empty values.
    #[must_use]
    pub const fn is_default(&self) -> bool {
        self.ngram_static.is_none()
            && self.draft_model.is_none()
            && self.draft_max.is_none()
            && self.draft_min.is_none()
            && self.draft_p_min.is_none()
    }
}
