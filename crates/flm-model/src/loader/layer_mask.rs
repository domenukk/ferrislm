//! Sparse layer-loading mask for distributed layer-range workers and head nodes (`L162.C.1`).

/// Sparse layer-loading mask for distributed layer-range workers and head nodes (`L162.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ActiveLayerMask {
    /// Load all decoder layers, token embeddings, final LM head, and any in-model `MTP` modules.
    #[default]
    All,
    /// Load only decoder layers in `[start, end)` and optionally embeddings, LM head, and `MTP`.
    Range {
        /// Inclusive starting decoder layer index.
        start: usize,
        /// Exclusive ending decoder layer index.
        end: usize,
        /// Whether to load token embeddings (`word_embeddings`).
        include_embed: bool,
        /// Whether to load final `RMSNorm` and `lm_head`.
        include_head: bool,
        /// Whether to load in-model Multi-Token Prediction (`MTP` / `nextn`) modules.
        include_mtp: bool,
    },
}

impl ActiveLayerMask {
    /// Construct a mask for a layer-range worker serving `[start, end)` without embedding, LM head, or `MTP`.
    #[must_use]
    pub const fn for_worker_range(start: usize, end: usize) -> Self {
        Self::Range {
            start,
            end,
            include_embed: false,
            include_head: false,
            include_mtp: false,
        }
    }

    /// Construct a mask for a pipeline head node serving `[start, end)` plus token embeddings, LM head, and `MTP`.
    ///
    /// Supports `start == 0 && end == 0` for a thin coordinator phone driving workers across all `0..num_layers`.
    #[must_use]
    pub const fn for_head_range(start: usize, end: usize) -> Self {
        Self::Range {
            start,
            end,
            include_embed: true,
            include_head: true,
            include_mtp: true,
        }
    }

    /// Construct a thin coordinator mask (`0..0` decoder layers) holding embeddings, final norm, LM head, and `MTP`.
    #[must_use]
    pub const fn for_coordinator_only() -> Self {
        Self::for_head_range(0, 0)
    }

    /// Override whether in-model Multi-Token Prediction (`MTP` / `nextn`) weights are loaded.
    #[must_use]
    pub const fn with_mtp(self, include: bool) -> Self {
        match self {
            Self::All => {
                if include {
                    Self::All
                } else {
                    Self::Range {
                        start: 0,
                        end: usize::MAX,
                        include_embed: true,
                        include_head: true,
                        include_mtp: false,
                    }
                }
            }
            Self::Range {
                start,
                end,
                include_embed,
                include_head,
                ..
            } => Self::Range {
                start,
                end,
                include_embed,
                include_head,
                include_mtp: include,
            },
        }
    }

    /// Return the number of active decoder layers within `0..num_layers`.
    #[must_use]
    pub const fn active_layer_count(&self, num_layers: usize) -> usize {
        match *self {
            Self::All => num_layers,
            Self::Range { start, end, .. } => {
                let capped_end = if end < num_layers { end } else { num_layers };
                capped_end.saturating_sub(start)
            }
        }
    }

    /// Construct a mask for a pipeline head node given `num_layers` and the remote `[start, end)` layer ranges.
    #[must_use]
    pub fn for_head_with_remote_ranges(
        num_layers: usize,
        remote_ranges: &[(usize, usize)],
    ) -> Self {
        if remote_ranges.is_empty() {
            return Self::All;
        }
        let mut first_local: Option<usize> = None;
        let mut last_local: Option<usize> = None;
        for layer_idx in 0..num_layers {
            let is_remote = remote_ranges
                .iter()
                .any(|&(start, end)| layer_idx >= start && layer_idx < end);
            if !is_remote {
                if first_local.is_none() {
                    first_local = Some(layer_idx);
                }
                last_local = Some(layer_idx);
            }
        }
        let (start, end) = match (first_local, last_local) {
            (Some(s), Some(e)) => (s, e.saturating_add(1)),
            _ => (0, 0),
        };
        Self::Range {
            start,
            end,
            include_embed: true,
            include_head: true,
            include_mtp: true,
        }
    }

    /// Return `true` if `layer_idx` is active under this mask.
    #[must_use]
    pub const fn is_layer_active(&self, layer_idx: usize) -> bool {
        match *self {
            Self::All => true,
            Self::Range { start, end, .. } => layer_idx >= start && layer_idx < end,
        }
    }

    /// Return `true` if token embeddings (`word_embeddings`) should be loaded.
    #[must_use]
    pub const fn includes_embed(&self) -> bool {
        match *self {
            Self::All => true,
            Self::Range { include_embed, .. } => include_embed,
        }
    }

    /// Return `true` if the final `RMSNorm` and `lm_head` should be loaded.
    #[must_use]
    pub const fn includes_head(&self) -> bool {
        match *self {
            Self::All => true,
            Self::Range { include_head, .. } => include_head,
        }
    }

    /// Return `true` if in-model Multi-Token Prediction (`MTP` / `nextn`) layers should be loaded.
    #[must_use]
    pub const fn includes_mtp(&self) -> bool {
        match *self {
            Self::All => true,
            Self::Range { include_mtp, .. } => include_mtp,
        }
    }
}
