//! Typed plan segments and position coordinate plans (`docs/design/multimodal_tokenizer.md` §2, §4.5).

use std::ops::Range;

use serde::{Deserialize, Serialize};

use super::media::{MediaGrid, MediaKind, MediaSlotId};

/// One contiguous run of prompt positions (`docs/design/multimodal_tokenizer.md` §2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlanSegment {
    /// Token ids produced by text encoding. Indices into `PromptPlan::ids`.
    Text {
        /// Half-open range of indices into `PromptPlan::ids`.
        ids: Range<u32>,
    },
    /// `count` copies of one id (image/video/audio pad tokens). Never materialized in host text.
    Repeat {
        /// Token ID to repeat.
        id: u32,
        /// Repetition count.
        count: u32,
    },
    /// Positions whose embeddings come from a media encoder, not the embedding table.
    Media {
        /// Identifier of the referenced media slot in `PromptPlan::media`.
        slot: MediaSlotId,
        /// Modality kind of the media.
        kind: MediaKind,
        /// Merged token grid dimensions.
        grid: MediaGrid,
    },
}

impl PlanSegment {
    /// Number of positions / tokens occupied by this segment.
    #[must_use]
    pub const fn len(&self) -> usize {
        match self {
            Self::Text { ids } => ids.end.saturating_sub(ids.start) as usize,
            Self::Repeat { count, .. } => *count as usize,
            Self::Media { grid, .. } => grid.token_count(),
        }
    }

    /// Whether this segment occupies zero positions.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether this segment is a media encoder segment.
    #[must_use]
    pub const fn is_media(&self) -> bool {
        matches!(self, Self::Media { .. })
    }

    /// Whether this segment is a text slice segment.
    #[must_use]
    pub const fn is_text(&self) -> bool {
        matches!(self, Self::Text { .. })
    }

    /// Whether this segment is a repeated token segment.
    #[must_use]
    pub const fn is_repeat(&self) -> bool {
        matches!(self, Self::Repeat { .. })
    }
}

/// Position indexing plan across prompt positions (`docs/design/multimodal_tokenizer.md` §2, §4.5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PositionPlan {
    /// 1D linear positions: 0, 1, 2, ..., N-1 (standard text-only LLMs).
    Linear,
    /// Explicit 3D position coordinates `[temporal, height, width]` per position (Qwen2-VL / Qwen2.5-VL / Qwen3-VL).
    MRope(Vec<[u32; 3]>),
}

impl PositionPlan {
    /// Whether this position plan is linear 1D.
    #[must_use]
    pub const fn is_linear(&self) -> bool {
        matches!(self, Self::Linear)
    }

    /// Whether this position plan is 3D M-RoPE.
    #[must_use]
    pub const fn is_mrope(&self) -> bool {
        matches!(self, Self::MRope(_))
    }

    /// Borrow 3D coordinates if this plan uses M-RoPE.
    #[must_use]
    pub fn coordinates(&self) -> Option<&[[u32; 3]]> {
        match self {
            Self::Linear => None,
            Self::MRope(coords) => Some(coords),
        }
    }

    /// Return the maximum coordinate if this plan uses M-RoPE.
    #[must_use]
    pub fn max_position(&self) -> Option<u32> {
        match self {
            Self::Linear => None,
            Self::MRope(coords) => coords.iter().map(|&[t, h, w]| t.max(h).max(w)).max(),
        }
    }

    /// Compute closed-form M-RoPE coordinates for a sequence of segments (`docs/design/multimodal_tokenizer.md` §4.5).
    ///
    /// Text runs advance all three dimensions together; a media segment enumerates its grid;
    /// and the run after a media segment resumes at `max(previous) + 1`.
    #[must_use]
    pub fn compute_mrope(segments: &[PlanSegment]) -> Self {
        let mut coords = Vec::new();
        let mut current_pos = 0u32;

        for seg in segments {
            match seg {
                PlanSegment::Text { ids } => {
                    let count = ids.end.saturating_sub(ids.start);
                    for _ in 0..count {
                        coords.push([current_pos, current_pos, current_pos]);
                        current_pos = current_pos.saturating_add(1);
                    }
                }
                PlanSegment::Repeat { count, .. } => {
                    for _ in 0..*count {
                        coords.push([current_pos, current_pos, current_pos]);
                        current_pos = current_pos.saturating_add(1);
                    }
                }
                PlanSegment::Media { grid, .. } => {
                    let mut max_used = current_pos;
                    for t in 0..grid.t {
                        for h in 0..grid.h {
                            for w in 0..grid.w {
                                let ct = current_pos.saturating_add(u32::from(t));
                                let ch = current_pos.saturating_add(u32::from(h));
                                let cw = current_pos.saturating_add(u32::from(w));
                                if ct > max_used {
                                    max_used = ct;
                                }
                                if ch > max_used {
                                    max_used = ch;
                                }
                                if cw > max_used {
                                    max_used = cw;
                                }
                                coords.push([ct, ch, cw]);
                            }
                        }
                    }
                    if grid.token_count() > 0 {
                        current_pos = max_used.saturating_add(1);
                    }
                }
            }
        }

        Self::MRope(coords)
    }
}
