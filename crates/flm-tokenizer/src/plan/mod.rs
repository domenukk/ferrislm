//! Multimodal Prompt Execution Plan (`PromptPlan`) and typed segments (`docs/design/multimodal_tokenizer.md` §2, §4.5, Track L68.B.1).

pub mod hash;
pub mod media;
pub mod segment;

use flm_common::{Error, Result};
pub use hash::{FNV_OFFSET_BASIS_64, FNV_PRIME_64, PrefixHash};
pub use media::{MediaGrid, MediaKind, MediaRef, MediaSlot, MediaSlotId, MediaSource};
pub use segment::{PlanSegment, PositionPlan};
use serde::{Deserialize, Serialize};

/// Multimodal prompt plan comprising typed text, run-length repeat, and media encoder segments.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptPlan {
    /// Concatenated token IDs from all `Text` segments.
    ids: Vec<u32>,
    /// Dense, ordered list of prompt segments.
    segments: Vec<PlanSegment>,
    /// Media slots referenced by `Media` segments, content-addressed.
    media: Vec<MediaSlot>,
    /// Position indexing plan (`Linear` for standard LLMs, `MRope` for 3D coordinates).
    positions: PositionPlan,
}

impl PromptPlan {
    /// Construct a new `PromptPlan` from constituent fields.
    #[must_use]
    pub const fn new(
        ids: Vec<u32>,
        segments: Vec<PlanSegment>,
        media: Vec<MediaSlot>,
        positions: PositionPlan,
    ) -> Self {
        Self {
            ids,
            segments,
            media,
            positions,
        }
    }

    /// Fallibly construct a text-only prompt plan from a vector of token IDs, returning
    /// [`Error::Config`] if `tokens.len` exceeds `u32::MAX`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `tokens.len` overflows `u32`.
    pub fn try_from_tokens(tokens: Vec<u32>) -> Result<Self> {
        let len = u32::try_from(tokens.len()).map_err(|err| {
            Error::Config(format!(
                "PromptPlan token length ({}) exceeds u32::MAX: {err}",
                tokens.len()
            ))
        })?;
        let segments = if tokens.is_empty() {
            Vec::new()
        } else {
            vec![PlanSegment::Text { ids: 0..len }]
        };
        Ok(Self {
            ids: tokens,
            segments,
            media: Vec::new(),
            positions: PositionPlan::Linear,
        })
    }

    /// Construct a text-only prompt plan from a vector of token IDs (`docs/design/multimodal_tokenizer.md` §2).
    ///
    /// Produces a plan with a single [`PlanSegment::Text`] segment and [`PositionPlan::Linear`].
    #[must_use]
    pub fn from_tokens(tokens: Vec<u32>) -> Self {
        let len = match u32::try_from(tokens.len()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        };
        let segments = if tokens.is_empty() {
            Vec::new()
        } else {
            vec![PlanSegment::Text { ids: 0..len }]
        };
        Self {
            ids: tokens,
            segments,
            media: Vec::new(),
            positions: PositionPlan::Linear,
        }
    }

    /// Borrow the underlying concatenated text token IDs.
    #[must_use]
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    /// Borrow the list of plan segments.
    #[must_use]
    pub fn segments(&self) -> &[PlanSegment] {
        &self.segments
    }

    /// Borrow the media slots referenced by this plan.
    #[must_use]
    pub fn media(&self) -> &[MediaSlot] {
        &self.media
    }

    /// Borrow the position indexing plan.
    #[must_use]
    pub const fn positions(&self) -> &PositionPlan {
        &self.positions
    }

    /// Total number of positions / tokens in the plan.
    #[must_use]
    pub fn len(&self) -> usize {
        self.segments.iter().map(PlanSegment::len).sum()
    }

    /// Whether this plan has zero tokens.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether this plan contains any [`PlanSegment::Media`] segments or media slots (`L85.B.5`).
    #[must_use]
    pub fn has_media(&self) -> bool {
        self.segments.iter().any(PlanSegment::is_media) || !self.media.is_empty()
    }

    /// Return the maximum position index across all positions in the plan.
    ///
    /// For linear plans, this is `len - 1` (or 0 if empty).
    /// For M-RoPE plans, this is the maximum coordinate across all `(t, h, w)` triples.
    #[must_use]
    pub fn max_position(&self) -> u32 {
        match &self.positions {
            PositionPlan::Linear => match u32::try_from(self.len()) {
                Ok(len) => len.saturating_sub(1),
                Err(overflow_err) => {
                    tracing::warn!(error = %overflow_err, "prompt plan length overflows u32");
                    u32::MAX
                }
            },
            PositionPlan::MRope(_) => match self.positions.max_position().as_ref() {
                Some(&val) => val,
                None => 0,
            },
        }
    }

    /// Return a borrowed slice of flat tokens if this plan consists of a single contiguous text segment.
    ///
    /// Enables zero-copy, zero-allocation prefill execution for standard text prompts.
    #[must_use]
    pub fn as_flat_tokens(&self) -> Option<&[u32]> {
        if self.segments.is_empty() && self.ids.is_empty() {
            return Some(&[]);
        }
        if self.segments.len() == 1
            && let Some(PlanSegment::Text { ids }) = self.segments.first()
            && ids.start == 0
            && ids.end as usize == self.ids.len()
        {
            return Some(self.ids.as_slice());
        }
        None
    }

    /// Flatten all segments into a contiguous vector of token IDs.
    ///
    /// For media segments, emits `0` placeholder tokens (to be overwritten by GPU scatter in phase 2).
    #[must_use]
    pub fn flatten_tokens(&self) -> Vec<u32> {
        if let Some(flat) = self.as_flat_tokens() {
            return flat.to_vec();
        }
        let mut out = Vec::with_capacity(self.len());
        for seg in &self.segments {
            match seg {
                PlanSegment::Text { ids } => {
                    let start = ids.start as usize;
                    let end = ids.end as usize;
                    if let Some(slice) = self.ids.get(start..end) {
                        out.extend_from_slice(slice);
                    }
                }
                PlanSegment::Repeat { id, count } => {
                    out.extend(std::iter::repeat_n(*id, *count as usize));
                }
                PlanSegment::Media { slot, grid, .. } => {
                    let pad_id = match self
                        .media
                        .get(slot.as_usize())
                        .and_then(MediaSlot::placeholder_id)
                        .as_ref()
                    {
                        Some(&val) => val,
                        None => 0,
                    };
                    out.extend(std::iter::repeat_n(pad_id, grid.token_count()));
                }
            }
        }
        out
    }

    /// Create an empty prompt plan with the specified position indexing plan.
    #[must_use]
    pub const fn new_empty(positions: PositionPlan) -> Self {
        Self {
            ids: Vec::new(),
            segments: Vec::new(),
            media: Vec::new(),
            positions,
        }
    }

    /// Clear all tokens, segments, and media slots while preserving allocated capacities.
    pub fn clear(&mut self) {
        self.ids.clear();
        self.segments.clear();
        self.media.clear();
        if let PositionPlan::MRope(coords) = &mut self.positions {
            coords.clear();
        }
    }

    /// Register a media slot in the plan, returning its strongly-typed identifier.
    pub fn add_media_slot(&mut self, slot: MediaSlot) -> MediaSlotId {
        let raw_id = match u32::try_from(self.media.len()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        };
        let id = MediaSlotId::new(raw_id);
        self.media.push(slot);
        id
    }

    /// Append a single text token ID to the plan.
    pub fn push_token(&mut self, token: u32) {
        let idx = match u32::try_from(self.ids.len()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        };
        self.ids.push(token);
        if let Some(PlanSegment::Text { ids }) = self.segments.last_mut()
            && ids.end == idx
        {
            ids.end = ids.end.saturating_add(1);
            return;
        }
        self.segments.push(PlanSegment::Text {
            ids: idx..(idx.saturating_add(1)),
        });
    }

    /// Append multiple text token IDs to the plan.
    pub fn push_tokens(&mut self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        let start = match u32::try_from(self.ids.len()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        };
        self.ids.extend_from_slice(tokens);
        let end = match u32::try_from(self.ids.len()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        };
        if let Some(PlanSegment::Text { ids }) = self.segments.last_mut()
            && ids.end == start
        {
            ids.end = end;
            return;
        }
        self.segments.push(PlanSegment::Text { ids: start..end });
    }

    /// Append a run-length repeated token segment to the plan.
    pub fn push_repeat(&mut self, id: u32, count: u32) {
        if count == 0 {
            return;
        }
        self.segments.push(PlanSegment::Repeat { id, count });
    }

    /// Append a media encoder segment referencing an existing slot in the plan.
    pub fn push_media_segment(&mut self, slot: MediaSlotId, kind: MediaKind, grid: MediaGrid) {
        self.segments.push(PlanSegment::Media { slot, kind, grid });
    }

    /// Recompute closed-form coordinate positions (e.g. M-RoPE coordinates after layout).
    pub fn recompute_positions(&mut self) {
        if self.positions.is_mrope() {
            self.positions = PositionPlan::compute_mrope(&self.segments);
        }
    }

    /// Compute rolling prefix cache hashes across every position in the prompt plan.
    ///
    /// Media segments are substituted by their 32-byte SHA-256 digest, ensuring identical media
    /// attachments share KV cache prefixes across turns (`docs/design/multimodal_tokenizer.md` §2, §5.5).
    #[must_use]
    pub fn compute_rolling_prefix_hashes(&self) -> Vec<PrefixHash> {
        let total_len = self.len();
        let mut hashes = Vec::with_capacity(total_len);
        let mut current = PrefixHash::empty();

        for seg in &self.segments {
            match seg {
                PlanSegment::Text { ids } => {
                    let start = ids.start as usize;
                    let end = ids.end as usize;
                    if let Some(slice) = self.ids.get(start..end) {
                        for &token in slice {
                            current = current.extend_token(token);
                            hashes.push(current);
                        }
                    }
                }
                PlanSegment::Repeat { id, count } => {
                    for _ in 0..*count {
                        current = current.extend_token(*id);
                        hashes.push(current);
                    }
                }
                PlanSegment::Media { slot, grid, .. } => {
                    let digest = self
                        .media
                        .get(slot.as_usize())
                        .map_or([0u8; 32], |media_slot| media_slot.digest);
                    let count = grid.token_count();
                    for _ in 0..count {
                        current = current.extend_bytes(&digest);
                        hashes.push(current);
                    }
                }
            }
        }
        hashes
    }

    /// Compute the overall prefix cache hash of the plan.
    #[must_use]
    pub fn prefix_cache_hash(&self) -> PrefixHash {
        self.compute_rolling_prefix_hashes()
            .last()
            .copied()
            .unwrap_or_else(PrefixHash::empty)
    }

    /// Validate the structural invariants of the prompt plan (`docs/design/multimodal_tokenizer.md` §2).
    ///
    /// Enforces:
    /// 1. Sum of segment lengths matches total plan length and coordinate plan.
    /// 2. Media slot bounds and references match corresponding media slots.
    /// 3. Media segments are properly bracketed by non-empty boundary segments.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if any invariant is violated.
    pub fn validate(&self) -> Result<()> {
        let mut sum_segment_len = 0usize;
        let mut all_text = true;

        for (i, seg) in self.segments.iter().enumerate() {
            match seg {
                PlanSegment::Text { ids } => {
                    if ids.start > ids.end {
                        return Err(Error::Config(format!(
                            "Invalid Text segment range {ids:?} at index {i}: start > end"
                        )));
                    }
                    if ids.end as usize > self.ids.len() {
                        return Err(Error::Config(format!(
                            "Text segment range {ids:?} at index {i} exceeds plan.ids length ({})",
                            self.ids.len()
                        )));
                    }
                    sum_segment_len = sum_segment_len.saturating_add(seg.len());
                }
                PlanSegment::Repeat { .. } => {
                    all_text = false;
                    sum_segment_len = sum_segment_len.saturating_add(seg.len());
                }
                PlanSegment::Media { slot, kind, grid } => {
                    all_text = false;
                    sum_segment_len = sum_segment_len.saturating_add(seg.len());

                    let Some(media_slot) = self.media.get(slot.as_usize()) else {
                        return Err(Error::Config(format!(
                            "Media segment at index {i} references slot {} out of bounds ({})",
                            slot.as_usize(),
                            self.media.len()
                        )));
                    };
                    if media_slot.kind != *kind {
                        return Err(Error::Config(format!(
                            "Media segment at index {i} kind {:?} does not match slot {:?} kind {:?}",
                            kind, slot, media_slot.kind
                        )));
                    }
                    if media_slot.grid != *grid {
                        return Err(Error::Config(format!(
                            "Media segment at index {i} grid {grid:?} does not match slot {slot:?} grid {:?}",
                            media_slot.grid
                        )));
                    }
                    if grid.t == 0 || grid.h == 0 || grid.w == 0 {
                        return Err(Error::Config(format!(
                            "Media segment at index {i} has zero grid dimension: t={}, h={}, w={}",
                            grid.t, grid.h, grid.w
                        )));
                    }

                    // Media segment must be properly bracketed
                    let Some(prev) = i.checked_sub(1).and_then(|idx| self.segments.get(idx)) else {
                        return Err(Error::Config(
                            "Media segment at index 0 must be preceded by a start boundary token segment".to_owned()
                        ));
                    };
                    let Some(next) = self.segments.get(i.saturating_add(1)) else {
                        return Err(Error::Config(format!(
                            "Media segment at index {i} must be succeeded by an end boundary token segment"
                        )));
                    };
                    if prev.is_media() || prev.is_empty() {
                        return Err(Error::Config(format!(
                            "Media segment at index {i} must be preceded by a non-empty boundary token segment"
                        )));
                    }
                    if next.is_media() || next.is_empty() {
                        return Err(Error::Config(format!(
                            "Media segment at index {i} must be succeeded by a non-empty boundary token segment"
                        )));
                    }
                }
            }
        }

        if let PositionPlan::MRope(coords) = &self.positions
            && coords.len() != sum_segment_len
        {
            return Err(Error::Config(format!(
                "MRope coordinates length ({}) does not match total segment length ({sum_segment_len})",
                coords.len()
            )));
        }

        if all_text && sum_segment_len != self.ids.len() {
            return Err(Error::Config(format!(
                "Sum of Text segment lengths ({sum_segment_len}) does not match plan.ids length ({})",
                self.ids.len()
            )));
        }

        Ok(())
    }

    /// Validate that media boundary tokens satisfy custom predicates.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if plan validation fails or if any media segment boundary
    /// token fails the start or end predicate.
    pub fn validate_with_boundary_tokens<FStart, FEnd>(
        &self,
        is_start_token: FStart,
        is_end_token: FEnd,
    ) -> Result<()>
    where
        FStart: Fn(u32) -> bool,
        FEnd: Fn(u32) -> bool,
    {
        self.validate()?;

        for (i, seg) in self.segments.iter().enumerate() {
            if seg.is_media() {
                let Some(prev) = i.checked_sub(1).and_then(|idx| self.segments.get(idx)) else {
                    return Err(Error::Config(format!(
                        "Media segment at index {i} missing preceding start boundary token"
                    )));
                };
                let prev_token = match prev {
                    PlanSegment::Text { ids } => {
                        let last_idx = (ids.end.saturating_sub(1)) as usize;
                        self.ids.get(last_idx).copied()
                    }
                    PlanSegment::Repeat { id, .. } => Some(*id),
                    PlanSegment::Media { .. } => None,
                };
                match prev_token {
                    Some(tok) if is_start_token(tok) => {}
                    Some(tok) => {
                        return Err(Error::Config(format!(
                            "Media segment at index {i} preceded by invalid start boundary token {tok}"
                        )));
                    }
                    None => {
                        return Err(Error::Config(format!(
                            "Media segment at index {i} missing preceding start boundary token"
                        )));
                    }
                }

                let Some(next) = self.segments.get(i.saturating_add(1)) else {
                    return Err(Error::Config(format!(
                        "Media segment at index {i} missing succeeding end boundary token"
                    )));
                };
                let next_token = match next {
                    PlanSegment::Text { ids } => {
                        let first_idx = ids.start as usize;
                        self.ids.get(first_idx).copied()
                    }
                    PlanSegment::Repeat { id, .. } => Some(*id),
                    PlanSegment::Media { .. } => None,
                };
                match next_token {
                    Some(tok) if is_end_token(tok) => {}
                    Some(tok) => {
                        return Err(Error::Config(format!(
                            "Media segment at index {i} succeeded by invalid end boundary token {tok}"
                        )));
                    }
                    None => {
                        return Err(Error::Config(format!(
                            "Media segment at index {i} missing succeeding end boundary token"
                        )));
                    }
                }
            }
        }

        Ok(())
    }
}
