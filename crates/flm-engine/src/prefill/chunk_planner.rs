//! Zero-copy borrowed slice views and chunk planner for prompt prefill (`Track L152.D.3`).
//!
//! Replaces owned `Vec<u32>` token allocations and positional embedding clones during
//! chunked prefill with borrowed [`TokenSlice`] and [`TensorView`] slices.

/// Borrowed token slice view without heap allocations (`Track L152.D.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenSlice<'a> {
    tokens: &'a [u32],
    start_pos: usize,
}

impl<'a> TokenSlice<'a> {
    /// Construct a new borrowed [`TokenSlice`].
    #[inline]
    #[must_use]
    pub const fn new(tokens: &'a [u32], start_pos: usize) -> Self {
        Self { tokens, start_pos }
    }

    /// Borrowed token IDs.
    #[inline]
    #[must_use]
    pub const fn tokens(&self) -> &'a [u32] {
        self.tokens
    }

    /// Absolute sequence start position for this chunk.
    #[inline]
    #[must_use]
    pub const fn start_pos(&self) -> usize {
        self.start_pos
    }

    /// Number of tokens in this chunk slice.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Returns `true` if this chunk contains zero tokens.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

/// Borrowed tensor slice view for continuous memory without heap allocations (`Track L152.D.3`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TensorView<'a> {
    data: &'a [f32],
    shape: &'a [usize],
}

impl<'a> TensorView<'a> {
    /// Construct a new borrowed [`TensorView`].
    #[inline]
    #[must_use]
    pub const fn new(data: &'a [f32], shape: &'a [usize]) -> Self {
        Self { data, shape }
    }

    /// Borrowed continuous float slice.
    #[inline]
    #[must_use]
    pub const fn data(&self) -> &'a [f32] {
        self.data
    }

    /// Borrowed tensor dimensions.
    #[inline]
    #[must_use]
    pub const fn shape(&self) -> &'a [usize] {
        self.shape
    }

    /// Total number of float elements in the view.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if the view contains zero elements.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

/// Zero-allocation chunk iterator/planner for large prompt prefilling (`Track L152.D.3`).
#[derive(Debug, Clone)]
pub struct PrefillChunkPlanner<'a> {
    tokens: &'a [u32],
    chunk_size: usize,
    current_offset: usize,
    chunks_yielded: usize,
}

impl<'a> PrefillChunkPlanner<'a> {
    /// Construct a new [`PrefillChunkPlanner`] over `tokens` with the given `chunk_size`.
    #[inline]
    #[must_use]
    pub const fn new(tokens: &'a [u32], chunk_size: usize) -> Self {
        Self {
            tokens,
            chunk_size: if chunk_size == 0 { 256 } else { chunk_size },
            current_offset: 0,
            chunks_yielded: 0,
        }
    }

    /// Total number of planned chunks for this prompt.
    #[must_use]
    pub const fn total_chunks(&self) -> usize {
        if self.tokens.is_empty() {
            0
        } else {
            self.tokens.len().div_ceil(self.chunk_size)
        }
    }

    /// Number of chunks yielded so far.
    #[must_use]
    pub const fn chunks_yielded(&self) -> usize {
        self.chunks_yielded
    }

    /// Yield next borrowed chunk slice without any heap allocation.
    pub fn next_chunk(&mut self) -> Option<TokenSlice<'a>> {
        if self.current_offset >= self.tokens.len() {
            return None;
        }

        let start = self.current_offset;
        let end = (start + self.chunk_size).min(self.tokens.len());
        self.current_offset = end;
        self.chunks_yielded = self.chunks_yielded.saturating_add(1);

        let slice = self.tokens.get(start..end)?;
        Some(TokenSlice::new(slice, start))
    }

    /// Reset planner to the beginning of the prompt.
    pub const fn reset(&mut self) {
        self.current_offset = 0;
        self.chunks_yielded = 0;
    }
}
