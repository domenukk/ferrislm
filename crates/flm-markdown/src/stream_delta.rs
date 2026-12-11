//! Per-stream incremental Markdown block-delta protocol (`StreamingMarkdownDelta`).
//!
//! Instead of re-serializing and re-decoding all `0..K` committed blocks on every streaming tick,
//! [`StreamingMarkdownSession`] tracks the number of already-emitted committed blocks per stream
//! handle and emits only:
//!
//! * `reset`: whether the consumer must discard previously accumulated committed blocks;
//! * `committed_total`: total committed blocks in the stream after applying this delta;
//! * `new_committed_blocks`: only blocks newly committed since the previous call (or all committed
//!   blocks when `reset` is `true`);
//! * `tail_blocks`: current stabilized uncommitted tail block(s).
//!
//! Non-monotonic inputs (shrinking, editing earlier text, or switching messages) and retroactive
//! `CommonMark` link reference definitions (`[label]: url`) automatically emit `reset: true` with
//! cohesive blocks so consumers stay 100% consistent with a full parse.

use std::cell::RefCell;

use serde::{Deserialize, Serialize};

use crate::{
    ast::{MdBlock, MdDocument},
    math::enrich::{contains_link_reference_definition, stabilize_streaming_markdown},
    parse::parse,
    stream::StreamingMarkdown,
};

/// Reserved raw handle value (`0`) representing an unassigned or stateless stream handle.
pub const INVALID_STREAM_HANDLE_RAW: u32 = 0;

/// Maximum number of concurrent per-thread streaming Markdown delta sessions retained before
/// evicting the least-recently-used stream handle.
pub const MAX_ACTIVE_DELTA_STREAMS: usize = 64;

/// Upper bound (`512 KiB`) on retained input buffer capacity across session resets.
const MAX_CACHED_STREAM_INPUT_BYTES: usize = 512 * 1024;
const LINK_REF_CLOSE_COLON: &str = "]:";
const LINK_REF_CLOSE_CHAR: char = ']';
const LINK_REF_COLON_CHAR: char = ':';

/// Non-zero opaque identifier for a stateful incremental Markdown stream session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MarkdownStreamHandle(u32);

impl MarkdownStreamHandle {
    /// Creates a validated non-zero [`MarkdownStreamHandle`], returning `None` when `raw == 0`.
    #[must_use]
    pub const fn new(raw: u32) -> Option<Self> {
        if raw == INVALID_STREAM_HANDLE_RAW {
            None
        } else {
            Some(Self(raw))
        }
    }

    /// Returns the underlying non-zero `u32` identifier.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Strongly-typed owned incremental Markdown block delta emitted on each streaming tick.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamingMarkdownDelta {
    /// Whether the consumer must discard previously accumulated committed blocks before applying
    /// `new_committed_blocks` and `tail_blocks`.
    pub reset: bool,
    /// Total number of committed blocks in this stream after applying this delta.
    pub committed_total: usize,
    /// Blocks newly committed since the previous call (or all committed blocks when `reset` is `true`).
    pub new_committed_blocks: Vec<MdBlock>,
    /// Current uncommitted tail block(s) still being streamed.
    pub tail_blocks: Vec<MdBlock>,
}

impl StreamingMarkdownDelta {
    /// Returns `true` when this delta represents an empty document (`0` committed and `0` tail blocks).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.committed_total == 0 && self.tail_blocks.is_empty()
    }

    /// Applies this delta's committed block updates to `committed` in place.
    ///
    /// Returns `true` when the resulting committed length matches `self.committed_total`, or
    /// `false` if the caller's `committed` slice was out of sync with the stream.
    #[must_use]
    pub fn apply_committed(&self, committed: &mut Vec<MdBlock>) -> bool {
        if self.reset {
            if self.new_committed_blocks.len() != self.committed_total {
                return false;
            }
            committed.clear();
            committed.extend_from_slice(&self.new_committed_blocks);
            return true;
        }
        if committed
            .len()
            .saturating_add(self.new_committed_blocks.len())
            != self.committed_total
        {
            return false;
        }
        committed.extend_from_slice(&self.new_committed_blocks);
        true
    }

    /// Materializes a complete [`MdDocument`] by combining already-accumulated `committed` blocks
    /// with `self.tail_blocks`.
    #[must_use]
    pub fn materialize_document(&self, committed: &[MdBlock]) -> MdDocument {
        let mut blocks = Vec::with_capacity(committed.len().saturating_add(self.tail_blocks.len()));
        blocks.extend_from_slice(committed);
        blocks.extend_from_slice(&self.tail_blocks);
        MdDocument::new(blocks)
    }
}

/// Zero-clone borrowed serialization view matching the exact JSON schema of
/// [`StreamingMarkdownDelta`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct StreamingMarkdownDeltaView<'a> {
    /// Whether the consumer must discard previously accumulated committed blocks before applying
    /// `new_committed_blocks` and `tail_blocks`.
    pub reset: bool,
    /// Total number of committed blocks in this stream after applying this delta.
    pub committed_total: usize,
    /// Borrowed slice of blocks newly committed since the previous call (or all committed blocks on reset).
    pub new_committed_blocks: &'a [MdBlock],
    /// Borrowed slice of current uncommitted tail block(s) still being streamed.
    pub tail_blocks: &'a [MdBlock],
}

impl StreamingMarkdownDeltaView<'_> {
    /// Returns `true` when this delta represents an empty document (`0` committed and `0` tail blocks).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.committed_total == 0 && self.tail_blocks.is_empty()
    }

    /// Materializes an owned [`StreamingMarkdownDelta`] from this borrowed view.
    #[must_use]
    pub fn to_owned_delta(&self) -> StreamingMarkdownDelta {
        StreamingMarkdownDelta {
            reset: self.reset,
            committed_total: self.committed_total,
            new_committed_blocks: self.new_committed_blocks.to_vec(),
            tail_blocks: self.tail_blocks.to_vec(),
        }
    }
}

/// Stateful per-stream incremental Markdown session that tracks emitted committed block counts
/// and emits minimal [`StreamingMarkdownDeltaView`] updates.
#[derive(Debug)]
pub struct StreamingMarkdownSession {
    stream: StreamingMarkdown,
    last_input: String,
    emitted_committed: usize,
    in_link_ref_fallback: bool,
    fallback_blocks: Vec<MdBlock>,
    has_emitted: bool,
}

impl Default for StreamingMarkdownSession {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamingMarkdownSession {
    /// Creates an empty incremental streaming Markdown session.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            stream: StreamingMarkdown::new(),
            last_input: String::new(),
            emitted_committed: 0,
            in_link_ref_fallback: false,
            fallback_blocks: Vec::new(),
            has_emitted: false,
        }
    }

    /// Resets the session to an un-emitted empty state so the next advance emits `reset: true`.
    pub fn reset(&mut self) {
        self.reset_storage();
        self.has_emitted = false;
    }

    /// Total committed blocks emitted by this session so far.
    #[must_use]
    pub const fn committed_total(&self) -> usize {
        self.emitted_committed
    }

    /// Returns `true` once at least one delta has been emitted on this session since creation or reset.
    #[must_use]
    pub const fn has_emitted(&self) -> bool {
        self.has_emitted
    }

    fn reset_storage(&mut self) {
        if self.last_input.capacity() > MAX_CACHED_STREAM_INPUT_BYTES {
            self.last_input = String::new();
            self.stream = StreamingMarkdown::new();
        } else {
            self.last_input.clear();
            self.stream.clear();
        }
        self.emitted_committed = 0;
        self.in_link_ref_fallback = false;
        self.fallback_blocks.clear();
    }

    /// Advances this session with the full current `markdown` string and returns a zero-clone
    /// [`StreamingMarkdownDeltaView`].
    #[must_use]
    pub fn advance_view(&mut self, markdown: &str) -> StreamingMarkdownDeltaView<'_> {
        if markdown.is_empty() {
            if self.has_emitted && self.last_input.is_empty() {
                return StreamingMarkdownDeltaView {
                    reset: false,
                    committed_total: 0,
                    new_committed_blocks: &[],
                    tail_blocks: &[],
                };
            }
            self.reset_storage();
            self.has_emitted = true;
            return StreamingMarkdownDeltaView {
                reset: true,
                committed_total: 0,
                new_committed_blocks: &[],
                tail_blocks: &[],
            };
        }

        let monotonic_delta = if self.has_emitted {
            markdown.strip_prefix(self.last_input.as_str())
        } else {
            None
        };

        if let Some(delta) = monotonic_delta {
            if self.in_link_ref_fallback {
                if !delta.is_empty() {
                    self.last_input.push_str(delta);
                    let stabilized = stabilize_streaming_markdown(markdown);
                    self.fallback_blocks = parse(&stabilized).blocks;
                }
                return StreamingMarkdownDeltaView {
                    reset: false,
                    committed_total: 0,
                    new_committed_blocks: &[],
                    tail_blocks: &self.fallback_blocks,
                };
            }

            let may_add_link_ref = !delta.is_empty()
                && (delta.contains(LINK_REF_CLOSE_COLON)
                    || (self.last_input.ends_with(LINK_REF_CLOSE_CHAR)
                        && delta.starts_with(LINK_REF_COLON_CHAR)));
            if may_add_link_ref && contains_link_reference_definition(markdown) {
                self.in_link_ref_fallback = true;
                self.stream.clear();
                self.emitted_committed = 0;
                self.last_input.push_str(delta);
                let stabilized = stabilize_streaming_markdown(markdown);
                self.fallback_blocks = parse(&stabilized).blocks;
                return StreamingMarkdownDeltaView {
                    reset: true,
                    committed_total: 0,
                    new_committed_blocks: &[],
                    tail_blocks: &self.fallback_blocks,
                };
            }

            let prev_emitted = self.emitted_committed;
            if !delta.is_empty() {
                self.stream.push(delta);
                self.last_input.push_str(delta);
            }
            self.emitted_committed = self.stream.committed().len();
            return self.stream.delta_view_since(prev_emitted, false);
        }

        self.reset_storage();
        self.has_emitted = true;
        if contains_link_reference_definition(markdown) {
            self.in_link_ref_fallback = true;
            self.last_input.push_str(markdown);
            let stabilized = stabilize_streaming_markdown(markdown);
            self.fallback_blocks = parse(&stabilized).blocks;
            return StreamingMarkdownDeltaView {
                reset: true,
                committed_total: 0,
                new_committed_blocks: &[],
                tail_blocks: &self.fallback_blocks,
            };
        }

        self.stream.push(markdown);
        self.last_input.push_str(markdown);
        self.emitted_committed = self.stream.committed().len();
        self.stream.delta_view_since(0, true)
    }

    /// Advances this session with `markdown` and returns an owned [`StreamingMarkdownDelta`].
    #[must_use]
    pub fn advance(&mut self, markdown: &str) -> StreamingMarkdownDelta {
        self.advance_view(markdown).to_owned_delta()
    }

    /// Advances this session with `markdown` and serializes the resulting
    /// [`StreamingMarkdownDeltaView`] directly to JSON without cloning AST blocks.
    ///
    /// # Errors
    /// Returns [`serde_json::Error`] if JSON serialization fails.
    pub fn advance_delta_json(&mut self, markdown: &str) -> Result<String, serde_json::Error> {
        let view = self.advance_view(markdown);
        serde_json::to_string(&view)
    }
}

#[derive(Debug)]
struct RegistryEntry {
    handle: MarkdownStreamHandle,
    session: StreamingMarkdownSession,
    last_used: u64,
}

#[derive(Debug, Default)]
struct StreamingMarkdownRegistry {
    entries: Vec<RegistryEntry>,
    clock: u64,
}

impl StreamingMarkdownRegistry {
    const fn next_tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    fn oldest_entry_index(&self) -> Option<usize> {
        let mut oldest_idx: Option<usize> = None;
        let mut oldest_tick = u64::MAX;
        for (idx, entry) in self.entries.iter().enumerate() {
            if oldest_idx.is_none() || entry.last_used < oldest_tick {
                oldest_idx = Some(idx);
                oldest_tick = entry.last_used;
            }
        }
        oldest_idx
    }

    fn ensure_entry_index(&mut self, handle: MarkdownStreamHandle, tick: u64) -> Option<usize> {
        if let Some(existing_idx) = self.entries.iter().position(|entry| entry.handle == handle) {
            return Some(existing_idx);
        }
        if self.entries.len() >= MAX_ACTIVE_DELTA_STREAMS
            && let Some(victim_idx) = self.oldest_entry_index()
            && let Some(slot) = self.entries.get_mut(victim_idx)
        {
            *slot = RegistryEntry {
                handle,
                session: StreamingMarkdownSession::new(),
                last_used: tick,
            };
            return Some(victim_idx);
        }
        self.entries.push(RegistryEntry {
            handle,
            session: StreamingMarkdownSession::new(),
            last_used: tick,
        });
        self.entries.len().checked_sub(1)
    }

    fn with_session_view<R>(
        &mut self,
        handle: MarkdownStreamHandle,
        markdown: &str,
        f: impl FnOnce(&StreamingMarkdownDeltaView<'_>) -> R,
    ) -> R {
        let tick = self.next_tick();
        if let Some(idx) = self.ensure_entry_index(handle, tick)
            && let Some(entry) = self.entries.get_mut(idx)
        {
            entry.last_used = tick;
            let view = entry.session.advance_view(markdown);
            return f(&view);
        }
        let mut fallback = StreamingMarkdownSession::new();
        let view = fallback.advance_view(markdown);
        f(&view)
    }

    fn dispose(&mut self, handle: MarkdownStreamHandle) -> bool {
        if let Some(idx) = self.entries.iter().position(|entry| entry.handle == handle) {
            let removed = self.entries.swap_remove(idx);
            tracing::trace!(
                stream_id = removed.handle.raw(),
                committed_total = removed.session.committed_total(),
                "Disposed streaming markdown delta session"
            );
            return true;
        }
        false
    }

    fn reset(&mut self, handle: MarkdownStreamHandle) -> bool {
        if let Some(entry) = self.entries.iter_mut().find(|entry| entry.handle == handle) {
            entry.session.reset();
            return true;
        }
        false
    }
}

thread_local! {
    static STREAMING_DELTA_REGISTRY: RefCell<StreamingMarkdownRegistry> =
        RefCell::new(StreamingMarkdownRegistry::default());
}

/// Evaluates `f` on a zero-clone [`StreamingMarkdownDeltaView`] for the per-thread stream session
/// identified by `handle`.
pub fn with_streaming_markdown_delta<R>(
    handle: MarkdownStreamHandle,
    markdown: &str,
    f: impl FnOnce(&StreamingMarkdownDeltaView<'_>) -> R,
) -> R {
    STREAMING_DELTA_REGISTRY.with(|cell| match cell.try_borrow_mut() {
        Ok(mut registry) => registry.with_session_view(handle, markdown, f),
        Err(borrow_err) => {
            tracing::trace!(
                error = %borrow_err,
                stream_id = handle.raw(),
                "re-entrant with_streaming_markdown_delta fallback"
            );
            let mut fallback = StreamingMarkdownSession::new();
            let view = fallback.advance_view(markdown);
            f(&view)
        }
    })
}

fn serialize_delta_view_json(
    view: &StreamingMarkdownDeltaView<'_>,
) -> Result<String, serde_json::Error> {
    serde_json::to_string(view)
}

fn delta_view_to_owned(view: &StreamingMarkdownDeltaView<'_>) -> StreamingMarkdownDelta {
    view.to_owned_delta()
}

/// Advances the per-thread stream session identified by `handle` and returns an owned
/// [`StreamingMarkdownDelta`].
#[must_use]
pub fn parse_markdown_streaming_delta(
    handle: MarkdownStreamHandle,
    markdown: &str,
) -> StreamingMarkdownDelta {
    with_streaming_markdown_delta(handle, markdown, delta_view_to_owned)
}

/// Advances the per-thread stream session identified by `handle` and serializes the resulting
/// [`StreamingMarkdownDeltaView`] directly to JSON without cloning AST blocks.
///
/// # Errors
/// Returns [`serde_json::Error`] if JSON serialization fails.
pub fn serialize_markdown_streaming_delta(
    handle: MarkdownStreamHandle,
    markdown: &str,
) -> Result<String, serde_json::Error> {
    with_streaming_markdown_delta(handle, markdown, serialize_delta_view_json)
}

/// Advances the stream session identified by raw `stream_id` and serializes its delta to JSON.
///
/// When `stream_id == 0`, logs a warning and returns a stateless `reset: true` full-block delta
/// without allocating a registry slot.
///
/// # Errors
/// Returns [`serde_json::Error`] if JSON serialization fails.
pub fn serialize_markdown_streaming_delta_raw(
    stream_id: u32,
    markdown: &str,
) -> Result<String, serde_json::Error> {
    if let Some(handle) = MarkdownStreamHandle::new(stream_id) {
        serialize_markdown_streaming_delta(handle, markdown)
    } else {
        tracing::warn!(
            stream_id,
            "Received invalid stream_id 0 in streaming markdown delta; emitting stateless reset delta"
        );
        let mut stateless = StreamingMarkdownSession::new();
        stateless.advance_delta_json(markdown)
    }
}

/// Disposes and frees the per-thread streaming Markdown session identified by `handle`.
///
/// Returns `true` if a live session existed and was removed.
#[must_use]
pub fn dispose_markdown_stream(handle: MarkdownStreamHandle) -> bool {
    STREAMING_DELTA_REGISTRY.with(|cell| match cell.try_borrow_mut() {
        Ok(mut registry) => registry.dispose(handle),
        Err(borrow_err) => {
            tracing::warn!(
                error = %borrow_err,
                stream_id = handle.raw(),
                "skipping streaming markdown delta dispose during re-entrant borrow"
            );
            false
        }
    })
}

/// Disposes the per-thread streaming Markdown session identified by raw `stream_id`.
///
/// Returns `false` when `stream_id == 0` or no active session exists.
#[must_use]
pub fn dispose_markdown_stream_raw(stream_id: u32) -> bool {
    match MarkdownStreamHandle::new(stream_id) {
        Some(handle) => dispose_markdown_stream(handle),
        None => false,
    }
}

/// Resets an active per-thread streaming Markdown session identified by `handle` in place.
///
/// Returns `true` if the session existed and was reset.
#[must_use]
pub fn reset_markdown_stream(handle: MarkdownStreamHandle) -> bool {
    STREAMING_DELTA_REGISTRY.with(|cell| match cell.try_borrow_mut() {
        Ok(mut registry) => registry.reset(handle),
        Err(borrow_err) => {
            tracing::warn!(
                error = %borrow_err,
                stream_id = handle.raw(),
                "skipping streaming markdown delta reset during re-entrant borrow"
            );
            false
        }
    })
}

#[cfg(test)]
pub(crate) fn clear_streaming_delta_registry_for_tests() {
    STREAMING_DELTA_REGISTRY.with(|cell| match cell.try_borrow_mut() {
        Ok(mut registry) => {
            registry.entries.clear();
            registry.clock = 0;
        }
        Err(err) => {
            tracing::trace!(
                error = %err,
                "skipping test delta registry clear during re-entrant borrow"
            );
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ffi::{
            flm_ffi_dispose_markdown_stream, flm_ffi_last_markdown_json_ptr,
            flm_ffi_parse_markdown_streaming_delta,
        },
        math::{parse_markdown_enriched, parse_markdown_streaming_enriched},
    };

    #[test]
    fn test_streaming_delta_monotonic_equivalence_and_bounded_payload_size() {
        let mut session = StreamingMarkdownSession::new();
        let mut accumulated_source = String::new();
        let mut committed_blocks: Vec<MdBlock> = Vec::new();
        let mut prev_committed_total = 0usize;
        let mut tick_idx = 0usize;
        let mut late_tail_delta_bytes = Vec::new();

        for block_idx in 0..36_usize {
            let chunk = match block_idx % 4 {
                0 => format!("Paragraph {block_idx} with inline math $x^2 + {block_idx}$.\n\n"),
                1 => format!("$$\n\\frac{{{block_idx} + 1}}{{2}}\n$$\n\n"),
                2 => format!(
                    "```rust\npub fn step_{block_idx}(v: usize) -> usize {{ v + {block_idx} }}\n```\n\n"
                ),
                _ => format!("## Section {block_idx}\n\nSummary line {block_idx}.\n\n"),
            };
            let split = chunk.floor_char_boundary(chunk.len().div_euclid(2));
            let halves = <[&str; 2]>::from(chunk.split_at(split));

            for piece in halves {
                accumulated_source.push_str(piece);
                let delta_json = session
                    .advance_delta_json(&accumulated_source)
                    .expect("serialize streaming delta");
                let delta: StreamingMarkdownDelta =
                    serde_json::from_str(&delta_json).expect("deserialize streaming delta");

                if tick_idx == 0 {
                    assert!(delta.reset, "first tick must signal reset");
                } else {
                    assert!(
                        !delta.reset,
                        "monotonic tick {tick_idx} must not emit reset"
                    );
                    assert!(
                        delta.committed_total >= prev_committed_total,
                        "committed_total must be monotonically non-decreasing"
                    );
                    assert_eq!(
                        delta.committed_total,
                        prev_committed_total + delta.new_committed_blocks.len(),
                        "new_committed_blocks must equal exact increment since previous tick"
                    );
                }

                assert!(
                    delta.apply_committed(&mut committed_blocks),
                    "delta must apply cleanly to accumulated committed blocks"
                );
                assert_eq!(committed_blocks.len(), delta.committed_total);

                let reconstructed = delta.materialize_document(&committed_blocks);
                let expected = parse_markdown_streaming_enriched(&accumulated_source);
                assert_eq!(
                    reconstructed, expected,
                    "reconstructed delta document must match full streaming parse at tick {tick_idx}"
                );

                if delta.committed_total >= 30 && delta.new_committed_blocks.is_empty() {
                    late_tail_delta_bytes.push(delta_json.len());
                }

                prev_committed_total = delta.committed_total;
                tick_idx += 1;
            }
        }

        let full_doc = parse_markdown_enriched(&accumulated_source);
        let full_json_len = serde_json::to_string(&full_doc)
            .expect("serialize full doc")
            .len();
        assert!(
            !late_tail_delta_bytes.is_empty(),
            "expected late non-committing streaming ticks to measure delta size"
        );
        for payload_len in late_tail_delta_bytes {
            assert!(
                payload_len * 4 < full_json_len,
                "late delta payload ({payload_len} B) must be < 25% of full document JSON ({full_json_len} B)"
            );
        }

        // Duplicate tick with identical input must not re-parse tail or re-emit committed blocks.
        crate::stream::STREAM_FULL_PARSE_COUNT.with(|count| count.set(0));
        let unchanged = session.advance(&accumulated_source);
        assert!(!unchanged.reset);
        assert_eq!(unchanged.new_committed_blocks.len(), 0);
        assert_eq!(unchanged.committed_total, prev_committed_total);
        assert_eq!(
            crate::stream::STREAM_FULL_PARSE_COUNT.with(std::cell::Cell::get),
            0,
            "unchanged tick must reuse cached tail with zero parses"
        );
    }

    #[test]
    fn test_streaming_delta_resets_cleanly_on_shrink_divergence_and_empty() {
        let mut session = StreamingMarkdownSession::new();
        let mut committed = Vec::new();

        let initial = "# Title\n\nFirst paragraph.\n\nSecond paragraph.\n\nTail";
        let d0 = session.advance(initial);
        assert!(d0.reset);
        assert_eq!(d0.committed_total, 3);
        assert!(d0.apply_committed(&mut committed));
        assert_eq!(
            d0.materialize_document(&committed),
            parse_markdown_streaming_enriched(initial)
        );

        // Shrink input (rewind) -> must emit reset: true with matching full state.
        let shrunk = "# Title\n\nFirst paragraph.\n\nRewound";
        let d_shrunk = session.advance(shrunk);
        assert!(d_shrunk.reset, "shrunk prefix must emit reset");
        assert_eq!(d_shrunk.committed_total, 2);
        assert_eq!(d_shrunk.new_committed_blocks.len(), 2);
        assert!(d_shrunk.apply_committed(&mut committed));
        assert_eq!(
            d_shrunk.materialize_document(&committed),
            parse_markdown_streaming_enriched(shrunk)
        );

        // Diverge earlier committed block -> must emit reset: true.
        let diverged = "# Edited Title\n\nFirst paragraph.\n\nRewound";
        let d_diverged = session.advance(diverged);
        assert!(d_diverged.reset, "diverged prefix must emit reset");
        assert!(d_diverged.apply_committed(&mut committed));
        assert_eq!(
            d_diverged.materialize_document(&committed),
            parse_markdown_streaming_enriched(diverged)
        );

        // Shrink all the way to empty -> reset: true, 0 committed, 0 tail.
        let d_empty = session.advance("");
        assert!(d_empty.reset);
        assert!(d_empty.is_empty());
        assert!(d_empty.apply_committed(&mut committed));
        assert_eq!(committed.len(), 0);

        // Repeated empty tick is idempotent without reset.
        let d_empty_again = session.advance("");
        assert!(!d_empty_again.reset);
        assert!(d_empty_again.is_empty());

        // Subsequent monotonic text from empty extends cleanly.
        let next_msg = "Fresh block.\n\nNext tail";
        let d_fresh = session.advance(next_msg);
        assert!(!d_fresh.reset);
        assert_eq!(d_fresh.committed_total, 1);
        assert!(d_fresh.apply_committed(&mut committed));
        assert_eq!(
            d_fresh.materialize_document(&committed),
            parse_markdown_streaming_enriched(next_msg)
        );

        // Explicit session.reset() forces next emission to set reset: true.
        session.reset();
        assert!(!session.has_emitted());
        let d_after_reset = session.advance(next_msg);
        assert!(d_after_reset.reset);
        assert!(d_after_reset.apply_committed(&mut committed));
        assert_eq!(
            d_after_reset.materialize_document(&committed),
            parse_markdown_streaming_enriched(next_msg)
        );
    }

    #[test]
    fn test_streaming_delta_handles_retroactive_link_ref_definition_across_boundary() {
        let mut session = StreamingMarkdownSession::new();
        let mut committed = Vec::new();

        let p1 = "Read the [Guide][g] first.\n\nMiddle paragraph.\n\n[g]";
        let d1 = session.advance(p1);
        assert!(d1.reset);
        assert_eq!(d1.committed_total, 2);
        assert!(d1.apply_committed(&mut committed));

        // Complete `]:` across the chunk boundary (`]` was at end of `p1`, `:` starts `delta`).
        let p2 = format!("{p1}: https://example.com/guide\n");
        let d2 = session.advance(&p2);
        assert!(
            d2.reset,
            "retroactive link ref definition must trigger cohesive reset delta"
        );
        assert_eq!(d2.committed_total, 0);
        assert_eq!(d2.new_committed_blocks.len(), 0);
        assert!(d2.apply_committed(&mut committed));
        assert_eq!(
            d2.materialize_document(&committed),
            parse_markdown_enriched(&p2)
        );

        // Monotonic extension after fallback stays cohesive without dropping links.
        let p3 = format!("{p2}\nTrailing paragraph.\n");
        let d3 = session.advance(&p3);
        assert!(!d3.reset);
        assert_eq!(d3.committed_total, 0);
        assert!(d3.apply_committed(&mut committed));
        assert_eq!(
            d3.materialize_document(&committed),
            parse_markdown_enriched(&p3)
        );
    }

    #[test]
    fn test_handle_registry_isolation_lru_eviction_invalid_zero_and_cffi() {
        const CFFI_STREAM_ID: u32 = 9001;
        clear_streaming_delta_registry_for_tests();
        assert!(MarkdownStreamHandle::new(INVALID_STREAM_HANDLE_RAW).is_none());
        assert!(!dispose_markdown_stream_raw(INVALID_STREAM_HANDLE_RAW));

        let stateless_json =
            serialize_markdown_streaming_delta_raw(INVALID_STREAM_HANDLE_RAW, "One\n\nTwo")
                .expect("serialize stateless delta");
        let stateless: StreamingMarkdownDelta =
            serde_json::from_str(&stateless_json).expect("deserialize stateless delta");
        assert!(stateless.reset);
        assert_eq!(stateless.committed_total, 1);

        let handle_a = MarkdownStreamHandle::new(101).expect("non-zero handle A");
        let handle_b = MarkdownStreamHandle::new(202).expect("non-zero handle B");

        let a1 = parse_markdown_streaming_delta(handle_a, "Alpha 1.\n\nAlpha tail");
        let b1 = parse_markdown_streaming_delta(handle_b, "Beta 1.\n\nBeta tail");
        assert!(a1.reset);
        assert!(b1.reset);

        let a2 = parse_markdown_streaming_delta(handle_a, "Alpha 1.\n\nAlpha tail.\n\nAlpha 3");
        let b2 = parse_markdown_streaming_delta(handle_b, "Beta 1.\n\nBeta tail more");
        assert!(!a2.reset);
        assert_eq!(a2.committed_total, 2);
        assert_eq!(a2.new_committed_blocks.len(), 1);
        assert!(!b2.reset);
        assert_eq!(b2.committed_total, 1);
        assert_eq!(b2.new_committed_blocks.len(), 0);

        assert!(reset_markdown_stream(handle_b));
        let b3 = parse_markdown_streaming_delta(handle_b, "Beta 1.\n\nBeta tail more");
        assert!(b3.reset);

        assert!(dispose_markdown_stream(handle_a));
        assert!(!dispose_markdown_stream(handle_a));

        // Verify LRU eviction past MAX_ACTIVE_DELTA_STREAMS keeps evicted handle self-healing.
        let first_evictable = MarkdownStreamHandle::new(1000).expect("non-zero handle");
        let e0 = parse_markdown_streaming_delta(first_evictable, "Evict 0.\n\nTail");
        assert!(e0.reset);
        for offset in 1..=(MAX_ACTIVE_DELTA_STREAMS + 4) {
            let raw = u32::try_from(1000 + offset).expect("handle fits u32");
            let h = MarkdownStreamHandle::new(raw).expect("non-zero handle");
            let step = parse_markdown_streaming_delta(h, "Filler.\n\nTail");
            assert!(step.reset);
        }
        let e1 = parse_markdown_streaming_delta(first_evictable, "Evict 0.\n\nTail extended");
        assert!(
            e1.reset,
            "evicted handle must self-heal by emitting reset: true on reuse"
        );

        // Verify C-FFI entrypoints round-trip StreamingMarkdownDelta JSON and dispose cleanly.
        let step1 = "FFI Heading\n\nFirst para.\n\nDraft";
        // SAFETY: `step1.as_ptr()` is valid UTF-8 for `step1.len()` bytes.
        let len1 = unsafe {
            flm_ffi_parse_markdown_streaming_delta(CFFI_STREAM_ID, step1.as_ptr(), step1.len())
        };
        assert!(len1 > 0);
        let ptr1 = flm_ffi_last_markdown_json_ptr();
        // SAFETY: `ptr1` points to `len1` UTF-8 bytes in TLS on this thread.
        let slice1 = unsafe { std::slice::from_raw_parts(ptr1, len1) };
        let ffi_d1: StreamingMarkdownDelta =
            serde_json::from_slice(slice1).expect("deserialize C-FFI delta 1");
        assert!(ffi_d1.reset);
        assert_eq!(ffi_d1.committed_total, 2);

        let step2 = "FFI Heading\n\nFirst para.\n\nDraft complete.\n\nTail";
        // SAFETY: `step2.as_ptr()` is valid UTF-8 for `step2.len()` bytes.
        let len2 = unsafe {
            flm_ffi_parse_markdown_streaming_delta(CFFI_STREAM_ID, step2.as_ptr(), step2.len())
        };
        assert!(len2 > 0);
        let ptr2 = flm_ffi_last_markdown_json_ptr();
        // SAFETY: `ptr2` points to `len2` UTF-8 bytes in TLS on this thread.
        let slice2 = unsafe { std::slice::from_raw_parts(ptr2, len2) };
        let ffi_d2: StreamingMarkdownDelta =
            serde_json::from_slice(slice2).expect("deserialize C-FFI delta 2");
        assert!(!ffi_d2.reset);
        assert_eq!(ffi_d2.committed_total, 3);
        assert_eq!(ffi_d2.new_committed_blocks.len(), 1);

        assert_eq!(flm_ffi_dispose_markdown_stream(CFFI_STREAM_ID), 1);
        assert_eq!(flm_ffi_dispose_markdown_stream(CFFI_STREAM_ID), 0);
    }
}
