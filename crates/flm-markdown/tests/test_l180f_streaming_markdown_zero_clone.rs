// verification-level: V5
//! Acceptance tests for `L180.F` Group 4 (`flm-markdown`):
//! Verifies that `StreamingMarkdown` (`snapshot_view`, `push_delta`, `committed_since`,
//! `committed_text_since`, `with_streaming_markdown_view`, and `flm_ffi_parse_markdown_streaming_ast`)
//! eliminates per-tick `self.committed.clone()` copies and scales in $O(\Delta)$ across 256+
//! streaming token ticks under a `CountingAllocator` (`#[global_allocator]`).
#![cfg(test)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

use flm_markdown::{
    MdDocument, StreamingMarkdown, StreamingMarkdownView, flm_ffi_last_markdown_json_ptr,
    flm_ffi_parse_markdown_streaming_ast, parse, with_streaming_markdown_view,
};

struct CountingAllocator;

// SAFETY: forwards every allocation and deallocation directly to `System` while tracking thread-local byte/call totals.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.with(|c| c.set(c.get().saturating_add(1)));
        ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
        // SAFETY: `layout` forwarded unchanged to `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `(ptr, layout)` forwarded unchanged to `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

thread_local! {
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

fn allocated_bytes() -> usize {
    ALLOC_BYTES.with(Cell::get)
}

fn allocated_calls() -> usize {
    ALLOC_CALLS.with(Cell::get)
}

const STREAMING_TICKS: usize = 256;

#[test]
fn test_streaming_markdown_256_ticks_zero_committed_clone_and_o_delta_scaling() {
    let mut stream = StreamingMarkdown::new();
    let mut full_source = String::new();
    let mut seen_blocks = 0_usize;
    let mut seen_bytes = 0_usize;

    let mut early_window_bytes = 0_usize;
    let mut late_window_bytes = 0_usize;

    for tick in 0..STREAMING_TICKS {
        let delta = if tick % 8 == 7 {
            format!(" block_{tick}.\n\nNext paragraph {tick}:")
        } else {
            format!(" tok_{tick}")
        };
        full_source.push_str(&delta);

        let committed_ptr_before = stream.committed().as_ptr();
        let before_bytes = allocated_bytes();

        let new_blocks_len = {
            let (new_blocks, new_text) = stream.push_delta(&delta);
            if !new_blocks.is_empty() {
                assert_ne!(new_text, "");
            }
            new_blocks.len()
        };
        assert_eq!(stream.committed_since(seen_blocks).len(), new_blocks_len);
        let since_text = stream.committed_text_since(seen_bytes);
        if new_blocks_len > 0 {
            assert_ne!(since_text, "");
        }
        seen_blocks = stream.committed().len();
        seen_bytes = stream.committed_text().len();

        let view = stream.snapshot_view();
        // Borrowed slice inside `StreamingMarkdownView` MUST point to the exact `self.committed` backing buffer (`0` clones!).
        assert_eq!(
            view.committed_blocks().as_ptr(),
            stream.committed().as_ptr(),
            "tick {tick}: snapshot_view() must borrow self.committed in place without cloning"
        );
        assert_eq!(
            view.block_count(),
            view.committed_blocks().len() + view.tail_blocks().len()
        );

        let tick_bytes = allocated_bytes().saturating_sub(before_bytes);
        if (16..48).contains(&tick) {
            early_window_bytes = early_window_bytes.saturating_add(tick_bytes);
        } else if (224..256).contains(&tick) {
            late_window_bytes = late_window_bytes.saturating_add(tick_bytes);
        }

        // Non-committing ticks must never reallocate `self.committed`!
        if new_blocks_len == 0 && !stream.committed().is_empty() {
            assert_eq!(committed_ptr_before, stream.committed().as_ptr());
        }
    }

    // Verify O(\Delta) bounded allocation across ticks: ticks 224..256 (with ~28 committed paragraphs)
    // must NOT scale O(N^2) with accumulated committed blocks!
    assert!(
        late_window_bytes <= early_window_bytes.saturating_mul(3).max(4096),
        "Per-tick allocations grew super-linearly with history (early_32_ticks={early_window_bytes} B, late_32_ticks={late_window_bytes} B) — indicates O(N) committed cloning!"
    );

    // Verify `committed_since` and `committed_text_since` perform 0 heap allocations!
    let calls_before = allocated_calls();
    let tail_committed = stream.committed_since(1);
    let tail_text = stream.committed_text_since(0);
    let zero_alloc_calls = allocated_calls().saturating_sub(calls_before);
    assert_eq!(
        zero_alloc_calls, 0,
        "Borrowed committed_since / committed_text_since must perform 0 heap allocations"
    );
    assert_ne!(tail_committed.len(), 0);
    assert_ne!(tail_text, "");

    // Verify JSON serialized by `&StreamingMarkdownView` equals `MdDocument` JSON bit-for-bit!
    let final_view = stream.snapshot_view();
    let view_json = serde_json::to_string(&final_view).expect("serialize StreamingMarkdownView");
    let expected_doc: MdDocument = parse(&full_source);
    let doc_json = serde_json::to_string(&expected_doc).expect("serialize MdDocument");
    assert_eq!(view_json, doc_json);

    // Verify `with_streaming_markdown_view` + `flm_ffi_parse_markdown_streaming_ast` parity!
    // SAFETY: `full_source.as_ptr()` is valid UTF-8 for `full_source.len()` bytes.
    let ffi_len =
        unsafe { flm_ffi_parse_markdown_streaming_ast(full_source.as_ptr(), full_source.len()) };
    assert!(ffi_len > 0);
    let ffi_ptr = flm_ffi_last_markdown_json_ptr();
    // SAFETY: `ffi_ptr` points to `ffi_len` bytes stored in current thread's `LAST_MARKDOWN_JSON`.
    let ffi_slice = unsafe { std::slice::from_raw_parts(ffi_ptr, ffi_len) };
    let ffi_doc: MdDocument = serde_json::from_slice(ffi_slice).expect("deserialize FFI JSON");
    let enriched_via_view = with_streaming_markdown_view(&full_source, view_to_owned_doc);
    assert_eq!(ffi_doc, enriched_via_view);

    assert_eq!(stream.finish(), expected_doc);
}

fn view_to_owned_doc(view: &StreamingMarkdownView<'_>) -> MdDocument {
    view.to_document()
}
