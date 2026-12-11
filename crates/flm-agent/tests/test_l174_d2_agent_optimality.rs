// verification-level: V5
//! Acceptance tests for `Track L174.D.2` Part B (`crates/flm-agent` optimality & correctness):
//! 1. Incremental $O(N)$ Ministral `[TOOL_CALLS][...]` array scanner chunk-split parity (nested
//!    arrays, escaped `"]"` inside strings, back-to-back calls) and borrow-first argument deltas.
//! 2. Concurrent multi-reader [`ObservationStore::load`] (`Arc<str>` + off-lock spill I/O & SHA-256
//!    verification + overwrite safety + integrity mismatch detection + TTL expiry eviction).
//! 3. [`MemoryStore`] pre-tokenized BM25 search, `< 50ms` new `.md` discovery, deleted `.md` pruning
//!    preserving programmatic in-memory entries, and off-lock [`MemoryEmbeddingProvider::embed`].
#![cfg(test)]

use std::{
    fs,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{self, Receiver, SyncSender},
    },
    time::{Duration, Instant},
};

use flm_agent::{
    config::SessionExecutionMode,
    observation::{ObservationError, ObservationStore, ObservationStoreConfig},
    parsing::parser::{
        ParserDialect, StreamEvent, StreamingToolParser, ToolSpec, coalesce_stream_events,
    },
    permission::Permission,
    provenance::Provenance,
    tools::{
        MemoryEmbeddingProvider, MemoryStore, MemoryValue, format_topic_markdown,
        memory_search::MemoryTopicFrontmatter,
    },
    types::{ConversationId, ToolCallId},
};

const EMBED_LOCK_PROBE_TIMEOUT: Duration = Duration::from_millis(250);
const FAST_VAULT_DISCOVERY_MAX: Duration = Duration::from_millis(50);
const SHORT_TTL_MS: u64 = 15;
const SHORT_TTL_WAIT: Duration = Duration::from_millis(35);
const CONCURRENT_READER_THREADS: usize = 8;
const CONCURRENT_READS_PER_THREAD: usize = 64;
const CATALOG_BUDGET_TOKENS: usize = 512;

fn collect_parser_events_by_chunk_size(
    dialect: ParserDialect,
    tools: Vec<ToolSpec>,
    input: &str,
    chunk_size: usize,
) -> Vec<StreamEvent> {
    let mut parser = StreamingToolParser::new()
        .with_dialect(dialect)
        .with_tools(tools);
    let mut raw_events = Vec::new();
    for chunk in input.as_bytes().chunks(chunk_size.max(1)) {
        raw_events.extend(parser.push_bytes(chunk));
    }
    raw_events.extend(parser.finish());
    coalesce_stream_events(raw_events)
}

#[test]
fn test_ministral_incremental_array_scanner_chunk_split_invariance_and_escapes() {
    let stream = concat!(
        "Preface text before tool call. ",
        "[TOOL_CALLS]  [\n",
        "  {\n",
        "    \"name\": \"eval_matrix\",\n",
        "    \"arguments\": {\n",
        "      \"nested\": [1, [2, 3], [{\"inner\": [4, 5]}]],\n",
        "      \"tricky_str\": \"escaped quote \\\" and bracket ] and pair \\\"]\\\" plus raw ]] inside string\",\n",
        "      \"backslash_tail\": \"ends with escaped slash \\\\\"\n",
        "    }\n",
        "  }\n",
        "] Trailing assistant summary after array [not a tool call]."
    );

    let full_events = collect_parser_events_by_chunk_size(
        ParserDialect::Ministral,
        Vec::new(),
        stream,
        stream.len(),
    );
    assert_eq!(
        full_events.len(),
        3,
        "expected Content + ToolCall + Content"
    );
    match full_events.get(1) {
        Some(StreamEvent::ToolCall(tc)) => {
            assert_eq!(tc.name.as_deref(), Some("eval_matrix"));
            assert!(tc.is_complete);
            let args = tc
                .parsed_arguments
                .as_ref()
                .expect("parsed_arguments must be populated");
            assert_eq!(
                args.get("nested"),
                Some(&serde_json::json!([1, [2, 3], [{"inner": [4, 5]}]]))
            );
            assert!(
                args.get("tricky_str")
                    .and_then(serde_json::Value::as_str)
                    .expect("tricky_str")
                    .contains("\"]\"")
            );
        }
        other => panic!("expected StreamEvent::ToolCall, got {other:?}"),
    }

    for chunk_size in [1, 2, 3, 5, 11, 29] {
        let split_events = collect_parser_events_by_chunk_size(
            ParserDialect::Ministral,
            Vec::new(),
            stream,
            chunk_size,
        );
        assert_eq!(
            split_events, full_events,
            "Ministral incremental scanner diverged at chunk_size={chunk_size}"
        );
    }
}

#[test]
fn test_borrow_first_streaming_arguments_prefix_buffering_and_reset_reuse() {
    let tools = vec![
        ToolSpec {
            name: "read".to_owned(),
            description: "Read short item".to_owned(),
            parameters: serde_json::json!({"type": "object"}),
        },
        ToolSpec {
            name: "read_file".to_owned(),
            description: "Read full file".to_owned(),
            parameters: serde_json::json!({"type": "object"}),
        },
    ];
    let payload = "<tool_call>{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/lib.rs\", \"line\": 42}}</tool_call>";

    let mut byte_parser = StreamingToolParser::new().with_tools(tools.clone());
    let mut reconstructed_from_deltas = String::new();
    let mut final_buffer = String::new();
    let mut raw_events = Vec::new();
    for &b in payload.as_bytes() {
        for ev in byte_parser.push_bytes(&[b]) {
            if let StreamEvent::ToolCall(ref tc) = ev {
                reconstructed_from_deltas.push_str(&tc.arguments_delta);
                final_buffer.clone_from(&tc.arguments_buffer);
            }
            raw_events.push(ev);
        }
    }
    for ev in byte_parser.finish() {
        if let StreamEvent::ToolCall(ref tc) = ev {
            reconstructed_from_deltas.push_str(&tc.arguments_delta);
            final_buffer.clone_from(&tc.arguments_buffer);
        }
        raw_events.push(ev);
    }
    assert_eq!(reconstructed_from_deltas, final_buffer);
    assert_eq!(final_buffer, "{\"path\": \"src/lib.rs\", \"line\": 42}");

    let full_events =
        collect_parser_events_by_chunk_size(ParserDialect::Standard, tools, payload, payload.len());
    assert_eq!(coalesce_stream_events(raw_events), full_events);

    // Verify `reset()` clears transient state cleanly for reuse on a second turn.
    byte_parser.reset();
    let mut reuse_events = byte_parser.push(payload);
    reuse_events.extend(byte_parser.finish());
    assert_eq!(coalesce_stream_events(reuse_events), full_events);
}

#[test]
fn test_observation_store_concurrent_arc_str_and_off_lock_spill_integrity_and_ttl() {
    let spill_dir = tempfile::tempdir().expect("create spill tempdir");

    // 1. Concurrent multi-reader RAM (`Arc<str>`) + persistent spill verification
    let ram_store = ObservationStore::in_memory();
    let spill_store = ObservationStore::new(ObservationStoreConfig {
        mode: SessionExecutionMode::Standard,
        spill_root: Some(spill_dir.path().to_path_buf()),
        max_entry_bytes: 64 * 1024,
        max_total_bytes: 256 * 1024,
        ttl_ms: 60_000,
    });

    let conv = ConversationId::new("conv_l174_d2");
    let call_a = ToolCallId::new("call_alpha");
    let call_b = ToolCallId::new("call_beta");
    let prov = Provenance::for_tool_execution(Permission::ReadLocal, None);

    let ram_body = "in-memory observation body ".repeat(32);
    let ram_ref = ram_store
        .record(&conv, &call_a, &ram_body, prov.clone())
        .expect("record RAM observation");

    // Overwrite same `(conv, call)` on spill store to verify off-lock `write_spill` does not unlink new file.
    let _initial_ref = spill_store
        .record(&conv, &call_b, "stale first spill payload", prov.clone())
        .expect("record initial spill");
    let updated_spill_body = "updated persistent spill payload ".repeat(24);
    let spill_ref = spill_store
        .record(&conv, &call_b, &updated_spill_body, prov.clone())
        .expect("overwrite spill on same key");

    std::thread::scope(|scope| {
        for _ in 0..CONCURRENT_READER_THREADS {
            let rs = ram_store.clone();
            let ss = spill_store.clone();
            let c = conv.clone();
            let rr = ram_ref.clone();
            let sr = spill_ref.clone();
            let expected_ram = ram_body.as_str();
            let expected_spill = updated_spill_body.as_str();
            scope.spawn(move || {
                for _ in 0..CONCURRENT_READS_PER_THREAD {
                    let loaded_ram = rs.load(&c, &rr).expect("concurrent RAM load");
                    assert_eq!(loaded_ram.text, expected_ram);
                    let loaded_spill = ss.load(&c, &sr).expect("concurrent spill load");
                    assert_eq!(loaded_spill.text, expected_spill);
                }
            });
        }
    });

    // 2. Corrupt spilled backing file on disk and verify SHA-256 `IntegrityMismatch`
    let mut corrupted_count = 0_usize;
    let mut stack = vec![spill_dir.path().to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).expect("read spill dir") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() {
                fs::write(&path, "tampered on-disk payload").expect("tamper spill file");
                corrupted_count += 1;
            }
        }
    }
    assert_eq!(corrupted_count, 1, "expected exactly one spilled file");
    let mismatch_err = spill_store
        .load(&conv, &spill_ref)
        .expect_err("tampered spill file must fail SHA-256 verification");
    assert!(
        matches!(mismatch_err, ObservationError::IntegrityMismatch { .. }),
        "expected IntegrityMismatch, got {mismatch_err:?}"
    );

    // 3. TTL expiry eviction transitions read check -> write eviction cleanly
    let ttl_store = ObservationStore::new(ObservationStoreConfig {
        mode: SessionExecutionMode::Standard,
        spill_root: Some(spill_dir.path().join("ttl_sub")),
        max_entry_bytes: 4096,
        max_total_bytes: 8192,
        ttl_ms: SHORT_TTL_MS,
    });
    let ttl_ref = ttl_store
        .record(&conv, &ToolCallId::new("call_ttl"), "ephemeral", prov)
        .expect("record short-ttl observation");
    std::thread::sleep(SHORT_TTL_WAIT);
    let expired_err = ttl_store
        .load(&conv, &ttl_ref)
        .expect_err("observation past TTL must return Expired");
    assert!(matches!(expired_err, ObservationError::Expired { .. }));
    assert_eq!(ttl_store.entry_count(), 0);
    assert_eq!(ttl_store.total_bytes(), 0);
}

#[test]
fn test_memory_store_sub_50ms_vault_discovery_and_deleted_md_pruning_preserves_programmatic() {
    let workspace = tempfile::tempdir().expect("create workspace tempdir");
    let vault_dir = workspace.path().join(".flm").join("memory");
    fs::create_dir_all(&vault_dir).expect("create .flm/memory");

    let alpha_md = format_topic_markdown(
        &MemoryTopicFrontmatter {
            description: "Alpha architecture notes".to_owned(),
            tags: vec!["arch".to_owned()],
            updated_at: None,
        },
        "Alpha initial vault content with uniquealphamarker.",
    );
    fs::write(vault_dir.join("alpha.md"), alpha_md).expect("write alpha.md");

    // Insert a programmatic in-memory entry (`relative_path == None`) BEFORE attaching vault_dir.
    let store = MemoryStore::new();
    store.put(
        "programmatic/session_flag",
        MemoryValue::Text("survivesvaultpruningmarker".to_owned()),
    );
    store.set_vault_dir(&vault_dir);

    assert_eq!(store.search("uniquealphamarker", 5).len(), 1);
    assert_eq!(store.search("survivesvaultpruningmarker", 5).len(), 1);

    // (a) Immediately (< 50ms, without sleeping past VAULT_SYNC_MIN_INTERVAL = 500ms) add beta.md
    let write_start = Instant::now();
    let beta_md = format_topic_markdown(
        &MemoryTopicFrontmatter {
            description: "Beta newly added topic".to_owned(),
            tags: vec!["fast-sync".to_owned()],
            updated_at: None,
        },
        "Beta immediate discovery uniquebetamarker.",
    );
    fs::write(vault_dir.join("beta.md"), beta_md).expect("write beta.md");
    let beta_hits = store.search("uniquebetamarker", 5);
    let elapsed = write_start.elapsed();
    assert!(
        elapsed < FAST_VAULT_DISCOVERY_MAX,
        "new .md discovery took {elapsed:?} (>= {FAST_VAULT_DISCOVERY_MAX:?})"
    );
    assert_eq!(beta_hits.first().map(|h| h.key.as_str()), Some("beta"));

    // (b) Delete `alpha.md` from `.flm/memory/` -> pruned from search, get, & catalog,
    // while programmatic `programmatic/session_flag` (`relative_path.is_none()`) is preserved!
    fs::remove_file(vault_dir.join("alpha.md")).expect("delete alpha.md");

    assert!(
        store.get("alpha").is_none(),
        "deleted alpha.md must be pruned from MemoryStore::get"
    );
    assert!(
        store.search("uniquealphamarker", 5).is_empty(),
        "deleted alpha.md must be pruned from MemoryStore::search"
    );
    let catalog_xml = store.render_capped_catalog_xml(CATALOG_BUDGET_TOKENS);
    assert!(
        !catalog_xml.contains("alpha"),
        "deleted alpha.md must be pruned from <memory_catalog>: {catalog_xml}"
    );
    assert_eq!(
        store.get("programmatic/session_flag"),
        Some(MemoryValue::Text("survivesvaultpruningmarker".to_owned()))
    );
    assert_eq!(store.search("survivesvaultpruningmarker", 5).len(), 1);
    assert!(
        catalog_xml.contains("programmatic/session_flag"),
        "programmatic entry must remain in <memory_catalog>: {catalog_xml}"
    );
}

struct GateInner {
    entered_tx: SyncSender<()>,
    released: AtomicBool,
    embed_calls: AtomicUsize,
}

#[derive(Clone)]
struct GateControlledEmbedder(Arc<GateInner>);

impl GateControlledEmbedder {
    fn new() -> (Self, Receiver<()>) {
        let (entered_tx, entered_rx) = mpsc::sync_channel(4);
        (
            Self(Arc::new(GateInner {
                entered_tx,
                released: AtomicBool::new(false),
                embed_calls: AtomicUsize::new(0),
            })),
            entered_rx,
        )
    }
}

impl MemoryEmbeddingProvider for GateControlledEmbedder {
    fn embed(&self, text: &str) -> Option<Vec<f32>> {
        self.0.embed_calls.fetch_add(1, Ordering::SeqCst);
        if text.contains("slow_embed_trigger_token") {
            self.0.entered_tx.send(()).expect("notify embed entry");
            let deadline = Instant::now() + EMBED_LOCK_PROBE_TIMEOUT;
            while !self.0.released.load(Ordering::Acquire) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        Some(vec![1.0, 0.0, 0.0])
    }
}

#[test]
fn test_memory_store_slow_embedding_provider_does_not_hold_topics_write_lock() {
    let workspace = tempfile::tempdir().expect("create workspace tempdir");
    let vault_dir = workspace.path().join(".flm").join("memory");
    fs::create_dir_all(&vault_dir).expect("create .flm/memory");

    let (gate, entered_rx) = GateControlledEmbedder::new();
    let store = MemoryStore::with_vault_dir(&vault_dir);
    store.set_embedding_provider(gate.clone());

    let slow_md = format_topic_markdown(
        &MemoryTopicFrontmatter {
            description: "Slow embedding topic".to_owned(),
            tags: Vec::new(),
            updated_at: None,
        },
        "Body containing slow_embed_trigger_token for off-lock test.",
    );
    fs::write(vault_dir.join("slow_topic.md"), slow_md).expect("write slow_topic.md");

    std::thread::scope(|scope| {
        let store_sync = store.clone();
        let sync_handle = scope.spawn(move || {
            store_sync.sync_vault_from_disk();
        });

        entered_rx
            .recv_timeout(EMBED_LOCK_PROBE_TIMEOUT)
            .expect("sync_vault_from_disk must enter SlowEmbeddingProvider::embed");

        // While `embed()` is paused on `sync_handle`, `remove` acquires `entries.write()` AND `topics.write()`.
        // If `sync_vault_from_disk` held `topics` read or write lock across `embed()`, this would block!
        let probe_start = Instant::now();
        let removed = store.remove("nonexistent_probe_key");
        let probe_elapsed = probe_start.elapsed();
        assert!(removed.is_none());

        gate.0.released.store(true, Ordering::Release);
        sync_handle.join().expect("join sync thread");

        assert!(
            probe_elapsed < Duration::from_millis(100),
            "topics write lock was blocked for {probe_elapsed:?} while embed() was running!"
        );
    });

    assert_eq!(store.search("slow_embed_trigger_token", 5).len(), 1);
    assert!(gate.0.embed_calls.load(Ordering::SeqCst) >= 1);
}
