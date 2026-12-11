// verification-level: V5
#![cfg(test)]
//! End-to-end verification for `L177.C.1` and `L178.D.1`:
//! 1. `StreamCoalescer` multi-byte UTF-8 split-chunk safety across mid-turn events,
//! 2. `WireTurnEvent` sub-second millisecond telemetry semantics,
//! 3. Embedded server `AppServeBackendAdapter` non-deadlocking `block_in_place` / `block_on_bg_runtime`
//!    and zero-steady-state-allocation `encode_into` chunk token IDs,
//! 4. Incremental `parse_markdown_streaming_ast_json` parity & `MemoryTrimReport.target_slot_pool_bytes`,
//! 5. Multi-thread C-ABI per-thread slot isolation, pre-write non-null pointers, and heap pointer stability.

use std::{
    sync::{
        Arc, Barrier, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_chat::{
    ChatEvent,
    types::{FinishReason, TurnStats, Usage},
};
use flm_ffi::{
    StreamCoalescer, WireTurnEvent,
    api::{
        app::init_app,
        conversation::create_conversation,
        dto::{AppConfig, SlashCommandOutcome},
        embedded_server::{AppServeBackendAdapter, MountedModelMetadata},
        markdown::{parse_markdown_ast_json, parse_markdown_streaming_ast_json},
    },
    flm_ffi_clean_text_for_speech, flm_ffi_dispatch_key_action, flm_ffi_export_state_bundle_bytes,
    flm_ffi_last_cleaned_speech_ptr, flm_ffi_last_deeplink_ptr, flm_ffi_last_domain_rpc_ptr,
    flm_ffi_last_hardware_probe_ptr, flm_ffi_last_key_action_ptr, flm_ffi_last_ssh_vault_ptr,
    flm_ffi_last_state_bundle_bytes_ptr, flm_ffi_last_vad_metrics_ptr, flm_ffi_parse_deeplink,
    flm_ffi_slash_dispatch, flm_ffi_vad_process_pcm16, flm_ffi_vad_reset,
    on_android_trim_memory_report, reset_app,
};
use flm_serve::backend::{
    ChatTemplateStyle, InferenceBackend as ServeInferenceBackend, ModelDescriptor, Tokenizer,
    flm_tokenizer::{BpeTokenizer, DecodeOptions, EncodeOptions, EncodeScratch},
};

static APP_STATE_TEST_LOCK: Mutex<()> = Mutex::new(());

const CRAB_LEAD_TWO_BYTES: &[u8] = &[0xF0, 0x9F];
const CRAB_BYTE_THREE: &[u8] = &[0xA6];
const CRAB_LAST_AND_KANJI_LEAD: &[u8] = &[0x80, b' ', 0xE6];
const KANJI_TAIL_AND_BANG: &[u8] = &[0x97, 0xA5, b'!'];
const ANDROID_TRIM_UI_HIDDEN: i32 = 20;
const MOCK_MAX_CONTEXT_TOKENS: u32 = 8192;

#[test]
fn test_l177_c1_stream_coalescer_preserves_split_multibyte_utf8_across_mid_turn_events() {
    let mut coalescer = StreamCoalescer::new();
    let mut collected = String::new();
    let mut saw_live_phase = false;
    let mut saw_progress = false;
    let mut saw_btw = false;

    for ev in coalescer.ingest_delta_bytes(b"Hello ") {
        if let ChatEvent::Delta { text } = ev {
            collected.push_str(&text);
        }
    }
    assert_eq!(coalescer.ingest_delta_bytes(CRAB_LEAD_TWO_BYTES).len(), 0);

    let phase_ev = ChatEvent::LivePhaseChanged(flm_chat::LivePhaseSnapshot::from_phase(
        "edge0-8b".to_owned(),
        flm_chat::LiveInferencePhase::DecodingTokens {
            generated_tokens: 4,
            tokens_per_sec: 48.0,
        },
    ));
    let mid_batch_1 = coalescer.handle_event(phase_ev, false);
    assert_eq!(mid_batch_1.len(), 2);
    for ev in mid_batch_1 {
        match ev {
            ChatEvent::Delta { text } => collected.push_str(&text),
            ChatEvent::LivePhaseChanged(_) => saw_live_phase = true,
            other => panic!("unexpected event in mid_batch_1: {other:?}"),
        }
    }
    assert_eq!(collected, "Hello ");
    assert!(saw_live_phase);

    assert_eq!(coalescer.ingest_delta_bytes(CRAB_BYTE_THREE).len(), 0);

    let progress_ev = ChatEvent::from(flm_chat::OperationProgress::new(
        flm_chat::OperationKind::Prefill,
        128,
        256,
        flm_chat::OperationStage::Transferring,
    ));
    for ev in coalescer.handle_event(progress_ev, false) {
        match ev {
            ChatEvent::Delta { text } => collected.push_str(&text),
            ChatEvent::OperationProgress { .. } => saw_progress = true,
            other => panic!("unexpected event in progress batch: {other:?}"),
        }
    }
    assert!(saw_progress);

    for ev in coalescer.ingest_delta_bytes(CRAB_LAST_AND_KANJI_LEAD) {
        if let ChatEvent::Delta { text } = ev {
            collected.push_str(&text);
        }
    }

    let btw_ev = ChatEvent::BtwStreamDelta {
        seq: 1,
        text: "side-note".to_owned(),
    };
    for ev in coalescer.handle_event(btw_ev, false) {
        match ev {
            ChatEvent::Delta { text } => collected.push_str(&text),
            ChatEvent::BtwStreamDelta { .. } => saw_btw = true,
            other => panic!("unexpected event in btw batch: {other:?}"),
        }
    }
    assert!(saw_btw);

    for ev in coalescer.ingest_delta_bytes(KANJI_TAIL_AND_BANG) {
        if let ChatEvent::Delta { text } = ev {
            collected.push_str(&text);
        }
    }

    let done_ev = ChatEvent::Done {
        reason: FinishReason::Stop,
        usage: Usage {
            prompt_tokens: 8,
            completion_tokens: 4,
            total_tokens: 12,
        },
        stats: TurnStats {
            ttft_ms: 15.0,
            decode_tok_s: 60.0,
            total_duration_ms: 42.7,
            tool_call_count: 0,
            tokens_generated: 4,
            prompt_tokens: 8,
        },
    };
    for ev in coalescer.handle_event(done_ev, false) {
        if let ChatEvent::Delta { text } = ev {
            collected.push_str(&text);
        }
    }

    assert!(!collected.contains('\u{FFFD}'));
    assert_eq!(collected, "Hello 🦀 日!");
}

#[test]
fn test_l177_c1_wire_turn_event_subsecond_millisecond_telemetry_semantics() {
    let cases = [
        (0.0_f32, 0_u64),
        (29.0_f32, 29_u64),
        (42.2_f32, 42_u64),
        (42.7_f32, 43_u64),
        (999.6_f32, 1_000_u64),
    ];
    for (duration_ms_f32, expected_u64) in cases {
        let done = ChatEvent::Done {
            reason: FinishReason::Stop,
            usage: Usage {
                prompt_tokens: 12,
                completion_tokens: 24,
                total_tokens: 36,
            },
            stats: TurnStats {
                ttft_ms: 14.5,
                decode_tok_s: 52.0,
                total_duration_ms: duration_ms_f32,
                tool_call_count: 1,
                tokens_generated: 24,
                prompt_tokens: 12,
            },
        };
        let wire = WireTurnEvent::from_chat_event(&done);
        assert_eq!(
            wire.duration_ms,
            Some(expected_u64),
            "total_duration_ms={duration_ms_f32} must map to {expected_u64} ms"
        );
    }

    let telemetry = ChatEvent::InferenceTelemetry(flm_chat::InferenceTelemetryEvent {
        backend_label: "local".to_owned(),
        prompt_tokens: 64,
        generated_tokens: 32,
        prefill_tokens_per_sec: 512.0,
        decode_tokens_per_sec: 81.5,
        time_to_first_token_ms: 18.5,
        ms_per_token: 12.25,
        ram_used_bytes: 1_048_576,
        vram_used_bytes: 2_097_152,
        expert_cache_hit_rate: Some(0.9),
    });
    let wire_tel = WireTurnEvent::from_chat_event(&telemetry);
    let ttft = wire_tel.ttft_ms.expect("ttft_ms populated");
    let itl = wire_tel
        .inter_token_latency_ms
        .expect("inter_token_latency_ms populated");
    let tps = wire_tel
        .tokens_per_second
        .expect("tokens_per_second populated");
    assert!((ttft - 18.5).abs() < 1e-3, "got ttft={ttft}");
    assert!((itl - 12.25).abs() < 1e-3, "got itl={itl}");
    assert!((tps - 81.5).abs() < 1e-3, "got tps={tps}");
}

#[derive(Debug)]
struct CountingScratchTokenizer {
    inner: BpeTokenizer,
    encode_into_calls: AtomicUsize,
    allocating_encode_calls: AtomicUsize,
    realloc_count_after_warmup: AtomicUsize,
}

impl CountingScratchTokenizer {
    fn new() -> Self {
        Self {
            inner: BpeTokenizer::dummy(),
            encode_into_calls: AtomicUsize::new(0),
            allocating_encode_calls: AtomicUsize::new(0),
            realloc_count_after_warmup: AtomicUsize::new(0),
        }
    }
}

impl Tokenizer for CountingScratchTokenizer {
    fn encode_into(
        &self,
        text: &str,
        options: EncodeOptions,
        scratch: &mut EncodeScratch,
        out: &mut Vec<u32>,
    ) -> flm_common::Result<()> {
        let call_idx = self.encode_into_calls.fetch_add(1, Ordering::Relaxed);
        let cap_before = out.capacity();
        self.inner.encode_into(text, options, scratch, out)?;
        if out.is_empty() {
            out.push(42);
        }
        if call_idx > 0 && cap_before > 0 && out.capacity() != cap_before {
            self.realloc_count_after_warmup
                .fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    fn decode_into(
        &self,
        ids: &[u32],
        options: DecodeOptions,
        out: &mut Vec<u8>,
    ) -> flm_common::Result<()> {
        self.inner.decode_into(ids, options, out)
    }

    fn encode(&self, text: &str, add_special: bool) -> flm_common::Result<Vec<u32>> {
        self.allocating_encode_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.encode(text, add_special)
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.inner.eos_token_id()
    }

    fn bos_token_id(&self) -> Option<u32> {
        self.inner.bos_token_id()
    }
}

#[derive(Debug)]
struct ChannelStreamHandle {
    rx: tokio::sync::mpsc::Receiver<flm_agent::TokenEvent>,
}

impl flm_agent::GenerationHandle for ChannelStreamHandle {
    fn next_event(&mut self) -> flm_agent::NextEventFuture<'_> {
        Box::pin(async move { self.rx.recv().await })
    }

    fn abort(&mut self) {
        self.rx.close();
    }
}

#[derive(Debug)]
struct AsyncSpawningBackend {
    caps: flm_agent::BackendCaps,
}

impl AsyncSpawningBackend {
    fn new() -> Self {
        Self {
            caps: flm_agent::BackendCaps {
                supports_reasoning: true,
                supports_tools: false,
                max_context_length: flm_agent::TokenCount::new(MOCK_MAX_CONTEXT_TOKENS),
                execution_path: flm_agent::ExecutionPath::CpuReference,
            },
        }
    }
}

impl flm_agent::InferenceBackend for AsyncSpawningBackend {
    fn caps(&self) -> &flm_agent::BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: flm_agent::GenerateRequest) -> flm_agent::GenerateFuture<'_> {
        Box::pin(async move {
            let (tx, rx) = tokio::sync::mpsc::channel(2);
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(4)).await;
                let events = [
                    flm_agent::TokenEvent::Reasoning("plan ".to_owned()),
                    flm_agent::TokenEvent::Reasoning("carefully".to_owned()),
                    flm_agent::TokenEvent::Content("answer ".to_owned()),
                    flm_agent::TokenEvent::Content("ok".to_owned()),
                    flm_agent::TokenEvent::Finish,
                ];
                for ev in events {
                    if tx.send(ev).await.is_err() {
                        break;
                    }
                }
            });
            let handle: Box<dyn flm_agent::GenerationHandle> = Box::new(ChannelStreamHandle { rx });
            Ok(handle)
        })
    }
}

#[test]
fn test_l177_c1_embedded_server_multithread_and_current_thread_no_deadlock_and_zero_alloc_tokens() {
    let tok = Arc::new(CountingScratchTokenizer::new());
    let tok_cloned = Arc::clone(&tok);
    let tok_dyn: Arc<dyn Tokenizer> = tok_cloned;
    let adapter = Arc::new(AppServeBackendAdapter::new(
        Arc::new(AsyncSpawningBackend::new()),
        "edge0-8b".to_owned(),
        MountedModelMetadata {
            chat_template_style: Some(ChatTemplateStyle::ChatMl),
            model_descriptor: ModelDescriptor::unknown(),
            tokenizer: Some(tok_dyn),
        },
    ));

    // 1. 2-worker MultiThread runtime under 8 concurrent streams (deadlocks without block_in_place).
    let mt_rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("build 2-worker multi-thread runtime");
    mt_rt.block_on(async {
        let mut joins = Vec::new();
        for idx in 0..8_usize {
            let ad = Arc::clone(&adapter);
            joins.push(tokio::spawn(async move {
                let mut seen_tokens = Vec::new();
                let out = ad
                    .generate_stream(
                        &format!("prompt {idx}"),
                        None,
                        Some(16),
                        Some(7),
                        true,
                        &mut |piece, tok_id| {
                            seen_tokens.push((piece.to_owned(), tok_id));
                            Ok(true)
                        },
                    )
                    .expect("multi-thread generate_stream must succeed");
                assert_eq!(out, "<think>plan carefully</think>answer ok");
                assert_ne!(seen_tokens.len(), 0);
            }));
        }
        for join in joins {
            tokio::time::timeout(Duration::from_secs(5), join)
                .await
                .expect("8 concurrent streams on 2-worker runtime must not deadlock")
                .expect("stream task must not panic");
        }
    });

    // 2. CurrentThread runtime (`block_on_bg_runtime` relay path) + steady-state zero-realloc check.
    let ct_rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build current-thread runtime");
    let mut warmup_tok_ids = Vec::new();
    ct_rt.block_on(async {
        let mut pieces = String::new();
        let full = adapter
            .generate_stream(
                "current-thread warmup",
                None,
                Some(16),
                Some(11),
                true,
                &mut |piece, tok_id| {
                    warmup_tok_ids.push(tok_id);
                    pieces.push_str(piece);
                    Ok(true)
                },
            )
            .expect("current-thread warmup generate_stream must succeed");
        assert_eq!(full, "<think>plan carefully</think>answer ok");
        assert_eq!(pieces, full);
        assert_eq!(warmup_tok_ids.len(), 6);
    });

    tok.realloc_count_after_warmup.store(0, Ordering::SeqCst);
    for round in 0..10_usize {
        ct_rt.block_on(async {
            let mut step_idx = 0_usize;
            let out = adapter
                .generate_stream(
                    &format!("steady-state {round}"),
                    None,
                    Some(16),
                    Some(11),
                    true,
                    &mut |piece_ref, tok_id| {
                        assert_ne!(piece_ref, "");
                        assert_eq!(tok_id, warmup_tok_ids[step_idx]);
                        step_idx += 1;
                        Ok(true)
                    },
                )
                .expect("steady-state current-thread generate_stream must succeed");
            assert_eq!(out, "<think>plan carefully</think>answer ok");
            assert_eq!(step_idx, warmup_tok_ids.len());
        });
    }

    assert_eq!(
        tok.allocating_encode_calls.load(Ordering::Relaxed),
        0,
        "resolve_chunk_token_id must never call allocating Tokenizer::encode"
    );
    assert_eq!(
        tok.encode_into_calls.load(Ordering::Relaxed),
        76,
        "19 streams * 4 chunks = 76 encode_into calls"
    );
    assert_eq!(
        tok.realloc_count_after_warmup.load(Ordering::Relaxed),
        0,
        "reusable thread-local token_buf must not reallocate across 40 steady-state chunks"
    );
}

#[test]
fn test_l177_c1_streaming_markdown_ffi_json_and_trim_report_pool_bytes() {
    let reset_json = parse_markdown_streaming_ast_json(String::new());
    let reset_doc: flm_markdown::MdDocument =
        serde_json::from_str(&reset_json).expect("empty streaming json");
    assert!(reset_doc.is_empty());

    let mut accumulated = String::new();
    let mut final_stream_json = String::new();
    for idx in 0..40_usize {
        let para = match idx % 3 {
            0 => format!("Section {idx} with inline LaTeX $x^2 + y_{{{idx}}}$ text.\n\n"),
            1 => format!("$$\n\\int_0^1 x^{{{idx}}}\\,dx\n$$\n\n"),
            _ => format!("```rust\npub fn compute_{idx}() -> usize {{ {idx} }}\n```\n\n"),
        };
        accumulated.push_str(&para);
        final_stream_json = parse_markdown_streaming_ast_json(accumulated.clone());
    }
    let full_json = parse_markdown_ast_json(accumulated);
    let streamed_doc: flm_markdown::MdDocument =
        serde_json::from_str(&final_stream_json).expect("deserialize streamed MdDocument");
    let full_doc: flm_markdown::MdDocument =
        serde_json::from_str(&full_json).expect("deserialize full MdDocument");
    assert_eq!(streamed_doc, full_doc);

    let app_guard = APP_STATE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_app();
    let mut progress_rx = flm_chat::models::subscribe_operation_progress();
    let report = on_android_trim_memory_report(ANDROID_TRIM_UI_HIDDEN).expect("trim memory report");
    assert_eq!(report.target_slot_pool_bytes, 0);
    assert!(report.active_generation_preserved);

    let mut observed_total_bytes = None;
    while let Ok(progress) = progress_rx.try_recv() {
        if matches!(
            progress.stage,
            flm_chat::OperationStage::MemoryTrimmed { .. }
        ) {
            observed_total_bytes = Some(progress.total);
            break;
        }
    }
    drop(app_guard);
    assert_eq!(observed_total_bytes, Some(report.target_slot_pool_bytes));
}

#[cfg(test)]
mod c_abi_slot_isolation {
    use super::*;

    const C_ABI_ISOLATION_THREADS: usize = 6;
    const C_ABI_ISOLATION_ROUNDS: usize = 6;
    const VAD_SAMPLE_RATE_HZ: u32 = 16_000;
    const VAD_FRAME_MS: u32 = 20;
    const VAD_SAMPLES_PER_FRAME: usize = 320;
    const VAD_HALF_PERIOD_SAMPLES: usize = 16;
    const VAD_TONE_AMPLITUDE: i16 = 16_000;

    fn read_c_bytes_checked<'a>(
        ptr: *const u8,
        len: usize,
        label: &str,
        errors: &mut Vec<String>,
    ) -> Option<&'a [u8]> {
        if ptr.is_null() {
            errors.push(format!("{label}: C-ABI buffer pointer was null"));
            return None;
        }
        // SAFETY: Caller guarantees non-null `ptr` points to `len` valid bytes owned by this thread's slot.
        Some(unsafe { std::slice::from_raw_parts(ptr, len) })
    }

    fn read_c_utf8_checked<'a>(
        ptr: *const u8,
        len: usize,
        label: &str,
        errors: &mut Vec<String>,
    ) -> Option<&'a str> {
        let bytes = read_c_bytes_checked(ptr, len, label, errors)?;
        match std::str::from_utf8(bytes) {
            Ok(s) => Some(s),
            Err(err) => {
                errors.push(format!("{label}: invalid UTF-8 in C-ABI text slot: {err}"));
                None
            }
        }
    }

    fn call_clean_speech_ffi(input: &str) -> usize {
        // SAFETY: `input` pointer and length are valid UTF-8 for the duration of the C-ABI call.
        unsafe { flm_ffi_clean_text_for_speech(input.as_ptr(), input.len()) }
    }

    fn call_parse_deeplink_ffi(uri: &str) -> usize {
        // SAFETY: `uri` pointer and length are valid UTF-8 for the duration of the C-ABI call.
        unsafe { flm_ffi_parse_deeplink(uri.as_ptr(), uri.len()) }
    }

    fn call_vad_process_ffi(pcm: &[u8], tts_active: u8) -> usize {
        // SAFETY: `pcm` pointer and length are valid for the duration of the C-ABI call.
        unsafe {
            flm_ffi_vad_process_pcm16(
                pcm.as_ptr(),
                pcm.len(),
                VAD_SAMPLE_RATE_HZ,
                VAD_FRAME_MS,
                tts_active,
            )
        }
    }

    fn call_slash_dispatch_ffi(payload: &str) -> isize {
        // SAFETY: `payload` pointer and length are valid UTF-8 for the duration of the C-ABI call.
        unsafe { flm_ffi_slash_dispatch(payload.as_ptr(), payload.len()) }
    }

    fn call_key_action_ffi(action: &str) -> isize {
        // SAFETY: `action` pointer and length are valid UTF-8 for the duration of the C-ABI call.
        unsafe { flm_ffi_dispatch_key_action(action.as_ptr(), action.len()) }
    }

    fn build_speech_band_pcm16_frame() -> Vec<u8> {
        let mut bytes = Vec::with_capacity(VAD_SAMPLES_PER_FRAME * 2);
        let full_period = VAD_HALF_PERIOD_SAMPLES * 2;
        for sample_idx in 0..VAD_SAMPLES_PER_FRAME {
            let phase_high = (sample_idx % full_period) < VAD_HALF_PERIOD_SAMPLES;
            let sample = if phase_high {
                VAD_TONE_AMPLITUDE
            } else {
                -VAD_TONE_AMPLITUDE
            };
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        bytes
    }

    fn check_fresh_thread_pointers_non_null(tid_idx: usize, errors: &mut Vec<String>) {
        let text_ptrs = [
            ("cleaned_speech", flm_ffi_last_cleaned_speech_ptr()),
            ("deeplink", flm_ffi_last_deeplink_ptr()),
            ("vad_metrics", flm_ffi_last_vad_metrics_ptr()),
            ("key_action", flm_ffi_last_key_action_ptr()),
            ("domain_rpc", flm_ffi_last_domain_rpc_ptr()),
            ("hardware_probe", flm_ffi_last_hardware_probe_ptr()),
            ("ssh_vault", flm_ffi_last_ssh_vault_ptr()),
        ];
        for (name, ptr) in text_ptrs {
            let label = format!("tid={tid_idx} fresh {name}");
            if let Some(s) = read_c_utf8_checked(ptr, 0, &label, errors)
                && !s.is_empty()
            {
                errors.push(format!("{label}: expected empty string, got {s:?}"));
            }
        }
        let bundle_label = format!("tid={tid_idx} fresh state_bundle_bytes");
        if let Some(b) = read_c_bytes_checked(
            flm_ffi_last_state_bundle_bytes_ptr(),
            0,
            &bundle_label,
            errors,
        ) && !b.is_empty()
        {
            errors.push(format!("{bundle_label}: expected empty slice"));
        }
    }

    #[derive(serde::Serialize)]
    struct SlashRpcWireReq<'a> {
        conv_id: &'a str,
        command: String,
    }

    #[derive(Debug, serde::Deserialize)]
    struct DeeplinkInnerWire {
        kind: String,
        line: Option<u64>,
    }

    #[derive(Debug, serde::Deserialize)]
    struct DeeplinkResultWire {
        ok: bool,
        deeplink: Option<DeeplinkInnerWire>,
    }

    struct WorkerSlotContext<'a> {
        tid_idx: usize,
        conv_id: &'a str,
        tone_pcm: &'a [u8],
        silence_pcm: &'a [u8],
        barrier: &'a Barrier,
    }

    fn format_slash_req(conv_id: &str, command: String) -> String {
        match serde_json::to_string(&SlashRpcWireReq { conv_id, command }) {
            Ok(s) => s,
            Err(err) => format!(r#"{{"error":"{err}"}}"#),
        }
    }

    struct AnchorSnapshots {
        speech: (*const u8, usize),
        deeplink: (*const u8, usize),
        vad: (*const u8, usize),
        rpc: (*const u8, usize),
        key: (*const u8, usize),
        bundle: (*const u8, usize),
    }

    fn check_anchor_snapshots(anchors: &AnchorSnapshots, errors: &mut Vec<String>) {
        if flm_ffi_last_cleaned_speech_ptr() != anchors.speech.0 {
            errors.push("anchor speech ptr changed across peer inserts".to_owned());
        } else if let Some(s) =
            read_c_utf8_checked(anchors.speech.0, anchors.speech.1, "anchor speech", errors)
            && s != "Anchor thread zero speech"
        {
            errors.push(format!("anchor speech mismatch: got {s:?}"));
        }

        if flm_ffi_last_deeplink_ptr() != anchors.deeplink.0 {
            errors.push("anchor deeplink ptr changed across peer inserts".to_owned());
        } else if let Some(s) = read_c_utf8_checked(
            anchors.deeplink.0,
            anchors.deeplink.1,
            "anchor deeplink",
            errors,
        ) {
            match serde_json::from_str::<DeeplinkResultWire>(s) {
                Ok(dl) => {
                    if !dl.ok || dl.deeplink.and_then(|d| d.line) != Some(77) {
                        errors.push(format!("anchor deeplink unexpected payload: {s}"));
                    }
                }
                Err(err) => errors.push(format!("anchor deeplink JSON error: {err} ({s:?})")),
            }
        }

        if flm_ffi_last_vad_metrics_ptr() != anchors.vad.0 {
            errors.push("anchor vad ptr changed across peer inserts".to_owned());
        } else if let Some(s) =
            read_c_utf8_checked(anchors.vad.0, anchors.vad.1, "anchor vad", errors)
        {
            match serde_json::from_str::<flm_chat::vad::VadFrameMetrics>(s) {
                Ok(vad) => {
                    if vad.rms_db <= -15.0 {
                        errors.push(format!("anchor vad rms_db too low: {}", vad.rms_db));
                    }
                }
                Err(err) => errors.push(format!("anchor vad JSON error: {err} ({s:?})")),
            }
        }

        if flm_ffi_last_domain_rpc_ptr() != anchors.rpc.0 {
            errors.push("anchor domain_rpc ptr changed across peer inserts".to_owned());
        } else if let Some(s) =
            read_c_utf8_checked(anchors.rpc.0, anchors.rpc.1, "anchor rpc", errors)
        {
            match serde_json::from_str::<SlashCommandOutcome>(s) {
                Ok(SlashCommandOutcome::Branched { branch_name, .. })
                    if branch_name == "anchor-branch-0" => {}
                Ok(other) => errors.push(format!("anchor rpc unexpected outcome: {other:?}")),
                Err(err) => errors.push(format!("anchor rpc JSON error: {err} ({s:?})")),
            }
        }

        if flm_ffi_last_key_action_ptr() != anchors.key.0 {
            errors.push("anchor key_action ptr changed across peer inserts".to_owned());
        } else if let Some(s) =
            read_c_utf8_checked(anchors.key.0, anchors.key.1, "anchor key", errors)
            && !s.contains("unknown_anchor_action_0")
        {
            errors.push(format!("anchor key mismatch: got {s:?}"));
        }

        if flm_ffi_last_state_bundle_bytes_ptr() != anchors.bundle.0 {
            errors.push("anchor state_bundle ptr changed across peer inserts".to_owned());
        } else if let Some(b) =
            read_c_bytes_checked(anchors.bundle.0, anchors.bundle.1, "anchor bundle", errors)
            && b.is_empty()
        {
            errors.push("anchor state bundle bytes unexpectedly empty".to_owned());
        }
    }

    fn verify_anchor_pointer_stability_across_peer_inserts(
        ctx: &WorkerSlotContext<'_>,
        errors: &mut Vec<String>,
    ) {
        let anchors = if ctx.tid_idx == 0 {
            let speech_len =
                call_clean_speech_ffi("<think>anchor</think>Anchor thread zero speech");
            let speech = (flm_ffi_last_cleaned_speech_ptr(), speech_len);

            let dl_len = call_parse_deeplink_ffi("flm://open?file=/workspace/anchor_0.rs&line=77");
            let deeplink = (flm_ffi_last_deeplink_ptr(), dl_len);

            let vad_len = call_vad_process_ffi(ctx.tone_pcm, 0);
            let vad = (flm_ffi_last_vad_metrics_ptr(), vad_len);

            let slash_req = format_slash_req(ctx.conv_id, "/branch anchor-branch-0".to_owned());
            let rpc_raw = call_slash_dispatch_ffi(&slash_req);
            let rpc_len = match usize::try_from(rpc_raw) {
                Ok(len) => len,
                Err(err) => {
                    errors.push(format!("anchor slash_dispatch failed ({rpc_raw}): {err}"));
                    0
                }
            };
            let rpc = (flm_ffi_last_domain_rpc_ptr(), rpc_len);

            let key_neg = call_key_action_ffi("unknown_anchor_action_0");
            let key_len = if key_neg < 0 {
                usize::try_from(-key_neg).unwrap_or_else(|err| {
                    errors.push(format!("anchor key_len conversion failed: {err}"));
                    0
                })
            } else {
                errors.push(format!(
                    "expected negative key_action error len, got {key_neg}"
                ));
                0
            };
            let key = (flm_ffi_last_key_action_ptr(), key_len);

            let bundle_raw = flm_ffi_export_state_bundle_bytes(0, 0, 0, 0);
            let bundle_len = match usize::try_from(bundle_raw) {
                Ok(len) if len > 0 => len,
                other => {
                    errors.push(format!(
                        "anchor export_state_bundle_bytes failed: {bundle_raw} ({other:?})"
                    ));
                    0
                }
            };
            let bundle = (flm_ffi_last_state_bundle_bytes_ptr(), bundle_len);

            Some(AnchorSnapshots {
                speech,
                deeplink,
                vad,
                rpc,
                key,
                bundle,
            })
        } else {
            None
        };

        ctx.barrier.wait();

        if ctx.tid_idx > 0 {
            let peer_speech = format!("<think>peer</think>Peer insert {}", ctx.tid_idx);
            if call_clean_speech_ffi(&peer_speech) == 0 {
                errors.push(format!("peer {} clean_speech returned 0", ctx.tid_idx));
            }
            let peer_uri = format!(
                "flm://open?file=/workspace/peer_{}.rs&line={}",
                ctx.tid_idx, ctx.tid_idx
            );
            if call_parse_deeplink_ffi(&peer_uri) == 0 {
                errors.push(format!("peer {} parse_deeplink returned 0", ctx.tid_idx));
            }
            if call_vad_process_ffi(ctx.silence_pcm, 1) == 0 {
                errors.push(format!("peer {} vad_process returned 0", ctx.tid_idx));
            }
            let slash_req =
                format_slash_req(ctx.conv_id, format!("/branch peer-insert-{}", ctx.tid_idx));
            if call_slash_dispatch_ffi(&slash_req) <= 0 {
                errors.push(format!("peer {} slash_dispatch failed", ctx.tid_idx));
            }
            if call_key_action_ffi(&format!("unknown_peer_action_{}", ctx.tid_idx)) >= 0 {
                errors.push(format!(
                    "peer {} unknown key action unexpectedly succeeded",
                    ctx.tid_idx
                ));
            }
            if flm_ffi_export_state_bundle_bytes(0, 0, 0, 0) <= 0 {
                errors.push(format!(
                    "peer {} export_state_bundle_bytes failed",
                    ctx.tid_idx
                ));
            }
        }

        ctx.barrier.wait();

        if let Some(ref anchors) = anchors {
            check_anchor_snapshots(anchors, errors);
        }

        ctx.barrier.wait();
    }

    fn run_barrier_isolation_round(
        ctx: &WorkerSlotContext<'_>,
        round: usize,
        errors: &mut Vec<String>,
    ) {
        let tag = format!("tid={} round={round}", ctx.tid_idx);
        let expected_speech = format!("Thread {} round {round} clean speech", ctx.tid_idx);
        let raw_speech = format!(
            "<think>secret-{}-{round}</think>{expected_speech}",
            ctx.tid_idx
        );
        let speech_len = call_clean_speech_ffi(&raw_speech);
        let speech_ptr = flm_ffi_last_cleaned_speech_ptr();

        let expected_line = (ctx.tid_idx + 1) * 100 + round;
        let uri = format!(
            "flm://open?file=/workspace/t_{}_r_{round}.rs&line={expected_line}",
            ctx.tid_idx
        );
        let dl_len = call_parse_deeplink_ffi(&uri);
        let dl_ptr = flm_ffi_last_deeplink_ptr();

        let vad_len = if ctx.tid_idx.is_multiple_of(2) {
            call_vad_process_ffi(ctx.tone_pcm, 0)
        } else {
            flm_ffi_vad_reset();
            call_vad_process_ffi(ctx.silence_pcm, 1)
        };
        let vad_ptr = flm_ffi_last_vad_metrics_ptr();

        let expected_branch = format!("br-t{}-r{round}", ctx.tid_idx);
        let slash_req = format_slash_req(ctx.conv_id, format!("/branch {expected_branch}"));
        let rpc_raw = call_slash_dispatch_ffi(&slash_req);
        let rpc_len = match usize::try_from(rpc_raw) {
            Ok(len) => len,
            Err(err) => {
                errors.push(format!("{tag}: slash_dispatch failed ({rpc_raw}): {err}"));
                0
            }
        };
        let rpc_ptr = flm_ffi_last_domain_rpc_ptr();

        let action_marker = format!("unmapped_action_t{}_r{round}", ctx.tid_idx);
        let key_neg = call_key_action_ffi(&action_marker);
        let key_len = if key_neg < 0 {
            usize::try_from(-key_neg).unwrap_or_else(|err| {
                errors.push(format!("{tag}: key_len conversion failed: {err}"));
                0
            })
        } else {
            errors.push(format!("{tag}: expected negative key_neg, got {key_neg}"));
            0
        };
        let key_ptr = flm_ffi_last_key_action_ptr();

        let bundle_raw = flm_ffi_export_state_bundle_bytes(0, 0, 0, 0);
        let bundle_len = match usize::try_from(bundle_raw) {
            Ok(len) if len > 0 => len,
            other => {
                errors.push(format!(
                    "{tag}: state bundle export failed: {bundle_raw} ({other:?})"
                ));
                0
            }
        };
        let bundle_ptr = flm_ffi_last_state_bundle_bytes_ptr();

        ctx.barrier.wait();

        if flm_ffi_last_cleaned_speech_ptr() != speech_ptr {
            errors.push(format!("{tag}: cleaned_speech ptr changed across barrier"));
        } else if let Some(s) = read_c_utf8_checked(speech_ptr, speech_len, &tag, errors)
            && s != expected_speech
        {
            errors.push(format!(
                "{tag}: speech mismatch: expected {expected_speech:?}, got {s:?}"
            ));
        }

        if flm_ffi_last_deeplink_ptr() != dl_ptr {
            errors.push(format!("{tag}: deeplink ptr changed across barrier"));
        } else if let Some(s) = read_c_utf8_checked(dl_ptr, dl_len, &tag, errors) {
            match serde_json::from_str::<DeeplinkResultWire>(s) {
                Ok(dl_parsed) => {
                    let expected_u64 = match u64::try_from(expected_line) {
                        Ok(v) => Some(v),
                        Err(err) => {
                            errors.push(format!("{tag}: line u64 conversion failed: {err}"));
                            None
                        }
                    };
                    match dl_parsed.deeplink {
                        Some(inner)
                            if dl_parsed.ok
                                && inner.kind == "open"
                                && inner.line == expected_u64 => {}
                        other => errors.push(format!("{tag}: deeplink mismatch: {other:?}")),
                    }
                }
                Err(err) => errors.push(format!("{tag}: deeplink JSON error: {err} ({s:?})")),
            }
        }

        if flm_ffi_last_vad_metrics_ptr() != vad_ptr {
            errors.push(format!("{tag}: vad_metrics ptr changed across barrier"));
        } else if let Some(s) = read_c_utf8_checked(vad_ptr, vad_len, &tag, errors) {
            match serde_json::from_str::<flm_chat::vad::VadFrameMetrics>(s) {
                Ok(vad_metrics) => {
                    if ctx.tid_idx.is_multiple_of(2) {
                        if vad_metrics.rms_db <= -15.0 || !vad_metrics.has_speech_band_activity {
                            errors.push(format!(
                                "{tag}: tone VAD unexpected: rms_db={} band={}",
                                vad_metrics.rms_db, vad_metrics.has_speech_band_activity
                            ));
                        }
                    } else if vad_metrics.rms_db >= -80.0 || vad_metrics.is_speech {
                        errors.push(format!(
                            "{tag}: silence VAD unexpected: rms_db={} is_speech={}",
                            vad_metrics.rms_db, vad_metrics.is_speech
                        ));
                    }
                }
                Err(err) => errors.push(format!("{tag}: vad JSON error: {err} ({s:?})")),
            }
        }

        if flm_ffi_last_domain_rpc_ptr() != rpc_ptr {
            errors.push(format!("{tag}: domain_rpc ptr changed across barrier"));
        } else if let Some(s) = read_c_utf8_checked(rpc_ptr, rpc_len, &tag, errors) {
            match serde_json::from_str::<SlashCommandOutcome>(s) {
                Ok(SlashCommandOutcome::Branched { branch_name, .. })
                    if branch_name == expected_branch => {}
                Ok(other) => errors.push(format!(
                    "{tag}: expected Branched({expected_branch}), got {other:?}"
                )),
                Err(err) => errors.push(format!("{tag}: rpc JSON error: {err} ({s:?})")),
            }
        }

        if flm_ffi_last_key_action_ptr() != key_ptr {
            errors.push(format!("{tag}: key_action ptr changed across barrier"));
        } else if let Some(s) = read_c_utf8_checked(key_ptr, key_len, &tag, errors)
            && !s.contains(&action_marker)
        {
            errors.push(format!(
                "{tag}: key_action mismatch: expected {action_marker:?} in {s:?}"
            ));
        }

        if flm_ffi_last_state_bundle_bytes_ptr() != bundle_ptr {
            errors.push(format!("{tag}: state_bundle ptr changed across barrier"));
        } else if let Some(b) = read_c_bytes_checked(bundle_ptr, bundle_len, &tag, errors)
            && b.is_empty()
        {
            errors.push(format!("{tag}: state_bundle bytes unexpectedly empty"));
        }

        ctx.barrier.wait();
    }

    #[test]
    fn test_l178_d1_multithread_c_abi_thread_slot_isolation_and_ptr_stability() {
        let app_guard = APP_STATE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        reset_app();

        let temp_dir = tempfile::tempdir().expect("create temp store dir");
        let bg_rt = flm_ffi::state::bg_runtime().expect("shared multi-thread FFI bg_runtime");
        let conv_ids: Vec<String> = bg_rt.block_on(async {
            init_app(AppConfig {
                store_dir: temp_dir.path().to_string_lossy().into_owned(),
                models_dir: None,
                max_conversations: Some(64),
                snapshot_interval_turns: Some(5),
                default_preset: Some("assistant".to_owned()),
                max_turn_tokens: Some(2048),
                max_attachment_bytes: Some(1_048_576),
                auto_title: Some(false),
            })
            .await
            .expect("init_app for multi-thread C-ABI test");
            let mut ids = Vec::with_capacity(C_ABI_ISOLATION_THREADS);
            for _ in 0..C_ABI_ISOLATION_THREADS {
                ids.push(
                    create_conversation("assistant".to_owned())
                        .await
                        .expect("create_conversation"),
                );
            }
            ids
        });

        let tone_pcm = Arc::new(build_speech_band_pcm16_frame());
        let silence_pcm = Arc::new(vec![0_u8; VAD_SAMPLES_PER_FRAME * 2]);
        let barrier = Arc::new(Barrier::new(C_ABI_ISOLATION_THREADS));

        let mut handles = Vec::with_capacity(C_ABI_ISOLATION_THREADS);
        for (tid_idx, conv_id) in conv_ids.into_iter().enumerate() {
            let tone_ref = Arc::clone(&tone_pcm);
            let silence_ref = Arc::clone(&silence_pcm);
            let barrier_ref = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || -> Vec<String> {
                let mut errors = Vec::new();
                check_fresh_thread_pointers_non_null(tid_idx, &mut errors);
                barrier_ref.wait();

                let ctx = WorkerSlotContext {
                    tid_idx,
                    conv_id: &conv_id,
                    tone_pcm: &tone_ref,
                    silence_pcm: &silence_ref,
                    barrier: &barrier_ref,
                };
                verify_anchor_pointer_stability_across_peer_inserts(&ctx, &mut errors);
                for round in 0..C_ABI_ISOLATION_ROUNDS {
                    run_barrier_isolation_round(&ctx, round, &mut errors);
                }
                errors
            }));
        }

        let mut all_errors = Vec::new();
        for handle in handles {
            let thread_errors = handle
                .join()
                .expect("C-ABI isolation worker thread must not panic");
            all_errors.extend(thread_errors);
        }

        reset_app();
        drop(app_guard);

        assert!(
            all_errors.is_empty(),
            "C-ABI multi-thread slot isolation failures ({} total):\n{}",
            all_errors.len(),
            all_errors.join("\n")
        );
    }
}
