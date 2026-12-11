// verification-level: V2
//! `L106.H.2`: Integration tests for drag-and-drop file disambiguation & `"""` multiline,
//! `flm ps` / `flm stop <model>`, and DEC Mode 2026 synchronized output (`\x1b[?2026h` ... `\x1b[?2026l`).
#![cfg(test)]

use std::{
    io::Cursor,
    sync::{Arc, Mutex},
};

use axum::{
    Json, Router,
    extract::State,
    routing::{get, post},
};
use flm_chat::{
    ChatApp, HeadlessNoopBackend, PresetId, app_mount::ChatConfig, interaction::SimulatedClock,
};
use flm_cli::{
    cmd::{
        PsModelEntry, PsResponse, build_user_input_with_dropped_media,
        extract_dropped_media_from_prompt, format_download_progress_redraw, format_ps_table,
        handle_slash_command, is_dropped_file_start, normalize_dropped_file_path,
        query_ps_endpoint_async, stop_model_endpoint_async, unwrap_triple_quoted_prompt,
        verify_media_magic_bytes,
    },
    repl_editor::{
        DEC_SYNC_OUTPUT_BEGIN, DEC_SYNC_OUTPUT_END, ExternalEditorRunner,
        InteractiveCliPromptSession, ReplEditor, ScriptedMemoryTerminalIo, TerminalInputEvent,
        format_composer_frame_redraw, format_synchronized_redraw,
    },
};
use flm_config::{KeyCodeName, KeyModifiers, KeybindingConfig, Keystroke};
use flm_get::types::HubDownloadProgress;

const PNG_MAGIC_SAMPLE: &[u8] = &[
    0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, b'I', b'H', b'D', b'R',
];
const JPEG_MAGIC_SAMPLE: &[u8] = &[0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F'];
const WEBP_MAGIC_SAMPLE: &[u8] = &[
    b'R', b'I', b'F', b'F', 0x24, 0x00, 0x00, 0x00, b'W', b'E', b'B', b'P', b'V', b'P', b'8', b' ',
];
const WAV_MAGIC_SAMPLE: &[u8] = &[
    b'R', b'I', b'F', b'F', 0x24, 0x00, 0x00, 0x00, b'W', b'A', b'V', b'E', b'f', b'm', b't', b' ',
];

#[tokio::test]
async fn test_drag_drop_escaped_png_disambiguation_and_multiline_chat() {
    let temp = tempfile::tempdir().expect("create tempdir");
    let store_dir = temp.path().join("store");
    let app = ChatApp::open(
        ChatConfig::new(&store_dir),
        Arc::new(HeadlessNoopBackend::new()),
    )
    .await
    .expect("open ChatApp");
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("create conversation");

    // Create `/tmp/test image (1).png` as well as a scoped file inside tempdir so both work deterministically.
    let exact_tmp_png = std::path::PathBuf::from("/tmp/test image (1).png");
    std::fs::write(&exact_tmp_png, PNG_MAGIC_SAMPLE).expect("write /tmp/test image (1).png");

    let pasted_line = r"/tmp/test\ image\ \(1\).png Tell me about this";

    // 1. Verify `is_dropped_file_start` recognizes the escaped path and `handle_slash_command` returns `false`
    // instead of failing with `Unknown slash command: /tmp/test`.
    assert!(
        is_dropped_file_start(pasted_line),
        "pasted drag-and-drop path with shell escapes must be detected as a dropped file start"
    );
    let was_handled_as_slash = handle_slash_command(&app, &conv_id, pasted_line).await;
    assert!(
        !was_handled_as_slash,
        "handle_slash_command must return false for dropped file paths starting with `/`"
    );

    // 2. Verify `extract_dropped_media_from_prompt` & `build_user_input_with_dropped_media` attach the PNG
    // magic-verified attachment and set the prompt to `"Tell me about this"`.
    let extracted = extract_dropped_media_from_prompt(pasted_line).expect("extract dropped media");
    assert_eq!(extracted.prompt_text, "Tell me about this");
    assert_eq!(extracted.attachments.len(), 1);
    let (att_ref, raw_bytes) = &extracted.attachments[0];
    assert_eq!(att_ref.mime_type, "image/png");
    assert_eq!(att_ref.size_bytes, PNG_MAGIC_SAMPLE.len() as u64);
    assert_eq!(att_ref.name, "test image (1).png");
    assert_eq!(raw_bytes.as_slice(), PNG_MAGIC_SAMPLE);
    assert_eq!(extracted.content_parts.len(), 1);
    assert!(matches!(
        extracted.content_parts[0],
        flm_tokenizer::ContentPart::Image(_)
    ));

    let (user_input, _) = build_user_input_with_dropped_media(&store_dir, pasted_line, None)
        .expect("build user input");
    assert_eq!(user_input.text, "Tell me about this");
    assert_eq!(user_input.attachments.len(), 1);
    assert_eq!(user_input.attachments[0].name, "test image (1).png");
    assert_eq!(user_input.attachments[0].mime_type, "image/png");

    // Clean up `/tmp/test image (1).png` if we created it.
    if let Err(err) = std::fs::remove_file(&exact_tmp_png) {
        tracing::debug!("cleanup /tmp/test image (1).png: {err}");
    }

    // 3. Also test JPEG, WebP, and Audio WAV magic verification and extraction.
    let jpeg_path = temp.path().join("photo [draft] '1'.jpg");
    let webp_path = temp.path().join("diagram (v2).webp");
    let wav_path = temp.path().join("voice clip (1).wav");
    std::fs::write(&jpeg_path, JPEG_MAGIC_SAMPLE).expect("write jpeg");
    std::fs::write(&webp_path, WEBP_MAGIC_SAMPLE).expect("write webp");
    std::fs::write(&wav_path, WAV_MAGIC_SAMPLE).expect("write wav");

    assert_eq!(
        verify_media_magic_bytes(JPEG_MAGIC_SAMPLE, &jpeg_path).expect("verify jpeg"),
        "image/jpeg"
    );
    assert_eq!(
        verify_media_magic_bytes(WEBP_MAGIC_SAMPLE, &webp_path).expect("verify webp"),
        "image/webp"
    );
    assert_eq!(
        verify_media_magic_bytes(WAV_MAGIC_SAMPLE, &wav_path).expect("verify wav"),
        "audio/wav"
    );

    let wav_escaped = wav_path
        .to_string_lossy()
        .replace(' ', r"\ ")
        .replace('(', r"\(")
        .replace(')', r"\)");
    assert_eq!(
        normalize_dropped_file_path(&wav_escaped),
        wav_path.to_string_lossy()
    );
    let wav_prompt = format!("{wav_escaped} Transcribe this recording");
    let (wav_input, _) = build_user_input_with_dropped_media(&store_dir, &wav_prompt, None)
        .expect("build wav input");
    assert_eq!(wav_input.text, "Transcribe this recording");
    assert_eq!(wav_input.attachments.len(), 1);
    assert_eq!(wav_input.attachments[0].mime_type, "audio/wav");

    // 4. Verify `"""..."""` multiline block support in both `ReplEditor::read_from` and `unwrap_triple_quoted_prompt`.
    let mut repl = ReplEditor::new(true, temp.path().join("history.txt"));
    let multiline_input = b"\"\"\"first line\nsecond line\nthird line\"\"\"\n";
    let mut reader = Cursor::new(&multiline_input[..]);
    let read_block = repl
        .read_from(&mut reader, "> ")
        .expect("read triple-quoted block")
        .expect("some submission");
    assert_eq!(
        unwrap_triple_quoted_prompt(&read_block),
        "first line\nsecond line\nthird line"
    );

    // 5. Verify `/save <preset>` session overlay persists in `ChatApp`.
    let saved = handle_slash_command(&app, &conv_id, "/save my-saved-preset").await;
    assert!(saved, "/save <preset> must be handled as a slash command");
    let presets = app.presets().read().await.list();
    assert!(
        presets.iter().any(|p| p.id.as_str() == "my-saved-preset"),
        "expected preset 'my-saved-preset' to be persisted by /save, got {presets:?}"
    );
}

#[derive(Clone)]
struct MockPsServerState {
    models: Arc<Mutex<Vec<PsModelEntry>>>,
    stop_requests: Arc<Mutex<Vec<(String, i64)>>>,
}

async fn handle_get_ps(State(state): State<MockPsServerState>) -> Json<PsResponse> {
    let models = match state.models.lock() {
        Ok(guard) => guard.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    };
    Json(PsResponse { models })
}

async fn handle_post_chat(
    State(state): State<MockPsServerState>,
    Json(payload): Json<serde_json::Value>,
) -> Json<serde_json::Value> {
    let model = payload
        .get("model")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .to_owned();
    let keep_alive = payload
        .get("keep_alive")
        .and_then(serde_json::Value::as_i64)
        .unwrap_or(-1);
    state
        .stop_requests
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push((model.clone(), keep_alive));
    if keep_alive == 0 {
        state
            .models
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|m| m.name != model);
    }
    Json(serde_json::json!({ "done": true }))
}

#[tokio::test]
async fn test_flm_ps_and_flm_stop_endpoints_and_table_rendering() {
    let initial_models = vec![PsModelEntry {
        name: "edge0-35b-a3b:q4".to_owned(),
        size: 20_000_000_000,
        size_vram: 17_000_000_000,
        cpu_percent: Some(15),
        gpu_percent: Some(85),
        expert_cache_slots: Some(48),
        expert_cache_capacity: Some(64),
        expert_cache_hit_pct: Some(94.6),
        context_length: Some(32768),
        until_secs: Some(295),
    }];
    let state = MockPsServerState {
        models: Arc::new(Mutex::new(initial_models)),
        stop_requests: Arc::new(Mutex::new(Vec::new())),
    };

    let app = Router::new()
        .route("/api/ps", get(handle_get_ps))
        .route("/api/chat", post(handle_post_chat))
        .with_state(state.clone());

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock ps server");
    let addr = listener.local_addr().expect("local_addr");
    let server_handle = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::debug!("mock ps server exited: {err}");
        }
    });
    let base_url = format!("http://{addr}");

    // 1. Query `GET /api/ps` and verify table rendering includes `% CPU / % GPU`, expert cache hit rate,
    // `CONTEXT`, and `UNTIL` countdown.
    let ps_resp = query_ps_endpoint_async(&base_url)
        .await
        .expect("query_ps_endpoint_async");
    assert_eq!(ps_resp.models.len(), 1);
    let table = format_ps_table(&ps_resp);
    assert!(table.contains("NAME"), "table missing NAME header: {table}");
    assert!(
        table.contains("PROCESSOR"),
        "table missing PROCESSOR header: {table}"
    );
    assert!(
        table.contains("EXPERT CACHE"),
        "table missing EXPERT CACHE header: {table}"
    );
    assert!(
        table.contains("15% CPU / 85% GPU"),
        "table missing CPU/GPU split: {table}"
    );
    assert!(
        table.contains("48/64 slots / 94.6% hit"),
        "table missing expert cache slots / hit rate: {table}"
    );
    assert!(
        table.contains("32768"),
        "table missing context length: {table}"
    );
    assert!(
        table.contains("4m 55s"),
        "table missing keep-alive countdown: {table}"
    );

    // 2. Call `stop_model_endpoint_async` (`flm stop edge0-35b-a3b:q4`) and verify it sends `POST /api/chat`
    // with `keep_alive: 0` and unloads the model.
    stop_model_endpoint_async(&base_url, "edge0-35b-a3b:q4")
        .await
        .expect("stop_model_endpoint_async");

    assert_eq!(
        state
            .stop_requests
            .lock()
            .expect("lock stop_requests")
            .as_slice(),
        &[("edge0-35b-a3b:q4".to_owned(), 0)]
    );

    let ps_after = query_ps_endpoint_async(&base_url)
        .await
        .expect("query_ps_endpoint_async after stop");
    assert!(
        ps_after.models.is_empty(),
        "model must be unloaded after flm stop"
    );

    server_handle.abort();
}

#[test]
fn test_dec_mode_2026_synchronized_output_redraw_buffers() {
    // 1. Verify `format_synchronized_redraw` and `format_composer_frame_redraw` in `raw_terminal_io.rs`.
    let raw_sync = format_synchronized_redraw("line 1\nline 2");
    assert!(
        raw_sync.starts_with(DEC_SYNC_OUTPUT_BEGIN),
        "redraw buffer must start with \\x1b[?2026h"
    );
    assert!(
        raw_sync.ends_with(DEC_SYNC_OUTPUT_END),
        "redraw buffer must end with \\x1b[?2026l"
    );

    let composer_sync = format_composer_frame_redraw("hello world", 5, Some("Ready"));
    assert!(
        composer_sync.starts_with(DEC_SYNC_OUTPUT_BEGIN),
        "composer redraw buffer must start with \\x1b[?2026h"
    );
    assert!(
        composer_sync.ends_with(DEC_SYNC_OUTPUT_END),
        "composer redraw buffer must end with \\x1b[?2026l"
    );

    // 2. Verify `ScriptedMemoryTerminalIo::rendered_sync_buffers()` emits DEC Mode 2026 synchronized frames.
    let clock = Arc::new(SimulatedClock::new(1000));
    let mut io = ScriptedMemoryTerminalIo::new(
        vec![
            TerminalInputEvent::BracketedPaste("first line\nsecond line".to_owned()),
            TerminalInputEvent::Key(Keystroke::new(KeyModifiers::default(), KeyCodeName::Enter)),
        ],
        clock.clone(),
    );
    let mut session = InteractiveCliPromptSession::new(
        KeybindingConfig::default(),
        clock,
        ExternalEditorRunner::default(),
    );
    let submission = session
        .read_prompt(&mut io)
        .expect("read_prompt")
        .expect("some submission");
    assert_eq!(submission, "first line\nsecond line");

    let sync_buffers = io.rendered_sync_buffers();
    assert!(
        !sync_buffers.is_empty(),
        "expected non-empty rendered_sync_buffers()"
    );
    for buf in sync_buffers {
        assert!(
            buf.starts_with(DEC_SYNC_OUTPUT_BEGIN) && buf.ends_with(DEC_SYNC_OUTPUT_END),
            "every rendered sync buffer must be bracketed by \\x1b[?2026h ... \\x1b[?2026l, got: {buf:?}"
        );
    }

    // 3. Verify `format_download_progress_redraw` in `crates/flm-cli/src/cmd/download.rs`.
    let dl_progress = HubDownloadProgress::Downloading {
        current_file: "model-00001-of-00002.safetensors".to_owned(),
        file_index: 1,
        total_files: 2,
        done_bytes: 104_857_600,
        total_bytes: 209_715_200,
        bytes_per_s: 52_428_800.0,
        eta_secs: Some(2),
    };
    let dl_sync = format_download_progress_redraw(&dl_progress);
    assert!(
        dl_sync.starts_with(DEC_SYNC_OUTPUT_BEGIN),
        "download progress redraw must start with \\x1b[?2026h: {dl_sync:?}"
    );
    assert!(
        dl_sync.ends_with(DEC_SYNC_OUTPUT_END),
        "download progress redraw must end with \\x1b[?2026l: {dl_sync:?}"
    );
}
