// verification-level: V5
#![forbid(unsafe_code)]
//! Integration test for `ToolStreamEvent` + `ToolCtx { sink, token, workspace }` + `ChatEvent::ToolStream` (`L75.C.1`).
#![cfg(test)]

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent, Visibility,
};
use flm_chat::{
    ChatApp, ChatConfig, ChatEvent, DEFAULT_MODEL_NAME, ModelStatus, PresetId, UserInput,
};

#[derive(Debug)]
struct StreamHandle {
    events: std::collections::VecDeque<TokenEvent>,
}

impl GenerationHandle for StreamHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let ev = self.events.pop_front();
        Box::pin(async move { ev })
    }

    fn abort(&mut self) {
        self.events.clear();
    }
}

#[derive(Debug)]
struct ShellStreamingBackend {
    step: AtomicUsize,
}

impl InferenceBackend for ShellStreamingBackend {
    fn caps(&self) -> &BackendCaps {
        static CAPS: std::sync::OnceLock<BackendCaps> = std::sync::OnceLock::new();
        CAPS.get_or_init(|| BackendCaps {
            supports_reasoning: false,
            supports_tools: true,
            max_context_length: TokenCount::new(4096),
            execution_path: ExecutionPath::Mock,
        })
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let step = self.step.fetch_add(1, Ordering::SeqCst);
        let text = if step == 0 {
            r#"<tool_call>{"id":"call_stream_1","name":"shell","arguments":{"command":"for i in 1 2 3; do echo line_$i; sleep 0.05; done"}}</tool_call>"#.to_owned()
        } else {
            "Completed streaming shell output.".to_owned()
        };
        let mut events = std::collections::VecDeque::new();
        events.push_back(TokenEvent::Content(text));
        events.push_back(TokenEvent::Finish);
        let boxed: Box<dyn GenerationHandle> = Box::new(StreamHandle { events });
        Box::pin(async move { Ok(boxed) })
    }
}

#[tokio::test]
async fn test_shell_tool_emits_three_tool_stream_events_with_strictly_increasing_timestamps_before_tool_result()
 {
    let temp = tempfile::tempdir().expect("tempdir");
    let mut chat_cfg = ChatConfig::new(temp.path());
    chat_cfg.auto_title = false;
    chat_cfg.agent_config.execution.default_mode = flm_config::SessionExecutionMode::Yolo;
    chat_cfg.agent_config.sandbox.app_local_root = temp.path().to_string_lossy().into_owned();

    let backend: Arc<dyn InferenceBackend> = Arc::new(ShellStreamingBackend {
        step: AtomicUsize::new(0),
    });

    let app = ChatApp::open(chat_cfg, backend)
        .await
        .expect("open ChatApp");
    app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
        .await;
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("create conv");

    let mut turn_stream = app
        .send(conv_id, UserInput::text("Run streaming loop"))
        .await
        .expect("start turn");

    let mut tool_stream_indices = Vec::new();
    let mut tool_stream_timestamps = Vec::new();
    let mut tool_stream_lines = Vec::new();
    let mut tool_end_index: Option<usize> = None;
    let mut event_idx: usize = 0;

    let collect_fut = async {
        while let Some(ev) = turn_stream.next().await {
            match ev {
                ChatEvent::ApprovalRequest { id, .. } => {
                    app.respond_to_approval(id, flm_chat::ApprovalDecision::AllowOnce)
                        .await
                        .expect("respond to shell approval");
                }
                ChatEvent::ToolStream {
                    seq,
                    event,
                    visibility,
                    ..
                } => {
                    assert_eq!(
                        visibility,
                        Visibility::CollapsedByDefault,
                        "shell tool must use CollapsedByDefault visibility"
                    );
                    assert_eq!(
                        seq,
                        tool_stream_indices.len() as u64,
                        "ToolStream sequence numbers must be monotonic"
                    );
                    tool_stream_indices.push(event_idx);
                    tool_stream_timestamps.push(event.timestamp_ms());
                    tool_stream_lines.push(event.text().to_owned());
                }
                ChatEvent::ToolResult { ok, .. } => {
                    assert!(ok, "shell loop should exit 0");
                    tool_end_index = Some(event_idx);
                    break;
                }
                ChatEvent::Done { .. } | ChatEvent::Error(_) => break,
                _ => {}
            }
            event_idx = event_idx.saturating_add(1);
        }
    };
    tokio::time::timeout(std::time::Duration::from_secs(5), collect_fut)
        .await
        .expect("test_tool_stream must complete within 5s");

    assert_eq!(
        tool_stream_lines,
        vec![
            "line_1".to_owned(),
            "line_2".to_owned(),
            "line_3".to_owned()
        ],
        "expected exactly 3 ToolStream events for line_1, line_2, line_3"
    );
    assert_eq!(tool_stream_timestamps.len(), 3);
    assert!(
        tool_stream_timestamps[0] < tool_stream_timestamps[1]
            && tool_stream_timestamps[1] < tool_stream_timestamps[2],
        "expected strictly increasing ToolStream timestamps, got: {tool_stream_timestamps:?}"
    );

    let end_idx = tool_end_index.expect("must emit ChatEvent::ToolResult (ToolEnd)");
    for &stream_idx in &tool_stream_indices {
        assert!(
            stream_idx < end_idx,
            "every ChatEvent::ToolStream (idx={stream_idx}) must arrive strictly before ChatEvent::ToolResult/ToolEnd (idx={end_idx})"
        );
    }
}
