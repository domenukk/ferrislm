// verification-level: V5
#![forbid(unsafe_code)]
//! Integration test for `L75.J.1`: Make crash-resume real (persist before generating,
//! checkpoint in-flight output via `GroupCommitBuffer::new_with_checkpoints`, spawn a real
//! child process, `SIGKILL` it ~300 ms into a streamed answer, restart against the same store
//! directory, and verify user message + partial assistant text + continued completion without
//! any fabricated `in_flight` injection).
#![cfg(test)]

use std::{
    io::{BufRead, BufReader, Write as _},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, Role, TokenCount, TokenEvent,
};
use flm_chat::{ChatApp, ChatConfig, ChatEvent, PresetId, UserInput, resume_in_flight_turns};

const CHILD_ENV_KEY: &str = "FLM_TEST_CRASH_RESUME_CHILD_DIR";
const READY_MARKER: &str = "FLM_CHILD_STREAMING_ACTIVE";
const USER_PROMPT_TEXT: &str = "Explain zero-copy KV cache paging in two parts.";

const STREAM_CHUNKS: &[&str] = &[
    "Part 1: ",
    "Alpha ",
    "Beta ",
    "Gamma.",
    " Part 2: ",
    "Delta ",
    "Epsilon ",
    "Zeta.",
];

#[derive(Debug)]
struct SlowStreamingHandle {
    idx: AtomicUsize,
}

impl GenerationHandle for SlowStreamingHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let current = self.idx.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            match current.cmp(&STREAM_CHUNKS.len()) {
                std::cmp::Ordering::Less => {
                    // First 4 chunks ("Part 1: Alpha Beta Gamma.") arrive within ~60ms,
                    // remaining chunks stream slowly (150ms each) so SIGKILL at ~300ms catches the turn mid-stream.
                    let delay_ms = if current < 4 { 15 } else { 150 };
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                    Some(TokenEvent::Content(STREAM_CHUNKS[current].to_owned()))
                }
                std::cmp::Ordering::Equal => Some(TokenEvent::Finish),
                std::cmp::Ordering::Greater => None,
            }
        })
    }

    fn abort(&mut self) {}
}

#[derive(Debug)]
struct FastContinuationBackend {
    caps: BackendCaps,
    slow_mode: bool,
}

impl FastContinuationBackend {
    fn new(slow_mode: bool) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: false,
                max_context_length: TokenCount::new(8_192),
                execution_path: ExecutionPath::Mock,
            },
            slow_mode,
        }
    }
}

impl InferenceBackend for FastContinuationBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let slow = self.slow_mode;
        Box::pin(async move {
            if slow {
                let handle: Box<dyn GenerationHandle> = Box::new(SlowStreamingHandle {
                    idx: AtomicUsize::new(0),
                });
                Ok(handle)
            } else {
                let handle: Box<dyn GenerationHandle> = Box::new(FastHandle {
                    idx: AtomicUsize::new(0),
                });
                Ok(handle)
            }
        })
    }
}

#[derive(Debug)]
struct FastHandle {
    idx: AtomicUsize,
}

impl GenerationHandle for FastHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let current = self.idx.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            match current.cmp(&STREAM_CHUNKS.len()) {
                std::cmp::Ordering::Less => {
                    Some(TokenEvent::Content(STREAM_CHUNKS[current].to_owned()))
                }
                std::cmp::Ordering::Equal => Some(TokenEvent::Finish),
                std::cmp::Ordering::Greater => None,
            }
        })
    }

    fn abort(&mut self) {}
}

async fn run_child_process_worker(store_dir: PathBuf) {
    let mut cfg = ChatConfig::new(&store_dir);
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, Arc::new(FastContinuationBackend::new(true)))
        .await
        .expect("child ChatApp::open");
    app.catalogue()
        .write()
        .await
        .set_status("edge0-8b", flm_chat::ModelStatus::Ready, None);
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .expect("child create conversation");
    let mut stream = app
        .send(conv_id, UserInput::text(USER_PROMPT_TEXT))
        .await
        .expect("child send");

    let mut delta_count = 0usize;
    while let Some(ev) = stream.next().await {
        if matches!(ev, ChatEvent::Delta { .. }) {
            delta_count += 1;
            if delta_count == 4 {
                println!("{READY_MARKER}");
                std::io::stdout().flush().expect("flush child stdout");
            }
        }
    }
}

#[tokio::test]
async fn test_crash_resume_real_process_sigkill_mid_stream() {
    match std::env::var(CHILD_ENV_KEY) {
        Ok(child_dir) => {
            run_child_process_worker(PathBuf::from(child_dir)).await;
            return;
        }
        Err(_err) => {}
    }

    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let store_dir = temp_dir.path().to_path_buf();

    // 1. Spawn a real child process streaming an answer into `store_dir`.
    let exe = std::env::current_exe().expect("resolve current test binary path");
    let mut child = std::process::Command::new(exe)
        .arg("--exact")
        .arg("test_crash_resume_real_process_sigkill_mid_stream")
        .arg("--nocapture")
        .env(CHILD_ENV_KEY, &store_dir)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::inherit())
        .spawn()
        .expect("spawn child process");

    let stdout = child.stdout.take().expect("capture child stdout");
    let mut reader = BufReader::new(stdout);
    let mut saw_ready = false;
    let mut line = String::new();
    while reader.read_line(&mut line).expect("read child stdout line") > 0 {
        if line.contains(READY_MARKER) {
            saw_ready = true;
            break;
        }
        line.clear();
    }
    assert!(saw_ready, "child process must begin streaming tokens");

    // Wait ~300 ms into the streamed answer and send SIGKILL (`child.kill`).
    tokio::time::sleep(Duration::from_millis(300)).await;
    child.kill().expect("send SIGKILL to child process");
    let exit_status = child.wait().expect("wait for killed child process");
    assert!(
        !exit_status.success(),
        "killed child process must exit abnormally"
    );

    // 2. Restart against the exact same store_dir WITHOUT injecting any fabricated in_flight state.
    let mut cfg = ChatConfig::new(&store_dir);
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, Arc::new(FastContinuationBackend::new(false)))
        .await
        .expect("reopen ChatApp after SIGKILL");
    app.catalogue()
        .write()
        .await
        .set_status("edge0-8b", flm_chat::ModelStatus::Ready, None);

    let session_before_resume = app
        .get_session_state()
        .await
        .expect("get_session_state")
        .expect("SessionState must exist on disk");
    let in_flight = session_before_resume
        .in_flight
        .expect("SessionState.in_flight must have been persisted before/during generation");

    let pre_resume_tree = app
        .get_conversation(&in_flight.conv_id)
        .await
        .expect("load persisted conversation before resume");
    let pre_messages = pre_resume_tree.active_messages();
    assert!(
        pre_messages.iter().any(|m| {
            m.role == Role::User
                && m.content
                    .iter()
                    .any(|p| matches!(p, ContentPart::Text(t) if t == USER_PROMPT_TEXT))
        }),
        "persisted conversation must contain the user prompt before resume"
    );

    let checkpoint = app
        .get_checkpoint(in_flight.turn_id.as_str())
        .await
        .expect("get_checkpoint")
        .expect("DurableGenerationCheckpoint must have been written during streaming");
    assert!(
        checkpoint
            .partial_assistant_text
            .starts_with("Part 1: Alpha Beta Gamma."),
        "unexpected checkpointed partial_assistant_text: {:?}",
        checkpoint.partial_assistant_text
    );

    // 3. Resume the in-flight turn and drain the continued stream to completion.
    let mut resumed_turns = Box::pin(resume_in_flight_turns(&app))
        .await
        .expect("resume_in_flight_turns");
    assert_eq!(resumed_turns.len(), 1);
    let mut resumed_turn = resumed_turns.remove(0);
    let mut saw_resumed_event = false;
    let mut saw_done_event = false;
    while let Some(ev) = resumed_turn.stream.next().await {
        if matches!(ev, ChatEvent::Resumed { .. }) {
            saw_resumed_event = true;
        }
        if matches!(ev, ChatEvent::Done { .. }) {
            saw_done_event = true;
        }
    }
    assert!(saw_resumed_event, "must emit ChatEvent::Resumed");
    assert!(saw_done_event, "must emit ChatEvent::Done");

    // 4. Verify the final persisted conversation has the user message and full non-duplicated assistant answer.
    let final_tree = app
        .get_conversation(&resumed_turn.conversation_id)
        .await
        .expect("load final conversation");
    let active_msgs = final_tree.active_messages();
    let final_assistant_text = active_msgs
        .iter()
        .rev()
        .find(|m| m.role == Role::Assistant)
        .map(|m| {
            m.content
                .iter()
                .filter_map(|p| match p {
                    ContentPart::Text(t) => Some(t.as_str()),
                    _ => None,
                })
                .collect::<String>()
        })
        .expect("final assistant message present");
    assert_eq!(
        final_assistant_text,
        "Part 1: Alpha Beta Gamma. Part 2: Delta Epsilon Zeta."
    );

    let session_after_resume = app
        .get_session_state()
        .await
        .expect("get_session_state after finish")
        .expect("SessionState present");
    assert!(
        session_after_resume.in_flight.is_none(),
        "SessionState.in_flight must be cleared after resumed turn completes"
    );
}
