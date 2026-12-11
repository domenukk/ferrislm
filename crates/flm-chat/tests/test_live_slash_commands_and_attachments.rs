// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L105.B.1`:
//! Live Slash Commands & Real `AttachmentStore` Bytes.
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend, LogRingBuffer,
    OwnedTaskKind, TokenCount,
};
use flm_chat::{ChatApp, ChatConfig, PresetId, slash_commands::SlashCommandOutcome};
use tempfile::tempdir;

const TEST_CONTEXT_LEN: u32 = 4096;
const TEST_ATTACHMENT_FILENAME: &str = "test_data.txt";
const TEST_ATTACHMENT_BYTES: &[u8] = b"HELLO_REAL_ATTACHMENT_BYTES_L105_B_1";
const TEST_ATTACHMENT_MIME: &str = "text/plain";
const TEST_PROMPT: &str = "Analyze the attached file.";
const TEST_LOG_LINE_1: &str = "process booting\n";
const TEST_LOG_LINE_2: &str = "worker healthy\n";
const TEST_LOG_LINE_3: &str = "job in progress\n";

#[derive(Debug)]
struct MockBackend {
    caps: BackendCaps,
}

impl MockBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(TEST_CONTEXT_LEN),
                execution_path: ExecutionPath::Mock,
            },
        }
    }
}

impl InferenceBackend for MockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async { Err("mock generation uncalled".to_owned()) })
    }
}

async fn create_test_chat_app() -> Result<(ChatApp, tempfile::TempDir), Box<dyn std::error::Error>>
{
    let dir = tempdir()?;
    let backend = Arc::new(MockBackend::new());
    let app = ChatApp::open(ChatConfig::new(dir.path()), backend).await?;
    Ok((app, dir))
}

#[tokio::test]
async fn test_ps_stop_cancel_doctor_reflect_live_state() -> Result<(), Box<dyn std::error::Error>> {
    let (app, _dir) = create_test_chat_app().await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    // 1. Initially /ps shows 0 tasks
    let outcome = app.execute_slash_command(&conv_id, "/ps").await?;
    match outcome {
        SlashCommandOutcome::Message(msg) => {
            assert!(msg.contains('0') || msg.contains("No active"));
        }
        other => panic!("expected SlashCommandOutcome::Message, got {other:?}"),
    }

    // 2. Spawn a live task in ownership_tree and add log buffer
    let owned = app.inner().runtime_persistence.ownership_tree.spawn_owned(
        None,
        OwnedTaskKind::Daemon,
        async move {
            futures::future::pending::<()>().await;
        },
    );
    let task_id = owned.task_id().as_str().to_owned();

    let ring = LogRingBuffer::new();
    let _written1 = ring.append(TEST_LOG_LINE_1);
    let _written2 = ring.append(TEST_LOG_LINE_2);
    let _written3 = ring.append(TEST_LOG_LINE_3);
    {
        let mut rings = app
            .inner()
            .runtime_persistence
            .task_log_rings
            .write()
            .map_err(|e| format!("poisoned: {e}"))?;
        rings.insert(task_id.clone(), ring);
    }

    // 3. /ps must now list task_id
    let ps_outcome = app.execute_slash_command(&conv_id, "/ps").await?;
    match ps_outcome {
        SlashCommandOutcome::Message(msg) => {
            assert!(
                msg.contains(&task_id),
                "ps must contain live task ID: {msg}"
            );
        }
        other => panic!("expected SlashCommandOutcome::Message, got {other:?}"),
    }

    // 4. /stop <task_id> must stop the task
    let stop_cmd = format!("/stop {task_id}");
    let stop_outcome = app.execute_slash_command(&conv_id, &stop_cmd).await?;
    match stop_outcome {
        SlashCommandOutcome::Message(msg) => {
            assert!(msg.contains(&task_id), "stop must reference task_id: {msg}");
            assert!(msg.contains("Stopped 1") || msg.contains("Stopped"));
        }
        other => panic!("expected SlashCommandOutcome::Message, got {other:?}"),
    }
    assert!(owned.token().is_cancelled(), "task token must be cancelled");

    // 5. /cancel with unknown run_id reports clean cancellation
    let cancel_outcome = app
        .execute_slash_command(&conv_id, "/cancel run_fake_1")
        .await?;
    match cancel_outcome {
        SlashCommandOutcome::Message(msg) => {
            assert!(msg.contains("run_fake_1"));
        }
        other => panic!("expected SlashCommandOutcome::Message, got {other:?}"),
    }

    // 6. /doctor --deep returns live diagnostics
    let doctor_outcome = app
        .execute_slash_command(&conv_id, "/doctor --deep")
        .await?;
    match doctor_outcome {
        SlashCommandOutcome::Doctor { report } => {
            assert!(report.contains("Deep Diagnostics"));
            assert!(report.contains("Config Layers"));
        }
        other => panic!("expected SlashCommandOutcome::Doctor, got {other:?}"),
    }

    Ok(())
}

#[tokio::test]
async fn test_security_review_simplify_verify_approve_permissions_dispatch()
-> Result<(), Box<dyn std::error::Error>> {
    let (app, _dir) = create_test_chat_app().await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    // 1. /permissions queries current profile and changes to read-only
    let perm_outcome = app.execute_slash_command(&conv_id, "/permissions").await?;
    match perm_outcome {
        SlashCommandOutcome::Message(msg) => {
            assert!(msg.contains("Active permission profile"));
        }
        other => panic!("expected SlashCommandOutcome::Message, got {other:?}"),
    }

    let set_perm = app
        .execute_slash_command(&conv_id, "/permissions read-only")
        .await?;
    match set_perm {
        SlashCommandOutcome::Message(msg) => {
            assert!(msg.contains("read-only"));
        }
        other => panic!("expected SlashCommandOutcome::Message, got {other:?}"),
    }

    // Verify live session state and policy were updated
    {
        let session = app
            .inner()
            .runtime_persistence
            .session_state
            .read()
            .map_err(|e| format!("poisoned: {e}"))?;
        let mode_override = session.session_mode_override;
        drop(session);
        assert_eq!(
            mode_override,
            Some(flm_config::SessionExecutionMode::Anonymous)
        );
    }
    {
        let pol = app.inner().policy.read().await;
        let exec_mode = pol.execution_mode;
        drop(pol);
        assert_eq!(exec_mode, flm_config::SessionExecutionMode::Anonymous);
    }

    // 2. /approve with no pending denied tool call returns clean fallback
    let approve_outcome = app.execute_slash_command(&conv_id, "/approve").await?;
    match approve_outcome {
        SlashCommandOutcome::Message(msg) => {
            assert!(msg.contains("No pending") || msg.contains("Approved"));
        }
        other => panic!("expected SlashCommandOutcome::Message, got {other:?}"),
    }

    // 3. /security-review runs live review against workspace
    let sec_outcome = app
        .execute_slash_command(&conv_id, "/security-review")
        .await?;
    match sec_outcome {
        SlashCommandOutcome::Review { feedback } => {
            assert!(feedback.contains("Security review"));
        }
        other => panic!("expected SlashCommandOutcome::Review, got {other:?}"),
    }

    // 4. /simplify runs live 4-subagent simplify pass
    let simplify_outcome = app.execute_slash_command(&conv_id, "/simplify").await?;
    match simplify_outcome {
        SlashCommandOutcome::Message(msg) => {
            assert!(msg.contains("Simplified"));
            assert!(msg.contains("subagent passes"));
        }
        other => panic!("expected SlashCommandOutcome::Message, got {other:?}"),
    }

    Ok(())
}

#[tokio::test]
async fn test_append_user_message_loads_real_attachment_bytes()
-> Result<(), Box<dyn std::error::Error>> {
    let (app, _dir) = create_test_chat_app().await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    // 1. Store real attachment in AttachmentStore
    let att_ref = app
        .save_attachment(
            TEST_ATTACHMENT_FILENAME.to_owned(),
            TEST_ATTACHMENT_BYTES.to_vec(),
            Some(TEST_ATTACHMENT_MIME.to_owned()),
        )
        .await?;
    assert_eq!(att_ref.size_bytes, TEST_ATTACHMENT_BYTES.len() as u64);

    // 2. Load conversation tree
    let mut tree = app.get_conversation(&conv_id).await?;

    // 3. Append user message with real attachment ref
    let msg_id = tree.append_user_message(TEST_PROMPT.to_owned(), vec![att_ref.clone()])?;

    // 4. Inspect node and verify real payload is loaded into content, NOT placeholder
    let node = tree
        .nodes
        .get(&msg_id)
        .ok_or_else(|| format!("node not found: {msg_id}"))?;
    let content_text = node.content_text();

    assert!(
        content_text.contains(std::str::from_utf8(TEST_ATTACHMENT_BYTES)?),
        "User message content must contain real attachment bytes, got: {content_text}"
    );
    assert!(
        !content_text.contains("[Attachment: test_data.txt"),
        "Content must NOT be a stub placeholder, got: {content_text}"
    );

    // 5. Verify resolved_content_parts on node
    let parts = node.resolved_content_parts();
    assert_eq!(
        parts.len(),
        2,
        "Expected 2 parts: prompt text and resolved attachment"
    );
    match &parts[1] {
        flm_tokenizer::ContentPart::Text(body) => {
            assert_eq!(body, std::str::from_utf8(TEST_ATTACHMENT_BYTES)?);
        }
        other => panic!("Expected ContentPart::Text with real bytes, got {other:?}"),
    }

    Ok(())
}
