// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L105.D.1`:
//! 1. `SubagentSupervisor::build_child_subagent_loop` registers the full workspace `FsSandbox` tool suite
//!    (`file_write`, `edit_file`, `apply_patch`, `fs_delete`, `fs_move`, `grep`, `read_skill`, `report_to_parent`, etc.)
//!    and applies monotone policy narrowing (`subagent_allowed_tools`, `subagent_denied_tools`, and `spawn_subagent` removal).
//! 2. `SubagentSupervisor::spawn_subagent_with_policy` without an `InferenceBackend` fails immediately
//!    (`SubagentOutcomeStatus::Failed`) instead of sleeping 50ms and echoing a fake completion string.
//! 3. Subagent execution properly passes real tool execution to child tools.
#![cfg(test)]

use std::{
    path::Path,
    sync::{Arc, Mutex},
    time::Duration,
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, Policy, SubagentOutcomeStatus, SubagentSupervisor,
    TokenCount, TokenEvent,
    durable::DurableOrchestrator,
    inbox::{AgentInbox, AsyncToolRuntime},
    subagent::SubagentSpawnRequest,
};

const CONTEXT_WINDOW_LIMIT: u32 = 8192;
const MAX_POLL_RETRIES: usize = 50;
const POLL_INTERVAL_MS: u64 = 15;
const SUBAGENT_TASK_STEPS: u32 = 4;
const SUBAGENT_START_TIMESTAMP: u64 = 1_000;
const TOOL_CALL_FILE_WRITE: &str = "<tool_call>{\"name\": \"file_write\", \"arguments\": {\"path\": \"child_artifact.txt\", \"content\": \"verified tool execution payload\"}}</tool_call>";
const TOOL_CALL_REPORT_PARENT: &str = "<tool_call>{\"name\": \"report_to_parent\", \"arguments\": {\"status\": \"completed\", \"summary\": \"file write successful\", \"modified_files\": [\"child_artifact.txt\"], \"artifacts\": [\"child_artifact.txt\"]}}</tool_call>";
const FINAL_ASSISTANT_REPLY: &str = "Subagent task execution completed successfully.";

#[derive(Debug)]
struct NoopBackend {
    caps: BackendCaps,
}

impl NoopBackend {
    const fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(CONTEXT_WINDOW_LIMIT),
                execution_path: ExecutionPath::Mock,
            },
        }
    }
}

impl InferenceBackend for NoopBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async { Err("noop backend error".to_owned()) })
    }
}

#[derive(Debug)]
struct ScriptedMockBackend {
    caps: BackendCaps,
    responses: Arc<Mutex<Vec<String>>>,
}

impl ScriptedMockBackend {
    fn new(responses: Vec<String>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(CONTEXT_WINDOW_LIMIT),
                execution_path: ExecutionPath::Mock,
            },
            responses: Arc::new(Mutex::new(responses)),
        }
    }
}

#[derive(Debug)]
struct ScriptedHandle {
    events: Vec<TokenEvent>,
    cursor: usize,
}

impl GenerationHandle for ScriptedHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let event = if self.cursor < self.events.len() {
            let ev = self.events.get(self.cursor).cloned();
            self.cursor = self.cursor.saturating_add(1);
            ev
        } else {
            None
        };
        Box::pin(std::future::ready(event))
    }

    fn abort(&mut self) {
        self.cursor = self.events.len();
    }
}

impl InferenceBackend for ScriptedMockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let text = match self.responses.lock() {
            Ok(mut guard) => {
                if guard.is_empty() {
                    String::new()
                } else {
                    guard.remove(0)
                }
            }
            Err(poisoned) => {
                let mut guard = poisoned.into_inner();
                if guard.is_empty() {
                    String::new()
                } else {
                    guard.remove(0)
                }
            }
        };
        let handle: Box<dyn GenerationHandle> = Box::new(ScriptedHandle {
            events: vec![TokenEvent::Content(text), TokenEvent::Finish],
            cursor: 0,
        });
        Box::pin(std::future::ready(Ok(handle)))
    }
}

#[tokio::test]
async fn test_subagent_full_tools_and_monotone_policy_narrowing()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let sup = SubagentSupervisor::new();
    let mut policy = Policy::default_desktop();
    policy.active_workspace = Some(tmp.path().to_path_buf());
    policy.deny.clear();

    let backend = NoopBackend::new();
    let (_child_loop, zone0_prompt) = sup.build_child_subagent_loop(
        ("parent_run", "sub_run_1"),
        SUBAGENT_TASK_STEPS,
        Some(policy.clone()),
        None,
        &backend,
    );

    // Full tool suite must appear in the child's rendered Zone 0 prompt when permitted by policy
    for expected_tool in [
        "file_read",
        "file_write",
        "edit_file",
        "apply_patch",
        "fs_delete",
        "fs_move",
        "grep",
        "read_skill",
        "report_to_parent",
    ] {
        assert!(
            zone0_prompt.contains(expected_tool),
            "expected child subagent loop to have tool `{expected_tool}` enabled in Zone 0 prompt"
        );
    }
    assert!(
        !zone0_prompt.contains("spawn_subagent("),
        "spawn_subagent must never be enabled inside a child subagent"
    );

    // Narrow child policy to read-only subset via subagent_allowed_tools
    policy.subagent_allowed_tools = ["file_read".to_owned(), "read_skill".to_owned()]
        .into_iter()
        .collect();
    let (_narrowed_loop, narrowed_prompt) = sup.build_child_subagent_loop(
        ("parent_run", "sub_run_2"),
        SUBAGENT_TASK_STEPS,
        Some(policy),
        None,
        &backend,
    );
    assert!(narrowed_prompt.contains("file_read"));
    assert!(narrowed_prompt.contains("read_skill"));
    assert!(narrowed_prompt.contains("report_to_parent"));
    assert!(
        !narrowed_prompt.contains("### `file_write`"),
        "narrowed child subagent must not expose `file_write`"
    );
    Ok(())
}

#[tokio::test]
async fn test_subagent_without_backend_fails_loudly_without_echo_fallback() {
    let sup = SubagentSupervisor::new();
    let orch = Arc::new(Mutex::new(DurableOrchestrator::new()));
    let inbox = AgentInbox::new(orch);
    let runtime = AsyncToolRuntime::new(inbox);
    let (_task_id, subagent_id, _cancel, _ident) = sup.spawn_subagent_with_policy(
        &runtime,
        SubagentSpawnRequest {
            parent_run_id: "root_run".to_owned(),
            prompt: "audit auth.rs".to_owned(),
            role: "security_auditor".to_owned(),
            model_tier: "fast".into(),
            max_steps: SUBAGENT_TASK_STEPS,
            parent_task_id: None,
            started_at_ms: SUBAGENT_START_TIMESTAMP,
        },
        None,
    );

    // Wait briefly for the spawned task to record terminal failure
    for _ in 0..MAX_POLL_RETRIES {
        if sup.run_status(subagent_id.as_str()).is_some() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(POLL_INTERVAL_MS)).await;
    }

    assert_eq!(
        sup.run_status(subagent_id.as_str()),
        Some(SubagentOutcomeStatus::Failed),
        "subagent without backend must fail loudly (`SubagentOutcomeStatus::Failed`)"
    );
}

#[tokio::test]
async fn test_subagent_passes_real_tool_execution_to_child_tools()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let workspace_path = tmp.path().to_path_buf();

    let mut policy = Policy::default_desktop();
    policy.active_workspace = Some(workspace_path.clone());
    policy.deny.clear();

    let scripted_backend = Arc::new(ScriptedMockBackend::new(vec![
        TOOL_CALL_FILE_WRITE.to_owned(),
        TOOL_CALL_REPORT_PARENT.to_owned(),
        FINAL_ASSISTANT_REPLY.to_owned(),
    ]));

    let sup = SubagentSupervisor::new().with_backend(scripted_backend);
    let orch = Arc::new(Mutex::new(DurableOrchestrator::new()));
    let inbox = AgentInbox::new(orch);
    let runtime = AsyncToolRuntime::new(inbox);

    let (_task_id, subagent_id, _cancel, _ident) = sup.spawn_subagent_with_policy(
        &runtime,
        SubagentSpawnRequest {
            parent_run_id: "parent_exec_run".to_owned(),
            prompt: "write child_artifact.txt and report".to_owned(),
            role: "tool_executor_subagent".to_owned(),
            model_tier: "default".into(),
            max_steps: SUBAGENT_TASK_STEPS,
            parent_task_id: None,
            started_at_ms: SUBAGENT_START_TIMESTAMP,
        },
        Some(policy),
    );

    // Wait for the subagent run to complete
    let mut resolved_status = None;
    for _ in 0..MAX_POLL_RETRIES {
        if let Some(status) = sup.run_status(subagent_id.as_str()) {
            resolved_status = Some(status);
            break;
        }
        tokio::time::sleep(Duration::from_millis(POLL_INTERVAL_MS)).await;
    }

    assert_eq!(
        resolved_status,
        Some(SubagentOutcomeStatus::Completed),
        "child subagent must execute tools and report completion"
    );

    // Verify the child tool actually wrote the file into the assigned workspace
    let written_file = workspace_path.join("child_artifact.txt");
    assert!(
        Path::new(&written_file).exists(),
        "file written by child subagent tool must exist on disk"
    );
    let contents = std::fs::read_to_string(&written_file)?;
    assert_eq!(
        contents, "verified tool execution payload",
        "file contents must match payload written by child tool"
    );
    Ok(())
}
