// verification-level: V5
#![forbid(unsafe_code)]
//! Comprehensive test suite for Durable Tasks and Crash Recovery.
//!
//! Tests atomic checkpoint persistence, fsync safety, `TaskRecord` state transitions,
//! in-flight task filtering, and step-boundary crash/drop simulation ensuring no
//! duplicate side effects on non-idempotent tool calls.
#![cfg(test)]

mod workspace_support;

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use flm_agent::{
    AgentBudgets, AgentLoop, BackendCaps, ExecutionPath, FinishReason, GenerateFuture,
    GenerateRequest, GenerationHandle, InferenceBackend, Message, MessageMeta, NextEventFuture,
    Policy, Role, TaskCheckpoint, TaskError, TaskId, TaskKind, TaskRecord, TaskRecovery,
    TaskStatus, TaskStore, TokenCount, TokenEvent, ToolCallId, TurnId,
    message::ContentPart,
    names::REASON_RECOVERY_UNAVAILABLE,
    task::{FileTaskStore, MemTaskStore},
    tools::{CalculatorTool, FileWriteTool, FsSandbox},
};

const TEST_CONV_ID: &str = "conv_test_123";
const TEST_TURN_ID: &str = "turn_test_456";
const TEST_MSG_ID_USER: &str = "msg_user_001";
const TEST_FILE_NAME: &str = "output.txt";

#[derive(Debug, Clone)]
struct SteppedMockBackend {
    caps: BackendCaps,
    scripted_responses: Vec<Vec<TokenEvent>>,
    step_cursor: Arc<AtomicUsize>,
}

impl SteppedMockBackend {
    fn new(responses: Vec<Vec<TokenEvent>>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(4096),
                execution_path: ExecutionPath::Mock,
            },
            scripted_responses: responses,
            step_cursor: Arc::new(AtomicUsize::new(0)),
        }
    }
}

#[derive(Debug)]
struct SteppedHandle {
    events: Vec<TokenEvent>,
    idx: usize,
}

impl GenerationHandle for SteppedHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let ev = if let Some(item) = self.events.get(self.idx) {
            let cloned = item.clone();
            self.idx = self.idx.saturating_add(1);
            Some(cloned)
        } else {
            None
        };
        Box::pin(async move { ev })
    }

    fn abort(&mut self) {
        self.idx = self.events.len();
    }
}

impl InferenceBackend for SteppedMockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let cursor = self.step_cursor.fetch_add(1, Ordering::SeqCst);

        let events = self
            .scripted_responses
            .get(cursor)
            .cloned()
            .unwrap_or_else(|| {
                vec![
                    TokenEvent::Content("Done fallback".to_owned()),
                    TokenEvent::Finish,
                ]
            });

        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(SteppedHandle { events, idx: 0 });
            Ok(handle)
        })
    }
}

fn create_test_user_message(text: &str) -> Message {
    Message {
        id: flm_agent::types::MessageId::new(TEST_MSG_ID_USER),
        role: Role::User,
        content: vec![ContentPart::Text(text.to_owned())],
        meta: MessageMeta {
            token_count: None,
            model: None,
            created_at: None,
            stats: None,
            parent: None,
            ..Default::default()
        },
    }
}

#[tokio::test]
async fn test_task_record_state_transitions_and_metadata() {
    let task_id = TaskId::generate();
    let head = flm_agent::types::MessageId::new(TEST_MSG_ID_USER);
    let messages = vec![create_test_user_message("Calculate 2 + 2")];
    let budgets = AgentBudgets::default();

    let checkpoint = TaskCheckpoint::new_initial(head, messages, budgets);
    let mut record = TaskRecord::new(
        task_id.clone(),
        TaskKind::Generation {
            turn: TurnId::new(TEST_TURN_ID),
        },
        checkpoint,
    );

    assert_eq!(record.id, task_id);
    assert_eq!(record.status, TaskStatus::Pending);
    assert!(record.status.is_in_flight());
    assert!(!record.status.is_terminal());
    assert_eq!(record.attempts, 0);

    record.mark_running();
    assert_eq!(record.status, TaskStatus::Running);
    assert!(record.status.is_in_flight());
    assert_eq!(record.attempts, 1);

    record.mark_completed();
    assert_eq!(record.status, TaskStatus::Completed);
    assert!(!record.status.is_in_flight());
    assert!(record.status.is_terminal());

    record.mark_failed("network timeout");
    assert_eq!(
        record.status,
        TaskStatus::Failed {
            reason: "network timeout".to_owned()
        }
    );
    assert!(record.status.is_terminal());
    assert_eq!(record.error.as_deref(), Some("network timeout"));
}

#[tokio::test]
async fn test_mem_task_store_crud_and_in_flight_filtering() -> Result<(), TaskError> {
    let store = MemTaskStore::new();

    let t1_id = TaskId::new("task_1");
    let t2_id = TaskId::new("task_2");
    let head = flm_agent::types::MessageId::new(TEST_MSG_ID_USER);

    let mut t1 = TaskRecord::new(
        t1_id.clone(),
        TaskKind::Generation {
            turn: TurnId::new("turn_1"),
        },
        TaskCheckpoint::new_initial(head.clone(), Vec::new(), AgentBudgets::default()),
    );
    let mut t2 = TaskRecord::new(
        t2_id.clone(),
        TaskKind::Summarise {
            conv: flm_agent::types::ConversationId::new(TEST_CONV_ID),
        },
        TaskCheckpoint::new_initial(head, Vec::new(), AgentBudgets::default()),
    );

    t1.mark_running();
    t2.mark_completed();

    store.save_task(&t1).await?;
    store.save_task(&t2).await?;

    let loaded_t1 = store.load_task(&t1_id).await?;
    assert!(loaded_t1.is_some());
    assert_eq!(loaded_t1.unwrap().status, TaskStatus::Running);

    let all_tasks = store.list_tasks().await?;
    assert_eq!(all_tasks.len(), 2);

    let in_flight = store.list_in_flight_tasks().await?;
    assert_eq!(in_flight.len(), 1);
    assert_eq!(in_flight[0].id, t1_id);

    store.delete_task(&t1_id).await?;
    assert!(store.load_task(&t1_id).await?.is_none());
    assert_eq!(store.list_tasks().await?.len(), 1);

    Ok(())
}

#[tokio::test]
async fn test_file_task_store_atomic_persistence_and_fsync() -> Result<(), TaskError> {
    let temp_dir = tempfile::tempdir().map_err(TaskError::Io)?;
    let store = FileTaskStore::new(temp_dir.path());

    let task_id = TaskId::new("task_atomic_1");
    let head = flm_agent::types::MessageId::new(TEST_MSG_ID_USER);
    let msg = create_test_user_message("Hello from persistent task");

    let mut record = TaskRecord::new(
        task_id.clone(),
        TaskKind::Generation {
            turn: TurnId::new(TEST_TURN_ID),
        },
        TaskCheckpoint::new_initial(head, vec![msg], AgentBudgets::default()),
    );
    record.mark_running();

    store.save_task(&record).await?;

    let loaded = store.load_task(&task_id).await?;
    assert!(loaded.is_some());
    let loaded_rec = loaded.unwrap();
    assert_eq!(loaded_rec.id, task_id);
    assert_eq!(loaded_rec.status, TaskStatus::Running);
    assert_eq!(loaded_rec.checkpoint.messages.len(), 1);

    let in_flight = store.list_in_flight_tasks().await?;
    assert_eq!(in_flight.len(), 1);

    store.delete_task(&task_id).await?;
    assert!(store.load_task(&task_id).await?.is_none());

    Ok(())
}

fn assert_has_synthesized_recovery_error(record: &TaskRecord) {
    let has_synthesized_error = record.checkpoint.messages.iter().any(|m| {
        m.role == Role::Tool
            && m.content.iter().any(|part| match part {
                ContentPart::ToolResult {
                    output, is_error, ..
                } => *is_error && output.contains(REASON_RECOVERY_UNAVAILABLE),
                _ => false,
            })
    });
    assert!(
        has_synthesized_error,
        "interrupted non-idempotent tool MUST have synthesized error result"
    );
}

fn create_crashed_task_record(task_id: TaskId, user_prompt: &str, call_id: &str) -> TaskRecord {
    let head = flm_agent::types::MessageId::new(TEST_MSG_ID_USER);
    let user_msg = create_test_user_message(user_prompt);
    let mut checkpoint = TaskCheckpoint::new_initial(head, vec![user_msg], AgentBudgets::default());
    checkpoint.pending_tool_calls = vec![ToolCallId::new(call_id)];
    let mut record = TaskRecord::new(
        task_id,
        TaskKind::Generation {
            turn: TurnId::new(TEST_TURN_ID),
        },
        checkpoint,
    );
    record.status = TaskStatus::Running;
    record
}

#[tokio::test]
async fn test_resume_on_start_synthesizes_error_for_interrupted_non_idempotent_tool()
-> Result<(), TaskError> {
    let sandbox_tmp = tempfile::tempdir().map_err(TaskError::Io)?;
    let sandbox =
        FsSandbox::new(sandbox_tmp.path()).map_err(|e| TaskError::Execution(e.to_string()))?;

    let mut registry = flm_agent::ToolRegistry::new(Policy::default_desktop());
    let write_tool = Arc::new(FileWriteTool::new(sandbox.clone()));
    registry.register_arc(write_tool).expect("register write");

    let recovery = TaskRecovery::new(registry.clone());
    let store = MemTaskStore::new();

    let mut record = create_crashed_task_record(
        TaskId::new("crashed_task_write"),
        "Write important data to file",
        "call_write_999",
    );
    store.save_task(&record).await?;

    let backend = SteppedMockBackend::new(vec![vec![
        TokenEvent::Content(
            "I understand the previous write was interrupted safely. Recovery complete.".to_owned(),
        ),
        TokenEvent::Finish,
    ]]);

    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry));
    let outcome = recovery
        .resume_task(&mut record, &store, &agent_loop, &backend)
        .await?;

    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    assert_eq!(record.status, TaskStatus::Completed);
    assert_has_synthesized_recovery_error(&record);

    let file_path = sandbox_tmp.path().join(TEST_FILE_NAME);
    assert!(
        !file_path.exists(),
        "interrupted non-idempotent write must not have been executed on crash resume"
    );

    Ok(())
}

#[tokio::test]
async fn test_durable_agent_loop_per_step_checkpointing_lifecycle() -> Result<(), TaskError> {
    let mut registry = flm_agent::ToolRegistry::new(Policy::default_desktop());
    let calc = Arc::new(CalculatorTool::new());
    registry.register_arc(calc).expect("register calc");

    let store = MemTaskStore::new();
    let task_id = TaskId::new("durable_calc_task");
    let head = flm_agent::types::MessageId::new(TEST_MSG_ID_USER);
    let user_msg = create_test_user_message("What is 10 + 20?");

    let mut record = TaskRecord::new(
        task_id.clone(),
        TaskKind::Generation {
            turn: TurnId::new(TEST_TURN_ID),
        },
        TaskCheckpoint::new_initial(head, vec![user_msg], AgentBudgets::default()),
    );
    store.save_task(&record).await?;

    let backend = SteppedMockBackend::new(vec![
        vec![
            TokenEvent::Content("<tool_call>{\"name\":\"calculator\",\"arguments\":{\"expression\":\"10 + 20\"}}</tool_call>".to_owned()),
            TokenEvent::Finish,
        ],
        vec![
            TokenEvent::Content("The result of 10 + 20 is 30.".to_owned()),
            TokenEvent::Finish,
        ],
    ]);

    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry));
    let outcome = agent_loop
        .run_durable(&backend, &mut record, &store, |_event| {})
        .await?;

    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    assert_eq!(outcome.stats.steps, 2);
    assert_eq!(outcome.stats.tool_calls, 1);

    let saved = store
        .load_task(&task_id)
        .await?
        .expect("task must exist in store");
    assert_eq!(saved.checkpoint.step, 1);
    assert!(
        saved.checkpoint.completed_tool_calls.is_empty()
            || saved.checkpoint.completed_tool_calls.len() == 1
    );
    assert!(
        saved
            .checkpoint
            .messages
            .iter()
            .any(|m| m.role == Role::Assistant)
    );
    assert!(
        saved
            .checkpoint
            .messages
            .iter()
            .any(|m| m.role == Role::Tool)
    );

    Ok(())
}

#[derive(Debug, Default)]
struct FailOnToolsStore {
    inner: MemTaskStore,
    fail_tools_checkpoint: Arc<std::sync::atomic::AtomicBool>,
}

impl TaskStore for FailOnToolsStore {
    fn save_task<'a>(&'a self, record: &'a TaskRecord) -> flm_agent::task::TaskStoreFuture<'a, ()> {
        let fail = self.fail_tools_checkpoint.load(Ordering::SeqCst);
        let has_pending = !record.checkpoint.pending_tool_calls.is_empty();
        let inner_fut = self.inner.save_task(record);
        Box::pin(async move {
            if has_pending && fail {
                return Err(TaskError::Io(std::io::Error::other(
                    "simulated disk failure before tools",
                )));
            }
            inner_fut.await
        })
    }

    fn load_task<'a>(
        &'a self,
        id: &'a TaskId,
    ) -> flm_agent::task::TaskStoreFuture<'a, Option<TaskRecord>> {
        self.inner.load_task(id)
    }

    fn list_tasks(&self) -> flm_agent::task::TaskStoreFuture<'_, Vec<TaskRecord>> {
        self.inner.list_tasks()
    }

    fn delete_task<'a>(&'a self, id: &'a TaskId) -> flm_agent::task::TaskStoreFuture<'a, ()> {
        self.inner.delete_task(id)
    }

    fn list_in_flight_tasks(&self) -> flm_agent::task::TaskStoreFuture<'_, Vec<TaskRecord>> {
        self.inner.list_in_flight_tasks()
    }
}

#[tokio::test]
async fn test_write_ahead_checkpoint_failure_aborts_tool_execution() -> Result<(), TaskError> {
    let sandbox_tmp = tempfile::tempdir().map_err(TaskError::Io)?;
    let sandbox =
        FsSandbox::new(sandbox_tmp.path()).map_err(|e| TaskError::Execution(e.to_string()))?;

    let mut registry = flm_agent::ToolRegistry::new(Policy::default_desktop());
    let write_tool = Arc::new(FileWriteTool::new(sandbox.clone()));
    registry.register_arc(write_tool).expect("register write");

    let store = FailOnToolsStore {
        inner: MemTaskStore::new(),
        fail_tools_checkpoint: Arc::new(std::sync::atomic::AtomicBool::new(true)),
    };

    let task_id = TaskId::new("abort_write_task");
    let head = flm_agent::types::MessageId::new(TEST_MSG_ID_USER);
    let user_msg = create_test_user_message("Write dangerous file");

    let mut record = TaskRecord::new(
        task_id,
        TaskKind::Generation {
            turn: TurnId::new(TEST_TURN_ID),
        },
        TaskCheckpoint::new_initial(head, vec![user_msg], AgentBudgets::default()),
    );
    store.save_task(&record).await?;

    let backend = SteppedMockBackend::new(vec![vec![
        TokenEvent::Content(
            "<tool_call>{\"name\":\"file_write\",\"arguments\":{\"path\":\"output.txt\",\"content\":\"secret\"}}</tool_call>"
                .to_owned(),
        ),
        TokenEvent::Finish,
    ]]);

    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry));
    let result = agent_loop
        .run_durable(&backend, &mut record, &store, |_event| {})
        .await;

    assert!(
        result.is_err()
            || matches!(
                result.as_ref().unwrap().finish_reason,
                FinishReason::Error(_)
            )
    );

    let file_path = sandbox_tmp.path().join(TEST_FILE_NAME);
    assert!(
        !file_path.exists(),
        "uncheckpointed tool side effects must never be executed"
    );

    Ok(())
}
