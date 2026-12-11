// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `L72.B.4` (`Route Tool Dispatch Through execute_or_promote & Introduce Typed ExecutionAffinity`).
//!
//! Runs a `Backgroundable` tool past a lowered `async_upgrade_threshold_ms`, asserts the turn
//! receives `PendingAsync` with a `CompactId` `AsyncTaskId` (and optional `run_async` stripped
//! before `ToolSpec::validate_args`), executes a second tool concurrently while the promoted tool
//! runs in the background, and receives `AsyncToolCompleted` on a later turn.
#![cfg(test)]

mod workspace_support;

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    AgentBudgets, AgentLoop, AsyncExecutionContext, AsyncFunctionTool, BackendCaps,
    ExecutionAffinity, ExecutionPath, FunctionTool, GenerateFuture, GenerateRequest,
    GenerationHandle, InferenceBackend, Message, NextEventFuture, Permission, Policy, TokenCount,
    TokenEvent, ToolName, ToolRegistry, ToolSpec, durable::AsyncTaskId,
};
use serde_json::json;

const TEST_RUN_ID: &str = "run_l72_b4_promotion";
const LOWERED_UPGRADE_THRESHOLD_MS: u64 = 40;
const SLOW_TOOL_DURATION_MS: u64 = 120;

#[derive(Debug)]
struct PromotionMockBackend {
    caps: BackendCaps,
    step: AtomicUsize,
}

impl PromotionMockBackend {
    const fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::Mock,
            },
            step: AtomicUsize::new(0),
        }
    }
}

#[derive(Debug)]
struct SingleResponseStream {
    events: Vec<TokenEvent>,
    cursor: usize,
}

impl GenerationHandle for SingleResponseStream {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let ev = if self.cursor < self.events.len() {
            let item = self.events.get(self.cursor).cloned();
            self.cursor = self.cursor.saturating_add(1);
            item
        } else {
            None
        };
        Box::pin(async move { ev })
    }

    fn abort(&mut self) {
        self.cursor = self.events.len();
    }
}

impl InferenceBackend for PromotionMockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let current_step = self.step.fetch_add(1, Ordering::SeqCst);
        let response = match current_step {
            0 => {
                // Step 0: invoke slow_indexer (with optional `run_async: false` that must be stripped before strict schema validation)
                "<tool_call>{\"name\": \"slow_indexer\", \"arguments\": {\"query\": \"radix_kv\", \"run_async\": false}}</tool_call>".to_owned()
            }
            1 => {
                // Step 1: immediately execute fast_ping concurrently while slow_indexer is still running in the background
                "<tool_call>{\"name\": \"fast_ping\", \"arguments\": {\"ping\": \"concurrent_ok\"}}</tool_call>".to_owned()
            }
            2 => {
                // Step 2: wait briefly so slow_indexer finishes and delivers AsyncToolCompleted into the shared inbox before Step 3
                "<tool_call>{\"name\": \"await_bg_settlement\", \"arguments\": {}}</tool_call>"
                    .to_owned()
            }
            _ => "All tools completed and AsyncToolCompleted observed.".to_owned(),
        };
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(SingleResponseStream {
                events: vec![TokenEvent::Content(response), TokenEvent::Finish],
                cursor: 0,
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_tool_promotion_to_pending_async_concurrent_second_tool_and_async_tool_completed() {
    let mut exec_ctx = AsyncExecutionContext::new(TEST_RUN_ID);
    exec_ctx.runtime = exec_ctx
        .runtime
        .with_upgrade_threshold_ms(LOWERED_UPGRADE_THRESHOLD_MS);

    let slow_still_running = Arc::new(AtomicBool::new(false));
    let slow_flag_bg = Arc::clone(&slow_still_running);
    let fast_ran_while_slow_active = Arc::new(AtomicBool::new(false));
    let fast_flag = Arc::clone(&fast_ran_while_slow_active);
    let slow_flag_check = Arc::clone(&slow_still_running);

    let mut registry =
        ToolRegistry::new(Policy::default_desktop()).with_execution_context(exec_ctx.clone());

    let slow_spec = ToolSpec::new(
        ToolName::new("slow_indexer"),
        "Slow backgroundable indexer with additionalProperties: false",
        json!({
            "type": "object",
            "required": ["query"],
            "properties": {
                "query": { "type": "string" }
            },
            "additionalProperties": false
        }),
    );
    let slow_tool = AsyncFunctionTool::new(slow_spec, Permission::Pure, move |args| {
        let q = args["query"].as_str().expect("query string").to_owned();
        let flag = Arc::clone(&slow_flag_bg);
        Box::pin(async move {
            flag.store(true, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(SLOW_TOOL_DURATION_MS)).await;
            flag.store(false, Ordering::SeqCst);
            Ok(json!({ "indexed_query": q, "documents": 42 }))
        })
    })
    .with_execution_affinity(ExecutionAffinity::Backgroundable);
    registry.register(slow_tool).expect("register slow_indexer");

    let fast_spec = ToolSpec::new(
        ToolName::new("fast_ping"),
        "Fast inline tool executed concurrently while slow_indexer runs in background",
        json!({
            "type": "object",
            "required": ["ping"],
            "properties": {
                "ping": { "type": "string" }
            },
            "additionalProperties": false
        }),
    );
    let fast_tool = FunctionTool::new(fast_spec, Permission::Pure, move |args| {
        if slow_flag_check.load(Ordering::SeqCst) {
            fast_flag.store(true, Ordering::SeqCst);
        }
        Ok(json!({ "pong": args["ping"] }))
    });
    registry.register(fast_tool).expect("register fast_ping");

    let settle_spec = ToolSpec::new(
        ToolName::new("await_bg_settlement"),
        "Waits for background task completion",
        json!({
            "type": "object",
            "properties": {},
            "additionalProperties": false
        }),
    );
    let settle_tool = AsyncFunctionTool::new(settle_spec, Permission::Pure, move |_args| {
        Box::pin(async move {
            tokio::time::sleep(Duration::from_millis(SLOW_TOOL_DURATION_MS + 30)).await;
            Ok(json!({ "settled": true }))
        })
    });
    registry
        .register(settle_tool)
        .expect("register await_bg_settlement");

    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry))
        .with_execution_context(exec_ctx)
        .with_budgets(AgentBudgets {
            max_steps: 6,
            max_tool_calls: 6,
            ..AgentBudgets::default()
        });

    let backend = PromotionMockBackend::new();
    let outcome = agent_loop
        .run(
            &backend,
            vec![Message::user("Run slow_indexer and fast_ping")],
        )
        .await;

    assert_eq!(outcome.finish_reason, flm_agent::FinishReason::Stop);
    assert!(
        fast_ran_while_slow_active.load(Ordering::SeqCst),
        "fast_ping must execute concurrently while slow_indexer is running in background"
    );

    // 1. Assert the first tool turn received `PendingAsync` with a valid CompactId `AsyncTaskId`
    let pending_msg = outcome
        .messages
        .iter()
        .find(|m| {
            serde_json::to_string(m)
                .expect("serialize Message")
                .contains("PendingAsync")
        })
        .expect("turn must receive PendingAsync tool result when slow_indexer exceeds threshold");

    let pending_text = serde_json::to_string(pending_msg).expect("serialize pending_msg");
    assert!(pending_text.contains("task_0001"));
    let parsed_id =
        AsyncTaskId::parse("task_0001").expect("promoted task_id must be a valid CompactId");
    assert_eq!(parsed_id.as_str(), "task_0001");

    // 2. Assert a later turn in the same AgentLoop received `AsyncToolCompleted` with the background result
    let completed_msg = outcome
        .messages
        .iter()
        .find(|m| {
            let txt = serde_json::to_string(m).expect("serialize Message");
            txt.contains("async_tool_completed") && txt.contains("radix_kv")
        })
        .expect("later turn must receive AsyncToolCompleted inbox delivery from background task");
    let completed_text = serde_json::to_string(completed_msg).expect("serialize completed_msg");
    assert!(completed_text.contains("task_0001"));
}
