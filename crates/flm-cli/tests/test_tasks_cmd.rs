// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `TODO L72.E.2`: `flm tasks` CLI Surface
//! (`list` / `status` / `logs --follow` / `cancel` / `wait` / `answer`) in `crates/flm-cli`.
//!
//! Covers:
//! 1. Human-readable table rendering and `--json` rendering for `list` and `status`.
//! 2. `NotFound` error codes for nonexistent task/subagent/timer/question handles.
//! 3. `logs --follow` streaming incremental chunks via `next_byte_offset` from `LogRingBuffer`.
//! 4. `cancel`, `wait`, and `answer <qst_id> <response>`.
#![cfg(test)]

use std::{sync::Arc, time::Duration};

use flm_agent::{
    TokenCount, ToolIdempotencyClass,
    backend::{BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend},
    delivery_guard::AsyncExecutionContext,
    inbox::AsyncToolLaunchSpec,
};
use flm_cli::cmd::{TasksSubcommand, execute_tasks_command};
use flm_common::Error;

const MOCK_GENERATE_SLEEP: Duration = Duration::from_mins(1);

#[derive(Debug)]
struct MockStreamingBackend;

impl InferenceBackend for MockStreamingBackend {
    fn caps(&self) -> &BackendCaps {
        static CAPS: std::sync::OnceLock<BackendCaps> = std::sync::OnceLock::new();
        CAPS.get_or_init(|| BackendCaps {
            supports_reasoning: true,
            supports_tools: true,
            max_context_length: TokenCount::new(8192),
            execution_path: ExecutionPath::Mock,
        })
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async {
            tokio::time::sleep(MOCK_GENERATE_SLEEP).await;
            Err("test timeout".to_owned())
        })
    }
}

#[tokio::test]
async fn test_flm_tasks_list_status_not_found_logs_follow_cancel_and_answer() {
    let ctx = AsyncExecutionContext::new("run_cli_tasks_test");
    ctx.set_backend(Arc::new(MockStreamingBackend));

    // 1. Spawn a subagent and a persistent goal so `list` and `status` have rich entries
    let (_task_id, sub_id, _tok, _prompt) = ctx.spawn_subagent("Log Streamer", "fast", 8, 1_000);
    let written = ctx
        .runtime
        .append_task_log(sub_id.as_str(), "Chunk 1: Initializing pipeline\n")
        .expect("append chunk 1");
    assert!(written > 0);
    let _goal = ctx
        .start_persistent_goal("goal_cli_01", "Verify CLI tasks table and JSON", 4, 1_050)
        .expect("start goal");

    // 2. Test `flm tasks list` in human table mode and `--json` mode
    let table_out = execute_tasks_command(&ctx, &TasksSubcommand::List, false)
        .await
        .expect("tasks list table");
    assert!(table_out.contains("ID"));
    assert!(table_out.contains(sub_id.as_str()));
    assert!(table_out.contains("Log Streamer"));
    assert!(table_out.contains("goal_cli_01"));

    let json_out = execute_tasks_command(&ctx, &TasksSubcommand::List, true)
        .await
        .expect("tasks list json");
    let parsed_list: serde_json::Value =
        serde_json::from_str(&json_out).expect("valid JSON snapshot");
    assert_eq!(
        parsed_list
            .get("subagents")
            .and_then(serde_json::Value::as_array)
            .map(Vec::len),
        Some(1)
    );

    // 3. Test `flm tasks status <id>` (valid + NotFound)
    let status_table = execute_tasks_command(
        &ctx,
        &TasksSubcommand::Status {
            id: sub_id.to_string(),
        },
        false,
    )
    .await
    .expect("status table");
    assert!(status_table.contains("KIND: subagent"));
    assert!(status_table.contains("ROLE: Log Streamer"));

    let status_json = execute_tasks_command(
        &ctx,
        &TasksSubcommand::Status {
            id: sub_id.to_string(),
        },
        true,
    )
    .await
    .expect("status json");
    let parsed_status: serde_json::Value =
        serde_json::from_str(&status_json).expect("valid status JSON");
    assert_eq!(
        parsed_status
            .get("run_id")
            .and_then(serde_json::Value::as_str),
        Some(sub_id.as_str())
    );

    // Nonexistent handle must return `flm_common::Error::Io` with `ErrorKind::NotFound`
    let missing_err = execute_tasks_command(
        &ctx,
        &TasksSubcommand::Status {
            id: "task_deadbeef9999".to_owned(),
        },
        false,
    )
    .await
    .expect_err("missing task must return ErrorKind::NotFound");
    assert!(
        matches!(missing_err, Error::Io(ref e) if e.kind() == std::io::ErrorKind::NotFound),
        "expected ErrorKind::NotFound, got {missing_err:?}"
    );

    let missing_logs_err = execute_tasks_command(
        &ctx,
        &TasksSubcommand::Logs {
            id: "sub_deadbeef9999".to_owned(),
            follow: false,
            offset: 0,
            max_polls: 1,
        },
        false,
    )
    .await
    .expect_err("missing logs handle must return ErrorKind::NotFound");
    assert!(
        matches!(missing_logs_err, Error::Io(ref e) if e.kind() == std::io::ErrorKind::NotFound)
    );

    // 4. Test `flm tasks logs <id> --follow` streaming incremental tail via `next_byte_offset`
    let ctx_writer = ctx.clone();
    let sub_id_str = sub_id.to_string();
    let writer_handle = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(30)).await;
        ctx_writer
            .runtime
            .append_task_log(&sub_id_str, "Chunk 2: Streaming delta tokens\n")
            .expect("append chunk 2");
        tokio::time::sleep(Duration::from_millis(30)).await;
        ctx_writer
            .runtime
            .append_task_log(&sub_id_str, "Chunk 3: Finished successfully\n")
            .expect("append chunk 3");
        assert!(ctx_writer.runtime.cancel_task(&sub_id_str, 1_500));
    });

    let followed_json = execute_tasks_command(
        &ctx,
        &TasksSubcommand::Logs {
            id: sub_id.to_string(),
            follow: true,
            offset: 0,
            max_polls: 25,
        },
        true,
    )
    .await
    .expect("logs --follow json");
    writer_handle.await.expect("writer task completed");

    let parsed_logs: serde_json::Value =
        serde_json::from_str(&followed_json).expect("valid logs JSON");
    let full_output = parsed_logs
        .get("output")
        .and_then(serde_json::Value::as_str)
        .expect("output string");
    assert!(full_output.contains("Chunk 1: Initializing pipeline"));
    assert!(full_output.contains("Chunk 2: Streaming delta tokens"));
    assert!(full_output.contains("Chunk 3: Finished successfully"));
    let next_offset = parsed_logs
        .get("next_byte_offset")
        .and_then(serde_json::Value::as_u64)
        .expect("next_byte_offset");
    assert_eq!(next_offset, full_output.len() as u64);

    exercise_tasks_answer_wait_and_cancel(&ctx).await;
}

async fn exercise_tasks_answer_wait_and_cancel(ctx: &AsyncExecutionContext) {
    // 5. Test `flm tasks answer <qst_id> <response>`
    let qid = ctx.register_open_question(
        "Approve deployment to staging?",
        vec!["Approve".to_owned(), "Reject".to_owned()],
        false,
        None,
        true,
        2_000,
    );
    let answer_out = execute_tasks_command(
        ctx,
        &TasksSubcommand::Answer {
            question_id: qid.to_string(),
            response: "Approve".to_owned(),
            skip: false,
        },
        true,
    )
    .await
    .expect("answer open question via CLI");
    let parsed_ans: serde_json::Value =
        serde_json::from_str(&answer_out).expect("valid answer JSON");
    assert_eq!(
        parsed_ans
            .get("answered")
            .and_then(serde_json::Value::as_bool),
        Some(true)
    );
    assert!(ctx.activity_snapshot().open_questions.is_empty());

    // 6. Test `flm tasks wait` and `flm tasks cancel` on a background task
    let outcome = ctx
        .runtime
        .execute_or_promote(
            AsyncToolLaunchSpec {
                owner_run_id: ctx.run_id.clone(),
                tool_name: "shell_bg".to_owned(),
                args_json: r#"{"cmd":"sleep 5"}"#.to_owned(),
                idempotency: ToolIdempotencyClass::ExternalSideEffect,
                run_async: true,
                started_at_ms: 3_000,
            },
            async move {
                tokio::time::sleep(Duration::from_secs(5)).await;
                Ok(serde_json::json!({"done": true}))
            },
        )
        .await;
    let flm_agent::ToolCallOutcome::PendingAsync {
        task_id: bg_task_id,
        ..
    } = outcome
    else {
        panic!("expected PendingAsync, got {outcome:?}");
    };

    let cancel_out = execute_tasks_command(
        ctx,
        &TasksSubcommand::Cancel {
            id: bg_task_id.to_string(),
        },
        false,
    )
    .await
    .expect("cancel bg task");
    assert!(cancel_out.contains("Cancelled task"));

    let wait_out = execute_tasks_command(
        ctx,
        &TasksSubcommand::Wait {
            ids: vec![bg_task_id.to_string()],
            timeout_ms: 500,
        },
        true,
    )
    .await
    .expect("wait on settled bg task");
    let parsed_wait: serde_json::Value = serde_json::from_str(&wait_out).expect("valid wait JSON");
    assert_eq!(
        parsed_wait
            .get("all_settled")
            .and_then(serde_json::Value::as_bool),
        Some(true)
    );
}
