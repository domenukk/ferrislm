// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `L72.B.8`: Three-Tier Context-Window Budget Guard
//! (`384 B` Row / `1 KiB` Envelope / `8 KiB` Turn Batch) & Store-and-Pointer Pagination.
#![cfg(test)]

use flm_agent::{
    AsyncExecutionContext, MAX_INBOX_EVENT_ENVELOPE_BYTES, MAX_TURN_INBOX_BATCH_BYTES,
    ToolRegistry,
    inbox::{AsyncToolLaunchSpec, ToolCallOutcome},
    tools::{
        TOOL_NAME_MANAGE_TASKS,
        schedule::{
            AsyncHandle, TaskSummary,
            manage::{
                LogWindow, MAX_LOG_WINDOW_BYTES, MAX_TASK_SUMMARY_ROW_BYTES,
                OutputWindowCompleteness,
            },
        },
    },
    types::ToolName,
};

const NUM_TASKS: usize = 20;
const BYTES_PER_TASK: usize = 100 * 1024; // 100 KiB = 102,400 bytes
const TOTAL_EXPECTED_BYTES: usize = NUM_TASKS * BYTES_PER_TASK; // 2 MiB = 2,048,000 bytes

#[tokio::test]
async fn test_20_tasks_emitting_2mib_stay_under_8kib_turn_batch_and_paginate_every_byte() {
    let ctx = AsyncExecutionContext::new("run_budget_immunity");
    let mut registry = ToolRegistry::default().with_execution_context(ctx.clone());
    registry.register_core_tools();

    let manage_tool = registry
        .get(&ToolName::new(TOOL_NAME_MANAGE_TASKS))
        .expect("manage_tasks registered");

    let mut handles = Vec::with_capacity(NUM_TASKS);
    let mut expected_outputs = Vec::with_capacity(NUM_TASKS);

    // 1. Spawn and complete 20 background tasks each emitting a deterministic 100 KiB string (`2 MiB` total).
    for idx in 0..NUM_TASKS {
        let pattern = format!("TASK_{idx:02}_LINE_0123456789ABCDEF\n");
        let repeats = BYTES_PER_TASK.div_euclid(pattern.len());
        let remainder = BYTES_PER_TASK % pattern.len();
        let mut payload = pattern.repeat(repeats);
        payload.push_str(&pattern[..remainder]);
        assert_eq!(payload.len(), BYTES_PER_TASK);
        expected_outputs.push(payload.clone());

        let outcome = ctx
            .runtime
            .execute_or_promote(
                AsyncToolLaunchSpec {
                    owner_run_id: ctx.run_id.clone(),
                    tool_name: format!("heavy_emitter_{idx:02}"),
                    args_json: "{}".to_owned(),
                    idempotency: flm_agent::durable::ToolIdempotencyClass::from_tool_metadata(
                        "heavy_emitter",
                        true,
                        &serde_json::Value::Null,
                    ),
                    run_async: true,
                    started_at_ms: 1_000 + idx as u64,
                },
                async move { Ok(serde_json::Value::String(payload)) },
            )
            .await;

        let ToolCallOutcome::PendingAsync { task_id, .. } = outcome else {
            panic!("expected PendingAsync, got {outcome:?}");
        };
        handles.push(AsyncHandle::Task(task_id));
    }

    // Wait until all 20 background tasks have completed and delivered their inbox messages.
    for _ in 0..100 {
        let completed_count = ctx
            .runtime
            .list_tasks()
            .iter()
            .filter(|r| {
                matches!(
                    r.state,
                    flm_agent::durable::DurableAsyncTaskState::Completed { .. }
                )
            })
            .count();
        if completed_count == NUM_TASKS {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    // Override the stored completed `output_text` with the exact unquoted 100 KiB string so we verify exact byte-for-byte retrieval.
    for (idx, handle) in handles.iter().enumerate() {
        assert!(ctx.runtime.complete_task(
            handle.as_str(),
            expected_outputs[idx].clone(),
            false,
            2_000
        ));
    }

    // 2. Tier 1 Guard (`MAX_TASK_SUMMARY_ROW_BYTES = 384`): verify every `TaskSummary` row is `<= 384 B`.
    for rec in ctx.runtime.list_tasks() {
        let row = TaskSummary::from_record(&rec);
        let row_json = serde_json::to_string(&row).expect("TaskSummary serializes");
        assert!(
            row_json.len() <= MAX_TASK_SUMMARY_ROW_BYTES,
            "TaskSummary row exceeded 384 B: {} B",
            row_json.len()
        );
    }

    // 3. Tier 2 (`<= 1,024 B` envelope) & Tier 3 (`<= 8,192 B` turn batch):
    // Drain the first turn's batch via `drain_messages_bounded`.
    let first_batch = ctx
        .inbox
        .drain_messages_bounded(&ctx.run_id, "turn_1_wakeup", 5_000);

    assert!(
        !first_batch.items.is_empty(),
        "first bounded batch must contain completed task envelopes"
    );
    assert!(
        first_batch.formatted_prompt_block.len() <= MAX_TURN_INBOX_BATCH_BYTES,
        "wakeup batch injected into prompt must be <= 8,192 bytes, got {} bytes",
        first_batch.formatted_prompt_block.len()
    );
    assert!(
        first_batch.overflow.is_some(),
        "20 x 1 KiB envelopes must trigger OverflowDigest and defer excess arrivals"
    );
    assert!(
        ctx.inbox.pending_count(&ctx.run_id) > 0,
        "deferred overflow messages must remain Pending in the inbox for the next turn"
    );

    for item in &first_batch.items {
        assert!(
            item.rendered_envelope.len() <= MAX_INBOX_EVENT_ENVELOPE_BYTES,
            "individual inbox envelope must be <= 1,024 bytes, got {} bytes",
            item.rendered_envelope.len()
        );
        let env = item
            .terminal_envelope
            .as_ref()
            .expect("must have TaskTerminalEnvelope");
        let OutputWindowCompleteness::TruncatedWithPointer {
            head_preview,
            tail_preview,
            ..
        } = &env.output_window
        else {
            panic!(
                "expected TruncatedWithPointer for 100 KiB output, got {:?}",
                env.output_window
            );
        };
        assert!(head_preview.len() <= 256);
        assert!(tail_preview.len() <= 512);
    }

    // Drain subsequent turns until all 20 tasks' inbox messages are drained, verifying each batch is <= 8,192 B.
    let mut total_drained_items = first_batch.items.len();
    let mut turn_idx = 2_u32;
    while ctx.inbox.pending_count(&ctx.run_id) > 0 {
        let next_batch = ctx.inbox.drain_messages_bounded(
            &ctx.run_id,
            &format!("turn_{turn_idx}_wakeup"),
            5_000 + u64::from(turn_idx),
        );
        assert!(
            next_batch.formatted_prompt_block.len() <= MAX_TURN_INBOX_BATCH_BYTES,
            "turn {turn_idx} batch must be <= 8,192 bytes"
        );
        total_drained_items += next_batch.items.len();
        turn_idx += 1;
    }
    assert_eq!(
        total_drained_items, NUM_TASKS,
        "all 20 task completions must be delivered across bounded turns without loss"
    );

    // 4. Store-and-Pointer Pagination: retrieve every single byte of the 2 MiB (`2,048,000 bytes`) via `manage_tasks(logs)`.
    let mut total_reconstructed_bytes: usize = 0;
    for (idx, handle) in handles.iter().enumerate() {
        let mut reconstructed = String::with_capacity(BYTES_PER_TASK);
        let mut offset: u64 = 0;
        while offset < BYTES_PER_TASK as u64 {
            let args_val = serde_json::json!({
                "action": "logs",
                "id": handle.as_str(),
                "window": LogWindow::byte_range(offset, MAX_LOG_WINDOW_BYTES),
            });
            let resp = manage_tool
                .execute(&args_val)
                .await
                .expect("manage_tasks(logs) must succeed");
            let chunk = resp
                .get("logs")
                .and_then(serde_json::Value::as_str)
                .expect("logs string present");
            assert!(
                !chunk.is_empty(),
                "log slice at offset {offset} must not be empty"
            );
            offset += chunk.len() as u64;
            reconstructed.push_str(chunk);
        }
        assert_eq!(
            reconstructed, expected_outputs[idx],
            "task {idx} reconstructed output via manage_tasks(logs) must match every byte of the 100 KiB payload"
        );
        total_reconstructed_bytes += reconstructed.len();
    }
    assert_eq!(
        total_reconstructed_bytes, TOTAL_EXPECTED_BYTES,
        "all 2,048,000 bytes (2 MiB) across 20 tasks must be retrievable via manage_tasks(logs)"
    );
}
