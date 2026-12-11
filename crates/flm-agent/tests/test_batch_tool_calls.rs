// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `#[llm_tool] batch`, `BatchTool`, `execute_tool_call_batch`,
//! and JSON-array `<tool_call>[...]</tool_call>` parsing.
#![cfg(test)]

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use flm_agent::{
    AsyncFunctionTool, Batch, BatchExecutionMode, BatchResult, BatchTool, BatchToolCallSpec,
    CancellationToken, Policy, Tool, ToolCtx, ToolError, ToolName, ToolOutcome, ToolRegistry,
    ToolSpec, WorkspaceContext, execute_tool_call_batch, parse_tool_calls,
};

#[tokio::test]
async fn test_batch_tool_parallel_concurrency_and_ordering() {
    let mut reg = ToolRegistry::with_builtins(Policy::permissive());
    let active_counter = Arc::new(AtomicUsize::new(0));
    let peak_concurrency = Arc::new(AtomicUsize::new(0));

    let c_active = Arc::clone(&active_counter);
    let c_peak = Arc::clone(&peak_concurrency);
    let slow_echo = AsyncFunctionTool::new(
        ToolSpec::new(
            ToolName::new("slow_echo"),
            "Echoes a label after a short delay.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "label": { "type": "string" },
                    "delay_ms": { "type": "integer" }
                },
                "required": ["label", "delay_ms"]
            }),
        )
        .with_idempotent(true),
        flm_agent::Permission::Pure,
        move |args| {
            let active = Arc::clone(&c_active);
            let peak = Arc::clone(&c_peak);
            Box::pin(async move {
                let label = args
                    .get("label")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("none")
                    .to_owned();
                let delay_ms = args
                    .get("delay_ms")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(100);
                let cur = active.fetch_add(1, Ordering::SeqCst).saturating_add(1);
                peak.fetch_max(cur, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                active.fetch_sub(1, Ordering::SeqCst);
                Ok(serde_json::json!({ "echo": label }))
            })
        },
    );
    reg.register(slow_echo).expect("register slow_echo");

    let shared_reg = Arc::new(reg);
    let batch_tool = BatchTool::new(Arc::clone(&shared_reg));
    assert_eq!(batch_tool.spec().name.as_str(), "batch");
    assert!(batch_tool.spec().is_idempotent());
    assert!(
        !batch_tool.spec().description.is_empty(),
        "batch description from batch.tmpl.md must be populated"
    );

    // Also verify ToolSpec::from_rust_tool(&Batch) reuses pre-serialized schema JSON
    let rust_spec = ToolSpec::from_rust_tool(&Batch);
    assert_eq!(rust_spec.name.as_str(), "batch");
    assert!(rust_spec.is_idempotent());
    assert!(
        rust_spec
            .parameters_json_arc()
            .contains("SequentialStopOnError")
            || rust_spec
                .parameters_json_arc()
                .contains("sequential_stop_on_error")
    );

    let start = Instant::now();
    let batch_args = serde_json::json!({
        "mode": "parallel",
        "calls": [
            { "id": "first", "name": "slow_echo", "arguments": { "label": "alpha", "delay_ms": 140 } },
            { "id": "second", "name": "slow_echo", "arguments": { "label": "beta", "delay_ms": 70 } },
            { "id": "third", "name": "slow_echo", "arguments": { "label": "gamma", "delay_ms": 10 } }
        ]
    });

    let raw_out = batch_tool
        .execute(&batch_args)
        .await
        .expect("parallel batch execution should succeed");
    let elapsed = start.elapsed();
    assert!(
        elapsed < Duration::from_millis(210),
        "3 concurrent sleeps (140ms, 70ms, 10ms) must finish in < 210ms (took {elapsed:?})"
    );
    assert!(
        peak_concurrency.load(Ordering::SeqCst) >= 2,
        "parallel batch must execute calls concurrently"
    );

    let parsed: BatchResult = serde_json::from_value(raw_out).expect("deserialize BatchResult");
    assert_eq!(parsed.mode, BatchExecutionMode::Parallel);
    assert_eq!(parsed.requested_count, 3);
    assert_eq!(parsed.results.len(), 3);
    // Order must match input order ("first", "second", "third") even though "third" finished fastest
    assert_eq!(parsed.results[0].id, "first");
    assert_eq!(parsed.results[0].output["echo"], "alpha");
    assert_eq!(parsed.results[1].id, "second");
    assert_eq!(parsed.results[1].output["echo"], "beta");
    assert_eq!(parsed.results[2].id, "third");
    assert_eq!(parsed.results[2].output["echo"], "gamma");
}

#[tokio::test]
async fn test_batch_tool_sequential_stop_on_error() {
    let mut reg = ToolRegistry::with_builtins(Policy::permissive());
    let invocations = Arc::new(AtomicUsize::new(0));
    let inv_clone = Arc::clone(&invocations);

    let step_tool = AsyncFunctionTool::new(
        ToolSpec::new(
            ToolName::new("step_op"),
            "Succeeds unless fail=true.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "step": { "type": "integer" },
                    "fail": { "type": "boolean" }
                },
                "required": ["step", "fail"]
            }),
        ),
        flm_agent::Permission::Pure,
        move |args| {
            let count = Arc::clone(&inv_clone);
            Box::pin(async move {
                count.fetch_add(1, Ordering::SeqCst);
                let step = args
                    .get("step")
                    .and_then(serde_json::Value::as_i64)
                    .expect("step integer");
                let fail = args
                    .get("fail")
                    .and_then(serde_json::Value::as_bool)
                    .expect("fail boolean");
                if fail {
                    Err(ToolError::ExecutionFailed {
                        name: ToolName::new("step_op"),
                        message: format!("step {step} failed intentionally"),
                    })
                } else {
                    Ok(serde_json::json!({ "completed_step": step }))
                }
            })
        },
    );
    reg.register(step_tool).expect("register step_op");

    let batch_tool = BatchTool::new(Arc::new(reg));
    let batch_args = serde_json::json!({
        "mode": "sequential_stop_on_error",
        "calls": [
            { "id": "s1", "name": "step_op", "arguments": { "step": 1, "fail": false } },
            { "id": "s2", "name": "step_op", "arguments": { "step": 2, "fail": true } },
            { "id": "s3", "name": "step_op", "arguments": { "step": 3, "fail": false } }
        ]
    });

    let raw_out = batch_tool
        .execute(&batch_args)
        .await
        .expect("sequential_stop_on_error batch returns structured result");
    let parsed: BatchResult = serde_json::from_value(raw_out).expect("deserialize BatchResult");
    assert_eq!(parsed.mode, BatchExecutionMode::SequentialStopOnError);
    assert_eq!(parsed.requested_count, 3);
    assert_eq!(
        parsed.results.len(),
        2,
        "must stop at s2 and never invoke s3"
    );
    assert!(parsed.results[0].ok);
    assert!(!parsed.results[1].ok);
    assert_eq!(
        invocations.load(Ordering::SeqCst),
        2,
        "third tool call must not have been invoked"
    );
}

#[tokio::test]
async fn test_json_array_tool_call_parsing_and_wave_execution() {
    let raw_assistant_output = r#"I will check both the calculator and clock in one batch:
<tool_call>
[
  {"name": "calculator", "arguments": {"expression": "6 * 7"}},
  {"name": "calculator", "arguments": {"expression": "100 + 23"}}
]
</tool_call>"#;

    let (clean_text, calls) = parse_tool_calls(raw_assistant_output);
    assert!(clean_text.contains("I will check both"));
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].id.as_str(), "call_0");
    assert_eq!(calls[0].name, "calculator");
    assert_eq!(calls[0].arguments["expression"], "6 * 7");
    assert_eq!(calls[1].id.as_str(), "call_1");
    assert_eq!(calls[1].name, "calculator");
    assert_eq!(calls[1].arguments["expression"], "100 + 23");

    let reg = ToolRegistry::with_builtins(Policy::permissive());
    let workspace = Arc::new(WorkspaceContext::new(std::env::temp_dir()).expect("temp workspace"));
    let (ctx, _rx) = ToolCtx::with_channel(CancellationToken::new(), workspace);

    let wave_outcomes = execute_tool_call_batch(&reg, &calls, &ctx).await;
    assert_eq!(wave_outcomes.len(), 2);
    match &wave_outcomes[0].1 {
        ToolOutcome::Succeeded(val) => {
            assert!(val.to_string().contains("42"));
        }
        other => panic!("expected call_0 Succeeded(42), got {other:?}"),
    }
    match &wave_outcomes[1].1 {
        ToolOutcome::Succeeded(val) => {
            assert!(val.to_string().contains("123"));
        }
        other => panic!("expected call_1 Succeeded(123), got {other:?}"),
    }

    // Also verify direct #[llm_tool] Batch invocation via llm_tool::ToolRegistry
    let mut llm_reg = llm_tool::ToolRegistry::new();
    llm_reg.register(Batch);
    let tool_ctx = llm_tool::ToolContext::new();
    tool_ctx
        .set_ext(Arc::new(reg))
        .expect("attach flm_agent ToolRegistry");
    let direct_out = llm_reg
        .dispatch(
            "batch",
            serde_json::json!({
                "calls": [
                    BatchToolCallSpec {
                        id: "c1".to_owned(),
                        name: "calculator".to_owned(),
                        arguments: serde_json::json!({"expression": "9 * 9"})
                    }
                ],
                "mode": "parallel"
            }),
            &tool_ctx,
        )
        .await
        .expect("dispatch Batch via llm_tool::ToolRegistry");
    assert!(direct_out.content().contains("81"));
}
