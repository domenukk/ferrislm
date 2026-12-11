// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L100.A.1`, `L100.A.2`, and `L100.B.2`:
//! - Wave-based `spawn_subagent` (`tasks: Vec<SubagentWaveTaskSpec>`)
//! - Uniform `ModelId` enforcement per wave (`Invariant I3`)
//! - Child `ToolRegistry` excluding `spawn_subagent` (`Invariant I8`)
//! - Multi-model backend routing (`register_model_backend`) and `RoutingReason` reporting
//! - `<model_roster>` gated prompt injection (`0` tokens when `< 2` models or `!has_spawn_subagent`, `<= 8` rows)
//! - `list_models` pure tool (`Permission::Pure`)
#![cfg(test)]

use std::{
    collections::HashSet,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_agent::{
    ListModelsTool, MAX_MODEL_ROSTER_ROWS, ModelRosterRow, Permission, Policy,
    RosterModelResidency, RosterModelSizeClass, RosterSpeedMeasurement, RosterWorkerFitness,
    RoutingReason, TOOL_NAME_LIST_MODELS,
    backend::{
        BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
        InferenceBackend, NextEventFuture, TokenEvent,
    },
    delivery_guard::AsyncExecutionContext,
    model_roster::render_model_roster_zone,
    prompts::render_tool_spawn_subagent_description,
    tool::Tool,
    tools::spawn_subagent::{SpawnSubagentArgs, SpawnSubagentTool, SubagentWaveTaskSpec},
    types::TokenCount,
};

#[derive(Debug)]
struct MockStreamHandle {
    events: Vec<TokenEvent>,
    index: usize,
}

impl GenerationHandle for MockStreamHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let event = if let Some(ev) = self.events.get(self.index) {
            let ev = ev.clone();
            self.index += 1;
            Some(ev)
        } else {
            None
        };
        Box::pin(std::future::ready(event))
    }

    fn abort(&mut self) {
        self.index = self.events.len();
    }
}

#[derive(Debug)]
struct CountingWorkerBackend {
    caps: BackendCaps,
    model_name: String,
    calls: Arc<AtomicUsize>,
}

impl CountingWorkerBackend {
    fn new(model_name: impl Into<String>) -> (Self, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        (
            Self {
                caps: BackendCaps {
                    supports_reasoning: true,
                    supports_tools: true,
                    max_context_length: TokenCount::new(4096),
                    execution_path: ExecutionPath::Mock,
                },
                model_name: model_name.into(),
                calls: Arc::clone(&calls),
            },
            calls,
        )
    }
}

impl InferenceBackend for CountingWorkerBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let step = self.calls.fetch_add(1, Ordering::SeqCst);
        let model_tag = self.model_name.clone();
        let payload = format!(
            r#"<tool_call>{{"name":"report_to_parent","arguments":{{"status":"completed","summary":"worker[{model_tag}] completed wave task #{step}","artifacts":["worker_report.json"],"key_findings":["verified by {model_tag}"]}}}}</tool_call>"#
        );
        let events = vec![TokenEvent::Content(payload), TokenEvent::Finish];
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(MockStreamHandle { events, index: 0 });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_wave_batch_dispatch_and_multi_model_backend_routing() {
    let ctx = AsyncExecutionContext::new("run_parent_orchestrator");
    let (orchestrator_backend, orch_calls) = CountingWorkerBackend::new("flm-tiny-orchestrator");
    let (compact_worker_backend, worker_calls) =
        CountingWorkerBackend::new("flm-tiny-worker-compact");

    ctx.subagent_supervisor
        .set_backend(Arc::new(orchestrator_backend));
    ctx.subagent_supervisor
        .register_model_backend("flm-tiny-worker-compact", Arc::new(compact_worker_backend));

    let mut allowed = HashSet::new();
    allowed.insert(Permission::Pure);
    allowed.insert(Permission::ReadLocal);
    let spawn_tool =
        SpawnSubagentTool::new(Policy::default_mobile(), allowed).with_execution_context(ctx);

    // Dispatch a 3-task wave targeting `flm-tiny-worker-compact`
    let wave_args = serde_json::json!({
        "worker_model": "flm-tiny-worker-compact",
        "wait": true,
        "timeout_ms": 5000,
        "tasks": [
            { "prompt": "Audit module A", "role": "auditor_a", "max_steps": 4 },
            { "prompt": "Audit module B", "role": "auditor_b", "max_steps": 4 },
            { "prompt": "Audit module C", "role": "auditor_c", "max_steps": 4 }
        ]
    });

    let result = spawn_tool
        .execute(&wave_args)
        .await
        .expect("3-task uniform-model wave should execute and complete");

    assert_eq!(result["status"], "completed");
    assert_eq!(result["wave_size"], 3);
    assert_eq!(result["model_tier"], "flm-tiny-worker-compact");
    assert_eq!(result["routing_reason"], "agent_requested");
    let children = result["children"]
        .as_array()
        .expect("children array present");
    assert_eq!(children.len(), 3);
    assert_eq!(worker_calls.load(Ordering::SeqCst), 3);
    assert_eq!(
        orch_calls.load(Ordering::SeqCst),
        0,
        "worker wave should execute on registered flm-tiny-worker-compact backend without invoking orchestrator backend"
    );
}

#[tokio::test]
async fn test_invariant_i3_rejects_mixed_models_within_single_wave() {
    let args = SpawnSubagentArgs {
        worker_model: Some("minicpm5-2b".to_owned()),
        tasks: vec![
            SubagentWaveTaskSpec {
                prompt: "Task 1 on minicpm5-2b".to_owned(),
                worker_model: Some("minicpm5-2b".to_owned()),
                ..SubagentWaveTaskSpec::default()
            },
            SubagentWaveTaskSpec {
                prompt: "Task 2 trying to switch to gemma-4-e4b mid-wave".to_owned(),
                worker_model: Some("gemma-4-e4b".to_owned()),
                ..SubagentWaveTaskSpec::default()
            },
        ],
        ..SpawnSubagentArgs::default()
    };

    let err = args
        .resolve_wave()
        .expect_err("mixed models in a single wave must violate Invariant I3");
    assert!(
        err.contains("MixedModelsInWave"),
        "expected MixedModelsInWave error, got: {err}"
    );
}

#[tokio::test]
async fn test_invariant_i8_child_subagent_cannot_spawn_nested_subagents() {
    let ctx = AsyncExecutionContext::new("run_parent_i8");
    let (worker_backend, _) = CountingWorkerBackend::new("flm-tiny-worker-compact");
    ctx.subagent_supervisor
        .set_backend(Arc::new(worker_backend));

    let mut allowed = HashSet::new();
    allowed.insert(Permission::Pure);
    allowed.insert(Permission::ReadLocal);
    let spawn_tool =
        SpawnSubagentTool::new(Policy::default_mobile(), allowed).with_execution_context(ctx);

    let res = spawn_tool
        .execute(&serde_json::json!({
            "prompt": "Check identity prompt",
            "worker_model": "flm-tiny-worker-compact",
            "allowed_tools": ["file_read", "spawn_subagent"],
            "wait": true
        }))
        .await
        .expect("single-task wave should succeed");

    let id_prompt = res["identity_prompt"]
        .as_str()
        .expect("identity_prompt string");
    assert!(
        id_prompt.contains("worker_model: flm-tiny-worker-compact"),
        "subagent_identity.tmpl.md must include worker_model field: {id_prompt}"
    );
    assert!(
        id_prompt.contains("no child subagents")
            || id_prompt.contains("Children cannot spawn subagents"),
        "subagent_identity.tmpl.md must forbid recursive spawning: {id_prompt}"
    );

    let tool_desc = render_tool_spawn_subagent_description();
    assert!(
        !tool_desc.contains("NOT WIRED YET"),
        "spawn_subagent.tmpl.md must not contain stale NOT WIRED YET text"
    );
    assert!(
        tool_desc.to_lowercase().contains("one scheduling wave"),
        "spawn_subagent.tmpl.md must document wave batching: {tool_desc}"
    );
}

#[tokio::test]
async fn test_model_roster_injection_gating_and_list_models_tool() {
    let rows = vec![
        ModelRosterRow {
            id: "edge0-8b".to_owned(),
            size_class: RosterModelSizeClass::Standard,
            residency: RosterModelResidency::Active,
            worker_fitness: RosterWorkerFitness::Usable,
            speed: RosterSpeedMeasurement::Measured {
                decode_tok_s: 18.0,
                swap_ms: 140,
            },
            context_window: "32k".to_owned(),
        },
        ModelRosterRow {
            id: "minicpm5-2b".to_owned(),
            size_class: RosterModelSizeClass::Compact,
            residency: RosterModelResidency::Parked,
            worker_fitness: RosterWorkerFitness::Preferred,
            speed: RosterSpeedMeasurement::Measured {
                decode_tok_s: 54.0,
                swap_ms: 85,
            },
            context_window: "8k".to_owned(),
        },
        ModelRosterRow {
            id: "gemma-4-e4b".to_owned(),
            size_class: RosterModelSizeClass::Standard,
            residency: RosterModelResidency::Unloaded,
            worker_fitness: RosterWorkerFitness::Usable,
            speed: RosterSpeedMeasurement::Unmeasured,
            context_window: "128k".to_owned(),
        },
        ModelRosterRow {
            id: "embedding-only-tiny".to_owned(),
            size_class: RosterModelSizeClass::Nano,
            residency: RosterModelResidency::Unloaded,
            worker_fitness: RosterWorkerFitness::Unsuitable("no tool calling".to_owned()),
            speed: RosterSpeedMeasurement::Unmeasured,
            context_window: "512".to_owned(),
        },
    ];

    // 1. Gated out (0 tokens) when spawn_subagent is disabled (e.g. inside child subagents)
    assert_eq!(render_model_roster_zone(&rows, false), "");

    // 2. Gated out (0 tokens) when fewer than 2 usable models exist
    assert_eq!(render_model_roster_zone(&rows[..1], true), "");

    // 3. Rendered when >= 2 usable models and spawn_subagent is enabled
    let rendered = render_model_roster_zone(&rows, true);
    assert!(rendered.contains("<model_roster>"));
    assert!(rendered.contains("minicpm5-2b"));
    assert!(rendered.contains("54 tok/s (swap ~85ms)"));
    assert!(rendered.contains("unmeasured"));
    assert!(
        !rendered.contains("embedding-only-tiny"),
        "unsuitable models must be excluded from <model_roster>"
    );

    // 4. Capped at MAX_MODEL_ROSTER_ROWS (8)
    let many_rows: Vec<ModelRosterRow> = (0..14)
        .map(|i| ModelRosterRow {
            id: format!("model-{i}"),
            size_class: RosterModelSizeClass::Compact,
            residency: RosterModelResidency::Unloaded,
            worker_fitness: RosterWorkerFitness::Preferred,
            speed: RosterSpeedMeasurement::Unmeasured,
            context_window: "32k".to_owned(),
        })
        .collect();
    let capped = render_model_roster_zone(&many_rows, true);
    let table_rows_count = capped
        .lines()
        .filter(|line| line.starts_with("| model-"))
        .count();
    assert_eq!(table_rows_count, MAX_MODEL_ROSTER_ROWS);

    // 5. ListModelsTool (Permission::Pure)
    let list_tool = ListModelsTool::from_rows(rows);
    assert_eq!(list_tool.name().as_str(), TOOL_NAME_LIST_MODELS);
    assert_eq!(list_tool.permission(), Permission::Pure);

    let compact_only = list_tool
        .execute(&serde_json::json!({ "size_class": "compact" }))
        .await
        .expect("list_models should succeed");
    assert_eq!(compact_only["count"], 1);
    assert_eq!(compact_only["models"][0]["id"], "minicpm5-2b");
    assert_eq!(
        RoutingReason::CostModelFavourable.as_str(),
        "cost_model_favourable"
    );
}
