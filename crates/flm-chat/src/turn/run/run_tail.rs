//! Submodule `run_tail` extracted from `run.rs` (`L113.B`).

pub(super) use super::*;

impl RunSnapshot {
    /// Creates a new initial point-in-time snapshot for a run ID and spec (`L76.D.4`).
    #[must_use]
    pub fn new(id: RunId, spec: RunSpec) -> Self {
        let now = current_timestamp_secs();
        Self {
            id,
            turn_id: None,
            spec,
            status: RunStatus::Queued { position: 0 },
            created_at: now,
            updated_at: now,
            prompt_tokens: 0,
            completion_tokens: 0,
            spend: RunSpend::default(),
            ttft_ms: None,
            tok_per_sec: None,
            error: None,
            budget: Some(RunBudget {
                max_tokens: DEFAULT_RUN_MAX_TOKENS,
                max_tool_calls: DEFAULT_RUN_MAX_TOOL_CALLS,
                max_wall_clock_ms: DEFAULT_RUN_MAX_WALL_CLOCK_MS,
            }),
            result_contract: None,
            capability_set: Some(CapabilitySet::full()),
        }
    }

    /// Aggregates a slice of [`RunSnapshot`]s into a [`SwarmActivitySummary`] in Rust.
    #[must_use]
    pub fn summarize_swarm(runs: &[Self]) -> SwarmActivitySummary {
        let mut active_runs: u32 = 0;
        let mut queued_runs: u32 = 0;
        let mut aggregate_tok_per_sec: f32 = 0.0;
        let mut ttft_sum: f32 = 0.0;
        let mut ttft_count: u32 = 0;

        for run in runs {
            if run.status.is_in_flight() {
                active_runs = active_runs.saturating_add(1);
            }
            if matches!(run.status, RunStatus::Queued { .. }) {
                queued_runs = queued_runs.saturating_add(1);
            }
            if matches!(run.status, RunStatus::Running)
                && let Some(tps) = run.tok_per_sec
                && tps > 0.0
            {
                aggregate_tok_per_sec += tps;
            }
            if run.status.is_in_flight()
                && let Some(ttft) = run.ttft_ms
                && ttft > 0.0
            {
                ttft_sum += ttft;
                ttft_count = ttft_count.saturating_add(1);
            }
        }

        let effective_count = active_runs.max(1);
        let agent_label = if effective_count == 1 {
            "1 agent".to_owned()
        } else {
            format!("{effective_count} agents")
        };
        let display_label = if aggregate_tok_per_sec > 0.0 {
            format!("{agent_label} · {aggregate_tok_per_sec:.1} tok/s")
        } else if active_runs > 0 {
            format!("{agent_label} · active")
        } else {
            agent_label
        };

        SwarmActivitySummary {
            active_runs,
            queued_runs,
            aggregate_tok_per_sec,
            mean_ttft_ms: if ttft_count > 0 {
                let count_f32 =
                    u16::try_from(ttft_count).map_or_else(|_err| f32::from(u16::MAX), f32::from);
                Some(ttft_sum / count_f32)
            } else {
                None
            },
            display_label,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_swarm_activity_summary_and_run_registry_hierarchy() {
        let registry = RunRegistry::new();
        let idle = registry.activity_summary().await;
        assert_eq!(idle.active_runs, 0);
        assert_eq!(idle.display_label, "1 agent");

        let conv = ConversationId::new("conv_swarm_1");
        let branch = BranchId::new("main");
        let root_id = RunId::new("run_root_1");
        let root_spec = RunSpec::standard(conv.clone(), branch.clone());
        let root_handle = RunHandle::new(root_id.clone(), TurnId::new("turn_1"), root_spec);
        registry.register(Arc::clone(&root_handle.snapshot)).await;
        registry.update_status(&root_id, RunStatus::Running).await;
        registry
            .update_metrics(&root_id, Some(120), Some(45), Some(100.0), Some(24.8))
            .await;

        let child_id = RunId::new("run_child_1");
        let child_spec = RunSpec::new(
            conv,
            branch,
            ModelRef::default_local(),
            RunPriority::Background,
            SessionExecutionMode::Standard,
            Some(root_id.clone()),
        );
        let child_handle = RunHandle::new(child_id.clone(), TurnId::new("turn_2"), child_spec);
        registry.register(Arc::clone(&child_handle.snapshot)).await;
        registry.update_status(&child_id, RunStatus::Running).await;
        registry
            .update_metrics(&child_id, Some(60), Some(20), Some(120.0), Some(15.0))
            .await;

        let summary = registry.activity_summary().await;
        assert_eq!(summary.active_runs, 2);
        assert_eq!(summary.queued_runs, 0);
        assert!((summary.aggregate_tok_per_sec - 39.8).abs() < 1e-3);
        assert_eq!(summary.mean_ttft_ms, Some(110.0));
        assert_eq!(summary.display_label, "2 agents · 39.8 tok/s");

        let children = registry.children_of(&root_id).await;
        assert_eq!(children.len(), 1);
        assert_eq!(children[0].id, child_id);
    }
}
