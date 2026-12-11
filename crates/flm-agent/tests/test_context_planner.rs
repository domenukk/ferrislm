// verification-level: V5
#![forbid(unsafe_code)]
//! Comprehensive tests for `ContextPlanner` & Compaction.
//!
//! Verifies the token budget equation, multi-stage compaction order (dropping reasoning ->
//! degrading tool results -> rolling turns into summary node), preservation of pinned system
//! prompt and active turn, hard `ContextExhausted` rejection, and `ContextCompacted` event emission.
#![cfg(test)]

mod workspace_support;

use std::sync::Arc;

use flm_agent::{
    AgentLoop, AgentLoopEvent, BackendCaps, CharTokenEstimator, ContentPart,
    ContextBudgetBreakdown, ContextBudgetConfig, ContextError, ContextPlanner, ExecutionPath,
    FinishReason, GenerateFuture, GenerateRequest, GenerationHandle, InferenceBackend, Message,
    MessageId, MessageMeta, NextEventFuture, Policy, Role, TokenCount, TokenCounter, TokenEvent,
    Tool, ToolCallId, ToolRegistry,
    names::{SUMMARY_MESSAGE_PREFIX, TOOL_RESULT_ELIDED_PREFIX},
    tools::CalculatorTool,
};

#[derive(Debug, Clone)]
struct StaticMockBackend {
    caps: BackendCaps,
    text: String,
}

impl StaticMockBackend {
    fn new(text: &str) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(4096),
                execution_path: ExecutionPath::Mock,
            },
            text: text.to_owned(),
        }
    }
}

#[derive(Debug)]
struct StaticHandle {
    text: String,
    done: bool,
}

impl GenerationHandle for StaticHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let ev = if self.done {
            None
        } else {
            self.done = true;
            Some(TokenEvent::Content(self.text.clone()))
        };
        Box::pin(async move { ev })
    }

    fn abort(&mut self) {
        self.done = true;
    }
}

impl InferenceBackend for StaticMockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let text = self.text.clone();
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(StaticHandle { text, done: false });
            Ok(handle)
        })
    }
}

fn create_message(role: Role, id: &str, content: Vec<ContentPart>) -> Message {
    Message {
        id: MessageId::new(id),
        role,
        content,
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

#[test]
fn test_context_budget_equation_and_breakdown_math() {
    let config = ContextBudgetConfig::new(4096, 512, 64);
    assert_eq!(config.reserved_tokens(), 576);
    assert_eq!(config.available_tokens(), 3520);

    let breakdown = ContextBudgetBreakdown {
        system_tokens: 100,
        tools_tokens: 400,
        summary_tokens: 20,
        history_tokens: 3100,
        total_used_tokens: 3620,
        available_tokens: 3520,
        max_context_tokens: 4096,
    };

    assert!(breakdown.exceeds_budget());
    assert_eq!(breakdown.overflow_tokens(), 100);
}

#[test]
fn test_char_token_estimator_calculations() {
    let estimator = CharTokenEstimator;
    assert_eq!(estimator.count_tokens(""), 0);
    assert_eq!(estimator.count_tokens("abcd"), 1);
    assert_eq!(estimator.count_tokens("abcde"), 2);
    assert_eq!(estimator.count_tokens("12345678"), 2);
}

#[test]
fn test_no_compaction_needed_within_budget() -> Result<(), ContextError> {
    let planner = ContextPlanner::default();
    let messages = vec![
        create_message(
            Role::System,
            "sys",
            vec![ContentPart::Text(
                concat!("You are ", "an assistant").into(),
            )],
        ),
        create_message(
            Role::User,
            "u1",
            vec![ContentPart::Text("Hello world".into())],
        ),
    ];
    let tools = vec![CalculatorTool::new().spec().clone()];

    let (compacted, event) = planner.plan_and_compact(&messages, &tools)?;
    assert_eq!(compacted.len(), messages.len());
    assert!(
        event.is_none(),
        "no compaction event should be emitted when within budget"
    );
    Ok(())
}

#[test]
fn test_compaction_drops_historical_reasoning_first() -> Result<(), ContextError> {
    // Config: small budget (100 tokens available)
    let config = ContextBudgetConfig::new(200, 80, 20); // available = 100
    let planner = ContextPlanner::new(config, Arc::new(CharTokenEstimator));

    let long_reasoning = "R".repeat(500); // 125 tokens
    let messages = vec![
        create_message(
            Role::System,
            "sys",
            vec![ContentPart::Text("Short system".into())],
        ),
        create_message(
            Role::Assistant,
            "a1",
            vec![
                ContentPart::Reasoning(long_reasoning),
                ContentPart::Text("Brief answer".into()),
            ],
        ),
        create_message(
            Role::User,
            "u2",
            vec![ContentPart::Text("Next prompt".into())],
        ),
    ];
    let tools = vec![];

    let (compacted, event) = planner.plan_and_compact(&messages, &tools)?;
    assert!(event.is_some());
    let ev = event.unwrap();
    assert_eq!(ev.evicted_turns, 0);
    assert!(!ev.summary_generated);

    // Verify reasoning was stripped from assistant message
    let asst_msg = compacted
        .iter()
        .find(|m| m.id.as_str() == "a1")
        .expect("a1 exists");
    let has_reasoning = asst_msg
        .content
        .iter()
        .any(|p| matches!(p, ContentPart::Reasoning(_)));
    assert!(
        !has_reasoning,
        "historical reasoning must be dropped during compaction"
    );
    Ok(())
}

#[test]
fn test_compaction_degrades_old_tool_results() -> Result<(), ContextError> {
    let config = ContextBudgetConfig::new(300, 150, 30); // available = 120
    let planner = ContextPlanner::new(config, Arc::new(CharTokenEstimator));

    let large_tool_output = "X".repeat(400); // 100 tokens
    let messages = vec![
        create_message(
            Role::System,
            "sys",
            vec![ContentPart::Text("System".into())],
        ),
        create_message(
            Role::User,
            "u1",
            vec![ContentPart::Text("Run query".into())],
        ),
        create_message(
            Role::Tool,
            "tool_res_1",
            vec![ContentPart::ToolResult {
                id: ToolCallId::new("call_1"),
                output: large_tool_output,
                is_error: false,
            }],
        ),
        create_message(
            Role::User,
            "u2",
            vec![ContentPart::Text("Latest user message".into())],
        ),
    ];
    let tools = vec![];

    let (compacted, event) = planner.plan_and_compact(&messages, &tools)?;
    assert!(event.is_some());

    let tool_msg = compacted
        .iter()
        .find(|m| m.id.as_str() == "tool_res_1")
        .expect("tool message exists");
    let is_elided = tool_msg.content.iter().any(|p| match p {
        ContentPart::ToolResult { output, .. } => output.starts_with(TOOL_RESULT_ELIDED_PREFIX),
        _ => false,
    });
    assert!(
        is_elided,
        "large tool result must be degraded to elided placeholder"
    );
    Ok(())
}

fn create_multi_turn_compaction_history() -> Vec<Message> {
    vec![
        create_message(
            Role::System,
            "sys",
            vec![ContentPart::Text("Pinned system instruction".into())],
        ),
        create_message(
            Role::User,
            "u1",
            vec![ContentPart::Text(
                "Turn 1 user request: please analyze dataset Alpha in detail".repeat(3),
            )],
        ),
        create_message(
            Role::Assistant,
            "a1",
            vec![ContentPart::Text(
                "Turn 1 response: dataset Alpha analysis result data".repeat(3),
            )],
        ),
        create_message(
            Role::User,
            "u2",
            vec![ContentPart::Text(
                "Turn 2 user request: please analyze dataset Beta".repeat(3),
            )],
        ),
        create_message(
            Role::Assistant,
            "a2",
            vec![ContentPart::Text(
                "Turn 2 response: dataset Beta result data".repeat(3),
            )],
        ),
        create_message(
            Role::User,
            "u3_latest",
            vec![ContentPart::Text(
                "Turn 3 user: now compare Alpha and Beta".into(),
            )],
        ),
    ]
}

fn assert_compaction_invariants(compacted: &[Message], ev: &flm_agent::ContextCompactedEvent) {
    assert!(ev.evicted_turns >= 1, "at least one turn must be evicted");
    assert!(
        ev.summary_generated,
        "rolling summary node must be generated"
    );

    // 1. Pinned system instruction preserved
    assert_eq!(compacted.first().map(|m| m.id.as_str()), Some("sys"));
    // 2. Summary node injected
    let has_summary_node = compacted
        .iter()
        .any(|m| m.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX));
    assert!(
        has_summary_node,
        "compacted context must contain summary node"
    );
    // 3. Latest user message preserved
    let has_latest = compacted.iter().any(|m| m.id.as_str() == "u3_latest");
    assert!(has_latest, "latest user message must never be evicted");
}

#[test]
fn test_compaction_rolls_oldest_turns_into_summary_node_and_evicts() -> Result<(), ContextError> {
    let config = ContextBudgetConfig::new(300, 100, 20); // available = 180
    let planner = ContextPlanner::new(config, Arc::new(CharTokenEstimator));

    let messages = create_multi_turn_compaction_history();
    let tools = vec![];

    let (compacted, event) = planner.plan_and_compact(&messages, &tools)?;
    assert!(event.is_some());
    let ev = event.unwrap();
    assert_compaction_invariants(&compacted, &ev);
    Ok(())
}

#[test]
fn test_context_exhausted_error_when_system_and_tools_exceed_capacity() {
    let config = ContextBudgetConfig::new(100, 50, 10); // available = 40
    let planner = ContextPlanner::new(config, Arc::new(CharTokenEstimator));

    let huge_system = "S".repeat(300); // 75 tokens > available 40
    let messages = vec![
        create_message(Role::System, "sys", vec![ContentPart::Text(huge_system)]),
        create_message(Role::User, "u1", vec![ContentPart::Text("Hi".into())]),
    ];
    let tools = vec![CalculatorTool::new().spec().clone()];

    let result = planner.plan_and_compact(&messages, &tools);
    assert!(
        result.is_err(),
        "must reject with ContextExhausted error without silent truncation"
    );
    match result.unwrap_err() {
        ContextError::ContextExhausted {
            system_tokens,
            available_tokens,
            ..
        } => {
            assert!(system_tokens > available_tokens);
        }
        ContextError::CompactionFailed(msg) => {
            panic!("unexpected compaction error: {msg}");
        }
    }
}

#[tokio::test]
async fn test_agent_loop_with_context_planner_emits_compaction_event() {
    let mut registry = ToolRegistry::new(Policy::default_desktop());
    let calc = Arc::new(CalculatorTool::new());
    registry.register_arc(calc).expect("register calc");

    let config = ContextBudgetConfig::new(800, 80, 20); // available = 700 (pre=780 -> post=657)
    let planner = ContextPlanner::new(config, Arc::new(CharTokenEstimator));

    let agent_loop = AgentLoop::new(workspace_support::with_test_workspace(registry))
        .with_context_planner(planner);
    let backend = StaticMockBackend::new("Compacted generation answer.");

    let long_history_user = "Analyze historical topic in extreme detail: ".repeat(15);
    let initial_messages = vec![
        create_message(
            Role::System,
            "sys",
            vec![ContentPart::Text(
                concat!("You are ", "an expert agent.").into(),
            )],
        ),
        create_message(Role::User, "u1", vec![ContentPart::Text(long_history_user)]),
        create_message(
            Role::Assistant,
            "a1",
            vec![ContentPart::Text("Historical analysis part 1.".repeat(25))],
        ),
        create_message(
            Role::User,
            "u2",
            vec![ContentPart::Text("What is the main conclusion?".into())],
        ),
    ];

    let mut compaction_events = Vec::new();
    let outcome = agent_loop
        .run_with_events(&backend, initial_messages, |ev| {
            if let AgentLoopEvent::ContextCompacted(c) = ev {
                compaction_events.push(c);
            }
        })
        .await;

    assert_eq!(outcome.finish_reason, FinishReason::Stop);
    assert!(
        !compaction_events.is_empty(),
        "compaction event must be emitted by AgentLoop"
    );
    let event = &compaction_events[0];
    assert!(event.before_tokens > event.after_tokens);
}

#[test]
fn test_t0_baseline_context_inspector_never_reports_zero_percent() {
    use flm_agent::skills::SkillMetadata;

    let planner = ContextPlanner::new(
        ContextBudgetConfig::new(32768, 2048, 256),
        Arc::new(CharTokenEstimator),
    );
    let tools = vec![CalculatorTool::new().spec().clone()];
    let skills = vec![
        SkillMetadata {
            name: "git-workflow".to_owned(),
            description: "Guides git commit, branch, and status operations.".to_owned(),
            allowed_tools: vec!["shell".to_owned()],
        },
        SkillMetadata {
            name: "code-search".to_owned(),
            description: "Search symbols and files in the repository.".to_owned(),
            allowed_tools: Vec::new(),
        },
    ];
    let loaded_skill_bodies = vec![(
        "git-workflow".to_owned(),
        "# Git Workflow Skill\nCommit and branch helpers.".repeat(10),
    )];

    // Even at t=0 with zero user/assistant messages (`&[]`), inspect_context accounts for
    // Zone 0 (System Prompt + Tool Schemas + Skills Catalog/Bodies) and Zone 1a (Memories/Bookmarks/Workspace).
    let report = planner.inspect_context(&flm_agent::context::inspector::ContextInspectionInput {
        system_instructions: Some("You are ferrisLM, a sovereign on-device agent."),
        tools: &tools,
        skills: &skills,
        loaded_skill_bodies: &loaded_skill_bodies,
        memories_and_workspace: Some("Pinned memory: prefer strong types and zero silent fallbacks.\nWorkspace: workspace/ferrislm"),
        bookmarks: None,
        messages: &[],
    });

    assert!(
        report.baseline_tokens > 0,
        "t=0 baseline tokens must never be 0 when system prompt, tools, or skills are registered"
    );
    assert_eq!(
        report.total_used_tokens, report.baseline_tokens,
        "at t=0, total_used_tokens must equal baseline_tokens"
    );
    assert!(report.system_instructions_tokens > 0);
    assert!(report.tools_tokens > 0);
    assert!(report.skills_tokens > 0);
    assert!(report.memories_and_workspace_tokens > 0);
    assert_eq!(report.per_tool_usage.len(), 1);
    assert_eq!(report.per_skill_usage.len(), 3); // 2 catalog entries + 1 loaded SKILL.md body
    assert!(report.utilization_pct() > 0.0);
    assert!(report.baseline_pct() > 0.0);
}

#[test]
fn test_on_demand_compaction_modes_and_fine_tuned_policy() {
    use flm_agent::{CompactionPolicyConfig, CompactionStageMode, OnDemandCompactionOptions};

    let policy = CompactionPolicyConfig {
        auto_compact_trigger_pct: 75,
        preserved_recent_turns: 2,
        min_elided_tool_result_bytes: 128,
        strip_historical_reasoning: true,
        elide_unbookmarked_tool_results: true,
        preserve_salient_user_prompts: true,
    };
    let planner = ContextPlanner::new(
        ContextBudgetConfig::new(4096, 512, 64),
        Arc::new(CharTokenEstimator),
    )
    .with_compaction_policy(policy);

    let messages = vec![
        create_message(
            Role::System,
            "sys",
            vec![ContentPart::Text("Pinned system rule".into())],
        ),
        create_message(
            Role::User,
            "u1",
            vec![ContentPart::Text(
                "First user question about architecture".into(),
            )],
        ),
        create_message(
            Role::Assistant,
            "a1",
            vec![
                ContentPart::Reasoning("Long chain of thought ".repeat(25)),
                ContentPart::Text("First assistant answer".into()),
            ],
        ),
        create_message(
            Role::Tool,
            "t1",
            vec![ContentPart::ToolResult {
                id: ToolCallId::new("call_1"),
                output: "T".repeat(600),
                is_error: false,
            }],
        ),
        create_message(
            Role::User,
            "u2",
            vec![ContentPart::Text("Second user follow-up".into())],
        ),
    ];
    let tools = vec![CalculatorTool::new().spec().clone()];

    // 1. StripReasoningOnly on demand (even though total tokens < 4096 budget!)
    let (after_reasoning, ev_reasoning) = planner.compact_on_demand(
        &messages,
        &tools,
        None,
        &OnDemandCompactionOptions {
            mode: CompactionStageMode::StripReasoningOnly,
            target_utilization_pct: None,
        },
    );
    assert!(ev_reasoning.before_tokens > ev_reasoning.after_tokens);
    let has_reasoning = after_reasoning
        .iter()
        .flat_map(|m| &m.content)
        .any(|p| matches!(p, ContentPart::Reasoning(_)));
    assert!(
        !has_reasoning,
        "StripReasoningOnly must strip <think> traces immediately"
    );

    // 2. ElideToolOutputs on demand
    let (after_tools, ev_tools) = planner.compact_on_demand(
        &messages,
        &tools,
        None,
        &OnDemandCompactionOptions {
            mode: CompactionStageMode::ElideToolOutputs { min_bytes: 128 },
            target_utilization_pct: None,
        },
    );
    assert!(ev_tools.before_tokens > ev_tools.after_tokens);
    let tool_elided = after_tools.iter().flat_map(|m| &m.content).any(|p| {
        matches!(
            p,
            ContentPart::ToolResult { output, .. } if output.starts_with(TOOL_RESULT_ELIDED_PREFIX)
        )
    });
    assert!(
        tool_elided,
        "ElideToolOutputs must replace bulky tool outputs"
    );

    // 3. SummarizeHistory on demand keeping 1 recent turn
    let (after_sum, ev_sum) = planner.compact_on_demand(
        &messages,
        &tools,
        None,
        &OnDemandCompactionOptions {
            mode: CompactionStageMode::SummarizeHistory {
                keep_recent_turns: 1,
                custom_focus: Some("architecture decisions".to_owned()),
            },
            target_utilization_pct: None,
        },
    );
    assert!(ev_sum.summary_generated);
    assert!(ev_sum.evicted_turns >= 1);
    assert!(
        after_sum
            .iter()
            .any(|m| m.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX))
    );
}

#[test]
fn test_context_visualization_13_categories_and_cli_rendering() {
    use flm_agent::{ContextCategoryKind, DEFAULT_CONTEXT_BAR_WIDTH, SkillMetadata};

    let planner = ContextPlanner::new(
        ContextBudgetConfig::new(8192, 512, 128),
        Arc::new(CharTokenEstimator),
    );
    let tools = vec![CalculatorTool::new().spec().clone()];
    let skills = vec![SkillMetadata {
        name: "rust_audit".to_owned(),
        description: "Audit Rust crates for zero unsafe and zero dead code".to_owned(),
        allowed_tools: vec!["file_read".to_owned(), "grep".to_owned()],
    }];
    let loaded_skills = vec![(
        "rust_audit".to_owned(),
        "# Rust Audit Skill\nAlways run clippy and check_file_lengths.".to_owned(),
    )];
    let messages = vec![
        create_message(
            Role::System,
            format!("{SUMMARY_MESSAGE_PREFIX}node").as_str(),
            vec![ContentPart::Text(
                "[Previous conversation summary: User asked to audit crates.]".into(),
            )],
        ),
        create_message(
            Role::User,
            "u1",
            vec![ContentPart::Text(
                "Inspect crates/flm-agent/src/context".into(),
            )],
        ),
        create_message(
            Role::Assistant,
            "a1",
            vec![
                ContentPart::Reasoning("Let's check budget.rs and inspector.rs first.".into()),
                ContentPart::ToolCall {
                    id: ToolCallId::new("call_1"),
                    name: "file_read".into(),
                    arguments: r#"{"path":"crates/flm-agent/src/context/mod.rs"}"#.into(),
                },
                ContentPart::Text("Reading context module now.".into()),
            ],
        ),
        create_message(
            Role::Tool,
            "t1",
            vec![ContentPart::ToolResult {
                id: ToolCallId::new("call_1"),
                output:
                    "pub mod budget;\npub mod inspector;\npub mod planner;\npub mod visualizer;"
                        .into(),
                is_error: false,
            }],
        ),
    ];

    let report = planner.inspect_context(&flm_agent::context::ContextInspectionInput {
        system_instructions: Some("You are ferrisLM, an on-device Rust AI assistant."),
        tools: &tools,
        skills: &skills,
        loaded_skill_bodies: &loaded_skills,
        memories_and_workspace: Some("workspace_root=/tmp/ferrislm-rs"),
        bookmarks: None,
        messages: &messages,
    });

    assert!(report.system_instructions_tokens > 0);
    assert!(report.tools_tokens > 0);
    assert!(report.skills_index_tokens > 0);
    assert!(report.skills_loaded_tokens > 0);
    assert_eq!(
        report.skills_tokens,
        report.skills_index_tokens + report.skills_loaded_tokens
    );
    assert!(report.memories_and_workspace_tokens > 0);
    assert!(report.summary_tokens > 0);
    assert!(report.user_prompts_tokens > 0);
    assert!(report.assistant_responses_tokens > 0);
    assert!(report.reasoning_tokens > 0);
    assert!(report.tool_calls_tokens > 0);
    assert!(report.tool_results_tokens > 0);
    assert_eq!(
        report.dialogue_tokens,
        report.user_prompts_tokens + report.assistant_responses_tokens + report.tool_calls_tokens
    );
    assert!(report.free_tokens > 0);

    let viz = report.build_visualization(DEFAULT_CONTEXT_BAR_WIDTH);
    assert_eq!(viz.segments.len(), 13);
    assert_eq!(viz.segments[0].kind, ContextCategoryKind::SystemPrompt);
    assert_eq!(viz.segments[9].kind, ContextCategoryKind::ToolCalls);
    assert!(viz.segments[9].tokens > 0);

    let md = viz.render_markdown();
    assert!(md.contains("### Context Window Visualization"));
    assert!(md.contains("System Prompt & Rules"));
    assert!(md.contains("Skills Catalog Index"));
    assert!(md.contains("Loaded SKILL.md Bodies"));
    assert!(md.contains("User Prompts"));
    assert!(md.contains("Assistant Responses"));
    assert!(md.contains("Thinking / Reasoning (<think>)"));
    assert!(md.contains("Tool Calls (Args)"));
    assert!(md.contains("Tool Results (Observations)"));

    let cli_ansi = viz.render_cli_table(true);
    assert!(cli_ansi.contains("CONTEXT WINDOW VISUALIZATION"));
    assert!(cli_ansi.contains("Auto-compact trigger:"));
}

#[test]
fn test_context_bytes_and_on_demand_drilldown_and_sdk() {
    let report = ContextPlanner::inspect_baseline_default(131_072, true);
    assert!(report.system_instructions_tokens > 0);
    assert!(report.system_instructions_bytes > 0);
    assert!(report.tools_tokens > 0);
    assert!(report.tools_bytes > 0);
    assert!(report.skills_tokens > 0);
    assert!(report.skills_bytes > 0);
    assert!(report.memories_and_workspace_tokens > 0);
    assert!(report.memories_and_workspace_bytes > 0);
    assert!(report.baseline_bytes > 0);
    assert_eq!(report.total_used_bytes, report.baseline_bytes);
    assert!(report.per_tool_usage.iter().all(|t| t.bytes > 0));
    assert!(report.per_skill_usage.iter().all(|s| s.bytes > 0));

    let sys_detail = ContextPlanner::inspect_baseline_drilldown(131_072, true, "system")
        .expect("system drilldown must resolve");
    assert_eq!(sys_detail.target, "system");
    assert!(sys_detail.tokens > 0);
    assert!(sys_detail.bytes > 0);
    assert_ne!(sys_detail.body.trim(), "");

    let skill_detail = ContextPlanner::inspect_baseline_drilldown(131_072, true, "code_review")
        .expect("code_review skill drilldown must resolve");
    assert_eq!(skill_detail.target, "code_review");
    assert!(skill_detail.tokens > 0);
    assert!(skill_detail.bytes > 0);
    assert!(skill_detail.body.contains("code_review"));

    let first_tool_name = report.per_tool_usage[0].name.clone();
    let tool_detail = ContextPlanner::inspect_baseline_drilldown(131_072, true, &first_tool_name)
        .expect("tool drilldown must resolve");
    assert_eq!(tool_detail.target, first_tool_name);
    assert!(tool_detail.tokens > 0);
    assert!(tool_detail.bytes > 0);
    assert!(tool_detail.body.contains("```json"));

    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let agent = rt.block_on(async {
        flm_agent::sdk::AgyBridge::builder()
            .with_backend(Arc::new(StaticMockBackend::new("ok")))
            .build()
            .expect("build bridge")
            .agent(flm_agent::sdk::SdkAgentConfig::default())
            .build()
            .await
            .expect("build agent")
    });
    let sdk_report = agent.inspect_context();
    assert!(sdk_report.system_instructions_bytes > 0);
    assert!(sdk_report.tools_bytes > 0);
    assert!(sdk_report.skills_bytes > 0);
    let sdk_drilldown = agent
        .inspect_context_drilldown("skills")
        .expect("SDK skills drilldown must resolve");
    assert!(sdk_drilldown.bytes > 0);
    assert!(sdk_drilldown.title.contains("Skills Catalog"));
    assert!(sdk_drilldown.body.contains("code_review"));
}
