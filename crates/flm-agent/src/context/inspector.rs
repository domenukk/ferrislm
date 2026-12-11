#![forbid(unsafe_code)]
//! Deep-dive context inspector and stage-selective on-demand compaction.
//!
//! Provides `t = 0` baseline accounting plus per-tool, per-skill, and per-turn drilldown.

use crate::{
    bookmarks::BookmarkStore,
    context::{
        budget::{
            CompactionStageMode, ContextDrilldownDetail, ContextInspectorReport,
            ContextItemTokenUsage, ContextTurnTokenUsage, OnDemandCompactionOptions,
        },
        estimator::{
            estimate_content_part_tokens, estimate_message_tokens, estimate_tool_spec_tokens,
        },
        events::ContextCompactedEvent,
        planner::ContextPlanner,
    },
    message::{ContentPart, Message, Role},
    names::{SUMMARY_MESSAGE_PREFIX, TOOL_RESULT_ELIDED_PREFIX},
    skills::SkillMetadata,
    tool::ToolSpec,
};

/// Maximum characters stored in `ContextTurnTokenUsage::preview`.
const MAX_TURN_PREVIEW_CHARS: usize = 96;

/// Lowest `target_utilization_pct` honoured by `SmartAuto` on-demand compaction.
const MIN_TARGET_UTILIZATION_PCT: u8 = 10;

/// Highest `target_utilization_pct` honoured by `SmartAuto` on-demand compaction.
const MAX_TARGET_UTILIZATION_PCT: u8 = 95;

/// Denominator turning a percentage into a fraction.
const PERCENT_DENOMINATOR: u64 = 100;

/// Share of dialogue tokens assumed evictable beyond `preserved_recent_turns` (one half).
const EVICTABLE_DIALOGUE_DIVISOR: u32 = 2;

/// Bundled input parameters for [`ContextPlanner::inspect_context_input`].
#[derive(Debug, Clone, Copy)]
pub struct ContextInspectionInput<'a> {
    /// Optional explicit system instructions text (`Zone 0a`).
    pub system_instructions: Option<&'a str>,
    /// Active tool specifications (`Zone 0b`).
    pub tools: &'a [ToolSpec],
    /// Active skill metadata entries (`Zone 0c`).
    pub skills: &'a [SkillMetadata],
    /// Loaded skill instruction bodies (`(name, body)`).
    pub loaded_skill_bodies: &'a [(String, String)],
    /// Optional workspace / memory context block (`Zone 1`).
    pub memories_and_workspace: Option<&'a str>,
    /// Optional bookmark store (`Zone 1`).
    pub bookmarks: Option<&'a BookmarkStore>,
    /// Dialogue messages (`Zone 2`).
    pub messages: &'a [Message],
}

impl ContextPlanner {
    /// Builds a canonical `t = 0` baseline [`ContextInspectorReport`] using the built-in
    /// [`crate::registry::ToolRegistry`], system prompt, and built-in skills catalog.
    #[must_use]
    pub fn inspect_baseline_default(
        max_context_tokens: u32,
        supports_tools: bool,
    ) -> ContextInspectorReport {
        let cwd = std::env::current_dir().unwrap_or_else(|err| {
            tracing::debug!(error = %err, "current_dir failed in inspect_baseline_default; using '.'");
            std::path::PathBuf::from(".")
        });
        let registry =
            crate::registry::ToolRegistry::with_builtins(crate::policy::Policy::strict());
        let tool_specs = registry.tool_specs();
        let style = if supports_tools {
            crate::capabilities::ToolCallingStyle::Native
        } else {
            crate::capabilities::ToolCallingStyle::None
        };
        let rendered_sys = crate::prompts::render_agent_prompt(&registry, None, style);
        let skills: Vec<SkillMetadata> = crate::prompts::skills::SkillLoader::builtin_skills()
            .into_iter()
            .map(|e| e.metadata)
            .collect();
        let workspace_note = format!("workspace_root={}", cwd.display());
        let planner = Self::new(
            crate::context::budget::ContextBudgetConfig::new(
                max_context_tokens.max(4096),
                1024,
                256,
            ),
            std::sync::Arc::new(crate::context::estimator::CharTokenEstimator),
        );
        let mut report = planner.inspect_context_input(&ContextInspectionInput {
            system_instructions: Some(rendered_sys.header.as_str()),
            tools: &tool_specs,
            skills: &skills,
            loaded_skill_bodies: &[],
            memories_and_workspace: Some(&workspace_note),
            bookmarks: None,
            messages: &[],
        });
        if !supports_tools {
            report.tools_tokens = 0;
            report.tools_bytes = 0;
            report.baseline_tokens = report
                .system_instructions_tokens
                .saturating_add(report.skills_tokens)
                .saturating_add(report.memories_and_workspace_tokens);
            report.baseline_bytes = report
                .system_instructions_bytes
                .saturating_add(report.skills_bytes)
                .saturating_add(report.memories_and_workspace_bytes);
            report.total_used_tokens = report.baseline_tokens;
            report.total_used_bytes = report.baseline_bytes;
            report.free_tokens = report
                .available_tokens
                .saturating_sub(report.total_used_tokens);
        }
        report
    }

    /// Resolves an on-demand [`ContextDrilldownDetail`] against the default baseline environment.
    #[must_use]
    pub fn inspect_baseline_drilldown(
        max_context_tokens: u32,
        supports_tools: bool,
        target: &str,
    ) -> Option<ContextDrilldownDetail> {
        let cwd = std::env::current_dir().unwrap_or_else(|err| {
            tracing::debug!(error = %err, "current_dir failed in inspect_baseline_drilldown; using '.'");
            std::path::PathBuf::from(".")
        });
        let registry =
            crate::registry::ToolRegistry::with_builtins(crate::policy::Policy::strict());
        let tool_specs = registry.tool_specs();
        let style = if supports_tools {
            crate::capabilities::ToolCallingStyle::Native
        } else {
            crate::capabilities::ToolCallingStyle::None
        };
        let rendered_sys = crate::prompts::render_agent_prompt(&registry, None, style);
        let skills: Vec<SkillMetadata> = crate::prompts::skills::SkillLoader::builtin_skills()
            .into_iter()
            .map(|e| e.metadata)
            .collect();
        let workspace_note = format!("workspace_root={}", cwd.display());
        let planner = Self::new(
            crate::context::budget::ContextBudgetConfig::new(
                max_context_tokens.max(4096),
                1024,
                256,
            ),
            std::sync::Arc::new(crate::context::estimator::CharTokenEstimator),
        );
        planner.resolve_context_drilldown(
            &ContextInspectionInput {
                system_instructions: Some(rendered_sys.header.as_str()),
                tools: &tool_specs,
                skills: &skills,
                loaded_skill_bodies: &[],
                memories_and_workspace: Some(&workspace_note),
                bookmarks: None,
                messages: &[],
            },
            target,
        )
    }

    /// Computes a full itemized [`ContextInspectorReport`] across `Zone 0`, `Zone 1`, and `Zone 2`.
    ///
    /// Even when `messages` is empty (`t = 0`), this method accounts for baseline tokens consumed
    /// by `system_instructions`, `tools`, `skills`, and `memories_and_workspace`.
    #[must_use]
    pub fn inspect_context(&self, input: &ContextInspectionInput<'_>) -> ContextInspectorReport {
        self.inspect_context_input(input)
    }

    /// Computes a full itemized [`ContextInspectorReport`] from a [`ContextInspectionInput`] bundle.
    #[must_use]
    pub fn inspect_context_input(
        &self,
        input: &ContextInspectionInput<'_>,
    ) -> ContextInspectorReport {
        let ContextInspectionInput {
            system_instructions,
            tools,
            skills,
            loaded_skill_bodies,
            memories_and_workspace,
            bookmarks,
            messages,
        } = *input;
        let counter = self.counter();

        // 1. Zone 0a: System instructions (either from explicit `system_instructions` or from `Role::System` messages).
        let mut system_instructions_bytes: usize = system_instructions
            .filter(|s| !s.trim().is_empty())
            .map_or(0, str::len);
        let mut system_instructions_tokens: u32 = system_instructions
            .filter(|s| !s.trim().is_empty())
            .map_or(0, |s| counter.count_tokens(s));

        // 2 & 3. Zone 0b & 0c: Tool schemas and Skills catalog metadata + loaded SKILL.md bodies.
        let (per_tool_usage, tools_tokens, per_skill_usage, skills_tokens) =
            measure_tools_and_skills_usage(tools, skills, loaded_skill_bodies, counter);

        // 4. Zone 1a: Pinned memories, bookmarks, and workspace context (`<project_context>`).
        let mut memories_and_workspace_bytes: usize = memories_and_workspace
            .filter(|s| !s.trim().is_empty())
            .map_or(0, str::len);
        let mut memories_and_workspace_tokens: u32 = memories_and_workspace
            .filter(|s| !s.trim().is_empty())
            .map_or(0, |s| counter.count_tokens(s));
        if let Some(bm) = bookmarks {
            let bm_xml = bm.format_xml_block();
            if !bm_xml.trim().is_empty() {
                memories_and_workspace_tokens =
                    memories_and_workspace_tokens.saturating_add(counter.count_tokens(&bm_xml));
                memories_and_workspace_bytes =
                    memories_and_workspace_bytes.saturating_add(bm_xml.len());
            }
        }

        // 5. Zone 1b & Zone 2: Walk messages to classify system/summary/reasoning/tool-calls/tool-results/dialogue.
        let min_elide_bytes = self.compaction_policy().min_elided_tool_result_bytes;
        let mut summary_tokens: u32 = 0;
        let mut summary_bytes: usize = 0;
        let mut reasoning_tokens: u32 = 0;
        let mut reasoning_bytes: usize = 0;
        let mut tool_calls_tokens: u32 = 0;
        let mut tool_calls_bytes: usize = 0;
        let mut tool_results_tokens: u32 = 0;
        let mut tool_results_bytes: usize = 0;
        let mut elidable_tool_results_tokens: u32 = 0;
        let mut user_prompts_tokens: u32 = 0;
        let mut user_prompts_bytes: usize = 0;
        let mut assistant_responses_tokens: u32 = 0;
        let mut assistant_responses_bytes: usize = 0;
        let mut per_turn_usage: Vec<ContextTurnTokenUsage> = Vec::with_capacity(messages.len());

        for msg in messages {
            let msg_total = estimate_message_tokens(msg, counter);
            if msg.role == Role::System {
                let sys_bytes: usize = msg
                    .content
                    .iter()
                    .map(|part| match part {
                        ContentPart::Text(t) | ContentPart::Reasoning(t) => t.len(),
                        ContentPart::ToolCall {
                            id,
                            name,
                            arguments,
                        } => id.as_str().len() + name.as_str().len() + arguments.len(),
                        ContentPart::ToolResult { id, output, .. } => {
                            id.as_str().len() + output.len()
                        }
                    })
                    .sum();
                if msg.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX) {
                    summary_tokens = summary_tokens.saturating_add(msg_total);
                    summary_bytes = summary_bytes.saturating_add(sys_bytes);
                } else if system_instructions.is_none() {
                    // Only add Role::System message to `system_instructions_tokens` if an explicit
                    // `system_instructions` baseline wasn't already supplied.
                    system_instructions_tokens =
                        system_instructions_tokens.saturating_add(msg_total);
                    system_instructions_bytes = system_instructions_bytes.saturating_add(sys_bytes);
                }
                continue;
            }

            let turn_summary =
                inspect_non_system_turn(msg, msg_total, counter, bookmarks, min_elide_bytes);
            tool_calls_tokens = tool_calls_tokens.saturating_add(turn_summary.call_tokens);
            tool_calls_bytes = tool_calls_bytes.saturating_add(turn_summary.call_bytes);
            tool_results_tokens = tool_results_tokens.saturating_add(turn_summary.result_tokens);
            tool_results_bytes = tool_results_bytes.saturating_add(turn_summary.result_bytes);
            elidable_tool_results_tokens =
                elidable_tool_results_tokens.saturating_add(turn_summary.elidable_result_tokens);
            reasoning_tokens = reasoning_tokens.saturating_add(turn_summary.turn.reasoning_tokens);
            reasoning_bytes = reasoning_bytes.saturating_add(turn_summary.reasoning_bytes);
            match msg.role {
                Role::User => {
                    user_prompts_tokens =
                        user_prompts_tokens.saturating_add(turn_summary.turn.text_tokens);
                    user_prompts_bytes = user_prompts_bytes.saturating_add(turn_summary.text_bytes);
                }
                Role::Assistant => {
                    assistant_responses_tokens =
                        assistant_responses_tokens.saturating_add(turn_summary.turn.text_tokens);
                    assistant_responses_bytes =
                        assistant_responses_bytes.saturating_add(turn_summary.text_bytes);
                }
                Role::Tool | Role::System => {}
            }
            per_turn_usage.push(turn_summary.turn);
        }

        let dialogue_tokens = user_prompts_tokens
            .saturating_add(assistant_responses_tokens)
            .saturating_add(tool_calls_tokens);
        let dialogue_bytes = user_prompts_bytes
            .saturating_add(assistant_responses_bytes)
            .saturating_add(tool_calls_bytes);

        let tools_bytes: usize = per_tool_usage
            .iter()
            .fold(0_usize, |acc, item| acc.saturating_add(item.bytes));
        let skills_index_bytes: usize = per_skill_usage
            .iter()
            .filter(|s| s.cached_in_zone0)
            .fold(0_usize, |acc, s| acc.saturating_add(s.bytes));
        let skills_loaded_bytes: usize = per_skill_usage
            .iter()
            .filter(|s| !s.cached_in_zone0)
            .fold(0_usize, |acc, s| acc.saturating_add(s.bytes));
        let skills_bytes = skills_index_bytes.saturating_add(skills_loaded_bytes);

        let baseline_tokens = system_instructions_tokens
            .saturating_add(tools_tokens)
            .saturating_add(skills_tokens)
            .saturating_add(memories_and_workspace_tokens);
        let baseline_bytes = system_instructions_bytes
            .saturating_add(tools_bytes)
            .saturating_add(skills_bytes)
            .saturating_add(memories_and_workspace_bytes);

        let total_used_tokens = baseline_tokens
            .saturating_add(summary_tokens)
            .saturating_add(reasoning_tokens)
            .saturating_add(tool_results_tokens)
            .saturating_add(dialogue_tokens);
        let total_used_bytes = baseline_bytes
            .saturating_add(summary_bytes)
            .saturating_add(reasoning_bytes)
            .saturating_add(tool_results_bytes)
            .saturating_add(dialogue_bytes);

        // Estimate evictable dialogue tokens beyond `preserved_recent_turns`.
        let evictable_dialogue_tokens = dialogue_tokens.div_euclid(EVICTABLE_DIALOGUE_DIVISOR);
        let reclaimable_tokens = reasoning_tokens
            .saturating_add(elidable_tool_results_tokens)
            .saturating_add(evictable_dialogue_tokens);

        let skills_index_tokens: u32 = per_skill_usage
            .iter()
            .filter(|s| s.cached_in_zone0)
            .fold(0_u32, |acc, s| acc.saturating_add(s.tokens));
        let skills_loaded_tokens: u32 = per_skill_usage
            .iter()
            .filter(|s| !s.cached_in_zone0)
            .fold(0_u32, |acc, s| acc.saturating_add(s.tokens));
        let available_tokens = self.config().available_tokens();
        let free_tokens = available_tokens.saturating_sub(total_used_tokens);

        ContextInspectorReport {
            system_instructions_tokens,
            system_instructions_bytes,
            tools_tokens,
            tools_bytes,
            skills_index_tokens,
            skills_index_bytes,
            skills_loaded_tokens,
            skills_loaded_bytes,
            skills_tokens,
            skills_bytes,
            memories_and_workspace_tokens,
            memories_and_workspace_bytes,
            baseline_tokens,
            baseline_bytes,
            summary_tokens,
            summary_bytes,
            user_prompts_tokens,
            user_prompts_bytes,
            assistant_responses_tokens,
            assistant_responses_bytes,
            reasoning_tokens,
            reasoning_bytes,
            tool_calls_tokens,
            tool_calls_bytes,
            tool_results_tokens,
            tool_results_bytes,
            dialogue_tokens,
            dialogue_bytes,
            total_used_tokens,
            total_used_bytes,
            free_tokens,
            reclaimable_tokens,
            reserved_tokens: self.config().reserved_tokens(),
            available_tokens,
            max_context_tokens: self.config().max_context_tokens,
            compaction_policy: self.compaction_policy().clone(),
            per_tool_usage,
            per_skill_usage,
            per_turn_usage,
        }
    }

    /// Executes on-demand context compaction according to [`OnDemandCompactionOptions`]
    /// (`SmartAuto`, `StripReasoningOnly`, `ElideToolOutputs`, or `SummarizeHistory`).
    ///
    /// Returns the compacted message vector and a [`ContextCompactedEvent`] recording
    /// `tokens_before`, `tokens_after`, `turns_summarized`, and `summary_preview`.
    pub fn compact_on_demand(
        &self,
        messages: &[Message],
        tools: &[ToolSpec],
        bookmarks: Option<&BookmarkStore>,
        options: &OnDemandCompactionOptions,
    ) -> (Vec<Message>, ContextCompactedEvent) {
        let mut working = messages.to_vec();
        let initial_breakdown = self.compute_breakdown(&working, tools);
        let tokens_before = initial_breakdown.total_used_tokens;

        match &options.mode {
            CompactionStageMode::StripReasoningOnly => {
                Self::strip_reasoning_parts(&mut working);
                let after = self.compute_breakdown(&working, tools).total_used_tokens;
                let event = ContextCompactedEvent {
                    before_tokens: tokens_before,
                    after_tokens: after,
                    evicted_turns: 0,
                    removed_messages: 0,
                    preserved_bookmarks_count: 0,
                    preserved_user_prompts_count: 0,
                    summary_preview: "Stripped historical reasoning (<think>) traces".to_owned(),
                    summary_generated: false,
                    summary_message_id: None,
                };
                (working, event)
            }
            CompactionStageMode::ElideToolOutputs { min_bytes } => {
                Self::strip_reasoning_parts(&mut working);
                Self::elide_unbookmarked_tool_results_above(&mut working, bookmarks, *min_bytes);
                let after = self.compute_breakdown(&working, tools).total_used_tokens;
                let event = ContextCompactedEvent {
                    before_tokens: tokens_before,
                    after_tokens: after,
                    evicted_turns: 0,
                    removed_messages: 0,
                    preserved_bookmarks_count: 0,
                    preserved_user_prompts_count: 0,
                    summary_preview: format!(
                        "Stripped reasoning and elided unbookmarked tool outputs > {min_bytes} bytes"
                    ),
                    summary_generated: false,
                    summary_message_id: None,
                };
                (working, event)
            }
            CompactionStageMode::SummarizeHistory {
                keep_recent_turns,
                custom_focus,
            } => {
                let mut custom_policy = self.compaction_policy().clone();
                custom_policy.preserved_recent_turns = *keep_recent_turns;
                let tuned_planner = self.clone().with_compaction_policy(custom_policy);
                let empty_bm = BookmarkStore::new();
                let bm_ref = bookmarks.unwrap_or(&empty_bm);
                let mut event = tuned_planner.force_compact(&mut working, tools, bm_ref);
                if let Some(focus) = custom_focus.as_deref().filter(|s| !s.trim().is_empty()) {
                    event.summary_preview = format!("[Focus: {focus}] {}", event.summary_preview);
                }
                (working, event)
            }
            CompactionStageMode::SmartAuto => {
                let empty_bm = BookmarkStore::new();
                let bm_ref = bookmarks.unwrap_or(&empty_bm);
                if let Some(target_pct) = options.target_utilization_pct {
                    let pct = u64::from(
                        target_pct.clamp(MIN_TARGET_UTILIZATION_PCT, MAX_TARGET_UTILIZATION_PCT),
                    );
                    let available = self.config().available_tokens();
                    let scaled = u64::from(available)
                        .saturating_mul(pct)
                        .div_euclid(PERCENT_DENOMINATOR);
                    // `pct <= MAX_TARGET_UTILIZATION_PCT < 100`, so `scaled < available` always fits.
                    let target_avail = match u32::try_from(scaled) {
                        Ok(v) => v,
                        Err(err) => {
                            tracing::warn!(
                                error = %err,
                                scaled,
                                "target utilisation budget overflowed u32; compacting without shrinking"
                            );
                            available
                        }
                    };
                    let mut shrunk_cfg = self.config().clone();
                    shrunk_cfg.max_context_tokens =
                        target_avail.saturating_add(shrunk_cfg.reserved_tokens());
                    let target_planner = Self::new(shrunk_cfg, self.counter_arc())
                        .with_compaction_policy(self.compaction_policy().clone());
                    match target_planner.plan_and_compact_with_bookmarks(
                        &working,
                        tools,
                        Some(bm_ref),
                    ) {
                        Ok((compacted, Some(ev))) => return (compacted, ev),
                        Ok((_, None)) => {
                            tracing::debug!(
                                target_pct,
                                "targeted compaction was a no-op; falling back to force_compact"
                            );
                        }
                        Err(err) => {
                            tracing::warn!(
                                error = %err,
                                target_pct,
                                "targeted compaction failed; falling back to force_compact"
                            );
                        }
                    }
                }
                let event = self.force_compact(&mut working, tools, bm_ref);
                (working, event)
            }
        }
    }
}

fn measure_tools_and_skills_usage(
    tools: &[ToolSpec],
    skills: &[SkillMetadata],
    loaded_skill_bodies: &[(String, String)],
    counter: &dyn crate::TokenCounter,
) -> (
    Vec<ContextItemTokenUsage>,
    u32,
    Vec<ContextItemTokenUsage>,
    u32,
) {
    let mut per_tool_usage: Vec<ContextItemTokenUsage> = tools
        .iter()
        .map(|spec| {
            let tokens = estimate_tool_spec_tokens(spec, counter);
            let bytes = spec.name.as_str().len()
                + spec.description.len()
                + spec.parameters_json_arc().len();
            ContextItemTokenUsage {
                name: spec.name.as_str().to_owned(),
                category: "tool".to_owned(),
                tokens,
                bytes,
                cached_in_zone0: true,
            }
        })
        .collect();
    per_tool_usage.sort_by(|a, b| b.tokens.cmp(&a.tokens).then_with(|| a.name.cmp(&b.name)));
    let tools_tokens: u32 = per_tool_usage
        .iter()
        .fold(0_u32, |acc, item| acc.saturating_add(item.tokens));

    let mut per_skill_usage: Vec<ContextItemTokenUsage> =
        Vec::with_capacity(skills.len().saturating_add(loaded_skill_bodies.len()));
    for skill in skills {
        let formatted = format!(
            "- {} ({}): {} [allowed_tools: {}]",
            skill.name,
            skill.allowed_tools.len(),
            skill.description,
            skill.allowed_tools.join(", ")
        );
        let tokens = counter.count_tokens(&formatted);
        per_skill_usage.push(ContextItemTokenUsage {
            name: skill.name.clone(),
            category: "skill_index".to_owned(),
            tokens,
            bytes: formatted.len(),
            cached_in_zone0: true,
        });
    }
    for (skill_name, skill_body) in loaded_skill_bodies {
        let tokens = counter.count_tokens(skill_body);
        per_skill_usage.push(ContextItemTokenUsage {
            name: skill_name.clone(),
            category: "skill_loaded".to_owned(),
            tokens,
            bytes: skill_body.len(),
            cached_in_zone0: false,
        });
    }
    per_skill_usage.sort_by(|a, b| b.tokens.cmp(&a.tokens).then_with(|| a.name.cmp(&b.name)));
    let skills_tokens: u32 = per_skill_usage
        .iter()
        .fold(0_u32, |acc, item| acc.saturating_add(item.tokens));
    (per_tool_usage, tools_tokens, per_skill_usage, skills_tokens)
}

impl ContextPlanner {
    /// Resolves an on-demand [`ContextDrilldownDetail`] for a specific zone (`"system"`, `"tools"`,
    /// `"skills"`, `"memory"`, `"summary"`, `"turns"`) or individual tool/skill/turn identifier.
    #[must_use]
    pub fn resolve_context_drilldown(
        &self,
        input: &ContextInspectionInput<'_>,
        target: &str,
    ) -> Option<ContextDrilldownDetail> {
        let q = target.trim();
        if q.is_empty() {
            return None;
        }
        let lower = q.to_ascii_lowercase();
        let report = self.inspect_context_input(input);
        match lower.as_str() {
            "system" | "system_prompt" | "systemprompt" => {
                let body = input
                    .system_instructions
                    .map_or_else(String::new, str::to_owned);
                Some(ContextDrilldownDetail {
                    target: "system".to_owned(),
                    title: "System Prompt & Rules".to_owned(),
                    zone_badge: "Zone 0 (Pinned KV)".to_owned(),
                    tokens: report.system_instructions_tokens,
                    bytes: report.system_instructions_bytes,
                    syntax: "markdown".to_owned(),
                    body,
                })
            }
            "tools" | "tool_schemas" | "toolschemas" => {
                let mut lines = Vec::with_capacity(report.per_tool_usage.len() + 2);
                lines.push("| Tool | Tokens | Bytes | Zone |".to_owned());
                lines.push("| :--- | ---: | ---: | :--- |".to_owned());
                for item in &report.per_tool_usage {
                    lines.push(format!(
                        "| `{}` | `{}` | `{}` | Zone 0 (Pinned KV) |",
                        item.name, item.tokens, item.bytes
                    ));
                }
                Some(ContextDrilldownDetail {
                    target: "tools".to_owned(),
                    title: "Tool Schemas".to_owned(),
                    zone_badge: "Zone 0 (Pinned KV)".to_owned(),
                    tokens: report.tools_tokens,
                    bytes: report.tools_bytes,
                    syntax: "markdown".to_owned(),
                    body: lines.join("\n"),
                })
            }
            "skills" | "skill_catalog" | "skillcatalog" => {
                let mut lines = Vec::with_capacity(report.per_skill_usage.len() + 2);
                lines.push("| Skill | Category | Tokens | Bytes |".to_owned());
                lines.push("| :--- | :--- | ---: | ---: |".to_owned());
                for item in &report.per_skill_usage {
                    lines.push(format!(
                        "| `{}` | `{}` | `{}` | `{}` |",
                        item.name, item.category, item.tokens, item.bytes
                    ));
                }
                Some(ContextDrilldownDetail {
                    target: "skills".to_owned(),
                    title: "Skills Catalog".to_owned(),
                    zone_badge: "Zone 0 (Pinned KV)".to_owned(),
                    tokens: report.skills_tokens,
                    bytes: report.skills_bytes,
                    syntax: "markdown".to_owned(),
                    body: lines.join("\n"),
                })
            }
            "memory"
            | "memories"
            | "workspace"
            | "memories_and_workspace"
            | "memoriesandworkspace" => {
                let mut body = input
                    .memories_and_workspace
                    .map_or_else(String::new, str::to_owned);
                if let Some(bm) = input.bookmarks {
                    let bm_xml = bm.format_xml_block();
                    if !bm_xml.trim().is_empty() {
                        if !body.is_empty() {
                            body.push_str("\n\n");
                        }
                        body.push_str(&bm_xml);
                    }
                }
                Some(ContextDrilldownDetail {
                    target: "memory".to_owned(),
                    title: "Memories & Workspace".to_owned(),
                    zone_badge: "Zone 1a (Semi-Static)".to_owned(),
                    tokens: report.memories_and_workspace_tokens,
                    bytes: report.memories_and_workspace_bytes,
                    syntax: "markdown".to_owned(),
                    body,
                })
            }
            "summary" | "rolling_summary" | "rollingsummary" => {
                let body = input
                    .messages
                    .iter()
                    .filter(|m| {
                        m.role == Role::System && m.id.as_str().starts_with(SUMMARY_MESSAGE_PREFIX)
                    })
                    .map(render_message_inspect_content)
                    .collect::<Vec<_>>()
                    .join("\n\n");
                Some(ContextDrilldownDetail {
                    target: "summary".to_owned(),
                    title: "Compaction Summary".to_owned(),
                    zone_badge: "Zone 1b (Summary)".to_owned(),
                    tokens: report.summary_tokens,
                    bytes: report.summary_bytes,
                    syntax: "markdown".to_owned(),
                    body,
                })
            }
            "turns" | "history" | "dialogue" | "dialogueandoutputs" => {
                let body = input
                    .messages
                    .iter()
                    .filter(|m| m.role != Role::System)
                    .map(|m| {
                        format!(
                            "### `{}` ({:?})\n\n{}",
                            m.id.as_str(),
                            m.role,
                            render_message_inspect_content(m)
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("\n\n---\n\n");
                let used_dialogue = report
                    .dialogue_tokens
                    .saturating_add(report.reasoning_tokens)
                    .saturating_add(report.tool_results_tokens);
                let used_bytes = report
                    .dialogue_bytes
                    .saturating_add(report.reasoning_bytes)
                    .saturating_add(report.tool_results_bytes);
                Some(ContextDrilldownDetail {
                    target: "turns".to_owned(),
                    title: "Conversation & Tool Outputs".to_owned(),
                    zone_badge: "Zone 2 (Dynamic)".to_owned(),
                    tokens: used_dialogue,
                    bytes: used_bytes,
                    syntax: "markdown".to_owned(),
                    body,
                })
            }
            _ => resolve_named_tool_or_skill_drilldown(input, &report, q),
        }
    }
}

fn resolve_named_tool_or_skill_drilldown(
    input: &ContextInspectionInput<'_>,
    report: &ContextInspectorReport,
    q: &str,
) -> Option<ContextDrilldownDetail> {
    if let Some(spec) = input
        .tools
        .iter()
        .find(|t| t.name.as_str().eq_ignore_ascii_case(q))
    {
        let usage = report
            .per_tool_usage
            .iter()
            .find(|u| u.name.eq_ignore_ascii_case(q));
        let pretty_schema = serde_json::to_string_pretty(&spec.parameters).unwrap_or_else(|err| {
            tracing::debug!(error = %err, "pretty_schema serialization failed");
            spec.parameters_json_arc().to_string()
        });
        let body = format!(
            "# Tool `{}`\n\n{}\n\n```json\n{}\n```",
            spec.name.as_str(),
            spec.description,
            pretty_schema
        );
        return Some(ContextDrilldownDetail {
            target: spec.name.as_str().to_owned(),
            title: format!("Tool: {}", spec.name.as_str()),
            zone_badge: "Zone 0 (Pinned KV)".to_owned(),
            tokens: usage.map_or(0, |u| u.tokens),
            bytes: usage.map_or(body.len(), |u| u.bytes),
            syntax: "markdown".to_owned(),
            body,
        });
    }
    if let Some(skill) = input.skills.iter().find(|s| s.name.eq_ignore_ascii_case(q)) {
        let usage = report
            .per_skill_usage
            .iter()
            .find(|u| u.name.eq_ignore_ascii_case(q));
        let raw_body = if let Some((_, loaded_body)) = input
            .loaded_skill_bodies
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(q))
        {
            loaded_body.clone()
        } else if let Some(builtin_md) =
            crate::prompts::skills::SkillLoader::builtin_skill_content(&skill.name)
        {
            builtin_md.to_owned()
        } else if let Some(grp) = crate::skill_categories::tool_group_for_skill_name(&skill.name) {
            crate::skill_categories::render_builtin_group_skill_markdown(grp)
        } else {
            format!(
                "---\nname: {}\ndescription: {}\nallowed_tools: [{}]\n---\n# {}\n\n{}",
                skill.name,
                skill.description,
                skill.allowed_tools.join(", "),
                skill.name,
                skill.description
            )
        };
        let body = format_skill_markdown_frontmatter(&raw_body);
        return Some(ContextDrilldownDetail {
            target: skill.name.clone(),
            title: format!("Skill: {}", skill.name),
            zone_badge: "Zone 0 (Pinned KV)".to_owned(),
            tokens: usage.map_or(0, |u| u.tokens),
            bytes: usage.map_or(raw_body.len(), |u| u.bytes),
            syntax: "markdown".to_owned(),
            body,
        });
    }
    None
}

fn format_skill_markdown_frontmatter(raw: &str) -> String {
    let trimmed = raw.trim_start();
    if let Some(after_open) = trimmed.strip_prefix("---\n")
        && let Some((fm, rest)) = after_open.split_once("\n---\n")
    {
        return format!("```yaml\n{}\n```\n\n{}", fm.trim(), rest.trim_start());
    }
    raw.to_owned()
}

fn render_message_inspect_content(msg: &Message) -> String {
    let mut parts_out: Vec<String> = Vec::with_capacity(msg.content.len());
    for part in &msg.content {
        match part {
            ContentPart::Text(t) => {
                if !t.is_empty() {
                    parts_out.push(t.clone());
                }
            }
            ContentPart::Reasoning(r) => {
                if !r.is_empty() {
                    parts_out.push(format!("<think>\n{r}\n</think>"));
                }
            }
            ContentPart::ToolCall {
                id,
                name,
                arguments,
            } => {
                parts_out.push(format!("`{name}` (`{id}`):\n```json\n{arguments}\n```"));
            }
            ContentPart::ToolResult {
                id,
                output,
                is_error,
            } => {
                parts_out.push(format!(
                    "[tool_result `{id}` error={is_error}]\n```\n{output}\n```"
                ));
            }
        }
    }
    parts_out.join("\n\n")
}

fn truncate_single_line(text: &str, max_chars: usize) -> String {
    let single: String = text
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect();
    let trimmed = single.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_owned()
    } else {
        let collected: String = trimmed.chars().take(max_chars).collect();
        format!("{collected}...")
    }
}

struct NonSystemTurnSummary {
    turn: ContextTurnTokenUsage,
    text_bytes: usize,
    reasoning_bytes: usize,
    call_tokens: u32,
    call_bytes: usize,
    result_tokens: u32,
    result_bytes: usize,
    elidable_result_tokens: u32,
}

fn inspect_non_system_turn(
    msg: &Message,
    msg_total: u32,
    counter: &dyn crate::TokenCounter,
    bookmarks: Option<&BookmarkStore>,
    min_elide_bytes: usize,
) -> NonSystemTurnSummary {
    let mut msg_text_tokens: u32 = 0;
    let mut text_bytes: usize = 0;
    let mut msg_reasoning_tokens: u32 = 0;
    let mut reasoning_bytes: usize = 0;
    let mut msg_tool_tokens: u32 = 0;
    let mut call_tokens: u32 = 0;
    let mut call_bytes: usize = 0;
    let mut result_tokens: u32 = 0;
    let mut result_bytes: usize = 0;
    let mut elidable_result_tokens: u32 = 0;
    let mut msg_bytes: usize = 0;
    let mut msg_is_bookmarked = false;
    let mut preview_buf = String::new();

    for part in &msg.content {
        let part_tokens = estimate_content_part_tokens(part, counter);
        match part {
            ContentPart::Text(t) => {
                msg_text_tokens = msg_text_tokens.saturating_add(part_tokens);
                text_bytes = text_bytes.saturating_add(t.len());
                msg_bytes = msg_bytes.saturating_add(t.len());
                if preview_buf.is_empty() {
                    preview_buf = truncate_single_line(t, MAX_TURN_PREVIEW_CHARS);
                }
            }
            ContentPart::Reasoning(r) => {
                msg_reasoning_tokens = msg_reasoning_tokens.saturating_add(part_tokens);
                reasoning_bytes = reasoning_bytes.saturating_add(r.len());
                msg_bytes = msg_bytes.saturating_add(r.len());
                if preview_buf.is_empty() {
                    preview_buf =
                        truncate_single_line(&format!("[think] {r}"), MAX_TURN_PREVIEW_CHARS);
                }
            }
            ContentPart::ToolCall {
                id,
                name,
                arguments,
            } => {
                let c_bytes = id
                    .as_str()
                    .len()
                    .saturating_add(name.as_str().len())
                    .saturating_add(arguments.len());
                msg_tool_tokens = msg_tool_tokens.saturating_add(part_tokens);
                call_tokens = call_tokens.saturating_add(part_tokens);
                call_bytes = call_bytes.saturating_add(c_bytes);
                msg_bytes = msg_bytes.saturating_add(c_bytes);
                if bookmarks.is_some_and(|b| b.is_tool_call_bookmarked(id.as_str())) {
                    msg_is_bookmarked = true;
                }
                if preview_buf.is_empty() {
                    preview_buf = format!("call {name}()");
                }
            }
            ContentPart::ToolResult { id, output, .. } => {
                let r_bytes = id.as_str().len().saturating_add(output.len());
                msg_tool_tokens = msg_tool_tokens.saturating_add(part_tokens);
                result_tokens = result_tokens.saturating_add(part_tokens);
                result_bytes = result_bytes.saturating_add(r_bytes);
                msg_bytes = msg_bytes.saturating_add(r_bytes);
                let bookmarked = bookmarks.is_some_and(|b| b.is_tool_call_bookmarked(id.as_str()));
                if bookmarked {
                    msg_is_bookmarked = true;
                } else if output.len() > min_elide_bytes
                    && !output.starts_with(TOOL_RESULT_ELIDED_PREFIX)
                {
                    elidable_result_tokens =
                        elidable_result_tokens.saturating_add(part_tokens.saturating_sub(12));
                }
                if preview_buf.is_empty() {
                    preview_buf = truncate_single_line(
                        &format!("[tool_result {id}] {output}"),
                        MAX_TURN_PREVIEW_CHARS,
                    );
                }
            }
        }
    }

    let role_label = match msg.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };

    NonSystemTurnSummary {
        turn: ContextTurnTokenUsage {
            message_id: msg.id.as_str().to_owned(),
            role: role_label.to_owned(),
            total_tokens: msg_total,
            text_tokens: msg_text_tokens,
            reasoning_tokens: msg_reasoning_tokens,
            tool_tokens: msg_tool_tokens,
            bytes: msg_bytes,
            is_bookmarked: msg_is_bookmarked,
            preview: preview_buf,
        },
        text_bytes,
        reasoning_bytes,
        call_tokens,
        call_bytes,
        result_tokens,
        result_bytes,
        elidable_result_tokens,
    }
}
