//! Strongly-typed WASM / Web Worker SSOT RPC handlers for `"parse_deeplink"`,
//! `"parse_turn_routing_directive"`, and `"slash_command"` (`Wave 3D`).

use flm_agent::commands::{ALL_SLASH_COMMAND_DESCRIPTORS, SlashCommand, SlashCommandSurface};
use flm_common::tiers::{ModelTierSlot, TurnCloudPolicy};
use serde::{Deserialize, Serialize};

/// RPC type tag for parsing and validating `flm://` deep-link URIs.
pub const WEB_RPC_PARSE_DEEPLINK: &str = "parse_deeplink";
/// RPC type tag for parsing per-turn cloud/tier/model routing directives.
pub const WEB_RPC_PARSE_TURN_ROUTING_DIRECTIVE: &str = "parse_turn_routing_directive";
/// RPC type tag for parsing and evaluating interactive `/slash` commands.
pub const WEB_RPC_SLASH_COMMAND: &str = "slash_command";

const FIT_BADGE_COMFORTABLE: &str = "Fits comfortably";
const FIT_BADGE_TIGHT: &str = "Tight fit";
const FIT_BADGE_EXCEEDS_RAM: &str = "Exceeds RAM";

const CLOUD_POLICY_AUTO: &str = "auto";
const RPC_STATUS_ERROR: &str = "error";
const DEFAULT_CONV_ID: &str = "web_conv";
const DEFAULT_BRANCH_NAME: &str = "branch-1";
const TOOL_PLAN_ENTER: &str = "plan_enter";
const TOOL_PLAN_EXIT: &str = "plan_exit";
const DEFAULT_INSPECT_MAX_CONTEXT_TOKENS: u32 = 131_072;
const MIN_INSPECT_MAX_CONTEXT_TOKENS: u32 = 4_096;
const TOOLS_ENABLED_CONTEXT_FLOOR_TOKENS: u32 = 4_096;
const BROWSER_RESERVED_OUTPUT_TOKENS: u32 = 1_024;
const BROWSER_SAFETY_MARGIN_TOKENS: u32 = 256;
const BROWSER_WORKSPACE_ROOT_NOTE: &str = "workspace_root=/workspace";
const BROWSER_TOOL_DRILLDOWN_ZONE_BADGE: &str = "Zone 0 (On-Demand)";
const BROWSER_DRILLDOWN_SYNTAX_MARKDOWN: &str = "markdown";
const DRILLDOWN_TARGET_TOOLS: &str = "tools";
const DRILLDOWN_TARGET_TOOL_SCHEMAS: &str = "tool_schemas";
const DRILLDOWN_TARGET_TOOLSCHEMAS: &str = "toolschemas";

static BROWSER_SYSTEM_HEADER_WITH_TOOLS: std::sync::OnceLock<String> = std::sync::OnceLock::new();
static BROWSER_SYSTEM_HEADER_NO_TOOLS: std::sync::OnceLock<String> = std::sync::OnceLock::new();

fn cached_browser_system_header(tools_enabled: bool) -> &'static str {
    let cell = if tools_enabled {
        &BROWSER_SYSTEM_HEADER_WITH_TOOLS
    } else {
        &BROWSER_SYSTEM_HEADER_NO_TOOLS
    };
    cell.get_or_init(|| {
        let registry = flm_agent::ToolRegistry::new(flm_agent::Policy::strict());
        let style = if tools_enabled {
            flm_agent::capabilities::ToolCallingStyle::Native
        } else {
            flm_agent::capabilities::ToolCallingStyle::None
        };
        flm_agent::prompts::render_agent_prompt(&registry, None, style).header
    })
    .as_str()
}

fn new_browser_context_planner(max_ctx: u32) -> flm_agent::ContextPlanner {
    flm_agent::ContextPlanner::new(
        flm_agent::context::ContextBudgetConfig::new(
            max_ctx.max(MIN_INSPECT_MAX_CONTEXT_TOKENS),
            BROWSER_RESERVED_OUTPUT_TOKENS,
            BROWSER_SAFETY_MARGIN_TOKENS,
        ),
        std::sync::Arc::new(flm_agent::context::estimator::CharTokenEstimator),
    )
}

fn inspect_browser_context_report(
    max_context_tokens: Option<u32>,
    supports_tools: Option<bool>,
) -> flm_agent::context::ContextInspectorReport {
    let max_ctx = max_context_tokens
        .unwrap_or(DEFAULT_INSPECT_MAX_CONTEXT_TOKENS)
        .max(MIN_INSPECT_MAX_CONTEXT_TOKENS);
    let tools_enabled =
        !matches!(supports_tools, Some(false)) && max_ctx > TOOLS_ENABLED_CONTEXT_FLOOR_TOKENS;
    let active_tools = if tools_enabled {
        crate::browser_tools::browser_agent_tool_specs_for_messages(&[])
    } else {
        Vec::new()
    };
    let planner = new_browser_context_planner(max_ctx);
    planner.inspect_context_input(&flm_agent::context::ContextInspectionInput {
        system_instructions: Some(cached_browser_system_header(tools_enabled)),
        tools: &active_tools,
        skills: &[],
        loaded_skill_bodies: &[],
        memories_and_workspace: Some(BROWSER_WORKSPACE_ROOT_NOTE),
        bookmarks: None,
        messages: &[],
    })
}

fn inspect_browser_context_drilldown(
    target: &str,
    max_context_tokens: Option<u32>,
    supports_tools: Option<bool>,
) -> Option<flm_agent::context::budget::ContextDrilldownDetail> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return None;
    }
    let max_ctx = max_context_tokens
        .unwrap_or(DEFAULT_INSPECT_MAX_CONTEXT_TOKENS)
        .max(MIN_INSPECT_MAX_CONTEXT_TOKENS);
    let tools_enabled =
        !matches!(supports_tools, Some(false)) && max_ctx > TOOLS_ENABLED_CONTEXT_FLOOR_TOKENS;
    let lower = trimmed.to_ascii_lowercase();
    let catalog = crate::browser_tools::all_browser_agent_tool_specs_slice();
    if matches!(
        lower.as_str(),
        DRILLDOWN_TARGET_TOOLS | DRILLDOWN_TARGET_TOOL_SCHEMAS | DRILLDOWN_TARGET_TOOLSCHEMAS
    ) {
        let body = if tools_enabled {
            let mut lines = Vec::with_capacity(catalog.len() + 4);
            lines.push(format!(
                "On-demand browser tools (up to `{}` matching tools injected per turn, `0` tokens at baseline).\n",
                crate::browser_tools::MAX_BROWSER_PROMPT_ACTIVE_TOOLS
            ));
            lines.push("| Tool | Schema Tokens |".to_owned());
            lines.push("| :--- | ---: |".to_owned());
            let counter = flm_agent::context::estimator::CharTokenEstimator;
            for spec in catalog {
                let est = flm_agent::context::estimator::estimate_tool_spec_tokens(spec, &counter);
                lines.push(format!("| `{}` | `{}` |", spec.name.as_str(), est));
            }
            lines.join("\n")
        } else {
            "Tool calling is disabled for the active model or context window size.".to_owned()
        };
        return Some(flm_agent::context::budget::ContextDrilldownDetail {
            target: DRILLDOWN_TARGET_TOOLS.to_owned(),
            title: "Tool Schemas".to_owned(),
            zone_badge: BROWSER_TOOL_DRILLDOWN_ZONE_BADGE.to_owned(),
            tokens: 0,
            bytes: 0,
            syntax: BROWSER_DRILLDOWN_SYNTAX_MARKDOWN.to_owned(),
            body,
        });
    }
    if let Some(spec) = catalog
        .iter()
        .find(|t| t.name.as_str().eq_ignore_ascii_case(trimmed))
    {
        let pretty_schema = serde_json::to_string_pretty(&spec.parameters).unwrap_or_else(|err| {
            tracing::debug!(error = %err, "pretty_schema serialization failed");
            spec.parameters_json_arc().to_string()
        });
        let body = format!(
            "# Tool `{}`\n\n_On-demand browser tool (injected only on matching turns; up to {} active per turn)._\n\n{}\n\n```json\n{}\n```",
            spec.name.as_str(),
            crate::browser_tools::MAX_BROWSER_PROMPT_ACTIVE_TOOLS,
            spec.description,
            pretty_schema
        );
        return Some(flm_agent::context::budget::ContextDrilldownDetail {
            target: spec.name.as_str().to_owned(),
            title: format!("Tool: {}", spec.name.as_str()),
            zone_badge: BROWSER_TOOL_DRILLDOWN_ZONE_BADGE.to_owned(),
            tokens: 0,
            bytes: body.len(),
            syntax: BROWSER_DRILLDOWN_SYNTAX_MARKDOWN.to_owned(),
            body,
        });
    }
    let active_tools = if tools_enabled {
        crate::browser_tools::browser_agent_tool_specs_for_messages(&[])
    } else {
        Vec::new()
    };
    let planner = new_browser_context_planner(max_ctx);
    planner.resolve_context_drilldown(
        &flm_agent::context::ContextInspectionInput {
            system_instructions: Some(cached_browser_system_header(tools_enabled)),
            tools: &active_tools,
            skills: &[],
            loaded_skill_bodies: &[],
            memories_and_workspace: Some(BROWSER_WORKSPACE_ROOT_NOTE),
            bookmarks: None,
            messages: &[],
        },
        trimmed,
    )
}

/// Candidate model input for hardware-fitness ranking over Web Worker RPC (`L168.A.1`, `L181.C`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebFitnessCandidateInput {
    /// Model repository or alias identifier.
    pub model_id: String,
    /// Total model weight size in bytes.
    pub weight_bytes: u64,
    /// Optional transformer hidden-layer count.
    #[serde(default)]
    pub num_hidden_layers: Option<usize>,
}

/// Strongly-typed browser SSOT RPC request variants dispatched in a single JSON pass (`L181.C`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AppSsotRpcRequest {
    /// Parse and validate an `flm://` deep-link URI.
    ParseDeeplink {
        /// Raw deep-link URI text.
        uri: String,
    },
    /// Parse a per-turn cloud/tier/model routing directive.
    ParseTurnRoutingDirective {
        /// Optional cloud policy token.
        cloud_policy: Option<String>,
        /// Optional pinned model identifier.
        pin_model_id: Option<String>,
        /// Optional pinned tier slot token.
        pin_tier: Option<String>,
    },
    /// Parse and evaluate an interactive `/slash` command.
    SlashCommand {
        /// Optional owning conversation ID.
        conv_id: Option<String>,
        /// Optional command string.
        command: Option<String>,
        /// Optional legacy `cmd` alias string.
        cmd: Option<String>,
    },
    /// Evaluate a single model's fitness against a RAM budget.
    EvaluateModelFitness {
        /// Model identifier.
        model_id: String,
        /// Model weight size in bytes.
        weight_bytes: u64,
        /// Optional transformer layer count.
        num_hidden_layers: Option<usize>,
        /// Optional available RAM budget in bytes.
        available_ram_bytes: Option<u64>,
    },
    /// Rank multiple candidate models against a RAM budget.
    RecommendModelsForRamBytes {
        /// Candidate models to evaluate and rank.
        candidates: Vec<WebFitnessCandidateInput>,
        /// Optional available RAM budget in bytes.
        available_ram_bytes: Option<u64>,
    },
    /// Return baseline context window zone token & byte breakdown.
    InspectContextReport {
        /// Optional maximum context window tokens.
        max_context_tokens: Option<u32>,
        /// Optional tool-calling capability flag.
        supports_tools: Option<bool>,
    },
    /// Return on-demand baseline context drilldown (`"system"`, `"tools"`, `"skills"`, or item).
    InspectContextDrilldown {
        /// Drilldown target identifier.
        target: String,
        /// Optional maximum context window tokens.
        max_context_tokens: Option<u32>,
        /// Optional tool-calling capability flag.
        supports_tools: Option<bool>,
    },
}

#[derive(Debug, Clone, Serialize)]
struct WebModelFitnessDto {
    model_id: String,
    verdict: flm_common::model_fitness::FitnessVerdict,
    badge_label: &'static str,
    planned_context_len: usize,
    planned_prefill_chunk: usize,
    resident_weight_bytes: u64,
    kv_cache_bytes: u64,
    total_planned_bytes: u64,
    available_budget_bytes: u64,
    shortfall_bytes: u64,
    recommendation_rank: u32,
}

#[derive(Debug, Serialize)]
struct WebRecommendedModelsResponse {
    models: Vec<WebModelFitnessDto>,
}

struct RankedWebFitnessCandidate {
    dto: WebModelFitnessDto,
    capability_score: u32,
    is_frontier: bool,
}

const fn verdict_badge_label(verdict: flm_common::model_fitness::FitnessVerdict) -> &'static str {
    match verdict {
        flm_common::model_fitness::FitnessVerdict::Fit => FIT_BADGE_COMFORTABLE,
        flm_common::model_fitness::FitnessVerdict::Tight => FIT_BADGE_TIGHT,
        flm_common::model_fitness::FitnessVerdict::Oom => FIT_BADGE_EXCEEDS_RAM,
    }
}

fn evaluate_single_web_fitness(
    model_id: &str,
    weight_bytes: u64,
    num_hidden_layers: Option<usize>,
    available_ram_bytes: u64,
) -> RankedWebFitnessCandidate {
    let trimmed = model_id.trim();
    let fit = flm_common::model_fitness::evaluate_model_fitness(
        trimmed,
        weight_bytes,
        num_hidden_layers,
        available_ram_bytes,
    );
    RankedWebFitnessCandidate {
        dto: WebModelFitnessDto {
            model_id: trimmed.to_owned(),
            verdict: fit.verdict,
            badge_label: verdict_badge_label(fit.verdict),
            planned_context_len: fit.planned_context_len,
            planned_prefill_chunk: fit.planned_prefill_chunk,
            resident_weight_bytes: fit.resident_weight_bytes,
            kv_cache_bytes: fit.kv_cache_bytes,
            total_planned_bytes: fit.total_planned_bytes,
            available_budget_bytes: fit.available_budget_bytes,
            shortfall_bytes: fit.shortfall_bytes,
            recommendation_rank: 0,
        },
        capability_score: fit.capability_score,
        is_frontier: fit.is_frontier,
    }
}

fn handle_recommend_models_for_ram_bytes(
    candidates: &[WebFitnessCandidateInput],
    available_ram_bytes: u64,
) -> String {
    use flm_common::model_fitness::FitnessVerdict;
    let mut evaluated: Vec<RankedWebFitnessCandidate> = candidates
        .iter()
        .map(|cand| {
            evaluate_single_web_fitness(
                &cand.model_id,
                cand.weight_bytes,
                cand.num_hidden_layers,
                available_ram_bytes,
            )
        })
        .collect();
    evaluated.sort_by(|a, b| {
        a.dto
            .verdict
            .cmp(&b.dto.verdict)
            .then_with(|| a.is_frontier.cmp(&b.is_frontier))
            .then_with(|| match a.dto.verdict {
                FitnessVerdict::Fit => b
                    .capability_score
                    .cmp(&a.capability_score)
                    .then_with(|| b.dto.total_planned_bytes.cmp(&a.dto.total_planned_bytes)),
                FitnessVerdict::Tight | FitnessVerdict::Oom => a
                    .dto
                    .total_planned_bytes
                    .cmp(&b.dto.total_planned_bytes)
                    .then_with(|| b.capability_score.cmp(&a.capability_score)),
            })
            .then_with(|| a.dto.model_id.cmp(&b.dto.model_id))
    });
    let models = evaluated
        .into_iter()
        .enumerate()
        .map(|(idx, mut item)| {
            item.dto.recommendation_rank = match u32::try_from(idx).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u32::MAX,
            };
            item.dto
        })
        .collect();
    serialize_wire(&WebRecommendedModelsResponse { models })
}

#[derive(Serialize)]
struct ValidationErrorWire {
    ok: bool,
    error: String,
}

#[derive(Serialize)]
struct ParseDeepLinkOkWire<T> {
    ok: bool,
    deeplink: T,
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum WebTurnRoutingDirectiveWire {
    SmartSchedule { cloud_policy: &'static str },
    PinModel { model_id: String },
    PinTier { tier: &'static str },
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum WebSlashCommandOutcomeWire {
    SideOpened {
        child_conversation_id: String,
        parent_conversation_id: String,
        reused_prefix_tokens: usize,
        #[serde(skip_serializing_if = "Option::is_none")]
        initial_prompt: Option<String>,
    },
    Forked {
        new_conversation_id: String,
        source_conversation_id: String,
        reused_prefix_tokens: usize,
        #[serde(skip_serializing_if = "Option::is_none")]
        initial_prompt: Option<String>,
    },
    Branched {
        branch_id: String,
        branch_name: String,
        reused_prefix_tokens: usize,
    },
    PlanModeChanged {
        enabled: bool,
        approved: bool,
    },
    ThinkingChanged {
        mode: String,
    },
    ModelSwitched {
        model_id: String,
    },
    Clear,
    Rewound {
        turns: usize,
        mode: String,
        target_node_id: String,
        restored_files_count: usize,
        summary: String,
    },
    Message {
        text: String,
    },
}

#[derive(Deserialize)]
struct InternalPlanToolReply {
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    error: Option<String>,
}

#[derive(Serialize)]
struct InternalPlanToolEnvelope<'a> {
    #[serde(rename = "type")]
    msg_type: &'static str,
    tool_name: &'a str,
}

fn serialize_wire<T: Serialize>(payload: &T) -> String {
    serde_json::to_string(payload).unwrap_or_else(|err| {
        tracing::error!(error = %err, "failed serializing web_rpc payload");
        r#"{"ok":false,"error":"serialization failure"}"#.to_owned()
    })
}

fn handle_parse_deeplink(uri: &str) -> String {
    match flm_common::deeplink::parse_flm_deeplink(uri) {
        Ok(deeplink) => serialize_wire(&ParseDeepLinkOkWire { ok: true, deeplink }),
        Err(err) => serialize_wire(&ValidationErrorWire {
            ok: false,
            error: err.to_string(),
        }),
    }
}

fn handle_parse_turn_routing_directive(
    cloud_policy: Option<&str>,
    pin_model_id: Option<&str>,
    pin_tier: Option<&str>,
) -> String {
    if let Some(model_id) = pin_model_id.map(str::trim).filter(|s| !s.is_empty()) {
        return serialize_wire(&WebTurnRoutingDirectiveWire::PinModel {
            model_id: model_id.to_owned(),
        });
    }
    if let Some(tier_str) = pin_tier.map(str::trim).filter(|s| !s.is_empty()) {
        return match tier_str.parse::<ModelTierSlot>() {
            Ok(tier) => serialize_wire(&WebTurnRoutingDirectiveWire::PinTier {
                tier: tier.as_str(),
            }),
            Err(error) => serialize_wire(&ValidationErrorWire { ok: false, error }),
        };
    }
    let policy = match cloud_policy.map(str::trim).filter(|s| !s.is_empty()) {
        Some(CLOUD_POLICY_AUTO) | None => TurnCloudPolicy::Auto,
        Some("disable_cloud" | "disable-cloud" | "local" | "local_only") => {
            TurnCloudPolicy::DisableCloud
        }
        Some(
            "force_cloud_with_pre_agent"
            | "force-cloud-with-pre-agent"
            | "force_cloud"
            | "force-cloud",
        ) => TurnCloudPolicy::ForceCloudWithPreAgent,
        Some("force_cloud_direct" | "force-cloud-direct") => TurnCloudPolicy::ForceCloudDirect,
        Some(other) => {
            return serialize_wire(&ValidationErrorWire {
                ok: false,
                error: format!(
                    "unknown cloud policy `{other}`; expected `auto`, `disable_cloud`, `force_cloud_with_pre_agent`, or `force_cloud_direct`"
                ),
            });
        }
    };
    serialize_wire(&WebTurnRoutingDirectiveWire::SmartSchedule {
        cloud_policy: policy.as_str(),
    })
}

fn sync_shared_plan_mode(enabled: bool) {
    let tool_name = if enabled {
        TOOL_PLAN_ENTER
    } else {
        TOOL_PLAN_EXIT
    };
    match serde_json::to_string(&InternalPlanToolEnvelope {
        msg_type: flm_agent::terminal::sandboxed_session::WEB_RPC_TOOL_CALL,
        tool_name,
    }) {
        Ok(req_json) => {
            let resp_json =
                flm_agent::terminal::sandboxed_session::dispatch_web_terminal_rpc(&req_json);
            match serde_json::from_str::<InternalPlanToolReply>(&resp_json) {
                Ok(reply) if reply.status.as_deref() == Some(RPC_STATUS_ERROR) => {
                    tracing::warn!(
                        enabled,
                        error = ?reply.error,
                        "dispatch_web_terminal_rpc reported error syncing plan mode"
                    );
                }
                Ok(_) => {
                    tracing::trace!(
                        enabled,
                        "synchronized shared plan mode via web_terminal_rpc"
                    );
                }
                Err(err) => {
                    tracing::warn!(
                        enabled,
                        error = %err,
                        "failed parsing dispatch_web_terminal_rpc reply in sync_shared_plan_mode"
                    );
                }
            }
        }
        Err(err) => {
            tracing::warn!(error = %err, "failed serializing InternalPlanToolEnvelope");
        }
    }
}

fn render_help_markdown() -> String {
    let mut out = String::from("### Available Slash Commands\n");
    for desc in ALL_SLASH_COMMAND_DESCRIPTORS {
        out.push_str("- `");
        out.push_str(desc.usage);
        out.push_str("` — ");
        out.push_str(desc.description);
        out.push('\n');
    }
    out
}

fn evaluate_slash_command(conv_id: &str, raw_command: &str) -> String {
    let cid = if conv_id.trim().is_empty() {
        DEFAULT_CONV_ID
    } else {
        conv_id.trim()
    };
    let parsed =
        match SlashCommand::parse_for_surface(raw_command, SlashCommandSurface::InteractiveSession)
        {
            Ok(cmd) => cmd,
            Err(err) => {
                return serialize_wire(&ValidationErrorWire {
                    ok: false,
                    error: err.to_string(),
                });
            }
        };

    let outcome = match parsed {
        SlashCommand::Side { initial_prompt } => WebSlashCommandOutcomeWire::SideOpened {
            child_conversation_id: format!("{cid}_side"),
            parent_conversation_id: cid.to_owned(),
            reused_prefix_tokens: 0,
            initial_prompt,
        },
        SlashCommand::Btw { question } => {
            return serialize_wire(&ValidationErrorWire {
                ok: false,
                error: format!(
                    "`/btw` side-question execution requires an active model inference backend (question: {question})"
                ),
            });
        }
        SlashCommand::Fork { initial_prompt } => WebSlashCommandOutcomeWire::Forked {
            new_conversation_id: format!("{cid}_fork"),
            source_conversation_id: cid.to_owned(),
            reused_prefix_tokens: 0,
            initial_prompt,
        },
        SlashCommand::Branch { branch_name } => {
            let resolved_name = branch_name
                .filter(|b| !b.trim().is_empty())
                .unwrap_or_else(|| DEFAULT_BRANCH_NAME.to_owned());
            WebSlashCommandOutcomeWire::Branched {
                branch_id: format!("branch_{resolved_name}"),
                branch_name: resolved_name,
                reused_prefix_tokens: 0,
            }
        }
        SlashCommand::Plan { mode, approve } => {
            sync_shared_plan_mode(mode);
            WebSlashCommandOutcomeWire::PlanModeChanged {
                enabled: mode,
                approved: approve,
            }
        }
        SlashCommand::Think { mode } => WebSlashCommandOutcomeWire::ThinkingChanged {
            mode: mode.as_str().to_owned(),
        },
        SlashCommand::Model {
            name: Some(model_id),
        } => WebSlashCommandOutcomeWire::ModelSwitched { model_id },
        SlashCommand::Model { name: None } => WebSlashCommandOutcomeWire::Message {
            text: "Use `/model <id>` to switch the active inference model.".to_owned(),
        },
        SlashCommand::Clear => WebSlashCommandOutcomeWire::Clear,
        SlashCommand::Undo => {
            return serialize_wire(&ValidationErrorWire {
                ok: false,
                error: "`/undo` workspace rollback requires the native Jujutsu VCS engine and is unavailable in the browser runtime.".to_owned(),
            });
        }
        SlashCommand::Rewind { turns, mode } => WebSlashCommandOutcomeWire::Rewound {
            turns,
            mode: mode.as_str().to_owned(),
            target_node_id: format!("{cid}_rewind_{turns}"),
            restored_files_count: 0,
            summary: format!(
                "Rewound {turns} conversation turn(s) (mode: {}; workspace file rollback is unavailable on Web — 0 files restored).",
                mode.as_str()
            ),
        },
        SlashCommand::Help => WebSlashCommandOutcomeWire::Message {
            text: render_help_markdown(),
        },
        other => {
            return serialize_wire(&ValidationErrorWire {
                ok: false,
                error: format!(
                    "`{}` is unavailable in the browser runtime without a native host backend.",
                    other.name()
                ),
            });
        }
    };
    serialize_wire(&outcome)
}

/// Execute an already-deserialized [`AppSsotRpcRequest`] and return its typed JSON wire response (`L181.C`).
#[must_use]
pub fn execute_app_ssot_rpc(req: &AppSsotRpcRequest) -> String {
    match req {
        AppSsotRpcRequest::ParseDeeplink { uri } => handle_parse_deeplink(uri),
        AppSsotRpcRequest::ParseTurnRoutingDirective {
            cloud_policy,
            pin_model_id,
            pin_tier,
        } => handle_parse_turn_routing_directive(
            cloud_policy.as_deref(),
            pin_model_id.as_deref(),
            pin_tier.as_deref(),
        ),
        AppSsotRpcRequest::SlashCommand {
            conv_id,
            command,
            cmd,
        } => {
            let resolved_cmd = command.as_deref().or(cmd.as_deref()).unwrap_or("");
            let resolved_conv = conv_id.as_deref().unwrap_or(DEFAULT_CONV_ID);
            evaluate_slash_command(resolved_conv, resolved_cmd)
        }
        AppSsotRpcRequest::EvaluateModelFitness {
            model_id,
            weight_bytes,
            num_hidden_layers,
            available_ram_bytes,
        } => {
            let ram_bytes = (*available_ram_bytes)
                .unwrap_or(flm_common::model_fitness::DEFAULT_FITNESS_RAM_BUDGET_BYTES);
            let evaluated =
                evaluate_single_web_fitness(model_id, *weight_bytes, *num_hidden_layers, ram_bytes);
            serialize_wire(&evaluated.dto)
        }
        AppSsotRpcRequest::RecommendModelsForRamBytes {
            candidates,
            available_ram_bytes,
        } => {
            let ram_bytes = (*available_ram_bytes)
                .unwrap_or(flm_common::model_fitness::DEFAULT_FITNESS_RAM_BUDGET_BYTES);
            handle_recommend_models_for_ram_bytes(candidates, ram_bytes)
        }
        AppSsotRpcRequest::InspectContextReport {
            max_context_tokens,
            supports_tools,
        } => serialize_wire(&inspect_browser_context_report(
            *max_context_tokens,
            *supports_tools,
        )),
        AppSsotRpcRequest::InspectContextDrilldown {
            target,
            max_context_tokens,
            supports_tools,
        } => {
            match inspect_browser_context_drilldown(target, *max_context_tokens, *supports_tools) {
                Some(detail) => serialize_wire(&detail),
                None => "null".to_owned(),
            }
        }
    }
}

/// Dispatch `"parse_deeplink"`, `"parse_turn_routing_directive"`, `"slash_command"`, or fitness RPC if matched.
#[must_use]
pub(super) fn try_dispatch_app_ssot_rpc(request_json: &str) -> Option<String> {
    let parsed = match crate::rpc::parse_worker_rpc_request(request_json) {
        Ok(val) => val,
        Err(err) => {
            tracing::trace!(error = %err, "non-SSOT RPC payload");
            return None;
        }
    };
    match parsed.into_dispatch() {
        crate::rpc::WorkerRpcDispatch::AppSsot(ssot_req) => Some(execute_app_ssot_rpc(&ssot_req)),
        _ => None,
    }
}

#[cfg(test)]
mod context_inspect_tests {
    use super::*;

    #[test]
    fn app_ssot_rpc_returns_browser_scoped_baseline_report_and_drilldowns() {
        let report_raw = try_dispatch_app_ssot_rpc(
            r#"{"op":"inspect_context_report","max_context_tokens":8192,"supports_tools":true}"#,
        )
        .expect("inspect_context_report should dispatch");
        let report: flm_agent::context::ContextInspectorReport =
            serde_json::from_str(&report_raw).expect("valid ContextInspectorReport JSON");
        assert!(report.system_instructions_tokens > 0);
        assert_eq!(report.tools_tokens, 0);
        assert_eq!(report.skills_tokens, 0);
        assert_eq!(report.per_tool_usage.len(), 0);
        assert!(
            report.baseline_tokens < 512,
            "browser 8k baseline must not overflow with 47 native tools (got {})",
            report.baseline_tokens
        );
        assert!(report.free_tokens > 6_000);

        let clamped_raw =
            try_dispatch_app_ssot_rpc(r#"{"op":"inspect_context_report","max_context_tokens":0}"#)
                .expect("clamped report should dispatch");
        let clamped: flm_agent::context::ContextInspectorReport =
            serde_json::from_str(&clamped_raw).expect("valid clamped JSON");
        assert_eq!(clamped.max_context_tokens, MIN_INSPECT_MAX_CONTEXT_TOKENS);

        let sys_raw = try_dispatch_app_ssot_rpc(
            r#"{"op":"inspect_context_drilldown","target":"system","max_context_tokens":8192,"supports_tools":true}"#,
        )
        .expect("system drilldown should dispatch");
        let sys_detail: flm_agent::context::budget::ContextDrilldownDetail =
            serde_json::from_str(&sys_raw).expect("valid system drilldown");
        assert_ne!(sys_detail.title, "");
        assert_ne!(sys_detail.body.trim(), "");
        assert!(sys_detail.tokens > 0);

        let tools_raw = try_dispatch_app_ssot_rpc(
            r#"{"op":"inspect_context_drilldown","target":"tools","max_context_tokens":8192,"supports_tools":true}"#,
        )
        .expect("tools drilldown should dispatch");
        let tools_detail: flm_agent::context::budget::ContextDrilldownDetail =
            serde_json::from_str(&tools_raw).expect("valid tools drilldown");
        assert_eq!(tools_detail.tokens, 0);
        assert!(tools_detail.body.contains("read_file"));
        assert!(tools_detail.body.contains("On-demand"));

        let read_file_raw = try_dispatch_app_ssot_rpc(
            r#"{"op":"inspect_context_drilldown","target":"read_file","max_context_tokens":8192,"supports_tools":true}"#,
        )
        .expect("read_file drilldown should dispatch");
        let read_file_detail: flm_agent::context::budget::ContextDrilldownDetail =
            serde_json::from_str(&read_file_raw).expect("valid read_file drilldown");
        assert_eq!(read_file_detail.target, "read_file");
        assert_eq!(read_file_detail.tokens, 0);
        assert!(read_file_detail.body.contains("```json"));

        let missing_raw = try_dispatch_app_ssot_rpc(
            r#"{"op":"inspect_context_drilldown","target":"nonexistent_target_xyz","max_context_tokens":8192,"supports_tools":true}"#,
        )
        .expect("missing drilldown should dispatch");
        assert_eq!(missing_raw, "null");
    }
}
