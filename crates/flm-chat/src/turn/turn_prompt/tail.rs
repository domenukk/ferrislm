//! Submodule `turn_prompt_tail` extracted from `turn_prompt.rs` (`L113.B`).

pub(super) use super::*;
use crate::names::CHAR_SPACE;
pub use crate::turn::schema_sanitize::{
    ProviderSchemaTarget, STOP_SEQ_THINK_END, STOP_SEQ_TOOL_CALL_END,
    dynamic_stop_sequences_for_model, dynamic_stop_sequences_for_style, normalize_mcp_input_schema,
    sanitize_schema_for_provider,
};

/// Code/symbol markers that unconditionally enable local thinking in [`should_auto_think_locally`].
pub(super) const AUTO_THINK_CODE_MARKERS: &[&str] = &["```", "::", "fn ", "struct ", "impl "];

/// Conversational small-talk phrases that must never trigger local thinking on short messages.
pub(super) const AUTO_THINK_SMALL_TALK_PHRASES: &[&str] = &[
    "how are you",
    "how r u",
    "how's it going",
    "hows it going",
    "how is it going",
    "how do you do",
    "how have you been",
    "how's your day",
    "wie geht's",
    "wie gehts",
    "wie geht es",
    "comment ça va",
    "comment ca va",
    "comment allez-vous",
    "comment allez vous",
    "comment vas-tu",
    "comment vas tu",
    "cómo estás",
    "como estas",
    "cómo te va",
    "como te va",
    "qué tal",
    "que tal",
];

/// Analytical and multi-step reasoning phrases in English, German, French, and Spanish.
pub(super) const AUTO_THINK_REASONING_PHRASES: &[&str] = &[
    "why ",
    "how does ",
    "how do ",
    "how did ",
    "how can ",
    "how could ",
    "how would ",
    "how should ",
    "how to ",
    "how many ",
    "how much ",
    "how is it possible",
    "prove",
    "debug",
    "fix ",
    "implement",
    "design",
    "architect",
    "optimize",
    "analyze",
    "audit",
    "compare",
    "solve",
    "calculate",
    "step by step",
    "explain",
    "refactor",
    "warum ",
    "wieso ",
    "weshalb ",
    "wie funktioniert",
    "wie kann ",
    "wie berechnet",
    "wie löst",
    "wie loest",
    "erkläre",
    "erklaere",
    "unterschied",
    "vergleiche",
    "analysiere",
    "beweise",
    "berechne",
    "pourquoi ",
    "comment fonctionne",
    "comment faire",
    "comment peut-on",
    "comment résoudre",
    "comment resoudre",
    "comment calculer",
    "explique",
    "por qué",
    "por que ",
    "cómo funciona",
    "como funciona",
    "cómo puedo",
    "como puedo",
    "cómo resolver",
    "como resolver",
    "cómo calcular",
    "como calcular",
    "explica",
];

/// Minimum word count at which [`should_auto_think_locally`] enables thinking even without explicit keywords.
pub(super) const AUTO_THINK_MIN_WORD_COUNT: usize = 15;

/// Zero-latency prompt complexity router for local binary-template models (`edge0-8b` Bailing-V3 / `edge0-35b` Qwen3.6-MoE)
/// when `ThinkingMode::Auto` is active.
///
/// Because `ChatTemplate` must emit either `<role>ASSISTANT</role>\n<think>\n` (`ThinkingOption::On`)
/// or `<role>ASSISTANT</role>\n<think></think>` (`ThinkingOption::Off`) before token 0 is sampled,
/// `should_auto_think_locally` enables thinking (`true`) for planning, code blocks, math/proofs, debugging,
/// architecture/design queries, or multi-step prompts (`>= 15` words), and skips thinking (`false`)
/// for short greetings/lookups (`< 15` words without reasoning triggers).
#[must_use]
pub fn should_auto_think_locally(messages: &[Message], is_plan_mode: bool) -> bool {
    if is_plan_mode {
        return true;
    }
    if messages.last().is_some_and(|m| m.role == Role::Tool) {
        return false;
    }
    let Some(last_user) = messages.iter().rev().find(|m| m.role == Role::User) else {
        return false;
    };
    let mut text = String::new();
    for part in &last_user.content {
        if let ContentPart::Text(t) = part {
            text.push_str(t);
            text.push(CHAR_SPACE);
        }
    }
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    if AUTO_THINK_CODE_MARKERS.iter().any(|m| trimmed.contains(m)) {
        return true;
    }
    let lower = trimmed.to_lowercase();
    let word_count = trimmed.split_whitespace().count();
    if word_count >= AUTO_THINK_MIN_WORD_COUNT {
        return true;
    }
    if AUTO_THINK_SMALL_TALK_PHRASES
        .iter()
        .any(|phrase| lower.contains(phrase))
    {
        return false;
    }
    AUTO_THINK_REASONING_PHRASES
        .iter()
        .any(|kw| lower.contains(kw))
}

/// Persisted thinking mode resolution for sticky conversation prefix matching (`Track L153.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ThinkingResolution {
    /// Resolved thinking mode (true for enabled/detailed thinking, false for disabled).
    pub mode: bool,
    /// Conversation turn index at which thinking was resolved or updated.
    pub decided_at_turn: usize,
}

/// Global flag for Gate R adversarial verification of sticky thinking mode (`L153.A.1`).
pub static FORCE_REDECIDE_PER_MESSAGE_GATE_R: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Explicitly update the sticky thinking mode for a conversation (`Track L153.A.1`).
pub fn set_conversation_thinking_mode(
    app: &crate::ChatApp,
    conversation_id: &crate::types::ConversationId,
    mode: bool,
    turn: usize,
) {
    let res = ThinkingResolution {
        mode,
        decided_at_turn: turn,
    };
    tracing::info!(%conversation_id, mode, turn, "explicit thinking mode change");
    match app.inner.runtime_persistence.thinking_resolutions.write() {
        Ok(mut guard) => {
            guard.insert(conversation_id.clone(), res);
        }
        Err(poisoned) => {
            poisoned.into_inner().insert(conversation_id.clone(), res);
        }
    }
}

/// Formats an [`crate::turn::ensemble::EnsembleBranchSpec`] role suffix (`Rule CoW-Role-Suffix`, `L112.A.2`).
///
/// Renders the branch role and optional `system_prompt_override` as a post-fork `<ensemble_role_directive>`
/// suffix via [`flm_tokenizer::ChatTemplate::format_ensemble_role_directive_suffix`].
#[must_use]
pub fn prepare_ensemble_branch_role_suffix(
    template: &flm_tokenizer::ChatTemplate,
    spec: &crate::turn::ensemble::EnsembleBranchSpec,
) -> String {
    template.format_ensemble_role_directive_suffix(
        &spec.agent_role,
        spec.system_prompt_override.as_deref(),
    )
}

pub(super) fn resolve_turn_enable_thinking(
    app: &ChatAppInner,
    tree: &ConversationTree,
    preset: &Preset,
    turn_backend: &dyn InferenceBackend,
    (mode, enable_thinking_override, thinking_res): (
        SessionExecutionMode,
        Option<bool>,
        Option<(bool, usize)>,
    ),
    raw_messages: &[Message],
) -> Option<bool> {
    let is_remote = turn_backend.caps().execution_path == flm_agent::ExecutionPath::Remote;
    if let Some(explicit) = enable_thinking_override {
        if !FORCE_REDECIDE_PER_MESSAGE_GATE_R.load(std::sync::atomic::Ordering::Relaxed) {
            let res = ThinkingResolution {
                mode: explicit,
                decided_at_turn: tree.nodes.len(),
            };
            app.runtime_persistence
                .thinking_resolutions
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(tree.conversation_id.clone(), res);
        }
        Some(explicit)
    } else if matches!(
        preset.thinking_mode,
        crate::types::ThinkingMode::On | crate::types::ThinkingMode::Compact
    ) || (preset.thinking_enabled
        && preset.thinking_mode != crate::types::ThinkingMode::Auto)
    {
        Some(true)
    } else if preset.thinking_mode == crate::types::ThinkingMode::Off {
        Some(false)
    } else if is_remote {
        if let Some((persisted_mode, _turn)) = thinking_res {
            Some(persisted_mode)
        } else if mode == SessionExecutionMode::PlanReadOnly {
            Some(true)
        } else {
            None
        }
    } else if thinking_res.is_some()
        || preset.thinking_mode == crate::types::ThinkingMode::Auto
        || FORCE_REDECIDE_PER_MESSAGE_GATE_R.load(std::sync::atomic::Ordering::Relaxed)
    {
        let suppress_tool_followup = thinking_res.is_none()
            && mode != SessionExecutionMode::PlanReadOnly
            && raw_messages.last().is_some_and(|m| m.role == Role::Tool);
        let suppress_by_checkpoint_default = thinking_res.is_none()
            && !turn_backend.default_thinking_enabled()
            && !FORCE_REDECIDE_PER_MESSAGE_GATE_R.load(std::sync::atomic::Ordering::Relaxed);
        if suppress_tool_followup || suppress_by_checkpoint_default {
            Some(false)
        } else {
            Some(resolve_sticky_thinking_for_turn(app, tree, raw_messages).mode)
        }
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct ResolvedTurnSampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: Option<usize>,
    pub repetition_penalty: Option<f32>,
    pub min_p: Option<f32>,
}

/// Resolves effective generation sampling parameters with strict precedence:
/// `per_model override > global override > specialist preset > checkpoint default_sampling > assistant default`.
pub(super) fn resolve_effective_turn_sampling(
    turn_backend: &dyn InferenceBackend,
    preset: &Preset,
    live_sampling: &LiveSamplingOverrides,
) -> ResolvedTurnSampling {
    const COMPACT_LOCAL_DEFAULT_TEMP: f32 = 0.3;
    const COMPACT_LOCAL_DEFAULT_MIN_P: f32 = 0.10;

    let is_compact_local_non_reasoning = matches!(
        turn_backend.caps().execution_path,
        flm_agent::ExecutionPath::GpuVulkan
            | flm_agent::ExecutionPath::WebGpu
            | flm_agent::ExecutionPath::CpuReference
    ) && !turn_backend.caps().supports_reasoning;

    let default_assistant = Preset::default_assistant();
    let is_default_assistant = preset.id == default_assistant.id;
    let ckpt = if is_default_assistant {
        turn_backend.default_sampling()
    } else {
        None
    };

    let uses_default_assistant_temp = is_default_assistant
        && (preset.temperature - default_assistant.temperature).abs() <= f32::EPSILON;
    let fallback_temp = if uses_default_assistant_temp {
        if let Some(ckpt_temp) = ckpt.and_then(|s| s.temperature) {
            ckpt_temp
        } else if is_compact_local_non_reasoning {
            COMPACT_LOCAL_DEFAULT_TEMP
        } else {
            preset.temperature
        }
    } else if is_compact_local_non_reasoning
        && (preset.temperature - default_assistant.temperature).abs() <= f32::EPSILON
    {
        COMPACT_LOCAL_DEFAULT_TEMP
    } else {
        preset.temperature
    };

    let uses_default_assistant_top_p =
        is_default_assistant && (preset.top_p - default_assistant.top_p).abs() <= f32::EPSILON;
    let fallback_top_p = if uses_default_assistant_top_p {
        ckpt.and_then(|s| s.top_p).unwrap_or(preset.top_p)
    } else {
        preset.top_p
    };

    let uses_default_assistant_top_k =
        is_default_assistant && preset.top_k == default_assistant.top_k;
    let fallback_top_k = if uses_default_assistant_top_k {
        ckpt.and_then(|s| s.top_k)
            .or_else(|| preset.top_k.map(|k| k as usize))
    } else {
        preset.top_k.map(|k| k as usize)
    };
    let uses_default_assistant_min_p =
        is_default_assistant && preset.min_p == default_assistant.min_p;
    let fallback_min_p = if uses_default_assistant_min_p {
        ckpt.and_then(|s| s.min_p).or(preset.min_p)
    } else {
        preset.min_p
    };

    let temperature = live_sampling.temperature().unwrap_or(fallback_temp);
    let top_p = live_sampling.top_p().unwrap_or(fallback_top_p);
    let top_k = live_sampling.top_k.or(fallback_top_k);
    let repetition_penalty = preset
        .repetition_penalty
        .or_else(|| ckpt.and_then(|s| s.repetition_penalty));
    let min_p = fallback_min_p
        .or_else(|| is_compact_local_non_reasoning.then_some(COMPACT_LOCAL_DEFAULT_MIN_P));

    ResolvedTurnSampling {
        temperature,
        top_p,
        top_k,
        repetition_penalty,
        min_p,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn should_auto_think_locally_distinguishes_greetings_from_analytical_queries() {
        let negatives = [
            "Hi! How are you?",
            "Hello, how's it going?",
            "How do you do?",
            "Hallo! Wie geht's dir?",
            "Wie geht es Ihnen heute?",
            "Salut, comment ça va ?",
            "Bonjour, comment allez-vous ?",
            "¡Hola! ¿Cómo estás?",
            "Hola, ¿cómo te va?",
            "What is the capital of France?",
            "wo ist larnaca",
        ];
        for prompt in negatives {
            let msgs = [Message::new(Role::User, prompt)];
            assert!(
                !should_auto_think_locally(&msgs, false),
                "expected should_auto_think_locally=false for greeting/lookup: {prompt:?}"
            );
        }

        let positives = [
            "How does RAFT leader election work?",
            "Why does Rust prevent data races?",
            "Explain the difference between TCP and UDP step by step.",
            "Wie funktioniert ein B-Baum im Detail?",
            "Warum verwendet Rust Ownership?",
            "Comment fonctionne l'algorithme de Raft ?",
            "Pourquoi ce programme plante ?",
            "¿Cómo funciona el recolector de basura?",
            "¿Por qué falla este cálculo?",
            "Please debug this ```rust\nfn main() {}\n``` snippet.",
        ];
        for prompt in positives {
            let msgs = [Message::new(Role::User, prompt)];
            assert!(
                should_auto_think_locally(&msgs, false),
                "expected should_auto_think_locally=true for analytical query: {prompt:?}"
            );
        }

        let greeting = [Message::new(Role::User, "Hi! How are you?")];
        assert!(
            should_auto_think_locally(&greeting, true),
            "plan mode must always enable thinking"
        );
    }

    #[test]
    fn history_sent_to_the_model_carries_compact_tool_results() {
        let full = r#"{"path":"a.txt","bytes_written":3,"status":"written","unified_diff":"--- a\n+++ b","sha256":"0cde5515dd6b2c53ef19dd6644be441cefcf24e58a628a287dc2bef2d1cdcddb","ledger_seq":4,"actor_badge":"🤖 Main Agent · file_write","visualization":{"kind":"file_diff"}}"#;
        let assistant = Message {
            id: MessageId::new("asst"),
            role: Role::Assistant,
            content: vec![
                ContentPart::ToolResult {
                    id: flm_agent::ToolCallId::new("call_1"),
                    output: full.to_owned(),
                    is_error: false,
                },
                ContentPart::Text("Done.".to_owned()),
            ],
            meta: MessageMeta::default(),
        };

        let history = normalize_and_strip_history(
            vec![Message::new(Role::User, "write a.txt"), assistant],
            HistoryReasoning::Strip,
        );

        let outputs: Vec<&str> = history
            .iter()
            .flat_map(|m| m.content.iter())
            .filter_map(|part| match part {
                ContentPart::ToolResult { output, .. } => Some(output.as_str()),
                _ => None,
            })
            .collect();
        let expected = flm_agent::tools::model_view::model_facing_tool_output(full);
        assert_eq!(outputs, vec![expected.as_ref()]);
        assert!(
            outputs
                .iter()
                .all(|o| !o.contains("visualization") && !o.contains("actor_badge"))
        );
    }

    #[tokio::test]
    async fn live_sampling_and_notification_hot_reload_update_runtime_immediately() {
        #[derive(Debug)]
        struct StubBackend(flm_agent::BackendCaps);
        impl InferenceBackend for StubBackend {
            fn caps(&self) -> &flm_agent::BackendCaps {
                &self.0
            }
            fn generate(&self, _req: GenerateRequest) -> flm_agent::GenerateFuture<'_> {
                Box::pin(async { Err("stub".to_owned()) })
            }
        }

        let tmp = tempfile::tempdir().expect("tempdir");
        let caps = flm_agent::BackendCaps {
            supports_reasoning: true,
            supports_tools: true,
            max_context_length: TokenCount::new(16_384),
            execution_path: flm_agent::ExecutionPath::GpuVulkan,
        };
        let app = crate::ChatApp::open(
            crate::ChatConfig::new(tmp.path()),
            Arc::new(StubBackend(caps)),
        )
        .await
        .expect("open ChatApp");

        let preset_id = PresetId::assistant();
        let default_preset = Preset::default_assistant();
        let mut tree = ConversationTree::new(
            crate::types::ConversationId::new("conv_live_sampling"),
            preset_id.clone(),
        );
        tree.append_user_message("Explain ownership.".to_owned(), Vec::new())
            .expect("append user message");

        // 1. Default config leaves preset sampling parameters untouched.
        let base_req = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
        assert!((base_req.temperature - default_preset.temperature).abs() < f32::EPSILON);
        assert!((base_req.top_p - default_preset.top_p).abs() < f32::EPSILON);
        assert_eq!(base_req.top_k, default_preset.top_k.map(|k| k as usize));
        assert_eq!(
            base_req.max_tokens,
            default_preset.max_tokens.map(TokenCount::new)
        );
        assert_eq!(base_req.seed, None);

        // 2. Patch sampling settings (including temperature = 0.7 matching SamplingConfig::default
        //    so provenance distinguishes explicit user setting from default) and seed.
        let sampling_patch = flm_config::ConfigPatch::Batch(vec![
            flm_config::ConfigPatch::SamplingDefaults {
                temperature: Some(0.7),
                top_p: Some(0.82),
                top_k: Some(24),
                max_tokens: Some(1536),
            },
            flm_config::ConfigPatch::SamplingSeed(Some(4242)),
        ]);
        app.config_service()
            .apply(sampling_patch)
            .await
            .expect("apply sampling patch");

        let patched_req = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
        assert!((patched_req.temperature - 0.7).abs() < 1e-5);
        assert!((patched_req.top_p - 0.82).abs() < 1e-5);
        assert_eq!(patched_req.top_k, Some(24));
        assert_eq!(patched_req.max_tokens, Some(TokenCount::new(1536)));
        assert_eq!(patched_req.seed, Some(4242));

        // 3. Clearing seed unpins immediately on the next turn.
        app.config_service()
            .apply(flm_config::ConfigPatch::SamplingSeed(None))
            .await
            .expect("clear seed patch");
        let unpinned_req = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
        assert_eq!(unpinned_req.seed, None);

        // 4. Notification preferences hot-reload immediately into DecisionAndAttentionHub.
        let notif_patch = flm_config::ConfigPatch::NotificationSettings {
            system_notifications: false,
            sound: false,
            attention_banner: false,
        };
        app.config_service()
            .apply(notif_patch)
            .await
            .expect("apply notification patch");
        let live_notif = app.inner().attention_hub.config();
        assert!(!live_notif.notify_on_decision_required);
        assert!(!live_notif.os_notifications_on_decision);
        assert!(!live_notif.in_app_decision_banners);
        assert!(!live_notif.cli_terminal_bell_on_decision);
    }

    #[derive(Debug)]
    struct NamedStubBackend {
        model_id: String,
        caps: flm_agent::BackendCaps,
    }

    impl InferenceBackend for NamedStubBackend {
        fn caps(&self) -> &flm_agent::BackendCaps {
            &self.caps
        }

        fn model_id(&self) -> &str {
            &self.model_id
        }

        fn generate(&self, _req: GenerateRequest) -> flm_agent::GenerateFuture<'_> {
            Box::pin(async { Err("stub".to_owned()) })
        }
    }

    fn extract_system_prompt(req: &GenerateRequest) -> String {
        match req.messages.iter().find(|m| m.role == Role::System) {
            Some(m) => m
                .content
                .iter()
                .filter_map(|p| match p {
                    ContentPart::Text(t) => Some(t.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n"),
            None => String::new(),
        }
    }

    #[tokio::test]
    async fn builtin_and_custom_persona_presets_resolve_distinct_prompts_and_sampling() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let caps = flm_agent::BackendCaps {
            supports_reasoning: true,
            supports_tools: true,
            max_context_length: TokenCount::new(16_384),
            execution_path: flm_agent::ExecutionPath::Remote,
        };
        let mut cfg = crate::ChatConfig::new(tmp.path());
        cfg.max_turn_tokens = None;
        cfg.agent_config
            .agents
            .upsert_profile(flm_config::AgentProfileConfig {
                name: "my_reviewer".to_owned(),
                description: "Strict security and correctness reviewer".to_owned(),
                mode: flm_config::AgentProfileMode::Primary,
                model: Some("reviewer-model-v2".to_owned()),
                temperature: Some(0.12),
                top_p: Some(0.81),
                thinking_budget: Some(2048),
                max_tokens: Some(6144),
                max_steps: Some(9),
                execution_mode: None,
                allow_file_mutations: false,
                allowed_tools: Vec::new(),
                denied_tools: Vec::new(),
                permissions: std::collections::BTreeMap::new(),
                system_prompt: Some(
                    "Review diffs for memory safety and missing error paths only.".to_owned(),
                ),
                source_path: None,
                isolation: flm_config::AgentIsolationMode::None,
                memory_scope: flm_config::AgentMemoryScope::None,
                background: false,
                effort: None,
            });
        cfg.agent_config
            .agents
            .upsert_profile(flm_config::AgentProfileConfig {
                name: "systems_engineer".to_owned(),
                description: "Systems engineering specialist".to_owned(),
                mode: flm_config::AgentProfileMode::Primary,
                model: None,
                temperature: Some(0.22),
                top_p: Some(0.95),
                thinking_budget: None,
                max_tokens: None,
                max_steps: None,
                execution_mode: None,
                allow_file_mutations: true,
                allowed_tools: Vec::new(),
                denied_tools: Vec::new(),
                permissions: std::collections::BTreeMap::new(),
                system_prompt: Some("Focus strictly on low-level Rust invariants.".to_owned()),
                source_path: None,
                isolation: flm_config::AgentIsolationMode::None,
                memory_scope: flm_config::AgentMemoryScope::None,
                background: false,
                effort: None,
            });
        let app = crate::ChatApp::open(
            cfg,
            Arc::new(NamedStubBackend {
                model_id: "default-model".to_owned(),
                caps,
            }),
        )
        .await
        .expect("open ChatApp");

        let make_tree = |conv: &str, preset: &PresetId| {
            let mut tree =
                ConversationTree::new(crate::types::ConversationId::new(conv), preset.clone());
            tree.append_user_message("Inspect this function.".to_owned(), Vec::new())
                .expect("append user");
            tree
        };

        let p_asst = PresetId::assistant();
        let p_custom = PresetId::new("my_reviewer");
        let p_custom_hyphen = PresetId::new("my-reviewer");
        let p_systems = PresetId::new("systems_engineer");
        let p_removed_legacy = PresetId::new("rust_ace");

        let req_asst =
            prepare_turn_request(app.inner(), &p_asst, &make_tree("c_asst", &p_asst), None).await;
        let tree_custom = make_tree("c_custom", &p_custom);
        let session_custom = derive_turn_session(app.inner(), &p_custom, &tree_custom, None).await;
        let req_custom = prepare_turn_request(app.inner(), &p_custom, &tree_custom, None).await;
        let req_custom_hyphen = prepare_turn_request(
            app.inner(),
            &p_custom_hyphen,
            &make_tree("c_custom_h", &p_custom_hyphen),
            None,
        )
        .await;
        let req_systems = prepare_turn_request(
            app.inner(),
            &p_systems,
            &make_tree("c_sys", &p_systems),
            None,
        )
        .await;
        let req_legacy = prepare_turn_request(
            app.inner(),
            &p_removed_legacy,
            &make_tree("c_legacy", &p_removed_legacy),
            None,
        )
        .await;

        let sys_asst = extract_system_prompt(&req_asst);
        let sys_custom = extract_system_prompt(&req_custom);
        let sys_custom_hyphen = extract_system_prompt(&req_custom_hyphen);
        let sys_systems = extract_system_prompt(&req_systems);
        let sys_legacy = extract_system_prompt(&req_legacy);

        assert!(
            sys_custom.contains("Review diffs for memory safety"),
            "{sys_custom}"
        );
        assert_eq!(sys_custom_hyphen, sys_custom);
        assert!(
            sys_systems.contains("low-level Rust invariants"),
            "{sys_systems}"
        );
        assert_ne!(sys_custom, sys_asst);
        assert_ne!(sys_systems, sys_asst);
        assert_ne!(sys_custom, sys_systems);
        assert_eq!(
            sys_legacy, sys_asst,
            "removed legacy preset slug must fall back cleanly to built-in assistant"
        );

        let remote_floor = Some(TokenCount::new(crate::app_mount::DEFAULT_MAX_TURN_TOKENS));
        assert!((req_systems.temperature - 0.22).abs() < 1e-5);
        assert!((req_systems.top_p - 0.95).abs() < 1e-5);
        assert_eq!(req_systems.max_tokens, remote_floor);

        assert!((req_custom.temperature - 0.12).abs() < 1e-5);
        assert!((req_custom.top_p - 0.81).abs() < 1e-5);
        assert_eq!(req_custom.enable_thinking, Some(true));
        assert_eq!(session_custom.preset.max_tokens, Some(6144));
        assert_eq!(session_custom.preset.max_steps, Some(9));
        assert_eq!(
            session_custom.preset.model.as_deref(),
            Some("reviewer-model-v2")
        );

        // Verify `[ext].assistant.active_preset` redirects default `assistant` preset cleanly.
        let ext_patch = flm_config::ConfigPatch::ExtSet {
            key: flm_config::ExtKeyName::parse(
                flm_config::ext_registry::ASSISTANT_ACTIVE_PRESET.name(),
            )
            .expect("valid ASSISTANT_ACTIVE_PRESET key"),
            value: toml::Value::String("systems_engineer".to_owned()),
        };
        app.config_service()
            .apply(ext_patch)
            .await
            .expect("apply active_preset ext patch");
        let redirected = prepare_turn_request(
            app.inner(),
            &p_asst,
            &make_tree("c_asst_redirect", &p_asst),
            None,
        )
        .await;
        assert!(
            extract_system_prompt(&redirected).contains("low-level Rust invariants"),
            "assistant preset must honor [ext].assistant.active_preset"
        );
    }

    #[tokio::test]
    async fn per_model_sampling_overrides_apply_only_to_matching_model_and_invalidate_cache() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let caps = flm_agent::BackendCaps {
            supports_reasoning: true,
            supports_tools: true,
            max_context_length: TokenCount::new(16_384),
            execution_path: flm_agent::ExecutionPath::Remote,
        };
        let mut cfg = crate::ChatConfig::new(tmp.path());
        cfg.max_turn_tokens = None;
        cfg.agent_config.sampling.per_model.insert(
            "org/model-a".to_owned(),
            flm_config::sampling::ModelSamplingOverride {
                temperature: Some(flm_config::sampling::FiniteF64::new(0.11).expect("f64")),
                top_p: Some(flm_config::sampling::FiniteF64::new(0.77).expect("f64")),
                top_k: Some(16),
                max_output_tokens: Some(1200),
                seed: Some(777),
                reasoning_budget: Some(512),
            },
        );
        cfg.agent_config.sampling.per_model.insert(
            "model-c".to_owned(),
            flm_config::sampling::ModelSamplingOverride {
                temperature: Some(flm_config::sampling::FiniteF64::new(0.88).expect("f64")),
                ..flm_config::sampling::ModelSamplingOverride::default()
            },
        );

        let app = crate::ChatApp::open(
            cfg,
            Arc::new(NamedStubBackend {
                model_id: "org/model-a".to_owned(),
                caps: caps.clone(),
            }),
        )
        .await
        .expect("open ChatApp");

        let preset_id = PresetId::assistant();
        let default_preset = Preset::default_assistant();
        let mut tree = ConversationTree::new(
            crate::types::ConversationId::new("conv_per_model"),
            preset_id.clone(),
        );
        tree.append_user_message("Compare sorting algorithms.".to_owned(), Vec::new())
            .expect("append user");

        // Model A gets exact per-model override.
        let req_a = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
        assert!((req_a.temperature - 0.11).abs() < 1e-5);
        assert!((req_a.top_p - 0.77).abs() < 1e-5);
        assert_eq!(req_a.top_k, Some(16));
        assert_eq!(req_a.max_tokens, Some(TokenCount::new(1200)));
        assert_eq!(req_a.seed, Some(777));

        // Model B (unmatched) stays on preset defaults even with global override unset.
        app.inner()
            .backend_router
            .switch_backend(crate::backend::BackendTarget::Remote(Arc::new(
                NamedStubBackend {
                    model_id: "org/model-b".to_owned(),
                    caps: caps.clone(),
                },
            )))
            .expect("switch to model B");
        let req_b = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
        assert!((req_b.temperature - default_preset.temperature).abs() < 1e-5);
        assert!((req_b.top_p - default_preset.top_p).abs() < 1e-5);
        assert_eq!(req_b.seed, None);

        // Apply global `[sampling]` override: Model B inherits global override, while Model A keeps per-model override!
        app.config_service()
            .apply(flm_config::ConfigPatch::SamplingDefaults {
                temperature: Some(0.55),
                top_p: Some(0.91),
                top_k: Some(50),
                max_tokens: Some(3000),
            })
            .await
            .expect("apply global sampling patch");
        let req_b_global = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
        assert!((req_b_global.temperature - 0.55).abs() < 1e-5);
        assert!((req_b_global.top_p - 0.91).abs() < 1e-5);
        assert_eq!(req_b_global.top_k, Some(50));
        assert_eq!(req_b_global.max_tokens, Some(TokenCount::new(3000)));

        // Switch back to Model A: per-model override beats explicit global override!
        app.inner()
            .backend_router
            .switch_backend(crate::backend::BackendTarget::Remote(Arc::new(
                NamedStubBackend {
                    model_id: "org/model-a".to_owned(),
                    caps: caps.clone(),
                },
            )))
            .expect("switch back to model A");
        let req_a_over_global = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
        assert!((req_a_over_global.temperature - 0.11).abs() < 1e-5);
        assert!((req_a_over_global.top_p - 0.77).abs() < 1e-5);
        assert_eq!(req_a_over_global.top_k, Some(16));
        assert_eq!(req_a_over_global.max_tokens, Some(TokenCount::new(1200)));

        // Switch to `provider/model-c`: basename match overrides temperature while inheriting global top_p/top_k!
        app.inner()
            .backend_router
            .switch_backend(crate::backend::BackendTarget::Remote(Arc::new(
                NamedStubBackend {
                    model_id: "provider/model-c".to_owned(),
                    caps,
                },
            )))
            .expect("switch to model C");
        let req_c = prepare_turn_request(app.inner(), &preset_id, &tree, None).await;
        assert!((req_c.temperature - 0.88).abs() < 1e-5);
        assert!((req_c.top_p - 0.91).abs() < 1e-5);
        assert_eq!(req_c.top_k, Some(50));
    }
}
