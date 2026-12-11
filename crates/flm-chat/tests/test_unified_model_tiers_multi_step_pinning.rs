// verification-level: V5
#![forbid(unsafe_code)]
//! Layer 9 Conformance Suite for Track L116:
//! Auto multi-model roster assignment, concurrent multi-conversation tier routing,
//! and multi-step tool-turn model pinning (`Tiny`, `Small`, `Medium`).
#![cfg(test)]

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend, Role,
    TokenCount, TokenEvent,
    backend::{GenerationHandle, NextEventFuture},
};

fn create_dummy_ready_model_dir(models_dir: &std::path::Path, model_id: &str) {
    let dir = models_dir.join(model_id);
    std::fs::create_dir_all(&dir).expect("create model dir");
    let config_json = match model_id {
        "qwen3.5-0.8b" | "qwen3.5-4b" => {
            r#"{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","text_config":{"num_hidden_layers":28},"vision_config":{"depth":24}}"#
        }
        "edge0-8b" => r#"{"architectures":["BailingMoeV3ForCausalLM"],"num_hidden_layers":24}"#,
        "edge0-35b" => {
            r#"{"architectures":["Qwen3_5MoeForConditionalGeneration"],"model_type":"qwen3_5_moe","text_config":{"num_hidden_layers":40}}"#
        }
        _ => r#"{"architectures":["Qwen3ForCausalLM"],"num_hidden_layers":28}"#,
    };
    std::fs::write(dir.join("config.json"), config_json).expect("write config.json");
    std::fs::write(dir.join("model.safetensors"), b"dummy_weights").expect("write weights");
}

#[derive(Debug)]
struct PacedChunkHandle {
    chunks: VecDeque<String>,
}

impl GenerationHandle for PacedChunkHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let next = self.chunks.pop_front();
        Box::pin(async move {
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
            next.map(|t| TokenEvent::content_with_token_id(t, Some(1)))
        })
    }

    fn abort(&mut self) {}
}

#[derive(Debug)]
struct PerModelMultiStepBackend {
    model_id: String,
    caps: BackendCaps,
    calls_with_user_prompts: Mutex<Vec<Vec<String>>>,
}

impl PerModelMultiStepBackend {
    fn new(model_id: &str) -> Arc<Self> {
        Arc::new(Self {
            model_id: model_id.to_owned(),
            caps: BackendCaps {
                max_context_length: TokenCount::new(65_536),
                supports_reasoning: true,
                supports_tools: true,
                execution_path: ExecutionPath::GpuVulkan,
            },
            calls_with_user_prompts: Mutex::new(Vec::new()),
        })
    }

    fn call_count(&self) -> usize {
        self.calls_with_user_prompts
            .lock()
            .expect("lock calls_with_user_prompts")
            .len()
    }
}

impl InferenceBackend for PerModelMultiStepBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let user_texts: Vec<String> = req
            .messages
            .iter()
            .filter(|m| m.role == Role::User)
            .flat_map(|m| {
                m.content.iter().filter_map(|p| match p {
                    flm_agent::ContentPart::Text(t) => Some(t.clone()),
                    _ => None,
                })
            })
            .collect();
        self.calls_with_user_prompts
            .lock()
            .expect("lock calls_with_user_prompts")
            .push(user_texts.clone());

        let all_text: String = req
            .messages
            .iter()
            .flat_map(|m| {
                m.content.iter().filter_map(|p| match p {
                    flm_agent::ContentPart::Text(t) => Some(t.as_str()),
                    _ => None,
                })
            })
            .collect::<Vec<_>>()
            .join("\n");
        let is_triage = all_text.contains("Triage Router")
            || all_text.contains("route_to_tier")
            || all_text.contains("continue_with_tools");

        let has_tool_result = req.messages.iter().any(|m| {
            m.content
                .iter()
                .any(|p| matches!(p, flm_agent::ContentPart::ToolResult { .. }))
        });
        let last_user = user_texts.last().cloned().unwrap_or_else(String::new);
        let model_id = self.model_id.clone();

        let think_prefix = if req.enable_thinking == Some(true) {
            Some("Thinking...</think>".to_owned())
        } else {
            None
        };
        let chunks: VecDeque<String> = if is_triage {
            if last_user.contains("[CONV_SMALL]") {
                VecDeque::from(vec![
                    r#"{"action":"route_to_tier","complexity":"moderate","target_tier":"small","thinking_mode":"light","reason":"4B coding task"}"#.to_owned(),
                ])
            } else if last_user.contains("[CONV_MEDIUM]") {
                VecDeque::from(vec![
                    r#"{"action":"route_to_tier","complexity":"high","target_tier":"medium","thinking_mode":"normal","reason":"8B reasoning task"}"#.to_owned(),
                ])
            } else {
                VecDeque::from(vec![
                    r#"{"action":"continue_with_tools","complexity":"low","thinking_mode":"off","reason":"handle on tiny"}"#.to_owned(),
                ])
            }
        } else if !has_tool_result && !last_user.contains("FOLLOWUP") {
            let expr = if last_user.contains("[CONV_SMALL]") {
                "7 * 8"
            } else if last_user.contains("[CONV_MEDIUM]") {
                "12 * 12"
            } else {
                "3 + 4"
            };
            let mut out = VecDeque::new();
            if let Some(tp) = think_prefix {
                out.push_back(tp);
            }
            out.push_back(format!("Step0 on `{model_id}`: "));
            out.push_back(format!(
                "<tool_call>{{\"name\":\"calculator\",\"arguments\":{{\"expression\":\"{expr}\"}}}}</tool_call>"
            ));
            out
        } else {
            let step_label = if last_user.contains("FOLLOWUP") {
                "TURN2"
            } else {
                "STEP1"
            };
            let mut out = VecDeque::new();
            if let Some(tp) = think_prefix {
                out.push_back(tp);
            }
            out.push_back(format!("[MODEL={model_id}][{step_label}] "));
            out.push_back(format!("Completed for `{last_user}`"));
            out
        };

        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(PacedChunkHandle { chunks });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_layer9_auto_multi_model_concurrent_conversations_and_multi_step_pinning() {
    let temp = tempfile::tempdir().expect("tempdir");
    let store_dir = temp.path().join("store");
    let models_dir = temp.path().join("models");
    create_dummy_ready_model_dir(&models_dir, "qwen3.5-0.8b");
    create_dummy_ready_model_dir(&models_dir, "qwen3.5-4b");
    create_dummy_ready_model_dir(&models_dir, "edge0-8b");

    let backend_tiny = PerModelMultiStepBackend::new("qwen3.5-0.8b");
    let backend_small = PerModelMultiStepBackend::new("qwen3.5-4b");
    let backend_medium = PerModelMultiStepBackend::new("edge0-8b");

    let mut cfg = flm_chat::ChatConfig::new(&store_dir);
    cfg.auto_title = false;
    cfg.models_dir = Some(models_dir);
    cfg.agent_config.model_tiers.coalesce_in_flight_prefill = false;
    cfg.agent_config.model_tiers.reuse_resident_model = false;
    cfg.agent_config.model_tiers.dynamic_free_prefill_upgrade = false;
    let app = flm_chat::ChatApp::open(cfg, backend_tiny.clone())
        .await
        .expect("open ChatApp");

    app.register_local_model_backend("qwen3.5-0.8b", backend_tiny.clone());
    app.register_local_model_backend("qwen3.5-4b", backend_small.clone());
    app.register_local_model_backend("edge0-8b", backend_medium.clone());

    // Verify auto-populated roster when > 1 models are installed without manual tier assignment
    let snap = app.capture_scheduler_runtime_snapshot().await;
    assert_eq!(snap.roster.tiny.as_deref(), Some("qwen3.5-0.8b"));
    assert_eq!(snap.roster.small.as_deref(), Some("qwen3.5-4b"));
    assert_eq!(snap.roster.medium.as_deref(), Some("edge0-8b"));

    let conv_tiny = app
        .create(flm_chat::PresetId::new("assistant"))
        .await
        .expect("conv_tiny");
    let conv_small = app
        .create(flm_chat::PresetId::new("assistant"))
        .await
        .expect("conv_small");
    let conv_medium = app
        .create(flm_chat::PresetId::new("assistant"))
        .await
        .expect("conv_medium");

    let run_conv = |app: flm_chat::ChatApp,
                    conv: flm_chat::ConversationId,
                    tag: &'static str,
                    expected_model: &'static str,
                    expected_calc: &'static str| async move {
        // Turn 1: Auto model selection -> Step 0 (tool call) -> Tool execution -> Step 1 (final answer)
        let mut inp1 = flm_chat::UserInput::text(format!("[{tag}] compute multi-step"));
        inp1.model_override = Some("auto".to_owned());
        let mut s1 = app.send(conv.clone(), inp1).await.expect("send turn 1");
        let mut text1 = String::new();
        let mut tools1 = Vec::new();
        while let Some(ev) = s1.next().await {
            match ev {
                flm_chat::ChatEvent::Delta { text } => text1.push_str(&text),
                flm_chat::ChatEvent::ToolResult { preview, ok, .. } => {
                    assert!(ok, "tool call in {tag} must succeed");
                    tools1.push(preview);
                }
                _ => {}
            }
        }
        assert!(
            tools1.iter().any(|r| r.contains(expected_calc)),
            "expected calculator result {expected_calc} in {tag}, got {tools1:?}"
        );
        assert!(
            text1.contains(&format!("Step0 on `{expected_model}`")),
            "Step 0 of {tag} must execute on `{expected_model}`, got: {text1:?}"
        );
        assert!(
            text1.contains(&format!("[MODEL={expected_model}][STEP1]")),
            "Step 1 of {tag} must stay pinned to `{expected_model}` even when concurrent turns switch models, got: {text1:?}"
        );

        // Turn 2: Follow-up turn in Auto mode
        let mut inp2 = flm_chat::UserInput::text(format!("[{tag}] FOLLOWUP check"));
        inp2.model_override = Some("auto".to_owned());
        let mut s2 = app.send(conv.clone(), inp2).await.expect("send turn 2");
        let mut text2 = String::new();
        while let Some(ev) = s2.next().await {
            if let flm_chat::ChatEvent::Delta { text } = ev {
                text2.push_str(&text);
            }
        }
        assert!(
            text2.contains(&format!("[MODEL={expected_model}][TURN2]")),
            "Turn 2 of {tag} must execute on `{expected_model}`, got: {text2:?}"
        );
    };

    tokio::join!(
        run_conv(app.clone(), conv_tiny, "CONV_TINY", "qwen3.5-0.8b", "7"),
        run_conv(app.clone(), conv_small, "CONV_SMALL", "qwen3.5-4b", "56"),
        run_conv(app.clone(), conv_medium, "CONV_MEDIUM", "edge0-8b", "144"),
    );

    assert!(
        backend_tiny.call_count() >= 3,
        "Tiny backend must serve triage and CONV_TINY multi-step turns"
    );
    assert_eq!(
        backend_small.call_count(),
        3,
        "Small backend (`qwen3.5-4b`) must serve exactly Step 0, Step 1, and Turn 2 of CONV_SMALL"
    );
    assert_eq!(
        backend_medium.call_count(),
        3,
        "Medium backend (`edge0-8b`) must serve exactly Step 0, Step 1, and Turn 2 of CONV_MEDIUM"
    );
}

#[derive(Debug)]
struct DecliningMounter;

impl flm_chat::app::LocalModelMounter for DecliningMounter {
    fn mount_local_model<'a>(
        &'a self,
        _app: &'a flm_chat::ChatApp,
        _model_id: &'a str,
    ) -> flm_chat::app::LocalModelMountFuture<'a> {
        Box::pin(async move { Ok(false) })
    }
}

#[tokio::test]
async fn test_reuse_resident_model_and_honest_fallback_when_mount_declined() {
    let temp = tempfile::tempdir().expect("tempdir");
    let store_dir = temp.path().join("store");
    let models_dir = temp.path().join("models");
    create_dummy_ready_model_dir(&models_dir, "qwen3.5-0.8b");
    create_dummy_ready_model_dir(&models_dir, "edge0-8b");

    let backend_medium = PerModelMultiStepBackend::new("edge0-8b");

    // 1. Default config has `reuse_resident_model == true`.
    // When `edge0-8b` (`Medium`) is the active mounted model and idle, `Auto` reuses `edge0-8b`
    // instead of spinning down to `qwen3.5-0.8b` (`Tiny`).
    let mut cfg = flm_chat::ChatConfig::new(&store_dir);
    cfg.auto_title = false;
    cfg.models_dir = Some(models_dir);
    cfg.agent_config.model_tiers.reuse_resident_model = true;
    let app = flm_chat::ChatApp::open(cfg, backend_medium.clone())
        .await
        .expect("open ChatApp with medium model mounted");

    let snap = app.capture_scheduler_runtime_snapshot().await;
    assert!(snap.reuse_resident_model);
    assert_eq!(snap.active_local_model_id.as_deref(), Some("edge0-8b"));

    let plan = app
        .schedule_turn_with_pre_agent(
            "Hi! Quick question.",
            flm_config::tiers::TurnRoutingDirective::SmartSchedule {
                cloud_policy: flm_config::TurnCloudPolicy::Auto,
            },
            12,
        )
        .await
        .expect("schedule turn with resident medium model");
    assert_eq!(plan.final_model_id, "edge0-8b");
    assert_eq!(plan.final_tier, Some(flm_config::ModelTierSlot::Medium));

    // 2. When a turn explicitly pins an unmounted local model (`qwen3.5-0.8b`) and the host
    // mounter declines to mount it, `ChatApp::send` must fail loudly naming `qwen3.5-0.8b`
    // rather than silently substituting `edge0-8b`. An explicit `auto` turn still routes to the
    // mounted `edge0-8b` and honestly binds the assistant message to `edge0-8b`.
    app.set_local_model_mounter(Some(Arc::new(DecliningMounter)));
    let conv = app
        .create(flm_chat::PresetId::new("assistant"))
        .await
        .expect("create conversation");
    let mut pinned = flm_chat::UserInput::text("FOLLOWUP pinned");
    pinned.model_override = Some("qwen3.5-0.8b".to_owned());
    let Err(pinned_err) = app.send(conv.clone(), pinned).await else {
        panic!("explicit pinned model must fail when host mounter declines");
    };
    assert!(
        pinned_err.to_string().contains("qwen3.5-0.8b"),
        "expected error naming qwen3.5-0.8b, got: {pinned_err}"
    );

    let mut inp = flm_chat::UserInput::text("FOLLOWUP hello");
    inp.model_override = Some("auto".to_owned());
    let mut stream = app.send(conv.clone(), inp).await.expect("send auto turn");
    while let Some(_ev) = stream.next().await {}

    let tree = app.get_conversation(&conv).await.expect("get conversation");
    let last_asst = tree
        .active_messages()
        .into_iter()
        .rev()
        .find(|m| m.role == Role::Assistant)
        .expect("assistant message");
    assert_eq!(
        last_asst.meta.model.as_deref(),
        Some("edge0-8b"),
        "assistant message must record the model that actually ran (`edge0-8b`)"
    );
}
