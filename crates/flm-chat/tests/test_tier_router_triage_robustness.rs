// verification-level: V3
#![forbid(unsafe_code)]
//! Regression tests for pre-agent triage robustness on real small models.
//!
//! On device, `Qwen3.5-0.8B` triage failed every attempt because the request inherited the
//! default `1.1` repetition penalty (JSON repeats `"`, `:` and `,`), which made the model copy the
//! table's model id (`"edge0-8b"`) into `target_tier`. Agentic prompts then never escalated.
#![cfg(test)]

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend, TokenCount,
    TokenEvent,
    backend::{GenerationHandle, NextEventFuture},
};
use flm_chat::tier_router::{
    PreAgentTriageRequest, TriageUsage, execute_pre_agent_triage_with_retries,
};
use flm_config::{
    ModelTiersConfig,
    tiers::{ModelTierSlot, RecommendedThinkingMode, TaskComplexity, TriageDecision},
};

#[derive(Debug)]
struct ScriptedTriageBackend {
    caps: BackendCaps,
    outputs: Mutex<VecDeque<String>>,
    repetition_penalties: Mutex<Vec<Option<f32>>>,
    model_id: &'static str,
    streams_weights: Option<bool>,
}

impl ScriptedTriageBackend {
    fn new(outputs: &[&str]) -> Arc<Self> {
        Self::mounted(outputs, "", None)
    }

    fn mounted(
        outputs: &[&str],
        model_id: &'static str,
        streams_weights: Option<bool>,
    ) -> Arc<Self> {
        Arc::new(Self {
            caps: BackendCaps {
                max_context_length: TokenCount::new(32_768),
                supports_reasoning: true,
                supports_tools: true,
                execution_path: ExecutionPath::Mock,
            },
            outputs: Mutex::new(outputs.iter().map(|s| (*s).to_owned()).collect()),
            repetition_penalties: Mutex::new(Vec::new()),
            model_id,
            streams_weights,
        })
    }
}

#[derive(Debug)]
struct OneShotHandle(Option<String>);

impl GenerationHandle for OneShotHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let next = self
            .0
            .take()
            .map(|t| TokenEvent::content_with_token_id(t, Some(1)));
        Box::pin(async move { next })
    }

    fn abort(&mut self) {}
}

impl InferenceBackend for ScriptedTriageBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &str {
        self.model_id
    }

    fn streams_weights_from_storage(&self) -> Option<bool> {
        self.streams_weights
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        self.repetition_penalties
            .lock()
            .expect("lock repetition_penalties")
            .push(req.repetition_penalty);
        let reply = self.outputs.lock().expect("lock outputs").pop_front();
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(OneShotHandle(reply));
            Ok(handle)
        })
    }
}

async fn triage(
    backend: &Arc<ScriptedTriageBackend>,
    request: &str,
) -> (TriageDecision, u8, TriageUsage) {
    let dyn_backend: Arc<dyn InferenceBackend> = backend.clone();
    let higher = vec![(ModelTierSlot::Medium, "edge0-8b".to_owned())];
    let tiers_cfg = ModelTiersConfig::default();
    execute_pre_agent_triage_with_retries(&PreAgentTriageRequest {
        pre_agent_backend: &dyn_backend,
        current_tier: ModelTierSlot::Tiny,
        current_model_id: "Qwen3.5-0.8B-MLX-4bit",
        available_higher_tiers: &higher,
        tiers_cfg: &tiers_cfg,
        active_local_model_id: None,
        has_free_prefill_space: true,
        user_request: request,
        max_retries: 2,
    })
    .await
}

#[tokio::test]
async fn test_triage_disables_repetition_penalty_and_maps_model_id_target_to_tier() {
    // Real `Qwen3.5-0.8B` output under the default penalty: model id copied into `target_tier`.
    let backend = ScriptedTriageBackend::new(&[
        "```json\n{\n  \"action\": \"route_to_tier\",\n  \"complexity\": \"high\",\n  \"target_tier\": \"edge0-8b\",\n  \"thinking_mode\": \"deep\"\n}\n```",
    ]);
    let (decision, attempts, usage) = triage(&backend, "Use your tools: create a file").await;
    assert!(usage.completion_tokens > 0, "{usage:?}");
    assert_eq!(
        attempts, 1,
        "model-id target must be accepted without repair retries"
    );
    assert_eq!(
        decision,
        TriageDecision::RouteToTier {
            complexity: TaskComplexity::High,
            target_tier: ModelTierSlot::Medium,
            thinking_mode: RecommendedThinkingMode::Deep,
            reason: String::new(),
        }
    );
    assert_eq!(
        *backend.repetition_penalties.lock().expect("lock"),
        vec![Some(1.0)],
        "structured triage output must not be repetition-penalized"
    );
}

#[tokio::test]
async fn test_triage_direct_reply_without_reason_field_is_accepted() {
    let backend = ScriptedTriageBackend::new(&[
        r#"{"action":"direct_reply","complexity":"trivial","response":"The capital of France is Paris."}"#,
    ]);
    let (decision, attempts, usage) = triage(&backend, "What is the capital of France?").await;
    assert_eq!(attempts, 1);
    assert!(
        matches!(&decision, TriageDecision::DirectReply { response, .. } if response.contains("Paris")),
        "{decision:?}"
    );
    assert!(
        usage.completion_tokens > 0,
        "the triage call's generated tokens are counted for the direct reply: {usage:?}"
    );
}

fn create_dummy_ready_model_dir(models_dir: &std::path::Path, model_id: &str, config: &str) {
    let dir = models_dir.join(model_id);
    std::fs::create_dir_all(&dir).expect("create model dir");
    std::fs::write(dir.join("config.json"), config).expect("write config.json");
    std::fs::write(dir.join("model.safetensors"), b"dummy_weights").expect("write weights");
}

#[tokio::test]
async fn test_direct_reply_turn_reports_no_decode_throughput() {
    let temp = tempfile::tempdir().expect("tempdir");
    let models_dir = temp.path().join("models");
    create_dummy_ready_model_dir(
        &models_dir,
        "qwen3.5-0.8b",
        r#"{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","text_config":{"num_hidden_layers":28}}"#,
    );
    create_dummy_ready_model_dir(
        &models_dir,
        "edge0-8b",
        r#"{"architectures":["BailingMoeV3ForCausalLM"],"num_hidden_layers":24}"#,
    );
    let backend = ScriptedTriageBackend::new(&[
        r#"{"action":"direct_reply","complexity":"trivial","response":"The capital of France is Paris."}"#,
    ]);
    let mut cfg = flm_chat::ChatConfig::new(temp.path().join("store"));
    cfg.auto_title = false;
    cfg.models_dir = Some(models_dir);
    let app = flm_chat::ChatApp::open(cfg, backend.clone())
        .await
        .expect("open ChatApp");
    app.assign_active_tier_model(ModelTierSlot::Tiny, Some("qwen3.5-0.8b".to_owned()))
        .await
        .expect("set tiny");
    app.assign_active_tier_model(ModelTierSlot::Medium, Some("edge0-8b".to_owned()))
        .await
        .expect("set medium");
    let conv = app
        .create(flm_chat::PresetId::new("assistant"))
        .await
        .expect("new conversation");
    let mut input = flm_chat::UserInput::text("What is the capital of France?");
    input.model_override = Some("auto".to_owned());
    let mut stream = app.send(conv, input).await.expect("send");
    let mut text = String::new();
    let mut done_stats = None;
    while let Some(ev) = stream.next().await {
        match ev {
            flm_chat::ChatEvent::Delta { text: t } => text.push_str(&t),
            flm_chat::ChatEvent::Done { stats, .. } => done_stats = Some(stats),
            _ => {}
        }
    }
    assert_eq!(text, "The capital of France is Paris.");
    let stats = done_stats.expect("turn must complete with ChatEvent::Done");
    assert!(
        stats.decode_tok_s.abs() < f32::EPSILON,
        "direct replies have no decode phase; got decode_tok_s={}",
        stats.decode_tok_s
    );
}

#[tokio::test]
async fn test_mounted_engine_streaming_report_marks_model_partially_loaded() {
    let temp = tempfile::tempdir().expect("tempdir");
    let models_dir = temp.path().join("models");
    create_dummy_ready_model_dir(
        &models_dir,
        "qwen3.5-0.8b",
        r#"{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","text_config":{"num_hidden_layers":28}}"#,
    );
    create_dummy_ready_model_dir(
        &models_dir,
        "edge0-8b",
        r#"{"architectures":["BailingMoeV3ForCausalLM"],"num_hidden_layers":24}"#,
    );
    for (streams, expect_partial) in [(Some(true), true), (Some(false), false), (None, false)] {
        let backend = ScriptedTriageBackend::mounted(&[], "edge0-8b", streams);
        let mut cfg = flm_chat::ChatConfig::new(temp.path().join(format!("store-{streams:?}")));
        cfg.auto_title = false;
        cfg.models_dir = Some(models_dir.clone());
        let app = flm_chat::ChatApp::open(cfg, backend)
            .await
            .expect("open ChatApp");
        let snap = app.capture_scheduler_runtime_snapshot().await;
        assert_eq!(snap.active_local_model_id.as_deref(), Some("edge0-8b"));
        assert_eq!(
            snap.active_local_model_is_partially_loaded, expect_partial,
            "streams_weights_from_storage={streams:?}"
        );
    }
}
