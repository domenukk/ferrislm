// verification-level: V5
#![forbid(unsafe_code)]
//! Integration suite for the Unified 3-Way Model Runtime Abstraction (`ModelRuntimeFamily::OsSystem`,
//! `LocalWeights`, `CloudApi`), First-Class OS System Models in `ChatApp::list_catalogue()`,
//! `OsSystemInferenceBackend` execution, and Zero-RAM Pre-Agent Triage Routing.
#![cfg(test)]

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_agent::{
    BackendCaps, GenerateFuture, GenerateRequest, InferenceBackend, Message, Role, TokenCount,
    TokenEvent,
};
use flm_chat::{
    ChatApp, ChatConfig, ModelRuntimeDescriptor, ModelStatus, OsSystemChatRequest,
    OsSystemInferenceBackend, OsSystemRuntimeHandler, OsSystemRuntimeStatus,
    SharedOsSystemRuntimeRegistry, global_os_system_runtime_registry,
};
use flm_config::{
    ModelRuntimeFamily, OsSystemModelEntryConfig, OsSystemProviderPreset, RemoteModelEntryConfig,
    tiers::{
        CloudProviderPreset, ModelTierSlot, TriageDecision, TurnCloudPolicy, TurnRoutingDirective,
    },
};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Result<Self, std::io::Error> {
        let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_dir_all(&self.path) {
            tracing::warn!(path = %self.path.display(), "failed to remove temp dir: {err}");
        }
    }
}

#[derive(Debug, Clone)]
struct MockFallbackBackend {
    caps: BackendCaps,
}

impl MockFallbackBackend {
    const fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(32_768),
                execution_path: flm_agent::ExecutionPath::Mock,
            },
        }
    }
}

#[derive(Debug)]
struct SingleChunkHandle {
    text: Option<String>,
}

impl flm_agent::backend::GenerationHandle for SingleChunkHandle {
    fn next_event(&mut self) -> flm_agent::backend::NextEventFuture<'_> {
        let next = self.text.take().map(TokenEvent::Content);
        Box::pin(async move { next })
    }

    fn abort(&mut self) {}
}

impl InferenceBackend for MockFallbackBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async move {
            let handle: Box<dyn flm_agent::backend::GenerationHandle> =
                Box::new(SingleChunkHandle {
                    text: Some("fallback response".to_owned()),
                });
            Ok(handle)
        })
    }
}

#[derive(Debug)]
struct MockAppleFoundationModelsDaemon;

impl OsSystemRuntimeHandler for MockAppleFoundationModelsDaemon {
    fn query_status(&self, preset: OsSystemProviderPreset) -> OsSystemRuntimeStatus {
        match preset {
            OsSystemProviderPreset::AppleFoundationModelsIos
            | OsSystemProviderPreset::AppleFoundationModelsMacos => OsSystemRuntimeStatus::Ready {
                system_model_id: "com.apple.foundationmodels.system.default".to_owned(),
                context_window_tokens: 4_096,
            },
            OsSystemProviderPreset::AndroidAiCoreGeminiNano => OsSystemRuntimeStatus::Ready {
                system_model_id: "com.google.android.aicore.gemini-nano".to_owned(),
                context_window_tokens: 4_096,
            },
            OsSystemProviderPreset::WebBuiltInPromptApi => OsSystemRuntimeStatus::Unavailable {
                reason: "not_in_browser".to_owned(),
                detail: "window.ai unavailable".to_owned(),
            },
        }
    }

    fn generate(&self, request: &OsSystemChatRequest) -> Result<String, String> {
        if request.user_prompt.contains("Prove the Riemann hypothesis") {
            Ok(r#"{"action":"route_to_tier","target_tier":"large_cloud","complexity":"frontier","thinking_mode":"deep","reason":"deep mathematical proof requires frontier cloud model"}"#.to_owned())
        } else {
            Ok(format!(
                "[ANE {}] {}",
                request.preset.system_model_slug(),
                request.user_prompt
            ))
        }
    }
}

#[tokio::test]
async fn test_three_way_unified_model_catalogue_and_os_system_backend() {
    let dir = TempDir::new("flm-os-catalogue").expect("create temp dir");
    let registry = global_os_system_runtime_registry();
    registry.set_handler(Some(Arc::new(MockAppleFoundationModelsDaemon)));

    let app = ChatApp::open(
        ChatConfig::new(dir.path()),
        Arc::new(MockFallbackBackend::new()),
    )
    .await
    .expect("initialize ChatApp");

    // 1. Register a cloud API model (`google/gemini-2.5-pro`) in `LargeCloud`
    let cloud_entry = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::Google,
        "gemini-2.5-pro",
        Some("env:GEMINI_API_KEY".to_owned()),
        None,
    )
    .expect("from_preset with explicit model");
    let cloud_id = app
        .upsert_remote_catalogue_model(cloud_entry, Some(ModelTierSlot::LargeCloud))
        .await
        .expect("register cloud model");
    assert_eq!(cloud_id, "google/gemini-2.5-pro");

    // 2. Inspect `list_catalogue()` and verify all 3 runtime families coexist with rich descriptors
    let listings = app.list_catalogue().await.expect("list catalogue");

    let apple_row = listings
        .iter()
        .find(|row| row.id == "os/apple-foundation-models")
        .expect("os/apple-foundation-models must appear in unified catalogue");
    assert_eq!(apple_row.runtime_family(), ModelRuntimeFamily::OsSystem);
    assert_eq!(apple_row.runtime_descriptor.app_ram_overhead_bytes(), 0);
    assert!(apple_row.runtime_descriptor.executes_on_device());
    assert_eq!(apple_row.size_tag, flm_config::OS_SYSTEM_MODEL_SIZE_TAG);
    assert_eq!(
        apple_row.installed.as_ref().map(|e| e.status),
        Some(ModelStatus::Ready)
    );
    assert!(matches!(
        &apple_row.runtime_descriptor,
        ModelRuntimeDescriptor::OsSystem {
            config: OsSystemModelEntryConfig {
                preset: OsSystemProviderPreset::AppleFoundationModelsIos,
                ..
            },
            availability: OsSystemRuntimeStatus::Ready { .. },
        }
    ));

    let android_row = listings
        .iter()
        .find(|row| row.id == "os/android-gemini-nano")
        .expect("os/android-gemini-nano must appear in unified catalogue");
    assert_eq!(android_row.runtime_family(), ModelRuntimeFamily::OsSystem);
    assert_eq!(android_row.runtime_descriptor.app_ram_overhead_bytes(), 0);
    assert_eq!(
        android_row.installed.as_ref().map(|e| e.status),
        Some(ModelStatus::Ready)
    );

    let cloud_row = listings
        .iter()
        .find(|row| row.id == "google/gemini-2.5-pro")
        .expect("cloud model must appear in unified catalogue");
    assert_eq!(cloud_row.runtime_family(), ModelRuntimeFamily::CloudApi);
    assert_eq!(cloud_row.runtime_descriptor.app_ram_overhead_bytes(), 0);
    assert!(!cloud_row.runtime_descriptor.executes_on_device());
    assert_eq!(cloud_row.size_tag, "Cloud API · 0 GB Local");

    let local_weight_row = listings
        .iter()
        .find(|row| row.runtime_family() == ModelRuntimeFamily::LocalWeights)
        .expect("curated local weight models must appear in unified catalogue");
    assert!(local_weight_row.runtime_descriptor.executes_on_device());
    assert!(local_weight_row.runtime_descriptor.app_ram_overhead_bytes() > 0);

    // 3. Verify optional toggling (`set_os_system_catalogue_model_enabled`)
    assert_os_system_toggling(&app).await;

    // 4. Verify direct inference on `OsSystemInferenceBackend`
    assert_os_direct_inference(registry).await;

    // 5. Assign `os/apple-foundation-models` to `ModelTierSlot::Tiny` (`0 MB` app RAM, `0 ms` swap)
    //    and verify Pre-Agent Triage escalates a complex math prompt to `google/gemini-2.5-pro` (`LargeCloud`)!
    let roster = app
        .assign_active_tier_model(
            ModelTierSlot::Tiny,
            Some("os/apple-foundation-models".to_owned()),
        )
        .await
        .expect("assign os/apple-foundation-models to Tiny tier");
    assert_eq!(
        roster.get(ModelTierSlot::Tiny),
        Some("os/apple-foundation-models")
    );

    let plan = app
        .schedule_turn_with_pre_agent(
            "Prove the Riemann hypothesis with full analytic continuation steps",
            TurnRoutingDirective::SmartSchedule {
                cloud_policy: TurnCloudPolicy::Auto,
            },
            128,
        )
        .await
        .expect("schedule turn with OS system pre-agent triage");
    assert_eq!(plan.final_tier, Some(ModelTierSlot::LargeCloud));
    assert_eq!(plan.final_model_id, "google/gemini-2.5-pro");
    assert_eq!(plan.trace.final_model_id, "google/gemini-2.5-pro");
    assert!(matches!(
        plan.trace.triage_decision,
        Some(TriageDecision::RouteToTier {
            target_tier: ModelTierSlot::LargeCloud,
            ..
        })
    ));

    // 6. Verify `ChatApp::send` with `model_override: Some("os/apple-foundation-models")`
    //    automatically mounts `OsSystemInferenceBackend` and streams a full turn!
    let conv_id = app
        .create(flm_chat::types::PresetId::assistant())
        .await
        .expect("create conversation");
    let mut turn_handle = app
        .send(
            conv_id,
            flm_chat::types::UserInput::text("Explain Apple Neural Engine zero-RAM overhead")
                .with_model_override("os/apple-foundation-models"),
        )
        .await
        .expect("send turn with os/apple-foundation-models override");

    let mut streamed_text = String::new();
    while let Some(evt) = turn_handle.next().await {
        if let flm_chat::ChatEvent::Delta { text } = evt {
            streamed_text.push_str(&text);
        }
    }
    assert!(
        streamed_text.contains("[ANE com.apple.foundationmodels.system.default]"),
        "expected ANE response from OsSystemInferenceBackend, got: {streamed_text}"
    );
    assert!(
        streamed_text.contains("Explain Apple Neural Engine zero-RAM overhead"),
        "expected user prompt echoed by ANE handler, got: {streamed_text}"
    );

    // 7. Clear `Tiny` slot (`assign_active_tier_model(Tiny, None)`) and verify
    //    `capture_scheduler_runtime_snapshot` automatically promotes `os/apple-foundation-models`
    //    as the ready zero-RAM `Tiny` tier when no local weights are installed!
    let cleared = app
        .assign_active_tier_model(ModelTierSlot::Tiny, None)
        .await
        .expect("clear Tiny tier");
    assert!(cleared.get(ModelTierSlot::Tiny).is_none());

    let auto_plan = app
        .schedule_turn_with_pre_agent(
            "Hi!",
            TurnRoutingDirective::SmartSchedule {
                cloud_policy: TurnCloudPolicy::DisableCloud,
            },
            8,
        )
        .await
        .expect("schedule turn with auto-promoted OS Tiny tier");
    assert_eq!(auto_plan.final_tier, Some(ModelTierSlot::Tiny));
    assert_eq!(auto_plan.final_model_id, "os/apple-foundation-models");
}

async fn assert_os_system_toggling(app: &ChatApp) {
    let disabled = app
        .set_os_system_catalogue_model_enabled("os/android-gemini-nano", false)
        .await
        .expect("disable os/android-gemini-nano");
    assert!(!disabled);
    let listings_after_disable = app.list_catalogue().await.expect("list after disable");
    assert!(
        listings_after_disable
            .iter()
            .all(|row| row.id != "os/android-gemini-nano"),
        "disabled OS model must be omitted from list_catalogue()"
    );

    let reenabled = app
        .set_os_system_catalogue_model_enabled("os/android-gemini-nano", true)
        .await
        .expect("re-enable os/android-gemini-nano");
    assert!(reenabled);
    assert!(
        app.list_catalogue()
            .await
            .expect("list after re-enable")
            .iter()
            .any(|row| row.id == "os/android-gemini-nano"),
        "re-enabled OS model must reappear in list_catalogue()"
    );
}

async fn assert_os_direct_inference(registry: &Arc<SharedOsSystemRuntimeRegistry>) {
    let os_backend = OsSystemInferenceBackend::new(
        OsSystemModelEntryConfig::from_preset(OsSystemProviderPreset::AppleFoundationModelsIos),
        Arc::clone(registry),
    );
    let mut handle = os_backend
        .generate(GenerateRequest {
            messages: vec![Message::new(
                Role::User,
                "Summarize Rust ownership in one line",
            )],
            temperature: 0.2,
            top_p: 1.0,
            repetition_penalty: None,
            top_k: None,
            min_p: None,
            max_tokens: Some(TokenCount::new(128)),
            session_id: None,
            priority: flm_config::RunPriority::Interactive,
            mode: flm_config::SessionExecutionMode::Standard,
            enable_thinking: Some(false),
            reasoning_budget: None,
            seed: None,
            partial_token_ids: None,
            tools: Vec::new(),
            tool_choice: None,
            grammar_schema: None,
        })
        .await
        .expect("generate via OsSystemInferenceBackend");
    let first_evt = handle.next_event().await.expect("first token event");
    match first_evt {
        TokenEvent::Content(text) => {
            assert!(text.contains("[ANE com.apple.foundationmodels.system.default]"));
            assert!(text.contains("Summarize Rust ownership in one line"));
        }
        other => panic!("expected TokenEvent::Content, got {other:?}"),
    }
}

#[tokio::test]
async fn test_l166_b1_request_correlated_async_streaming_and_bridge_events() {
    use flm_chat::os_system_backend::OsPromptRequestId;

    let registry = Arc::new(SharedOsSystemRuntimeRegistry::new());
    registry.set_status(
        OsSystemProviderPreset::AppleFoundationModelsIos,
        OsSystemRuntimeStatus::Ready {
            system_model_id: "apple.foundation-models.system-default".to_owned(),
            context_window_tokens: 4_096,
        },
    );
    registry.set_status(
        OsSystemProviderPreset::AndroidAiCoreGeminiNano,
        OsSystemRuntimeStatus::Ready {
            system_model_id: "google.android-aicore.gemini-nano".to_owned(),
            context_window_tokens: 4_096,
        },
    );
    registry.set_status(
        OsSystemProviderPreset::WebBuiltInPromptApi,
        OsSystemRuntimeStatus::Ready {
            system_model_id: "window.ai.languageModel".to_owned(),
            context_window_tokens: 4_096,
        },
    );

    let reg_for_cb = Arc::clone(&registry);
    registry.set_request_dispatch_handler(Some(Arc::new(move |req: &OsSystemChatRequest| {
        let req_id: OsPromptRequestId = req.request_id.clone();
        if req.user_prompt.contains("trigger_os_failure") {
            return Err("native OS safety guardrail tripped".to_owned());
        }
        let reg_inner = Arc::clone(&reg_for_cb);
        let slug = req.preset.system_model_slug().to_owned();
        tokio::spawn(async move {
            assert!(reg_inner.push_streaming_delta(&req_id, format!("[stream:{slug}:chunk1] ")));
            let delta2_json = serde_json::json!({
                "event": "delta",
                "request_id": req_id.as_str(),
                "delta": "chunk2 ",
            })
            .to_string();
            reg_inner
                .ingest_bridge_stream_json(&delta2_json)
                .expect("ingest delta2 json");
            let complete_json = serde_json::json!({
                "event": "complete",
                "request_id": req_id.as_str(),
                "final_text": format!("[stream:{slug}:chunk1] chunk2 chunk3_final"),
            })
            .to_string();
            reg_inner
                .ingest_bridge_stream_json(&complete_json)
                .expect("ingest complete json");
        });
        Ok(())
    })));

    for preset in [
        OsSystemProviderPreset::AppleFoundationModelsIos,
        OsSystemProviderPreset::AndroidAiCoreGeminiNano,
        OsSystemProviderPreset::WebBuiltInPromptApi,
    ] {
        let backend = OsSystemInferenceBackend::new(
            OsSystemModelEntryConfig::from_preset(preset),
            Arc::clone(&registry),
        );
        let mut handle = backend
            .generate(GenerateRequest {
                messages: vec![Message::new(Role::User, "Stream on-device NPU tokens")],
                temperature: 0.2,
                top_p: 1.0,
                repetition_penalty: None,
                top_k: None,
                min_p: None,
                max_tokens: Some(TokenCount::new(64)),
                session_id: None,
                priority: flm_config::RunPriority::Interactive,
                mode: flm_config::SessionExecutionMode::Standard,
                enable_thinking: Some(false),
                reasoning_budget: None,
                seed: None,
                partial_token_ids: None,
                tools: Vec::new(),
                tool_choice: None,
                grammar_schema: None,
            })
            .await
            .expect("start streaming generation");

        let mut chunks = Vec::new();
        let mut saw_finish = false;
        while let Some(evt) = handle.next_event().await {
            match evt {
                TokenEvent::Content(delta) => chunks.push(delta),
                TokenEvent::Finish => {
                    saw_finish = true;
                    break;
                }
                other => panic!("unexpected TokenEvent: {other:?}"),
            }
        }
        assert!(saw_finish, "expected TokenEvent::Finish for {preset:?}");
        assert_eq!(
            chunks.len(),
            3,
            "expected 3 incremental chunks for {preset:?}, got {chunks:?}"
        );
        let combined = chunks.concat();
        assert_eq!(
            combined,
            format!(
                "[stream:{}:chunk1] chunk2 chunk3_final",
                preset.system_model_slug()
            )
        );
    }

    assert_eq!(registry.pending_requests_snapshot().len(), 0);

    // Verify failure propagation via fail_streaming_request / dispatch error
    let apple_backend = OsSystemInferenceBackend::new(
        OsSystemModelEntryConfig::from_preset(OsSystemProviderPreset::AppleFoundationModelsIos),
        Arc::clone(&registry),
    );
    let err_res = apple_backend
        .generate(GenerateRequest {
            messages: vec![Message::new(Role::User, "trigger_os_failure")],
            temperature: 0.2,
            top_p: 1.0,
            repetition_penalty: None,
            top_k: None,
            min_p: None,
            max_tokens: Some(TokenCount::new(32)),
            session_id: None,
            priority: flm_config::RunPriority::Interactive,
            mode: flm_config::SessionExecutionMode::Standard,
            enable_thinking: Some(false),
            reasoning_budget: None,
            seed: None,
            partial_token_ids: None,
            tools: Vec::new(),
            tool_choice: None,
            grammar_schema: None,
        })
        .await;
    match err_res {
        Ok(_) => panic!("expected dispatch failure to return Err"),
        Err(msg) => assert!(msg.contains("native OS safety guardrail tripped")),
    }
}
