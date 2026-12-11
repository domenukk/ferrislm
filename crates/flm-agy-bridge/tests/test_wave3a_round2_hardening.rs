// verification-level: V5
#![forbid(unsafe_code)]
//! Gate R adversarial regression tests for Wave 3A Round-2 Hardening in `flm-agy-bridge`
//! (`SEC-11` / `DEF-02`: upstream cloud-default stripping, conversation ID path validation,
//! and stream error unclaimed inline tool-call + usage preservation).

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

use agy_bridge::{AgentConfig, CapabilitiesConfig, SessionContinuationMode};
use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent,
};
use flm_agy_bridge::{flm_bridge, flm_bridge_with_backend};

type LocalStep = Result<Vec<TokenEvent>, String>;

#[derive(Debug, Clone)]
struct LocalStepBackend {
    model_id: String,
    caps: BackendCaps,
    steps: Arc<Mutex<VecDeque<LocalStep>>>,
}

impl LocalStepBackend {
    fn new(model_id: &str, steps: impl IntoIterator<Item = LocalStep>) -> Self {
        Self {
            model_id: model_id.to_owned(),
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(32_768),
                execution_path: ExecutionPath::Mock,
            },
            steps: Arc::new(Mutex::new(steps.into_iter().collect())),
        }
    }
}

#[derive(Debug)]
struct VecEventHandle {
    events: VecDeque<TokenEvent>,
}

impl GenerationHandle for VecEventHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.pop_front() })
    }

    fn abort(&mut self) {}
}

impl InferenceBackend for LocalStepBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let step = self
            .steps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front();
        Box::pin(async move {
            match step {
                Some(Ok(events)) => {
                    let handle: Box<dyn GenerationHandle> = Box::new(VecEventHandle {
                        events: events.into_iter().collect(),
                    });
                    Ok(handle)
                }
                Some(Err(msg)) => Err(msg),
                None => Err("exhausted scripted steps".to_owned()),
            }
        })
    }
}

#[tokio::test]
async fn test_sec11_default_agent_config_never_leaks_upstream_cloud_models() {
    // 1. `agy_bridge::AgentConfig::default()` initializes `.model` to an upstream cloud default.
    //    `flm-agy-bridge` without an explicit local backend/model MUST reject it with `InvalidConfig`
    //    rather than silently attempting cloud egress to the upstream default model.
    let bridge = flm_bridge();
    let default_cfg = AgentConfig::default();
    let upstream_default_model = default_cfg.model.clone();
    assert_ne!(upstream_default_model.trim(), "");

    let err = match bridge.agent(default_cfg).await {
        Ok(_handle) => panic!("default AgentConfig without explicit model must fail closed"),
        Err(err) => err,
    };
    let msg = err.to_string();
    assert!(
        !msg.contains(&upstream_default_model),
        "upstream cloud default model '{upstream_default_model}' leaked into error/runtime: {msg}"
    );

    // 2. `CapabilitiesConfig::default()` sets `image_model = "imagen-3.0-generate-002"`;
    //    attaching default capabilities to a local scripted backend must succeed locally without cloud leak.
    let backend = Arc::new(LocalStepBackend::new(
        "local-flm-test",
        vec![Ok(vec![
            TokenEvent::Content("pure local reply".to_owned()),
            TokenEvent::Finish,
        ])],
    ));
    let local_bridge = flm_bridge_with_backend(backend);
    let cfg_with_default_caps = AgentConfig {
        capabilities: Some(CapabilitiesConfig::default()),
        ..AgentConfig::default()
    };
    let agent = local_bridge
        .agent(cfg_with_default_caps)
        .await
        .expect("local scripted backend with default CapabilitiesConfig should initialize cleanly");
    let reply = agent
        .chat_text("ping")
        .await
        .expect("chat_text on local backend");
    assert_eq!(reply, "pure local reply");
}

#[tokio::test]
async fn test_sec11_conversation_id_rejects_colon_control_chars_and_trims_consistently() {
    let temp = tempfile::tempdir().expect("tempdir");
    let backend = Arc::new(LocalStepBackend::new(
        "local-flm-cid",
        vec![
            Ok(vec![
                TokenEvent::Content("saved turn 1".to_owned()),
                TokenEvent::Finish,
            ]),
            Ok(vec![
                TokenEvent::Content("resumed turn 2".to_owned()),
                TokenEvent::Finish,
            ]),
        ],
    ));
    let bridge = flm_bridge_with_backend(backend);

    for bad_cid in [
        "conv:ntfs_ads",
        "C:\\evil",
        "../escape",
        "conv/slash",
        "conv\0nul",
        "conv\nnewline",
    ] {
        let cfg = AgentConfig {
            save_dir: Some(temp.path().to_path_buf()),
            conversation_id: Some(bad_cid.to_owned()),
            ..AgentConfig::default()
        };
        let cid_err = match bridge.agent(cfg).await {
            Ok(_h) => panic!("malicious conversation_id {bad_cid:?} must be rejected"),
            Err(err) => err,
        };
        assert_ne!(cid_err.to_string(), "");
    }

    // Trimmed `conversation_id` works identically across `CreateOnly` and `Resume` when padded with spaces.
    let create_cfg = AgentConfig {
        save_dir: Some(temp.path().to_path_buf()),
        conversation_id: Some("  clean_session_42  ".to_owned()),
        session_continuation_mode: Some(SessionContinuationMode::CreateOnly),
        ..AgentConfig::default()
    };
    let handle1 = bridge
        .agent(create_cfg)
        .await
        .expect("CreateOnly with trimmed conversation_id");
    let out1 = handle1.chat_text("first").await.expect("first turn");
    assert_eq!(out1, "saved turn 1");

    // Second `CreateOnly` with unpadded `"clean_session_42"` must detect the existing file!
    let dup_cfg = AgentConfig {
        save_dir: Some(temp.path().to_path_buf()),
        conversation_id: Some("clean_session_42".to_owned()),
        session_continuation_mode: Some(SessionContinuationMode::CreateOnly),
        ..AgentConfig::default()
    };
    let dup_err = match bridge.agent(dup_cfg).await {
        Ok(_h) => {
            panic!("CreateOnly must detect existing file written under trimmed conversation_id")
        }
        Err(err) => err,
    };
    assert_ne!(dup_err.to_string(), "");

    // `Resume` with padded `"  clean_session_42  "` finds the persisted file cleanly.
    let resume_cfg = AgentConfig {
        save_dir: Some(temp.path().to_path_buf()),
        conversation_id: Some("  clean_session_42  ".to_owned()),
        session_continuation_mode: Some(SessionContinuationMode::Resume),
        ..AgentConfig::default()
    };
    let handle2 = bridge
        .agent(resume_cfg)
        .await
        .expect("Resume with trimmed conversation_id");
    let out2 = handle2.chat_text("second").await.expect("second turn");
    assert_eq!(out2, "resumed turn 2");
}

#[tokio::test]
async fn test_sec11_stream_error_flushes_unclaimed_inline_tool_calls() {
    let backend = Arc::new(LocalStepBackend::new(
        "local-flm-err-flush",
        vec![
            Ok(vec![
                TokenEvent::Content(
                    "<tool_call>{\"name\": \"unknown_missing_tool\", \"arguments\": {}}</tool_call>"
                        .to_owned(),
                ),
                TokenEvent::Finish,
            ]),
            Err("simulated mid-turn backend failure".to_owned()),
        ],
    ));
    let bridge = flm_bridge_with_backend(backend);
    let agent = bridge
        .agent(AgentConfig::default())
        .await
        .expect("create agent");

    let mut resp = agent.chat("run failing turn").await.expect("start chat");
    let mut tool_rx = resp.take_tool_call_stream().expect("take_tool_call_stream");
    let stream_err = resp
        .text()
        .await
        .expect_err("expected stream error on step 2 backend failure");
    assert_ne!(stream_err.to_string(), "");
    let flushed_tc = tool_rx
        .recv()
        .await
        .expect("expected unclaimed inline tool call to be flushed before error termination");
    assert_eq!(flushed_tc.name, "unknown_missing_tool");
}
