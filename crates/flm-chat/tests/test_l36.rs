// verification-level: V5
//!
//! Tests for slash commands and l36 requirements.
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend, TokenCount,
};
use flm_chat::{
    ChatApp, ChatConfig, backend::BackendTarget, slash_commands::SlashCommandOutcome,
    types::ThinkingMode,
};
use tempfile::tempdir;

#[derive(Debug)]
struct MockBackend {
    caps: BackendCaps,
}

impl MockBackend {
    const fn new(path: ExecutionPath) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: false,
                max_context_length: TokenCount::new(1024),
                execution_path: path,
            },
        }
    }
}

impl InferenceBackend for MockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async { Err("mock".to_owned()) })
    }
}

#[tokio::test]
async fn test_backend_switch() {
    let initial = Arc::new(MockBackend::new(ExecutionPath::Mock));
    let dir = tempdir().unwrap();
    let app = ChatApp::open(ChatConfig::new(dir.path()), initial.clone())
        .await
        .unwrap();

    assert_eq!(app.capabilities().execution_path, ExecutionPath::Mock);

    let new_backend = Arc::new(MockBackend::new(ExecutionPath::CpuReference));
    app.switch_backend(BackendTarget::Local(new_backend))
        .unwrap();

    assert_eq!(
        app.capabilities().execution_path,
        ExecutionPath::CpuReference
    );

    // test setting remote backend

    app.switch_backend(BackendTarget::Remote(Arc::new(MockBackend::new(
        ExecutionPath::Remote,
    ))))
    .unwrap();

    assert_eq!(app.capabilities().execution_path, ExecutionPath::Remote);
}

#[tokio::test]
async fn test_execute_slash_command() {
    let dir = tempdir().unwrap();
    let initial = Arc::new(MockBackend::new(ExecutionPath::Mock));
    let app = ChatApp::open(ChatConfig::new(dir.path()), initial)
        .await
        .unwrap();
    let conv_id = app
        .create(flm_chat::types::PresetId("default".into()))
        .await
        .unwrap();

    let res = app
        .execute_slash_command(&conv_id, "/think on")
        .await
        .unwrap();
    assert_eq!(
        res,
        SlashCommandOutcome::ThinkingChanged {
            mode: ThinkingMode::On
        }
    );

    let res = app
        .execute_slash_command(&conv_id, "/agent off")
        .await
        .unwrap();
    assert_eq!(
        res,
        SlashCommandOutcome::AgentModeChanged { enabled: false }
    );

    let res = app
        .execute_slash_command(&conv_id, "/agents")
        .await
        .unwrap();
    assert_eq!(res, SlashCommandOutcome::RunList { runs: vec![] });

    let res = app
        .execute_slash_command(&conv_id, "/attach 123-abc")
        .await
        .unwrap();
    assert_eq!(
        res,
        SlashCommandOutcome::Attached {
            run_id: "123-abc".into()
        }
    );

    let res = app
        .execute_slash_command(&conv_id, "/steer job1 do better")
        .await
        .unwrap();
    assert_eq!(
        res,
        SlashCommandOutcome::Steered {
            run_id: "job1".into()
        }
    );

    let res = app.execute_slash_command(&conv_id, "/tools").await.unwrap();
    assert!(matches!(res, SlashCommandOutcome::ToolList { ref tools } if !tools.is_empty()));

    let res = app.execute_slash_command(&conv_id, "/stats").await.unwrap();
    match res {
        SlashCommandOutcome::Stats { .. } => {}
        _ => panic!("Expected Stats"),
    }

    let res = app
        .execute_slash_command(&conv_id, "/compact")
        .await
        .unwrap();
    match res {
        SlashCommandOutcome::Message(summary) => {
            assert!(summary.contains("CONTEXT COMPACTED"));
        }
        other => panic!("Expected SlashCommandOutcome::Message, got {other:?}"),
    }

    let res = app.execute_slash_command(&conv_id, "/undo").await.unwrap();
    assert_eq!(res, SlashCommandOutcome::Undone { message_count: 1 });

    let res = app.execute_slash_command(&conv_id, "/diff").await.unwrap();
    match res {
        SlashCommandOutcome::Diff { .. } => {}
        _ => panic!("Expected Diff"),
    }

    let res = app
        .execute_slash_command(&conv_id, "/review")
        .await
        .unwrap();
    match res {
        SlashCommandOutcome::Review { .. } => {}
        _ => panic!("Expected Review"),
    }

    let res = app
        .execute_slash_command(&conv_id, "/model my-mod")
        .await
        .unwrap();
    assert_eq!(
        res,
        SlashCommandOutcome::ModelSwitched {
            model_id: "my-mod".into()
        }
    );

    let res = app
        .execute_slash_command(&conv_id, "/remote http://foo")
        .await
        .unwrap();
    assert_eq!(
        res,
        SlashCommandOutcome::RemoteConfigured {
            url: "http://foo".into()
        }
    );
}

#[tokio::test]
async fn test_ensure_model_ready_no_op() {
    let initial = Arc::new(MockBackend::new(ExecutionPath::Mock));
    let dir = tempdir().unwrap();
    let app = ChatApp::open(ChatConfig::new(dir.path()), initial)
        .await
        .unwrap();

    // Test that an invalid model fails. We won't actually trigger network download in tests to avoid flakiness,
    // but we can pass an invalid alias that doesn't trigger flm_get.
    // wait, testing the actual flm_get invoke in test might be flaky if we actually try to download.
    // Let's just supply a bad URL or check the err.
    let res = app
        .ensure_model_ready::<fn(flm_get::HubDownloadProgress)>("invalid$$[]", dir.path(), None)
        .await;
    assert!(res.is_err());
}
