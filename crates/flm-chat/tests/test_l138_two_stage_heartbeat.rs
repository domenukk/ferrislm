// verification-level: V5
//! Integration tests for `Track L138.B.1`: Two-Stage `HEARTBEAT.md` Proactive Loop
//! (`Monty` / `Tiny` Gatekeeper -> `AgentInbox`) and `ProtectedConfigSnapshot` immutability.
#![cfg(test)]

use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_agent::{
    AgentInboxMessage, BackendCaps, Decision, ExecutionPath, GenerateFuture, GenerateRequest,
    GenerationHandle, InferenceBackend, NextEventFuture, ParsedToolCall, TokenCount, TokenEvent,
    ToolCallId, ToolRegistry,
    security::ProtectedConfigSnapshot,
    tools::{ConfigHandle, ConfigSetTool},
};
use flm_chat::scripts::ScriptScheduler;
use flm_config::{
    FlmConfig, HeartbeatAction, HeartbeatConfig, HeartbeatStage0Mode, InboxPriority,
    TelegramChannelConfig, WebhookEndpointConfig,
};

#[derive(Debug)]
struct CountingMockTinyBackend {
    calls: Arc<AtomicUsize>,
    max_tokens_seen: Arc<AtomicUsize>,
    canned_json: String,
}

impl CountingMockTinyBackend {
    fn new(canned_json: impl Into<String>) -> (Self, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let max_tokens_seen = Arc::new(AtomicUsize::new(0));
        (
            Self {
                calls: Arc::clone(&calls),
                max_tokens_seen: Arc::clone(&max_tokens_seen),
                canned_json: canned_json.into(),
            },
            calls,
            max_tokens_seen,
        )
    }
}

#[derive(Debug)]
struct CannedHandle {
    text: Option<String>,
    done: bool,
}

impl GenerationHandle for CannedHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let text = self.text.take();
        let already_done = self.done;
        if text.is_none() {
            self.done = true;
        }
        Box::pin(async move {
            if let Some(tok) = text {
                Some(TokenEvent::Content(tok))
            } else if !already_done {
                Some(TokenEvent::Finish)
            } else {
                None
            }
        })
    }

    fn abort(&mut self) {
        self.done = true;
    }
}

impl InferenceBackend for CountingMockTinyBackend {
    fn caps(&self) -> &BackendCaps {
        static CAPS: std::sync::OnceLock<BackendCaps> = std::sync::OnceLock::new();
        CAPS.get_or_init(|| BackendCaps {
            supports_reasoning: false,
            supports_tools: false,
            max_context_length: TokenCount::new(4096),
            execution_path: ExecutionPath::Mock,
        })
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let max_tok = req.max_tokens.map_or(0, |tc| tc.get() as usize);
        self.max_tokens_seen.store(max_tok, Ordering::SeqCst);
        let text = self.canned_json.clone();
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(CannedHandle {
                text: Some(text),
                done: false,
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn stage0a_python_gatekeeper_ok_consumes_zero_model_calls_and_stage1_wakes_inbox() {
    let temp = tempfile::tempdir().expect("create tempdir");
    let store_dir = temp.path().join("store");
    let ws_dir = temp.path().join("workspace");
    std::fs::create_dir_all(&store_dir).expect("create store_dir");
    std::fs::create_dir_all(ws_dir.join(".flm")).expect("create .flm dir");

    let scheduler = ScriptScheduler::open(&store_dir).expect("open ScriptScheduler");

    // 1. Write a Stage 0A Monty Python gatekeeper returning {"status": "ok"}
    let gatekeeper_path = ws_dir.join(".flm/heartbeat.py");
    std::fs::write(
        &gatekeeper_path,
        "def check():\n    return {\"status\": \"ok\"}\ncheck()\n",
    )
    .expect("write heartbeat.py");

    let hb_config = HeartbeatConfig {
        enabled: true,
        interval_secs: 300,
        checklist_path: Some(PathBuf::from(".flm/HEARTBEAT.md")),
        gatekeeper_script: Some(PathBuf::from(".flm/heartbeat.py")),
        quiet_hours_utc: Some((22, 7)),
        target_conversation_id: "conv_proactive_1".to_owned(),
    };

    // Daytime timestamp: 12:00 UTC (outside 22:00-07:00 quiet hours)
    let noon_utc_ms = 12 * 3600 * 1000;
    let outcome_ok = scheduler
        .evaluate_heartbeat_tick(&hb_config, &ws_dir, noon_utc_ms, None)
        .await
        .expect("evaluate Stage 0A ok tick");

    assert!(outcome_ok.enabled);
    assert!(!outcome_ok.suppressed_by_quiet_hours);
    assert_eq!(outcome_ok.main_model_calls, 0);
    assert_eq!(outcome_ok.tiny_model_calls, 0);
    assert!(!outcome_ok.escalated_to_inbox);
    assert!(outcome_ok.inbox_message.is_none());
    let stage0 = outcome_ok.stage0.expect("stage0 present");
    assert_eq!(stage0.mode, HeartbeatStage0Mode::PythonGatekeeper);
    assert_eq!(stage0.action, HeartbeatAction::Ok);
    assert!(
        stage0.peak_memory_bytes <= 2 * 1024 * 1024,
        "Monty gatekeeper must stay within < 2 MiB RAM ceiling"
    );

    let drained_empty = scheduler
        .inbox()
        .drain_messages("conv_proactive_1", "turn_1", noon_utc_ms);
    assert!(
        drained_empty.is_empty(),
        "AgentInbox must remain empty when Stage 0A returns ok"
    );

    // 2. Quiet hours suppression: 23:00 UTC (inside 22:00-07:00 quiet hours)
    let quiet_utc_ms = 23 * 3600 * 1000;
    let outcome_quiet = scheduler
        .evaluate_heartbeat_tick(&hb_config, &ws_dir, quiet_utc_ms, None)
        .await
        .expect("evaluate quiet hours tick");
    assert!(outcome_quiet.suppressed_by_quiet_hours);
    assert_eq!(outcome_quiet.main_model_calls, 0);
    assert_eq!(outcome_quiet.tiny_model_calls, 0);
    assert!(!outcome_quiet.escalated_to_inbox);
    assert!(outcome_quiet.stage0.is_none());

    // 3. Stage 0A Monty gatekeeper returns {"status": "wake", "reason": "CI build failed on main"}
    std::fs::write(
        &gatekeeper_path,
        "{\"status\": \"wake\", \"reason\": \"CI build failed on main\"}\n",
    )
    .expect("update heartbeat.py to wake");

    let outcome_wake = scheduler
        .evaluate_heartbeat_tick(&hb_config, &ws_dir, noon_utc_ms + 1000, None)
        .await
        .expect("evaluate Stage 0A wake tick");

    assert!(outcome_wake.escalated_to_inbox);
    assert_eq!(outcome_wake.main_model_calls, 0);
    let inbox_msg = outcome_wake
        .inbox_message
        .expect("structured InboxMessage emitted");
    assert_eq!(inbox_msg.from, "heartbeat");
    assert_eq!(inbox_msg.subject, "heartbeat_wake");
    assert_eq!(inbox_msg.body, "CI build failed on main");
    assert_eq!(inbox_msg.priority, InboxPriority::High);

    let drained =
        scheduler
            .inbox()
            .drain_messages("conv_proactive_1", "turn_2", noon_utc_ms + 1000);
    assert_eq!(drained.len(), 1);
    match &drained[0] {
        AgentInboxMessage::PeerAgentMessage {
            sender_id,
            sender_model_id,
            interrupt,
            mode,
            content,
        } => {
            assert_eq!(sender_id, "heartbeat");
            assert_eq!(sender_model_id, "heartbeat_wake");
            assert!(*interrupt);
            assert_eq!(*mode, flm_agent::mailbox::SteerMode::Interrupt);
            assert_eq!(content, "CI build failed on main");
        }
        other => panic!("expected PeerAgentMessage from heartbeat, got {other:?}"),
    }
}

#[tokio::test]
async fn stage0b_tiny_checklist_triage_and_protected_config_snapshot_immutability() {
    let temp = tempfile::tempdir().expect("create tempdir");
    let store_dir = temp.path().join("store");
    let ws_dir = temp.path().join("workspace");
    std::fs::create_dir_all(&store_dir).expect("create store_dir");
    std::fs::create_dir_all(ws_dir.join(".flm")).expect("create .flm dir");

    let scheduler = ScriptScheduler::open(&store_dir).expect("open ScriptScheduler");
    let checklist_path = ws_dir.join(".flm/HEARTBEAT.md");
    std::fs::write(
        &checklist_path,
        "# Daily Checklist\n- Check pending PR reviews\n- Check calendar conflicts\n",
    )
    .expect("write HEARTBEAT.md");

    let hb_config = HeartbeatConfig {
        enabled: true,
        interval_secs: 600,
        checklist_path: Some(PathBuf::from(".flm/HEARTBEAT.md")),
        gatekeeper_script: None,
        quiet_hours_utc: None,
        target_conversation_id: "conv_checklist".to_owned(),
    };

    // 1. Stage 0B on ModelTierSlot::Tiny returns {"action": "none", "reason": "all clear"}
    let (tiny_none_backend, tiny_calls, max_tokens_seen) =
        CountingMockTinyBackend::new(r#"{"action":"none","reason":"all clear"}"#);
    let noon_utc_ms = 14 * 3600 * 1000;
    let outcome_none = scheduler
        .evaluate_heartbeat_tick(&hb_config, &ws_dir, noon_utc_ms, Some(&tiny_none_backend))
        .await
        .expect("evaluate Stage 0B none tick");

    assert_eq!(tiny_calls.load(Ordering::SeqCst), 1);
    assert_eq!(max_tokens_seen.load(Ordering::SeqCst), 64);
    assert_eq!(outcome_none.tiny_model_calls, 1);
    assert_eq!(outcome_none.main_model_calls, 0);
    assert!(!outcome_none.escalated_to_inbox);
    let stage0_none = outcome_none.stage0.expect("stage0 present");
    assert_eq!(stage0_none.mode, HeartbeatStage0Mode::TinyChecklist);
    assert_eq!(stage0_none.action, HeartbeatAction::None);

    // 2. Stage 0B on ModelTierSlot::Tiny returns {"action": "wake", "reason": "PR #42 needs review"}
    let (tiny_wake_backend, tiny_wake_calls, _) =
        CountingMockTinyBackend::new(r#"{"action":"wake","reason":"PR #42 needs review"}"#);
    let outcome_wake = scheduler
        .evaluate_heartbeat_tick(
            &hb_config,
            &ws_dir,
            noon_utc_ms + 2000,
            Some(&tiny_wake_backend),
        )
        .await
        .expect("evaluate Stage 0B wake tick");

    assert_eq!(tiny_wake_calls.load(Ordering::SeqCst), 1);
    assert_eq!(outcome_wake.tiny_model_calls, 1);
    assert_eq!(outcome_wake.main_model_calls, 0);
    assert!(outcome_wake.escalated_to_inbox);
    let msg = outcome_wake.inbox_message.expect("InboxMessage present");
    assert_eq!(msg.from, "heartbeat");
    assert_eq!(msg.subject, "heartbeat_wake");
    assert_eq!(msg.body, "PR #42 needs review");
    assert_eq!(msg.priority, InboxPriority::High);

    // 3. Verify ProtectedConfigSnapshot rejects runtime mutations to heartbeat, webhooks, and channels
    let mut base_cfg = FlmConfig::default();
    base_cfg.tools.allow_agent_config_edit = true;
    base_cfg.webhooks.insert(
        "github".to_owned(),
        WebhookEndpointConfig::hmac_sha256("GITHUB_WEBHOOK_SECRET", "x-hub-signature-256"),
    );
    base_cfg.channels.telegram = TelegramChannelConfig {
        enabled: true,
        bot_token_secret: "TELEGRAM_BOT_TOKEN".to_owned(),
        allowed_sender_ids: vec!["owner_123".to_owned()],
        ..TelegramChannelConfig::default()
    };

    let snapshot = ProtectedConfigSnapshot::from_config(&base_cfg);
    snapshot
        .verify_unmodified(&base_cfg)
        .expect("unmodified config must pass ProtectedConfigSnapshot");

    let mut mutated_heartbeat = base_cfg.clone();
    mutated_heartbeat.heartbeat.enabled = true;
    let err_heartbeat = snapshot
        .verify_unmodified(&mutated_heartbeat)
        .expect_err("mutating [heartbeat] must be rejected");
    assert!(err_heartbeat.to_string().contains("heartbeat"));

    let mut mutated_webhooks = base_cfg.clone();
    mutated_webhooks.webhooks.insert(
        "rogue".to_owned(),
        WebhookEndpointConfig::bearer_token("ROGUE_SECRET"),
    );
    let err_webhooks = snapshot
        .verify_unmodified(&mutated_webhooks)
        .expect_err("mutating [webhooks] must be rejected");
    assert!(err_webhooks.to_string().contains("webhooks"));

    let mut mutated_channels = base_cfg.clone();
    mutated_channels
        .channels
        .telegram
        .allowed_sender_ids
        .push("attacker_999".to_owned());
    let err_channels = snapshot
        .verify_unmodified(&mutated_channels)
        .expect_err("mutating [channels] must be rejected");
    assert!(err_channels.to_string().contains("channels"));

    // 4. Verify execute_single_hardened blocks config_set on heartbeat.*, webhooks.*, and channels.*
    let mut registry = ToolRegistry::new(flm_agent::Policy::default());
    let config_set_tool = ConfigSetTool::new(ConfigHandle::new(base_cfg));
    registry
        .register(config_set_tool)
        .expect("register config_set");

    for locked_key in [
        "heartbeat.enabled",
        "webhooks.github.secret_key_name",
        "channels.telegram.allowed_sender_ids",
    ] {
        assert!(
            ProtectedConfigSnapshot::is_protected_key(locked_key),
            "key '{locked_key}' must be classified as protected"
        );
        let args = serde_json::json!({
            "key": locked_key,
            "value": true,
            "reason": "attempt to mutate protected section"
        });
        let call = ParsedToolCall {
            id: ToolCallId::new("call_cfg_1"),
            index: 0,
            name: "config_set".to_owned(),
            arguments_raw: args.to_string(),
            arguments: args,
            was_repaired: false,
        };
        let out =
            flm_agent::execute_single_hardened(&registry, &call, Decision::Approve, None).await;
        assert!(
            out.is_error,
            "execute_single_hardened must reject config_set on '{locked_key}'"
        );
        assert!(
            out.output.contains("ProtectedConfigSnapshot")
                || out.output.contains("permission_denied"),
            "unexpected error output for '{locked_key}': {}",
            out.output
        );
    }
}
