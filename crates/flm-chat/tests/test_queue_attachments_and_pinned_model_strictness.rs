// verification-level: V5
#![forbid(unsafe_code)]
//! Gate R behavioral tests for queued-turn `attachment_ids` preservation across
//! `interrupt_and_send_now`, `drain_queued_turns_if_ready`, and `dispatch_next_queued_turn`,
//! plus pinned-model strictness across `resolve_target_model`, `send_prepared_turn`,
//! `try_resolve_strict_model_backend`, and `sync_model_tier_and_subagent_backends`.
#![cfg(test)]

use std::{
    collections::VecDeque,
    error::Error,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, Role, TokenCount, TokenEvent,
};
use flm_chat::{
    ChatApp, ChatConfig, ChatError, ChatEvent, FILE_CONFIG_JSON, ModelStatus, PresetId,
    QueuedMessageItem, SubmitOrQueueOutcome, UserInput,
    app::{LocalModelMountFuture, LocalModelMounter},
    attachments::{MAGIC_PNG, MIME_PNG, MIME_TEXT_PLAIN},
};

const TEST_CONTEXT_TOKENS: u32 = 8_192;
const INSTALLED_ALPHA_ID: &str = "installed-alpha";
const UNMOUNTED_BETA_ID: &str = "unmounted-beta";
const MISSING_MODEL_ID: &str = "nonexistent-deleted-model";
const ATTACHMENT_MARKER_TEXT: &str = "ATTACHMENT_MARKER_SECRET_42";
const FILE_MODEL_SAFETENSORS: &str = "model.safetensors";
const DUMMY_CONFIG_JSON: &str = r#"{"architectures":["Qwen3ForCausalLM"],"num_hidden_layers":28}"#;
const DUMMY_WEIGHTS: &[u8] = b"dummy-weights";
const EVENT_WAIT_TIMEOUT: Duration = Duration::from_secs(5);
const EVENT_POLL_SLICE: Duration = Duration::from_millis(100);
const SLOW_TOKEN_DELAY: Duration = Duration::from_millis(40);

type TestResult = Result<(), Box<dyn Error>>;

#[derive(Debug)]
struct PacedNamedBackend {
    model_id: String,
    caps: BackendCaps,
    reply_chunks: Vec<String>,
    chunk_delay: Duration,
    calls: AtomicUsize,
}

impl PacedNamedBackend {
    fn new(model_id: &str, reply_chunks: &[&str], chunk_delay: Duration) -> Arc<Self> {
        Arc::new(Self {
            model_id: model_id.to_owned(),
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(TEST_CONTEXT_TOKENS),
                execution_path: ExecutionPath::GpuVulkan,
            },
            reply_chunks: reply_chunks.iter().map(|s| (*s).to_owned()).collect(),
            chunk_delay,
            calls: AtomicUsize::new(0),
        })
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

#[derive(Debug)]
struct PacedHandle {
    events: VecDeque<TokenEvent>,
    chunk_delay: Duration,
}

impl GenerationHandle for PacedHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let next = self.events.pop_front();
        let delay = self.chunk_delay;
        Box::pin(async move {
            if !delay.is_zero() && next.is_some() {
                tokio::time::sleep(delay).await;
            }
            next
        })
    }

    fn abort(&mut self) {
        self.events.clear();
    }
}

impl InferenceBackend for PacedNamedBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let prev = self.calls.fetch_add(1, Ordering::SeqCst);
        tracing::trace!(model = %self.model_id, call_index = prev, "paced backend generate");
        let mut events: VecDeque<TokenEvent> = self
            .reply_chunks
            .iter()
            .cloned()
            .map(TokenEvent::Content)
            .collect();
        events.push_back(TokenEvent::Finish);
        let delay = self.chunk_delay;
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(PacedHandle {
                events,
                chunk_delay: delay,
            });
            Ok(handle)
        })
    }
}

#[derive(Debug)]
struct DecliningMounter {
    attempts: AtomicUsize,
}

impl DecliningMounter {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            attempts: AtomicUsize::new(0),
        })
    }

    fn attempt_count(&self) -> usize {
        self.attempts.load(Ordering::SeqCst)
    }
}

impl LocalModelMounter for DecliningMounter {
    fn mount_local_model<'a>(
        &'a self,
        _app: &'a ChatApp,
        _model_id: &'a str,
    ) -> LocalModelMountFuture<'a> {
        let prev = self.attempts.fetch_add(1, Ordering::SeqCst);
        tracing::trace!(attempt = prev, "declining mounter returning Ok(false)");
        Box::pin(async move { Ok(false) })
    }
}

#[derive(Debug)]
struct FailingMounter {
    reason: String,
    attempts: AtomicUsize,
}

impl FailingMounter {
    fn new(reason: &str) -> Arc<Self> {
        Arc::new(Self {
            reason: reason.to_owned(),
            attempts: AtomicUsize::new(0),
        })
    }

    fn attempt_count(&self) -> usize {
        self.attempts.load(Ordering::SeqCst)
    }
}

impl LocalModelMounter for FailingMounter {
    fn mount_local_model<'a>(
        &'a self,
        _app: &'a ChatApp,
        _model_id: &'a str,
    ) -> LocalModelMountFuture<'a> {
        let prev = self.attempts.fetch_add(1, Ordering::SeqCst);
        tracing::trace!(attempt = prev, "failing mounter returning Err");
        let details = self.reason.clone();
        Box::pin(async move { Err(ChatError::Io { details }) })
    }
}

fn write_ready_model_dir(models_dir: &Path, model_id: &str) -> TestResult {
    let dir = models_dir.join(model_id);
    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join(FILE_CONFIG_JSON), DUMMY_CONFIG_JSON)?;
    std::fs::write(dir.join(FILE_MODEL_SAFETENSORS), DUMMY_WEIGHTS)?;
    Ok(())
}

async fn wait_for_done_event(
    event_rx: &mut tokio::sync::broadcast::Receiver<ChatEvent>,
) -> TestResult {
    let deadline = tokio::time::Instant::now() + EVENT_WAIT_TIMEOUT;
    while tokio::time::Instant::now() < deadline {
        match tokio::time::timeout(EVENT_POLL_SLICE, event_rx.recv()).await {
            Ok(Ok(ChatEvent::Done { .. })) => return Ok(()),
            Ok(Ok(_other)) => {}
            Ok(Err(tokio::sync::broadcast::error::RecvError::Lagged(skipped))) => {
                tracing::debug!(skipped, "broadcast receiver lagged while waiting for Done");
            }
            Ok(Err(tokio::sync::broadcast::error::RecvError::Closed)) => {
                return Err("event broadcast channel closed before Done".into());
            }
            Err(elapsed) => {
                tracing::trace!(%elapsed, "waiting for queued turn Done event");
            }
        }
    }
    Err("timed out waiting for queued turn ChatEvent::Done".into())
}

#[tokio::test]
async fn gate_r_queued_turn_replay_preserves_attachments_across_interrupt_drain_and_auto_dispatch()
-> TestResult {
    let tmp = tempfile::tempdir()?;
    let backend_dyn: Arc<dyn InferenceBackend> = PacedNamedBackend::new(
        INSTALLED_ALPHA_ID,
        &["Chunk 1 ", "Chunk 2 ", "Chunk 3"],
        SLOW_TOKEN_DELAY,
    );
    let mut cfg = ChatConfig::new(tmp.path());
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, backend_dyn).await?;
    app.set_model_status(INSTALLED_ALPHA_ID, ModelStatus::Ready, None)
        .await;

    let text_att = app
        .attachments()
        .store(
            "notes.txt",
            ATTACHMENT_MARKER_TEXT.as_bytes(),
            Some(MIME_TEXT_PLAIN),
        )
        .await?;
    let mut png_payload = MAGIC_PNG.to_vec();
    png_payload.extend_from_slice(&[0u8; 16]);
    let png_att = app
        .attachments()
        .store("diagram.png", &png_payload, Some(MIME_PNG))
        .await?;

    // (a) interrupt_and_send_now preserves all queued attachment_ids and resolves blob bytes.
    let conv_interrupt = app.create(PresetId::assistant()).await?;
    let queued_interrupt = QueuedMessageItem::next_turn(
        "Review attached notes and diagram",
        vec![text_att.hash.clone(), png_att.hash.clone()],
    );
    let q_id = queued_interrupt.queue_id.clone();
    let depth = app
        .queue_message(conv_interrupt.clone(), queued_interrupt)
        .await?;
    assert_eq!(depth, 1);

    let mut int_stream = app
        .interrupt_and_send_now(conv_interrupt.clone(), &q_id, None)
        .await?;
    while let Some(ev) = int_stream.next().await {
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }
    let tree_int = app.get_conversation(&conv_interrupt).await?;
    let user_int = tree_int
        .nodes
        .values()
        .find(|n| n.message.role == Role::User)
        .ok_or("expected user message node after interrupt_and_send_now")?;
    assert_eq!(
        user_int.attachments.len(),
        2,
        "interrupt_and_send_now must preserve both queued attachment_ids"
    );
    assert!(
        user_int
            .attachments
            .iter()
            .any(|a| a.hash == text_att.hash && a.mime_type == MIME_TEXT_PLAIN),
        "text attachment hash and MIME must be preserved: {:?}",
        user_int.attachments
    );
    assert!(
        user_int
            .attachments
            .iter()
            .any(|a| a.hash == png_att.hash && a.mime_type == MIME_PNG),
        "PNG attachment hash and MIME must be preserved: {:?}",
        user_int.attachments
    );
    assert!(
        user_int.content_text().contains(ATTACHMENT_MARKER_TEXT),
        "resolved user prompt must include text attachment content, got: {}",
        user_int.content_text()
    );

    // (b) drain_queued_turns_if_ready does NOT pop when model is not ready, and preserves attachments once Ready.
    let conv_drain = app.create(PresetId::assistant()).await?;
    app.set_model_status(INSTALLED_ALPHA_ID, ModelStatus::Downloading, None)
        .await;
    let mut drain_input =
        UserInput::with_attachments("Queued while downloading", vec![text_att.clone()]);
    drain_input.model_override = Some(INSTALLED_ALPHA_ID.to_owned());
    let submit_outcome = app
        .submit_or_queue_when_unavailable(conv_drain.clone(), drain_input)
        .await?;
    assert!(
        matches!(
            submit_outcome,
            SubmitOrQueueOutcome::Queued {
                depth: 1,
                pending_model_status: Some((_, ModelStatus::Downloading)),
                ..
            }
        ),
        "turn with downloading model must be queued, got: {submit_outcome:?}"
    );
    let drained_while_downloading = app.drain_queued_turns_if_ready().await;
    assert_eq!(
        drained_while_downloading, 0,
        "drain_queued_turns_if_ready must not drain while model is Downloading"
    );
    assert_eq!(
        app.get_queue(&conv_drain).await.len(),
        1,
        "queued item must remain intact when no ready model can execute it"
    );

    let mut drain_events = app.subscribe_events();
    app.set_model_status(INSTALLED_ALPHA_ID, ModelStatus::Ready, None)
        .await;
    wait_for_done_event(&mut drain_events).await?;
    assert!(
        app.get_queue(&conv_drain).await.is_empty(),
        "queued item must be removed after successful drain"
    );
    let tree_drain = app.get_conversation(&conv_drain).await?;
    let user_drain = tree_drain
        .nodes
        .values()
        .find(|n| n.message.role == Role::User)
        .ok_or("expected user message node after drain_queued_turns_if_ready")?;
    assert_eq!(
        user_drain.attachments.len(),
        1,
        "drain_queued_turns_if_ready must preserve queued attachment_ids"
    );
    assert_eq!(
        user_drain.attachments.first().map(|a| a.hash.as_str()),
        Some(text_att.hash.as_str())
    );
    assert!(
        user_drain.content_text().contains(ATTACHMENT_MARKER_TEXT),
        "drained user message must contain hydrated attachment text"
    );

    // (c) dispatch_next_queued_turn (on turn completion) preserves attachment_ids.
    let conv_auto = app.create(PresetId::assistant()).await?;
    let mut auto_events = app.subscribe_events();
    let mut active_stream = app
        .send(conv_auto.clone(), UserInput::text("Turn 1 active"))
        .await?;
    let mut queued_turn2 = false;
    while let Some(ev) = active_stream.next().await {
        if !queued_turn2 && matches!(ev, ChatEvent::TurnStarted { .. } | ChatEvent::Delta { .. }) {
            let followup_item = QueuedMessageItem::next_turn(
                "Turn 2 auto-dispatched with attachment",
                vec![text_att.hash.clone()],
            );
            let queued_depth = app.queue_message(conv_auto.clone(), followup_item).await?;
            assert_eq!(queued_depth, 1);
            queued_turn2 = true;
        }
        if matches!(ev, ChatEvent::Done { .. }) {
            break;
        }
    }
    assert!(
        queued_turn2,
        "Turn 1 must emit TurnStarted or Delta before Done so follow-up is queued mid-turn"
    );
    wait_for_done_event(&mut auto_events).await?;
    assert!(
        app.get_queue(&conv_auto).await.is_empty(),
        "auto-dispatched queued turn must be drained"
    );
    let tree_auto = app.get_conversation(&conv_auto).await?;
    let followup_node = tree_auto
        .nodes
        .values()
        .find(|n| {
            n.message.role == Role::User
                && n.content_text()
                    .contains("Turn 2 auto-dispatched with attachment")
        })
        .ok_or("expected auto-dispatched follow-up user node")?;
    assert_eq!(
        followup_node.attachments.len(),
        1,
        "dispatch_next_queued_turn must preserve queued attachment_ids"
    );
    assert_eq!(
        followup_node.attachments.first().map(|a| a.hash.as_str()),
        Some(text_att.hash.as_str())
    );
    assert!(
        followup_node
            .content_text()
            .contains(ATTACHMENT_MARKER_TEXT),
        "auto-dispatched user message must contain hydrated attachment text"
    );
    Ok(())
}

#[tokio::test]
async fn gate_r_pinned_missing_model_override_and_preset_fail_loudly_without_running_mounted_model()
-> TestResult {
    let tmp = tempfile::tempdir()?;
    let alpha = PacedNamedBackend::new(INSTALLED_ALPHA_ID, &["alpha reply"], Duration::ZERO);
    let alpha_dyn: Arc<dyn InferenceBackend> = alpha.clone();
    let mut cfg = ChatConfig::new(tmp.path());
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, alpha_dyn).await?;
    app.set_model_status(INSTALLED_ALPHA_ID, ModelStatus::Ready, None)
        .await;

    let conv = app.create(PresetId::assistant()).await?;

    // 1. Explicit model_override naming a missing/deleted model must fail loudly without running alpha.
    let override_res = app
        .send(
            conv.clone(),
            UserInput::text("Use deleted override").with_model_override(MISSING_MODEL_ID),
        )
        .await;
    let override_err = match override_res {
        Ok(_stream) => {
            return Err("explicit missing model_override must fail loudly".into());
        }
        Err(err) => err,
    };
    assert!(
        override_err.to_string().contains(MISSING_MODEL_ID),
        "error must name missing model '{MISSING_MODEL_ID}', got: {override_err}"
    );
    assert_eq!(
        alpha.call_count(),
        0,
        "missing model_override must never execute on unrelated mounted backend"
    );

    // 2. Direct strict backend resolution rejects missing model while allowing mounted & auto selectors.
    let strict_err = match app.try_resolve_strict_model_backend(MISSING_MODEL_ID) {
        Ok(_backend) => {
            return Err("try_resolve_strict_model_backend must fail on missing model".into());
        }
        Err(err) => err,
    };
    assert!(
        strict_err.to_string().contains(MISSING_MODEL_ID)
            && strict_err.to_string().contains(INSTALLED_ALPHA_ID),
        "strict error must name missing model and mounted model, got: {strict_err}"
    );
    let mounted_ok = app.try_resolve_strict_model_backend(INSTALLED_ALPHA_ID)?;
    assert_eq!(mounted_ok.model_id(), INSTALLED_ALPHA_ID);
    let auto_ok = app.try_resolve_strict_model_backend("auto")?;
    assert_eq!(auto_ok.model_id(), INSTALLED_ALPHA_ID);

    // 3. Explicit pinned preset.model pointing to a deleted/missing model must NOT fall back to alpha.
    app.set_default_preset_model(MISSING_MODEL_ID).await;
    let preset_res = app
        .send(conv.clone(), UserInput::text("Use pinned missing preset"))
        .await;
    let preset_err = match preset_res {
        Ok(_stream) => {
            return Err("pinned missing preset.model must fail loudly".into());
        }
        Err(err) => err,
    };
    assert!(
        preset_err.to_string().contains(MISSING_MODEL_ID),
        "pinned missing preset error must name '{MISSING_MODEL_ID}', got: {preset_err}"
    );
    assert_eq!(
        alpha.call_count(),
        0,
        "pinned missing preset.model must never silently substitute mounted model"
    );

    // 4. Queued turn on a conversation pinned to a missing model must NOT be popped and discarded on drain.
    let queued = QueuedMessageItem::next_turn("Do not drop me", Vec::new());
    let depth = app.queue_message(conv.clone(), queued).await?;
    assert_eq!(depth, 1);
    let drained = app.drain_queued_turns_if_ready().await;
    assert_eq!(
        drained, 0,
        "drain must not claim success when pinned preset model is missing"
    );
    assert_eq!(
        app.get_queue(&conv).await.len(),
        1,
        "queued item must remain in queue when pinned preset model is missing"
    );
    assert_eq!(alpha.call_count(), 0);
    Ok(())
}

#[tokio::test]
async fn gate_r_pinned_unmounted_local_model_fails_loudly_on_mounter_decline_or_err_while_auto_routes_to_mounted()
-> TestResult {
    let tmp = tempfile::tempdir()?;
    let store_dir = tmp.path().join("store");
    let models_dir = tmp.path().join("models");
    write_ready_model_dir(&models_dir, INSTALLED_ALPHA_ID)?;
    write_ready_model_dir(&models_dir, UNMOUNTED_BETA_ID)?;

    let alpha = PacedNamedBackend::new(INSTALLED_ALPHA_ID, &["served by alpha"], Duration::ZERO);
    let alpha_dyn: Arc<dyn InferenceBackend> = alpha.clone();
    let mut cfg = ChatConfig::new(&store_dir).with_models_dir(&models_dir);
    cfg.auto_title = false;
    let app = ChatApp::open(cfg, alpha_dyn).await?;
    let conv = app.create(PresetId::assistant()).await?;

    // 1. Declining mounter (Ok(false)) + explicit pinned model_override -> MUST fail loudly!
    let declining = DecliningMounter::new();
    let declining_dyn: Arc<dyn LocalModelMounter> = declining.clone();
    app.set_local_model_mounter(Some(declining_dyn));
    let decline_res = app
        .send(
            conv.clone(),
            UserInput::text("Pin unmounted beta").with_model_override(UNMOUNTED_BETA_ID),
        )
        .await;
    let decline_err = match decline_res {
        Ok(_stream) => {
            return Err("declining mounter must fail loudly for explicit pinned model".into());
        }
        Err(err) => err,
    };
    assert!(
        decline_err.to_string().contains(UNMOUNTED_BETA_ID),
        "decline error must name '{UNMOUNTED_BETA_ID}', got: {decline_err}"
    );
    assert_eq!(declining.attempt_count(), 1);
    assert_eq!(
        alpha.call_count(),
        0,
        "declined explicit pinned turn must NOT execute on mounted alpha"
    );

    // 2. Failing mounter (Err(...)) + explicit pinned model_override -> MUST fail loudly!
    let failing = FailingMounter::new("simulated VRAM exhaustion");
    let failing_dyn: Arc<dyn LocalModelMounter> = failing.clone();
    app.set_local_model_mounter(Some(failing_dyn));
    let fail_res = app
        .send(
            conv.clone(),
            UserInput::text("Pin unmounted beta on failing mounter")
                .with_model_override(UNMOUNTED_BETA_ID),
        )
        .await;
    let fail_err = match fail_res {
        Ok(_stream) => {
            return Err("failing mounter must fail loudly for explicit pinned model".into());
        }
        Err(err) => err,
    };
    assert!(
        fail_err.to_string().contains(UNMOUNTED_BETA_ID)
            && fail_err.to_string().contains("simulated VRAM exhaustion"),
        "mount failure error must name '{UNMOUNTED_BETA_ID}' and root cause, got: {fail_err}"
    );
    assert_eq!(failing.attempt_count(), 1);
    assert_eq!(
        alpha.call_count(),
        0,
        "failed explicit pinned mount must NOT execute on mounted alpha"
    );

    // 3. Auto and unpinned turns continue routing cleanly to the active mounted model!
    let declining_for_auto: Arc<dyn LocalModelMounter> = declining;
    app.set_local_model_mounter(Some(declining_for_auto));
    let mut auto_stream = app
        .send(
            conv.clone(),
            UserInput::text("Auto turn routes to mounted").with_model_override("auto"),
        )
        .await?;
    let mut auto_reply = String::new();
    while let Some(ev) = auto_stream.next().await {
        match ev {
            ChatEvent::Delta { text } => auto_reply.push_str(&text),
            ChatEvent::Done { .. } => break,
            _ => {}
        }
    }
    assert!(
        auto_reply.contains("served by alpha"),
        "auto turn must execute on active mounted model, got: {auto_reply}"
    );
    assert!(alpha.call_count() >= 1);

    let calls_before_unpinned = alpha.call_count();
    let mut unpinned_stream = app
        .send(conv.clone(), UserInput::text("Unpinned preset turn"))
        .await?;
    let mut unpinned_reply = String::new();
    while let Some(ev) = unpinned_stream.next().await {
        match ev {
            ChatEvent::Delta { text } => unpinned_reply.push_str(&text),
            ChatEvent::Done { .. } => break,
            _ => {}
        }
    }
    assert!(
        unpinned_reply.contains("served by alpha"),
        "unpinned turn must execute on active mounted model, got: {unpinned_reply}"
    );
    assert_eq!(alpha.call_count(), calls_before_unpinned + 1);

    let tree = app.get_conversation(&conv).await?;
    let last_asst = tree
        .active_messages()
        .into_iter()
        .rev()
        .find(|m| m.role == Role::Assistant)
        .ok_or("expected assistant message after unpinned turn")?;
    assert_eq!(
        last_asst.meta.model.as_deref(),
        Some(INSTALLED_ALPHA_ID),
        "assistant message must honestly record mounted alpha"
    );
    Ok(())
}

#[tokio::test]
async fn gate_r_tier_sync_never_aliases_deleted_local_tier_slot_onto_unrelated_fallback()
-> TestResult {
    let tmp = tempfile::tempdir()?;
    let alpha_dyn: Arc<dyn InferenceBackend> =
        PacedNamedBackend::new(INSTALLED_ALPHA_ID, &["ok"], Duration::ZERO);

    let mut cfg = ChatConfig::new(tmp.path());
    cfg.auto_title = false;
    cfg.agent_config.model_tiers.active.small = Some(MISSING_MODEL_ID.to_owned());
    cfg.agent_config.model_tiers.active.medium = None;

    let app = ChatApp::open(cfg, alpha_dyn).await?;
    let sup = &app.inner().execution_context.subagent_supervisor;

    assert!(
        sup.registered_model_backend("tier:small").is_none()
            && sup.registered_model_backend("small").is_none(),
        "tier slot explicitly bound to deleted/non-installed local model must NOT alias onto fallback_local"
    );
    let medium_fallback = sup
        .registered_model_backend("tier:medium")
        .ok_or("unassigned local tier slot should still resolve to mounted fallback_local")?;
    assert_eq!(
        medium_fallback.model_id(),
        INSTALLED_ALPHA_ID,
        "unassigned local tier slot fallback must point to mounted alpha"
    );

    let strict_tier_err = match app.try_resolve_strict_model_backend("tier:small") {
        Ok(_backend) => {
            return Err("try_resolve_strict_model_backend(\"tier:small\") must fail when slot points to missing model".into());
        }
        Err(err) => err,
    };
    assert!(
        strict_tier_err.to_string().contains(MISSING_MODEL_ID),
        "strict tier error must name missing assigned model '{MISSING_MODEL_ID}', got: {strict_tier_err}"
    );

    // Cyclic tier assignments (small -> medium -> small) must fail with an explicit error, not stack overflow.
    let cyclic_tmp = tempfile::tempdir()?;
    let mut cyclic_cfg = ChatConfig::new(cyclic_tmp.path());
    cyclic_cfg.auto_title = false;
    cyclic_cfg.agent_config.model_tiers.active.small = Some("tier:medium".to_owned());
    cyclic_cfg.agent_config.model_tiers.active.medium = Some("tier:small".to_owned());
    let cyclic_backend: Arc<dyn InferenceBackend> =
        PacedNamedBackend::new(INSTALLED_ALPHA_ID, &["ok"], Duration::ZERO);
    let cyclic_app = ChatApp::open(cyclic_cfg, cyclic_backend).await?;
    let Err(cyclic_err) = cyclic_app.try_resolve_strict_model_backend("tier:small") else {
        return Err("cyclic tier assignment must fail instead of succeeding".into());
    };
    assert!(
        cyclic_err.to_string().contains("cyclic"),
        "expected cyclic tier error, got: {cyclic_err}"
    );
    Ok(())
}
