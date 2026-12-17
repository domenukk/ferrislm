// verification-level: V5
//! Gate R tests verifying scheduled Python scripts can spawn subagents via the live
//! `BackendRouter` and discover, read, and inject messages into previous trajectories.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use flm_agent::{
    BackendCaps, ContentPart, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, Message, NextEventFuture, Role, TokenCount, TokenEvent,
};
use flm_chat::{
    ChatApp, ChatConfig, UserInput,
    backend::BackendTarget,
    scripts::{
        RunScriptRequest, ScheduleScriptRequest, ScheduleSpec, ScriptRunOutcome, ScriptRunner,
        ScriptScheduler,
    },
    types::{InputProvenance, PresetId},
};
use serde::Deserialize;
use tempfile::tempdir;

const PLACEHOLDER_MODEL_ID: &str = "unconfigured";
const LIVE_MODEL_ID: &str = "live-local-audit-model";
const ALPHA_SENTINEL: &str = "ALPHA-9942";
const BETA_SENTINEL: &str = "BETA-1104";
const SUBAGENT_REPLY_SENTINEL: &str = "SUBAGENT_AUDIT_CONFIRMED_ALPHA_9942";
const CONTINUATION_REPLY_SENTINEL: &str = "CONTINUATION_ACK_SCHEDULED_INJECTION";
const INJECTED_MESSAGE_SENTINEL: &str = "SCHEDULED_INJECTION_FOR_ALPHA";
const TIMER_LLM_REPLY_SENTINEL: &str = "TIMER_WHEEL_LIVE_BACKEND_OK";
const SCRIPT_REL_PATH: &str = "scripts/audit_trajectories_and_subagent.py";
const SANDBOX_ROOT_ID: &str = "sandbox";

#[derive(Debug)]
struct FailingBootBackend {
    caps: BackendCaps,
}

impl FailingBootBackend {
    const fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: false,
                max_context_length: TokenCount::new(4096),
                execution_path: ExecutionPath::CpuReference,
            },
        }
    }
}

impl InferenceBackend for FailingBootBackend {
    fn model_id(&self) -> &'static str {
        PLACEHOLDER_MODEL_ID
    }

    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        Box::pin(async {
            Err(
                "stale boot-time placeholder backend must not be used after switch_backend"
                    .to_owned(),
            )
        })
    }
}

#[derive(Debug)]
struct ScriptedLiveBackend {
    caps: BackendCaps,
    call_count: AtomicUsize,
}

impl ScriptedLiveBackend {
    const fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::CpuReference,
            },
            call_count: AtomicUsize::new(0),
        }
    }

    fn reply_for_messages(messages: &[Message]) -> &'static str {
        let mut combined = String::new();
        for msg in messages {
            for part in &msg.content {
                if let ContentPart::Text(text) = part {
                    combined.push_str(text);
                    combined.push('\n');
                }
            }
        }
        if combined.contains(INJECTED_MESSAGE_SENTINEL) {
            CONTINUATION_REPLY_SENTINEL
        } else if combined.contains("TIMER_PING") {
            TIMER_LLM_REPLY_SENTINEL
        } else if combined.contains("Summarize ALPHA-9942") {
            SUBAGENT_REPLY_SENTINEL
        } else if combined.contains(ALPHA_SENTINEL) {
            "Recorded Helios checksum ALPHA-9942."
        } else if combined.contains(BETA_SENTINEL) {
            "Recorded Borealis status BETA-1104."
        } else {
            "Acknowledged."
        }
    }
}

#[derive(Debug)]
struct ScriptedGenerationHandle {
    events: std::collections::VecDeque<TokenEvent>,
}

impl GenerationHandle for ScriptedGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let next = self.events.pop_front();
        Box::pin(async move { next })
    }

    fn abort(&mut self) {
        self.events.clear();
    }
}

impl InferenceBackend for ScriptedLiveBackend {
    fn model_id(&self) -> &'static str {
        LIVE_MODEL_ID
    }

    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        self.call_count.fetch_add(1, Ordering::SeqCst);
        let reply = Self::reply_for_messages(&req.messages).to_owned();
        Box::pin(async move {
            let mut events = std::collections::VecDeque::new();
            events.push_back(TokenEvent::Content(reply));
            events.push_back(TokenEvent::Finish);
            let handle: Box<dyn GenerationHandle> = Box::new(ScriptedGenerationHandle { events });
            Ok(handle)
        })
    }
}

#[derive(Debug, Deserialize)]
struct ScheduledAuditReport {
    listed_count: usize,
    conv_search_alpha_hits: usize,
    conv_search_beta_hits: usize,
    alpha_id: String,
    slice_has_alpha: bool,
    subagent_reply: String,
    send_delivered: bool,
}

async fn send_and_drain(
    app: &ChatApp,
    conv_id: &flm_chat::ConversationId,
    text: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut stream = app
        .send(
            conv_id.clone(),
            UserInput {
                text: text.to_owned(),
                attachments: Vec::new(),
                enable_thinking: Some(false),
                model_override: None,
                line_comments: Vec::new(),
                input_provenance: InputProvenance::Typed,
            },
        )
        .await?;
    while stream.next().await.is_some() {}
    Ok(())
}

fn flatten_tree_text(tree: &flm_chat::ConversationTree) -> String {
    let mut out = String::new();
    for msg in tree.active_messages() {
        for part in &msg.content {
            if let ContentPart::Text(t) = part {
                out.push_str(t);
                out.push('\n');
            }
        }
    }
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_scheduled_python_discovers_reads_spawns_subagent_and_injects_into_previous_trajectory()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempdir()?;
    let store_dir = tmp.path().to_path_buf();
    let workspace_dir = store_dir.join(flm_agent::FALLBACK_WORKSPACE_DIR_NAME);
    std::fs::create_dir_all(&workspace_dir)?;

    let alpha_id = {
        let cfg = ChatConfig::new(store_dir.clone()).with_workdir(workspace_dir.clone());
        let app = ChatApp::open(cfg, Arc::new(FailingBootBackend::new())).await?;
        app.switch_backend(BackendTarget::Local(Arc::new(ScriptedLiveBackend::new())))?;

        let conv_alpha = app.create_conversation(PresetId::new("assistant")).await?;
        send_and_drain(
            &app,
            &conv_alpha,
            "Project Helios rollout checklist: verify telemetry checksum ALPHA-9942.",
        )
        .await?;

        let conv_beta = app.create_conversation(PresetId::new("assistant")).await?;
        send_and_drain(
            &app,
            &conv_beta,
            "Project Borealis maintenance note BETA-1104.",
        )
        .await?;

        conv_alpha
    };

    // Cold-reopen ChatApp against the same store_dir with a placeholder boot backend,
    // then switch the live BackendRouter (matching real desktop/mobile app startup).
    let cfg = ChatConfig::new(store_dir.clone()).with_workdir(workspace_dir.clone());
    let app = ChatApp::open(cfg, Arc::new(FailingBootBackend::new())).await?;
    app.switch_backend(BackendTarget::Local(Arc::new(ScriptedLiveBackend::new())))?;

    let script_path = workspace_dir.join(SCRIPT_REL_PATH);
    if let Some(parent) = script_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let script_src = r#"import json
import re

listed = tools.list_trajectories()
listed_output = listed.get("output", "")
grepped = tools.grep_trajectories(pattern="ALPHA-9942")
grep_output = grepped.get("output", "")
conv_hits_alpha = tools.conversation_search(query="ALPHA-9942")
conv_hits_beta = tools.conversation_search(query="BETA-1104")

m = re.search(r"\[([^:\]]+):turn#", grep_output)
assert m is not None, f"expected grep match for ALPHA-9942, got {grepped}"
alpha_id = m.group(1)

slice_res = tools.read_trajectory_slice(trajectory_id=alpha_id, start_byte_offset=0)
slice_text = slice_res.get("content", "")

sub = agent.run("Summarize ALPHA-9942", role="auditor")
sub_reply = sub.get("final_output") or sub.get("summary") or sub.get("output") or str(sub)

sent = tools.send_message(
    to=alpha_id,
    content=f"SCHEDULED_INJECTION_FOR_ALPHA: {sub_reply}",
)

print(json.dumps({
    "listed_count": len([line for line in listed_output.splitlines() if line.strip()]),
    "conv_search_alpha_hits": len(conv_hits_alpha.get("matches", conv_hits_alpha.get("results", []))),
    "conv_search_beta_hits": len(conv_hits_beta.get("matches", conv_hits_beta.get("results", []))),
    "alpha_id": alpha_id,
    "slice_has_alpha": "ALPHA-9942" in slice_text,
    "subagent_reply": sub_reply,
    "send_delivered": bool(sent.get("delivered", False)),
}))
"#;
    std::fs::write(&script_path, script_src)?;

    let scheduler = ScriptScheduler::open(&store_dir)?;
    let now_ms = flm_chat::scripts::now_unix_ms();
    let task = scheduler.schedule(
        ScheduleScriptRequest {
            script: RunScriptRequest {
                root_id: SANDBOX_ROOT_ID.to_owned(),
                rel_path: SCRIPT_REL_PATH.to_owned(),
                runner: ScriptRunner::EmbeddedPython,
                args: Vec::new(),
            },
            spec: ScheduleSpec::DelaySeconds { seconds: 60 },
            label: "Audit trajectories with subagent and inject update".to_owned(),
        },
        now_ms,
    )?;

    let summary = scheduler.run_now(&app, &task.task_id).await?;
    assert_eq!(
        summary.outcome,
        ScriptRunOutcome::Exited { code: 0 },
        "scheduled Python script must exit 0; stdout={} stderr={}",
        summary.stdout_tail,
        summary.stderr_tail
    );

    let report: ScheduledAuditReport = serde_json::from_str(summary.stdout_tail.trim())?;
    assert!(
        report.listed_count >= 2,
        "expected >= 2 hydrated trajectories, got {}",
        report.listed_count
    );
    assert!(
        report.conv_search_alpha_hits >= 1 && report.conv_search_beta_hits >= 1,
        "conversation_search must find BOTH ALPHA-9942 ({}) and BETA-1104 ({}) across all persisted conversations",
        report.conv_search_alpha_hits,
        report.conv_search_beta_hits
    );
    assert_eq!(report.alpha_id, alpha_id.to_string());
    assert!(report.slice_has_alpha);
    assert!(
        report.subagent_reply.contains(SUBAGENT_REPLY_SENTINEL),
        "expected subagent reply containing {SUBAGENT_REPLY_SENTINEL}, got: {}",
        report.subagent_reply
    );
    assert!(report.send_delivered);

    // Wait briefly for the idle inbox wakeup watcher to inject the peer message into
    // `alpha_id`, execute the continuation turn, and persist to `trajectories.redb`.
    let mut persisted_continuation = false;
    for _ in 0..40 {
        let tree = app.get_conversation(&alpha_id).await?;
        let text = flatten_tree_text(&tree);
        if text.contains(INJECTED_MESSAGE_SENTINEL) && text.contains(CONTINUATION_REPLY_SENTINEL) {
            persisted_continuation = true;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    assert!(
        persisted_continuation,
        "previous trajectory {alpha_id} must contain both injected message and continuation reply"
    );

    // Confirm durability across another cold reopen.
    drop(app);
    let reopened = ChatApp::open(
        ChatConfig::new(store_dir).with_workdir(workspace_dir),
        Arc::new(FailingBootBackend::new()),
    )
    .await?;
    let reloaded_tree = reopened.get_conversation(&alpha_id).await?;
    let reloaded_text = flatten_tree_text(&reloaded_tree);
    assert!(reloaded_text.contains(INJECTED_MESSAGE_SENTINEL));
    assert!(reloaded_text.contains(CONTINUATION_REPLY_SENTINEL));
    assert!(
        reloaded_tree
            .active_messages()
            .iter()
            .any(|m| m.role == Role::Assistant)
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_timer_wheel_scheduled_python_uses_switched_backend_router_for_subagent_and_llm()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempdir()?;
    let store_dir = tmp.path().to_path_buf();
    let workspace_dir = store_dir.join(flm_agent::FALLBACK_WORKSPACE_DIR_NAME);
    std::fs::create_dir_all(&workspace_dir)?;

    let cfg = ChatConfig::new(store_dir.clone()).with_workdir(workspace_dir);
    let app = ChatApp::open(cfg, Arc::new(FailingBootBackend::new())).await?;
    app.switch_backend(BackendTarget::Local(Arc::new(ScriptedLiveBackend::new())))?;

    let tools = app.tools();
    let sched_name = flm_agent::ToolName::new(flm_agent::tools::schedule::TOOL_NAME_SCHEDULE);
    let sched_tool = tools
        .get(&sched_name)
        .ok_or("schedule tool missing from ChatApp ToolRegistry")?;
    let mut args = flm_agent::ScheduleToolArgs::new_delay(1, "Timer wheel python check");
    args.python_code = Some(
        r#"reply = llm.complete("TIMER_PING")
sub = agent.run("Summarize ALPHA-9942", role="timer_worker")
sub_text = sub.get("final_output") or sub.get("summary") or str(sub)
print(f"{reply}|{sub_text}")
"#
        .to_owned(),
    );
    let raw = sched_tool.execute(&serde_json::to_value(args)?).await?;
    let rec: flm_agent::durable::DurableTimerRecord = serde_json::from_value(raw)?;

    let run_summary = app
        .run_orchestrator_timer_now(&rec.timer_id, flm_chat::scripts::now_unix_ms())
        .await?;
    assert_eq!(
        run_summary.outcome,
        ScriptRunOutcome::Exited { code: 0 },
        "orchestrator scheduled python timer must use switched backend_router; stdout={} stderr={}",
        run_summary.stdout_tail,
        run_summary.stderr_tail
    );
    assert!(run_summary.stdout_tail.contains(TIMER_LLM_REPLY_SENTINEL));
    assert!(run_summary.stdout_tail.contains(SUBAGENT_REPLY_SENTINEL));
    Ok(())
}
