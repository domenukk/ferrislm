// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for CLI `ReplEditor` draft preservation, compaction event rendering,
//! `/prompts` & `/bookmark` slash commands, and headless autonomous execution mode (`flm agent --prompt`).
//!
//! Verifies milestones **L42.2**, **L42.9**, **L42.12**, **L42.14**, and **L42.15**.
#![cfg(test)]

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, PoisonError},
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent,
    agent_loop::{AgentLoopEvent, FinishReason},
    types::MessageId,
};
use flm_chat::{ChatApp, ChatConfig, ChatEvent, DEFAULT_MODEL_NAME, ModelStatus, PresetId};
use flm_cli::{
    BackendKind,
    cmd::{
        AgentArgs,
        agent::{format_agent_event, run_agent, run_headless_agent_with_backend},
        chat::handle_slash_command,
    },
    repl_editor::ReplEditor,
};

#[derive(Debug)]
struct ScriptedGenerationHandle {
    events: VecDeque<TokenEvent>,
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

#[derive(Debug)]
struct ScriptedMultiTurnBackend {
    caps: BackendCaps,
    turn_responses: Mutex<VecDeque<Vec<TokenEvent>>>,
    call_count: Mutex<usize>,
}

impl ScriptedMultiTurnBackend {
    fn new(responses: Vec<Vec<TokenEvent>>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(65536),
                execution_path: ExecutionPath::Mock,
            },
            turn_responses: Mutex::new(VecDeque::from(responses)),
            call_count: Mutex::new(0),
        }
    }
}

impl InferenceBackend for ScriptedMultiTurnBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let mut count_guard = self
            .call_count
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *count_guard += 1;
        drop(count_guard);

        let mut resp_guard = self
            .turn_responses
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let events = resp_guard
            .pop_front()
            .unwrap_or_else(|| vec![TokenEvent::Content("Done.".to_owned()), TokenEvent::Finish]);
        drop(resp_guard);

        let handle: Box<dyn GenerationHandle> = Box::new(ScriptedGenerationHandle {
            events: VecDeque::from(events),
        });
        Box::pin(async move { Ok(handle) })
    }
}

fn setup_tiny_synthetic_model(
    test_name: &str,
) -> Result<(tempfile::TempDir, std::path::PathBuf), Box<dyn std::error::Error>> {
    let temp_dir = tempfile::Builder::new()
        .prefix(&format!("flm_test_headless_{test_name}_"))
        .tempdir()?;
    let spec = flm_testkit::tiny::TinyBailingSpec {
        vocab_size: 1024,
        num_layers: 1,
        num_experts: 2,
        hidden_size: 64,
        intermediate_size: 128,
        quant: flm_common::QuantScheme::Affine4Bit { group_size: 64 },
    };
    let model_dir = spec.create_in_dir(temp_dir.path())?;
    let config_path = model_dir.join("config.json");
    let config_str = std::fs::read_to_string(&config_path)?;
    let updated_config = config_str.replace(
        "\"max_position_embeddings\": 512",
        "\"max_position_embeddings\": 4096",
    );
    std::fs::write(&config_path, updated_config)?;
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(&model_dir, spec.vocab_size)?;
    Ok((temp_dir, model_dir))
}

#[test]
fn test_repl_editor_draft_preservation() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let history_path = dir.path().join("repl_history.txt");
    let mut editor = ReplEditor::new(false, history_path);

    editor.record_submission("git status --short");
    editor.record_submission("cargo test -p flm-cli");

    let unsubmitted_draft = "refactor the KDA kernel to preserve drafts verbatim";

    // Press Arrow Up once from live draft -> snapshots unsubmitted draft and returns newest history item
    let prev1 = editor.get_history_prev(unsubmitted_draft);
    assert_eq!(prev1.as_deref(), Some("cargo test -p flm-cli"));

    // Press Arrow Up again -> returns oldest history item
    let prev2 = editor.get_history_prev("cargo test -p flm-cli");
    assert_eq!(prev2.as_deref(), Some("git status --short"));

    // Press Arrow Up at top of history -> None
    let prev_top = editor.get_history_prev("git status --short");
    assert_eq!(prev_top, None);

    // Press Arrow Down once -> moves forward to second history item
    let next1 = editor.get_history_next("git status --short");
    assert_eq!(next1.as_deref(), Some("cargo test -p flm-cli"));

    // Press Arrow Down to bottom -> MUST restore exact unsubmitted draft verbatim!
    let restored = editor.get_history_next("cargo test -p flm-cli");
    assert_eq!(restored.as_deref(), Some(unsubmitted_draft));

    // Press Arrow Down at live slot -> None
    let next_bottom = editor.get_history_next(unsubmitted_draft);
    assert_eq!(next_bottom, None);

    Ok(())
}

#[test]
fn test_headless_agent_loop() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Exercise `run_agent` end-to-end with `--prompt` and `--jsonl` on a tiny synthetic model
    let (tiny_guard, model_dir) = setup_tiny_synthetic_model("e2e")?;
    assert!(tiny_guard.path().exists());
    let work_dir = tempfile::tempdir()?;

    let e2e_args = AgentArgs {
        model_dir: &model_dir,
        arch: None,
        workdir: Some(work_dir.path()),
        system_prompt: Some("System role: test agent."),
        prompt: Some("Say hello"),
        max_turns: Some(3),
        jsonl: true,
        temp: Some(0.0),
        max_tokens: Some(2),
        greedy: true,
        thinking: false,
        no_thinking: true,
        reasoning_budget: None,
        timeout_secs: None,
        ephemeral: true,
        backend: BackendKind::default(),
        no_prerouter: true,
        yolo: false,
        slots: None,
        resume: false,
        agent_profile: None,
    };

    let run_res = run_agent(&e2e_args);
    assert!(
        run_res.is_ok(),
        "run_agent in headless mode with --prompt and --jsonl should succeed (exit code 0): {run_res:?}"
    );

    // 2. Exercise autonomous multi-turn tool execution + JSONL event serialization via `run_headless_agent_with_backend`
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;

    let turn1_events = vec![
        TokenEvent::Reasoning("Checking bookmarks".to_owned()),
        TokenEvent::Content(
            "<tool_call>{\"name\":\"bookmark_list\",\"arguments\":{}}</tool_call>".to_owned(),
        ),
        TokenEvent::Finish,
    ];
    let turn2_events = vec![
        TokenEvent::Content(
            "Autonomous multi-turn execution complete with bookmarks checked.".to_owned(),
        ),
        TokenEvent::Finish,
    ];

    let scripted_backend = Arc::new(ScriptedMultiTurnBackend::new(vec![
        turn1_events,
        turn2_events,
    ]));

    let multi_turn_args = AgentArgs {
        model_dir: &model_dir,
        arch: None,
        workdir: Some(work_dir.path()),
        system_prompt: None,
        prompt: Some("List bookmarks and summarize"),
        max_turns: Some(5),
        jsonl: true,
        temp: Some(0.0),
        max_tokens: Some(64),
        greedy: true,
        thinking: true,
        no_thinking: false,
        reasoning_budget: None,
        timeout_secs: None,
        ephemeral: true,
        backend: BackendKind::default(),
        no_prerouter: true,
        yolo: true,
        slots: None,
        resume: false,
        agent_profile: None,
    };

    let report = rt.block_on(run_headless_agent_with_backend(
        &multi_turn_args,
        scripted_backend,
        work_dir.path().to_path_buf(),
    ))?;

    assert_eq!(report.outcome.finish_reason, FinishReason::Stop);
    assert_eq!(
        report.outcome.stats.steps, 2,
        "Agent must execute 2 autonomous turns"
    );
    assert_eq!(
        report.outcome.stats.tool_calls, 1,
        "Agent must execute 1 tool call autonomously without stdin blocking"
    );
    assert!(
        !report.jsonl_lines.is_empty(),
        "JSONL output lines must be emitted when --jsonl is enabled"
    );

    let mut saw_tool_start = false;
    let mut saw_tool_complete = false;
    let mut saw_token_chunk = false;

    for line in &report.jsonl_lines {
        let parsed: AgentLoopEvent = serde_json::from_str(line)?;
        match parsed {
            AgentLoopEvent::ToolExecutionStarted { name, .. } => {
                assert_eq!(name.as_str(), "bookmark_list");
                saw_tool_start = true;
            }
            AgentLoopEvent::ToolExecutionCompleted { is_error, .. } => {
                assert!(!is_error, "Autonomous tool call must succeed");
                saw_tool_complete = true;
            }
            AgentLoopEvent::TokenChunk(_) => {
                saw_token_chunk = true;
            }
            _ => {}
        }
    }

    assert!(
        saw_tool_start,
        "JSONL stream must include ToolExecutionStarted"
    );
    assert!(
        saw_tool_complete,
        "JSONL stream must include ToolExecutionCompleted"
    );
    assert!(saw_token_chunk, "JSONL stream must include TokenChunk");

    // 3. Verify turn budget exhaustion returns non-zero error
    let infinite_tool_events = vec![
        TokenEvent::Content(
            "<tool_call>{\"name\":\"bookmark_list\",\"arguments\":{}}</tool_call>".to_owned(),
        ),
        TokenEvent::Finish,
    ];
    let budget_backend = Arc::new(ScriptedMultiTurnBackend::new(vec![
        infinite_tool_events.clone(),
        infinite_tool_events,
    ]));

    let exhausted_args = AgentArgs {
        max_turns: Some(1),
        ..multi_turn_args
    };

    let exhausted_res = rt.block_on(run_headless_agent_with_backend(
        &exhausted_args,
        budget_backend,
        work_dir.path().to_path_buf(),
    ));
    assert!(
        exhausted_res.is_err(),
        "Exhausting --max-turns budget must return an Error (non-zero exit status)"
    );

    Ok(())
}

#[test]
fn test_compaction_rendering_and_slash_commands() -> Result<(), Box<dyn std::error::Error>> {
    // Verify ChatEvent::ContextCompacted renders styled ANSI summary box
    let compaction_ev = ChatEvent::ContextCompacted {
        before_tokens: 8000,
        after_tokens: 2000,
        evicted_turns: 6,
        removed_messages: 14,
        preserved_bookmarks_count: 3,
        preserved_user_prompts_count: 2,
        summary_preview: "Compacted initial debugging turns while preserving 3 bookmarks."
            .to_owned(),
        summary: MessageId::new("msg_summary_1"),
    };

    let box_opt = compaction_ev.format_cli_compaction_box();
    assert!(box_opt.is_some());
    let rendered = box_opt.expect("should render compaction box");
    assert!(rendered.contains("CONTEXT COMPACTED"));
    assert!(rendered.contains("8000 → 2000"));
    assert!(rendered.contains("75%"));
    assert!(rendered.contains("6 turns"));
    assert!(rendered.contains("3 bookmarks"));
    assert!(rendered.contains("2 key user prompts"));

    // Verify AgentLoopEvent::ContextCompacted formats via format_agent_event
    let agent_compaction = AgentLoopEvent::ContextCompacted(flm_agent::ContextCompactedEvent {
        before_tokens: 4000,
        after_tokens: 1000,
        evicted_turns: 4,
        removed_messages: 8,
        preserved_bookmarks_count: 2,
        preserved_user_prompts_count: 1,
        summary_preview: "Retained key findings.".to_owned(),
        summary_generated: true,
        summary_message_id: Some(MessageId::new("msg_sum_2")),
    });
    let formatted_agent = format_agent_event(&agent_compaction).expect("should format agent event");
    assert!(formatted_agent.contains("CONTEXT COMPACTED"));
    assert!(formatted_agent.contains("4000 → 1000"));

    // Verify `/prompts` and `/bookmark` slash commands in CLI
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;

    let store_dir = tempfile::tempdir()?;
    let chat_cfg = ChatConfig::new(store_dir.path().to_path_buf());
    let backend = Arc::new(ScriptedMultiTurnBackend::new(vec![]));

    rt.block_on(async {
        let app = ChatApp::open(chat_cfg, backend).await?;
        app.set_model_status(DEFAULT_MODEL_NAME, ModelStatus::Ready, None)
            .await;
        let conv_id = app.create(PresetId::assistant()).await?;

        // Test /bookmark add, list, rm
        assert!(
            handle_slash_command(
                &app,
                &conv_id,
                "/bookmark add Bug Location | crates/flm-cli/src/repl_editor.rs:64"
            )
            .await
        );
        assert_eq!(app.bookmarks().len(), 1);
        assert!(handle_slash_command(&app, &conv_id, "/bookmark list").await);

        // Test /prompts command
        assert!(handle_slash_command(&app, &conv_id, "/prompts").await);

        let entries = app.bookmarks().list();
        let first_id = entries[0].id.clone();
        assert!(handle_slash_command(&app, &conv_id, &format!("/bookmark rm {first_id}")).await);
        assert_eq!(app.bookmarks().len(), 0);

        Ok::<(), Box<dyn std::error::Error>>(())
    })?;

    Ok(())
}

#[test]
fn test_headless_agent_subagent_and_file_ledger_attribution()
-> Result<(), Box<dyn std::error::Error>> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    let work_dir = tempfile::tempdir()?;
    let target_file = work_dir.path().join("audit_target.txt");
    std::fs::write(&target_file, "subagent_verified_payload\n")?;

    // Turn 1 (parent): spawns a subagent with await_completion=true
    let parent_turn_1 = vec![
        TokenEvent::Content(
            r#"<tool_call>{"name":"spawn_subagent","arguments":{"role":"code_auditor","task":"Read audit_target.txt and report its contents","requested_capabilities":["pure","read_local"],"await_completion":true,"max_steps":4}}</tool_call>"#.to_owned(),
        ),
        TokenEvent::Finish,
    ];
    // Turn 2 (child step 1): child reads audit_target.txt
    let child_turn_1 = vec![
        TokenEvent::Content(
            r#"<tool_call>{"name":"file_read","arguments":{"path":"audit_target.txt"}}</tool_call>"#
                .to_owned(),
        ),
        TokenEvent::Finish,
    ];
    // Turn 3 (child step 2): child reports back to parent via report_to_parent
    let child_turn_2 = vec![
        TokenEvent::Content(
            r#"<tool_call>{"name":"report_to_parent","arguments":{"status":"completed","summary":"Verified audit_target.txt contains subagent_verified_payload"}}</tool_call>"#.to_owned(),
        ),
        TokenEvent::Finish,
    ];
    // Turn 4 (parent step 2): parent summarizes child report
    let parent_turn_2 = vec![
        TokenEvent::Content(
            "Subagent code_auditor confirmed subagent_verified_payload.".to_owned(),
        ),
        TokenEvent::Finish,
    ];

    let scripted_backend = Arc::new(ScriptedMultiTurnBackend::new(vec![
        parent_turn_1,
        child_turn_1,
        child_turn_2,
        parent_turn_2,
    ]));

    let args = AgentArgs {
        model_dir: work_dir.path(),
        arch: None,
        workdir: Some(work_dir.path()),
        system_prompt: None,
        prompt: Some("Spawn a subagent to audit audit_target.txt"),
        max_turns: Some(6),
        jsonl: true,
        temp: Some(0.0),
        max_tokens: Some(128),
        greedy: true,
        thinking: false,
        no_thinking: true,
        reasoning_budget: None,
        timeout_secs: None,
        ephemeral: true,
        backend: BackendKind::default(),
        no_prerouter: true,
        yolo: true,
        slots: None,
        resume: false,
        agent_profile: None,
    };

    let report = rt.block_on(run_headless_agent_with_backend(
        &args,
        scripted_backend,
        work_dir.path().to_path_buf(),
    ))?;

    assert_eq!(report.outcome.finish_reason, FinishReason::Stop);
    let ledger = report
        .file_ledger
        .as_ref()
        .expect("Headless agent must expose shared FileAccessLedger");
    let events = ledger.entries();
    assert!(
        events.iter().any(|ev| {
            ev.path == "audit_target.txt"
                && ev.actor.kind == flm_agent::tools::fs::FileActorKind::Agent
                && ev.actor.agent_id != flm_agent::tools::fs::DEFAULT_MAIN_AGENT_ID
                && ev
                    .actor
                    .agent_role
                    .as_deref()
                    .unwrap_or("")
                    .contains("code_auditor")
        }),
        "Parent FileAccessLedger must record child subagent file_read with Subagent actor attribution; got: {events:?}"
    );

    Ok(())
}
