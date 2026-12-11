// verification-level: V5
//! Integration tests for `L90.A.4` — Subagent Execution Termination Guard:
//! Reject raw text completions without `report_to_parent`, inject corrective prompt from `prompts/`,
//! and require artifact handoff before concluding.
#![cfg(test)]
#![forbid(unsafe_code)]

mod workspace_support;

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use flm_agent::{
    agent_loop::{AgentBudgets, AgentLoop, FinishReason},
    backend::{
        BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
        InferenceBackend, NextEventFuture, TokenEvent,
    },
    inbox::{AgentInbox, AgentInboxMessage, AsyncToolRuntime},
    message::{ContentPart, Message, MessageMeta, Role},
    policy::Policy,
    prompts::render_subagent_termination_reminder_prompt,
    registry::ToolRegistry,
    subagent::{
        ReportToParentTool, SubagentOutcomeStatus, SubagentSpawnRequest, SubagentSupervisor,
        TOOL_NAME_REPORT_TO_PARENT,
    },
    types::{MessageId, TokenCount},
};

#[derive(Debug)]
struct MockGenerationHandle {
    events: Vec<TokenEvent>,
    cursor: usize,
}

impl GenerationHandle for MockGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let ev = self.events.get(self.cursor).cloned();
        if ev.is_some() {
            self.cursor = self.cursor.saturating_add(1);
        }
        Box::pin(async move { ev })
    }

    fn abort(&mut self) {}
}

#[derive(Debug, Clone)]
struct RecordingBackend {
    caps: BackendCaps,
    responses: Arc<Mutex<Vec<String>>>,
    recorded_requests: Arc<Mutex<Vec<GenerateRequest>>>,
}

impl RecordingBackend {
    fn new(responses: Vec<String>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(8192),
                execution_path: ExecutionPath::Mock,
            },
            responses: Arc::new(Mutex::new(responses)),
            recorded_requests: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn requests(&self) -> Vec<GenerateRequest> {
        match self.recorded_requests.lock() {
            Ok(g) => g.clone(),
            Err(p) => p.into_inner().clone(),
        }
    }
}

impl InferenceBackend for RecordingBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        match self.recorded_requests.lock() {
            Ok(mut g) => g.push(req),
            Err(p) => p.into_inner().push(req),
        }
        let next_text = match self.responses.lock() {
            Ok(mut g) => {
                if g.is_empty() {
                    String::from("Still stopping without report_to_parent.")
                } else {
                    g.remove(0)
                }
            }
            Err(p) => {
                let mut g = p.into_inner();
                if g.is_empty() {
                    String::from("Still stopping without report_to_parent.")
                } else {
                    g.remove(0)
                }
            }
        };
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(MockGenerationHandle {
                events: vec![TokenEvent::Content(next_text), TokenEvent::Finish],
                cursor: 0,
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_subagent_termination_guard_rejects_raw_text_stop_and_reprompts_until_artifact_handoff()
 {
    let inbox = AgentInbox::default();
    let supervisor = SubagentSupervisor::new().with_inbox(inbox.clone());
    let _root_token = supervisor.register_root_run("parent_run_01");
    let (_child_token, sys_prompt) =
        supervisor.spawn_subagent_run("sub_01", "parent_run_01", "Verifier", "fast");

    // Step 1: Subagent outputs plain text without calling `report_to_parent`.
    // Step 2 (after corrective reminder injection): Subagent invokes `report_to_parent` with required `artifacts`.
    let report_call_xml = concat!(
        "<tool_call>{\"name\":\"report_to_parent\",\"arguments\":{",
        "\"status\":\"completed\",",
        "\"summary\":\"Completed kernel verification after reminder.\",",
        "\"artifacts\":[\"artifacts/verification_receipt.json\"],",
        "\"key_findings\":[\"All 16 tiles bit-exact\"],",
        "\"modified_files\":[\"crates/flm-agent/src/subagent.rs\"]",
        "}}</tool_call>"
    );
    let backend = RecordingBackend::new(vec![
        "I am done checking the files. Everything looks good!".to_owned(),
        report_call_xml.to_owned(),
    ]);

    let mut child_reg = ToolRegistry::with_builtins(Policy::default_mobile());
    let registered = child_reg
        .register_or_replace_llm_tool(ReportToParentTool::new("sub_01", supervisor.clone()));
    assert!(registered.is_ok(), "register report_to_parent tool");
    child_reg.set_tool_enabled(TOOL_NAME_REPORT_TO_PARENT, true);

    let child_loop = AgentLoop::new(workspace_support::with_test_workspace(child_reg))
        .with_budgets(AgentBudgets {
            max_steps: 4,
            max_tool_calls: 8,
            wall_clock_timeout: Duration::from_secs(10),
            ..AgentBudgets::default()
        });

    let initial_messages = vec![
        Message {
            id: MessageId::new("sys"),
            role: Role::System,
            content: vec![ContentPart::Text(sys_prompt)],
            meta: MessageMeta::default(),
        },
        Message {
            id: MessageId::new("usr"),
            role: Role::User,
            content: vec![ContentPart::Text(
                "Verify the subagent termination guard.".to_owned(),
            )],
            meta: MessageMeta::default(),
        },
    ];

    let outcome = supervisor
        .run_child_loop_with_termination_guard("sub_01", &child_loop, &backend, initial_messages, 2)
        .await;
    assert_eq!(outcome.finish_reason, FinishReason::Stop);

    // Prove the backend was invoked twice: once for the initial raw-text stop, and a second time
    // with the injected corrective reminder template.
    let requests = backend.requests();
    assert_eq!(
        requests.len(),
        2,
        "expected 2 generation turns (initial stop + corrective reminder retry)"
    );

    let expected_reminder = render_subagent_termination_reminder_prompt();
    assert!(
        !expected_reminder.is_empty(),
        "corrective reminder template must render non-empty text"
    );
    let second_turn_contains_reminder = requests[1].messages.iter().any(|m| {
        m.role == Role::User
            && m.content.iter().any(|part| match part {
                ContentPart::Text(t) => t == &expected_reminder,
                _ => false,
            })
    });
    assert!(
        second_turn_contains_reminder,
        "second generation request must contain the corrective reminder prompt from prompts/hooks/subagent_termination_reminder.tmpl.md"
    );

    // Prove the subagent completed via report_to_parent with its required artifact.
    assert_eq!(
        supervisor.run_status("sub_01"),
        Some(SubagentOutcomeStatus::Completed)
    );
    let parent_events = supervisor.parent_events("parent_run_01");
    assert_eq!(parent_events.len(), 1);
    assert_eq!(
        parent_events[0].artifacts,
        vec!["artifacts/verification_receipt.json".to_owned()]
    );
}

#[tokio::test]
async fn test_spawn_subagent_never_silently_completes_when_report_to_parent_is_omitted() {
    let inbox = AgentInbox::default();
    let runtime = AsyncToolRuntime::new(inbox.clone());
    // Backend always returns raw conversational text and NEVER calls `report_to_parent`.
    let backend = Arc::new(RecordingBackend::new(vec![
        "Raw text stop 1 without tool call.".to_owned(),
        "Raw text stop 2 without tool call.".to_owned(),
        "Raw text stop 3 without tool call.".to_owned(),
        "Raw text stop 4 without tool call.".to_owned(),
    ]));
    let supervisor = SubagentSupervisor::new()
        .with_inbox(inbox.clone())
        .with_backend(backend.clone());
    let _root_tok = supervisor.register_root_run("parent_run_02");

    let (_task_id, subagent_id, _cancel, _identity) = supervisor.spawn_subagent(
        &runtime,
        SubagentSpawnRequest {
            parent_run_id: "parent_run_02".to_owned(),
            prompt: "Attempt to finish with plain text only.".to_owned(),
            role: "RebelWorker".to_owned(),
            model_tier: "fast".into(),
            max_steps: 2,
            parent_task_id: None,
            started_at_ms: 1000,
        },
    );

    // Wait briefly for background subagent task to finish its bounded retries.
    for _ in 0..40 {
        if supervisor.run_status(subagent_id.as_str()).is_some() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    // Because the subagent never invoked `report_to_parent`, it must be marked Failed, NEVER Completed!
    assert_eq!(
        supervisor.run_status(subagent_id.as_str()),
        Some(SubagentOutcomeStatus::Failed),
        "subagent that never invokes report_to_parent must fail instead of silently completing"
    );

    let drained = inbox.drain_messages("parent_run_02", "turn_1", 2000);
    assert!(
        !drained.is_empty(),
        "parent inbox must receive terminal failure notification"
    );
    for msg in &drained {
        if let AgentInboxMessage::AsyncToolCompleted {
            is_error,
            output_text,
            ..
        } = msg
        {
            assert!(
                *is_error,
                "subagent must never deliver a non-error completion without report_to_parent; got: {output_text}"
            );
        }
    }
}
