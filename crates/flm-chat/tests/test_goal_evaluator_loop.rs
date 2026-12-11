// verification-level: V7
#![forbid(unsafe_code)]
//! Acceptance test for `L78.D.1`: Session-Scoped Stop-Hook `/goal` Loop (`set`, `edit`, `pause`,
//! `resume`, `view`, `clear`) Driven by `prompts/hooks/goal_judge.tmpl.md`.
#![cfg(test)]

use flm_chat::{
    ActiveGoalState, GoalCommand, GoalJudgeVerdict, GoalStatus, GoalTurnEndAction,
    GoalVerdictStatus, MAX_CONSECUTIVE_NO_TOOL_GOAL_TURNS, apply_goal_command,
    evaluate_goal_at_turn_end, parse_goal_command, parse_goal_judge_verdict,
};

#[test]
fn test_goal_evaluator_loop_multi_turn_deferral_and_pause() {
    let mut session_goal: Option<ActiveGoalState> = None;

    // 1. `/goal set`
    let set_cmd = parse_goal_command("set Pass all unit tests in flm-vcs and fix warnings")
        .expect("parse set");
    let set_msg = apply_goal_command(&mut session_goal, set_cmd).expect("apply set");
    assert!(set_msg.contains("Goal set (active)"));
    let goal = session_goal.as_mut().expect("goal must be active");
    assert_eq!(goal.status, GoalStatus::Active);

    // 2. Deferral while background tasks are running in TaskOwnershipTree / AsyncToolRuntime:
    let deferred_action = evaluate_goal_at_turn_end(
        goal,
        "Turn 1: spawned background cargo test task",
        2, // 2 active background tasks
        true,
        150,
        None,
        |_prompt| panic!("judge_fn must not be called while background tasks are running"),
    )
    .expect("defer evaluation");
    assert_eq!(deferred_action, GoalTurnEndAction::DeferredAwaitingTasks);
    assert_eq!(goal.status, GoalStatus::DeferredAwaitingTasks);

    // 3. Background tasks settle (`active_background_tasks = 0`), Turn 1 evaluated -> NotYetMet:
    let turn1_action = evaluate_goal_at_turn_end(
        goal,
        "Turn 1 complete: 1 test failed in checkpoint.rs",
        0,
        true,
        250,
        None,
        |prompt| {
            assert!(
                prompt.contains("<goal>\nPass all unit tests in flm-vcs and fix warnings\n</goal>"),
                "prompt must be rendered via prompts/hooks/goal_judge.tmpl.md: {prompt}"
            );
            parse_goal_judge_verdict(
                r#"{"status": "NotYetMet", "reason": "Fix the failing assertion in checkpoint.rs and re-run cargo test."}"#,
            )
        },
    )
    .expect("turn 1 evaluation");
    assert_eq!(
        turn1_action,
        GoalTurnEndAction::ContinueNextTurn {
            feedback_prompt: "<goal_feedback>Fix the failing assertion in checkpoint.rs and re-run cargo test.</goal_feedback>".to_owned(),
            verdict: GoalJudgeVerdict {
                status: GoalVerdictStatus::NotYetMet,
                guidance_reason: "Fix the failing assertion in checkpoint.rs and re-run cargo test.".to_owned(),
            },
        }
    );
    assert_eq!(goal.turns_evaluated, 1);

    // 4. Turn 2 evaluated -> Met:
    let turn2_action = evaluate_goal_at_turn_end(
        goal,
        "Turn 2 complete: all tests passed with 0 warnings",
        0,
        true,
        300,
        None,
        |_prompt| {
            parse_goal_judge_verdict(
                r#"{"status": "Met", "reason": "All unit tests pass with zero warnings."}"#,
            )
        },
    )
    .expect("turn 2 evaluation");
    assert_eq!(
        turn2_action,
        GoalTurnEndAction::Completed {
            turns_evaluated: 2,
            token_spend: 700,
        }
    );
    assert_eq!(goal.status, GoalStatus::Completed);

    // 5. `/goal edit` & clean pause on User `Stop` (`interrupt_or_error_reason`):
    apply_goal_command(
        &mut session_goal,
        GoalCommand::Edit {
            condition: "Run benchmarks under 1 GB RSS".to_owned(),
        },
    )
    .expect("edit goal");
    apply_goal_command(&mut session_goal, GoalCommand::Resume).expect("resume goal");
    let goal = session_goal.as_mut().expect("goal active");
    let stop_action = evaluate_goal_at_turn_end(
        goal,
        "User pressed Stop",
        0,
        true,
        50,
        Some("stopped by user"),
        |_prompt| panic!("judge_fn must not be called when stopped by user"),
    )
    .expect("stop evaluation");
    assert_eq!(
        stop_action,
        GoalTurnEndAction::Paused {
            reason: "stopped by user".to_owned(),
        }
    );
    assert_eq!(
        goal.status,
        GoalStatus::Paused {
            reason: "stopped by user".to_owned()
        }
    );

    // 6. Resume and verify auto-pause after MAX_CONSECUTIVE_NO_TOOL_GOAL_TURNS (3) zero-tool turns:
    apply_goal_command(&mut session_goal, GoalCommand::Resume).expect("resume goal");
    let goal = session_goal.as_mut().expect("goal active");
    for turn_idx in 1..=MAX_CONSECUTIVE_NO_TOOL_GOAL_TURNS {
        let act = evaluate_goal_at_turn_end(
            goal,
            "No tools called this turn",
            0,
            false,
            20,
            None,
            |_prompt| {
                Ok(GoalJudgeVerdict {
                    status: GoalVerdictStatus::NotYetMet,
                    guidance_reason: "Still need tool execution".to_owned(),
                })
            },
        )
        .expect("no-tool turn eval");
        if turn_idx < MAX_CONSECUTIVE_NO_TOOL_GOAL_TURNS {
            assert!(matches!(act, GoalTurnEndAction::ContinueNextTurn { .. }));
        } else {
            assert!(matches!(act, GoalTurnEndAction::Paused { .. }));
        }
    }

    // 7. Resume and verify `GoalVerdictStatus::Impossible` halts cleanly:
    apply_goal_command(&mut session_goal, GoalCommand::Resume).expect("resume goal");
    let goal = session_goal.as_mut().expect("goal active");
    let imp_action = evaluate_goal_at_turn_end(
        goal,
        "Hardware missing required TPU device",
        0,
        true,
        40,
        None,
        |_prompt| {
            parse_goal_judge_verdict(
                r#"{"status": "Impossible", "reason": "No TPU hardware present on host."}"#,
            )
        },
    )
    .expect("impossible eval");
    assert_eq!(
        imp_action,
        GoalTurnEndAction::Halted {
            reason: "No TPU hardware present on host.".to_owned()
        }
    );
    assert_eq!(
        goal.status,
        GoalStatus::Halted {
            reason: "No TPU hardware present on host.".to_owned()
        }
    );

    // 8. `/goal view` & `/goal clear`
    let view_out = apply_goal_command(&mut session_goal, GoalCommand::View).expect("view");
    assert!(view_out.contains("Run benchmarks under 1 GB RSS"));
    apply_goal_command(&mut session_goal, GoalCommand::Clear).expect("clear");
    assert!(session_goal.is_none());
}

#[derive(Debug)]
struct GoalJudgeMockHandle {
    events: std::vec::IntoIter<flm_agent::TokenEvent>,
}

impl flm_agent::GenerationHandle for GoalJudgeMockHandle {
    fn next_event(&mut self) -> flm_agent::NextEventFuture<'_> {
        Box::pin(async move { self.events.next() })
    }

    fn abort(&mut self) {}
}

#[derive(Debug)]
struct GoalJudgeMockBackend {
    caps: flm_agent::BackendCaps,
    calls: std::sync::atomic::AtomicUsize,
}

impl GoalJudgeMockBackend {
    fn new() -> Self {
        Self {
            caps: flm_agent::BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: flm_agent::TokenCount::new(4096),
                execution_path: flm_agent::ExecutionPath::Mock,
            },
            calls: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

impl flm_agent::InferenceBackend for GoalJudgeMockBackend {
    fn caps(&self) -> &flm_agent::BackendCaps {
        &self.caps
    }

    fn generate(&self, req: flm_agent::GenerateRequest) -> flm_agent::GenerateFuture<'_> {
        let idx = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let is_judge = req
            .session_id
            .as_ref()
            .is_some_and(|s| s.as_str().ends_with("_goal_judge"));
        let text = if is_judge || idx > 0 {
            r#"{"status":"Met","guidance_reason":"All tests pass"}"#.to_owned()
        } else {
            "Executed test suite; all 12 unit tests passed.".to_owned()
        };
        let events = vec![
            flm_agent::TokenEvent::Content(text),
            flm_agent::TokenEvent::Finish,
        ];
        Box::pin(async move {
            let handle: Box<dyn flm_agent::GenerationHandle> = Box::new(GoalJudgeMockHandle {
                events: events.into_iter(),
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_chat_app_turn_evaluates_goal_with_llm_judge_and_transitions_to_completed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let backend = std::sync::Arc::new(GoalJudgeMockBackend::new());
    let app = flm_chat::ChatApp::open(flm_chat::ChatConfig::new(dir.path()), backend)
        .await
        .expect("open ChatApp");

    let conv_id = app
        .create(flm_chat::types::PresetId::assistant())
        .await
        .expect("create conv");
    app.catalogue().write().await.set_status(
        flm_chat::DEFAULT_MODEL_NAME,
        flm_chat::ModelStatus::Ready,
        None,
    );

    app.execute_slash_command(&conv_id, "/goal set Verify all unit tests pass")
        .await
        .expect("set /goal");

    let mut stream = app
        .send(
            conv_id.clone(),
            flm_chat::UserInput::text("Run the unit tests and verify they pass."),
        )
        .await
        .expect("send turn");
    while stream.next().await.is_some() {}

    let goal_status = {
        let goals = app
            .inner()
            .runtime_persistence
            .active_goals
            .read()
            .expect("read active_goals");
        goals
            .get(&conv_id)
            .expect("goal entry exists")
            .status
            .clone()
    };
    assert_eq!(
        goal_status,
        GoalStatus::Completed,
        "L83.D.2: LLM judge returning Met must transition goal_state.status to GoalStatus::Completed"
    );

    let queue = app.get_queue(&conv_id).await;
    assert_eq!(
        queue.len(),
        0,
        "0 extra continuation turns must be queued when GoalStatus::Completed is reached"
    );
}
