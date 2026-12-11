// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `TODO L72.E.6`: Interactive User Question (`qst_<hex>`) & Host Intent (`int_<hex>`)
//! Resolution Wiring Across CLI, FFI & Flutter App.
//!
//! Verifies that:
//! 1. `AsyncExecutionContext::register_open_question` registers a `qst_<hex>` handle, populates
//!    `AgentActivitySnapshot.open_questions`, and parks the turn waiting on `AsyncHandle::Question(qst_id)`.
//! 2. `AsyncExecutionContext::answer_open_question` deposits `AgentInboxMessage::UserQuestionResolved`
//!    into the `RunInboxSlot`, clears `open_questions`, and immediately wakes the parked turn.
//! 3. `AsyncExecutionContext::register_host_intent` registers an `int_<hex>` handle, populates
//!    `AgentActivitySnapshot.pending_intents`, and parks the turn waiting on `AsyncHandle::Intent(int_id)`.
//! 4. `AsyncExecutionContext::resolve_host_intent` deposits `AgentInboxMessage::IntentResultReceived`
//!    into the `RunInboxSlot`, clears `pending_intents`, and immediately wakes the parked turn.
#![cfg(test)]

use std::time::Duration;

use flm_agent::{AgentInboxMessage, AsyncHandle, delivery_guard::AsyncExecutionContext};

#[tokio::test]
async fn test_question_and_intent_parking_and_instant_wakeup() {
    let ctx = AsyncExecutionContext::new("run_qst_int_test");

    // 1. Register an interactive user question (`qst_<hex>`) and park the turn
    let qid = ctx.register_open_question(
        "Which quantization format should be used for the 35B MoE export?",
        vec![
            "Q4_K_M (Recommended)".to_owned(),
            "IQ4_XS (Compact)".to_owned(),
            "Q8_0 (Lossless router)".to_owned(),
        ],
        false,
        Some("Exporting checkpoint to local SSD requires target format selection.".to_owned()),
        true,
        1_000,
    );
    assert!(qid.as_str().starts_with("qst_"));

    let snap_q = ctx.activity_snapshot();
    assert_eq!(snap_q.open_questions.len(), 1);
    assert_eq!(snap_q.open_questions[0].question_id, qid);
    assert_eq!(snap_q.open_questions[0].options.len(), 3);
    assert!(
        snap_q
            .parked
            .as_ref()
            .is_some_and(|p| p.awaited_handles.contains(&AsyncHandle::Question(qid))),
        "turn must be parked awaiting AsyncHandle::Question(qid)"
    );
    assert!(ctx.inbox.is_run_idle_awaiting(&ctx.run_id));

    // Answer the question from UI/CLI while a background task awaits instant wakeup on `RunInboxSlot`
    let inbox_for_wait = ctx.inbox.clone();
    let run_id_for_wait = ctx.run_id.clone();
    let waiter = tokio::spawn(async move {
        tokio::time::timeout(
            Duration::from_millis(500),
            inbox_for_wait.await_next_wakeup(&run_id_for_wait, "turn_01", 1_055),
        )
        .await
    });

    tokio::task::yield_now().await;

    let _msg_id = ctx
        .answer_open_question(
            qid,
            vec!["Q4_K_M (Recommended)".to_owned()],
            Some("Use Q8_0 for router gate tensors".to_owned()),
            false,
            1_050,
        )
        .expect("answer open question");

    let drained = waiter
        .await
        .expect("join waiter")
        .expect("must wake within 500ms upon answer_open_question");
    assert_eq!(drained.len(), 1);

    let snap_after_q = ctx.activity_snapshot();
    assert!(
        snap_after_q.open_questions.is_empty(),
        "open_questions must be empty after answer_open_question"
    );
    assert!(
        snap_after_q.parked.is_none(),
        "parked turn must be cleared once qst_<hex> wakes the turn"
    );

    match &drained[0] {
        AgentInboxMessage::UserQuestionResolved {
            question_id,
            selected_options,
            write_in_text,
            skipped,
        } => {
            assert_eq!(question_id, &qid);
            assert_eq!(selected_options, &vec!["Q4_K_M (Recommended)".to_owned()]);
            assert_eq!(
                write_in_text.as_deref(),
                Some("Use Q8_0 for router gate tensors")
            );
            assert!(!skipped);
        }
        other => panic!("expected UserQuestionResolved, got {other:?}"),
    }

    // 2. Register a host intent (`int_<hex>`) and park the turn
    let int_id = ctx.register_host_intent(
        "oauth_callback",
        "flm://auth/callback?provider=huggingface",
        true,
        2_000,
    );
    assert!(int_id.as_str().starts_with("int_"));

    let snap_int = ctx.activity_snapshot();
    assert_eq!(snap_int.pending_intents.len(), 1);
    assert_eq!(snap_int.pending_intents[0].intent_id, int_id);
    assert!(
        snap_int
            .parked
            .as_ref()
            .is_some_and(|p| p.awaited_handles.contains(&AsyncHandle::Intent(int_id))),
        "turn must be parked awaiting AsyncHandle::Intent(int_id)"
    );

    let inbox_for_int_wait = ctx.inbox.clone();
    let run_id_for_int_wait = ctx.run_id.clone();
    let int_waiter = tokio::spawn(async move {
        tokio::time::timeout(
            Duration::from_millis(500),
            inbox_for_int_wait.await_next_wakeup(&run_id_for_int_wait, "turn_02", 2_045),
        )
        .await
    });

    tokio::task::yield_now().await;

    let _int_msg_id = ctx
        .resolve_host_intent(
            int_id,
            "AndroidCustomTabs",
            r#"{"status":"authorized","token_scope":"read_models"}"#,
            false,
            2_040,
        )
        .expect("resolve host intent");

    let drained_int = int_waiter
        .await
        .expect("join intent waiter")
        .expect("must wake within 500ms upon resolve_host_intent");
    assert_eq!(drained_int.len(), 1);

    let snap_after_int = ctx.activity_snapshot();
    assert!(snap_after_int.pending_intents.is_empty());
    assert!(snap_after_int.parked.is_none());

    match &drained_int[0] {
        AgentInboxMessage::IntentResultReceived {
            intent_id,
            resolved_handler,
            result_payload,
            cancelled,
        } => {
            assert_eq!(intent_id, &int_id);
            assert_eq!(resolved_handler, "AndroidCustomTabs");
            assert!(result_payload.contains("read_models"));
            assert!(!cancelled);
        }
        other => panic!("expected IntentResultReceived, got {other:?}"),
    }
}
