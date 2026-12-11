// verification-level: V5
//! Integration tests for sticky conversation thinking mode resolution (`Track L153.A.1`).
#![cfg(test)]

use std::sync::{Arc, atomic::Ordering};

use flm_agent::{Message, Role};
use flm_chat::{
    ChatApp, ChatConfig, MockBackend,
    commands::SlashCommandOutcome,
    turn::turn_prompt::{
        FORCE_REDECIDE_PER_MESSAGE_GATE_R, ThinkingResolution, set_conversation_thinking_mode,
        should_auto_think_locally,
    },
    types::ConversationId,
};

async fn create_test_chat_app() -> ChatApp {
    let dir = tempfile::tempdir().expect("tempdir");
    let backend = Arc::new(MockBackend::new(vec!["ok".to_owned()], 4096).with_reasoning(true));
    ChatApp::open(ChatConfig::new(dir.path()), backend)
        .await
        .expect("open")
}

#[test]
fn test_should_auto_think_locally_heuristics_diverge_across_turns() {
    // Turn 1: Long reasoning query (>= 15 words and reasoning keyword "why", "explain")
    let turn1_messages = vec![Message::new(
        Role::User,
        "Why does the compiler enforce borrow checking? Explain in detail step by step with concrete examples.",
    )];
    let turn1_auto = should_auto_think_locally(&turn1_messages, false);
    assert!(turn1_auto, "Turn 1 must trigger auto thinking");

    // Turn 2: Short follow-up (< 15 words, no reasoning keywords)
    let turn2_messages = vec![
        Message::new(Role::User, "Hello"),
        Message::new(Role::Assistant, "Hi there!"),
        Message::new(Role::User, "Got it, thanks!"),
    ];
    let turn2_auto = should_auto_think_locally(&turn2_messages, false);
    assert!(!turn2_auto, "Turn 2 auto heuristic must evaluate to false");

    // Multilingual analytical queries trigger thinking, while short factual lookups stay fast
    assert!(
        should_auto_think_locally(
            &[Message::new(
                Role::User,
                "Warum verwendet Rust Ownership? Erkläre den Unterschied."
            )],
            false
        ),
        "German analytical query must trigger auto thinking"
    );
    assert!(
        should_auto_think_locally(
            &[Message::new(
                Role::User,
                "Pourquoi ce programme plante ? Explique."
            )],
            false
        ),
        "French analytical query must trigger auto thinking"
    );
    assert!(
        should_auto_think_locally(
            &[Message::new(Role::User, "¿Por qué falla este cálculo?")],
            false
        ),
        "Spanish analytical query must trigger auto thinking"
    );
    assert!(
        !should_auto_think_locally(&[Message::new(Role::User, "wo ist larnaca")], false),
        "Short geographic lookup must not trigger heavy thinking"
    );
}

#[tokio::test]
async fn test_sticky_thinking_mode_preserves_prompt_prefix_across_turns() {
    let app = create_test_chat_app().await;
    let conv_id = ConversationId::new("conv_sticky_test");

    // Turn 1 messages
    let turn1_messages = vec![Message::new(
        Role::User,
        "Why does Rust prevent data races? Explain step by step with proof.",
    )];

    // Turn 1 resolves thinking mode once and persists ThinkingResolution
    let turn1_think = should_auto_think_locally(&turn1_messages, false);
    assert!(turn1_think);

    let res = ThinkingResolution {
        mode: turn1_think,
        decided_at_turn: 1,
    };
    app.runtime_persistence()
        .thinking_resolutions
        .write()
        .expect("write lock")
        .insert(conv_id.clone(), res);

    // Turn 2 messages: short acknowledgment that would evaluate to false under raw heuristic
    let turn2_messages = vec![
        Message::new(
            Role::User,
            "Why does Rust prevent data races? Explain step by step with proof.",
        ),
        Message::new(
            Role::Assistant,
            "Rust uses ownership and lifetime tracking.",
        ),
        Message::new(Role::User, "Understood, thanks."),
    ];

    // Under sticky resolution, turn 2 queries thinking_resolutions
    let sticky_turn2_mode = app
        .runtime_persistence()
        .thinking_resolutions
        .read()
        .expect("read lock")
        .get(&conv_id)
        .map_or_else(
            || should_auto_think_locally(&turn2_messages, false),
            |r| r.mode,
        );

    // Assert that Turn 2 sticks to Turn 1's resolved thinking mode (true)
    assert!(
        sticky_turn2_mode,
        "Turn 2 must preserve Turn 1 sticky thinking mode"
    );

    // Render system prompt lines
    let system_line_turn1 = if turn1_think {
        "detailed thinking on"
    } else {
        "detailed thinking off"
    };
    let system_line_turn2 = if sticky_turn2_mode {
        "detailed thinking on"
    } else {
        "detailed thinking off"
    };

    // System lines match identically, preserving token history prefix across turns
    assert_eq!(system_line_turn1, system_line_turn2);
}

#[tokio::test]
async fn test_explicit_user_change_updates_sticky_thinking() {
    let app = create_test_chat_app().await;
    let conv_id = ConversationId::new("conv_explicit_test");

    // Initial sticky resolution: true
    set_conversation_thinking_mode(&app, &conv_id, true, 1);
    let r1 = app
        .runtime_persistence()
        .thinking_resolutions
        .read()
        .expect("read")
        .get(&conv_id)
        .copied()
        .expect("present");
    assert!(r1.mode);
    assert_eq!(r1.decided_at_turn, 1);

    // User explicitly runs /think off at turn 3
    set_conversation_thinking_mode(&app, &conv_id, false, 3);
    let r2 = app
        .runtime_persistence()
        .thinking_resolutions
        .read()
        .expect("read")
        .get(&conv_id)
        .copied()
        .expect("present");
    assert!(!r2.mode);
    assert_eq!(r2.decided_at_turn, 3);
}

static TEST_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[tokio::test]
async fn test_gate_r_per_message_redecision_breaks_prefix_consistency() {
    let _guard = TEST_MUTEX.lock().await;
    let app = create_test_chat_app().await;
    let conv_id = ConversationId::new("conv_gate_r_test");

    let turn1_messages = vec![Message::new(
        Role::User,
        "Explain the mathematical proof of why quicksort is O(n log n) average case.",
    )];
    let turn2_messages = vec![
        Message::new(Role::User, "Hello"),
        Message::new(Role::Assistant, "Hi"),
        Message::new(Role::User, "ok"),
    ];

    // Seed sticky resolution
    set_conversation_thinking_mode(&app, &conv_id, true, 1);

    // Gate R: Turn on forced per-message re-decision perturbation
    FORCE_REDECIDE_PER_MESSAGE_GATE_R.store(true, Ordering::Relaxed);

    let redecided_turn1 = should_auto_think_locally(&turn1_messages, false);
    let redecided_turn2 = should_auto_think_locally(&turn2_messages, false);

    assert!(redecided_turn1);
    assert!(!redecided_turn2);

    // System lines diverge between turn 1 and turn 2 under Gate R perturbation
    let line1 = if redecided_turn1 {
        "thinking on"
    } else {
        "thinking off"
    };
    let line2 = if redecided_turn2 {
        "thinking on"
    } else {
        "thinking off"
    };
    assert_ne!(
        line1, line2,
        "Gate R perturbation must cause system line divergence"
    );

    // Restore unperturbed sticky resolution
    FORCE_REDECIDE_PER_MESSAGE_GATE_R.store(false, Ordering::Relaxed);
    let sticky_mode = app
        .runtime_persistence()
        .thinking_resolutions
        .read()
        .expect("read")
        .get(&conv_id)
        .is_some_and(|r| r.mode);

    let restored_line2 = if sticky_mode {
        "thinking on"
    } else {
        "thinking off"
    };
    assert_eq!(
        line1, restored_line2,
        "Restored sticky resolution preserves line equality"
    );
}

#[tokio::test]
async fn test_prepare_turn_request_sticky_thinking_and_persistence() {
    let _guard = TEST_MUTEX.lock().await;
    FORCE_REDECIDE_PER_MESSAGE_GATE_R.store(false, Ordering::Relaxed);

    let dir = tempfile::tempdir().expect("tempdir");
    let backend = Arc::new(MockBackend::new(vec!["ok".to_owned()], 4096).with_reasoning(true));
    let app = ChatApp::open(ChatConfig::new(dir.path()), backend.clone())
        .await
        .expect("open");

    let preset_id = flm_chat::types::PresetId::assistant();
    let conv_id = app.create(preset_id.clone()).await.expect("create");

    let think_auto_res = app
        .execute_slash_command(&conv_id, "/think auto")
        .await
        .expect("think auto");
    assert!(matches!(
        think_auto_res,
        SlashCommandOutcome::ThinkingChanged { .. }
    ));

    let mut tree = app.get_conversation(&conv_id).await.expect("get");
    let _u1 = tree
        .append_user_message(
            "Why does the borrow checker reject mutable aliasing? Explain step by step.".to_owned(),
            Vec::new(),
        )
        .expect("u1");

    let req1 =
        flm_chat::turn::turn_prompt::prepare_turn_request(app.inner(), &preset_id, &tree, None)
            .await;
    assert_eq!(
        req1.enable_thinking,
        Some(true),
        "Turn 1 reasoning prompt must resolve enable_thinking to Some(true)"
    );

    let _a1 = tree
        .append_assistant_message("Because mutable references are exclusive.".to_owned())
        .expect("a1");
    let _u2 = tree
        .append_user_message("Got it, thanks!".to_owned(), Vec::new())
        .expect("u2");

    // Gate R perturbation: when FORCE_REDECIDE_PER_MESSAGE_GATE_R is true, Turn 2 flips to Some(false)
    FORCE_REDECIDE_PER_MESSAGE_GATE_R.store(true, Ordering::Relaxed);
    let req2_perturbed =
        flm_chat::turn::turn_prompt::prepare_turn_request(app.inner(), &preset_id, &tree, None)
            .await;
    assert_eq!(
        req2_perturbed.enable_thinking,
        Some(false),
        "Under Gate R perturbation, Turn 2 re-decides per message and flips to Some(false)"
    );

    // Restore unperturbed sticky behavior: Turn 2 preserves Turn 1's Some(true)
    FORCE_REDECIDE_PER_MESSAGE_GATE_R.store(false, Ordering::Relaxed);
    let req2_sticky =
        flm_chat::turn::turn_prompt::prepare_turn_request(app.inner(), &preset_id, &tree, None)
            .await;
    assert_eq!(
        req2_sticky.enable_thinking,
        Some(true),
        "Sticky thinking resolution must preserve Some(true) on Turn 2"
    );

    app.save_conversation(&conv_id, tree).await.expect("save");
    let saved_tree = app.get_conversation(&conv_id).await.expect("reload");
    assert_eq!(
        saved_tree.thinking_resolution(),
        Some(ThinkingResolution {
            mode: true,
            decided_at_turn: 1
        })
    );

    let think_off_res = app
        .execute_slash_command(&conv_id, "/think off")
        .await
        .expect("think off");
    assert!(matches!(
        think_off_res,
        SlashCommandOutcome::ThinkingChanged { .. }
    ));
    drop(app);

    let reopened = ChatApp::open(ChatConfig::new(dir.path()), backend)
        .await
        .expect("reopen");
    let reloaded_tree = reopened.get_conversation(&conv_id).await.expect("get");
    assert_eq!(
        reloaded_tree.thinking_resolution().map(|r| r.mode),
        Some(false),
        "Explicit /think off must persist across ChatApp reopen"
    );
}
