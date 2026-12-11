// verification-level: V5
#![forbid(unsafe_code)]
//! Wave R3-B Gate R verification suite for `flm-serve`:
//! - `[P0-3]`: `PUT /v1/flm/session` rejects cross-tenant `<prefix>__` / `<prefix>:` squatting (`403`),
//!   pre-existing unowned or other-tenant `ChatApp` conversation squatting (`403`), and nonexistent
//!   random IDs (`404`, zero bloat in `conversation_owners`), while capping `conversation_owners`
//!   and persisting asynchronously.
//! - `[P1-2]`: `POST /v1/flm/slash` enforces `verify_conversation_owned_by_tenant` (`403 Forbidden`)
//!   before executing `app.execute_slash_command`.
//! - `[P2-1]`: `ReplayStreamSlot::cancel()` immediately clears its buffered SSE ring (`0` retained bytes).
#![cfg(test)]

use std::{
    sync::{Arc, atomic::AtomicBool},
    time::Duration,
};

use flm_chat::{ChatApp, ChatConfig, ConversationId, PresetId, SessionState};
use flm_serve::{
    NamedApiKey, ServeConfig,
    api::replay_hub::StreamReplayHub,
    state::{AppState, TrajectoryStoreAttachment},
};
use flm_testkit::MockBackend;
use reqwest::StatusCode;
use serde_json::json;

const ALICE_KEY: &str = "flm_sk_r3b_alice_111111";
const BOB_KEY: &str = "flm_sk_r3b_bob_222222";

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gate_r_p0_3_and_p1_2_cross_tenant_session_squatting_bloat_and_slash_commands_are_blocked()
{
    let tmp = tempfile::tempdir().expect("tempdir");
    let chat_app = Arc::new(
        ChatApp::open(
            ChatConfig::new(tmp.path().to_path_buf()),
            Arc::new(flm_agent::MockScriptBackend::new(Vec::new())),
        )
        .await
        .expect("open ChatApp"),
    );

    // Pre-existing unowned conversation AND Alice-owned conversation in ChatApp:
    let conv_unowned = chat_app
        .create(PresetId::assistant())
        .await
        .expect("create conv_unowned");
    let conv_alice = chat_app
        .create(PresetId::assistant())
        .await
        .expect("create conv_alice");
    let mut alice_tree = chat_app
        .get_conversation(&conv_alice)
        .await
        .expect("get conv_alice");
    let msg_id = alice_tree
        .append_user_message("Alice confidential design doc".to_owned(), Vec::new())
        .expect("append alice msg");
    assert_ne!(msg_id.as_str(), "");
    chat_app
        .save_conversation(&conv_alice, alice_tree)
        .await
        .expect("save conv_alice");

    let cfg = ServeConfig {
        named_api_keys: vec![
            NamedApiKey::new("alice", ALICE_KEY).expect("alice key"),
            NamedApiKey::new("bob", BOB_KEY).expect("bob key"),
        ],
        ..ServeConfig::default()
    };
    let backend = Arc::new(MockBackend::new("r3b-mock"));
    let mut state = AppState::new(backend, cfg);
    state.trajectory_store = TrajectoryStoreAttachment::Attached(Arc::clone(&chat_app));
    let state = Arc::new(state);

    // Bind `conv_alice` to `"alice"` (server-created ownership).
    flm_serve::api::trajectory::claim_conversation_for_tenant(&state, conv_alice.as_str(), "alice")
        .await
        .expect("bind conv_alice to alice");

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    let router = flm_serve::router::build_router(Arc::clone(&state));
    let srv = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, router).await {
            tracing::debug!(error = %err, "server exited");
        }
    });

    let client = reqwest::Client::new();

    // 1. [P0-3](a): Bob tries to squat on `"alice__secret"` and `"alice:secret"` via PUT /v1/flm/session -> 403 Forbidden!
    for spoofed_id in ["alice__secret", "alice:secret"] {
        let spoof_session = SessionState {
            active_conversation_id: Some(ConversationId::new(spoofed_id)),
            ..SessionState::default()
        };
        let resp = client
            .put(format!("http://{addr}/v1/flm/session"))
            .bearer_auth(BOB_KEY)
            .json(&spoof_session)
            .send()
            .await
            .expect("PUT spoofed prefix session");
        assert_eq!(
            resp.status(),
            StatusCode::FORBIDDEN,
            "Bob must get 403 Forbidden when squatting on `{spoofed_id}`"
        );
    }

    // 2. [P0-3](b): Bob tries to claim pre-existing unowned `conv_unowned` OR Alice's `conv_alice` -> 403/404!
    for target_conv in [&conv_unowned, &conv_alice] {
        let squat_session = SessionState {
            active_conversation_id: Some(target_conv.clone()),
            ..SessionState::default()
        };
        let resp = client
            .put(format!("http://{addr}/v1/flm/session"))
            .bearer_auth(BOB_KEY)
            .json(&squat_session)
            .send()
            .await
            .expect("PUT squat session");
        assert!(
            matches!(resp.status(), StatusCode::FORBIDDEN | StatusCode::NOT_FOUND),
            "Bob must NEVER claim pre-existing unowned or Alice-owned conversation `{}`, got {}",
            target_conv.as_str(),
            resp.status()
        );
    }

    // 3. [P0-3](b): Bob tries to bloat `conversation_owners` with nonexistent random IDs -> 404 Not Found!
    let bloat_session = SessionState {
        active_conversation_id: Some(ConversationId::new("conv_random_nonexistent_bloat_999")),
        ..SessionState::default()
    };
    let bloat_resp = client
        .put(format!("http://{addr}/v1/flm/session"))
        .bearer_auth(BOB_KEY)
        .json(&bloat_session)
        .send()
        .await
        .expect("PUT nonexistent session");
    assert!(
        matches!(
            bloat_resp.status(),
            StatusCode::NOT_FOUND | StatusCode::FORBIDDEN
        ),
        "Nonexistent unprefixed conversation_id must be rejected with 404/403, got {}",
        bloat_resp.status()
    );

    // Alice CAN still save her own owned `conv_alice` and Bob CAN save his own `<bob>__...` scoped session!
    let alice_ok = client
        .put(format!("http://{addr}/v1/flm/session"))
        .bearer_auth(ALICE_KEY)
        .json(&SessionState {
            active_conversation_id: Some(conv_alice.clone()),
            composer_draft: "Alice draft".to_owned(),
            ..SessionState::default()
        })
        .send()
        .await
        .expect("PUT alice session");
    assert_eq!(alice_ok.status(), StatusCode::NO_CONTENT);

    let bob_ok = client
        .put(format!("http://{addr}/v1/flm/session"))
        .bearer_auth(BOB_KEY)
        .json(&SessionState {
            active_conversation_id: Some(ConversationId::new("bob__workspace_1")),
            composer_draft: "Bob draft".to_owned(),
            ..SessionState::default()
        })
        .send()
        .await
        .expect("PUT bob own prefixed session");
    assert_eq!(bob_ok.status(), StatusCode::NO_CONTENT);

    // 4. [P1-2]: Bob targets Alice's `conv_alice` via `POST /v1/flm/slash` (`/clear`) -> 403 Forbidden!
    let slash_attack = client
        .post(format!("http://{addr}/v1/flm/slash"))
        .bearer_auth(BOB_KEY)
        .json(&json!({
            "conversation_id": conv_alice.as_str(),
            "command": "/clear"
        }))
        .send()
        .await
        .expect("POST /v1/flm/slash cross-tenant");
    assert_eq!(
        slash_attack.status(),
        StatusCode::FORBIDDEN,
        "POST /v1/flm/slash must reject cross-tenant conversation_id with 403 Forbidden!"
    );

    // Verify Alice's conversation messages were NOT wiped by Bob's `/clear`!
    let alice_tree_after = chat_app
        .get_conversation(&conv_alice)
        .await
        .expect("load conv_alice after blocked slash");
    assert_eq!(
        alice_tree_after.active_messages().len(),
        1,
        "Alice's messages must remain untouched after Bob's blocked /clear"
    );

    // Alice CAN execute `/status` on her own `conv_alice`!
    let alice_slash = client
        .post(format!("http://{addr}/v1/flm/slash"))
        .bearer_auth(ALICE_KEY)
        .json(&json!({
            "conversation_id": conv_alice.as_str(),
            "command": "/status"
        }))
        .send()
        .await
        .expect("POST /v1/flm/slash alice own");
    assert_eq!(alice_slash.status(), StatusCode::OK);

    // Verify zero bloat in `conversation_owners` from Bob's rejected nonexistent ID!
    assert_eq!(
        flm_serve::api::trajectory::tracked_conversation_owner_count(state.state_id()),
        1,
        "Rejected nonexistent/spoofed session IDs must NOT bloat conversation_owners"
    );

    // 5. [P0-3](c): Verify `conversation_owners` enforces `MAX_TRACKED_CONVERSATION_OWNERS (4_096)` cap!
    for idx in 0..(flm_serve::api::trajectory::MAX_TRACKED_CONVERSATION_OWNERS + 16) {
        flm_serve::api::trajectory::claim_conversation_for_tenant(
            &state,
            &format!("conv_bounded_{idx}"),
            "alice",
        )
        .await
        .expect("claim bounded alice conv");
    }
    assert_eq!(
        flm_serve::api::trajectory::tracked_conversation_owner_count(state.state_id()),
        flm_serve::api::trajectory::MAX_TRACKED_CONVERSATION_OWNERS,
        "conversation_owners must strictly enforce MAX_TRACKED_CONVERSATION_OWNERS cap"
    );

    srv.abort();
}

#[test]
fn gate_r_p2_1_replay_stream_slot_cancel_immediately_frees_buffered_ring_bytes() {
    let hub = StreamReplayHub::new(Duration::from_secs(90));
    let cancel_token = Arc::new(AtomicBool::new(false));
    let (slot, _sub) = hub.register_cursor_stream_scoped(
        "cmpl_cancel_free_test",
        None,
        Some(1),
        Some("alice"),
        cancel_token,
    );

    let chunk_payload = "x".repeat(64 * 1024);
    for _ in 0..8 {
        assert!(slot.append_event(None, chunk_payload.as_str()));
    }
    assert!(
        hub.total_buffered_bytes() >= 512 * 1024,
        "expected >= 512 KiB buffered before cancel, got {}",
        hub.total_buffered_bytes()
    );

    let generated = slot.cancel();
    assert_eq!(generated, 0);
    assert_eq!(
        hub.total_buffered_bytes(),
        0,
        "ReplayStreamSlot::cancel() must immediately free all buffered chunks from hub_total_bytes"
    );
    assert!(
        slot.retained_events_snapshot().is_empty(),
        "ReplayStreamSlot::cancel() must clear the slot's ring immediately"
    );
}
