// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `TODO L72.E.7`: Typed Event Subscription (`evt_<hex>`) & File/Webhook Trigger Engine.
//!
//! Verifies that:
//! 1. VFS file edits (`vfs.watch:src/**/*.rs`) and device state transitions (`device.battery_low`,
//!    `device.network_online`) coalesce rapid occurrences within the `300 ms` debounce window (`COALESCE_WINDOW_MS`).
//! 2. Coalesced delivery deposits `AgentInboxMessage::EventSubscriptionTriggered` and wakes a parked
//!    session waiting on `evt_<hex>`.
//! 3. Subscriptions auto-expire immediately once `max_deliveries` is reached or `expires_at_ms` passes.
#![cfg(test)]

use flm_agent::{
    AgentInboxMessage, COALESCE_WINDOW_MS,
    delivery_guard::AsyncExecutionContext,
    subscription_engine::{TOPIC_DEVICE_BATTERY_LOW, TOPIC_DEVICE_NETWORK_ONLINE},
};

#[test]
fn test_vfs_and_device_event_subscriptions_coalesce_300ms_wake_parked_and_auto_expire() {
    let ctx = AsyncExecutionContext::new("run_evt_sub_test");

    // 1. Register a VFS file-change subscription (`vfs.watch:src/**/*.rs`) with `max_deliveries = 2`
    //    and park the session waiting on `evt_<hex>`
    let vfs_sub = ctx.subscription_engine.register_subscription(
        flm_agent::subscription_engine::SubscriptionRegistration {
            owner_run_id: ctx.run_id.clone(),
            source_topic: "vfs.watch:src/**/*.rs".to_owned(),
            filter_expr: None,
            max_deliveries: 2,
            expires_at_ms: Some(10_000),
            park_turn: true,
            now_ms: 1_000,
        },
    );
    assert!(vfs_sub.id.as_str().starts_with("evt_"));
    assert!(
        ctx.inbox.is_run_idle_awaiting(&ctx.run_id),
        "session must be parked waiting on AsyncHandle::Subscription(evt_<hex>)"
    );

    // Emit 3 rapid VFS file edits within the 300ms debounce window (at t = 1_100, 1_180, 1_250)
    // plus 1 non-matching file edit (`README.md`)
    assert_eq!(
        ctx.subscription_engine
            .notify_vfs_file_change("src/lib.rs", "write", 1_100),
        1
    );
    assert_eq!(
        ctx.subscription_engine
            .notify_vfs_file_change("src/agent_loop/mod.rs", "write", 1_180),
        1
    );
    assert_eq!(
        ctx.subscription_engine
            .notify_vfs_file_change("src/inbox.rs", "write", 1_250),
        1
    );
    assert_eq!(
        ctx.subscription_engine
            .notify_vfs_file_change("README.md", "write", 1_260),
        0,
        "non-matching file extension must be filtered out"
    );

    // Before 300ms has elapsed from the first event (1_100 + 300 = 1_400), flush_ready must hold the batch
    let early_delivered = ctx
        .subscription_engine
        .flush_ready(1_100 + COALESCE_WINDOW_MS - 1);
    assert!(
        early_delivered.is_empty(),
        "events within the 300ms debounce window must not fire prematurely"
    );
    assert!(ctx.inbox.is_run_idle_awaiting(&ctx.run_id));

    // At t = 1_100 + COALESCE_WINDOW_MS (1_400), the 3 VFS file edits coalesce into 1 delivery and wake the parked run!
    let delivered_batch_1 = ctx
        .subscription_engine
        .flush_ready(1_100 + COALESCE_WINDOW_MS);
    assert_eq!(delivered_batch_1.len(), 1);
    assert!(
        !ctx.inbox.is_run_idle_awaiting(&ctx.run_id),
        "parked session waiting on evt_<hex> must wake upon coalesced EventSubscriptionTriggered delivery"
    );

    let drained_1 = ctx.inbox.drain_messages(&ctx.run_id, "turn_vfs_1", 1_410);
    assert_eq!(drained_1.len(), 1);
    match &drained_1[0] {
        AgentInboxMessage::EventSubscriptionTriggered {
            subscription_id,
            topic,
            payload,
            ..
        } => {
            assert_eq!(subscription_id, &vfs_sub.id);
            assert_eq!(topic, "vfs.watch:src/**/*.rs");
            let parsed: serde_json::Value =
                serde_json::from_str(payload.as_str()).expect("valid coalesced JSON payload");
            assert_eq!(
                parsed
                    .get("coalesced_count")
                    .and_then(serde_json::Value::as_u64),
                Some(3),
                "all 3 rapid VFS edits within 300ms must coalesce into 1 delivery"
            );
        }
        other => panic!("expected EventSubscriptionTriggered, got {other:?}"),
    }

    // Trigger a 2nd delivery window (t = 2_000 -> 2_300), which reaches `max_deliveries = 2`
    assert_eq!(
        ctx.subscription_engine
            .notify_vfs_file_change("src/subagent.rs", "write", 2_000),
        1
    );
    let delivered_batch_2 = ctx
        .subscription_engine
        .flush_ready(2_000 + COALESCE_WINDOW_MS);
    assert_eq!(delivered_batch_2.len(), 1);
    let drained_2 = ctx.inbox.drain_messages(&ctx.run_id, "turn_vfs_2", 2_310);
    assert_eq!(drained_2.len(), 1);

    let updated_sub = ctx
        .subscription_engine
        .get_subscription(vfs_sub.id)
        .expect("subscription record exists");
    assert_eq!(updated_sub.deliveries_count, 2);
    assert!(
        !updated_sub.active,
        "subscription must auto-expire once max_deliveries (2) is reached"
    );

    // Any further VFS file edit after `max_deliveries` must not match or deliver
    assert_eq!(
        ctx.subscription_engine
            .notify_vfs_file_change("src/main.rs", "write", 3_000),
        0
    );
    assert_eq!(
        ctx.subscription_engine
            .flush_ready(3_000 + COALESCE_WINDOW_MS)
            .len(),
        0
    );

    // 2. Verify device state transitions (`device.battery_low` and `device.network_online`)
    let dev_sub = ctx.subscription_engine.register_subscription(
        flm_agent::subscription_engine::SubscriptionRegistration {
            owner_run_id: ctx.run_id.clone(),
            source_topic: TOPIC_DEVICE_BATTERY_LOW.to_owned(),
            filter_expr: Some("critical".to_owned()),
            max_deliveries: 1,
            expires_at_ms: None,
            park_turn: true,
            now_ms: 4_000,
        },
    );
    assert!(ctx.inbox.is_run_idle_awaiting(&ctx.run_id));

    // Non-matching device topic or filter must be ignored
    assert_eq!(
        ctx.subscription_engine.notify_device_transition(
            TOPIC_DEVICE_NETWORK_ONLINE,
            r#"{"state":"online"}"#,
            4_050
        ),
        0
    );
    assert_eq!(
        ctx.subscription_engine.notify_device_transition(
            TOPIC_DEVICE_BATTERY_LOW,
            r#"{"level":18,"severity":"warning"}"#,
            4_060
        ),
        0
    );

    // Matching device transition with `"critical"` filter stages and coalesces
    assert_eq!(
        ctx.subscription_engine.notify_device_transition(
            TOPIC_DEVICE_BATTERY_LOW,
            r#"{"level":5,"severity":"critical"}"#,
            4_100
        ),
        1
    );
    assert_eq!(
        ctx.subscription_engine.notify_device_transition(
            TOPIC_DEVICE_BATTERY_LOW,
            r#"{"level":4,"severity":"critical"}"#,
            4_200
        ),
        1
    );

    let dev_delivered = ctx
        .subscription_engine
        .flush_ready(4_100 + COALESCE_WINDOW_MS);
    assert_eq!(dev_delivered.len(), 1);
    assert!(!ctx.inbox.is_run_idle_awaiting(&ctx.run_id));

    let dev_rec = ctx
        .subscription_engine
        .get_subscription(dev_sub.id)
        .expect("dev subscription record");
    assert_eq!(dev_rec.deliveries_count, 1);
    assert!(
        !dev_rec.active,
        "dev_sub with max_deliveries=1 must auto-expire"
    );
}
