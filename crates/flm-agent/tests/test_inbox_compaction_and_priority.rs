// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `L72.B.9`: Semantic Inbox Compaction (Terminal-Supersedes-Milestone
//! & Burst Coalescing) + `#[repr(u8)] InboxPriorityTier` Drain Ordering.
#![cfg(test)]

use flm_agent::{
    AsyncExecutionContext, InboxPriorityTier, SteerMode,
    durable::{AsyncHandle, AsyncTaskId, SubscriptionId},
    inbox::AgentInboxMessage,
};

#[test]
fn test_semantic_inbox_compaction_drops_stale_milestones_coalesces_30_triggers_and_orders_p0_first()
{
    let ctx = AsyncExecutionContext::new("run_compaction_priority");
    let task_0001 = AsyncTaskId::from_seq(1);
    let evt_0001 = SubscriptionId::from_seq(1);

    // 1. Queue 5 intermediate `AsyncToolMilestone` messages for `task_0001`.
    for idx in 1..=5_u64 {
        let _msg_id = ctx.inbox.deliver(
            &ctx.run_id,
            AgentInboxMessage::AsyncToolMilestone {
                task_id: task_0001,
                tool_name: "cargo_build".to_owned(),
                bytes_emitted: idx * 4096,
                preview: format!("milestone #{idx}: compiling crate {idx}/5"),
            },
            1_000 + idx,
        );
    }

    // 2. Queue 30 `EventSubscriptionTriggered` file-watch events for `evt_0001`.
    for trig_idx in 1..=30_u64 {
        let _msg_id = ctx.inbox.deliver(
            &ctx.run_id,
            AgentInboxMessage::EventSubscriptionTriggered {
                subscription_id: evt_0001,
                topic: "fs.watch.src".to_owned(),
                triggered_at_ms: 2_000 + trig_idx,
                payload: format!("{{\"file\":\"src/file_{trig_idx:02}.rs\"}}"),
            },
            2_000 + trig_idx,
        );
    }

    // 3. Queue 1 terminal `AsyncToolCompleted` message for `task_0001`.
    let _done_id = ctx.inbox.deliver(
        &ctx.run_id,
        AgentInboxMessage::AsyncToolCompleted {
            task_id: task_0001,
            tool_name: "cargo_build".to_owned(),
            duration_ms: 3200,
            is_error: false,
            output_text: "Finished `release` profile in 3.20s".to_owned(),
        },
        3_500,
    );

    let p0_id = ctx.inbox.deliver(
        &ctx.run_id,
        AgentInboxMessage::PeerAgentMessage {
            sender_id: "parent_supervisor".to_owned(),
            sender_model_id: "flm-supervisor".to_owned(),
            mode: SteerMode::Interrupt,
            interrupt: true,
            content: "URGENT STEERING: switch target to wasm32 immediately".to_owned(),
        },
        4_000,
    );
    assert_ne!(p0_id, "");

    // 5. Drain via `drain_messages_bounded`.
    let batch = ctx
        .inbox
        .drain_messages_bounded(&ctx.run_id, "turn_compacted", 5_000);

    // Total raw queued was 5 + 30 + 1 + 1 = 37 messages; after compaction:
    // - 5 milestones for `task_0001` dropped because `task_0001` terminal completion is present
    // - 30 `evt_0001` triggers coalesced into 1 `CoalescedSubscriptionEnvelope` (`trigger_count = 30`)
    // - 1 `P0_PreemptSteering` message
    // - 1 `task_0001` terminal completion
    // => Exactly 3 items!
    assert_eq!(
        batch.items.len(),
        3,
        "expected 3 compacted items (1 P0 steering, 1 task_0001 completion, 1 coalesced evt_0001), got: {:#?}",
        batch.items
    );

    // Item 0: `P0_PreemptSteering` must come first despite being enqueued last.
    assert_eq!(
        batch.items[0].priority,
        InboxPriorityTier::P0_PreemptSteering
    );
    match &batch.items[0].message {
        AgentInboxMessage::PeerAgentMessage {
            interrupt: true,
            content,
            ..
        } => assert!(content.contains("URGENT STEERING")),
        other => panic!("expected P0 PeerAgentMessage first, got {other:?}"),
    }

    // Item 1: `task_0001` terminal completion (`P3_BackgroundTerminal`), with zero milestones remaining.
    assert_eq!(
        batch.items[1].priority,
        InboxPriorityTier::P3_BackgroundTerminal
    );
    assert_eq!(batch.items[1].handle, Some(AsyncHandle::Task(task_0001)));
    assert!(
        !batch
            .items
            .iter()
            .any(|item| matches!(item.message, AgentInboxMessage::AsyncToolMilestone { .. })),
        "all 5 intermediate AsyncToolMilestone events for task_0001 must be dropped"
    );

    // Item 2: Coalesced `evt_0001` subscription envelope (`P4_PeriodicAndMilestone`) with `trigger_count == 30`.
    assert_eq!(
        batch.items[2].priority,
        InboxPriorityTier::P4_PeriodicAndMilestone
    );
    let coalesced = batch.items[2]
        .coalesced_subscription
        .as_ref()
        .expect("item 2 must carry CoalescedSubscriptionEnvelope");
    assert_eq!(coalesced.subscription_id, evt_0001);
    assert_eq!(coalesced.trigger_count.get(), 30);
    assert_eq!(coalesced.first_at.as_u64(), 2_001);
    assert_eq!(coalesced.latest_at.as_u64(), 2_030);
}
