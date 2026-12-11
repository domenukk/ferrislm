// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L107.A.1`:
//! 1. 5 rapid notices with the same `dedup_key` within 3,000 ms coalesce into a single `ToastPill`
//!    entry with `occurrence_count == 5` (`(×5)` badge).
//! 2. `NotifyUserTool` emits `ChatEvent::UserNotice` with exact `NoticeSeverity` and `NoticePlacement`.
//! 3. System-level notices (`NoticePlacement::SystemBanner`) priority-rank
//!    `ActionRequiredInOtherChat > StorageOrConfigDegraded > HardwareFallback > UpdateAvailable`.
#![cfg(test)]

use flm_agent::Tool;
use flm_chat::{
    ChatEvent, NoticePlacement, NoticeSeverity, NotificationCoordinator, NotifyUserTool,
    SystemBannerPriority, UserNotice, UserNoticeBroker,
};

#[test]
fn test_five_rapid_notices_coalesce_into_single_toast_pill_with_occurrence_count_five() {
    let coordinator = NotificationCoordinator::new();
    let base_ts_ms = 1_700_000_000_000_u64;

    for i in 0..5_u64 {
        let coalesced = coordinator.route_toast(
            NoticeSeverity::Warning,
            "mcp.reconnect.github",
            "MCP server github reconnecting",
            Some(format!("attempt {}", i + 1)),
            base_ts_ms + i * 400,
        );
        assert_eq!(
            coalesced.occurrence_count,
            u32::try_from(i + 1).expect("fits in u32")
        );
    }

    let entries = coordinator.toast_entries();
    assert_eq!(
        entries.len(),
        1,
        "5 rapid notices with the same dedup_key within 3,000 ms must coalesce into 1 ToastPill entry"
    );
    let active = coordinator
        .active_toast()
        .expect("active toast must be present");
    assert_eq!(active.dedup_key, "mcp.reconnect.github");
    assert_eq!(active.placement, NoticePlacement::ToastPill);
    assert_eq!(active.severity, NoticeSeverity::Warning);
    assert_eq!(active.occurrence_count, 5);
    assert_eq!(
        active.formatted_badge_title(),
        "MCP server github reconnecting (×5)"
    );

    // A notice emitted outside the 3,000 ms window starts a fresh toast entry.
    let later = coordinator.route_toast(
        NoticeSeverity::Info,
        "mcp.reconnect.github",
        "MCP server github reconnected",
        None,
        base_ts_ms + 5_000,
    );
    assert_eq!(later.occurrence_count, 1);
    assert_eq!(coordinator.toast_entries().len(), 2);
}

#[tokio::test]
async fn test_notify_user_tool_emits_chat_event_user_notice_with_exact_severity_and_placement() {
    let broker = UserNoticeBroker::new();
    let mut rx = broker.subscribe_notices();
    let tool = NotifyUserTool::new(broker);
    let coordinator = NotificationCoordinator::new();

    let args = serde_json::json!({
        "title": "Build checkpoint saved",
        "detail": "Snapshot #42 persisted to trajectories.redb",
        "severity": "success",
        "placement": "toast_pill",
        "dedup_key": "checkpoint.saved"
    });

    let output = tool
        .execute(&args)
        .await
        .expect("notify_user execution must succeed");
    let emitted_from_tool: UserNotice =
        serde_json::from_value(output).expect("tool output must deserialize as UserNotice");
    let received_from_broker = rx
        .recv()
        .await
        .expect("broker subscriber must receive UserNotice");
    assert_eq!(emitted_from_tool, received_from_broker);

    let chat_event = coordinator.emit(emitted_from_tool);
    assert_eq!(chat_event.event_type(), "user_notice");
    match chat_event {
        ChatEvent::UserNotice(notice) => {
            assert_eq!(notice.title, "Build checkpoint saved");
            assert_eq!(
                notice.detail.as_deref(),
                Some("Snapshot #42 persisted to trajectories.redb")
            );
            assert_eq!(notice.severity, NoticeSeverity::Success);
            assert_eq!(notice.placement, NoticePlacement::ToastPill);
            assert_eq!(notice.dedup_key, "checkpoint.saved");
            assert_eq!(notice.occurrence_count, 1);
        }
        other => panic!("expected ChatEvent::UserNotice, got {other:?}"),
    }
}

#[test]
fn test_system_banner_priority_ranking_order() {
    assert!(
        SystemBannerPriority::ActionRequiredInOtherChat
            > SystemBannerPriority::StorageOrConfigDegraded
    );
    assert!(SystemBannerPriority::StorageOrConfigDegraded > SystemBannerPriority::HardwareFallback);
    assert!(SystemBannerPriority::HardwareFallback > SystemBannerPriority::UpdateAvailable);

    let coordinator = NotificationCoordinator::new();
    let ts = 1_700_000_010_000_u64;

    let _update = coordinator.route_system_banner(
        SystemBannerPriority::UpdateAvailable,
        NoticeSeverity::Info,
        "system.update.v1_2",
        "ferrisLM v1.2 update available",
        None,
        ts + 10,
    );
    assert_eq!(
        coordinator
            .active_system_banner()
            .and_then(|n| n.banner_priority),
        Some(SystemBannerPriority::UpdateAvailable)
    );

    let _hw = coordinator.route_system_banner(
        SystemBannerPriority::HardwareFallback,
        NoticeSeverity::Warning,
        "system.hw.vram_pressure",
        "VRAM budget pressure: KV cache quantized to Q4_0",
        None,
        ts + 20,
    );
    assert_eq!(
        coordinator
            .active_system_banner()
            .and_then(|n| n.banner_priority),
        Some(SystemBannerPriority::HardwareFallback)
    );

    let _storage = coordinator.route_system_banner(
        SystemBannerPriority::StorageOrConfigDegraded,
        NoticeSeverity::Warning,
        "system.config.bak_salvage",
        "Recovered agent.toml from .bak backup",
        None,
        ts + 30,
    );
    assert_eq!(
        coordinator
            .active_system_banner()
            .and_then(|n| n.banner_priority),
        Some(SystemBannerPriority::StorageOrConfigDegraded)
    );

    let _action = coordinator.route_system_banner(
        SystemBannerPriority::ActionRequiredInOtherChat,
        NoticeSeverity::Warning,
        "system.attention.other_chat",
        "Kernel Refactor chat requests tool approval",
        None,
        ts + 40,
    );
    let top = coordinator
        .active_system_banner()
        .expect("must have active system banner");
    assert_eq!(
        top.banner_priority,
        Some(SystemBannerPriority::ActionRequiredInOtherChat)
    );
    assert_eq!(top.title, "Kernel Refactor chat requests tool approval");
    assert_eq!(
        coordinator.additional_system_banner_count(),
        3,
        "must report +3 additional lower-priority system conditions"
    );

    let sorted_priorities: Vec<SystemBannerPriority> = coordinator
        .system_banners_sorted()
        .into_iter()
        .filter_map(|n| n.banner_priority)
        .collect();
    assert_eq!(
        sorted_priorities,
        vec![
            SystemBannerPriority::ActionRequiredInOtherChat,
            SystemBannerPriority::StorageOrConfigDegraded,
            SystemBannerPriority::HardwareFallback,
            SystemBannerPriority::UpdateAvailable,
        ]
    );
}
