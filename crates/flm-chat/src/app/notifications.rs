#![forbid(unsafe_code)]
//! Unified 4-Slot User Notice Taxonomy & Zero-Stacking [`NotificationCoordinator`] (`L107.A.1`).
//!
//! Routes every runtime notice, tool warning, transient confirmation, and system health degradation
//! deterministically to one of:
//! - [`NoticePlacement::InlineTurn`] (`Slot 1`: bound to turn/tool card in `MessageListView`)
//! - [`NoticePlacement::ToastPill`] (`Slot 3`: single coalesced floating toast pill with 3,000 ms `(×N)` deduplication)
//! - [`NoticePlacement::SystemBanner`] (`Slot 4`: single 36px top system health strip priority-muxed by [`SystemBannerPriority`])

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

pub use flm_agent::{
    DEFAULT_NOTICE_DEDUP_WINDOW_MS, NoticePlacement, NoticeSeverity, NotifyUserArgs,
    NotifyUserTool, SystemBannerPriority, TOOL_NAME_NOTIFY_USER, UserNotice, UserNoticeBroker,
};

use crate::{events::ChatEvent, types::current_timestamp_millis};

#[derive(Debug, Default)]
struct CoordinatorInner {
    /// Active toast pill entries (`NoticePlacement::ToastPill`) ordered by first emission,
    /// with in-place `occurrence_count` coalescing within `dedup_window_ms`.
    toast_entries: Vec<UserNotice>,
    /// Active system banner conditions (`NoticePlacement::SystemBanner`), keyed by `dedup_key`.
    system_banners: Vec<UserNotice>,
    /// Inline turn/tool notices (`NoticePlacement::InlineTurn`).
    inline_notices: Vec<UserNotice>,
    /// Historical archive of all notices (including dismissed toasts) for `NotificationHistoryDrawer`.
    history: Vec<UserNotice>,
}

/// Rust-owned `NotificationCoordinator` enforcing zero-stacking notice placement, 3,000 ms
/// `dedup_key` coalescing (`occurrence_count`), and [`SystemBannerPriority`] ordering (`L107.A.1`).
#[derive(Clone, Debug)]
pub struct NotificationCoordinator {
    inner: Arc<Mutex<CoordinatorInner>>,
    seq: Arc<AtomicU64>,
    dedup_window_ms: u64,
}

impl Default for NotificationCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl NotificationCoordinator {
    /// Creates a new [`NotificationCoordinator`] with [`DEFAULT_NOTICE_DEDUP_WINDOW_MS`] (`3,000 ms`).
    #[must_use]
    pub fn new() -> Self {
        Self::with_dedup_window_ms(DEFAULT_NOTICE_DEDUP_WINDOW_MS)
    }

    /// Creates a new [`NotificationCoordinator`] with a custom deduplication window in milliseconds.
    #[must_use]
    pub fn with_dedup_window_ms(dedup_window_ms: u64) -> Self {
        Self {
            inner: Arc::new(Mutex::new(CoordinatorInner::default())),
            seq: Arc::new(AtomicU64::new(0)),
            dedup_window_ms,
        }
    }

    /// Returns the configured deduplication window in milliseconds.
    #[must_use]
    pub const fn dedup_window_ms(&self) -> u64 {
        self.dedup_window_ms
    }

    fn next_id(&self) -> String {
        let n = self.seq.fetch_add(1, Ordering::SeqCst).saturating_add(1);
        format!("ntc_{n:04}")
    }

    /// Ingests a [`UserNotice`], applying 3,000 ms `dedup_key` coalescing (incrementing `occurrence_count` in-place)
    /// and routing it to its target [`NoticePlacement`] slot.
    ///
    /// Returns the updated/coalesced [`UserNotice`] snapshot.
    #[must_use]
    pub fn ingest(&self, mut notice: UserNotice) -> UserNotice {
        if notice.id.trim().is_empty() {
            notice.id = self.next_id();
        }
        if notice.occurrence_count == 0 {
            notice.occurrence_count = 1;
        }
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };

        match notice.placement {
            NoticePlacement::ToastPill => {
                if let Some(existing) = guard.toast_entries.iter_mut().find(|entry| {
                    entry.dedup_key == notice.dedup_key
                        && notice.timestamp_ms.abs_diff(entry.timestamp_ms) <= self.dedup_window_ms
                }) {
                    existing.occurrence_count = existing
                        .occurrence_count
                        .saturating_add(notice.occurrence_count);
                    existing.timestamp_ms = notice.timestamp_ms.max(existing.timestamp_ms);
                    existing.severity = existing.severity.max(notice.severity);
                    existing.title.clone_from(&notice.title);
                    if notice.detail.is_some() {
                        existing.detail.clone_from(&notice.detail);
                    }
                    let coalesced = existing.clone();
                    Self::upsert_history(&mut guard.history, &coalesced);
                    return coalesced;
                }
                guard.toast_entries.push(notice.clone());
                guard.history.push(notice.clone());
                notice
            }
            NoticePlacement::SystemBanner => {
                let inferred_priority = notice
                    .banner_priority
                    .unwrap_or_else(|| Self::infer_banner_priority(&notice));
                notice.banner_priority = Some(inferred_priority);
                if let Some(existing) = guard
                    .system_banners
                    .iter_mut()
                    .find(|entry| entry.dedup_key == notice.dedup_key)
                {
                    existing.occurrence_count = existing
                        .occurrence_count
                        .saturating_add(notice.occurrence_count);
                    existing.timestamp_ms = notice.timestamp_ms.max(existing.timestamp_ms);
                    existing.severity = existing.severity.max(notice.severity);
                    existing.banner_priority = Some(
                        inferred_priority
                            .max(existing.banner_priority.unwrap_or(inferred_priority)),
                    );
                    existing.title.clone_from(&notice.title);
                    if notice.detail.is_some() {
                        existing.detail.clone_from(&notice.detail);
                    }
                    let coalesced = existing.clone();
                    Self::upsert_history(&mut guard.history, &coalesced);
                    return coalesced;
                }
                guard.system_banners.push(notice.clone());
                guard.history.push(notice.clone());
                notice
            }
            NoticePlacement::InlineTurn => {
                if let Some(existing) = guard.inline_notices.iter_mut().find(|entry| {
                    entry.dedup_key == notice.dedup_key
                        && notice.timestamp_ms.abs_diff(entry.timestamp_ms) <= self.dedup_window_ms
                }) {
                    existing.occurrence_count = existing
                        .occurrence_count
                        .saturating_add(notice.occurrence_count);
                    existing.timestamp_ms = notice.timestamp_ms.max(existing.timestamp_ms);
                    existing.severity = existing.severity.max(notice.severity);
                    existing.title.clone_from(&notice.title);
                    if notice.detail.is_some() {
                        existing.detail.clone_from(&notice.detail);
                    }
                    let coalesced = existing.clone();
                    Self::upsert_history(&mut guard.history, &coalesced);
                    return coalesced;
                }
                guard.inline_notices.push(notice.clone());
                guard.history.push(notice.clone());
                notice
            }
        }
    }

    fn upsert_history(history: &mut Vec<UserNotice>, updated: &UserNotice) {
        if let Some(h) = history
            .iter_mut()
            .rev()
            .find(|item| item.id == updated.id || item.dedup_key == updated.dedup_key)
        {
            *h = updated.clone();
        } else {
            history.push(updated.clone());
        }
    }

    fn infer_banner_priority(notice: &UserNotice) -> SystemBannerPriority {
        let key = notice.dedup_key.to_ascii_lowercase();
        if key.contains("action_required") || key.contains("decision") || key.contains("attention")
        {
            SystemBannerPriority::ActionRequiredInOtherChat
        } else if key.contains("config") || key.contains("redb") || key.contains("storage") {
            SystemBannerPriority::StorageOrConfigDegraded
        } else if key.contains("hardware") || key.contains("vram") || key.contains("fallback") {
            SystemBannerPriority::HardwareFallback
        } else {
            SystemBannerPriority::UpdateAvailable
        }
    }

    /// Emits a [`UserNotice`] and wraps the coalesced result in [`ChatEvent::UserNotice`].
    #[must_use]
    pub fn emit(&self, notice: UserNotice) -> ChatEvent {
        ChatEvent::UserNotice(self.ingest(notice))
    }

    /// Routes a turn- or tool-scoped failure to [`NoticePlacement::InlineTurn`] (`Slot 1`).
    #[must_use]
    pub fn route_inline_turn(
        &self,
        severity: NoticeSeverity,
        dedup_key: impl Into<String>,
        title: impl Into<String>,
        detail: Option<String>,
        timestamp_ms: u64,
    ) -> UserNotice {
        self.ingest(UserNotice {
            id: self.next_id(),
            severity,
            placement: NoticePlacement::InlineTurn,
            dedup_key: dedup_key.into(),
            title: title.into(),
            detail,
            occurrence_count: 1,
            timestamp_ms,
            banner_priority: None,
        })
    }

    /// Routes a transient confirmation or background retry warning to [`NoticePlacement::ToastPill`] (`Slot 3`)
    /// with 3,000 ms `dedup_key` coalescing.
    #[must_use]
    pub fn route_toast(
        &self,
        severity: NoticeSeverity,
        dedup_key: impl Into<String>,
        title: impl Into<String>,
        detail: Option<String>,
        timestamp_ms: u64,
    ) -> UserNotice {
        self.ingest(UserNotice {
            id: self.next_id(),
            severity,
            placement: NoticePlacement::ToastPill,
            dedup_key: dedup_key.into(),
            title: title.into(),
            detail,
            occurrence_count: 1,
            timestamp_ms,
            banner_priority: None,
        })
    }

    /// Routes a system-wide health condition to [`NoticePlacement::SystemBanner`] (`Slot 4`)
    /// with explicit [`SystemBannerPriority`].
    #[must_use]
    pub fn route_system_banner(
        &self,
        priority: SystemBannerPriority,
        severity: NoticeSeverity,
        dedup_key: impl Into<String>,
        title: impl Into<String>,
        detail: Option<String>,
        timestamp_ms: u64,
    ) -> UserNotice {
        self.ingest(UserNotice {
            id: self.next_id(),
            severity,
            placement: NoticePlacement::SystemBanner,
            dedup_key: dedup_key.into(),
            title: title.into(),
            detail,
            occurrence_count: 1,
            timestamp_ms,
            banner_priority: Some(priority),
        })
    }

    /// Convenience helper using current wall-clock timestamp in milliseconds.
    #[must_use]
    pub fn route_toast_now(
        &self,
        severity: NoticeSeverity,
        dedup_key: impl Into<String>,
        title: impl Into<String>,
        detail: Option<String>,
    ) -> UserNotice {
        let now_ms = match u64::try_from(current_timestamp_millis()) {
            Ok(val) => val,
            Err(err) => {
                tracing::warn!(error = %err, "SystemTime before UNIX_EPOCH in current_epoch_ms");
                0
            }
        };
        self.route_toast(severity, dedup_key, title, detail, now_ms)
    }

    /// Returns all active [`NoticePlacement::ToastPill`] entries after deduplication.
    #[must_use]
    pub fn toast_entries(&self) -> Vec<UserNotice> {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.toast_entries.clone()
    }

    /// Returns the single currently visible floating [`NoticePlacement::ToastPill`] (at most 1 at a time).
    #[must_use]
    pub fn active_toast(&self) -> Option<UserNotice> {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.toast_entries.last().cloned()
    }

    /// Returns all active [`NoticePlacement::SystemBanner`] notices sorted by descending [`SystemBannerPriority`]
    /// (`ActionRequiredInOtherChat > StorageOrConfigDegraded > HardwareFallback > UpdateAvailable`).
    #[must_use]
    pub fn system_banners_sorted(&self) -> Vec<UserNotice> {
        let mut list = {
            let guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.system_banners.clone()
        };
        list.sort_by(|a, b| {
            let pa = a
                .banner_priority
                .unwrap_or(SystemBannerPriority::UpdateAvailable);
            let pb = b
                .banner_priority
                .unwrap_or(SystemBannerPriority::UpdateAvailable);
            pb.cmp(&pa)
                .then_with(|| b.timestamp_ms.cmp(&a.timestamp_ms))
        });
        list
    }

    /// Returns the single highest-priority [`NoticePlacement::SystemBanner`] to render in the 36px top strip (`max 1 strip`).
    #[must_use]
    pub fn active_system_banner(&self) -> Option<UserNotice> {
        self.system_banners_sorted().into_iter().next()
    }

    /// Returns the count of additional lower-priority system banners (`[+K more ▾]`).
    #[must_use]
    pub fn additional_system_banner_count(&self) -> usize {
        self.system_banners_sorted().len().saturating_sub(1)
    }

    /// Returns all [`NoticePlacement::InlineTurn`] notices.
    #[must_use]
    pub fn inline_turn_notices(&self) -> Vec<UserNotice> {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.inline_notices.clone()
    }

    /// Returns the full notification history archive for `NotificationHistoryDrawer`.
    #[must_use]
    pub fn history(&self) -> Vec<UserNotice> {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.history.clone()
    }
}
