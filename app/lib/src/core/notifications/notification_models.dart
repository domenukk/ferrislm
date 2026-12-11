/// Default deduplication window in milliseconds (`3,000 ms`) for coalescing `ToastPill` notices (`L107.A.1`, `L107.D.1`).
const int kDefaultNoticeDedupWindowMs = 3000;

/// Maximum auto-dismiss duration (`2,500 ms`) for transient toast pills and snackbars so they never stay stuck on screen.
const int kDefaultToastAutoDismissMs = 2500;

/// Severity level for structured user notices (`L107.A.1`, `L107.D.1`).
enum NoticeSeverity {
  info,
  success,
  warning,
  error;

  int get rank => switch (this) {
        NoticeSeverity.info => 1,
        NoticeSeverity.success => 2,
        NoticeSeverity.warning => 3,
        NoticeSeverity.error => 4,
      };
}

/// Deterministic UI placement slot for a [`UserNoticeItem`] (`L107.A.1`, `L107.D.1`).
enum NoticePlacement {
  /// Attached inline to the active turn/tool card in `MessageListView` (`Slot 1`).
  inlineTurn,

  /// Routed to the single coalesced floating `ToastPill` with `(×N)` deduplication (`Slot 3`).
  toastPill,

  /// Routed to the single 36px `TopSystemHealthBanner` (`Slot 4`).
  systemBanner,
}

/// Priority ranking for [`NoticePlacement.systemBanner`] conditions (`L107.A.1`, `L107.D.1`).
///
/// Ranks `actionRequiredInOtherChat > storageOrConfigDegraded > hardwareFallback > updateAvailable`.
enum SystemNoticePriority {
  updateAvailable(1),
  hardwareFallback(2),
  storageOrConfigDegraded(3),
  actionRequiredInOtherChat(4);

  final int rank;
  const SystemNoticePriority(this.rank);
}

/// Immutable user notice item managed by [`NotificationCoordinator`] (`L107.A.1`, `L107.D.1`).
class UserNoticeItem {
  final String id;
  final NoticeSeverity severity;
  final NoticePlacement placement;
  final String dedupKey;
  final String title;
  final String? detail;
  final int occurrenceCount;
  final int timestampMs;
  final SystemNoticePriority? systemPriority;

  const UserNoticeItem({
    required this.id,
    required this.severity,
    required this.placement,
    required this.dedupKey,
    required this.title,
    this.detail,
    this.occurrenceCount = 1,
    required this.timestampMs,
    this.systemPriority,
  });

  /// Formats the headline with an in-place `(×N)` multiplier badge when `occurrenceCount > 1`.
  String get formattedBadgeTitle =>
      occurrenceCount > 1 ? '$title (×$occurrenceCount)' : title;

  UserNoticeItem copyWith({
    String? id,
    NoticeSeverity? severity,
    NoticePlacement? placement,
    String? dedupKey,
    String? title,
    String? detail,
    int? occurrenceCount,
    int? timestampMs,
    SystemNoticePriority? systemPriority,
  }) {
    return UserNoticeItem(
      id: id ?? this.id,
      severity: severity ?? this.severity,
      placement: placement ?? this.placement,
      dedupKey: dedupKey ?? this.dedupKey,
      title: title ?? this.title,
      detail: detail ?? this.detail,
      occurrenceCount: occurrenceCount ?? this.occurrenceCount,
      timestampMs: timestampMs ?? this.timestampMs,
      systemPriority: systemPriority ?? this.systemPriority,
    );
  }
}

/// Immutable state of [`NotificationCoordinator`] (`L107.D.1`, `L150.C.1`).
class NotificationCoordinatorState {
  /// At most 1 active floating toast pill (`Slot 3`).
  final UserNoticeItem? activeToast;

  /// Active system health conditions (`Slot 4`), sorted by [`SystemNoticePriority`] descending.
  final List<UserNoticeItem> systemBanners;

  /// Turn-scoped notices routed inline to `MessageListView` (`Slot 1`).
  final List<UserNoticeItem> inlineTurnNotices;

  /// Historical archive of all emitted and dismissed notices for [`NotificationHistoryDrawer`].
  final List<UserNoticeItem> history;

  /// Whether OS-level desktop/mobile system notifications are enabled (`[notifications]`, `L150.C.1`).
  final bool systemNotificationsEnabled;

  /// Whether completion & approval sound chimes are enabled (`[notifications]`, `L150.C.1`).
  final bool soundEnabled;

  /// Whether in-app attention banners are enabled (`[notifications]`, `L150.C.1`).
  final bool attentionBannerEnabled;

  /// Cumulative number of completion/approval sound chimes played (`L150.C.1`).
  final int completionChimeCount;

  const NotificationCoordinatorState({
    this.activeToast,
    this.systemBanners = const <UserNoticeItem>[],
    this.inlineTurnNotices = const <UserNoticeItem>[],
    this.history = const <UserNoticeItem>[],
    this.systemNotificationsEnabled = true,
    this.soundEnabled = true,
    this.attentionBannerEnabled = true,
    this.completionChimeCount = 0,
  });

  /// Highest-priority system banner condition, or `null` if healthy.
  UserNoticeItem? get topSystemBanner =>
      systemBanners.isEmpty ? null : systemBanners.first;

  /// Count of additional lower-priority system conditions (`[+K more ▾]`).
  int get additionalSystemBannerCount =>
      systemBanners.length > 1 ? systemBanners.length - 1 : 0;

  NotificationCoordinatorState copyWith({
    UserNoticeItem? activeToast,
    bool clearActiveToast = false,
    List<UserNoticeItem>? systemBanners,
    List<UserNoticeItem>? inlineTurnNotices,
    List<UserNoticeItem>? history,
    bool? systemNotificationsEnabled,
    bool? soundEnabled,
    bool? attentionBannerEnabled,
    int? completionChimeCount,
  }) {
    return NotificationCoordinatorState(
      activeToast: clearActiveToast ? null : (activeToast ?? this.activeToast),
      systemBanners: systemBanners ?? this.systemBanners,
      inlineTurnNotices: inlineTurnNotices ?? this.inlineTurnNotices,
      history: history ?? this.history,
      systemNotificationsEnabled:
          systemNotificationsEnabled ?? this.systemNotificationsEnabled,
      soundEnabled: soundEnabled ?? this.soundEnabled,
      attentionBannerEnabled:
          attentionBannerEnabled ?? this.attentionBannerEnabled,
      completionChimeCount: completionChimeCount ?? this.completionChimeCount,
    );
  }
}
