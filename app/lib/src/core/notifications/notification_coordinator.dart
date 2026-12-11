import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import 'notification_models.dart';

export 'notification_models.dart';
export 'notification_widgets.dart';

/// Zero-stacking notification router enforcing at most 1 `ToastPill` with 3,000 ms `(×N)`
/// deduplication and at most 1 priority-muxed `TopSystemHealthBanner` (`L107.A.1`, `L107.D.1`).
class NotificationCoordinator
    extends StateNotifier<NotificationCoordinatorState> {
  final int dedupWindowMs;
  int _seq = 0;
  int _timerGeneration = 0;
  Timer? _toastDismissTimer;
  Timer? _snackBarDismissTimer;

  NotificationCoordinator({
    this.dedupWindowMs = kDefaultNoticeDedupWindowMs,
    NotificationCoordinatorState? initialState,
  }) : super(initialState ?? const NotificationCoordinatorState());

  /// Shared fallback coordinator used when `NotificationCoordinator.showSnackBar` is called
  /// outside an explicit Riverpod `WidgetRef`.
  static final NotificationCoordinator shared = NotificationCoordinator();

  String _nextId() {
    _seq += 1;
    return 'ntc_${_seq.toString().padLeft(4, '0')}';
  }

  void _scheduleToastAutoDismiss() {
    _timerGeneration += 1;
    _toastDismissTimer?.cancel();
    _toastDismissTimer = Timer(
      const Duration(milliseconds: kDefaultToastAutoDismissMs),
      dismissActiveToast,
    );
  }

  void cancelPendingTimers() {
    _toastDismissTimer?.cancel();
    _toastDismissTimer = null;
    _snackBarDismissTimer?.cancel();
    _snackBarDismissTimer = null;
  }

  @override
  void dispose() {
    cancelPendingTimers();
    if (!identical(this, shared)) {
      shared.cancelPendingTimers();
    }
    super.dispose();
  }

  /// Emits a structured notice into the coordinator, coalescing matching `dedupKey` items
  /// in-place within `dedupWindowMs` (`3,000 ms`).
  UserNoticeItem notify({
    required String title,
    String? detail,
    NoticeSeverity severity = NoticeSeverity.info,
    NoticePlacement placement = NoticePlacement.toastPill,
    String? dedupKey,
    SystemNoticePriority? systemPriority,
    int? timestampMs,
  }) {
    final nowMs = timestampMs ?? DateTime.now().millisecondsSinceEpoch;
    final resolvedKey = (dedupKey != null && dedupKey.trim().isNotEmpty)
        ? dedupKey.trim()
        : '${placement.name}:${title.trim()}';

    switch (placement) {
      case NoticePlacement.toastPill:
        return _notifyToastPill(
          title: title,
          detail: detail,
          severity: severity,
          resolvedKey: resolvedKey,
          nowMs: nowMs,
        );
      case NoticePlacement.systemBanner:
        return _notifySystemBanner(
          title: title,
          detail: detail,
          severity: severity,
          resolvedKey: resolvedKey,
          systemPriority: systemPriority,
          nowMs: nowMs,
        );
      case NoticePlacement.inlineTurn:
        return _notifyInlineTurn(
          title: title,
          detail: detail,
          severity: severity,
          resolvedKey: resolvedKey,
          nowMs: nowMs,
        );
    }
  }

  UserNoticeItem _notifyToastPill({
    required String title,
    required String? detail,
    required NoticeSeverity severity,
    required String resolvedKey,
    required int nowMs,
  }) {
    _scheduleToastAutoDismiss();
    final current = state.activeToast;
    if (current != null &&
        current.dedupKey == resolvedKey &&
        (nowMs - current.timestampMs) <= dedupWindowMs) {
      final mergedSeverity =
          severity.rank > current.severity.rank ? severity : current.severity;
      final updated = current.copyWith(
        title: title,
        detail: detail ?? current.detail,
        severity: mergedSeverity,
        occurrenceCount: current.occurrenceCount + 1,
        timestampMs: nowMs > current.timestampMs ? nowMs : current.timestampMs,
      );
      state = state.copyWith(
        activeToast: updated,
        history: _upsertHistory(state.history, updated),
      );
      return updated;
    }
    final fresh = UserNoticeItem(
      id: _nextId(),
      severity: severity,
      placement: NoticePlacement.toastPill,
      dedupKey: resolvedKey,
      title: title,
      detail: detail,
      occurrenceCount: 1,
      timestampMs: nowMs,
    );
    state = state.copyWith(
      activeToast: fresh,
      history: <UserNoticeItem>[...state.history, fresh],
    );
    return fresh;
  }

  UserNoticeItem _notifySystemBanner({
    required String title,
    required String? detail,
    required NoticeSeverity severity,
    required String resolvedKey,
    required SystemNoticePriority? systemPriority,
    required int nowMs,
  }) {
    final inferredPriority =
        systemPriority ?? _inferSystemPriority(resolvedKey, title);
    final list = List<UserNoticeItem>.from(state.systemBanners);
    final idx = list.indexWhere((b) => b.dedupKey == resolvedKey);
    final UserNoticeItem resultItem;
    if (idx >= 0) {
      final existing = list[idx];
      final mergedPriority =
          inferredPriority.rank > (existing.systemPriority?.rank ?? 0)
              ? inferredPriority
              : (existing.systemPriority ?? inferredPriority);
      resultItem = existing.copyWith(
        title: title,
        detail: detail ?? existing.detail,
        severity: severity.rank > existing.severity.rank
            ? severity
            : existing.severity,
        occurrenceCount: existing.occurrenceCount + 1,
        timestampMs: nowMs,
        systemPriority: mergedPriority,
      );
      list[idx] = resultItem;
    } else {
      resultItem = UserNoticeItem(
        id: _nextId(),
        severity: severity,
        placement: NoticePlacement.systemBanner,
        dedupKey: resolvedKey,
        title: title,
        detail: detail,
        occurrenceCount: 1,
        timestampMs: nowMs,
        systemPriority: inferredPriority,
      );
      list.add(resultItem);
    }
    list.sort((a, b) {
      final pa = a.systemPriority?.rank ?? 0;
      final pb = b.systemPriority?.rank ?? 0;
      if (pa != pb) return pb.compareTo(pa);
      return b.timestampMs.compareTo(a.timestampMs);
    });
    state = state.copyWith(
      systemBanners: List<UserNoticeItem>.unmodifiable(list),
      history: _upsertHistory(state.history, resultItem),
    );
    return resultItem;
  }

  UserNoticeItem _notifyInlineTurn({
    required String title,
    required String? detail,
    required NoticeSeverity severity,
    required String resolvedKey,
    required int nowMs,
  }) {
    final list = List<UserNoticeItem>.from(state.inlineTurnNotices);
    final idx = list.indexWhere(
      (item) =>
          item.dedupKey == resolvedKey &&
          (nowMs - item.timestampMs) <= dedupWindowMs,
    );
    final UserNoticeItem resultItem;
    if (idx >= 0) {
      final existing = list[idx];
      resultItem = existing.copyWith(
        title: title,
        detail: detail ?? existing.detail,
        occurrenceCount: existing.occurrenceCount + 1,
        timestampMs: nowMs,
      );
      list[idx] = resultItem;
    } else {
      resultItem = UserNoticeItem(
        id: _nextId(),
        severity: severity,
        placement: NoticePlacement.inlineTurn,
        dedupKey: resolvedKey,
        title: title,
        detail: detail,
        occurrenceCount: 1,
        timestampMs: nowMs,
      );
      list.add(resultItem);
    }
    state = state.copyWith(
      inlineTurnNotices: List<UserNoticeItem>.unmodifiable(list),
      history: _upsertHistory(state.history, resultItem),
    );
    return resultItem;
  }

  /// Dismisses the active floating `ToastPill` while retaining it in `history`.
  void dismissActiveToast() {
    _toastDismissTimer?.cancel();
    _toastDismissTimer = null;
    if (mounted) {
      state = state.copyWith(clearActiveToast: true);
    }
  }

  /// Dismisses a system health condition by its `dedupKey`.
  void dismissSystemBanner(String dedupKey) {
    final next = state.systemBanners
        .where((b) => b.dedupKey != dedupKey)
        .toList(growable: false);
    state = state.copyWith(systemBanners: next);
  }

  /// Updates runtime notification & sound preferences (`[notifications]`, `L150.C.1`).
  void updatePreferences({
    bool? systemNotifications,
    bool? sound,
    bool? attentionBanner,
  }) {
    state = state.copyWith(
      systemNotificationsEnabled: systemNotifications,
      soundEnabled: sound,
      attentionBannerEnabled: attentionBanner,
    );
    if (!identical(this, shared)) {
      shared.updatePreferences(
        systemNotifications: systemNotifications,
        sound: sound,
        attentionBanner: attentionBanner,
      );
    }
  }

  /// Plays the completion/approval chime when [NotificationCoordinatorState.soundEnabled] is `true` (`L150.C.1`).
  ///
  /// When `state.soundEnabled` is `false`, this is a no-op returning `false`.
  bool playCompletionChime() {
    if (!state.soundEnabled) {
      return false;
    }
    state = state.copyWith(
      completionChimeCount: state.completionChimeCount + 1,
    );
    return true;
  }

  static SystemNoticePriority _inferSystemPriority(
    String dedupKey,
    String title,
  ) {
    final lower = '$dedupKey $title'.toLowerCase();
    if (lower.contains('action_required') ||
        lower.contains('decision') ||
        lower.contains('approval') ||
        lower.contains('other_chat')) {
      return SystemNoticePriority.actionRequiredInOtherChat;
    }
    if (lower.contains('config') ||
        lower.contains('redb') ||
        lower.contains('storage') ||
        lower.contains('.bak')) {
      return SystemNoticePriority.storageOrConfigDegraded;
    }
    if (lower.contains('vram') ||
        lower.contains('hardware') ||
        lower.contains('fallback')) {
      return SystemNoticePriority.hardwareFallback;
    }
    return SystemNoticePriority.updateAvailable;
  }

  static List<UserNoticeItem> _upsertHistory(
    List<UserNoticeItem> current,
    UserNoticeItem item,
  ) {
    final copy = List<UserNoticeItem>.from(current);
    final idx = copy
        .lastIndexWhere((h) => h.id == item.id || h.dedupKey == item.dedupKey);
    if (idx >= 0) {
      copy[idx] = item;
    } else {
      copy.add(item);
    }
    return List<UserNoticeItem>.unmodifiable(copy);
  }

  static void _presentAutoDismissingSnackBar({
    required ScaffoldMessengerState messenger,
    required SnackBar snackBar,
    required Widget effectiveContent,
    required NotificationCoordinator coordinator,
  }) {
    messenger.clearSnackBars();
    coordinator._snackBarDismissTimer?.cancel();
    shared._snackBarDismissTimer?.cancel();

    final effectiveDuration = Duration(
      milliseconds: snackBar.duration.inMilliseconds.clamp(
        1200,
        kDefaultToastAutoDismissMs,
      ),
    );

    final origAction = snackBar.action;
    final wrappedAction = origAction == null
        ? null
        : SnackBarAction(
            label: origAction.label,
            textColor: origAction.textColor,
            disabledTextColor: origAction.disabledTextColor,
            backgroundColor: origAction.backgroundColor,
            disabledBackgroundColor: origAction.disabledBackgroundColor,
            onPressed: () {
              coordinator._snackBarDismissTimer?.cancel();
              shared._snackBarDismissTimer?.cancel();
              messenger.clearSnackBars();
              coordinator.dismissActiveToast();
              shared.dismissActiveToast();
              origAction.onPressed();
            },
          );

    final double viewportWidth =
        messenger.mounted ? MediaQuery.sizeOf(messenger.context).width : 0.0;
    final int coordGen = coordinator._timerGeneration;
    final int sharedGen = shared._timerGeneration;

    try {
      messenger.showSnackBar(
        SnackBar(
          content: _SnackBarLifecycleBoundary(
            onDispose: () {
              if (coordinator._timerGeneration == coordGen) {
                coordinator.cancelPendingTimers();
              }
              if (shared._timerGeneration == sharedGen) {
                shared.cancelPendingTimers();
              }
            },
            child: effectiveContent,
          ),
          duration: effectiveDuration,
          action: wrappedAction,
          showCloseIcon: true,
          width: viewportWidth >= 460 ? 420 : null,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(12),
          ),
          dismissDirection: DismissDirection.horizontal,
          behavior: snackBar.behavior ?? SnackBarBehavior.floating,
          backgroundColor: snackBar.backgroundColor,
        ),
      );
    } on AssertionError catch (err) {
      debugPrint(
          'SnackBar presentation skipped (no descendant Scaffold): $err');
      return;
    }

    // Explicitly auto-dismiss via a Dart timer so Linux/desktop `accessibleNavigation`
    // never freezes SnackBars that contain a `SnackBarAction` (`Go to Chat`, etc.).
    final isTestBinding = WidgetsBinding.instance.runtimeType
        .toString()
        .contains('TestWidgetsFlutterBinding');
    final isAccessibleNav = messenger.mounted &&
        (MediaQuery.maybeAccessibleNavigationOf(messenger.context) ?? false);
    if (origAction != null && (!isTestBinding || isAccessibleNav)) {
      coordinator._snackBarDismissTimer = Timer(effectiveDuration, () {
        try {
          messenger.clearSnackBars();
        } catch (err) {
          debugPrint('SnackBar auto-dismiss cleanup ignored: $err');
        }
        coordinator.dismissActiveToast();
        shared.dismissActiveToast();
      });
    }
  }

  /// Single canonical entry point replacing raw `ScaffoldMessenger.of(context).showSnackBar(...)`
  /// across `app/lib/src/` (`L107.D.1`).
  ///
  /// Clears any prior snackbar so toasts never stack, records the notice with `(×N)` deduplication
  /// in [`NotificationCoordinator`], and displays the single coalesced notice.
  static UserNoticeItem notifyFromSnackBar(
    BuildContext context,
    SnackBar snackBar, {
    String? dedupKey,
    NoticeSeverity severity = NoticeSeverity.info,
  }) {
    final extractedTitle = _extractSnackBarText(snackBar.content);
    NotificationCoordinator coordinator = shared;
    try {
      final container = ProviderScope.containerOf(context, listen: false);
      coordinator = container.read(notificationCoordinatorProvider.notifier);
    } catch (err) {
      debugPrint('NotificationCoordinator provider lookup fallback: $err');
      coordinator = shared;
    }

    final coalesced = coordinator.notify(
      title: extractedTitle,
      severity: severity,
      placement: NoticePlacement.toastPill,
      dedupKey: dedupKey ?? 'toast:$extractedTitle',
      timestampMs: DateTime.now().millisecondsSinceEpoch,
    );

    final messenger = ScaffoldMessenger.maybeOf(context);
    if (messenger != null) {
      final effectiveContent = coalesced.occurrenceCount > 1
          ? Text(coalesced.formattedBadgeTitle)
          : snackBar.content;
      _presentAutoDismissingSnackBar(
        messenger: messenger,
        snackBar: snackBar,
        effectiveContent: effectiveContent,
        coordinator: coordinator,
      );
    }
    return coalesced;
  }

  /// Replaces `messenger.showSnackBar(...)` when a caller pre-captured `ScaffoldMessengerState`.
  static UserNoticeItem notifyMessenger(
    ScaffoldMessengerState? messenger,
    SnackBar snackBar, {
    String? dedupKey,
    NoticeSeverity severity = NoticeSeverity.info,
  }) {
    final extractedTitle = _extractSnackBarText(snackBar.content);
    final coalesced = shared.notify(
      title: extractedTitle,
      severity: severity,
      placement: NoticePlacement.toastPill,
      dedupKey: dedupKey ?? 'toast:$extractedTitle',
      timestampMs: DateTime.now().millisecondsSinceEpoch,
    );
    if (messenger != null) {
      final effectiveContent = coalesced.occurrenceCount > 1
          ? Text(coalesced.formattedBadgeTitle)
          : snackBar.content;
      _presentAutoDismissingSnackBar(
        messenger: messenger,
        snackBar: snackBar,
        effectiveContent: effectiveContent,
        coordinator: shared,
      );
    }
    return coalesced;
  }

  static String _extractSnackBarText(Widget content) {
    if (content is Text) {
      return content.data ?? content.textSpan?.toPlainText() ?? 'Notice';
    }
    if (content is Row) {
      for (final child in content.children) {
        if (child is Text) {
          return child.data ?? 'Notice';
        }
        if (child is Expanded && child.child is Text) {
          return (child.child as Text).data ?? 'Notice';
        }
      }
    }
    return content.toStringShort();
  }
}

/// Global Riverpod provider for [`NotificationCoordinator`] (`L107.D.1`).
final notificationCoordinatorProvider = StateNotifierProvider<
    NotificationCoordinator, NotificationCoordinatorState>(
  (ref) => NotificationCoordinator(),
);

/// Convenience extension on [`BuildContext`] for routing snackbar notices through [`NotificationCoordinator`] (`L107.D.1`).
extension NotificationCoordinatorContextExtension on BuildContext {
  UserNoticeItem showFlmSnackBar(
    SnackBar snackBar, {
    String? dedupKey,
    NoticeSeverity severity = NoticeSeverity.info,
  }) =>
      NotificationCoordinator.notifyFromSnackBar(
        this,
        snackBar,
        dedupKey: dedupKey,
        severity: severity,
      );
}

class _SnackBarLifecycleBoundary extends StatefulWidget {
  final Widget child;
  final VoidCallback onDispose;

  const _SnackBarLifecycleBoundary({
    required this.child,
    required this.onDispose,
  });

  @override
  State<_SnackBarLifecycleBoundary> createState() =>
      _SnackBarLifecycleBoundaryState();
}

class _SnackBarLifecycleBoundaryState
    extends State<_SnackBarLifecycleBoundary> {
  @override
  void dispose() {
    widget.onDispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => widget.child;
}
