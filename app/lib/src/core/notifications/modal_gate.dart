import 'dart:async';

import 'package:flutter/material.dart';

import '../widgets/escape_dismissible.dart';

/// Enforces `max_concurrent_modals == 1` across user-initiated modal dialogs (`L107.D.1`).
///
/// Reserved strictly for explicit user-initiated dialogs (`RenameConversationDialog`,
/// `ExportDialog`, destructive delete confirmations, `Cmd+K` palette). Agent-initiated
/// approvals, questions, errors, and warnings are forbidden from calling `ModalGate`
/// or `showDialog` and route through `ComposerActionDeck` / `NotificationCoordinator`.
abstract final class ModalGate {
  /// Maximum number of concurrent modal dialogs allowed (`1`, `L107.D.1`).
  static const int maxConcurrentModals = 1;

  static int _activeModalCount = 0;
  static final List<Future<void> Function()> _pendingQueue =
      <Future<void> Function()>[];

  /// Current number of open modal dialogs managed by [`ModalGate`].
  static int get activeModalCount => _activeModalCount;

  /// Number of queued modal dialogs waiting for the active modal to close.
  static int get pendingModalCount => _pendingQueue.length;

  /// Resets modal gate state (for deterministic widget test isolation).
  @visibleForTesting
  static void resetForTesting() {
    _activeModalCount = 0;
    _pendingQueue.clear();
  }

  /// Displays a user-initiated modal dialog while enforcing `maxConcurrentModals == 1`.
  ///
  /// If a modal is already open (`_activeModalCount >= 1`), the new request queues
  /// behind the current modal rather than stacking a second `Dialog` route on top.
  static Future<T?> show<T>({
    required BuildContext context,
    required WidgetBuilder builder,
    bool barrierDismissible = true,
    Color? barrierColor,
  }) {
    final completer = Completer<T?>();

    Future<void> launch() async {
      if (!context.mounted) {
        if (!completer.isCompleted) {
          completer.complete(null);
        }
        _drainNext();
        return;
      }
      _activeModalCount += 1;
      try {
        final result = await showDialog<T>(
          context: context,
          barrierDismissible: barrierDismissible,
          barrierColor: barrierColor,
          builder: (BuildContext dialogContext) => EscapeDismissible(
            enabled: barrierDismissible,
            child: builder(dialogContext),
          ),
        );
        if (!completer.isCompleted) {
          completer.complete(result);
        }
      } catch (err, st) {
        if (!completer.isCompleted) {
          completer.completeError(err, st);
        }
      } finally {
        _activeModalCount =
            (_activeModalCount - 1).clamp(0, maxConcurrentModals);
        _drainNext();
      }
    }

    if (_activeModalCount < maxConcurrentModals) {
      unawaited(launch());
    } else {
      _pendingQueue.add(launch);
    }

    return completer.future;
  }

  static void _drainNext() {
    if (_activeModalCount < maxConcurrentModals && _pendingQueue.isNotEmpty) {
      final next = _pendingQueue.removeAt(0);
      unawaited(next());
    }
  }
}
