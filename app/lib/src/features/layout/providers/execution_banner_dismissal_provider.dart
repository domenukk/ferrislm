import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../models/execution_banner_notice.dart';

/// Which execution banner notice the user has dismissed in this session.
///
/// Dismissal is deliberately session-scoped and not part of the Rust-owned
/// config: a probe failure or degraded path must re-surface on every launch so a
/// silently broken engine is never hidden behind a stale preference. The status
/// bar keeps showing the engine state while the banner is dismissed.
class ExecutionBannerDismissalNotifier
    extends StateNotifier<ExecutionBannerNotice?> {
  ExecutionBannerDismissalNotifier() : super(null);

  /// Hides [notice] until a different notice appears.
  void dismiss(ExecutionBannerNotice notice) => state = notice;

  /// Whether [notice] should be shown, i.e. it is not the dismissed one.
  bool isVisible(ExecutionBannerNotice notice) => state != notice;
}

final executionBannerDismissalProvider = StateNotifierProvider<
    ExecutionBannerDismissalNotifier,
    ExecutionBannerNotice?>((ref) => ExecutionBannerDismissalNotifier());
