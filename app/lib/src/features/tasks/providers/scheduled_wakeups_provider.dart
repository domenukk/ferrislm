import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/platform/scheduled_script_wakeups.dart';

/// Synchronises the OS wake-up with the scheduler ledger and exposes the result.
///
/// Rebuilt (via the scheduled tasks notifier hook) after every schedule, cancel,
/// remove, or run so the platform timer always tracks the earliest armed task.
class WakeupStatusNotifier extends AutoDisposeAsyncNotifier<WakeupStatus> {
  @override
  Future<WakeupStatus> build() {
    final bridge = ref.watch(scheduledScriptWakeupsProvider);
    return bridge.sync();
  }
}

/// Provider exposing the last wake-up synchronisation outcome.
final wakeupStatusProvider =
    AsyncNotifierProvider.autoDispose<WakeupStatusNotifier, WakeupStatus>(
  WakeupStatusNotifier.new,
);
