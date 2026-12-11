import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../services/backend_service.dart';
import '../services/backend_service_provider.dart';
import '../services/frb_backend_service.dart';
import '../services/remote_backend_service.dart';
import '../services/script_runner_service.dart'
    show
        ScheduledTaskState_Armed,
        ScriptRunnerService,
        ScriptRunnerUnavailableReason,
        UnavailableScriptRunnerService,
        scriptRunnerServiceProvider;
import 'scheduled_script_wakeups_stub.dart'
    if (dart.library.io) 'scheduled_script_wakeups_io.dart';

/// Method channel shared with the Android/iOS wake-up plugins.
const String scheduledScriptWakeupsChannelName =
    'com.ferrislm.app/scheduled_script_wakeups';

/// Method channel the Android headless entrypoint reports back on.
const String scheduledScriptWakeupsHeadlessChannelName =
    'com.ferrislm.app/scheduled_script_wakeups/headless';

/// Wire method names on [scheduledScriptWakeupsChannelName].
enum ScheduledScriptWakeupMethod {
  /// Dart → native: arm an OS wake-up. Args `{storeDir, dueAtMs}`.
  arm('arm'),

  /// Dart → native: cancel any pending OS wake-up.
  cancel('cancel'),

  /// Native → Dart (iOS): the OS granted background time; fire due tasks.
  fireDue('fireDue');

  const ScheduledScriptWakeupMethod(this.wireName);

  /// Name used on the method channel.
  final String wireName;

  /// Resolves a wire name, or `null` when it is not part of the protocol.
  static ScheduledScriptWakeupMethod? fromWire(String name) {
    for (final method in values) {
      if (method.wireName == name) return method;
    }
    return null;
  }
}

/// Wire method names on [scheduledScriptWakeupsHeadlessChannelName].
enum ScheduledScriptHeadlessMethod {
  /// Dart → native: due tasks fired. Args `{firedTaskIds, nextDueAtMs}`.
  done('done'),

  /// Dart → native: the wake-up failed. Args `{message}`.
  failed('failed');

  const ScheduledScriptHeadlessMethod(this.wireName);

  /// Name used on the method channel.
  final String wireName;
}

/// Argument keys shared by both channels.
abstract final class ScheduledScriptWakeupKeys {
  static const String storeDir = 'storeDir';
  static const String dueAtMs = 'dueAtMs';
  static const String firedTaskIds = 'firedTaskIds';
  static const String nextDueAtMs = 'nextDueAtMs';
  static const String message = 'message';
}

/// OS primitive a platform uses to wake the app for due scripts.
enum WakeupMechanism {
  androidWorkManager('Android Foreground Alarm'),
  iosBackgroundTask('iOS Background Task'),
  desktopDaemonService('Background Agent Service');

  const WakeupMechanism(this.label);

  /// Human readable name shown in the tasks screen.
  final String label;
}

/// What this platform can do once the app process is gone.
sealed class WakeupSupport {
  const WakeupSupport();
}

/// The OS re-launches the app for due tasks through [mechanism].
final class WakeupOsSupported extends WakeupSupport {
  final WakeupMechanism mechanism;

  const WakeupOsSupported(this.mechanism);

  @override
  bool operator ==(Object other) =>
      other is WakeupOsSupported && other.mechanism == mechanism;

  @override
  int get hashCode => Object.hash(WakeupOsSupported, mechanism);
}

/// Only the in-process scheduler ticker runs tasks; quitting the app stops them.
final class WakeupInProcessOnly extends WakeupSupport {
  const WakeupInProcessOnly();

  /// Explanation shown to the user.
  static const String description =
      'Runs while the app is open; quitting the app pauses scheduled scripts';

  @override
  bool operator ==(Object other) => other is WakeupInProcessOnly;

  @override
  int get hashCode => (WakeupInProcessOnly).hashCode;
}

/// No scheduler exists for this backend at all.
final class WakeupUnavailable extends WakeupSupport {
  final ScriptRunnerUnavailableReason reason;

  const WakeupUnavailable(this.reason);

  @override
  bool operator ==(Object other) =>
      other is WakeupUnavailable && other.reason == reason;

  @override
  int get hashCode => Object.hash(WakeupUnavailable, reason);
}

/// Result of synchronising the OS wake-up with the ledger.
final class WakeupStatus {
  final WakeupSupport support;

  /// Earliest armed fire time (Unix ms), `null` when nothing is armed.
  final BigInt? nextDueAtMs;

  /// Number of armed tasks in the ledger.
  final int armedCount;

  const WakeupStatus({
    required this.support,
    required this.nextDueAtMs,
    required this.armedCount,
  });

  /// Status when the backend has no scheduler.
  const WakeupStatus.unavailable(WakeupUnavailable unavailable)
      : this(support: unavailable, nextDueAtMs: null, armedCount: 0);
}

/// Typed failure from the native wake-up plugin.
final class ScheduledScriptWakeupException implements Exception {
  final String code;
  final String message;

  const ScheduledScriptWakeupException({
    required this.code,
    required this.message,
  });

  @override
  String toString() => 'ScheduledScriptWakeupException($code): $message';
}

/// Arms, re-arms, or cancels OS wake-ups from the scheduler ledger.
abstract interface class ScheduledScriptWakeups {
  /// Static capability of the current platform and backend.
  WakeupSupport get support;

  /// Reads the next due instant from Rust and aligns the OS wake-up with it.
  Future<WakeupStatus> sync();
}

/// [ScheduledScriptWakeups] for backends without a local scheduler.
final class UnavailableScheduledScriptWakeups
    implements ScheduledScriptWakeups {
  final ScriptRunnerUnavailableReason reason;

  const UnavailableScheduledScriptWakeups(this.reason);

  @override
  WakeupUnavailable get support => WakeupUnavailable(reason);

  @override
  Future<WakeupStatus> sync() async => WakeupStatus.unavailable(support);
}

/// In-process / browser-tab [ScheduledScriptWakeups] backed by [ScriptRunnerService].
final class InProcessScheduledScriptWakeups implements ScheduledScriptWakeups {
  final ScriptRunnerService _runner;

  const InProcessScheduledScriptWakeups(this._runner);

  @override
  WakeupInProcessOnly get support => const WakeupInProcessOnly();

  @override
  Future<WakeupStatus> sync() async {
    if (_runner is UnavailableScriptRunnerService) {
      return WakeupStatus(support: support, nextDueAtMs: null, armedCount: 0);
    }
    final tasks = await _runner.listScheduledTasks();
    BigInt? earliestDue;
    var armedCount = 0;
    for (final task in tasks) {
      if (task.state is ScheduledTaskState_Armed) {
        armedCount += 1;
        if (earliestDue == null || task.fireAtUnixMs < earliestDue) {
          earliestDue = task.fireAtUnixMs;
        }
      }
    }
    return WakeupStatus(
      support: support,
      nextDueAtMs: earliestDue,
      armedCount: armedCount,
    );
  }
}

/// Resolves the wake-up bridge for [backend], mirroring the script runner resolution.
ScheduledScriptWakeups resolveScheduledScriptWakeups(
  BackendService backend, {
  ScriptRunnerService? scriptRunner,
}) {
  return switch (backend) {
    FrbBackendService() => createPlatformScheduledScriptWakeups(),
    RemoteBackendService() => const UnavailableScheduledScriptWakeups(
        ScriptRunnerUnavailableReason.remoteBackend,
      ),
    SandboxCapableBackendService() =>
      scriptRunner != null && scriptRunner is! UnavailableScriptRunnerService
          ? InProcessScheduledScriptWakeups(scriptRunner)
          : const UnavailableScheduledScriptWakeups(
              ScriptRunnerUnavailableReason.demoMode,
            ),
    WebGpuWorkerBackendService() =>
      scriptRunner != null && scriptRunner is! UnavailableScriptRunnerService
          ? InProcessScheduledScriptWakeups(scriptRunner)
          : const UnavailableScheduledScriptWakeups(
              ScriptRunnerUnavailableReason.webBuild,
            ),
    BackendService() => const UnavailableScheduledScriptWakeups(
        ScriptRunnerUnavailableReason.platformStubOnly,
      ),
  };
}

/// Provider exposing the wake-up bridge matching [backendServiceProvider].
final scheduledScriptWakeupsProvider = Provider<ScheduledScriptWakeups>((ref) {
  return resolveScheduledScriptWakeups(
    ref.watch(backendServiceProvider),
    scriptRunner: ref.watch(scriptRunnerServiceProvider),
  );
});
