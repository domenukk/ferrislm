import 'dart:io' show FileSystemEntity, FileSystemEntityType, Platform;

import 'package:flutter/foundation.dart'
    show TargetPlatform, debugPrint, defaultTargetPlatform;
import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart' show WidgetsFlutterBinding;

import '../../rust/api/app.dart' as frb_app;
import '../../rust/api/dto.dart' show AppConfig;
import '../../rust/api/scripts_wakeups.dart' as frb_wakeups;
import '../../rust/frb_generated.dart' show RustLib;
import '../services/frb_chat_event_ffi_io.dart'
    show resolveNativeFlmFfiExternalLibrary;
import '../services/host_device_bridge.dart' show FlutterHostDeviceBridge;
import 'scheduled_script_wakeups.dart';

/// Wire error code used when native replies with an unexpected payload.
const String _protocolErrorCode = 'protocol';

TargetPlatform _resolveHostTargetPlatform() {
  if (Platform.isAndroid) return TargetPlatform.android;
  if (Platform.isIOS) return TargetPlatform.iOS;
  if (Platform.isMacOS) return TargetPlatform.macOS;
  if (Platform.isWindows) return TargetPlatform.windows;
  if (Platform.isLinux) return TargetPlatform.linux;
  return defaultTargetPlatform;
}

/// Maps the running platform onto its wake-up capability.
WakeupSupport platformWakeupSupport(
  TargetPlatform platform, {
  bool desktopDaemonEnabled = false,
}) =>
    switch (platform) {
      TargetPlatform.android => const WakeupOsSupported(
          WakeupMechanism.androidWorkManager,
        ),
      TargetPlatform.iOS => const WakeupOsSupported(
          WakeupMechanism.iosBackgroundTask,
        ),
      TargetPlatform.macOS ||
      TargetPlatform.linux ||
      TargetPlatform.windows =>
        desktopDaemonEnabled
            ? const WakeupOsSupported(WakeupMechanism.desktopDaemonService)
            : const WakeupInProcessOnly(),
      TargetPlatform.fuchsia => const WakeupInProcessOnly(),
    };

/// Reads the ledger plan from Rust; exposed for injection in tests.
typedef WakeupPlanReader = Future<frb_wakeups.ScheduledScriptWakeupPlan>
    Function();

/// Fires due tasks through Rust; exposed for injection in tests.
typedef DueTaskFirer = Future<List<String>> Function();

/// Native-backed [ScheduledScriptWakeups] for the local Rust backend.
///
/// On Android/iOS every [sync] arms (or cancels) the OS wake-up for the next
/// due instant; on desktop it reports [WakeupOsSupported] with
/// [WakeupMechanism.desktopDaemonService] when `flm serve` background daemon
/// mode is enabled, or [WakeupInProcessOnly] otherwise.
final class PlatformScheduledScriptWakeups implements ScheduledScriptWakeups {
  PlatformScheduledScriptWakeups({
    MethodChannel channel = const MethodChannel(
      scheduledScriptWakeupsChannelName,
    ),
    TargetPlatform? platformOverride,
    this.desktopDaemonEnabled = false,
    WakeupPlanReader readPlan = frb_wakeups.scheduledScriptWakeupPlan,
    DueTaskFirer fireDue = frb_wakeups.fireDueScheduledTasks,
  })  : _channel = channel,
        _platform = platformOverride ?? _resolveHostTargetPlatform(),
        _readPlan = readPlan,
        _fireDue = fireDue {
    if (support case WakeupOsSupported(:final mechanism)
        when mechanism != WakeupMechanism.desktopDaemonService) {
      _channel.setMethodCallHandler(_handleNativeCall);
    }
  }

  final MethodChannel _channel;
  final TargetPlatform _platform;
  final bool desktopDaemonEnabled;
  final WakeupPlanReader _readPlan;
  final DueTaskFirer _fireDue;

  @override
  WakeupSupport get support => platformWakeupSupport(
        _platform,
        desktopDaemonEnabled: desktopDaemonEnabled,
      );

  @override
  Future<WakeupStatus> sync() async {
    final plan = await _readPlan();
    final status = WakeupStatus(
      support: support,
      nextDueAtMs: plan.nextDueAtMs,
      armedCount: plan.armedCount,
    );
    switch (support) {
      case WakeupOsSupported(:final mechanism):
        if (mechanism != WakeupMechanism.desktopDaemonService) {
          await _armOrCancel(plan);
        }
      case WakeupInProcessOnly():
      case WakeupUnavailable():
        break;
    }
    return status;
  }

  Future<void> _armOrCancel(frb_wakeups.ScheduledScriptWakeupPlan plan) async {
    final due = plan.nextDueAtMs;
    if (due == null) {
      await _invoke(ScheduledScriptWakeupMethod.cancel);
      return;
    }
    if (!due.isValidInt) {
      throw ScheduledScriptWakeupException(
        code: _protocolErrorCode,
        message: 'next due instant $due does not fit a platform integer',
      );
    }
    await _invoke(ScheduledScriptWakeupMethod.arm, <String, Object?>{
      ScheduledScriptWakeupKeys.storeDir: plan.storeDir,
      ScheduledScriptWakeupKeys.dueAtMs: due.toInt(),
    });
  }

  Future<void> _invoke(
    ScheduledScriptWakeupMethod method, [
    Map<String, Object?>? arguments,
  ]) async {
    try {
      await _channel.invokeMethod<void>(method.wireName, arguments);
    } on PlatformException catch (err, stackTrace) {
      debugPrint(
        '[ScheduledScriptWakeups] PlatformException in _invoke(${method.wireName}): $err\n$stackTrace',
      );
      throw ScheduledScriptWakeupException(
        code: err.code,
        message: err.message ?? err.code,
      );
    } on MissingPluginException catch (err, stackTrace) {
      debugPrint(
        '[ScheduledScriptWakeups] MissingPluginException in _invoke(${method.wireName}): $err\n$stackTrace',
      );
      throw ScheduledScriptWakeupException(
        code: 'missing_plugin',
        message: err.message ?? 'wake-up plugin not registered',
      );
    }
  }

  /// Handles native → Dart calls (iOS background task granted time or Android live engine).
  Future<Object?> _handleNativeCall(MethodCall call) async {
    final method = ScheduledScriptWakeupMethod.fromWire(call.method);
    switch (method) {
      case ScheduledScriptWakeupMethod.fireDue:
        await _syncDeviceTelemetryIfInitialized();
        final fired = await _fireDue();
        await _drainDeviceSideEffectsIfInitialized();
        final plan = await _readPlan();
        await _armOrCancel(plan);
        return <String, Object?>{
          ScheduledScriptWakeupKeys.firedTaskIds: fired,
          ScheduledScriptWakeupKeys.nextDueAtMs: plan.nextDueAtMs?.toInt(),
        };
      case ScheduledScriptWakeupMethod.arm:
      case ScheduledScriptWakeupMethod.cancel:
      case null:
        throw MissingPluginException(
          'unsupported native→Dart wake-up call ${call.method}',
        );
    }
  }
}

Future<void> _syncDeviceTelemetryIfInitialized() async {
  if (!RustLib.instance.initialized) {
    return;
  }
  try {
    await const FlutterHostDeviceBridge().drainSideEffectsAndPollEvents(
      refreshDeviceStatus: true,
    );
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[ScheduledScriptWakeups] pre-wakeup device sync skipped: $err\n$stackTrace',
    );
  }
}

Future<void> _drainDeviceSideEffectsIfInitialized() async {
  if (!RustLib.instance.initialized) {
    return;
  }
  try {
    await const FlutterHostDeviceBridge().drainSideEffectsAndPollEvents(
      refreshDeviceStatus: false,
    );
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[ScheduledScriptWakeups] post-wakeup side-effect drain skipped: $err\n$stackTrace',
    );
  }
}

const String _kDaemonSocketFilename = 'flm-daemon.sock';

bool _isDesktopDaemonActive() {
  if (!(Platform.isLinux || Platform.isMacOS || Platform.isWindows)) {
    return false;
  }
  final Map<String, String> env = Platform.environment;
  final List<String> candidates = <String>[
    if (env['FLM_DAEMON_SOCKET'] != null &&
        env['FLM_DAEMON_SOCKET']!.trim().isNotEmpty)
      env['FLM_DAEMON_SOCKET']!.trim(),
    if (env['XDG_RUNTIME_DIR'] != null &&
        env['XDG_RUNTIME_DIR']!.trim().isNotEmpty)
      '${env['XDG_RUNTIME_DIR']!.trim()}/$_kDaemonSocketFilename',
    if (env['HOME'] != null && env['HOME']!.trim().isNotEmpty)
      '${env['HOME']!.trim()}/.flm/$_kDaemonSocketFilename',
  ];
  for (final String path in candidates) {
    try {
      if (FileSystemEntity.typeSync(path) != FileSystemEntityType.notFound) {
        return true;
      }
    } on Object catch (err) {
      debugPrint(
        '[ScheduledScriptWakeups] daemon socket probe failed for $path: $err',
      );
    }
  }
  return false;
}

/// Creates the native wake-up bridge, reporting desktop daemon support only when a daemon socket is active.
ScheduledScriptWakeups createPlatformScheduledScriptWakeups() =>
    PlatformScheduledScriptWakeups(
      desktopDaemonEnabled: _isDesktopDaemonActive(),
    );

/// Headless entrypoint started by the Android worker in its own engine.
///
/// `args` carries exactly one element: the store directory the main app was
/// initialised with. The outcome is reported on
/// [scheduledScriptWakeupsHeadlessChannelName] so the worker can finish.
@pragma('vm:entry-point')
Future<void> scheduledScriptWakeupMain(List<String> args) async {
  WidgetsFlutterBinding.ensureInitialized();
  const headless = MethodChannel(scheduledScriptWakeupsHeadlessChannelName);
  try {
    if (args.length != 1 || args.single.isEmpty) {
      throw ArgumentError.value(
        args,
        'args',
        'expected exactly one argument: the store directory',
      );
    }
    await RustLib.init(externalLibrary: resolveNativeFlmFfiExternalLibrary());
    await frb_app.initApp(
      cfg: AppConfig(storeDir: args.single, autoTitle: false),
    );
    await const FlutterHostDeviceBridge().syncNativeTelemetry();
    final fired = await frb_wakeups.fireDueScheduledTasks();
    await const FlutterHostDeviceBridge().drainSideEffectsAndPollEvents(
      refreshDeviceStatus: false,
    );
    final plan = await frb_wakeups.scheduledScriptWakeupPlan();
    await headless.invokeMethod<void>(
      ScheduledScriptHeadlessMethod.done.wireName,
      <String, Object?>{
        ScheduledScriptWakeupKeys.firedTaskIds: fired,
        ScheduledScriptWakeupKeys.nextDueAtMs: plan.nextDueAtMs?.toInt(),
      },
    );
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[ScheduledScriptWakeups] scheduledScriptWakeupMain failed: $err\n$stackTrace',
    );
    // The worker owns the process outcome; report and let it mark the run failed.
    await headless.invokeMethod<void>(
      ScheduledScriptHeadlessMethod.failed.wireName,
      <String, Object?>{ScheduledScriptWakeupKeys.message: '$err\n$stackTrace'},
    );
  }
}

/// Headless side-effect flush entrypoint invoked after zero-VM JNI
/// `nativeFireDueScheduledTasks` only when a scheduled Python script queued
/// native OS device side effects (`CalendarContract`, intents, Live Activities).
@pragma('vm:entry-point')
Future<void> flushDeviceSideEffectsHeadlessMain(List<String> args) async {
  WidgetsFlutterBinding.ensureInitialized();
  const headless = MethodChannel(scheduledScriptWakeupsHeadlessChannelName);
  try {
    await RustLib.init(externalLibrary: resolveNativeFlmFfiExternalLibrary());
    await const FlutterHostDeviceBridge().drainSideEffectsAndPollEvents(
      refreshDeviceStatus: false,
    );
    await headless.invokeMethod<void>(
      ScheduledScriptHeadlessMethod.done.wireName,
      <String, Object?>{
        ScheduledScriptWakeupKeys.firedTaskIds: const <String>[],
        ScheduledScriptWakeupKeys.nextDueAtMs: null,
      },
    );
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[ScheduledScriptWakeups] flushDeviceSideEffectsHeadlessMain failed: $err\n$stackTrace',
    );
    await headless.invokeMethod<void>(
      ScheduledScriptHeadlessMethod.failed.wireName,
      <String, Object?>{ScheduledScriptWakeupKeys.message: '$err\n$stackTrace'},
    );
  }
}
