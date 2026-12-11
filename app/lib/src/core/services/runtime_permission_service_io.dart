import 'dart:async';
import 'dart:io' show Platform;

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import 'runtime_permission_service.dart';

bool _isTestEnvironment() =>
    Platform.environment['FLUTTER_TEST'] == 'true' ||
    Zone.current[#test.declarer] != null;

/// MethodChannel used by Android (`MainActivity.kt`) and iOS (`AppDelegate.swift`)
/// for Just-In-Time (JIT) runtime permission checks and prompts.
const MethodChannel runtimePermissionChannel = MethodChannel(
  'com.ferrislm.app/runtime_permissions',
);

/// Native IO implementation of [RuntimePermissionService] for Android, iOS, and Desktop.
class IoRuntimePermissionService implements RuntimePermissionService {
  const IoRuntimePermissionService({
    MethodChannel channel = runtimePermissionChannel,
    TargetPlatform? platformOverride,
  })  : _channel = channel,
        _platformOverride = platformOverride;

  final MethodChannel _channel;
  final TargetPlatform? _platformOverride;

  TargetPlatform get _platform => _platformOverride ?? defaultTargetPlatform;

  RuntimePermissionSurface get _surface {
    return switch (_platform) {
      TargetPlatform.android => RuntimePermissionSurface.android,
      TargetPlatform.iOS => RuntimePermissionSurface.ios,
      TargetPlatform.linux ||
      TargetPlatform.macOS ||
      TargetPlatform.windows ||
      TargetPlatform.fuchsia =>
        RuntimePermissionSurface.desktopNative,
    };
  }

  @override
  Future<RuntimePermissionOutcome> checkPermission(
    RuntimePermissionKind kind,
  ) async {
    return _invokeChannel(method: 'checkPermission', kind: kind);
  }

  @override
  Future<RuntimePermissionOutcome> ensurePermission(
    RuntimePermissionKind kind,
  ) async {
    return _invokeChannel(method: 'requestPermission', kind: kind);
  }

  Future<RuntimePermissionOutcome> _invokeChannel({
    required String method,
    required RuntimePermissionKind kind,
  }) async {
    final RuntimePermissionSurface surface = _surface;
    if (surface == RuntimePermissionSurface.desktopNative ||
        (_platformOverride == null && _isTestEnvironment())) {
      return RuntimePermissionOutcome(
        kind: kind,
        status: RuntimePermissionGrantStatus.granted,
        surface: surface,
      );
    }

    try {
      final Map<Object?, Object?>? reply =
          await _channel.invokeMethod<Map<Object?, Object?>>(
        method,
        <String, Object?>{
          'kind': kind.wireName,
          'androidPermissions': kind.androidPermissions,
          'iosPermissionKey': kind.iosPermissionKey,
        },
      );
      if (reply == null) {
        debugPrint(
          '[IoRuntimePermissionService] Null reply in $method(${kind.wireName}); failing closed as denied',
        );
        return RuntimePermissionOutcome(
          kind: kind,
          status: RuntimePermissionGrantStatus.denied,
          surface: surface,
          message:
              '${kind.displayName} permission check returned no response from host platform.',
        );
      }
      final String statusRaw = (reply['status'] as String?) ??
          RuntimePermissionGrantStatus.denied.wireName;
      final String? message = reply['message'] as String?;
      return RuntimePermissionOutcome(
        kind: kind,
        status: RuntimePermissionGrantStatus.fromWire(statusRaw),
        surface: surface,
        message: message,
      );
    } on PlatformException catch (err, stackTrace) {
      debugPrint(
        '[IoRuntimePermissionService] PlatformException in $method(${kind.wireName}): $err\n$stackTrace',
      );
      return RuntimePermissionOutcome(
        kind: kind,
        status: RuntimePermissionGrantStatus.denied,
        surface: surface,
        message: err.message ?? '${kind.displayName} permission denied.',
      );
    } on MissingPluginException catch (err, stackTrace) {
      debugPrint(
        '[IoRuntimePermissionService] MissingPluginException in $method(${kind.wireName}): $err\n$stackTrace',
      );
      return RuntimePermissionOutcome(
        kind: kind,
        status: RuntimePermissionGrantStatus.denied,
        surface: surface,
        message:
            '${kind.displayName} permission bridge is unavailable on this platform.',
      );
    }
  }
}

RuntimePermissionService createRuntimePermissionService() =>
    const IoRuntimePermissionService();
