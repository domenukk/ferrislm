import 'dart:io' show exit;

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../constants/platform_constants.dart';
import '../services/workspace_server_foreground_coordinator.dart';
import 'platform_detector.dart';

/// Canonical MethodChannel name for the Android foreground service (`MainActivity.SERVICE_CHANNEL`).
const String kAndroidServiceChannelName = 'com.ferrislm.app/service';

const MethodChannel _kAndroidServiceChannel = MethodChannel(
  kAndroidServiceChannelName,
);

/// Verification result from the Android Vulkan 1.2 launch gate.
class VulkanLaunchGateResult {
  /// Creates a launch gate evaluation result.
  const VulkanLaunchGateResult({
    required this.isPassed,
    required this.canRunLocal,
    required this.message,
  });

  /// Whether the launch check succeeded without warnings.
  final bool isPassed;

  /// Whether LocalBackend can be legally executed.
  final bool canRunLocal;

  /// User-visible status or warning message.
  final String message;
}

/// Vulkan 1.2 launch gate preventing runtime crashes on unsupported devices.
class AndroidVulkanLaunchGate {
  /// Creates a Vulkan launch gate evaluator.
  const AndroidVulkanLaunchGate();

  /// Evaluates device Vulkan capabilities before starting local inference.
  VulkanLaunchGateResult evaluate(PlatformDetector detector) {
    if (detector.currentPlatform != TargetPlatformType.android) {
      return const VulkanLaunchGateResult(
        isPassed: true,
        canRunLocal: true,
        message: 'Non-Android platform',
      );
    }

    final VulkanSupportStatus status = detector.checkVulkanSupport();
    switch (status) {
      case VulkanSupportStatus.supported:
        return const VulkanLaunchGateResult(
          isPassed: true,
          canRunLocal: true,
          message: 'Vulkan 1.2+ verified',
        );
      case VulkanSupportStatus.outdated:
        return const VulkanLaunchGateResult(
          isPassed: false,
          canRunLocal: false,
          message: kVulkanOutdatedMessage,
        );
      case VulkanSupportStatus.missing:
      case VulkanSupportStatus.unsupportedOnPlatform:
        return const VulkanLaunchGateResult(
          isPassed: false,
          canRunLocal: false,
          message: kVulkanNotFoundMessage,
        );
    }
  }

  /// Evaluates Vulkan support and verifies requirements, with optional hard exit.
  VulkanLaunchGateResult verifyOrExit(
    PlatformDetector detector, {
    bool enforceExit = false,
  }) {
    final VulkanLaunchGateResult result = evaluate(detector);
    if (!result.isPassed &&
        enforceExit &&
        detector.currentPlatform == TargetPlatformType.android) {
      exit(1);
    }
    return result;
  }
}

/// Foreground service manager for ongoing background generation turns on Android.
class AndroidForegroundServiceManager {
  /// Creates an Android foreground service manager.
  AndroidForegroundServiceManager({
    MethodChannel channel = _kAndroidServiceChannel,
    String? defaultOwnerKey,
  })  : _channel = channel,
        _defaultOwnerKey = _normalizeOwnerKey(defaultOwnerKey);

  static const String _kMethodStartTurnService = 'startTurnService';
  static const String _kMethodStopTurnService = 'stopTurnService';
  static const String _kArgTurnId = 'turnId';
  static const String _kArgOwnerKey = 'ownerKey';
  static const String _kArgForceStopAll = 'forceStopAll';

  static String? _normalizeOwnerKey(String? raw) {
    if (raw == null) {
      return null;
    }
    final String trimmed = raw.trim();
    return trimmed.isEmpty ? null : trimmed;
  }

  final MethodChannel _channel;
  final String? _defaultOwnerKey;
  final Set<String> _activeTurnIds = <String>{};
  final Map<String, String> _ownerKeyByTurnId = <String, String>{};
  final Map<String, Set<String>> _turnIdsByOwnerKey = <String, Set<String>>{};
  bool _isActive = false;
  String? _activeTurnId;
  String? _pendingStartOwnerKey;
  String? _pendingStopOwnerKey;
  bool _pendingForceStopAll = false;

  /// Whether foreground service is currently running.
  bool get isActive => _isActive;

  /// Active turn identifier bound to foreground notification.
  String? get activeTurnId => _activeTurnId;

  /// Number of concurrent tracked turns keeping the foreground service alive.
  int get activeTurnCount => _activeTurnIds.length;

  /// Currently tracked explicit native FGS owner keys.
  Set<String> get activeOwnerKeys =>
      Set<String>.unmodifiable(_turnIdsByOwnerKey.keys);

  /// Declared service type (`dataSync`).
  String get serviceType => kAndroidForegroundServiceType;

  /// Notification channel identifier.
  String get channelId => kAndroidForegroundNotificationChannelId;

  /// Starts the `dataSync` foreground service with persistent notification,
  /// refcounting [turnId] so concurrent turns/downloads do not prematurely tear it down.
  Future<void> startTurnService(String turnId) async {
    final String? effectiveOwnerKey = _pendingStartOwnerKey ?? _defaultOwnerKey;
    _activeTurnIds.add(turnId);
    if (effectiveOwnerKey != null) {
      final String? previousOwner = _ownerKeyByTurnId[turnId];
      if (previousOwner != null && previousOwner != effectiveOwnerKey) {
        final Set<String>? prevSet = _turnIdsByOwnerKey[previousOwner];
        prevSet?.remove(turnId);
        if (prevSet != null && prevSet.isEmpty) {
          _turnIdsByOwnerKey.remove(previousOwner);
        }
      }
      _ownerKeyByTurnId[turnId] = effectiveOwnerKey;
      _turnIdsByOwnerKey
          .putIfAbsent(effectiveOwnerKey, () => <String>{})
          .add(turnId);
    }
    _isActive = true;
    _activeTurnId = turnId;
    final Map<String, dynamic> args = <String, dynamic>{
      _kArgTurnId: turnId,
      if (effectiveOwnerKey != null) _kArgOwnerKey: effectiveOwnerKey,
    };
    try {
      await _channel.invokeMethod<bool>(_kMethodStartTurnService, args);
    } catch (err, stackTrace) {
      debugPrint(
        'startTurnService channel invocation unavailable: $err\n$stackTrace',
      );
    }
  }

  /// Starts the `dataSync` foreground service scoped to a distinct native [ownerKey]
  /// (for example `download:<modelId>`), so concurrent turns and downloads never
  /// clobber each other's native FGS refcount.
  Future<void> startTurnServiceForOwner(
    String turnId, {
    required String ownerKey,
  }) async {
    final String? previousOwner = _pendingStartOwnerKey;
    _pendingStartOwnerKey = _normalizeOwnerKey(ownerKey);
    final Future<void> pendingCall;
    try {
      pendingCall = startTurnService(turnId);
    } finally {
      _pendingStartOwnerKey = previousOwner;
    }
    await pendingCall;
  }

  /// Releases a specific [turnId] and stops the foreground service only once no tracked turns remain active.
  Future<void> stopTurnServiceForId(String turnId) async {
    final String? ownerKey = _ownerKeyByTurnId.remove(turnId);
    if (ownerKey != null) {
      final Set<String>? ownedTurns = _turnIdsByOwnerKey[ownerKey];
      ownedTurns?.remove(turnId);
      if (ownedTurns != null && ownedTurns.isEmpty) {
        _turnIdsByOwnerKey.remove(ownerKey);
      }
    }
    _activeTurnIds.remove(turnId);
    if (_activeTurnIds.isNotEmpty) {
      _activeTurnId = _activeTurnIds.last;
      if (ownerKey != null && !_turnIdsByOwnerKey.containsKey(ownerKey)) {
        try {
          await _channel.invokeMethod<bool>(
            _kMethodStopTurnService,
            <String, dynamic>{_kArgOwnerKey: ownerKey},
          );
        } catch (err, stackTrace) {
          debugPrint(
            'stopTurnServiceForId channel invocation unavailable: $err\n$stackTrace',
          );
        }
      }
      return;
    }
    if (ownerKey != null) {
      await stopTurnServiceForOwner(ownerKey);
    } else {
      await stopTurnService();
    }
  }

  /// Releases a specific native FGS [ownerKey] (or force-stops all native FGS
  /// owners when [forceStopAll] is true) while keeping unrelated concurrent
  /// owners such as active chat turns or parallel downloads alive.
  Future<void> stopTurnServiceForOwner(
    String ownerKey, {
    bool forceStopAll = false,
  }) async {
    final String? previousOwner = _pendingStopOwnerKey;
    final bool previousForce = _pendingForceStopAll;
    _pendingStopOwnerKey = _normalizeOwnerKey(ownerKey);
    _pendingForceStopAll = forceStopAll;
    final Future<void> pendingCall;
    try {
      pendingCall = stopTurnService();
    } finally {
      _pendingStopOwnerKey = previousOwner;
      _pendingForceStopAll = previousForce;
    }
    await pendingCall;
  }

  /// Stops the foreground service for the active default turn owner (or only
  /// the scoped owner when invoked via [stopTurnServiceForOwner]).
  Future<void> stopTurnService() async {
    final String? scopedOwnerKey = _pendingStopOwnerKey ?? _defaultOwnerKey;
    final bool forceStopAll = _pendingForceStopAll;
    if (forceStopAll) {
      _activeTurnIds.clear();
      _ownerKeyByTurnId.clear();
      _turnIdsByOwnerKey.clear();
    } else if (scopedOwnerKey != null) {
      final Set<String>? ownedTurnIds =
          _turnIdsByOwnerKey.remove(scopedOwnerKey);
      if (ownedTurnIds != null) {
        for (final String ownedTurnId in ownedTurnIds) {
          _activeTurnIds.remove(ownedTurnId);
          _ownerKeyByTurnId.remove(ownedTurnId);
        }
      }
      if (_activeTurnIds.remove(scopedOwnerKey)) {
        _ownerKeyByTurnId.remove(scopedOwnerKey);
      }
    } else {
      _activeTurnIds.removeWhere(
        (String turnId) => !_ownerKeyByTurnId.containsKey(turnId),
      );
    }

    if (_activeTurnIds.isEmpty) {
      _isActive = false;
      _activeTurnId = null;
    } else {
      _isActive = true;
      _activeTurnId = _activeTurnIds.last;
    }

    if (!_isActive) {
      await WorkspaceServerForegroundCoordinator.instance.syncIfAndroid();
    }
    try {
      if (forceStopAll) {
        await _channel.invokeMethod<bool>(
          _kMethodStopTurnService,
          const <String, dynamic>{_kArgForceStopAll: true},
        );
      } else if (scopedOwnerKey != null) {
        await _channel.invokeMethod<bool>(
          _kMethodStopTurnService,
          <String, dynamic>{_kArgOwnerKey: scopedOwnerKey},
        );
      } else {
        await _channel.invokeMethod<bool>(_kMethodStopTurnService);
      }
    } catch (err, stackTrace) {
      debugPrint(
        'stopTurnService channel invocation unavailable: $err\n$stackTrace',
      );
    }
  }
}

/// Why an [AndroidWorkManagerBridge] request could not be delivered to WorkManager.
enum AndroidWorkManagerFailure {
  /// A required argument was empty; nothing was sent to the host.
  invalidArguments('a required argument was empty'),

  /// No Android host implements the service channel on this platform.
  missingPlugin('no Android service channel is registered on this platform'),

  /// The host answered `null`; `MainActivity` always returns a Boolean, so this is a
  /// broken contract rather than an implicit success.
  nullResult('the Android service channel returned null instead of a Boolean'),

  /// The host raised a `PlatformException`.
  platformError('the Android service channel raised a platform error');

  const AndroidWorkManagerFailure(this.description);

  /// Human-readable explanation for logs and UI.
  final String description;
}

/// Outcome of a WorkManager enqueue/cancel request.
sealed class AndroidWorkManagerOutcome {
  const AndroidWorkManagerOutcome();
}

/// WorkManager accepted the request (`true` from the host).
final class AndroidWorkManagerAccepted extends AndroidWorkManagerOutcome {
  const AndroidWorkManagerAccepted();
}

/// WorkManager declined the request (`false` from the host).
final class AndroidWorkManagerRejected extends AndroidWorkManagerOutcome {
  const AndroidWorkManagerRejected();
}

/// The request never reached WorkManager; see [failure] and [detail].
final class AndroidWorkManagerUnavailable extends AndroidWorkManagerOutcome {
  const AndroidWorkManagerUnavailable(this.failure, {required this.detail});

  /// Typed failure category.
  final AndroidWorkManagerFailure failure;

  /// Diagnostic detail (exception text or offending argument name).
  final String detail;
}

/// Model download background job coordinator via Android WorkManager.
class AndroidWorkManagerBridge {
  /// Creates an Android WorkManager bridge.
  const AndroidWorkManagerBridge({
    MethodChannel channel = _kAndroidServiceChannel,
  }) : _channel = channel;

  final MethodChannel _channel;

  /// Tag associated with model acquisition jobs.
  String get downloadTag => kAndroidWorkManagerDownloadTag;

  /// Enqueues a resumable background download task.
  Future<AndroidWorkManagerOutcome> enqueueModelDownload({
    required String modelId,
    required String downloadUrl,
    required String destinationPath,
    bool allowMetered = false,
  }) {
    final String? emptyArgument = switch ((
      modelId.isEmpty,
      downloadUrl.isEmpty,
      destinationPath.isEmpty,
    )) {
      (true, _, _) => 'modelId',
      (_, true, _) => 'downloadUrl',
      (_, _, true) => 'destinationPath',
      (false, false, false) => null,
    };
    if (emptyArgument != null) {
      return Future<AndroidWorkManagerOutcome>.value(
        AndroidWorkManagerUnavailable(
          AndroidWorkManagerFailure.invalidArguments,
          detail: emptyArgument,
        ),
      );
    }
    return _invokeBoolean('enqueueModelDownload', <String, dynamic>{
      'modelId': modelId,
      'downloadUrl': downloadUrl,
      'destinationPath': destinationPath,
      'allowMetered': allowMetered,
    });
  }

  /// Cancels an enqueued or active download task.
  Future<AndroidWorkManagerOutcome> cancelModelDownload(String modelId) {
    if (modelId.isEmpty) {
      return Future<AndroidWorkManagerOutcome>.value(
        const AndroidWorkManagerUnavailable(
          AndroidWorkManagerFailure.invalidArguments,
          detail: 'modelId',
        ),
      );
    }
    return _invokeBoolean('cancelModelDownload', <String, dynamic>{
      'modelId': modelId,
    });
  }

  /// Invokes a Boolean-returning service method and maps every non-Boolean answer to a
  /// typed [AndroidWorkManagerUnavailable].
  Future<AndroidWorkManagerOutcome> _invokeBoolean(
    String method,
    Map<String, dynamic> arguments,
  ) async {
    try {
      final bool? res = await _channel.invokeMethod<bool>(method, arguments);
      return switch (res) {
        true => const AndroidWorkManagerAccepted(),
        false => const AndroidWorkManagerRejected(),
        null => AndroidWorkManagerUnavailable(
            AndroidWorkManagerFailure.nullResult,
            detail: method,
          ),
      };
    } on MissingPluginException catch (err, stackTrace) {
      debugPrint(
        '[AndroidService] MissingPluginException in _invokeBoolean($method): $err\n$stackTrace',
      );
      return AndroidWorkManagerUnavailable(
        AndroidWorkManagerFailure.missingPlugin,
        detail: '$method: $err',
      );
    } on PlatformException catch (err, stackTrace) {
      debugPrint(
        '[AndroidService] PlatformException in _invokeBoolean($method): $err\n$stackTrace',
      );
      return AndroidWorkManagerUnavailable(
        AndroidWorkManagerFailure.platformError,
        detail: '$method: ${err.code} ${err.message ?? ''}'.trimRight(),
      );
    }
  }
}

/// Page size alignment verifier for Android 15 (16 KiB page size compliance).
class AndroidPageSizeVerifier {
  /// Creates a page size compliance verifier.
  const AndroidPageSizeVerifier({int pageSizeBytes = kAndroid16KiBPageSize})
      : _pageSizeBytes = pageSizeBytes;

  final int _pageSizeBytes;

  /// Active page size in bytes.
  int get pageSizeBytes => _pageSizeBytes;

  /// Whether the page size complies with Android 15 16 KiB requirements.
  bool get is16KiBCompliant => _pageSizeBytes >= kAndroid16KiBPageSize;

  /// Verifies whether an offset or address is aligned to page boundary.
  bool isPageAligned(int offset) {
    if (offset < 0) {
      return false;
    }
    return (offset % _pageSizeBytes) == 0;
  }
}

/// Riverpod provider exposing the shared [AndroidForegroundServiceManager].
final androidForegroundServiceProvider =
    Provider<AndroidForegroundServiceManager>((Ref _) {
  return AndroidForegroundServiceManager();
});

/// Riverpod provider exposing the shared [AndroidWorkManagerBridge].
final androidWorkManagerBridgeProvider = Provider<AndroidWorkManagerBridge>(
  (Ref _) => const AndroidWorkManagerBridge(),
);
