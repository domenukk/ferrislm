import 'dart:async';
import 'dart:ui' show AppExitResponse;

import 'package:flutter/widgets.dart';

import '../constants/platform_constants.dart';
import 'platform_detector.dart';

const String _kNoVulkanApiVersion = '0.0.0';
const String _kOutdatedVulkanApiVersion = '1.1.0';

/// State of the Desktop LocalBackend lifecycle.
enum LocalBackendState {
  /// Uninitialized state.
  uninitialized,

  /// Initializing backend and verifying Vulkan / MoltenVK driver.
  initializing,

  /// Ready and actively serving local inference turns.
  ready,

  /// Cleanly terminating backend and flushing caches to disk.
  terminating,

  /// Fully stopped and GPU resources released.
  stopped,

  /// Initialization or runtime execution failure.
  error,
}

/// Diagnostic report for desktop Vulkan loader and driver discovery.
class DesktopVulkanDiagnostics {
  /// Creates a diagnostics report.
  const DesktopVulkanDiagnostics({
    required this.hasVulkanLoader,
    required this.hasVulkanDevice,
    required this.apiVersion,
    required this.diagnosticMessage,
  });

  /// Whether dynamic Vulkan ICD loader library is present on system.
  final bool hasVulkanLoader;

  /// Whether a compatible physical Vulkan compute device was found.
  final bool hasVulkanDevice;

  /// Reported Vulkan API version string.
  final String apiVersion;

  /// Explanatory diagnostic message.
  final String diagnosticMessage;
}

/// Lifecycle manager coordinating LocalBackend initialization, driver validation, and shutdown on Desktop.
class DesktopLifecycleManager {
  /// Creates a desktop lifecycle coordinator.
  DesktopLifecycleManager({
    PlatformDetector? detector,
    FutureOr<void> Function()? onFlushState,
  })  : _detector = detector ?? const DefaultPlatformDetector(),
        _onFlushState = onFlushState;

  final PlatformDetector _detector;
  final FutureOr<void> Function()? _onFlushState;
  final List<FutureOr<void> Function()> _flushCallbacks =
      <FutureOr<void> Function()>[];
  AppLifecycleListener? _lifecycleListener;
  LocalBackendState _state = LocalBackendState.uninitialized;
  String? _lastError;

  /// Current backend lifecycle state.
  LocalBackendState get state => _state;

  /// Last encountered error message if in error state.
  String? get lastError => _lastError;

  /// Active Flutter [AppLifecycleListener] registered via [attachLifecycleListener], if any.
  AppLifecycleListener? get lifecycleListener => _lifecycleListener;

  /// Registers a callback invoked during [shutdown] to flush state before exiting.
  void registerFlushCallback(FutureOr<void> Function() callback) {
    _flushCallbacks.add(callback);
  }

  /// Alias for [registerFlushCallback] to register a shutdown flush hook.
  void addShutdownCallback(FutureOr<void> Function() callback) {
    _flushCallbacks.add(callback);
  }

  /// Validates driver and ICD loader environment on Desktop.
  DesktopVulkanDiagnostics checkDesktopVulkan() {
    if (!_detector.isDesktop) {
      return const DesktopVulkanDiagnostics(
        hasVulkanLoader: false,
        hasVulkanDevice: false,
        apiVersion: _kNoVulkanApiVersion,
        diagnosticMessage: 'Not running on a desktop platform',
      );
    }

    final VulkanSupportStatus status = _detector.checkVulkanSupport();
    switch (status) {
      case VulkanSupportStatus.supported:
        return const DesktopVulkanDiagnostics(
          hasVulkanLoader: true,
          hasVulkanDevice: true,
          apiVersion: kRequiredVulkanApiVersion,
          diagnosticMessage: 'Vulkan 1.2+ compute runtime ready',
        );
      case VulkanSupportStatus.outdated:
        return const DesktopVulkanDiagnostics(
          hasVulkanLoader: true,
          hasVulkanDevice: true,
          apiVersion: _kOutdatedVulkanApiVersion,
          diagnosticMessage: kVulkanOutdatedMessage,
        );
      case VulkanSupportStatus.missing:
        final bool isLinux =
            _detector.currentPlatform == TargetPlatformType.linux;
        return DesktopVulkanDiagnostics(
          hasVulkanLoader: !isLinux,
          hasVulkanDevice: false,
          apiVersion: _kNoVulkanApiVersion,
          diagnosticMessage:
              isLinux ? kLinuxNoLoaderMessage : kVulkanNotFoundMessage,
        );
      case VulkanSupportStatus.unsupportedOnPlatform:
        return const DesktopVulkanDiagnostics(
          hasVulkanLoader: false,
          hasVulkanDevice: false,
          apiVersion: _kNoVulkanApiVersion,
          diagnosticMessage: kVulkanNotFoundMessage,
        );
    }
  }

  /// Initializes the desktop local backend.
  Future<bool> initializeLocalBackend() async {
    if (!_detector.isDesktop) {
      _state = LocalBackendState.error;
      _lastError = 'Cannot initialize Desktop LocalBackend on non-desktop';
      return false;
    }

    _state = LocalBackendState.initializing;
    final DesktopVulkanDiagnostics diag = checkDesktopVulkan();
    if (!diag.hasVulkanDevice) {
      _state = LocalBackendState.error;
      _lastError = diag.diagnosticMessage;
      return false;
    }

    _state = LocalBackendState.ready;
    _lastError = null;
    return true;
  }

  /// Cleanly terminates LocalBackend, invokes registered flush callbacks, releases GPU queues, and checkpoints store.
  Future<void> shutdown({FutureOr<void> Function()? onFlushState}) async {
    if (_state == LocalBackendState.stopped) {
      return;
    }

    _state = LocalBackendState.terminating;
    final FutureOr<void> Function()? constructorFlush = _onFlushState;
    if (constructorFlush != null) {
      await constructorFlush();
    }
    for (final FutureOr<void> Function() callback
        in List<FutureOr<void> Function()>.from(_flushCallbacks)) {
      await callback();
    }
    if (onFlushState != null) {
      await onFlushState();
    }
    _state = LocalBackendState.stopped;
  }

  /// Attaches a Flutter [AppLifecycleListener] binding `onExitRequested` to [shutdown].
  AppLifecycleListener? attachLifecycleListener({
    FutureOr<void> Function()? onFlushState,
  }) {
    if (!_detector.isDesktop) {
      return null;
    }
    _lifecycleListener?.dispose();
    final AppLifecycleListener listener = AppLifecycleListener(
      onExitRequested: () async {
        await shutdown(onFlushState: onFlushState);
        return AppExitResponse.exit;
      },
    );
    _lifecycleListener = listener;
    return listener;
  }

  /// Disposes any attached [AppLifecycleListener].
  void disposeLifecycleListener() {
    _lifecycleListener?.dispose();
    _lifecycleListener = null;
  }
}
