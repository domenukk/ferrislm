import 'dart:async';

import 'package:flutter/widgets.dart';

import '../constants/platform_constants.dart';
import 'platform_detector.dart';

const int _kBytesPerMebibyte = 1024 * 1024;
const int _kIosRamCeilingMib = 6144;

/// State transitions for iOS lifecycle management.
enum IosExecutionState {
  /// Actively processing inference in foreground.
  active,

  /// Finishing the currently in-flight token after background transition.
  finishingToken,

  /// Saving conversation state snapshot to storage.
  checkpointing,

  /// GPU compute stopped cleanly; waiting in background.
  paused,

  /// Re-establishing GPU resources after foreground transition.
  resuming,

  /// Fully halted.
  stopped,
}

/// Device memory budget evaluation result on iOS.
class IosMemoryAssessment {
  /// Creates a memory assessment.
  const IosMemoryAssessment({
    required this.totalRamBytes,
    required this.isConstrained,
    required this.shouldDefaultToRemote,
    this.isIosRam6GbCeiling = false,
    this.warningMessage,
  });

  /// Total physical RAM on device in bytes.
  final int totalRamBytes;

  /// Total physical RAM on device in MiB (`totalRamMb`).
  int get totalRamMb => totalRamBytes ~/ _kBytesPerMebibyte;

  /// Whether device is at or below the 6 GB ceiling.
  final bool isConstrained;

  /// Whether this iOS device is at or below the 6 GB physical RAM ceiling (`totalRamMb <= 6144`).
  final bool isIosRam6GbCeiling;

  /// Whether app should advise/default to RemoteBackend.
  final bool shouldDefaultToRemote;

  /// Explanatory warning message if constrained.
  final String? warningMessage;
}

/// Lifecycle handler enforcing iOS constraints: 6 GB memory budget & honest background stop.
class IosLifecycleHandler {
  /// Creates an iOS lifecycle handler.
  IosLifecycleHandler({
    PlatformDetector? detector,
    this.onSuspendGpuDrain,
    this.onBackgroundCheckpoint,
  }) : _detector = detector ?? const DefaultPlatformDetector();

  final PlatformDetector _detector;

  /// Optional callback invoked when suspending to drain in-flight Metal GPU command queues.
  final FutureOr<void> Function()? onSuspendGpuDrain;

  /// Optional callback invoked when entering background to checkpoint state.
  final FutureOr<void> Function()? onBackgroundCheckpoint;

  AppLifecycleListener? _lifecycleListener;
  IosExecutionState _state = IosExecutionState.active;

  /// Current execution state.
  IosExecutionState get state => _state;

  /// Active Flutter [AppLifecycleListener] registered via [attachLifecycleListener], if any.
  AppLifecycleListener? get lifecycleListener => _lifecycleListener;

  /// Metal GPU command submission in background is strictly forbidden.
  bool get isBackgroundGpuAllowed => false;

  /// Whether actual probed RAM on iOS is at or below the 6 GB ceiling (`totalRamMb <= 6144`).
  bool get isIosRam6GbCeiling => assessMemory().isIosRam6GbCeiling;

  /// Evaluates memory ceiling (6 GB) on iOS device from actual probed RAM (`totalRamMb <= 6144`).
  IosMemoryAssessment assessMemory() {
    final int ramBytes = _detector.getDeviceMemoryBytes();
    final int totalRamMb = ramBytes ~/ _kBytesPerMebibyte;
    final bool isCeiling = totalRamMb <= _kIosRamCeilingMib ||
        ramBytes <= kIosMemoryBudgetCeilingBytes;
    final bool isIosCeiling =
        (_detector.currentPlatform == TargetPlatformType.ios &&
                totalRamMb <= _kIosRamCeilingMib) ||
            isCeiling;

    return IosMemoryAssessment(
      totalRamBytes: ramBytes,
      isConstrained: isCeiling,
      isIosRam6GbCeiling: isIosCeiling,
      shouldDefaultToRemote: isCeiling,
      warningMessage: isCeiling ? kIosMemoryWarningMessage : null,
    );
  }

  /// Handles `didEnterBackground`: finishes in-flight token, checkpoints, stops GPU cleanly.
  Future<void> didEnterBackground({
    FutureOr<void> Function()? onFinishToken,
    FutureOr<void> Function()? onCheckpoint,
    FutureOr<void> Function()? onBackgroundCheckpoint,
    FutureOr<void> Function()? onSuspendGpuDrain,
    void Function()? onStopGpu,
  }) async {
    if (_detector.currentPlatform != TargetPlatformType.ios) {
      return;
    }

    _state = IosExecutionState.finishingToken;
    if (onFinishToken != null) {
      await onFinishToken();
    }
    final FutureOr<void> Function()? gpuDrain =
        onSuspendGpuDrain ?? this.onSuspendGpuDrain;
    if (gpuDrain != null) {
      await gpuDrain();
    }

    _state = IosExecutionState.checkpointing;
    final FutureOr<void> Function()? checkpoint =
        onCheckpoint ?? onBackgroundCheckpoint ?? this.onBackgroundCheckpoint;
    if (checkpoint != null) {
      await checkpoint();
    }

    _state = IosExecutionState.paused;
    if (onStopGpu != null) {
      onStopGpu();
    }
  }

  /// Handles `willEnterForeground`: restores GPU context and allows resumption.
  Future<void> willEnterForeground({
    Future<void> Function()? onResumeGpu,
  }) async {
    if (_state != IosExecutionState.paused) {
      return;
    }

    _state = IosExecutionState.resuming;
    if (onResumeGpu != null) {
      await onResumeGpu();
    }
    _state = IosExecutionState.active;
  }

  /// Attaches Flutter AppLifecycleListener binding to coordinate background transitions.
  AppLifecycleListener? attachLifecycleListener({
    FutureOr<void> Function()? onFinishToken,
    FutureOr<void> Function()? onCheckpoint,
    FutureOr<void> Function()? onBackgroundCheckpoint,
    FutureOr<void> Function()? onSuspendGpuDrain,
    void Function()? onStopGpu,
    Future<void> Function()? onResumeGpu,
  }) {
    if (_detector.currentPlatform != TargetPlatformType.ios) {
      return null;
    }
    _lifecycleListener?.dispose();
    final AppLifecycleListener listener = AppLifecycleListener(
      onHide: () => didEnterBackground(
        onFinishToken: onFinishToken,
        onCheckpoint: onCheckpoint,
        onBackgroundCheckpoint: onBackgroundCheckpoint,
        onSuspendGpuDrain: onSuspendGpuDrain,
        onStopGpu: onStopGpu,
      ),
      onShow: () => willEnterForeground(onResumeGpu: onResumeGpu),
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
