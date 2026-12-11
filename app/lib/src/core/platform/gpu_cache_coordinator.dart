import 'dart:async';
import 'package:flutter/widgets.dart';

/// Function signature for flushing native GPU pipeline and shader caches.
typedef GpuCacheFlushCallback = FutureOr<void> Function();

/// Coordinates GPU pipeline cache persistence across application lifecycle transitions (`L153.D.2`).
///
/// Attaches an [AppLifecycleListener] to flush on-disk GPU pipeline caches when the app is
/// paused, hidden, or detached, preventing lost compilation state on sudden termination.
final class GpuCacheCoordinator {
  GpuCacheCoordinator({
    required this.onFlush,
  });

  /// The callback that flushes GPU caches (e.g. `flushGpuCaches()`).
  final GpuCacheFlushCallback onFlush;

  AppLifecycleListener? _listener;
  int _flushCount = 0;

  /// Returns the total number of times GPU caches were flushed.
  int get flushCount => _flushCount;

  /// Attaches the lifecycle listener to begin monitoring application state transitions.
  void attach() {
    _listener?.dispose();
    _listener = AppLifecycleListener(
      onHide: _handleLifecycleFlush,
      onPause: _handleLifecycleFlush,
      onDetach: _handleLifecycleFlush,
    );
  }

  /// Triggers a manual flush of GPU caches.
  Future<void> flush() async {
    _flushCount++;
    await onFlush();
  }

  void _handleLifecycleFlush() {
    unawaited(flush());
  }

  /// Disposes the lifecycle listener.
  void dispose() {
    _listener?.dispose();
    _listener = null;
  }
}
