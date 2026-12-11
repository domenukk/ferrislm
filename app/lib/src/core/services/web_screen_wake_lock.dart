import 'dart:async';

import 'package:flutter/foundation.dart';

import 'web_screen_wake_lock_stub.dart'
    if (dart.library.js_interop) 'web_screen_wake_lock_web.dart';

/// Centralized constants for [WebScreenWakeLockController].
@immutable
abstract final class WebScreenWakeLockConstants {
  static const String wakeLockTypeScreen = 'screen';
  static const String visibilityChangeEvent = 'visibilitychange';
  static const String sentinelReleaseEvent = 'release';
  static const String visibilityStateVisible = 'visible';
}

/// Observed state of the browser Screen Wake Lock sentinel.
enum ScreenWakeLockState {
  /// Zero active holds; sentinel is released and zero wake power is drawn.
  idle,

  /// At least one active turn/worker hold is live and the screen sentinel is held.
  held,

  /// At least one active hold exists while the tab is hidden; will re-acquire on `visible`.
  deferredUntilVisible,

  /// Platform is native (no-op) or browser does not expose `navigator.wakeLock`.
  unsupported,
}

/// Released sentinel handle returned by [ScreenWakeLockBackend.requestScreenSentinel].
abstract interface class ScreenWakeLockSentinelHandle {
  bool get isReleased;
  Future<void> release();
}

/// Platform backend abstraction over W3C `navigator.wakeLock` + `document.visibilitychange`.
abstract interface class ScreenWakeLockBackend {
  bool get isSupported;
  bool get isDocumentVisible;
  Future<ScreenWakeLockSentinelHandle?> requestScreenSentinel({
    required VoidCallback onReleasedBySystem,
  });
  VoidCallback subscribeVisibilityChanges(VoidCallback onVisibilityChanged);
}

/// Idempotent RAII lease representing one active inference turn or cluster worker hold.
final class ScreenWakeLockLease {
  ScreenWakeLockLease._(this._controller);

  final WebScreenWakeLockController _controller;
  bool _released = false;

  bool get isReleased => _released;

  /// Releases this lease once; releases the browser sentinel immediately when hold count hits `0`.
  Future<void> release() async {
    if (_released) return;
    _released = true;
    await _controller._decrementHold();
  }
}

/// Battery-safe reference-counted browser Screen Wake Lock service.
///
/// Acquires `navigator.wakeLock.request('screen')` strictly while [activeHoldCount] `> 0`,
/// re-acquires on `document.visibilitychange` ONLY while [activeHoldCount] `> 0`, and
/// immediately calls `sentinel.release()` the instant [activeHoldCount] returns to `0`.
/// Cleanly no-ops on native platforms where OS foreground/wake locks manage power.
final class WebScreenWakeLockController {
  WebScreenWakeLockController({ScreenWakeLockBackend? backend})
      : _backend = backend ?? createPlatformScreenWakeLockBackend();

  /// Shared process-wide controller (zero listeners and zero locks until first [acquire]).
  static final WebScreenWakeLockController shared =
      WebScreenWakeLockController();

  final ScreenWakeLockBackend _backend;
  ScreenWakeLockSentinelHandle? _activeSentinel;
  VoidCallback? _unsubscribeVisibility;
  int _activeHoldCount = 0;
  bool _requestInFlight = false;
  ScreenWakeLockState _state = ScreenWakeLockState.idle;

  int get activeHoldCount => _activeHoldCount;
  ScreenWakeLockState get state => _state;
  bool get isSentinelHeld =>
      _activeSentinel != null && !_activeSentinel!.isReleased;

  /// Acquires a wake-lock hold for an active turn or cluster worker session.
  Future<ScreenWakeLockLease> acquire() async {
    _activeHoldCount += 1;
    if (!_backend.isSupported) {
      _state = ScreenWakeLockState.unsupported;
      return ScreenWakeLockLease._(this);
    }
    _ensureVisibilitySubscription();
    await _syncSentinel();
    return ScreenWakeLockLease._(this);
  }

  /// Force-releases every active hold and drops the browser sentinel immediately.
  Future<void> releaseAll() async {
    _activeHoldCount = 0;
    _detachVisibilitySubscription();
    await _releaseActiveSentinel();
    _state = _backend.isSupported
        ? ScreenWakeLockState.idle
        : ScreenWakeLockState.unsupported;
  }

  /// Disposes listeners and releases any active sentinel.
  Future<void> dispose() => releaseAll();

  Future<void> _decrementHold() async {
    if (_activeHoldCount > 0) {
      _activeHoldCount -= 1;
    }
    if (_activeHoldCount == 0) {
      _detachVisibilitySubscription();
      await _releaseActiveSentinel();
      if (_backend.isSupported) {
        _state = ScreenWakeLockState.idle;
      }
    }
  }

  void _ensureVisibilitySubscription() {
    _unsubscribeVisibility ??= _backend.subscribeVisibilityChanges(() {
      // Never acquire when idle (`activeHoldCount == 0`) so hidden/visible flips cost zero power.
      if (_activeHoldCount <= 0) {
        return;
      }
      unawaited(_syncSentinel());
    });
  }

  void _detachVisibilitySubscription() {
    final VoidCallback? cancel = _unsubscribeVisibility;
    _unsubscribeVisibility = null;
    cancel?.call();
  }

  Future<void> _syncSentinel() async {
    if (_activeHoldCount <= 0 || !_backend.isSupported) {
      await _releaseActiveSentinel();
      return;
    }
    if (!_backend.isDocumentVisible) {
      _state = ScreenWakeLockState.deferredUntilVisible;
      return;
    }
    if (isSentinelHeld || _requestInFlight) {
      return;
    }
    _requestInFlight = true;
    ScreenWakeLockSentinelHandle? acquired;
    try {
      acquired = await _backend.requestScreenSentinel(
        onReleasedBySystem: _handleSystemSentinelRelease,
      );
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[WebScreenWakeLock] Screen wake lock request declined: $err\n$stackTrace',
      );
    } finally {
      _requestInFlight = false;
    }
    if (acquired == null) {
      if (_activeHoldCount > 0) {
        _state = _backend.isDocumentVisible
            ? ScreenWakeLockState.unsupported
            : ScreenWakeLockState.deferredUntilVisible;
      }
      return;
    }
    // If all leases released while the async browser promise was resolving, release immediately!
    if (_activeHoldCount <= 0) {
      await _safeReleaseHandle(acquired);
      _state = ScreenWakeLockState.idle;
      return;
    }
    _activeSentinel = acquired;
    _state = ScreenWakeLockState.held;
  }

  void _handleSystemSentinelRelease() {
    _activeSentinel = null;
    if (_activeHoldCount > 0) {
      _state = ScreenWakeLockState.deferredUntilVisible;
    } else {
      _state = ScreenWakeLockState.idle;
    }
  }

  Future<void> _releaseActiveSentinel() async {
    final ScreenWakeLockSentinelHandle? sentinel = _activeSentinel;
    _activeSentinel = null;
    if (sentinel != null && !sentinel.isReleased) {
      await _safeReleaseHandle(sentinel);
    }
  }

  Future<void> _safeReleaseHandle(ScreenWakeLockSentinelHandle handle) async {
    try {
      await handle.release();
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[WebScreenWakeLock] Sentinel release failed: $err\n$stackTrace',
      );
    }
  }
}
