import 'package:flutter/foundation.dart';

import 'web_screen_wake_lock.dart';

/// Creates the native no-op [ScreenWakeLockBackend] (Android/iOS/desktop use OS wake locks).
ScreenWakeLockBackend createPlatformScreenWakeLockBackend() =>
    const _NoopNativeScreenWakeLockBackend();

final class _NoopNativeScreenWakeLockBackend implements ScreenWakeLockBackend {
  const _NoopNativeScreenWakeLockBackend();

  @override
  bool get isSupported => false;

  @override
  bool get isDocumentVisible => true;

  @override
  Future<ScreenWakeLockSentinelHandle?> requestScreenSentinel({
    required VoidCallback onReleasedBySystem,
  }) async =>
      null;

  @override
  VoidCallback subscribeVisibilityChanges(VoidCallback onVisibilityChanged) =>
      _noopUnsubscribe;

  static void _noopUnsubscribe() {}
}
