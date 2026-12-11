import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'package:flutter/foundation.dart';
import 'package:web/web.dart' as web;

import 'web_screen_wake_lock.dart';

const String _navigatorWakeLockProperty = 'wakeLock';

@JS()
extension type _JsWakeLock._(JSObject _) implements JSObject {
  external JSPromise<_JsWakeLockSentinel> request(JSString type);
}

@JS()
extension type _JsWakeLockSentinel._(JSObject _) implements web.EventTarget {
  external bool get released;
  external JSPromise<JSAny?> release();
}

/// Creates the browser W3C `navigator.wakeLock` [ScreenWakeLockBackend].
ScreenWakeLockBackend createPlatformScreenWakeLockBackend() =>
    const _BrowserScreenWakeLockBackend();

final class _BrowserWakeLockSentinelHandle
    implements ScreenWakeLockSentinelHandle {
  _BrowserWakeLockSentinelHandle(this._sentinel, this._releaseListener);

  final _JsWakeLockSentinel _sentinel;
  final web.EventListener _releaseListener;
  bool _releasedLocally = false;

  @override
  bool get isReleased => _releasedLocally || _sentinel.released;

  @override
  Future<void> release() async {
    if (_releasedLocally) return;
    _releasedLocally = true;
    _sentinel.removeEventListener(
      WebScreenWakeLockConstants.sentinelReleaseEvent,
      _releaseListener,
    );
    if (!_sentinel.released) {
      await _sentinel.release().toDart;
    }
  }
}

final class _BrowserScreenWakeLockBackend implements ScreenWakeLockBackend {
  const _BrowserScreenWakeLockBackend();

  _JsWakeLock? get _wakeLockApi {
    final JSObject navObj = web.window.navigator as JSObject;
    if (!navObj.has(_navigatorWakeLockProperty)) {
      return null;
    }
    final JSAny? raw = navObj.getProperty<JSAny?>(
      _navigatorWakeLockProperty.toJS,
    );
    if (raw == null || raw.isUndefinedOrNull || !raw.isA<JSObject>()) {
      return null;
    }
    return _JsWakeLock._(raw as JSObject);
  }

  @override
  bool get isSupported => _wakeLockApi != null;

  @override
  bool get isDocumentVisible =>
      web.document.visibilityState ==
      WebScreenWakeLockConstants.visibilityStateVisible;

  @override
  Future<ScreenWakeLockSentinelHandle?> requestScreenSentinel({
    required VoidCallback onReleasedBySystem,
  }) async {
    final _JsWakeLock? api = _wakeLockApi;
    if (api == null) return null;
    final _JsWakeLockSentinel sentinel = await api
        .request(WebScreenWakeLockConstants.wakeLockTypeScreen.toJS)
        .toDart;
    final web.EventListener listener = ((web.Event _) {
      onReleasedBySystem();
    }).toJS;
    sentinel.addEventListener(
      WebScreenWakeLockConstants.sentinelReleaseEvent,
      listener,
    );
    return _BrowserWakeLockSentinelHandle(sentinel, listener);
  }

  @override
  VoidCallback subscribeVisibilityChanges(VoidCallback onVisibilityChanged) {
    final web.EventListener listener = ((web.Event _) {
      onVisibilityChanged();
    }).toJS;
    web.document.addEventListener(
      WebScreenWakeLockConstants.visibilityChangeEvent,
      listener,
    );
    return () {
      web.document.removeEventListener(
        WebScreenWakeLockConstants.visibilityChangeEvent,
        listener,
      );
    };
  }
}
