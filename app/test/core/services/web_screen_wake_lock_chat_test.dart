import 'dart:async';

import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/services/web_screen_wake_lock.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';

final class _FakeSentinel implements ScreenWakeLockSentinelHandle {
  _FakeSentinel(this._owner, this._onSystemRelease);

  final _FakeWakeLockBackend _owner;
  final VoidCallback _onSystemRelease;
  bool _released = false;

  @override
  bool get isReleased => _released;

  void dropBySystem() {
    if (_released) return;
    _released = true;
    _onSystemRelease();
  }

  @override
  Future<void> release() async {
    if (_released) return;
    _released = true;
    _owner.releaseCount += 1;
  }
}

final class _FakeWakeLockBackend implements ScreenWakeLockBackend {
  bool visible = true;
  int requestCount = 0;
  int releaseCount = 0;
  _FakeSentinel? latestSentinel;
  VoidCallback? _visibilityListener;

  @override
  bool get isSupported => true;

  @override
  bool get isDocumentVisible => visible;

  @override
  Future<ScreenWakeLockSentinelHandle?> requestScreenSentinel({
    required VoidCallback onReleasedBySystem,
  }) async {
    requestCount += 1;
    final _FakeSentinel sentinel = _FakeSentinel(this, onReleasedBySystem);
    latestSentinel = sentinel;
    return sentinel;
  }

  @override
  VoidCallback subscribeVisibilityChanges(VoidCallback onVisibilityChanged) {
    _visibilityListener = onVisibilityChanged;
    return () {
      _visibilityListener = null;
    };
  }

  void simulateSystemDropAndHide() {
    visible = false;
    latestSentinel?.dropBySystem();
    _visibilityListener?.call();
  }

  void simulateVisibility({required bool visible}) {
    this.visible = visible;
    _visibilityListener?.call();
  }
}

final class _StreamingFakeBackend implements BackendService {
  StreamController<TurnEvent>? activeController;
  int convSeq = 0;
  int stopCalls = 0;

  @override
  Future<String> createConversation(String presetId) async =>
      'conv_${++convSeq}';

  @override
  Future<void> setForeground(String? conv) async {}

  @override
  Future<void> putSessionState(SessionState state) async {}

  @override
  Future<SessionState?> getSessionState() async => null;

  @override
  Future<void> renameConversation(String conv, String title) async {}

  @override
  Stream<TurnEvent> send(String conv, UserInput input) {
    final StreamController<TurnEvent> ctrl = StreamController<TurnEvent>();
    activeController = ctrl;
    return ctrl.stream;
  }

  @override
  Future<void> stop(String turnOrConvId) async {
    stopCalls += 1;
  }

  @override
  dynamic noSuchMethod(Invocation invocation) => null;
}

Future<void> _pumpMicrotasks() async {
  for (int i = 0; i < 6; i += 1) {
    await Future<void>.delayed(Duration.zero);
  }
}

void main() {
  group('ChatNotifier WebScreenWakeLock lifecycle', () {
    test(
      'acquires on turn start, re-acquires on visibilitychange while streaming, and releases on completion',
      () async {
        final _FakeWakeLockBackend wakeBackend = _FakeWakeLockBackend();
        final WebScreenWakeLockController wakeLock =
            WebScreenWakeLockController(backend: wakeBackend);
        final _StreamingFakeBackend backend = _StreamingFakeBackend();
        final ChatNotifier notifier = ChatNotifier(backend, null, wakeLock);
        addTearDown(notifier.dispose);

        expect(wakeLock.activeHoldCount, 0);
        expect(wakeLock.isSentinelHeld, isFalse);
        expect(wakeBackend.requestCount, 0);

        await notifier.sendMessage('hello world', const <AttachmentItem>[]);
        await _pumpMicrotasks();

        expect(wakeLock.activeHoldCount, 1);
        expect(wakeLock.isSentinelHeld, isTrue);
        expect(wakeBackend.requestCount, 1);

        // Hide tab (system drops sentinel), then return visible during active turn -> re-acquires.
        wakeBackend.simulateSystemDropAndHide();
        expect(wakeLock.isSentinelHeld, isFalse);
        expect(wakeLock.state, ScreenWakeLockState.deferredUntilVisible);
        wakeBackend.simulateVisibility(visible: true);
        await _pumpMicrotasks();
        expect(wakeLock.isSentinelHeld, isTrue);
        expect(wakeBackend.requestCount, 2);

        // Emit token + close stream -> immediate release, idle holds = 0.
        backend.activeController!.add(const TextDelta('hi'));
        await backend.activeController!.close();
        await _pumpMicrotasks();

        expect(wakeLock.activeHoldCount, 0);
        expect(wakeLock.isSentinelHeld, isFalse);
        expect(wakeLock.state, ScreenWakeLockState.idle);
        expect(wakeBackend.releaseCount, 1);

        // Visibility flips while idle must never re-acquire a wake lock.
        wakeBackend.simulateVisibility(visible: false);
        wakeBackend.simulateVisibility(visible: true);
        await _pumpMicrotasks();
        expect(wakeBackend.requestCount, 2);
        expect(wakeLock.isSentinelHeld, isFalse);
      },
    );

    test('releases wake lock immediately on stream error', () async {
      final _FakeWakeLockBackend wakeBackend = _FakeWakeLockBackend();
      final WebScreenWakeLockController wakeLock =
          WebScreenWakeLockController(backend: wakeBackend);
      final _StreamingFakeBackend backend = _StreamingFakeBackend();
      final ChatNotifier notifier = ChatNotifier(backend, null, wakeLock);
      addTearDown(notifier.dispose);

      await notifier.sendMessage('trigger error', const <AttachmentItem>[]);
      await _pumpMicrotasks();
      expect(wakeLock.activeHoldCount, 1);
      expect(wakeLock.isSentinelHeld, isTrue);

      backend.activeController!.addError(StateError('stream boom'));
      await backend.activeController!.close();
      await _pumpMicrotasks();

      expect(wakeLock.activeHoldCount, 0);
      expect(wakeLock.isSentinelHeld, isFalse);
      expect(wakeLock.state, ScreenWakeLockState.idle);
      expect(wakeBackend.releaseCount, 1);
    });

    test('releases wake lock immediately on stopTurn abort', () async {
      final _FakeWakeLockBackend wakeBackend = _FakeWakeLockBackend();
      final WebScreenWakeLockController wakeLock =
          WebScreenWakeLockController(backend: wakeBackend);
      final _StreamingFakeBackend backend = _StreamingFakeBackend();
      final ChatNotifier notifier = ChatNotifier(backend, null, wakeLock);
      addTearDown(notifier.dispose);

      await notifier.sendMessage('abort me', const <AttachmentItem>[]);
      await _pumpMicrotasks();
      expect(wakeLock.activeHoldCount, 1);
      expect(wakeLock.isSentinelHeld, isTrue);

      await notifier.stopTurn();
      await _pumpMicrotasks();

      expect(backend.stopCalls, 1);
      expect(wakeLock.activeHoldCount, 0);
      expect(wakeLock.isSentinelHeld, isFalse);
      expect(wakeLock.state, ScreenWakeLockState.idle);
      expect(wakeBackend.releaseCount, 1);
      await backend.activeController!.close();
    });

    test('releases wake lock when ChatNotifier is disposed mid-turn', () async {
      final _FakeWakeLockBackend wakeBackend = _FakeWakeLockBackend();
      final WebScreenWakeLockController wakeLock =
          WebScreenWakeLockController(backend: wakeBackend);
      final _StreamingFakeBackend backend = _StreamingFakeBackend();
      final ChatNotifier notifier = ChatNotifier(backend, null, wakeLock);

      await notifier.sendMessage('dispose mid turn', const <AttachmentItem>[]);
      await _pumpMicrotasks();
      expect(wakeLock.activeHoldCount, 1);
      expect(wakeLock.isSentinelHeld, isTrue);

      notifier.dispose();
      await _pumpMicrotasks();

      expect(wakeLock.activeHoldCount, 0);
      expect(wakeLock.isSentinelHeld, isFalse);
      expect(wakeLock.state, ScreenWakeLockState.idle);
      expect(wakeBackend.releaseCount, 1);
      await backend.activeController!.close();
    });
  });
}
