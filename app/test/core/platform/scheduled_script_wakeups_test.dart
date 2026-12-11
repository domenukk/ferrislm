import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/platform/scheduled_script_wakeups.dart';
import 'package:ferrislm_app/src/core/platform/scheduled_script_wakeups_io.dart';
import 'package:ferrislm_app/src/core/services/frb_backend_service.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart'
    show FrbScriptRunnerService, ScriptRunnerUnavailableReason;
import 'package:ferrislm_app/src/rust/api/scripts_wakeups.dart';

const String _storeDir = '/tmp/ferrislm-wakeup-test-store';
const String _channelName = 'com.ferrislm.app/scheduled_script_wakeups.test';
const int _nowMs = 1700000000000;
const int _minuteMs = 60000;
const int _dueMs = _nowMs + _minuteMs;
const int _laterDueMs = _nowMs + 2 * _minuteMs;
const String _firedTaskId = 'sst_fired';

/// Records every native call the bridge makes and replays canned replies.
final class _NativeRecorder {
  final List<MethodCall> calls = <MethodCall>[];
  PlatformException? failWith;

  Future<Object?> handle(MethodCall call) async {
    calls.add(call);
    final failure = failWith;
    if (failure != null) throw failure;
    return null;
  }
}

ScheduledScriptWakeupPlan _plan({BigInt? nextDueAtMs, int armedCount = 0}) =>
    ScheduledScriptWakeupPlan(
      storeDir: _storeDir,
      nextDueAtMs: nextDueAtMs,
      armedCount: armedCount,
      nowMs: BigInt.from(_nowMs),
    );

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  const channel = MethodChannel(_channelName);
  late _NativeRecorder native;

  setUp(() {
    native = _NativeRecorder();
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(channel, native.handle);
  });

  tearDown(() {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(channel, null);
  });

  group('platformWakeupSupport', () {
    test(
      'mobile platforms use the OS scheduler, desktop supports daemon mode or in-process',
      () {
        expect(
          platformWakeupSupport(TargetPlatform.android),
          equals(const WakeupOsSupported(WakeupMechanism.androidWorkManager)),
        );
        expect(
          platformWakeupSupport(TargetPlatform.iOS),
          equals(const WakeupOsSupported(WakeupMechanism.iosBackgroundTask)),
        );
        for (final desktop in <TargetPlatform>[
          TargetPlatform.linux,
          TargetPlatform.macOS,
          TargetPlatform.windows,
        ]) {
          expect(platformWakeupSupport(desktop), isA<WakeupInProcessOnly>());
          expect(
            platformWakeupSupport(desktop, desktopDaemonEnabled: true),
            equals(
              const WakeupOsSupported(WakeupMechanism.desktopDaemonService),
            ),
          );
        }
      },
    );
  });

  group('PlatformScheduledScriptWakeups.sync', () {
    test('arms the OS wake-up with the next due instant on Android', () async {
      final bridge = PlatformScheduledScriptWakeups(
        channel: channel,
        platformOverride: TargetPlatform.android,
        readPlan: () async =>
            _plan(nextDueAtMs: BigInt.from(_dueMs), armedCount: 2),
        fireDue: () async => const <String>[],
      );

      final status = await bridge.sync();

      expect(
        status.support,
        equals(const WakeupOsSupported(WakeupMechanism.androidWorkManager)),
      );
      expect(status.nextDueAtMs, equals(BigInt.from(_dueMs)));
      expect(status.armedCount, equals(2));
      expect(native.calls, hasLength(1));
      expect(
        native.calls.single.method,
        equals(ScheduledScriptWakeupMethod.arm.wireName),
      );
      expect(
        native.calls.single.arguments,
        equals(<String, Object?>{
          ScheduledScriptWakeupKeys.storeDir: _storeDir,
          ScheduledScriptWakeupKeys.dueAtMs: _dueMs,
        }),
      );
    });

    test('cancels the OS wake-up when nothing is armed on iOS', () async {
      final bridge = PlatformScheduledScriptWakeups(
        channel: channel,
        platformOverride: TargetPlatform.iOS,
        readPlan: () async => _plan(),
        fireDue: () async => const <String>[],
      );

      final status = await bridge.sync();

      expect(status.nextDueAtMs, isNull);
      expect(status.armedCount, equals(0));
      expect(
        native.calls.single.method,
        equals(ScheduledScriptWakeupMethod.cancel.wireName),
      );
    });

    test(
      'desktop never talks to a plugin and reports in-process only or desktop daemon service',
      () async {
        final bridge = PlatformScheduledScriptWakeups(
          channel: channel,
          platformOverride: TargetPlatform.linux,
          readPlan: () async =>
              _plan(nextDueAtMs: BigInt.from(_dueMs), armedCount: 1),
          fireDue: () async => const <String>[],
        );

        final status = await bridge.sync();

        expect(status.support, isA<WakeupInProcessOnly>());
        expect(status.nextDueAtMs, equals(BigInt.from(_dueMs)));
        expect(native.calls, isEmpty);

        final daemonBridge = PlatformScheduledScriptWakeups(
          channel: channel,
          platformOverride: TargetPlatform.linux,
          desktopDaemonEnabled: true,
          readPlan: () async =>
              _plan(nextDueAtMs: BigInt.from(_dueMs), armedCount: 1),
          fireDue: () async => const <String>[],
        );

        final daemonStatus = await daemonBridge.sync();

        expect(
          daemonStatus.support,
          equals(const WakeupOsSupported(WakeupMechanism.desktopDaemonService)),
        );
        expect(daemonStatus.nextDueAtMs, equals(BigInt.from(_dueMs)));
        expect(native.calls, isEmpty);
      },
    );

    test('surfaces plugin failures as a typed exception', () async {
      native.failWith = PlatformException(
        code: 'workmanager',
        message: 'enqueue rejected',
      );
      final bridge = PlatformScheduledScriptWakeups(
        channel: channel,
        platformOverride: TargetPlatform.android,
        readPlan: () async => _plan(nextDueAtMs: BigInt.from(_dueMs)),
        fireDue: () async => const <String>[],
      );

      await expectLater(
        bridge.sync,
        throwsA(
          isA<ScheduledScriptWakeupException>()
              .having((e) => e.code, 'code', 'workmanager')
              .having((e) => e.message, 'message', 'enqueue rejected'),
        ),
      );
    });

    test('a missing plugin is a typed failure, not a silent no-op', () async {
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(channel, null);
      final bridge = PlatformScheduledScriptWakeups(
        channel: channel,
        platformOverride: TargetPlatform.android,
        readPlan: () async => _plan(nextDueAtMs: BigInt.from(_dueMs)),
        fireDue: () async => const <String>[],
      );

      await expectLater(
        bridge.sync,
        throwsA(
          isA<ScheduledScriptWakeupException>().having(
            (e) => e.code,
            'code',
            'missing_plugin',
          ),
        ),
      );
    });
  });

  group('native → Dart fireDue', () {
    test(
      'fires due tasks, re-arms for the next one and replies with both',
      () async {
        var fireCalls = 0;
        var planReads = 0;
        final bridge = PlatformScheduledScriptWakeups(
          channel: channel,
          platformOverride: TargetPlatform.iOS,
          readPlan: () async {
            planReads += 1;
            return _plan(nextDueAtMs: BigInt.from(_laterDueMs), armedCount: 1);
          },
          fireDue: () async {
            fireCalls += 1;
            return const <String>[_firedTaskId];
          },
        );
        expect(bridge.support, isA<WakeupOsSupported>());

        final reply = await TestDefaultBinaryMessengerBinding
            .instance.defaultBinaryMessenger
            .handlePlatformMessage(
          _channelName,
          channel.codec.encodeMethodCall(
            MethodCall(ScheduledScriptWakeupMethod.fireDue.wireName),
          ),
          null,
        );

        expect(fireCalls, equals(1));
        expect(planReads, equals(1));
        expect(reply, isNotNull);
        final decoded = channel.codec.decodeEnvelope(reply!);
        expect(
          decoded,
          equals(<Object?, Object?>{
            ScheduledScriptWakeupKeys.firedTaskIds: <Object?>[_firedTaskId],
            ScheduledScriptWakeupKeys.nextDueAtMs: _laterDueMs,
          }),
        );
        expect(
          native.calls.single.method,
          equals(ScheduledScriptWakeupMethod.arm.wireName),
        );
      },
    );
  });

  group('resolveScheduledScriptWakeups', () {
    test(
      'FrbBackendService uses PlatformScheduledScriptWakeups even when scriptRunner is provided',
      () {
        final frb = resolveScheduledScriptWakeups(
          FrbBackendService(),
          scriptRunner: const FrbScriptRunnerService(),
        );
        expect(frb, isA<PlatformScheduledScriptWakeups>());
      },
    );

    test('remote and demo backends are typed unavailable', () async {
      final remote = resolveScheduledScriptWakeups(
        RemoteBackendService(baseUrl: 'http://127.0.0.1:1'),
      );
      final demo = resolveScheduledScriptWakeups(MockBackendService());

      expect(
        remote.support,
        equals(
          const WakeupUnavailable(ScriptRunnerUnavailableReason.remoteBackend),
        ),
      );
      expect(
        demo.support,
        equals(const WakeupUnavailable(ScriptRunnerUnavailableReason.demoMode)),
      );
      final status = await demo.sync();
      expect(status.nextDueAtMs, isNull);
      expect(status.armedCount, equals(0));
    });
  });
}
