import 'package:ferrislm_app/src/core/constants/platform_constants.dart';
import 'package:ferrislm_app/src/core/platform/android_service.dart';
import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  const MethodChannel channel = MethodChannel('com.ferrislm.app/service');

  setUp(() {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(channel, (MethodCall call) async {
      if (call.method == 'startTurnService' ||
          call.method == 'stopTurnService') {
        return true;
      }
      throw MissingPluginException(
        'No implementation found for method ${call.method} on channel com.ferrislm.app/service',
      );
    });
  });

  tearDown(() {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(channel, null);
  });

  group('Android Platform Services', () {
    test('AndroidVulkanLaunchGate verifies Vulkan 1.2+ requirement', () {
      const AndroidVulkanLaunchGate gate = AndroidVulkanLaunchGate();

      const DefaultPlatformDetector supported = DefaultPlatformDetector(
        platformOverride: TargetPlatformType.android,
        vulkanStatusOverride: VulkanSupportStatus.supported,
      );
      final VulkanLaunchGateResult res1 = gate.evaluate(supported);
      expect(res1.isPassed, isTrue);
      expect(res1.canRunLocal, isTrue);

      const DefaultPlatformDetector outdated = DefaultPlatformDetector(
        platformOverride: TargetPlatformType.android,
        vulkanStatusOverride: VulkanSupportStatus.outdated,
      );
      final VulkanLaunchGateResult res2 = gate.evaluate(outdated);
      expect(res2.isPassed, isFalse);
      expect(res2.canRunLocal, isFalse);
      expect(res2.message, equals(kVulkanOutdatedMessage));

      const DefaultPlatformDetector missing = DefaultPlatformDetector(
        platformOverride: TargetPlatformType.android,
        vulkanStatusOverride: VulkanSupportStatus.missing,
      );
      final VulkanLaunchGateResult res3 = gate.evaluate(missing);
      expect(res3.isPassed, isFalse);
      expect(res3.canRunLocal, isFalse);
      expect(res3.message, equals(kVulkanNotFoundMessage));
    });

    test(
      'AndroidForegroundServiceManager manages dataSync turn lifecycle',
      () async {
        final AndroidForegroundServiceManager fgs =
            AndroidForegroundServiceManager();
        expect(fgs.serviceType, equals('dataSync'));
        expect(fgs.isActive, isFalse);

        await fgs.startTurnService('turn_123');
        expect(fgs.isActive, isTrue);
        expect(fgs.activeTurnId, equals('turn_123'));

        await fgs.stopTurnService();
        expect(fgs.isActive, isFalse);
        expect(fgs.activeTurnId, isNull);
      },
    );

    test(
      'AndroidForegroundServiceManager refcounts concurrent turn IDs on stopTurnServiceForId',
      () async {
        final AndroidForegroundServiceManager fgs =
            AndroidForegroundServiceManager();
        await fgs.startTurnService('turn_a');
        await fgs.startTurnService('turn_b');
        expect(fgs.isActive, isTrue);
        expect(fgs.activeTurnCount, equals(2));

        await fgs.stopTurnServiceForId('turn_a');
        expect(fgs.isActive, isTrue);
        expect(fgs.activeTurnCount, equals(1));
        expect(fgs.activeTurnId, equals('turn_b'));

        await fgs.stopTurnServiceForId('turn_b');
        expect(fgs.isActive, isFalse);
        expect(fgs.activeTurnCount, equals(0));
        expect(fgs.activeTurnId, isNull);
      },
    );

    test('AndroidPageSizeVerifier validates 16 KiB compliance', () {
      const AndroidPageSizeVerifier verifier16k = AndroidPageSizeVerifier(
        pageSizeBytes: 16384,
      );
      expect(verifier16k.is16KiBCompliant, isTrue);
      expect(verifier16k.isPageAligned(16384), isTrue);
      expect(verifier16k.isPageAligned(32768), isTrue);
      expect(verifier16k.isPageAligned(4096), isFalse);

      const AndroidPageSizeVerifier verifier4k = AndroidPageSizeVerifier(
        pageSizeBytes: 4096,
      );
      expect(verifier4k.is16KiBCompliant, isFalse);
    });

    test(
      'AndroidWorkManagerBridge reports missing plugin without a host',
      () async {
        const AndroidWorkManagerBridge wm = AndroidWorkManagerBridge();
        expect(wm.downloadTag, equals('flm_model_download'));

        final AndroidWorkManagerOutcome enqueued =
            await wm.enqueueModelDownload(
          modelId: 'edge0-8b',
          downloadUrl: 'https://models.flm.org/edge0-8b',
          destinationPath: '/data/user/0/com.ferrislm.app/files/models',
        );
        expect(enqueued, isA<AndroidWorkManagerUnavailable>());
        expect(
          (enqueued as AndroidWorkManagerUnavailable).failure,
          AndroidWorkManagerFailure.missingPlugin,
        );

        final AndroidWorkManagerOutcome cancelled =
            await wm.cancelModelDownload('edge0-8b');
        expect(cancelled, isA<AndroidWorkManagerUnavailable>());
        expect(
          (cancelled as AndroidWorkManagerUnavailable).failure,
          AndroidWorkManagerFailure.missingPlugin,
        );

        final AndroidWorkManagerOutcome emptyId = await wm.cancelModelDownload(
          '',
        );
        expect(emptyId, isA<AndroidWorkManagerUnavailable>());
        expect(
          (emptyId as AndroidWorkManagerUnavailable).failure,
          AndroidWorkManagerFailure.invalidArguments,
        );
      },
    );

    test(
        'AndroidWorkManagerBridge maps Boolean and null host answers to typed outcomes',
        () async {
      const MethodChannel channel = MethodChannel(
        'com.ferrislm.app/service.test',
      );
      const AndroidWorkManagerBridge wm = AndroidWorkManagerBridge(
        channel: channel,
      );
      final TestDefaultBinaryMessenger messenger =
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
      addTearDown(() => messenger.setMockMethodCallHandler(channel, null));

      messenger.setMockMethodCallHandler(channel, (MethodCall call) async {
        return switch (call.method) {
          'enqueueModelDownload' => true,
          'cancelModelDownload' => false,
          _ => throw PlatformException(code: 'unexpected_${call.method}'),
        };
      });
      expect(
        await wm.enqueueModelDownload(
          modelId: 'm',
          downloadUrl: 'https://example.invalid/m',
          destinationPath: '/tmp/m',
        ),
        isA<AndroidWorkManagerAccepted>(),
      );
      expect(
        await wm.cancelModelDownload('m'),
        isA<AndroidWorkManagerRejected>(),
      );

      messenger.setMockMethodCallHandler(channel, (MethodCall call) async {
        return null;
      });
      final AndroidWorkManagerOutcome nullAnswer = await wm.cancelModelDownload(
        'm',
      );
      expect(nullAnswer, isA<AndroidWorkManagerUnavailable>());
      expect(
        (nullAnswer as AndroidWorkManagerUnavailable).failure,
        AndroidWorkManagerFailure.nullResult,
      );

      messenger.setMockMethodCallHandler(channel, (MethodCall call) async {
        throw PlatformException(code: 'worker_down', message: 'no WorkManager');
      });
      final AndroidWorkManagerOutcome platformError =
          await wm.cancelModelDownload('m');
      expect(platformError, isA<AndroidWorkManagerUnavailable>());
      expect(
        (platformError as AndroidWorkManagerUnavailable).failure,
        AndroidWorkManagerFailure.platformError,
      );
      expect(platformError.detail, contains('worker_down'));
    });
  });
}
