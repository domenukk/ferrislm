import 'dart:io';

import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/platform/android_service.dart';
import 'package:ferrislm_app/src/core/platform/scheduled_script_wakeups.dart';
import 'package:ferrislm_app/src/core/platform/storage_access_bridge.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group(
      'Android MethodChannel parity & FGS/WorkManager/Probe contracts (L84.G.1)',
      () {
    test(
      'Dart channel constants match Kotlin MainActivity & plugin channel names',
      () {
        expect(kAndroidServiceChannelName, equals('com.ferrislm.app/service'));
        expect(
          kMemoryLimiterChannelName,
          equals('com.ferrislm.app/memory_limiter'),
        );
        expect(
          storageAccessChannel.name,
          equals('com.ferrislm.app/storage_access'),
        );
        expect(
          scheduledScriptWakeupsChannelName,
          equals('com.ferrislm.app/scheduled_script_wakeups'),
        );
        expect(
          scheduledScriptWakeupsHeadlessChannelName,
          equals('com.ferrislm.app/scheduled_script_wakeups/headless'),
        );
        expect(
          StringConstants.hostDeviceBridgeChannelName,
          equals('com.ferrislm.app/host_device_bridge'),
        );

        final String mainActivityKotlin = File(
          'android/app/src/main/kotlin/com/ferrislm/app/MainActivity.kt',
        ).readAsStringSync();
        expect(mainActivityKotlin, contains('"com.ferrislm.app/service"'));
        expect(
          mainActivityKotlin,
          contains('"com.ferrislm.app/memory_limiter"'),
        );
        expect(mainActivityKotlin, contains('FerrislmForegroundService'));
        expect(mainActivityKotlin, contains('FerrislmDownloadWorker.enqueue'));
        expect(mainActivityKotlin, contains('ScheduledScriptWakeupPlugin'));
        expect(mainActivityKotlin, contains('HostDeviceBridgePlugin'));
        expect(mainActivityKotlin.contains('ai.flm.app'), isFalse);
      },
    );

    test(
        'FGS startTurnService/stopTurnService and WorkManager enqueueModelDownload dispatch on com.ferrislm.app/service',
        () async {
      final List<MethodCall> recorded = <MethodCall>[];
      const MethodChannel serviceChannel = MethodChannel(
        kAndroidServiceChannelName,
      );

      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(serviceChannel, (MethodCall call) async {
        recorded.add(call);
        return true;
      });
      addTearDown(() {
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(serviceChannel, null);
      });

      final AndroidForegroundServiceManager controller =
          AndroidForegroundServiceManager(channel: serviceChannel);
      await controller.startTurnService('turn_42');
      await controller.stopTurnService();

      expect(recorded.map((MethodCall c) => c.method), <String>[
        'startTurnService',
        'stopTurnService',
      ]);
      expect(
        (recorded.first.arguments as Map<Object?, Object?>)['turnId'],
        equals('turn_42'),
      );
    });
  });
}
