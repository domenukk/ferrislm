import 'dart:async';

import 'package:ferrislm_app/main.dart';
import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  tearDown(() {
    resetMainLifecycleForTesting();
  });

  group(
      'Release ?demo=true gate & Rust logStream subscription hygiene ([D-07], [S-04])',
      () {
    test(
      '[D-07] resolveLaunchDemoMode rejects demo flags on native release builds while honoring explicit ?demo=true on Web and debug',
      () {
        final Uri demoWebUri = Uri.parse('https://ferrislm.example/?demo=true');

        expect(
          resolveLaunchDemoMode(
            isDebugMode: false,
            isWeb: true,
            baseUri: demoWebUri,
            environment: const <String, String>{},
          ),
          isTrue,
          reason:
              'Explicit ?demo=true on Web enables showcase/E2E demo mode on release Web builds',
        );

        expect(
          resolveLaunchDemoMode(
            isDebugMode: false,
            isWeb: true,
            baseUri: Uri.parse('https://ferrislm.example/'),
            environment: const <String, String>{'FLM_DEMO_MODE': '1'},
          ),
          isFalse,
          reason:
              'Release Web builds without ?demo=true must reject FLM_DEMO_MODE env fallback',
        );

        expect(
          resolveLaunchDemoMode(
            isDebugMode: false,
            isWeb: false,
            baseUri: demoWebUri,
            environment: const <String, String>{'FLM_DEMO_MODE': '1'},
          ),
          isFalse,
          reason:
              'Release native builds must reject both ?demo=true and FLM_DEMO_MODE=1',
        );

        expect(
          resolveLaunchDemoMode(
            isDebugMode: true,
            isWeb: true,
            baseUri: demoWebUri,
            environment: const <String, String>{},
          ),
          isTrue,
        );

        expect(
          resolveLaunchDemoMode(
            isDebugMode: true,
            isWeb: false,
            baseUri: Uri.parse('https://ferrislm.example/'),
            environment: const <String, String>{'FLM_DEMO_MODE': '1'},
          ),
          isTrue,
        );
      },
    );

    test(
      '[S-04] attachRustLogSubscription retains listener, replaces prior subscription without leaking, and cancels on teardown',
      () async {
        final StreamController<LogRecord> controllerA =
            StreamController<LogRecord>.broadcast();
        final StreamController<LogRecord> controllerB =
            StreamController<LogRecord>.broadcast();
        addTearDown(() async {
          await controllerA.close();
          await controllerB.close();
        });

        final List<String> printed = <String>[];
        final StreamSubscription<LogRecord> subA = attachRustLogSubscription(
          streamFactory: () => controllerA.stream,
          logPrinter: printed.add,
        );

        expect(activeRustLogSubscriptionForTesting, same(subA));
        expect(controllerA.hasListener, isTrue);

        controllerA.add(
          LogRecord(
            level: 'DEBUG',
            target: 'flm_engine',
            message: 'filtered debug line',
            timestampMillis: BigInt.from(1),
          ),
        );
        controllerA.add(
          LogRecord(
            level: 'INFO',
            target: 'flm_runtime',
            message: 'session ready',
            timestampMillis: BigInt.from(2),
          ),
        );
        await Future<void>.delayed(Duration.zero);
        expect(
          printed,
          equals(<String>['[FLM-RUST INFO] flm_runtime: session ready']),
        );

        // Re-attaching must cancel the previous subscription on controllerA.
        final StreamSubscription<LogRecord> subB = attachRustLogSubscription(
          streamFactory: () => controllerB.stream,
          logPrinter: printed.add,
        );
        await Future<void>.delayed(Duration.zero);
        expect(controllerA.hasListener, isFalse);
        expect(controllerB.hasListener, isTrue);
        expect(activeRustLogSubscriptionForTesting, same(subB));

        // Desktop shutdown flush & resetMainLifecycleForTesting must cancel subB cleanly.
        final desktopLifecycle = await configureDesktopLifecycle(
          detector: const DefaultPlatformDetector(
            platformOverride: TargetPlatformType.linux,
            vulkanStatusOverride: VulkanSupportStatus.supported,
          ),
          isRustInitialized: () => true,
          shutdownAppFn: () async {},
        );
        expect(desktopLifecycle, isNotNull);
        await desktopLifecycle!.shutdown();
        await Future<void>.delayed(Duration.zero);

        expect(controllerB.hasListener, isFalse);
        expect(activeRustLogSubscriptionForTesting, isNull);
      },
    );
  });
}
