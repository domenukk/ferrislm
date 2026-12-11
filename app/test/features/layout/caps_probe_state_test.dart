import 'dart:async';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_scaffold.dart';
import 'package:ferrislm_app/src/features/layout/presentation/desktop_status_bar.dart';
import 'package:ferrislm_app/src/features/layout/presentation/execution_path_banner.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const BackendCaps _vulkanCaps = BackendCaps(
  supportsReasoning: true,
  supportsTools: true,
  maxContextLength: 8192,
  executionPath: ExecutionPath.gpuVulkan,
);

Widget _statusBarHost(Future<BackendCaps> Function(Ref ref) caps) {
  return ProviderScope(
    overrides: <Override>[
      backendServiceProvider.overrideWithValue(MockBackendService()),
      backendCapsProvider.overrideWith(caps),
    ],
    child: const MaterialApp(
      home: Scaffold(bottomNavigationBar: DesktopStatusBar()),
    ),
  );
}

void main() {
  group('Capability probe states in the desktop status bar', () {
    testWidgets('renders the probing label while capabilities are pending', (
      tester,
    ) async {
      final Completer<BackendCaps> pending = Completer<BackendCaps>();
      await tester.pumpWidget(_statusBarHost((ref) => pending.future));
      await tester.pump();

      final Text engine = tester.widget<Text>(
        find.byKey(const Key('status_bar_engine_label')),
      );
      expect(engine.data, equals('Starting…'));
      expect(engine.data, equals(DesktopStatusBar.engineProbingLabel));
      expect(find.textContaining('Engine Ready'), findsNothing);
      expect(find.byKey(const Key('status_bar_context_budget')), findsNothing);
    });

    testWidgets('renders the probe failure label when capabilities fail', (
      tester,
    ) async {
      await tester.pumpWidget(
        _statusBarHost(
          (ref) =>
              Future<BackendCaps>.error(StateError('WebGPU probe timed out')),
        ),
      );
      await tester.pumpAndSettle();

      final Text engine = tester.widget<Text>(
        find.byKey(const Key('status_bar_engine_label')),
      );
      expect(engine.data, equals('Engine unavailable'));
      expect(engine.data, equals(DesktopStatusBar.engineProbeFailedLabel));
      expect(find.byKey(const Key('status_bar_context_budget')), findsNothing);
      expect(find.textContaining('Engine Ready'), findsNothing);
    });

    testWidgets('renders the real execution path once capabilities resolve', (
      tester,
    ) async {
      await tester.pumpWidget(_statusBarHost((ref) async => _vulkanCaps));
      await tester.pumpAndSettle();

      final Text engine = tester.widget<Text>(
        find.byKey(const Key('status_bar_engine_label')),
      );
      expect(engine.data, startsWith('Vulkan GPU'));
      expect(find.byKey(const Key('status_bar_context_budget')), findsNothing);
      expect(
        DesktopStatusBar.cleanAcceleratorLabel('Integrated Vulkan / CPU SIMD'),
        equals('GPU / CPU'),
      );
      expect(DesktopStatusBar.cleanAcceleratorLabel('CPU SIMD'), equals('CPU'));
    });
  });

  group('AdaptiveScaffold execution path banner', () {
    testWidgets('shows the error banner on probe failure and retries on tap', (
      tester,
    ) async {
      tester.view.physicalSize = const Size(1600, 1000);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      int probeAttempts = 0;
      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            backendCapsProvider.overrideWith((ref) {
              probeAttempts += 1;
              if (probeAttempts == 1) {
                return Future<BackendCaps>.error(
                  StateError('worker unavailable'),
                );
              }
              return Future<BackendCaps>.value(_vulkanCaps);
            }),
          ],
          child: const MaterialApp(home: AdaptiveScaffold()),
        ),
      );
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('execution_path_banner_error')),
        findsOneWidget,
      );
      expect(find.textContaining('worker unavailable'), findsNothing);
      await tester.tap(find.byKey(ExecutionPathBanner.detailsToggleKey));
      await tester.pumpAndSettle();
      expect(find.textContaining('worker unavailable'), findsOneWidget);

      await tester.tap(find.byKey(const Key('execution_path_banner_retry')));
      await tester.pumpAndSettle();

      expect(probeAttempts, 2);
      expect(
        find.byKey(const Key('execution_path_banner_error')),
        findsNothing,
      );
      final Text engine = tester.widget<Text>(
        find.byKey(const Key('status_bar_engine_label')),
      );
      expect(engine.data, startsWith('Vulkan GPU'));
    });

    testWidgets('dismisses the error banner until a different error appears', (
      tester,
    ) async {
      tester.view.physicalSize = const Size(1600, 1000);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      int probeAttempts = 0;
      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            backendCapsProvider.overrideWith((ref) {
              probeAttempts += 1;
              return Future<BackendCaps>.error(
                StateError('probe attempt $probeAttempts failed'),
              );
            }),
          ],
          child: const MaterialApp(home: AdaptiveScaffold()),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byKey(ExecutionPathBanner.errorKey), findsOneWidget);

      await tester.tap(find.byKey(ExecutionPathBanner.dismissKey));
      await tester.pumpAndSettle();
      expect(find.byKey(ExecutionPathBanner.errorKey), findsNothing);
      // The status bar keeps reporting the failure while the banner is hidden.
      final Text engine = tester.widget<Text>(
        find.byKey(const Key('status_bar_engine_label')),
      );
      expect(engine.data, equals(DesktopStatusBar.engineProbeFailedLabel));

      // A different error is a new notice and re-surfaces the banner.
      final ProviderContainer container = ProviderScope.containerOf(
        tester.element(find.byType(AdaptiveScaffold)),
      );
      container.invalidate(backendCapsProvider);
      await tester.pumpAndSettle();
      expect(probeAttempts, 2);
      expect(find.byKey(ExecutionPathBanner.errorKey), findsOneWidget);
    });

    testWidgets('renders no banner while the probe is pending', (tester) async {
      tester.view.physicalSize = const Size(1600, 1000);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      final Completer<BackendCaps> pending = Completer<BackendCaps>();
      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            backendCapsProvider.overrideWith((ref) => pending.future),
          ],
          child: const MaterialApp(home: AdaptiveScaffold()),
        ),
      );
      await tester.pump();

      expect(
        find.byKey(const Key('execution_path_banner_probing')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('execution_path_banner_error')),
        findsNothing,
      );
    });
  });
}
