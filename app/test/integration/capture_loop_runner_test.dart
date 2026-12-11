import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';

import '../../integration_test/checks/visual_defect_checker.dart';
import '../../integration_test/constants/report_constants.dart';
import '../../integration_test/constants/scenario_constants.dart';
import '../../integration_test/constants/viewport_constants.dart';
import '../../integration_test/diffing/baseline_differ.dart';
import '../../integration_test/diffing/tolerance_spec.dart';
import '../../integration_test/fixtures/fixture_loader.dart';
import '../../integration_test/harness/determinism_harness.dart';
import '../../integration_test/harness/mock_scripted_backend.dart';
import '../../integration_test/models/checkpoint_model.dart';
import '../../integration_test/runner/action_executor.dart';
import '../../integration_test/runner/capture_loop_runner.dart';
import '../../integration_test/runner/matrix_config.dart';
import '../../integration_test/runner/screenshot_capture.dart';

class _TolerantBaselineDiffer extends BaselineDiffer {
  const _TolerantBaselineDiffer({
    super.baselineDirectory,
    super.outputDirectory,
  });

  @override
  DiffOutcome compare({
    required String scenarioId,
    required String checkpointName,
    String? breakpoint,
    String? theme,
    double? textScale,
    required Uint8List actualRgba,
    required int width,
    required int height,
    ToleranceSpec tolerance = const ToleranceSpec.standard(),
  }) {
    return super.compare(
      scenarioId: scenarioId,
      checkpointName: checkpointName,
      breakpoint: breakpoint,
      theme: theme,
      textScale: textScale,
      actualRgba: actualRgba,
      width: width,
      height: height,
      tolerance: const ToleranceSpec.layoutOnly(),
    );
  }
}

void main() {
  group('L19.13 Capture Loop Runner Tests', () {
    final harness = DeterminismHarness();

    test('MatrixConfig fullMatrix generates 12 complete permutations', () {
      final matrix = MatrixConfig.fullMatrix();
      expect(matrix.length, equals(12));

      final desktops = matrix.where(
        (p) => p.breakpointName == ViewportConstants.breakpointDesktop,
      );
      final tablets = matrix.where(
        (p) => p.breakpointName == ViewportConstants.breakpointTablet,
      );
      final mobiles = matrix.where(
        (p) => p.breakpointName == ViewportConstants.breakpointMobile,
      );

      expect(desktops.length, equals(4));
      expect(tablets.length, equals(4));
      expect(mobiles.length, equals(4));

      final lights = matrix.where((p) => p.themeMode == ThemeMode.light);
      final darks = matrix.where((p) => p.themeMode == ThemeMode.dark);
      expect(lights.length, equals(6));
      expect(darks.length, equals(6));
    });

    test('MatrixConfig smokeMatrix covers 3 primary breakpoints', () {
      final smoke = MatrixConfig.smokeMatrix;
      expect(smoke.length, equals(3));
      expect(smoke[0].breakpointName, ViewportConstants.breakpointDesktop);
      expect(smoke[1].breakpointName, ViewportConstants.breakpointTablet);
      expect(smoke[2].breakpointName, ViewportConstants.breakpointMobile);
    });

    testWidgets('ActionExecutor executes send_message and none actions', (
      tester,
    ) async {
      final backend = MockScriptedBackend();
      late WidgetRef capturedRef;

      await tester.pumpWidget(
        ProviderScope(
          overrides: [backendServiceProvider.overrideWithValue(backend)],
          child: MaterialApp(
            home: Consumer(
              builder: (context, ref, child) {
                capturedRef = ref;
                return const Scaffold(body: ChatScreen());
              },
            ),
          ),
        ),
      );
      await tester.pump();
      backend.recordedCalls.clear();

      const noneCp = ScenarioCheckpoint(
        name: 'none_test',
        description: 'Test none',
        targetAction: 'none',
      );
      await ActionExecutor.executeAction(tester, noneCp, capturedRef);
      expect(backend.recordedCalls, isEmpty);

      const sendCp = ScenarioCheckpoint(
        name: 'send_test',
        description: 'Test send',
        targetAction: 'send_message',
        actionParameter: 'Hello Flm',
      );
      await ActionExecutor.executeAction(tester, sendCp, capturedRef);
      expect(
        backend.recordedCalls.any((c) => c.startsWith('createConversation')),
        isTrue,
      );
    });

    testWidgets(
      'ActionExecutor executes open_models and open_settings actions',
      (tester) async {
        late WidgetRef capturedRef;

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Consumer(
                builder: (context, ref, child) {
                  capturedRef = ref;
                  return const Scaffold(body: SizedBox.shrink());
                },
              ),
            ),
          ),
        );
        await tester.pump();

        const modelsCp = ScenarioCheckpoint(
          name: 'open_models_test',
          description: 'Open models',
          targetAction: 'open_models',
        );
        await ActionExecutor.executeAction(tester, modelsCp, capturedRef);
        expect(
          capturedRef.read(routerProvider).currentRoute,
          equals(AppRoute.models),
        );

        const settingsCp = ScenarioCheckpoint(
          name: 'open_settings_test',
          description: 'Open settings',
          targetAction: 'open_settings',
        );
        await ActionExecutor.executeAction(tester, settingsCp, capturedRef);
        expect(
          capturedRef.read(routerProvider).currentRoute,
          equals(AppRoute.settings),
        );
      },
    );

    testWidgets('ActionExecutor executes stop_turn and deny_tool actions', (
      tester,
    ) async {
      final backend = MockScriptedBackend();
      late WidgetRef capturedRef;

      await tester.pumpWidget(
        ProviderScope(
          overrides: [backendServiceProvider.overrideWithValue(backend)],
          child: MaterialApp(
            home: Consumer(
              builder: (context, ref, child) {
                capturedRef = ref;
                return const Scaffold(body: SizedBox.shrink());
              },
            ),
          ),
        ),
      );
      await tester.pump();

      const stopCp = ScenarioCheckpoint(
        name: 'stop_test',
        description: 'Test stop',
        targetAction: 'stop_turn',
      );
      await ActionExecutor.executeAction(tester, stopCp, capturedRef);

      const denyCp = ScenarioCheckpoint(
        name: 'deny_test',
        description: 'Test deny',
        targetAction: 'deny_tool',
      );
      await ActionExecutor.executeAction(tester, denyCp, capturedRef);
    });

    testWidgets('ActionExecutor executes regenerate action', (tester) async {
      final backend = MockScriptedBackend();
      final GlobalKey captureKey = GlobalKey();
      final ThemeData theme = AppTheme.light();
      late WidgetRef capturedRef;
      harness.setDesktopViewport(tester);

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            backendServiceProvider.overrideWithValue(backend),
            chatProvider.overrideWith(
              (ref) => ChatNotifier(backend)
                ..state = ChatState(
                  conversationId: 'conv_test',
                  messages: [
                    ChatMessage(
                      id: 'msg_asst',
                      role: MessageRole.assistant,
                      content: 'Prior answer',
                      createdAt: DateTime.utc(2026, 1, 1, 12, 0),
                    ),
                  ],
                ),
            ),
          ],
          child: harness.wrapWithDeterministicEnvironment(
            size: ViewportConstants.desktopSize,
            child: RepaintBoundary(
              key: captureKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: theme,
                home: Consumer(
                  builder: (context, ref, child) {
                    capturedRef = ref;
                    return const Scaffold(body: ChatScreen());
                  },
                ),
              ),
            ),
          ),
        ),
      );
      await harness.settleUI(tester);

      final Uint8List? beforePixels = await ScreenshotCapture.captureRawRgba(
        tester,
        finder: find.byKey(captureKey),
      );
      expect(beforePixels, isNotNull);
      expect(
        VisualDefectChecker.auditAll(
          tester: tester,
          viewportSize: ViewportConstants.desktopSize,
          theme: theme,
          rawRgbaBytes: beforePixels,
        ),
        isEmpty,
      );

      const regenCp = ScenarioCheckpoint(
        name: 'regen_test',
        description: 'Test regen',
        targetAction: 'regenerate',
      );
      await ActionExecutor.executeAction(tester, regenCp, capturedRef);
      await harness.settleUI(tester);

      final Uint8List? afterPixels = await ScreenshotCapture.captureRawRgba(
        tester,
        finder: find.byKey(captureKey),
      );
      expect(afterPixels, isNotNull);
      expect(
        VisualDefectChecker.auditAll(
          tester: tester,
          viewportSize: ViewportConstants.desktopSize,
          theme: theme,
          rawRgbaBytes: afterPixels,
        ),
        isEmpty,
      );

      expect(
        backend.recordedCalls.any((c) => c.startsWith('regenerate:conv_test')),
        isTrue,
      );
      harness.resetViewport(tester);
    });

    testWidgets('CaptureLoopRunner runs scenario across desktop cell', (
      tester,
    ) async {
      final Directory tempDir = Directory.systemTemp.createTempSync(
        'flm_capture_loop_single_',
      );
      addTearDown(() {
        if (tempDir.existsSync()) {
          tempDir.deleteSync(recursive: true);
        }
      });
      final runner = CaptureLoopRunner(
        harness: harness,
        baselineDiffer: _TolerantBaselineDiffer(
          baselineDirectory: '${tempDir.path}/baselines',
          outputDirectory: '${tempDir.path}/diffs',
        ),
      );
      final scenario = FixtureLoader.fromFile(
        FixtureLoader.resolveFixturePath(ScenarioConstants.emptyStateFile),
      );

      final initResult = await runner.runScenario(
        tester,
        scenario,
        MatrixConfig.smokeMatrix.first,
      );
      expect(initResult.passed, isTrue);

      final result = await runner.runScenario(
        tester,
        scenario,
        MatrixConfig.smokeMatrix.first,
      );

      expect(result.scenarioId, equals(ScenarioConstants.emptyStateId));
      expect(result.breakpoint, equals(ViewportConstants.breakpointDesktop));
      expect(result.theme, equals(ViewportConstants.themeLight));
      expect(result.textScale, equals(ViewportConstants.standardTextScale));
      expect(result.checkpointResults.length, equals(1));
      expect(result.checkpointResults.first.errors, isEmpty);
      expect(result.checkpointResults.first.diffFraction, equals(0.0));
      expect(result.passed, isTrue);
      expect(result.checkpointResults.first.passed, isTrue);
    });

    testWidgets('CaptureLoopRunner runs matrix over smoke permutations', (
      tester,
    ) async {
      final Directory tempDir = Directory.systemTemp.createTempSync(
        'flm_capture_loop_matrix_',
      );
      addTearDown(() {
        if (tempDir.existsSync()) {
          tempDir.deleteSync(recursive: true);
        }
      });
      final runner = CaptureLoopRunner(
        harness: harness,
        baselineDiffer: _TolerantBaselineDiffer(
          baselineDirectory: '${tempDir.path}/baselines',
          outputDirectory: '${tempDir.path}/diffs',
        ),
      );
      final scenario = FixtureLoader.fromFile(
        FixtureLoader.resolveFixturePath(ScenarioConstants.emptyStateFile),
      );

      final matrixResult = await runner.runMatrix(
        tester,
        [scenario],
        MatrixConfig.smokeMatrix,
      );

      expect(matrixResult.runResults.length, equals(3));
      for (final runResult in matrixResult.runResults) {
        for (final cp in runResult.checkpointResults) {
          expect(cp.errors, isEmpty);
        }
      }
      expect(matrixResult.allPassed, isTrue);
      expect(matrixResult.peakRssMb, lessThan(ReportConstants.peakRssBudgetMb));
    });
  });
}
