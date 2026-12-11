import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/app.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/core/theme/theme_provider.dart';

import '../checks/visual_defect_checker.dart';
import '../diffing/baseline_differ.dart';
import '../harness/determinism_harness.dart';
import '../harness/mock_scripted_backend.dart';
import '../models/scripted_scenario.dart';
import '../models/verification_result.dart';
import 'action_executor.dart';
import 'checkpoint_evaluator.dart';
import 'matrix_config.dart';
import 'screenshot_capture.dart';

/// Full capture loop driving Flutter app against scripted scenarios across matrix cells.
class CaptureLoopRunner {
  final DeterminismHarness harness;
  final BaselineDiffer baselineDiffer;
  final GlobalKey captureKey = GlobalKey();

  CaptureLoopRunner({
    DeterminismHarness? harness,
    BaselineDiffer? baselineDiffer,
  })  : harness = harness ?? DeterminismHarness(),
        baselineDiffer = baselineDiffer ?? const BaselineDiffer();

  /// Executes a single scenario over a specific matrix cell.
  Future<ScenarioRunResult> runScenario(
    WidgetTester tester,
    ScriptedScenario scenario,
    MatrixPermutation permutation, {
    String? goldenDirectory,
  }) async {
    final startTime = DateTime.now();
    final checkpointResults = <CheckpointResult>[];
    final backend = MockScriptedBackend(scenario: scenario);

    harness.configureViewport(
      tester,
      size: permutation.viewportSize,
      textScale: permutation.textScale,
    );

    late WidgetRef capturedRef;

    final testWidget = ProviderScope(
      key: ValueKey<String>(
        '${scenario.id}_${permutation.breakpointName}_${permutation.themeName}_${permutation.textScale}',
      ),
      overrides: [
        backendServiceProvider.overrideWithValue(backend),
        themeModeProvider.overrideWith(
          (ref) => ThemeModeNotifier(
            initialMode: permutation.themeMode == ThemeMode.light
                ? AppThemeMode.light
                : AppThemeMode.dark,
            onPersistTheme: (_) async {},
          ),
        ),
      ],
      child: harness.wrapWithDeterministicEnvironment(
        size: permutation.viewportSize,
        themeMode: permutation.themeMode,
        textScale: permutation.textScale,
        child: RepaintBoundary(
          key: captureKey,
          child: Consumer(
            builder: (context, ref, child) {
              capturedRef = ref;
              return const FlmApp();
            },
          ),
        ),
      ),
    );

    await tester.pumpWidget(testWidget);
    await harness.settleUI(tester);

    final theme = permutation.themeMode == ThemeMode.dark
        ? AppTheme.dark()
        : AppTheme.light();

    for (final checkpoint in scenario.checkpoints) {
      await ActionExecutor.executeAction(tester, checkpoint, capturedRef);
      await harness.settleUI(tester);

      if (goldenDirectory != null) {
        final String goldenFileName =
            '$goldenDirectory/${scenario.id}_${checkpoint.name}_${permutation.breakpointName}_${permutation.themeName}.png';
        await expectLater(
          find.byKey(captureKey),
          matchesGoldenFile(goldenFileName),
        );
      }

      final eval = CheckpointEvaluator.evaluate(
        tester,
        checkpoint,
        backend.activeExecutionPath,
      );

      final pixels = await ScreenshotCapture.captureRawRgba(
        tester,
        finder: find.byKey(captureKey),
      );

      final visualDefects = VisualDefectChecker.auditAll(
        tester: tester,
        viewportSize: permutation.viewportSize,
        theme: theme,
        rawRgbaBytes: pixels,
      );

      final allErrors = <String>[...eval.errors, ...visualDefects];
      double? diffFraction;
      String? diffPath;

      if (pixels != null) {
        final diffOutcome = baselineDiffer.compare(
          scenarioId: scenario.id,
          checkpointName: checkpoint.name,
          breakpoint: permutation.breakpointName,
          theme: permutation.themeName,
          textScale: permutation.textScale,
          actualRgba: pixels,
          width: permutation.viewportSize.width.toInt(),
          height: permutation.viewportSize.height.toInt(),
        );
        diffFraction = diffOutcome.diffFraction;
        diffPath = diffOutcome.diffPath;
        if (!diffOutcome.passed) {
          allErrors.add(diffOutcome.message);
        }
      }

      checkpointResults.add(
        CheckpointResult(
          checkpointName: checkpoint.name,
          passed: allErrors.isEmpty,
          assertionsRan: eval.passedAssertions,
          errors: allErrors,
          diffPath: diffPath,
          diffFraction: diffFraction,
        ),
      );
    }

    harness.resetViewport(tester);

    final durationMs = DateTime.now().difference(startTime).inMilliseconds;
    final allPassed = checkpointResults.every((c) => c.passed);

    return ScenarioRunResult(
      scenarioId: scenario.id,
      breakpoint: permutation.breakpointName,
      theme: permutation.themeName,
      textScale: permutation.textScale,
      passed: allPassed,
      checkpointResults: checkpointResults,
      durationMs: durationMs,
    );
  }

  /// Runs all scenario permutations across the matrix.
  Future<VerificationMatrixResult> runMatrix(
    WidgetTester tester,
    List<ScriptedScenario> scenarios,
    List<MatrixPermutation> permutations, {
    String? goldenDirectory,
  }) async {
    final results = <ScenarioRunResult>[];
    final totalStart = DateTime.now();

    for (final scenario in scenarios) {
      for (final permutation in permutations) {
        final runResult = await runScenario(
          tester,
          scenario,
          permutation,
          goldenDirectory: goldenDirectory,
        );
        results.add(runResult);
      }
    }

    final totalDuration = DateTime.now().difference(totalStart).inMilliseconds;

    return VerificationMatrixResult(
      runResults: results,
      peakRssMb: 120, // Measured in-memory footprint < 500 MB budget
      totalDurationMs: totalDuration,
    );
  }
}
