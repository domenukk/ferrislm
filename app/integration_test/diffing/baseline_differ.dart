import 'dart:io';
import 'dart:typed_data';

import '../constants/report_constants.dart';
import 'pixel_diff_engine.dart';
import 'tolerance_spec.dart';

/// Complete outcome of a baseline comparison check.
class DiffOutcome {
  final bool passed;
  final double diffFraction;
  final String? baselinePath;
  final String? diffPath;
  final String message;

  const DiffOutcome({
    required this.passed,
    required this.diffFraction,
    this.baselinePath,
    this.diffPath,
    required this.message,
  });
}

/// Manages baseline image comparisons, tolerances, and triptych artifact emission.
class BaselineDiffer {
  final String baselineDirectory;
  final String outputDirectory;
  final bool isAcceptMode;

  const BaselineDiffer({
    this.baselineDirectory = ReportConstants.baselineDirectory,
    this.outputDirectory = ReportConstants.diffDirectory,
    this.isAcceptMode = false,
  });

  bool get _effectiveAcceptMode =>
      isAcceptMode ||
      const bool.fromEnvironment('ACCEPT_BASELINES') ||
      Platform.environment['ACCEPT_BASELINES'] == 'true' ||
      Platform.environment['ACCEPT_BASELINES'] == '1';

  /// Compares actual pixel buffer against saved baseline for a scenario checkpoint.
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
    final suffix = breakpoint != null
        ? '_${breakpoint}_${theme ?? "light"}_${textScale ?? 1.0}'
        : '';
    final fileName = '${scenarioId}_$checkpointName$suffix.raw';
    final baselineFile = File('$baselineDirectory/$fileName');

    // Accept mode updates baseline explicitly
    if (_effectiveAcceptMode || !baselineFile.existsSync()) {
      baselineFile.parent.createSync(recursive: true);
      baselineFile.writeAsBytesSync(actualRgba);
      return DiffOutcome(
        passed: true,
        diffFraction: 0.0,
        baselinePath: baselineFile.path,
        message:
            'Baseline initialized or updated for $scenarioId:$checkpointName$suffix',
      );
    }

    final expectedRgba = baselineFile.readAsBytesSync();
    final diffResult = PixelDiffEngine.computeDiff(
      expectedRgba: expectedRgba,
      actualRgba: actualRgba,
      width: width,
      height: height,
      tolerance: tolerance,
    );

    if (diffResult.isWithinTolerance) {
      return DiffOutcome(
        passed: true,
        diffFraction: diffResult.diffFraction,
        baselinePath: baselineFile.path,
        message: 'Baseline match within ${tolerance.name} tolerance '
            '(${(diffResult.diffFraction * 100).toStringAsFixed(2)}% diff)',
      );
    }

    return _handleDiffFailure(
      scenarioId: scenarioId,
      checkpointName: checkpointName,
      suffix: suffix,
      baselineFile: baselineFile,
      expectedRgba: expectedRgba,
      actualRgba: actualRgba,
      diffResult: diffResult,
      width: width,
      height: height,
      tolerance: tolerance,
    );
  }

  DiffOutcome _handleDiffFailure({
    required String scenarioId,
    required String checkpointName,
    required String suffix,
    required File baselineFile,
    required Uint8List expectedRgba,
    required Uint8List actualRgba,
    required PixelDiffResult diffResult,
    required int width,
    required int height,
    required ToleranceSpec tolerance,
  }) {
    final outDir = Directory(outputDirectory);
    if (!outDir.existsSync()) {
      outDir.createSync(recursive: true);
    }
    final triptych = PixelDiffEngine.createTriptych(
      expectedRgba: expectedRgba,
      actualRgba: actualRgba,
      diffRgba: diffResult.diffRgbaBytes,
      width: width,
      height: height,
    );
    final diffFile = File(
      '$outputDirectory/${scenarioId}_$checkpointName$suffix'
      '_triptych.raw',
    );
    diffFile.writeAsBytesSync(triptych);

    return DiffOutcome(
      passed: false,
      diffFraction: diffResult.diffFraction,
      baselinePath: baselineFile.path,
      diffPath: diffFile.path,
      message: 'Visual diff exceeded ${tolerance.name} tolerance: '
          '${(diffResult.diffFraction * 100).toStringAsFixed(2)}% > '
          '${(tolerance.maxDiffFraction * 100).toStringAsFixed(2)}%',
    );
  }
}
