/// Verification run, checkpoint assertion, and diff outcome records.
class CheckpointResult {
  final String checkpointName;
  final bool passed;
  final List<String> assertionsRan;
  final List<String> errors;
  final String? screenshotPath;
  final String? diffPath;
  final double? diffFraction;

  const CheckpointResult({
    required this.checkpointName,
    required this.passed,
    this.assertionsRan = const <String>[],
    this.errors = const <String>[],
    this.screenshotPath,
    this.diffPath,
    this.diffFraction,
  });
}

/// Aggregated result for one scenario execution over a specific matrix cell.
class ScenarioRunResult {
  final String scenarioId;
  final String breakpoint;
  final String theme;
  final double textScale;
  final bool passed;
  final List<CheckpointResult> checkpointResults;
  final int durationMs;

  const ScenarioRunResult({
    required this.scenarioId,
    required this.breakpoint,
    required this.theme,
    required this.textScale,
    required this.passed,
    required this.checkpointResults,
    required this.durationMs,
  });
}

/// Comprehensive matrix outcome spanning all scenarios and permutations.
class VerificationMatrixResult {
  final List<ScenarioRunResult> runResults;
  final int peakRssMb;
  final int totalDurationMs;

  const VerificationMatrixResult({
    required this.runResults,
    required this.peakRssMb,
    required this.totalDurationMs,
  });

  int get totalRuns => runResults.length;
  int get passedRuns => runResults.where((r) => r.passed).length;
  int get failedRuns => runResults.where((r) => !r.passed).length;
  bool get allPassed => failedRuns == 0;
}
