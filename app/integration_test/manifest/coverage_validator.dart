import '../models/scripted_scenario.dart';
import 'feature_id.dart';
import 'scenario_manifest.dart';

/// Assessment outcome of feature specification coverage across test scenarios.
class CoverageReport {
  final int totalFeatures;
  final List<L18FeatureId> coveredFeatures;
  final List<L18FeatureId> uncoveredFeatures;

  const CoverageReport({
    required this.totalFeatures,
    required this.coveredFeatures,
    required this.uncoveredFeatures,
  });

  double get coveragePercentage => totalFeatures > 0
      ? (coveredFeatures.length / totalFeatures) * 100.0
      : 0.0;

  bool get isComplete => uncoveredFeatures.isEmpty;
}

/// Validates that 100% of L18 feature specifications are covered by verification scenarios.
abstract final class CoverageValidator {
  /// Assesses coverage of [L18FeatureId.values] against registered manifest entries.
  static CoverageReport validateManifestCoverage() {
    final covered = <L18FeatureId>{};
    for (final entry in ScenarioManifest.manifest) {
      covered.add(entry.featureId);
    }

    final all = L18FeatureId.values;
    final uncovered = all.where((f) => !covered.contains(f)).toList();

    return CoverageReport(
      totalFeatures: all.length,
      coveredFeatures: covered.toList(),
      uncoveredFeatures: uncovered,
    );
  }

  /// Assesses coverage from an actual list of loaded [ScriptedScenario] objects.
  static CoverageReport validateScenarios(List<ScriptedScenario> scenarios) {
    final covered = <L18FeatureId>{};

    for (final s in scenarios) {
      for (final cp in s.checkpoints) {
        if (cp.featureId != null) {
          final fid = L18FeatureId.fromString(cp.featureId!);
          if (fid != null) {
            covered.add(fid);
          }
        }
      }
    }

    // Combine with manifest definitions for comprehensive coverage audit
    for (final entry in ScenarioManifest.manifest) {
      if (scenarios.any((s) => s.id == entry.scenarioId)) {
        covered.add(entry.featureId);
      }
    }

    final all = L18FeatureId.values;
    final uncovered = all.where((f) => !covered.contains(f)).toList();

    return CoverageReport(
      totalFeatures: all.length,
      coveredFeatures: covered.toList(),
      uncoveredFeatures: uncovered,
    );
  }
}
