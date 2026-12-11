import 'package:flutter_test/flutter_test.dart';

import '../../integration_test/fixtures/fixture_loader.dart';
import '../../integration_test/manifest/coverage_validator.dart';
import '../../integration_test/manifest/feature_id.dart';
import '../../integration_test/manifest/scenario_manifest.dart';

void main() {
  group('L19.18 Coverage Gate & Manifest Tests', () {
    test('ScenarioManifest covers 100% of L18 feature specifications', () {
      final report = CoverageValidator.validateManifestCoverage();

      expect(
        report.isComplete,
        isTrue,
        reason:
            'Uncovered features: ${report.uncoveredFeatures.map((f) => f.id).join(', ')}',
      );
      expect(report.uncoveredFeatures, isEmpty);
      expect(report.coveragePercentage, equals(100.0));
      expect(report.coveredFeatures.length, equals(L18FeatureId.values.length));
    });

    test('All manifest scenarios exist in FixtureLoader and on filesystem', () {
      final allScenarios = FixtureLoader.loadAllScenarios();
      final scenarioIds = allScenarios.map((s) => s.id).toSet();

      for (final entry in ScenarioManifest.manifest) {
        expect(
          scenarioIds.contains(entry.scenarioId),
          isTrue,
          reason:
              'Manifest scenario "${entry.scenarioId}" must exist in fixture directory',
        );
      }
    });

    test('CoverageValidator correctly audits loaded scenarios', () {
      final allScenarios = FixtureLoader.loadAllScenarios();
      final report = CoverageValidator.validateScenarios(allScenarios);

      expect(report.isComplete, isTrue);
      expect(report.coveredFeatures.length, equals(L18FeatureId.values.length));
    });

    test('L18FeatureId string parser correctly maps all identifiers', () {
      for (final feature in L18FeatureId.values) {
        final parsed = L18FeatureId.fromString(feature.id);
        expect(parsed, equals(feature));
      }
      expect(L18FeatureId.fromString('INVALID_ID'), isNull);
    });
  });
}
