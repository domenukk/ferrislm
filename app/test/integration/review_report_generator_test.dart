import 'dart:io';

import 'package:flutter_test/flutter_test.dart';

import '../../integration_test/constants/report_constants.dart';
import '../../integration_test/manifest/coverage_validator.dart';
import '../../integration_test/models/verification_result.dart';
import '../../integration_test/reporting/review_report_generator.dart';

void main() {
  group('L19.17 Review Report Generator Tests', () {
    test('generateMarkdown generates comprehensive Markdown contact sheet', () {
      const cpResult1 = CheckpointResult(
        checkpointName: 'stream_completed',
        passed: true,
        assertionsRan: ['Text matches expected output', 'Zero visual defects'],
      );
      const cpResult2 = CheckpointResult(
        checkpointName: 'approval_prompt',
        passed: false,
        assertionsRan: ['Approval bar visible'],
        errors: ['Visual diff exceeded tolerance (1.5% > 1.0%)'],
        diffPath: 'diffs/test_triptych.raw',
        diffFraction: 0.015,
      );

      const run1 = ScenarioRunResult(
        scenarioId: 'basic_chat',
        breakpoint: 'desktop',
        theme: 'light',
        textScale: 1.0,
        passed: true,
        checkpointResults: [cpResult1],
        durationMs: 120,
      );
      const run2 = ScenarioRunResult(
        scenarioId: 'tool_approval_prompt',
        breakpoint: 'mobile',
        theme: 'dark',
        textScale: 2.0,
        passed: false,
        checkpointResults: [cpResult2],
        durationMs: 150,
      );

      const matrixResult = VerificationMatrixResult(
        runResults: [run1, run2],
        peakRssMb: 140,
        totalDurationMs: 270,
      );

      final coverage = CoverageValidator.validateManifestCoverage();
      const generator = ReviewReportGenerator();

      final markdown = generator.generateMarkdown(
        matrixResult: matrixResult,
        coverage: coverage,
      );

      // Verify sections
      expect(markdown, contains(ReportConstants.reportTitle));
      expect(markdown, contains('### Executive Summary'));
      expect(markdown, contains('### Matrix Execution Grid'));
      expect(markdown, contains('### Checkpoint Assertions & Visual Audits'));
      expect(markdown, contains('### L18 Feature Specification Coverage'));
      expect(markdown, contains('Honesty Invariant'));
      expect(markdown, contains('`basic_chat`'));
      expect(markdown, contains('`tool_approval_prompt`'));
      expect(markdown, contains('Peak RSS Memory'));
      expect(markdown, contains('140 MB'));
    });

    test('writeReportToFile outputs physical markdown document to disk', () {
      final tempDir = Directory.systemTemp.createTempSync('flm_report_test_');
      addTearDown(() => tempDir.deleteSync(recursive: true));

      final generator = ReviewReportGenerator(outputDirectory: tempDir.path);
      const matrixResult = VerificationMatrixResult(
        runResults: <ScenarioRunResult>[],
        peakRssMb: 95,
        totalDurationMs: 50,
      );

      final reportFile = generator.writeReportToFile(
        matrixResult: matrixResult,
      );

      expect(reportFile.existsSync(), isTrue);
      final content = reportFile.readAsStringSync();
      expect(content, contains(ReportConstants.reportTitle));
      expect(content, contains('95 MB'));
    });
  });
}
