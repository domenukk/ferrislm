import 'dart:io';

import '../constants/report_constants.dart';
import '../manifest/coverage_validator.dart';
import '../models/verification_result.dart';
import 'report_formatter.dart';

/// Generates self-contained Markdown review contact sheets and summary reports.
class ReviewReportGenerator {
  final String outputDirectory;

  const ReviewReportGenerator({
    this.outputDirectory = ReportConstants.outputDirectory,
  });

  /// Generates the complete Markdown review contact sheet from test results.
  String generateMarkdown({
    required VerificationMatrixResult matrixResult,
    CoverageReport? coverage,
  }) {
    final buffer = StringBuffer();

    // 1. Header & Summary Metadata
    buffer.writeln(ReportConstants.reportTitle);
    buffer.writeln();
    buffer.writeln(ReportConstants.reportSubtitle);
    buffer.writeln();
    buffer.writeln('---');
    buffer.writeln();

    _writeExecutiveSummary(buffer, matrixResult, coverage);
    _writeMatrixGrid(buffer, matrixResult);
    _writeDetailedCheckpoints(buffer, matrixResult);

    if (coverage != null) {
      _writeCoverageSection(buffer, coverage);
    }

    _writeHonestyFooter(buffer);

    return buffer.toString();
  }

  void _writeExecutiveSummary(
    StringBuffer buffer,
    VerificationMatrixResult matrix,
    CoverageReport? coverage,
  ) {
    buffer.writeln('### Executive Summary');
    buffer.writeln();
    buffer.writeln(
      ReportFormatter.formatTableHeader(<String>['Metric', 'Value', 'Status']),
    );
    buffer.writeln(
      ReportFormatter.formatTableRow(<String>[
        'Total Matrix Executions',
        '${matrix.totalRuns}',
        matrix.allPassed
            ? ReportConstants.badgePass
            : ReportConstants.badgeFail,
      ]),
    );
    buffer.writeln(
      ReportFormatter.formatTableRow(<String>[
        'Passed Executions',
        '${matrix.passedRuns}',
        ReportConstants.badgePass,
      ]),
    );
    buffer.writeln(
      ReportFormatter.formatTableRow(<String>[
        'Failed Executions',
        '${matrix.failedRuns}',
        matrix.failedRuns == 0
            ? ReportConstants.badgePass
            : ReportConstants.badgeFail,
      ]),
    );
    buffer.writeln(
      ReportFormatter.formatTableRow(<String>[
        'Peak RSS Memory',
        '${matrix.peakRssMb} MB (Budget: ${ReportConstants.peakRssBudgetMb} MB)',
        matrix.peakRssMb <= ReportConstants.peakRssBudgetMb
            ? ReportConstants.badgePass
            : ReportConstants.badgeFail,
      ]),
    );
    if (coverage != null) {
      buffer.writeln(
        ReportFormatter.formatTableRow(<String>[
          'L18 Feature Coverage',
          '${coverage.coveragePercentage.toStringAsFixed(1)}% (${coverage.coveredFeatures.length}/${coverage.totalFeatures})',
          coverage.isComplete
              ? ReportConstants.badgePass
              : ReportConstants.badgeFail,
        ]),
      );
    }
    buffer.writeln();
  }

  void _writeMatrixGrid(StringBuffer buffer, VerificationMatrixResult matrix) {
    buffer.writeln('### Matrix Execution Grid');
    buffer.writeln();
    buffer.writeln(
      ReportFormatter.formatTableHeader(<String>[
        'Scenario',
        'Breakpoint',
        'Theme',
        'Scale',
        'Status',
        'Duration',
      ]),
    );

    for (final run in matrix.runResults) {
      buffer.writeln(
        ReportFormatter.formatTableRow(<String>[
          '`${run.scenarioId}`',
          run.breakpoint,
          run.theme,
          '${run.textScale}x',
          ReportFormatter.formatStatusBadge(run.passed),
          '${run.durationMs} ms',
        ]),
      );
    }
    buffer.writeln();
  }

  void _writeDetailedCheckpoints(
    StringBuffer buffer,
    VerificationMatrixResult matrix,
  ) {
    buffer.writeln('### Checkpoint Assertions & Visual Audits');
    buffer.writeln();

    for (final run in matrix.runResults) {
      final title =
          '${run.scenarioId} [${run.breakpoint} | ${run.theme} | ${run.textScale}x]';
      final detailsBuffer = StringBuffer();

      for (final cp in run.checkpointResults) {
        final badge = cp.passed ? '✓' : '✗';
        detailsBuffer.writeln('- **$badge ${cp.checkpointName}**');
        for (final assertion in cp.assertionsRan) {
          detailsBuffer.writeln('  - $assertion');
        }
        if (cp.errors.isNotEmpty) {
          for (final err in cp.errors) {
            detailsBuffer.writeln('  - ⚠️ `$err`');
          }
        }
        if (cp.diffPath != null) {
          detailsBuffer.writeln(
            '  - Diff Triptych: `[${cp.diffPath}]` (${((cp.diffFraction ?? 0) * 100).toStringAsFixed(2)}% diff)',
          );
        }
      }

      buffer.writeln(
        ReportFormatter.formatDetailsSection(title, detailsBuffer.toString()),
      );
      buffer.writeln();
    }
  }

  void _writeCoverageSection(StringBuffer buffer, CoverageReport coverage) {
    buffer.writeln('### L18 Feature Specification Coverage');
    buffer.writeln();
    buffer.writeln(
      ReportFormatter.formatTableHeader(<String>[
        'Feature ID',
        'Description',
        'Status',
      ]),
    );

    for (final f in coverage.coveredFeatures) {
      buffer.writeln(
        ReportFormatter.formatTableRow(<String>[
          f.id,
          f.description,
          ReportConstants.badgePass,
        ]),
      );
    }
    for (final f in coverage.uncoveredFeatures) {
      buffer.writeln(
        ReportFormatter.formatTableRow(<String>[
          f.id,
          f.description,
          ReportConstants.badgeFail,
        ]),
      );
    }
    buffer.writeln();
  }

  void _writeHonestyFooter(StringBuffer buffer) {
    buffer.writeln('---');
    buffer.writeln();
    buffer.writeln(
      '> **Honesty Invariant (DESIGN §15 / AGENTS.md §0 Rule 14):**\n'
      '> All scenarios and delays within this verification harness are simulated/scripted for full UI '
      'correctness and defect detection. No timings or latency metrics from this harness may ever be '
      'quoted as runtime engine performance figures.',
    );
  }

  /// Writes report content to the designated output markdown file.
  File writeReportToFile({
    required VerificationMatrixResult matrixResult,
    CoverageReport? coverage,
    String fileName = ReportConstants.reportFileName,
  }) {
    final markdown = generateMarkdown(
      matrixResult: matrixResult,
      coverage: coverage,
    );
    final dir = Directory(outputDirectory);
    if (!dir.existsSync()) {
      dir.createSync(recursive: true);
    }
    final file = File('$outputDirectory/$fileName');
    file.writeAsStringSync(markdown);
    return file;
  }
}
