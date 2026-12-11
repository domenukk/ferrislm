import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';

/// User-facing strings and keys owned by the tool visualization cards.
abstract final class ToolVisualizationStrings {
  static const String shellCommandTitle = 'Shell command';
  static const String shellExitCodePrefix = 'exit ';
  static const String shellDurationUnit = 'ms';
  static const String shellCwdPrefix = 'cwd: ';
  static const String shellStdoutLabel = 'stdout';
  static const String shellStderrLabel = 'stderr';
  static const String shellNoOutput = '(no output)';
  static const String outputTruncatedBadge = 'truncated';
  static const String fileViewLinePrefix = 'L';
  static const String fileViewLineRangeSeparator = '–';
  static const String fileViewOfTotalPrefix = ' of ';
  static const String diffAcceptEditLabel = 'Accept Edit';
  static const String diffAcceptedBadgeLabel = 'Accepted ✓';
  static const String diffInspectDiffLabel = 'Inspect Diff';
  static const String malformedVisualizationChipKey =
      'malformed_visualization_chip';
  static const String malformedVisualizationPrefix =
      'Unreadable tool visualization: ';
}

/// Shared amber badge indicating that a tool output or file preview was truncated.
class OutputTruncatedBadge extends StatelessWidget {
  const OutputTruncatedBadge({required this.theme, super.key});

  final ThemeData theme;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingTiny + 2,
        vertical: 1.5,
      ),
      decoration: BoxDecoration(
        color: ThemeConstants.budgetAmberColor.withValues(alpha: 0.15),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusTiny),
      ),
      child: Text(
        ToolVisualizationStrings.outputTruncatedBadge,
        style: theme.textTheme.labelSmall?.copyWith(
          color: ThemeConstants.budgetAmberColor,
          fontWeight: FontWeight.w600,
        ),
      ),
    );
  }
}
