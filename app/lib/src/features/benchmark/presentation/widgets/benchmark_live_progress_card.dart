import 'package:flutter/material.dart';

import '../../../../core/constants/benchmark_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/utils/formatting_utils.dart';
import '../../../nerd_stats/widgets/sparkline_painter.dart';

/// Renders the live progress card of the in-app benchmark studio:
/// active execution phase label, live instantaneous `tok/s`, decode progress bar,
/// `tok/s` sparkline history, streaming token preview window, and responsive
/// Host RSS / GPU VRAM gauges against system memory limits.
class BenchmarkLiveProgressCard extends StatelessWidget {
  const BenchmarkLiveProgressCard({
    super.key,
    required this.currentPhaseLabel,
    required this.isRunning,
    this.isCompleted = false,
    required this.completedDecodeTokens,
    required this.totalDecodeTokens,
    required this.instantaneousTokPerSHistory,
    required this.liveTokenStreamPreview,
    required this.effectiveRssBytes,
    required this.rssBudgetBytes,
    required this.effectiveVramBytes,
    required this.vramBudgetBytes,
  });

  final String currentPhaseLabel;
  final bool isRunning;
  final bool isCompleted;
  final int completedDecodeTokens;
  final int totalDecodeTokens;
  final List<double> instantaneousTokPerSHistory;
  final String liveTokenStreamPreview;
  final int effectiveRssBytes;
  final int rssBudgetBytes;
  final int effectiveVramBytes;
  final int vramBudgetBytes;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;

    if (isCompleted && !isRunning) {
      return _buildCompletedCompactSummary(theme: theme, colors: colors);
    }

    final double latestInstTokPerS = instantaneousTokPerSHistory.isNotEmpty
        ? instantaneousTokPerSHistory.last
        : 0.0;

    return Card(
      key: BenchmarkConstants.liveProgressCardKey,
      margin: EdgeInsets.zero,
      color: colors.surfaceContainerLow,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            _buildHeaderRow(
              theme: theme,
              colors: colors,
              latestInstTokPerS: latestInstTokPerS,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            LinearProgressIndicator(
              key: BenchmarkConstants.decodeProgressBarKey,
              value: totalDecodeTokens > 0
                  ? (completedDecodeTokens / totalDecodeTokens).clamp(0.0, 1.0)
                  : 0.0,
            ),
            if (instantaneousTokPerSHistory.isNotEmpty ||
                isRunning) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingSmall),
              SizedBox(
                key: BenchmarkConstants.liveSparklineKey,
                height: BenchmarkConstants.sparklineHeight,
                width: double.infinity,
                child: CustomPaint(
                  painter: SparklinePainter(
                    data: instantaneousTokPerSHistory,
                    lineColor: colors.primary,
                    fillColor: colors.primary.withValues(
                      alpha: BenchmarkConstants.sparklineFillAlpha,
                    ),
                  ),
                ),
              ),
            ],
            if (liveTokenStreamPreview.isNotEmpty) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingSmall),
              _buildTokenPreviewBox(theme: theme, colors: colors),
            ],
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildMemoryGaugesSection(theme: theme),
          ],
        ),
      ),
    );
  }

  Widget _buildCompletedCompactSummary({
    required ThemeData theme,
    required ColorScheme colors,
  }) {
    final String memorySummary = _buildCompactMemorySummary();
    return Container(
      key: BenchmarkConstants.liveProgressCardKey,
      padding: const EdgeInsets.symmetric(
        horizontal: BenchmarkConstants.completedSummaryHorizontalPadding,
        vertical: BenchmarkConstants.completedSummaryVerticalPadding,
      ),
      decoration: BoxDecoration(
        color: colors.surfaceContainerLow,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: LayoutBuilder(
        builder: (BuildContext context, BoxConstraints constraints) {
          final double maxSummaryWidth = constraints.maxWidth *
              BenchmarkConstants.completedMemorySummaryMaxWidthFactor;
          return Row(
            children: <Widget>[
              Icon(
                Icons.check_circle_outline_rounded,
                size: BenchmarkConstants.completedSummaryIconSize,
                color: colors.primary,
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Expanded(
                child: Text(
                  key: BenchmarkConstants.phaseStatusLabelKey,
                  BenchmarkConstants.sanitizeDisplayLabel(currentPhaseLabel),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.labelMedium?.copyWith(
                    fontWeight: FontWeight.w600,
                    color: colors.onSurface,
                    fontFeatures: const <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                  ),
                ),
              ),
              if (memorySummary.isNotEmpty) ...<Widget>[
                const SizedBox(width: LayoutConstants.spacingSmall),
                ConstrainedBox(
                  constraints: BoxConstraints(maxWidth: maxSummaryWidth),
                  child: Text(
                    memorySummary,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.labelSmall?.copyWith(
                      color: colors.onSurfaceVariant,
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      fontFeatures: const <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                    ),
                  ),
                ),
              ],
            ],
          );
        },
      ),
    );
  }

  String _buildCompactMemorySummary() {
    final List<String> parts = <String>[
      if (effectiveRssBytes > 0)
        '${BenchmarkConstants.rssShortPrefix}${FormattingUtils.formatCompactBytes(effectiveRssBytes)}',
      if (effectiveVramBytes > 0)
        '${BenchmarkConstants.vramShortPrefix}${FormattingUtils.formatCompactBytes(effectiveVramBytes)}',
    ];
    return parts.join(BenchmarkConstants.completedMemorySummarySeparator);
  }

  Widget _buildHeaderRow({
    required ThemeData theme,
    required ColorScheme colors,
    required double latestInstTokPerS,
  }) {
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: <Widget>[
        Expanded(
          child: Text(
            key: BenchmarkConstants.phaseStatusLabelKey,
            currentPhaseLabel,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.titleSmall?.copyWith(
              fontWeight: FontWeight.w700,
              color: colors.primary,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
        ),
        if (isRunning)
          Text(
            key: BenchmarkConstants.liveInstantaneousTpsKey,
            BenchmarkConstants.instantTokPerSLabel(latestInstTokPerS),
            style: theme.textTheme.labelLarge?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
              fontWeight: FontWeight.w700,
            ),
          ),
      ],
    );
  }

  Widget _buildTokenPreviewBox({
    required ThemeData theme,
    required ColorScheme colors,
  }) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: colors.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(
          BenchmarkConstants.tokenPreviewBorderRadius,
        ),
      ),
      child: Text(
        key: BenchmarkConstants.liveTokenPreviewKey,
        liveTokenStreamPreview,
        maxLines: BenchmarkConstants.tokenPreviewMaxLines,
        overflow: TextOverflow.ellipsis,
        style: theme.textTheme.bodySmall?.copyWith(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
        ),
      ),
    );
  }

  Widget _buildMemoryGaugesSection({required ThemeData theme}) {
    final double rssFraction = rssBudgetBytes > 0
        ? (effectiveRssBytes / rssBudgetBytes).clamp(0.0, 1.0)
        : 0.0;
    final double vramFraction = vramBudgetBytes > 0
        ? (effectiveVramBytes / vramBudgetBytes).clamp(0.0, 1.0)
        : 0.0;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            BenchmarkConstants.compactMemoryGaugeBreakpoint;
        final String rssText = _formatMemoryLabel(
          prefix: ToolActionConstants.hostRssPrefix,
          effectiveBytes: effectiveRssBytes,
          budgetBytes: rssBudgetBytes,
        );
        final String vramText = _formatMemoryLabel(
          prefix: ToolActionConstants.gpuVramPrefix,
          effectiveBytes: effectiveVramBytes,
          budgetBytes: vramBudgetBytes,
        );

        final Widget rssGauge = _buildSingleMemoryGauge(
          theme: theme,
          labelKey: BenchmarkConstants.liveRssLabelKey,
          label: rssText,
          fraction: rssFraction,
        );
        final Widget vramGauge = _buildSingleMemoryGauge(
          theme: theme,
          labelKey: BenchmarkConstants.liveVramLabelKey,
          label: vramText,
          fraction: vramFraction,
        );

        if (isCompact) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              rssGauge,
              const SizedBox(height: LayoutConstants.spacingSmall),
              vramGauge,
            ],
          );
        }

        return Row(
          children: <Widget>[
            Expanded(child: rssGauge),
            const SizedBox(width: LayoutConstants.spacingMedium),
            Expanded(child: vramGauge),
          ],
        );
      },
    );
  }

  String _formatMemoryLabel({
    required String prefix,
    required int effectiveBytes,
    required int budgetBytes,
  }) {
    if (budgetBytes > 0) {
      return '$prefix${FormattingUtils.formatBytes(effectiveBytes)} / ${FormattingUtils.formatBytes(budgetBytes)}';
    }
    if (effectiveBytes > 0) {
      return '$prefix${FormattingUtils.formatBytes(effectiveBytes)}';
    }
    return '$prefix${BenchmarkConstants.missingDataDash}';
  }

  Widget _buildSingleMemoryGauge({
    required ThemeData theme,
    required Key labelKey,
    required String label,
    required double fraction,
  }) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Text(
          key: labelKey,
          label,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: theme.textTheme.labelSmall?.copyWith(
            fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
          ),
        ),
        const SizedBox(height: BenchmarkConstants.gaugeBarSpacing),
        LinearProgressIndicator(value: fraction),
      ],
    );
  }
}
