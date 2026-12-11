import 'package:flutter/material.dart';

import '../../../../core/constants/benchmark_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../models/model_benchmark_report.dart';

@immutable
class _ScorecardMetricItem {
  const _ScorecardMetricItem({
    required this.cellKey,
    required this.label,
    required this.value,
  });

  final Key cellKey;
  final String label;
  final String value;
}

/// Renders the completed hardware scorecard section of [ModelBenchmarkSheet],
/// displaying authoritative average throughput, latency quantiles, memory residency,
/// stacked phase breakdown bar, and receipt export actions.
class BenchmarkCompletedScorecard extends StatelessWidget {
  const BenchmarkCompletedScorecard({
    super.key,
    required this.report,
    required this.onCopyMarkdown,
    required this.onExportJson,
  });

  final ModelBenchmarkReport report;
  final VoidCallback onCopyMarkdown;
  final VoidCallback onExportJson;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;

    return Card(
      key: BenchmarkConstants.completedScorecardKey,
      margin: EdgeInsets.zero,
      color: colors.surfaceContainerLow,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            _buildHeaderRow(theme: theme),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildMetricsTable(theme: theme, colors: colors),
            if (report.phaseBreakdown.isNotEmpty) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingMedium),
              _buildPhaseBreakdownSection(theme: theme, colors: colors),
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildHeaderRow({required ThemeData theme}) {
    return Wrap(
      alignment: WrapAlignment.spaceBetween,
      crossAxisAlignment: WrapCrossAlignment.center,
      spacing: LayoutConstants.spacingSmall,
      runSpacing: LayoutConstants.spacingSmall,
      children: <Widget>[
        Text(
          BenchmarkConstants.hardwareScorecardTitle,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: theme.textTheme.titleSmall?.copyWith(
            fontWeight: FontWeight.w700,
          ),
        ),
        Wrap(
          spacing: LayoutConstants.spacingSmall,
          runSpacing: LayoutConstants.spacingTiny,
          children: <Widget>[
            OutlinedButton.icon(
              key: BenchmarkConstants.copyMarkdownButtonKey,
              style: OutlinedButton.styleFrom(
                visualDensity: VisualDensity.compact,
                minimumSize: const Size(
                  BenchmarkConstants.actionButtonMinWidth,
                  BenchmarkConstants.actionButtonMinHeight,
                ),
                padding: const EdgeInsets.symmetric(
                  horizontal: BenchmarkConstants.actionButtonHorizontalPadding,
                  vertical: BenchmarkConstants.actionButtonVerticalPadding,
                ),
              ),
              icon: const Icon(
                Icons.copy,
                size: BenchmarkConstants.actionButtonIconSize,
              ),
              label: const Text(BenchmarkConstants.copyMarkdownAction),
              onPressed: onCopyMarkdown,
            ),
            OutlinedButton.icon(
              key: BenchmarkConstants.exportJsonButtonKey,
              style: OutlinedButton.styleFrom(
                visualDensity: VisualDensity.compact,
                minimumSize: const Size(
                  BenchmarkConstants.actionButtonMinWidth,
                  BenchmarkConstants.actionButtonMinHeight,
                ),
                padding: const EdgeInsets.symmetric(
                  horizontal: BenchmarkConstants.actionButtonHorizontalPadding,
                  vertical: BenchmarkConstants.actionButtonVerticalPadding,
                ),
              ),
              icon: const Icon(
                Icons.data_object,
                size: BenchmarkConstants.actionButtonIconSize,
              ),
              label: const Text(ToolActionConstants.exportJsonAction),
              onPressed: onExportJson,
            ),
          ],
        ),
      ],
    );
  }

  List<_ScorecardMetricItem> _buildMetricItems() {
    final ResidencyAndMemoryReceipt receipt = report.residencyReceipt;
    return <_ScorecardMetricItem>[
      _ScorecardMetricItem(
        cellKey: BenchmarkConstants.scorecardPrefillTpsKey,
        label: ToolActionConstants.prefillTpsLabel,
        value: BenchmarkConstants.avgTokPerSLabel(report.prefillTokPerS),
      ),
      _ScorecardMetricItem(
        cellKey: BenchmarkConstants.scorecardDecodeTpsKey,
        label: ToolActionConstants.decodeTpsLabel,
        value: BenchmarkConstants.avgTokPerSLabel(report.decodeTokPerS),
      ),
      _ScorecardMetricItem(
        cellKey: BenchmarkConstants.scorecardTtftMsKey,
        label: ToolActionConstants.ttftMsLabel,
        value: BenchmarkConstants.msLabel(report.ttftMs),
      ),
      _ScorecardMetricItem(
        cellKey: BenchmarkConstants.scorecardItlQuantilesKey,
        label: ToolActionConstants.itlQuantilesLabel,
        value: BenchmarkConstants.itlQuantilesValue(
          report.itlP10Ms,
          report.itlP50Ms,
          report.itlP90Ms,
          report.itlMpr,
        ),
      ),
      _ScorecardMetricItem(
        cellKey: BenchmarkConstants.scorecardGpuSaturationKey,
        label: ToolActionConstants.gpuSaturationLabel,
        value: BenchmarkConstants.pctLabel(report.gpuSaturationPct),
      ),
      _ScorecardMetricItem(
        cellKey: BenchmarkConstants.scorecardResidencyClassKey,
        label: ToolActionConstants.residencyClassLabel,
        value: receipt.displayResidencyClass,
      ),
      _ScorecardMetricItem(
        cellKey: BenchmarkConstants.scorecardStreamModeKey,
        label: ToolActionConstants.streamModeLabel,
        value: receipt.displayStreamMode,
      ),
      _ScorecardMetricItem(
        cellKey: BenchmarkConstants.scorecardExpertHitRateKey,
        label: ToolActionConstants.moeCacheHitRateLabel,
        value: BenchmarkConstants.expertHitRateValue(
          receipt.expertHitRatePct,
          receipt.slotPoolAdmittedSlots,
          receipt.slotPoolCapacitySlots,
        ),
      ),
    ];
  }

  Widget _buildMetricsTable({
    required ThemeData theme,
    required ColorScheme colors,
  }) {
    final List<_ScorecardMetricItem> items = _buildMetricItems();
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isTwoPairWide = constraints.maxWidth >=
            BenchmarkConstants.compactScorecardTableBreakpoint;
        if (!isTwoPairWide) {
          return Table(
            defaultVerticalAlignment: TableCellVerticalAlignment.middle,
            columnWidths: const <int, TableColumnWidth>{
              0: IntrinsicColumnWidth(),
              1: FlexColumnWidth(),
            },
            children: items.map((_ScorecardMetricItem item) {
              return TableRow(
                children: <Widget>[
                  _buildMetricLabelCell(
                      theme: theme, colors: colors, item: item),
                  _buildMetricValueCell(
                      theme: theme, colors: colors, item: item),
                ],
              );
            }).toList(growable: false),
          );
        }

        final List<TableRow> rows = <TableRow>[];
        for (int i = 0; i < items.length; i += 2) {
          final _ScorecardMetricItem left = items[i];
          final _ScorecardMetricItem? right =
              (i + 1 < items.length) ? items[i + 1] : null;
          rows.add(
            TableRow(
              children: <Widget>[
                _buildMetricLabelCell(theme: theme, colors: colors, item: left),
                _buildMetricValueCell(theme: theme, colors: colors, item: left),
                const SizedBox(width: BenchmarkConstants.scorecardTablePairGap),
                right != null
                    ? _buildMetricLabelCell(
                        theme: theme,
                        colors: colors,
                        item: right,
                      )
                    : const SizedBox.shrink(),
                right != null
                    ? _buildMetricValueCell(
                        theme: theme,
                        colors: colors,
                        item: right,
                      )
                    : const SizedBox.shrink(),
              ],
            ),
          );
        }

        return Table(
          defaultVerticalAlignment: TableCellVerticalAlignment.middle,
          columnWidths: const <int, TableColumnWidth>{
            0: IntrinsicColumnWidth(),
            1: FlexColumnWidth(),
            2: FixedColumnWidth(BenchmarkConstants.scorecardTablePairGap),
            3: IntrinsicColumnWidth(),
            4: FlexColumnWidth(),
          },
          children: rows,
        );
      },
    );
  }

  Widget _buildMetricLabelCell({
    required ThemeData theme,
    required ColorScheme colors,
    required _ScorecardMetricItem item,
  }) {
    return Padding(
      padding: const EdgeInsets.only(
        top: BenchmarkConstants.scorecardTableRowVerticalPadding,
        bottom: BenchmarkConstants.scorecardTableRowVerticalPadding,
        right: LayoutConstants.spacingSmall,
      ),
      child: Text(
        item.label,
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
        style: theme.textTheme.labelMedium?.copyWith(
          color: colors.onSurfaceVariant,
        ),
      ),
    );
  }

  Widget _buildMetricValueCell({
    required ThemeData theme,
    required ColorScheme colors,
    required _ScorecardMetricItem item,
  }) {
    return Padding(
      key: item.cellKey,
      padding: const EdgeInsets.symmetric(
        vertical: BenchmarkConstants.scorecardTableRowVerticalPadding,
      ),
      child: Text(
        item.value,
        textAlign: TextAlign.right,
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
        style: theme.textTheme.bodySmall?.copyWith(
          color: colors.onSurface,
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
          fontWeight: FontWeight.w700,
        ),
      ),
    );
  }

  Widget _buildPhaseBreakdownSection({
    required ThemeData theme,
    required ColorScheme colors,
  }) {
    final bool isDark = theme.brightness == Brightness.dark;
    final List<Color> palette = <Color>[
      colors.primary,
      colors.secondary,
      colors.tertiary,
      isDark
          ? BenchmarkConstants.darkPhase4Color
          : BenchmarkConstants.lightPhase4Color,
      isDark
          ? BenchmarkConstants.darkPhase5Color
          : BenchmarkConstants.lightPhase5Color,
      isDark
          ? BenchmarkConstants.darkPhase6Color
          : BenchmarkConstants.lightPhase6Color,
    ];

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Text(
          ToolActionConstants.stackedPhaseBreakdownTitle,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: theme.textTheme.labelLarge?.copyWith(
            fontWeight: FontWeight.w700,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        ClipRRect(
          borderRadius: BorderRadius.circular(
            BenchmarkConstants.phaseBarBorderRadius,
          ),
          child: SizedBox(
            key: BenchmarkConstants.scorecardPhaseBreakdownBarKey,
            height: BenchmarkConstants.phaseBarHeight,
            child: Row(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: report.phaseBreakdown.asMap().entries.map((entry) {
                final int idx = entry.key;
                final PhaseBreakdownEntry item = entry.value;
                final int flexWeight =
                    (item.percentage * 10).round().clamp(1, 1000);
                return Expanded(
                  flex: flexWeight,
                  child: Container(
                    color: palette[idx % palette.length],
                    alignment: Alignment.center,
                  ),
                );
              }).toList(),
            ),
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        Wrap(
          spacing: LayoutConstants.spacingSmall,
          runSpacing: LayoutConstants.spacingTiny,
          children: report.phaseBreakdown.map((PhaseBreakdownEntry entry) {
            return Container(
              padding: const EdgeInsets.symmetric(
                horizontal: BenchmarkConstants.phaseLegendHorizontalPadding,
                vertical: BenchmarkConstants.phaseLegendVerticalPadding,
              ),
              decoration: BoxDecoration(
                color: colors.surfaceContainerHighest.withValues(
                  alpha: BenchmarkConstants.phaseLegendBgAlpha,
                ),
                borderRadius: BorderRadius.circular(
                  BenchmarkConstants.phaseLegendBorderRadius,
                ),
              ),
              child: Text(
                key: BenchmarkConstants.phaseBreakdownItemKey(entry.phaseKey),
                BenchmarkConstants.phaseLegendValue(
                  entry.displayLabel,
                  entry.percentage,
                  entry.durationUs,
                ),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.bodySmall?.copyWith(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
            );
          }).toList(),
        ),
      ],
    );
  }
}
