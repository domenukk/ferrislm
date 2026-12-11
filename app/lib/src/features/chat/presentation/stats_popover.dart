import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/utils/formatting_utils.dart';
import '../../composer/presentation/widgets/attachment_dialog_helpers.dart';
import '../../nerd_stats/presentation/turn_stats_formatting.dart';
import '../../nerd_stats/widgets/expert_activation_heatmap.dart';
import '../../nerd_stats/widgets/layer_timings_breakdown.dart';
import '../../nerd_stats/widgets/unreported_metric.dart';
import '../models/message_stats.dart';

/// Modal bottom sheet popover presenting per-message inference telemetry:
/// model & weights format, RAM/VRAM peaks, disk streaming metrics, the 2D
/// active MoE expert heatmap and the per-layer execution latency breakdown.
///
/// Only backend-reported values are shown; missing scalars render
/// [UnreportedMetric] and missing sections render [UnreportedMetricSection].
class StatsPopover extends StatelessWidget {
  final MessageStats stats;
  final ScrollController? scrollController;
  final bool? isRemote;

  /// Initial fractional height of the modal bottom sheet.
  static const double _sheetInitialChildSize = 0.88;

  /// Minimum fractional height of the modal bottom sheet.
  static const double _sheetMinChildSize = 0.45;

  /// Maximum fractional height of the modal bottom sheet.
  static const double _sheetMaxChildSize = 0.96;

  /// Width of the top drag-handle pill.
  static const double _dragHandleWidth = 36.0;

  /// Height of the top drag-handle pill.
  static const double _dragHandleHeight = 4.0;

  /// Corner radius of the top drag-handle pill.
  static const double _dragHandleRadius = 2.0;

  /// Opacity of the top drag-handle pill.
  static const double _dragHandleOpacity = 0.35;

  /// Icon size of the close button in the pinned header.
  static const double _closeIconSize = 18.0;

  /// Maximum lines for the pinned popover header title.
  static const int _headerTitleMaxLines = 1;

  const StatsPopover({
    super.key,
    required this.stats,
    this.scrollController,
    this.isRemote,
  });

  /// Displays the stats popover modal bottom sheet.
  static Future<void> show(
    BuildContext context,
    MessageStats stats, {
    bool? isRemote,
  }) {
    bool completed = false;
    return ModalGate.show<void>(
      context: context,
      builder: (context) => ModalGateDisposeGuard(
        isCompleted: () => completed,
        child: Align(
          alignment: Alignment.bottomCenter,
          child: Material(
            type: MaterialType.transparency,
            child: DraggableScrollableSheet(
              initialChildSize: _sheetInitialChildSize,
              minChildSize: _sheetMinChildSize,
              maxChildSize: _sheetMaxChildSize,
              expand: false,
              builder: (context, scrollController) => StatsPopover(
                stats: stats,
                scrollController: scrollController,
                isRemote: isRemote,
              ),
            ),
          ),
        ),
      ),
    ).whenComplete(() {
      completed = true;
    });
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Container(
      key: const Key('turn_stats_popover_container'),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow,
        borderRadius: const BorderRadius.vertical(
          top: Radius.circular(LayoutConstants.radiusLarge),
        ),
      ),
      child: Column(
        children: <Widget>[
          // Pinned Header with Drag Handle
          Padding(
            padding: const EdgeInsets.fromLTRB(
              LayoutConstants.spacingMedium,
              LayoutConstants.spacingSmall,
              LayoutConstants.spacingMedium,
              LayoutConstants.spacingSmall,
            ),
            child: Column(
              children: <Widget>[
                Container(
                  width: _dragHandleWidth,
                  height: _dragHandleHeight,
                  decoration: BoxDecoration(
                    color: theme.colorScheme.onSurfaceVariant.withValues(
                      alpha: _dragHandleOpacity,
                    ),
                    borderRadius: BorderRadius.circular(_dragHandleRadius),
                  ),
                ),
                const SizedBox(height: LayoutConstants.spacingSmall),
                Row(
                  children: <Widget>[
                    Icon(
                      Icons.analytics_outlined,
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                    const SizedBox(width: LayoutConstants.spacingSmall),
                    Expanded(
                      child: Text(
                        StringConstants.statsPopoverTitle,
                        maxLines: _headerTitleMaxLines,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.titleMedium?.copyWith(
                          fontWeight: FontWeight.bold,
                        ),
                      ),
                    ),
                    IconButton(
                      icon: const Icon(Icons.close, size: _closeIconSize),
                      tooltip: StringConstants.close,
                      onPressed: () => Navigator.of(context).pop(),
                    ),
                  ],
                ),
              ],
            ),
          ),
          const Divider(height: 1),
          Expanded(
            child: _StatsPopoverScrollView(
              stats: stats,
              scrollController: scrollController,
              isRemote: isRemote,
            ),
          ),
        ],
      ),
    );
  }
}

class _StatsPopoverScrollView extends StatelessWidget {
  final MessageStats stats;
  final ScrollController? scrollController;
  final bool? isRemote;

  const _StatsPopoverScrollView({
    required this.stats,
    required this.scrollController,
    this.isRemote,
  });

  /// Height of the shared cells in the compact popover heatmap.
  static const double _heatmapCellHeight = 11.0;

  /// Divider height separating scalar rows from the introspection sections.
  static const double _sectionDividerHeight = 16.0;

  /// Vertical spacing between a section title and its body widget.
  static const double _sectionTitleBottomGap = 6.0;

  /// Vertical spacing between adjacent introspection sections.
  static const double _interSectionGap = 10.0;

  bool get _effectiveIsRemote {
    if (isRemote != null) return isRemote!;
    final String? mid = stats.modelId?.trim().toLowerCase();
    return mid != null &&
        (mid.startsWith('cloud:') || mid.startsWith('remote:'));
  }

  @override
  Widget build(BuildContext context) {
    final bool hideLocalHardware = _effectiveIsRemote;
    final String heatmapTitle = stats.hasExpertActivationHeatmap
        ? '${StringConstants.statExpertHeatmapTitle} '
            '(${ExpertActivationSummary.fromHeatmap(stats.expertActivationHeatmap).routedPairsLabel})'
        : StringConstants.statExpertHeatmapTitle;

    return SafeArea(
      child: ListView(
        controller: scrollController,
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        children: <Widget>[
          _StatRow(
            label: StringConstants.statModelCheckpoint,
            value: stats.modelId,
          ),
          if (!hideLocalHardware || stats.weightsFormat != null)
            _StatRow(
              label: StringConstants.statWeightsFormat,
              value: stats.weightsFormat,
            ),
          _StatRow(
            label: StringConstants.statThroughput,
            value: TurnStatsFormatting.tokensPerSecond(stats.tokensPerSecond),
          ),
          _StatRow(
            label: StringConstants.statDuration,
            value: FormattingUtils.formatDuration(stats.totalDuration),
          ),
          _StatRow(
            label: StringConstants.statTtft,
            value: TurnStatsFormatting.ttft(stats.ttftMs),
          ),
          _StatRow(
            label: StringConstants.statPromptTokens,
            value: '${stats.promptTokens}',
          ),
          _StatRow(
            label: StringConstants.statCompletionTokens,
            value: '${stats.completionTokens}',
          ),
          _StatRow(
            label: StringConstants.statTotalTokens,
            value: '${stats.totalTokens}',
          ),
          if (!hideLocalHardware) ...<Widget>[
            _StatRow(
              label: StringConstants.statPeakRss,
              value: TurnStatsFormatting.bytes(stats.peakRssBytes),
            ),
            _StatRow(
              label: StringConstants.statPeakVram,
              value: TurnStatsFormatting.bytes(stats.peakVramBytes),
            ),
            _StatRow(
              label: StringConstants.statExpertsLoadedFromDisk,
              value: stats.expertsLoadedFromDiskCount?.toString(),
            ),
            _StatRow(
              label: StringConstants.statDiskStreamedVolume,
              value: TurnStatsFormatting.bytes(stats.bytesStreamedFromDisk),
            ),
            const Divider(height: _sectionDividerHeight),
            _SectionTitle(icon: Icons.grid_on_rounded, title: heatmapTitle),
            const SizedBox(height: _sectionTitleBottomGap),
            ExpertActivationHeatmap(
              heatmap: stats.expertActivationHeatmap,
              cellHeight: _heatmapCellHeight,
            ),
            const SizedBox(height: _interSectionGap),
            const _SectionTitle(
              icon: Icons.stacked_bar_chart_rounded,
              title: StringConstants.statLayerTimingsTitle,
            ),
            const SizedBox(height: _sectionTitleBottomGap),
            LayerTimingsBreakdown(timings: stats.layerTimings),
          ],
        ],
      ),
    );
  }
}

class _SectionTitle extends StatelessWidget {
  const _SectionTitle({required this.icon, required this.title});

  /// Maximum lines for a section heading before ellipsis.
  static const int _maxTitleLines = 2;

  final IconData icon;
  final String title;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Padding(
          padding: const EdgeInsets.only(top: LayoutConstants.spacingMicro),
          child: Icon(
            icon,
            size: LayoutConstants.iconSizeSmall,
            color: ThemeConstants.primarySeedColor,
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingFine),
        Expanded(
          child: Text(
            title,
            maxLines: _maxTitleLines,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.titleSmall?.copyWith(
              fontWeight: FontWeight.bold,
            ),
          ),
        ),
      ],
    );
  }
}

/// Label/value row; a `null` [value] renders the [UnreportedMetric] placeholder.
class _StatRow extends StatelessWidget {
  const _StatRow({required this.label, required this.value});

  /// Maximum share of the row width that the left-hand label may consume
  /// before wrapping, preserving at least 38% of the row for the metric value.
  static const double _maxLabelWidthShare = 0.62;

  /// Vertical padding applied above and below each stat row.
  static const double _verticalPadding = 2.5;

  final String label;
  final String? value;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: _verticalPadding),
      child: LayoutBuilder(
        builder: (BuildContext context, BoxConstraints constraints) {
          final double availableWidth =
              (constraints.maxWidth - LayoutConstants.spacingSmall)
                  .clamp(0.0, double.infinity);
          final double maxLabelWidth = availableWidth * _maxLabelWidthShare;
          return Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              ConstrainedBox(
                constraints: BoxConstraints(maxWidth: maxLabelWidth),
                child: Text(
                  label,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Expanded(
                child: Align(
                  alignment: Alignment.centerRight,
                  child: ReportedMetricText(
                    value: value,
                    style: theme.textTheme.bodySmall?.copyWith(
                      fontWeight: FontWeight.w600,
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      fontFeatures: const <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                    ),
                  ),
                ),
              ),
            ],
          );
        },
      ),
    );
  }
}
