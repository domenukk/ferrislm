import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/nerd_stats_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/widgets/calm_empty_state_art.dart';
import '../../chat/models/message_stats.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../widgets/expert_activation_heatmap.dart';
import '../widgets/layer_timings_breakdown.dart';
import '../widgets/unreported_metric.dart';
import 'turn_stats_formatting.dart';

/// Deep turn telemetry modal: model & weights format, RAM/VRAM peaks, disk
/// streaming metrics, the 2D active MoE experts heatmap and the per-layer
/// latency breakdown.
///
/// Every value is rendered straight from what the backend reported; missing
/// scalars show [UnreportedMetric] and missing sections show
/// [UnreportedMetricSection]. Nothing is synthesized.
class TurnNerdStatsModal extends StatelessWidget {
  /// Backend-reported statistics for the turn being inspected.
  final MessageStats stats;

  /// Scroll controller supplied by the enclosing draggable sheet, if any.
  final ScrollController? scrollController;

  const TurnNerdStatsModal({
    super.key,
    required this.stats,
    this.scrollController,
  });

  /// Sheet size fractions for the draggable modal.
  static const double _initialSheetSize =
      NerdStatsConstants.modalInitialSheetSize;
  static const double _minSheetSize = NerdStatsConstants.modalMinSheetSize;
  static const double _maxSheetSize = NerdStatsConstants.modalMaxSheetSize;

  /// Drag handle geometry.
  static const double _dragHandleWidth = NerdStatsConstants.dragHandleWidth;
  static const double _dragHandleHeight = NerdStatsConstants.dragHandleHeight;

  /// Off-screen build extent so long heatmaps are laid out ahead of scrolling.
  static const double _listCacheExtent =
      NerdStatsConstants.modalListCacheExtent;

  /// Maximum modal sheet width on desktop viewports.
  static const double maxDesktopSheetWidth = 680.0;

  /// Widget key for the single calm empty state when no turn telemetry has been reported yet.
  static const Key emptyStateKey = Key('turn_nerd_stats_empty_state');

  /// Empty-state headline shown before any turn telemetry has been recorded.
  static const String emptyStateTitle =
      'Run a prompt to inspect turn telemetry';

  /// Empty-state subtitle explaining what metrics populate after a turn runs.
  static const String emptyStateSubtitle =
      'Throughput, memory peaks, MoE expert routing heatmaps, and per-layer timings appear here once a turn completes.';

  /// Modal title and section captions.
  static const String _closeTooltip = NerdStatsConstants.closeStatsTooltip;
  static const String _streamedPrefix =
      NerdStatsConstants.streamedSubtitlePrefix;
  static const String _heatmapHint =
      'Tap any cell to inspect exact token routing frequency across decoder layers.';

  /// Returns `true` when [stats] carries at least one reported turn metric.
  bool get _hasAnyReportedTurnMetrics =>
      stats.tokensPerSecond > 0.0 ||
      stats.ttftMs > 0.0 ||
      stats.totalTokens > 0 ||
      stats.totalDuration > Duration.zero ||
      stats.modelId != null ||
      stats.weightsFormat != null ||
      stats.peakRssBytes != null ||
      stats.peakVramBytes != null ||
      stats.expertsLoadedFromDiskCount != null ||
      stats.bytesStreamedFromDisk != null ||
      stats.hasExpertActivationHeatmap ||
      stats.hasLayerTimings;

  /// Opens the modal as a draggable bottom sheet.
  static Future<void> show(BuildContext context, MessageStats stats) {
    return ModalGate.show<void>(
      context: context,
      builder: (BuildContext context) => Align(
        alignment: Alignment.bottomCenter,
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: maxDesktopSheetWidth),
          child: DraggableScrollableSheet(
            initialChildSize: _initialSheetSize,
            minChildSize: _minSheetSize,
            maxChildSize: _maxSheetSize,
            expand: false,
            builder:
                (BuildContext context, ScrollController scrollController) =>
                    TurnNerdStatsModal(
              stats: stats,
              scrollController: scrollController,
            ),
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final TextStyle? subtitleStyle = theme.textTheme.bodySmall?.copyWith(
      color: theme.colorScheme.onSurfaceVariant,
    );

    return Material(
      color: Colors.transparent,
      child: Container(
        key: const Key(NerdStatsConstants.turnNerdStatsModalKey),
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerLow,
          borderRadius: const BorderRadius.vertical(
            top: Radius.circular(LayoutConstants.radiusLarge),
          ),
        ),
        child: Column(
          children: <Widget>[
            _buildModalHeader(context, theme, subtitleStyle),
            const Divider(height: 1),
            Expanded(
              child: !_hasAnyReportedTurnMetrics
                  ? ListView(
                      controller: scrollController,
                      padding:
                          const EdgeInsets.all(LayoutConstants.spacingMedium),
                      children: const <Widget>[
                        CalmEmptyStateArt(
                          key: emptyStateKey,
                          title: emptyStateTitle,
                          subtitle: emptyStateSubtitle,
                        ),
                      ],
                    )
                  : ListView(
                      controller: scrollController,
                      cacheExtent: _listCacheExtent,
                      padding:
                          const EdgeInsets.all(LayoutConstants.spacingMedium),
                      children: <Widget>[
                        _buildSummaryCardsWrap(),
                        const SizedBox(height: LayoutConstants.spacingLarge),
                        _buildHeatmapSection(subtitleStyle),
                        const SizedBox(height: LayoutConstants.spacingLarge),
                        _buildLayerTimingsSection(),
                      ],
                    ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildModalHeader(
    BuildContext context,
    ThemeData theme,
    TextStyle? subtitleStyle,
  ) {
    return Padding(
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
                alpha: ThemeConstants.disabledOpacity,
              ),
              borderRadius: BorderRadius.circular(LayoutConstants.spacingMicro),
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          Row(
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.moeRouter,
                fallbackIcon: Icons.analytics_outlined,
                size: LayoutConstants.iconSizeLarge,
                color: theme.colorScheme.onSurfaceVariant,
                isHighlighted: false,
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    LayoutBuilder(
                      builder:
                          (BuildContext context, BoxConstraints constraints) {
                        final bool isCompact = constraints.maxWidth < 280.0 ||
                            MediaQuery.sizeOf(context).width <
                                NerdStatsConstants.compactSearchBreakpoint;
                        return Text(
                          isCompact
                              ? NerdStatsConstants.turnStatsTitleCompact
                              : NerdStatsConstants.turnStatsTitle,
                          style: theme.textTheme.titleMedium?.copyWith(
                            fontWeight: FontWeight.bold,
                          ),
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                        );
                      },
                    ),
                    if (_hasAnyReportedTurnMetrics)
                      ReportedMetricText(
                        key: const Key(NerdStatsConstants.modelIdentityKey),
                        value: _modelIdentity,
                        style: subtitleStyle,
                        maxLines: 2,
                      ),
                    if (stats.totalTokens > 0 ||
                        stats.totalDuration > Duration.zero)
                      Padding(
                        padding: const EdgeInsets.only(
                          top: LayoutConstants.spacingMicro,
                        ),
                        child: Text(
                          '${stats.promptTokens} in + ${stats.completionTokens} out = ${stats.totalTokens} tok · ${stats.totalDuration.inMilliseconds} ms',
                          key: const Key('turn_nerd_stats_token_summary'),
                          style: subtitleStyle?.copyWith(
                            fontFeatures: const <FontFeature>[
                              FontFeature.tabularFigures(),
                            ],
                          ),
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                  ],
                ),
              ),
              IconButton(
                key: const Key(NerdStatsConstants.turnNerdStatsCloseButtonKey),
                icon: const Icon(Icons.close),
                tooltip: _closeTooltip,
                onPressed: () => Navigator.of(context).pop(),
              ),
            ],
          ),
        ],
      ),
    );
  }

  static const double _compactModelIdCardWidth = 220.0;
  static const String _localModelPrefix = 'local:';

  Widget _buildSummaryCardsWrap() {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        const double spacing = LayoutConstants.spacingSmall;
        final double maxW = constraints.maxWidth;
        final double cardWidth;
        if (maxW >= 720.0) {
          cardWidth = (maxW - (3.0 * spacing)) / 4.0;
        } else if (maxW >= 280.0) {
          cardWidth = (maxW - spacing) / 2.0;
        } else {
          cardWidth = maxW;
        }
        final bool isNarrow = maxW < 360.0;
        final String? rawModelId = stats.modelId;
        final String? displayModelId = (cardWidth < _compactModelIdCardWidth &&
                rawModelId != null &&
                rawModelId.startsWith(_localModelPrefix))
            ? rawModelId.substring(_localModelPrefix.length)
            : rawModelId;
        return Wrap(
          spacing: spacing,
          runSpacing: spacing,
          children: <Widget>[
            _SummaryCard(
              key: const Key(NerdStatsConstants.summaryCardModelKey),
              width: cardWidth,
              title: isNarrow
                  ? NerdStatsConstants.cardTitleModelCompact
                  : NerdStatsConstants.cardTitleModel,
              value: displayModelId,
              subtitleValue: stats.weightsFormat,
              icon: Icons.memory_rounded,
              svgGlyph: OnboardingSvgGlyph.modelsCube,
            ),
            _SummaryCard(
              key: const Key(NerdStatsConstants.summaryCardRssKey),
              width: cardWidth,
              title: NerdStatsConstants.cardTitlePeakRss,
              value: TurnStatsFormatting.bytes(stats.peakRssBytes),
              subtitlePrefix: _vramPrefix,
              subtitleValue: TurnStatsFormatting.bytes(stats.peakVramBytes),
              icon: Icons.speed_rounded,
              svgGlyph: OnboardingSvgGlyph.memoryChip,
            ),
            _SummaryCard(
              key: const Key(NerdStatsConstants.summaryCardStreamingKey),
              width: cardWidth,
              title: isNarrow
                  ? NerdStatsConstants.cardTitleDiskStreamingCompact
                  : NerdStatsConstants.cardTitleDiskStreaming,
              value: TurnStatsFormatting.expertCount(
                stats.expertsLoadedFromDiskCount,
              ),
              subtitlePrefix: _streamedPrefix,
              subtitleValue: TurnStatsFormatting.bytes(
                stats.bytesStreamedFromDisk,
              ),
              icon: Icons.storage_rounded,
              svgGlyph: OnboardingSvgGlyph.gpuSilicon,
            ),
            _SummaryCard(
              key: const Key(NerdStatsConstants.summaryCardSpeedKey),
              width: cardWidth,
              title: isNarrow
                  ? NerdStatsConstants.cardTitleDecodeSpeedCompact
                  : NerdStatsConstants.cardTitleDecodeSpeed,
              value: TurnStatsFormatting.tokensPerSecond(stats.tokensPerSecond),
              subtitlePrefix: kLabelTtftPrefix,
              subtitleValue: TurnStatsFormatting.ttft(stats.ttftMs),
              icon: Icons.bolt_rounded,
              svgGlyph: OnboardingSvgGlyph.tierTiny,
            ),
          ],
        );
      },
    );
  }

  Widget _buildHeatmapSection(TextStyle? subtitleStyle) {
    final ExpertActivationSummary? summary = stats.hasExpertActivationHeatmap
        ? ExpertActivationSummary.fromHeatmap(stats.expertActivationHeatmap)
        : null;
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            NerdStatsConstants.compactSectionHeaderBreakpoint;
        return Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            _SectionHeader(
              icon: Icons.grid_on_rounded,
              svgGlyph: OnboardingSvgGlyph.moeRouter,
              title: isCompact
                  ? NerdStatsConstants.heatmapTitleCompact
                  : _heatmapTitle,
              titleKey: const Key(NerdStatsConstants.heatmapHeaderKey),
              trailing: summary == null
                  ? null
                  : (isCompact
                      ? summary.routedPairsCompactLabel
                      : summary.routedPairsLabel),
            ),
            if (stats.hasExpertActivationHeatmap) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingTiny),
              Text(_heatmapHint, style: subtitleStyle),
            ],
            const SizedBox(height: LayoutConstants.spacingSmall),
            ExpertActivationHeatmap(heatmap: stats.expertActivationHeatmap),
          ],
        );
      },
    );
  }

  Widget _buildLayerTimingsSection() {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            NerdStatsConstants.compactSectionHeaderBreakpoint;
        return Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            _SectionHeader(
              icon: Icons.stacked_bar_chart_rounded,
              svgGlyph: OnboardingSvgGlyph.gpuSilicon,
              title: isCompact
                  ? NerdStatsConstants.layerTimingsTitleCompact
                  : NerdStatsConstants.layerTimingsTitleFull,
              titleKey: const Key(NerdStatsConstants.layerTimingsHeaderKey),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            LayerTimingsBreakdown(timings: stats.layerTimings),
          ],
        );
      },
    );
  }

  /// `VRAM: ` prefix for the memory card subtitle.
  static const String _vramPrefix = NerdStatsConstants.vramSubtitlePrefix;

  /// Heatmap section caption including the axis legend.
  static const String _heatmapTitle = NerdStatsConstants.heatmapTitleFull;

  /// `modelId (weightsFormat)` when both were reported, `modelId` alone when
  /// only the identifier was, and `null` when the identifier is missing.
  String? get _modelIdentity {
    final String? modelId = stats.modelId;
    if (modelId == null) return null;
    final String? weightsFormat = stats.weightsFormat;
    if (weightsFormat == null) return modelId;
    return weightsFormat.contains('(')
        ? '$modelId · $weightsFormat'
        : '$modelId ($weightsFormat)';
  }
}

class _SectionHeader extends StatelessWidget {
  const _SectionHeader({
    required this.icon,
    required this.title,
    required this.titleKey,
    this.svgGlyph,
    this.trailing,
  });

  final IconData icon;
  final OnboardingSvgGlyph? svgGlyph;
  final String title;
  final Key titleKey;
  final String? trailing;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String? trailingText = trailing;
    return Row(
      children: <Widget>[
        OnboardingSvgIcon(
          glyph: svgGlyph ?? OnboardingSvgGlyph.compass,
          fallbackIcon: icon,
          size: LayoutConstants.iconSizeMedium,
          color: theme.colorScheme.onSurfaceVariant,
          isHighlighted: false,
        ),
        const SizedBox(width: LayoutConstants.spacingFine),
        Expanded(
          child: Text(
            title,
            key: titleKey,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.titleSmall?.copyWith(
              fontWeight: FontWeight.bold,
            ),
          ),
        ),
        if (trailingText != null) ...<Widget>[
          const SizedBox(width: LayoutConstants.spacingSmall),
          Flexible(
            child: Text(
              trailingText,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.labelSmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
                fontFeatures: const <FontFeature>[
                  FontFeature.tabularFigures(),
                ],
              ),
            ),
          ),
        ],
      ],
    );
  }
}

class _SummaryCard extends StatelessWidget {
  const _SummaryCard({
    super.key,
    required this.width,
    required this.title,
    required this.value,
    required this.icon,
    this.svgGlyph,
    this.subtitleValue,
    this.subtitlePrefix,
  });

  static const double _tintOpacity = 0.4;

  final double width;
  final String title;
  final String? value;
  final IconData icon;
  final OnboardingSvgGlyph? svgGlyph;
  final String? subtitleValue;
  final String? subtitlePrefix;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final TextStyle? mutedLabel = theme.textTheme.labelSmall?.copyWith(
      color: theme.colorScheme.onSurfaceVariant,
      fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
    );
    return Container(
      width: width,
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: _tintOpacity,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        border: Border.all(
          color: theme.colorScheme.outlineVariant.withValues(
            alpha: ThemeConstants.borderOpacitySubtle,
          ),
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Row(
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: svgGlyph ?? OnboardingSvgGlyph.modelsCube,
                fallbackIcon: icon,
                size: LayoutConstants.iconSizeSmall,
                color: theme.colorScheme.onSurfaceVariant,
                isHighlighted: false,
              ),
              const SizedBox(width: LayoutConstants.spacingTiny),
              Expanded(
                child: Text(
                  title,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: mutedLabel,
                ),
              ),
            ],
          ),
          const SizedBox(height: LayoutConstants.spacingTiny),
          ReportedMetricText(
            value: value,
            maxLines: 1,
            style: ((value?.length ?? 0) > 18
                    ? theme.textTheme.labelLarge
                    : theme.textTheme.bodyMedium)
                ?.copyWith(
              fontWeight: FontWeight.bold,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
          ReportedMetricText(
            value: subtitleValue,
            prefix: subtitlePrefix,
            maxLines: 2,
            style: mutedLabel,
          ),
        ],
      ),
    );
  }
}
