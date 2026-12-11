import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/nerd_stats_constants.dart';
import '../models/nerd_stats_data.dart';
import '../state/nerd_stats_providers.dart';

/// Real-time HUD overlay bar displaying active inference telemetry during generation.
class NerdStatsHud extends ConsumerStatefulWidget {
  /// Creates a nerd stats HUD widget.
  const NerdStatsHud({super.key});

  @override
  ConsumerState<NerdStatsHud> createState() => _NerdStatsHudState();
}

const List<FontFeature> _kHudTabularFigures = <FontFeature>[
  FontFeature.tabularFigures(),
];

class _NerdStatsHudState extends ConsumerState<NerdStatsHud> {
  static const double _cardSurfaceAlpha = 0.95;

  bool _isExpanded = false;

  bool _isIdleBeforeTurn(NerdStatsData stats) {
    return stats.activeSessions == 0 &&
        stats.tokensPerSecond <= 0 &&
        stats.ttftMs <= 0 &&
        stats.interTokenLatencyP50Ms <= 0 &&
        stats.turnTokensIn == 0 &&
        stats.turnTokensOut == 0;
  }

  @override
  Widget build(BuildContext context) {
    final bool isEnabled = ref.watch(nerdStatsEnabledProvider);
    if (!isEnabled) {
      return const SizedBox.shrink();
    }

    final bool isPhone =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    if (isPhone && MediaQuery.viewInsetsOf(context).bottom > 0) {
      return const SizedBox.shrink();
    }

    final NerdStatsData stats = ref.watch(nerdStatsNotifierProvider);
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;

    return RepaintBoundary(
      child: Card(
        key: const Key(NerdStatsConstants.hudCardKey),
        elevation: NerdStatsConstants.hudCardElevation,
        color: colors.surfaceContainerHigh.withValues(alpha: _cardSurfaceAlpha),
        margin: const EdgeInsetsDirectional.all(LayoutConstants.spacingSmall),
        shape: const RoundedRectangleBorder(
          borderRadius: BorderRadius.all(
            Radius.circular(NerdStatsConstants.hudCardBorderRadius),
          ),
        ),
        child: InkWell(
          key: const Key(NerdStatsConstants.hudExpandToggleKey),
          onTap: () => setState(() => _isExpanded = !_isExpanded),
          borderRadius: const BorderRadius.all(
            Radius.circular(NerdStatsConstants.hudCardBorderRadius),
          ),
          child: Padding(
            padding: const EdgeInsetsDirectional.symmetric(
              horizontal: LayoutConstants.spacingMedium,
              vertical: LayoutConstants.spacingSmall,
            ),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                _buildCollapsedRow(stats, theme, colors),
                if (_isExpanded) ...<Widget>[
                  const SizedBox(height: LayoutConstants.spacingSmall),
                  const Divider(height: 1),
                  const SizedBox(height: LayoutConstants.spacingSmall),
                  _buildExpandedDetails(stats),
                ],
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildCollapsedRow(
    NerdStatsData stats,
    ThemeData theme,
    ColorScheme colors,
  ) {
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: <Widget>[
        Expanded(
          child: Wrap(
            spacing: LayoutConstants.spacingSmall,
            runSpacing: LayoutConstants.spacingMicro,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: _isIdleBeforeTurn(stats)
                ? _buildIdleCollapsedMetrics(stats, theme, colors)
                : _buildActiveCollapsedMetrics(stats, theme, colors),
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        _buildTrailingBadges(stats, colors),
      ],
    );
  }

  List<Widget> _buildIdleCollapsedMetrics(
    NerdStatsData stats,
    ThemeData theme,
    ColorScheme colors,
  ) {
    return <Widget>[
      Row(
        key: const Key(NerdStatsConstants.hudIdleRowKey),
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            Icons.speed,
            size: LayoutConstants.iconSizeSmall,
            color: colors.onSurfaceVariant,
          ),
          const SizedBox(width: LayoutConstants.spacingFine),
          Text(
            kSublabelAwaitingTurn,
            style: theme.textTheme.labelMedium?.copyWith(
              fontWeight: FontWeight.bold,
            ),
          ),
        ],
      ),
      Text(
        'Ctx: ${stats.contextUsed} / ${stats.contextBudget}',
        style: theme.textTheme.bodySmall?.copyWith(
          fontFeatures: _kHudTabularFigures,
        ),
      ),
      if (stats.hostRssMb > 0)
        Text(
          '$kLabelHudRss: ${stats.hostRssMb.toStringAsFixed(0)} $kUnitMb',
          style: theme.textTheme.bodySmall?.copyWith(
            fontFeatures: _kHudTabularFigures,
          ),
        ),
    ];
  }

  List<Widget> _buildActiveCollapsedMetrics(
    NerdStatsData stats,
    ThemeData theme,
    ColorScheme colors,
  ) {
    return <Widget>[
      Row(
        key: const Key(NerdStatsConstants.hudActiveRowKey),
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            Icons.speed,
            size: LayoutConstants.iconSizeSmall,
            color: colors.onSurfaceVariant,
          ),
          const SizedBox(width: LayoutConstants.spacingFine),
          Text(
            stats.tokensPerSecond > 0
                ? (stats.activeSessions > 1
                    ? '${stats.activeSessions} agents · ${stats.tokensPerSecond.toStringAsFixed(1)} $kUnitTokPerSec'
                    : '${stats.tokensPerSecond.toStringAsFixed(1)} $kUnitTokPerSec')
                : kValuePlaceholderDash,
            style: theme.textTheme.labelMedium?.copyWith(
              fontWeight: FontWeight.bold,
              fontFeatures: _kHudTabularFigures,
            ),
          ),
        ],
      ),
      Text(
        stats.ttftMs > 0
            ? '$kLabelTtftPrefix${stats.ttftMs.toStringAsFixed(0)} $kUnitMs'
            : '$kLabelTtftPrefix$kValuePlaceholderDash',
        style: theme.textTheme.bodySmall?.copyWith(
          fontFeatures: _kHudTabularFigures,
        ),
      ),
      Text(
        stats.interTokenLatencyP50Ms > 0
            ? '$kLabelP50Prefix${stats.interTokenLatencyP50Ms.toStringAsFixed(0)} $kUnitMs'
            : '$kLabelP50Prefix$kValuePlaceholderDash',
        style: theme.textTheme.bodySmall?.copyWith(
          fontFeatures: _kHudTabularFigures,
        ),
      ),
    ];
  }

  Widget _buildTrailingBadges(NerdStatsData stats, ColorScheme colors) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        _ThermalBadge(
          key: const Key(NerdStatsConstants.hudThermalBadgeKey),
          thermalState: stats.thermalState,
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Icon(
          _isExpanded ? Icons.keyboard_arrow_up : Icons.keyboard_arrow_down,
          size: LayoutConstants.iconSizeSmallMedium,
          color: colors.onSurfaceVariant,
        ),
      ],
    );
  }

  Widget _buildExpandedDetails(NerdStatsData stats) {
    return SizedBox(
      width: double.infinity,
      child: Wrap(
        spacing: LayoutConstants.spacingMedium,
        runSpacing: LayoutConstants.spacingSmall,
        alignment: WrapAlignment.spaceBetween,
        children: <Widget>[
          _HudPill(
            key: const Key(NerdStatsConstants.hudContextPillKey),
            label: kLabelHudContext,
            value: '${stats.contextUsed} / ${stats.contextBudget}',
          ),
          _HudPill(
            key: const Key(NerdStatsConstants.hudTurnTokPillKey),
            label: kLabelHudTurnTok,
            value: '${stats.turnTokensIn} in / ${stats.turnTokensOut} out',
          ),
          _HudPill(
            key: const Key(NerdStatsConstants.hudRssPillKey),
            label: kLabelHudRss,
            value: '${stats.hostRssMb.toStringAsFixed(0)} $kUnitMb',
          ),
          _HudPill(
            key: const Key(NerdStatsConstants.hudRasterPillKey),
            label: kLabelHudRaster,
            value: '${stats.frameRasterMs.toStringAsFixed(1)} $kUnitMs',
          ),
        ],
      ),
    );
  }
}

class _HudPill extends StatelessWidget {
  const _HudPill({
    super.key,
    required this.label,
    required this.value,
  });

  final String label;
  final String value;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Text(
          label,
          style: theme.textTheme.labelSmall?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
        Text(
          value,
          style: theme.textTheme.bodySmall?.copyWith(
            fontWeight: FontWeight.w600,
            fontFeatures: _kHudTabularFigures,
          ),
        ),
      ],
    );
  }
}

class _ThermalBadge extends StatelessWidget {
  const _ThermalBadge({
    super.key,
    required this.thermalState,
  });

  final DeviceThermalState thermalState;

  @override
  Widget build(BuildContext context) {
    final ColorScheme colors = Theme.of(context).colorScheme;
    final bool isThrottling = thermalState == DeviceThermalState.serious ||
        thermalState == DeviceThermalState.critical;

    return Container(
      padding: const EdgeInsetsDirectional.symmetric(
        horizontal: LayoutConstants.spacingExtraSmall,
        vertical: LayoutConstants.spacingMicro,
      ),
      decoration: BoxDecoration(
        color: isThrottling
            ? colors.errorContainer
            : colors.surfaceContainerHighest,
        borderRadius: const BorderRadius.all(
          Radius.circular(NerdStatsConstants.thermalBadgeRadius),
        ),
      ),
      child: Text(
        thermalState.displayName,
        style: Theme.of(context).textTheme.labelSmall?.copyWith(
              color: isThrottling
                  ? colors.onErrorContainer
                  : colors.onSurfaceVariant,
              fontWeight: FontWeight.bold,
            ),
      ),
    );
  }
}
