import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:ferrislm_app/src/features/composer/models/context_budget.dart';
import 'package:ferrislm_app/src/features/composer/providers/context_budget_provider.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/nerd_stats_data.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import 'metric_tile.dart';

/// Available metrics grid in Developer Nerd Stats.
class NerdStatsMetricsGrid extends ConsumerWidget {
  /// Creates the available metrics grid.
  const NerdStatsMetricsGrid({
    required this.stats,
    super.key,
  });

  /// The telemetry stats data model.
  final NerdStatsData stats;

  static const double _compactTileBreakpoint = 210.0;
  static const double _compactBaseTextHeight = 86.0;
  static const double _regularBaseTextHeight = 90.0;
  static const double _compactChromeHeight =
      LayoutConstants.spacingSmall * 3 + LayoutConstants.spacingTiny;
  static const double _regularChromeHeight = LayoutConstants.spacingMedium * 2 +
      LayoutConstants.spacingSmall +
      LayoutConstants.spacingTiny;
  static const double _bytesPerMebibyte = 1024.0 * 1024.0;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final TextScaler textScaler = MediaQuery.textScalerOf(context);
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final double tileWidth = constraints.maxWidth.isFinite
            ? (constraints.maxWidth - LayoutConstants.spacingSmall) / 2.0
            : _compactTileBreakpoint;
        final bool compact = tileWidth < _compactTileBreakpoint;
        final double rowHeight = (compact
                ? _compactChromeHeight +
                    textScaler.scale(_compactBaseTextHeight)
                : _regularChromeHeight +
                    textScaler.scale(_regularBaseTextHeight))
            .ceilToDouble();
        return RepaintBoundary(
          child: Column(
            key: const Key(NerdStatsConstants.availableMetricsGridKey),
            children: <Widget>[
              _buildSpeedRow(compact: compact, rowHeight: rowHeight),
              const SizedBox(height: LayoutConstants.spacingSmall),
              _buildLatencyRow(compact: compact, rowHeight: rowHeight),
              const SizedBox(height: LayoutConstants.spacingSmall),
              _buildTokensRow(ref, compact: compact, rowHeight: rowHeight),
              const SizedBox(height: LayoutConstants.spacingSmall),
              _buildSystemRow(compact: compact, rowHeight: rowHeight),
            ],
          ),
        );
      },
    );
  }

  Widget _buildMetricPairRow({
    required double rowHeight,
    required Widget left,
    required Widget right,
  }) {
    return SizedBox(
      height: rowHeight,
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          Expanded(child: left),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(child: right),
        ],
      ),
    );
  }

  Widget _buildSpeedRow({required bool compact, required double rowHeight}) {
    return _buildMetricPairRow(
      rowHeight: rowHeight,
      left: MetricTile(
        compact: compact,
        label: kLabelDecodeSpeed,
        value: stats.tokensPerSecond > 0
            ? stats.tokensPerSecond.toStringAsFixed(1)
            : kValuePlaceholderDash,
        unit: kUnitTokPerSec,
        secondaryValue: stats.tokensPerSecond > 0
            ? 'Turn out: ${stats.turnTokensOut} $kUnitTokens'
            : kSublabelAwaitingTurn,
        icon: Icons.bolt,
      ),
      right: MetricTile(
        compact: compact,
        label: kLabelPrefillSpeed,
        value: stats.prefillTokensPerSecond > 0
            ? stats.prefillTokensPerSecond.toStringAsFixed(1)
            : kValuePlaceholderDash,
        unit: kUnitTokPerSec,
        secondaryValue: stats.prefillTokensPerSecond > 0
            ? 'Prompt in: ${stats.turnTokensIn} $kUnitTokens'
            : kSublabelAwaitingPrompt,
        icon: Icons.flash_on,
      ),
    );
  }

  Widget _buildLatencyRow({required bool compact, required double rowHeight}) {
    return _buildMetricPairRow(
      rowHeight: rowHeight,
      left: MetricTile(
        compact: compact,
        label: kLabelTtft,
        value: stats.ttftMs > 0
            ? stats.ttftMs.toStringAsFixed(0)
            : kValuePlaceholderDash,
        unit: kUnitMs,
        secondaryValue: kSublabelFirstToken,
        icon: Icons.timer,
      ),
      right: MetricTile(
        compact: compact,
        label: kLabelLatencyP50,
        value: stats.interTokenLatencyP50Ms > 0
            ? stats.interTokenLatencyP50Ms.toStringAsFixed(1)
            : kValuePlaceholderDash,
        unit: kUnitMs,
        secondaryValue: stats.interTokenLatencyP95Ms > 0
            ? 'p95: ${stats.interTokenLatencyP95Ms.toStringAsFixed(1)} $kUnitMs'
            : 'p95: $kValuePlaceholderDash $kUnitMs',
        icon: Icons.hourglass_bottom,
      ),
    );
  }

  Widget _buildTokensRow(
    WidgetRef ref, {
    required bool compact,
    required double rowHeight,
  }) {
    final double reclaimedMb = stats.memoryReclaimedBytes / _bytesPerMebibyte;
    final ContextBudget budget = ref.watch(contextBudgetProvider);
    final int? resolvedCapacity = switch (budget) {
      ContextBudgetKnown(:final maxTokens) => maxTokens,
      ContextBudgetUnavailable() ||
      ContextBudgetLoading() =>
        stats.contextBudget > 0 ? stats.contextBudget : null,
    };
    final String contextValue = resolvedCapacity != null
        ? '${stats.contextUsed}'
        : ContextBudget.unavailableLabel;
    final String contextUnit =
        resolvedCapacity != null ? '/ $resolvedCapacity' : '';

    return _buildMetricPairRow(
      rowHeight: rowHeight,
      left: MetricTile(
        compact: compact,
        label: kLabelTokensTotal,
        value: '${stats.turnTokensTotal}',
        unit: kUnitTokens,
        secondaryValue:
            'Conv: ${stats.convTokensTotal} • Life: ${stats.lifetimeTokensTotal}',
        icon: Icons.numbers,
      ),
      right: MetricTile(
        compact: compact,
        label: kLabelContextUsed,
        value: contextValue,
        unit: contextUnit,
        secondaryValue:
            'Compacted: ${stats.compactionCount} (${reclaimedMb.toStringAsFixed(1)} MB)',
        icon: Icons.memory,
      ),
    );
  }

  Widget _buildSystemRow({required bool compact, required double rowHeight}) {
    return _buildMetricPairRow(
      rowHeight: rowHeight,
      left: MetricTile(
        compact: compact,
        label: kLabelHostRss,
        value: stats.hostRssMb > 0
            ? stats.hostRssMb.toStringAsFixed(1)
            : kValuePlaceholderDash,
        unit: kUnitMb,
        secondaryValue:
            'Build: ${stats.frameBuildMs.toStringAsFixed(1)} ms • Active: ${stats.activeSessions}',
        icon: Icons.storage,
      ),
      right: MetricTile(
        compact: compact,
        label: kLabelThermalState,
        value: stats.thermalState.displayName,
        unit: '',
        secondaryValue:
            'CPU: ${stats.cpuUsagePercent.toStringAsFixed(0)}% • Raster: ${stats.frameRasterMs.toStringAsFixed(1)} ms',
        icon: Icons.thermostat,
      ),
    );
  }
}
