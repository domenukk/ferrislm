import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/nerd_stats_data.dart';
import 'package:ferrislm_app/src/features/nerd_stats/state/nerd_stats_providers.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import 'sparkline_painter.dart';

/// Telemetry sparklines section in Developer Nerd Stats.
class NerdStatsSparklinesSection extends ConsumerWidget {
  /// Creates the telemetry sparklines section.
  const NerdStatsSparklinesSection({
    required this.stats,
    super.key,
  });

  /// The telemetry stats data model.
  final NerdStatsData stats;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ColorScheme colors = Theme.of(context).colorScheme;

    return Column(
      key: const Key(NerdStatsConstants.sparklinesSectionKey),
      children: <Widget>[
        SparklineCard(
          title: kLabelDecodeSpeed,
          latestValue:
              '${stats.tokensPerSecond.toStringAsFixed(1)} $kUnitTokPerSec',
          data: ref.watch(rollingThroughputHistoryProvider),
          color: colors.primary,
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        SparklineCard(
          title: kLabelLatencyP50,
          latestValue:
              '${stats.interTokenLatencyP50Ms.toStringAsFixed(1)} $kUnitMs',
          data: ref.watch(rollingLatencyHistoryProvider),
          color: colors.tertiary,
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        SparklineCard(
          title: kLabelHostRss,
          latestValue: '${stats.hostRssMb.toStringAsFixed(1)} $kUnitMb',
          data: ref.watch(rollingRssHistoryProvider),
          color: colors.secondary,
        ),
      ],
    );
  }
}
