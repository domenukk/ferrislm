import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:flutter/material.dart';

import 'blocked_metric_card.dart';
import 'moe_heatmap_painter.dart';
import 'routing_ribbon_widget.dart';

/// Blocked metrics section in Developer Nerd Stats displaying unavailable hardware counters,
/// MoE heatmaps, and routing ribbons.
class NerdStatsBlockedSection extends StatelessWidget {
  /// Creates the blocked metrics section.
  const NerdStatsBlockedSection({super.key});

  static const List<(String, String, String)> _kBlockedItems =
      <(String, String, String)>[
    (kLabelExpertLru, kBlockedStatusL13_6, kBlockedReasonL13_6),
    (kLabelSwapsPerToken, kBlockedStatusL13_6, kBlockedReasonL13_6),
    (kLabelPrerouterHit, kBlockedStatusL13_6, kBlockedReasonL13_6),
    (kLabelBytesPerToken, kBlockedStatusL13_6, kBlockedReasonL13_6),
    (kLabelGpuBusy, kBlockedStatusL13, kBlockedReasonL13),
  ];

  @override
  Widget build(BuildContext context) {
    return Column(
      key: const Key(NerdStatsConstants.blockedMetricsSectionKey),
      children: <Widget>[
        for (final (String, String, String) item in _kBlockedItems) ...<Widget>[
          BlockedMetricCard(
            label: item.$1,
            blockedStatus: item.$2,
            blockedReason: item.$3,
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
        ],
        const MoeHeatmapWidget(),
        const SizedBox(height: LayoutConstants.spacingSmall),
        const RoutingRibbonWidget(),
      ],
    );
  }
}
