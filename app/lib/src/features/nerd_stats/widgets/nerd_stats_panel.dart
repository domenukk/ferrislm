import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/widgets/ui_search_bar.dart';
import 'package:ferrislm_app/src/features/benchmark/presentation/model_benchmark_sheet.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/nerd_stats_data.dart';
import 'package:ferrislm_app/src/features/nerd_stats/state/nerd_stats_providers.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import 'android_memory_limiter_card.dart';
import 'nerd_stats_blocked_section.dart';
import 'nerd_stats_metrics_grid.dart';
import 'nerd_stats_sparklines_section.dart';
import 'nerd_stats_toggle_card.dart';
import 'nerd_stats_trace_export_card.dart';

export 'android_memory_limiter_card.dart';
export 'nerd_stats_blocked_section.dart';
export 'nerd_stats_metrics_grid.dart';
export 'nerd_stats_sparklines_section.dart';
export 'nerd_stats_toggle_card.dart';
export 'nerd_stats_trace_export_card.dart';

/// Developer Nerd Stats Panel under Settings -> Developer (L18.18-L18.21, L43.4).
class NerdStatsPanel extends ConsumerStatefulWidget {
  /// Creates the developer nerd stats panel widget.
  const NerdStatsPanel({super.key});

  @override
  ConsumerState<NerdStatsPanel> createState() => _NerdStatsPanelState();
}

class _NerdStatsPanelState extends ConsumerState<NerdStatsPanel> {
  String _searchQuery = '';

  bool _matchesKeywords(List<String> keywords) {
    final String normalized = _searchQuery.trim().toLowerCase();
    if (normalized.isEmpty) return true;
    return keywords.any((k) => k.toLowerCase().contains(normalized));
  }

  static const List<String> _kAvailableKeywords = <String>[
    kSectionAvailableMetrics,
    kLabelDecodeSpeed,
    kLabelPrefillSpeed,
    kLabelTtft,
    'context',
    'resident',
    'utilization',
    'speed',
    'latency',
    'tokens',
    'memory',
    'kv',
    'gpu',
    'thermal',
    'rss',
    'cpu',
    'raster',
    'build',
    'compaction',
    'p50',
    'p95',
  ];

  static const List<String> _kSparklineKeywords = <String>[
    kSectionSparklines,
    'sparkline',
    'throughput',
    'history',
  ];

  static const List<String> _kBlockedKeywords = <String>[
    kSectionBlockedMetrics,
    'blocked',
    'thermal',
    'power',
    'npu',
    'moe',
    'expert',
    'routing',
    'heatmap',
  ];

  static const List<String> _kTraceKeywords = <String>[
    kSectionTraceExport,
    'trace',
    'export',
    'json',
    'bundle',
  ];

  @override
  Widget build(BuildContext context) {
    final bool isEnabled = ref.watch(nerdStatsEnabledProvider);
    final NerdStatsData stats = ref.watch(nerdStatsNotifierProvider);
    final ColorScheme colors = Theme.of(context).colorScheme;

    final bool showAvailable = _matchesKeywords(_kAvailableKeywords);
    final bool showSparklines = _matchesKeywords(_kSparklineKeywords);
    final bool showBlocked = _matchesKeywords(_kBlockedKeywords);
    final bool showTrace = _matchesKeywords(_kTraceKeywords);
    final int matchedSections = <bool>[
      showAvailable,
      showSparklines,
      showBlocked,
      showTrace,
    ].where((bool v) => v).length;

    return SingleChildScrollView(
      padding: const EdgeInsetsDirectional.all(LayoutConstants.spacingMedium),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          ..._buildSearchAndHeaderControls(context, isEnabled, matchedSections),
          if (!isEnabled) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingMedium),
            const NerdStatsDisabledOverviewCard(),
          ],
          if (stats.isClampedForAnonSwapSafety ||
              stats.lastAndroidExitRecord != null ||
              stats.lastTrimMemoryLevel > 0 ||
              stats.lastProfilingAnomaly != null) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingMedium),
            AndroidMemoryLimiterCard(stats: stats),
          ],
          if (isEnabled)
            ..._buildEnabledSections(
              context,
              stats,
              colors,
              showAvailable: showAvailable,
              showSparklines: showSparklines,
              showBlocked: showBlocked,
              showTrace: showTrace,
              matchedSections: matchedSections,
            ),
        ],
      ),
    );
  }

  static const String _kBenchmarkNoModelTooltip =
      'Download or connect a model first to run benchmarks';

  List<Widget> _buildSearchAndHeaderControls(
    BuildContext context,
    bool isEnabled,
    int matchedSections,
  ) {
    final String? benchmarkableModelId = ref.watch(
      modelManagerProvider.select(
        (ModelManagerState s) => s.activeModelOrNull?.id,
      ),
    );
    return <Widget>[
      if (isEnabled) ...<Widget>[
        LayoutBuilder(
          builder: (BuildContext context, BoxConstraints constraints) {
            final bool isCompact = constraints.maxWidth <
                NerdStatsConstants.compactSearchBreakpoint;
            return UiSearchBar(
              searchFieldKey: const Key(NerdStatsConstants.panelSearchFieldKey),
              clearButtonKey:
                  const Key(NerdStatsConstants.panelSearchClearButtonKey),
              hintText: isCompact
                  ? NerdStatsConstants.compactSearchPlaceholder
                  : StringConstants.searchNerdStatsPlaceholder,
              query: _searchQuery,
              onQueryChanged: (String q) => setState(() => _searchQuery = q),
              matchCount: matchedSections,
              totalCount: 4,
              dense: true,
            );
          },
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
      ],
      const NerdStatsToggleCard(),
      const SizedBox(height: LayoutConstants.spacingSmall),
      Align(
        alignment: AlignmentDirectional.centerStart,
        child: Tooltip(
          message: benchmarkableModelId == null
              ? _kBenchmarkNoModelTooltip
              : NerdStatsConstants.benchmarkModelLabel,
          child: OutlinedButton.icon(
            key: const Key(NerdStatsConstants.benchmarkModelButtonKey),
            icon: const Icon(
              Icons.speed,
              size: LayoutConstants.iconSizeSmall,
            ),
            label: const Text(NerdStatsConstants.benchmarkModelLabel),
            onPressed: benchmarkableModelId == null
                ? null
                : () => showModelBenchmarkSheet(
                      context,
                      modelId: benchmarkableModelId,
                    ),
          ),
        ),
      ),
    ];
  }

  List<Widget> _buildEnabledSections(
    BuildContext context,
    NerdStatsData stats,
    ColorScheme colors, {
    required bool showAvailable,
    required bool showSparklines,
    required bool showBlocked,
    required bool showTrace,
    required int matchedSections,
  }) {
    return <Widget>[
      if (showAvailable) ...<Widget>[
        const SizedBox(height: LayoutConstants.spacingMedium),
        _buildSectionHeader(context, kSectionAvailableMetrics),
        const SizedBox(height: LayoutConstants.spacingSmall),
        NerdStatsMetricsGrid(stats: stats),
      ],
      if (showSparklines) ...<Widget>[
        const SizedBox(height: LayoutConstants.spacingLarge),
        _buildSectionHeader(context, kSectionSparklines),
        const SizedBox(height: LayoutConstants.spacingSmall),
        NerdStatsSparklinesSection(stats: stats),
      ],
      if (showBlocked) ...<Widget>[
        const SizedBox(height: LayoutConstants.spacingLarge),
        _buildSectionHeader(context, kSectionBlockedMetrics),
        const SizedBox(height: LayoutConstants.spacingSmall),
        const NerdStatsBlockedSection(),
      ],
      if (showTrace) ...<Widget>[
        const SizedBox(height: LayoutConstants.spacingLarge),
        _buildSectionHeader(context, kSectionTraceExport),
        const SizedBox(height: LayoutConstants.spacingSmall),
        const NerdStatsTraceExportCard(),
      ],
      if (matchedSections == 0)
        Padding(
          padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
          child: Text(
            StringConstants.searchNoMatchingItems,
            style: Theme.of(context)
                .textTheme
                .bodySmall
                ?.copyWith(color: colors.onSurfaceVariant),
          ),
        ),
    ];
  }

  Widget _buildSectionHeader(BuildContext context, String title) {
    return Text(
      title,
      style: Theme.of(context)
          .textTheme
          .titleMedium
          ?.copyWith(fontWeight: FontWeight.bold),
    );
  }
}
