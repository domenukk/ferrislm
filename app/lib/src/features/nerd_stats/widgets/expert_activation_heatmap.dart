import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/layer_index_label.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/unreported_metric.dart';
import 'package:flutter/material.dart';

/// Aggregate counts derived from a `[layer][expert]` routing-frequency matrix.
class ExpertActivationSummary {
  /// Creates a summary from pre-computed counts.
  const ExpertActivationSummary({
    required this.routedPairs,
    required this.totalPairs,
    required this.maxCount,
  });

  /// Computes the summary of [heatmap] in a single pass.
  factory ExpertActivationSummary.fromHeatmap(List<List<int>> heatmap) {
    int routedPairs = 0;
    int totalPairs = 0;
    int maxCount = _minMaxCount;
    for (final List<int> row in heatmap) {
      for (final int count in row) {
        totalPairs++;
        if (count > 0) routedPairs++;
        if (count > maxCount) maxCount = count;
      }
    }
    return ExpertActivationSummary(
      routedPairs: routedPairs,
      totalPairs: totalPairs,
      maxCount: maxCount,
    );
  }

  /// Lower bound for [maxCount] so it is always a valid divisor.
  static const int _minMaxCount = 1;

  /// Number of `(layer, expert)` pairs routed at least once.
  final int routedPairs;

  /// Total number of `(layer, expert)` pairs in the matrix.
  final int totalPairs;

  /// Highest routing count in the matrix (never below 1).
  final int maxCount;

  /// Human-readable `routed / total pairs routed` fragment.
  String get routedPairsLabel => '$routedPairs / $totalPairs pairs routed';

  /// Compact `routed / total routed` fragment for narrow modal widths.
  String get routedPairsCompactLabel => '$routedPairs / $totalPairs routed';
}

/// A heatmap cell the user tapped to inspect.
class HeatmapCellSelection {
  /// Creates a selection for the cell at ([layerIndex], [expertIndex]).
  const HeatmapCellSelection({
    required this.layerIndex,
    required this.expertIndex,
    required this.count,
  });

  /// 0-based decoder layer index.
  final int layerIndex;

  /// 0-based routed expert index within the layer.
  final int expertIndex;

  /// Number of times the router selected this expert in this layer.
  final int count;

  /// Human-readable description of the selected cell.
  String get description =>
      'Selected: Layer ${LayerIndexLabel.format(layerIndex)} • '
      'Expert E$expertIndex: Routed $count times';
}

/// Grid of intensity-shaded cells for the `[layer][expert]` routing-frequency
/// matrix reported by the backend.
///
/// Renders an [UnreportedMetricSection] when [heatmap] is empty; it never
/// synthesizes cells. Tapping a cell shows its exact routing count.
class ExpertActivationHeatmap extends StatefulWidget {
  /// Creates a heatmap grid for [heatmap].
  const ExpertActivationHeatmap({
    super.key,
    required this.heatmap,
    this.cellHeight = defaultCellHeight,
  });

  /// Default height of one heatmap cell.
  static const double defaultCellHeight = 16.0;

  /// Key of the rendered grid container (present only when data exists).
  static const Key gridKey = Key('nerd_stats_expert_heatmap_grid');

  /// Key of the placeholder rendered when the backend reported no heatmap.
  static const Key notReportedKey = Key('nerd_stats_heatmap_not_reported');

  /// Key of the tapped-cell detail box.
  static const Key selectedCellInfoKey = Key('nerd_stats_selected_cell_info');

  /// `[layer][expert]` routing counts as reported by the backend.
  final List<List<int>> heatmap;

  /// Height of one heatmap cell.
  final double cellHeight;

  @override
  State<ExpertActivationHeatmap> createState() =>
      _ExpertActivationHeatmapState();
}

class _ExpertActivationHeatmapState extends State<ExpertActivationHeatmap> {
  HeatmapCellSelection? _selected;

  @override
  void didUpdateWidget(covariant ExpertActivationHeatmap oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!identical(oldWidget.heatmap, widget.heatmap)) {
      _selected = null;
    }
  }

  @override
  Widget build(BuildContext context) {
    if (widget.heatmap.isEmpty) {
      return const UnreportedMetricSection(
        key: ExpertActivationHeatmap.notReportedKey,
        icon: Icons.grid_off_rounded,
      );
    }
    final ThemeData theme = Theme.of(context);
    final ExpertActivationSummary summary = ExpertActivationSummary.fromHeatmap(
      widget.heatmap,
    );
    final HeatmapCellSelection? selected = _selected;

    return Container(
      key: ExpertActivationHeatmap.gridKey,
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: ThemeConstants.borderOpacityStrong,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          for (int layerIdx = 0; layerIdx < widget.heatmap.length; layerIdx++)
            Padding(
              padding: const EdgeInsets.symmetric(
                vertical: LayoutConstants.spacingMicro,
              ),
              child: Row(
                children: <Widget>[
                  LayerIndexLabel(layerIndex: layerIdx),
                  Expanded(
                    child: Builder(
                      builder: (BuildContext context) {
                        final int expertCount = widget.heatmap[layerIdx].length;
                        final double cellHorizontalMargin = expertCount > 32
                            ? 0.0
                            : (expertCount > 16
                                ? 0.5
                                : ExpertActivationHeatmapCell
                                    .defaultHorizontalMargin);
                        return Row(
                          children: <Widget>[
                            for (int expertIdx = 0;
                                expertIdx < expertCount;
                                expertIdx++)
                              Expanded(
                                child: ExpertActivationHeatmapCell(
                                  count: widget.heatmap[layerIdx][expertIdx],
                                  maxCount: summary.maxCount,
                                  height: widget.cellHeight,
                                  horizontalMargin: cellHorizontalMargin,
                                  onTap: () => setState(() {
                                    _selected = HeatmapCellSelection(
                                      layerIndex: layerIdx,
                                      expertIndex: expertIdx,
                                      count: widget.heatmap[layerIdx]
                                          [expertIdx],
                                    );
                                  }),
                                ),
                              ),
                          ],
                        );
                      },
                    ),
                  ),
                ],
              ),
            ),
          if (selected != null) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingSmall),
            Container(
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingSmall,
                vertical: LayoutConstants.spacingTiny,
              ),
              decoration: BoxDecoration(
                color: ThemeConstants.primarySeedColor.withValues(
                  alpha: ThemeConstants.tintOpacitySubtle,
                ),
                borderRadius: BorderRadius.circular(
                  LayoutConstants.radiusSmall,
                ),
              ),
              child: Text(
                selected.description,
                key: ExpertActivationHeatmap.selectedCellInfoKey,
                style: theme.textTheme.labelSmall?.copyWith(
                  fontWeight: FontWeight.w600,
                  color: ThemeConstants.primarySeedColor,
                ),
              ),
            ),
          ],
        ],
      ),
    );
  }
}

/// A single routing-frequency cell of an [ExpertActivationHeatmap].
///
/// Public so widget tests can count rendered cells by type.
class ExpertActivationHeatmapCell extends StatelessWidget {
  /// Creates a cell shaded by `count / maxCount`.
  const ExpertActivationHeatmapCell({
    super.key,
    required this.count,
    required this.maxCount,
    required this.height,
    required this.onTap,
    this.horizontalMargin = _horizontalMargin,
  });

  /// Opacity floor for a routed cell so low counts stay visible.
  static const double _minRoutedOpacity = 0.15;

  /// Opacity of a cell that was never routed.
  static const double _unroutedOpacity = 0.45;

  /// Default horizontal gap between neighbouring cells.
  static const double defaultHorizontalMargin = _horizontalMargin;
  static const double _horizontalMargin = 1.0;

  /// Corner radius of a cell.
  static const double _cornerRadius = 2.5;

  /// Routing count of this cell.
  final int count;

  /// Highest routing count in the matrix (>= 1).
  final int maxCount;

  /// Cell height.
  final double height;

  /// Horizontal margin applied to the cell container.
  final double horizontalMargin;

  /// Invoked when the user taps the cell.
  final VoidCallback onTap;

  Color _fillColor(ColorScheme colors) {
    if (count <= 0) {
      return colors.surfaceContainerHighest.withValues(alpha: _unroutedOpacity);
    }
    final double ratio = (count / maxCount).clamp(_minRoutedOpacity, 1.0);
    return ThemeConstants.primarySeedColor.withValues(alpha: ratio);
  }

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      label: 'Expert cell ($count activations)',
      child: InkWell(
        borderRadius: BorderRadius.circular(_cornerRadius),
        onTap: onTap,
        child: Container(
          height: height,
          margin: EdgeInsets.symmetric(horizontal: horizontalMargin),
          decoration: BoxDecoration(
            color: _fillColor(Theme.of(context).colorScheme),
            borderRadius: BorderRadius.circular(_cornerRadius),
          ),
        ),
      ),
    );
  }
}
