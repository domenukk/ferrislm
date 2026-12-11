import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/layer_index_label.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/unreported_metric.dart';
import 'package:flutter/material.dart';

/// Timing segments that make up one decoder layer's execution latency.
enum LayerTimingSegment {
  /// Attention (MLA / KDA recurrent state update).
  attention('Attention', 'attn', Colors.blueAccent),

  /// Router gate + top-k expert selection.
  moeRouting('MoE Routing', 'route', Colors.amber),

  /// Routed expert GEMV dispatch.
  moeDispatch('MoE Dispatch', 'moe', ThemeConstants.primarySeedColor),

  /// Synchronous expert slot repair I/O wait.
  repairIo('Repair I/O', 'io', Colors.purpleAccent);

  const LayerTimingSegment(this.label, this.shortLabel, this.color);

  /// Legend label.
  final String label;

  /// Abbreviation used in the per-layer detail line.
  final String shortLabel;

  /// Bar colour.
  final Color color;

  /// Microseconds [timing] spent in this segment.
  int microsecondsOf(LayerTimingBreakdownModel timing) => switch (this) {
        LayerTimingSegment.attention => timing.attentionUs,
        LayerTimingSegment.moeRouting => timing.moeRoutingUs,
        LayerTimingSegment.moeDispatch => timing.moeDispatchUs,
        LayerTimingSegment.repairIo => timing.repairIoUs,
      };
}

/// Per-layer stacked latency bars for the timings reported by the backend.
///
/// Renders an [UnreportedMetricSection] when [timings] is empty; it never
/// synthesizes rows.
class LayerTimingsBreakdown extends StatelessWidget {
  /// Creates the breakdown for [timings].
  const LayerTimingsBreakdown({super.key, required this.timings});

  /// Key of the rendered list (present only when data exists).
  static const Key listKey = Key('nerd_stats_layer_timings_list');

  /// Key of the placeholder rendered when the backend reported no timings.
  static const Key notReportedKey = Key(
    'nerd_stats_layer_timings_not_reported',
  );

  /// Per-layer timings as reported by the backend.
  final List<LayerTimingBreakdownModel> timings;

  @override
  Widget build(BuildContext context) {
    if (timings.isEmpty) {
      return const UnreportedMetricSection(
        key: notReportedKey,
        icon: Icons.stacked_bar_chart_rounded,
      );
    }
    return Column(
      key: listKey,
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Wrap(
          spacing: LayoutConstants.spacingMedium,
          runSpacing: LayoutConstants.spacingTiny,
          children: <Widget>[
            for (final LayerTimingSegment segment in LayerTimingSegment.values)
              _LegendDot(segment: segment),
          ],
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        for (final LayerTimingBreakdownModel timing in timings)
          LayerTimingRow(timing: timing),
      ],
    );
  }
}

/// One decoder layer's header line and proportional stacked bar.
///
/// Public so widget tests can count rendered rows by type.
class LayerTimingRow extends StatelessWidget {
  /// Creates a row for [timing].
  const LayerTimingRow({super.key, required this.timing});

  /// Height of the stacked bar.
  static const double _barHeight = 8.0;

  /// Corner radius of the stacked bar.
  static const double _barRadius = 3.0;

  /// Sum of segment flex factors; keeps flex bounded while preserving ratios.
  static const int _flexResolution = 1000;

  /// Smallest flex a visible (non-zero) segment may receive.
  static const int _minFlex = 1;

  /// Text preceding the layer label in the header line.
  static const String _layerPrefix = 'Layer ';

  /// Microsecond unit suffix.
  static const String _microsecondsUnit = 'μs';

  /// Separator between segment fragments in the detail line.
  static const String _detailSeparator = ' • ';

  /// Compact separator used on ultra-narrow (< 380px) viewports.
  static const String _compactDetailSeparator = '·';

  /// Breakpoint below which compact layer timing labels are used.
  static const double _compactWidthBreakpoint = 460.0;

  /// Timing of the layer this row renders.
  final LayerTimingBreakdownModel timing;

  /// Segments that consumed time in this layer, in canonical order.
  Iterable<LayerTimingSegment> get _activeSegments =>
      LayerTimingSegment.values.where((s) => s.microsecondsOf(timing) > 0);

  int _flexOf(LayerTimingSegment segment) {
    final int total = timing.totalUs;
    if (total <= 0) return _minFlex;
    final int scaled =
        (segment.microsecondsOf(timing) * _flexResolution / total).round();
    return scaled.clamp(_minFlex, _flexResolution);
  }

  String _formatDetailLine({required bool isCompact}) {
    final String separator =
        isCompact ? _compactDetailSeparator : _detailSeparator;
    final String segments = _activeSegments
        .map((s) => '${s.shortLabel} ${s.microsecondsOf(timing)}')
        .join(separator);
    final String total = '${timing.totalUs} $_microsecondsUnit';
    return segments.isEmpty ? total : '$total ($segments)';
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth < _compactWidthBreakpoint;
        final TextStyle? monoLabel = theme.textTheme.labelSmall?.copyWith(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          fontSize: isCompact ? 10.5 : null,
          fontFeatures: const <FontFeature>[
            FontFeature.tabularFigures(),
          ],
        );
        final String layerLabel = isCompact
            ? LayerIndexLabel.format(timing.layerIdx)
            : '$_layerPrefix${LayerIndexLabel.format(timing.layerIdx)}';
        return Padding(
          padding: const EdgeInsets.symmetric(
            vertical: LayoutConstants.spacingTiny,
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: <Widget>[
                  Text(
                    layerLabel,
                    style: monoLabel?.copyWith(fontWeight: FontWeight.w600),
                  ),
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  Flexible(
                    child: Text(
                      _formatDetailLine(isCompact: isCompact),
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: monoLabel,
                    ),
                  ),
                ],
              ),
              const SizedBox(height: LayoutConstants.spacingMicro),
              ClipRRect(
                borderRadius: BorderRadius.circular(_barRadius),
                child: SizedBox(
                  height: _barHeight,
                  child: Row(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: <Widget>[
                      for (final LayerTimingSegment segment in _activeSegments)
                        Expanded(
                          flex: _flexOf(segment),
                          child: ColoredBox(color: segment.color),
                        ),
                    ],
                  ),
                ),
              ),
            ],
          ),
        );
      },
    );
  }
}

class _LegendDot extends StatelessWidget {
  const _LegendDot({required this.segment});

  static const double _dotDiameter = 8.0;

  final LayerTimingSegment segment;

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Container(
          width: _dotDiameter,
          height: _dotDiameter,
          decoration: BoxDecoration(
            color: segment.color,
            shape: BoxShape.circle,
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingTiny),
        Text(segment.label, style: Theme.of(context).textTheme.labelSmall),
      ],
    );
  }
}
