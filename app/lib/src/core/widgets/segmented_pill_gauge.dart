import 'package:flutter/material.dart';

import '../constants/layout_constants.dart';
import '../constants/theme_constants.dart';

/// Immutable slice of a [SegmentedPillGauge].
@immutable
class SegmentedPillSegment {
  final String label;
  final String? valueLabel;
  final double value;
  final Color color;

  const SegmentedPillSegment({
    required this.label,
    required this.value,
    required this.color,
    this.valueLabel,
  });
}

/// Reusable borderless `CustomPainter` multi-segment rounded pill gauge with
/// tabular-figure legend items.
///
/// Designed for storage and memory budget surfaces (`DiskBudgetWidget`,
/// `MemoryBudgetCard`, context & VRAM breakdowns).
class SegmentedPillGauge extends StatelessWidget {
  static const double defaultHeight = 8.0;
  static const double defaultGap = 2.5;
  static const double legendDotSize = 7.0;

  final List<SegmentedPillSegment> segments;
  final double? totalCapacity;
  final double height;
  final double gap;
  final Color? trackColor;
  final bool showLegend;

  const SegmentedPillGauge({
    super.key,
    required this.segments,
    this.totalCapacity,
    this.height = defaultHeight,
    this.gap = defaultGap,
    this.trackColor,
    this.showLegend = true,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final Color effectiveTrackColor = trackColor ??
        theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.75);
    final List<SegmentedPillSegment> legendItems = segments
        .where(
          (SegmentedPillSegment s) =>
              s.label.trim().isNotEmpty && s.value > 0 && s.value.isFinite,
        )
        .toList(growable: false);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        SizedBox(
          height: height,
          width: double.infinity,
          child: CustomPaint(
            painter: SegmentedPillGaugePainter(
              segments: segments,
              totalCapacity: totalCapacity,
              gap: gap,
              trackColor: effectiveTrackColor,
            ),
          ),
        ),
        if (showLegend && legendItems.isNotEmpty) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingSmall),
          Wrap(
            spacing: LayoutConstants.spacingMedium,
            runSpacing: LayoutConstants.spacingTiny,
            children: legendItems.map((SegmentedPillSegment seg) {
              return Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  Container(
                    width: legendDotSize,
                    height: legendDotSize,
                    decoration: BoxDecoration(
                      color: seg.color,
                      borderRadius: BorderRadius.circular(2.5),
                    ),
                  ),
                  const SizedBox(width: 5.0),
                  Text(
                    seg.label,
                    style: theme.textTheme.labelSmall?.copyWith(
                      color: theme.colorScheme.onSurfaceVariant,
                      fontWeight: FontWeight.w500,
                    ),
                  ),
                  if (seg.valueLabel != null &&
                      seg.valueLabel!.trim().isNotEmpty) ...<Widget>[
                    const SizedBox(width: 4.0),
                    Text(
                      seg.valueLabel!,
                      style: theme.textTheme.labelSmall?.copyWith(
                        fontFamily: ThemeConstants.monospaceFontFamily,
                        fontFamilyFallback:
                            ThemeConstants.monospaceFontFallback,
                        fontFeatures: const <FontFeature>[
                          FontFeature.tabularFigures(),
                        ],
                        fontWeight: FontWeight.w700,
                        color: theme.colorScheme.onSurface,
                      ),
                    ),
                  ],
                ],
              );
            }).toList(growable: false),
          ),
        ],
      ],
    );
  }
}

/// Custom painter rendering proportional rounded pill slices separated by [gap].
class SegmentedPillGaugePainter extends CustomPainter {
  final List<SegmentedPillSegment> segments;
  final double? totalCapacity;
  final double gap;
  final Color trackColor;

  const SegmentedPillGaugePainter({
    required this.segments,
    required this.totalCapacity,
    required this.gap,
    required this.trackColor,
  });

  @override
  void paint(Canvas canvas, Size size) {
    if (size.width <= 0 || size.height <= 0) return;

    final Radius pillRadius = Radius.circular(size.height / 2.0);
    final RRect outerClip = RRect.fromRectAndRadius(
      Offset.zero & size,
      pillRadius,
    );

    canvas.save();
    canvas.clipRRect(outerClip);
    canvas.drawRect(
      Offset.zero & size,
      Paint()
        ..style = PaintingStyle.fill
        ..color = trackColor,
    );

    final List<SegmentedPillSegment> active = segments
        .where((SegmentedPillSegment s) => s.value > 0 && s.value.isFinite)
        .toList(growable: false);
    if (active.isEmpty) {
      canvas.restore();
      return;
    }

    final double sumValues = active.fold<double>(
      0.0,
      (double acc, SegmentedPillSegment s) => acc + s.value,
    );
    final double denominator =
        (totalCapacity != null && totalCapacity! > sumValues)
            ? totalCapacity!
            : sumValues;
    if (denominator <= 0) {
      canvas.restore();
      return;
    }

    final double totalGaps =
        active.length > 1 ? gap * (active.length - 1) : 0.0;
    final double usableWidth = (size.width - totalGaps).clamp(0.0, size.width);

    double cursorX = 0.0;
    final Radius innerCorner =
        Radius.circular((size.height * 0.25).clamp(1.5, 3.0));
    for (int i = 0; i < active.length; i++) {
      final SegmentedPillSegment seg = active[i];
      final double segW =
          ((seg.value / denominator).clamp(0.0, 1.0)) * usableWidth;
      if (segW > 0.5) {
        final Rect rect = Rect.fromLTWH(cursorX, 0.0, segW, size.height);
        final RRect segRRect = RRect.fromRectAndCorners(
          rect,
          topLeft: i == 0 ? pillRadius : innerCorner,
          bottomLeft: i == 0 ? pillRadius : innerCorner,
          topRight: i == active.length - 1 && denominator <= sumValues
              ? pillRadius
              : innerCorner,
          bottomRight: i == active.length - 1 && denominator <= sumValues
              ? pillRadius
              : innerCorner,
        );
        canvas.drawRRect(
          segRRect,
          Paint()
            ..style = PaintingStyle.fill
            ..color = seg.color,
        );
        cursorX += segW + gap;
      }
    }
    canvas.restore();
  }

  @override
  bool shouldRepaint(covariant SegmentedPillGaugePainter oldDelegate) {
    if (oldDelegate.totalCapacity != totalCapacity ||
        oldDelegate.gap != gap ||
        oldDelegate.trackColor != trackColor ||
        oldDelegate.segments.length != segments.length) {
      return true;
    }
    for (int i = 0; i < segments.length; i++) {
      final SegmentedPillSegment a = oldDelegate.segments[i];
      final SegmentedPillSegment b = segments[i];
      if (a.value != b.value || a.color != b.color || a.label != b.label) {
        return true;
      }
    }
    return false;
  }
}
