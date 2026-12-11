import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:flutter/material.dart';

import '../../../core/constants/nerd_stats_constants.dart';

/// CustomPainter rendering the 24 layer rows × 128 expert columns matrix.
class MoeHeatmapPainter extends CustomPainter {
  /// Creates a MoE heatmap painter.
  const MoeHeatmapPainter({
    required this.gridColor,
    required this.backgroundColor,
  });

  /// Border grid stroke color.
  final Color gridColor;

  /// Background fill color.
  final Color backgroundColor;

  @override
  void paint(Canvas canvas, Size size) {
    final Paint bgPaint = Paint()..color = backgroundColor;
    canvas.drawRect(Rect.fromLTWH(0, 0, size.width, size.height), bgPaint);

    final Paint gridPaint = Paint()
      ..color = gridColor.withValues(alpha: 0.15)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 0.5;

    final double cellWidth = size.width / kMoeExpertsCount;
    final double cellHeight = size.height / kMoeLayersCount;

    // Draw horizontal layer dividers
    for (int layer = 0; layer <= kMoeLayersCount; layer++) {
      final double y = layer * cellHeight;
      canvas.drawLine(Offset(0, y), Offset(size.width, y), gridPaint);
    }

    // Draw select vertical expert dividers (every 16 experts for performance)
    for (int exp = 0; exp <= kMoeExpertsCount; exp += 16) {
      final double x = exp * cellWidth;
      canvas.drawLine(Offset(x, 0), Offset(x, size.height), gridPaint);
    }
  }

  @override
  bool shouldRepaint(covariant MoeHeatmapPainter oldDelegate) {
    return oldDelegate.gridColor != gridColor ||
        oldDelegate.backgroundColor != backgroundColor;
  }
}

/// 24 × 128 MoE Pick Heatmap widget rendering blocked overlay per L18.20.
class MoeHeatmapWidget extends StatelessWidget {
  /// Creates a MoE heatmap widget.
  const MoeHeatmapWidget({super.key, this.height = 140.0});

  /// Widget canvas height.
  final double height;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;

    return Card(
      elevation: 0.5,
      color: colors.surfaceContainerLow,
      child: Padding(
        padding: const EdgeInsetsDirectional.all(12.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            _buildHeader(theme, colors),
            const SizedBox(height: LayoutConstants.spacingSmall),
            Text(
              kBlockedReasonL13_5,
              style: theme.textTheme.bodySmall?.copyWith(
                color: colors.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            _buildCanvasStack(theme, colors),
          ],
        ),
      ),
    );
  }

  Widget _buildHeader(ThemeData theme, ColorScheme colors) {
    return Text(
      kLabelMoeHeatmap,
      style: theme.textTheme.titleSmall?.copyWith(
        fontWeight: FontWeight.bold,
      ),
      overflow: TextOverflow.ellipsis,
    );
  }

  Widget _buildCanvasStack(ThemeData theme, ColorScheme colors) {
    return RepaintBoundary(
      child: Stack(
        alignment: Alignment.center,
        children: <Widget>[
          SizedBox(
            height: height,
            width: double.infinity,
            child: CustomPaint(
              painter: MoeHeatmapPainter(
                gridColor: colors.outline,
                backgroundColor: colors.surfaceContainerHighest,
              ),
            ),
          ),
          Container(
            padding: const EdgeInsetsDirectional.symmetric(
              horizontal: 12.0,
              vertical: 6.0,
            ),
            decoration: BoxDecoration(
              color: colors.surface.withValues(alpha: 0.85),
              borderRadius: const BorderRadius.all(Radius.circular(8.0)),
              border: Border.all(color: colors.outlineVariant),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Icon(Icons.lock_clock, size: 16, color: colors.error),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Flexible(
                  child: Text(
                    kBlockedStatusL13_5,
                    style: theme.textTheme.labelMedium?.copyWith(
                      fontWeight: FontWeight.bold,
                      color: colors.onSurface,
                    ),
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}
