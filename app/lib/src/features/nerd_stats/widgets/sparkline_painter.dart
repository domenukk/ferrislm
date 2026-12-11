import 'package:ferrislm_app/src/core/constants/layout_constants.dart';

import 'dart:math' as math;

import 'package:flutter/material.dart';

/// CustomPainter rendering a continuous sparkline over rolling telemetry samples.
class SparklinePainter extends CustomPainter {
  /// Creates a sparkline painter.
  const SparklinePainter({
    required this.data,
    required this.lineColor,
    this.fillColor,
  });

  /// Time-series data points.
  final List<double> data;

  /// Line stroke color.
  final Color lineColor;

  /// Optional gradient area fill color.
  final Color? fillColor;

  @override
  void paint(Canvas canvas, Size size) {
    final List<double> finite =
        data.where((double v) => v.isFinite).toList(growable: false);
    if (finite.isEmpty || size.width <= 0 || size.height <= 0) {
      return;
    }

    final double maxVal = finite.fold<double>(0.0, math.max);
    final double minVal = finite.fold<double>(double.infinity, math.min);
    final double range = (maxVal - minVal) <= 0.0001 ? 1.0 : (maxVal - minVal);

    final Path path = Path();
    final double stepX = size.width / math.max(1, finite.length - 1);

    for (int i = 0; i < finite.length; i++) {
      final double normalizedY = (finite[i] - minVal) / range;
      final double x = i * stepX;
      final double y = size.height - (normalizedY * (size.height - 4)) - 2;

      if (i == 0) {
        path.moveTo(x, y);
      } else {
        path.lineTo(x, y);
      }
    }

    if (fillColor != null && finite.length > 1) {
      final Path fillPath = Path.from(path)
        ..lineTo(size.width, size.height)
        ..lineTo(0, size.height)
        ..close();

      final Paint fillPaint = Paint()
        ..shader = LinearGradient(
          begin: Alignment.topCenter,
          end: Alignment.bottomCenter,
          colors: <Color>[fillColor!, fillColor!.withValues(alpha: 0.0)],
        ).createShader(Rect.fromLTWH(0, 0, size.width, size.height));

      canvas.drawPath(fillPath, fillPaint);
    }

    final Paint strokePaint = Paint()
      ..color = lineColor
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.0
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round;

    canvas.drawPath(path, strokePaint);
  }

  @override
  bool shouldRepaint(covariant SparklinePainter oldDelegate) {
    return oldDelegate.data != data ||
        oldDelegate.lineColor != lineColor ||
        oldDelegate.fillColor != fillColor;
  }
}

/// Isolated sparkline widget wrapped with RepaintBoundary to avoid dirtying tree.
class SparklineCard extends StatelessWidget {
  /// Creates a sparkline metric card.
  const SparklineCard({
    required this.title,
    required this.latestValue,
    required this.data,
    required this.color,
    super.key,
    this.height = 70.0,
  });

  /// Metric title.
  final String title;

  /// Current formatted value string.
  final String latestValue;

  /// Time-series data points.
  final List<double> data;

  /// Accent line color.
  final Color color;

  /// Sparkline canvas height.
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
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: <Widget>[
                Expanded(
                  child: Text(
                    title,
                    style: theme.textTheme.labelMedium?.copyWith(
                      color: colors.onSurfaceVariant,
                    ),
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Text(
                  latestValue,
                  style: theme.textTheme.labelLarge?.copyWith(
                    fontWeight: FontWeight.bold,
                    color: color,
                    fontFeatures: const <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                  ),
                ),
              ],
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            RepaintBoundary(
              child: SizedBox(
                height: height,
                width: double.infinity,
                child: CustomPaint(
                  painter: SparklinePainter(
                    data: data,
                    lineColor: color,
                    fillColor: color.withValues(alpha: 0.2),
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
