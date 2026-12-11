import 'dart:math';

import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../models/table_data_model.dart';

/// Available presentation modes for tabular data sheet artifacts.
enum DataSheetViewMode {
  table,
  barChart,
  lineChart,
  pieChart;

  String get tooltip {
    switch (this) {
      case DataSheetViewMode.table:
        return StudioAndAttachmentStrings.tableGrid;
      case DataSheetViewMode.barChart:
        return StudioAndAttachmentStrings.barChart;
      case DataSheetViewMode.lineChart:
        return StudioAndAttachmentStrings.lineChart;
      case DataSheetViewMode.pieChart:
        return StudioAndAttachmentStrings.pieChart;
    }
  }

  IconData get icon {
    switch (this) {
      case DataSheetViewMode.table:
        return Icons.table_rows_outlined;
      case DataSheetViewMode.barChart:
        return Icons.bar_chart_outlined;
      case DataSheetViewMode.lineChart:
        return Icons.show_chart_outlined;
      case DataSheetViewMode.pieChart:
        return Icons.pie_chart_outline;
    }
  }
}

/// Represents a single numerical observation with a descriptive label.
class DataSheetPoint {
  final String label;
  final double value;

  const DataSheetPoint({required this.label, required this.value});
}

/// Extracts parseable numeric data points from a [TableDataModel].
List<DataSheetPoint> extractDataSheetPoints(TableDataModel model) {
  if (model.isEmpty || model.columnCount < 2) return const <DataSheetPoint>[];

  // Find first column with parseable numbers (excluding col 0 if possible)
  var numColIdx = -1;
  for (var col = 1; col < model.columnCount; col++) {
    final hasNumbers = model.rows.any((r) {
      final val = col < r.length ? r[col] : '';
      return double.tryParse(val.replaceAll(RegExp(r'[\$,%]'), '')) != null;
    });
    if (hasNumbers) {
      numColIdx = col;
      break;
    }
  }

  if (numColIdx == -1) {
    // Check column 0
    final hasNumbers = model.rows.any((r) {
      final val = r.isNotEmpty ? r[0] : '';
      return double.tryParse(val.replaceAll(RegExp(r'[\$,%]'), '')) != null;
    });
    if (hasNumbers) numColIdx = 0;
  }

  if (numColIdx == -1) return const <DataSheetPoint>[];

  final labelColIdx = numColIdx == 0 ? (model.columnCount > 1 ? 1 : 0) : 0;
  final points = <DataSheetPoint>[];

  for (final row in model.rows) {
    final label = labelColIdx < row.length ? row[labelColIdx] : '';
    final valStr = numColIdx < row.length ? row[numColIdx] : '';
    final numVal =
        double.tryParse(valStr.replaceAll(RegExp(r'[\$,%]'), '')) ?? 0.0;
    points.add(DataSheetPoint(label: label, value: numVal));
  }

  return points;
}

/// Visualizer component rendering Bar, Line, or Pie charts for numerical data sheets.
class DataSheetChartVisualizer extends StatelessWidget {
  final TableDataModel model;
  final DataSheetViewMode mode;

  const DataSheetChartVisualizer({
    super.key,
    required this.model,
    required this.mode,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final List<DataSheetPoint> points = extractDataSheetPoints(model);

    if (points.isEmpty) {
      return _buildNoNumericalDataState(theme);
    }

    switch (mode) {
      case DataSheetViewMode.barChart:
        return _buildBarChart(theme, points);
      case DataSheetViewMode.lineChart:
        return _buildLineChart(theme, points);
      case DataSheetViewMode.pieChart:
        return _buildPieChart(context, theme, points);
      case DataSheetViewMode.table:
        return const SizedBox.shrink();
    }
  }

  Widget _buildBarChart(ThemeData theme, List<DataSheetPoint> points) {
    final double maxVal = points.map((p) => p.value).reduce(max);
    final double safeMax = maxVal == 0.0 ? 1.0 : maxVal;

    return Padding(
      padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Text(
            'Bar Chart View',
            style: theme.textTheme.titleSmall?.copyWith(
              fontWeight: FontWeight.bold,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingMedium),
          Expanded(
            child: ListView.builder(
              itemCount: points.length,
              itemBuilder: (ctx, idx) {
                final p = points[idx];
                final ratio = (p.value / safeMax).clamp(0.0, 1.0);
                return Padding(
                  padding: const EdgeInsets.symmetric(vertical: 4.0),
                  child: Row(
                    children: <Widget>[
                      SizedBox(
                        width: 100.0,
                        child: Text(
                          p.label,
                          style: theme.textTheme.bodySmall,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                      const SizedBox(width: LayoutConstants.spacingSmall),
                      Expanded(
                        child: ClipRRect(
                          borderRadius: BorderRadius.circular(4.0),
                          child: LinearProgressIndicator(
                            value: ratio,
                            minHeight: 18.0,
                            backgroundColor:
                                theme.colorScheme.surfaceContainerHighest,
                            valueColor: AlwaysStoppedAnimation<Color>(
                              theme.colorScheme.primary,
                            ),
                          ),
                        ),
                      ),
                      const SizedBox(width: LayoutConstants.spacingSmall),
                      SizedBox(
                        width: 60.0,
                        child: Text(
                          p.value.toStringAsFixed(1),
                          style: theme.textTheme.labelSmall?.copyWith(
                            fontWeight: FontWeight.bold,
                            fontFeatures: const <FontFeature>[
                              FontFeature.tabularFigures(),
                            ],
                          ),
                          textAlign: TextAlign.right,
                        ),
                      ),
                    ],
                  ),
                );
              },
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildLineChart(ThemeData theme, List<DataSheetPoint> points) {
    return Padding(
      padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Text(
            'Trend Visualization',
            style: theme.textTheme.titleSmall?.copyWith(
              fontWeight: FontWeight.bold,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingMedium),
          Expanded(
            child: CustomPaint(
              size: Size.infinite,
              painter: DataSheetLineChartPainter(
                points: points,
                lineColor: theme.colorScheme.primary,
                pointColor: theme.colorScheme.secondary,
                textColor: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildPieChart(
    BuildContext context,
    ThemeData theme,
    List<DataSheetPoint> points,
  ) {
    final double total =
        points.fold<double>(0.0, (sum, p) => sum + max(0.0, p.value));
    if (total <= 0.0) return _buildNoNumericalDataState(theme);

    const colors = <Color>[
      Colors.blue,
      Colors.green,
      Colors.orange,
      Colors.purple,
      Colors.teal,
      Colors.red,
      Colors.indigo,
      Colors.amber,
    ];

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
                LayoutConstants.phoneBreakpoint ||
            MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
        final Widget chartWidget = Expanded(
          child: Center(
            child: AspectRatio(
              aspectRatio: 1.0,
              child: CustomPaint(
                painter: DataSheetPieChartPainter(
                  points: points,
                  colors: colors,
                  total: total,
                ),
              ),
            ),
          ),
        );
        final Widget legendWidget = Expanded(
          child: ListView.builder(
            shrinkWrap: true,
            itemCount: points.length,
            itemBuilder: (ctx, idx) {
              final p = points[idx];
              final color = colors[idx % colors.length];
              final pct = (p.value / total * 100).toStringAsFixed(1);
              return Padding(
                padding: const EdgeInsets.symmetric(vertical: 2.0),
                child: Row(
                  children: <Widget>[
                    Container(width: 12.0, height: 12.0, color: color),
                    const SizedBox(width: LayoutConstants.spacingSmall),
                    Expanded(
                      child: Text(
                        p.label,
                        style: theme.textTheme.bodySmall,
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                    Text(
                      '$pct%',
                      style: theme.textTheme.labelSmall?.copyWith(
                        fontWeight: FontWeight.bold,
                        fontFeatures: const <FontFeature>[
                          FontFeature.tabularFigures(),
                        ],
                      ),
                    ),
                  ],
                ),
              );
            },
          ),
        );

        return Padding(
          padding: EdgeInsets.all(
            isCompact
                ? LayoutConstants.spacingMedium
                : LayoutConstants.spacingLarge,
          ),
          child: isCompact
              ? Column(
                  children: <Widget>[
                    chartWidget,
                    const SizedBox(height: LayoutConstants.spacingMedium),
                    legendWidget,
                  ],
                )
              : Row(
                  children: <Widget>[
                    chartWidget,
                    const SizedBox(width: LayoutConstants.spacingLarge),
                    legendWidget,
                  ],
                ),
        );
      },
    );
  }

  Widget _buildNoNumericalDataState(ThemeData theme) {
    return Center(
      child: Text(
        'No numeric columns found for chart visualization',
        style: theme.textTheme.bodyMedium?.copyWith(
          color: theme.colorScheme.onSurfaceVariant,
        ),
      ),
    );
  }
}

/// Custom painter for smooth line trend graphs.
class DataSheetLineChartPainter extends CustomPainter {
  final List<DataSheetPoint> points;
  final Color lineColor;
  final Color pointColor;
  final Color textColor;

  const DataSheetLineChartPainter({
    required this.points,
    required this.lineColor,
    required this.pointColor,
    required this.textColor,
  });

  @override
  void paint(Canvas canvas, Size size) {
    if (points.isEmpty) return;

    final double maxVal = points.map((p) => p.value).reduce(max);
    final double minVal = points.map((p) => p.value).reduce(min);
    final double range = max(1.0, maxVal - minVal);

    final linePaint = Paint()
      ..color = lineColor
      ..strokeWidth = 2.5
      ..style = PaintingStyle.stroke
      ..strokeCap = StrokeCap.round;

    final dotPaint = Paint()
      ..color = pointColor
      ..style = PaintingStyle.fill;

    final double stepX = size.width / max(1, points.length - 1);
    final path = Path();

    for (var i = 0; i < points.length; i++) {
      final x = i * stepX;
      final normalized = (points[i].value - minVal) / range;
      final y = size.height - (normalized * (size.height - 20.0)) - 10.0;

      if (i == 0) {
        path.moveTo(x, y);
      } else {
        path.lineTo(x, y);
      }
      canvas.drawCircle(Offset(x, y), 4.0, dotPaint);
    }

    canvas.drawPath(path, linePaint);
  }

  @override
  bool shouldRepaint(covariant DataSheetLineChartPainter oldDelegate) => true;
}

/// Custom painter for 360-degree proportional pie charts.
class DataSheetPieChartPainter extends CustomPainter {
  final List<DataSheetPoint> points;
  final List<Color> colors;
  final double total;

  const DataSheetPieChartPainter({
    required this.points,
    required this.colors,
    required this.total,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final center = Offset(size.width / 2.0, size.height / 2.0);
    final radius = min(size.width, size.height) / 2.0 - 8.0;
    final rect = Rect.fromCircle(center: center, radius: radius);

    var startAngle = -pi / 2.0;
    for (var i = 0; i < points.length; i++) {
      final p = points[i];
      final sweepAngle = (max(0.0, p.value) / total) * 2.0 * pi;
      final paint = Paint()
        ..color = colors[i % colors.length]
        ..style = PaintingStyle.fill;

      canvas.drawArc(rect, startAngle, sweepAngle, true, paint);
      startAngle += sweepAngle;
    }
  }

  @override
  bool shouldRepaint(covariant DataSheetPieChartPainter oldDelegate) => true;
}
