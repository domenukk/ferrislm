import 'dart:collection';
import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../models/mermaid_diagram_parser.dart';

/// Deterministic layered DAG geometry computed from [MermaidParsedGraph] (`P1-4`).
@immutable
class _MermaidDagLayout {
  final Size canvasSize;
  final Map<String, Rect> nodeRects;
  final Map<String, int> nodeLayers;
  final List<_MermaidRoutedEdge> routedEdges;
  final bool isHorizontal;

  const _MermaidDagLayout({
    required this.canvasSize,
    required this.nodeRects,
    required this.nodeLayers,
    required this.routedEdges,
    required this.isHorizontal,
  });
}

@immutable
class _MermaidRoutedEdge {
  final MermaidEdge edge;
  final Offset start;
  final Offset control1;
  final Offset control2;
  final Offset end;
  final Offset labelCenter;
  final bool isBackEdge;

  const _MermaidRoutedEdge({
    required this.edge,
    required this.start,
    required this.control1,
    required this.control2,
    required this.end,
    required this.labelCenter,
    required this.isBackEdge,
  });
}

/// Interactive vector canvas rendering parsed Mermaid nodes and real directed edges (`L145.C.2`, `P1-4`).
class MermaidGraphCanvas extends StatelessWidget {
  static const double _kNodeWidth = 156.0;
  static const double _kNodeHeight = 56.0;
  static const double _kNodeSublabelHeight = 68.0;
  static const double _kLayerGapVertical = 64.0;
  static const double _kLayerGapHorizontal = 84.0;
  static const double _kPeerGap = 24.0;
  static const double _kCanvasPadding = 20.0;
  static const double _kBackEdgeArc = 42.0;
  static const double _kArrowHeadLength = 9.0;
  static const double _kArrowHeadSpreadRad = 0.48;
  static const double _kHorizontalMinWidth = 520.0;

  final MermaidParsedGraph graph;
  final double availableWidth;
  final String? selectedNodeId;
  final ValueChanged<String?> onSelectNode;

  const MermaidGraphCanvas({
    super.key,
    required this.graph,
    required this.availableWidth,
    required this.selectedNodeId,
    required this.onSelectNode,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final double maxCardWidth =
        (availableWidth - LayoutConstants.spacingLarge * 2)
            .clamp(260.0, 1360.0);

    return Container(
      constraints: BoxConstraints(
        minWidth: 260.0,
        maxWidth: maxCardWidth,
      ),
      padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
      decoration: BoxDecoration(
        color: theme.colorScheme.surface,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        border: Border.all(
          color: theme.colorScheme.outlineVariant,
        ),
        boxShadow: <BoxShadow>[
          BoxShadow(
            color: Colors.black.withValues(alpha: 0.18),
            blurRadius: 16.0,
            offset: const Offset(0, 4),
          ),
        ],
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.center,
        children: <Widget>[
          Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Icon(
                Icons.account_tree_outlined,
                size: LayoutConstants.iconSizeMedium,
                color: theme.colorScheme.primary,
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Text(
                graph.diagramType,
                style: theme.textTheme.labelMedium?.copyWith(
                  color: theme.colorScheme.primary,
                  fontWeight: FontWeight.bold,
                  letterSpacing: 0.5,
                ),
              ),
            ],
          ),
          const SizedBox(height: LayoutConstants.spacingMedium),
          _buildGraphDagCanvas(theme, availableWidth: maxCardWidth),
        ],
      ),
    );
  }

  Widget _buildGraphDagCanvas(
    ThemeData theme, {
    required double availableWidth,
  }) {
    if (graph.nodes.isEmpty) {
      return Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Text(
          'Diagram syntax rendered.',
          style: theme.textTheme.bodyMedium,
        ),
      );
    }

    final String dir = graph.direction.toUpperCase();
    final bool isHorizontal =
        (dir == 'LR' || dir == 'RL') && availableWidth >= _kHorizontalMinWidth;
    final bool reverseOrder = dir == 'RL' || dir == 'BT';
    final _MermaidDagLayout layout = _computeDagLayout(
      isHorizontal: isHorizontal,
      reverseOrder: reverseOrder,
    );

    final Widget canvasStack = SizedBox(
      width: layout.canvasSize.width,
      height: layout.canvasSize.height,
      child: Stack(
        clipBehavior: Clip.none,
        children: <Widget>[
          Positioned.fill(
            child: CustomPaint(
              painter: _MermaidDagEdgePainter(
                routedEdges: layout.routedEdges,
                selectedNodeId: selectedNodeId,
                primaryColor: theme.colorScheme.primary,
                mutedEdgeColor:
                    theme.colorScheme.primary.withValues(alpha: 0.72),
                backEdgeColor: theme.colorScheme.tertiary,
                arrowLength: _kArrowHeadLength,
                arrowSpreadRad: _kArrowHeadSpreadRad,
              ),
            ),
          ),
          for (final MermaidNode node in graph.nodes)
            if (layout.nodeRects[node.id] case final Rect rect)
              Positioned.fromRect(
                rect: rect,
                child: _buildNodeCard(
                  theme,
                  node,
                  isSelected: selectedNodeId == node.id,
                ),
              ),
          for (final _MermaidRoutedEdge routed in layout.routedEdges)
            if (routed.edge.label case final String rawLabel
                when rawLabel.trim().isNotEmpty)
              Positioned(
                left: (routed.labelCenter.dx - 56.0)
                    .clamp(0.0, math.max(0.0, layout.canvasSize.width - 112.0)),
                top: (routed.labelCenter.dy - 11.0)
                    .clamp(0.0, math.max(0.0, layout.canvasSize.height - 22.0)),
                width: 112.0,
                child: IgnorePointer(
                  child: Center(
                    child: Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 6.0,
                        vertical: 2.0,
                      ),
                      decoration: BoxDecoration(
                        color: theme.colorScheme.surfaceContainerHighest,
                        borderRadius: BorderRadius.circular(
                          LayoutConstants.radiusSmall,
                        ),
                      ),
                      child: Text(
                        rawLabel.trim(),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.labelSmall?.copyWith(
                          color: theme.colorScheme.primary,
                          fontSize: 10.0,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ),
                  ),
                ),
              ),
        ],
      ),
    );

    return SingleChildScrollView(
      scrollDirection: Axis.horizontal,
      child: canvasStack,
    );
  }

  _MermaidDagLayout _computeDagLayout({
    required bool isHorizontal,
    required bool reverseOrder,
  }) {
    final Map<String, MermaidNode> byId = <String, MermaidNode>{
      for (final MermaidNode n in graph.nodes) n.id: n,
    };
    final List<String> orderedIds = <String>[
      for (final MermaidNode n in graph.nodes) n.id,
    ];
    final Map<String, List<MermaidEdge>> outgoing = <String, List<MermaidEdge>>{
      for (final String id in orderedIds) id: <MermaidEdge>[],
    };
    final Map<String, int> inDegree = <String, int>{
      for (final String id in orderedIds) id: 0,
    };
    final List<MermaidEdge> validEdges = <MermaidEdge>[];
    for (final MermaidEdge edge in graph.edges) {
      if (!byId.containsKey(edge.fromId) || !byId.containsKey(edge.toId)) {
        continue;
      }
      validEdges.add(edge);
      outgoing[edge.fromId]!.add(edge);
      if (edge.fromId != edge.toId) {
        inDegree[edge.toId] = (inDegree[edge.toId] ?? 0) + 1;
      }
    }

    // Kahn's topological layering with deterministic cycle handling.
    final Map<String, int> layerOf = <String, int>{};
    final Queue<String> ready = Queue<String>();
    for (final String id in orderedIds) {
      if ((inDegree[id] ?? 0) == 0) {
        layerOf[id] = 0;
        ready.add(id);
      }
    }
    final Set<String> visited = <String>{};
    while (ready.isNotEmpty) {
      final String u = ready.removeFirst();
      if (!visited.add(u)) continue;
      final int uLayer = layerOf[u] ?? 0;
      for (final MermaidEdge e in outgoing[u]!) {
        if (e.toId == u) continue;
        final int candidateLayer = uLayer + 1;
        if ((layerOf[e.toId] ?? 0) < candidateLayer) {
          layerOf[e.toId] = candidateLayer;
        }
        final int nextDeg = (inDegree[e.toId] ?? 1) - 1;
        inDegree[e.toId] = nextDeg;
        if (nextDeg == 0) {
          ready.add(e.toId);
        }
      }
    }
    // Break any cycle deterministically by assigning remaining nodes in declaration order.
    for (final String id in orderedIds) {
      if (!visited.contains(id)) {
        int fallbackLayer = layerOf[id] ?? 0;
        for (final MermaidEdge e in validEdges) {
          if (e.toId == id && visited.contains(e.fromId)) {
            fallbackLayer =
                math.max(fallbackLayer, (layerOf[e.fromId] ?? 0) + 1);
          }
        }
        layerOf[id] = fallbackLayer;
        visited.add(id);
      }
    }

    int maxLayer = 0;
    for (final int l in layerOf.values) {
      if (l > maxLayer) maxLayer = l;
    }
    if (reverseOrder && maxLayer > 0) {
      for (final String id in orderedIds) {
        layerOf[id] = maxLayer - (layerOf[id] ?? 0);
      }
    }

    final List<List<MermaidNode>> layers = List<List<MermaidNode>>.generate(
      maxLayer + 1,
      (_) => <MermaidNode>[],
    );
    for (final MermaidNode n in graph.nodes) {
      layers[layerOf[n.id] ?? 0].add(n);
    }

    final Map<String, Size> nodeSizes = <String, Size>{
      for (final MermaidNode n in graph.nodes)
        n.id: Size(
          _kNodeWidth,
          (n.sublabel != null && n.sublabel!.trim().isNotEmpty)
              ? _kNodeSublabelHeight
              : _kNodeHeight,
        ),
    };

    final Map<String, Rect> nodeRects = <String, Rect>{};
    double totalWidth;
    double totalHeight;

    if (isHorizontal) {
      final List<double> colHeights = <double>[];
      double maxColHeight = 0.0;
      for (final List<MermaidNode> col in layers) {
        double h = 0.0;
        for (int i = 0; i < col.length; i++) {
          h += nodeSizes[col[i].id]!.height;
          if (i + 1 < col.length) h += _kPeerGap;
        }
        colHeights.add(h);
        if (h > maxColHeight) maxColHeight = h;
      }
      totalHeight = maxColHeight + _kCanvasPadding * 2;
      double cursorX = _kCanvasPadding;
      for (int c = 0; c < layers.length; c++) {
        final List<MermaidNode> col = layers[c];
        double cursorY = _kCanvasPadding + (maxColHeight - colHeights[c]) * 0.5;
        for (final MermaidNode node in col) {
          final Size sz = nodeSizes[node.id]!;
          nodeRects[node.id] =
              Rect.fromLTWH(cursorX, cursorY, sz.width, sz.height);
          cursorY += sz.height + _kPeerGap;
        }
        cursorX +=
            _kNodeWidth + (c + 1 < layers.length ? _kLayerGapHorizontal : 0.0);
      }
      totalWidth = cursorX + _kCanvasPadding;
    } else {
      final List<double> rowWidths = <double>[];
      double maxRowWidth = 0.0;
      for (final List<MermaidNode> row in layers) {
        final double w = row.isEmpty
            ? 0.0
            : row.length * _kNodeWidth + (row.length - 1) * _kPeerGap;
        rowWidths.add(w);
        if (w > maxRowWidth) maxRowWidth = w;
      }
      totalWidth = maxRowWidth + _kCanvasPadding * 2;
      double cursorY = _kCanvasPadding;
      for (int r = 0; r < layers.length; r++) {
        final List<MermaidNode> row = layers[r];
        double maxRowHeight = _kNodeHeight;
        for (final MermaidNode node in row) {
          maxRowHeight = math.max(maxRowHeight, nodeSizes[node.id]!.height);
        }
        double cursorX = _kCanvasPadding + (maxRowWidth - rowWidths[r]) * 0.5;
        for (final MermaidNode node in row) {
          final Size sz = nodeSizes[node.id]!;
          final double yOffset = (maxRowHeight - sz.height) * 0.5;
          nodeRects[node.id] =
              Rect.fromLTWH(cursorX, cursorY + yOffset, sz.width, sz.height);
          cursorX += sz.width + _kPeerGap;
        }
        cursorY +=
            maxRowHeight + (r + 1 < layers.length ? _kLayerGapVertical : 0.0);
      }
      totalHeight = cursorY + _kCanvasPadding;
    }

    final List<_MermaidRoutedEdge> routed = <_MermaidRoutedEdge>[];
    for (int idx = 0; idx < validEdges.length; idx++) {
      final MermaidEdge edge = validEdges[idx];
      final Rect? fromRect = nodeRects[edge.fromId];
      final Rect? toRect = nodeRects[edge.toId];
      if (fromRect == null || toRect == null) continue;
      final int fromLayer = layerOf[edge.fromId] ?? 0;
      final int toLayer = layerOf[edge.toId] ?? 0;
      final bool isBackEdge = toLayer <= fromLayer;

      late final Offset start;
      late final Offset end;
      late final Offset c1;
      late final Offset c2;
      if (isHorizontal) {
        if (!isBackEdge) {
          start = fromRect.centerRight;
          end = toRect.centerLeft;
          final double dx = math.max(24.0, (end.dx - start.dx) * 0.5);
          c1 = Offset(start.dx + dx, start.dy);
          c2 = Offset(end.dx - dx, end.dy);
        } else {
          start = fromRect.topCenter;
          end = toRect.topCenter;
          final double lift = _kBackEdgeArc + (idx % 3) * 14.0;
          final double topY = math.min(start.dy, end.dy) - lift;
          c1 = Offset(start.dx, topY);
          c2 = Offset(end.dx, topY);
        }
      } else {
        if (!isBackEdge) {
          start = fromRect.bottomCenter;
          end = toRect.topCenter;
          final double dy = math.max(20.0, (end.dy - start.dy) * 0.5);
          c1 = Offset(start.dx, start.dy + dy);
          c2 = Offset(end.dx, end.dy - dy);
        } else {
          start = fromRect.centerRight;
          end = toRect.centerRight;
          final double swing = _kBackEdgeArc + (idx % 3) * 14.0;
          final double rightX = math.max(start.dx, end.dx) + swing;
          c1 = Offset(rightX, start.dy);
          c2 = Offset(rightX, end.dy);
        }
      }

      final Offset labelCenter = _cubicPoint(start, c1, c2, end, 0.5);
      routed.add(
        _MermaidRoutedEdge(
          edge: edge,
          start: start,
          control1: c1,
          control2: c2,
          end: end,
          labelCenter: labelCenter,
          isBackEdge: isBackEdge,
        ),
      );
    }

    return _MermaidDagLayout(
      canvasSize: Size(
        math.max(totalWidth, _kNodeWidth + _kCanvasPadding * 2),
        math.max(totalHeight, _kNodeHeight + _kCanvasPadding * 2),
      ),
      nodeRects: nodeRects,
      nodeLayers: layerOf,
      routedEdges: routed,
      isHorizontal: isHorizontal,
    );
  }

  static Offset _cubicPoint(
    Offset p0,
    Offset p1,
    Offset p2,
    Offset p3,
    double t,
  ) {
    final double u = 1.0 - t;
    final double tt = t * t;
    final double uu = u * u;
    final double uuu = uu * u;
    final double ttt = tt * t;
    return Offset(
      uuu * p0.dx + 3 * uu * t * p1.dx + 3 * u * tt * p2.dx + ttt * p3.dx,
      uuu * p0.dy + 3 * uu * t * p1.dy + 3 * u * tt * p2.dy + ttt * p3.dy,
    );
  }

  Widget _buildNodeCard(
    ThemeData theme,
    MermaidNode node, {
    required bool isSelected,
  }) {
    return InkWell(
      onTap: () => onSelectNode(isSelected ? null : node.id),
      borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      child: AnimatedContainer(
        duration: const Duration(milliseconds: 150),
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: LayoutConstants.spacingSmall,
        ),
        alignment: Alignment.center,
        decoration: BoxDecoration(
          color: isSelected
              ? theme.colorScheme.primaryContainer
              : theme.colorScheme.surfaceContainerHigh,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
          border: Border.all(
            color: isSelected
                ? theme.colorScheme.primary
                : theme.colorScheme.outlineVariant,
            width: isSelected ? 2.0 : 1.0,
          ),
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Flexible(
              child: Text(
                node.label,
                overflow: TextOverflow.ellipsis,
                maxLines: 2,
                textAlign: TextAlign.center,
                style: theme.textTheme.bodyMedium?.copyWith(
                  fontWeight: FontWeight.w600,
                  color: isSelected
                      ? theme.colorScheme.onPrimaryContainer
                      : theme.colorScheme.onSurface,
                ),
              ),
            ),
            if (node.sublabel != null) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingMicro),
              Flexible(
                child: Text(
                  node.sublabel!,
                  overflow: TextOverflow.ellipsis,
                  maxLines: 1,
                  textAlign: TextAlign.center,
                  style: theme.textTheme.labelSmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

class _MermaidDagEdgePainter extends CustomPainter {
  final List<_MermaidRoutedEdge> routedEdges;
  final String? selectedNodeId;
  final Color primaryColor;
  final Color mutedEdgeColor;
  final Color backEdgeColor;
  final double arrowLength;
  final double arrowSpreadRad;

  const _MermaidDagEdgePainter({
    required this.routedEdges,
    required this.selectedNodeId,
    required this.primaryColor,
    required this.mutedEdgeColor,
    required this.backEdgeColor,
    required this.arrowLength,
    required this.arrowSpreadRad,
  });

  @override
  void paint(Canvas canvas, Size size) {
    for (final _MermaidRoutedEdge routed in routedEdges) {
      final bool isHighlighted = selectedNodeId != null &&
          (routed.edge.fromId == selectedNodeId ||
              routed.edge.toId == selectedNodeId);
      final Color strokeColor = routed.isBackEdge
          ? backEdgeColor
          : (isHighlighted ? primaryColor : mutedEdgeColor);
      final Paint linePaint = Paint()
        ..color = strokeColor
        ..strokeWidth = isHighlighted ? 2.2 : 1.6
        ..style = PaintingStyle.stroke
        ..strokeCap = StrokeCap.round;

      final Path path = Path()
        ..moveTo(routed.start.dx, routed.start.dy)
        ..cubicTo(
          routed.control1.dx,
          routed.control1.dy,
          routed.control2.dx,
          routed.control2.dy,
          routed.end.dx,
          routed.end.dy,
        );
      canvas.drawPath(path, linePaint);

      final Offset tangent = routed.end - routed.control2;
      final double angle = tangent.distanceSquared > 0.001
          ? math.atan2(tangent.dy, tangent.dx)
          : math.atan2(
              routed.end.dy - routed.start.dy,
              routed.end.dx - routed.start.dx,
            );
      final Offset tip = routed.end;
      final Offset leftWing = Offset(
        tip.dx - arrowLength * math.cos(angle - arrowSpreadRad),
        tip.dy - arrowLength * math.sin(angle - arrowSpreadRad),
      );
      final Offset rightWing = Offset(
        tip.dx - arrowLength * math.cos(angle + arrowSpreadRad),
        tip.dy - arrowLength * math.sin(angle + arrowSpreadRad),
      );
      final Path arrowHead = Path()
        ..moveTo(tip.dx, tip.dy)
        ..lineTo(leftWing.dx, leftWing.dy)
        ..lineTo(rightWing.dx, rightWing.dy)
        ..close();
      canvas.drawPath(
        arrowHead,
        Paint()
          ..color = strokeColor
          ..style = PaintingStyle.fill,
      );
    }
  }

  @override
  bool shouldRepaint(covariant _MermaidDagEdgePainter oldDelegate) =>
      oldDelegate.routedEdges != routedEdges ||
      oldDelegate.selectedNodeId != selectedNodeId ||
      oldDelegate.primaryColor != primaryColor ||
      oldDelegate.mutedEdgeColor != mutedEdgeColor ||
      oldDelegate.backEdgeColor != backEdgeColor;
}

/// Floating detail card presenting details for the currently selected Mermaid node (`L145.C.2`).
class MermaidNodeDetailCard extends StatelessWidget {
  final String selectedNodeId;
  final MermaidNode? selectedNode;
  final VoidCallback onDeselect;

  const MermaidNodeDetailCard({
    super.key,
    required this.selectedNodeId,
    this.selectedNode,
    required this.onDeselect,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String primaryLabel = selectedNode != null &&
            selectedNode!.label.isNotEmpty &&
            selectedNode!.label != selectedNodeId
        ? 'Selected Node: ${selectedNode!.label} ($selectedNodeId)'
        : 'Selected Node: ${selectedNode?.label ?? selectedNodeId}';
    final String? sublabel = selectedNode?.sublabel;

    return Card(
      elevation: 4.0,
      color: theme.colorScheme.surfaceContainerHighest,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: Padding(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: LayoutConstants.spacingSmall,
        ),
        child: Row(
          children: <Widget>[
            Icon(
              Icons.info_outline,
              size: LayoutConstants.iconSizeSmall,
              color: theme.colorScheme.primary,
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: <Widget>[
                  Text(
                    primaryLabel,
                    style: theme.textTheme.bodySmall?.copyWith(
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                  if (sublabel != null && sublabel.isNotEmpty)
                    Text(
                      sublabel,
                      style: theme.textTheme.labelSmall?.copyWith(
                        color: theme.colorScheme.onSurfaceVariant,
                      ),
                    ),
                ],
              ),
            ),
            IconButton(
              icon: const Icon(Icons.close, size: 16.0),
              tooltip: StringConstants.deselect,
              onPressed: onDeselect,
            ),
          ],
        ),
      ),
    );
  }
}

/// Standalone preview card for raw SVG vector graphics (`L145.C.2`).
class SvgGraphicCard extends StatelessWidget {
  final String svgText;

  const SvgGraphicCard({super.key, required this.svgText});

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return Card(
      elevation: 2.0,
      color: theme.colorScheme.surface,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(
              Icons.palette_outlined,
              size: 32.0,
              color: theme.colorScheme.primary,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            Text(
              'Vector SVG Graphic',
              style: theme.textTheme.titleMedium?.copyWith(
                fontWeight: FontWeight.bold,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            Container(
              constraints: const BoxConstraints(maxWidth: 400.0),
              padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
              decoration: BoxDecoration(
                color: theme.colorScheme.surfaceContainerLowest,
                borderRadius: BorderRadius.circular(
                  LayoutConstants.radiusSmall,
                ),
              ),
              child: Text(
                svgText.length > 240
                    ? '${svgText.substring(0, 240)}...'
                    : svgText,
                style: const TextStyle(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontSize: 11.0,
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
