import 'dart:math' as math;
import 'package:flutter/material.dart';

import '../models/ferris_game_models.dart';

/// Paints the crisp geometric Ocean Reef station shapes inside the bottom dock buttons (`L151.D.3`).
class MiniMetroDockGlyphPainter extends CustomPainter {
  static const Color _creamFill = Color(0xFFFFFDF9);
  static const Color _coralColor = Color(0xFFFF6B5B);
  static const Color _tealColor = Color(0xFF38C6D9);
  static const Color _amberColor = Color(0xFFF5B041);
  static const Color _violetColor = Color(0xFFA78BFA);
  static const Color _beaconRoseColor = Color(0xFFE06D85);
  static const Color _darkRingColor = Color(0xFF19100E);

  static final Paint _sharedStroke = Paint()
    ..style = PaintingStyle.stroke
    ..strokeCap = StrokeCap.round
    ..strokeJoin = StrokeJoin.round;
  static final Paint _sharedFill = Paint()..style = PaintingStyle.fill;
  static final Path _sharedPath = Path();

  final ReefNodeKind kind;
  const MiniMetroDockGlyphPainter({required this.kind});

  static Paint _stroke(Color color, double width) {
    _sharedStroke
      ..color = color
      ..strokeWidth = width;
    return _sharedStroke;
  }

  static Paint _fill(Color color) {
    _sharedFill.color = color;
    return _sharedFill;
  }

  @override
  void paint(Canvas canvas, Size size) {
    final Offset center = Offset(size.width * 0.5, size.height * 0.5);
    final double r = math.min(size.width, size.height) * 0.40;
    switch (kind) {
      case ReefNodeKind.harvester:
        canvas.drawCircle(center, r, _fill(_creamFill));
        canvas.drawCircle(center, r, _stroke(_coralColor, 2.2));
        canvas.drawCircle(center, r * 0.35, _fill(_coralColor));
      case ReefNodeKind.conveyor:
        canvas.drawLine(
          Offset(center.dx - r * 1.05, center.dy),
          Offset(center.dx + r * 1.05, center.dy),
          _stroke(_tealColor, 3.0),
        );
        canvas.drawCircle(center, r * 0.48, _fill(_creamFill));
        canvas.drawCircle(center, r * 0.48, _stroke(_tealColor, 1.8));
      case ReefNodeKind.quantizer:
        final Path tri = _sharedPath
          ..reset()
          ..moveTo(center.dx, center.dy - r * 1.08)
          ..lineTo(center.dx + r * 0.96, center.dy + r * 0.72)
          ..lineTo(center.dx - r * 0.96, center.dy + r * 0.72)
          ..close();
        canvas.drawPath(tri, _fill(_creamFill));
        canvas.drawPath(tri, _stroke(_amberColor, 2.2));
      case ReefNodeKind.prism:
        canvas.save();
        canvas.translate(center.dx, center.dy);
        canvas.rotate(math.pi / 4);
        final RRect d = RRect.fromRectAndRadius(
          Rect.fromCenter(
            center: Offset.zero,
            width: r * 1.48,
            height: r * 1.48,
          ),
          const Radius.circular(2.5),
        );
        canvas.drawRRect(d, _fill(_creamFill));
        canvas.drawRRect(d, _stroke(_violetColor, 2.2));
        canvas.restore();
      case ReefNodeKind.splitter:
      case ReefNodeKind.moeRouter:
        final Color c =
            kind == ReefNodeKind.moeRouter ? _violetColor : _amberColor;
        canvas.drawCircle(center, r, _fill(_creamFill));
        canvas.drawCircle(center, r, _stroke(c, 2.1));
        canvas.drawCircle(center, r * 0.52, _stroke(_darkRingColor, 1.6));
      case ReefNodeKind.capacitor:
        final RRect box = RRect.fromRectAndRadius(
          Rect.fromCenter(center: center, width: r * 1.62, height: r * 1.62),
          const Radius.circular(3.5),
        );
        canvas.drawRRect(box, _fill(_creamFill));
        canvas.drawRRect(box, _stroke(_tealColor, 2.0));
        final Path bolt = _sharedPath
          ..reset()
          ..moveTo(center.dx + r * 0.10, center.dy - r * 0.45)
          ..lineTo(center.dx - r * 0.25, center.dy + r * 0.05)
          ..lineTo(center.dx + r * 0.05, center.dy + r * 0.05)
          ..lineTo(center.dx - r * 0.10, center.dy + r * 0.45)
          ..lineTo(center.dx + r * 0.25, center.dy - r * 0.05)
          ..lineTo(center.dx - r * 0.05, center.dy - r * 0.05)
          ..close();
        canvas.drawPath(bolt, _fill(_tealColor));
      case ReefNodeKind.turret:
      case ReefNodeKind.empty:
      case ReefNodeKind.coreNest:
        canvas.drawCircle(center, r, _fill(_creamFill));
        canvas.drawCircle(center, r, _stroke(_beaconRoseColor, 2.1));
        final Path star = _sharedPath
          ..reset()
          ..moveTo(center.dx, center.dy - r * 0.55)
          ..lineTo(center.dx + r * 0.16, center.dy - r * 0.16)
          ..lineTo(center.dx + r * 0.55, center.dy)
          ..lineTo(center.dx + r * 0.16, center.dy + r * 0.16)
          ..lineTo(center.dx, center.dy + r * 0.55)
          ..lineTo(center.dx - r * 0.16, center.dy + r * 0.16)
          ..lineTo(center.dx - r * 0.55, center.dy)
          ..lineTo(center.dx - r * 0.16, center.dy - r * 0.16)
          ..close();
        canvas.drawPath(star, _fill(_beaconRoseColor));
    }
  }

  @override
  bool shouldRepaint(covariant MiniMetroDockGlyphPainter oldDelegate) =>
      oldDelegate.kind != kind;
}
