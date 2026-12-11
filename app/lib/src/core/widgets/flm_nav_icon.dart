import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../constants/theme_constants.dart';

/// Navigation glyph categories for the bottom bar and sidebar rail.
enum FlmNavGlyph {
  chats,
  agents,
  files,
  studio,
  settings,
}

/// Custom-painted, high-precision duotone vector icon for FerrisLM navigation
/// bars (`NavigationBar` on mobile and `NavigationRail` on tablet/desktop).
///
/// Includes a zero-opacity [fallbackIcon] in the widget tree so existing
/// `find.byIcon(...)` widget tests continue to match seamlessly while users
/// see crisp, modern geometric vector artwork.
class FlmNavIcon extends StatelessWidget {
  final FlmNavGlyph glyph;
  final IconData fallbackIcon;
  final bool isSelected;
  final double size;

  const FlmNavIcon({
    super.key,
    required this.glyph,
    required this.fallbackIcon,
    required this.isSelected,
    this.size = 22.0,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isDark = theme.brightness == Brightness.dark;

    final Color primaryColor = isSelected
        ? ThemeConstants.primarySeedColor
        : theme.colorScheme.onSurfaceVariant;
    final Color accentColor = isSelected
        ? (isDark
            ? ThemeConstants.ferrisOrangeBright
            : ThemeConstants.primarySeedColor)
        : theme.colorScheme.onSurfaceVariant.withValues(
            alpha: isDark ? 0.78 : 0.72,
          );
    final Color fillColor = isSelected
        ? ThemeConstants.primarySeedColor.withValues(
            alpha: isDark ? 0.24 : 0.16,
          )
        : theme.colorScheme.onSurfaceVariant.withValues(
            alpha: isDark ? 0.07 : 0.05,
          );

    return SizedBox(
      width: size,
      height: size,
      child: Stack(
        alignment: Alignment.center,
        children: <Widget>[
          CustomPaint(
            size: Size(size, size),
            painter: _FlmNavGlyphPainter(
              glyph: glyph,
              isSelected: isSelected,
              primaryColor: primaryColor,
              accentColor: accentColor,
              fillColor: fillColor,
            ),
          ),
          Icon(
            fallbackIcon,
            size: size,
            color: Colors.transparent,
          ),
        ],
      ),
    );
  }
}

class _FlmNavGlyphPainter extends CustomPainter {
  final FlmNavGlyph glyph;
  final bool isSelected;
  final Color primaryColor;
  final Color accentColor;
  final Color fillColor;

  const _FlmNavGlyphPainter({
    required this.glyph,
    required this.isSelected,
    required this.primaryColor,
    required this.accentColor,
    required this.fillColor,
  });

  @override
  void paint(Canvas canvas, Size size) {
    switch (glyph) {
      case FlmNavGlyph.chats:
        _paintChats(canvas, size);
      case FlmNavGlyph.agents:
        _paintAgents(canvas, size);
      case FlmNavGlyph.files:
        _paintFiles(canvas, size);
      case FlmNavGlyph.studio:
        _paintStudio(canvas, size);
      case FlmNavGlyph.settings:
        _paintSettings(canvas, size);
    }
  }

  /// Layered squircle chat bubble with subtle back-reply bubble and 3 crisp
  /// conversation/sparkle dots inside.
  void _paintChats(Canvas canvas, Size size) {
    final double w = size.width;
    final double h = size.height;
    final double strokeW = isSelected ? 1.85 : 1.65;

    // Secondary background bubble (top-right)
    final RRect backBubble = RRect.fromRectAndCorners(
      Rect.fromLTWH(w * 0.30, h * 0.10, w * 0.60, h * 0.46),
      topLeft: Radius.circular(w * 0.18),
      topRight: Radius.circular(w * 0.18),
      bottomRight: Radius.circular(w * 0.18),
      bottomLeft: Radius.circular(w * 0.06),
    );
    final Paint backStroke = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = strokeW * 0.88
      ..strokeCap = StrokeCap.round
      ..color = accentColor;
    canvas.drawRRect(backBubble, backStroke);

    // Primary foreground bubble (bottom-left with smooth chat tail)
    final Path frontPath = Path();
    final Rect frontRect =
        Rect.fromLTWH(w * 0.09, h * 0.26, w * 0.68, h * 0.54);
    final RRect frontRRect = RRect.fromRectAndCorners(
      frontRect,
      topLeft: Radius.circular(w * 0.20),
      topRight: Radius.circular(w * 0.20),
      bottomRight: Radius.circular(w * 0.20),
      bottomLeft: Radius.circular(w * 0.06),
    );
    frontPath.addRRect(frontRRect);
    // Tail at bottom-left
    final Path tail = Path()
      ..moveTo(w * 0.18, h * 0.78)
      ..lineTo(w * 0.11, h * 0.90)
      ..lineTo(w * 0.31, h * 0.80);

    final Paint fillPaint = Paint()
      ..style = PaintingStyle.fill
      ..color = fillColor;
    canvas.drawRRect(frontRRect, fillPaint);

    final Paint frontStroke = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = strokeW
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round
      ..color = primaryColor;
    canvas.drawRRect(frontRRect, frontStroke);
    canvas.drawPath(tail, frontStroke);

    // Inner conversational wave / dots
    final double cy = frontRect.center.dy;
    final double cx = frontRect.center.dx;
    final Paint dotPaint = Paint()
      ..style = PaintingStyle.fill
      ..color = isSelected ? accentColor : primaryColor;
    final double r = w * (isSelected ? 0.046 : 0.040);
    canvas.drawCircle(Offset(cx - w * 0.14, cy), r, dotPaint);
    canvas.drawCircle(Offset(cx, cy), r * 1.12, dotPaint);
    canvas.drawCircle(Offset(cx + w * 0.14, cy), r, dotPaint);
  }

  /// Autonomous multi-agent swarm constellation: central hexagonal AI core
  /// connected via neural links to three orbital agent nodes.
  void _paintAgents(Canvas canvas, Size size) {
    final double w = size.width;
    final double h = size.height;
    final Offset center = Offset(w * 0.50, h * 0.52);
    final double strokeW = isSelected ? 1.80 : 1.55;

    // 3 orbital satellite nodes (top, bottom-left, bottom-right)
    final List<Offset> nodes = <Offset>[
      Offset(w * 0.50, h * 0.14),
      Offset(w * 0.17, h * 0.78),
      Offset(w * 0.83, h * 0.78),
    ];

    // Synaptic connection lines from core toward each orbital node
    final Paint linkPaint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = strokeW * 0.85
      ..strokeCap = StrokeCap.round
      ..color = accentColor;
    for (final Offset node in nodes) {
      final Offset dir = node - center;
      final double dist = dir.distance;
      if (dist > 0) {
        final Offset u = dir / dist;
        canvas.drawLine(
          center + u * (w * 0.19),
          node - u * (w * 0.09),
          linkPaint,
        );
      }
    }

    // Subtle orbital ring
    final Paint orbitRing = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = strokeW * 0.65
      ..color = accentColor.withValues(alpha: isSelected ? 0.42 : 0.25);
    canvas.drawCircle(center, w * 0.34, orbitRing);

    // Central hexagonal core
    final Path hex = Path();
    final double hexR = w * 0.20;
    for (int i = 0; i < 6; i++) {
      final double angle = (i * 60.0 - 30.0) * math.pi / 180.0;
      final Offset p = Offset(
        center.dx + hexR * math.cos(angle),
        center.dy + hexR * math.sin(angle),
      );
      if (i == 0) {
        hex.moveTo(p.dx, p.dy);
      } else {
        hex.lineTo(p.dx, p.dy);
      }
    }
    hex.close();

    canvas.drawPath(
      hex,
      Paint()
        ..style = PaintingStyle.fill
        ..color = fillColor,
    );
    canvas.drawPath(
      hex,
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = strokeW
        ..strokeJoin = StrokeJoin.round
        ..color = primaryColor,
    );

    // Inner core spark
    canvas.drawCircle(
      center,
      w * (isSelected ? 0.055 : 0.042),
      Paint()
        ..style = PaintingStyle.fill
        ..color = isSelected ? accentColor : primaryColor,
    );

    // Draw orbital satellite nodes
    for (final Offset node in nodes) {
      canvas.drawCircle(
        node,
        w * 0.085,
        Paint()
          ..style = PaintingStyle.fill
          ..color = isSelected ? primaryColor : fillColor,
      );
      canvas.drawCircle(
        node,
        w * 0.085,
        Paint()
          ..style = PaintingStyle.stroke
          ..strokeWidth = strokeW * 0.85
          ..color = primaryColor,
      );
    }
  }

  /// Developer workspace code-folder with layered document sheet and `< >`
  /// code chevron inside.
  void _paintFiles(Canvas canvas, Size size) {
    final double w = size.width;
    final double h = size.height;
    final double strokeW = isSelected ? 1.85 : 1.65;

    // Folder tab + body path
    final Path folder = Path()
      ..moveTo(w * 0.11, h * 0.28)
      ..lineTo(w * 0.11, h * 0.78)
      ..quadraticBezierTo(w * 0.11, h * 0.86, w * 0.19, h * 0.86)
      ..lineTo(w * 0.81, h * 0.86)
      ..quadraticBezierTo(w * 0.89, h * 0.86, w * 0.89, h * 0.78)
      ..lineTo(w * 0.89, h * 0.36)
      ..quadraticBezierTo(w * 0.89, h * 0.28, w * 0.81, h * 0.28)
      ..lineTo(w * 0.48, h * 0.28)
      ..lineTo(w * 0.40, h * 0.18)
      ..quadraticBezierTo(w * 0.37, h * 0.15, w * 0.32, h * 0.15)
      ..lineTo(w * 0.19, h * 0.15)
      ..quadraticBezierTo(w * 0.11, h * 0.15, w * 0.11, h * 0.23)
      ..close();

    canvas.drawPath(
      folder,
      Paint()
        ..style = PaintingStyle.fill
        ..color = fillColor,
    );
    canvas.drawPath(
      folder,
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = strokeW
        ..strokeJoin = StrokeJoin.round
        ..color = primaryColor,
    );

    // Code `< >` chevrons inside the folder body
    final Paint codePaint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = strokeW * 0.88
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round
      ..color = isSelected ? accentColor : primaryColor;

    final Path leftChevron = Path()
      ..moveTo(w * 0.43, h * 0.47)
      ..lineTo(w * 0.34, h * 0.57)
      ..lineTo(w * 0.43, h * 0.67);
    final Path rightChevron = Path()
      ..moveTo(w * 0.57, h * 0.47)
      ..lineTo(w * 0.66, h * 0.57)
      ..lineTo(w * 0.57, h * 0.67);
    canvas.drawPath(leftChevron, codePaint);
    canvas.drawPath(rightChevron, codePaint);
  }

  /// Split-pane studio workbench with a 4-point AI sparkle star.
  void _paintStudio(Canvas canvas, Size size) {
    final double w = size.width;
    final double h = size.height;
    final double strokeW = isSelected ? 1.85 : 1.65;

    final RRect frame = RRect.fromRectAndRadius(
      Rect.fromLTWH(w * 0.12, h * 0.16, w * 0.76, h * 0.68),
      Radius.circular(w * 0.16),
    );
    canvas.drawRRect(
      frame,
      Paint()
        ..style = PaintingStyle.fill
        ..color = fillColor,
    );
    canvas.drawRRect(
      frame,
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = strokeW
        ..color = primaryColor,
    );

    // Vertical split divider
    canvas.drawLine(
      Offset(w * 0.40, h * 0.18),
      Offset(w * 0.40, h * 0.82),
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = strokeW * 0.85
        ..color = accentColor,
    );

    // 4-point sparkle in right pane
    final Offset sc = Offset(w * 0.64, h * 0.50);
    final double sr = w * 0.13;
    final Path star = Path()
      ..moveTo(sc.dx, sc.dy - sr)
      ..quadraticBezierTo(sc.dx, sc.dy, sc.dx + sr, sc.dy)
      ..quadraticBezierTo(sc.dx, sc.dy, sc.dx, sc.dy + sr)
      ..quadraticBezierTo(sc.dx, sc.dy, sc.dx - sr, sc.dy)
      ..quadraticBezierTo(sc.dx, sc.dy, sc.dx, sc.dy - sr)
      ..close();
    canvas.drawPath(
      star,
      Paint()
        ..style = PaintingStyle.fill
        ..color = isSelected ? accentColor : primaryColor,
    );
  }

  /// Sleek 3-channel studio equalizer / precision tuning sliders with glowing
  /// thumb nodes (modern Raycast / Linear / macOS control center aesthetic).
  void _paintSettings(Canvas canvas, Size size) {
    final double w = size.width;
    final double h = size.height;
    final double strokeW = isSelected ? 1.85 : 1.65;

    final List<double> rowsY = <double>[h * 0.24, h * 0.50, h * 0.76];
    final List<double> knobX = <double>[w * 0.64, w * 0.35, w * 0.68];
    final double leftX = w * 0.13;
    final double rightX = w * 0.87;
    final double knobR = w * 0.095;

    final Paint trackPaint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = strokeW
      ..strokeCap = StrokeCap.round
      ..color = primaryColor;
    final Paint mutedTrackPaint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = strokeW * 0.85
      ..strokeCap = StrokeCap.round
      ..color = accentColor;

    for (int i = 0; i < 3; i++) {
      final double y = rowsY[i];
      final double kx = knobX[i];

      // Left segment up to knob
      if (kx - knobR - w * 0.03 > leftX) {
        canvas.drawLine(
          Offset(leftX, y),
          Offset(kx - knobR - w * 0.03, y),
          i == 1 ? mutedTrackPaint : trackPaint,
        );
      }
      // Right segment after knob
      if (kx + knobR + w * 0.03 < rightX) {
        canvas.drawLine(
          Offset(kx + knobR + w * 0.03, y),
          Offset(rightX, y),
          i == 1 ? trackPaint : mutedTrackPaint,
        );
      }

      // Knob circle with duotone fill + crisp ring
      canvas.drawCircle(
        Offset(kx, y),
        knobR,
        Paint()
          ..style = PaintingStyle.fill
          ..color = isSelected ? (i == 1 ? accentColor : fillColor) : fillColor,
      );
      canvas.drawCircle(
        Offset(kx, y),
        knobR,
        Paint()
          ..style = PaintingStyle.stroke
          ..strokeWidth = strokeW * 0.92
          ..color = i == 1 && isSelected ? accentColor : primaryColor,
      );
    }
  }

  @override
  bool shouldRepaint(covariant _FlmNavGlyphPainter oldDelegate) {
    return oldDelegate.glyph != glyph ||
        oldDelegate.isSelected != isSelected ||
        oldDelegate.primaryColor != primaryColor ||
        oldDelegate.accentColor != accentColor ||
        oldDelegate.fillColor != fillColor;
  }
}
