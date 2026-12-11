import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../models/ferris_cosmetics.dart';

/// Pure painter routines for optimal companion pose foreground overlays:
/// - Affectionate Cuddle pose: cheek blush hashes, glossy layered floating hearts & sparkles.
/// - Snack & Feast pose: giant chocolate-chip cookie with double-bite crescent, crunchy crumbs & chew arcs.
/// - Cozy Nap pose: breathing sleep bubble, radial crescent moon glow & floating Zzz glyphs.
/// - Rave Foreground pose: floating neon musical eighth notes.
/// - Laser Zoomies pose: high-speed streaks and precision laser reticle dot.
abstract final class FerrisCompanionPoseOverlayPainter {
  // ===========================================================================
  // Palette — Companion pose accents & overlay colors
  // ===========================================================================

  static const Color coral = Color(0xFFFF6B35);
  static const Color amber = Color(0xFFFACC15);
  static const Color seaGlass = Color(0xFF2DD4BF);
  static const Color aqua = Color(0xFF00F0FF);
  static const Color magenta = Color(0xFFFF2A85);
  static const Color violet = Color(0xFFA855F7);

  static const Color heartRose = Color(0xFFFF4D6D);
  static const Color heartDeep = Color(0xFFE11D48);
  static const Color cookieCrust = Color(0xFFA35C22);
  static const Color cookieDough = Color(0xFFE8A558);
  static const Color cookieCrumbLight = Color(0xFFFDE68A);
  static const Color cookieChip = Color(0xFF3B1D0A);
  static const Color moonGold = Color(0xFFFDE68A);
  static const Color sleepBubbleCyan = Color(0xFF7DD3FC);
  static const Color zzzCream = Color(0xFFF5E6DE);
  static const Color zzzOutline = Color(0xFF1E293B);
  static const Color laserRed = Color(0xFFFF3B5C);

  // ===========================================================================
  // Geometry Anchors
  // ===========================================================================

  static const List<Offset> cuddleHeartAnchors = <Offset>[
    Offset(312.0, 252.0),
    Offset(888.0, 236.0),
    Offset(600.0, 134.0),
    Offset(428.0, 184.0),
    Offset(772.0, 178.0),
  ];

  static const List<double> cuddleHeartScales = <double>[
    27.0,
    27.0,
    34.0,
    20.0,
    20.0,
  ];

  static final Path _starPath = Path();
  static final Path _sharedPath = Path();
  static final Path _auxPath = Path();
  static final Paint _starPaint = Paint()..style = PaintingStyle.fill;
  static final Paint _sharedFillPaint = Paint()..style = PaintingStyle.fill;
  static final Paint _sharedStrokePaint = Paint()..style = PaintingStyle.stroke;
  static final Paint _sharedShaderPaint = Paint()..style = PaintingStyle.fill;

  static Paint _fill(Color color) {
    _sharedFillPaint.color = color;
    return _sharedFillPaint;
  }

  static Paint _stroke(
    Color color,
    double width, [
    StrokeCap cap = StrokeCap.butt,
    StrokeJoin join = StrokeJoin.miter,
  ]) {
    _sharedStrokePaint
      ..color = color
      ..strokeWidth = width
      ..strokeCap = cap
      ..strokeJoin = join;
    return _sharedStrokePaint;
  }

  static Paint _shader(Shader s) {
    _sharedShaderPaint.shader = s;
    return _sharedShaderPaint;
  }

  /// Draws a stylized 4-point sparkle star centered at [center].
  static void drawFourPointStar(
    Canvas canvas,
    Offset center,
    double radius,
    Color color,
  ) {
    _starPath.reset();
    _starPath.moveTo(center.dx, center.dy - radius);
    _starPath.quadraticBezierTo(
        center.dx, center.dy, center.dx + radius, center.dy);
    _starPath.quadraticBezierTo(
        center.dx, center.dy, center.dx, center.dy + radius);
    _starPath.quadraticBezierTo(
        center.dx, center.dy, center.dx - radius, center.dy);
    _starPath.quadraticBezierTo(
        center.dx, center.dy, center.dx, center.dy - radius);
    _starPath.close();
    _starPaint.color = color;
    canvas.drawPath(_starPath, _starPaint);
  }

  // ===========================================================================
  // Poses
  // ===========================================================================

  /// Paints the affectionate Cuddle pose: kawaii cheek blush hashes, 5 glossy
  /// layered floating hearts with specular glints, and golden-rose sparkles.
  static void paintCuddlePose(
    Canvas canvas,
    double rad,
    FerrisShellColorVariant shellColor,
  ) {
    final Paint hashPaint = _stroke(
      Colors.white.withValues(alpha: 0.78),
      4.5,
      StrokeCap.round,
    );
    for (final double cheekX in const <double>[408.0, 792.0]) {
      for (int h = -1; h <= 1; h++) {
        final double x0 = cheekX + h * 15.0;
        canvas.drawLine(
            Offset(x0 - 5.0, 544.0), Offset(x0 + 5.0, 528.0), hashPaint);
      }
    }

    for (int i = 0; i < cuddleHeartAnchors.length; i++) {
      final Offset c = Offset(
        cuddleHeartAnchors[i].dx + math.cos(rad * 1.6 + i * 1.2) * 15.0,
        cuddleHeartAnchors[i].dy + math.sin(rad * 2.2 + i * 1.5) * 22.0,
      );
      final double s =
          cuddleHeartScales[i] * (0.92 + 0.08 * math.sin(rad * 3.0 + i).abs());
      final Path heart = _sharedPath
        ..reset()
        ..moveTo(c.dx, c.dy + s * 0.68)
        ..cubicTo(c.dx - s * 1.22, c.dy - s * 0.08, c.dx - s * 0.62,
            c.dy - s * 1.08, c.dx, c.dy - s * 0.34)
        ..cubicTo(c.dx + s * 0.62, c.dy - s * 1.08, c.dx + s * 1.22,
            c.dy - s * 0.08, c.dx, c.dy + s * 0.68)
        ..close();
      canvas.drawPath(heart, _fill(i.isEven ? heartRose : heartDeep));
      canvas.drawPath(
        heart,
        _stroke(Colors.white.withValues(alpha: 0.90), 3.6),
      );
      canvas.drawOval(
        Rect.fromCenter(
          center: Offset(c.dx - s * 0.38, c.dy - s * 0.36),
          width: s * 0.28,
          height: s * 0.18,
        ),
        _fill(Colors.white.withValues(alpha: 0.75)),
      );
    }
    drawFourPointStar(
      canvas,
      Offset(365.0, 145.0 + math.sin(rad * 2.0) * 10.0),
      15.0,
      amber,
    );
    drawFourPointStar(
      canvas,
      Offset(835.0, 140.0 + math.cos(rad * 2.0) * 10.0),
      15.0,
      amber,
    );
  }

  /// Paints the optimal Snack / Feast pose: a giant, warm golden chocolate-chip cookie
  /// with progressive bite crescent cutouts held right by Ferris's mouth, chunky chocolate
  /// chips, flying crumbs arcing into the chomping mouth, satisfaction hearts, and sparkles.
  static void paintSnackFeastPose(
    Canvas canvas,
    double rad,
    FerrisShellColorVariant shellColor,
  ) {
    final double chewPulse = (math.sin(rad * 6.0) + 1.0) * 0.5;
    final double feedTiltX = -chewPulse * 18.0;
    final double feedBobY = math.cos(rad * 6.0) * 11.0;
    final Offset cookieCenter = Offset(752.0 + feedTiltX, 548.0 + feedBobY);

    _paintSnackFeastAuraAndCheek(canvas, cookieCenter, chewPulse);
    _paintSnackCookieAndBites(canvas, cookieCenter, rad, chewPulse);
    _paintSnackCrumbsAndSparkles(canvas, cookieCenter, rad, shellColor);
  }

  static void _paintSnackFeastAuraAndCheek(
    Canvas canvas,
    Offset cookieCenter,
    double chewPulse,
  ) {
    final Rect auraRect = Rect.fromCircle(
      center: cookieCenter,
      radius: 136.0 + chewPulse * 12.0,
    );
    canvas.drawCircle(
      cookieCenter,
      136.0 + chewPulse * 12.0,
      _shader(
        RadialGradient(
          colors: <Color>[
            amber.withValues(alpha: 0.28 + 0.10 * chewPulse),
            cookieCrumbLight.withValues(alpha: 0.12),
            Colors.transparent,
          ],
        ).createShader(auraRect),
      ),
    );

    final Paint chompArcPaint = _stroke(
      cookieCrumbLight.withValues(alpha: 0.90),
      7.0,
      StrokeCap.round,
    );
    for (int ring = 0; ring < 2; ring++) {
      final double expand = ring * 18.0 + chewPulse * 8.0;
      canvas.drawArc(
        Rect.fromCenter(
          center: Offset(486.0 - expand, 574.0),
          width: 32.0,
          height: 52.0 + ring * 12.0,
        ),
        math.pi * 0.68,
        math.pi * 0.64,
        false,
        chompArcPaint,
      );
    }
  }

  static void _paintSnackCookieAndBites(
    Canvas canvas,
    Offset cookieCenter,
    double rad,
    double chewPulse,
  ) {
    const double outerR = 112.0;
    const double innerR = 94.0;
    final double biteDepth = 6.0 * chewPulse;
    final int biteStage = ((rad / (math.pi * 2.0) * 3.0).floor() % 3) + 1;

    final Path biteCutout = _sharedPath
      ..reset()
      ..addOval(
        Rect.fromCircle(
          center: Offset(
            cookieCenter.dx - 86.0 + biteDepth,
            cookieCenter.dy - 22.0,
          ),
          radius: 50.0,
        ),
      )
      ..addOval(
        Rect.fromCircle(
          center: Offset(
            cookieCenter.dx - 80.0 + biteDepth,
            cookieCenter.dy + 28.0,
          ),
          radius: 46.0,
        ),
      );
    if (biteStage >= 2) {
      biteCutout.addOval(
        Rect.fromCircle(
          center: Offset(
            cookieCenter.dx - 64.0 + biteDepth,
            cookieCenter.dy + 2.0,
          ),
          radius: 42.0,
        ),
      );
    }
    if (biteStage >= 3) {
      biteCutout.addOval(
        Rect.fromCircle(
          center: Offset(
            cookieCenter.dx - 52.0 + biteDepth,
            cookieCenter.dy - 36.0,
          ),
          radius: 36.0,
        ),
      );
    }

    _auxPath
      ..reset()
      ..addOval(Rect.fromCircle(center: cookieCenter, radius: outerR));
    final Path outerCookie = Path.combine(
      PathOperation.difference,
      _auxPath,
      biteCutout,
    );
    _auxPath
      ..reset()
      ..addOval(Rect.fromCircle(center: cookieCenter, radius: innerR));
    final Path innerCookie = Path.combine(
      PathOperation.difference,
      _auxPath,
      biteCutout,
    );

    canvas.save();
    canvas.translate(0.0, 9.0);
    canvas.drawPath(
      outerCookie,
      _fill(Colors.black.withValues(alpha: 0.28)),
    );
    canvas.restore();
    canvas.drawPath(outerCookie, _fill(cookieCrust));
    canvas.drawPath(innerCookie, _fill(cookieDough));
    canvas.drawPath(
      outerCookie,
      _stroke(cookieCrumbLight.withValues(alpha: 0.92), 5.5),
    );

    final Color chipGlintCol = cookieCrust.withValues(alpha: 0.65);
    for (final Offset chip in const <Offset>[
      Offset(-12.0, -52.0),
      Offset(34.0, -48.0),
      Offset(66.0, -14.0),
      Offset(8.0, -10.0),
      Offset(44.0, 12.0),
      Offset(-16.0, 36.0),
      Offset(22.0, 52.0),
      Offset(62.0, 38.0),
    ]) {
      final Offset chipCenter = cookieCenter + chip;
      canvas.drawCircle(chipCenter, 13.5, _fill(cookieChip));
      canvas.drawCircle(
        chipCenter + const Offset(-3.5, -3.5),
        3.8,
        _fill(chipGlintCol),
      );
    }
  }

  static void _paintSnackCrumbsAndSparkles(
    Canvas canvas,
    Offset cookieCenter,
    double rad,
    FerrisShellColorVariant shellColor,
  ) {
    for (int c = 0; c < 8; c++) {
      final double t = ((rad * 2.1 + c * 0.125) % 1.0);
      final double startX = cookieCenter.dx - 74.0;
      final double targetX = 602.0;
      final double crumbX =
          startX + (targetX - startX) * t + (c.isEven ? -5.0 : 5.0);
      final double crumbY = (cookieCenter.dy - 4.0) +
          (576.0 - cookieCenter.dy) * t -
          math.sin(t * math.pi) * (34.0 + (c % 3) * 8.0) +
          (c % 3 - 1) * 10.0;
      canvas.drawCircle(
        Offset(crumbX, crumbY),
        (c % 2 == 0) ? 9.5 : 7.0,
        _fill(
          (c % 3 == 0)
              ? cookieChip
              : (c.isEven ? cookieCrumbLight : cookieDough),
        ),
      );
    }

    final Offset feastHeartCenter = Offset(
      598.0 + math.sin(rad * 2.4) * 18.0,
      158.0 + math.cos(rad * 3.0) * 12.0,
    );
    const double hs = 22.0;
    final Path feastHeart = _sharedPath
      ..reset()
      ..moveTo(feastHeartCenter.dx, feastHeartCenter.dy + hs * 0.68)
      ..cubicTo(
        feastHeartCenter.dx - hs * 1.22,
        feastHeartCenter.dy - hs * 0.08,
        feastHeartCenter.dx - hs * 0.62,
        feastHeartCenter.dy - hs * 1.08,
        feastHeartCenter.dx,
        feastHeartCenter.dy - hs * 0.34,
      )
      ..cubicTo(
        feastHeartCenter.dx + hs * 0.62,
        feastHeartCenter.dy - hs * 1.08,
        feastHeartCenter.dx + hs * 1.22,
        feastHeartCenter.dy - hs * 0.08,
        feastHeartCenter.dx,
        feastHeartCenter.dy + hs * 0.68,
      )
      ..close();
    canvas.drawPath(feastHeart, _fill(shellColor.blushColor));

    drawFourPointStar(
      canvas,
      Offset(340.0, 250.0 + math.sin(rad * 3.0) * 14.0),
      22.0,
      amber,
    );
    drawFourPointStar(
      canvas,
      Offset(880.0, 220.0 + math.cos(rad * 3.0) * 14.0),
      24.0,
      amber,
    );
    drawFourPointStar(
      canvas,
      Offset(835.0, 415.0 + math.sin(rad * 4.0) * 8.0),
      18.0,
      cookieCrumbLight,
    );
  }

  /// Paints the Cozy Nap pose: breathing sleep bubble, crescent moon, and Zzzs.
  static void paintNapPose(Canvas canvas, double rad) {
    const double twoPi = 2.0 * math.pi;
    final double breath = 0.5 + 0.5 * math.sin(rad);
    final double bubbleR = 20.0 + 10.0 * breath;
    final Offset bubbleCenter = Offset(
      636.0 + bubbleR * 0.45,
      568.0 - bubbleR * 0.35,
    );
    canvas.drawCircle(
      bubbleCenter,
      bubbleR,
      _fill(sleepBubbleCyan.withValues(alpha: 0.34)),
    );
    canvas.drawCircle(
      bubbleCenter,
      bubbleR,
      _stroke(Colors.white.withValues(alpha: 0.85), 3.4),
    );
    canvas.drawOval(
      Rect.fromCenter(
        center: Offset(
          bubbleCenter.dx - bubbleR * 0.34,
          bubbleCenter.dy - bubbleR * 0.34,
        ),
        width: bubbleR * 0.42,
        height: bubbleR * 0.26,
      ),
      _fill(Colors.white.withValues(alpha: 0.82)),
    );

    final Offset moonCenter = Offset(885.0, 145.0 + math.sin(rad) * 10.0);
    canvas.drawCircle(
      moonCenter,
      68.0,
      _shader(
        RadialGradient(
          colors: <Color>[
            moonGold.withValues(alpha: 0.36),
            Colors.transparent,
          ],
        ).createShader(Rect.fromCircle(center: moonCenter, radius: 68.0)),
      ),
    );
    _sharedPath
      ..reset()
      ..addOval(Rect.fromCircle(center: moonCenter, radius: 44.0));
    _auxPath
      ..reset()
      ..addOval(
        Rect.fromCircle(
          center: Offset(moonCenter.dx + 18.0, moonCenter.dy - 12.0),
          radius: 36.0,
        ),
      );
    final Path crescentMoon = Path.combine(
      PathOperation.difference,
      _sharedPath,
      _auxPath,
    );
    canvas.drawPath(crescentMoon, _fill(moonGold));
    drawFourPointStar(
        canvas, const Offset(335.0, 175.0), 14.0 + 4.0 * breath, moonGold);
    drawFourPointStar(canvas, const Offset(955.0, 215.0),
        12.0 + 3.0 * (1.0 - breath), moonGold);

    for (int i = 0; i < 3; i++) {
      final double rise = ((rad / twoPi + i * 0.33) % 1.0);
      final Offset zPos = Offset(
        715.0 + i * 54.0 + math.sin(rad * 2.0 + i) * 12.0,
        295.0 - rise * 148.0,
      );
      final double sz = 22.0 + i * 8.5;
      final Path zPath = _sharedPath
        ..reset()
        ..moveTo(zPos.dx - sz * 0.5, zPos.dy - sz * 0.5)
        ..lineTo(zPos.dx + sz * 0.5, zPos.dy - sz * 0.5)
        ..lineTo(zPos.dx - sz * 0.5, zPos.dy + sz * 0.5)
        ..lineTo(zPos.dx + sz * 0.5, zPos.dy + sz * 0.5);
      final double alpha = (1.0 - rise * 0.35).clamp(0.35, 1.0);
      canvas.drawPath(
        zPath,
        _stroke(
          zzzOutline.withValues(alpha: alpha * 0.55),
          12.0,
          StrokeCap.round,
          StrokeJoin.round,
        ),
      );
      canvas.drawPath(
        zPath,
        _stroke(
          zzzCream.withValues(alpha: alpha),
          7.5,
          StrokeCap.round,
          StrokeJoin.round,
        ),
      );
    }
  }

  /// Paints the Rave foreground pose: floating neon musical eighth notes.
  static void paintRaveForegroundPose(Canvas canvas, double rad) {
    const List<({Offset pos, Color color})> notes =
        <({Offset pos, Color color})>[
      (pos: Offset(255.0, 295.0), color: aqua),
      (pos: Offset(945.0, 280.0), color: magenta),
      (pos: Offset(315.0, 175.0), color: amber),
      (pos: Offset(885.0, 170.0), color: seaGlass),
    ];
    for (int i = 0; i < notes.length; i++) {
      final Offset n = Offset(
        notes[i].pos.dx + math.cos(rad * 3.0 + i) * 12.0,
        notes[i].pos.dy + math.sin(rad * 4.0 + i * 1.4) * 16.0,
      );
      canvas.drawOval(
        Rect.fromCenter(center: n, width: 28.0, height: 20.0),
        _fill(notes[i].color),
      );
      final Paint stemPaint = _stroke(notes[i].color, 6.5, StrokeCap.round);
      canvas.drawLine(Offset(n.dx + 11.0, n.dy),
          Offset(n.dx + 11.0, n.dy - 44.0), stemPaint);
      canvas.drawLine(Offset(n.dx + 11.0, n.dy - 44.0),
          Offset(n.dx + 30.0, n.dy - 32.0), stemPaint);
    }
  }

  /// Paints the Laser Zoomies pose: speed streaks, laser beam, and reticle dot.
  static void paintZoomiesPose(Canvas canvas, double rad) {
    const List<Color> streakColors = <Color>[coral, amber, aqua, coral];
    for (int i = 0; i < 4; i++) {
      final double y = 330.0 + i * 76.0;
      final double xShift = math.sin(rad * 6.0 + i) * 75.0;
      final Paint streakPaint = _stroke(
        streakColors[i].withValues(alpha: 0.78),
        8.0,
        StrokeCap.round,
      );
      canvas.drawLine(
          Offset(135.0 + xShift, y), Offset(275.0 + xShift, y), streakPaint);
      canvas.drawLine(Offset(925.0 - xShift * 0.7, y + 18.0),
          Offset(1035.0 - xShift * 0.7, y + 18.0), streakPaint);
    }

    final Offset laserDot = Offset(
      600.0 + math.sin(rad * 5.0) * 235.0,
      684.0 + math.cos(rad * 3.0) * 20.0,
    );
    canvas.drawLine(
      const Offset(865.0, 95.0),
      laserDot,
      _stroke(laserRed.withValues(alpha: 0.42), 4.5, StrokeCap.round),
    );
    canvas.drawOval(
      Rect.fromCenter(center: laserDot, width: 78.0, height: 34.0),
      _fill(laserRed.withValues(alpha: 0.34)),
    );
    canvas.drawOval(
      Rect.fromCenter(center: laserDot, width: 52.0, height: 22.0),
      _stroke(Colors.white.withValues(alpha: 0.78), 3.2),
    );
    canvas.drawCircle(laserDot, 15.0, _fill(laserRed));
    canvas.drawCircle(laserDot, 6.5, _fill(Colors.white));
  }
}
