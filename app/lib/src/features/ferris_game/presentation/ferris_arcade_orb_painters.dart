import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../models/ferris_game_models.dart';

/// Pure painters for 60 FPS Tidepool Shell Catcher arcade falling orbs.
class ArcadeOrbPainters {
  const ArcadeOrbPainters._();

  static const double pearlOuterRadius = 20.0;
  static const double pearlInnerRadius = 13.5;
  static const double pearlHighlightRadius = 3.8;
  static const Offset pearlHighlightOffset = Offset(-4.2, -4.5);
  static const Color pearlAuraColor = Color(0xFF38BDF8);
  static const Color pearlBaseColor = Color(0xFF0284C7);
  static const Color pearlMidColor = Color(0xFF7DD3FC);

  static const double scallopAuraRadius = 22.0;
  static const double scallopShaderRadius = 16.0;
  static const double scallopPearlRadius = 4.2;
  static const Color scallopAuraColor = Color(0xFFF59E0B);
  static const Color scallopTopColor = Color(0xFFFDE68A);
  static const Color scallopMidColor = Color(0xFFF59E0B);
  static const Color scallopBottomColor = Color(0xFFB45309);
  static const Color scallopRibColor = Color(0xFFFEF3C7);
  static const Color scallopPearlColor = Color(0xFFFFFBEB);

  static const double starfishAuraRadius = 24.0;
  static const double starfishOuterRadius = 16.5;
  static const double starfishInnerRadius = 7.2;
  static const double starfishCenterRadius = 4.0;
  static const Color starfishAuraColor = Color(0xFFFF6B35);
  static const Color starfishBodyColor = Color(0xFFFF6B35);
  static const Color starfishStrokeColor = Color(0xFFFDE68A);
  static const Color starfishCenterColor = Color(0xFFFEF3C7);

  static const double urchinAuraRadius = 22.0;
  static const double urchinBodyRadius = 11.5;
  static const double urchinSpineInnerRadius = 8.0;
  static const double urchinSpineOuterRadius = 19.5;
  static const Color urchinAuraColor = Color(0xFFF43F5E);
  static const Color urchinSpineColor = Color(0xFFFB7185);
  static const Color urchinBodyFill = Color(0xFF4C0519);
  static const Color urchinBodyStroke = Color(0xFFF43F5E);
  static const Color urchinEyeColor = Color(0xFFFDA4AF);

  static const double whirlpoolAuraRadius = 24.0;
  static const double whirlpoolBodyRadius = 13.0;
  static const double whirlpoolEyeRadius = 3.0;
  static const Color whirlpoolAuraColor = Color(0xFF2DD4BF);
  static const Color whirlpoolLightColor = Color(0xFFCCFBF1);
  static const Color whirlpoolMidColor = Color(0xFF14B8A6);
  static const Color whirlpoolDeepColor = Color(0xFF0F766E);
  static const Color whirlpoolSpiralColor = Color(0xFFE6FFFA);

  static const double freezeAuraRadius = 24.0;
  static const double freezeBodyRadius = 13.0;
  static const Color freezeAuraColor = Color(0xFF60A5FA);
  static const Color freezeLightColor = Color(0xFFEFF6FF);
  static const Color freezeMidColor = Color(0xFF93C5FD);
  static const Color freezeDeepColor = Color(0xFF2563EB);

  static const double aegisAuraRadius = 24.0;
  static const double aegisBodyRadius = 14.0;
  static const double aegisHighlightRadius = 3.2;
  static const Offset aegisHighlightOffset = Offset(-4.5, -4.5);
  static const Color aegisAuraColor = Color(0xFF38BDF8);
  static const Color aegisLightColor = Color(0xFFF0F9FF);
  static const Color aegisMidColor = Color(0xFF7DD3FC);
  static const Color aegisDeepColor = Color(0xFF0284C7);
  static const Color aegisRingColor = Color(0xFFBAE6FD);

  static final Paint _sharedStrokePaint = Paint()
    ..style = PaintingStyle.stroke
    ..strokeJoin = StrokeJoin.round;

  static final Paint _sharedFillPaint = Paint()..style = PaintingStyle.fill;
  static final Paint _sharedShaderPaint = Paint()..style = PaintingStyle.fill;
  static final Path _sharedPath = Path();

  static Paint _stroke(
    Color color,
    double width, [
    StrokeCap cap = StrokeCap.round,
  ]) {
    _sharedStrokePaint
      ..shader = null
      ..maskFilter = null
      ..strokeWidth = width
      ..strokeCap = cap
      ..color = color;
    return _sharedStrokePaint;
  }

  static Paint _fill(Color color) {
    _sharedFillPaint
      ..shader = null
      ..maskFilter = null
      ..color = color;
    return _sharedFillPaint;
  }

  static Paint _shader(Shader shader) {
    _sharedShaderPaint
      ..maskFilter = null
      ..shader = shader;
    return _sharedShaderPaint;
  }

  /// Dispatches painting for any [FallingOrbKind].
  static void paintOrb(
    Canvas canvas,
    Offset center,
    FallingOrbKind kind,
    double subTickPhase,
  ) {
    switch (kind) {
      case FallingOrbKind.attentionOrb:
        paintLuminousPearl(canvas, center);
      case FallingOrbKind.goldenTensor:
        paintGoldenScallopShell(canvas, center);
      case FallingOrbKind.moeStar:
        paintCoralStarfish(canvas, center, subTickPhase);
      case FallingOrbKind.magnetWhirlpool:
        paintMagnetWhirlpool(canvas, center, subTickPhase);
      case FallingOrbKind.tidalSlowMo:
        paintTidalFreezeCrystal(canvas, center, subTickPhase);
      case FallingOrbKind.bubbleAegis:
        paintBubbleAegisOrb(canvas, center, subTickPhase);
      case FallingOrbKind.segfaultBomb:
        paintSpikySeaUrchinHazard(canvas, center, subTickPhase);
    }
  }

  /// Paints a glowing luminous tidepool pearl.
  static void paintLuminousPearl(Canvas canvas, Offset center) {
    canvas.drawCircle(
      center,
      pearlOuterRadius,
      _shader(
        RadialGradient(
          colors: <Color>[
            pearlAuraColor.withValues(alpha: 0.35),
            pearlAuraColor.withValues(alpha: 0.0),
          ],
        ).createShader(
            Rect.fromCircle(center: center, radius: pearlOuterRadius)),
      ),
    );
    canvas.drawCircle(
      center,
      pearlInnerRadius,
      _shader(
        const RadialGradient(
          center: Alignment(-0.3, -0.35),
          colors: <Color>[
            Colors.white,
            pearlMidColor,
            pearlBaseColor,
          ],
        ).createShader(
            Rect.fromCircle(center: center, radius: pearlInnerRadius)),
      ),
    );
    canvas.drawCircle(
      center + pearlHighlightOffset,
      pearlHighlightRadius,
      _fill(Colors.white.withValues(alpha: 0.92)),
    );
  }

  /// Paints a golden scallop shell with fan ribs and a pearl inside.
  static void paintGoldenScallopShell(Canvas canvas, Offset center) {
    canvas.drawCircle(
      center,
      scallopAuraRadius,
      _shader(
        RadialGradient(
          colors: <Color>[
            scallopAuraColor.withValues(alpha: 0.35),
            scallopAuraColor.withValues(alpha: 0.0),
          ],
        ).createShader(
            Rect.fromCircle(center: center, radius: scallopAuraRadius)),
      ),
    );
    final Path shell = _sharedPath
      ..reset()
      ..moveTo(center.dx, center.dy + 14.0)
      ..lineTo(center.dx - 16.0, center.dy - 2.0)
      ..quadraticBezierTo(
        center.dx,
        center.dy - 19.0,
        center.dx + 16.0,
        center.dy - 2.0,
      )
      ..close();
    canvas.drawPath(
      shell,
      _shader(
        const LinearGradient(
          begin: Alignment.topCenter,
          end: Alignment.bottomCenter,
          colors: <Color>[
            scallopTopColor,
            scallopMidColor,
            scallopBottomColor,
          ],
        ).createShader(
            Rect.fromCircle(center: center, radius: scallopShaderRadius)),
      ),
    );
    final Paint ribPaint = _stroke(
      scallopRibColor.withValues(alpha: 0.78),
      1.6,
      StrokeCap.round,
    );
    for (final double dx in const <double>[-8.0, 0.0, 8.0]) {
      canvas.drawLine(
        center + const Offset(0.0, 11.0),
        center + Offset(dx, -9.0),
        ribPaint,
      );
    }
    canvas.drawCircle(
      center + const Offset(0.0, 4.0),
      scallopPearlRadius,
      _fill(scallopPearlColor),
    );
  }

  /// Exact 5-fold symmetry spin angle so Coral Starfish loops seamlessly at phase wrap.
  static double coralStarfishSpinRadians(double subTickPhase) =>
      subTickPhase * (2.0 * math.pi / 5.0);

  /// Exact 6-fold symmetry spin angle so Tidal Freeze Crystal loops seamlessly at phase wrap.
  static double freezeCrystalSpinRadians(double subTickPhase) =>
      subTickPhase * (math.pi / 3.0);

  /// Paints a rotating coral starfish orb.
  static void paintCoralStarfish(
    Canvas canvas,
    Offset center,
    double subTickPhase,
  ) {
    canvas.drawCircle(
      center,
      starfishAuraRadius,
      _shader(
        RadialGradient(
          colors: <Color>[
            starfishAuraColor.withValues(alpha: 0.38),
            starfishAuraColor.withValues(alpha: 0.0),
          ],
        ).createShader(
            Rect.fromCircle(center: center, radius: starfishAuraRadius)),
      ),
    );
    final double spin = coralStarfishSpinRadians(subTickPhase);
    final Path star = _sharedPath..reset();
    for (int p = 0; p < 10; p++) {
      final double r = p.isEven ? starfishOuterRadius : starfishInnerRadius;
      final double a = -math.pi / 2 + p * (math.pi / 5) + spin;
      final Offset pt = Offset(
        center.dx + math.cos(a) * r,
        center.dy + math.sin(a) * r,
      );
      if (p == 0) {
        star.moveTo(pt.dx, pt.dy);
      } else {
        star.lineTo(pt.dx, pt.dy);
      }
    }
    star.close();
    canvas.drawPath(star, _fill(starfishBodyColor));
    canvas.drawPath(
      star,
      _stroke(starfishStrokeColor, 1.8),
    );
    canvas.drawCircle(center, starfishCenterRadius, _fill(starfishCenterColor));
  }

  /// Paints a spiky sea urchin hazard with animated protruding spines.
  static void paintSpikySeaUrchinHazard(
    Canvas canvas,
    Offset center,
    double subTickPhase,
  ) {
    canvas.drawCircle(
      center,
      urchinAuraRadius,
      _shader(
        RadialGradient(
          colors: <Color>[
            urchinAuraColor.withValues(alpha: 0.35),
            urchinAuraColor.withValues(alpha: 0.0),
          ],
        ).createShader(
            Rect.fromCircle(center: center, radius: urchinAuraRadius)),
      ),
    );
    final Paint spinePaint = _stroke(
      urchinSpineColor,
      2.6,
      StrokeCap.round,
    );
    for (int s = 0; s < 10; s++) {
      final double a = s * (math.pi / 5) + subTickPhase * math.pi;
      canvas.drawLine(
        center +
            Offset(math.cos(a) * urchinSpineInnerRadius,
                math.sin(a) * urchinSpineInnerRadius),
        center +
            Offset(math.cos(a) * urchinSpineOuterRadius,
                math.sin(a) * urchinSpineOuterRadius),
        spinePaint,
      );
    }
    canvas.drawCircle(center, urchinBodyRadius, _fill(urchinBodyFill));
    canvas.drawCircle(
      center,
      urchinBodyRadius,
      _stroke(urchinBodyStroke, 2.0),
    );
    canvas.drawCircle(
      center + const Offset(-3.0, -2.0),
      2.5,
      _fill(urchinEyeColor),
    );
    canvas.drawCircle(
      center + const Offset(3.5, -2.0),
      2.5,
      _fill(urchinEyeColor),
    );
  }

  /// Paints a swirling whirlpool vortex with inward spiral arms.
  static void paintMagnetWhirlpool(
    Canvas canvas,
    Offset center,
    double subTickPhase,
  ) {
    canvas.drawCircle(
      center,
      whirlpoolAuraRadius,
      _shader(
        RadialGradient(
          colors: <Color>[
            whirlpoolAuraColor.withValues(alpha: 0.35),
            whirlpoolAuraColor.withValues(alpha: 0.0),
          ],
        ).createShader(
            Rect.fromCircle(center: center, radius: whirlpoolAuraRadius)),
      ),
    );
    canvas.drawCircle(
      center,
      whirlpoolBodyRadius,
      _shader(
        const RadialGradient(
          center: Alignment(-0.25, -0.25),
          colors: <Color>[
            whirlpoolLightColor,
            whirlpoolMidColor,
            whirlpoolDeepColor,
          ],
        ).createShader(
            Rect.fromCircle(center: center, radius: whirlpoolBodyRadius)),
      ),
    );
    final Paint spiralPaint = _stroke(
      whirlpoolSpiralColor,
      2.0,
      StrokeCap.round,
    );
    for (int arm = 0; arm < 3; arm++) {
      final double startAngle =
          arm * (2 * math.pi / 3) + subTickPhase * 2 * math.pi;
      final Path spiral = _sharedPath..reset();
      for (int step = 0; step <= 8; step++) {
        final double t = step / 8.0;
        final double r = 3.0 + t * 9.5;
        final double a = startAngle + t * 1.6;
        final double px = center.dx + math.cos(a) * r;
        final double py = center.dy + math.sin(a) * r;
        if (step == 0) {
          spiral.moveTo(px, py);
        } else {
          spiral.lineTo(px, py);
        }
      }
      canvas.drawPath(spiral, spiralPaint);
    }
    canvas.drawCircle(
      center,
      whirlpoolEyeRadius,
      _fill(Colors.white),
    );
  }

  /// Paints a crystalline ice snowflake orb that slows down time.
  static void paintTidalFreezeCrystal(
    Canvas canvas,
    Offset center,
    double subTickPhase,
  ) {
    canvas.drawCircle(
      center,
      freezeAuraRadius,
      _shader(
        RadialGradient(
          colors: <Color>[
            freezeAuraColor.withValues(alpha: 0.35),
            freezeAuraColor.withValues(alpha: 0.0),
          ],
        ).createShader(
            Rect.fromCircle(center: center, radius: freezeAuraRadius)),
      ),
    );
    canvas.drawCircle(
      center,
      freezeBodyRadius,
      _shader(
        const RadialGradient(
          center: Alignment(-0.2, -0.3),
          colors: <Color>[
            freezeLightColor,
            freezeMidColor,
            freezeDeepColor,
          ],
        ).createShader(
            Rect.fromCircle(center: center, radius: freezeBodyRadius)),
      ),
    );
    final Paint crystalPaint = _stroke(
      Colors.white,
      1.8,
      StrokeCap.round,
    );
    final double spin = freezeCrystalSpinRadians(subTickPhase);
    for (int i = 0; i < 6; i++) {
      final double angle = i * (math.pi / 3) + spin;
      final double cosA = math.cos(angle);
      final double sinA = math.sin(angle);
      final Offset tip = center + Offset(cosA * 10.5, sinA * 10.5);
      canvas.drawLine(center, tip, crystalPaint);
      final Offset branchStart = center + Offset(cosA * 6.5, sinA * 6.5);
      final double leftBranchA = angle - 0.65;
      final double rightBranchA = angle + 0.65;
      canvas.drawLine(
        branchStart,
        branchStart +
            Offset(math.cos(leftBranchA) * 3.5, math.sin(leftBranchA) * 3.5),
        crystalPaint,
      );
      canvas.drawLine(
        branchStart,
        branchStart +
            Offset(math.cos(rightBranchA) * 3.5, math.sin(rightBranchA) * 3.5),
        crystalPaint,
      );
    }
  }

  /// Paints a protective bubble aegis sphere with crest emblem.
  static void paintBubbleAegisOrb(
    Canvas canvas,
    Offset center,
    double subTickPhase,
  ) {
    canvas.drawCircle(
      center,
      aegisAuraRadius,
      _shader(
        RadialGradient(
          colors: <Color>[
            aegisAuraColor.withValues(alpha: 0.35),
            aegisAuraColor.withValues(alpha: 0.0),
          ],
        ).createShader(
            Rect.fromCircle(center: center, radius: aegisAuraRadius)),
      ),
    );
    canvas.drawCircle(
      center,
      aegisBodyRadius,
      _shader(
        const RadialGradient(
          center: Alignment(-0.3, -0.35),
          colors: <Color>[
            aegisLightColor,
            aegisMidColor,
            aegisDeepColor,
          ],
        ).createShader(
            Rect.fromCircle(center: center, radius: aegisBodyRadius)),
      ),
    );
    canvas.drawCircle(
      center,
      aegisBodyRadius,
      _stroke(aegisRingColor, 1.6),
    );
    final Path crest = _sharedPath
      ..reset()
      ..moveTo(center.dx - 6.0, center.dy - 6.0)
      ..lineTo(center.dx + 6.0, center.dy - 6.0)
      ..lineTo(center.dx + 6.0, center.dy)
      ..quadraticBezierTo(
        center.dx,
        center.dy + 8.0,
        center.dx,
        center.dy + 8.0,
      )
      ..quadraticBezierTo(
        center.dx,
        center.dy + 8.0,
        center.dx - 6.0,
        center.dy,
      )
      ..close();
    canvas.drawPath(
      crest,
      _fill(Colors.white.withValues(alpha: 0.92)),
    );
    canvas.drawCircle(
      center + aegisHighlightOffset,
      aegisHighlightRadius,
      _fill(Colors.white.withValues(alpha: 0.95)),
    );
  }
}
