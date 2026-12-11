import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../models/ferris_game_models.dart';

/// Pure zero-allocation painters for 60 FPS Tide Dash & Parry environmental,
/// telegraph, homing bolt, dash trail, mini-boss, and particle effects.
class ArcadeEffectsPainter {
  const ArcadeEffectsPainter._();

  static const int ambientBubbleCount = 12;
  static const int feverGlintCount = 8;
  static const int slowMoFlakeCount = 6;

  static const double floorShadowRadiusY = 6.0;
  static const double floorShadowScale = 1.5;

  static const double burstLifetimeSec = 0.65;
  static const double burstFloatDistanceRatio = 0.10;
  static const double burstBaseRadius = 14.0;
  static const double burstExpandRadius = 26.0;
  static const double burstStrokeWidth = 2.6;
  static const double burstStrokeAlpha = 0.85;
  static const int burstSparkleCount = 6;
  static const double burstLabelFontSize = 14.0;
  static const double burstLabelLift = 18.0;
  static const double burstLabelShadowBlur = 4.0;

  static const Color feverGold = Color(0xFFFDE047);
  static const Color feverCyan = Color(0xFF38BDF8);
  static const Color magnetTeal = Color(0xFF2DD4BF);
  static const Color freezeAzure = Color(0xFF60A5FA);
  static const Color aegisSky = Color(0xFF38BDF8);
  static const Color dangerCrimson = Color(0xFFF43F5E);
  static const Color floraLeftCoral = Color(0xFF2DD4BF);
  static const Color floraRightCoral = Color(0xFFF43F5E);
  static const Color floorShadowDarkColor = Color(0xFF0A050B);

  static final Paint _sharedStrokePaint = Paint()
    ..style = PaintingStyle.stroke
    ..strokeJoin = StrokeJoin.round;

  static final Paint _sharedFillPaint = Paint()..style = PaintingStyle.fill;
  static final Paint _sharedShaderPaint = Paint()..style = PaintingStyle.fill;
  static final Path _sharedPath = Path();
  static final TextPainter _sharedTextPainter = TextPainter(
    textDirection: TextDirection.ltr,
  );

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

  /// Seamless repeating cycle progress in [0.0, 1.0) for ambient seabed bubbles.
  static double ambientBubbleProgress(int index, double subTickPhase) {
    final double cycles = (1 + (index % 2)).toDouble();
    return (subTickPhase * cycles + index * 0.15) % 1.0;
  }

  /// Seamless repeating cycle progress in [0.0, 1.0) for Fever starlight glints.
  static double feverGlintProgress(int index, double subTickPhase) =>
      (subTickPhase * 2.0 + index * 0.17) % 1.0;

  /// Seamless repeating cycle progress in [0.0, 1.0) for Slow-Mo frost flakes.
  static double slowMoFlakeProgress(int index, double subTickPhase) =>
      (subTickPhase + index * 0.19) % 1.0;

  /// Paints floating ambient seabed bubbles drifting upward.
  static void paintAmbientBubbles(
    Canvas canvas,
    Size size,
    double subTickPhase,
  ) {
    for (int i = 0; i < ambientBubbleCount; i++) {
      final double xRatio =
          (0.07 + (i * 0.083) + math.sin(i * 1.7) * 0.025) % 0.94;
      final double yProgress = ambientBubbleProgress(i, subTickPhase);
      final double fade = math.sin(yProgress * math.pi).clamp(0.0, 1.0);
      final double y = size.height * (0.90 - yProgress * 0.82);
      final double x =
          size.width * xRatio + math.sin(subTickPhase * 2 * math.pi + i) * 6.0;
      final double radius = 2.8 + (i % 3) * 1.4;
      final Offset bubblePos = Offset(x, y);
      canvas.drawCircle(
        bubblePos,
        radius,
        _stroke(
          feverCyan.withValues(alpha: 0.22 * fade),
          1.2,
        ),
      );
      canvas.drawCircle(
        bubblePos + Offset(-radius * 0.35, -radius * 0.35),
        radius * 0.3,
        _fill(
          Colors.white.withValues(alpha: 0.45 * fade),
        ),
      );
    }
  }

  /// Paints golden pulsing border edge aura when Tide Fever (1.5×) is active.
  static void paintFeverEdgeAura(
    Canvas canvas,
    Size size,
    double subTickPhase,
  ) {
    final double pulse = 0.55 + 0.45 * math.sin(subTickPhase * 4.0 * math.pi);
    final Rect outer = Offset.zero & size;
    canvas.drawRect(
      outer.deflate(2.0),
      _stroke(feverGold.withValues(alpha: 0.38 * pulse), 4.0),
    );
    canvas.drawRect(
      outer.deflate(6.0),
      _stroke(feverCyan.withValues(alpha: 0.20 * pulse), 2.0),
    );
  }

  /// Paints 0.6s top-lane shimmer beams and pulsing `!` badges before fast hazards drop.
  static void paintHazardTelegraphs(
    Canvas canvas,
    Size size,
    List<HazardTelegraph> telegraphs,
    double subTickPhase,
  ) {
    for (final HazardTelegraph telegraph in telegraphs) {
      final double laneX = telegraph.laneX * size.width;
      final double p = telegraph.progress;
      final double flash =
          0.55 + 0.45 * math.sin(subTickPhase * 10.0 * math.pi + telegraph.id);
      final double beamWidth = 22.0 + (1.0 - p) * 14.0;
      final Rect beamRect = Rect.fromLTWH(
        laneX - beamWidth * 0.5,
        0.0,
        beamWidth,
        size.height * (0.28 + p * 0.24),
      );
      canvas.drawRect(
        beamRect,
        _shader(
          LinearGradient(
            begin: Alignment.topCenter,
            end: Alignment.bottomCenter,
            colors: <Color>[
              dangerCrimson.withValues(alpha: 0.34 * flash),
              dangerCrimson.withValues(alpha: 0.10 * flash),
              Colors.transparent,
            ],
          ).createShader(beamRect),
        ),
      );

      final Offset badgeCenter = Offset(laneX, 20.0 + p * 8.0);
      final double badgeRadius = 11.0 + (1.0 - p) * 2.5;
      canvas.drawCircle(
        badgeCenter,
        badgeRadius,
        _fill(const Color(0xFF4C0519).withValues(alpha: 0.88)),
      );
      canvas.drawCircle(
        badgeCenter,
        badgeRadius,
        _stroke(dangerCrimson.withValues(alpha: 0.92 * flash), 2.0),
      );
      final TextPainter tp = _sharedTextPainter
        ..text = TextSpan(
          text: '!',
          style: TextStyle(
            color: Colors.white.withValues(alpha: 0.95),
            fontSize: 13.0,
            fontWeight: FontWeight.w900,
          ),
        )
        ..layout();
      tp.paint(
        canvas,
        badgeCenter - Offset(tp.width * 0.5, tp.height * 0.5),
      );
    }
  }

  /// Paints luminous cyan bubble trails behind Ferris during Tidal Dash.
  static void paintDashTrailGhosts(
    Canvas canvas,
    Size size,
    List<DashTrailGhost> ghosts,
    double elapsedSec,
    double lifetimeSec,
  ) {
    for (final DashTrailGhost ghost in ghosts) {
      final double age =
          (elapsedSec - ghost.createdAtSec).clamp(0.0, lifetimeSec);
      final double t =
          lifetimeSec > 0.0 ? (age / lifetimeSec).clamp(0.0, 1.0) : 1.0;
      final double alpha = (1.0 - t).clamp(0.0, 1.0);
      final Offset center = Offset(
        ghost.normalizedX * size.width,
        ghost.normalizedY * size.height,
      );
      final double radius = 24.0 * (1.0 - t * 0.45);
      canvas.drawOval(
        Rect.fromCenter(
          center: center,
          width: radius * 1.9,
          height: radius * 1.15,
        ),
        _fill(feverCyan.withValues(alpha: 0.22 * alpha)),
      );
      canvas.drawCircle(
        center + Offset(-ghost.direction * 14.0 * t, -6.0 * t),
        4.5 * alpha,
        _stroke(Colors.white.withValues(alpha: 0.72 * alpha), 1.4),
      );
      canvas.drawCircle(
        center + Offset(-ghost.direction * 22.0 * t, 7.0 * t),
        3.2 * alpha,
        _fill(magnetTeal.withValues(alpha: 0.65 * alpha)),
      );
    }
  }

  /// Paints parried urchins streaking upward as Golden Homing Bolts.
  static void paintHomingBolts(
    Canvas canvas,
    Size size,
    List<ParryHomingBolt> bolts,
    double subTickPhase,
  ) {
    for (final ParryHomingBolt bolt in bolts) {
      final Offset pos = Offset(bolt.x * size.width, bolt.y * size.height);
      final Offset tailEnd = pos + Offset(-bolt.vx * 18.0, 28.0);
      canvas.drawLine(
        pos,
        tailEnd,
        _stroke(feverGold.withValues(alpha: 0.55), 5.0),
      );
      canvas.drawLine(
        pos,
        tailEnd,
        _stroke(Colors.white.withValues(alpha: 0.85), 2.0),
      );
      canvas.drawCircle(
        pos,
        15.0,
        _shader(
          RadialGradient(
            colors: <Color>[
              feverGold.withValues(alpha: 0.65),
              feverGold.withValues(alpha: 0.0),
            ],
          ).createShader(Rect.fromCircle(center: pos, radius: 15.0)),
        ),
      );
      paintStarlightDiamond(
        canvas,
        pos,
        10.5 + 1.5 * math.sin(subTickPhase * 8.0 * math.pi),
        feverGold,
      );
    }
  }

  /// Paints the Every-5th-Wave Abyssal Urchin King mini-boss and its HP bar.
  static void paintAbyssalUrchinBoss(
    Canvas canvas,
    Size size,
    ArcadeMiniBoss boss,
    double subTickPhase,
  ) {
    final Offset center = Offset(boss.x * size.width, boss.y * size.height);
    final bool isFlashing = boss.hitFlashSec > 0.0;
    final double bodyR = 26.0;

    // Crimson aura
    canvas.drawCircle(
      center,
      42.0,
      _shader(
        RadialGradient(
          colors: <Color>[
            (isFlashing ? feverGold : dangerCrimson).withValues(alpha: 0.36),
            Colors.transparent,
          ],
        ).createShader(Rect.fromCircle(center: center, radius: 42.0)),
      ),
    );

    // 12 rotating crown spines
    final Paint spinePaint = _stroke(
      isFlashing ? Colors.white : const Color(0xFFFB7185),
      3.4,
    );
    for (int s = 0; s < 12; s++) {
      final double a = s * (math.pi / 6.0) + subTickPhase * math.pi;
      canvas.drawLine(
        center +
            Offset(math.cos(a) * (bodyR - 4.0), math.sin(a) * (bodyR - 4.0)),
        center +
            Offset(math.cos(a) * (bodyR + 13.0), math.sin(a) * (bodyR + 13.0)),
        spinePaint,
      );
    }

    // Core shell
    canvas.drawCircle(
      center,
      bodyR,
      _fill(isFlashing ? feverGold : const Color(0xFF4C0519)),
    );
    canvas.drawCircle(
      center,
      bodyR,
      _stroke(isFlashing ? Colors.white : dangerCrimson, 2.8),
    );

    // Golden king crown perched above boss
    final Path crown = _sharedPath
      ..reset()
      ..moveTo(center.dx - 13.0, center.dy - bodyR + 2.0)
      ..lineTo(center.dx - 15.0, center.dy - bodyR - 10.0)
      ..lineTo(center.dx - 6.0, center.dy - bodyR - 4.0)
      ..lineTo(center.dx, center.dy - bodyR - 13.0)
      ..lineTo(center.dx + 6.0, center.dy - bodyR - 4.0)
      ..lineTo(center.dx + 15.0, center.dy - bodyR - 10.0)
      ..lineTo(center.dx + 13.0, center.dy - bodyR + 2.0)
      ..close();
    canvas.drawPath(crown, _fill(feverGold));

    // Glowing angry eyes
    canvas.drawCircle(
      center + const Offset(-8.0, -3.0),
      4.0,
      _fill(isFlashing ? Colors.white : feverGold),
    );
    canvas.drawCircle(
      center + const Offset(8.0, -3.0),
      4.0,
      _fill(isFlashing ? Colors.white : feverGold),
    );
    canvas.drawCircle(
      center + const Offset(-8.0, -3.0),
      1.8,
      _fill(const Color(0xFF4C0519)),
    );
    canvas.drawCircle(
      center + const Offset(8.0, -3.0),
      1.8,
      _fill(const Color(0xFF4C0519)),
    );

    // Compact HP bar beneath boss
    const double barW = 76.0;
    const double barH = 7.0;
    final Rect trackRect = Rect.fromCenter(
      center: center + Offset(0.0, bodyR + 14.0),
      width: barW,
      height: barH,
    );
    canvas.drawRRect(
      RRect.fromRectAndRadius(trackRect, const Radius.circular(4.0)),
      _fill(const Color(0xCC12080A)),
    );
    final Rect fillRect = Rect.fromLTWH(
      trackRect.left,
      trackRect.top,
      barW * boss.hpFraction,
      barH,
    );
    canvas.drawRRect(
      RRect.fromRectAndRadius(fillRect, const Radius.circular(4.0)),
      _fill(isFlashing ? feverGold : dangerCrimson),
    );
    canvas.drawRRect(
      RRect.fromRectAndRadius(trackRect, const Radius.circular(4.0)),
      _stroke(feverGold.withValues(alpha: 0.72), 1.2),
    );
  }

  /// Paints starlight glints across the arena during Fever mode.
  static void paintFeverStarlightGlints(
    Canvas canvas,
    Size size,
    double subTickPhase,
  ) {
    for (int i = 0; i < feverGlintCount; i++) {
      final double xRatio = 0.10 + (i * 0.115);
      final double yProgress = feverGlintProgress(i, subTickPhase);
      final Offset pos = Offset(
        size.width * xRatio + math.sin(subTickPhase * 2 * math.pi + i) * 12.0,
        size.height * (0.85 - yProgress * 0.72),
      );
      final double r = 4.2 + (i.isEven ? 1.8 : 0.0);
      final Color starColor = i.isEven ? feverGold : feverCyan;
      final double alpha = math.sin(yProgress * math.pi).clamp(0.0, 1.0) * 0.75;
      paintStarlightDiamond(canvas, pos, r, starColor.withValues(alpha: alpha));
    }
  }

  /// Paints an individual 4-pointed starlight diamond glint.
  static void paintStarlightDiamond(
    Canvas canvas,
    Offset center,
    double radius,
    Color color,
  ) {
    final Path star = _sharedPath
      ..reset()
      ..moveTo(center.dx, center.dy - radius)
      ..quadraticBezierTo(
        center.dx,
        center.dy,
        center.dx + radius * 0.35,
        center.dy,
      )
      ..quadraticBezierTo(
        center.dx,
        center.dy,
        center.dx,
        center.dy + radius,
      )
      ..quadraticBezierTo(
        center.dx,
        center.dy,
        center.dx - radius * 0.35,
        center.dy,
      )
      ..quadraticBezierTo(
        center.dx,
        center.dy,
        center.dx,
        center.dy - radius,
      )
      ..close();
    canvas.drawPath(star, _fill(color));
    final Path horiz = _sharedPath
      ..reset()
      ..moveTo(center.dx - radius, center.dy)
      ..quadraticBezierTo(
        center.dx,
        center.dy,
        center.dx,
        center.dy + radius * 0.35,
      )
      ..quadraticBezierTo(
        center.dx,
        center.dy,
        center.dx + radius,
        center.dy,
      )
      ..quadraticBezierTo(
        center.dx,
        center.dy,
        center.dx,
        center.dy - radius * 0.35,
      )
      ..quadraticBezierTo(
        center.dx,
        center.dy,
        center.dx - radius,
        center.dy,
      )
      ..close();
    canvas.drawPath(horiz, _fill(color));
    canvas.drawCircle(
      center,
      radius * 0.32,
      _fill(Colors.white.withValues(alpha: color.a)),
    );
  }

  /// Paints drifting frost snowflakes during Slow-Mo mode.
  static void paintSlowMoFrostSnowflakes(
    Canvas canvas,
    Size size,
    double subTickPhase,
  ) {
    for (int i = 0; i < slowMoFlakeCount; i++) {
      final double xRatio = 0.14 + (i * 0.14);
      final double flakeProgress = slowMoFlakeProgress(i, subTickPhase);
      final double yRatio = 0.22 + flakeProgress * 0.55;
      final double fade = math.sin(flakeProgress * math.pi).clamp(0.0, 1.0);
      final Offset pos = Offset(size.width * xRatio, size.height * yRatio);
      final Paint frostPaint = _stroke(
        freezeAzure.withValues(alpha: 0.38 * fade),
        1.6,
        StrokeCap.round,
      );
      for (int arm = 0; arm < 3; arm++) {
        final double a = arm * (math.pi / 3) + subTickPhase * math.pi;
        canvas.drawLine(
          pos + Offset(math.cos(a) * -6.0, math.sin(a) * -6.0),
          pos + Offset(math.cos(a) * 6.0, math.sin(a) * 6.0),
          frostPaint,
        );
      }
    }
  }

  /// Paints decorative seabed reef edge flora (swaying coral fans).
  static void paintReefEdgeFlora(
    Canvas canvas,
    Size size,
    double subTickPhase,
  ) {
    final Paint coralPaint = _stroke(floraLeftCoral, 2.8, StrokeCap.round);
    final double leftX = size.width * 0.035;
    final double leftBaseY = size.height - 24.0;
    for (int i = -1; i <= 1; i++) {
      final double sway = math.sin(subTickPhase * 2 * math.pi + i) * 3.5;
      coralPaint.color =
          floraLeftCoral.withValues(alpha: 0.32 + i.abs() * 0.08);
      canvas.drawPath(
        _sharedPath
          ..reset()
          ..moveTo(leftX, leftBaseY)
          ..quadraticBezierTo(
            leftX + (i * 10.0) + sway,
            leftBaseY - 24.0,
            leftX + (i * 18.0) + sway,
            leftBaseY - 44.0,
          ),
        coralPaint,
      );
    }
    final double rightX = size.width * 0.965;
    final double rightBaseY = size.height - 24.0;
    for (int i = -1; i <= 1; i++) {
      final double sway = math.sin(subTickPhase * 2 * math.pi + i + 2) * 3.5;
      coralPaint.color =
          floraRightCoral.withValues(alpha: 0.28 + i.abs() * 0.08);
      canvas.drawPath(
        _sharedPath
          ..reset()
          ..moveTo(rightX, rightBaseY)
          ..quadraticBezierTo(
            rightX + (i * 10.0) + sway,
            rightBaseY - 24.0,
            rightX + (i * 18.0) + sway,
            rightBaseY - 44.0,
          ),
        coralPaint,
      );
    }
  }

  /// Paints soft contact shadow on seabed floor underneath the catcher.
  static void paintFloorSeabedShadow(
    Canvas canvas,
    Offset center,
    double halfWidth,
  ) {
    final Rect shadowRect = Rect.fromCenter(
      center: center,
      width: halfWidth * floorShadowScale,
      height: floorShadowRadiusY * 2.0,
    );
    canvas.drawOval(
      shadowRect,
      _shader(
        RadialGradient(
          colors: <Color>[
            floorShadowDarkColor.withValues(alpha: 0.65),
            const Color(0x000A050B),
          ],
          stops: const <double>[0.0, 1.0],
        ).createShader(shadowRect),
      ),
    );
  }

  /// Paints radiant glowing aura underneath the catcher during Fever mode.
  static void paintFeverAura(
    Canvas canvas,
    Offset center,
    double halfWidth,
  ) {
    final double radius = halfWidth * 0.95;
    final Rect auraRect = Rect.fromCircle(center: center, radius: radius);
    canvas.drawOval(
      auraRect,
      _shader(
        RadialGradient(
          colors: <Color>[
            feverGold.withValues(alpha: 0.16),
            feverCyan.withValues(alpha: 0.06),
            Colors.transparent,
          ],
          stops: const <double>[0.0, 0.60, 1.0],
        ).createShader(auraRect),
      ),
    );
  }

  /// Paints expanding sonic snap shockwave circles.
  static void paintSonicSnapShockwave(
    Canvas canvas,
    Offset center,
    double cradleHalfWidth,
    double snapWaveProgress,
  ) {
    final double t = (1.0 - snapWaveProgress).clamp(0.0, 1.0);
    final double alpha = snapWaveProgress.clamp(0.0, 1.0);
    final double radius = cradleHalfWidth * (0.75 + t * 2.15);
    canvas.drawCircle(
      center,
      radius,
      _stroke(feverCyan.withValues(alpha: 0.85 * alpha), 3.4 * alpha),
    );
    canvas.drawCircle(
      center,
      radius * 0.75,
      _stroke(feverGold.withValues(alpha: 0.78 * alpha), 2.0 * alpha),
    );
  }

  /// Paints active catch bursts and floating score/combo labels.
  static void paintCatchBursts(
    Canvas canvas,
    Size size,
    List<CatchBurst> bursts,
    double elapsedSec,
  ) {
    for (final burst in bursts) {
      final double t = ((elapsedSec - burst.createdAtSec) / burstLifetimeSec)
          .clamp(0.0, 1.0);
      final double alpha = (1.0 - t).clamp(0.0, 1.0);
      final Offset pos = Offset(
        burst.normalizedPos.dx * size.width,
        (burst.normalizedPos.dy - t * burstFloatDistanceRatio) * size.height,
      );
      paintAnimatedCatchBurst(canvas, pos, burst.color, t, alpha);
      if (burst.label.isNotEmpty) {
        paintBurstLabel(canvas, pos, burst.label, burst.color, t, alpha);
      }
    }
  }

  /// Paints animated circular particle catch burst with surrounding sparkles.
  static void paintAnimatedCatchBurst(
    Canvas canvas,
    Offset pos,
    Color color,
    double t,
    double alpha,
  ) {
    final double outerRadius = burstBaseRadius + t * burstExpandRadius;
    canvas.drawCircle(
      pos,
      outerRadius,
      _stroke(
        color.withValues(alpha: burstStrokeAlpha * alpha),
        burstStrokeWidth * alpha,
      ),
    );
    canvas.drawCircle(
      pos,
      outerRadius * 0.58,
      _stroke(
        Colors.white.withValues(alpha: 0.65 * alpha),
        (burstStrokeWidth * 0.7) * alpha,
      ),
    );
    for (int i = 0; i < burstSparkleCount; i++) {
      final double angle = i * (math.pi / 3) + t * 1.2;
      final Offset sparkPos = pos +
          Offset(
            math.cos(angle) * (outerRadius * 1.15),
            math.sin(angle) * (outerRadius * 1.15),
          );
      canvas.drawCircle(
        sparkPos,
        3.2 * alpha,
        _fill(color.withValues(alpha: 0.92 * alpha)),
      );
    }
  }

  /// Paints floating textual point/combo label above a catch burst.
  static void paintBurstLabel(
    Canvas canvas,
    Offset pos,
    String label,
    Color color,
    double t,
    double alpha,
  ) {
    final TextPainter painter = _sharedTextPainter
      ..text = TextSpan(
        text: label,
        style: TextStyle(
          color:
              Color.lerp(color, Colors.white, 0.35)!.withValues(alpha: alpha),
          fontSize: burstLabelFontSize,
          fontWeight: FontWeight.w900,
          shadows: <Shadow>[
            Shadow(
              color: Colors.black.withValues(alpha: 0.7 * alpha),
              blurRadius: burstLabelShadowBlur,
            ),
          ],
        ),
      )
      ..layout();
    final double lift =
        burstBaseRadius + burstLabelLift + t * burstExpandRadius;
    painter.paint(
      canvas,
      pos - Offset(painter.width / 2.0, lift + painter.height / 2.0),
    );
  }
}
