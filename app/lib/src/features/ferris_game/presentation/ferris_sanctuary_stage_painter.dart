import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../../../core/constants/ferris_sanctuary_care_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/models/ferris_cosmetics.dart';
import 'ferris_hud_kit.dart';

/// Tap-position heart & sparkle particle burst model for interactive care petting.
@immutable
class TapTreatBurst {
  /// Monotonic lifetime of a sanctuary care burst before expiration.
  static const int lifetimeMs = 810;

  final Offset normPos;
  final int createdAtElapsedMs;
  final Color color;
  final bool isTreat;

  const TapTreatBurst({
    required this.normPos,
    required this.createdAtElapsedMs,
    required this.color,
    this.isTreat = false,
  });

  /// Returns normalized progress in `[0.0, 1.0)` while active, or `null` once expired.
  double? progressAt(int currentElapsedMs) {
    final int ageMs = currentElapsedMs - createdAtElapsedMs;
    if (ageMs < 0 || ageMs >= lifetimeMs) return null;
    return (ageMs / lifetimeMs).clamp(0.0, 1.0);
  }
}

/// Full-bleed warm Tidepool Habitat backdrop painter for Cozy Den:
/// swaying kelp silhouettes, sunlit mood-tinted beams, warm sand bed,
/// tidepool pebbles, and gentle rising bubbles (zero per-frame Paint/Path allocations).
class SanctuaryHabitatBackdropPainter extends CustomPainter {
  final double happiness;
  final FerrisCompanionPose activePose;
  final double phase;
  final double rawControllerValue;
  final bool isDark;
  final bool isLightsOut;

  const SanctuaryHabitatBackdropPainter({
    required this.happiness,
    required this.activePose,
    required this.phase,
    required this.rawControllerValue,
    required this.isDark,
    this.isLightsOut = false,
  });

  static final Paint _fillPaint = Paint()..style = PaintingStyle.fill;
  static final Paint _strokePaint = Paint()
    ..style = PaintingStyle.stroke
    ..strokeCap = StrokeCap.round;
  static final Paint _shaderPaint = Paint()..style = PaintingStyle.fill;
  static final Path _path = Path();

  @override
  void paint(Canvas canvas, Size size) {
    final Rect full = Offset.zero & size;
    final bool isHappy = happiness >= 0.75;
    final bool isNap = activePose == FerrisCompanionPose.nap;
    final bool isRave = activePose == FerrisCompanionPose.rave;

    // 1. Warm lagoon depth gradient
    final List<Color> waterColors;
    if (!isDark) {
      waterColors = isNap
          ? const <Color>[
              Color(0xFFEBE4E8),
              Color(0xFFF3EAE6),
              Color(0xFFECD9CE)
            ]
          : const <Color>[
              Color(0xFFEBF5F5),
              Color(0xFFF6EFEA),
              Color(0xFFF0DDD2)
            ];
    } else if (isLightsOut) {
      waterColors = const <Color>[
        Color(0xFF0A1014),
        Color(0xFF060506),
        Color(0xFF000000),
      ];
    } else {
      waterColors = isNap
          ? const <Color>[
              Color(0xFF17141C),
              Color(0xFF140D0F),
              Color(0xFF120A08)
            ]
          : isRave
              ? const <Color>[
                  Color(0xFF1B1024),
                  Color(0xFF140E1A),
                  Color(0xFF120A09)
                ]
              : const <Color>[
                  Color(0xFF161F22),
                  Color(0xFF170F0D),
                  Color(0xFF130A08)
                ];
    }
    canvas.drawRect(
      full,
      _shaderPaint
        ..shader = LinearGradient(
          begin: Alignment.topCenter,
          end: Alignment.bottomCenter,
          colors: waterColors,
          stops: const <double>[0.0, 0.58, 1.0],
        ).createShader(full),
    );

    // 2. Mood-tinted gentle sunbeams from above
    final Color beamColor = isRave
        ? FerrisSanctuaryCareConstants.electricCyan
        : (isNap
            ? const Color(0xFF94A3B8)
            : (isHappy ? const Color(0xFFF4A836) : const Color(0xFF56CFE1)));
    final double beamAlpha = isDark ? (isHappy ? 0.08 : 0.05) : 0.12;
    for (int i = 0; i < 3; i++) {
      final double topX = size.width * (0.22 + i * 0.28);
      final double sway = math.sin(phase + i * 1.4) * 18.0;
      _path
        ..reset()
        ..moveTo(topX - 28.0, 0.0)
        ..lineTo(topX + 28.0, 0.0)
        ..lineTo(topX + 96.0 + sway, size.height * 0.88)
        ..lineTo(topX - 64.0 + sway, size.height * 0.88)
        ..close();
      canvas.drawPath(
        _path,
        _shaderPaint
          ..shader = LinearGradient(
            begin: Alignment.topCenter,
            end: Alignment.bottomCenter,
            colors: <Color>[
              beamColor.withValues(alpha: beamAlpha),
              beamColor.withValues(alpha: beamAlpha * 0.28),
              Colors.transparent,
            ],
          ).createShader(full),
      );
    }

    // 3. Gently rising tidepool bubbles
    final Color bubbleColor =
        isDark ? const Color(0xFF7DD3FC) : const Color(0xFF0284C7);
    for (int b = 0; b < 10; b++) {
      final double xRatio = 0.08 + ((b * 0.097) % 0.84);
      final double yProg =
          (rawControllerValue * (0.25 + (b % 3) * 0.08) + b * 0.13) % 1.0;
      final double bx = size.width * xRatio + math.sin(phase + b * 1.3) * 7.0;
      final double by = size.height * (0.86 - yProg * 0.78);
      final double r = 2.4 + (b % 3) * 1.3;
      final double a = (1.0 - yProg * 0.65) * (isDark ? 0.24 : 0.28);
      canvas.drawCircle(
        Offset(bx, by),
        r,
        _strokePaint
          ..color = bubbleColor.withValues(alpha: a)
          ..strokeWidth = 1.1,
      );
      canvas.drawCircle(
        Offset(bx - r * 0.3, by - r * 0.3),
        r * 0.28,
        _fillPaint..color = Colors.white.withValues(alpha: a * 1.3),
      );
    }

    // 4. Layered warm sand bed at the bottom
    final double duneBaseY = size.height - 34.0;
    _path
      ..reset()
      ..moveTo(0.0, duneBaseY - 12.0)
      ..quadraticBezierTo(
        size.width * 0.35,
        duneBaseY - 30.0,
        size.width * 0.72,
        duneBaseY - 14.0,
      )
      ..quadraticBezierTo(
        size.width * 0.88,
        duneBaseY - 6.0,
        size.width,
        duneBaseY - 16.0,
      )
      ..lineTo(size.width, size.height)
      ..lineTo(0.0, size.height)
      ..close();
    canvas.drawPath(
      _path,
      _fillPaint
        ..color = isDark
            ? const Color(0xFF281510).withValues(alpha: 0.72)
            : const Color(0xFFE6C8B6).withValues(alpha: 0.68),
    );

    _path
      ..reset()
      ..moveTo(0.0, duneBaseY + 2.0)
      ..quadraticBezierTo(
        size.width * 0.52,
        duneBaseY - 16.0,
        size.width,
        duneBaseY + 4.0,
      )
      ..lineTo(size.width, size.height)
      ..lineTo(0.0, size.height)
      ..close();
    canvas.drawPath(
      _path,
      _fillPaint
        ..color = isDark
            ? const Color(0xFF1F100C).withValues(alpha: 0.92)
            : const Color(0xFFDDB7A1).withValues(alpha: 0.78),
    );

    // Warm tidepool pebbles on sand bed
    final Color pebbleCol = isDark
        ? const Color(0xFF3E2219).withValues(alpha: 0.78)
        : const Color(0xFFC1937B).withValues(alpha: 0.62);
    for (final (double rx, double ry, double pw, double ph)
        in const <(double, double, double, double)>[
      (0.18, 12.0, 22.0, 9.0),
      (0.24, 9.0, 13.0, 6.0),
      (0.76, 13.0, 26.0, 10.0),
      (0.83, 10.0, 14.0, 6.5),
    ]) {
      canvas.drawOval(
        Rect.fromCenter(
          center: Offset(size.width * rx, size.height - ry),
          width: pw,
          height: ph,
        ),
        _fillPaint..color = pebbleCol,
      );
    }

    // 5. Swaying kelp silhouettes anchoring left and right edges
    final Color leftKelp = isDark
        ? const Color(0xFF2DD4BF).withValues(alpha: 0.24)
        : const Color(0xFF0F766E).withValues(alpha: 0.24);
    final Color rightKelp = isDark
        ? const Color(0xFFE86F4A).withValues(alpha: 0.22)
        : const Color(0xFFC25953).withValues(alpha: 0.24);

    for (int k = 0; k < 3; k++) {
      final double baseX = 16.0 + k * 18.0;
      final double h = size.height * (0.28 + (k % 2) * 0.14);
      final double sway = math.sin(phase + k * 1.1) * 10.0;
      _path
        ..reset()
        ..moveTo(baseX, size.height - 14.0)
        ..cubicTo(
          baseX + sway,
          size.height - 14.0 - h * 0.35,
          baseX - sway * 0.8,
          size.height - 14.0 - h * 0.72,
          baseX + sway * 0.7,
          size.height - 14.0 - h,
        );
      canvas.drawPath(
        _path,
        _strokePaint
          ..color = leftKelp
          ..strokeWidth = 3.2 - k * 0.4,
      );
    }

    for (int k = 0; k < 3; k++) {
      final double baseX = size.width - (16.0 + k * 18.0);
      final double h = size.height * (0.26 + ((k + 1) % 2) * 0.14);
      final double sway = math.sin(phase + k * 1.3 + 2.0) * 10.0;
      _path
        ..reset()
        ..moveTo(baseX, size.height - 14.0)
        ..cubicTo(
          baseX - sway,
          size.height - 14.0 - h * 0.35,
          baseX + sway * 0.8,
          size.height - 14.0 - h * 0.72,
          baseX - sway * 0.7,
          size.height - 14.0 - h,
        );
      canvas.drawPath(
        _path,
        _strokePaint
          ..color = rightKelp
          ..strokeWidth = 3.2 - k * 0.4,
      );
    }
  }

  @override
  bool shouldRepaint(covariant SanctuaryHabitatBackdropPainter oldDelegate) =>
      oldDelegate.phase != phase ||
      oldDelegate.activePose != activePose ||
      oldDelegate.happiness != happiness ||
      oldDelegate.isDark != isDark ||
      oldDelegate.isLightsOut != isLightsOut;
}

/// 60 FPS Bioluminescent Reef Stage Painter with disco lights, halo glow,
/// and interactive tap bursts.
class SanctuaryHaloStagePainter extends CustomPainter {
  final double happiness;
  final double energy;
  final double levelProgress;
  final FerrisCompanionPose activePose;
  final double phase;
  final double rawControllerValue;
  final int elapsedMs;
  final List<TapTreatBurst> tapBursts;
  final bool isDark;

  const SanctuaryHaloStagePainter({
    required this.happiness,
    required this.energy,
    required this.levelProgress,
    required this.activePose,
    required this.phase,
    this.rawControllerValue = 0.0,
    this.elapsedMs = 0,
    this.tapBursts = const <TapTreatBurst>[],
    required this.isDark,
  });

  static const List<Color> _raveColors = <Color>[
    FerrisSanctuaryCareConstants.electricCyan,
    FerrisSanctuaryCareConstants.laserMagenta,
    FerrisSanctuaryCareConstants.sunburstGold,
    FerrisSanctuaryCareConstants.ultraviolet,
    FerrisSanctuaryCareConstants.seaLimeLaser,
    FerrisSanctuaryCareConstants.coralFlame,
  ];

  static final Paint _sharedAdditivePaint = Paint()
    ..style = PaintingStyle.fill
    ..blendMode = BlendMode.plus;
  static final Paint _sharedFillPaint = Paint()..style = PaintingStyle.fill;
  static final Paint _sharedStrokePaint = Paint()..style = PaintingStyle.stroke;
  static final Paint _sharedShaderPaint = Paint()..style = PaintingStyle.fill;
  static final Path _sharedPath = Path();

  static Paint _fill(Color color) {
    _sharedFillPaint.color = color;
    return _sharedFillPaint;
  }

  static Paint _stroke(Color color, double width) {
    _sharedStrokePaint
      ..color = color
      ..strokeWidth = width;
    return _sharedStrokePaint;
  }

  static Paint _additive(Color color) {
    _sharedAdditivePaint.color = color;
    return _sharedAdditivePaint;
  }

  static Paint _shader(Shader s) {
    _sharedShaderPaint.shader = s;
    return _sharedShaderPaint;
  }

  void _paintRaveDiscoBeamsAndPools(
    Canvas canvas,
    Offset center,
    double maxR,
  ) {
    final Offset ballOrigin = Offset(
      center.dx,
      center.dy - maxR * FerrisSanctuaryCareConstants.raveBallOffsetFactor,
    );
    for (int b = 0; b < FerrisSanctuaryCareConstants.raveBeamCount; b++) {
      final Color beamColor = _raveColors[b % _raveColors.length];
      final double angle =
          (b * 2.0 * math.pi / FerrisSanctuaryCareConstants.raveBeamCount) +
              phase * FerrisSanctuaryCareConstants.ravePhaseSpeed;
      _sharedPath
        ..reset()
        ..moveTo(ballOrigin.dx, ballOrigin.dy)
        ..lineTo(
          ballOrigin.dx +
              math.cos(angle - FerrisSanctuaryCareConstants.raveBeamSpread) *
                  maxR *
                  FerrisSanctuaryCareConstants.raveBeamLengthFactor,
          ballOrigin.dy +
              math.sin(angle - FerrisSanctuaryCareConstants.raveBeamSpread) *
                  maxR *
                  FerrisSanctuaryCareConstants.raveBeamLengthFactor,
        )
        ..lineTo(
          ballOrigin.dx +
              math.cos(angle + FerrisSanctuaryCareConstants.raveBeamSpread) *
                  maxR *
                  FerrisSanctuaryCareConstants.raveBeamLengthFactor,
          ballOrigin.dy +
              math.sin(angle + FerrisSanctuaryCareConstants.raveBeamSpread) *
                  maxR *
                  FerrisSanctuaryCareConstants.raveBeamLengthFactor,
        )
        ..close();
      canvas.drawPath(
        _sharedPath,
        _additive(
          beamColor.withValues(
            alpha: FerrisSanctuaryCareConstants.raveBeamAlpha,
          ),
        ),
      );
    }
    for (int p = 0; p < FerrisSanctuaryCareConstants.ravePoolCount; p++) {
      final Color poolColor = _raveColors[p];
      final double px = center.dx +
          math.sin(phase * FerrisSanctuaryCareConstants.ravePoolPhaseSpeed +
                  p * FerrisSanctuaryCareConstants.ravePoolPhaseSpeed) *
              (maxR * FerrisSanctuaryCareConstants.ravePoolXFactor);
      final double py =
          center.dy + maxR * FerrisSanctuaryCareConstants.ravePoolYFactor;
      canvas.drawOval(
        Rect.fromCenter(
          center: Offset(px, py),
          width: FerrisSanctuaryCareConstants.ravePoolWidth,
          height: FerrisSanctuaryCareConstants.ravePoolHeight,
        ),
        _additive(
          poolColor.withValues(
            alpha: FerrisSanctuaryCareConstants.ravePoolAlpha,
          ),
        ),
      );
    }
  }

  void _paintAuraAndRaveParticles(
    Canvas canvas,
    Offset center,
    double maxR,
    bool isRave,
    Color poseGlowColor,
  ) {
    canvas.drawCircle(
      center,
      maxR,
      _shader(
        RadialGradient(
          colors: isRave
              ? <Color>[
                  FerrisSanctuaryCareConstants.laserMagenta.withValues(
                    alpha: FerrisSanctuaryCareConstants.raveAuraAlpha0,
                  ),
                  FerrisSanctuaryCareConstants.electricCyan.withValues(
                    alpha: FerrisSanctuaryCareConstants.raveAuraAlpha1,
                  ),
                  FerrisSanctuaryCareConstants.ultraviolet.withValues(
                    alpha: FerrisSanctuaryCareConstants.raveAuraAlpha2,
                  ),
                  Colors.transparent,
                ]
              : <Color>[
                  poseGlowColor.withValues(
                    alpha: isDark
                        ? FerrisSanctuaryCareConstants.calmAuraDarkAlpha
                        : FerrisSanctuaryCareConstants.calmAuraLightAlpha,
                  ),
                  FerrisHudAccents.amber.withValues(
                    alpha: FerrisSanctuaryCareConstants.calmAuraSecondaryAlpha,
                  ),
                  Colors.transparent,
                ],
        ).createShader(Rect.fromCircle(center: center, radius: maxR)),
      ),
    );

    if (!isRave) {
      _paintPoseStageParticles(canvas, center, maxR, poseGlowColor);
      return;
    }
    const int particleCount = FerrisSanctuaryCareConstants.raveParticleCount;
    final Paint coreWhitePaint = _fill(
      Colors.white.withValues(
        alpha: FerrisSanctuaryCareConstants.raveParticleCoreAlpha,
      ),
    );
    for (int i = 0; i < particleCount; i++) {
      final double angle = (i * 2 * math.pi / particleCount) +
          phase * FerrisSanctuaryCareConstants.particlePhaseSpeed;
      final double dist = maxR *
          (FerrisSanctuaryCareConstants.particleBaseDist +
              FerrisSanctuaryCareConstants.particleWaveAmp *
                  math.sin(phase +
                      i * FerrisSanctuaryCareConstants.particleWaveStep));
      final Offset bPos = Offset(
        center.dx + math.cos(angle) * dist,
        center.dy + math.sin(angle) * dist,
      );
      final Color dotColor = _raveColors[i % _raveColors.length];
      canvas.drawCircle(
        bPos,
        FerrisSanctuaryCareConstants.raveParticleBaseR +
            (i % FerrisSanctuaryCareConstants.raveParticleMod) *
                FerrisSanctuaryCareConstants.raveParticleStepR,
        _additive(
          dotColor.withValues(
            alpha: FerrisSanctuaryCareConstants.raveParticleAlpha,
          ),
        ),
      );
      canvas.drawCircle(
        bPos,
        FerrisSanctuaryCareConstants.raveParticleCoreR,
        coreWhitePaint,
      );
    }
  }

  void _paintPoseStageParticles(
    Canvas canvas,
    Offset center,
    double maxR,
    Color poseGlowColor,
  ) {
    if (activePose == FerrisCompanionPose.still ||
        activePose == FerrisCompanionPose.chill) {
      return;
    }
    const int count = 10;
    for (int i = 0; i < count; i++) {
      final double a = (i * 2.0 * math.pi / count) + phase * 0.45;
      final double r = maxR * (0.58 + 0.16 * math.sin(phase * 1.4 + i * 0.9));
      final Offset pos = Offset(
        center.dx + math.cos(a) * r,
        center.dy + math.sin(a) * r - math.sin(phase * 1.8 + i) * 6.0,
      );
      final double alpha =
          (0.32 + 0.34 * ((math.sin(phase * 2.0 + i) + 1.0) * 0.5))
              .clamp(0.0, 1.0);
      canvas.drawCircle(
        pos,
        (i.isEven ? 3.8 : 2.6),
        _fill(poseGlowColor.withValues(alpha: alpha)),
      );
    }
  }

  static void _drawSparkleGlint(
    Canvas canvas,
    Offset center,
    double r,
    Paint paint,
  ) {
    final Path path = _sharedPath
      ..reset()
      ..moveTo(center.dx, center.dy - r)
      ..quadraticBezierTo(center.dx, center.dy, center.dx + r, center.dy)
      ..quadraticBezierTo(center.dx, center.dy, center.dx, center.dy + r)
      ..quadraticBezierTo(center.dx, center.dy, center.dx - r, center.dy)
      ..quadraticBezierTo(center.dx, center.dy, center.dx, center.dy - r)
      ..close();
    canvas.drawPath(path, paint);
  }

  static void _drawMiniHeart(
    Canvas canvas,
    Offset center,
    double size,
    Paint paint,
  ) {
    final double w = size;
    final double h = size;
    final Path path = _sharedPath
      ..reset()
      ..moveTo(center.dx, center.dy + h * 0.35)
      ..cubicTo(
        center.dx - w * 0.7,
        center.dy - h * 0.35,
        center.dx - w * 0.5,
        center.dy - h * 0.9,
        center.dx,
        center.dy - h * 0.35,
      )
      ..cubicTo(
        center.dx + w * 0.5,
        center.dy - h * 0.9,
        center.dx + w * 0.7,
        center.dy - h * 0.35,
        center.dx,
        center.dy + h * 0.35,
      )
      ..close();
    canvas.drawPath(path, paint);
  }

  static void _paintTreatBurst(
    Canvas canvas,
    Offset origin,
    double p,
    double alpha,
  ) {
    final Color crumbCol =
        FerrisSanctuaryCareConstants.treatCrumbColor.withValues(
      alpha: alpha * 0.95,
    );
    final Paint crumbBorderPaint = _stroke(
      FerrisSanctuaryCareConstants.treatCrumbBorderColor.withValues(
        alpha: alpha * 0.85,
      ),
      1.0,
    );

    for (int i = 0; i < FerrisSanctuaryCareConstants.treatCrumbCount; i++) {
      final double angle =
          (i * 2.0 * math.pi / FerrisSanctuaryCareConstants.treatCrumbCount) +
              0.35;
      final double speed = 16.0 + (i % 3) * 10.0;
      final double cx = origin.dx + math.cos(angle) * (speed * p);
      final double cy = origin.dy +
          math.sin(angle) * (speed * p) +
          (p * p * FerrisSanctuaryCareConstants.treatCrumbGravity);
      final double crumbR = (3.2 - p * 1.2).clamp(1.0, 3.5);
      canvas.drawCircle(Offset(cx, cy), crumbR, _fill(crumbCol));
      canvas.drawCircle(Offset(cx, cy), crumbR, crumbBorderPaint);
    }

    final Paint glintPaint = _fill(
      FerrisSanctuaryCareConstants.treatGlintColor.withValues(alpha: alpha),
    );
    for (int i = 0; i < 4; i++) {
      final double ga = (i * math.pi / 2.0) + (p * 1.5);
      final double gd = 10.0 + p * 24.0;
      final Offset gPos = Offset(
        origin.dx + math.cos(ga) * gd,
        origin.dy + math.sin(ga) * gd,
      );
      _drawSparkleGlint(
        canvas,
        gPos,
        (4.2 * (1.0 - p * 0.65)).clamp(1.5, 4.5),
        glintPaint,
      );
    }

    final Paint heartPaint = _fill(
      FerrisSanctuaryCareConstants.treatHeartColor.withValues(
        alpha: alpha * 0.92,
      ),
    );
    for (int i = 0; i < 2; i++) {
      final double hOffsetX =
          (i == 0 ? -12.0 : 12.0) + math.sin(p * 5.0 + i) * 6.0;
      final double hOffsetY = -14.0 - (p * 38.0) - (i * 10.0);
      final Offset hPos = Offset(origin.dx + hOffsetX, origin.dy + hOffsetY);
      _drawMiniHeart(
        canvas,
        hPos,
        (5.5 * alpha).clamp(2.0, 6.5),
        heartPaint,
      );
    }
  }

  static void _paintPetBurst(
    Canvas canvas,
    Offset origin,
    double p,
    double alpha,
    Color color,
  ) {
    canvas.drawCircle(
      origin,
      8.0 + p * 26.0,
      _stroke(color.withValues(alpha: alpha * 0.65), 2.0 * alpha),
    );
    final Paint sparkPaint = _fill(color.withValues(alpha: alpha * 0.9));
    for (int i = 0; i < 5; i++) {
      final double a = (i * 2 * math.pi / 5) - math.pi / 2 + p * 0.8;
      final Offset spark = Offset(
        origin.dx + math.cos(a) * (10.0 + p * 22.0),
        origin.dy + math.sin(a) * (10.0 + p * 22.0),
      );
      canvas.drawCircle(spark, 3.4 * alpha, sparkPaint);
    }
    final Paint heartPaint = _fill(color.withValues(alpha: alpha * 0.85));
    final Offset heartPos = Offset(origin.dx, origin.dy - 12.0 - p * 28.0);
    _drawMiniHeart(canvas, heartPos, (6.0 * alpha).clamp(2.0, 7.0), heartPaint);
  }

  void _paintTapBursts(Canvas canvas, Size size) {
    for (final burst in tapBursts) {
      final double? p = burst.progressAt(elapsedMs);
      if (p == null) continue;
      final double alpha = (1.0 - p).clamp(0.0, 1.0);
      final Offset origin = Offset(
        burst.normPos.dx * size.width,
        burst.normPos.dy * size.height - p * 34.0,
      );
      if (burst.isTreat) {
        _paintTreatBurst(canvas, origin, p, alpha);
      } else {
        _paintPetBurst(canvas, origin, p, alpha, burst.color);
      }
    }
  }

  @override
  void paint(Canvas canvas, Size size) {
    final Offset center = size.center(Offset.zero);
    final double maxR = math.min(size.width, size.height) *
        FerrisSanctuaryCareConstants.stageRadiusFactor;
    final bool isRave = activePose == FerrisCompanionPose.rave;

    final Color poseGlowColor = switch (activePose) {
      FerrisCompanionPose.cuddle => FerrisHudAccents.coral,
      FerrisCompanionPose.rave => FerrisSanctuaryCareConstants.electricCyan,
      FerrisCompanionPose.nap => FerrisSanctuaryCareConstants.napTaupe,
      FerrisCompanionPose.feast => FerrisHudAccents.amber,
      FerrisCompanionPose.zoomies =>
        FerrisSanctuaryCareConstants.zoomiesTerracotta,
      FerrisCompanionPose.chill ||
      FerrisCompanionPose.still =>
        ThemeConstants.rustAccentGlow,
    };

    if (isRave) {
      _paintRaveDiscoBeamsAndPools(canvas, center, maxR);
    }
    _paintAuraAndRaveParticles(canvas, center, maxR, isRave, poseGlowColor);
    _paintTapBursts(canvas, size);
  }

  @override
  bool shouldRepaint(covariant SanctuaryHaloStagePainter oldDelegate) =>
      oldDelegate.phase != phase ||
      oldDelegate.elapsedMs != elapsedMs ||
      oldDelegate.activePose != activePose ||
      oldDelegate.happiness != happiness ||
      oldDelegate.energy != energy ||
      oldDelegate.levelProgress != levelProgress ||
      oldDelegate.tapBursts.length != tapBursts.length ||
      oldDelegate.isDark != isDark;
}
