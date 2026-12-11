import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../../../core/constants/ferris_arcade_constants.dart';
import '../models/ferris_game_models.dart';
import '../providers/ferris_arcade_simulator.dart';
import 'ferris_arcade_effects_painter.dart';
import 'ferris_arcade_orb_painters.dart';
import 'ferris_hud_kit.dart';

export 'ferris_arcade_effects_painter.dart';
export 'ferris_arcade_orb_painters.dart';

/// Layered underwater outer backdrop painter framing the centered 680px desktop
/// arcade stage with parallax swaying kelp, sunbeams, and glowing side reef walls.
class ArcadeLagoonFramePainter extends CustomPainter {
  final double subTickPhase;
  final TidepoolWaveArchetype waveArchetype;
  final bool isDark;
  final bool isFeverActive;

  const ArcadeLagoonFramePainter({
    required this.subTickPhase,
    required this.waveArchetype,
    required this.isDark,
    required this.isFeverActive,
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
    final List<Color> bgColors = isDark
        ? <Color>[
            Color.lerp(
                waveArchetype.waterTopColor, const Color(0xFF0D1B22), 0.45)!,
            const Color(0xFF0E0A0C),
            const Color(0xFF0A0607),
          ]
        : const <Color>[
            Color(0xFFF3E5DC),
            Color(0xFFEDD6CA),
            Color(0xFFE2C3B3),
          ];
    canvas.drawRect(
      full,
      _shaderPaint
        ..shader = LinearGradient(
          begin: Alignment.topCenter,
          end: Alignment.bottomCenter,
          colors: bgColors,
        ).createShader(full),
    );

    // Soft underwater sunbeam shafts flanking the stage
    final Color beamCol = isFeverActive
        ? ArcadeEffectsPainter.feverGold
        : waveArchetype.causticTint;
    for (int i = 0; i < 4; i++) {
      final double anchorX = size.width * (0.08 + i * 0.28);
      final double sway = math.sin(subTickPhase * 2 * math.pi + i * 1.1) * 14.0;
      _path
        ..reset()
        ..moveTo(anchorX - 24.0, 0.0)
        ..lineTo(anchorX + 24.0, 0.0)
        ..lineTo(anchorX + 72.0 + sway, size.height)
        ..lineTo(anchorX - 48.0 + sway, size.height)
        ..close();
      canvas.drawPath(
        _path,
        _fillPaint..color = beamCol.withValues(alpha: isDark ? 0.045 : 0.08),
      );
    }

    // Parallax swaying kelp walls along outer left and right edges
    final double edgeSpan =
        math.max(0.0, (size.width - FerrisArcadeConstants.maxArenaWidth) * 0.5);
    if (edgeSpan > 18.0) {
      final Color kelpCol = isDark
          ? const Color(0xFF2DD4BF).withValues(alpha: 0.20)
          : const Color(0xFF0F766E).withValues(alpha: 0.22);
      final Color wallCol = isDark
          ? const Color(0xFF2B1410).withValues(alpha: 0.78)
          : const Color(0xFFC9A18E).withValues(alpha: 0.45);

      // Left & right soft reef rock silhouettes
      _path
        ..reset()
        ..moveTo(0.0, size.height * 0.35)
        ..quadraticBezierTo(
            edgeSpan * 0.75, size.height * 0.62, edgeSpan * 0.92, size.height)
        ..lineTo(0.0, size.height)
        ..close();
      canvas.drawPath(_path, _fillPaint..color = wallCol);

      _path
        ..reset()
        ..moveTo(size.width, size.height * 0.38)
        ..quadraticBezierTo(
          size.width - edgeSpan * 0.75,
          size.height * 0.65,
          size.width - edgeSpan * 0.92,
          size.height,
        )
        ..lineTo(size.width, size.height)
        ..close();
      canvas.drawPath(_path, _fillPaint..color = wallCol);

      // Swaying kelp strands on both sides
      _strokePaint
        ..color = kelpCol
        ..strokeWidth = 3.2;
      for (int side = 0; side < 2; side++) {
        for (int k = 0; k < 3; k++) {
          final double baseX = side == 0
              ? edgeSpan * (0.22 + k * 0.26)
              : size.width - edgeSpan * (0.22 + k * 0.26);
          final double height = size.height * (0.42 + (k % 2) * 0.18);
          final double sway =
              math.sin(subTickPhase * 2 * math.pi + k * 1.4 + side * 2.1) *
                  14.0;
          _path
            ..reset()
            ..moveTo(baseX, size.height)
            ..cubicTo(
              baseX + sway,
              size.height - height * 0.35,
              baseX - sway,
              size.height - height * 0.70,
              baseX + sway * 0.7,
              size.height - height,
            );
          canvas.drawPath(_path, _strokePaint);
        }
      }
    }
  }

  @override
  bool shouldRepaint(covariant ArcadeLagoonFramePainter oldDelegate) =>
      oldDelegate.subTickPhase != subTickPhase ||
      oldDelegate.waveArchetype != waveArchetype ||
      oldDelegate.isDark != isDark ||
      oldDelegate.isFeverActive != isFeverActive;
}

/// Custom painter for the 60 FPS Tide Dash & Parry arena canvas.
class TokenCatcherArenaPainter extends CustomPainter {
  static const double _midGradientStop = 0.62;
  static const int _causticRayCount = 3;
  static const double _causticBaseXOffset = 0.20;
  static const double _causticStepXOffset = 0.30;
  static const double _causticSwayAmplitude = 18.0;
  static const double _causticTopHalfWidth = 34.0;
  static const double _causticBottomRightSpan = 95.0;
  static const double _causticBottomLeftSpan = 65.0;
  static const double _causticHeightRatio = 0.85;
  static const double _causticTopAlpha = 0.09;
  static const double _causticMidAlpha = 0.03;

  static const double _floorShadowOffsetFromBottom = 38.0;
  static const double _baseCradleHalfWidth = 52.0;
  static const double _feverCradleExpansion = 1.35;

  static const double _bgDuneEdgeOffset = 46.0;
  static const double _bgDuneCrestOffset = 62.0;
  static const double _fgDuneEdgeOffset = 28.0;
  static const double _fgDuneCrestOffset = 40.0;

  static const Color _feverGold = ArcadeEffectsPainter.feverGold;
  static const Color _feverCyan = ArcadeEffectsPainter.feverCyan;
  static const Color _magnetTeal = ArcadeEffectsPainter.magnetTeal;
  static const Color _freezeAzure = ArcadeEffectsPainter.freezeAzure;
  static const Color _aegisSky = ArcadeEffectsPainter.aegisSky;

  final List<FallingArcadeItem> items;
  final List<CatchBurst> bursts;
  final List<HazardTelegraph> telegraphs;
  final List<ParryHomingBolt> homingBolts;
  final List<DashTrailGhost> dashGhosts;
  final ArcadeMiniBoss? activeBoss;
  final double elapsedSec;
  final double catcherX;
  final double? catcherCenterNormalizedY;
  final double subTickPhase;
  final FerrisHatVariant equippedHat;
  final int waveNumber;
  final TidepoolWaveArchetype waveArchetype;
  final double feverSecRemaining;
  final double magnetSecRemaining;
  final double slowMoSecRemaining;
  final int bubbleAegisCharges;
  final int caughtComboCount;
  final double snapWaveProgress;

  const TokenCatcherArenaPainter({
    required this.items,
    required this.bursts,
    required this.elapsedSec,
    required this.catcherX,
    required this.subTickPhase,
    this.telegraphs = const <HazardTelegraph>[],
    this.homingBolts = const <ParryHomingBolt>[],
    this.dashGhosts = const <DashTrailGhost>[],
    this.activeBoss,
    this.catcherCenterNormalizedY,
    this.equippedHat = FerrisHatVariant.none,
    this.waveNumber = 1,
    this.waveArchetype = TidepoolWaveArchetype.calmTide,
    this.feverSecRemaining = 0.0,
    this.magnetSecRemaining = 0.0,
    this.slowMoSecRemaining = 0.0,
    this.bubbleAegisCharges = 0,
    this.caughtComboCount = 0,
    this.snapWaveProgress = 0.0,
  });

  bool get _isFeverActive => feverSecRemaining > 0.0;
  bool get _isMagnetActive => magnetSecRemaining > 0.0;
  bool get _isSlowMoActive => slowMoSecRemaining > 0.0;
  bool get _isBubbleAegisActive => bubbleAegisCharges > 0;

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

  double _resolveCatcherY(Size size) {
    if (catcherCenterNormalizedY != null &&
        catcherCenterNormalizedY!.isFinite) {
      return catcherCenterNormalizedY!.clamp(0.45, 0.94) * size.height;
    }
    return size.height -
        (FerrisArcadeConstants.mascotBottomOffset +
            FerrisArcadeConstants.mascotDisplaySize * 0.5);
  }

  @override
  void paint(Canvas canvas, Size size) {
    final CatcherHorizontalBounds bounds =
        FerrisArcadeSimulator.computeCatcherHorizontalBounds(size.width);
    final double clampedX =
        (catcherX.isFinite ? catcherX : 0.5).clamp(bounds.minX, bounds.maxX);
    final double cx = clampedX * size.width;
    final double cy = _resolveCatcherY(size);
    final double feverFactor = _isFeverActive ? _feverCradleExpansion : 1.0;
    final double cradleHalfWidth = _baseCradleHalfWidth * feverFactor;

    canvas.save();
    canvas.clipRect(Offset.zero & size);
    try {
      _paintWaterBackdropAndCaustics(canvas, size);
      _paintSeabedDunesAndFlora(canvas, size);
      if (telegraphs.isNotEmpty) {
        ArcadeEffectsPainter.paintHazardTelegraphs(
          canvas,
          size,
          telegraphs,
          subTickPhase,
        );
      }
      if (dashGhosts.isNotEmpty) {
        ArcadeEffectsPainter.paintDashTrailGhosts(
          canvas,
          size,
          dashGhosts,
          elapsedSec,
          FerrisArcadeConstants.dashTrailLifetimeSec,
        );
      }
      _paintCatcherEffectsAndAegis(canvas, size, cx, cy, cradleHalfWidth);
      if (activeBoss != null && !activeBoss!.isDefeated) {
        ArcadeEffectsPainter.paintAbyssalUrchinBoss(
          canvas,
          size,
          activeBoss!,
          subTickPhase,
        );
      }
      _paintFallingOrbsAndBursts(canvas, size, cx, cy);
      if (homingBolts.isNotEmpty) {
        ArcadeEffectsPainter.paintHomingBolts(
          canvas,
          size,
          homingBolts,
          subTickPhase,
        );
      }
      if (_isFeverActive) {
        ArcadeEffectsPainter.paintFeverEdgeAura(canvas, size, subTickPhase);
      }
    } finally {
      canvas.restore();
    }
  }

  void _paintWaterBackdropAndCaustics(Canvas canvas, Size size) {
    final Rect fullRect = Offset.zero & size;
    Color topTint = waveArchetype.waterTopColor;
    if (_isSlowMoActive) {
      topTint = Color.lerp(topTint, _freezeAzure, 0.28)!;
    } else if (_isFeverActive) {
      topTint = Color.lerp(topTint, _feverCyan, 0.22)!;
    } else if (_isMagnetActive) {
      topTint = Color.lerp(topTint, _magnetTeal, 0.18)!;
    }
    canvas.drawRect(
      fullRect,
      _shader(
        LinearGradient(
          begin: Alignment.topCenter,
          end: Alignment.bottomCenter,
          colors: <Color>[
            topTint,
            waveArchetype.waterMidColor,
            waveArchetype.waterBottomColor,
          ],
          stops: const <double>[0.0, _midGradientStop, 1.0],
        ).createShader(fullRect),
      ),
    );

    final Color rayPrimary =
        _isFeverActive ? _feverGold : waveArchetype.causticTint;
    for (int ray = 0; ray < _causticRayCount; ray++) {
      final double topX =
          size.width * (_causticBaseXOffset + ray * _causticStepXOffset);
      final double sway =
          math.sin(subTickPhase * 2 * math.pi + ray) * _causticSwayAmplitude;
      final Path shaft = _sharedPath
        ..reset()
        ..moveTo(topX - _causticTopHalfWidth, 0.0)
        ..lineTo(topX + _causticTopHalfWidth, 0.0)
        ..lineTo(
          topX + _causticBottomRightSpan + sway,
          size.height * _causticHeightRatio,
        )
        ..lineTo(
          topX - _causticBottomLeftSpan + sway,
          size.height * _causticHeightRatio,
        )
        ..close();
      canvas.drawPath(
        shaft,
        _shader(
          LinearGradient(
            begin: Alignment.topCenter,
            end: Alignment.bottomCenter,
            colors: <Color>[
              rayPrimary.withValues(alpha: _causticTopAlpha),
              FerrisHudAccents.coral.withValues(alpha: _causticMidAlpha),
              Colors.transparent,
            ],
          ).createShader(fullRect),
        ),
      );
    }
  }

  void _paintSeabedDunesAndFlora(Canvas canvas, Size size) {
    ArcadeEffectsPainter.paintAmbientBubbles(canvas, size, subTickPhase);

    if (_isFeverActive) {
      ArcadeEffectsPainter.paintFeverStarlightGlints(
          canvas, size, subTickPhase);
    }
    if (_isSlowMoActive) {
      ArcadeEffectsPainter.paintSlowMoFrostSnowflakes(
          canvas, size, subTickPhase);
    }

    final Path bgDune = _sharedPath
      ..reset()
      ..moveTo(0.0, size.height - _bgDuneEdgeOffset)
      ..quadraticBezierTo(
        size.width * 0.45,
        size.height - _bgDuneCrestOffset,
        size.width,
        size.height - _bgDuneEdgeOffset,
      )
      ..lineTo(size.width, size.height)
      ..lineTo(0.0, size.height)
      ..close();
    canvas.drawPath(
      bgDune,
      _fill(const Color(0xFF28130E).withValues(alpha: 0.92)),
    );

    final Path fgDune = _sharedPath
      ..reset()
      ..moveTo(0.0, size.height - _fgDuneEdgeOffset)
      ..quadraticBezierTo(
        size.width * 0.55,
        size.height - _fgDuneCrestOffset,
        size.width,
        size.height - _fgDuneEdgeOffset,
      )
      ..lineTo(size.width, size.height)
      ..lineTo(0.0, size.height)
      ..close();
    canvas.drawPath(
      fgDune,
      _shader(
        const LinearGradient(
          begin: Alignment.topCenter,
          end: Alignment.bottomCenter,
          colors: <Color>[
            Color(0xFF1E0E0A),
            Color(0xFF140906),
          ],
        ).createShader(
          Rect.fromLTRB(
            0.0,
            size.height - _fgDuneCrestOffset,
            size.width,
            size.height,
          ),
        ),
      ),
    );

    ArcadeEffectsPainter.paintReefEdgeFlora(canvas, size, subTickPhase);
  }

  void _paintCatcherEffectsAndAegis(
    Canvas canvas,
    Size size,
    double cx,
    double cy,
    double cradleHalfWidth,
  ) {
    final Offset ferrisCenter = Offset(cx, cy);

    final double shadowY = math.min(
      size.height - _floorShadowOffsetFromBottom * 0.25,
      cy + FerrisArcadeConstants.mascotDisplaySize * 0.42,
    );
    ArcadeEffectsPainter.paintFloorSeabedShadow(
      canvas,
      Offset(cx, shadowY),
      cradleHalfWidth,
    );

    if (_isFeverActive) {
      ArcadeEffectsPainter.paintFeverAura(
        canvas,
        ferrisCenter,
        cradleHalfWidth,
      );
    }

    if (snapWaveProgress > 0.0) {
      ArcadeEffectsPainter.paintSonicSnapShockwave(
        canvas,
        ferrisCenter,
        cradleHalfWidth,
        snapWaveProgress,
      );
    }

    if (_isMagnetActive) {
      final double magnetPulse = (subTickPhase * 3.0) % 1.0;
      for (int r = 0; r < 3; r++) {
        final double phase = (magnetPulse + r / 3.0) % 1.0;
        final double radius = cradleHalfWidth * (0.65 + (1.0 - phase) * 1.15);
        final double alpha = phase * 0.42;
        canvas.drawCircle(
          ferrisCenter,
          radius,
          _stroke(_magnetTeal.withValues(alpha: alpha), 2.2),
        );
      }
    }

    if (_isBubbleAegisActive) {
      final double bubbleRadius = cradleHalfWidth * 0.95;
      canvas.drawCircle(
        ferrisCenter,
        bubbleRadius,
        _shader(
          RadialGradient(
            center: const Alignment(-0.25, -0.3),
            colors: <Color>[
              Colors.white.withValues(alpha: 0.18),
              _aegisSky.withValues(alpha: 0.22),
              _aegisSky.withValues(alpha: 0.38),
            ],
            stops: const <double>[0.0, 0.65, 1.0],
          ).createShader(
            Rect.fromCircle(center: ferrisCenter, radius: bubbleRadius),
          ),
        ),
      );
      canvas.drawCircle(
        ferrisCenter,
        bubbleRadius,
        _stroke(_aegisSky.withValues(alpha: 0.85), 2.2),
      );
      canvas.drawArc(
        Rect.fromCircle(center: ferrisCenter, radius: bubbleRadius * 0.82),
        -math.pi * 0.8,
        math.pi * 0.45,
        false,
        _stroke(Colors.white.withValues(alpha: 0.80), 2.0, StrokeCap.round),
      );
    }
  }

  void _paintFallingOrbsAndBursts(
    Canvas canvas,
    Size size,
    double cx,
    double ferrisY,
  ) {
    for (final item in items) {
      final Offset center = Offset(item.x * size.width, item.y * size.height);
      if (_isMagnetActive && !item.kind.isHazard) {
        final Path pullLine = _sharedPath
          ..reset()
          ..moveTo(center.dx, center.dy)
          ..quadraticBezierTo(
            (center.dx + cx) * 0.5,
            center.dy + (ferrisY - center.dy) * 0.65,
            cx,
            ferrisY,
          );
        canvas.drawPath(
          pullLine,
          _stroke(_magnetTeal.withValues(alpha: 0.28), 1.4),
        );
      }
      ArcadeOrbPainters.paintOrb(canvas, center, item.kind, subTickPhase);
    }

    ArcadeEffectsPainter.paintCatchBursts(canvas, size, bursts, elapsedSec);
  }

  // --- Static backward-compatible delegation methods ---

  static void paintLuminousPearl(Canvas canvas, Offset center) =>
      ArcadeOrbPainters.paintLuminousPearl(canvas, center);

  static void paintGoldenScallopShell(Canvas canvas, Offset center) =>
      ArcadeOrbPainters.paintGoldenScallopShell(canvas, center);

  static void paintCoralStarfish(
    Canvas canvas,
    Offset center,
    double subTickPhase,
  ) =>
      ArcadeOrbPainters.paintCoralStarfish(canvas, center, subTickPhase);

  static void paintSpikySeaUrchinHazard(
    Canvas canvas,
    Offset center,
    double subTickPhase,
  ) =>
      ArcadeOrbPainters.paintSpikySeaUrchinHazard(canvas, center, subTickPhase);

  static void paintMagnetWhirlpool(
    Canvas canvas,
    Offset center,
    double subTickPhase,
  ) =>
      ArcadeOrbPainters.paintMagnetWhirlpool(canvas, center, subTickPhase);

  static void paintTidalFreezeCrystal(
    Canvas canvas,
    Offset center,
    double subTickPhase,
  ) =>
      ArcadeOrbPainters.paintTidalFreezeCrystal(canvas, center, subTickPhase);

  static void paintBubbleAegisOrb(
    Canvas canvas,
    Offset center,
    double subTickPhase,
  ) =>
      ArcadeOrbPainters.paintBubbleAegisOrb(canvas, center, subTickPhase);

  static void paintAmbientBubbles(
    Canvas canvas,
    Size size,
    double subTickPhase,
  ) =>
      ArcadeEffectsPainter.paintAmbientBubbles(canvas, size, subTickPhase);

  static void paintFeverStarlightGlints(
    Canvas canvas,
    Size size,
    double subTickPhase,
  ) =>
      ArcadeEffectsPainter.paintFeverStarlightGlints(
          canvas, size, subTickPhase);

  static void paintStarlightDiamond(
    Canvas canvas,
    Offset center,
    double radius,
    Color color,
  ) =>
      ArcadeEffectsPainter.paintStarlightDiamond(canvas, center, radius, color);

  static void paintSlowMoFrostSnowflakes(
    Canvas canvas,
    Size size,
    double subTickPhase,
  ) =>
      ArcadeEffectsPainter.paintSlowMoFrostSnowflakes(
          canvas, size, subTickPhase);

  static void paintReefEdgeFlora(
    Canvas canvas,
    Size size,
    double subTickPhase,
  ) =>
      ArcadeEffectsPainter.paintReefEdgeFlora(canvas, size, subTickPhase);

  static void paintFloorSeabedShadow(
    Canvas canvas,
    Offset center,
    double halfWidth,
  ) =>
      ArcadeEffectsPainter.paintFloorSeabedShadow(canvas, center, halfWidth);

  static void paintFeverAura(
    Canvas canvas,
    Offset center,
    double halfWidth,
  ) =>
      ArcadeEffectsPainter.paintFeverAura(canvas, center, halfWidth);

  static void paintSonicSnapShockwave(
    Canvas canvas,
    Offset center,
    double cradleHalfWidth,
    double snapWaveProgress,
  ) =>
      ArcadeEffectsPainter.paintSonicSnapShockwave(
        canvas,
        center,
        cradleHalfWidth,
        snapWaveProgress,
      );

  static void paintAnimatedCatchBurst(
    Canvas canvas,
    Offset pos,
    Color color,
    double t,
    double alpha,
  ) =>
      ArcadeEffectsPainter.paintAnimatedCatchBurst(
          canvas, pos, color, t, alpha);

  static void paintBurstLabel(
    Canvas canvas,
    Offset pos,
    String label,
    Color color,
    double t,
    double alpha,
  ) =>
      ArcadeEffectsPainter.paintBurstLabel(canvas, pos, label, color, t, alpha);

  @override
  bool shouldRepaint(covariant TokenCatcherArenaPainter oldDelegate) => true;
}
