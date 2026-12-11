import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../constants/theme_constants.dart';
import '../models/ferris_mood.dart';
import 'ferris_painter_kinematics.dart';

/// Vector painter for the AI Attention Halo Chain, MoE Expert Nodes,
/// Traveling Token Orb, and Apex 3D Crystal / Supernova rig.
///
/// Nodes 0 and 7 of the Attention Halo Chain physically anchor to Ferris's
/// left and right pincer tips. When claws move during idle breathing, typing,
/// slinky hops, or crab rave, the catenary spline, nodes, and apex float and
/// oscillate organically with the mascot.
class FerrisHaloChainPainter {
  const FerrisHaloChainPainter._();

  static const int chainNodeCount = 8;

  /// Colors of the 8 MoE Routed Expert Nodes along the catenary chain.
  static const List<Color> haloNodeColors = <Color>[
    ThemeConstants.ferrisCyanGlow,
    ThemeConstants.ferrisBlueLight,
    ThemeConstants.ferrisIndigo,
    ThemeConstants.ferrisPurple,
    ThemeConstants.ferrisPink,
    ThemeConstants.ferrisRose,
    ThemeConstants.ferrisOrangeLight,
    ThemeConstants.ferrisAmber,
  ];

  // ===========================================================================
  // Pre-computed Static Geometry & Shaders (Zero-Allocation 120Hz Hot Loop)
  // ===========================================================================

  static final Path crystalTopFace = Path()
    ..moveTo(0.0, -64.0)
    ..lineTo(64.0, -27.0)
    ..lineTo(0.0, 10.0)
    ..lineTo(-64.0, -27.0)
    ..close();

  static final Path crystalLeftFace = Path()
    ..moveTo(-64.0, -27.0)
    ..lineTo(0.0, 10.0)
    ..lineTo(0.0, 82.0)
    ..lineTo(-64.0, 45.0)
    ..close();

  static final Path crystalRightFace = Path()
    ..moveTo(0.0, 10.0)
    ..lineTo(64.0, -27.0)
    ..lineTo(64.0, 45.0)
    ..lineTo(0.0, 82.0)
    ..close();

  static final Path crystalLightningPath = Path()
    ..moveTo(5.0, -46.0)
    ..lineTo(-14.0, -25.0)
    ..lineTo(-2.0, -25.0)
    ..lineTo(-7.0, -9.0)
    ..lineTo(14.0, -30.0)
    ..lineTo(2.0, -30.0)
    ..close();

  static final Paint crystalLightningPaint = Paint()
    ..style = PaintingStyle.fill
    ..color = Colors.white;

  static final Paint crystalTopPaint = Paint()
    ..shader = const LinearGradient(
      colors: <Color>[
        ThemeConstants.ferrisCyanLight,
        ThemeConstants.ferrisCyanGlow,
      ],
    ).createShader(const Rect.fromLTWH(-64.0, -64.0, 128.0, 74.0));

  static final Paint crystalLeftPaint = Paint()
    ..shader = const LinearGradient(
      begin: Alignment.topCenter,
      end: Alignment.bottomCenter,
      colors: <Color>[
        ThemeConstants.ferrisBlueDark,
        ThemeConstants.ferrisBlueDeep,
      ],
    ).createShader(const Rect.fromLTWH(-64.0, -27.0, 64.0, 109.0));

  static final Paint crystalRightPaint = Paint()
    ..shader = const LinearGradient(
      begin: Alignment.topCenter,
      end: Alignment.bottomCenter,
      colors: <Color>[
        ThemeConstants.ferrisPurpleDark,
        ThemeConstants.ferrisPurpleDeep,
      ],
    ).createShader(const Rect.fromLTWH(0.0, -27.0, 64.0, 109.0));

  static final Paint crystalEdgePaint = Paint()
    ..style = PaintingStyle.stroke
    ..strokeWidth = 3.2
    ..strokeJoin = StrokeJoin.round
    ..color = Colors.white;

  static final Paint _sharedFillPaint = Paint()..style = PaintingStyle.fill;
  static final Paint _sharedStrokePaint = Paint()..style = PaintingStyle.stroke;
  static final Paint _sharedShaderPaint = Paint()..style = PaintingStyle.fill;

  static const Rect _unitCircleRect = Rect.fromLTRB(-1.0, -1.0, 1.0, 1.0);
  static const double _cubicControlTension = 0.18;
  static const double _ribbonSpanQuantizeStep = 4.0;
  static const int _maxRibbonSpanCacheEntries = 24;
  static const int _shimmerCenterBuckets = 24;
  static const int _shimmerEnergyBuckets = 4;
  static const int _maxShimmerCacheEntries = 64;
  static const double _shimmerMinCenter = 0.08;
  static const double _shimmerMaxCenter = 0.92;
  static const double _shimmerBaseSpan = 0.16;
  static const double _shimmerEnergySpanFactor = 0.12;
  static const double _shimmerInnerStopFactor = 0.45;

  /// Reusable catenary spline path reset in place each frame to eliminate heap allocations.
  static final Path _reusableChainSplinePath = Path();

  static final Shader _anchorGlowUnitShader = RadialGradient(
    colors: <Color>[
      Colors.white.withValues(alpha: 0.95),
      ThemeConstants.ferrisCyanGlow.withValues(alpha: 0.80),
      ThemeConstants.ferrisOrangeBright.withValues(alpha: 0.48),
      Colors.transparent,
    ],
  ).createShader(_unitCircleRect);

  static final List<Shader> _nodeHaloUnitShaders =
      List<Shader>.generate(haloNodeColors.length, (int i) {
    final Color nodeColor = haloNodeColors[i];
    return RadialGradient(
      colors: <Color>[
        nodeColor.withValues(alpha: 0.88),
        nodeColor.withValues(alpha: 0.38),
        Colors.transparent,
      ],
    ).createShader(_unitCircleRect);
  }, growable: false);

  static final Shader _trailGlowUnitShader = RadialGradient(
    colors: <Color>[
      Colors.white.withValues(alpha: 0.45),
      ThemeConstants.ferrisCyanGlow.withValues(alpha: 0.35),
      Colors.transparent,
    ],
  ).createShader(_unitCircleRect);

  static final Shader _orbGlowUnitShader = RadialGradient(
    colors: <Color>[
      Colors.white.withValues(alpha: 0.95),
      ThemeConstants.ferrisCyanGlow.withValues(alpha: 0.85),
      ThemeConstants.ferrisPurple.withValues(alpha: 0.38),
      Colors.transparent,
    ],
    stops: const <double>[0.0, 0.28, 0.65, 1.0],
  ).createShader(_unitCircleRect);

  static final Shader _supernovaGlowUnitShader = RadialGradient(
    colors: <Color>[
      Colors.white.withValues(alpha: 0.75),
      ThemeConstants.ferrisCyanGlow.withValues(alpha: 0.65),
      ThemeConstants.ferrisPurple.withValues(alpha: 0.35),
      Colors.transparent,
    ],
    stops: const <double>[0.0, 0.32, 0.68, 1.0],
  ).createShader(_unitCircleRect);

  static final Map<Color, Shader> _crystalGlowUnitShaders = <Color, Shader>{};
  static final Map<(int, int), Shader> _rainbowSpanShaders =
      <(int, int), Shader>{};
  static final Map<(int, int), Shader> _bloomSpanShaders =
      <(int, int), Shader>{};
  static final Map<(int, int, int, int), Shader> _shimmerSpanShaders =
      <(int, int, int, int), Shader>{};

  static Shader _crystalGlowShaderForColor(Color accent) {
    return _crystalGlowUnitShaders.putIfAbsent(
      accent,
      () => RadialGradient(
        colors: <Color>[
          accent.withValues(alpha: 0.92),
          ThemeConstants.ferrisIndigoMuted.withValues(alpha: 0.30),
          Colors.transparent,
        ],
      ).createShader(_unitCircleRect),
    );
  }

  static (int, int, Rect) _quantizeHorizontalSpan(
    Offset leftTip,
    Offset rightTip,
  ) {
    final double minX = math.min(leftTip.dx, rightTip.dx);
    final double maxX = math.max(leftTip.dx, rightTip.dx);
    final int qLeft = (minX / _ribbonSpanQuantizeStep).round();
    final int qRight = math.max(
      qLeft + 1,
      (maxX / _ribbonSpanQuantizeStep).round(),
    );
    final Rect rect = Rect.fromLTRB(
      qLeft * _ribbonSpanQuantizeStep,
      0.0,
      qRight * _ribbonSpanQuantizeStep,
      1.0,
    );
    return (qLeft, qRight, rect);
  }

  static Shader _resolveRainbowSpanShader(int qLeft, int qRight, Rect rect) {
    final (int, int) key = (qLeft, qRight);
    final Shader? cached = _rainbowSpanShaders[key];
    if (cached != null) {
      return cached;
    }
    final Shader created =
        const LinearGradient(colors: haloNodeColors).createShader(rect);
    if (_rainbowSpanShaders.length >= _maxRibbonSpanCacheEntries) {
      _rainbowSpanShaders.remove(_rainbowSpanShaders.keys.first);
    }
    _rainbowSpanShaders[key] = created;
    return created;
  }

  static Shader _resolveBloomSpanShader(int qLeft, int qRight, Rect rect) {
    final (int, int) key = (qLeft, qRight);
    final Shader? cached = _bloomSpanShaders[key];
    if (cached != null) {
      return cached;
    }
    final Shader created = LinearGradient(
      colors: <Color>[
        ThemeConstants.ferrisCyanGlow.withValues(alpha: 0.55),
        ThemeConstants.ferrisPurple.withValues(alpha: 0.45),
        ThemeConstants.ferrisAmber.withValues(alpha: 0.55),
      ],
    ).createShader(rect);
    if (_bloomSpanShaders.length >= _maxRibbonSpanCacheEntries) {
      _bloomSpanShaders.remove(_bloomSpanShaders.keys.first);
    }
    _bloomSpanShaders[key] = created;
    return created;
  }

  static Shader _resolveShimmerSpanShader(
    int qLeft,
    int qRight,
    Rect rect,
    double shimmerCenter,
    double lightEnergy,
  ) {
    final double normCenter = (shimmerCenter - _shimmerMinCenter) /
        (_shimmerMaxCenter - _shimmerMinCenter);
    final int centerBucket = (normCenter * (_shimmerCenterBuckets - 1))
        .round()
        .clamp(0, _shimmerCenterBuckets - 1);
    final int energyBucket =
        (lightEnergy.clamp(0.0, 1.0) * (_shimmerEnergyBuckets - 1))
            .round()
            .clamp(0, _shimmerEnergyBuckets - 1);
    final (int, int, int, int) key = (
      qLeft,
      qRight,
      centerBucket,
      energyBucket,
    );
    final Shader? cached = _shimmerSpanShaders[key];
    if (cached != null) {
      return cached;
    }
    final double qCenter = _shimmerMinCenter +
        (centerBucket / (_shimmerCenterBuckets - 1)) *
            (_shimmerMaxCenter - _shimmerMinCenter);
    final double qEnergy = energyBucket / (_shimmerEnergyBuckets - 1);
    final double qSpan = _shimmerBaseSpan + _shimmerEnergySpanFactor * qEnergy;
    final double wingAlpha = (0.45 + 0.40 * qEnergy).clamp(0.0, 0.95);
    final double coreAlpha = (0.75 + 0.20 * qEnergy).clamp(0.0, 1.0);
    final Shader created = LinearGradient(
      colors: <Color>[
        Colors.white.withValues(alpha: 0.0),
        ThemeConstants.ferrisCyanGlow.withValues(alpha: wingAlpha),
        Colors.white.withValues(alpha: coreAlpha),
        ThemeConstants.ferrisAmber.withValues(alpha: wingAlpha),
        Colors.white.withValues(alpha: 0.0),
      ],
      stops: <double>[
        (qCenter - qSpan).clamp(0.0, 1.0),
        (qCenter - qSpan * _shimmerInnerStopFactor).clamp(0.0, 1.0),
        qCenter,
        (qCenter + qSpan * _shimmerInnerStopFactor).clamp(0.0, 1.0),
        (qCenter + qSpan).clamp(0.0, 1.0),
      ],
    ).createShader(rect);
    if (_shimmerSpanShaders.length >= _maxShimmerCacheEntries) {
      _shimmerSpanShaders.remove(_shimmerSpanShaders.keys.first);
    }
    _shimmerSpanShaders[key] = created;
    return created;
  }

  static Path _buildReusableChainSpline(List<Offset> nodes) {
    final Path path = _reusableChainSplinePath..reset();
    if (nodes.isEmpty) {
      return path;
    }
    path.moveTo(nodes.first.dx, nodes.first.dy);
    for (int i = 0; i < nodes.length - 1; i++) {
      final Offset p0 = i > 0 ? nodes[i - 1] : nodes[i];
      final Offset p1 = nodes[i];
      final Offset p2 = nodes[i + 1];
      final Offset p3 = i + 2 < nodes.length ? nodes[i + 2] : p2;
      path.cubicTo(
        p1.dx + (p2.dx - p0.dx) * _cubicControlTension,
        p1.dy + (p2.dy - p0.dy) * _cubicControlTension,
        p2.dx - (p3.dx - p1.dx) * _cubicControlTension,
        p2.dy - (p3.dy - p1.dy) * _cubicControlTension,
        p2.dx,
        p2.dy,
      );
    }
    return path;
  }

  static void _drawUnitRadialGlow(
    Canvas canvas,
    Offset center,
    double radius,
    Shader unitShader, [
    double alphaScale = 1.0,
  ]) {
    final double clampedAlpha = alphaScale.clamp(0.0, 1.0);
    if (radius <= 0.0 || clampedAlpha <= 0.0) {
      return;
    }
    canvas.save();
    canvas.translate(center.dx, center.dy);
    canvas.scale(radius, radius);
    _sharedShaderPaint
      ..shader = unitShader
      ..color = Color.fromRGBO(255, 255, 255, clampedAlpha);
    canvas.drawCircle(Offset.zero, 1.0, _sharedShaderPaint);
    canvas.restore();
  }

  static Paint _fill(Color color) {
    _sharedFillPaint.color = color;
    return _sharedFillPaint;
  }

  static Paint _stroke(
    Color color,
    double width, [
    StrokeCap cap = StrokeCap.butt,
  ]) {
    _sharedStrokePaint
      ..shader = null
      ..color = color
      ..strokeWidth = width
      ..strokeCap = cap;
    return _sharedStrokePaint;
  }

  static Paint _strokeShader(
    Shader s,
    double width, {
    StrokeCap cap = StrokeCap.round,
    double alphaScale = 1.0,
  }) {
    _sharedStrokePaint
      ..color = Color.fromRGBO(255, 255, 255, alphaScale.clamp(0.0, 1.0))
      ..strokeWidth = width
      ..strokeCap = cap
      ..shader = s;
    return _sharedStrokePaint;
  }

  /// Linearly interpolates the traveling token orb position along the catenary chain spline.
  static Offset interpolateOrbOnChain(
    List<Offset> nodes,
    double param,
    double slinkyBlendWeight,
  ) {
    final double clampedParam = param.clamp(0.0, 7.0);
    final int lowerIdx = clampedParam.floor().clamp(0, 6);
    final int upperIdx = (lowerIdx + 1).clamp(0, 7);
    final double frac = clampedParam - lowerIdx;
    final Offset n0 = nodes[lowerIdx];
    final Offset n1 = nodes[upperIdx];
    final double arcHeight = 24.0 + 41.0 * slinkyBlendWeight;
    final double hopArc = -math.sin(frac * math.pi) * arcHeight;
    return Offset(
      n0.dx + (n1.dx - n0.dx) * frac,
      n0.dy + (n1.dy - n0.dy) * frac + hopArc,
    );
  }

  /// Paints the multi-pass physical catenary halo chain, 8 MoE expert nodes, comet trail,
  /// and the active traveling token orb with photon motes.
  static void paintPhysicalChainAndOrb({
    required Canvas canvas,
    required List<Offset> nodes,
    required double rad,
    required double orbParam,
    required Offset leftTip,
    required Offset rightTip,
    required Offset apexPos,
    FerrisPhysicsState? physicsState,
    FerrisSecretMode secretMode = FerrisSecretMode.none,
    FerrisMood mood = FerrisMood.idle,
  }) {
    final Path chainSpline = _buildReusableChainSpline(nodes);

    final double supernovaWeight = physicsState != null
        ? physicsState.supernovaBlend
        : (secretMode == FerrisSecretMode.supernovaOrb ? 1.0 : 0.0);
    final double slinkyWeight = physicsState != null
        ? physicsState.slinkyBlend
        : (secretMode == FerrisSecretMode.slinkyCascade ? 1.0 : 0.0);
    final double lightEnergy = physicsState != null
        ? physicsState.chainLightEnergy
        : (secretMode != FerrisSecretMode.none
            ? 1.0
            : (mood.hasHappyEyes ? 0.65 : 0.25));
    final double lightPulse =
        physicsState != null ? physicsState.lightPulsePhase : rad * 2.0;

    _paintChainSplineRibbon(
      canvas: canvas,
      chainSpline: chainSpline,
      leftTip: leftTip,
      rightTip: rightTip,
      supernovaWeight: supernovaWeight,
      lightEnergy: lightEnergy,
      lightPulse: lightPulse,
    );
    _paintChainNodes(
      canvas: canvas,
      nodes: nodes,
      orbParam: orbParam,
      supernovaWeight: supernovaWeight,
      lightEnergy: lightEnergy,
      lightPulse: lightPulse,
    );
    _paintTravelingOrbAndTrail(
      canvas: canvas,
      nodes: nodes,
      orbParam: orbParam,
      slinkyWeight: slinkyWeight,
      lightEnergy: lightEnergy,
      lightPulse: lightPulse,
      physicsState: physicsState,
    );
  }

  static void _paintChainSplineRibbon({
    required Canvas canvas,
    required Path chainSpline,
    required Offset leftTip,
    required Offset rightTip,
    required double supernovaWeight,
    required double lightEnergy,
    required double lightPulse,
  }) {
    final (int qLeft, int qRight, Rect spanRect) = _quantizeHorizontalSpan(
      leftTip,
      rightTip,
    );
    final double bloomWidth =
        30.0 + 18.0 * lightEnergy + 12.0 * supernovaWeight;
    final double bloomOpacity =
        (0.22 + 0.36 * lightEnergy + 0.22 * supernovaWeight).clamp(0.0, 0.88);
    canvas.drawPath(
      chainSpline,
      _strokeShader(
        _resolveBloomSpanShader(qLeft, qRight, spanRect),
        bloomWidth,
        alphaScale: bloomOpacity,
      ),
    );

    canvas.drawPath(
      chainSpline,
      _strokeShader(
        _resolveRainbowSpanShader(qLeft, qRight, spanRect),
        18.0 + 8.0 * supernovaWeight + 3.0 * lightEnergy,
      ),
    );

    final double shimmerCenter = (0.5 + 0.42 * math.sin(lightPulse)).clamp(
      _shimmerMinCenter,
      _shimmerMaxCenter,
    );
    canvas.drawPath(
      chainSpline,
      _strokeShader(
        _resolveShimmerSpanShader(
          qLeft,
          qRight,
          spanRect,
          shimmerCenter,
          lightEnergy,
        ),
        10.0 + 5.0 * lightEnergy,
      ),
    );

    canvas.drawPath(
      chainSpline,
      _stroke(
        Colors.white.withValues(
          alpha: (0.82 + 0.16 * lightEnergy).clamp(0.0, 1.0),
        ),
        4.5 + 1.5 * lightEnergy,
        StrokeCap.round,
      ),
    );

    final double anchorRadius = 40.0 + 18.0 * lightEnergy;
    final double anchorAlpha =
        ((0.55 + 0.30 * lightEnergy) / 0.95).clamp(0.0, 1.0);
    _drawUnitRadialGlow(
      canvas,
      leftTip,
      anchorRadius,
      _anchorGlowUnitShader,
      anchorAlpha,
    );
    _drawUnitRadialGlow(
      canvas,
      rightTip,
      anchorRadius,
      _anchorGlowUnitShader,
      anchorAlpha,
    );
  }

  static void _paintChainNodes({
    required Canvas canvas,
    required List<Offset> nodes,
    required double orbParam,
    required double supernovaWeight,
    required double lightEnergy,
    required double lightPulse,
  }) {
    for (int i = 0; i < nodes.length; i++) {
      final Offset pos = nodes[i];
      final Color nodeColor = haloNodeColors[i];

      final double distToOrb = (orbParam - i).abs();
      final double orbProximity = math.max(0.0, 1.0 - distToOrb * 0.85);
      final double wavePulse =
          0.5 + 0.5 * math.sin(lightPulse * 1.5 - i * 0.65);
      final double nodeGlow =
          (orbProximity * 0.75 + wavePulse * lightEnergy * 0.45).clamp(
        0.0,
        1.25,
      );
      final double nodeScale =
          1.0 + orbProximity * 0.42 + supernovaWeight * 0.28 + nodeGlow * 0.14;

      final double haloRadius = (38.0 + 20.0 * nodeGlow) * nodeScale;
      final double haloAlpha =
          ((0.42 + 0.32 * nodeGlow) / 0.88).clamp(0.0, 1.0);
      _drawUnitRadialGlow(
        canvas,
        pos,
        haloRadius,
        _nodeHaloUnitShaders[i],
        haloAlpha,
      );

      canvas.drawCircle(pos, 21.0 * nodeScale, _fill(nodeColor));
      canvas.drawCircle(
        pos,
        21.0 * nodeScale,
        _stroke(Colors.white, 4.0),
      );
      canvas.drawCircle(
        pos,
        (8.0 + 3.0 * nodeGlow) * nodeScale,
        _fill(Colors.white),
      );

      if (nodeGlow > 0.48) {
        final double flareScale = ((nodeGlow - 0.48) / 0.77).clamp(0.0, 1.0) *
            (14.0 + 8.0 * lightEnergy);
        FerrisPhysicsState.drawFourPointStar(
          canvas,
          pos,
          flareScale,
          Colors.white.withValues(alpha: 0.92),
        );
      }
    }
  }

  static void _paintTravelingOrbAndTrail({
    required Canvas canvas,
    required List<Offset> nodes,
    required double orbParam,
    required double slinkyWeight,
    required double lightEnergy,
    required double lightPulse,
    required FerrisPhysicsState? physicsState,
  }) {
    if (physicsState != null) {
      final List<double> trail = physicsState.orbTrailParams;
      for (int t = trail.length - 1; t >= 0; t--) {
        final double trailFactor = (trail.length - t) / (trail.length + 1.0);
        final Offset trailPos = interpolateOrbOnChain(
          nodes,
          trail[t],
          slinkyWeight,
        );
        final double trailRadius =
            (12.0 + 16.0 * trailFactor) * (0.75 + 0.35 * lightEnergy);
        _drawUnitRadialGlow(
          canvas,
          trailPos,
          trailRadius,
          _trailGlowUnitShader,
          trailFactor,
        );
      }
    }

    final Offset orbPos = interpolateOrbOnChain(nodes, orbParam, slinkyWeight);
    final double orbGlowRadius = 40.0 + 14.0 * lightEnergy;

    _drawUnitRadialGlow(
      canvas,
      orbPos,
      orbGlowRadius,
      _orbGlowUnitShader,
    );

    canvas.drawCircle(
      orbPos,
      15.0 + 2.5 * lightEnergy,
      _fill(Colors.white),
    );

    for (int m = 0; m < 2; m++) {
      final double moteAngle = lightPulse * 2.5 + m * math.pi;
      final double orbitDist = 22.0 + 6.0 * math.sin(lightPulse + m);
      final Offset motePos = Offset(
        orbPos.dx + math.cos(moteAngle) * orbitDist,
        orbPos.dy + math.sin(moteAngle) * orbitDist * 0.68,
      );
      canvas.drawCircle(
        motePos,
        4.2 + 1.8 * lightEnergy,
        _fill(
          m == 0
              ? ThemeConstants.ferrisAmber.withValues(alpha: 0.92)
              : ThemeConstants.ferrisCyanGlow.withValues(alpha: 0.92),
        ),
      );
    }
  }

  /// Paints the floating 3D Apex Crystal or Supernova cosmic halo rings above the catenary arch.
  static void paintApexCrystalOrSupernova({
    required Canvas canvas,
    required Offset apexPos,
    required double rad,
    double raveIntensity = 0.0,
    FerrisPhysicsState? physicsState,
    FerrisSecretMode secretMode = FerrisSecretMode.none,
    FerrisMood mood = FerrisMood.idle,
  }) {
    if (raveIntensity >= 0.98) {
      return;
    }
    final double supernovaWeight = physicsState != null
        ? physicsState.supernovaBlend
        : (secretMode == FerrisSecretMode.supernovaOrb ? 1.0 : 0.0);
    final double lightEnergy = physicsState != null
        ? physicsState.chainLightEnergy
        : (mood.hasHappyEyes ? 0.65 : 0.25);
    final double lightPulse =
        physicsState != null ? physicsState.lightPulsePhase : rad * 2.0;

    final double floatY = math.sin(rad * 2.0) * 12.0;
    final Offset center = Offset(apexPos.dx, apexPos.dy + floatY);

    if (supernovaWeight > 0.01) {
      _paintSupernovaHaloRings(
        canvas: canvas,
        center: center,
        supernovaWeight: supernovaWeight,
        lightPulse: lightPulse,
      );
    }

    final double crystalFade = (1.0 - raveIntensity).clamp(0.0, 1.0);
    canvas.save();
    canvas.translate(center.dx, center.dy);
    canvas.rotate(math.sin(rad * 2.0) * 0.09);
    final double crystalScale =
        (1.0 + 0.08 * lightEnergy + 0.08 * supernovaWeight) * crystalFade;
    canvas.scale(crystalScale, crystalScale);

    final double crystalGlowAlpha =
        ((0.55 + 0.28 * lightEnergy) / 0.92).clamp(0.0, 1.0);
    _drawUnitRadialGlow(
      canvas,
      Offset.zero,
      95.0 + 22.0 * lightEnergy,
      _crystalGlowShaderForColor(mood.accentColor),
      crystalGlowAlpha,
    );

    canvas.drawPath(crystalTopFace, crystalTopPaint);
    canvas.drawPath(crystalLeftFace, crystalLeftPaint);
    canvas.drawPath(crystalRightFace, crystalRightPaint);
    canvas.drawPath(crystalTopFace, crystalEdgePaint);
    canvas.drawPath(crystalLeftFace, crystalEdgePaint);
    canvas.drawPath(crystalRightFace, crystalEdgePaint);
    canvas.drawPath(crystalLightningPath, crystalLightningPaint);

    if (lightEnergy > 0.25) {
      final double sparkOpacity = ((lightEnergy - 0.25) / 0.75).clamp(0.0, 1.0);
      final Paint sparkPaint = _fill(
        ThemeConstants.ferrisAmber.withValues(alpha: sparkOpacity * 0.9),
      );
      for (int s = 0; s < 6; s++) {
        final double angle = s * (math.pi / 3.0) + lightPulse * 0.5;
        final double dist = 82.0 + math.sin(lightPulse + s) * 12.0;
        canvas.drawCircle(
          Offset(math.cos(angle) * dist, math.sin(angle) * dist),
          4.8 + 2.2 * sparkOpacity,
          sparkPaint,
        );
      }
    }

    canvas.restore();
  }

  static void _paintSupernovaHaloRings({
    required Canvas canvas,
    required Offset center,
    required double supernovaWeight,
    required double lightPulse,
  }) {
    final double snAlpha = supernovaWeight.clamp(0.0, 1.0);
    final double radius = 135.0 * (0.75 + 0.25 * snAlpha);
    _drawUnitRadialGlow(
      canvas,
      center,
      radius,
      _supernovaGlowUnitShader,
      snAlpha,
    );

    final double ringPhase = (lightPulse / (2.0 * math.pi)) % 1.0;
    canvas.drawCircle(
      center,
      55.0 + ringPhase * 95.0,
      _stroke(
        ThemeConstants.ferrisCyanGlow.withValues(
          alpha: (1.0 - ringPhase) * 0.85 * snAlpha,
        ),
        5.0 * (1.0 - ringPhase) * snAlpha,
      ),
    );
  }
}
