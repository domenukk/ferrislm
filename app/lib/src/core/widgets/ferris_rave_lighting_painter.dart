import 'dart:math' as math;

import 'package:flutter/material.dart';

import 'ferris_disco_ball_painter.dart';

/// Crab Rave stage lighting palette — vivid multi-hue Crab Rave lasers,
/// sweeping floor pools, stardust speckles, and mirror-ball facets.
abstract final class FerrisRavePalette {
  static const Color coral = Color(0xFFFF6B35);
  static const Color amber = Color(0xFFFACC15);
  static const Color seaGlass = Color(0xFF2DD4BF);
  static const Color aqua = Color(0xFF00F0FF);
  static const Color magenta = Color(0xFFFF2A85);
  static const Color violet = Color(0xFFA855F7);

  /// Hues swept by the beams, floor pools, facets, and speckles in sweep order.
  static const List<Color> sweepPalette = <Color>[
    aqua,
    magenta,
    amber,
    violet,
    seaGlass,
    coral,
  ];

  /// Deep indigo-oxblood a mirror facet falls back to when it faces away from the key light.
  static const Color facetShadowColor = Color(0xFF241332);

  /// Crisp prismatic white of a mirror facet catching the key light head on.
  static const Color facetHighlightColor = Color(0xFFFFFFFF);

  /// Deep midnight core showing through the grout between facets.
  static const Color ballCoreColor = Color(0xFF12091C);

  /// Metallic tone of the ball's hanging cord and ceiling mount.
  static const Color mountColor = Color(0xFF7C638A);
}

/// Scene coordinate anchors for the Crab Rave stage in the viewBox coordinate system.
abstract final class FerrisRaveSceneAnchors {
  static const double twoPi = 2.0 * math.pi;
  static const double halfPi = math.pi / 2.0;
  static const double sceneCenterX = 600.0;
  static const double sceneTopY = -195.0;
  static const double floorY = 806.0;
}

/// Crab Rave stage lighting rig: rotating colored laser beams, sweeping
/// floor pools, and drifting light speckles thrown across the scene.
///
/// All geometry is expressed in the `viewBox="30 -195 1140 1140"` coordinate
/// space of `assets/ferrislm-icon.svg` that `FerrisMascotPainter` paints into.
///
/// Every draw call is scaled by a single [intensity] in `0.0 .. 1.0`, so the
/// whole rig grows, brightens, dims, and shrinks smoothly.
abstract final class FerrisRaveLightingPainter {
  // ===========================================================================
  // Beams, floor pools, and speckles constants
  // ===========================================================================

  static const int _beamCount = 6;
  static const double _beamSweepRate = 1.25;
  static const double _beamHalfAngle = 0.11;
  static const double _beamFlutterAmplitude = 0.028;
  static const double _beamFlutterRate = 3.2;
  static const double _beamLength = 980.0;
  static const double _beamCoreOpacity = 0.52;
  static const double _beamMidOpacity = 0.22;
  static const double _beamCoreStop = 0.12;
  static const double _beamMidStop = 0.54;

  static const double _floorPoolWidth = 260.0;
  static const double _floorPoolHeight = 56.0;
  static const double _floorPoolSpread = 420.0;
  static const double _floorPoolSweepRate = 1.6;
  static const double _floorPoolOpacity = 0.36;

  static const double _floorSpeckleSpread = 520.0;
  static const double _floorSpeckleBand = 96.0;
  static const double _carapaceSpeckleSpreadX = 290.0;
  static const double _carapaceSpeckleSpreadY = 150.0;
  static const Offset _carapaceSpeckleCenter = Offset(600.0, 402.0);

  static const double _speckleRadius = 7.5;
  static const double _speckleRadiusJitter = 0.55;
  static const double _speckleDriftAmplitude = 46.0;
  static const double _speckleDriftRate = 1.8;
  static const double _speckleTwinkleRate = 4.2;
  static const double _speckleTwinklePhase = 0.9;
  static const double _speckleBaseOpacity = 0.22;
  static const double _speckleTwinkleOpacity = 0.40;

  /// Unit-square scatter of the floor speckles, `x`/`y` in `-1.0 .. 1.0`.
  static const List<Offset> _floorSpeckleSeeds = <Offset>[
    Offset(-0.94, -0.62),
    Offset(-0.71, 0.34),
    Offset(-0.52, -0.18),
    Offset(-0.33, 0.71),
    Offset(-0.12, -0.48),
    Offset(0.06, 0.22),
    Offset(0.24, -0.76),
    Offset(0.41, 0.52),
    Offset(0.58, -0.09),
    Offset(0.76, 0.66),
    Offset(0.89, -0.38),
    Offset(-0.62, 0.88),
  ];

  /// Unit-square scatter of the speckles crawling over Ferris's carapace.
  static const List<Offset> _carapaceSpeckleSeeds = <Offset>[
    Offset(-0.78, -0.22),
    Offset(-0.46, 0.38),
    Offset(-0.18, -0.54),
    Offset(0.09, 0.14),
    Offset(0.37, -0.36),
    Offset(0.64, 0.44),
    Offset(0.85, -0.12),
    Offset(-0.05, 0.66),
  ];

  // ===========================================================================
  // Reusable paint paths and paints
  // ===========================================================================

  static final Path _beamPath = Path();

  static final Paint _additivePaint = Paint()
    ..style = PaintingStyle.fill
    ..blendMode = BlendMode.plus;
  static final Paint _beamPaint = Paint()
    ..style = PaintingStyle.fill
    ..blendMode = BlendMode.plus;
  static final Paint _poolPaint = Paint()
    ..style = PaintingStyle.fill
    ..blendMode = BlendMode.plus;

  // ===========================================================================
  // Public stage lighting API
  // ===========================================================================

  /// Paints everything that belongs *behind* Ferris: the rotating beams, the
  /// sweeping floor pools, and the drifting floor speckles.
  static void paintStageLights({
    required Canvas canvas,
    required Offset apexPos,
    required double rad,
    required double intensity,
  }) {
    final Offset center = FerrisDiscoBallPainter.resolveBallCenter(
      apexPos: apexPos,
      rad: rad,
    );
    _paintBeams(canvas, center, rad, intensity);
    _paintFloorPools(canvas, rad, intensity);
    _paintSpeckles(
      canvas: canvas,
      seeds: _floorSpeckleSeeds,
      origin: const Offset(
        FerrisRaveSceneAnchors.sceneCenterX,
        FerrisRaveSceneAnchors.floorY,
      ),
      spreadX: _floorSpeckleSpread,
      spreadY: _floorSpeckleBand,
      rad: rad,
      intensity: intensity,
    );
  }

  /// Paints light speckles crawling over Ferris's shell.
  ///
  /// Must be called from inside the body's pose transform so the dots ride
  /// along with the carapace instead of sliding off it while Ferris scuttles.
  static void paintCarapaceSpeckles({
    required Canvas canvas,
    required double rad,
    required double intensity,
  }) =>
      _paintSpeckles(
        canvas: canvas,
        seeds: _carapaceSpeckleSeeds,
        origin: _carapaceSpeckleCenter,
        spreadX: _carapaceSpeckleSpreadX,
        spreadY: _carapaceSpeckleSpreadY,
        rad: rad,
        intensity: intensity,
      );

  // ===========================================================================
  // Private stage lighting rendering helpers
  // ===========================================================================

  static void _paintBeams(
    Canvas canvas,
    Offset center,
    double rad,
    double intensity,
  ) {
    final Rect reach = Rect.fromCircle(center: center, radius: _beamLength);
    final double sweep = rad * _beamSweepRate;

    for (int i = 0; i < _beamCount; i++) {
      final double angle =
          sweep + i * FerrisRaveSceneAnchors.twoPi / _beamCount;
      final double halfAngle = _beamHalfAngle +
          math.sin(rad * _beamFlutterRate + i) * _beamFlutterAmplitude;
      final Color hue = FerrisRavePalette
          .sweepPalette[i % FerrisRavePalette.sweepPalette.length];

      _beamPath.reset();
      _beamPath.moveTo(center.dx, center.dy);
      _beamPath.lineTo(
        center.dx + math.cos(angle - halfAngle) * _beamLength,
        center.dy + math.sin(angle - halfAngle) * _beamLength,
      );
      _beamPath.lineTo(
        center.dx + math.cos(angle + halfAngle) * _beamLength,
        center.dy + math.sin(angle + halfAngle) * _beamLength,
      );
      _beamPath.close();

      _beamPaint.shader = RadialGradient(
        colors: <Color>[
          hue.withValues(alpha: _beamCoreOpacity * intensity),
          hue.withValues(alpha: _beamMidOpacity * intensity),
          Colors.transparent,
        ],
        stops: const <double>[_beamCoreStop, _beamMidStop, 1.0],
      ).createShader(reach);
      canvas.drawPath(_beamPath, _beamPaint);
    }
  }

  static void _paintFloorPools(Canvas canvas, double rad, double intensity) {
    for (int i = 0; i < FerrisRavePalette.sweepPalette.length; i++) {
      final double sweep = rad * _floorPoolSweepRate +
          i *
              FerrisRaveSceneAnchors.twoPi /
              FerrisRavePalette.sweepPalette.length;
      final Offset at = Offset(
        FerrisRaveSceneAnchors.sceneCenterX +
            math.sin(sweep) * _floorPoolSpread,
        FerrisRaveSceneAnchors.floorY +
            math.cos(sweep) * _floorPoolHeight * 0.5,
      );
      _poolPaint.color = FerrisRavePalette.sweepPalette[i]
          .withValues(alpha: _floorPoolOpacity * intensity);
      canvas.drawOval(
        Rect.fromCenter(
          center: at,
          width: _floorPoolWidth,
          height: _floorPoolHeight,
        ),
        _poolPaint,
      );
    }
  }

  static void _paintSpeckles({
    required Canvas canvas,
    required List<Offset> seeds,
    required Offset origin,
    required double spreadX,
    required double spreadY,
    required double rad,
    required double intensity,
  }) {
    for (int i = 0; i < seeds.length; i++) {
      final Offset seed = seeds[i];
      final double drift =
          math.sin(rad * _speckleDriftRate + i) * _speckleDriftAmplitude;
      final double twinkle = 0.5 +
          0.5 * math.sin(rad * _speckleTwinkleRate + i * _speckleTwinklePhase);
      final Offset at = Offset(
        origin.dx + seed.dx * spreadX + drift,
        origin.dy + seed.dy * spreadY,
      );
      _additivePaint.color = FerrisRavePalette
          .sweepPalette[i % FerrisRavePalette.sweepPalette.length]
          .withValues(
        alpha: (_speckleBaseOpacity + _speckleTwinkleOpacity * twinkle) *
            intensity,
      );
      canvas.drawCircle(
        at,
        _speckleRadius *
            (1.0 - _speckleRadiusJitter + twinkle * _speckleRadiusJitter),
        _additivePaint,
      );
    }
  }
}
