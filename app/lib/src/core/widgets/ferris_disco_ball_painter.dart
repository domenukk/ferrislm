import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/material.dart';

import 'ferris_rave_lighting_painter.dart';

/// 3D Faceted mirror ball rig hanging over Ferris.
///
/// Pre-computes unit-sphere geometry and renders 3D faceted mirror quads
/// with Lambert shading, grout insets, specular hotspot, radial rim shade,
/// metallic mounting cord, and orbiting 4-point twinkle glints.
///
/// All geometry is expressed in the `viewBox="30 -195 1140 1140"` coordinate
/// space of `assets/ferrislm-icon.svg` that `FerrisMascotPainter` paints into.
abstract final class FerrisDiscoBallPainter {
  // ===========================================================================
  // Mirror ball physical dimensions and timing
  // ===========================================================================

  static const double _ballRadius = 64.0;
  static const double _ballApexOffsetY = -18.0;
  static const double _ballMinCenterY = -118.0;
  static const double _ballMaxCenterY = -56.0;
  static const double _ballMinScale = 0.66;
  static const double _ballScaleGrowth = 0.34;
  static const double _ballHoverAmplitude = 8.0;
  static const double _ballHoverFrequency = 2.2;
  static const double _ballSpinRate = 1.45;

  static const int _latitudeBands = 4;
  static const int _longitudeColumns = 12;

  /// Fraction each facet quad keeps when pulled toward its own centroid, so the
  /// dark core reads as grout lines between the mirror tiles.
  static const double _facetInset = 0.9;

  /// Facets whose outward normal is at least this far behind the silhouette are
  /// on the far side of the ball and never drawn.
  static const double _facetCullEpsilon = 0.02;

  /// Exponent applied to the Lambert term; > 1 tightens the lit/unlit falloff.
  static const double _facetShadingGamma = 1.35;

  /// How strongly a lit facet picks up its sweep hue.
  static const double _facetTintWeight = 0.74;

  /// Facets per full palette step as the ball spins, marching the tints around.
  static const double _facetTintScrollRate = 2.2;

  static const double _ballGlowRadiusFactor = 2.4;
  static const double _ballGlowCoreOpacity = 0.52;
  static const double _ballGlowMidOpacity = 0.24;
  static const double _rimShadeOpacity = 0.48;
  static const double _rimShadeInnerStop = 0.62;
  static const double _specularRadiusFactor = 0.46;
  static const double _specularOffsetFactor = 0.52;
  static const double _specularOpacity = 0.88;

  static const int _glintCount = 4;
  static const double _glintOrbitFactor = 0.58;
  static const double _glintRadius = 17.0;
  static const double _glintSpinRate = 2.6;
  static const double _glintOpacity = 0.94;

  static const double _cordWidth = 6.0;
  static const double _cordOpacity = 0.88;
  static const double _mountWidth = 66.0;
  static const double _mountHeight = 16.0;

  // ===========================================================================
  // Pre-computed unit-sphere geometry (built once, reused every frame)
  // ===========================================================================

  static double _latitudeAt(int edgeIndex) =>
      -FerrisRaveSceneAnchors.halfPi + math.pi * edgeIndex / _latitudeBands;

  static double _longitudeAt(int edgeIndex) =>
      FerrisRaveSceneAnchors.twoPi * edgeIndex / _longitudeColumns;

  static final List<double> _latEdgeSin = List<double>.generate(
    _latitudeBands + 1,
    (int i) => math.sin(_latitudeAt(i)),
    growable: false,
  );
  static final List<double> _latEdgeCos = List<double>.generate(
    _latitudeBands + 1,
    (int i) => math.cos(_latitudeAt(i)),
    growable: false,
  );
  static final List<double> _latMidSin = List<double>.generate(
    _latitudeBands,
    (int i) => math.sin((_latitudeAt(i) + _latitudeAt(i + 1)) * 0.5),
    growable: false,
  );
  static final List<double> _latMidCos = List<double>.generate(
    _latitudeBands,
    (int i) => math.cos((_latitudeAt(i) + _latitudeAt(i + 1)) * 0.5),
    growable: false,
  );
  static final List<double> _lonEdgeSin = List<double>.generate(
    _longitudeColumns,
    (int i) => math.sin(_longitudeAt(i)),
    growable: false,
  );
  static final List<double> _lonEdgeCos = List<double>.generate(
    _longitudeColumns,
    (int i) => math.cos(_longitudeAt(i)),
    growable: false,
  );
  static final List<double> _lonMidSin = List<double>.generate(
    _longitudeColumns,
    (int i) => math.sin((_longitudeAt(i) + _longitudeAt(i + 1)) * 0.5),
    growable: false,
  );
  static final List<double> _lonMidCos = List<double>.generate(
    _longitudeColumns,
    (int i) => math.cos((_longitudeAt(i) + _longitudeAt(i + 1)) * 0.5),
    growable: false,
  );

  /// Spin-rotated longitude trig, refilled in place once per frame.
  static final Float64List _spunEdgeSin = Float64List(_longitudeColumns);
  static final Float64List _spunMidSin = Float64List(_longitudeColumns);
  static final Float64List _spunMidCos = Float64List(_longitudeColumns);

  /// Key light direction in screen space (`-y` is up, `+z` is toward viewer).
  static const double _lightX = -0.42;
  static const double _lightY = -0.66;
  static const double _lightZ = 0.62;
  static final double _lightScale = 1.0 /
      math.sqrt(_lightX * _lightX + _lightY * _lightY + _lightZ * _lightZ);

  // ===========================================================================
  // Reusable paint paths and paints
  // ===========================================================================

  static final Path _facetPath = Path();

  static final Paint _fillPaint = Paint()..style = PaintingStyle.fill;
  static final Paint _gradientPaint = Paint()..style = PaintingStyle.fill;
  static final Paint _cordPaint = Paint()
    ..style = PaintingStyle.stroke
    ..strokeWidth = _cordWidth
    ..strokeCap = StrokeCap.round;

  // ===========================================================================
  // Public mirror ball API
  // ===========================================================================

  /// Where the mirror ball hangs for a chain apex at [apexPos] on frame [rad].
  static Offset resolveBallCenter({
    required Offset apexPos,
    required double rad,
  }) =>
      Offset(
        apexPos.dx.clamp(460.0, 740.0),
        (apexPos.dy + _ballApexOffsetY)
                .clamp(_ballMinCenterY, _ballMaxCenterY) +
            math.sin(rad * _ballHoverFrequency) * _ballHoverAmplitude,
      );

  /// Paints the faceted mirror ball, its hanging cord, and its luminous bloom.
  static void paintDiscoBall({
    required Canvas canvas,
    required Offset apexPos,
    required double rad,
    required double intensity,
  }) {
    final Offset center = resolveBallCenter(apexPos: apexPos, rad: rad);
    final double radius =
        _ballRadius * (_ballMinScale + _ballScaleGrowth * intensity);
    final double spin = rad * _ballSpinRate;

    _paintCord(canvas, center, radius, intensity);
    _paintBallGlow(canvas, center, radius, intensity);

    _fillPaint.color =
        FerrisRavePalette.ballCoreColor.withValues(alpha: intensity);
    canvas.drawCircle(center, radius, _fillPaint);

    _paintFacets(canvas, center, radius, spin, intensity);
    _paintRimShade(canvas, center, radius, intensity);
    _paintSpecular(canvas, center, radius, intensity);
    _paintGlints(canvas, center, radius, spin, intensity);
  }

  // ===========================================================================
  // Mirror ball rendering internals
  // ===========================================================================

  static void _paintCord(
    Canvas canvas,
    Offset center,
    double radius,
    double intensity,
  ) {
    final double topY = center.dy - radius;
    _cordPaint.color = FerrisRavePalette.mountColor
        .withValues(alpha: _cordOpacity * intensity);
    canvas.drawLine(
      Offset(center.dx, FerrisRaveSceneAnchors.sceneTopY),
      Offset(center.dx, topY),
      _cordPaint,
    );
    _fillPaint.color =
        FerrisRavePalette.mountColor.withValues(alpha: intensity);
    canvas.drawRect(
      Rect.fromCenter(
        center: Offset(
          center.dx,
          FerrisRaveSceneAnchors.sceneTopY + _mountHeight * 0.5,
        ),
        width: _mountWidth,
        height: _mountHeight,
      ),
      _fillPaint,
    );
  }

  static void _paintBallGlow(
    Canvas canvas,
    Offset center,
    double radius,
    double intensity,
  ) {
    final double glowRadius = radius * _ballGlowRadiusFactor;
    final Rect glowRect = Rect.fromCircle(center: center, radius: glowRadius);
    _gradientPaint.shader = RadialGradient(
      colors: <Color>[
        FerrisRavePalette.amber
            .withValues(alpha: _ballGlowCoreOpacity * intensity),
        FerrisRavePalette.coral
            .withValues(alpha: _ballGlowMidOpacity * intensity),
        Colors.transparent,
      ],
      stops: const <double>[0.0, 0.46, 1.0],
    ).createShader(glowRect);
    canvas.drawCircle(center, glowRadius, _gradientPaint);
  }

  static void _paintFacets(
    Canvas canvas,
    Offset center,
    double radius,
    double spin,
    double intensity,
  ) {
    final double sinSpin = math.sin(spin);
    final double cosSpin = math.cos(spin);
    for (int col = 0; col < _longitudeColumns; col++) {
      _spunEdgeSin[col] =
          _lonEdgeSin[col] * cosSpin + _lonEdgeCos[col] * sinSpin;
      _spunMidSin[col] = _lonMidSin[col] * cosSpin + _lonMidCos[col] * sinSpin;
      _spunMidCos[col] = _lonMidCos[col] * cosSpin - _lonMidSin[col] * sinSpin;
    }

    final int tintStep = (spin * _facetTintScrollRate).floor();

    for (int band = 0; band < _latitudeBands; band++) {
      final double topY = center.dy - radius * _latEdgeSin[band];
      final double bottomY = center.dy - radius * _latEdgeSin[band + 1];
      final double topSpan = radius * _latEdgeCos[band];
      final double bottomSpan = radius * _latEdgeCos[band + 1];
      final double midSin = _latMidSin[band];
      final double midCos = _latMidCos[band];

      for (int col = 0; col < _longitudeColumns; col++) {
        final double facing = midCos * _spunMidCos[col];
        if (facing <= _facetCullEpsilon) {
          continue;
        }
        final int nextCol = (col + 1) % _longitudeColumns;

        final double lambert = math.max(
          0.0,
          (midCos * _spunMidSin[col] * _lightX +
                  -midSin * _lightY +
                  facing * _lightZ) *
              _lightScale,
        );
        final double shade = math.pow(lambert, _facetShadingGamma).toDouble();
        final Color tint = FerrisRavePalette.sweepPalette[
            (band + col + tintStep) % FerrisRavePalette.sweepPalette.length];
        final Color lit = Color.lerp(
          FerrisRavePalette.facetShadowColor,
          FerrisRavePalette.facetHighlightColor,
          shade,
        )!;

        _fillPaint.color = Color.lerp(
          lit,
          tint,
          _facetTintWeight * lambert,
        )!
            .withValues(alpha: intensity);

        final double topLeftX = center.dx + topSpan * _spunEdgeSin[col];
        final double topRightX = center.dx + topSpan * _spunEdgeSin[nextCol];
        final double bottomRightX =
            center.dx + bottomSpan * _spunEdgeSin[nextCol];
        final double bottomLeftX = center.dx + bottomSpan * _spunEdgeSin[col];
        final double centroidX =
            (topLeftX + topRightX + bottomRightX + bottomLeftX) * 0.25;
        final double centroidY = (topY + bottomY) * 0.5;

        _facetPath.reset();
        _facetPath.moveTo(
          _inset(topLeftX, centroidX),
          _inset(topY, centroidY),
        );
        _facetPath.lineTo(
          _inset(topRightX, centroidX),
          _inset(topY, centroidY),
        );
        _facetPath.lineTo(
          _inset(bottomRightX, centroidX),
          _inset(bottomY, centroidY),
        );
        _facetPath.lineTo(
          _inset(bottomLeftX, centroidX),
          _inset(bottomY, centroidY),
        );
        _facetPath.close();
        canvas.drawPath(_facetPath, _fillPaint);
      }
    }
  }

  static double _inset(double value, double centroid) =>
      centroid + (value - centroid) * _facetInset;

  static void _paintRimShade(
    Canvas canvas,
    Offset center,
    double radius,
    double intensity,
  ) {
    final Rect ballRect = Rect.fromCircle(center: center, radius: radius);
    _gradientPaint.shader = RadialGradient(
      colors: <Color>[
        Colors.transparent,
        FerrisRavePalette.ballCoreColor
            .withValues(alpha: _rimShadeOpacity * intensity),
      ],
      stops: const <double>[_rimShadeInnerStop, 1.0],
    ).createShader(ballRect);
    canvas.drawCircle(center, radius, _gradientPaint);
  }

  static void _paintSpecular(
    Canvas canvas,
    Offset center,
    double radius,
    double intensity,
  ) {
    final Offset hotSpot = Offset(
      center.dx + _lightX * _lightScale * radius * _specularOffsetFactor,
      center.dy + _lightY * _lightScale * radius * _specularOffsetFactor,
    );
    final double hotRadius = radius * _specularRadiusFactor;
    final Rect hotRect = Rect.fromCircle(center: hotSpot, radius: hotRadius);
    _gradientPaint.shader = RadialGradient(
      colors: <Color>[
        Colors.white.withValues(alpha: _specularOpacity * intensity),
        FerrisRavePalette.facetHighlightColor
            .withValues(alpha: _ballGlowMidOpacity * intensity),
        Colors.transparent,
      ],
      stops: const <double>[0.0, 0.42, 1.0],
    ).createShader(hotRect);
    canvas.drawCircle(hotSpot, hotRadius, _gradientPaint);
  }

  static void _paintGlints(
    Canvas canvas,
    Offset center,
    double radius,
    double spin,
    double intensity,
  ) {
    for (int i = 0; i < _glintCount; i++) {
      final double angle = spin * _glintSpinRate +
          i * FerrisRaveSceneAnchors.twoPi / _glintCount;
      final double twinkle = (0.5 + 0.5 * math.sin(angle)).clamp(0.0, 1.0);
      if (twinkle <= _facetCullEpsilon) {
        continue;
      }
      final Offset at = Offset(
        center.dx + math.cos(angle) * radius * _glintOrbitFactor,
        center.dy + math.sin(angle * 0.5) * radius * _glintOrbitFactor,
      );
      _drawFourPointStar(
        canvas,
        at,
        _glintRadius * twinkle,
        Colors.white.withValues(alpha: _glintOpacity * twinkle * intensity),
      );
    }
  }

  static void _drawFourPointStar(
    Canvas canvas,
    Offset center,
    double radius,
    Color color,
  ) {
    _facetPath.reset();
    _facetPath.moveTo(center.dx, center.dy - radius);
    _facetPath.quadraticBezierTo(
        center.dx, center.dy, center.dx + radius, center.dy);
    _facetPath.quadraticBezierTo(
        center.dx, center.dy, center.dx, center.dy + radius);
    _facetPath.quadraticBezierTo(
        center.dx, center.dy, center.dx - radius, center.dy);
    _facetPath.quadraticBezierTo(
        center.dx, center.dy, center.dx, center.dy - radius);
    _facetPath.close();
    _fillPaint.color = color;
    canvas.drawPath(_facetPath, _fillPaint);
  }
}
