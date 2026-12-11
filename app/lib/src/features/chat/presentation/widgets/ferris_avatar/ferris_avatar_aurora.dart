import 'dart:math' as math;
import 'package:flutter/material.dart';

import 'package:ferrislm_app/src/core/constants/theme_constants.dart';

/// Custom painter rendering a glowing upper aurora arc synced with Ferris's MoE chain.
class ChainAuroraArcPainter extends CustomPainter {
  static const double _minVisibleIntensity = 0.01;
  static const double _twoPi = math.pi * 2.0;
  static const double _sweepOscillationAmplitude = 0.35;
  static const double _outerHaloStrokeWidth = 6.0;
  static const double _coreArcStrokeWidth = 2.6;
  static const double _outerHaloAlphaScale = 0.28;
  static const double _coreArcAlphaScale = 0.85;
  static const double _arcInset = 1.0;
  static const double _arcStartAngle = math.pi * 1.08;
  static const double _arcSweepAngle = math.pi * 0.84;
  static const double _gradientStartAngle = math.pi * 0.9;
  static const double _gradientEndAngle = math.pi * 2.1;
  static const int _rotationBucketCount = 24;
  static const int _maxCachedShaders = 48;

  static final Paint _arcPaint = Paint()
    ..style = PaintingStyle.stroke
    ..strokeCap = StrokeCap.round;

  static final Map<(int, int, int), Shader> _sweepShaderCache =
      <(int, int, int), Shader>{};

  static Shader _resolveSweepShader(Rect rect, double sweepShift) {
    final int widthKey = (rect.width * 2.0).round();
    final int heightKey = (rect.height * 2.0).round();
    final double normalized = (sweepShift + _sweepOscillationAmplitude) /
        (2.0 * _sweepOscillationAmplitude);
    final int rotBucket = (normalized * (_rotationBucketCount - 1))
        .round()
        .clamp(0, _rotationBucketCount - 1);
    final (int, int, int) key = (widthKey, heightKey, rotBucket);
    final Shader? cached = _sweepShaderCache[key];
    if (cached != null) {
      return cached;
    }
    final double quantizedShift = -_sweepOscillationAmplitude +
        (rotBucket / (_rotationBucketCount - 1)) *
            (2.0 * _sweepOscillationAmplitude);
    final Shader created = SweepGradient(
      startAngle: _gradientStartAngle,
      endAngle: _gradientEndAngle,
      transform: GradientRotation(quantizedShift),
      colors: const <Color>[
        ThemeConstants.ferrisCyanGlow,
        ThemeConstants.ferrisPurple,
        ThemeConstants.ferrisAmber,
        ThemeConstants.ferrisCyanGlow,
      ],
    ).createShader(Offset.zero & Size(widthKey / 2.0, heightKey / 2.0));
    if (_sweepShaderCache.length >= _maxCachedShaders) {
      _sweepShaderCache.remove(_sweepShaderCache.keys.first);
    }
    _sweepShaderCache[key] = created;
    return created;
  }

  final double intensity;
  final double phase;

  const ChainAuroraArcPainter({
    required this.intensity,
    required this.phase,
  });

  @override
  void paint(Canvas canvas, Size size) {
    if (intensity <= _minVisibleIntensity || size.isEmpty) {
      return;
    }

    final double clampedIntensity = intensity.clamp(0.0, 1.0);
    final Rect rect = Offset.zero & size;
    final Rect arcRect = rect.deflate(_arcInset);
    final double sweepShift =
        math.sin(phase * _twoPi) * _sweepOscillationAmplitude;
    final Shader shader = _resolveSweepShader(rect, sweepShift);

    // Layered flat-alpha outer halo + core stroke (avoids Gaussian MaskFilter.blur).
    _arcPaint
      ..shader = shader
      ..strokeWidth = _outerHaloStrokeWidth * clampedIntensity
      ..color = Color.fromRGBO(
        255,
        255,
        255,
        (_outerHaloAlphaScale * clampedIntensity).clamp(0.0, 1.0),
      );
    canvas.drawArc(
      arcRect,
      _arcStartAngle,
      _arcSweepAngle,
      false,
      _arcPaint,
    );

    _arcPaint
      ..strokeWidth = _coreArcStrokeWidth * clampedIntensity
      ..color = Color.fromRGBO(
        255,
        255,
        255,
        (_coreArcAlphaScale * clampedIntensity).clamp(0.0, 1.0),
      );
    canvas.drawArc(
      arcRect,
      _arcStartAngle,
      _arcSweepAngle,
      false,
      _arcPaint,
    );
  }

  @override
  bool shouldRepaint(covariant ChainAuroraArcPainter oldDelegate) {
    if (oldDelegate.intensity <= _minVisibleIntensity &&
        intensity <= _minVisibleIntensity) {
      return false;
    }
    return oldDelegate.intensity != intensity || oldDelegate.phase != phase;
  }
}
