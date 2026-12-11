import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../constants/theme_constants.dart';
import '../models/ferris_cosmetics.dart';

/// Hardware-accelerated vector painter for Ferris's unlockable Accessories
/// (Wings, Shades, Bowtie, Monocle) and upgraded Catenary Chain/Apex Crystals.
abstract final class FerrisAccessoryChainPainter {
  const FerrisAccessoryChainPainter._();

  static const Color darkFrame = Color(0xFF0F172A);
  static const Color cyanRim = Color(0xFF38BDF8);
  static const Color goldAccent = Color(0xFFFBBF24);
  static const Color collarWhite = Color(0xFFF8FAFC);
  static const Color collarBorder = Color(0xFFCBD5E1);
  static const Color bowRoseBorder = Color(0xFFFFE4E6);
  static const Color chainGold = Color(0xFFD49B54);
  static const Color chainCyberTeal = Color(0xFF8C9E9A);
  static const Color chainRuby = Color(0xFFC25953);

  static final Paint _sharedFillPaint = Paint()..style = PaintingStyle.fill;
  static final Paint _sharedStrokePaint = Paint()..style = PaintingStyle.stroke;
  static final Path _sharedPath = Path();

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

  /// Paints background cosmetics that sit behind Ferris's carapace shell
  /// (such as bioluminescent Mecha Reef Wings).
  static void paintBehindCarapace({
    required Canvas canvas,
    required FerrisAccessoryVariant accessory,
    required double rad,
  }) {
    if (accessory == FerrisAccessoryVariant.tensorWings) {
      paintTensorReefWings(canvas, rad);
    }
  }

  /// Dispatches foreground accessory painting (shades, bowtie, monocle).
  static void paintAccessory({
    required Canvas canvas,
    required FerrisAccessoryVariant accessory,
    required double rad,
    double legRockAngle = 0.0,
  }) {
    switch (accessory) {
      case FerrisAccessoryVariant.none:
      case FerrisAccessoryVariant.classicChain:
      case FerrisAccessoryVariant.tensorWings:
        break;
      case FerrisAccessoryVariant.pixelShades:
        paintPixelShades(canvas, rad);
      case FerrisAccessoryVariant.silkBowtie:
        paintSilkBowtie(canvas, rad, legRockAngle: legRockAngle);
      case FerrisAccessoryVariant.sirMonocle:
        paintBrassMonocle(canvas, rad);
    }
  }

  /// Paints upgraded MoE catenary chain links, node rings/stars/gears, and
  /// upgraded 3D Apex Crystals held between Ferris's claws.
  static void paintChainAndApexUpgrade({
    required Canvas canvas,
    required FerrisAccessoryVariant accessory,
    required List<Offset> chainNodes,
    required Offset apexPos,
    required double rad,
  }) {
    if (chainNodes.length < 2) return;
    switch (accessory) {
      case FerrisAccessoryVariant.none:
      case FerrisAccessoryVariant.classicChain:
        break;
      case FerrisAccessoryVariant.pixelShades:
        paintCyberMatrixChainUpgrade(canvas, chainNodes, apexPos, rad);
      case FerrisAccessoryVariant.silkBowtie:
        paintRubyFiligreeChainUpgrade(canvas, chainNodes, apexPos, rad);
      case FerrisAccessoryVariant.sirMonocle:
        paintStarlightAstrolabeChainUpgrade(canvas, chainNodes, apexPos, rad);
      case FerrisAccessoryVariant.tensorWings:
        paintMoltenRustForgeChainUpgrade(canvas, chainNodes, apexPos, rad);
    }
  }

  // ===========================================================================
  // Accessory Renderers
  // ===========================================================================

  static void paintTensorReefWings(Canvas canvas, double rad) {
    final double flap = math.sin(rad * 3.0) * 0.06;
    for (final double dir in const <double>[-1.0, 1.0]) {
      canvas.save();
      canvas.translate(600.0 + dir * 246.0, 318.0);
      canvas.rotate(dir * (-0.10 + flap));
      canvas.scale(dir, 1.0);

      const List<({double w, double h, double y, double rot, Color fill})>
          blades = <({double w, double h, double y, double rot, Color fill})>[
        (
          w: 256.0,
          h: 68.0,
          y: -136.0,
          rot: -0.34,
          fill: Color(0xFF38BDF8),
        ),
        (
          w: 224.0,
          h: 60.0,
          y: -70.0,
          rot: -0.15,
          fill: Color(0xFF0EA5E9),
        ),
        (
          w: 186.0,
          h: 52.0,
          y: -6.0,
          rot: 0.04,
          fill: Color(0xFFFBBF24),
        ),
      ];

      for (final blade in blades) {
        canvas.save();
        canvas.translate(0.0, blade.y);
        canvas.rotate(blade.rot);
        final Path feather = _sharedPath
          ..reset()
          ..moveTo(0.0, -blade.h * 0.35)
          ..quadraticBezierTo(
              blade.w * 0.62, -blade.h * 0.72, blade.w, -blade.h * 0.12)
          ..quadraticBezierTo(
              blade.w * 0.58, blade.h * 0.55, 0.0, blade.h * 0.35)
          ..close();
        canvas.drawPath(
          feather,
          _fill(blade.fill.withValues(alpha: 0.90)),
        );
        canvas.drawPath(
          feather,
          _stroke(
              const Color(0xFFFEF08A), 4.0, StrokeCap.butt, StrokeJoin.round),
        );
        canvas.drawLine(
          const Offset(18.0, 0.0),
          Offset(blade.w * 0.76, -blade.h * 0.08),
          _stroke(Colors.white.withValues(alpha: 0.75), 3.5, StrokeCap.round),
        );
        canvas.restore();
      }
      canvas.restore();
    }
  }

  static void paintPixelShades(Canvas canvas, double rad) {
    final Paint framePaint = _fill(darkFrame);
    canvas.drawRRect(
      RRect.fromRectAndRadius(
        const Rect.fromLTWH(338.0, 426.0, 524.0, 14.0),
        const Radius.circular(6.0),
      ),
      framePaint,
    );
    final RRect leftLens = RRect.fromRectAndRadius(
      const Rect.fromLTWH(412.0, 418.0, 166.0, 88.0),
      const Radius.circular(12.0),
    );
    final RRect rightLens = RRect.fromRectAndRadius(
      const Rect.fromLTWH(622.0, 418.0, 166.0, 88.0),
      const Radius.circular(12.0),
    );
    canvas.drawRRect(leftLens, framePaint);
    canvas.drawRRect(rightLens, framePaint);
    final Paint rimPaint = _stroke(cyanRim, 4.8);
    canvas.drawRRect(leftLens, rimPaint);
    canvas.drawRRect(rightLens, rimPaint);

    canvas.drawRRect(
      RRect.fromRectAndRadius(
        const Rect.fromLTWH(568.0, 424.0, 64.0, 10.0),
        const Radius.circular(4.0),
      ),
      _fill(goldAccent),
    );

    final Paint glintPaint = _fill(Colors.white.withValues(alpha: 0.92));
    for (final double baseX in const <double>[438.0, 648.0]) {
      canvas.drawRect(Rect.fromLTWH(baseX, 434.0, 20.0, 20.0), glintPaint);
      canvas.drawRect(
        Rect.fromLTWH(baseX + 20.0, 454.0, 20.0, 20.0),
        glintPaint,
      );
    }
  }

  static void paintSilkBowtie(
    Canvas canvas,
    double rad, {
    double legRockAngle = 0.0,
  }) {
    final double bob = math.sin(rad * 2.0) * 2.0;
    canvas.save();
    canvas.translate(600.0, 626.0 + bob);
    canvas.rotate(legRockAngle * 0.35);

    for (final double dir in const <double>[-1.0, 1.0]) {
      final Path wing = _sharedPath
        ..reset()
        ..moveTo(dir * 98.0, -14.0)
        ..lineTo(dir * 16.0, 2.0)
        ..lineTo(dir * 48.0, 28.0)
        ..close();
      canvas.drawPath(wing, _fill(collarWhite));
      canvas.drawPath(wing, _stroke(collarBorder, 3.2));
    }

    final Path bow = _sharedPath
      ..reset()
      ..moveTo(0.0, 0.0)
      ..lineTo(-64.0, -28.0)
      ..quadraticBezierTo(-80.0, 0.0, -64.0, 28.0)
      ..lineTo(64.0, -28.0)
      ..quadraticBezierTo(80.0, 0.0, 64.0, 28.0)
      ..close();
    canvas.drawPath(bow, _fill(ThemeConstants.ferrisRose));
    canvas.drawPath(bow, _stroke(bowRoseBorder, 3.2));
    canvas.drawRRect(
      RRect.fromRectAndRadius(
        Rect.fromCenter(center: Offset.zero, width: 24.0, height: 28.0),
        const Radius.circular(7.0),
      ),
      _fill(goldAccent),
    );
    canvas.restore();
  }

  static void paintBrassMonocle(Canvas canvas, double rad) {
    const Offset rightEye = Offset(705.0, 465.0);
    canvas.drawCircle(
      rightEye,
      78.0,
      _fill(ThemeConstants.ferrisCyanLight.withValues(alpha: 0.24)),
    );
    canvas.drawLine(
      Offset(rightEye.dx - 34.0, rightEye.dy - 36.0),
      Offset(rightEye.dx - 8.0, rightEye.dy - 54.0),
      _stroke(Colors.white.withValues(alpha: 0.80), 6.0, StrokeCap.round),
    );
    canvas.drawCircle(
      rightEye,
      78.0,
      _stroke(ThemeConstants.ferrisAmber, 10.0),
    );
    canvas.drawRRect(
      RRect.fromRectAndRadius(
        Rect.fromCenter(
          center: Offset(rightEye.dx + 82.0, rightEye.dy + 6.0),
          width: 16.0,
          height: 22.0,
        ),
        const Radius.circular(4.0),
      ),
      _fill(ThemeConstants.ferrisAmber),
    );

    final Path chain = _sharedPath
      ..reset()
      ..moveTo(784.0, 476.0)
      ..quadraticBezierTo(824.0, 536.0, 856.0, 548.0);
    canvas.drawPath(
      chain,
      _stroke(ThemeConstants.ferrisAmber, 5.5, StrokeCap.round),
    );
  }

  // ===========================================================================
  // Catenary Chain & Apex Crystal Upgrades
  // ===========================================================================

  static void paintMoltenRustForgeChainUpgrade(
    Canvas canvas,
    List<Offset> nodes,
    Offset apex,
    double rad,
  ) {
    final Paint ringStroke = _stroke(chainGold, 3.8);
    for (final Offset p in nodes) {
      canvas.drawCircle(p, 22.0, ringStroke);
    }
  }

  static void paintCyberMatrixChainUpgrade(
    Canvas canvas,
    List<Offset> nodes,
    Offset apex,
    double rad,
  ) {
    final Paint neonStroke = _stroke(chainCyberTeal, 4.0);
    for (final Offset p in nodes) {
      canvas.drawRect(
        Rect.fromCenter(center: p, width: 34.0, height: 34.0),
        neonStroke,
      );
    }
    canvas.drawCircle(apex, 58.0, _stroke(chainCyberTeal, 4.5));
  }

  static void paintRubyFiligreeChainUpgrade(
    Canvas canvas,
    List<Offset> nodes,
    Offset apex,
    double rad,
  ) {
    for (final Offset p in nodes) {
      final Path diamond = _sharedPath
        ..reset()
        ..moveTo(p.dx, p.dy - 20.0)
        ..lineTo(p.dx + 18.0, p.dy)
        ..lineTo(p.dx, p.dy + 20.0)
        ..lineTo(p.dx - 18.0, p.dy)
        ..close();
      canvas.drawPath(diamond, _fill(chainRuby));
      canvas.drawPath(diamond, _stroke(chainGold, 3.0));
    }
    canvas.drawCircle(apex, 56.0, _stroke(chainRuby, 4.5));
  }

  static void paintStarlightAstrolabeChainUpgrade(
    Canvas canvas,
    List<Offset> nodes,
    Offset apex,
    double rad,
  ) {
    final Paint goldStroke = _stroke(chainGold, 3.5);
    for (final Offset p in nodes) {
      canvas.drawCircle(p, 20.0, goldStroke);
    }
    canvas.save();
    canvas.translate(apex.dx, apex.dy);
    canvas.rotate(rad * 2.0);
    canvas.drawOval(
      Rect.fromCenter(center: Offset.zero, width: 124.0, height: 48.0),
      _stroke(chainGold, 4.5),
    );
    canvas.restore();
  }
}
