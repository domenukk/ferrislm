import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../constants/theme_constants.dart';
import '../models/ferris_cosmetics.dart';

/// Hardware-accelerated vector painter for Ferris's unlockable Hats and Hair
/// in the canonical 1140x1140 SVG coordinate space.
abstract final class FerrisHatHairPainter {
  const FerrisHatHairPainter._();

  static const double canonicalCenter = 600.0;
  static const double hairPivotY = 248.0;
  static const double hairScale = 1.42;
  static const double hatPivotY = 232.0;
  static const double hatScale = 1.48;
  static const double hatHairOffset = -26.0;

  // --- Theme & Style Colors ---
  static const Color crimsonVelvet = Color(0xFF991B1B);
  static const Color goldAccent = Color(0xFFFBBF24);
  static const Color navyCapTop = Color(0xFF1E3A8A);
  static const Color slateVisor = Color(0xFF0F172A);
  static const Color whiteCloth = Color(0xFFF8FAFC);
  static const Color clothOutline = Color(0xFF94A3B8);
  static const Color beardDeepBrown = Color(0xFF431407);
  static const Color beardMidBrown = Color(0xFF7C2D12);
  static const Color beardLightBrown = Color(0xFF9A3412);
  static const Color mustacheColor = Color(0xFFB45309);
  static const Color beanieDarkBand = Color(0xFF1E293B);

  static final Paint _sharedFillPaint = Paint()..style = PaintingStyle.fill;
  static final Paint _sharedStrokePaint = Paint()..style = PaintingStyle.stroke;
  static final Paint _sharedShaderPaint = Paint()..style = PaintingStyle.fill;
  static final Path _sharedPath = Path();

  static final Shader _goldenSpikesShader = const LinearGradient(
    begin: Alignment.topCenter,
    end: Alignment.bottomCenter,
    colors: <Color>[
      Color(0xFFFFE082),
      Color(0xFFF59E0B),
      Color(0xFFD97706),
    ],
  ).createShader(const Rect.fromLTWH(320.0, 85.0, 560.0, 215.0));

  static final Shader _cosmicCurlsShader = const LinearGradient(
    begin: Alignment.topCenter,
    end: Alignment.bottomCenter,
    colors: <Color>[
      Color(0xFFD6BCFA),
      Color(0xFF9F7AEA),
      Color(0xFF6B46C1),
    ],
  ).createShader(const Rect.fromLTWH(330.0, 105.0, 540.0, 220.0));

  static final Shader _captainBeardShader = const LinearGradient(
    begin: Alignment.topCenter,
    end: Alignment.bottomCenter,
    colors: <Color>[
      beardLightBrown,
      beardMidBrown,
      beardDeepBrown,
    ],
  ).createShader(const Rect.fromLTWH(390.0, 560.0, 420.0, 175.0));

  static final Shader _rustCrownShader = const LinearGradient(
    begin: Alignment.topCenter,
    end: Alignment.bottomCenter,
    colors: <Color>[
      Color(0xFFFFF59D),
      ThemeConstants.ferrisAmber,
      Color(0xFFD97706),
    ],
  ).createShader(const Rect.fromLTWH(-145.0, -115.0, 290.0, 150.0));

  static final Shader _wizardHatShader = const LinearGradient(
    begin: Alignment.topLeft,
    end: Alignment.bottomRight,
    colors: <Color>[
      ThemeConstants.ferrisIndigo,
      ThemeConstants.ferrisPurpleDeep,
    ],
  ).createShader(const Rect.fromLTWH(-170.0, -190.0, 340.0, 240.0));

  static final Shader _baseballCapShader = const LinearGradient(
    begin: Alignment.topCenter,
    end: Alignment.bottomCenter,
    colors: <Color>[
      Color(0xFF0284C7),
      Color(0xFF0369A1),
      Color(0xFF075985),
    ],
  ).createShader(const Rect.fromLTWH(-145.0, -106.0, 290.0, 135.0));

  static const Rect _beanieDomeRect =
      Rect.fromLTWH(-122.0, -58.0, 244.0, 136.0);

  static final Shader _propellerBeanieShader = const LinearGradient(
    colors: <Color>[
      ThemeConstants.ferrisCyanGlow,
      ThemeConstants.ferrisAmber,
      ThemeConstants.ferrisPink,
    ],
  ).createShader(_beanieDomeRect);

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

  /// Dispatches hair painting on top of Ferris's carapace.
  static void paintHair(Canvas canvas, FerrisHairVariant hair, double rad) {
    if (hair == FerrisHairVariant.none) return;

    if (hair == FerrisHairVariant.royalLocks) {
      paintCaptainBeard(canvas, rad);
    } else {
      canvas.save();
      canvas.translate(canonicalCenter, hairPivotY);
      canvas.scale(hairScale, hairScale);
      canvas.translate(-canonicalCenter, -hairPivotY);
      switch (hair) {
        case FerrisHairVariant.none:
        case FerrisHairVariant.royalLocks:
          break;
        case FerrisHairVariant.goldenSpikes:
          paintGoldenSpikes(canvas, rad);
        case FerrisHairVariant.cosmicCurls:
          paintCosmicCurls(canvas, rad);
        case FerrisHairVariant.cyberMohawk:
          paintCyberMohawk(canvas, rad);
      }
      canvas.restore();
    }
  }

  /// Dispatches hat painting on top of Ferris's head/hair layers.
  static void paintHat(
    Canvas canvas,
    FerrisHatVariant hat,
    double rad, {
    double hatYOffset = 0.0,
  }) {
    if (hat == FerrisHatVariant.none) return;

    canvas.save();
    canvas.translate(canonicalCenter, hatPivotY + hatYOffset);
    canvas.scale(hatScale, hatScale);
    canvas.translate(-canonicalCenter, -hatPivotY);
    switch (hat) {
      case FerrisHatVariant.none:
        break;
      case FerrisHatVariant.rustCrown:
        paintRustCrown(canvas, rad);
      case FerrisHatVariant.wizardHat:
        paintWizardHat(canvas, rad);
      case FerrisHatVariant.cyberVisor:
        paintStreetBaseballCap(canvas, rad);
      case FerrisHatVariant.chefToque:
        paintChefToque(canvas, rad);
      case FerrisHatVariant.captainCap:
        paintCaptainCap(canvas, rad);
      case FerrisHatVariant.propellerBeanie:
        paintPropellerBeanie(canvas, rad);
    }
    canvas.restore();
  }

  // ===========================================================================
  // Hair Variants
  // ===========================================================================

  static void paintGoldenSpikes(Canvas canvas, double rad) {
    final double sway = math.sin(rad * 2.5) * 7.0;
    final Path surferHair = _sharedPath
      ..reset()
      ..moveTo(338.0, 296.0)
      ..quadraticBezierTo(308.0 + sway, 224.0, 382.0 + sway, 168.0)
      ..lineTo(432.0, 212.0)
      ..quadraticBezierTo(405.0 + sway * 0.8, 118.0, 496.0 + sway, 98.0)
      ..lineTo(525.0, 184.0)
      ..quadraticBezierTo(585.0 + sway * 0.6, 84.0, 668.0 + sway, 92.0)
      ..lineTo(682.0, 182.0)
      ..quadraticBezierTo(758.0 + sway * 0.8, 112.0, 822.0 + sway, 166.0)
      ..lineTo(792.0, 218.0)
      ..quadraticBezierTo(885.0 + sway, 224.0, 862.0, 296.0)
      ..quadraticBezierTo(745.0, 236.0, 600.0, 232.0)
      ..quadraticBezierTo(455.0, 236.0, 338.0, 296.0)
      ..close();

    canvas.drawPath(surferHair, _shader(_goldenSpikesShader));
    canvas.drawPath(
      surferHair,
      _stroke(const Color(0xFFFFFBEB), 4.5, StrokeCap.butt, StrokeJoin.round),
    );
  }

  static void paintCosmicCurls(Canvas canvas, double rad) {
    final double bob = math.sin(rad * 2.0) * 5.0;
    final List<({double x, double y, double r})> puffs =
        <({double x, double y, double r})>[
      (x: 385.0, y: 274.0 + bob, r: 52.0),
      (x: 445.0, y: 226.0 - bob, r: 62.0),
      (x: 522.0, y: 190.0 + bob, r: 68.0),
      (x: 600.0, y: 178.0 - bob, r: 74.0),
      (x: 678.0, y: 190.0 + bob, r: 68.0),
      (x: 755.0, y: 226.0 - bob, r: 62.0),
      (x: 815.0, y: 274.0 + bob, r: 52.0),
    ];

    final Paint curlPaint = _shader(_cosmicCurlsShader);
    final Paint glintPaint = _fill(Colors.white.withValues(alpha: 0.34));
    for (final puff in puffs) {
      canvas.drawCircle(Offset(puff.x, puff.y), puff.r, curlPaint);
      canvas.drawCircle(
        Offset(puff.x - puff.r * 0.25, puff.y - puff.r * 0.25),
        puff.r * 0.28,
        glintPaint,
      );
    }
  }

  static void paintCyberMohawk(Canvas canvas, double rad) {
    final double pulse = 0.88 + 0.12 * math.sin(rad * 4.0);
    final Path fadeBand = _sharedPath
      ..reset()
      ..moveTo(410.0, 265.0)
      ..quadraticBezierTo(600.0, 212.0, 790.0, 265.0)
      ..quadraticBezierTo(600.0, 236.0, 410.0, 265.0)
      ..close();
    canvas.drawPath(fadeBand, _fill(const Color(0xFF1E293B)));

    final List<({double x, double y, double h, Color c})> fins =
        <({double x, double y, double h, Color c})>[
      (x: 472.0, y: 246.0, h: 72.0, c: const Color(0xFF0EA5E9)),
      (x: 520.0, y: 235.0, h: 102.0, c: const Color(0xFFEC4899)),
      (x: 562.0, y: 226.0, h: 128.0, c: const Color(0xFFF43F5E)),
      (x: 600.0, y: 220.0, h: 152.0 * pulse, c: const Color(0xFFF59E0B)),
      (x: 638.0, y: 226.0, h: 128.0, c: const Color(0xFFF43F5E)),
      (x: 680.0, y: 235.0, h: 102.0, c: const Color(0xFFEC4899)),
      (x: 728.0, y: 246.0, h: 72.0, c: const Color(0xFF0EA5E9)),
    ];

    final Paint edgeStroke = _stroke(const Color(0xFFF5E6DE), 3.5);
    for (final fin in fins) {
      final Path blade = _sharedPath
        ..reset()
        ..moveTo(fin.x - 24.0, fin.y)
        ..lineTo(fin.x + 4.0, fin.y - fin.h)
        ..lineTo(fin.x + 26.0, fin.y)
        ..close();
      canvas.drawPath(blade, _fill(fin.c));
      canvas.drawPath(blade, edgeStroke);
    }
  }

  static void paintCaptainBeard(Canvas canvas, double rad) {
    final double sway = math.sin(rad * 2.2) * 5.0;
    final Paint highlightStroke = _stroke(
      const Color(0xFFD97706).withValues(alpha: 0.72),
      4.5,
      StrokeCap.round,
    );

    final Path fullBeard = _sharedPath
      ..reset()
      ..moveTo(426.0, 562.0)
      ..quadraticBezierTo(392.0, 622.0, 438.0 + sway * 0.5, 678.0)
      ..lineTo(484.0 + sway * 0.6, 662.0)
      ..quadraticBezierTo(506.0, 720.0, 552.0 + sway, 732.0)
      ..lineTo(600.0 + sway, 704.0)
      ..lineTo(648.0 + sway, 732.0)
      ..quadraticBezierTo(694.0, 720.0, 716.0 + sway * 0.6, 662.0)
      ..lineTo(762.0 + sway * 0.5, 678.0)
      ..quadraticBezierTo(808.0, 622.0, 774.0, 562.0)
      ..quadraticBezierTo(705.0, 616.0, 600.0, 616.0)
      ..quadraticBezierTo(495.0, 616.0, 426.0, 562.0)
      ..close();
    canvas.drawPath(fullBeard, _shader(_captainBeardShader));
    canvas.drawPath(fullBeard, highlightStroke);

    final Path mustache = _sharedPath
      ..reset()
      ..moveTo(600.0, 536.0)
      ..cubicTo(542.0, 512.0, 455.0, 562.0, 398.0, 526.0)
      ..cubicTo(426.0, 572.0, 525.0, 558.0, 600.0, 548.0)
      ..cubicTo(675.0, 558.0, 774.0, 572.0, 802.0, 526.0)
      ..cubicTo(745.0, 562.0, 658.0, 512.0, 600.0, 536.0)
      ..close();
    canvas.drawPath(mustache, _fill(mustacheColor));
    canvas.drawPath(mustache, highlightStroke);

    final Paint goldRing = _fill(goldAccent);
    canvas.drawRRect(
      RRect.fromRectAndRadius(
        Rect.fromCenter(
          center: Offset(546.0 + sway * 0.8, 690.0),
          width: 32.0,
          height: 12.0,
        ),
        const Radius.circular(5.0),
      ),
      goldRing,
    );
    canvas.drawRRect(
      RRect.fromRectAndRadius(
        Rect.fromCenter(
          center: Offset(654.0 + sway * 0.8, 690.0),
          width: 32.0,
          height: 12.0,
        ),
        const Radius.circular(5.0),
      ),
      goldRing,
    );
  }

  // ===========================================================================
  // Hat Variants
  // ===========================================================================

  static void paintRustCrown(Canvas canvas, double rad) {
    final double bob = math.sin(rad * 2.0) * 4.0;
    canvas.save();
    canvas.translate(canonicalCenter, 212.0 + bob);

    canvas.drawArc(
      Rect.fromCenter(
          center: const Offset(0.0, 10.0), width: 224.0, height: 118.0),
      math.pi,
      math.pi,
      true,
      _fill(crimsonVelvet),
    );

    final Path crownPath = _sharedPath
      ..reset()
      ..moveTo(-124.0, 22.0)
      ..lineTo(-144.0, -78.0)
      ..lineTo(-66.0, -24.0)
      ..lineTo(0.0, -112.0)
      ..lineTo(66.0, -24.0)
      ..lineTo(144.0, -78.0)
      ..lineTo(124.0, 22.0)
      ..quadraticBezierTo(0.0, 36.0, -124.0, 22.0)
      ..close();

    canvas.drawPath(crownPath, _shader(_rustCrownShader));
    canvas.drawPath(
      crownPath,
      _stroke(Colors.white, 5.5, StrokeCap.butt, StrokeJoin.round),
    );

    // Crown jewels
    canvas.drawCircle(
      const Offset(0.0, -24.0),
      16.0,
      _fill(ThemeConstants.ferrisCyanGlow),
    );
    final Paint roseJewel = _fill(ThemeConstants.ferrisRose);
    canvas.drawCircle(const Offset(-70.0, -4.0), 11.0, roseJewel);
    canvas.drawCircle(const Offset(70.0, -4.0), 11.0, roseJewel);

    canvas.restore();
  }

  static void paintWizardHat(Canvas canvas, double rad) {
    final double tipWiggle = math.sin(rad * 2.0) * 12.0;
    canvas.save();
    canvas.translate(canonicalCenter, 222.0);

    final Paint wizardPaint = _shader(_wizardHatShader);
    final Path brim = _sharedPath
      ..reset()
      ..addOval(
        Rect.fromCenter(
          center: const Offset(0.0, 18.0),
          width: 340.0,
          height: 64.0,
        ),
      );
    canvas.drawPath(brim, wizardPaint);

    final Path cone = _sharedPath
      ..reset()
      ..moveTo(-112.0, 14.0)
      ..quadraticBezierTo(-42.0, -145.0, 48.0 + tipWiggle, -182.0)
      ..quadraticBezierTo(78.0 + tipWiggle, -120.0, 112.0, 14.0)
      ..close();
    canvas.drawPath(cone, wizardPaint);

    final Path band = _sharedPath
      ..reset()
      ..moveTo(-108.0, 10.0)
      ..quadraticBezierTo(0.0, 26.0, 108.0, 10.0)
      ..lineTo(102.0, -10.0)
      ..quadraticBezierTo(0.0, 6.0, -102.0, -10.0)
      ..close();
    canvas.drawPath(band, _fill(ThemeConstants.ferrisAmber));

    canvas.drawCircle(
      const Offset(-12.0, -72.0),
      12.0,
      _fill(ThemeConstants.ferrisCyanLight),
    );
    canvas.drawCircle(
      Offset(48.0 + tipWiggle, -182.0),
      11.0,
      _fill(ThemeConstants.ferrisAmber),
    );

    canvas.restore();
  }

  static void paintStreetBaseballCap(Canvas canvas, double rad) {
    final double bob = math.sin(rad * 2.0) * 2.5;
    canvas.save();
    canvas.translate(canonicalCenter, 228.0 + bob);

    final Path dome = _sharedPath
      ..reset()
      ..moveTo(-138.0, 20.0)
      ..cubicTo(-144.0, -74.0, -72.0, -104.0, 0.0, -104.0)
      ..cubicTo(72.0, -104.0, 144.0, -74.0, 138.0, 20.0)
      ..quadraticBezierTo(0.0, 4.0, -138.0, 20.0)
      ..close();
    canvas.drawPath(dome, _shader(_baseballCapShader));

    canvas.drawArc(
      Rect.fromCenter(
          center: const Offset(0.0, 12.0), width: 144.0, height: 228.0),
      math.pi,
      math.pi,
      false,
      _stroke(Colors.white.withValues(alpha: 0.38), 3.0),
    );
    canvas.drawCircle(
      const Offset(0.0, -104.0),
      9.0,
      _fill(goldAccent),
    );

    canvas.drawRRect(
      RRect.fromRectAndRadius(
        Rect.fromCenter(
          center: const Offset(0.0, -42.0),
          width: 68.0,
          height: 38.0,
        ),
        const Radius.circular(11.0),
      ),
      _fill(goldAccent),
    );
    canvas.drawCircle(
      const Offset(0.0, -42.0),
      10.5,
      _fill(slateVisor),
    );

    final Path bill = _sharedPath
      ..reset()
      ..moveTo(-142.0, 18.0)
      ..quadraticBezierTo(0.0, 52.0, 142.0, 18.0)
      ..lineTo(126.0, 2.0)
      ..quadraticBezierTo(0.0, 24.0, -126.0, 2.0)
      ..close();
    canvas.drawPath(bill, _fill(slateVisor));
    canvas.drawPath(
      bill,
      _stroke(const Color(0xFF38BDF8), 3.8),
    );
    canvas.restore();
  }

  static void paintChefToque(Canvas canvas, double rad) {
    final double puffBob = math.sin(rad * 2.0) * 4.0;
    canvas.save();
    canvas.translate(canonicalCenter, 220.0 + puffBob);

    final Paint clothPaint = _fill(whiteCloth);
    final Paint outline = _stroke(clothOutline, 4.2);

    canvas.drawCircle(const Offset(-68.0, -58.0), 54.0, clothPaint);
    canvas.drawCircle(const Offset(-68.0, -58.0), 54.0, outline);
    canvas.drawCircle(const Offset(68.0, -58.0), 54.0, clothPaint);
    canvas.drawCircle(const Offset(68.0, -58.0), 54.0, outline);
    canvas.drawCircle(const Offset(0.0, -78.0), 66.0, clothPaint);
    canvas.drawCircle(const Offset(0.0, -78.0), 66.0, outline);

    final RRect headband = RRect.fromRectAndRadius(
      Rect.fromCenter(
          center: const Offset(0.0, 2.0), width: 215.0, height: 46.0),
      const Radius.circular(12.0),
    );
    canvas.drawRRect(headband, clothPaint);
    canvas.drawRRect(headband, outline);
    canvas.drawRect(
      Rect.fromCenter(
        center: const Offset(0.0, 12.0),
        width: 215.0,
        height: 10.0,
      ),
      _fill(ThemeConstants.ferrisOrangeBase),
    );
    canvas.restore();
  }

  static void paintCaptainCap(Canvas canvas, double rad) {
    canvas.save();
    canvas.translate(canonicalCenter, 220.0);

    final Path visor = _sharedPath
      ..reset()
      ..moveTo(-125.0, 18.0)
      ..quadraticBezierTo(0.0, 52.0, 125.0, 18.0)
      ..lineTo(110.0, -4.0)
      ..quadraticBezierTo(0.0, 12.0, -110.0, -4.0)
      ..close();
    canvas.drawPath(visor, _fill(slateVisor));

    final Path capTop = _sharedPath
      ..reset()
      ..moveTo(-115.0, 6.0)
      ..lineTo(-140.0, -58.0)
      ..quadraticBezierTo(0.0, -96.0, 140.0, -58.0)
      ..lineTo(115.0, 6.0)
      ..close();
    canvas.drawPath(capTop, _fill(navyCapTop));
    canvas.drawPath(
      capTop,
      _stroke(ThemeConstants.ferrisAmber, 4.5),
    );

    canvas.drawCircle(
      const Offset(0.0, -28.0),
      20.0,
      _fill(ThemeConstants.ferrisAmber),
    );
    canvas.drawCircle(
      const Offset(0.0, -28.0),
      12.0,
      _fill(navyCapTop),
    );
    canvas.drawCircle(
      const Offset(0.0, -28.0),
      6.0,
      _fill(ThemeConstants.ferrisAmber),
    );
    canvas.restore();
  }

  static void paintPropellerBeanie(Canvas canvas, double rad) {
    canvas.save();
    canvas.translate(canonicalCenter, 232.0);

    canvas.drawArc(
      _beanieDomeRect,
      math.pi,
      math.pi,
      true,
      _shader(_propellerBeanieShader),
    );
    canvas.drawRRect(
      RRect.fromRectAndRadius(
        Rect.fromCenter(
            center: const Offset(0.0, 10.0), width: 254.0, height: 22.0),
        const Radius.circular(10.0),
      ),
      _fill(beanieDarkBand),
    );

    canvas.drawRect(
      Rect.fromCenter(
        center: const Offset(0.0, -72.0),
        width: 10.0,
        height: 28.0,
      ),
      _fill(ThemeConstants.ferrisAmber),
    );
    final double bladeSpan = 85.0 * math.cos(rad * 8.0);
    canvas.drawOval(
      Rect.fromCenter(
        center: Offset(-bladeSpan * 0.5, -86.0),
        width: bladeSpan.abs().clamp(16.0, 90.0),
        height: 18.0,
      ),
      _fill(ThemeConstants.ferrisRose),
    );
    canvas.drawOval(
      Rect.fromCenter(
        center: Offset(bladeSpan * 0.5, -86.0),
        width: bladeSpan.abs().clamp(16.0, 90.0),
        height: 18.0,
      ),
      _fill(ThemeConstants.ferrisCyanGlow),
    );
    canvas.drawCircle(
      const Offset(0.0, -86.0),
      10.0,
      _fill(Colors.white),
    );
    canvas.restore();
  }
}
