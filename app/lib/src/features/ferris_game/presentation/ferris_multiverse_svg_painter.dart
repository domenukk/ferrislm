import 'dart:math' as math;

import 'package:flutter/material.dart';

import 'ferris_pocket_models.dart';

export 'ferris_pocket_models.dart';
export 'ferris_pocket_pixel_emblems.dart';

part 'ferris_multiverse_gameboy_sprites.dart';

/// Pure SVG-path & 8-Bit Game Boy pixel-art painter for all 12 Multiverse
/// Pocket Crabs & LLM Mascots (8 Crabs + Tensor LLaMA + Dart Humming-Drake +
/// eBPF Tux-Emperor + Async Gopher-Mech), with Evolution Stage visual upgrades.
class FerrisMultiverseSvgPainter extends CustomPainter {
  final MultiverseFerrisId species;
  final double phase;
  final bool flipHorizontal;
  final bool retroLcdTint;
  final bool isBackSprite;
  final int evolutionStage;
  const FerrisMultiverseSvgPainter({
    required this.species,
    this.phase = 0.0,
    this.flipHorizontal = false,
    this.retroLcdTint = false,
    this.isBackSprite = false,
    this.evolutionStage = 1,
  });
  static final Paint _sharedFillPaint = Paint()..style = PaintingStyle.fill;
  static final Paint _sharedStrokePaint = Paint()..style = PaintingStyle.stroke;
  static final Paint _sharedShaderPaint = Paint()..style = PaintingStyle.fill;
  static final Paint _sharedPixelPaint = Paint()..isAntiAlias = false;
  static final Path _sharedPath = Path();
  static final Map<Color, Shader> _carapaceShaderCache = <Color, Shader>{};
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

  Color _tint(Color raw) {
    if (!retroLcdTint) {
      return raw;
    }
    return Color.lerp(raw, const Color(0xFFF8FCEF), 0.08)!;
  }

  @override
  void paint(Canvas canvas, Size size) {
    if (retroLcdTint || isBackSprite) {
      _paint8BitGameBoySprite(canvas, size);
      return;
    }
    canvas.save();
    final double scale = math.min(size.width, size.height) / 200.0;
    canvas.translate(size.width * 0.5, size.height * 0.54);
    if (flipHorizontal) {
      canvas.scale(-scale, scale);
    } else {
      canvas.scale(scale, scale);
    }

    final double bob = math.sin(phase * 2.0 * math.pi) * 4.5;
    canvas.translate(0.0, bob);

    canvas.drawOval(
      Rect.fromCenter(
        center: Offset(0.0, 62.0 - bob * 0.5),
        width: 132.0,
        height: 22.0,
      ),
      _fill(const Color(0xFF0A140E).withValues(alpha: 0.42)),
    );

    if (evolutionStage >= 2) {
      _paintEvolutionHalo(canvas);
    }

    switch (species.archetype) {
      case CreatureArchetype.llama:
        _paintVectorLlama(canvas);
      case CreatureArchetype.dartBird:
        _paintVectorDartBird(canvas);
      case CreatureArchetype.penguin:
        _paintVectorPenguin(canvas);
      case CreatureArchetype.gopher:
        _paintVectorGopher(canvas);
      case CreatureArchetype.crab:
        _paintSpeciesBackpiece(canvas);
        _paintSegmentedLegs(canvas);
        _paintSpeciesClaws(canvas);
        _paintCarapaceDome(canvas);
        _paintSpeciesCrownAndFace(canvas);
    }

    canvas.restore();
  }

  void _paintEvolutionHalo(Canvas canvas) {
    final Color haloCol =
        evolutionStage >= 3 ? const Color(0xFFFACC15) : species.secondaryColor;
    canvas.drawCircle(
      const Offset(0.0, -14.0),
      78.0,
      _stroke(
        haloCol.withValues(alpha: 0.65),
        evolutionStage >= 3 ? 4.5 : 2.8,
      ),
    );
  }

  void _paintVectorLlama(Canvas canvas) {
    final Color wool = _tint(species.primaryColor);
    final Color accent = _tint(species.secondaryColor);
    const Color outlineCol = Color(0xFF0F1A14);
    final Color legCol = Color.lerp(wool, Colors.black, 0.25)!;

    // 4 sturdy alpaca legs
    for (final double lx in const <double>[-36.0, -14.0, 14.0, 36.0]) {
      canvas.drawRRect(
        RRect.fromRectAndRadius(
          Rect.fromLTWH(lx - 6.0, 18.0, 12.0, 40.0),
          const Radius.circular(5.0),
        ),
        _fill(legCol),
      );
    }
    // Fluffy cloud-like alpaca torso + long neck + upright ears
    final Path body = _sharedPath
      ..reset()
      ..addOval(Rect.fromCenter(
          center: const Offset(4.0, 10.0), width: 104.0, height: 54.0))
      ..addRRect(RRect.fromRectAndRadius(
        const Rect.fromLTWH(-44.0, -54.0, 34.0, 68.0),
        const Radius.circular(16.0),
      ))
      ..addOval(Rect.fromCenter(
          center: const Offset(-32.0, -52.0), width: 46.0, height: 34.0));
    canvas.drawPath(body, _fill(wool));
    canvas.drawPath(body, _stroke(outlineCol, 3.6));

    // Upright alpaca ears
    for (final double ex in const <double>[-42.0, -20.0]) {
      canvas.drawOval(
        Rect.fromCenter(center: Offset(ex, -74.0), width: 11.0, height: 24.0),
        _fill(wool),
      );
    }
    // GGUF Tensor Saddlebag on back
    final RRect saddle = RRect.fromRectAndRadius(
      const Rect.fromLTWH(-4.0, -14.0, 48.0, 32.0),
      const Radius.circular(6.0),
    );
    canvas.drawRRect(saddle, _fill(accent));
    canvas.drawRRect(saddle, _stroke(outlineCol, 3.6));
    // RoPE cyber goggles on head
    canvas.drawRRect(
      RRect.fromRectAndRadius(
        const Rect.fromLTWH(-52.0, -58.0, 36.0, 14.0),
        const Radius.circular(4.0),
      ),
      _fill(const Color(0xFF38BDF8)),
    );
  }

  void _paintVectorDartBird(Canvas canvas) {
    final Color c1 = _tint(species.primaryColor);
    final Color c2 = _tint(species.secondaryColor);
    const Color outlineCol = Color(0xFF0F1A14);

    // Origami Dart swept wings
    for (final double dir in const <double>[-1.0, 1.0]) {
      final Path wing = _sharedPath
        ..reset()
        ..moveTo(0.0, -8.0)
        ..lineTo(dir * 78.0, -48.0)
        ..lineTo(dir * 54.0, 12.0)
        ..close();
      canvas.drawPath(wing, _fill(c2));
      canvas.drawPath(wing, _stroke(outlineCol, 3.4));
    }
    // Plump Dash hummingbird body
    final Rect torso =
        Rect.fromCenter(center: Offset.zero, width: 76.0, height: 72.0);
    canvas.drawOval(torso, _fill(c1));
    canvas.drawOval(torso, _stroke(outlineCol, 3.4));
    canvas.drawOval(
      Rect.fromCenter(
          center: const Offset(0.0, 12.0), width: 46.0, height: 42.0),
      _fill(Colors.white),
    );
    // Golden needle beak + expressive eyes
    final Path beak = _sharedPath
      ..reset()
      ..moveTo(-8.0, -4.0)
      ..lineTo(8.0, -4.0)
      ..lineTo(0.0, 16.0)
      ..close();
    canvas.drawPath(beak, _fill(const Color(0xFFFACC15)));
    for (final double ex in const <double>[-16.0, 16.0]) {
      canvas.drawCircle(Offset(ex, -12.0), 8.0, _fill(const Color(0xFF0F172A)));
      canvas.drawCircle(Offset(ex - 2.5, -14.5), 3.0, _fill(Colors.white));
    }
  }

  void _paintVectorPenguin(Canvas canvas) {
    final Color darkCoat = _tint(species.primaryColor);
    final Color gold = _tint(species.secondaryColor);
    final Rect body = Rect.fromCenter(
        center: const Offset(0.0, 4.0), width: 84.0, height: 96.0);
    canvas.drawOval(body, _fill(darkCoat));
    canvas.drawOval(
      Rect.fromCenter(
          center: const Offset(0.0, 14.0), width: 54.0, height: 68.0),
      _fill(const Color(0xFFF8FAFC)),
    );
    // Golden Ring-0 Crown + eBPF Trident
    final Path crown = _sharedPath
      ..reset()
      ..moveTo(-22.0, -42.0)
      ..lineTo(-14.0, -60.0)
      ..lineTo(0.0, -48.0)
      ..lineTo(14.0, -60.0)
      ..lineTo(22.0, -42.0)
      ..close();
    canvas.drawPath(crown, _fill(gold));
    canvas.drawLine(
      const Offset(52.0, 46.0),
      const Offset(52.0, -54.0),
      _stroke(gold, 5.5),
    );
    for (final double ex in const <double>[-14.0, 14.0]) {
      canvas.drawCircle(Offset(ex, -16.0), 7.5, _fill(Colors.white));
      canvas.drawCircle(Offset(ex, -16.0), 4.0, _fill(Colors.black));
    }
    canvas.drawOval(
      Rect.fromCenter(
          center: const Offset(0.0, -6.0), width: 22.0, height: 12.0),
      _fill(const Color(0xFFF97316)),
    );
  }

  void _paintVectorGopher(Canvas canvas) {
    final Color fur = _tint(species.primaryColor);
    final Color helm = _tint(species.secondaryColor);
    // Warp-pipe mpsc shoulder cannons
    for (final double sx in const <double>[-52.0, 52.0]) {
      canvas.drawRRect(
        RRect.fromRectAndRadius(
          Rect.fromCenter(center: Offset(sx, -12.0), width: 24.0, height: 42.0),
          const Radius.circular(4.0),
        ),
        _fill(const Color(0xFF16A34A)),
      );
    }
    // Chubby turquoise gopher body
    canvas.drawRRect(
      RRect.fromRectAndRadius(
        Rect.fromCenter(
            center: const Offset(0.0, 6.0), width: 84.0, height: 92.0),
        const Radius.circular(38.0),
      ),
      _fill(fur),
    );
    // Hardhat
    canvas.drawArc(
      Rect.fromCenter(
          center: const Offset(0.0, -34.0), width: 68.0, height: 40.0),
      math.pi,
      math.pi,
      true,
      _fill(helm),
    );
    // Big googly gopher eyes + twin white buck teeth
    for (final double ex in const <double>[-16.0, 16.0]) {
      canvas.drawCircle(Offset(ex, -14.0), 11.5, _fill(Colors.white));
      canvas.drawCircle(Offset(ex, -14.0), 5.0, _fill(Colors.black));
    }
    canvas.drawRect(
        const Rect.fromLTWH(-9.0, 4.0, 8.0, 13.0), _fill(Colors.white));
    canvas.drawRect(
        const Rect.fromLTWH(1.0, 4.0, 8.0, 13.0), _fill(Colors.white));
  }

  void _paintSpeciesBackpiece(Canvas canvas) {
    final Color c1 = _tint(species.primaryColor);
    final Color c2 = _tint(species.secondaryColor);
    switch (species) {
      case MultiverseFerrisId.unsafeFerris:
        _paintUnsafeBackpiece(canvas, c1, c2);
      case MultiverseFerrisId.chronoFerris:
        _paintChronoBackpiece(canvas, c1, c2);
      case MultiverseFerrisId.cryoFerris:
        for (int s = -2; s <= 2; s++) {
          final double sx = s * 22.0;
          final double sh = 46.0 - s.abs() * 8.0;
          final Path spire = _sharedPath
            ..reset()
            ..moveTo(sx - 11.0, -20.0)
            ..lineTo(sx, -20.0 - sh)
            ..lineTo(sx + 11.0, -20.0)
            ..close();
          canvas.drawPath(spire, _fill(c2));
          canvas.drawPath(spire, _stroke(Colors.white, 2.5));
        }
      case MultiverseFerrisId.astralFerris:
        canvas.save();
        canvas.rotate(-0.24);
        canvas.drawOval(
          Rect.fromCenter(center: Offset.zero, width: 176.0, height: 44.0),
          _stroke(c2.withValues(alpha: 0.78), 5.5),
        );
        canvas.restore();
      case MultiverseFerrisId.mechaFerris:
        for (final double sx in const <double>[-46.0, 46.0]) {
          canvas.drawRRect(
            RRect.fromRectAndRadius(
              Rect.fromCenter(
                center: Offset(sx, -46.0),
                width: 18.0,
                height: 36.0,
              ),
              const Radius.circular(4.0),
            ),
            _fill(const Color(0xFF334155)),
          );
          canvas.drawCircle(Offset(sx, -62.0), 6.0, _fill(c1));
        }
      default:
        break;
    }
  }

  void _paintUnsafeBackpiece(Canvas canvas, Color c1, Color c2) {
    canvas.drawCircle(
      const Offset(0.0, -8.0),
      68.0,
      _stroke(c1.withValues(alpha: 0.55), 3.5),
    );
    for (int t = 0; t < 4; t++) {
      final double side = t.isEven ? -1.0 : 1.0;
      final double yOff = (t < 2 ? -18.0 : 14.0);
      final Path tentacle = _sharedPath
        ..reset()
        ..moveTo(side * 42.0, yOff)
        ..quadraticBezierTo(
          side * 82.0,
          yOff - 22.0 + math.sin(phase * 6.28 + t) * 8.0,
          side * 94.0,
          yOff + 10.0,
        );
      canvas.drawPath(
        tentacle,
        _stroke(c2, 6.5, StrokeCap.round),
      );
    }
  }

  void _paintChronoBackpiece(Canvas canvas, Color c1, Color c2) {
    for (final double side in const <double>[-44.0, 44.0]) {
      canvas.save();
      canvas.translate(side, -38.0);
      canvas.rotate(phase * 6.28 * (side < 0 ? 1.0 : -1.0));
      canvas.drawCircle(Offset.zero, 24.0, _fill(c2));
      for (int g = 0; g < 8; g++) {
        canvas.rotate(math.pi / 4);
        canvas.drawRect(
          const Rect.fromLTWH(-4.0, -30.0, 8.0, 8.0),
          _fill(c1),
        );
      }
      canvas.drawCircle(
        Offset.zero,
        10.0,
        _fill(const Color(0xFF1B261E)),
      );
      canvas.restore();
    }
  }

  void _paintSegmentedLegs(Canvas canvas) {
    final Paint legPaint = _stroke(
      Color.lerp(_tint(species.primaryColor), Colors.black, 0.35)!,
      8.5,
      StrokeCap.round,
      StrokeJoin.round,
    );

    for (final double dir in const <double>[-1.0, 1.0]) {
      for (int l = 0; l < 2; l++) {
        final double yBase = 22.0 + l * 14.0;
        final double xKnee = dir * (56.0 + l * 8.0);
        final double xFoot = dir * (48.0 + l * 14.0);
        final Path leg = _sharedPath
          ..reset()
          ..moveTo(dir * 34.0, yBase)
          ..lineTo(xKnee, yBase + 14.0)
          ..lineTo(xFoot, 58.0);
        canvas.drawPath(leg, legPaint);
      }
    }
  }

  void _paintSpeciesClaws(Canvas canvas) {
    final Color c1 = _tint(species.primaryColor);
    final Color c2 = _tint(species.secondaryColor);
    const Color outlineCol = Color(0xFF0F1A14);

    for (final double dir in const <double>[-1.0, 1.0]) {
      canvas.save();
      canvas.translate(dir * 56.0, -4.0);
      if (species == MultiverseFerrisId.shogunFerris) {
        final Path blade = _sharedPath
          ..reset()
          ..moveTo(0.0, 0.0)
          ..quadraticBezierTo(dir * 34.0, -36.0, dir * 18.0, -68.0)
          ..lineTo(dir * 4.0, -48.0)
          ..close();
        canvas.drawPath(blade, _fill(const Color(0xFFE2E8F0)));
        canvas.drawPath(blade, _stroke(outlineCol, 3.5));
        canvas.drawCircle(Offset.zero, 11.0, _fill(c2));
      } else if (species == MultiverseFerrisId.magmaFerris && dir < 0) {
        final RRect anvil = RRect.fromRectAndRadius(
          const Rect.fromLTWH(-44.0, -46.0, 42.0, 34.0),
          const Radius.circular(6.0),
        );
        canvas.drawRRect(anvil, _fill(const Color(0xFF27272A)));
        canvas.drawRRect(anvil, _stroke(outlineCol, 3.5));
        canvas.drawLine(
          const Offset(-38.0, -29.0),
          const Offset(-8.0, -29.0),
          _stroke(c2, 4.0),
        );
      } else {
        final Path pincer = _sharedPath
          ..reset()
          ..moveTo(0.0, 4.0)
          ..cubicTo(dir * 34.0, 0.0, dir * 42.0, -42.0, dir * 16.0, -54.0)
          ..lineTo(dir * 12.0, -28.0)
          ..lineTo(dir * 2.0, -48.0)
          ..cubicTo(dir * -12.0, -34.0, dir * -6.0, -6.0, 0.0, 4.0)
          ..close();
        canvas.drawPath(pincer, _fill(c1));
        canvas.drawPath(pincer, _stroke(outlineCol, 3.5));
      }
      canvas.restore();
    }
  }

  void _paintCarapaceDome(Canvas canvas) {
    final Color c1 = _tint(species.primaryColor);
    final Color c2 = _tint(species.secondaryColor);
    final Path shell = _sharedPath
      ..reset()
      ..moveTo(-54.0, 26.0)
      ..cubicTo(-64.0, -24.0, -36.0, -48.0, 0.0, -48.0)
      ..cubicTo(36.0, -48.0, 64.0, -24.0, 54.0, 26.0)
      ..quadraticBezierTo(0.0, 44.0, -54.0, 26.0)
      ..close();

    final Shader shellShader = _carapaceShaderCache.putIfAbsent(
      c1,
      () => LinearGradient(
        begin: Alignment.topCenter,
        end: Alignment.bottomCenter,
        colors: <Color>[c1, Color.lerp(c1, Colors.black, 0.28)!],
      ).createShader(const Rect.fromLTWH(-60.0, -50.0, 120.0, 95.0)),
    );
    canvas.drawPath(shell, _shader(shellShader));

    for (int i = -3; i <= 3; i++) {
      final double sx = i * 13.0;
      final double sy = -44.0 + (i * i) * 1.8;
      canvas.drawCircle(Offset(sx, sy), 6.5, _fill(c1));
    }

    canvas.drawPath(
      shell,
      _stroke(const Color(0xFF0F1A14), 3.8),
    );

    if (species == MultiverseFerrisId.magmaFerris) {
      final Path crack = _sharedPath
        ..reset()
        ..moveTo(-24.0, -28.0)
        ..lineTo(-8.0, -14.0)
        ..lineTo(12.0, -22.0)
        ..lineTo(26.0, -8.0);
      canvas.drawPath(
        crack,
        _stroke(c2, 3.5, StrokeCap.round),
      );
    }
  }

  void _paintSpeciesCrownAndFace(Canvas canvas) {
    final Color c2 = _tint(species.secondaryColor);

    if (species == MultiverseFerrisId.shogunFerris) {
      final Path horns = _sharedPath
        ..reset()
        ..moveTo(0.0, -38.0)
        ..quadraticBezierTo(-34.0, -44.0, -46.0, -72.0)
        ..quadraticBezierTo(-22.0, -52.0, 0.0, -46.0)
        ..quadraticBezierTo(22.0, -52.0, 46.0, -72.0)
        ..quadraticBezierTo(34.0, -44.0, 0.0, -38.0)
        ..close();
      canvas.drawPath(horns, _fill(c2));
    } else if (species == MultiverseFerrisId.primeFerris) {
      canvas.drawRect(
        const Rect.fromLTWH(-44.0, -30.0, 88.0, 10.0),
        _fill(const Color(0xFFFEF08A)),
      );
      canvas.drawCircle(
        const Offset(0.0, -25.0),
        7.0,
        _fill(const Color(0xFFEF4444)),
      );
    }

    if (species == MultiverseFerrisId.mechaFerris) {
      final RRect visor = RRect.fromRectAndRadius(
        const Rect.fromLTWH(-34.0, -14.0, 68.0, 18.0),
        const Radius.circular(6.0),
      );
      canvas.drawRRect(visor, _fill(const Color(0xFF0F172A)));
      canvas.drawRRect(
        RRect.fromRectAndRadius(
          const Rect.fromLTWH(-26.0, -9.0, 52.0, 8.0),
          const Radius.circular(4.0),
        ),
        _fill(const Color(0xFF38BDF8)),
      );
      return;
    }

    final List<Offset> eyes = species == MultiverseFerrisId.unsafeFerris
        ? const <Offset>[
            Offset(-20.0, -4.0),
            Offset(20.0, -4.0),
            Offset(0.0, -22.0),
          ]
        : const <Offset>[
            Offset(-18.0, -4.0),
            Offset(18.0, -4.0),
          ];

    for (final Offset eye in eyes) {
      canvas.drawCircle(eye, 9.5, _fill(const Color(0xFF0B130E)));
      canvas.drawCircle(
        eye + const Offset(-3.0, -3.0),
        3.6,
        _fill(
          species == MultiverseFerrisId.unsafeFerris
              ? const Color(0xFFF43F5E)
              : Colors.white,
        ),
      );
    }

    final Path smile = _sharedPath
      ..reset()
      ..moveTo(-10.0, 14.0)
      ..quadraticBezierTo(0.0, 23.0, 10.0, 14.0);
    canvas.drawPath(
      smile,
      _stroke(const Color(0xFF0B130E), 3.2, StrokeCap.round),
    );
  }

  @override
  bool shouldRepaint(covariant FerrisMultiverseSvgPainter oldDelegate) =>
      oldDelegate.species != species ||
      oldDelegate.phase != phase ||
      oldDelegate.flipHorizontal != flipHorizontal ||
      oldDelegate.retroLcdTint != retroLcdTint ||
      oldDelegate.isBackSprite != isBackSprite ||
      oldDelegate.evolutionStage != evolutionStage;
}
