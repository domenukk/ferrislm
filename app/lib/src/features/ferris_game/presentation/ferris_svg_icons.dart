import 'package:flutter/material.dart';

/// Enumerates bespoke vector SVG glyphs used across the Ferris Game Suite
/// to replace text labels and generic Material icons with crisp vector art.
enum FerrisSvgGlyph {
  shell,
  spark,
  moodHeart,
  energyBolt,
  starXp,
  waveTide,
  arcadePad,
  rotateCw,
  upgradeChevrons,
  eraseCross,
  cuddleHeart,
  kelpSnack,
  crescentNap,
  raveDisco,
  supernovaZoomies,
  dancingOn,
  noDancing,
  diceRoll,
  vaultChest,
  researchFlask,
  questScroll,
  trophyCup,
  soundOn,
  soundOff,
}

/// Zero-allocation custom SVG vector icon widget for Ferris Game HUDs, docks, and cards.
class FerrisSvgIcon extends StatelessWidget {
  final FerrisSvgGlyph glyph;
  final double size;
  final Color color;
  final Color? accentColor;

  const FerrisSvgIcon({
    super.key,
    required this.glyph,
    this.size = 13.5,
    required this.color,
    this.accentColor,
  });

  const FerrisSvgIcon.shell({
    super.key,
    this.size = 13.5,
    this.color = const Color(0xFFD49B54),
    this.accentColor = const Color(0xFFFFF3E0),
  }) : glyph = FerrisSvgGlyph.shell;

  const FerrisSvgIcon.spark({
    super.key,
    this.size = 13.5,
    this.color = const Color(0xFFFFD54F),
    this.accentColor = const Color(0xFFFFFDE7),
  }) : glyph = FerrisSvgGlyph.spark;

  const FerrisSvgIcon.star({
    super.key,
    this.size = 13.5,
    this.color = const Color(0xFFFFD54F),
    this.accentColor = const Color(0xFFFFFDE7),
  }) : glyph = FerrisSvgGlyph.starXp;

  const FerrisSvgIcon.starXp({
    super.key,
    this.size = 13.5,
    this.color = const Color(0xFFFFD54F),
    this.accentColor = const Color(0xFFFFFDE7),
  }) : glyph = FerrisSvgGlyph.starXp;

  const FerrisSvgIcon.heart({
    super.key,
    this.size = 13.5,
    this.color = const Color(0xFFC25953),
    this.accentColor = const Color(0xFFFFCDD2),
  }) : glyph = FerrisSvgGlyph.moodHeart;

  const FerrisSvgIcon.bolt({
    super.key,
    this.size = 13.5,
    this.color = const Color(0xFFF5B041),
    this.accentColor,
  }) : glyph = FerrisSvgGlyph.energyBolt;

  const FerrisSvgIcon.wave({
    super.key,
    this.size = 13.5,
    this.color = const Color(0xFF38BDF8),
    this.accentColor,
  }) : glyph = FerrisSvgGlyph.waveTide;

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      width: size,
      height: size,
      child: CustomPaint(
        painter: FerrisSvgPainter(
          glyph: glyph,
          color: color,
          accentColor: accentColor,
        ),
      ),
    );
  }
}

/// Zero-allocation vector painter rendering crisp custom SVG paths for [FerrisSvgGlyph].
class FerrisSvgPainter extends CustomPainter {
  final FerrisSvgGlyph glyph;
  final Color color;
  final Color? accentColor;

  const FerrisSvgPainter({
    required this.glyph,
    required this.color,
    this.accentColor,
  });

  static final Paint _fill = Paint()..style = PaintingStyle.fill;
  static final Paint _stroke = Paint()
    ..style = PaintingStyle.stroke
    ..strokeCap = StrokeCap.round
    ..strokeJoin = StrokeJoin.round;
  static final Paint _glint = Paint()..style = PaintingStyle.fill;
  static final Path _path = Path();

  static const Map<FerrisSvgGlyph, void Function(Canvas, Size)> _painters =
      <FerrisSvgGlyph, void Function(Canvas, Size)>{
    FerrisSvgGlyph.shell: _paintShell,
    FerrisSvgGlyph.spark: _paintSpark,
    FerrisSvgGlyph.moodHeart: _paintHeart,
    FerrisSvgGlyph.energyBolt: _paintBolt,
    FerrisSvgGlyph.starXp: _paintStarXp,
    FerrisSvgGlyph.waveTide: _paintWaveTide,
    FerrisSvgGlyph.arcadePad: _paintArcadePad,
    FerrisSvgGlyph.rotateCw: _paintRotateCw,
    FerrisSvgGlyph.upgradeChevrons: _paintUpgradeChevrons,
    FerrisSvgGlyph.eraseCross: _paintEraseCross,
    FerrisSvgGlyph.cuddleHeart: _paintCuddleHeart,
    FerrisSvgGlyph.kelpSnack: _paintKelpSnack,
    FerrisSvgGlyph.crescentNap: _paintCrescentNap,
    FerrisSvgGlyph.raveDisco: _paintRaveDisco,
    FerrisSvgGlyph.supernovaZoomies: _paintSupernovaZoomies,
    FerrisSvgGlyph.dancingOn: _paintDancingOn,
    FerrisSvgGlyph.noDancing: _paintNoDancing,
    FerrisSvgGlyph.diceRoll: _paintDiceRoll,
    FerrisSvgGlyph.vaultChest: _paintVaultChest,
    FerrisSvgGlyph.researchFlask: _paintResearchFlask,
    FerrisSvgGlyph.questScroll: _paintQuestScroll,
    FerrisSvgGlyph.trophyCup: _paintTrophyCup,
    FerrisSvgGlyph.soundOn: _paintSoundOn,
    FerrisSvgGlyph.soundOff: _paintSoundOff,
  };

  @override
  void paint(Canvas canvas, Size size) {
    _fill.color = color;
    _stroke
      ..color = color
      ..strokeWidth = (size.shortestSide * 0.115).clamp(1.1, 2.2);
    _glint.color = accentColor ?? color.withValues(alpha: 0.28);
    _painters[glyph]?.call(canvas, size);
  }

  static void _paintDancingOn(Canvas canvas, Size s) =>
      _paintDancingNote(canvas, s, muted: false);
  static void _paintNoDancing(Canvas canvas, Size s) =>
      _paintDancingNote(canvas, s, muted: true);
  static void _paintSoundOn(Canvas canvas, Size s) =>
      _paintSpeaker(canvas, s, muted: false);
  static void _paintSoundOff(Canvas canvas, Size s) =>
      _paintSpeaker(canvas, s, muted: true);

  static void _paintShell(Canvas canvas, Size s) {
    final double w = s.width;
    final double h = s.height;
    _path
      ..reset()
      ..moveTo(w * 0.50, h * 0.88)
      ..lineTo(w * 0.14, h * 0.56)
      ..cubicTo(w * 0.06, h * 0.24, w * 0.32, h * 0.08, w * 0.50, h * 0.10)
      ..cubicTo(w * 0.68, h * 0.08, w * 0.94, h * 0.24, w * 0.86, h * 0.56)
      ..close();
    canvas.drawPath(_path, _fill);
    _stroke
      ..color = _glint.color.withValues(alpha: 0.72)
      ..strokeWidth = (s.shortestSide * 0.08).clamp(0.8, 1.5);
    canvas.drawLine(
      Offset(w * 0.50, h * 0.82),
      Offset(w * 0.34, h * 0.24),
      _stroke,
    );
    canvas.drawLine(
      Offset(w * 0.50, h * 0.82),
      Offset(w * 0.66, h * 0.24),
      _stroke,
    );
    canvas.drawCircle(Offset(w * 0.50, h * 0.62), w * 0.13, _glint);
  }

  static void _paintSpark(Canvas canvas, Size s) {
    final double w = s.width;
    final double h = s.height;
    _path
      ..reset()
      ..moveTo(w * 0.50, h * 0.05)
      ..quadraticBezierTo(w * 0.56, h * 0.44, w * 0.95, h * 0.50)
      ..quadraticBezierTo(w * 0.56, h * 0.56, w * 0.50, h * 0.95)
      ..quadraticBezierTo(w * 0.44, h * 0.56, w * 0.05, h * 0.50)
      ..quadraticBezierTo(w * 0.44, h * 0.44, w * 0.50, h * 0.05)
      ..close();
    canvas.drawPath(_path, _fill);
    canvas.drawCircle(Offset(w * 0.50, h * 0.50), w * 0.14, _glint);
  }

  static void _paintHeart(Canvas canvas, Size s) {
    final double w = s.width;
    final double h = s.height;
    _path
      ..reset()
      ..moveTo(w * 0.50, h * 0.86)
      ..cubicTo(w * 0.12, h * 0.62, w * 0.06, h * 0.26, w * 0.28, h * 0.16)
      ..cubicTo(w * 0.40, h * 0.10, w * 0.48, h * 0.22, w * 0.50, h * 0.30)
      ..cubicTo(w * 0.52, h * 0.22, w * 0.60, h * 0.10, w * 0.72, h * 0.16)
      ..cubicTo(w * 0.94, h * 0.26, w * 0.88, h * 0.62, w * 0.50, h * 0.86)
      ..close();
    canvas.drawPath(_path, _fill);
    canvas.drawCircle(Offset(w * 0.31, h * 0.31), w * 0.07, _glint);
  }

  static void _paintBolt(Canvas canvas, Size s) {
    final double w = s.width;
    final double h = s.height;
    _path
      ..reset()
      ..moveTo(w * 0.58, h * 0.08)
      ..lineTo(w * 0.22, h * 0.54)
      ..lineTo(w * 0.48, h * 0.54)
      ..lineTo(w * 0.38, h * 0.92)
      ..lineTo(w * 0.78, h * 0.44)
      ..lineTo(w * 0.52, h * 0.44)
      ..close();
    canvas.drawPath(_path, _fill);
  }

  static void _paintStarXp(Canvas canvas, Size s) {
    _paintSpark(canvas, s);
    canvas.drawCircle(
      Offset(s.width * 0.78, s.height * 0.22),
      s.width * 0.08,
      _fill,
    );
  }

  static void _paintWaveTide(Canvas canvas, Size s) {
    final double w = s.width;
    final double h = s.height;
    _path
      ..reset()
      ..moveTo(w * 0.08, h * 0.38)
      ..cubicTo(w * 0.28, h * 0.16, w * 0.44, h * 0.58, w * 0.64, h * 0.36)
      ..quadraticBezierTo(w * 0.80, h * 0.20, w * 0.92, h * 0.38)
      ..moveTo(w * 0.08, h * 0.68)
      ..cubicTo(w * 0.28, h * 0.46, w * 0.44, h * 0.88, w * 0.64, h * 0.66)
      ..quadraticBezierTo(w * 0.80, h * 0.50, w * 0.92, h * 0.68);
    canvas.drawPath(_path, _stroke);
  }

  static void _paintArcadePad(Canvas canvas, Size s) {
    final double w = s.width;
    final double h = s.height;
    final RRect body = RRect.fromLTRBR(
      w * 0.10,
      h * 0.24,
      w * 0.90,
      h * 0.78,
      Radius.circular(w * 0.22),
    );
    canvas.drawRRect(body, _stroke);
    canvas.drawLine(
      Offset(w * 0.26, h * 0.51),
      Offset(w * 0.44, h * 0.51),
      _stroke,
    );
    canvas.drawLine(
      Offset(w * 0.35, h * 0.42),
      Offset(w * 0.35, h * 0.60),
      _stroke,
    );
    canvas.drawCircle(Offset(w * 0.65, h * 0.56), w * 0.055, _fill);
    canvas.drawCircle(Offset(w * 0.75, h * 0.45), w * 0.055, _fill);
  }

  static void _paintRotateCw(Canvas canvas, Size s) {
    final double w = s.width;
    final double h = s.height;
    final Rect arcRect = Rect.fromLTWH(w * 0.16, h * 0.16, w * 0.68, h * 0.68);
    canvas.drawArc(arcRect, -2.4, 4.3, false, _stroke);
    _path
      ..reset()
      ..moveTo(w * 0.62, h * 0.14)
      ..lineTo(w * 0.86, h * 0.20)
      ..lineTo(w * 0.76, h * 0.42);
    canvas.drawPath(_path, _stroke);
  }

  static void _paintUpgradeChevrons(Canvas canvas, Size s) {
    final double w = s.width;
    final double h = s.height;
    _path
      ..reset()
      ..moveTo(w * 0.22, h * 0.50)
      ..lineTo(w * 0.50, h * 0.20)
      ..lineTo(w * 0.78, h * 0.50)
      ..moveTo(w * 0.22, h * 0.80)
      ..lineTo(w * 0.50, h * 0.50)
      ..lineTo(w * 0.78, h * 0.80);
    canvas.drawPath(_path, _stroke);
  }

  static void _paintEraseCross(Canvas canvas, Size s) {
    final double w = s.width;
    final double h = s.height;
    _path
      ..reset()
      ..moveTo(w * 0.30, h * 0.22)
      ..lineTo(w * 0.86, h * 0.22)
      ..lineTo(w * 0.86, h * 0.78)
      ..lineTo(w * 0.30, h * 0.78)
      ..lineTo(w * 0.12, h * 0.50)
      ..close();
    canvas.drawPath(_path, _stroke);
    canvas.drawLine(
      Offset(w * 0.44, h * 0.38),
      Offset(w * 0.68, h * 0.62),
      _stroke,
    );
    canvas.drawLine(
      Offset(w * 0.68, h * 0.38),
      Offset(w * 0.44, h * 0.62),
      _stroke,
    );
  }

  static void _paintCuddleHeart(Canvas canvas, Size s) {
    _paintHeart(canvas, s);
    final double w = s.width;
    final double h = s.height;
    _path
      ..reset()
      ..moveTo(w * 0.10, h * 0.68)
      ..quadraticBezierTo(w * 0.24, h * 0.92, w * 0.44, h * 0.90)
      ..moveTo(w * 0.90, h * 0.68)
      ..quadraticBezierTo(w * 0.76, h * 0.92, w * 0.56, h * 0.90);
    canvas.drawPath(_path, _stroke);
  }

  static void _paintKelpSnack(Canvas canvas, Size s) {
    final double w = s.width;
    final double h = s.height;
    final RRect biscuit = RRect.fromLTRBR(
      w * 0.16,
      h * 0.22,
      w * 0.84,
      h * 0.78,
      Radius.circular(w * 0.18),
    );
    canvas.drawRRect(biscuit, _fill);
    canvas.drawCircle(Offset(w * 0.36, h * 0.44), w * 0.055, _glint);
    canvas.drawCircle(Offset(w * 0.64, h * 0.44), w * 0.055, _glint);
    canvas.drawCircle(Offset(w * 0.50, h * 0.60), w * 0.055, _glint);
  }

  static void _paintCrescentNap(Canvas canvas, Size s) {
    final double w = s.width;
    final double h = s.height;
    _path
      ..reset()
      ..moveTo(w * 0.66, h * 0.16)
      ..cubicTo(w * 0.30, h * 0.18, w * 0.14, h * 0.56, w * 0.36, h * 0.80)
      ..cubicTo(w * 0.54, h * 0.94, w * 0.82, h * 0.84, w * 0.86, h * 0.64)
      ..cubicTo(w * 0.58, h * 0.70, w * 0.42, h * 0.42, w * 0.66, h * 0.16)
      ..close();
    canvas.drawPath(_path, _fill);
    canvas.drawCircle(Offset(w * 0.76, h * 0.30), w * 0.06, _fill);
  }

  static void _paintRaveDisco(Canvas canvas, Size s) {
    final double w = s.width;
    final double h = s.height;
    canvas.drawCircle(Offset(w * 0.50, h * 0.54), w * 0.26, _stroke);
    canvas.drawLine(
      Offset(w * 0.24, h * 0.54),
      Offset(w * 0.76, h * 0.54),
      _stroke,
    );
    canvas.drawLine(
      Offset(w * 0.50, h * 0.10),
      Offset(w * 0.50, h * 0.28),
      _stroke,
    );
    canvas.drawLine(
      Offset(w * 0.14, h * 0.22),
      Offset(w * 0.26, h * 0.34),
      _stroke,
    );
    canvas.drawLine(
      Offset(w * 0.86, h * 0.22),
      Offset(w * 0.74, h * 0.34),
      _stroke,
    );
  }

  static void _paintSupernovaZoomies(Canvas canvas, Size s) {
    _paintSpark(canvas, s);
    final double w = s.width;
    final double h = s.height;
    canvas.drawCircle(Offset(w * 0.50, h * 0.50), w * 0.34, _stroke);
  }

  static void _paintDancingNote(Canvas canvas, Size s, {required bool muted}) {
    final double w = s.width;
    final double h = s.height;
    canvas.drawCircle(Offset(w * 0.30, h * 0.72), w * 0.13, _fill);
    canvas.drawCircle(Offset(w * 0.70, h * 0.64), w * 0.13, _fill);
    _path
      ..reset()
      ..moveTo(w * 0.40, h * 0.72)
      ..lineTo(w * 0.40, h * 0.26)
      ..lineTo(w * 0.80, h * 0.18)
      ..lineTo(w * 0.80, h * 0.64);
    canvas.drawPath(_path, _stroke);
    if (muted) {
      canvas.drawLine(
        Offset(w * 0.14, h * 0.16),
        Offset(w * 0.86, h * 0.86),
        _stroke,
      );
    }
  }

  static void _paintDiceRoll(Canvas canvas, Size s) {
    final double w = s.width;
    final double h = s.height;
    canvas.drawRRect(
      RRect.fromLTRBR(
        w * 0.14,
        h * 0.14,
        w * 0.86,
        h * 0.86,
        Radius.circular(w * 0.16),
      ),
      _stroke,
    );
    canvas.drawCircle(Offset(w * 0.34, h * 0.34), w * 0.065, _fill);
    canvas.drawCircle(Offset(w * 0.66, h * 0.34), w * 0.065, _fill);
    canvas.drawCircle(Offset(w * 0.50, h * 0.50), w * 0.065, _fill);
    canvas.drawCircle(Offset(w * 0.34, h * 0.66), w * 0.065, _fill);
    canvas.drawCircle(Offset(w * 0.66, h * 0.66), w * 0.065, _fill);
  }

  static void _paintVaultChest(Canvas canvas, Size s) {
    final double w = s.width;
    final double h = s.height;
    canvas.drawRRect(
      RRect.fromLTRBR(
        w * 0.14,
        h * 0.22,
        w * 0.86,
        h * 0.82,
        Radius.circular(w * 0.12),
      ),
      _stroke,
    );
    canvas.drawLine(
      Offset(w * 0.14, h * 0.48),
      Offset(w * 0.86, h * 0.48),
      _stroke,
    );
    canvas.drawCircle(Offset(w * 0.50, h * 0.48), w * 0.09, _fill);
  }

  static void _paintResearchFlask(Canvas canvas, Size s) {
    final double w = s.width;
    final double h = s.height;
    _path
      ..reset()
      ..moveTo(w * 0.38, h * 0.14)
      ..lineTo(w * 0.62, h * 0.14)
      ..moveTo(w * 0.42, h * 0.14)
      ..lineTo(w * 0.42, h * 0.40)
      ..lineTo(w * 0.18, h * 0.84)
      ..lineTo(w * 0.82, h * 0.84)
      ..lineTo(w * 0.58, h * 0.40)
      ..lineTo(w * 0.58, h * 0.14);
    canvas.drawPath(_path, _stroke);
    canvas.drawCircle(Offset(w * 0.48, h * 0.66), w * 0.07, _fill);
  }

  static void _paintQuestScroll(Canvas canvas, Size s) {
    final double w = s.width;
    final double h = s.height;
    canvas.drawRRect(
      RRect.fromLTRBR(
        w * 0.18,
        h * 0.14,
        w * 0.82,
        h * 0.86,
        Radius.circular(w * 0.12),
      ),
      _stroke,
    );
    _path
      ..reset()
      ..moveTo(w * 0.34, h * 0.52)
      ..lineTo(w * 0.46, h * 0.64)
      ..lineTo(w * 0.68, h * 0.38);
    canvas.drawPath(_path, _stroke);
  }

  static void _paintTrophyCup(Canvas canvas, Size s) {
    final double w = s.width;
    final double h = s.height;
    _path
      ..reset()
      ..moveTo(w * 0.26, h * 0.18)
      ..lineTo(w * 0.74, h * 0.18)
      ..quadraticBezierTo(w * 0.72, h * 0.56, w * 0.50, h * 0.58)
      ..quadraticBezierTo(w * 0.28, h * 0.56, w * 0.26, h * 0.18)
      ..moveTo(w * 0.50, h * 0.58)
      ..lineTo(w * 0.50, h * 0.82)
      ..moveTo(w * 0.32, h * 0.82)
      ..lineTo(w * 0.68, h * 0.82);
    canvas.drawPath(_path, _stroke);
  }

  static void _paintSpeaker(Canvas canvas, Size s, {required bool muted}) {
    final double w = s.width;
    final double h = s.height;
    _path
      ..reset()
      ..moveTo(w * 0.14, h * 0.40)
      ..lineTo(w * 0.32, h * 0.40)
      ..lineTo(w * 0.54, h * 0.22)
      ..lineTo(w * 0.54, h * 0.78)
      ..lineTo(w * 0.32, h * 0.60)
      ..lineTo(w * 0.14, h * 0.60)
      ..close();
    canvas.drawPath(_path, _fill);
    if (muted) {
      canvas.drawLine(
        Offset(w * 0.66, h * 0.38),
        Offset(w * 0.88, h * 0.62),
        _stroke,
      );
      canvas.drawLine(
        Offset(w * 0.88, h * 0.38),
        Offset(w * 0.66, h * 0.62),
        _stroke,
      );
    } else {
      final Rect waveRect =
          Rect.fromLTWH(w * 0.44, h * 0.26, w * 0.38, h * 0.48);
      canvas.drawArc(waveRect, -0.8, 1.6, false, _stroke);
    }
  }

  @override
  bool shouldRepaint(covariant FerrisSvgPainter oldDelegate) =>
      oldDelegate.glyph != glyph ||
      oldDelegate.color != color ||
      oldDelegate.accentColor != accentColor;
}
