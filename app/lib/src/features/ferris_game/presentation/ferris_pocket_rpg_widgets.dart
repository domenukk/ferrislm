import 'package:flutter/material.dart';

import '../../../core/constants/theme_constants.dart';

/// Shared 8-bit handheld RPG color palette and monospace typography helpers
/// used across the Pocket Crabs Arena, Overworld Map, Crab Center PC Box,
/// and CCC Hackcenter / Shell Mart screens.
abstract final class PocketRpgPalette {
  static const Color ink = Color(0xFF101810);
  static const Color cream = Color(0xFFF8FCEF);
  static const Color screenBg = Color(0xFFEFF8E0);
  static const Color meadowMint = Color(0xFFDCECC4);
  static const Color rowSelected = Color(0xFFFEF9C3);
  static const Color rowIdle = Color(0xFFF2F9E6);
  static const Color leadGoldBg = Color(0xFFFEF08A);
  static const Color caughtMintBg = Color(0xFFE5F2D0);
  static const Color uncaughtOliveBg = Color(0xFFD0E2B6);
  static const Color goldTag = Color(0xFFFACC15);
  static const Color healGreen = Color(0xFF16A34A);
  static const Color forestGreenText = Color(0xFF15803D);
  static const Color darkGreenSubtext = Color(0xFF1E3A2F);
  static const Color mutedSlate = Color(0xFF334155);

  static TextStyle mono({
    required double size,
    Color color = ink,
    FontWeight weight = FontWeight.w900,
    double? height,
    double? letterSpacing,
  }) {
    final double quantizedSize = (size * 2.0).roundToDouble() / 2.0;
    return TextStyle(
      fontFamily: ThemeConstants.monospaceFontFamily,
      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
      fontSize: quantizedSize,
      fontWeight: weight,
      color: color,
      height: height ?? 1.08,
      letterSpacing: letterSpacing ?? 0.35,
      shadows: const <Shadow>[
        Shadow(
          color: Color(0x36101810),
          offset: Offset(1.0, 1.0),
          blurRadius: 0.0,
        ),
      ],
    );
  }
}

/// Single-line auto-scaling monospace label (`FittedBox(fit: BoxFit.scaleDown)`),
/// eliminating repetitive 12-line `FittedBox + Text + TextStyle` blocks.
class PocketScaleDownText extends StatelessWidget {
  final String text;
  final double fontSize;
  final Color color;
  final FontWeight fontWeight;
  final AlignmentGeometry alignment;
  final double? height;
  final double? letterSpacing;

  const PocketScaleDownText(
    this.text, {
    super.key,
    required this.fontSize,
    this.color = PocketRpgPalette.ink,
    this.fontWeight = FontWeight.w900,
    this.alignment = Alignment.center,
    this.height,
    this.letterSpacing,
  });

  @override
  Widget build(BuildContext context) {
    return FittedBox(
      fit: BoxFit.scaleDown,
      alignment: alignment,
      child: Text(
        text,
        maxLines: 1,
        style: PocketRpgPalette.mono(
          size: fontSize,
          color: color,
          weight: fontWeight,
          height: height,
          letterSpacing: letterSpacing,
        ),
      ),
    );
  }
}

/// Classic 8-bit RPG pixel-notched window/card with stepped 2px corners and hard pixel shadow.
class PocketRpgCard extends StatelessWidget {
  final Widget child;
  final EdgeInsetsGeometry? padding;
  final Color backgroundColor;
  final Color borderColor;
  final double borderWidth;
  final double shadowOffset;

  const PocketRpgCard({
    super.key,
    required this.child,
    this.padding,
    this.backgroundColor = PocketRpgPalette.cream,
    this.borderColor = PocketRpgPalette.ink,
    this.borderWidth = 2.0,
    this.shadowOffset = 2.0,
  });

  @override
  Widget build(BuildContext context) {
    return CustomPaint(
      painter: _Retro8BitPixelFramePainter(
        backgroundColor: backgroundColor,
        borderColor: borderColor,
        pixelSize: borderWidth.clamp(1.5, 2.5),
        hasShadow: shadowOffset > 0,
      ),
      child: Padding(
        padding: padding ?? EdgeInsets.zero,
        child: child,
      ),
    );
  }
}

class _Retro8BitPixelFramePainter extends CustomPainter {
  final Color backgroundColor;
  final Color borderColor;
  final double pixelSize;
  final bool hasShadow;

  const _Retro8BitPixelFramePainter({
    required this.backgroundColor,
    required this.borderColor,
    required this.pixelSize,
    required this.hasShadow,
  });

  static final Paint _bgPaint = Paint()..isAntiAlias = false;
  static final Paint _borderPaint = Paint()..isAntiAlias = false;

  @override
  void paint(Canvas canvas, Size size) {
    final double p = pixelSize;
    final double w = size.width;
    final double h = size.height;
    final Paint bgPaint = _bgPaint..color = backgroundColor;
    final Paint borderPaint = _borderPaint..color = borderColor;

    final bool multiStep = w >= 28.0 && h >= 22.0;
    final double step = multiStep ? p * 2.0 : p;

    if (hasShadow) {
      canvas.drawRect(Rect.fromLTWH(step + p, h, w - step * 2, p), borderPaint);
      canvas.drawRect(Rect.fromLTWH(w, step + p, p, h - step * 2), borderPaint);
      if (multiStep) {
        canvas.drawRect(Rect.fromLTWH(w - p, h - p, p, p), borderPaint);
      }
    }

    // Main fill inside stepped pixel corners
    canvas.drawRect(Rect.fromLTWH(p, step, w - p * 2, h - step * 2), bgPaint);
    canvas.drawRect(Rect.fromLTWH(step, p, w - step * 2, h - p * 2), bgPaint);

    // Top & bottom horizontal pixel bars (inset by `step` at corners)
    canvas.drawRect(Rect.fromLTWH(step, 0, w - step * 2, p), borderPaint);
    canvas.drawRect(Rect.fromLTWH(step, h - p, w - step * 2, p), borderPaint);
    // Left & right vertical pixel bars (inset by `step` at corners)
    canvas.drawRect(Rect.fromLTWH(0, step, p, h - step * 2), borderPaint);
    canvas.drawRect(Rect.fromLTWH(w - p, step, p, h - step * 2), borderPaint);

    // Diagonal corner bridge pixels for authentic 2-step 8-bit RPG window corners
    if (multiStep) {
      canvas.drawRect(Rect.fromLTWH(p, p, p, p), borderPaint);
      canvas.drawRect(Rect.fromLTWH(w - p * 2, p, p, p), borderPaint);
      canvas.drawRect(Rect.fromLTWH(p, h - p * 2, p, p), borderPaint);
      canvas.drawRect(Rect.fromLTWH(w - p * 2, h - p * 2, p, p), borderPaint);
    }
  }

  @override
  bool shouldRepaint(covariant _Retro8BitPixelFramePainter oldDelegate) {
    return oldDelegate.backgroundColor != backgroundColor ||
        oldDelegate.borderColor != borderColor ||
        oldDelegate.pixelSize != pixelSize ||
        oldDelegate.hasShadow != hasShadow;
  }
}

/// Authentic Game Boy 8-bit HUD frame with clean stepped outer bracket and
/// generous inner padding so borders never intersect HP or EXP text.
class PocketLBracketHud extends StatelessWidget {
  final Widget child;
  final bool isEnemy;
  final EdgeInsetsGeometry padding;

  const PocketLBracketHud({
    super.key,
    required this.child,
    required this.isEnemy,
    this.padding = const EdgeInsets.fromLTRB(10, 6, 10, 9),
  });

  @override
  Widget build(BuildContext context) {
    return CustomPaint(
      painter: _RetroLBracketHudPainter(isEnemy: isEnemy),
      child: Padding(
        padding: padding,
        child: child,
      ),
    );
  }
}

class _RetroLBracketHudPainter extends CustomPainter {
  final bool isEnemy;

  const _RetroLBracketHudPainter({required this.isEnemy});

  static final Paint _bgPaint = Paint()
    ..color = const Color(0xF5F8FCEF)
    ..isAntiAlias = false;
  static final Paint _inkPaint = Paint()
    ..color = PocketRpgPalette.ink
    ..isAntiAlias = false;
  static final Paint _shadowPaint = Paint()
    ..color = const Color(0xFF8AA668)
    ..isAntiAlias = false;

  @override
  void paint(Canvas canvas, Size size) {
    final double w = size.width;
    final double h = size.height;
    const double p = 2.5;
    final Paint bgPaint = _bgPaint;
    final Paint inkPaint = _inkPaint;
    final Paint shadowPaint = _shadowPaint;

    // Crisp LCD cream card backing with subtle pixel drop-border
    canvas.drawRect(Rect.fromLTWH(p, p, w - p * 2, h - p * 2), bgPaint);
    canvas.drawRect(Rect.fromLTWH(p, 0, w - p * 2, p * 0.8), shadowPaint);

    // Thick outer bottom baseline bar (strictly below the 9px bottom padding)
    canvas.drawRect(Rect.fromLTWH(p, h - p, w - p * 2, p), inkPaint);

    if (isEnemy) {
      // Enemy HUD: vertical stem on LEFT + clean outer corner cap on RIGHT
      canvas.drawRect(Rect.fromLTWH(0, p, p, h - p * 2), inkPaint);
      canvas.drawRect(Rect.fromLTWH(w - p * 2, h - p * 2, p, p), inkPaint);
    } else {
      // Player HUD: vertical stem on RIGHT + clean outer corner cap on LEFT
      canvas.drawRect(Rect.fromLTWH(w - p, p, p, h - p * 2), inkPaint);
      canvas.drawRect(Rect.fromLTWH(p, h - p * 2, p, p), inkPaint);
    }
  }

  @override
  bool shouldRepaint(covariant _RetroLBracketHudPainter oldDelegate) =>
      oldDelegate.isEnemy != isEnemy;
}

/// Stepped 8-bit pixel progress bar (used for HP and EXP gauges without rectangular CSS borders).
class Pocket8BitPixelBar extends StatelessWidget {
  final double ratio;
  final Color fillColor;
  final double height;

  const Pocket8BitPixelBar({
    super.key,
    required this.ratio,
    required this.fillColor,
    this.height = 7.0,
  });

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      width: double.infinity,
      height: height,
      child: CustomPaint(
        painter: _Pocket8BitPixelBarPainter(
          ratio: ratio.clamp(0.0, 1.0),
          fillColor: fillColor,
        ),
      ),
    );
  }
}

class _Pocket8BitPixelBarPainter extends CustomPainter {
  final double ratio;
  final Color fillColor;

  const _Pocket8BitPixelBarPainter({
    required this.ratio,
    required this.fillColor,
  });

  static final Paint _inkPaint = Paint()
    ..color = PocketRpgPalette.ink
    ..isAntiAlias = false;
  static final Paint _trackPaint = Paint()
    ..color = const Color(0xFFCADBB0)
    ..isAntiAlias = false;
  static final Paint _fillPaint = Paint()..isAntiAlias = false;
  static final Paint _shinePaint = Paint()
    ..color = const Color(0x66FFFFFF)
    ..isAntiAlias = false;

  @override
  void paint(Canvas canvas, Size size) {
    final double w = size.width;
    final double h = size.height;
    if (w <= 3.0 || h <= 3.0 || !w.isFinite || !h.isFinite) {
      return;
    }
    final Paint ink = _inkPaint;
    final Paint track = _trackPaint;
    final Paint fill = _fillPaint..color = fillColor;
    final Paint shine = _shinePaint;

    // Stepped 8-bit pixel track (1.5px inset on left/right caps)
    canvas.drawRect(Rect.fromLTWH(1.5, 0, w - 3.0, 1.5), ink);
    canvas.drawRect(Rect.fromLTWH(1.5, h - 1.5, w - 3.0, 1.5), ink);
    canvas.drawRect(Rect.fromLTWH(0, 1.5, 1.5, h - 3.0), ink);
    canvas.drawRect(Rect.fromLTWH(w - 1.5, 1.5, 1.5, h - 3.0), ink);
    canvas.drawRect(Rect.fromLTWH(1.5, 1.5, w - 3.0, h - 3.0), track);

    final double safeRatio = ratio.isFinite ? ratio.clamp(0.0, 1.0) : 0.0;
    final double innerW = (w - 3.0) * safeRatio;
    if (innerW > 0.5) {
      // Quantize fill width to 2px steps for authentic raster feel
      final double steppedW = ((innerW / 2.0).ceil() * 2.0).clamp(0.0, w - 3.0);
      canvas.drawRect(Rect.fromLTWH(1.5, 1.5, steppedW, h - 3.0), fill);
      if (h >= 6.0) {
        canvas.drawRect(Rect.fromLTWH(1.5, 1.5, steppedW, 1.5), shine);
      }
    }
  }

  @override
  bool shouldRepaint(covariant _Pocket8BitPixelBarPainter oldDelegate) =>
      oldDelegate.ratio != ratio || oldDelegate.fillColor != fillColor;
}

/// Stepped 8-bit downward pixel triangle indicator (classic Game Boy dialogue advance prompt).
class Pocket8BitDownArrow extends StatelessWidget {
  final Color color;

  const Pocket8BitDownArrow({
    super.key,
    this.color = const Color(0xFFDC2626),
  });

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      width: 10.0,
      height: 7.0,
      child: CustomPaint(
        painter: _Pocket8BitDownArrowPainter(color: color),
      ),
    );
  }
}

class _Pocket8BitDownArrowPainter extends CustomPainter {
  final Color color;

  const _Pocket8BitDownArrowPainter({required this.color});

  static final Paint _arrowPaint = Paint()..isAntiAlias = false;

  @override
  void paint(Canvas canvas, Size size) {
    final Paint p = _arrowPaint..color = color;
    canvas.drawRect(const Rect.fromLTWH(0.0, 0.0, 10.0, 2.0), p);
    canvas.drawRect(const Rect.fromLTWH(2.0, 2.0, 6.0, 2.0), p);
    canvas.drawRect(const Rect.fromLTWH(4.0, 4.0, 2.0, 2.0), p);
  }

  @override
  bool shouldRepaint(covariant _Pocket8BitDownArrowPainter oldDelegate) =>
      oldDelegate.color != color;
}

/// Quiet inline 8-bit pixel label / action link (no loud colored badge boxes).
class PocketRpgBadge extends StatelessWidget {
  final String label;
  final Color backgroundColor;
  final Color textColor;
  final double fontSize;
  final EdgeInsetsGeometry padding;
  final double borderWidth;
  final VoidCallback? onTap;

  const PocketRpgBadge({
    super.key,
    required this.label,
    this.backgroundColor = Colors.transparent,
    this.textColor = PocketRpgPalette.ink,
    this.fontSize = 9.5,
    this.padding = const EdgeInsets.symmetric(horizontal: 2.0, vertical: 1.0),
    this.borderWidth = 0.0,
    this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final bool isInteractive = onTap != null;
    final bool hasFill = backgroundColor.a > 0.01;
    final Color effectiveTextColor = hasFill ? textColor : PocketRpgPalette.ink;

    final Widget badge = Container(
      padding: (isInteractive || hasFill) ? padding : EdgeInsets.zero,
      decoration: hasFill
          ? BoxDecoration(
              color: backgroundColor,
              border: Border.all(
                color: PocketRpgPalette.ink,
                width: borderWidth > 0.0 ? borderWidth : 1.2,
              ),
              borderRadius: BorderRadius.circular(2.0),
            )
          : null,
      child: FittedBox(
        fit: BoxFit.scaleDown,
        child: Text(
          isInteractive && !label.startsWith('>') ? '>$label' : label,
          maxLines: 1,
          softWrap: false,
          style: PocketRpgPalette.mono(
            size: fontSize,
            color: effectiveTextColor,
          ),
        ),
      ),
    );

    if (!isInteractive) {
      return badge;
    }
    return GestureDetector(
      behavior: HitTestBehavior.opaque,
      onTap: onTap,
      child: badge,
    );
  }
}
