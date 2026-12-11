import 'package:flutter/material.dart';

import 'ferris_multiverse_svg_painter.dart';

/// 8-Bit Pixel Mart Scene Painter for Game Boy Retro Mart.
class RetroPixelMartScenePainter extends CustomPainter {
  static final Paint _sharedPaint = Paint()..isAntiAlias = false;

  const RetroPixelMartScenePainter();

  @override
  void paint(Canvas canvas, Size size) {
    final Paint p = _sharedPaint;
    p.style = PaintingStyle.fill;
    const Color ink = Color(0xFF101810);
    final double w = size.width;
    final double h = size.height;

    // Checkerboard Floor
    const double tile = 10.0;
    for (double y = 0; y < h; y += tile) {
      for (double x = 0; x < w; x += tile) {
        final bool alt = ((x ~/ tile) + (y ~/ tile)) % 2 == 0;
        p.color = alt ? const Color(0xFFC7CDBC) : const Color(0xFFB4BCA8);
        canvas.drawRect(Rect.fromLTWH(x, y, tile, tile), p);
      }
    }

    // Shelves with Stock Items
    final double shelfH = h * 0.44;
    p.color = const Color(0xFF451A03);
    canvas.drawRect(Rect.fromLTWH(0, 0, w, shelfH), p);

    // Decorative Window in Background
    if (w >= 140.0) {
      const double winW = 50.0;
      const double winH = 26.0;
      final double winX = (w - winW) * 0.5;
      final double winY = 6.0;
      p.color = ink;
      canvas.drawRect(Rect.fromLTWH(winX - 2, winY - 2, 54, winH + 4), p);
      p.color = const Color(0xFF0284C7);
      canvas.drawRect(Rect.fromLTWH(winX, winY, 50, winH), p);
      p.color = const Color(0xFF7DD3FC);
      canvas.drawRect(Rect.fromLTWH(winX + 4, winY + 3, 18, 3), p);
      p.color = ink;
      canvas.drawRect(Rect.fromLTWH(winX + 24, winY, 2, winH), p);
      canvas.drawRect(Rect.fromLTWH(winX, winY + winH * 0.5, 50, 2), p);
    }

    p.color = const Color(0xFF854D0E);
    canvas.drawRect(Rect.fromLTWH(0, shelfH * 0.58, w, 4.0), p);
    canvas.drawRect(Rect.fromLTWH(0, shelfH - 4.0, w, 4.0), p);
    final int maxSlots = ((w - 12.0) / 14.0).floor();
    final int slots = maxSlots.clamp(4, 64);
    for (int row = 0; row < 2; row++) {
      final double by = row == 0 ? shelfH * 0.58 - 10.0 : shelfH - 14.0;
      for (int i = 0; i < slots; i++) {
        final double bx = 6.0 + i * 14.0;
        p.color = (i + row) % 3 == 0
            ? const Color(0xFFF59E0B)
            : ((i + row) % 3 == 1
                ? const Color(0xFFEF4444)
                : const Color(0xFF38BDF8));
        canvas.drawRect(Rect.fromLTWH(bx, by, 7.0, 9.0), p);
      }
    }
    p.color = ink;
    canvas.drawRect(Rect.fromLTWH(0, shelfH, w, 2.5), p);

    // Clerk Crab Sprite behind Counter
    final double counterY = h * 0.58;
    final double clerkW = (w * 0.58).clamp(84.0, 142.0);
    final double clerkH = clerkW * 0.74;
    canvas.save();
    canvas.translate((w - clerkW) * 0.52, counterY - clerkH * 0.74);
    const FerrisMultiverseSvgPainter(
      species: MultiverseFerrisId.chronoFerris,
      retroLcdTint: true,
      evolutionStage: 2,
    ).paint(canvas, Size(clerkW, clerkH));
    canvas.restore();

    // Wooden Shop Counter
    final double counterW = w - 12.0;
    final double counterH = h * 0.30;
    p.color = const Color(0xFF854D0E);
    canvas.drawRect(Rect.fromLTWH(6, counterY, counterW, counterH), p);
    p.color = const Color(0xFFD97706);
    canvas.drawRect(Rect.fromLTWH(6, counterY, counterW, 5.0), p);

    p
      ..color = ink
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.4;
    canvas.drawRect(Rect.fromLTWH(6, counterY, counterW, counterH), p);
    p.style = PaintingStyle.fill;
  }

  @override
  bool shouldRepaint(covariant RetroPixelMartScenePainter oldDelegate) => false;
}

/// 8-Bit Pixel Mart Item Icon Painter.
class RetroPixelItemIconPainter extends CustomPainter {
  static final Paint _sharedPaint = Paint()..isAntiAlias = false;

  final int itemIndex;
  const RetroPixelItemIconPainter({required this.itemIndex});

  @override
  void paint(Canvas canvas, Size size) {
    final Paint p = _sharedPaint;
    p.style = PaintingStyle.fill;
    const Color ink = Color(0xFF101810);
    const Color gold = Color(0xFFFACC15);
    final double s = size.width / 16.0;

    void px(int x, int y, int w, int h, Color c) {
      p.color = c;
      canvas.drawRect(Rect.fromLTWH(x * s, y * s, w * s + 0.2, h * s + 0.2), p);
    }

    px(3, 0, 10, 16, ink);
    px(1, 1, 14, 14, ink);
    px(0, 3, 16, 10, ink);
    px(3, 1, 10, 14, const Color(0xFFF8FCEF));
    px(2, 2, 12, 12, const Color(0xFFF8FCEF));
    px(1, 3, 14, 10, const Color(0xFFF8FCEF));

    switch (itemIndex % 7) {
      case 0: // Kelp Tonic
        px(6, 1, 4, 2, const Color(0xFF2563EB));
        px(6, 3, 4, 2, ink);
        px(7, 3, 2, 2, const Color(0xFFF59E0B));
        px(4, 5, 8, 9, ink);
        px(5, 6, 6, 7, const Color(0xFFD97706));
        px(5, 8, 6, 4, Colors.white);
        px(7, 8, 2, 4, const Color(0xFF16A34A));
        px(6, 9, 4, 2, const Color(0xFF16A34A));
      case 1: // Rocket Pod
        px(4, 2, 8, 12, ink);
        px(2, 4, 12, 8, ink);
        px(3, 3, 10, 10, ink);
        px(4, 3, 8, 4, const Color(0xFFDC2626));
        px(3, 4, 10, 3, const Color(0xFFEF4444));
        px(4, 4, 3, 2, Colors.white);
        px(3, 9, 10, 3, Colors.white);
        px(2, 7, 12, 2, ink);
        px(6, 6, 4, 4, ink);
        px(7, 7, 2, 2, gold);
      case 2: // Shield
        px(3, 2, 10, 8, ink);
        px(4, 10, 8, 2, ink);
        px(6, 12, 4, 2, ink);
        px(4, 3, 8, 6, const Color(0xFF2563EB));
        px(5, 9, 6, 2, const Color(0xFF1D4ED8));
        px(7, 4, 2, 7, const Color(0xFF93C5FD));
        px(5, 5, 6, 2, const Color(0xFF93C5FD));
        px(7, 5, 2, 2, gold);
      case 3: // QFP Chip
        for (final int pin in const <int>[4, 7, 10]) {
          px(pin, 2, 2, 2, gold);
          px(pin, 12, 2, 2, gold);
          px(2, pin, 2, 2, gold);
          px(12, pin, 2, 2, gold);
        }
        px(4, 4, 8, 8, ink);
        px(5, 5, 6, 6, const Color(0xFF9333EA));
        px(6, 6, 4, 4, const Color(0xFFF97316));
      case 4: // Borrow-Checker Amulet
        px(3, 3, 10, 10, ink);
        px(4, 3, 8, 10, gold);
        px(5, 4, 6, 8, const Color(0xFFFDE047));
        px(6, 5, 4, 6, const Color(0xFFDC2626));
        px(7, 7, 2, 2, Colors.white);
      case 5: // Thermal Heatsink
        px(2, 2, 12, 12, ink);
        px(3, 3, 10, 10, const Color(0xFF64748B));
        for (final int fx in const <int>[4, 7, 10]) {
          px(fx, 3, 2, 10, const Color(0xFF38BDF8));
        }
        px(5, 7, 6, 2, const Color(0xFF0284C7));
      default: // Overdrive Battery (case 6)
        px(3, 3, 10, 11, ink);
        px(6, 1, 4, 2, gold);
        px(4, 4, 8, 9, const Color(0xFFEA580C));
        px(7, 5, 3, 2, gold);
        px(6, 7, 3, 2, gold);
    }
  }

  @override
  bool shouldRepaint(covariant RetroPixelItemIconPainter oldDelegate) =>
      oldDelegate.itemIndex != itemIndex;
}
