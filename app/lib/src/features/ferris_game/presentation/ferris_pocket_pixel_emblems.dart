import 'dart:math' as math;

import 'package:flutter/material.dart';

import 'ferris_pocket_models.dart';

/// 24x24 8-Bit Pixel-Art Portrait & Parody Crest Painter for Regional Gym Masters
/// and The Top 4 Silicon Pantheon (Jens, Dario, Demis, Sammy).
class PocketTrainerPortraitPainter extends CustomPainter {
  final TrainerPortraitKind portrait;

  const PocketTrainerPortraitPainter({required this.portrait});

  static final Paint _sharedPixelPaint = Paint()..isAntiAlias = false;

  static const Color _ink = Color(0xFF101810);
  static const Color _skin = Color(0xFFFDE68A);
  static const Color _skinShade = Color(0xFFF59E0B);
  static const Color _creamBg = Color(0xFFEFF8E0);
  static const Color _mintRing = Color(0xFFD6EAB8);

  void _px(
      Canvas canvas, Paint p, double s, int x, int y, int w, int h, Color c) {
    p.color = c;
    canvas.drawRect(
      Rect.fromLTWH(x * s, y * s, w * s + 0.25, h * s + 0.25),
      p,
    );
  }

  @override
  void paint(Canvas canvas, Size size) {
    final Paint p = _sharedPixelPaint;
    final double s = math.min(size.width, size.height) / 24.0;
    _paintMedallionBase(canvas, p, s);

    switch (portrait) {
      case TrainerPortraitKind.vaswaniDash:
      case TrainerPortraitKind.wauwobotTux:
        _paintVaswaniOrWauwobot(canvas, p, s);
      case TrainerPortraitKind.daoLlamaHerder:
      case TrainerPortraitKind.graydonArch:
        _paintDaoOrGraydon(canvas, p, s);
      case TrainerPortraitKind.jensLeatherJacket:
      case TrainerPortraitKind.darioConstitutional:
        _paintJensOrDario(canvas, p, s);
      case TrainerPortraitKind.demisAlphaKnight:
      case TrainerPortraitKind.sammyWorldOrb:
        _paintDemisOrSammy(canvas, p, s);
    }
  }

  void _paintMedallionBase(Canvas canvas, Paint p, double s) {
    // Stepped 24x24 8-bit octagonal cameo medallion (zero sharp square corners)
    _px(canvas, p, s, 5, 0, 14, 24, _ink);
    _px(canvas, p, s, 3, 1, 18, 22, _ink);
    _px(canvas, p, s, 1, 3, 22, 18, _ink);
    _px(canvas, p, s, 0, 5, 24, 14, _ink);

    // Inner stepped mint bevel + cream LCD backdrop
    _px(canvas, p, s, 5, 1, 14, 22, _mintRing);
    _px(canvas, p, s, 3, 2, 18, 20, _mintRing);
    _px(canvas, p, s, 2, 3, 20, 18, _mintRing);
    _px(canvas, p, s, 1, 5, 22, 14, _mintRing);

    _px(canvas, p, s, 6, 2, 12, 20, _creamBg);
    _px(canvas, p, s, 4, 3, 16, 18, _creamBg);
    _px(canvas, p, s, 3, 4, 18, 16, _creamBg);
    _px(canvas, p, s, 2, 6, 20, 12, _creamBg);
  }

  void _paintVaswaniOrWauwobot(Canvas canvas, Paint p, double s) {
    if (portrait == TrainerPortraitKind.vaswaniDash) {
      // Swept dark hair + Golden Attention headband + Cyan glasses + Dash Bird
      _px(canvas, p, s, 7, 2, 10, 3, const Color(0xFF1E293B));
      _px(canvas, p, s, 6, 3, 12, 2, const Color(0xFF1E293B));
      _px(canvas, p, s, 6, 5, 12, 2, const Color(0xFFFACC15));
      _px(canvas, p, s, 11, 5, 2, 2, const Color(0xFFEF4444));
      _px(canvas, p, s, 6, 7, 12, 6, _skin);
      _px(canvas, p, s, 7, 13, 10, 2, _skin);
      _px(canvas, p, s, 8, 14, 8, 1, _skinShade);
      // Cyan rectangular glasses + lens glints
      _px(canvas, p, s, 6, 8, 5, 3, const Color(0xFF0284C7));
      _px(canvas, p, s, 13, 8, 5, 3, const Color(0xFF0284C7));
      _px(canvas, p, s, 11, 9, 2, 1, const Color(0xFF0284C7));
      _px(canvas, p, s, 7, 8, 2, 1, Colors.white);
      _px(canvas, p, s, 14, 8, 2, 1, Colors.white);
      _px(canvas, p, s, 10, 12, 4, 1, _ink);
      // Stepped Transformer tunic shoulders + gold collar trim
      _px(canvas, p, s, 6, 15, 12, 7, const Color(0xFF0369A1));
      _px(canvas, p, s, 4, 16, 16, 5, const Color(0xFF0369A1));
      _px(canvas, p, s, 9, 15, 6, 2, const Color(0xFFFACC15));
      _px(canvas, p, s, 11, 17, 2, 5, const Color(0xFF38BDF8));
      // Detailed Dash hummingbird perched on right shoulder + orange beak
      _px(canvas, p, s, 16, 4, 5, 5, _ink);
      _px(canvas, p, s, 17, 5, 4, 4, const Color(0xFF38BDF8));
      _px(canvas, p, s, 18, 6, 2, 2, Colors.white);
      _px(canvas, p, s, 21, 6, 2, 2, const Color(0xFFFF8C00));
      // Golden lightning bolt emblem on left
      _px(canvas, p, s, 3, 6, 2, 3, const Color(0xFFFACC15));
      _px(canvas, p, s, 2, 8, 3, 2, const Color(0xFFFACC15));
      _px(canvas, p, s, 3, 10, 2, 2, const Color(0xFFF97316));
      return;
    }

    // Golden Ring-0 Crown + Tux penguin hood + 38C3 magenta visor + Blinkenlights
    _px(canvas, p, s, 8, 1, 8, 3, _ink);
    _px(canvas, p, s, 9, 2, 6, 2, const Color(0xFFFACC15));
    _px(canvas, p, s, 11, 1, 2, 1, const Color(0xFFFACC15));
    // Tux penguin hood framing face
    _px(canvas, p, s, 6, 4, 12, 10, const Color(0xFF0F172A));
    _px(canvas, p, s, 7, 6, 10, 7, _skin);
    _px(canvas, p, s, 8, 13, 8, 1, _skinShade);
    // 38C3 neon magenta & cyan cyber-visor
    _px(canvas, p, s, 6, 7, 12, 3, _ink);
    _px(canvas, p, s, 7, 8, 10, 2, const Color(0xFFA855F7));
    _px(canvas, p, s, 8, 8, 4, 1, const Color(0xFF2DD4BF));
    // Orange penguin beak crest on hood brow
    _px(canvas, p, s, 10, 5, 4, 2, const Color(0xFFF97316));
    // Tailored tuxedo coat + white shirt + crimson bow tie
    _px(canvas, p, s, 5, 14, 14, 8, const Color(0xFF0F172A));
    _px(canvas, p, s, 4, 16, 16, 5, const Color(0xFF0F172A));
    _px(canvas, p, s, 9, 14, 6, 8, Colors.white);
    _px(canvas, p, s, 10, 15, 4, 2, const Color(0xFFEF4444));
    // Blinkenlights LED towers on left & right
    for (int ly = 6; ly <= 12; ly += 3) {
      _px(canvas, p, s, 2, ly, 2, 2, const Color(0xFF2DD4BF));
      _px(canvas, p, s, 20, ly, 2, 2, const Color(0xFFEC4899));
    }
  }

  void _paintDaoOrGraydon(Canvas canvas, Paint p, double s) {
    if (portrait == TrainerPortraitKind.daoLlamaHerder) {
      // Wide-brim Andean sombrero + pink RoPE goggles + woven golden GGUF poncho
      _px(canvas, p, s, 7, 1, 10, 3, const Color(0xFFB45309));
      _px(canvas, p, s, 8, 2, 8, 2, const Color(0xFFD97706));
      _px(canvas, p, s, 3, 4, 18, 2, const Color(0xFF78350F));
      _px(canvas, p, s, 6, 3, 12, 1, const Color(0xFFEC4899));
      _px(canvas, p, s, 6, 6, 12, 7, _skin);
      _px(canvas, p, s, 7, 13, 10, 1, _skinShade);
      // Pink RoPE rotary goggles + white glints
      _px(canvas, p, s, 6, 7, 5, 3, const Color(0xFFEC4899));
      _px(canvas, p, s, 13, 7, 5, 3, const Color(0xFFEC4899));
      _px(canvas, p, s, 11, 8, 2, 1, _ink);
      _px(canvas, p, s, 7, 7, 2, 1, Colors.white);
      _px(canvas, p, s, 14, 7, 2, 1, Colors.white);
      _px(canvas, p, s, 10, 11, 4, 1, _ink);
      // Stepped Andean wool poncho with diamond GGUF weave
      _px(canvas, p, s, 5, 14, 14, 8, const Color(0xFFF59E0B));
      _px(canvas, p, s, 3, 16, 18, 5, const Color(0xFFD97706));
      _px(canvas, p, s, 7, 15, 10, 5, const Color(0xFFFEF08A));
      _px(canvas, p, s, 9, 16, 6, 3, const Color(0xFFEC4899));
      _px(canvas, p, s, 11, 17, 2, 1, Colors.white);
      // Mini white alpaca ear/head peeking on left
      _px(canvas, p, s, 2, 7, 3, 5, Colors.white);
      _px(canvas, p, s, 3, 8, 1, 1, _ink);
      return;
    }

    // Compiler Sage: Rust gear crown + long silver beard + Arch-Compiler robe
    _px(canvas, p, s, 7, 1, 10, 3, _ink);
    _px(canvas, p, s, 8, 2, 8, 2, const Color(0xFFEA580C));
    _px(canvas, p, s, 10, 1, 4, 1, const Color(0xFFFACC15));
    _px(canvas, p, s, 6, 4, 12, 6, _skin);
    // Wise brows & dark eyes
    _px(canvas, p, s, 7, 5, 3, 1, const Color(0xFFCBD5E1));
    _px(canvas, p, s, 14, 5, 3, 1, const Color(0xFFCBD5E1));
    _px(canvas, p, s, 8, 6, 2, 2, _ink);
    _px(canvas, p, s, 14, 6, 2, 2, _ink);
    // Cascading stepped silver-white beard
    _px(canvas, p, s, 6, 9, 12, 4, const Color(0xFFE2E8F0));
    _px(canvas, p, s, 7, 13, 10, 3, const Color(0xFFCBD5E1));
    _px(canvas, p, s, 9, 16, 6, 2, const Color(0xFFE2E8F0));
    _px(canvas, p, s, 10, 10, 4, 1, _skinShade);
    // Deep rust-orange robe + golden turbofish `::<T>` clasp
    _px(canvas, p, s, 4, 14, 16, 8, const Color(0xFF9A3412));
    _px(canvas, p, s, 6, 15, 12, 7, const Color(0xFFC2410C));
    _px(canvas, p, s, 9, 17, 6, 3, const Color(0xFFFACC15));
    // Floating orange/cyan borrow runes
    _px(canvas, p, s, 2, 6, 2, 5, const Color(0xFFFF6B35));
    _px(canvas, p, s, 20, 6, 2, 5, const Color(0xFF38BDF8));
  }

  void _paintJensOrDario(Canvas canvas, Paint p, double s) {
    if (portrait == TrainerPortraitKind.jensLeatherJacket) {
      // Swept silver hair + black aviators + leather biker jacket + spatula & wafer
      _px(canvas, p, s, 6, 2, 12, 3, const Color(0xFFE2E8F0));
      _px(canvas, p, s, 5, 4, 14, 2, const Color(0xFFCBD5E1));
      _px(canvas, p, s, 6, 6, 12, 7, _skin);
      _px(canvas, p, s, 8, 13, 8, 1, _skinShade);
      // Iconic dark aviator sunglasses with white diagonal glints
      _px(canvas, p, s, 6, 7, 5, 3, _ink);
      _px(canvas, p, s, 13, 7, 5, 3, _ink);
      _px(canvas, p, s, 11, 7, 2, 1, _ink);
      _px(canvas, p, s, 7, 7, 2, 1, Colors.white);
      _px(canvas, p, s, 14, 7, 2, 1, Colors.white);
      _px(canvas, p, s, 10, 11, 4, 1, _ink);
      // Black biker leather jacket + popped lapels + silver zipper
      _px(canvas, p, s, 5, 13, 4, 3, const Color(0xFF3F3F46));
      _px(canvas, p, s, 15, 13, 4, 3, const Color(0xFF3F3F46));
      _px(canvas, p, s, 4, 15, 16, 7, const Color(0xFF18181B));
      _px(canvas, p, s, 7, 15, 3, 4, const Color(0xFF52525B));
      _px(canvas, p, s, 14, 15, 3, 4, const Color(0xFF52525B));
      _px(canvas, p, s, 11, 16, 2, 6, const Color(0xFFCBD5E1));
      // Left: Golden kitchen spatula; Right: Neon-green GPU wafer die
      _px(canvas, p, s, 2, 5, 3, 4, const Color(0xFFFACC15));
      _px(canvas, p, s, 3, 9, 1, 5, const Color(0xFFFACC15));
      _px(canvas, p, s, 19, 6, 3, 6, const Color(0xFF84CC16));
      _px(canvas, p, s, 20, 7, 1, 4, const Color(0xFF15803D));
      return;
    }

    // Curly dark hair & philosopher beard + terracotta sweater + scroll & sunburst
    _px(canvas, p, s, 5, 1, 14, 4, const Color(0xFF27272A));
    _px(canvas, p, s, 4, 3, 16, 3, const Color(0xFF27272A));
    _px(canvas, p, s, 6, 5, 12, 7, _skin);
    _px(canvas, p, s, 8, 7, 2, 2, _ink);
    _px(canvas, p, s, 14, 7, 2, 2, _ink);
    // Full stepped philosopher beard + warm smile
    _px(canvas, p, s, 6, 10, 12, 3, const Color(0xFF3F3F46));
    _px(canvas, p, s, 7, 13, 10, 2, const Color(0xFF27272A));
    _px(canvas, p, s, 9, 11, 6, 1, _skin);
    // Warm terracotta sweater with ribbed collar
    _px(canvas, p, s, 4, 15, 16, 7, const Color(0xFFD97757));
    _px(canvas, p, s, 7, 14, 10, 2, const Color(0xFFB45309));
    // Left: Rolled Constitutional scroll; Right: Golden sunburst
    _px(canvas, p, s, 2, 5, 3, 6, const Color(0xFFFEF3C7));
    _px(canvas, p, s, 2, 7, 3, 2, const Color(0xFFDC2626));
    _px(canvas, p, s, 19, 6, 3, 3, const Color(0xFFFACC15));
    _px(canvas, p, s, 20, 5, 1, 5, const Color(0xFFFACC15));
  }

  void _paintDemisOrSammy(Canvas canvas, Paint p, double s) {
    if (portrait == TrainerPortraitKind.demisAlphaKnight) {
      // Neat dark hair + blue glasses + royal knight blazer + Go stones & helix
      _px(canvas, p, s, 6, 2, 12, 3, const Color(0xFF1E293B));
      _px(canvas, p, s, 6, 5, 12, 8, _skin);
      _px(canvas, p, s, 8, 13, 8, 1, _skinShade);
      // Blue-rimmed glasses
      _px(canvas, p, s, 6, 7, 5, 3, const Color(0xFF2563EB));
      _px(canvas, p, s, 13, 7, 5, 3, const Color(0xFF2563EB));
      _px(canvas, p, s, 11, 8, 2, 1, const Color(0xFF2563EB));
      _px(canvas, p, s, 7, 7, 2, 1, Colors.white);
      _px(canvas, p, s, 14, 7, 2, 1, Colors.white);
      _px(canvas, p, s, 10, 11, 4, 1, _ink);
      // Royal navy blazer + white shirt + gold Alpha-Helix tie
      _px(canvas, p, s, 4, 14, 16, 8, const Color(0xFF1E3A8A));
      _px(canvas, p, s, 9, 14, 6, 7, Colors.white);
      _px(canvas, p, s, 11, 15, 2, 6, const Color(0xFFFACC15));
      // Left: Black & White Go stones; Right: Cyan/gold protein helix
      _px(canvas, p, s, 2, 5, 3, 3, _ink);
      _px(canvas, p, s, 2, 9, 3, 3, Colors.white);
      _px(canvas, p, s, 19, 5, 3, 3, const Color(0xFF38BDF8));
      _px(canvas, p, s, 20, 8, 2, 3, const Color(0xFFFACC15));
      _px(canvas, p, s, 19, 11, 3, 2, const Color(0xFF38BDF8));
      return;
    }

    // Tousled brown hair + grey hoodie + blue prepper straps + Chrome World-Orb
    _px(canvas, p, s, 6, 2, 12, 3, const Color(0xFF78350F));
    _px(canvas, p, s, 5, 3, 14, 2, const Color(0xFF92400E));
    _px(canvas, p, s, 6, 5, 12, 8, _skin);
    _px(canvas, p, s, 8, 13, 8, 1, _skinShade);
    _px(canvas, p, s, 8, 7, 2, 2, _ink);
    _px(canvas, p, s, 14, 7, 2, 2, _ink);
    _px(canvas, p, s, 8, 7, 1, 1, Colors.white);
    _px(canvas, p, s, 14, 7, 1, 1, Colors.white);
    _px(canvas, p, s, 10, 11, 4, 1, _ink);
    // Grey zip hoodie + royal blue survival backpack straps
    _px(canvas, p, s, 4, 14, 16, 8, const Color(0xFF64748B));
    _px(canvas, p, s, 6, 14, 3, 8, const Color(0xFF2563EB));
    _px(canvas, p, s, 15, 14, 3, 8, const Color(0xFF2563EB));
    _px(canvas, p, s, 11, 15, 2, 7, const Color(0xFFCBD5E1));
    // Glowing Chrome & Emerald Iris World-Orb floating on right
    _px(canvas, p, s, 17, 4, 5, 5, _ink);
    _px(canvas, p, s, 18, 5, 3, 3, const Color(0xFF10B981));
    _px(canvas, p, s, 19, 6, 1, 1, Colors.white);
    _px(canvas, p, s, 2, 6, 3, 3, const Color(0xFFFACC15));
  }

  @override
  bool shouldRepaint(covariant PocketTrainerPortraitPainter oldDelegate) =>
      oldDelegate.portrait != portrait;
}

/// 14x14 8-Bit Gym Badge & Top-4 Silicon Crest Painter (`0..7`).
class PocketBadgeCrestPainter extends CustomPainter {
  final int trainerIndex;
  final bool isUnlocked;
  final Color accentColor;

  const PocketBadgeCrestPainter({
    required this.trainerIndex,
    required this.isUnlocked,
    required this.accentColor,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final Paint p = PocketTrainerPortraitPainter._sharedPixelPaint;
    const Color ink = Color(0xFF101810);
    final double s = math.min(size.width, size.height) / 12.0;

    void px(int x, int y, int w, int h, Color c) {
      p.color = c;
      canvas.drawRect(
        Rect.fromLTWH(x * s, y * s, w * s + 0.2, h * s + 0.2),
        p,
      );
    }

    final Color mainCol = isUnlocked ? accentColor : const Color(0xFF475569);
    final Color hiCol =
        isUnlocked ? const Color(0xFFFACC15) : const Color(0xFF64748B);
    final Color coreCol = isUnlocked ? Colors.white : const Color(0xFF334155);

    // Stepped octagonal badge silhouette
    px(3, 0, 6, 12, ink);
    px(1, 1, 10, 10, ink);
    px(0, 3, 12, 6, ink);

    px(3, 1, 6, 10, mainCol);
    px(2, 2, 8, 8, mainCol);
    px(1, 3, 10, 6, mainCol);

    switch (trainerIndex % 8) {
      case 0: // IMPELLER wing + bolt
        px(3, 3, 6, 2, hiCol);
        px(5, 5, 3, 4, coreCol);
      case 1: // BLINKEN crown
        px(3, 3, 6, 2, hiCol);
        px(4, 6, 4, 3, coreCol);
      case 2: // GGUF diamond tensor
        px(5, 2, 2, 8, hiCol);
        px(2, 5, 8, 2, hiCol);
        px(5, 5, 2, 2, coreCol);
      case 3: // BORROW gear core
        px(3, 3, 6, 6, hiCol);
        px(5, 5, 2, 2, ink);
      case 4: // WAFER 4x4 die
        px(3, 3, 6, 6, hiCol);
        px(4, 4, 2, 2, coreCol);
        px(7, 7, 1, 1, coreCol);
      case 5: // SCROLL sunburst
        px(5, 2, 2, 8, hiCol);
        px(2, 5, 8, 2, hiCol);
        px(4, 4, 4, 4, coreCol);
      case 6: // HELIX twin strand
        px(3, 3, 3, 3, ink);
        px(6, 6, 3, 3, coreCol);
        px(6, 3, 3, 2, hiCol);
      default: // WORLD-ORB iris
        px(3, 3, 6, 6, coreCol);
        px(4, 4, 4, 4, hiCol);
        px(5, 5, 2, 2, ink);
    }
  }

  @override
  bool shouldRepaint(covariant PocketBadgeCrestPainter oldDelegate) =>
      oldDelegate.trainerIndex != trainerIndex ||
      oldDelegate.isUnlocked != isUnlocked ||
      oldDelegate.accentColor != accentColor;
}

/// 12x12 8-Bit Pixel Skill Emblem Painter for the 6 Spec Tree nodes.
class PocketSpecNodeIconPainter extends CustomPainter {
  final PocketSpecNodeId node;
  final bool isUnlocked;
  final Color branchColor;

  const PocketSpecNodeIconPainter({
    required this.node,
    required this.isUnlocked,
    required this.branchColor,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final Paint p = PocketTrainerPortraitPainter._sharedPixelPaint;
    const Color ink = Color(0xFF101810);
    const Color gold = Color(0xFFFACC15);
    final double s = math.min(size.width, size.height) / 12.0;

    void px(int x, int y, int w, int h, Color c) {
      p.color = c;
      canvas.drawRect(
        Rect.fromLTWH(x * s, y * s, w * s + 0.2, h * s + 0.2),
        p,
      );
    }

    // Stepped octagonal skill medallion
    px(2, 0, 8, 12, ink);
    px(0, 2, 12, 8, ink);
    px(1, 1, 10, 10, ink);

    final Color fill = isUnlocked ? branchColor : const Color(0xFF334155);
    px(2, 1, 8, 10, fill);
    px(1, 2, 10, 8, fill);

    switch (node) {
      case PocketSpecNodeId.aegisCarapace:
        // Heater shield with white/gold cross
        px(3, 2, 6, 6, Colors.white);
        px(4, 8, 4, 2, Colors.white);
        px(5, 3, 2, 5, gold);
        px(4, 4, 4, 2, gold);
      case PocketSpecNodeId.aegisDropGuard:
        // Spiked mirror shield with counter-arrows
        px(3, 3, 6, 6, gold);
        px(4, 4, 4, 4, const Color(0xFF38BDF8));
        px(1, 5, 2, 2, Colors.white);
        px(9, 5, 2, 2, Colors.white);
      case PocketSpecNodeId.strikerFlashCrit:
        // Twin crossed lightning bolts
        px(6, 1, 3, 3, gold);
        px(4, 4, 4, 3, Colors.white);
        px(3, 7, 3, 4, gold);
      case PocketSpecNodeId.strikerUltimateAwaken:
        // Blazing 3-prong supernova crown
        px(2, 3, 2, 5, gold);
        px(5, 2, 2, 6, gold);
        px(8, 3, 2, 5, gold);
        px(2, 7, 8, 2, Colors.white);
      case PocketSpecNodeId.fieldMagnetPod:
        // U-Magnet + glowing Crab-Pod
        px(2, 2, 2, 6, const Color(0xFFEF4444));
        px(8, 2, 2, 6, const Color(0xFFEF4444));
        px(2, 7, 8, 2, Colors.white);
        px(5, 3, 2, 3, gold);
      case PocketSpecNodeId.fieldSovereignEvolve:
        // DNA Evolution Helix + Sovereign Crown
        px(3, 2, 6, 2, gold);
        px(3, 5, 6, 2, Colors.white);
        px(3, 8, 6, 2, const Color(0xFF38BDF8));
        px(4, 4, 2, 1, Colors.white);
        px(6, 7, 2, 1, gold);
    }
  }

  @override
  bool shouldRepaint(covariant PocketSpecNodeIconPainter oldDelegate) =>
      oldDelegate.node != node ||
      oldDelegate.isUnlocked != isUnlocked ||
      oldDelegate.branchColor != branchColor;
}

/// Stepped 8-Bit Pixel Conduit Pipe connecting Tier 1 and Tier 2 Spec Nodes.
class PocketSpecConduitPainter extends CustomPainter {
  final bool isActive;
  final Color activeColor;

  const PocketSpecConduitPainter({
    required this.isActive,
    required this.activeColor,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final Paint p = PocketTrainerPortraitPainter._sharedPixelPaint;
    const Color ink = Color(0xFF101810);
    final double cy = size.height * 0.5;
    final double w = size.width;

    // Outer pixel pipe casing
    p.color = ink;
    canvas.drawRect(Rect.fromLTWH(0, cy - 4.0, w, 8.0), p);

    // Inner energy core
    p.color = isActive ? activeColor : const Color(0xFF64748B);
    canvas.drawRect(Rect.fromLTWH(1.5, cy - 2.0, w - 3.0, 4.0), p);

    // Pixel arrowhead in center
    p.color = isActive ? const Color(0xFFFACC15) : const Color(0xFFCBD5E1);
    canvas.drawRect(Rect.fromLTWH(w * 0.45, cy - 3.0, 3.0, 6.0), p);
    canvas.drawRect(Rect.fromLTWH(w * 0.45 + 3.0, cy - 1.5, 2.5, 3.0), p);
  }

  @override
  bool shouldRepaint(covariant PocketSpecConduitPainter oldDelegate) =>
      oldDelegate.isActive != isActive ||
      oldDelegate.activeColor != activeColor;
}

/// 10x10 8-Bit Crab-Pod Capture Status Icon (Caught Pod / Seen Ring / Uncaught Lock).
class PocketCaughtPodIconPainter extends CustomPainter {
  final bool isCaught;
  final bool isSeen;

  const PocketCaughtPodIconPainter({
    required this.isCaught,
    this.isSeen = true,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final Paint p = PocketTrainerPortraitPainter._sharedPixelPaint;
    const Color ink = Color(0xFF101810);
    final double s = math.min(size.width, size.height) / 10.0;

    void px(int x, int y, int w, int h, Color c) {
      p.color = c;
      canvas.drawRect(
        Rect.fromLTWH(x * s, y * s, w * s + 0.2, h * s + 0.2),
        p,
      );
    }

    // Stepped round 10x10 pod silhouette
    px(2, 0, 6, 10, ink);
    px(1, 1, 8, 8, ink);
    px(0, 2, 10, 6, ink);

    if (isCaught) {
      // Crimson top hemisphere + white bottom hemisphere + gold center clasp
      px(2, 1, 6, 4, const Color(0xFFDC2626));
      px(1, 2, 8, 3, const Color(0xFFEF4444));
      px(2, 2, 2, 1, Colors.white); // Specular glint
      px(1, 5, 8, 3, Colors.white);
      px(2, 8, 6, 1, const Color(0xFFE2E8F0));
      px(1, 4, 8, 2, ink);
      px(4, 4, 2, 2, const Color(0xFFFACC15));
    } else if (isSeen) {
      px(2, 2, 6, 6, const Color(0xFFD6EAB8));
      px(4, 4, 2, 2, ink);
    } else {
      // Encrypted dark pod silhouette with gold question/lock core
      px(2, 2, 6, 6, const Color(0xFF475569));
      px(4, 3, 2, 4, const Color(0xFFFACC15));
    }
  }

  @override
  bool shouldRepaint(covariant PocketCaughtPodIconPainter oldDelegate) =>
      oldDelegate.isCaught != isCaught || oldDelegate.isSeen != isSeen;
}

/// Stepped 8-Bit Habitat Pedestal painted underneath creatures in DEX and CENTER.
class PocketHabitatPedestalPainter extends CustomPainter {
  final Color accentColor;
  final bool isHighlighted;

  const PocketHabitatPedestalPainter({
    required this.accentColor,
    this.isHighlighted = false,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final Paint p = PocketTrainerPortraitPainter._sharedPixelPaint;
    const Color ink = Color(0xFF101810);
    final double w = size.width;
    final double h = size.height;
    final double baseTop = h * 0.66;

    // Outer stepped elliptical shadow ring
    p.color = ink;
    canvas.drawRect(Rect.fromLTWH(w * 0.12, baseTop + 2.0, w * 0.76, 6.0), p);
    canvas.drawRect(Rect.fromLTWH(w * 0.06, baseTop + 4.0, w * 0.88, 3.5), p);

    // Inner elemental habitat surface
    p.color = isHighlighted
        ? const Color(0xFFFACC15)
        : Color.lerp(accentColor, const Color(0xFFD6EAB8), 0.45)!;
    canvas.drawRect(Rect.fromLTWH(w * 0.15, baseTop + 3.0, w * 0.70, 4.0), p);
    p.color = Colors.white.withValues(alpha: 0.65);
    canvas.drawRect(Rect.fromLTWH(w * 0.24, baseTop + 3.5, w * 0.32, 1.5), p);
  }

  @override
  bool shouldRepaint(covariant PocketHabitatPedestalPainter oldDelegate) =>
      oldDelegate.accentColor != accentColor ||
      oldDelegate.isHighlighted != isHighlighted;
}
