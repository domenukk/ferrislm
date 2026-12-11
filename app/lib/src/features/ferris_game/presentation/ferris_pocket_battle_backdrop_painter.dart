import 'dart:math' as math;
import 'package:flutter/material.dart';

import 'ferris_pocket_combat_types.dart';

/// High-Contrast 8-Bit Pokémon Game Boy Color Battle Arena Backdrop + Stepped Pixel Terraces & VFX.
class PocketBattleArenaBackdropPainter extends CustomPainter {
  final double phase;
  final Color enemyAuraColor;
  final Color playerAuraColor;
  final double overdriveCharge;
  final double attackFxProgress;
  final bool attackFromPlayer;
  final Color attackFxColor;
  final MoveAnimStyle attackAnimStyle;

  const PocketBattleArenaBackdropPainter({
    required this.phase,
    required this.enemyAuraColor,
    required this.playerAuraColor,
    required this.overdriveCharge,
    required this.attackFxProgress,
    required this.attackFromPlayer,
    required this.attackFxColor,
    this.attackAnimStyle = MoveAnimStyle.rustClawSlash,
  });

  static final Paint _sharedPixelPaint = Paint()..isAntiAlias = false;

  @override
  void paint(Canvas canvas, Size size) {
    final double w = size.width;
    final double h = size.height;
    final Paint p = _sharedPixelPaint;
    const Color ink = Color(0xFF101810);

    // 1. Crisp High-Contrast Game Boy Color Ivory-Sage Battle Sky & Ground
    p.color = const Color(0xFFEFF8E0);
    canvas.drawRect(Rect.fromLTWH(0, 0, w, h), p);

    final double horizonY = (h * 0.47).floorToDouble();
    p.color = const Color(0xFFDCECC4);
    canvas.drawRect(Rect.fromLTWH(0, horizonY, w, h - horizonY), p);

    // Subtle 8-Bit Horizon Reef Ridge & Stepped Horizon Band (clean, zero mid-screen clutter)
    p.color = const Color(0xFF88B860);
    canvas.drawRect(Rect.fromLTWH(0, horizonY - 3.0, w, 3.0), p);
    p.color = ink;
    canvas.drawRect(Rect.fromLTWH(0, horizonY, w, 2.0), p);

    p.color = const Color(0xFFC8DCAC);
    for (double y = 12.0; y < h; y += 12.0) {
      canvas.drawRect(Rect.fromLTWH(0, y, w, 1.0), p);
    }

    // 2. Enemy 8-Bit Terraced Grass/Stone Platform (Top-Right)
    final Offset enemyCenter = Offset(w * 0.75, h * 0.39);
    final double enemyRx = w * 0.165;
    _draw8BitTerracePlatform(
      canvas: canvas,
      center: enemyCenter,
      rx: enemyRx,
      ry: enemyRx * 0.28,
    );

    // 3. Player 8-Bit Foreground Terraced Platform (Bottom-Left)
    final Offset playerCenter = Offset(w * 0.23, h * 0.85);
    final double playerRx = w * 0.19;
    _draw8BitTerracePlatform(
      canvas: canvas,
      center: playerCenter,
      rx: playerRx,
      ry: playerRx * 0.28,
    );
  }

  void _draw8BitTerracePlatform({
    required Canvas canvas,
    required Offset center,
    required double rx,
    required double ry,
  }) {
    final Paint p = _sharedPixelPaint;
    const Color ink = Color(0xFF101810);

    const int slices = 7;
    for (int s = -slices; s <= slices; s++) {
      final double norm = s / slices;
      final double span = math.sqrt((1.0 - norm * norm).clamp(0.0, 1.0));
      final double sliceW = (rx * 2.0 * span / 6.0).floorToDouble() * 6.0;
      final double sliceH = (ry * 2.0 / (slices * 2 + 1)).ceilToDouble() + 1.0;
      final double y = (center.dy + norm * ry).floorToDouble();
      final double x = (center.dx - sliceW * 0.5).floorToDouble();

      p.color = ink;
      canvas.drawRect(
          Rect.fromLTWH(x - 4.0, y + 5.0, sliceW + 8.0, sliceH + 2.0), p);
      p.color = const Color(0xFF3B7A2E);
      canvas.drawRect(Rect.fromLTWH(x - 2.0, y + 2.5, sliceW + 4.0, sliceH), p);
      p.color = s.abs() == slices
          ? ink
          : (s.isEven ? const Color(0xFF8CD860) : const Color(0xFF74C248));
      canvas.drawRect(Rect.fromLTWH(x, y, sliceW, sliceH), p);
    }
  }

  @override
  bool shouldRepaint(covariant PocketBattleArenaBackdropPainter oldDelegate) =>
      oldDelegate.phase != phase ||
      oldDelegate.overdriveCharge != overdriveCharge ||
      oldDelegate.enemyAuraColor != enemyAuraColor ||
      oldDelegate.playerAuraColor != playerAuraColor;
}

/// Foreground attack VFX painter rendering animated slashes, beams, ice spikes,
/// orbital strikes, and healing pulses OVER sprites driven by [attackFxProgress].
class PocketBattleAttackFxPainter extends CustomPainter {
  final double phase;
  final double attackFxProgress;
  final bool attackFromPlayer;
  final Color attackFxColor;
  final MoveAnimStyle attackAnimStyle;

  const PocketBattleAttackFxPainter({
    required this.phase,
    required this.attackFxProgress,
    required this.attackFromPlayer,
    required this.attackFxColor,
    this.attackAnimStyle = MoveAnimStyle.rustClawSlash,
  });

  static final Paint _sharedFxPaint = Paint()..isAntiAlias = false;

  @override
  void paint(Canvas canvas, Size size) {
    final double t = attackFxProgress.clamp(0.0, 1.0);
    if (t <= 0.01 || size.width < 160.0) {
      return;
    }
    final double w = size.width;
    final double h = size.height;
    final Paint p = _sharedFxPaint;
    final Offset enemyCenter = Offset(w * 0.75, h * 0.39);
    final Offset playerCenter = Offset(w * 0.23, h * 0.85);
    final Offset start = attackFromPlayer
        ? Offset(playerCenter.dx + w * 0.04, playerCenter.dy - h * 0.18)
        : Offset(enemyCenter.dx - w * 0.04, enemyCenter.dy - h * 0.11);
    final Offset end = attackFromPlayer
        ? Offset(enemyCenter.dx, enemyCenter.dy - h * 0.11)
        : Offset(playerCenter.dx, playerCenter.dy - h * 0.15);

    switch (attackAnimStyle) {
      case MoveAnimStyle.rustClawSlash:
      case MoveAnimStyle.llamaWoolBeam:
      case MoveAnimStyle.dartFeatherStorm:
        _paintProjectileOrBeamFx(canvas, p, start, end, t);
      case MoveAnimStyle.cryoGlacierSpike:
      case MoveAnimStyle.voidOrbitalStrike:
      case MoveAnimStyle.healPulse:
      case MoveAnimStyle.gpuMatrixWave:
        _paintElementalOrSupportFx(canvas, p, start, end, t);
    }
  }

  void _paintProjectileOrBeamFx(
    Canvas canvas,
    Paint p,
    Offset start,
    Offset end,
    double t,
  ) {
    const Color ink = Color(0xFF101810);
    final double envelope = math.sin(t * math.pi).clamp(0.2, 1.0);
    switch (attackAnimStyle) {
      case MoveAnimStyle.rustClawSlash:
        // Twin glowing X-scissor pincer slashes sweeping progressively across target
        final int visibleSteps = (t * 7.0).ceil().clamp(1, 7);
        for (int s = -1; s <= 1; s += 2) {
          for (int i = 0; i < visibleSteps; i++) {
            final int k = i - 3;
            final Offset slashPt = end.translate(k * 6.5, k * s * 5.0);
            p.color = ink.withValues(alpha: envelope);
            canvas.drawRect(
              Rect.fromCenter(center: slashPt, width: 10.0, height: 10.0),
              p,
            );
            p.color =
                (k.isEven ? const Color(0xFFFF6B35) : const Color(0xFFFACC15))
                    .withValues(alpha: envelope);
            canvas.drawRect(
              Rect.fromCenter(center: slashPt, width: 7.0, height: 7.0),
              p,
            );
          }
        }
      case MoveAnimStyle.llamaWoolBeam:
        // Golden-magenta RoPE attention helix advancing from start to end with t
        const int steps = 7;
        for (int i = 0; i <= steps; i++) {
          final double frac = (i / steps) * t;
          final double wave =
              math.sin(frac * math.pi * 4.0 + phase * 6.28) * 11.0 * envelope;
          final Offset pt = Offset.lerp(start, end, frac)!.translate(0.0, wave);
          p.color = ink.withValues(alpha: envelope);
          canvas.drawRect(
            Rect.fromCenter(center: pt, width: 13.0, height: 13.0),
            p,
          );
          p.color =
              (i.isEven ? const Color(0xFFF59E0B) : const Color(0xFFEC4899))
                  .withValues(alpha: envelope);
          canvas.drawRect(
            Rect.fromCenter(center: pt, width: 9.0, height: 9.0),
            p,
          );
        }
      case MoveAnimStyle.dartFeatherStorm:
        // High-speed cobalt-cyan origami Dart triangles flying across [0..t]
        for (int i = 0; i < 6; i++) {
          final double frac =
              (((i + 1) / 6.0) * 0.65 + t * 0.35).clamp(0.0, 1.0);
          final Offset pt = Offset.lerp(start, end, frac)!
              .translate((i.isEven ? -6.0 : 6.0), (i % 3 - 1) * 7.0);
          p.color = ink.withValues(alpha: envelope);
          canvas.drawRect(
            Rect.fromCenter(center: pt, width: 14.0, height: 8.0),
            p,
          );
          p.color =
              (i.isEven ? const Color(0xFF38BDF8) : const Color(0xFFFACC15))
                  .withValues(alpha: envelope);
          canvas.drawRect(
            Rect.fromCenter(center: pt, width: 10.0, height: 5.0),
            p,
          );
        }
      default:
        break;
    }
  }

  void _paintElementalOrSupportFx(
    Canvas canvas,
    Paint p,
    Offset start,
    Offset end,
    double t,
  ) {
    const Color ink = Color(0xFF101810);
    final double envelope = math.sin(t * math.pi).clamp(0.2, 1.0);
    switch (attackAnimStyle) {
      case MoveAnimStyle.cryoGlacierSpike:
        // Shattering teal-white icicle pillars erupting smoothly with envelope
        for (int c = -2; c <= 2; c++) {
          final double ix = end.dx + c * 11.0;
          final double ih = (26.0 - c.abs() * 4.5) * envelope;
          p.color = ink.withValues(alpha: envelope);
          canvas.drawRect(
            Rect.fromLTWH(ix - 4.5, end.dy - ih - 2.0, 9.0, ih + 4.0),
            p,
          );
          p.color =
              (c.isEven ? const Color(0xFF2DD4BF) : const Color(0xFFE0F2FE))
                  .withValues(alpha: envelope);
          canvas.drawRect(Rect.fromLTWH(ix - 3.0, end.dy - ih, 6.0, ih), p);
        }
      case MoveAnimStyle.voidOrbitalStrike:
        // Purple-emerald singularity ring expanding and pulsing with t
        final double ringScale = 0.55 + envelope * 0.65;
        p.color = ink.withValues(alpha: envelope);
        canvas.drawRect(
          Rect.fromCenter(
            center: end,
            width: 42.0 * ringScale,
            height: 42.0 * ringScale,
          ),
          p,
        );
        p.color = const Color(0xFFA855F7).withValues(alpha: envelope);
        canvas.drawRect(
          Rect.fromCenter(
            center: end,
            width: 34.0 * ringScale,
            height: 34.0 * ringScale,
          ),
          p,
        );
        p.color = const Color(0xFF10B981).withValues(alpha: envelope);
        canvas.drawRect(
          Rect.fromCenter(
            center: end,
            width: 18.0 * ringScale,
            height: 18.0 * ringScale,
          ),
          p,
        );
        p.color = Colors.white.withValues(alpha: envelope);
        canvas.drawRect(
          Rect.fromCenter(
            center: end,
            width: 8.0 * ringScale,
            height: 8.0 * ringScale,
          ),
          p,
        );
      case MoveAnimStyle.healPulse:
        // Emerald Kelp Tonic & golden star restoration aura rising with t
        for (int r = 0; r < 4; r++) {
          final Offset star = start.translate(
            (r - 1.5) * 14.0,
            -8.0 - (r % 2) * 10.0 - t * 18.0,
          );
          p.color = ink.withValues(alpha: envelope);
          canvas.drawRect(
            Rect.fromCenter(center: star, width: 10.0, height: 10.0),
            p,
          );
          p.color =
              (r.isEven ? const Color(0xFF22C55E) : const Color(0xFFFACC15))
                  .withValues(alpha: envelope);
          canvas.drawRect(
            Rect.fromCenter(center: star, width: 7.0, height: 7.0),
            p,
          );
        }
      case MoveAnimStyle.gpuMatrixWave:
        const int steps = 5;
        for (int i = 0; i <= steps; i++) {
          final double frac = (i / steps) * t;
          final Offset pt = Offset.lerp(start, end, frac)!;
          final double boxSize = (i % 2 == 0) ? 10.0 : 8.0;
          p.color = ink.withValues(alpha: envelope);
          canvas.drawRect(
            Rect.fromCenter(
              center: pt,
              width: boxSize + 3.5,
              height: boxSize + 3.5,
            ),
            p,
          );
          p.color =
              (i.isEven ? const Color(0xFF38BDF8) : const Color(0xFFFACC15))
                  .withValues(alpha: envelope);
          canvas.drawRect(
            Rect.fromCenter(center: pt, width: boxSize, height: boxSize),
            p,
          );
        }
      default:
        break;
    }
  }

  @override
  bool shouldRepaint(covariant PocketBattleAttackFxPainter oldDelegate) =>
      oldDelegate.phase != phase ||
      oldDelegate.attackFxProgress != attackFxProgress ||
      oldDelegate.attackFromPlayer != attackFromPlayer ||
      oldDelegate.attackAnimStyle != attackAnimStyle ||
      oldDelegate.attackFxColor != attackFxColor;
}
