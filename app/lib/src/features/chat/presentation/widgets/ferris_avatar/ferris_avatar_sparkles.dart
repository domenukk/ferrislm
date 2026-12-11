import 'dart:math' as math;
import 'package:flutter/material.dart';

import 'package:ferrislm_app/src/core/constants/theme_constants.dart';

/// Single sparkle particle for the MoE halo burst animation.
class SparkleParticle {
  final double angle;
  final double speed;
  final double radius;
  final Color color;
  final double spinSpeed;

  const SparkleParticle({
    required this.angle,
    required this.speed,
    required this.radius,
    required this.color,
    required this.spinSpeed,
  });
}

/// Palette of vibrant colors matching the 8 MoE expert tiers for Ferris's sparkle bursts.
const List<Color> kFerrisMoeHaloColors = <Color>[
  ThemeConstants.ferrisCyanGlow,
  ThemeConstants.ferrisBlueLight,
  ThemeConstants.ferrisIndigo,
  ThemeConstants.ferrisPurple,
  ThemeConstants.ferrisPink,
  ThemeConstants.ferrisRose,
  ThemeConstants.ferrisOrangeLight,
  ThemeConstants.ferrisAmber,
];

/// Generates a randomized cluster of 8–12 radial sparkles around Ferris.
List<SparkleParticle> generateAvatarSparkles() {
  final rand = math.Random();
  final count = 8 + rand.nextInt(5);
  final List<SparkleParticle> list = <SparkleParticle>[];

  for (int i = 0; i < count; i++) {
    final angle =
        (i * (2.0 * math.pi / count)) + (rand.nextDouble() * 0.3 - 0.15);
    final speed = 0.6 + (rand.nextDouble() * 0.6);
    final radius = 2.5 + (rand.nextDouble() * 2.5);
    final color = kFerrisMoeHaloColors[i % kFerrisMoeHaloColors.length];
    final spinSpeed = 1.0 + (rand.nextDouble() * 2.0);

    list.add(
      SparkleParticle(
        angle: angle,
        speed: speed,
        radius: radius,
        color: color,
        spinSpeed: spinSpeed,
      ),
    );
  }

  return list;
}

/// Custom painter rendering radial diamond and 4-point star sparkles.
class SparkleBurstPainter extends CustomPainter {
  final List<SparkleParticle> particles;
  final double progress;

  static const double _kParticleMaxDistance = 32.0;

  const SparkleBurstPainter({
    required this.particles,
    required this.progress,
  });

  @override
  void paint(Canvas canvas, Size size) {
    if (progress <= 0.0 || progress >= 1.0 || particles.isEmpty) {
      return;
    }

    final center = Offset(size.width / 2.0, size.height / 2.0);
    final double opacity = (1.0 - progress).clamp(0.0, 1.0);

    for (final particle in particles) {
      final double distance = particle.speed *
          _kParticleMaxDistance *
          math.sin(progress * math.pi * 0.5);
      final double x = center.dx + math.cos(particle.angle) * distance;
      final double y = center.dy +
          math.sin(particle.angle) * distance -
          (progress * 6.0); // Slight buoyant rise
      final double scale = (1.0 - (progress * 0.6)) * (particle.radius / 3.0);

      final paint = Paint()
        ..color = particle.color.withValues(alpha: opacity * 0.9)
        ..style = PaintingStyle.fill;

      canvas.save();
      canvas.translate(x, y);
      canvas.rotate(particle.angle + (particle.spinSpeed * progress * math.pi));
      canvas.scale(scale, scale);

      // Draw diamond / 4-point star
      final path = Path()
        ..moveTo(0, -particle.radius * 1.5)
        ..quadraticBezierTo(0, 0, particle.radius * 1.5, 0)
        ..quadraticBezierTo(0, 0, 0, particle.radius * 1.5)
        ..quadraticBezierTo(0, 0, -particle.radius * 1.5, 0)
        ..quadraticBezierTo(0, 0, 0, -particle.radius * 1.5)
        ..close();

      canvas.drawPath(path, paint);
      canvas.restore();
    }
  }

  @override
  bool shouldRepaint(covariant SparkleBurstPainter oldDelegate) {
    return oldDelegate.progress != progress;
  }
}
