import 'dart:math' as math;

import 'ferris_tap_animation_variant.dart';

/// Second-order spring-damper physics engine simulating continuous, C1-smooth
/// movement for Ferris Mascot avatar (squash/stretch, tilt wiggle, double-hop,
/// crab scuttle, and aurora luminescence).
class AvatarSpringPhysics {
  // Continuous 2nd-order spring-damper state variables (zero jumps on rapid taps)
  double dx = 0.0;
  double velX = 0.0;

  double dy = 0.0;
  double velY = 0.0;

  double scaleX = 1.0;
  double velScaleX = 0.0;

  double scaleY = 1.0;
  double velScaleY = 0.0;

  double tiltAngle = 0.0;
  double velTilt = 0.0;

  double rollAngle = 0.0;
  double velRoll = 0.0;
  final double targetRollAngle = 0.0;

  double scuttleEnergy = 0.0;
  double scuttlePhase = 0.0;
  double streamingPhase = 0.0;

  double chainAuroraIntensity = 0.0;
  double velChainAurora = 0.0;
  double auroraPhase = 0.0;

  /// Simulates a single spring-damper step.
  static ({double pos, double vel}) stepSpring({
    required double current,
    required double velocity,
    required double target,
    required double dt,
    required double stiffness,
    required double damping,
    required double maxSpeed,
  }) {
    final double force = stiffness * (target - current) - damping * velocity;
    final double nextVel = (velocity + force * dt).clamp(-maxSpeed, maxSpeed);
    final double nextPos = current + nextVel * dt;
    return (pos: nextPos, vel: nextVel);
  }

  /// Advances physics simulation by [dt] seconds.
  void step(
    double dt, {
    required bool isStreaming,
    required int comboCount,
  }) {
    final double safeDt = dt.clamp(0.001, 0.040);
    auroraPhase = (auroraPhase + safeDt * 0.28) % 1.0;

    if (scuttleEnergy > 0.001) {
      scuttlePhase += safeDt * 22.0;
      scuttleEnergy *= math.exp(-3.8 * safeDt);
    } else {
      scuttleEnergy = 0.0;
    }

    if (isStreaming) {
      streamingPhase = (streamingPhase + safeDt * 1.8) % (2.0 * math.pi);
    }

    _stepTranslationAndScale(safeDt, isStreaming: isStreaming);
    _stepRotationAndAurora(
      safeDt,
      isStreaming: isStreaming,
      comboCount: comboCount,
    );
  }

  void _stepTranslationAndScale(
    double safeDt, {
    required bool isStreaming,
  }) {
    final double targetX = math.sin(scuttlePhase) * 6.0 * scuttleEnergy;
    final springX = stepSpring(
      current: dx,
      velocity: velX,
      target: targetX,
      dt: safeDt,
      stiffness: 190.0,
      damping: 22.0,
      maxSpeed: 160.0,
    );
    dx = springX.pos;
    velX = springX.vel;

    final double streamingBobY =
        isStreaming ? -math.sin(streamingPhase).abs() * 0.75 : 0.0;
    final springY = stepSpring(
      current: dy,
      velocity: velY,
      target: streamingBobY,
      dt: safeDt,
      stiffness: 160.0,
      damping: 22.0,
      maxSpeed: 220.0,
    );
    dy = springY.pos;
    velY = springY.vel;

    final double streamingPulse =
        isStreaming ? math.cos(streamingPhase) * 0.008 : 0.0;
    final springScaleX = stepSpring(
      current: scaleX,
      velocity: velScaleX,
      target: 1.0 + streamingPulse,
      dt: safeDt,
      stiffness: 200.0,
      damping: 20.0,
      maxSpeed: 4.5,
    );
    scaleX = springScaleX.pos.clamp(0.75, 1.32);
    velScaleX = springScaleX.vel;

    final springScaleY = stepSpring(
      current: scaleY,
      velocity: velScaleY,
      target: 1.0 - streamingPulse,
      dt: safeDt,
      stiffness: 200.0,
      damping: 20.0,
      maxSpeed: 4.5,
    );
    scaleY = springScaleY.pos.clamp(0.72, 1.32);
    velScaleY = springScaleY.vel;
  }

  void _stepRotationAndAurora(
    double safeDt, {
    required bool isStreaming,
    required int comboCount,
  }) {
    final double streamingSway =
        isStreaming ? math.sin(streamingPhase) * 0.018 : 0.0;
    final double targetTilt =
        math.cos(scuttlePhase) * 0.18 * scuttleEnergy + streamingSway;
    final springTilt = stepSpring(
      current: tiltAngle,
      velocity: velTilt,
      target: targetTilt,
      dt: safeDt,
      stiffness: 180.0,
      damping: 20.0,
      maxSpeed: 8.0,
    );
    tiltAngle = springTilt.pos;
    velTilt = springTilt.vel;

    final springRoll = stepSpring(
      current: rollAngle,
      velocity: velRoll,
      target: targetRollAngle,
      dt: safeDt,
      stiffness: 150.0,
      damping: 21.0,
      maxSpeed: 18.0,
    );
    rollAngle = springRoll.pos;
    velRoll = springRoll.vel;

    final double targetAurora =
        comboCount > 0 ? 1.0 : (isStreaming ? 0.42 : 0.0);
    final springAurora = stepSpring(
      current: chainAuroraIntensity,
      velocity: velChainAurora,
      target: targetAurora,
      dt: safeDt,
      stiffness: 90.0,
      damping: 18.0,
      maxSpeed: 3.5,
    );
    chainAuroraIntensity = springAurora.pos.clamp(0.0, 1.0);
    velChainAurora = springAurora.vel;
  }

  /// Whether all position and velocity components have settled down to rest.
  bool isAtRest({
    required bool isStreaming,
    required int comboCount,
  }) {
    if (isStreaming || comboCount > 0 || scuttleEnergy > 0.001) {
      return false;
    }
    final double disp = dx.abs() +
        dy.abs() +
        (scaleX - 1.0).abs() +
        (scaleY - 1.0).abs() +
        tiltAngle.abs() +
        (rollAngle - targetRollAngle).abs() +
        chainAuroraIntensity.abs();
    final double vel = velX.abs() +
        velY.abs() +
        velScaleX.abs() +
        velScaleY.abs() +
        velTilt.abs() +
        velRoll.abs() +
        velChainAurora.abs();
    return disp < 0.002 && vel < 0.01;
  }

  /// Snaps all values back to rest positions.
  void snapToRest() {
    dx = 0.0;
    dy = 0.0;
    scaleX = 1.0;
    scaleY = 1.0;
    tiltAngle = 0.0;
    rollAngle = targetRollAngle;
    chainAuroraIntensity = 0.0;
  }

  /// Applies velocity impulses for [variant].
  void applyVariantImpulse(
    FerrisTapAnimationVariant variant, {
    required double dirSign,
  }) {
    switch (variant) {
      case FerrisTapAnimationVariant.squashWiggle:
        velScaleX += 2.1;
        velScaleY -= 1.9;
        velTilt += 3.4 * dirSign;
        velY -= 45.0;
      case FerrisTapAnimationVariant.doubleHop:
        velY -= 135.0;
        velScaleX -= 0.9;
        velScaleY += 1.4;
        velTilt += 1.6 * dirSign;
      case FerrisTapAnimationVariant.crabScuttle:
        scuttleEnergy = (scuttleEnergy + 1.0).clamp(0.0, 1.35);
        velY -= 65.0;
        velScaleX += 1.4;
        velScaleY -= 1.2;
      case FerrisTapAnimationVariant.backflipRoll:
        scuttleEnergy = (scuttleEnergy + 0.85).clamp(0.0, 1.35);
        velY -= 150.0;
        velTilt += 3.8 * dirSign;
        velScaleX += 1.5;
        velScaleY += 1.5;
    }
    velChainAurora += 2.2;
  }

  /// Applies second bounce impulse during double-hop animation.
  void applyDoubleHopSecondBounce() {
    velY -= 115.0;
    velScaleY += 1.1;
  }
}
