import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../constants/theme_constants.dart';
import '../models/ferris_cosmetics.dart';
import '../models/ferris_mood.dart';
import 'ferris_painter_kinematics.dart';
import 'ferris_svg_paths.dart';

/// Persistent continuous second-order spring-damper physics state for Ferris mascot.
///
/// Guarantees C1-smooth (continuous position AND continuous velocity) motion
/// across all mood changes, secret easter-egg modes, keystrokes, and animation loops.
/// Zero instantaneous velocity spikes or position jumps can occur.
class FerrisPhysicsState {
  static final Path _sharedStarPath = Path();
  static final Paint _sharedFillPaint = Paint()..style = PaintingStyle.fill;
  static final Paint _sharedShaderPaint = Paint()..style = PaintingStyle.fill;

  static void drawFourPointStar(
    Canvas canvas,
    Offset center,
    double radius,
    Color color,
  ) {
    final Path star = _sharedStarPath
      ..reset()
      ..moveTo(center.dx, center.dy - radius)
      ..quadraticBezierTo(center.dx, center.dy, center.dx + radius, center.dy)
      ..quadraticBezierTo(center.dx, center.dy, center.dx, center.dy + radius)
      ..quadraticBezierTo(center.dx, center.dy, center.dx - radius, center.dy)
      ..quadraticBezierTo(center.dx, center.dy, center.dx, center.dy - radius)
      ..close();
    _sharedFillPaint.color = color;
    canvas.drawPath(star, _sharedFillPaint);
  }

  static void drawOrganicAmbientAura({
    required Canvas canvas,
    required double scuttleX,
    required double bodyBounceY,
    required double rad,
    required double snWeight,
    required Color? glowColor,
  }) {
    final double pulse = 1.0 + math.sin(rad * 1.0) * 0.12;
    final Color baseGlow = glowColor ??
        Color.lerp(
          ThemeConstants.ferrisOrangeBase,
          ThemeConstants.ferrisCyanGlow,
          snWeight,
        )!;

    final Offset bodyCenter = Offset(600.0 + scuttleX, 370.0 + bodyBounceY);
    final Rect bodyAuraRect = Rect.fromCenter(
      center: bodyCenter,
      width: 1120.0 * pulse,
      height: 760.0 * pulse,
    );
    _sharedShaderPaint.shader = RadialGradient(
      colors: <Color>[
        baseGlow.withValues(
          alpha: (0.22 + 0.10 * snWeight).clamp(0.0, 1.0),
        ),
        baseGlow.withValues(
          alpha: (0.09 + 0.05 * snWeight).clamp(0.0, 1.0),
        ),
        baseGlow.withValues(alpha: 0.02),
        Colors.transparent,
      ],
      stops: const <double>[0.0, 0.42, 0.74, 1.0],
    ).createShader(bodyAuraRect);
    canvas.drawOval(bodyAuraRect, _sharedShaderPaint);

    final Offset haloCenter = Offset(600.0 + scuttleX * 0.35, 95.0);
    final Rect haloAuraRect = Rect.fromCenter(
      center: haloCenter,
      width: 980.0 * pulse,
      height: 560.0 * pulse,
    );
    _sharedShaderPaint.shader = RadialGradient(
      colors: <Color>[
        ThemeConstants.ferrisCyanGlow.withValues(
          alpha: (0.16 + 0.24 * snWeight).clamp(0.0, 1.0),
        ),
        ThemeConstants.ferrisIndigo.withValues(
          alpha: (0.06 + 0.12 * snWeight).clamp(0.0, 1.0),
        ),
        Colors.transparent,
      ],
      stops: const <double>[0.0, 0.52, 1.0],
    ).createShader(haloAuraRect);
    canvas.drawOval(haloAuraRect, _sharedShaderPaint);
  }

  double timeSec = 0.0;
  double clawPhase = 0.0;
  double orbPhase = 0.0;
  double chainWavePhase = 0.0;
  double ravePhase = 0.0;
  double legPhase = 0.0;
  double lightPulsePhase = 0.0;

  double leftAngle = -0.12;
  double leftAngleVel = 0.0;

  double rightAngle = 0.12;
  double rightAngleVel = 0.0;

  double leftOpen = 0.08;
  double leftOpenVel = 0.0;

  double rightOpen = 0.08;
  double rightOpenVel = 0.0;

  double bodyBounceY = 0.0;
  double bodyBounceVel = 0.0;

  double scuttleX = 0.0;
  double scuttleVel = 0.0;

  double orbParam = 3.5;
  double orbVel = 0.0;

  /// Smooth C1-continuous blend weights (0.0 .. 1.0) so visual effects,
  /// eyes, crystal/supernova, and chain arcs never snap on mode transitions.
  double supernovaBlend = 0.0;
  double supernovaBlendVel = 0.0;

  double slinkyBlend = 0.0;
  double slinkyBlendVel = 0.0;

  double raveBlend = 0.0;
  double raveBlendVel = 0.0;

  double happyBlend = 0.0;
  double happyBlendVel = 0.0;

  /// Continuous bioluminescent light energy flowing through the MoE chain (0.0 .. 1.0).
  double chainLightEnergy = 0.18;
  double chainLightEnergyVel = 0.0;

  /// Recent positions of the traveling orb parameter for rendering a smooth comet light trail.
  final List<double> orbTrailParams = <double>[3.5, 3.5, 3.5, 3.5];

  double pluckDisplacement = 0.0;
  double pluckVelocity = 0.0;
  double eyeSquintBlend = 0.0;
  double eyeSquintVel = 0.0;
  double eyeSquintTimer = 0.0;
  int lastKeystrokeCounter = 0;
  FerrisMood lastMood = FerrisMood.idle;
  FerrisSecretMode lastSecretMode = FerrisSecretMode.none;

  /// Companion pose the painter is currently rendering.
  ///
  /// The animation ticker that drives [step] only observes mood, secret mode
  /// and keystrokes; the equipped pose lives in the cosmetic loadout, which
  /// only the painter is handed. Latching it here lets [step] spring the
  /// pose-driven blends (currently the Crab Rave rig) exactly like the
  /// secret-mode driven ones, instead of having them pop on pose changes.
  FerrisCompanionPose _poseIntent = FerrisCompanionPose.chill;

  /// Records the pose the painter is rendering for the next [step].
  void latchPoseIntent(FerrisCompanionPose pose) => _poseIntent = pose;

  /// Pose most recently latched by [latchPoseIntent].
  FerrisCompanionPose get poseIntent => _poseIntent;

  List<Offset> smoothedNodes = <Offset>[];
  List<Offset> nodeVelocities = List<Offset>.filled(8, Offset.zero);

  /// Critically-damped spring helper with strict velocity clamping.
  static ({double pos, double vel}) _stepSpring({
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

  /// Advances the continuous physics simulation by [dt] seconds.
  void step(
    double dt, {
    required FerrisMood mood,
    required FerrisSecretMode secretMode,
    required int keystrokeCounter,
  }) {
    final double safeDt = dt.clamp(0.001, 0.040);
    timeSec += safeDt;

    const double twoPi = 2.0 * math.pi;

    // Preserve ravePhase continuity on transitions; no hard phase resets
    if (secretMode != lastSecretMode) {
      lastSecretMode = secretMode;
    }
    if (mood != lastMood) {
      if (mood == FerrisMood.responseArrived) {
        eyeSquintTimer = 0.42;
      }
      lastMood = mood;
    }

    // Smooth physical velocity impulse on milestone keystrokes or taps (zero instant jump)
    if (keystrokeCounter != lastKeystrokeCounter) {
      lastKeystrokeCounter = keystrokeCounter;
      final double sign = keystrokeCounter.isEven ? 1.0 : -1.0;
      pluckVelocity += 110.0 * sign;
      chainLightEnergyVel += 2.4;
      eyeSquintTimer = 0.42;
    }

    eyeSquintTimer = (eyeSquintTimer - safeDt).clamp(0.0, 1.5);
    final squintSpring = _stepSpring(
      current: eyeSquintBlend,
      velocity: eyeSquintVel,
      target: eyeSquintTimer > 0.0 ? 1.0 : 0.0,
      dt: safeDt,
      stiffness: 120.0,
      damping: 21.0,
      maxSpeed: 5.0,
    );
    eyeSquintBlend = squintSpring.pos.clamp(0.0, 1.0);
    eyeSquintVel = squintSpring.vel;

    // Damped harmonic oscillator for chain pluck & typing excitement
    pluckVelocity -= pluckDisplacement * 48.0 * safeDt;
    pluckVelocity *= math.exp(-7.5 * safeDt);
    pluckVelocity = pluckVelocity.clamp(-180.0, 180.0);
    pluckDisplacement += pluckVelocity * safeDt;

    // Smooth C1 blend weights for each visual mode
    final double targetSupernova =
        (secretMode == FerrisSecretMode.supernovaOrb ||
                mood == FerrisMood.secretOrb)
            ? 1.0
            : 0.0;
    final supernovaSpring = _stepSpring(
      current: supernovaBlend,
      velocity: supernovaBlendVel,
      target: targetSupernova,
      dt: safeDt,
      stiffness: 85.0,
      damping: 18.5,
      maxSpeed: 3.5,
    );
    supernovaBlend = supernovaSpring.pos.clamp(0.0, 1.0);
    supernovaBlendVel = supernovaSpring.vel;

    final double targetSlinky =
        secretMode == FerrisSecretMode.slinkyCascade ? 1.0 : 0.0;
    final slinkySpring = _stepSpring(
      current: slinkyBlend,
      velocity: slinkyBlendVel,
      target: targetSlinky,
      dt: safeDt,
      stiffness: 85.0,
      damping: 18.5,
      maxSpeed: 3.5,
    );
    slinkyBlend = slinkySpring.pos.clamp(0.0, 1.0);
    slinkyBlendVel = slinkySpring.vel;

    final double targetRave = FerrisPoseKinematics.isRaveActive(
      pose: _poseIntent,
      secretMode: secretMode,
    )
        ? 1.0
        : 0.0;
    final raveSpring = _stepSpring(
      current: raveBlend,
      velocity: raveBlendVel,
      target: targetRave,
      dt: safeDt,
      stiffness: 85.0,
      damping: 18.5,
      maxSpeed: 3.5,
    );
    raveBlend = raveSpring.pos.clamp(0.0, 1.0);
    raveBlendVel = raveSpring.vel;

    final double targetHappy =
        (mood.hasHappyEyes || secretMode != FerrisSecretMode.none) ? 1.0 : 0.0;
    final happySpring = _stepSpring(
      current: happyBlend,
      velocity: happyBlendVel,
      target: targetHappy,
      dt: safeDt,
      stiffness: 95.0,
      damping: 19.5,
      maxSpeed: 4.0,
    );
    happyBlend = happySpring.pos.clamp(0.0, 1.0);
    happyBlendVel = happySpring.vel;

    final double targetLightEnergy = secretMode != FerrisSecretMode.none
        ? 1.0
        : (mood.isCelebratory ? 0.85 : (mood.hasHappyEyes ? 0.65 : 0.22));
    final lightSpring = _stepSpring(
      current: chainLightEnergy,
      velocity: chainLightEnergyVel,
      target: targetLightEnergy,
      dt: safeDt,
      stiffness: 70.0,
      damping: 16.0,
      maxSpeed: 3.2,
    );
    chainLightEnergy = lightSpring.pos.clamp(0.0, 1.25);
    chainLightEnergyVel = lightSpring.vel;

    // Continuous phase integration (frequency changes alter velocity, never phase)
    final double targetClawFreq = secretMode == FerrisSecretMode.crabRave
        ? 2.5
        : secretMode == FerrisSecretMode.slinkyCascade
            ? 1.0
            : secretMode == FerrisSecretMode.supernovaOrb
                ? 5.5
                : mood.clawWaveFrequency * 0.5;
    clawPhase = (clawPhase + safeDt * twoPi * targetClawFreq) % twoPi;

    final double targetOrbSpeed = secretMode == FerrisSecretMode.slinkyCascade
        ? 1.3
        : mood.haloWaveSpeed * 0.5;
    orbPhase = (orbPhase + safeDt * twoPi * targetOrbSpeed) % twoPi;

    final double targetChainSpeed = secretMode == FerrisSecretMode.crabRave
        ? 4.0
        : secretMode == FerrisSecretMode.slinkyCascade
            ? 2.0
            : secretMode == FerrisSecretMode.supernovaOrb
                ? 5.0
                : 1.5;
    chainWavePhase =
        (chainWavePhase + safeDt * twoPi * targetChainSpeed) % twoPi;

    ravePhase = (ravePhase + safeDt * twoPi * 2.5) % twoPi;

    final double targetLegFreq = 0.6 + raveBlend * 1.4 + happyBlend * 0.35;
    legPhase = (legPhase + safeDt * twoPi * targetLegFreq) % twoPi;

    final double targetLightSpeed = 1.2 + chainLightEnergy * 2.4;
    lightPulsePhase =
        (lightPulsePhase + safeDt * twoPi * targetLightSpeed) % twoPi;

    // Compute smooth target kinematics
    final ({
      double leftAngle,
      double rightAngle,
      double leftOpen,
      double rightOpen,
    }) targetClaws = FerrisPainterKinematics.computeTargetClawKinematics(
      clawPhase: clawPhase,
      ravePhase: ravePhase,
      mood: mood,
      secretMode: secretMode,
      pluckDisplacement: pluckDisplacement,
    );

    final double targetScuttleX = secretMode == FerrisSecretMode.crabRave
        ? math.sin(ravePhase) * 42.0
        : 0.0;

    final double raveBounce = secretMode == FerrisSecretMode.crabRave
        ? -math.sin(ravePhase * 2.0).abs() * 18.0
        : 0.0;
    final double breathBounce =
        -((1.0 - math.cos(timeSec * twoPi * 0.4)) * 0.5) * mood.bounceAmplitude;
    final double targetBounceY =
        breathBounce - pluckDisplacement.abs() * 0.22 + raveBounce;

    // Step second-order critically damped springs with strict velocity ceilings
    final leftSpring = _stepSpring(
      current: leftAngle,
      velocity: leftAngleVel,
      target: targetClaws.leftAngle,
      dt: safeDt,
      stiffness: 130.0,
      damping: 22.0,
      maxSpeed: 2.2,
    );
    leftAngle = leftSpring.pos;
    leftAngleVel = leftSpring.vel;

    final rightSpring = _stepSpring(
      current: rightAngle,
      velocity: rightAngleVel,
      target: targetClaws.rightAngle,
      dt: safeDt,
      stiffness: 130.0,
      damping: 22.0,
      maxSpeed: 2.2,
    );
    rightAngle = rightSpring.pos;
    rightAngleVel = rightSpring.vel;

    final leftOpenSpring = _stepSpring(
      current: leftOpen,
      velocity: leftOpenVel,
      target: targetClaws.leftOpen,
      dt: safeDt,
      stiffness: 150.0,
      damping: 24.0,
      maxSpeed: 1.4,
    );
    leftOpen = leftOpenSpring.pos;
    leftOpenVel = leftOpenSpring.vel;

    final rightOpenSpring = _stepSpring(
      current: rightOpen,
      velocity: rightOpenVel,
      target: targetClaws.rightOpen,
      dt: safeDt,
      stiffness: 150.0,
      damping: 24.0,
      maxSpeed: 1.4,
    );
    rightOpen = rightOpenSpring.pos;
    rightOpenVel = rightOpenSpring.vel;

    final bounceSpring = _stepSpring(
      current: bodyBounceY,
      velocity: bodyBounceVel,
      target: targetBounceY,
      dt: safeDt,
      stiffness: 120.0,
      damping: 21.0,
      maxSpeed: 140.0,
    );
    bodyBounceY = bounceSpring.pos;
    bodyBounceVel = bounceSpring.vel;

    final scuttleSpring = _stepSpring(
      current: scuttleX,
      velocity: scuttleVel,
      target: targetScuttleX,
      dt: safeDt,
      stiffness: 110.0,
      damping: 20.0,
      maxSpeed: 170.0,
    );
    scuttleX = scuttleSpring.pos;
    scuttleVel = scuttleSpring.vel;

    final Offset leftShoulder = Offset(
      FerrisSvgPaths.leftShoulderPivot.dx + scuttleX,
      FerrisSvgPaths.leftShoulderPivot.dy + bodyBounceY,
    );
    final Offset rightShoulder = Offset(
      FerrisSvgPaths.rightShoulderPivot.dx + scuttleX,
      FerrisSvgPaths.rightShoulderPivot.dy + bodyBounceY,
    );

    final Offset leftTip = FerrisPainterKinematics.computePincerTip(
      shoulder: leftShoulder,
      angle: leftAngle,
      isLeft: true,
    );
    final Offset rightTip = FerrisPainterKinematics.computePincerTip(
      shoulder: rightShoulder,
      angle: rightAngle,
      isLeft: false,
    );

    final double slope = (rightTip.dy - leftTip.dy) / 220.0;
    final double slopeBias = secretMode == FerrisSecretMode.slinkyCascade
        ? slope * 1.4
        : slope * 0.35;
    final bool orbShouldMove =
        mood.playsWithChain || secretMode != FerrisSecretMode.none;
    final double targetOrb = orbShouldMove
        ? (3.5 + math.sin(orbPhase) * 3.1 + slopeBias).clamp(0.0, 7.0)
        : 3.5;
    final orbSpring = _stepSpring(
      current: orbParam,
      velocity: orbVel,
      target: targetOrb,
      dt: safeDt,
      stiffness: 95.0,
      damping: 19.0,
      maxSpeed: 8.5,
    );
    orbParam = orbSpring.pos.clamp(0.0, 7.0);
    orbVel = orbSpring.vel;

    // Smoothly trail orbTrailParams behind orbParam for comet light effects
    final double trailAlpha = (safeDt * 18.0).clamp(0.05, 0.45);
    double prevTrail = orbParam;
    for (int t = 0; t < orbTrailParams.length; t++) {
      orbTrailParams[t] =
          orbTrailParams[t] + (prevTrail - orbTrailParams[t]) * trailAlpha;
      prevTrail = orbTrailParams[t];
    }

    final List<Offset> targetNodes =
        FerrisPainterKinematics.computeChainNodePositions(
      leftTip: leftTip,
      rightTip: rightTip,
      chainWavePhase: chainWavePhase,
      leftAngle: leftAngle,
      rightAngle: rightAngle,
      mood: mood,
      secretMode: secretMode,
      pluckDisplacement: pluckDisplacement,
    );

    if (smoothedNodes.length != targetNodes.length) {
      smoothedNodes = List<Offset>.from(targetNodes);
      nodeVelocities = List<Offset>.filled(8, Offset.zero);
    } else {
      // Endpoints 0 and 7 are strictly locked to the smoothed pincer tips
      smoothedNodes[0] = leftTip;
      smoothedNodes[7] = rightTip;
      for (int i = 1; i < 7; i++) {
        final springX = _stepSpring(
          current: smoothedNodes[i].dx,
          velocity: nodeVelocities[i].dx,
          target: targetNodes[i].dx,
          dt: safeDt,
          stiffness: 180.0,
          damping: 26.0,
          maxSpeed: 320.0,
        );
        final springY = _stepSpring(
          current: smoothedNodes[i].dy,
          velocity: nodeVelocities[i].dy,
          target: targetNodes[i].dy,
          dt: safeDt,
          stiffness: 180.0,
          damping: 26.0,
          maxSpeed: 320.0,
        );
        smoothedNodes[i] = Offset(springX.pos, springY.pos);
        nodeVelocities[i] = Offset(springX.vel, springY.vel);
      }
    }
  }
}
