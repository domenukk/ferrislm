import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../models/ferris_mood.dart';
import 'ferris_physics_state.dart';
import 'ferris_svg_paths.dart';

export 'ferris_physics_state.dart';
export 'ferris_pose_kinematics.dart';

/// Kinematic calculations and catenary spline construction for Ferris mascot.
class FerrisPainterKinematics {
  const FerrisPainterKinematics._();

  /// Computes continuous target shoulder rotation and pincer open angles.
  /// All step functions (`? :`) have been replaced with smooth trigonometric waves.
  static ({
    double leftAngle,
    double rightAngle,
    double leftOpen,
    double rightOpen,
  }) computeTargetClawKinematics({
    required double clawPhase,
    required double ravePhase,
    required FerrisMood mood,
    required FerrisSecretMode secretMode,
    required double pluckDisplacement,
  }) {
    if (secretMode != FerrisSecretMode.none) {
      return _computeSecretModeClawKinematics(
        clawPhase: clawPhase,
        ravePhase: ravePhase,
        secretMode: secretMode,
      );
    }

    final double pluckRad = (pluckDisplacement * 0.008).clamp(-0.28, 0.28);

    switch (mood) {
      case FerrisMood.idle:
        final double leftWave = math.sin(clawPhase) * 0.18 + pluckRad;
        final double rightWave = -math.sin(clawPhase) * 0.18 - pluckRad;
        return (
          leftAngle: -0.12 + leftWave,
          rightAngle: 0.12 + rightWave,
          leftOpen: (math.sin(clawPhase) + 1.0) * 0.08,
          rightOpen: (math.cos(clawPhase) + 1.0) * 0.08,
        );
      case FerrisMood.typing:
        final double tapWave = math.sin(clawPhase) + pluckRad * 1.2;
        final double smoothLeftOpen = 0.13 + math.sin(clawPhase) * 0.09;
        final double smoothRightOpen = 0.13 - math.sin(clawPhase) * 0.09;
        return (
          leftAngle: tapWave * 0.30 - 0.14,
          rightAngle: -tapWave * 0.30 + 0.14,
          leftOpen: smoothLeftOpen.clamp(0.04, 0.26),
          rightOpen: smoothRightOpen.clamp(0.04, 0.26),
        );
      case FerrisMood.thinking:
        final double thinkWave = math.sin(clawPhase) * 0.16;
        return (
          leftAngle: -0.24 + thinkWave,
          rightAngle: 0.24 - thinkWave,
          leftOpen: 0.15,
          rightOpen: 0.15,
        );
      case FerrisMood.streaming:
        final double streamWave = math.sin(clawPhase) * 0.10;
        return (
          leftAngle: -0.20 + streamWave,
          rightAngle: 0.20 + streamWave,
          leftOpen: 0.15,
          rightOpen: 0.15,
        );
      case FerrisMood.responseArrived:
        final double cheerWave = math.sin(clawPhase * 2.0) * 0.18;
        return (
          leftAngle: -0.52 + cheerWave,
          rightAngle: 0.52 + cheerWave,
          leftOpen: 0.28,
          rightOpen: 0.28,
        );
      case FerrisMood.toolApproval:
        return (
          leftAngle: -0.42,
          rightAngle: 0.06,
          leftOpen: 0.20,
          rightOpen: 0.05,
        );
      case FerrisMood.secretOrb:
        final double tremble = math.sin(clawPhase) * 0.04;
        return (
          leftAngle: -0.38 + tremble,
          rightAngle: 0.38 - tremble,
          leftOpen: 0.30,
          rightOpen: 0.30,
        );
    }
  }

  static ({
    double leftAngle,
    double rightAngle,
    double leftOpen,
    double rightOpen,
  }) _computeSecretModeClawKinematics({
    required double clawPhase,
    required double ravePhase,
    required FerrisSecretMode secretMode,
  }) {
    if (secretMode == FerrisSecretMode.crabRave) {
      final double sway = math.sin(ravePhase) * 0.24;
      final double snap = (math.sin(ravePhase * 2.5) + 1.0) * 0.5 * 0.32;
      return (
        leftAngle: -0.44 + sway,
        rightAngle: 0.44 + sway,
        leftOpen: snap,
        rightOpen: snap,
      );
    }

    if (secretMode == FerrisSecretMode.slinkyCascade) {
      final double tilt = math.sin(clawPhase) * 0.42;
      final double smoothLeftOpen = 0.16 + math.sin(clawPhase) * 0.12;
      final double smoothRightOpen = 0.16 - math.sin(clawPhase) * 0.12;
      return (
        leftAngle: -0.15 + tilt,
        rightAngle: 0.15 + tilt,
        leftOpen: smoothLeftOpen,
        rightOpen: smoothRightOpen,
      );
    }

    final double tremble = math.sin(clawPhase) * 0.04;
    return (
      leftAngle: -0.38 + tremble,
      rightAngle: 0.38 - tremble,
      leftOpen: 0.30,
      rightOpen: 0.30,
    );
  }

  /// Legacy stateless helper preserved for backwards compatibility in tests.
  static ({
    double leftAngle,
    double rightAngle,
    double leftOpen,
    double rightOpen,
  }) computeClawKinematics({
    required double rad,
    required FerrisMood mood,
    required FerrisSecretMode secretMode,
    required int keystrokeCounter,
  }) {
    return computeTargetClawKinematics(
      clawPhase: rad,
      ravePhase: rad * 3.0,
      mood: mood,
      secretMode: secretMode,
      pluckDisplacement: 0.0,
    );
  }

  /// Computes world-space pincer grip tip from SVG shoulder pivot, claw angle, and openAngle breathScale.
  static Offset computePincerTip({
    required Offset shoulder,
    required double angle,
    required bool isLeft,
    double openAngle = 0.14,
  }) {
    final double breathScale = 1.0 + (openAngle - 0.14) * 0.08;
    final Offset rawTip = isLeft
        ? FerrisSvgPaths.leftPincerTipLocal
        : FerrisSvgPaths.rightPincerTipLocal;
    final Offset localTip = Offset(
      rawTip.dx * breathScale,
      rawTip.dy * breathScale,
    );
    final double deltaAngle = isLeft
        ? (angle - FerrisSvgPaths.neutralLeftClawAngle)
        : (angle - FerrisSvgPaths.neutralRightClawAngle);
    final double cosA = math.cos(deltaAngle);
    final double sinA = math.sin(deltaAngle);
    final double worldX =
        shoulder.dx + (localTip.dx * cosA - localTip.dy * sinA);
    final double worldY =
        shoulder.dy + (localTip.dx * sinA + localTip.dy * cosA);
    return Offset(worldX, worldY);
  }

  /// Computes the 8 catenary MoE chain node positions anchored at [leftTip] and [rightTip].
  static List<Offset> computeChainNodePositions({
    required Offset leftTip,
    required Offset rightTip,
    required double chainWavePhase,
    required double leftAngle,
    required double rightAngle,
    required FerrisMood mood,
    required FerrisSecretMode secretMode,
    required double pluckDisplacement,
  }) {
    final List<Offset> nodes = <Offset>[];
    final double spanX = rightTip.dx - leftTip.dx;
    final double handDiff = (leftAngle + rightAngle) * 85.0;

    for (int i = 0; i < 8; i++) {
      final double u = i / 7.0;

      if (i == 0) {
        nodes.add(leftTip);
        continue;
      }
      if (i == 7) {
        nodes.add(rightTip);
        continue;
      }

      final double baseX = leftTip.dx + spanX * u;
      final double baseY = leftTip.dy + (rightTip.dy - leftTip.dy) * u;
      final double archEnvelope = 4.0 * u * (1.0 - u);
      final double archLiftY = -255.0 * archEnvelope;

      double waveY = 0.0;
      double waveX = 0.0;

      if (secretMode == FerrisSecretMode.crabRave) {
        waveY =
            math.sin(u * math.pi * 4.0 + chainWavePhase) * 30.0 * archEnvelope;
      } else if (secretMode == FerrisSecretMode.slinkyCascade) {
        waveY =
            math.sin(u * math.pi * 2.0 - chainWavePhase) * 42.0 * archEnvelope;
        waveX =
            math.cos(u * math.pi * 2.0 - chainWavePhase) * 20.0 * archEnvelope;
      } else if (secretMode == FerrisSecretMode.supernovaOrb) {
        waveY =
            math.sin(u * math.pi * 6.0 + chainWavePhase) * 16.0 * archEnvelope;
      } else {
        final double travelingWave =
            math.sin(u * math.pi * 2.0 - chainWavePhase) * 18.0 +
                handDiff * math.sin(u * math.pi * 2.0);
        final double standingPluck =
            math.sin(u * math.pi * 3.0) * pluckDisplacement;
        waveY = (travelingWave + standingPluck) * archEnvelope;
        waveX =
            math.cos(u * math.pi - chainWavePhase * 0.67) * 13.0 * archEnvelope;
      }

      nodes.add(Offset(baseX + waveX, baseY + archLiftY + waveY));
    }

    return nodes;
  }

  static final Path _sharedSplinePath = Path();

  /// Builds a smooth continuous cubic spline passing through all nodes.
  static Path buildSmoothChainSpline(List<Offset> nodes) {
    final Path path = _sharedSplinePath..reset();
    if (nodes.isEmpty) return path;
    path.moveTo(nodes.first.dx, nodes.first.dy);

    for (int i = 0; i < nodes.length - 1; i++) {
      final Offset p0 = i > 0 ? nodes[i - 1] : nodes[i];
      final Offset p1 = nodes[i];
      final Offset p2 = nodes[i + 1];
      final Offset p3 = i + 2 < nodes.length ? nodes[i + 2] : p2;

      final Offset cp1 = Offset(
        p1.dx + (p2.dx - p0.dx) * 0.18,
        p1.dy + (p2.dy - p0.dy) * 0.18,
      );
      final Offset cp2 = Offset(
        p2.dx - (p3.dx - p1.dx) * 0.18,
        p2.dy - (p3.dy - p1.dy) * 0.18,
      );
      path.cubicTo(cp1.dx, cp1.dy, cp2.dx, cp2.dy, p2.dx, p2.dy);
    }
    return path;
  }

  /// Rigidly re-anchors a simulated chain onto the live pincer tips.
  ///
  /// [FerrisPhysicsState] integrates the chain against its own body offset and
  /// claw angles, which know nothing about the equipped [FerrisCompanionPose].
  /// Rather than re-running the simulation, the endpoint error at node 0 and at
  /// the last node is distributed affinely across the span: both endpoints land
  /// exactly on [leftTip] and [rightTip] while the simulated catenary sag,
  /// slinky travel and pluck ripple in between are preserved untouched.
  ///
  /// A zero endpoint error — the `chill` pose, where the painter renders the
  /// very same offsets the simulation used — returns [nodes] unchanged, so the
  /// pose offset can never be applied twice.
  ///
  /// [droop] adds extra downward sag to the interior nodes for poses where the
  /// chain should visibly rest with Ferris instead of hovering.
  static List<Offset> anchorChainToPincers({
    required List<Offset> nodes,
    required Offset leftTip,
    required Offset rightTip,
    required double droop,
  }) {
    if (nodes.length < 2) {
      return nodes;
    }
    final Offset leftError = leftTip - nodes.first;
    final Offset rightError = rightTip - nodes.last;
    final bool isAnchored =
        leftError.distanceSquared <= _anchorEpsilonSquared &&
            rightError.distanceSquared <= _anchorEpsilonSquared;
    if (isAnchored && droop.abs() <= _droopEpsilon) {
      return nodes;
    }

    final int lastIndex = nodes.length - 1;
    return List<Offset>.generate(
      nodes.length,
      (int i) {
        final double u = i / lastIndex;
        final Offset node = nodes[i];
        return Offset(
          node.dx + leftError.dx + (rightError.dx - leftError.dx) * u,
          node.dy +
              leftError.dy +
              (rightError.dy - leftError.dy) * u +
              droop * catenaryEnvelope(u),
        );
      },
      growable: false,
    );
  }

  /// Parabolic `0 .. 1 .. 0` envelope peaking at mid-span, used for chain sag.
  static double catenaryEnvelope(double u) => 4.0 * u * (1.0 - u);

  /// Squared pixel error below which an endpoint counts as already anchored.
  static const double _anchorEpsilonSquared = 0.0001;

  /// Sag magnitude below which the droop pass is a no-op.
  static const double _droopEpsilon = 0.001;
}
