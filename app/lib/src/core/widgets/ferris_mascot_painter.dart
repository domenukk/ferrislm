import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../models/ferris_cosmetics.dart';
import '../models/ferris_mood.dart';
import 'ferris_cosmetic_painter.dart';
import 'ferris_halo_chain_painter.dart';
import 'ferris_mascot_anatomy_painter.dart';
import 'ferris_painter_kinematics.dart';
import 'ferris_rave_painter.dart';
import 'ferris_svg_paths.dart';

export 'ferris_halo_chain_painter.dart';
export 'ferris_mascot_anatomy_painter.dart';
export 'ferris_painter_kinematics.dart';
export 'ferris_rave_painter.dart';

/// Forward-kinematics & spring-physics vector painter for FerrisLM.
///
/// Crucially, Node 0 and Node 7 of the AI Attention Halo Chain are physically
/// anchored to Ferris's left and right pincer tips. Whenever Ferris moves its
/// claws (idle juggling, typing tippy-taps, slinky tilt, or crab rave), the
/// entire catenary spline and all 8 MoE expert nodes sway, stretch, and ripple
/// organically with the hands.
class FerrisMascotPainter extends CustomPainter {
  final double phase;
  final FerrisMood mood;
  final FerrisSecretMode secretMode;
  final int keystrokeCounter;
  final int chainPlayCombo;
  final bool showGlow;
  final Color? glowColor;
  final FerrisPhysicsState? physicsState;
  final FerrisCosmeticLoadout cosmetics;

  static const int chainNodeCount = FerrisHaloChainPainter.chainNodeCount;
  static const double _statelessChainWaveRate = 2.5;
  static const double _apexLiftAboveChain = 135.0;
  static const double _raveVisibilityThreshold = 0.01;

  /// Colors of the 8 MoE Routed Expert Nodes along the catenary chain.
  static const List<Color> haloNodeColors =
      FerrisHaloChainPainter.haloNodeColors;

  const FerrisMascotPainter({
    required this.phase,
    required this.mood,
    this.secretMode = FerrisSecretMode.none,
    required this.keystrokeCounter,
    required this.chainPlayCombo,
    this.showGlow = false,
    this.glowColor,
    this.physicsState,
    this.cosmetics = const FerrisCosmeticLoadout(),
  });

  @override
  void paint(Canvas canvas, Size size) {
    canvas.save();
    // Exact 1-to-1 match with `viewBox="30 -195 1140 1140"` of `assets/ferrislm-icon.svg`
    final double scale = size.width / 1140.0;
    canvas.scale(scale, scale);
    canvas.translate(-30.0, 195.0);

    final double rad = phase * 2.0 * math.pi;
    final FerrisPhysicsState? ps = physicsState;
    final FerrisCompanionPose pose = cosmetics.activePose;

    // The animation ticker that advances the physics never sees the cosmetic
    // loadout, so hand it the pose here; that lets pose-driven blends (the Crab
    // Rave rig) spring smoothly instead of popping when the pose changes.
    ps?.latchPoseIntent(pose);

    final ({double scuttleX, double bounceY}) bodyOffset =
        FerrisPoseKinematics.computeBodyOffset(
      pose: pose,
      rad: rad,
      mood: mood,
      secretMode: secretMode,
      physics: ps,
    );
    final double scuttleX = bodyOffset.scuttleX;
    final double bodyBounceY = bodyOffset.bounceY;

    if (showGlow) {
      _drawOrganicAmbientAura(
        canvas: canvas,
        scuttleX: scuttleX,
        bodyBounceY: bodyBounceY,
        rad: rad,
      );
    }

    final resolvedClaws = _resolveClawsAndPincerTips(
      pose: pose,
      rad: rad,
      ps: ps,
      scuttleX: scuttleX,
      bodyBounceY: bodyBounceY,
    );

    final bool raveActiveNow = FerrisPoseKinematics.isRaveActive(
      pose: pose,
      secretMode: secretMode,
    );
    final double raveIntensity =
        raveActiveNow ? 1.0 : (ps != null ? ps.raveBlend.clamp(0.0, 1.0) : 0.0);
    final bool showRaveRig =
        size.width >= 90.0 && raveIntensity > _raveVisibilityThreshold;

    _paintOverheadChainAndRave(
      canvas: canvas,
      size: size,
      rad: rad,
      pose: pose,
      ps: ps,
      clawKinematics: resolvedClaws.clawKinematics,
      leftPincerTip: resolvedClaws.leftPincerTip,
      rightPincerTip: resolvedClaws.rightPincerTip,
      raveIntensity: raveIntensity,
      showRaveRig: showRaveRig,
    );

    _paintBodyAndCosmetics(
      canvas: canvas,
      rad: rad,
      pose: pose,
      ps: ps,
      scuttleX: scuttleX,
      bodyBounceY: bodyBounceY,
      clawKinematics: resolvedClaws.clawKinematics,
      raveIntensity: raveIntensity,
      showRaveRig: showRaveRig,
    );

    canvas.restore();
  }

  ({
    ({
      double leftAngle,
      double rightAngle,
      double leftOpen,
      double rightOpen,
    }) clawKinematics,
    Offset leftPincerTip,
    Offset rightPincerTip,
  }) _resolveClawsAndPincerTips({
    required FerrisCompanionPose pose,
    required double rad,
    required FerrisPhysicsState? ps,
    required double scuttleX,
    required double bodyBounceY,
  }) {
    final baseClawKinematics = ps != null
        ? (
            leftAngle: ps.leftAngle,
            rightAngle: ps.rightAngle,
            leftOpen: ps.leftOpen,
            rightOpen: ps.rightOpen,
          )
        : FerrisPainterKinematics.computeClawKinematics(
            rad: rad,
            mood: mood,
            secretMode: secretMode,
            keystrokeCounter: keystrokeCounter,
          );
    final clawKinematics = FerrisPoseKinematics.computeClawKinematics(
      pose: pose,
      rad: rad,
      base: baseClawKinematics,
    );
    final Offset leftShoulder = Offset(
      FerrisSvgPaths.leftShoulderPivot.dx + scuttleX,
      FerrisSvgPaths.leftShoulderPivot.dy + bodyBounceY,
    );
    final Offset rightShoulder = Offset(
      FerrisSvgPaths.rightShoulderPivot.dx + scuttleX,
      FerrisSvgPaths.rightShoulderPivot.dy + bodyBounceY,
    );
    return (
      clawKinematics: clawKinematics,
      leftPincerTip: FerrisPainterKinematics.computePincerTip(
        shoulder: leftShoulder,
        angle: clawKinematics.leftAngle,
        isLeft: true,
        openAngle: clawKinematics.leftOpen,
      ),
      rightPincerTip: FerrisPainterKinematics.computePincerTip(
        shoulder: rightShoulder,
        angle: clawKinematics.rightAngle,
        isLeft: false,
        openAngle: clawKinematics.rightOpen,
      ),
    );
  }

  List<Offset> _resolveAnchoredChainNodes({
    required double rad,
    required FerrisCompanionPose pose,
    required FerrisPhysicsState? ps,
    required ({
      double leftAngle,
      double rightAngle,
      double leftOpen,
      double rightOpen,
    }) clawKinematics,
    required Offset leftPincerTip,
    required Offset rightPincerTip,
  }) {
    final bool hasHeadwearOrTopHair = cosmetics.hat != FerrisHatVariant.none ||
        (cosmetics.hair != FerrisHairVariant.none &&
            cosmetics.hair != FerrisHairVariant.royalLocks);
    final double extraHeadwearClearance =
        (hasHeadwearOrTopHair && pose != FerrisCompanionPose.nap) ? -34.0 : 0.0;
    return FerrisPainterKinematics.anchorChainToPincers(
      nodes: (ps != null && ps.smoothedNodes.length == chainNodeCount)
          ? ps.smoothedNodes
          : FerrisPainterKinematics.computeChainNodePositions(
              leftTip: leftPincerTip,
              rightTip: rightPincerTip,
              chainWavePhase: rad * _statelessChainWaveRate,
              leftAngle: clawKinematics.leftAngle,
              rightAngle: clawKinematics.rightAngle,
              mood: mood,
              secretMode: secretMode,
              pluckDisplacement: 0.0,
            ),
      leftTip: leftPincerTip,
      rightTip: rightPincerTip,
      droop: FerrisPoseKinematics.chainDroop(pose: pose, rad: rad) +
          extraHeadwearClearance,
    );
  }

  void _paintOverheadChainAndRave({
    required Canvas canvas,
    required Size size,
    required double rad,
    required FerrisCompanionPose pose,
    required FerrisPhysicsState? ps,
    required ({
      double leftAngle,
      double rightAngle,
      double leftOpen,
      double rightOpen,
    }) clawKinematics,
    required Offset leftPincerTip,
    required Offset rightPincerTip,
    required double raveIntensity,
    required bool showRaveRig,
  }) {
    final List<Offset> chainNodes = _resolveAnchoredChainNodes(
      rad: rad,
      pose: pose,
      ps: ps,
      clawKinematics: clawKinematics,
      leftPincerTip: leftPincerTip,
      rightPincerTip: rightPincerTip,
    );
    final Offset archApex = Offset(
      (chainNodes[3].dx + chainNodes[4].dx) * 0.5,
      (chainNodes[3].dy + chainNodes[4].dy) * 0.5 - _apexLiftAboveChain,
    );

    if (showRaveRig) {
      FerrisRavePainter.paintStageLights(
        canvas: canvas,
        apexPos: archApex,
        rad: rad,
        intensity: raveIntensity,
      );
    }

    final bool orbShouldMove =
        mood.playsWithChain || secretMode != FerrisSecretMode.none;
    final double orbParam = ps != null
        ? ps.orbParam
        : (orbShouldMove
            ? ((math.sin(rad * mood.haloWaveSpeed - math.pi * 0.5) + 1.0) *
                    0.5 *
                    7.0)
                .clamp(0.0, 7.0)
            : 3.5);

    final bool showOverheadChain = size.width >= 88.0 &&
        cosmetics.hat == FerrisHatVariant.none &&
        cosmetics.hair == FerrisHairVariant.none &&
        cosmetics.accessory == FerrisAccessoryVariant.classicChain;

    if (showOverheadChain) {
      FerrisHaloChainPainter.paintPhysicalChainAndOrb(
        canvas: canvas,
        nodes: chainNodes,
        rad: rad,
        orbParam: orbParam,
        leftTip: leftPincerTip,
        rightTip: rightPincerTip,
        apexPos: archApex,
        physicsState: physicsState,
        secretMode: secretMode,
        mood: mood,
      );

      FerrisHaloChainPainter.paintApexCrystalOrSupernova(
        canvas: canvas,
        apexPos: archApex,
        rad: rad,
        raveIntensity: raveIntensity,
        physicsState: physicsState,
        secretMode: secretMode,
        mood: mood,
      );

      if (!cosmetics.isDefault) {
        FerrisCosmeticPainter.paintChainAndApexUpgrade(
          canvas: canvas,
          cosmetics: cosmetics,
          chainNodes: chainNodes,
          apexPos: archApex,
          rad: rad,
        );
      }
    }

    if (showRaveRig) {
      FerrisRavePainter.paintDiscoBall(
        canvas: canvas,
        apexPos: archApex,
        rad: rad,
        intensity: raveIntensity,
      );
    }
  }

  void _paintBodyAndCosmetics({
    required Canvas canvas,
    required double rad,
    required FerrisCompanionPose pose,
    required FerrisPhysicsState? ps,
    required double scuttleX,
    required double bodyBounceY,
    required ({
      double leftAngle,
      double rightAngle,
      double leftOpen,
      double rightOpen,
    }) clawKinematics,
    required double raveIntensity,
    required bool showRaveRig,
  }) {
    final double effectiveLegPhase = ps != null
        ? ps.legPhase
        : rad * (secretMode == FerrisSecretMode.crabRave ? 10.0 : 3.0);
    final double legRockAngle = pose == FerrisCompanionPose.still
        ? 0.0
        : math.sin(effectiveLegPhase) * 0.018;
    final double bodyTilt =
        FerrisPoseKinematics.computeBodyTilt(pose: pose, rad: rad);

    canvas.save();
    canvas.translate(scuttleX, bodyBounceY);
    if (bodyTilt.abs() > 0.0005) {
      canvas.translate(600.0, 500.0);
      canvas.rotate(bodyTilt);
      canvas.translate(-600.0, -500.0);
    }

    if (!cosmetics.isDefault) {
      FerrisCosmeticPainter.paintBehindCarapace(
        canvas: canvas,
        cosmetics: cosmetics,
        rad: rad,
      );
    }

    FerrisMascotAnatomyPainter.paintUnderbodyAndLegs(
      canvas: canvas,
      rad: rad,
      physicsState: ps,
      secretMode: secretMode,
      shellColor: cosmetics.shellColor,
      pose: pose,
    );

    FerrisMascotAnatomyPainter.paintArticulatedClaws(
      canvas: canvas,
      leftAngle: clawKinematics.leftAngle,
      rightAngle: clawKinematics.rightAngle,
      leftOpen: clawKinematics.leftOpen,
      rightOpen: clawKinematics.rightOpen,
      shellColor: cosmetics.shellColor,
    );

    FerrisMascotAnatomyPainter.paintCarapaceShell(
      canvas: canvas,
      shellColor: cosmetics.shellColor,
    );

    if (showRaveRig) {
      FerrisRavePainter.paintCarapaceSpeckles(
        canvas: canvas,
        rad: rad,
        intensity: raveIntensity,
      );
    }

    FerrisMascotAnatomyPainter.paintFaceExpressions(
      canvas: canvas,
      rad: rad,
      phase: phase,
      mood: mood,
      pose: pose,
      shellColor: cosmetics.shellColor,
      secretMode: secretMode,
      physicsState: ps,
    );

    if (!cosmetics.isDefault) {
      FerrisCosmeticPainter.paintForegroundCosmetics(
        canvas: canvas,
        cosmetics: cosmetics,
        rad: rad,
        legRockAngle: legRockAngle,
      );
    }

    canvas.restore();
  }

  void _drawOrganicAmbientAura({
    required Canvas canvas,
    required double scuttleX,
    required double bodyBounceY,
    required double rad,
  }) =>
      FerrisPhysicsState.drawOrganicAmbientAura(
        canvas: canvas,
        scuttleX: scuttleX,
        bodyBounceY: bodyBounceY,
        rad: rad,
        snWeight: physicsState?.supernovaBlend ??
            (secretMode == FerrisSecretMode.supernovaOrb ? 1.0 : 0.0),
        glowColor: glowColor,
      );

  @override
  bool shouldRepaint(covariant FerrisMascotPainter oldDelegate) =>
      oldDelegate.phase != phase ||
      oldDelegate.mood != mood ||
      oldDelegate.secretMode != secretMode ||
      oldDelegate.keystrokeCounter != keystrokeCounter ||
      oldDelegate.chainPlayCombo != chainPlayCombo ||
      oldDelegate.showGlow != showGlow ||
      oldDelegate.glowColor != glowColor ||
      oldDelegate.physicsState != physicsState ||
      oldDelegate.cosmetics != cosmetics;
}
