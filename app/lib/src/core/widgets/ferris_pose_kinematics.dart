import 'dart:math' as math;

import '../models/ferris_cosmetics.dart';
import '../models/ferris_mood.dart';
import 'ferris_physics_state.dart';
import 'ferris_svg_paths.dart';

/// Rigid-body playback of the equipped [FerrisCompanionPose].
///
/// The crab body (underbody, claws, carapace and face) is drawn inside a single
/// `canvas.translate(scuttleX, bounceY)` while the AI Attention Chain is drawn
/// in world space, so both have to agree on the exact same pose offset. This is
/// the single source of truth for it.
abstract final class FerrisPoseKinematics {
  // === Scuttle (horizontal body travel) ===
  static const double _raveScuttleFrequency = 6.0;
  static const double _raveScuttleAmplitude = 52.0;
  static const double _zoomiesScuttleFrequency = 8.0;
  static const double _zoomiesScuttleAmplitude = 76.0;
  static const double _cuddleScuttleFrequency = 2.0;
  static const double _cuddleScuttleAmplitude = 18.0;
  static const double _secretRaveScuttleFrequency = 6.0;
  static const double _secretRaveScuttleAmplitude = 48.0;

  // === Bounce (vertical body travel) ===
  static const double _raveBounceFrequency = 8.0;
  static const double _raveBounceAmplitude = 26.0;
  static const double _cuddleBounceFrequency = 3.0;
  static const double _cuddleBounceAmplitude = 16.0;
  static const double _feastBounceFrequency = 5.0;
  static const double _feastBounceAmplitude = 18.0;
  static const double _feastScuttleFrequency = 2.5;
  static const double _feastScuttleAmplitude = 10.0;
  static const double _zoomiesBounceFrequency = 10.0;
  static const double _zoomiesBounceAmplitude = 20.0;
  static const double _napBreathFrequency = 1.0;
  static const double _napBreathAmplitude = 8.0;
  static const double _napSettleY = 12.0;
  static const double _idleBounceFrequency = 2.0;

  // === Body tilt (affectionate sway, banking dash, rave groove) ===
  static const double _cuddleTiltAmplitude = 0.048;
  static const double _feastTiltAmplitude = 0.026;
  static const double _raveTiltAmplitude = 0.052;
  static const double _zoomiesTiltAmplitude = 0.068;

  // === Claw articulation ===
  static const double _raveClawSpread = 0.38;
  static const double _raveClawSwing = 0.34;
  static const double _raveClawOpenBase = 0.28;
  static const double _raveClawOpenSwing = 0.16;
  static const double _raveClawSnapFrequency = 8.0;
  static const double _napClawTuck = 0.28;
  static const double _napClawOpen = 0.04;
  static const double _stillClawOpen = 0.08;
  static const double _cuddleClawSpread = 0.18;
  static const double _cuddleClawSwing = 0.14;
  static const double _cuddleClawOpen = 0.22;
  static const double _feastClawReach = 0.34;
  static const double _feastClawSwing = 0.12;
  static const double _feastClawOpen = 0.22;
  static const double _zoomiesClawSpread = 0.25;
  static const double _zoomiesClawSwing = 0.28;
  static const double _zoomiesClawOpen = 0.32;

  // === Chain droop ===
  static const double _napChainDroop = -24.0;
  static const double _napChainBreath = 9.0;
  static const double _cuddleChainDroop = 24.0;

  /// Whether the Crab Rave lighting rig should be lit for this frame.
  static bool isRaveActive({
    required FerrisCompanionPose pose,
    required FerrisSecretMode secretMode,
  }) =>
      pose == FerrisCompanionPose.rave ||
      (pose == FerrisCompanionPose.chill &&
          secretMode == FerrisSecretMode.crabRave);

  /// Pose-driven rigid-body offset shared by the body transform and the chain.
  static ({double scuttleX, double bounceY}) computeBodyOffset({
    required FerrisCompanionPose pose,
    required double rad,
    required FerrisMood mood,
    required FerrisSecretMode secretMode,
    required FerrisPhysicsState? physics,
  }) =>
      (
        scuttleX: _scuttleX(pose, rad, secretMode, physics),
        bounceY: _bounceY(pose, rad, mood, physics),
      );

  /// Pose-driven body tilt angle in radians around the crab's center of mass.
  static double computeBodyTilt({
    required FerrisCompanionPose pose,
    required double rad,
  }) =>
      switch (pose) {
        FerrisCompanionPose.cuddle =>
          math.sin(rad * _cuddleScuttleFrequency) * _cuddleTiltAmplitude,
        FerrisCompanionPose.feast =>
          math.sin(rad * _feastBounceFrequency) * _feastTiltAmplitude,
        FerrisCompanionPose.rave =>
          math.sin(rad * _raveScuttleFrequency) * _raveTiltAmplitude,
        FerrisCompanionPose.zoomies =>
          math.cos(rad * _zoomiesScuttleFrequency) * _zoomiesTiltAmplitude,
        FerrisCompanionPose.nap ||
        FerrisCompanionPose.chill ||
        FerrisCompanionPose.still =>
          0.0,
      };

  static double _scuttleX(
    FerrisCompanionPose pose,
    double rad,
    FerrisSecretMode secretMode,
    FerrisPhysicsState? physics,
  ) =>
      switch (pose) {
        FerrisCompanionPose.rave =>
          math.sin(rad * _raveScuttleFrequency) * _raveScuttleAmplitude,
        FerrisCompanionPose.zoomies =>
          math.sin(rad * _zoomiesScuttleFrequency) * _zoomiesScuttleAmplitude,
        FerrisCompanionPose.cuddle =>
          math.sin(rad * _cuddleScuttleFrequency) * _cuddleScuttleAmplitude,
        FerrisCompanionPose.feast =>
          math.sin(rad * _feastScuttleFrequency) * _feastScuttleAmplitude,
        FerrisCompanionPose.nap || FerrisCompanionPose.still => 0.0,
        FerrisCompanionPose.chill => physics != null
            ? physics.scuttleX
            : (secretMode == FerrisSecretMode.crabRave
                ? math.sin(rad * _secretRaveScuttleFrequency) *
                    _secretRaveScuttleAmplitude
                : 0.0),
      };

  static double _bounceY(
    FerrisCompanionPose pose,
    double rad,
    FerrisMood mood,
    FerrisPhysicsState? physics,
  ) =>
      switch (pose) {
        FerrisCompanionPose.rave =>
          -_hopEnvelope(rad, _raveBounceFrequency) * _raveBounceAmplitude,
        FerrisCompanionPose.cuddle =>
          -_hopEnvelope(rad, _cuddleBounceFrequency) * _cuddleBounceAmplitude,
        FerrisCompanionPose.feast =>
          -_hopEnvelope(rad, _feastBounceFrequency) * _feastBounceAmplitude,
        FerrisCompanionPose.zoomies =>
          -_hopEnvelope(rad, _zoomiesBounceFrequency) * _zoomiesBounceAmplitude,
        FerrisCompanionPose.nap =>
          math.sin(rad * _napBreathFrequency) * _napBreathAmplitude +
              _napSettleY,
        FerrisCompanionPose.still => 0.0,
        FerrisCompanionPose.chill => physics != null
            ? physics.bodyBounceY
            : -_hopEnvelope(rad, _idleBounceFrequency) * mood.bounceAmplitude,
      };

  /// Smooth `0 .. 1` hop envelope; zero at rest so poses never start mid-jump.
  static double _hopEnvelope(double rad, double frequency) =>
      (1.0 - math.cos(rad * frequency)) * 0.5;

  /// Pose-driven claw articulation, falling back to [base] in the chill pose.
  static ({
    double leftAngle,
    double rightAngle,
    double leftOpen,
    double rightOpen,
  }) computeClawKinematics({
    required FerrisCompanionPose pose,
    required double rad,
    required ({
      double leftAngle,
      double rightAngle,
      double leftOpen,
      double rightOpen,
    }) base,
  }) =>
      switch (pose) {
        FerrisCompanionPose.chill => base,
        FerrisCompanionPose.still => (
            leftAngle: FerrisSvgPaths.neutralLeftClawAngle,
            rightAngle: FerrisSvgPaths.neutralRightClawAngle,
            leftOpen: _stillClawOpen,
            rightOpen: _stillClawOpen,
          ),
        FerrisCompanionPose.rave => (
            leftAngle: FerrisSvgPaths.neutralLeftClawAngle -
                _raveClawSpread +
                math.sin(rad * _raveScuttleFrequency) * _raveClawSwing,
            rightAngle: FerrisSvgPaths.neutralRightClawAngle +
                _raveClawSpread +
                math.cos(rad * _raveScuttleFrequency) * _raveClawSwing,
            leftOpen: _raveClawOpenBase +
                _raveClawOpenSwing *
                    math.sin(rad * _raveClawSnapFrequency).abs(),
            rightOpen: _raveClawOpenBase +
                _raveClawOpenSwing *
                    math.cos(rad * _raveClawSnapFrequency).abs(),
          ),
        FerrisCompanionPose.nap => (
            leftAngle: FerrisSvgPaths.neutralLeftClawAngle - _napClawTuck,
            rightAngle: FerrisSvgPaths.neutralRightClawAngle + _napClawTuck,
            leftOpen: _napClawOpen,
            rightOpen: _napClawOpen,
          ),
        FerrisCompanionPose.cuddle => (
            leftAngle: FerrisSvgPaths.neutralLeftClawAngle -
                _cuddleClawSpread +
                math.sin(rad * _cuddleBounceFrequency) * _cuddleClawSwing,
            rightAngle: FerrisSvgPaths.neutralRightClawAngle +
                _cuddleClawSpread -
                math.sin(rad * _cuddleBounceFrequency) * _cuddleClawSwing,
            leftOpen: _cuddleClawOpen,
            rightOpen: _cuddleClawOpen,
          ),
        FerrisCompanionPose.feast => (
            leftAngle: FerrisSvgPaths.neutralLeftClawAngle +
                _feastClawReach +
                math.sin(rad * _feastBounceFrequency) * _feastClawSwing,
            rightAngle: FerrisSvgPaths.neutralRightClawAngle -
                _feastClawReach -
                math.sin(rad * _feastBounceFrequency) * _feastClawSwing,
            leftOpen: _feastClawOpen,
            rightOpen: _feastClawOpen,
          ),
        FerrisCompanionPose.zoomies => (
            leftAngle: FerrisSvgPaths.neutralLeftClawAngle -
                _zoomiesClawSpread +
                math.sin(rad * _zoomiesBounceFrequency) * _zoomiesClawSwing,
            rightAngle: FerrisSvgPaths.neutralRightClawAngle +
                _zoomiesClawSpread -
                math.sin(rad * _zoomiesBounceFrequency) * _zoomiesClawSwing,
            leftOpen: _zoomiesClawOpen,
            rightOpen: _zoomiesClawOpen,
          ),
      };

  /// Extra downward sag applied to the interior chain nodes for poses where the
  /// chain should rest with Ferris rather than hover at its awake height.
  static double chainDroop({
    required FerrisCompanionPose pose,
    required double rad,
  }) =>
      switch (pose) {
        FerrisCompanionPose.nap => _napChainDroop +
            math.sin(rad * _napBreathFrequency) * _napChainBreath,
        FerrisCompanionPose.cuddle => _cuddleChainDroop,
        FerrisCompanionPose.chill ||
        FerrisCompanionPose.still ||
        FerrisCompanionPose.feast ||
        FerrisCompanionPose.rave ||
        FerrisCompanionPose.zoomies =>
          0.0,
      };
}
