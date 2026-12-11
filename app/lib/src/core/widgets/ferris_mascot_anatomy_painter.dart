import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../constants/theme_constants.dart';
import '../models/ferris_cosmetics.dart';
import '../models/ferris_mood.dart';
import 'ferris_physics_state.dart';
import 'ferris_svg_paths.dart';

/// Pre-computed geometry, shaders, and vector anatomy renderer for FerrisLM.
///
/// Encapsulates underbody & articulated legs, claw rotation & breathing physics,
/// carapace shell gradient blending, and multi-mood facial expressions (happy,
/// sleepy nap eyelids, chewing feast blushes, star glints, pupils, mouth & tongue).
abstract final class FerrisMascotAnatomyPainter {
  // ===========================================================================
  // Anatomical Reference Dimensions & Constants
  // ===========================================================================

  static const Offset leftEyeCenter = Offset(495.0, 465.0);
  static const Offset rightEyeCenter = Offset(705.0, 465.0);
  static const double eyeBlackBaseWidth = 108.0;
  static const double eyeBlackBaseHeight = 128.0;
  static const double sleepLidStrokeWidth = 18.0;
  static const double happyArcStrokeWidth = 19.0;
  static const double blushLeftCx = 408.0;
  static const double blushRightCx = 792.0;
  static const double blushCy = 536.0;
  static const double clawNeutralBreathOffset = 0.14;
  static const double clawBreathMultiplier = 0.08;

  // ===========================================================================
  // Pre-computed Static Geometry & Shaders (Zero-Allocation 120Hz Hot Loop)
  // ===========================================================================

  static final Paint _clawPaint = Paint()
    ..shader = const LinearGradient(
      begin: Alignment.topCenter,
      end: Alignment.bottomCenter,
      colors: <Color>[
        ThemeConstants.ferrisOrangeBright,
        ThemeConstants.ferrisOrangeBase,
        ThemeConstants.ferrisOrangeShadow,
      ],
      stops: <double>[0.0, 0.65, 1.0],
    ).createShader(const Rect.fromLTWH(-220.0, -280.0, 440.0, 340.0));

  static final Path _leftClawArmPath = FerrisSvgPaths.buildLeftClawArmPath();
  static final Path _rightClawArmPath = FerrisSvgPaths.buildRightClawArmPath();
  static final Path _underbodyAndBackLegsPath =
      FerrisSvgPaths.buildUnderbodyAndBackLegsPath();

  static final Paint _carapaceShellPaint = Paint()
    ..shader = const LinearGradient(
      begin: Alignment.topCenter,
      end: Alignment.bottomCenter,
      colors: <Color>[
        ThemeConstants.ferrisOrangeBright,
        ThemeConstants.ferrisOrangeBase,
        ThemeConstants.ferrisOrangeShadow,
      ],
      stops: <double>[0.0, 0.48, 1.0],
    ).createShader(const Rect.fromLTWH(140.0, 140.0, 920.0, 560.0));

  static final Paint _carapaceDomeHighlightPaint = Paint()
    ..shader = RadialGradient(
      center: const Alignment(0.0, -0.35),
      radius: 0.65,
      colors: <Color>[
        ThemeConstants.ferrisOrangeLight.withValues(alpha: 0.38),
        ThemeConstants.ferrisOrangeBright.withValues(alpha: 0.10),
        Colors.transparent,
      ],
      stops: const <double>[0.0, 0.55, 1.0],
    ).createShader(const Rect.fromLTWH(270.0, 230.0, 660.0, 400.0));

  static final Paint _underbodyPaint = Paint()
    ..shader = const LinearGradient(
      begin: Alignment.topCenter,
      end: Alignment.bottomCenter,
      colors: <Color>[
        ThemeConstants.ferrisRustDark,
        ThemeConstants.ferrisRustDeep,
      ],
    ).createShader(const Rect.fromLTWH(200.0, 350.0, 800.0, 340.0));

  static final Path _carapaceShellPath =
      FerrisSvgPaths.buildCarapaceAndFrontLegsPath();

  static final Paint _sharedFillPaint = Paint()..style = PaintingStyle.fill;
  static final Paint _sharedStrokePaint = Paint()..style = PaintingStyle.stroke;
  static final Paint _sharedShaderPaint = Paint()..style = PaintingStyle.fill;
  static final Path _sharedPath = Path();

  static final Map<FerrisShellColorVariant, Shader> _underbodyShaderCache =
      <FerrisShellColorVariant, Shader>{};
  static final Map<FerrisShellColorVariant, Shader> _clawShaderCache =
      <FerrisShellColorVariant, Shader>{};
  static final Map<FerrisShellColorVariant, Shader> _carapaceShaderCache =
      <FerrisShellColorVariant, Shader>{};
  static final Map<FerrisShellColorVariant, Shader> _domeHighlightShaderCache =
      <FerrisShellColorVariant, Shader>{};

  static Paint _fill(Color color) {
    _sharedFillPaint.color = color;
    return _sharedFillPaint;
  }

  static Paint _stroke(
    Color color,
    double width, [
    StrokeCap cap = StrokeCap.round,
  ]) {
    _sharedStrokePaint
      ..color = color
      ..strokeWidth = width
      ..strokeCap = cap;
    return _sharedStrokePaint;
  }

  static Paint _shader(Shader s) {
    _sharedShaderPaint.shader = s;
    return _sharedShaderPaint;
  }

  // ===========================================================================
  // Underbody & Walking Legs Painting
  // ===========================================================================

  /// Draws Ferris's underbody and rocking rear legs.
  static void paintUnderbodyAndLegs({
    required Canvas canvas,
    required double rad,
    FerrisPhysicsState? physicsState,
    FerrisSecretMode secretMode = FerrisSecretMode.none,
    required FerrisShellColorVariant shellColor,
    FerrisCompanionPose pose = FerrisCompanionPose.chill,
  }) {
    final double effectiveLegPhase = physicsState != null
        ? physicsState.legPhase
        : rad * (secretMode == FerrisSecretMode.crabRave ? 10.0 : 3.0);
    final double legRockAngle = pose == FerrisCompanionPose.still
        ? 0.0
        : math.sin(effectiveLegPhase) * 0.018;
    final Paint legPaint = shellColor == FerrisShellColorVariant.classicRust
        ? _underbodyPaint
        : _shader(
            _underbodyShaderCache.putIfAbsent(
              shellColor,
              () => LinearGradient(
                begin: Alignment.topCenter,
                end: Alignment.bottomCenter,
                colors: <Color>[
                  shellColor.underbodyColor,
                  shellColor.shadowColor,
                ],
              ).createShader(const Rect.fromLTWH(200.0, 350.0, 800.0, 340.0)),
            ),
          );

    canvas.save();
    canvas.translate(600.0, 500.0);
    canvas.rotate(legRockAngle);
    canvas.translate(-600.0, -500.0);
    canvas.drawPath(_underbodyAndBackLegsPath, legPaint);
    canvas.restore();
  }

  // ===========================================================================
  // Articulated Claws & Pincer Kinematics Painting
  // ===========================================================================

  /// Draws both articulated pincers with individual shoulder rotations and breath scaling.
  static void paintArticulatedClaws({
    required Canvas canvas,
    required double leftAngle,
    required double rightAngle,
    required double leftOpen,
    required double rightOpen,
    required FerrisShellColorVariant shellColor,
  }) {
    paintSingleClaw(
      canvas: canvas,
      shoulder: FerrisSvgPaths.leftShoulderPivot,
      angle: leftAngle,
      openAngle: leftOpen,
      isLeft: true,
      shellColor: shellColor,
    );
    paintSingleClaw(
      canvas: canvas,
      shoulder: FerrisSvgPaths.rightShoulderPivot,
      angle: rightAngle,
      openAngle: rightOpen,
      isLeft: false,
      shellColor: shellColor,
    );
  }

  /// Draws a single claw arm rotated around its shoulder pivot with breathing scaling.
  static void paintSingleClaw({
    required Canvas canvas,
    required Offset shoulder,
    required double angle,
    required double openAngle,
    required bool isLeft,
    required FerrisShellColorVariant shellColor,
  }) {
    final double deltaAngle = isLeft
        ? (angle - FerrisSvgPaths.neutralLeftClawAngle)
        : (angle - FerrisSvgPaths.neutralRightClawAngle);
    final double breathScale =
        1.0 + (openAngle - clawNeutralBreathOffset) * clawBreathMultiplier;
    final Paint clawFill = shellColor == FerrisShellColorVariant.classicRust
        ? _clawPaint
        : _shader(
            _clawShaderCache.putIfAbsent(
              shellColor,
              () => LinearGradient(
                begin: Alignment.topCenter,
                end: Alignment.bottomCenter,
                colors: <Color>[
                  shellColor.brightColor,
                  shellColor.baseColor,
                  shellColor.shadowColor,
                ],
                stops: const <double>[0.0, 0.65, 1.0],
              ).createShader(const Rect.fromLTWH(-220.0, -280.0, 440.0, 340.0)),
            ),
          );

    canvas.save();
    canvas.translate(shoulder.dx, shoulder.dy);
    canvas.rotate(deltaAngle);
    canvas.scale(breathScale, breathScale);
    canvas.drawPath(isLeft ? _leftClawArmPath : _rightClawArmPath, clawFill);
    canvas.restore();
  }

  // ===========================================================================
  // Carapace Shell & Dome Highlight Painting
  // ===========================================================================

  /// Draws the main carapace body shell and radial dome highlight.
  static void paintCarapaceShell({
    required Canvas canvas,
    required FerrisShellColorVariant shellColor,
  }) {
    final Paint shellFill = shellColor == FerrisShellColorVariant.classicRust
        ? _carapaceShellPaint
        : _shader(
            _carapaceShaderCache.putIfAbsent(
              shellColor,
              () => LinearGradient(
                begin: Alignment.topCenter,
                end: Alignment.bottomCenter,
                colors: <Color>[
                  shellColor.brightColor,
                  shellColor.baseColor,
                  shellColor.shadowColor,
                ],
                stops: const <double>[0.0, 0.48, 1.0],
              ).createShader(const Rect.fromLTWH(140.0, 140.0, 920.0, 560.0)),
            ),
          );
    canvas.drawPath(_carapaceShellPath, shellFill);

    const Rect domeRect = Rect.fromLTWH(270.0, 230.0, 660.0, 400.0);
    final Paint domeHighlight =
        shellColor == FerrisShellColorVariant.classicRust
            ? _carapaceDomeHighlightPaint
            : _shader(
                _domeHighlightShaderCache.putIfAbsent(
                  shellColor,
                  () => RadialGradient(
                    center: const Alignment(0.0, -0.35),
                    radius: 0.65,
                    colors: <Color>[
                      shellColor.domeHighlightColor.withValues(alpha: 0.34),
                      shellColor.brightColor.withValues(alpha: 0.10),
                      Colors.transparent,
                    ],
                    stops: const <double>[0.0, 0.55, 1.0],
                  ).createShader(domeRect),
                ),
              );
    canvas.drawOval(domeRect, domeHighlight);
  }

  // ===========================================================================
  // Facial Expressions Painting (Eyes, Pupils, Blushes, Mouth & Tongue)
  // ===========================================================================

  /// Draws Ferris's eyes, cheek blushes, expressions, mouth, and tongue.
  static void paintFaceExpressions({
    required Canvas canvas,
    required double rad,
    required double phase,
    required FerrisMood mood,
    required FerrisCompanionPose pose,
    required FerrisShellColorVariant shellColor,
    FerrisSecretMode secretMode = FerrisSecretMode.none,
    FerrisPhysicsState? physicsState,
  }) {
    final double supernovaWeight = physicsState != null
        ? physicsState.supernovaBlend
        : (secretMode == FerrisSecretMode.supernovaOrb ? 1.0 : 0.0);
    final double happyWeight = (pose == FerrisCompanionPose.cuddle ||
                pose == FerrisCompanionPose.feast ||
                pose == FerrisCompanionPose.rave
            ? 1.0
            : (physicsState != null
                ? physicsState.happyBlend
                : ((mood.hasHappyEyes || secretMode != FerrisSecretMode.none)
                    ? 1.0
                    : 0.0)))
        .clamp(0.0, 1.0);

    _paintBlushes(
      canvas: canvas,
      rad: rad,
      pose: pose,
      shellColor: shellColor,
      happyWeight: happyWeight,
    );

    if (pose == FerrisCompanionPose.nap) {
      _paintSleepPoseFace(canvas);
      return;
    }

    final double eyeSquintWeight =
        (pose == FerrisCompanionPose.cuddle || pose == FerrisCompanionPose.feast
                ? 1.0
                : (physicsState != null ? physicsState.eyeSquintBlend : 0.0))
            .clamp(0.0, 1.0);
    final double roundEyeAlpha = (1.0 - eyeSquintWeight * 1.25).clamp(0.0, 1.0);
    final double happyArcAlpha =
        ((eyeSquintWeight - 0.15) / 0.85).clamp(0.0, 1.0);

    if (roundEyeAlpha > 0.01) {
      _paintRoundEyes(
        canvas: canvas,
        rad: rad,
        phase: phase,
        mood: mood,
        pose: pose,
        secretMode: secretMode,
        roundEyeAlpha: roundEyeAlpha,
        happyWeight: happyWeight,
      );
    }

    if (happyArcAlpha > 0.01) {
      final Paint happyEyePaint = _stroke(
        ThemeConstants.ferrisEyeBlack.withValues(alpha: happyArcAlpha),
        happyArcStrokeWidth,
      );
      final double archPeak = 20.0 + 24.0 * happyArcAlpha;
      for (final Offset eye in const <Offset>[leftEyeCenter, rightEyeCenter]) {
        final Path arc = _sharedPath
          ..reset()
          ..moveTo(eye.dx - 40.0, eye.dy + 10.0)
          ..quadraticBezierTo(
              eye.dx, eye.dy - archPeak, eye.dx + 40.0, eye.dy + 10.0);
        canvas.drawPath(arc, happyEyePaint);
      }
    }

    final double starGlintWeight =
        pose == FerrisCompanionPose.zoomies ? 0.95 : supernovaWeight;
    if (starGlintWeight > 0.05) {
      for (final double dir in const <double>[-1.0, 1.0]) {
        final Offset eye = dir < 0 ? leftEyeCenter : rightEyeCenter;
        FerrisPhysicsState.drawFourPointStar(
          canvas,
          Offset(eye.dx + dir * 54.0, eye.dy - 26.0),
          18.0 * starGlintWeight,
          ThemeConstants.ferrisAmber.withValues(alpha: starGlintWeight),
        );
      }
    }

    _paintMouthAndTongue(
      canvas: canvas,
      rad: rad,
      pose: pose,
      shellColor: shellColor,
      happyWeight: happyWeight,
    );
  }

  static void _paintBlushes({
    required Canvas canvas,
    required double rad,
    required FerrisCompanionPose pose,
    required FerrisShellColorVariant shellColor,
    required double happyWeight,
  }) {
    final double chewPuff = pose == FerrisCompanionPose.feast
        ? (8.0 + 6.0 * math.sin(rad * 6.0).abs())
        : 0.0;
    final Paint blushPaint = _fill(
      shellColor.blushColor.withValues(
        alpha: (pose == FerrisCompanionPose.cuddle ||
                pose == FerrisCompanionPose.feast)
            ? 0.72
            : (0.42 + 0.20 * happyWeight),
      ),
    );
    for (final double cx in const <double>[blushLeftCx, blushRightCx]) {
      canvas.drawOval(
        Rect.fromCenter(
          center: Offset(cx, blushCy - chewPuff * 0.3),
          width: 88.0 + 12.0 * happyWeight + chewPuff,
          height: 44.0 + 6.0 * happyWeight + chewPuff * 0.6,
        ),
        blushPaint,
      );
    }
  }

  static void _paintSleepPoseFace(Canvas canvas) {
    final Paint sleepLidPaint = _stroke(
      ThemeConstants.ferrisEyeBlack,
      sleepLidStrokeWidth,
    );
    for (final Offset eye in const <Offset>[leftEyeCenter, rightEyeCenter]) {
      final Path lid = _sharedPath
        ..reset()
        ..moveTo(eye.dx - 46.0, eye.dy - 4.0)
        ..quadraticBezierTo(eye.dx, eye.dy + 34.0, eye.dx + 46.0, eye.dy - 4.0);
      canvas.drawPath(lid, sleepLidPaint);
    }
    canvas.drawOval(
      Rect.fromCenter(
          center: const Offset(600.0, 576.0), width: 34.0, height: 24.0),
      _fill(ThemeConstants.ferrisEyeBlack),
    );
  }

  static void _paintRoundEyes({
    required Canvas canvas,
    required double rad,
    required double phase,
    required FerrisMood mood,
    required FerrisCompanionPose pose,
    required FerrisSecretMode secretMode,
    required double roundEyeAlpha,
    required double happyWeight,
  }) {
    final bool isBlinking = (phase > 0.94 && phase < 0.97);
    final double eyeScaleY =
        (isBlinking ? 0.12 : 1.0) * (0.25 + 0.75 * roundEyeAlpha);
    final bool orbShouldMove =
        mood.playsWithChain || secretMode != FerrisSecretMode.none;
    final double lookX = pose == FerrisCompanionPose.zoomies
        ? math.sin(rad * 5.0) * 22.0
        : (orbShouldMove ? math.sin(rad * 1.0) * 14.0 : 0.0);
    final double lookY = pose == FerrisCompanionPose.zoomies
        ? 12.0
        : (orbShouldMove ? (-10.0 + math.cos(rad * 1.0) * 5.0) : -4.0);

    final Color eyeBlackCol =
        ThemeConstants.ferrisEyeBlack.withValues(alpha: roundEyeAlpha);
    final Color glintMainCol = Colors.white.withValues(alpha: roundEyeAlpha);
    final Color glintSubCol =
        Colors.white.withValues(alpha: 0.88 * roundEyeAlpha);

    for (final Offset eyeCenter in const <Offset>[
      leftEyeCenter,
      rightEyeCenter,
    ]) {
      canvas.save();
      canvas.translate(eyeCenter.dx, eyeCenter.dy);
      canvas.scale(1.0, eyeScaleY);
      canvas.drawOval(
        Rect.fromCenter(
          center: Offset.zero,
          width: eyeBlackBaseWidth + 4.0 * happyWeight,
          height: eyeBlackBaseHeight + 4.0 * happyWeight,
        ),
        _fill(eyeBlackCol),
      );
      canvas.drawOval(
        Rect.fromCenter(
          center: Offset(-17.0 + lookX, -24.0 + lookY),
          width: 44.0 + 6.0 * happyWeight,
          height: 56.0 + 6.0 * happyWeight,
        ),
        _fill(glintMainCol),
      );
      canvas.drawCircle(
        Offset(19.0 + lookX * 0.5, 22.0 + lookY * 0.5),
        10.0 + 2.5 * happyWeight,
        _fill(glintSubCol),
      );
      canvas.restore();
    }
  }

  static void _paintMouthAndTongue({
    required Canvas canvas,
    required double rad,
    required FerrisCompanionPose pose,
    required FerrisShellColorVariant shellColor,
    required double happyWeight,
  }) {
    final bool isFeasting = pose == FerrisCompanionPose.feast;
    final double chompOpen =
        isFeasting ? ((math.sin(rad * 6.0) + 1.0) * 0.5) : 0.0;
    final double chewScale = isFeasting ? (0.64 + 0.54 * chompOpen) : 1.0;
    final double mouthDepth = (62.0 + 12.0 * happyWeight) * chewScale;
    final double topLipLift = isFeasting ? (10.0 * chompOpen) : 0.0;
    final double cornerSpread = isFeasting ? (6.0 * chompOpen) : 0.0;
    final Path cuteSmileMouth = _sharedPath
      ..reset()
      ..moveTo(
        548.0 - 4.0 * happyWeight - cornerSpread,
        552.0 - 5.0 * happyWeight,
      )
      ..cubicTo(
        566.0,
        552.0 + mouthDepth,
        634.0,
        552.0 + mouthDepth,
        652.0 + 4.0 * happyWeight + cornerSpread,
        552.0 - 5.0 * happyWeight,
      )
      ..cubicTo(
        622.0,
        560.0 - 4.0 * happyWeight - topLipLift,
        578.0,
        560.0 - 4.0 * happyWeight - topLipLift,
        548.0 - 4.0 * happyWeight - cornerSpread,
        552.0 - 5.0 * happyWeight,
      )
      ..close();
    canvas.drawPath(
      cuteSmileMouth,
      _fill(ThemeConstants.ferrisEyeBlack),
    );

    final double tongueLift = isFeasting ? (-6.0 * (1.0 - chompOpen)) : 0.0;
    final Path cuteTongue = _sharedPath
      ..reset()
      ..moveTo(572.0, 580.0 + tongueLift)
      ..quadraticBezierTo(600.0, 562.0 + tongueLift, 628.0, 580.0 + tongueLift)
      ..quadraticBezierTo(
        600.0,
        604.0 + 5.0 * happyWeight * chewScale + tongueLift * 0.5,
        572.0,
        580.0 + tongueLift,
      )
      ..close();
    canvas.drawPath(cuteTongue, _fill(shellColor.tongueColor));
  }
}
