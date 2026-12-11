import 'package:flutter/material.dart';

import '../models/ferris_cosmetics.dart';
import 'ferris_companion_pose_overlay_painter.dart';
import 'ferris_disco_ball_painter.dart';
import 'ferris_rave_lighting_painter.dart';

export 'ferris_companion_pose_overlay_painter.dart';
export 'ferris_disco_ball_painter.dart';
export 'ferris_rave_lighting_painter.dart';

/// Crab Rave stage lighting coordinator: coordinates the faceted mirror ball
/// hanging over Ferris (`FerrisDiscoBallPainter`) along with rotating colored
/// laser beams, sweeping floor pools, and drifting light speckles
/// (`FerrisRaveLightingPainter`), plus companion pose overlays
/// (`FerrisCompanionPoseOverlayPainter`).
///
/// All geometry is expressed in the `viewBox="30 -195 1140 1140"` coordinate
/// space of `assets/ferrislm-icon.svg` that `FerrisMascotPainter` paints into.
///
/// Every draw call is scaled by a single `intensity` in `0.0 .. 1.0`, so the
/// whole rig grows, brightens, dims, and shrinks away smoothly.
abstract final class FerrisRavePainter {
  // ===========================================================================
  // Palette — vivid multi-hue Crab Rave lasers & mirror-ball facets
  // ===========================================================================

  static const Color coral = FerrisRavePalette.coral;
  static const Color amber = FerrisRavePalette.amber;
  static const Color seaGlass = FerrisRavePalette.seaGlass;
  static const Color aqua = FerrisRavePalette.aqua;
  static const Color magenta = FerrisRavePalette.magenta;
  static const Color violet = FerrisRavePalette.violet;

  // ===========================================================================
  // Public Stage Lighting & Mirror Ball API
  // ===========================================================================

  /// Where the mirror ball hangs for a chain apex at [apexPos] on frame [rad].
  static Offset resolveBallCenter({
    required Offset apexPos,
    required double rad,
  }) =>
      FerrisDiscoBallPainter.resolveBallCenter(
        apexPos: apexPos,
        rad: rad,
      );

  /// Paints everything that belongs *behind* Ferris: the rotating beams, the
  /// sweeping floor pools, and the drifting floor speckles.
  static void paintStageLights({
    required Canvas canvas,
    required Offset apexPos,
    required double rad,
    required double intensity,
  }) =>
      FerrisRaveLightingPainter.paintStageLights(
        canvas: canvas,
        apexPos: apexPos,
        rad: rad,
        intensity: intensity,
      );

  /// Paints the faceted mirror ball, its cord, and its bloom.
  static void paintDiscoBall({
    required Canvas canvas,
    required Offset apexPos,
    required double rad,
    required double intensity,
  }) =>
      FerrisDiscoBallPainter.paintDiscoBall(
        canvas: canvas,
        apexPos: apexPos,
        rad: rad,
        intensity: intensity,
      );

  /// Paints light speckles crawling over Ferris's shell.
  ///
  /// Must be called from inside the body's pose transform so the dots ride
  /// along with the carapace instead of sliding off it while Ferris scuttles.
  static void paintCarapaceSpeckles({
    required Canvas canvas,
    required double rad,
    required double intensity,
  }) =>
      FerrisRaveLightingPainter.paintCarapaceSpeckles(
        canvas: canvas,
        rad: rad,
        intensity: intensity,
      );

  // ===========================================================================
  // Optimal Tamagotchi Companion Pose Foreground Overlays (delegates to
  // FerrisCompanionPoseOverlayPainter for clean modularization)
  // ===========================================================================

  /// Paints the affectionate Cuddle pose: cheek blush hashes, 5 glossy
  /// layered floating hearts with specular glints, and golden-rose sparkles.
  static void paintCuddlePose(
    Canvas canvas,
    double rad,
    FerrisShellColorVariant shellColor,
  ) =>
      FerrisCompanionPoseOverlayPainter.paintCuddlePose(
        canvas,
        rad,
        shellColor,
      );

  /// Paints the optimal Snack / Feast pose: a giant, warm golden chocolate-chip cookie
  /// with a scalloped bite crescent held right by Ferris's mouth, chunky chocolate chips,
  /// flying crumbs into the chomping mouth, and golden flavor sparkles.
  static void paintSnackFeastPose(
    Canvas canvas,
    double rad,
    FerrisShellColorVariant shellColor,
  ) =>
      FerrisCompanionPoseOverlayPainter.paintSnackFeastPose(
        canvas,
        rad,
        shellColor,
      );

  /// Paints the Cozy Nap pose: breathing sleep bubble, crescent moon, and Zzzs.
  static void paintNapPose(Canvas canvas, double rad) =>
      FerrisCompanionPoseOverlayPainter.paintNapPose(canvas, rad);

  /// Paints the Rave foreground pose: floating neon musical eighth notes.
  static void paintRaveForegroundPose(Canvas canvas, double rad) =>
      FerrisCompanionPoseOverlayPainter.paintRaveForegroundPose(canvas, rad);

  /// Paints the Laser Zoomies pose: speed streaks, laser beam, and reticle dot.
  static void paintZoomiesPose(Canvas canvas, double rad) =>
      FerrisCompanionPoseOverlayPainter.paintZoomiesPose(canvas, rad);
}
