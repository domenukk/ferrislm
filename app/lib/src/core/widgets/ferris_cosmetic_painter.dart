import 'package:flutter/material.dart';

import '../models/ferris_cosmetics.dart';
import 'ferris_accessory_chain_painter.dart';
import 'ferris_hat_hair_painter.dart';
import 'ferris_rave_painter.dart';

export 'ferris_accessory_chain_painter.dart';
export 'ferris_hat_hair_painter.dart';

/// Hardware-accelerated vector painter for Ferris's unlockable Hats, Hair,
/// and Accessories in the canonical 1140x1140 SVG coordinate space.
abstract final class FerrisCosmeticPainter {
  const FerrisCosmeticPainter._();

  /// Paints background cosmetics that sit behind Ferris's carapace shell
  /// (such as bioluminescent Mecha Reef Wings).
  static void paintBehindCarapace({
    required Canvas canvas,
    required FerrisCosmeticLoadout cosmetics,
    required double rad,
  }) {
    FerrisAccessoryChainPainter.paintBehindCarapace(
      canvas: canvas,
      accessory: cosmetics.accessory,
      rad: rad,
    );
  }

  /// Paints upgraded MoE catenary chain links, node rings/stars/gears, and
  /// upgraded 3D Apex Crystals held between Ferris's claws.
  static void paintChainAndApexUpgrade({
    required Canvas canvas,
    required FerrisCosmeticLoadout cosmetics,
    required List<Offset> chainNodes,
    required Offset apexPos,
    required double rad,
  }) {
    FerrisAccessoryChainPainter.paintChainAndApexUpgrade(
      canvas: canvas,
      accessory: cosmetics.accessory,
      chainNodes: chainNodes,
      apexPos: apexPos,
      rad: rad,
    );
  }

  /// Paints hair, hats, and facial/carapace gear on top of Ferris's carapace
  /// and face expression layers.
  static void paintForegroundCosmetics({
    required Canvas canvas,
    required FerrisCosmeticLoadout cosmetics,
    required double rad,
    double legRockAngle = 0.0,
  }) {
    // 1. Hair
    FerrisHatHairPainter.paintHair(canvas, cosmetics.hair, rad);

    // 2. Hat (with slight vertical adjustment if bulky hair is equipped)
    final double hatYOffset = (cosmetics.hair != FerrisHairVariant.none &&
            cosmetics.hair != FerrisHairVariant.royalLocks)
        ? FerrisHatHairPainter.hatHairOffset
        : 0.0;
    FerrisHatHairPainter.paintHat(
      canvas,
      cosmetics.hat,
      rad,
      hatYOffset: hatYOffset,
    );

    // 3. Foreground Accessories (Eyewear, Bowtie, Monocle)
    FerrisAccessoryChainPainter.paintAccessory(
      canvas: canvas,
      accessory: cosmetics.accessory,
      rad: rad,
      legRockAngle: legRockAngle,
    );

    // 4. Active Companion Poses (Cuddle, Rave, Nap, Feast, Zoomies)
    switch (cosmetics.activePose) {
      case FerrisCompanionPose.chill:
      case FerrisCompanionPose.still:
        break;
      case FerrisCompanionPose.cuddle:
        FerrisRavePainter.paintCuddlePose(canvas, rad, cosmetics.shellColor);
      case FerrisCompanionPose.rave:
        FerrisRavePainter.paintRaveForegroundPose(canvas, rad);
      case FerrisCompanionPose.nap:
        FerrisRavePainter.paintNapPose(canvas, rad);
      case FerrisCompanionPose.feast:
        FerrisRavePainter.paintSnackFeastPose(
          canvas,
          rad,
          cosmetics.shellColor,
        );
      case FerrisCompanionPose.zoomies:
        FerrisRavePainter.paintZoomiesPose(canvas, rad);
    }
  }

  // ===========================================================================
  // Backward-Compatible Static Delegation Methods
  // ===========================================================================

  static void paintMoltenRustForgeChainUpgrade(
    Canvas canvas,
    List<Offset> nodes,
    Offset apex,
    double rad,
  ) =>
      FerrisAccessoryChainPainter.paintMoltenRustForgeChainUpgrade(
        canvas,
        nodes,
        apex,
        rad,
      );

  static void paintCyberMatrixChainUpgrade(
    Canvas canvas,
    List<Offset> nodes,
    Offset apex,
    double rad,
  ) =>
      FerrisAccessoryChainPainter.paintCyberMatrixChainUpgrade(
        canvas,
        nodes,
        apex,
        rad,
      );

  static void paintRubyFiligreeChainUpgrade(
    Canvas canvas,
    List<Offset> nodes,
    Offset apex,
    double rad,
  ) =>
      FerrisAccessoryChainPainter.paintRubyFiligreeChainUpgrade(
        canvas,
        nodes,
        apex,
        rad,
      );

  static void paintStarlightAstrolabeChainUpgrade(
    Canvas canvas,
    List<Offset> nodes,
    Offset apex,
    double rad,
  ) =>
      FerrisAccessoryChainPainter.paintStarlightAstrolabeChainUpgrade(
        canvas,
        nodes,
        apex,
        rad,
      );

  static void paintGoldenSpikes(Canvas canvas, double rad) =>
      FerrisHatHairPainter.paintGoldenSpikes(canvas, rad);

  static void paintCosmicCurls(Canvas canvas, double rad) =>
      FerrisHatHairPainter.paintCosmicCurls(canvas, rad);

  static void paintCyberMohawk(Canvas canvas, double rad) =>
      FerrisHatHairPainter.paintCyberMohawk(canvas, rad);

  static void paintCaptainBeard(Canvas canvas, double rad) =>
      FerrisHatHairPainter.paintCaptainBeard(canvas, rad);

  static void paintRustCrown(Canvas canvas, double rad) =>
      FerrisHatHairPainter.paintRustCrown(canvas, rad);

  static void paintWizardHat(Canvas canvas, double rad) =>
      FerrisHatHairPainter.paintWizardHat(canvas, rad);

  static void paintStreetBaseballCap(Canvas canvas, double rad) =>
      FerrisHatHairPainter.paintStreetBaseballCap(canvas, rad);

  static void paintChefToque(Canvas canvas, double rad) =>
      FerrisHatHairPainter.paintChefToque(canvas, rad);

  static void paintCaptainCap(Canvas canvas, double rad) =>
      FerrisHatHairPainter.paintCaptainCap(canvas, rad);

  static void paintPropellerBeanie(Canvas canvas, double rad) =>
      FerrisHatHairPainter.paintPropellerBeanie(canvas, rad);

  static void paintTensorReefWings(Canvas canvas, double rad) =>
      FerrisAccessoryChainPainter.paintTensorReefWings(canvas, rad);

  static void paintPixelShades(Canvas canvas, double rad) =>
      FerrisAccessoryChainPainter.paintPixelShades(canvas, rad);

  static void paintSilkBowtie(
    Canvas canvas,
    double rad, {
    double legRockAngle = 0.0,
  }) =>
      FerrisAccessoryChainPainter.paintSilkBowtie(
        canvas,
        rad,
        legRockAngle: legRockAngle,
      );

  static void paintBrassMonocle(Canvas canvas, double rad) =>
      FerrisAccessoryChainPainter.paintBrassMonocle(canvas, rad);
}
