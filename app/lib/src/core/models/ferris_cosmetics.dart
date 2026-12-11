import 'package:flutter/material.dart';

import '../constants/theme_constants.dart';
import '../utils/safe_json.dart';

/// Named constants for cosmetic models, ensuring cosmetics remain purely cosmetic
/// with neutral 1.0x multipliers and 0.0 stat bonuses.
abstract final class FerrisCosmeticConstants {
  static const String cosmeticPerkBadge = 'Cosmetic';
  static const double neutralMultiplier = 1.0;
  static const double neutralBonus = 0.0;
}

/// Unlockable hat variants for Ferris that persist across the companion game
/// and the main chat mascot.
enum FerrisHatVariant {
  none(
    wireName: 'none',
    displayName: 'Classic Carapace',
    description: 'Pure, unadorned Rustacean shell.',
    unlockLevel: 1,
    accentColor: ThemeConstants.ferrisOrangeBase,
    icon: Icons.sentiment_satisfied_alt_rounded,
  ),
  rustCrown(
    wireName: 'rust_crown',
    displayName: 'Royal Reef Crown',
    description: 'Golden royal crown forged from sunlit reef coral.',
    unlockLevel: 2,
    accentColor: Color(0xFFD49B54),
    icon: Icons.workspace_premium_rounded,
  ),
  wizardHat(
    wireName: 'wizard_hat',
    displayName: 'Starlight Wizard Hat',
    description: 'Wide-brim wizard hat dusted with starlight.',
    unlockLevel: 3,
    accentColor: Color(0xFFB87352),
    icon: Icons.auto_fix_high_rounded,
  ),
  cyberVisor(
    wireName: 'cyber_visor',
    displayName: 'Street Base Cap',
    description: 'Fitted snapback baseball cap with aerodynamic brim.',
    unlockLevel: 4,
    accentColor: Color(0xFF48B8D0),
    icon: Icons.sports_baseball_rounded,
  ),
  chefToque(
    wireName: 'chef_toque',
    displayName: 'Puffy Chef Toque',
    description: 'Tall pleated chef hat fit for a gourmet reef bistro.',
    unlockLevel: 5,
    accentColor: Color(0xFFE58E6B),
    icon: Icons.water_drop_rounded,
  ),
  captainCap(
    wireName: 'captain_cap',
    displayName: 'Sea Captain Cap',
    description: 'Gold-trimmed captain visor cap ready for rough seas.',
    unlockLevel: 6,
    accentColor: Color(0xFFD49B54),
    icon: Icons.sailing_rounded,
  ),
  propellerBeanie(
    wireName: 'propeller_beanie',
    displayName: 'Spinning Beanie',
    description: 'Whirling propeller beanie with colorful spinning blades.',
    unlockLevel: 7,
    accentColor: Color(0xFFE06D85),
    icon: Icons.cyclone_rounded,
  );

  final String wireName;
  final String displayName;
  final String description;
  final int unlockLevel;
  final Color accentColor;
  final IconData icon;

  const FerrisHatVariant({
    required this.wireName,
    required this.displayName,
    required this.description,
    required this.unlockLevel,
    required this.accentColor,
    required this.icon,
  });

  String get perkBadge => FerrisCosmeticConstants.cosmeticPerkBadge;

  double get pearlValueMultiplier => FerrisCosmeticConstants.neutralMultiplier;

  double get streamSpeedBonus => FerrisCosmeticConstants.neutralBonus;

  static FerrisHatVariant fromWireName(String? raw) {
    for (final variant in FerrisHatVariant.values) {
      if (variant.wireName == raw) {
        return variant;
      }
    }
    return FerrisHatVariant.none;
  }
}

/// Unlockable hair & beard styles for Ferris that blend into the crab carapace.
enum FerrisHairVariant {
  none(
    wireName: 'none',
    displayName: 'Sleek Carapace',
    description: 'Natural aerodynamic crab dome.',
    unlockLevel: 1,
    accentColor: ThemeConstants.ferrisOrangeBase,
    icon: Icons.face_retouching_off_rounded,
  ),
  goldenSpikes(
    wireName: 'golden_spikes',
    displayName: 'Surfer Flow Hair',
    description: 'Sweeping golden surfer locks blended across the shell.',
    unlockLevel: 2,
    accentColor: Color(0xFFD49B54),
    icon: Icons.wb_twilight_rounded,
  ),
  cosmicCurls(
    wireName: 'cosmic_curls',
    displayName: 'Fluffy Afro Curls',
    description: 'Lush, bouncy curls hugging the upper crab carapace.',
    unlockLevel: 3,
    accentColor: Color(0xFF9A7B69),
    icon: Icons.cloud_rounded,
  ),
  cyberMohawk(
    wireName: 'cyber_mohawk',
    displayName: 'Punk Spiky Crest',
    description: 'Bold spiked hair crest blending along the shell ridge.',
    unlockLevel: 4,
    accentColor: Color(0xFFD97757),
    icon: Icons.tsunami_rounded,
  ),
  royalLocks(
    wireName: 'royal_locks',
    displayName: 'Captain Beard',
    description: 'Magnificent braided Sea-Captain beard & handlebar mustache!',
    unlockLevel: 5,
    accentColor: Color(0xFFE06D85),
    icon: Icons.waves_rounded,
  );

  final String wireName;
  final String displayName;
  final String description;
  final int unlockLevel;
  final Color accentColor;
  final IconData icon;

  const FerrisHairVariant({
    required this.wireName,
    required this.displayName,
    required this.description,
    required this.unlockLevel,
    required this.accentColor,
    required this.icon,
  });

  String get perkBadge => FerrisCosmeticConstants.cosmeticPerkBadge;

  double get pearlValueMultiplier => FerrisCosmeticConstants.neutralMultiplier;

  double get streamSpeedBonus => FerrisCosmeticConstants.neutralBonus;

  static FerrisHairVariant fromWireName(String? raw) {
    for (final variant in FerrisHairVariant.values) {
      if (variant.wireName == raw) {
        return variant;
      }
    }
    return FerrisHairVariant.none;
  }
}

/// Unlockable Reef & Rustacean Gear upgrades for Ferris.
enum FerrisAccessoryVariant {
  none(
    wireName: 'none',
    displayName: 'Nothing',
    description: 'Pure, unadorned crab with no extra gear.',
    unlockLevel: 1,
    accentColor: ThemeConstants.ferrisOrangeBase,
    icon: Icons.visibility_rounded,
  ),
  pixelShades(
    wireName: 'pixel_shades',
    displayName: 'Pixel Aviators',
    description: 'Obsidian 8-bit shades with sea-glass cyan specular glints.',
    unlockLevel: 2,
    accentColor: Color(0xFF48B8D0),
    icon: Icons.scuba_diving_rounded,
  ),
  silkBowtie(
    wireName: 'silk_bowtie',
    displayName: 'Crimson Silk Bowtie',
    description:
        'Tailored wing-tip tuxedo collar & crimson silk ribbon bowtie.',
    unlockLevel: 3,
    accentColor: Color(0xFFE06D85),
    icon: Icons.checkroom_rounded,
  ),
  sirMonocle(
    wireName: 'sir_monocle',
    displayName: 'Brass Monocle',
    description:
        'Polished brass monocle lens, gold link chain & compass lapel pin.',
    unlockLevel: 4,
    accentColor: Color(0xFFD49B54),
    icon: Icons.explore_rounded,
  ),
  tensorWings(
    wireName: 'tensor_wings',
    displayName: 'Mecha Reef Wings',
    description:
        'Bioluminescent tensor feather wings & molten Rust forge medallion.',
    unlockLevel: 5,
    accentColor: Color(0xFF56CFE1),
    icon: Icons.auto_awesome_rounded,
  ),
  classicChain(
    wireName: 'classic_chain',
    displayName: 'Classic Reef Chain',
    description:
        'The glowing halo catenary chain & apex crystal held between Ferris’s claws.',
    unlockLevel: 1,
    accentColor: ThemeConstants.ferrisOrangeBase,
    icon: Icons.link_rounded,
  );

  final String wireName;
  final String displayName;
  final String description;
  final int unlockLevel;
  final Color accentColor;
  final IconData icon;

  const FerrisAccessoryVariant({
    required this.wireName,
    required this.displayName,
    required this.description,
    required this.unlockLevel,
    required this.accentColor,
    required this.icon,
  });

  String get perkBadge => FerrisCosmeticConstants.cosmeticPerkBadge;

  double get pearlValueMultiplier => FerrisCosmeticConstants.neutralMultiplier;

  double get streamSpeedBonus => FerrisCosmeticConstants.neutralBonus;

  static FerrisAccessoryVariant fromWireName(String? raw) {
    if (raw == 'chain' || raw == 'classic_chain') {
      return FerrisAccessoryVariant.classicChain;
    }
    for (final variant in FerrisAccessoryVariant.values) {
      if (variant.wireName == raw) {
        return variant;
      }
    }
    return FerrisAccessoryVariant.none;
  }
}

/// Unlockable shell colors for Ferris's crab carapace, claws, and legs.
/// Unlocks progressively over time through Pet Mode interactions (`petUnlockThreshold`)
/// or level progression.
enum FerrisShellColorVariant {
  classicRust(
    wireName: 'classic_rust',
    displayName: 'Rust Orange',
    shortLabel: 'Rust Orange',
    unlockLevel: 1,
    petUnlockThreshold: 0,
    brightColor: ThemeConstants.ferrisOrangeBright,
    baseColor: ThemeConstants.ferrisOrangeBase,
    shadowColor: ThemeConstants.ferrisOrangeShadow,
    underbodyColor: ThemeConstants.ferrisRustDark,
    domeHighlightColor: ThemeConstants.ferrisOrangeLight,
    blushColor: ThemeConstants.ferrisBlush,
    tongueColor: ThemeConstants.ferrisTongue,
  ),
  sakuraCoral(
    wireName: 'sakura_coral',
    displayName: 'Sakura Reef Rose',
    shortLabel: 'Reef Rose',
    unlockLevel: 2,
    petUnlockThreshold: 3,
    brightColor: Color(0xFFFDA4AF),
    baseColor: Color(0xFFE85D75),
    shadowColor: Color(0xFF9F2A44),
    underbodyColor: Color(0xFF4A1220),
    domeHighlightColor: Color(0xFFFFCCD5),
    blushColor: Color(0xFFFF8FA3),
    tongueColor: Color(0xFFFB7185),
  ),
  lagoonCyan(
    wireName: 'lagoon_cyan',
    displayName: 'Lagoon Sea-Glass',
    shortLabel: 'Sea-Glass',
    unlockLevel: 3,
    petUnlockThreshold: 6,
    brightColor: Color(0xFF7DD3FC),
    baseColor: Color(0xFF38BDF8),
    shadowColor: Color(0xFF0284C7),
    underbodyColor: Color(0xFF0C3B5E),
    domeHighlightColor: Color(0xFFBAE6FD),
    blushColor: Color(0xFF7DD3FC),
    tongueColor: Color(0xFF38BDF8),
  ),
  royalAmethyst(
    wireName: 'royal_amethyst',
    displayName: 'Abyssal Amethyst',
    shortLabel: 'Amethyst',
    unlockLevel: 4,
    petUnlockThreshold: 10,
    brightColor: Color(0xFFC4B5FD),
    baseColor: Color(0xFF8B5CF6),
    shadowColor: Color(0xFF5B21B6),
    underbodyColor: Color(0xFF2E1065),
    domeHighlightColor: Color(0xFFDDD6FE),
    blushColor: Color(0xFFD8B4FE),
    tongueColor: Color(0xFFC084FC),
  ),
  emeraldJade(
    wireName: 'emerald_jade',
    displayName: 'Tidepool Sea-Jade',
    shortLabel: 'Sea Jade',
    unlockLevel: 5,
    petUnlockThreshold: 15,
    brightColor: Color(0xFF6EE7B7),
    baseColor: Color(0xFF14B8A6),
    shadowColor: Color(0xFF0F766E),
    underbodyColor: Color(0xFF114240),
    domeHighlightColor: Color(0xFFA7F3D0),
    blushColor: Color(0xFF6EE7B7),
    tongueColor: Color(0xFF34D399),
  ),
  goldenKing(
    wireName: 'golden_king',
    displayName: 'Sunlit Amber Gold',
    shortLabel: 'Amber Gold',
    unlockLevel: 6,
    petUnlockThreshold: 20,
    brightColor: Color(0xFFFDE68A),
    baseColor: Color(0xFFF59E0B),
    shadowColor: Color(0xFFB45309),
    underbodyColor: Color(0xFF451A03),
    domeHighlightColor: Color(0xFFFEF08A),
    blushColor: Color(0xFFFCD34D),
    tongueColor: Color(0xFFFBBF24),
  );

  final String wireName;
  final String displayName;
  final String shortLabel;
  final int unlockLevel;
  final int petUnlockThreshold;
  final Color brightColor;
  final Color baseColor;
  final Color shadowColor;
  final Color underbodyColor;
  final Color domeHighlightColor;
  final Color blushColor;
  final Color tongueColor;

  const FerrisShellColorVariant({
    required this.wireName,
    required this.displayName,
    required this.shortLabel,
    required this.unlockLevel,
    required this.petUnlockThreshold,
    required this.brightColor,
    required this.baseColor,
    required this.shadowColor,
    required this.underbodyColor,
    required this.domeHighlightColor,
    required this.blushColor,
    required this.tongueColor,
  });

  static FerrisShellColorVariant fromWireName(String? raw) {
    for (final variant in FerrisShellColorVariant.values) {
      if (variant.wireName == raw) {
        return variant;
      }
    }
    return FerrisShellColorVariant.classicRust;
  }
}

/// Persistent companion pose set in Pet Mode. Leaving the game while in Pet Mode
/// keeps Ferris in this bespoke animation mode in the main Chat interface!
enum FerrisCompanionPose {
  chill(wireName: 'chill', displayName: 'Chill'),
  still(wireName: 'still', displayName: 'No Dancing'),
  cuddle(wireName: 'cuddle', displayName: 'Pet & Cuddle'),
  feast(wireName: 'feast', displayName: 'Snack Feast'),
  nap(wireName: 'nap', displayName: 'Cozy Nap'),
  rave(wireName: 'rave', displayName: 'Crab Rave'),
  zoomies(wireName: 'zoomies', displayName: 'Laser Zoomies');

  final String wireName;
  final String displayName;

  const FerrisCompanionPose({
    required this.wireName,
    required this.displayName,
  });

  static FerrisCompanionPose fromWireName(String? raw) {
    for (final pose in FerrisCompanionPose.values) {
      if (pose.wireName == raw) {
        return pose;
      }
    }
    return FerrisCompanionPose.chill;
  }
}

/// Immutable combination of unlocked cosmetics and active Pet pose worn by Ferris.
@immutable
class FerrisCosmeticLoadout {
  static const String jsonKeyHat = 'hat';
  static const String jsonKeyHair = 'hair';
  static const String jsonKeyAccessory = 'accessory';
  static const String jsonKeyShellColor = 'shellColor';
  static const String jsonKeyActivePose = 'activePose';

  final FerrisHatVariant hat;
  final FerrisHairVariant hair;
  final FerrisAccessoryVariant accessory;
  final FerrisShellColorVariant shellColor;
  final FerrisCompanionPose activePose;

  const FerrisCosmeticLoadout({
    this.hat = FerrisHatVariant.none,
    this.hair = FerrisHairVariant.none,
    this.accessory = FerrisAccessoryVariant.classicChain,
    this.shellColor = FerrisShellColorVariant.classicRust,
    this.activePose = FerrisCompanionPose.chill,
  });

  bool get isDefault =>
      hat == FerrisHatVariant.none &&
      hair == FerrisHairVariant.none &&
      accessory == FerrisAccessoryVariant.classicChain &&
      shellColor == FerrisShellColorVariant.classicRust &&
      (activePose == FerrisCompanionPose.chill ||
          activePose == FerrisCompanionPose.still);

  FerrisCosmeticLoadout copyWith({
    FerrisHatVariant? hat,
    FerrisHairVariant? hair,
    FerrisAccessoryVariant? accessory,
    FerrisShellColorVariant? shellColor,
    FerrisCompanionPose? activePose,
  }) {
    return FerrisCosmeticLoadout(
      hat: hat ?? this.hat,
      hair: hair ?? this.hair,
      accessory: accessory ?? this.accessory,
      shellColor: shellColor ?? this.shellColor,
      activePose: activePose ?? this.activePose,
    );
  }

  Map<String, String> toJson() => <String, String>{
        jsonKeyHat: hat.wireName,
        jsonKeyHair: hair.wireName,
        jsonKeyAccessory: accessory.wireName,
        jsonKeyShellColor: shellColor.wireName,
        jsonKeyActivePose: activePose.wireName,
      };

  factory FerrisCosmeticLoadout.fromJson(Map<String, Object?>? json) {
    if (json == null) {
      return const FerrisCosmeticLoadout();
    }
    return FerrisCosmeticLoadout(
      hat: FerrisHatVariant.fromWireName(safeJsonString(json[jsonKeyHat])),
      hair: FerrisHairVariant.fromWireName(safeJsonString(json[jsonKeyHair])),
      accessory: json.containsKey(jsonKeyAccessory)
          ? FerrisAccessoryVariant.fromWireName(
              safeJsonString(json[jsonKeyAccessory]),
            )
          : FerrisAccessoryVariant.classicChain,
      shellColor: FerrisShellColorVariant.fromWireName(
        safeJsonString(json[jsonKeyShellColor]),
      ),
      activePose: FerrisCompanionPose.fromWireName(
        safeJsonString(json[jsonKeyActivePose]),
      ),
    );
  }

  @override
  bool operator ==(Object other) {
    if (identical(this, other)) return true;
    return other is FerrisCosmeticLoadout &&
        other.hat == hat &&
        other.hair == hair &&
        other.accessory == accessory &&
        other.shellColor == shellColor &&
        other.activePose == activePose;
  }

  @override
  int get hashCode => Object.hash(hat, hair, accessory, shellColor, activePose);
}
