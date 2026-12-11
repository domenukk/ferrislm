import 'package:flutter/material.dart';

import '../constants/ferris_game_constants.dart';

/// Categories of honest milestone rewards unlocked by leveling up Ferris (Lv. 2–30).
enum FerrisRewardKind {
  cosmetic(
    displayName: 'Style Unlock',
    badgeLabel: 'COSMETIC',
    icon: Icons.palette_rounded,
  ),
  map(
    displayName: 'Tide Run Map',
    badgeLabel: 'REEF MAP',
    icon: Icons.map_rounded,
  ),
  blueprint(
    displayName: 'Reef Blueprint',
    badgeLabel: 'BLUEPRINT',
    icon: Icons.waves_rounded,
  ),
  shellBonus(
    displayName: 'Shell Chest',
    badgeLabel: 'SHELLS',
    icon: Icons.savings_rounded,
  ),
  sparkBonus(
    displayName: 'Spark Cache',
    badgeLabel: 'SPARKS',
    icon: Icons.auto_awesome_rounded,
  );

  final String displayName;
  final String badgeLabel;
  final IconData icon;

  const FerrisRewardKind({
    required this.displayName,
    required this.badgeLabel,
    required this.icon,
  });
}

/// A real milestone reward granted at a designated level (2–30).
@immutable
class FerrisLevelReward {
  final int level;
  final FerrisRewardKind kind;
  final String title;
  final String description;
  final IconData icon;
  final String unlockId;
  final int bonusShells;
  final int bonusSparks;

  const FerrisLevelReward({
    required this.level,
    required this.kind,
    required this.title,
    required this.description,
    required this.icon,
    required this.unlockId,
    this.bonusShells = 0,
    this.bonusSparks = 0,
  });
}

/// Complete SSOT registry of real rewards granted at every level from 2 to 30.
/// Cosmetic levels match `FerrisHatVariant` / `FerrisHairVariant` /
/// `FerrisAccessoryVariant` / `FerrisShellColorVariant` 1:1.
abstract final class FerrisLevelRewards {
  const FerrisLevelRewards._();

  /// Required companion levels matching `FerrisGameNotifierGrid.blueprintUnlockLevel`.
  static const int starterBlueprintUnlockLevel = 1;
  static const int twinRefinerBlueprintUnlockLevel = 4;
  static const int fortressRingBlueprintUnlockLevel = 6;

  static const Map<int, FerrisLevelReward> _table = <int, FerrisLevelReward>{
    2: FerrisLevelReward(
      level: 2,
      kind: FerrisRewardKind.cosmetic,
      title: 'Royal Reef Crown & Lv.2 Style Set',
      description:
          'Unlocks Royal Reef Crown, Surfer Flow Hair, Pixel Aviators, Sakura Reef Rose & +40 Shells.',
      icon: Icons.workspace_premium_rounded,
      unlockId: 'hat_rust_crown',
      bonusShells: 40,
    ),
    3: FerrisLevelReward(
      level: 3,
      kind: FerrisRewardKind.cosmetic,
      title: 'Starlight Wizard Hat & Lv.3 Style Set',
      description:
          'Unlocks Starlight Wizard Hat, Fluffy Afro Curls, Crimson Silk Bowtie, Lagoon Sea-Glass & +50 Shells.',
      icon: Icons.auto_fix_high_rounded,
      unlockId: 'hat_wizard_hat',
      bonusShells: 50,
    ),
    4: FerrisLevelReward(
      level: twinRefinerBlueprintUnlockLevel,
      kind: FerrisRewardKind.blueprint,
      title: 'Blueprint: Twin Refiner & Lv.4 Style Set',
      description:
          'Unlocks Twin Refiner Reef blueprint, Street Base Cap, Punk Spiky Crest, Brass Monocle, Abyssal Amethyst & +60 Shells.',
      icon: Icons.waves_rounded,
      unlockId: 'blueprint_quantizer_loop',
      bonusShells: 60,
    ),
    5: FerrisLevelReward(
      level: 5,
      kind: FerrisRewardKind.cosmetic,
      title: 'Puffy Chef Toque & Lv.5 Style Set',
      description:
          'Unlocks Puffy Chef Toque, Captain Beard, Mecha Reef Wings, Tidepool Sea-Jade & +5 Sparks.',
      icon: Icons.restaurant_rounded,
      unlockId: 'hat_chef_toque',
      bonusSparks: 5,
    ),
    6: FerrisLevelReward(
      level: fortressRingBlueprintUnlockLevel,
      kind: FerrisRewardKind.blueprint,
      title: 'Blueprint: Fortress Ring & Lv.6 Style Set',
      description:
          'Unlocks Fortress Ring Reef blueprint, Sea Captain Cap, Sunlit Amber Gold shell tint & +80 Shells.',
      icon: Icons.sailing_rounded,
      unlockId: 'blueprint_moe_turret_fortress',
      bonusShells: 80,
    ),
    7: FerrisLevelReward(
      level: 7,
      kind: FerrisRewardKind.cosmetic,
      title: 'Spinning Beanie',
      description: 'Unlocks Spinning Beanie in Style wardrobe & +90 Shells.',
      icon: Icons.cyclone_rounded,
      unlockId: 'hat_propeller_beanie',
      bonusShells: 90,
    ),
    8: FerrisLevelReward(
      level: 8,
      kind: FerrisRewardKind.map,
      title: 'Tide Run Map: Kelp Maze',
      description:
          'Granite reef channels for Tide Runs plus +6 Sparks for Research.',
      icon: Icons.explore_rounded,
      unlockId: 'map_kelp_maze',
      bonusSparks: 6,
    ),
    9: FerrisLevelReward(
      level: 9,
      kind: FerrisRewardKind.shellBonus,
      title: 'Tidepool Shell Chest (+120 Shells)',
      description:
          'Bonus stash of 120 Shells to expand Reef stations or Battle gear.',
      icon: Icons.savings_rounded,
      unlockId: 'bonus_shells_lv9',
      bonusShells: 120,
    ),
    10: FerrisLevelReward(
      level: 10,
      kind: FerrisRewardKind.shellBonus,
      title: 'Lv.10 Reef Milestone Chest (+140 Shells & +6 Sparks)',
      description:
          'Milestone treasury awarding +140 Shells and +6 Sparks for Reef Research.',
      icon: Icons.savings_rounded,
      unlockId: 'bonus_milestone_lv10',
      bonusShells: 140,
      bonusSparks: 6,
    ),
    11: FerrisLevelReward(
      level: 11,
      kind: FerrisRewardKind.sparkBonus,
      title: 'Reef Research Cache (+8 Sparks)',
      description:
          'Grants +8 Sparks to spend on permanent upgrades in Reef Research Lab.',
      icon: Icons.auto_awesome_rounded,
      unlockId: 'bonus_sparks_lv11',
      bonusSparks: 8,
    ),
    12: FerrisLevelReward(
      level: 12,
      kind: FerrisRewardKind.map,
      title: 'Tide Run Map: Vent Ridge',
      description: 'Geothermal 2× vent channels for Tide Runs plus +8 Sparks.',
      icon: Icons.whatshot_rounded,
      unlockId: 'map_vent_ridge',
      bonusSparks: 8,
    ),
    13: FerrisLevelReward(
      level: 13,
      kind: FerrisRewardKind.shellBonus,
      title: 'Coral Treasury (+180 Shells)',
      description:
          'Grants +180 Shells for Reef upgrades, Battle Mart items, and Snacks.',
      icon: Icons.savings_rounded,
      unlockId: 'bonus_shells_lv13',
      bonusShells: 180,
    ),
    14: FerrisLevelReward(
      level: 14,
      kind: FerrisRewardKind.sparkBonus,
      title: 'Bioluminescent Sparks (+10 Sparks)',
      description: 'Grants +10 Sparks for permanent Reef Research Lab perks.',
      icon: Icons.auto_awesome_rounded,
      unlockId: 'bonus_sparks_lv14',
      bonusSparks: 10,
    ),
    15: FerrisLevelReward(
      level: 15,
      kind: FerrisRewardKind.sparkBonus,
      title: 'Lv.15 Lagoon Milestone Chest (+220 Shells & +12 Sparks)',
      description:
          'Milestone treasury awarding +220 Shells and +12 Sparks for Reef Research.',
      icon: Icons.anchor_rounded,
      unlockId: 'bonus_milestone_lv15',
      bonusShells: 220,
      bonusSparks: 12,
    ),
    16: FerrisLevelReward(
      level: 16,
      kind: FerrisRewardKind.shellBonus,
      title: 'Pearl Vault (+240 Shells)',
      description: 'Grants +240 Shells to fund late-game Reef & Battle builds.',
      icon: Icons.savings_rounded,
      unlockId: 'bonus_shells_lv16',
      bonusShells: 240,
    ),
    17: FerrisLevelReward(
      level: 17,
      kind: FerrisRewardKind.sparkBonus,
      title: 'Abyssal Spark Cache (+12 Sparks)',
      description: 'Grants +12 Sparks for Reef Research Lab breakthroughs.',
      icon: Icons.auto_awesome_rounded,
      unlockId: 'bonus_sparks_lv17',
      bonusSparks: 12,
    ),
    18: FerrisLevelReward(
      level: 18,
      kind: FerrisRewardKind.shellBonus,
      title: 'Sunken Coffer (+280 Shells)',
      description: 'Grants +280 Shells to invest across your ocean lagoon.',
      icon: Icons.savings_rounded,
      unlockId: 'bonus_shells_lv18',
      bonusShells: 280,
    ),
    19: FerrisLevelReward(
      level: 19,
      kind: FerrisRewardKind.sparkBonus,
      title: 'Tidal Research Grant (+14 Sparks)',
      description: 'Grants +14 Sparks toward maxing your Reef Research perks.',
      icon: Icons.auto_awesome_rounded,
      unlockId: 'bonus_sparks_lv19',
      bonusSparks: 14,
    ),
    20: FerrisLevelReward(
      level: 20,
      kind: FerrisRewardKind.sparkBonus,
      title: 'Lv.20 Reef Master Bonus (+320 Shells & +18 Sparks)',
      description:
          'Milestone treasure chest awarding +320 Shells and +18 Sparks.',
      icon: Icons.military_tech_rounded,
      unlockId: 'bonus_milestone_lv20',
      bonusShells: 320,
      bonusSparks: 18,
    ),
    21: FerrisLevelReward(
      level: 21,
      kind: FerrisRewardKind.shellBonus,
      title: 'Nautilus Hoard (+340 Shells)',
      description: 'Grants +340 Shells for high-level Reef and Mart upgrades.',
      icon: Icons.savings_rounded,
      unlockId: 'bonus_shells_lv21',
      bonusShells: 340,
    ),
    22: FerrisLevelReward(
      level: 22,
      kind: FerrisRewardKind.sparkBonus,
      title: 'Starlight Spark Surge (+16 Sparks)',
      description: 'Grants +16 Sparks for Reef Research Lab upgrades.',
      icon: Icons.auto_awesome_rounded,
      unlockId: 'bonus_sparks_lv22',
      bonusSparks: 16,
    ),
    23: FerrisLevelReward(
      level: 23,
      kind: FerrisRewardKind.shellBonus,
      title: 'Reef Captain Chest (+380 Shells)',
      description: 'Grants +380 Shells across all lagoon modes.',
      icon: Icons.savings_rounded,
      unlockId: 'bonus_shells_lv23',
      bonusShells: 380,
    ),
    24: FerrisLevelReward(
      level: 24,
      kind: FerrisRewardKind.sparkBonus,
      title: 'Deep Current Sparks (+18 Sparks)',
      description: 'Grants +18 Sparks for permanent Reef Research upgrades.',
      icon: Icons.auto_awesome_rounded,
      unlockId: 'bonus_sparks_lv24',
      bonusSparks: 18,
    ),
    25: FerrisLevelReward(
      level: 25,
      kind: FerrisRewardKind.sparkBonus,
      title: 'Lv.25 Lagoon Legend Chest (+450 Shells & +22 Sparks)',
      description:
          'Silver milestone treasury awarding +450 Shells and +22 Sparks.',
      icon: Icons.military_tech_rounded,
      unlockId: 'bonus_milestone_lv25',
      bonusShells: 450,
      bonusSparks: 22,
    ),
    26: FerrisLevelReward(
      level: 26,
      kind: FerrisRewardKind.shellBonus,
      title: 'Gilded Shell Cache (+480 Shells)',
      description: 'Grants +480 Shells for Reef, Battle, and Cozy Den play.',
      icon: Icons.savings_rounded,
      unlockId: 'bonus_shells_lv26',
      bonusShells: 480,
    ),
    27: FerrisLevelReward(
      level: 27,
      kind: FerrisRewardKind.sparkBonus,
      title: 'Radiant Tide Sparks (+22 Sparks)',
      description: 'Grants +22 Sparks for late-game Reef Research ranks.',
      icon: Icons.auto_awesome_rounded,
      unlockId: 'bonus_sparks_lv27',
      bonusSparks: 22,
    ),
    28: FerrisLevelReward(
      level: 28,
      kind: FerrisRewardKind.shellBonus,
      title: 'Abyssal Treasury (+540 Shells)',
      description: 'Grants +540 Shells to fund every ocean upgrade.',
      icon: Icons.savings_rounded,
      unlockId: 'bonus_shells_lv28',
      bonusShells: 540,
    ),
    29: FerrisLevelReward(
      level: 29,
      kind: FerrisRewardKind.sparkBonus,
      title: 'Crown Tide Sparks (+26 Sparks)',
      description: 'Grants +26 Sparks on the doorstep of Max Level.',
      icon: Icons.auto_awesome_rounded,
      unlockId: 'bonus_sparks_lv29',
      bonusSparks: 26,
    ),
    30: FerrisLevelReward(
      level: 30,
      kind: FerrisRewardKind.sparkBonus,
      title: 'Max Level Crown (+750 Shells & +40 Sparks)',
      description:
          'Pinnacle lagoon reward (+750 Shells, +40 Sparks); future XP converts to Sparks.',
      icon: Icons.military_tech_rounded,
      unlockId: 'bonus_milestone_lv30',
      bonusShells: 750,
      bonusSparks: 40,
    ),
  };

  /// Retrieves the reward granted at [level], or null if level < 2 or > maxLevel.
  static FerrisLevelReward? rewardForLevel(int level) => _table[level];

  /// All configured level milestone rewards in ascending level order.
  static List<FerrisLevelReward> get allRewards =>
      List<FerrisLevelReward>.unmodifiable(_table.values);

  /// Returns all rewards unlocked between [previousLevel] (exclusive)
  /// and [newLevel] (inclusive).
  static List<FerrisLevelReward> rewardsForLevelUp({
    required int previousLevel,
    required int newLevel,
  }) {
    if (newLevel <= previousLevel) return const <FerrisLevelReward>[];
    final int clampedPrevious =
        previousLevel.clamp(1, FerrisGameConstants.maxLevel);
    final int clampedNew = newLevel.clamp(1, FerrisGameConstants.maxLevel);
    final List<FerrisLevelReward> earned = <FerrisLevelReward>[];
    for (int lv = clampedPrevious + 1; lv <= clampedNew; lv++) {
      final FerrisLevelReward? reward = _table[lv];
      if (reward != null) {
        earned.add(reward);
      }
    }
    return List<FerrisLevelReward>.unmodifiable(earned);
  }
}
