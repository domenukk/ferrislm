import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../../../core/constants/theme_constants.dart';
import '../../../core/models/ferris_mood.dart';
import '../constants/ferris_game_constants.dart';

export 'ferris_game_arcade_and_banner_enums.dart';

/// Top-level navigation tabs inside the full-screen Ferris Companion Sanctuary.
enum FerrisSanctuaryTab {
  sanctuary(
    wireName: 'sanctuary',
    label: 'Cozy Den',
    subtitle: 'Companion Care & Mood Boosts',
    icon: Icons.favorite_rounded,
    tabKey: FerrisGameConstants.sanctuaryTabKey,
  ),
  foundry(
    wireName: 'foundry',
    label: 'Reef Foundry',
    subtitle: 'Coral Reef Currents & Tidepool Flow',
    icon: Icons.waves_rounded,
    tabKey: FerrisGameConstants.foundryTabKey,
  ),
  arcade(
    wireName: 'arcade',
    label: 'Arcade',
    subtitle: 'Tide Dash & Parry — Catch Pearls & Parry Urchins',
    icon: Icons.sports_esports_rounded,
    tabKey: FerrisGameConstants.arcadeTabKey,
  ),
  sessions(
    wireName: 'sessions',
    label: 'Battle',
    subtitle: 'Pocket Crabs Tidepool Adventure & Battles',
    icon: Icons.shield_rounded,
    tabKey: FerrisGameConstants.sessionsTabKey,
  ),
  wardrobe(
    wireName: 'wardrobe',
    label: 'Style',
    subtitle: 'Carapace Tints & Reef Adornments',
    icon: Icons.auto_awesome_rounded,
    tabKey: FerrisGameConstants.wardrobeTabKey,
  );

  final String wireName;
  final String label;
  final String subtitle;
  final IconData icon;
  final Key tabKey;

  const FerrisSanctuaryTab({
    required this.wireName,
    required this.label,
    required this.subtitle,
    required this.icon,
    required this.tabKey,
  });

  static FerrisSanctuaryTab fromWireName(String? raw) {
    for (final tab in FerrisSanctuaryTab.values) {
      if (tab.wireName == raw) return tab;
    }
    return FerrisSanctuaryTab.sanctuary;
  }
}

/// Interactive Tamagotchi care and play actions with Ferris.
enum FerrisCompanionAction {
  petHead(
    wireName: 'pet_head',
    label: 'Cuddle',
    subtitle: '+14% Mood, -5% Energy, +18 XP',
    happinessDelta: 0.14,
    energyDelta: FerrisGameConstants.petHeadEnergyDelta,
    energyCost: FerrisGameConstants.petHeadEnergyCost,
    resonanceDelta: 0.0,
    xpReward: 18,
    tokenCost: 0,
    cooldownSeconds: 20,
    targetMood: FerrisMood.responseArrived,
    secretMode: FerrisSecretMode.slinkyCascade,
    icon: Icons.spa_rounded,
    accentColor: Color(0xFFD97757),
  ),
  feedRustTreat(
    wireName: 'feed_treat',
    label: 'Snack',
    subtitle: '+18% Mood, -8% Energy, +25 XP (12 Shells)',
    happinessDelta: 0.18,
    energyDelta: FerrisGameConstants.feedTreatEnergyDelta,
    energyCost: FerrisGameConstants.feedTreatEnergyCost,
    resonanceDelta: 0.0,
    xpReward: 25,
    tokenCost: FerrisGameConstants.manualTreatCost,
    cooldownSeconds: 45,
    targetMood: FerrisMood.typing,
    secretMode: FerrisSecretMode.supernovaOrb,
    icon: Icons.water_drop_rounded,
    accentColor: Color(0xFFD49B54),
  ),
  powerNap(
    wireName: 'power_nap',
    label: 'Nap',
    subtitle: '+35% Energy, +8% Mood, +15 XP',
    happinessDelta: 0.08,
    energyDelta: FerrisGameConstants.powerNapEnergyDelta,
    energyCost: FerrisGameConstants.powerNapEnergyCost,
    resonanceDelta: 0.0,
    xpReward: 15,
    tokenCost: 0,
    cooldownSeconds: 90,
    targetMood: FerrisMood.idle,
    secretMode: FerrisSecretMode.none,
    icon: Icons.bedtime_rounded,
    accentColor: Color(0xFF9A7B69),
  ),
  crabRaveParty(
    wireName: 'crab_rave',
    label: 'Rave',
    subtitle: '+20% Mood, -15% Energy, +30 XP',
    happinessDelta: 0.20,
    energyDelta: FerrisGameConstants.crabRaveEnergyDelta,
    energyCost: FerrisGameConstants.crabRaveEnergyCost,
    resonanceDelta: 0.0,
    xpReward: 30,
    tokenCost: 0,
    cooldownSeconds: 60,
    targetMood: FerrisMood.responseArrived,
    secretMode: FerrisSecretMode.crabRave,
    icon: Icons.waves_rounded,
    accentColor: Color(0xFFE58E6B),
  ),
  supernovaHarmony(
    wireName: 'supernova_harmony',
    label: 'Zoomies',
    subtitle: '2× Reef Surge, -20% Energy, +35 XP (15 Shells)',
    happinessDelta: 0.25,
    energyDelta: FerrisGameConstants.supernovaEnergyDelta,
    energyCost: FerrisGameConstants.supernovaEnergyCost,
    resonanceDelta: 0.0,
    xpReward: 35,
    tokenCost: 15,
    cooldownSeconds: 120,
    targetMood: FerrisMood.secretOrb,
    secretMode: FerrisSecretMode.supernovaOrb,
    icon: Icons.tsunami_rounded,
    accentColor: Color(0xFFB87352),
  );

  final String wireName;
  final String label;
  final String subtitle;
  final double happinessDelta;
  final double energyDelta;
  final double energyCost;
  final double resonanceDelta;
  final int xpReward;
  final int tokenCost;

  /// Minimum wait between two uses, so care is a choice rather than a mash.
  final int cooldownSeconds;
  final FerrisMood targetMood;
  final FerrisSecretMode secretMode;
  final IconData icon;
  final Color accentColor;

  Duration get cooldown => Duration(seconds: cooldownSeconds);

  const FerrisCompanionAction({
    required this.wireName,
    required this.label,
    required this.subtitle,
    required this.happinessDelta,
    required this.energyDelta,
    required this.energyCost,
    required this.resonanceDelta,
    required this.xpReward,
    required this.tokenCost,
    required this.cooldownSeconds,
    required this.targetMood,
    required this.secretMode,
    required this.icon,
    required this.accentColor,
  });

  static FerrisCompanionAction? fromWireName(String? name) {
    if (name == null || name.isEmpty) return null;
    for (final action in values) {
      if (action.wireName == name) return action;
    }
    return null;
  }
}

/// Cardinal routing directions on the 6x4 Coral Reef Foundry grid.
enum GridDirection {
  north(
      wireName: 'north',
      dx: 0,
      dy: -1,
      arrowSymbol: '^',
      angleRadians: -math.pi / 2),
  east(wireName: 'east', dx: 1, dy: 0, arrowSymbol: '>', angleRadians: 0.0),
  south(
      wireName: 'south',
      dx: 0,
      dy: 1,
      arrowSymbol: 'v',
      angleRadians: math.pi / 2),
  west(
      wireName: 'west', dx: -1, dy: 0, arrowSymbol: '<', angleRadians: math.pi);

  final String wireName;
  final int dx;
  final int dy;
  final String arrowSymbol;
  final double angleRadians;

  const GridDirection({
    required this.wireName,
    required this.dx,
    required this.dy,
    required this.arrowSymbol,
    required this.angleRadians,
  });

  GridDirection get rotatedClockwise => switch (this) {
        GridDirection.north => GridDirection.east,
        GridDirection.east => GridDirection.south,
        GridDirection.south => GridDirection.west,
        GridDirection.west => GridDirection.north,
      };

  static GridDirection fromWireName(String? raw) {
    for (final dir in GridDirection.values) {
      if (dir.wireName == raw) return dir;
    }
    return GridDirection.east;
  }
}

/// Strategic automation node types placeable on the 6x4 Coral Reef Foundry grid.
enum ReefNodeKind {
  empty(
    wireName: 'empty',
    displayName: 'Clear Slot',
    shortTag: 'CLEAR',
    description: 'Clear station and refund +50% Shells.',
    tokenCost: 0,
    unlockLevel: 1,
    accentColor: Color(0xFF6B534B),
    icon: Icons.close_rounded,
  ),
  conveyor(
    wireName: 'conveyor',
    displayName: 'Current',
    shortTag: 'CURRENT',
    description: 'Routes pearls along the current. Tap again to rotate.',
    tokenCost: 8,
    unlockLevel: 1,
    accentColor: Color(0xFF48B8D0),
    icon: Icons.waves_rounded,
  ),
  harvester(
    wireName: 'harvester',
    displayName: 'Clam',
    shortTag: 'CLAM',
    description: 'Spawns pearls into the current every cycle.',
    tokenCost: 22,
    unlockLevel: 1,
    accentColor: Color(0xFFD97757),
    icon: Icons.spa_rounded,
  ),
  quantizer(
    wireName: 'quantizer',
    displayName: 'Coral',
    shortTag: '×2.5',
    description: 'Multiplies passing pearl value by 2.5× (+0.75×/Lv).',
    tokenCost: 36,
    unlockLevel: 1,
    accentColor: Color(0xFFD49B54),
    icon: Icons.wb_twilight_rounded,
  ),
  splitter(
    wireName: 'splitter',
    displayName: 'Eddy',
    shortTag: '×1.4',
    description: 'Alternates current branches & boosts adjacent speed +35%.',
    tokenCost: 44,
    unlockLevel: 1,
    accentColor: Color(0xFFB87352),
    icon: Icons.call_split_rounded,
  ),
  turret(
    wireName: 'turret',
    displayName: 'Anemone',
    shortTag: 'ANEMONE',
    description: 'Sweeps stray sea urchins into +4 Sparks.',
    tokenCost: 48,
    unlockLevel: 1,
    accentColor: Color(0xFFE06D85),
    icon: Icons.flare_rounded,
  ),
  capacitor(
    wireName: 'capacitor',
    displayName: 'Geyser',
    shortTag: '2×SURGE',
    description: 'Stores charge and fires a 2× board-wide Tidal Surge.',
    tokenCost: 56,
    unlockLevel: 1,
    accentColor: Color(0xFF48B8D0),
    icon: Icons.bubble_chart_rounded,
  ),
  prism(
    wireName: 'prism',
    displayName: 'Prism',
    shortTag: '×3.2',
    description:
        'Refines passing pearls by 3.2× and mints +2 Sparks on boosted streams.',
    tokenCost: 68,
    unlockLevel: 1,
    accentColor: Color(0xFFA78BFA),
    icon: Icons.diamond_rounded,
  ),
  moeRouter(
    wireName: 'moe_router',
    displayName: 'Tide Gate',
    shortTag: '2×CLONE',
    description:
        'Boosts pearls 1.8× and splits a twin pearl onto a side current.',
    tokenCost: 88,
    unlockLevel: 1,
    accentColor: Color(0xFF38BDF8),
    icon: Icons.hub_rounded,
  ),
  coreNest(
    wireName: 'core_nest',
    displayName: 'Ferris Cove',
    shortTag: 'FERRIS',
    description: 'Collects refined pearls for Shells, Sparks, and XP.',
    tokenCost: 0,
    unlockLevel: 1,
    accentColor: ThemeConstants.ferrisOrangeBase,
    icon: Icons.anchor_rounded,
  );

  final String wireName;
  final String displayName;
  final String shortTag;
  final String description;
  final int tokenCost;
  final int unlockLevel;
  final Color accentColor;
  final IconData icon;

  const ReefNodeKind({
    required this.wireName,
    required this.displayName,
    required this.shortTag,
    required this.description,
    required this.tokenCost,
    required this.unlockLevel,
    required this.accentColor,
    required this.icon,
  });

  bool get isBuildablePaletteItem =>
      this != ReefNodeKind.empty && this != ReefNodeKind.coreNest;

  static ReefNodeKind fromWireName(String? raw) {
    for (final kind in ReefNodeKind.values) {
      if (kind.wireName == raw) return kind;
    }
    return ReefNodeKind.empty;
  }
}

/// Programmable strategy & automation rules ("Auto-Pilot Script Deck")
/// that let the player automate Ferris care, overclocking, and upgrades.
enum AutoPilotRuleKind {
  autoFeedTreat(
    wireName: 'auto_feed_treat',
    title: FerrisGameConstants.autoFeedRuleTitle,
    description: FerrisGameConstants.autoFeedRuleDescription,
    unlockLevel: 1,
    icon: Icons.water_drop_rounded,
    accentColor: Color(0xFFD49B54),
  ),
  autoOverclock(
    wireName: 'auto_overclock',
    title: 'WHEN Geyser == 100% => Trigger 2x Tidal Surge',
    description:
        'Automatically releases full Tidal Geyser Vents for a 2x reef current surge.',
    unlockLevel: 1,
    icon: Icons.tsunami_rounded,
    accentColor: Color(0xFF6B8E8E),
  ),
  autoRepairBugs(
    wireName: 'auto_repair_bugs',
    title: 'WHEN Sea Urchin Drifts In => Dispatch Claw Sweep',
    description:
        'Ferris automatically sweeps stray sea urchins even without an Anemone in range.',
    unlockLevel: 1,
    icon: Icons.flare_rounded,
    accentColor: Color(0xFFC25953),
  ),
  autoUpgradeNodes(
    wireName: 'auto_upgrade_nodes',
    title: 'WHEN Shells >= 90 => Grow Lowest Reef Pod',
    description:
        'Automatically invests surplus shells to grow Pearl Clams & Sun Coral Reefs.',
    unlockLevel: 1,
    icon: Icons.waves_rounded,
    accentColor: Color(0xFFD97757),
  );

  final String wireName;
  final String title;
  final String description;
  final int unlockLevel;
  final IconData icon;
  final Color accentColor;

  const AutoPilotRuleKind({
    required this.wireName,
    required this.title,
    required this.description,
    required this.unlockLevel,
    required this.icon,
    required this.accentColor,
  });

  static AutoPilotRuleKind? fromWireName(String? raw) {
    for (final rule in AutoPilotRuleKind.values) {
      if (rule.wireName == raw) return rule;
    }
    return null;
  }
}
