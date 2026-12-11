import 'package:flutter/material.dart';

/// Domains of permanent research perks across Ferris games (`L156.C.2`).
enum ReefResearchDomain {
  reef(
    id: 'reef',
    displayName: 'Reef',
    color: Color(0xFF0284C7),
    icon: Icons.waves_rounded,
  ),
  arcade(
    id: 'arcade',
    displayName: 'Arcade',
    color: Color(0xFFD97706),
    icon: Icons.sports_esports_rounded,
  ),
  pocket(
    id: 'pocket',
    displayName: 'Battle',
    color: Color(0xFF059669),
    icon: Icons.shield_rounded,
  ),
  sanctuary(
    id: 'sanctuary',
    displayName: 'Cozy',
    color: Color(0xFF7C3AED),
    icon: Icons.favorite_rounded,
  );

  final String id;
  final String displayName;
  final Color color;
  final IconData icon;

  const ReefResearchDomain({
    required this.id,
    required this.displayName,
    required this.color,
    required this.icon,
  });
}

/// 12 Permanent meta-progression perks unlocked with Sparks (`L156.C.2`).
enum ReefResearchPerk {
  // --- Reef Domain (3 perks) ---
  reefStartStreams(
    id: 'reef_start_streams',
    domain: ReefResearchDomain.reef,
    displayName: 'Deep Currents',
    shortTag: '+STREAMS',
    description: '+2 Starting current budget in Tide Runs per rank.',
    maxRank: 3,
    sparksCosts: <int>[6, 16, 36],
  ),
  reefQueueCapacity(
    id: 'reef_queue_capacity',
    domain: ReefResearchDomain.reef,
    displayName: 'Lagoon Cistern',
    shortTag: '+QUEUE',
    description:
        '+1 Queue capacity across all stations before overflow triggers.',
    maxRank: 3,
    sparksCosts: <int>[8, 20, 45],
  ),
  reefFourthDraftCard(
    id: 'reef_fourth_draft_card',
    domain: ReefResearchDomain.reef,
    displayName: 'Tide Scrying',
    shortTag: '4-CARD DRAFT',
    description: 'Weekly drafts offer 4 cards to choose from instead of 3.',
    maxRank: 1,
    sparksCosts: <int>[25],
  ),

  // --- Arcade Domain (3 perks) ---
  arcadeBonusShield(
    id: 'arcade_bonus_shield',
    domain: ReefResearchDomain.arcade,
    displayName: 'Reinforced Carapace',
    shortTag: '+1 HEART',
    description: '+1 Starting heart in Tide Dash & Parry per rank.',
    maxRank: 3,
    sparksCosts: <int>[5, 14, 32],
  ),
  arcadeLongerFever(
    id: 'arcade_longer_fever',
    domain: ReefResearchDomain.arcade,
    displayName: 'Starfish Momentum',
    shortTag: '+FEVER SEC',
    description: 'Tide Fever lasts +25% longer per rank.',
    maxRank: 3,
    sparksCosts: <int>[6, 18, 40],
  ),
  arcadeMagnetRange(
    id: 'arcade_magnet_range',
    domain: ReefResearchDomain.arcade,
    displayName: 'Tidepool Pull',
    shortTag: 'MAGNET',
    description: 'Catcher reach increased by +30% per rank.',
    maxRank: 2,
    sparksCosts: <int>[10, 24],
  ),

  // --- Battle Domain (3 perks) ---
  pocketCatchBonus(
    id: 'pocket_catch_bonus',
    domain: ReefResearchDomain.pocket,
    displayName: 'Pheromone Lure',
    shortTag: '+CATCH %',
    description: '+15% Wild catch rate bonus across all pods per rank.',
    maxRank: 3,
    sparksCosts: <int>[8, 20, 45],
  ),
  pocketWildScout(
    id: 'pocket_wild_scout',
    domain: ReefResearchDomain.pocket,
    displayName: 'Apex Scent',
    shortTag: '+WILD LVL',
    description:
        'Wild encounters start +2 levels higher and battle wins yield +25% Shells per rank.',
    maxRank: 2,
    sparksCosts: <int>[12, 28],
  ),
  pocketFieldPotions(
    id: 'pocket_field_potions',
    domain: ReefResearchDomain.pocket,
    displayName: 'Herbal Infusion',
    shortTag: '+BAG TONIC',
    description:
        'Grants +1 bonus Kelp Tonic immediately and +1 extra potion per Mart pack.',
    maxRank: 2,
    sparksCosts: <int>[7, 18],
  ),

  // --- Cozy & Economy Domain (3 perks) ---
  sanctuaryEnergyRegen(
    id: 'sanctuary_energy_regen',
    domain: ReefResearchDomain.sanctuary,
    displayName: 'Warm Kelp Bed',
    shortTag: '+STAMINA',
    description: 'Ferris energy regenerates +50% faster per rank.',
    maxRank: 3,
    sparksCosts: <int>[6, 16, 36],
  ),
  coveDeliveryBonus(
    id: 'cove_delivery_bonus',
    domain: ReefResearchDomain.sanctuary,
    displayName: 'Tide Tariff',
    shortTag: '+SHELLS %',
    description:
        'Pearls delivered to Ferris Cove pay +15% more Shells per rank.',
    maxRank: 3,
    sparksCosts: <int>[8, 22, 50],
  ),
  dailyTideBonusSparks(
    id: 'daily_tide_bonus_sparks',
    domain: ReefResearchDomain.sanctuary,
    displayName: 'Astral Surge',
    shortTag: '+SPARKS',
    description: 'First Tide Run each day awards +3 bonus Sparks per rank.',
    maxRank: 2,
    sparksCosts: <int>[15, 35],
  );

  final String id;
  final ReefResearchDomain domain;
  final String displayName;
  final String shortTag;
  final String description;
  final int maxRank;
  final List<int> sparksCosts;

  const ReefResearchPerk({
    required this.id,
    required this.domain,
    required this.displayName,
    required this.shortTag,
    required this.description,
    required this.maxRank,
    required this.sparksCosts,
  });

  /// Cost in Sparks to upgrade from [currentRank] to [currentRank] + 1.
  /// Returns -1 if already at [maxRank].
  int costForRank(int currentRank) {
    if (currentRank < 0 || currentRank >= maxRank) return -1;
    return sparksCosts[currentRank];
  }

  /// Whether the perk is fully unlocked at [currentRank].
  bool isMaxed(int currentRank) => currentRank >= maxRank;

  /// Find a perk by its stable identifier or enum name.
  static ReefResearchPerk? fromId(String id) {
    for (final perk in ReefResearchPerk.values) {
      if (perk.id == id || perk.name == id) {
        return perk;
      }
    }
    return null;
  }
}

/// Catalog helper functions computing game mechanics multipliers from research ranks.
abstract final class ReefResearchCatalog {
  static const List<ReefResearchPerk> allPerks = ReefResearchPerk.values;

  /// Bonus starting streams in Tide Runs (0, 2, 4, 6).
  static int bonusStartingStreams(int rank) => rank * 2;

  /// Bonus station queue capacity before overflow triggers (0, 1, 2, 3).
  static int bonusQueueCapacity(int rank) => rank;

  /// Whether weekly drafts offer 4 cards instead of 3.
  static bool hasFourthDraftCard(int rank) => rank >= 1;

  /// Bonus starting hearts in Arcade (0, 1, 2, 3).
  static int bonusArcadeShields(int rank) => rank;

  /// Fever multiplier on duration (1.0, 1.25, 1.50, 1.75).
  static double feverDurationMultiplier(int rank) => 1.0 + (rank * 0.25);

  /// Catcher reach multiplier (1.0, 1.30, 1.60).
  static double paddleMagnetMultiplier(int rank) => 1.0 + (rank * 0.30);

  /// Flat catch rate bonus added to wild pod throws (0.0, 0.15, 0.30, 0.45).
  static double catchRateBonus(int rank) => rank * 0.15;

  /// Level offset for wild encounters (0, 2, 4).
  static int wildLevelOffset(int rank) => rank * 2;

  /// Shell payout multiplier for Battle wins (1.0, 1.25, 1.50).
  static double wildShellsMultiplier(int rank) => 1.0 + (rank * 0.25);

  /// Extra field potion uses per shop buy (0, 1, 2).
  static int extraPotionUses(int rank) => rank;

  /// Energy regen multiplier on wall clock (1.0, 1.5, 2.0, 2.5).
  static double energyRegenMultiplier(int rank) => 1.0 + (rank * 0.50);

  /// Payout multiplier for pearls delivered to Cove (1.0, 1.15, 1.30, 1.45).
  static double coveDeliveryMultiplier(int rank) => 1.0 + (rank * 0.15);

  /// Extra Sparks rewarded on first Daily Tide completion each day (0, 3, 6).
  static int dailyTideBonusSparks(int rank) => rank * 3;
}
