import 'package:flutter/material.dart';

import '../constants/ferris_game_constants.dart';

/// Centralized constants for the Ferris Logbook achievements catalog (`L156.F.2`).
abstract final class FerrisLogbookConstants {
  const FerrisLogbookConstants._();

  static const int totalAchievementsCount = 24;
  static const int achievementsPerCategory = 6;

  // Sparks reward tiers
  static const int rewardSparksTier1 = 25;
  static const int rewardSparksTier2 = 30;
  static const int rewardSparksTier3 = 35;
  static const int rewardSparksTier4 = 40;
  static const int rewardSparksTier5 = 45;
  static const int rewardSparksTier6 = 50;
  static const int rewardSparksTier7 = 60;
  static const int rewardSparksTier8 = 75;
  static const int rewardSparksTier9 = 80;
  static const int rewardSparksTier10 = 100;
  static const int rewardSparksTier11 = 120;
  static const int rewardSparksTier12 = 150;
  static const int rewardSparksTier13 = 250;

  // Target counts
  static const int targetReefFirstTideRun = 1;
  static const int targetReefSurviveWeeks = 3;
  static const int targetReefPearlsDelivered = 50;
  static const int targetReefNodesPlaced = 10;
  static const int targetReefResearchPerks = 5;
  static const int targetReefShellsRefined = 1000;

  static const int targetArcadeFirstCatch = 1;
  static const int targetArcade100Tokens =
      FerrisGameConstants.targetArcade100Tokens;
  static const int targetArcade500Score = 500;
  static const int targetArcadeFeverCombo = 10;
  static const int targetArcade5Starfish = 5;
  static const int targetArcade500TotalTokens =
      FerrisGameConstants.targetArcade500TotalTokens;

  static const int targetPocketFirstGym = 1;
  static const int targetPocketSiliconChampion = 1;
  static const int targetPocketRematchBoss = 1;
  static const int targetPocket6Species = 6;
  static const int targetPocket12Species = 12;
  static const int targetPocketShinyEncounter = 1;

  static const int targetSanctuaryFirstSnack = 1;
  static const int targetSanctuaryLevel5 = 5;
  static const int targetSanctuaryLevel15 = 15;
  static const int targetSanctuary3DayStreak = 3;
  static const int targetSanctuaryFirstCosmetic = 1;
  static const int targetSanctuary100Happiness = 100;

  // Achievement IDs
  static const String idReefFirstTideRun = 'reef_first_tide_run';
  static const String idReefSurviveWeeks = 'reef_survive_3_weeks';
  static const String idReefPearlsDelivered = 'reef_50_pearls';
  static const String idReefNodesPlaced = 'reef_10_nodes';
  static const String idReefResearchPerks = 'reef_5_research_perks';
  static const String idReefShellsRefined = 'reef_1000_shells';

  static const String idArcadeFirstCatch = 'arcade_first_catch';
  static const String idArcade100Tokens = 'arcade_100_tokens';
  static const String idArcade500Score = 'arcade_500_score';
  static const String idArcadeFeverMode = 'arcade_fever_mode';
  static const String idArcade5Starfish = 'arcade_5_starfish';
  static const String idArcade500TotalTokens = 'arcade_500_total_tokens';

  static const String idPocketFirstGym = 'pocket_first_gym';
  static const String idPocketSiliconChampion = 'pocket_silicon_champion';
  static const String idPocketRematchBoss = 'pocket_rematch_boss';
  static const String idPocket6Species = 'pocket_6_species';
  static const String idPocket12Species = 'pocket_12_species';
  static const String idPocketShinyEncounter = 'pocket_shiny_encounter';

  static const String idSanctuaryFirstSnack = 'sanctuary_first_snack';
  static const String idSanctuaryLevel5 = 'sanctuary_level_5';
  static const String idSanctuaryLevel15 = 'sanctuary_level_15';
  static const String idSanctuary3DayStreak = 'sanctuary_3_day_streak';
  static const String idSanctuaryFirstCosmetic = 'sanctuary_first_cosmetic';
  static const String idSanctuary100Happiness = 'sanctuary_100_happiness';

  // Achievement Titles
  static const String titleReefFirstTideRun = 'First Tide Run';
  static const String titleReefSurviveWeeks = 'Tide Veteran';
  static const String titleReefPearlsDelivered = 'Pearl Streamer';
  static const String titleReefNodesPlaced = 'Grid Architect';
  static const String titleReefResearchPerks = 'Reef Scholar';
  static const String titleReefShellsRefined = 'Master Reef Builder';

  static const String titleArcadeFirstCatch = 'First Catch';
  static const String titleArcade100Tokens = 'Shell Hoarder';
  static const String titleArcade500Score = 'Arcade Master';
  static const String titleArcadeFeverMode = 'Fever Catcher';
  static const String titleArcade5Starfish = 'Star Collector';
  static const String titleArcade500TotalTokens = 'Centurion Catcher';

  static const String titlePocketFirstGym = 'First Badge';
  static const String titlePocketSiliconChampion = 'League Champion';
  static const String titlePocketRematchBoss = 'Rematch Victor';
  static const String titlePocket6Species = 'Field Researcher';
  static const String titlePocket12Species = 'Crabdex Master';
  static const String titlePocketShinyEncounter = 'Golden Glint';

  static const String titleSanctuaryFirstSnack = 'Snack Time';
  static const String titleSanctuaryLevel5 = 'Lagoon Bloom';
  static const String titleSanctuaryLevel15 = 'Lagoon Royalty';
  static const String titleSanctuary3DayStreak = 'Dedicated Friend';
  static const String titleSanctuaryFirstCosmetic = 'Runway Ready';
  static const String titleSanctuary100Happiness = 'Pure Euphoria';

  // Achievement Descriptions
  static const String descReefFirstTideRun =
      'Launch and complete your first Reef Foundry Tide Run.';
  static const String descReefSurviveWeeks =
      'Survive at least 3 weeks in a single Tide Run.';
  static const String descReefPearlsDelivered =
      'Deliver 50 pearls through your Reef currents.';
  static const String descReefNodesPlaced =
      'Place 10 stations yourself on the Reef grid.';
  static const String descReefResearchPerks =
      'Unlock 5 permanent upgrades in the Reef Research Lab.';
  static const String descReefShellsRefined =
      'Refine 1,000 total Shells from Reef currents.';

  static const String descArcadeFirstCatch =
      'Catch your first falling pearl in Tide Dash & Parry.';
  static const String descArcade100Tokens =
      'Catch 100 pearls across Arcade runs.';
  static const String descArcade500Score =
      'Reach a high score of 500 in a single Arcade run.';
  static const String descArcadeFeverMode =
      'Reach a 10× combo to trigger Tide Fever.';
  static const String descArcade5Starfish =
      'Catch 5 sunlit sea stars in Arcade.';
  static const String descArcade500TotalTokens =
      'Collect 500 lifetime pearls across all Arcade sessions.';

  static const String descPocketFirstGym =
      'Defeat Gym 1 Leaders Vaswani & Dash to earn the Impeller Badge.';
  static const String descPocketSiliconChampion =
      'Conquer the Top 4 and defeat Chairman Sammy.';
  static const String descPocketRematchBoss =
      'Defeat a post-game Champion Rematch League boss.';
  static const String descPocket6Species =
      'Register 6 unique crab species in your Crabdex.';
  static const String descPocket12Species =
      'Register all 12 crab species to complete the Crabdex.';
  static const String descPocketShinyEncounter =
      'Encounter or catch an ultra-rare Shiny crab variant.';

  static const String descSanctuaryFirstSnack =
      'Feed Ferris a Kelp Snack in Cozy Den.';
  static const String descSanctuaryLevel5 =
      'Reach Companion Level 5 with Ferris.';
  static const String descSanctuaryLevel15 =
      'Reach Companion Level 15 with Ferris.';
  static const String descSanctuary3DayStreak =
      'Maintain a consecutive play streak of 3 days.';
  static const String descSanctuaryFirstCosmetic =
      'Equip your first hat, hair, gear, or shell tint in Style.';
  static const String descSanctuary100Happiness =
      'Boost Ferris to maximum 100% Mood in Cozy Den.';

  // Dialog and UI labels
  static const String dialogTitle = 'Logbook';
  static const String logbookHeaderPrefix = 'Logbook · ';
  static const String logbookHeaderSlash = '/';
  static const String logbookHeaderSuffix = ' unlocked';
  static const String categoryAllLabel = 'All';
  static const String categoryReefLabel = 'Reef';
  static const String categoryArcadeLabel = 'Arcade';
  static const String categoryPocketLabel = 'Battle';
  static const String categoryCareLabel = 'Cozy';
  static const String sparksLabel = 'Sparks';
  static const String sparksSymbol = '*';
  static const String plusSymbol = '+';
  static const String space = ' ';
  static const String slash = '/';
  static const String checkmarkSymbol = '✓';
  static const String claimedLabel = 'Claimed';
  static const String inProgressLabel = 'In Progress';
  static const String cosmeticPillLabel = 'Cosmetic';
  static const String claimButtonLabel = 'Claim';
  static const String completedPillLabel = 'Completed';
  static const String inProgressPillLabel = 'In Progress';
  static const String navigationHint = 'Enter: Claim · Esc: Close';

  // Persistence JSON keys
  static const String jsonKeyId = 'id';
  static const String jsonKeyTitle = 'title';
  static const String jsonKeyDescription = 'description';
  static const String jsonKeyCategory = 'category';
  static const String jsonKeyTargetCount = 'targetCount';
  static const String jsonKeyCurrentCount = 'currentCount';
  static const String jsonKeyRewardSparks = 'rewardSparks';
  static const String jsonKeyRewardCosmeticHat = 'rewardCosmeticHat';
  static const String jsonKeyIsClaimed = 'isClaimed';
  static const String jsonKeyStreakDays = 'streak_days';
  static const String jsonKeyClaimedLogbookAchievements =
      'claimedLogbookAchievements';
  static const String claimedAchievementsKey = 'claimedLogbookAchievements';
  static const String logbookClaimStatusPrefix = 'Claimed Achievement: ';

  // State keys in pocketRpgState
  static const String keyTideRunsCount = 'tideRunsCount';
  static const String keyTideRunsMaxWeeks = 'tideRunsMaxWeeks';
  static const String keyTideRunsPearlsDelivered = 'tideRunsPearlsDelivered';
  static const String keyReefNodesPlacedByPlayer = 'reefNodesPlacedByPlayer';
  static const String keyLastDailyTideBonusDate = 'lastDailyTideBonusDate';
  static const String keyLastDailyTidePlayedDate = 'lastDailyTidePlayedDate';
  static const String keyArcadeTotalTokensCaught = 'arcadeTotalTokensCaught';
  static const String keyArcadeFeverModesCount = 'arcadeFeverModesCount';
  static const String keyArcadeStarfishCaught = 'arcadeStarfishCaught';
  static const String keyDefeatedTrainerIds = 'defeatedTrainerIds';
  static const String keyGymsDefeated = 'gymsDefeated';
  static const String keyCaughtRoster = 'caughtRoster';
  static const String keyTotalWildCaptures = 'totalWildCaptures';
  static const String keyShinyCaught = 'shinyCaughtSpecies';
  static const String keyShinyEncounters = 'shiny_encounters_count';
  static const String keyHasShiny = 'has_shiny';
  static const String keySanctuarySnacksFed = 'sanctuary_snacks_fed';
  static const String keySanctuaryMaxHappiness = 'sanctuary_max_happiness';

  // Specific trainer IDs in Battle League
  static const String firstGymTrainerId = 'trainer_bea';
  static const String championTrainerId = 'top4_sammy';
  static const String gymTrainerPrefix = 'trainer_';
  static const String rematchTrainerPrefix = 'rematch_trainer_';

  // Navigation & UI labels
  static const String dpadHint = 'Enter: Claim · Esc: Close';
  static const String closeButtonLabel = 'Close';
}

/// Category of gameplay logbook achievements (`L156.F.2`).
enum LogbookCategory {
  reef(
    id: 'reef',
    displayName: 'Reef',
    filterLabel: FerrisLogbookConstants.categoryReefLabel,
    tag: '[REEF]',
    color: Color(0xFF0284C7),
    icon: Icons.waves_rounded,
  ),
  arcade(
    id: 'arcade',
    displayName: 'Arcade',
    filterLabel: FerrisLogbookConstants.categoryArcadeLabel,
    tag: '[ARCADE]',
    color: Color(0xFFD97706),
    icon: Icons.sports_esports_rounded,
  ),
  pocket(
    id: 'pocket',
    displayName: 'Battle',
    filterLabel: FerrisLogbookConstants.categoryPocketLabel,
    tag: '[BATTLE]',
    color: Color(0xFF059669),
    icon: Icons.shield_rounded,
  ),
  sanctuary(
    id: 'sanctuary',
    displayName: 'Cozy',
    filterLabel: FerrisLogbookConstants.categoryCareLabel,
    tag: '[COZY]',
    color: Color(0xFF7C3AED),
    icon: Icons.favorite_rounded,
  );

  final String id;
  final String displayName;
  final String filterLabel;
  final String tag;
  final Color color;
  final IconData icon;

  const LogbookCategory({
    required this.id,
    required this.displayName,
    required this.filterLabel,
    required this.tag,
    required this.color,
    required this.icon,
  });

  static LogbookCategory? fromId(String id) {
    for (final c in LogbookCategory.values) {
      if (c.id == id || c.name == id) return c;
    }
    return null;
  }
}
