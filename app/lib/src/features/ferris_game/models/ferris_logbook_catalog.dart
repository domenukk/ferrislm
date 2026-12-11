import 'ferris_daily_quests.dart';
import 'ferris_game_models.dart';
import 'ferris_logbook.dart';

/// Catalog holding exactly 24 achievements (6 per category) across the games (`L156.F.2`).
abstract final class LogbookCatalog {
  const LogbookCatalog._();

  static const List<LogbookAchievement> templates = <LogbookAchievement>[
    // --- REEF FOUNDRY (6) ---
    LogbookAchievement(
      id: FerrisLogbookConstants.idReefFirstTideRun,
      title: FerrisLogbookConstants.titleReefFirstTideRun,
      description: FerrisLogbookConstants.descReefFirstTideRun,
      category: LogbookCategory.reef,
      targetCount: FerrisLogbookConstants.targetReefFirstTideRun,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier2,
    ),
    LogbookAchievement(
      id: FerrisLogbookConstants.idReefSurviveWeeks,
      title: FerrisLogbookConstants.titleReefSurviveWeeks,
      description: FerrisLogbookConstants.descReefSurviveWeeks,
      category: LogbookCategory.reef,
      targetCount: FerrisLogbookConstants.targetReefSurviveWeeks,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier7,
      rewardCosmeticHat: FerrisHatVariant.captainCap,
    ),
    LogbookAchievement(
      id: FerrisLogbookConstants.idReefPearlsDelivered,
      title: FerrisLogbookConstants.titleReefPearlsDelivered,
      description: FerrisLogbookConstants.descReefPearlsDelivered,
      category: LogbookCategory.reef,
      targetCount: FerrisLogbookConstants.targetReefPearlsDelivered,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier6,
    ),
    LogbookAchievement(
      id: FerrisLogbookConstants.idReefNodesPlaced,
      title: FerrisLogbookConstants.titleReefNodesPlaced,
      description: FerrisLogbookConstants.descReefNodesPlaced,
      category: LogbookCategory.reef,
      targetCount: FerrisLogbookConstants.targetReefNodesPlaced,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier4,
    ),
    LogbookAchievement(
      id: FerrisLogbookConstants.idReefResearchPerks,
      title: FerrisLogbookConstants.titleReefResearchPerks,
      description: FerrisLogbookConstants.descReefResearchPerks,
      category: LogbookCategory.reef,
      targetCount: FerrisLogbookConstants.targetReefResearchPerks,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier8,
    ),
    LogbookAchievement(
      id: FerrisLogbookConstants.idReefShellsRefined,
      title: FerrisLogbookConstants.titleReefShellsRefined,
      description: FerrisLogbookConstants.descReefShellsRefined,
      category: LogbookCategory.reef,
      targetCount: FerrisLogbookConstants.targetReefShellsRefined,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier11,
      rewardCosmeticHat: FerrisHatVariant.chefToque,
    ),

    // --- ARCADE CATCHER (6) ---
    LogbookAchievement(
      id: FerrisLogbookConstants.idArcadeFirstCatch,
      title: FerrisLogbookConstants.titleArcadeFirstCatch,
      description: FerrisLogbookConstants.descArcadeFirstCatch,
      category: LogbookCategory.arcade,
      targetCount: FerrisLogbookConstants.targetArcadeFirstCatch,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier1,
    ),
    LogbookAchievement(
      id: FerrisLogbookConstants.idArcade100Tokens,
      title: FerrisLogbookConstants.titleArcade100Tokens,
      description: FerrisLogbookConstants.descArcade100Tokens,
      category: LogbookCategory.arcade,
      targetCount: FerrisLogbookConstants.targetArcade100Tokens,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier6,
    ),
    LogbookAchievement(
      id: FerrisLogbookConstants.idArcade500Score,
      title: FerrisLogbookConstants.titleArcade500Score,
      description: FerrisLogbookConstants.descArcade500Score,
      category: LogbookCategory.arcade,
      targetCount: FerrisLogbookConstants.targetArcade500Score,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier10,
      rewardCosmeticHat: FerrisHatVariant.propellerBeanie,
    ),
    LogbookAchievement(
      id: FerrisLogbookConstants.idArcadeFeverMode,
      title: FerrisLogbookConstants.titleArcadeFeverMode,
      description: FerrisLogbookConstants.descArcadeFeverMode,
      category: LogbookCategory.arcade,
      targetCount: FerrisLogbookConstants.targetArcadeFeverCombo,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier5,
    ),
    LogbookAchievement(
      id: FerrisLogbookConstants.idArcade5Starfish,
      title: FerrisLogbookConstants.titleArcade5Starfish,
      description: FerrisLogbookConstants.descArcade5Starfish,
      category: LogbookCategory.arcade,
      targetCount: FerrisLogbookConstants.targetArcade5Starfish,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier7,
    ),
    LogbookAchievement(
      id: FerrisLogbookConstants.idArcade500TotalTokens,
      title: FerrisLogbookConstants.titleArcade500TotalTokens,
      description: FerrisLogbookConstants.descArcade500TotalTokens,
      category: LogbookCategory.arcade,
      targetCount: FerrisLogbookConstants.targetArcade500TotalTokens,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier12,
    ),

    // --- POCKET CRABS RPG (6) ---
    LogbookAchievement(
      id: FerrisLogbookConstants.idPocketFirstGym,
      title: FerrisLogbookConstants.titlePocketFirstGym,
      description: FerrisLogbookConstants.descPocketFirstGym,
      category: LogbookCategory.pocket,
      targetCount: FerrisLogbookConstants.targetPocketFirstGym,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier6,
    ),
    LogbookAchievement(
      id: FerrisLogbookConstants.idPocketSiliconChampion,
      title: FerrisLogbookConstants.titlePocketSiliconChampion,
      description: FerrisLogbookConstants.descPocketSiliconChampion,
      category: LogbookCategory.pocket,
      targetCount: FerrisLogbookConstants.targetPocketSiliconChampion,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier12,
    ),
    LogbookAchievement(
      id: FerrisLogbookConstants.idPocketRematchBoss,
      title: FerrisLogbookConstants.titlePocketRematchBoss,
      description: FerrisLogbookConstants.descPocketRematchBoss,
      category: LogbookCategory.pocket,
      targetCount: FerrisLogbookConstants.targetPocketRematchBoss,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier10,
      rewardCosmeticHat: FerrisHatVariant.wizardHat,
    ),
    LogbookAchievement(
      id: FerrisLogbookConstants.idPocket6Species,
      title: FerrisLogbookConstants.titlePocket6Species,
      description: FerrisLogbookConstants.descPocket6Species,
      category: LogbookCategory.pocket,
      targetCount: FerrisLogbookConstants.targetPocket6Species,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier6,
    ),
    LogbookAchievement(
      id: FerrisLogbookConstants.idPocket12Species,
      title: FerrisLogbookConstants.titlePocket12Species,
      description: FerrisLogbookConstants.descPocket12Species,
      category: LogbookCategory.pocket,
      targetCount: FerrisLogbookConstants.targetPocket12Species,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier13,
      rewardCosmeticHat: FerrisHatVariant.rustCrown,
    ),
    LogbookAchievement(
      id: FerrisLogbookConstants.idPocketShinyEncounter,
      title: FerrisLogbookConstants.titlePocketShinyEncounter,
      description: FerrisLogbookConstants.descPocketShinyEncounter,
      category: LogbookCategory.pocket,
      targetCount: FerrisLogbookConstants.targetPocketShinyEncounter,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier11,
    ),

    // --- SANCTUARY CARE (6) ---
    LogbookAchievement(
      id: FerrisLogbookConstants.idSanctuaryFirstSnack,
      title: FerrisLogbookConstants.titleSanctuaryFirstSnack,
      description: FerrisLogbookConstants.descSanctuaryFirstSnack,
      category: LogbookCategory.sanctuary,
      targetCount: FerrisLogbookConstants.targetSanctuaryFirstSnack,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier1,
    ),
    LogbookAchievement(
      id: FerrisLogbookConstants.idSanctuaryLevel5,
      title: FerrisLogbookConstants.titleSanctuaryLevel5,
      description: FerrisLogbookConstants.descSanctuaryLevel5,
      category: LogbookCategory.sanctuary,
      targetCount: FerrisLogbookConstants.targetSanctuaryLevel5,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier6,
    ),
    LogbookAchievement(
      id: FerrisLogbookConstants.idSanctuaryLevel15,
      title: FerrisLogbookConstants.titleSanctuaryLevel15,
      description: FerrisLogbookConstants.descSanctuaryLevel15,
      category: LogbookCategory.sanctuary,
      targetCount: FerrisLogbookConstants.targetSanctuaryLevel15,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier12,
      rewardCosmeticHat: FerrisHatVariant.cyberVisor,
    ),
    LogbookAchievement(
      id: FerrisLogbookConstants.idSanctuary3DayStreak,
      title: FerrisLogbookConstants.titleSanctuary3DayStreak,
      description: FerrisLogbookConstants.descSanctuary3DayStreak,
      category: LogbookCategory.sanctuary,
      targetCount: FerrisLogbookConstants.targetSanctuary3DayStreak,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier8,
    ),
    LogbookAchievement(
      id: FerrisLogbookConstants.idSanctuaryFirstCosmetic,
      title: FerrisLogbookConstants.titleSanctuaryFirstCosmetic,
      description: FerrisLogbookConstants.descSanctuaryFirstCosmetic,
      category: LogbookCategory.sanctuary,
      targetCount: FerrisLogbookConstants.targetSanctuaryFirstCosmetic,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier3,
    ),
    LogbookAchievement(
      id: FerrisLogbookConstants.idSanctuary100Happiness,
      title: FerrisLogbookConstants.titleSanctuary100Happiness,
      description: FerrisLogbookConstants.descSanctuary100Happiness,
      category: LogbookCategory.sanctuary,
      targetCount: FerrisLogbookConstants.targetSanctuary100Happiness,
      rewardSparks: FerrisLogbookConstants.rewardSparksTier9,
    ),
  ];

  static List<LogbookAchievement> get allAchievements => templates;

  static List<LogbookAchievement> buildAchievements(
    FerrisGameState gameState, {
    DailyStreakState? streakState,
    Set<String> claimedIds = const <String>{},
  }) {
    return templates.map((template) {
      final current = calculateAchievementProgress(template, gameState,
          streakState: streakState);
      final isClaimed = claimedIds.contains(template.id);
      return template.copyWith(
        currentCount: current,
        isClaimed: isClaimed,
      );
    }).toList(growable: false);
  }
}
