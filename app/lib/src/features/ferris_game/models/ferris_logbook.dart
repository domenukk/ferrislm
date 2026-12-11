import 'dart:math' as math;

import 'package:flutter/material.dart';

import 'ferris_daily_quests.dart';
import 'ferris_game_models.dart';
import 'ferris_logbook_constants.dart';

export 'ferris_logbook_catalog.dart';
export 'ferris_logbook_constants.dart';

/// Immutable model representing a single cross-game logbook achievement (`L156.F.2`).
@immutable
class LogbookAchievement {
  final String id;
  final String title;
  final String description;
  final LogbookCategory category;
  final int targetCount;
  final int currentCount;
  final int rewardSparks;
  final FerrisHatVariant? rewardCosmeticHat;
  final bool isClaimed;

  const LogbookAchievement({
    required this.id,
    required this.title,
    required this.description,
    required this.category,
    required this.targetCount,
    this.currentCount = 0,
    required this.rewardSparks,
    this.rewardCosmeticHat,
    this.isClaimed = false,
  });

  const LogbookAchievement.empty()
      : id = '',
        title = '',
        description = '',
        category = LogbookCategory.reef,
        targetCount = 1,
        currentCount = 0,
        rewardSparks = 0,
        rewardCosmeticHat = null,
        isClaimed = false;

  bool get isCompleted => currentCount >= targetCount;

  bool get canClaim => isCompleted && !isClaimed;

  double get progressFraction =>
      targetCount > 0 ? (currentCount / targetCount).clamp(0.0, 1.0) : 0.0;

  double get progressRatio => progressFraction;

  String get rewardPillText {
    if (rewardCosmeticHat != null) {
      return '${FerrisLogbookConstants.cosmeticPillLabel} ${FerrisLogbookConstants.plusSymbol}$rewardSparks ${FerrisLogbookConstants.sparksSymbol}';
    }
    return '${FerrisLogbookConstants.plusSymbol}$rewardSparks ${FerrisLogbookConstants.sparksLabel}';
  }

  LogbookAchievement copyWith({
    String? id,
    String? title,
    String? description,
    LogbookCategory? category,
    int? targetCount,
    int? currentCount,
    int? rewardSparks,
    FerrisHatVariant? rewardCosmeticHat,
    bool? isClaimed,
  }) {
    return LogbookAchievement(
      id: id ?? this.id,
      title: title ?? this.title,
      description: description ?? this.description,
      category: category ?? this.category,
      targetCount: targetCount ?? this.targetCount,
      currentCount: currentCount ?? this.currentCount,
      rewardSparks: rewardSparks ?? this.rewardSparks,
      rewardCosmeticHat: rewardCosmeticHat ?? this.rewardCosmeticHat,
      isClaimed: isClaimed ?? this.isClaimed,
    );
  }

  Map<String, Object?> toJson() => <String, Object?>{
        FerrisLogbookConstants.jsonKeyId: id,
        FerrisLogbookConstants.jsonKeyTitle: title,
        FerrisLogbookConstants.jsonKeyDescription: description,
        FerrisLogbookConstants.jsonKeyCategory: category.id,
        FerrisLogbookConstants.jsonKeyTargetCount: targetCount,
        FerrisLogbookConstants.jsonKeyCurrentCount: currentCount,
        FerrisLogbookConstants.jsonKeyRewardSparks: rewardSparks,
        if (rewardCosmeticHat != null)
          FerrisLogbookConstants.jsonKeyRewardCosmeticHat:
              rewardCosmeticHat!.wireName,
        FerrisLogbookConstants.jsonKeyIsClaimed: isClaimed,
      };

  factory LogbookAchievement.fromJson(Map<String, Object?> json) {
    return LogbookAchievement(
      id: safeJsonString(json[FerrisLogbookConstants.jsonKeyId]) ?? '',
      title: safeJsonString(json[FerrisLogbookConstants.jsonKeyTitle]) ?? '',
      description:
          safeJsonString(json[FerrisLogbookConstants.jsonKeyDescription]) ?? '',
      category: LogbookCategory.fromId(
            safeJsonString(json[FerrisLogbookConstants.jsonKeyCategory]) ?? '',
          ) ??
          LogbookCategory.reef,
      targetCount: safeJsonInt(
        json[FerrisLogbookConstants.jsonKeyTargetCount],
        1,
        min: 1,
        max: 100000000,
      ),
      currentCount: safeJsonInt(
        json[FerrisLogbookConstants.jsonKeyCurrentCount],
        0,
        min: 0,
        max: 100000000,
      ),
      rewardSparks: safeJsonInt(
        json[FerrisLogbookConstants.jsonKeyRewardSparks],
        0,
        min: 0,
        max: 100000000,
      ),
      rewardCosmeticHat:
          json.containsKey(FerrisLogbookConstants.jsonKeyRewardCosmeticHat)
              ? FerrisHatVariant.fromWireName(
                  safeJsonString(
                    json[FerrisLogbookConstants.jsonKeyRewardCosmeticHat],
                  ),
                )
              : null,
      isClaimed: safeJsonBool(
        json[FerrisLogbookConstants.jsonKeyIsClaimed],
        false,
      ),
    );
  }
}

/// Helper extracting list of strings from dynamic map safely without exceptions.
List<String> _extractStringList(Map<String, Object?> map, String key) {
  final val = map[key];
  if (val is List) {
    return val.whereType<String>().toList(growable: false);
  }
  return const <String>[];
}

/// Derives live progress counter for [template] from [gameState] and [streakState].
int calculateAchievementProgress(
  LogbookAchievement template,
  FerrisGameState gameState, {
  DailyStreakState? streakState,
}) {
  return _calculateReefProgress(template.id, gameState) ??
      _calculateArcadeProgress(template.id, gameState) ??
      _calculatePocketRpgProgress(template.id, gameState) ??
      _calculateSanctuaryProgress(template.id, gameState, streakState) ??
      0;
}

int? _calculateReefProgress(String id, FerrisGameState gameState) {
  switch (id) {
    case FerrisLogbookConstants.idReefFirstTideRun:
      final runs = safeJsonInt(
        gameState.pocketRpgState[FerrisLogbookConstants.keyTideRunsCount],
        0,
      );
      final maxWeeks = safeJsonInt(
        gameState.pocketRpgState[FerrisLogbookConstants.keyTideRunsMaxWeeks],
        0,
      );
      return (runs > 0 || maxWeeks > 0) ? 1 : 0;

    case FerrisLogbookConstants.idReefSurviveWeeks:
      return safeJsonInt(
        gameState.pocketRpgState[FerrisLogbookConstants.keyTideRunsMaxWeeks],
        0,
      );

    case FerrisLogbookConstants.idReefPearlsDelivered:
      final delivered = safeJsonInt(
        gameState
            .pocketRpgState[FerrisLogbookConstants.keyTideRunsPearlsDelivered],
        0,
      );
      return math.max(delivered, gameState.totalTokensRefined);

    case FerrisLogbookConstants.idReefNodesPlaced:
      return safeJsonInt(
        gameState
            .pocketRpgState[FerrisLogbookConstants.keyReefNodesPlacedByPlayer],
        0,
      );

    case FerrisLogbookConstants.idReefResearchPerks:
      return gameState.researchLevels.values.where((lvl) => lvl > 0).length;

    case FerrisLogbookConstants.idReefShellsRefined:
      return gameState.totalTokensRefined;

    default:
      return null;
  }
}

int? _calculateArcadeProgress(String id, FerrisGameState gameState) {
  switch (id) {
    case FerrisLogbookConstants.idArcadeFirstCatch:
      final caught = safeJsonInt(
        gameState
            .pocketRpgState[FerrisLogbookConstants.keyArcadeTotalTokensCaught],
        0,
      );
      return (caught > 0 ||
              gameState.highScoreCatcher > 0 ||
              gameState.catcherScore > 0)
          ? 1
          : 0;

    case FerrisLogbookConstants.idArcade100Tokens:
    case FerrisLogbookConstants.idArcade500TotalTokens:
      return safeJsonInt(
        gameState
            .pocketRpgState[FerrisLogbookConstants.keyArcadeTotalTokensCaught],
        0,
      );

    case FerrisLogbookConstants.idArcade500Score:
      return gameState.highScoreCatcher;

    case FerrisLogbookConstants.idArcadeFeverMode:
      final fevers = safeJsonInt(
        gameState
            .pocketRpgState[FerrisLogbookConstants.keyArcadeFeverModesCount],
        0,
      );
      return fevers > 0
          ? fevers * 10
          : (gameState.catcherCombo >= 10 ? 10 : gameState.catcherCombo);

    case FerrisLogbookConstants.idArcade5Starfish:
      return safeJsonInt(
        gameState
            .pocketRpgState[FerrisLogbookConstants.keyArcadeStarfishCaught],
        0,
      );

    default:
      return null;
  }
}

int? _calculatePocketRpgProgress(String id, FerrisGameState gameState) {
  switch (id) {
    case FerrisLogbookConstants.idPocketFirstGym:
      final defeated = _extractStringList(
        gameState.pocketRpgState,
        FerrisLogbookConstants.keyDefeatedTrainerIds,
      );
      final gyms = safeJsonInt(
        gameState.pocketRpgState[FerrisLogbookConstants.keyGymsDefeated],
        0,
      );
      final hasFirstGym = gyms > 0 ||
          defeated.contains(FerrisLogbookConstants.firstGymTrainerId) ||
          defeated.any(
            (tId) => tId.startsWith(FerrisLogbookConstants.gymTrainerPrefix),
          );
      return hasFirstGym ? 1 : 0;

    case FerrisLogbookConstants.idPocketSiliconChampion:
      final defeated = _extractStringList(
        gameState.pocketRpgState,
        FerrisLogbookConstants.keyDefeatedTrainerIds,
      );
      return defeated.contains(FerrisLogbookConstants.championTrainerId)
          ? 1
          : 0;

    case FerrisLogbookConstants.idPocketRematchBoss:
      final defeated = _extractStringList(
        gameState.pocketRpgState,
        FerrisLogbookConstants.keyDefeatedTrainerIds,
      );
      return defeated
          .where(
            (tId) =>
                tId.startsWith(FerrisLogbookConstants.rematchTrainerPrefix),
          )
          .length;

    case FerrisLogbookConstants.idPocket6Species:
    case FerrisLogbookConstants.idPocket12Species:
      return _extractStringList(
        gameState.pocketRpgState,
        FerrisLogbookConstants.keyCaughtRoster,
      ).length;

    case FerrisLogbookConstants.idPocketShinyEncounter:
      final shiniesCaught = _extractStringList(
        gameState.pocketRpgState,
        FerrisLogbookConstants.keyShinyCaught,
      );
      final shinyEncounters = safeJsonInt(
        gameState.pocketRpgState[FerrisLogbookConstants.keyShinyEncounters],
        0,
      );
      final hasShinyBool = safeJsonBool(
        gameState.pocketRpgState[FerrisLogbookConstants.keyHasShiny],
        false,
      );
      return (shiniesCaught.isNotEmpty || shinyEncounters > 0 || hasShinyBool)
          ? 1
          : 0;

    default:
      return null;
  }
}

int? _calculateSanctuaryProgress(
  String id,
  FerrisGameState gameState,
  DailyStreakState? streakState,
) {
  switch (id) {
    case FerrisLogbookConstants.idSanctuaryFirstSnack:
      final snacks = safeJsonInt(
        gameState.pocketRpgState[FerrisLogbookConstants.keySanctuarySnacksFed],
        0,
      );
      return snacks > 0 ? 1 : 0;

    case FerrisLogbookConstants.idSanctuaryLevel5:
    case FerrisLogbookConstants.idSanctuaryLevel15:
      return gameState.level;

    case FerrisLogbookConstants.idSanctuary3DayStreak:
      return _resolveSanctuaryStreak(gameState, streakState);

    case FerrisLogbookConstants.idSanctuaryFirstCosmetic:
      final bool hasNonDefaultAccessoryEquipped =
          gameState.equippedCosmetics.accessory !=
                  FerrisAccessoryVariant.none &&
              gameState.equippedCosmetics.accessory !=
                  FerrisAccessoryVariant.classicChain;
      final bool hasExtraAccessoryUnlocked = gameState.unlockedAccessories.any(
        (FerrisAccessoryVariant acc) =>
            acc != FerrisAccessoryVariant.none &&
            acc != FerrisAccessoryVariant.classicChain,
      );
      final bool hasExtraShellUnlocked = gameState.unlockedShellColors.any(
        (FerrisShellColorVariant shell) =>
            shell != FerrisShellColorVariant.classicRust,
      );
      final bool hasEquipped =
          gameState.equippedCosmetics.hat != FerrisHatVariant.none ||
              gameState.equippedCosmetics.hair != FerrisHairVariant.none ||
              hasNonDefaultAccessoryEquipped ||
              gameState.equippedCosmetics.shellColor !=
                  FerrisShellColorVariant.classicRust ||
              gameState.unlockedHats.length > 1 ||
              gameState.unlockedHair.length > 1 ||
              hasExtraAccessoryUnlocked ||
              hasExtraShellUnlocked;
      return hasEquipped ? 1 : 0;

    case FerrisLogbookConstants.idSanctuary100Happiness:
      final maxHappy = safeJsonInt(
        gameState
            .pocketRpgState[FerrisLogbookConstants.keySanctuaryMaxHappiness],
        0,
      );
      final double safeHappy = gameState.happiness.isFinite
          ? gameState.happiness.clamp(0.0, 1.0)
          : 0.0;
      if (maxHappy >= 100 || safeHappy >= 0.999) return 100;
      return (safeHappy * 100).round();

    default:
      return null;
  }
}

int _resolveSanctuaryStreak(
  FerrisGameState gameState,
  DailyStreakState? streakState,
) {
  final int directStreak = streakState?.streakDays ?? 0;
  if (directStreak > 0) return directStreak;
  final dailyData = gameState
      .pocketRpgState[FerrisDailyQuestConstants.jsonKeyDailyQuestsData];
  if (dailyData is Map) {
    final s = dailyData[FerrisDailyQuestConstants.jsonKeyStreak];
    if (s is Map) {
      return safeJsonInt(s[FerrisLogbookConstants.jsonKeyStreakDays], 0);
    }
  }
  return 0;
}
