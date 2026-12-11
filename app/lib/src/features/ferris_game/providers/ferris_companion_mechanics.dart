import 'dart:math' as math;

import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import '../models/ferris_level_rewards.dart';

/// Declares the origin of XP delta grants. Per L156.C.3, XP is only awarded
/// from Tide Run results, Arcade Catcher runs, Pocket trainer wins, and
/// daily care actions (up to the daily cap).
enum FerrisXpSource {
  runResult,
  arcadeRun,
  trainerWin,
  dailyCare,
  unspecified;

  /// Whether this source is legitimate for granting Companion XP.
  bool get awardsCompanionXp => switch (this) {
        FerrisXpSource.runResult ||
        FerrisXpSource.arcadeRun ||
        FerrisXpSource.trainerWin ||
        FerrisXpSource.dailyCare =>
          true,
        FerrisXpSource.unspecified => false,
      };

  /// Whether this source is eligible for granting Companion XP per L156.C.3.
  bool get isEligible => awardsCompanionXp;
}

/// Pure state-transition helpers for Ferris Companion care,
/// Reef current drag-connection, and reward/level-up math.
abstract final class FerrisCompanionMechanics {
  /// Whether the companion has sufficient care stamina to perform [action].
  /// Power nap can always be performed regardless of current energy.
  static bool canPerformCareAction(
    FerrisGameState state,
    FerrisCompanionAction action,
  ) {
    if (action == FerrisCompanionAction.powerNap) {
      return true;
    }
    return state.energy >= action.energyCost;
  }

  /// Computes the pose, stat deltas, and overclock bonus for a companion care action.
  static ({
    FerrisCompanionPose nextPose,
    int nextPetCount,
    Set<FerrisShellColorVariant> nextUnlockedColors,
    FerrisCosmeticLoadout nextLoadout,
    double effectiveEnergyDelta,
    double effectiveHappinessDelta,
    int effectiveXp,
    int nextOverclockTicks,
  }) evaluateCompanionAction(
    FerrisGameState state,
    FerrisCompanionAction action,
  ) {
    final FerrisCompanionPose nextPose =
        state.equippedCosmetics.activePose == FerrisCompanionPose.still
            ? FerrisCompanionPose.still
            : switch (action) {
                FerrisCompanionAction.petHead => FerrisCompanionPose.cuddle,
                FerrisCompanionAction.feedRustTreat =>
                  FerrisCompanionPose.feast,
                FerrisCompanionAction.powerNap => FerrisCompanionPose.nap,
                FerrisCompanionAction.crabRaveParty => FerrisCompanionPose.rave,
                FerrisCompanionAction.supernovaHarmony =>
                  FerrisCompanionPose.zoomies,
              };

    final int nextPetCount = state.petInteractionsCount + 1;
    final Set<FerrisShellColorVariant> nextColors =
        Set<FerrisShellColorVariant>.from(state.unlockedShellColors)
          ..addAll(
            FerrisShellColorVariant.values.where(
              (c) => c.petUnlockThreshold <= nextPetCount,
            ),
          );

    final FerrisCosmeticLoadout nextLoadout =
        state.equippedCosmetics.copyWith(activePose: nextPose);

    final int baseOverclock = action == FerrisCompanionAction.supernovaHarmony
        ? FerrisGameConstants.supernovaOverclockTicks
        : 0;
    final int nextOverclock = state.overclockTicksRemaining + baseOverclock;

    return (
      nextPose: nextPose,
      nextPetCount: nextPetCount,
      nextUnlockedColors: nextColors,
      nextLoadout: nextLoadout,
      effectiveEnergyDelta: action.energyDelta,
      effectiveHappinessDelta: action.happinessDelta,
      effectiveXp: action.xpReward,
      nextOverclockTicks: nextOverclock,
    );
  }

  /// Connects adjacent tiles `(fromCol, fromRow) -> (toCol, toRow)` with a Reef Current.
  static FerrisGameState? connectAdjacentMetroTiles(
    FerrisGameState state, {
    required int fromCol,
    required int fromRow,
    required int toCol,
    required int toRow,
  }) {
    if (fromCol < 0 ||
        fromCol >= FerrisGameConstants.gridCols ||
        fromRow < 0 ||
        fromRow >= FerrisGameConstants.gridRows ||
        toCol < 0 ||
        toCol >= FerrisGameConstants.gridCols ||
        toRow < 0 ||
        toRow >= FerrisGameConstants.gridRows) {
      return null;
    }
    final GridDirection linkDir =
        switch (((toCol - fromCol).sign, (toRow - fromRow).sign)) {
      (1, 0) => GridDirection.east,
      (-1, 0) => GridDirection.west,
      (0, 1) => GridDirection.south,
      _ => GridDirection.north,
    };

    final List<ReefTile> updated =
        List<ReefTile>.from(ensureFullReefGrid(state.gridTiles));
    final int fromIdx = fromRow * FerrisGameConstants.gridCols + fromCol;
    final int toIdx = toRow * FerrisGameConstants.gridCols + toCol;
    if (fromIdx < 0 ||
        fromIdx >= updated.length ||
        toIdx < 0 ||
        toIdx >= updated.length) {
      return null;
    }

    final ReefTile fromTile = updated[fromIdx];
    int tokenCost = 0;

    if (fromTile.kind == ReefNodeKind.empty) {
      final int pipeCost = ReefNodeKind.conveyor.tokenCost;
      if (state.computeTokens >= pipeCost) {
        updated[fromIdx] = ReefTile(
          col: fromCol,
          row: fromRow,
          kind: ReefNodeKind.conveyor,
          direction: linkDir,
          level: 1,
        );
        tokenCost += pipeCost;
      }
    } else if (fromTile.kind != ReefNodeKind.coreNest) {
      updated[fromIdx] = fromTile.copyWith(direction: linkDir);
    }

    final ReefTile toTile = updated[toIdx];
    if (toTile.kind == ReefNodeKind.empty) {
      final int pipeCost = ReefNodeKind.conveyor.tokenCost;
      if (state.computeTokens - tokenCost >= pipeCost) {
        final int nextCol = toCol + linkDir.dx;
        final int nextRow = toRow + linkDir.dy;
        final bool outOfBounds = nextCol < 0 ||
            nextCol >= FerrisGameConstants.gridCols ||
            nextRow < 0 ||
            nextRow >= FerrisGameConstants.gridRows;
        final GridDirection nextAim;
        if (toCol == FerrisGameConstants.coreNestCol && toRow > 0) {
          nextAim = GridDirection.north;
        } else if (toRow == FerrisGameConstants.coreNestRow &&
            toCol < FerrisGameConstants.coreNestCol &&
            linkDir == GridDirection.north) {
          nextAim = GridDirection.east;
        } else if (outOfBounds) {
          nextAim = toCol < FerrisGameConstants.coreNestCol
              ? GridDirection.east
              : GridDirection.north;
        } else {
          nextAim = linkDir;
        }
        updated[toIdx] = ReefTile(
          col: toCol,
          row: toRow,
          kind: ReefNodeKind.conveyor,
          direction: nextAim,
          level: 1,
        );
        tokenCost += pipeCost;
      }
    }

    return state.copyWith(
      gridTiles: updated,
      selectedBuildDirection: linkDir,
      computeTokens: (state.computeTokens - tokenCost)
          .clamp(0, FerrisGameConstants.maxAccountTokens),
      statusTickerMessage:
          'Connected Current ($fromCol,$fromRow) ${linkDir.arrowSymbol} ($toCol,$toRow)!',
    );
  }

  static bool _isEligibleXpSource({
    FerrisXpSource? source,
  }) {
    return source != null && source.isEligible;
  }

  /// Applies reward deltas, XP level-up thresholds, overflow-to-Sparks conversion,
  /// and milestone rewards up to [FerrisGameConstants.maxLevel] (30).
  static ({
    FerrisGameState nextState,
    bool leveledUp,
    List<FerrisLevelReward> earnedRewards,
    int overflowSparks,
  }) applyRewardDeltas(
    FerrisGameState state, {
    int tokensDelta = 0,
    int sparksDelta = 0,
    int xpDelta = 0,
    FerrisXpSource? xpSource,
    double happinessDelta = 0.0,
    double energyDelta = 0.0,
    double resonanceDelta = 0.0,
    int? overclockTicks,
    int? simulationTickOverride,
    List<ReefTile>? gridTilesOverride,
    List<PacketEntity>? packetsOverride,
    int totalTokensRefinedDelta = 0,
    int totalBugsZappedDelta = 0,
    List<FallingArcadeItem>? fallingItemsOverride,
    int? catcherScoreOverride,
    int? catcherComboOverride,
    int? highScoreCatcherOverride,
    String? statusMessage,
  }) {
    final bool isEligibleXp = _isEligibleXpSource(
      source: xpSource,
    );
    final int eligibleXpDelta = isEligibleXp ? math.max(0, xpDelta) : 0;

    int nextLevel = state.level.clamp(1, FerrisGameConstants.maxLevel);
    int nextXp = math.max(0, state.xp + eligibleXpDelta);
    bool leveledUp = false;
    int overflowSparks = 0;

    while (nextLevel < FerrisGameConstants.maxLevel) {
      final int threshold = FerrisGameConstants.baseXpPerLevel +
          (nextLevel - 1) * FerrisGameConstants.xpGrowthPerLevel;
      if (nextXp >= threshold) {
        nextXp -= threshold;
        nextLevel += 1;
        leveledUp = true;
      } else {
        break;
      }
    }

    if (nextLevel >= FerrisGameConstants.maxLevel) {
      nextLevel = FerrisGameConstants.maxLevel;
      if (nextXp > 0) {
        overflowSparks = nextXp ~/ FerrisGameConstants.xpPerOverflowSpark;
        nextXp = nextXp % FerrisGameConstants.xpPerOverflowSpark;
      }
    }

    final int effectiveSparksDelta = sparksDelta + overflowSparks;
    final List<FerrisLevelReward> earnedRewards = leveledUp
        ? FerrisLevelRewards.rewardsForLevelUp(
            previousLevel: state.level,
            newLevel: nextLevel,
          )
        : const <FerrisLevelReward>[];

    final String effectiveStatusMessage;
    if (leveledUp) {
      final String rewardDetail = earnedRewards.isNotEmpty
          ? ' Unlocked: ${earnedRewards.last.title}!'
          : '';
      final String sparkDetail = overflowSparks > 0
          ? ' (+$overflowSparks Sparks from overflow XP)'
          : '';
      effectiveStatusMessage = nextLevel >= FerrisGameConstants.maxLevel
          ? 'LEVEL UP! Ferris reached Max Level ${FerrisGameConstants.maxLevel}!$rewardDetail$sparkDetail'
          : 'LEVEL UP! Ferris reached Level $nextLevel!$rewardDetail';
    } else if (overflowSparks > 0) {
      effectiveStatusMessage =
          'Max Level reached! Converted XP to +$overflowSparks Sparks.';
    } else {
      effectiveStatusMessage = statusMessage ?? state.statusTickerMessage;
    }

    final FerrisGameState nextState = state.copyWith(
      level: nextLevel,
      xp: nextXp,
      computeTokens: (state.computeTokens + tokensDelta)
          .clamp(0, FerrisGameConstants.maxAccountTokens),
      goldenSparks: (state.goldenSparks + effectiveSparksDelta)
          .clamp(0, FerrisGameConstants.maxAccountSparks),
      happiness: (state.happiness + happinessDelta).clamp(
        FerrisGameConstants.minVitalStat,
        FerrisGameConstants.maxVitalStat,
      ),
      energy: (state.energy + energyDelta).clamp(
        FerrisGameConstants.minEnergyVitalStat,
        FerrisGameConstants.maxVitalStat,
      ),
      resonance: (state.resonance + resonanceDelta).clamp(
        FerrisGameConstants.minVitalStat,
        FerrisGameConstants.maxVitalStat,
      ),
      unlockedHats: <FerrisHatVariant>{
        ...state.unlockedHats,
        ...FerrisHatVariant.values.where((h) => h.unlockLevel <= nextLevel),
      },
      unlockedHair: <FerrisHairVariant>{
        ...state.unlockedHair,
        ...FerrisHairVariant.values.where((h) => h.unlockLevel <= nextLevel),
      },
      unlockedAccessories: <FerrisAccessoryVariant>{
        ...state.unlockedAccessories,
        ...FerrisAccessoryVariant.values
            .where((a) => a.unlockLevel <= nextLevel),
      },
      unlockedShellColors: <FerrisShellColorVariant>{
        ...state.unlockedShellColors,
        ...FerrisShellColorVariant.values
            .where((c) => c.unlockLevel <= nextLevel),
      },
      overclockTicksRemaining: overclockTicks ?? state.overclockTicksRemaining,
      simulationTick: simulationTickOverride ?? state.simulationTick,
      gridTiles: gridTilesOverride ?? state.gridTiles,
      packets: packetsOverride ?? state.packets,
      totalTokensRefined: state.totalTokensRefined + totalTokensRefinedDelta,
      totalBugsZapped: state.totalBugsZapped + totalBugsZappedDelta,
      fallingItems: fallingItemsOverride ?? state.fallingItems,
      catcherScore: catcherScoreOverride ?? state.catcherScore,
      catcherCombo: catcherComboOverride ?? state.catcherCombo,
      highScoreCatcher: highScoreCatcherOverride ?? state.highScoreCatcher,
      statusTickerMessage: effectiveStatusMessage,
    );
    return (
      nextState: nextState,
      leveledUp: leveledUp,
      earnedRewards: earnedRewards,
      overflowSparks: overflowSparks,
    );
  }

  /// Calculates elapsed wall-clock time since [FerrisGameState.lastActiveEpochMs]
  /// and applies passive energy stamina regeneration (+0.05/min up to 1.0) and
  /// gentle happiness decay (-0.02/10min down to floor 0.10).
  static FerrisGameState applyWallClockVitals(
    FerrisGameState state, {
    int? nowEpochMs,
  }) =>
      state.applyWallClockVitals(nowEpochMs: nowEpochMs);
}
