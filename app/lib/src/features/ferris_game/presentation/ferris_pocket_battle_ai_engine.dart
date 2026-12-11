import 'package:flutter/material.dart';

import '../../../core/constants/pocket_battle_constants.dart';
import 'ferris_pocket_models.dart';

/// Tactical swap outcome computed by the Gym Master / Top 4 AI engine.
@immutable
class PocketAiSwapDecision {
  final int swapIndex;
  final MultiverseFerrisId swappedCrab;

  const PocketAiSwapDecision({
    required this.swapIndex,
    required this.swappedCrab,
  });
}

/// Tactical AI decision engine for Rival Gym Masters and The Top 4 Silicon Pantheon.
/// Handles weakness evaluation, tactical roster swapping, emergency defense timing,
/// status infliction priority, and super-effective move selection.
@immutable
abstract final class PocketBattleAiEngine {
  const PocketBattleAiEngine._();

  /// Evaluates type weakness disadvantage and selects the best alternative roster member to swap to.
  static PocketAiSwapDecision? evaluateTacticalSwap({
    required MultiverseFerrisId defender,
    required MultiverseFerrisId enemySpecies,
    required int enemyHp,
    required int enemyMaxHp,
    required RivalTrainerSpec trainer,
    required List<int> trainerPartyHp,
    required int trainerCrabIndex,
    required bool aiHasSwitchedThisBattle,
    required int lastAiSwapTurn,
    int? battleTurnCount,
    int stepCount = 0,
  }) {
    final int turnIndex = battleTurnCount ?? stepCount;
    final double playerAdv =
        defender.type.effectivenessAgainst(enemySpecies.type);
    final double enemyAdv =
        enemySpecies.type.effectivenessAgainst(defender.type);
    final bool severeDisadvantage =
        playerAdv >= PocketBattleConstants.aiSevereDisadvantageThreshold ||
            enemyAdv <= PocketBattleConstants.notVeryEffectiveThreshold;

    if (!severeDisadvantage ||
        enemyHp <= (enemyMaxHp * PocketBattleConstants.aiSwapHpThreshold) ||
        trainerCrabIndex + 1 >= trainer.roster.length ||
        aiHasSwitchedThisBattle ||
        lastAiSwapTurn == turnIndex) {
      return null;
    }

    int bestSwapIdx = -1;
    for (int i = 0; i < trainer.roster.length; i++) {
      if (i != trainerCrabIndex &&
          (trainerPartyHp.isEmpty || trainerPartyHp[i] > 0)) {
        final MultiverseFerrisId cand = trainer.roster[i];
        if (cand.type.effectivenessAgainst(defender.type) >= 1.0) {
          bestSwapIdx = i;
          break;
        }
      }
    }

    if (bestSwapIdx >= 0) {
      return PocketAiSwapDecision(
        swapIndex: bestSwapIdx,
        swappedCrab: trainer.roster[bestSwapIdx],
      );
    }
    return null;
  }

  /// Selects the smartest move from the available move pool based on combat state
  /// and an incrementing per-battle turn counter so enemies vary moves naturally.
  static MultiverseMove selectAiMove({
    required List<MultiverseMove> enemyPool,
    required MultiverseFerrisId defender,
    required int enemyHp,
    required int enemyMaxHp,
    required double overdriveCharge,
    required double battleAtkBuff,
    required int playerAtkStage,
    required PocketStatusCondition? playerStatus,
    int? battleTurnCount,
    int stepCount = 0,
    required bool isWildEncounter,
    String? lastEnemyMoveName,
    bool playerTracepointHazard = false,
  }) {
    if (enemyPool.isEmpty) {
      return const MultiverseMove(
        name: 'STRUGGLE',
        power: 40,
        effectTag: 'PHYSICAL',
      );
    }

    final int turnIndex = battleTurnCount ?? stepCount;
    final double safeMaxHp = enemyMaxHp > 0 ? enemyMaxHp.toDouble() : 1.0;
    final double hpRatio = (enemyHp / safeMaxHp).clamp(0.0, 1.0);

    if (isWildEncounter) {
      int pickIdx = (turnIndex + enemyHp) % enemyPool.length;
      if (pickIdx < 0) pickIdx += enemyPool.length;
      if (enemyPool.length > 1 &&
          lastEnemyMoveName != null &&
          enemyPool[pickIdx].name == lastEnemyMoveName) {
        pickIdx = (pickIdx + 1) % enemyPool.length;
      }
      return enemyPool[pickIdx];
    }

    final bool emergencyDefense = overdriveCharge >= 0.99 ||
        hpRatio <= PocketBattleConstants.tonicEmergencyHpThreshold;
    final bool playerIsBuffed =
        battleAtkBuff > 0.15 || playerAtkStage > 0 || overdriveCharge >= 0.99;

    MultiverseMove bestMove = enemyPool.first;
    double bestScore = double.negativeInfinity;

    for (int i = 0; i < enemyPool.length; i++) {
      final MultiverseMove candidate = enemyPool[i];
      final bool isRepeated =
          lastEnemyMoveName != null && candidate.name == lastEnemyMoveName;
      double score = _scoreCandidateMove(
        candidate: candidate,
        defender: defender,
        hpRatio: hpRatio,
        emergencyDefense: emergencyDefense,
        playerIsBuffed: playerIsBuffed,
        playerStatus: playerStatus,
        playerTracepointHazard: playerTracepointHazard,
        isRepeated: isRepeated,
        poolLength: enemyPool.length,
      );
      // Deterministic per-turn rotation tie-breaker so comparable moves vary across turns.
      score += ((i + turnIndex) % enemyPool.length) *
          PocketBattleConstants.aiTurnRotationWeight;
      if (score > bestScore) {
        bestScore = score;
        bestMove = candidate;
      }
    }

    return bestMove;
  }

  static double _scoreCandidateMove({
    required MultiverseMove candidate,
    required MultiverseFerrisId defender,
    required double hpRatio,
    required bool emergencyDefense,
    required bool playerIsBuffed,
    required PocketStatusCondition? playerStatus,
    required bool playerTracepointHazard,
    required bool isRepeated,
    required int poolLength,
  }) {
    final bool isSupport = candidate.category == MoveCategory.support;
    final double typeMult = candidate.type.effectivenessAgainst(defender.type);
    double score = isSupport ? 0.0 : (candidate.power * typeMult);

    if (candidate.isMutexGuard) {
      score += emergencyDefense
          ? PocketBattleConstants.aiEmergencyMutexScore
          : (hpRatio < PocketBattleConstants.aiEmergencyHealHpFraction
              ? PocketBattleConstants.aiSetupBuffScore
              : -PocketBattleConstants.aiHighHpHealPenalty);
    } else if (candidate.healPercent > 0) {
      if (emergencyDefense && hpRatio < 0.99) {
        score += PocketBattleConstants.aiEmergencyHealScore;
      } else if (hpRatio < PocketBattleConstants.aiEmergencyHealHpFraction) {
        score += PocketBattleConstants.aiMidHpHealScore;
      } else if (hpRatio >= PocketBattleConstants.aiHighHpSkipHealFraction) {
        score -= PocketBattleConstants.aiHighHpHealPenalty;
      }
    }

    if (candidate.atkBuff > 0 ||
        candidate.atkStageDelta > 0 ||
        candidate.defStageDelta > 0) {
      if (emergencyDefense && candidate.defStageDelta > 0) {
        score += PocketBattleConstants.aiEmergencyHealScore;
      } else if (hpRatio > PocketBattleConstants.tonicEmergencyHpThreshold) {
        score += PocketBattleConstants.aiSetupBuffScore;
      }
    }

    if (candidate.statusEffect != null && playerStatus == null) {
      score += playerIsBuffed
          ? PocketBattleConstants.aiBuffedPlayerStatusScore
          : PocketBattleConstants.aiBaseStatusScore;
    }

    if (candidate.setsTracepoint && !playerTracepointHazard) {
      score += PocketBattleConstants.aiTracepointHazardScore;
    }

    if (isRepeated && poolLength > 1) {
      score -= (candidate.isMutexGuard || isSupport)
          ? PocketBattleConstants.aiEmergencyRepeatPenalty
          : PocketBattleConstants.aiRepeatMovePenalty;
    }

    return score;
  }
}
