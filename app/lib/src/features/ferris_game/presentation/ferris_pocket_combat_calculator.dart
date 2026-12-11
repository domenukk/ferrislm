import 'dart:math' as math;
import 'package:flutter/material.dart';

import '../../../core/constants/pocket_battle_constants.dart';
import 'ferris_pocket_models.dart';

/// Pure calculation engine for Pocket Crabs RPG combat mechanics,
/// damage formulas, status condition ticks, and stat stage multipliers.
@immutable
abstract final class PocketCombatCalculator {
  const PocketCombatCalculator._();

  /// Calculates player combat damage against enemy creature with STAB, typing,
  /// overdrive multipliers, stat stages, elemental mastery, and defenses.
  static int calculatePlayerDamage({
    required MultiverseMove move,
    required MultiverseFerrisId attacker,
    required int attackerLevel,
    required int attackerStage,
    required MultiverseFerrisId defender,
    required int defenderLevel,
    required int defenderStage,
    required double permAtkBonus,
    required double battleAtkBuff,
    required Set<PocketSpecNodeId> unlockedSpecs,
    required int playerAtkStage,
    required int enemyDefStage,
    required PocketStatusCondition? playerStatus,
    required bool enemyMutexGuarded,
    required double happyMoodBonus,
    required double overdriveCharge,
    required int masteryRank,
    bool hasThermalHeatsink = false,
  }) {
    if (move.category == MoveCategory.support && move.power == 0) {
      return 0;
    }

    final double typeMult = move.type.effectivenessAgainst(defender.type);
    final double stabMult = move.type == attacker.type ? 1.25 : 1.0;
    final bool isSpecialMove = move.category == MoveCategory.special;
    final bool isOverdriveHit = overdriveCharge >= 0.99;
    final double odMult =
        isOverdriveHit ? PocketBattleConstants.overdriveDamageMultiplier : 1.0;
    final double strikerSpec =
        unlockedSpecs.contains(PocketSpecNodeId.strikerFlashCrit)
            ? PocketBattleConstants.strikerSpecCritBonus
            : 0.0;
    final double ultAwakenBonus = (isSpecialMove &&
            (attackerStage >= 3 ||
                unlockedSpecs.contains(PocketSpecNodeId.strikerUltimateAwaken)))
        ? PocketBattleConstants.ultAwakenBonus
        : 1.0;
    final double heatsinkTypeMult = hasThermalHeatsink &&
            (move.type == MultiverseSpecialtyType.cryoZeroCost ||
                move.type == MultiverseSpecialtyType.quantumSimd)
        ? PocketBattleConstants.thermalHeatsinkTypeBoost
        : 1.0;

    final double playerAtkStageMult =
        PocketStatStages.multiplierFor(playerAtkStage);
    final double enemyDefStageMult =
        PocketStatStages.multiplierFor(enemyDefStage);
    final double burnPenalty =
        (!isSpecialMove && playerStatus == PocketStatusCondition.thermal)
            ? (1.0 - PocketStatusCondition.burnPhysicalAtkPenalty)
            : 1.0;
    final double foeParryMult = enemyMutexGuarded
        ? PocketBattleStateRegistry.mutexGuardDamageFactor
        : 1.0;

    final int offenseStat = isSpecialMove
        ? attacker.spcAt(attackerLevel, attackerStage)
        : attacker.atkAt(attackerLevel, attackerStage);
    final int enemyDefenseStat = isSpecialMove
        ? defender.spcAt(defenderLevel, defenderStage)
        : defender.defAt(defenderLevel, defenderStage);

    final double masteryMultiplier = 1.0 +
        (masteryRank *
            (PocketBattleConstants.elementalMasteryBonusPctPerRank / 100.0));

    return math.max(
      PocketBattleConstants.minAttackDamage.round(),
      ((((move.power + offenseStat * PocketBattleConstants.baseAttackScalar) *
                  (1.0 + permAtkBonus + battleAtkBuff + strikerSpec) *
                  playerAtkStageMult *
                  burnPenalty *
                  foeParryMult *
                  ultAwakenBonus *
                  heatsinkTypeMult *
                  happyMoodBonus *
                  stabMult *
                  typeMult *
                  masteryMultiplier *
                  odMult) -
              (enemyDefenseStat *
                  enemyDefStageMult *
                  PocketBattleConstants.baseDefenseScalar))
          .round()),
    );
  }

  /// Calculates enemy incoming damage against player defender.
  static int calculateEnemyDamage({
    required MultiverseMove enemyMove,
    required MultiverseFerrisId enemySpecies,
    required int enemyLevel,
    required int enemyEvolutionStage,
    required MultiverseFerrisId defender,
    required int defenderLevel,
    required int defenderStage,
    required double permDefBonus,
    required Set<PocketSpecNodeId> unlockedSpecs,
    required int enemyAtkStage,
    required int playerDefStage,
    required PocketStatusCondition? enemyStatus,
    required bool playerMutexGuarded,
    int masteryRank = 0,
    double enemyBattleAtkBuff = 0.0,
  }) {
    if (enemyMove.category == MoveCategory.support && enemyMove.power == 0) {
      return 0;
    }

    final bool isEnemySpc = enemyMove.category == MoveCategory.special;
    final int enemyOffense = isEnemySpc
        ? enemySpecies.spcAt(enemyLevel, enemyEvolutionStage)
        : enemySpecies.atkAt(enemyLevel, enemyEvolutionStage);
    final int playerDef = isEnemySpc
        ? defender.spcAt(defenderLevel, defenderStage)
        : defender.defAt(defenderLevel, defenderStage);
    final double aegisDef =
        unlockedSpecs.contains(PocketSpecNodeId.aegisCarapace) ? 0.25 : 0.0;
    final double masteryDefMult = 1.0 +
        (masteryRank.clamp(0, PocketBattleConstants.maxElementalMasteryRank) *
            (PocketBattleConstants.elementalMasteryBonusPctPerRank / 100.0));
    final double enemyAtkStageMult =
        PocketStatStages.multiplierFor(enemyAtkStage);
    final double playerDefStageMult =
        PocketStatStages.multiplierFor(playerDefStage);
    final double enemyBurnPenalty =
        (!isEnemySpc && enemyStatus == PocketStatusCondition.thermal)
            ? (1.0 - PocketStatusCondition.burnPhysicalAtkPenalty)
            : 1.0;
    final double enemyTypeMult =
        enemyMove.type.effectivenessAgainst(defender.type);
    final double safeEnemyBuff = enemyBattleAtkBuff.isFinite
        ? enemyBattleAtkBuff.clamp(0.0, PocketBattleConstants.atkBuffCap)
        : 0.0;

    final int rawEnemyDmg = (((math.max(PocketBattleConstants.enemyBaseDmgClamp,
                            enemyMove.power.toDouble()) +
                        enemyOffense *
                            PocketBattleConstants.enemyOffenseScalar) *
                    (1.0 + safeEnemyBuff) *
                    enemyTypeMult *
                    enemyAtkStageMult *
                    enemyBurnPenalty) /
                ((1.0 + permDefBonus + aegisDef) *
                    playerDefStageMult *
                    masteryDefMult) -
            (playerDef * PocketBattleConstants.enemyDefenseReductionScalar))
        .round();

    int enemyDmg = math.max(PocketBattleConstants.minEnemyDamage, rawEnemyDmg);

    if (playerMutexGuarded) {
      enemyDmg = math.max(
          1,
          (enemyDmg * PocketBattleStateRegistry.mutexGuardDamageFactor)
              .round());
    }

    return enemyDmg;
  }

  /// Calculates turn-start GPU overheat burn damage.
  static int calculateBurnDamage(
    int maxHp, {
    bool hasThermalHeatsink = false,
  }) {
    final double heatsinkFactor = hasThermalHeatsink
        ? PocketBattleConstants.thermalHeatsinkBurnFactor
        : 1.0;
    return math.max(
      1,
      (maxHp * PocketStatusCondition.burnTurnDamageFraction * heatsinkFactor)
          .round(),
    );
  }

  /// Calculates panic confusion self-inflicted damage.
  static int calculateConfusionSelfDamage(int attackStat) {
    return math.max(
      PocketBattleConstants.minConfusionSelfDamage,
      (attackStat * PocketBattleConstants.confusionSelfDamageScalar).round(),
    );
  }

  /// Calculates eBPF tracepoint entry hazard damage when switching.
  static int calculateTracepointHazardDamage(int maxHp) {
    return math.max(
      1,
      (maxHp * PocketBattleStateRegistry.tracepointDamageFraction).round(),
    );
  }

  /// Calculates Mutex Guard heal amount.
  static int calculateMutexGuardHeal(int maxHp, int healPercent) {
    return (maxHp * (healPercent > 0 ? healPercent : 20) / 100.0).round();
  }

  /// Calculates overdrive charge increment after a player move.
  static double calculateOverdriveStep({
    required bool isStrikerCrit,
    required double typeMult,
  }) {
    return (isStrikerCrit
            ? PocketBattleConstants.strikerOverdriveStep
            : PocketBattleConstants.baseOverdriveStep) +
        (typeMult > PocketBattleConstants.superEffectiveThreshold
            ? PocketBattleConstants.superEffectiveOverdriveBonus
            : 0.0);
  }

  /// Calculates overdrive 18% HP restoration upon crit activation.
  static int calculateOverdriveHpRestoration(int maxHp) {
    return (maxHp * PocketBattleConstants.overdriveHpRestorationFraction)
        .round();
  }

  /// Calculates move recovery HP plus optional Aegis Carapace regeneration.
  static int calculateHealedHp({
    required int maxHp,
    required int healPercent,
    required bool hasAegisCarapace,
  }) {
    final int aegisRegenPct = hasAegisCarapace ? 10 : 0;
    if (healPercent + aegisRegenPct <= 0) {
      return 0;
    }
    return (maxHp * (healPercent + aegisRegenPct) / 100.0).round();
  }

  /// Calculates XP earned from defeating an enemy creature.
  ///
  /// When [includeLateGameScaling] is `true`, yields above `160` follow a smooth
  /// square-root soft cap up to [PocketBattleConstants.maxLateGameXpEarned] so
  /// late-game Gym / Top-4 / Rematch bosses scale cleanly instead of flat-lining.
  static int calculateXpEarned({
    required int baseXpYield,
    required int enemyLevel,
    bool includeLateGameScaling = false,
  }) {
    final int raw = (baseXpYield * enemyLevel) ~/ 2;
    if (!includeLateGameScaling ||
        raw <= PocketBattleConstants.baseMaxXpEarned) {
      return raw.clamp(
        PocketBattleConstants.minXpEarned,
        PocketBattleConstants.baseMaxXpEarned,
      );
    }
    final int excess = raw - PocketBattleConstants.baseMaxXpEarned;
    final int smoothScaled = PocketBattleConstants.baseMaxXpEarned +
        (math.sqrt(excess) * PocketBattleConstants.lateGameXpSoftCapScale)
            .round();
    return smoothScaled.clamp(
      PocketBattleConstants.baseMaxXpEarned,
      PocketBattleConstants.maxLateGameXpEarned,
    );
  }
}
