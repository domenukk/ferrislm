import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_battle_ai_engine.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_combat_calculator.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_models.dart';

void main() {
  group('PocketCombatCalculator Unit Tests', () {
    const MultiverseFerrisId attacker = MultiverseFerrisId.primeFerris;
    const MultiverseFerrisId defender = MultiverseFerrisId.mechaFerris;

    test('Support moves with 0 power deal 0 damage', () {
      const MultiverseMove supportMove = MultiverseMove(
        name: 'MUTEX RECOVER',
        power: 0,
        category: MoveCategory.support,
        effectTag: 'SUPPORT',
        healPercent: 25,
      );

      final int dmg = PocketCombatCalculator.calculatePlayerDamage(
        move: supportMove,
        attacker: attacker,
        attackerLevel: 10,
        attackerStage: 1,
        defender: defender,
        defenderLevel: 10,
        defenderStage: 1,
        permAtkBonus: 0.0,
        battleAtkBuff: 0.0,
        unlockedSpecs: <PocketSpecNodeId>{},
        playerAtkStage: 0,
        enemyDefStage: 0,
        playerStatus: null,
        enemyMutexGuarded: false,
        happyMoodBonus: 1.0,
        overdriveCharge: 0.0,
        masteryRank: 0,
      );

      expect(dmg, equals(0));
    });

    test('STAB and Overdrive multipliers significantly boost damage output',
        () {
      // Normal physical strike matching attacker type (RUST)
      const MultiverseMove rustClaw = MultiverseMove(
        name: 'RUST CLAW',
        type: MultiverseSpecialtyType.rustCore,
        category: MoveCategory.physical,
        power: 50,
        effectTag: 'PHYSICAL',
      );

      final int baseDmg = PocketCombatCalculator.calculatePlayerDamage(
        move: rustClaw,
        attacker: attacker,
        attackerLevel: 15,
        attackerStage: 1,
        defender: defender,
        defenderLevel: 15,
        defenderStage: 1,
        permAtkBonus: 0.0,
        battleAtkBuff: 0.0,
        unlockedSpecs: <PocketSpecNodeId>{},
        playerAtkStage: 0,
        enemyDefStage: 0,
        playerStatus: null,
        enemyMutexGuarded: false,
        happyMoodBonus: 1.0,
        overdriveCharge: 0.0,
        masteryRank: 0,
      );

      final int overdriveDmg = PocketCombatCalculator.calculatePlayerDamage(
        move: rustClaw,
        attacker: attacker,
        attackerLevel: 15,
        attackerStage: 1,
        defender: defender,
        defenderLevel: 15,
        defenderStage: 1,
        permAtkBonus: 0.0,
        battleAtkBuff: 0.0,
        unlockedSpecs: <PocketSpecNodeId>{},
        playerAtkStage: 0,
        enemyDefStage: 0,
        playerStatus: null,
        enemyMutexGuarded: false,
        happyMoodBonus: 1.0,
        overdriveCharge: 1.0,
        masteryRank: 0,
      );

      expect(overdriveDmg, greaterThan(baseDmg));
      expect(overdriveDmg, greaterThanOrEqualTo((baseDmg * 1.5).round()));
    });

    test('Enemy Mutex Guard parry stance halves player damage', () {
      const MultiverseMove attackMove = MultiverseMove(
        name: 'TENSOR SLAM',
        type: MultiverseSpecialtyType.rustCore,
        category: MoveCategory.physical,
        power: 60,
        effectTag: 'PHYSICAL',
      );

      final int unparriedDmg = PocketCombatCalculator.calculatePlayerDamage(
        move: attackMove,
        attacker: attacker,
        attackerLevel: 20,
        attackerStage: 2,
        defender: defender,
        defenderLevel: 20,
        defenderStage: 2,
        permAtkBonus: 0.0,
        battleAtkBuff: 0.0,
        unlockedSpecs: <PocketSpecNodeId>{},
        playerAtkStage: 0,
        enemyDefStage: 0,
        playerStatus: null,
        enemyMutexGuarded: false,
        happyMoodBonus: 1.0,
        overdriveCharge: 0.0,
        masteryRank: 0,
      );

      final int parriedDmg = PocketCombatCalculator.calculatePlayerDamage(
        move: attackMove,
        attacker: attacker,
        attackerLevel: 20,
        attackerStage: 2,
        defender: defender,
        defenderLevel: 20,
        defenderStage: 2,
        permAtkBonus: 0.0,
        battleAtkBuff: 0.0,
        unlockedSpecs: <PocketSpecNodeId>{},
        playerAtkStage: 0,
        enemyDefStage: 0,
        playerStatus: null,
        enemyMutexGuarded: true,
        happyMoodBonus: 1.0,
        overdriveCharge: 0.0,
        masteryRank: 0,
      );

      expect(parriedDmg, lessThan(unparriedDmg));
      expect(parriedDmg, lessThanOrEqualTo((unparriedDmg * 0.6).round()));
    });

    test('Status ticks and hazard calculations enforce exact formulas', () {
      const int maxHp = 100;
      expect(PocketCombatCalculator.calculateBurnDamage(maxHp), equals(10));
      expect(PocketCombatCalculator.calculateTracepointHazardDamage(maxHp),
          equals(15));
      expect(
          PocketCombatCalculator.calculateConfusionSelfDamage(50), equals(19));
      expect(PocketCombatCalculator.calculateMutexGuardHeal(maxHp, 20),
          equals(20));
      expect(PocketCombatCalculator.calculateOverdriveHpRestoration(maxHp),
          equals(18));
    });

    test('XP rewards clamp correctly between 28 and 160', () {
      final int lowXp = PocketCombatCalculator.calculateXpEarned(
        baseXpYield: 10,
        enemyLevel: 2,
      );
      expect(lowXp, equals(28));

      final int highXp = PocketCombatCalculator.calculateXpEarned(
        baseXpYield: 80,
        enemyLevel: 50,
      );
      expect(highXp, equals(160));

      final int midXp = PocketCombatCalculator.calculateXpEarned(
        baseXpYield: 40,
        enemyLevel: 4,
      );
      expect(midXp, equals(80));
    });
  });

  group('PocketBattleAiEngine Unit Tests', () {
    final trainer = RivalTrainerSpec.allTrainers.first; // VASWANI
    const defender = MultiverseFerrisId.primeFerris; // RUST
    const enemySpecies = MultiverseFerrisId.mechaFerris; // MECHA

    test('AI does not swap when HP is critical (<= 35%)', () {
      final decision = PocketBattleAiEngine.evaluateTacticalSwap(
        defender: defender,
        enemySpecies: enemySpecies,
        enemyHp: 20,
        enemyMaxHp: 100, // 20% HP
        trainer: trainer,
        trainerPartyHp: <int>[20, 100, 100],
        trainerCrabIndex: 0,
        aiHasSwitchedThisBattle: false,
        lastAiSwapTurn: -1,
        stepCount: 2,
      );

      expect(decision, isNull);
    });

    test(
        'AI selects emergency defense when under critical HP or player overdrive',
        () {
      final List<MultiverseMove> moves = <MultiverseMove>[
        const MultiverseMove(
          name: 'REGULAR ATTACK',
          power: 40,
          effectTag: 'PHYSICAL',
        ),
        const MultiverseMove(
          name: 'MUTEX GUARD',
          power: 0,
          isMutexGuard: true,
          effectTag: 'SUPPORT',
        ),
      ];

      final MultiverseMove selected = PocketBattleAiEngine.selectAiMove(
        enemyPool: moves,
        defender: defender,
        enemyHp: 15,
        enemyMaxHp: 100, // 15% HP triggers emergency defense
        overdriveCharge: 0.0,
        battleAtkBuff: 0.0,
        playerAtkStage: 0,
        playerStatus: null,
        stepCount: 1,
        isWildEncounter: false,
      );

      expect(selected.name, equals('MUTEX GUARD'));
      expect(selected.isMutexGuard, isTrue);
    });

    test('AI prioritizes status infliction against buffed player', () {
      final List<MultiverseMove> moves = <MultiverseMove>[
        const MultiverseMove(
          name: 'STANDARD CLAW',
          power: 45,
          effectTag: 'PHYSICAL',
        ),
        const MultiverseMove(
          name: 'THERMAL IGNITION',
          power: 35,
          statusEffect: PocketStatusCondition.thermal,
          statusChance: 1.0,
          effectTag: 'SPECIAL',
        ),
      ];

      final MultiverseMove selected = PocketBattleAiEngine.selectAiMove(
        enemyPool: moves,
        defender: defender,
        enemyHp: 80,
        enemyMaxHp: 100,
        overdriveCharge: 0.0,
        battleAtkBuff: 0.50, // Buffed player
        playerAtkStage: 2,
        playerStatus: null,
        stepCount: 3,
        isWildEncounter: false,
      );

      expect(selected.name, equals('THERMAL IGNITION'));
      expect(selected.statusEffect, equals(PocketStatusCondition.thermal));
    });
  });
}
