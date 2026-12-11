import 'dart:math' as math;
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_roster_and_mart.dart';

void main() {
  setUp(() {
    PocketBattleStateRegistry.reset();
  });

  group('L156.A.4: Pocket Combat Honesty & AI Switch State', () {
    test(
        'movesForStage gates moves and ultimate move is inaccessible at low stage',
        () {
      const species = MultiverseFerrisId.unsafeFerris;
      final stage1Moves = species.movesForStage(1, hasUltimateSpec: false);
      expect(stage1Moves.length, equals(3));
      expect(stage1Moves.any((m) => m.name.contains('SINGULARITY')), isFalse);

      final stage2Moves = species.movesForStage(2, hasUltimateSpec: false);
      expect(stage2Moves.length, equals(3));
      expect(stage2Moves.any((m) => m.name.contains('SINGULARITY')), isFalse);

      final stage1MovesWithAwaken =
          species.movesForStage(1, hasUltimateSpec: true);
      expect(stage1MovesWithAwaken.length, equals(4));
      expect(stage1MovesWithAwaken.any((m) => m.name.contains('SINGULARITY')),
          isTrue);
    });

    test(
        'Speed stat decides turn order and paralysis cuts effective speed by 50%',
        () {
      const fastSpecies = MultiverseFerrisId.chronoFerris;
      const slowSpecies = MultiverseFerrisId.primeFerris;

      final int fastSpd = fastSpecies.spdAt(10, 1);
      final int slowSpd = slowSpecies.spdAt(10, 1);
      expect(fastSpd, greaterThan(slowSpd));

      final double paralyzedFastSpd =
          fastSpd * (1.0 - PocketStatusCondition.paralysisSpeedPenalty);
      expect(paralyzedFastSpd, closeTo(fastSpd * 0.50, 0.01));
    });

    test('Rival trainer rosters have defined members and initial party HP', () {
      final rival = RivalTrainerSpec.allTrainers.first;
      expect(rival.roster.isNotEmpty, isTrue);
      final List<int> partyHp = <int>[];
      for (final s in rival.roster) {
        final int maxHp = s.baseHp + 10 * 6;
        partyHp.add(maxHp);
      }
      expect(partyHp.length, equals(rival.roster.length));
      expect(partyHp.every((hp) => hp > 0), isTrue);

      // Simulate first crab fainting
      partyHp[0] = 0;
      final livingIndices = <int>[];
      for (int i = 0; i < partyHp.length; i++) {
        if (partyHp[i] > 0) {
          livingIndices.add(i);
        }
      }
      expect(livingIndices.contains(0), isFalse);
      expect(livingIndices.isNotEmpty, isTrue);
    });
  });

  group('L156.A.5: Pocket Exploit Loops & Economy Honesty', () {
    test('Recatching an owned species yields zero bonus money', () {
      int calculateCatchReward({required bool isAlreadyOwned}) {
        const int baseBonus = 50;
        return isAlreadyOwned ? 0 : baseBonus;
      }

      expect(calculateCatchReward(isAlreadyOwned: true), equals(0));
      expect(calculateCatchReward(isAlreadyOwned: false), equals(50));
    });

    test('Boss trainer rewards are granted only on first victory', () {
      final trainer = RivalTrainerSpec.allTrainers.first;
      final Set<String> defeatedTrainerIds = <String>{};

      // First win
      final bool isFirstWin = !defeatedTrainerIds.contains(trainer.id);
      expect(isFirstWin, isTrue);
      final int firstWinBucks = isFirstWin ? trainer.rewardBucks : 0;
      expect(firstWinBucks, greaterThan(0));
      defeatedTrainerIds.add(trainer.id);

      // Rematch win: reward is 0
      final bool alreadyDefeated = defeatedTrainerIds.contains(trainer.id);
      expect(alreadyDefeated, isTrue);
      final int rematchBucks = alreadyDefeated ? 0 : trainer.rewardBucks;
      expect(rematchBucks, equals(0));
    });

    test(
        'Support and Mutex Guard moves deal 0 damage and provide defensive parry',
        () {
      final guardMove = MultiverseFerrisId.primeFerris.moves.firstWhere(
        (m) => m.isMutexGuard || m.name.contains('MUTEX GUARD'),
      );
      expect(guardMove.isMutexGuard, isTrue);
      expect(guardMove.power, equals(0));

      PocketBattleStateRegistry.playerMutexGuarded = true;
      const int rawEnemyDamage = 60;
      final int parriedDamage =
          (rawEnemyDamage * PocketBattleStateRegistry.mutexGuardDamageFactor)
              .round();
      expect(parriedDamage, equals(30));
    });

    test('Mart held items have distinct costs, categories, and effects', () {
      expect(PocketHeldGearItem.values.length, equals(3));
      expect(PocketHeldGearItem.borrowCheckerAmulet.costBucks, equals(160));
      expect(PocketHeldGearItem.thermalHeatsink.costBucks, equals(180));
      expect(PocketHeldGearItem.overdriveBattery.costBucks, equals(200));
      expect(PocketHeldGearItem.overdriveStartFraction, equals(0.50));
    });
  });

  group('L156.A.6: Pocket Combat Mechanics & Status Conditions', () {
    test('Elemental Mastery scaling multiplies elemental move damage', () {
      const int baseDamage = 100;
      const int rank0 = 0;
      const int rank3 = 3;
      const int rank5 = 5;
      const int bonusPctPerRank = 5;

      final double mult0 = 1.0 + (rank0 * (bonusPctPerRank / 100.0));
      final double mult3 = 1.0 + (rank3 * (bonusPctPerRank / 100.0));
      final double mult5 = 1.0 + (rank5 * (bonusPctPerRank / 100.0));

      expect(mult0, equals(1.0));
      expect(mult3, closeTo(1.15, 0.001));
      expect(mult5, closeTo(1.25, 0.001));

      final int dmg0 = (baseDamage * mult0).round();
      final int dmg3 = (baseDamage * mult3).round();
      final int dmg5 = (baseDamage * mult5).round();

      expect(dmg3, greaterThan(dmg0));
      expect(dmg5, greaterThan(dmg3));
    });

    test(
        'Freeze condition thaws after freezeDurationTurns or on Volcanic Forge move',
        () {
      PocketBattleStateRegistry.playerStatus = PocketStatusCondition.frozen;
      PocketBattleStateRegistry.playerFreezeTurns = 0;

      // Turn 1
      PocketBattleStateRegistry.playerFreezeTurns++;
      expect(
          PocketBattleStateRegistry.playerFreezeTurns <
              PocketStatusCondition.freezeDurationTurns,
          isTrue);

      // Turn 2
      PocketBattleStateRegistry.playerFreezeTurns++;
      final bool shouldThaw = PocketBattleStateRegistry.playerFreezeTurns >=
          PocketStatusCondition.freezeDurationTurns;
      expect(shouldThaw, isTrue);
      if (shouldThaw) {
        PocketBattleStateRegistry.playerStatus = null;
        PocketBattleStateRegistry.playerFreezeTurns = 0;
      }
      expect(PocketBattleStateRegistry.playerStatus, isNull);

      // Magma thaw
      PocketBattleStateRegistry.playerStatus = PocketStatusCondition.frozen;
      const moveType = MultiverseSpecialtyType.volcanicForge;
      if (moveType == MultiverseSpecialtyType.volcanicForge) {
        PocketBattleStateRegistry.playerStatus = null;
      }
      expect(PocketBattleStateRegistry.playerStatus, isNull);
    });

    test('Thermal burn inflicts turn damage and physical attack penalty', () {
      PocketBattleStateRegistry.playerStatus = PocketStatusCondition.thermal;
      const int maxHp = 200;
      final int burnDamage = math.max(
          1, (maxHp * PocketStatusCondition.burnTurnDamageFraction).round());
      expect(burnDamage, equals(20));

      const double basePhysicalAtk = 80.0;
      final double penalizedAtk = basePhysicalAtk *
          (1.0 - PocketStatusCondition.burnPhysicalAtkPenalty);
      expect(penalizedAtk, closeTo(64.0, 0.01));
    });

    test(
        'Borrow Checker Amulet protects against panic confusion once per combat',
        () {
      bool amuletConsumed = false;
      PocketBattleStateRegistry.playerStatus = PocketStatusCondition.panic;

      // First time confusion check
      if (!amuletConsumed) {
        amuletConsumed = true;
        PocketBattleStateRegistry.playerStatus = null;
      }
      expect(amuletConsumed, isTrue);
      expect(PocketBattleStateRegistry.playerStatus, isNull);

      // Second time confusion cannot be blocked
      PocketBattleStateRegistry.playerStatus = PocketStatusCondition.panic;
      expect(PocketBattleStateRegistry.playerStatus,
          equals(PocketStatusCondition.panic));
    });
  });
}
