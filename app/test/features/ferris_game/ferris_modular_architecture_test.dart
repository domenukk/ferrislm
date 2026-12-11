import 'dart:io';

import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_reef_simulator.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('FerrisArcadeSimulator Modular Extraction', () {
    test('simulateArcadeCatchStep catches items within reach', () {
      final items = <FallingArcadeItem>[
        const FallingArcadeItem(
          id: 1,
          x: 0.50,
          y: 0.80,
          vy: 0.05,
          kind: FallingOrbKind.goldenTensor,
        ),
      ];

      final result = FerrisArcadeSimulator.simulateArcadeCatchStep(
        currentItems: items,
        catcherX: 0.50,
        tick: 1,
        nextItemId: 2,
        dt: 1.0 / 60.0,
      );

      expect(result.caughtCount, equals(1));
      expect(
          result.scoreDelta, equals(FallingOrbKind.goldenTensor.tokenReward));
      expect(result.items, isEmpty);
      expect(result.hitHazard, isFalse);
    });

    test(
        'FerrisReefSimulator delegates simulateArcadeCatchStep and stepTokenCatcher identically',
        () {
      final items = <FallingArcadeItem>[
        const FallingArcadeItem(
          id: 10,
          x: 0.50,
          y: 0.80,
          vy: 0.05,
          kind: FallingOrbKind.attentionOrb,
        ),
      ];

      final arcadeResult = FerrisArcadeSimulator.simulateArcadeCatchStep(
        currentItems: items,
        catcherX: 0.50,
        tick: 1,
        nextItemId: 20,
        dt: 1.0 / 60.0,
      );

      final reefResult = FerrisReefSimulator.simulateArcadeCatchStep(
        currentItems: items,
        catcherX: 0.50,
        tick: 1,
        nextItemId: 20,
        dt: 1.0 / 60.0,
      );

      final tokenResult = FerrisReefSimulator.stepTokenCatcher(
        currentItems: items,
        catcherX: 0.50,
        tick: 1,
        nextItemId: 20,
        dt: 1.0 / 60.0,
      );

      expect(reefResult.caughtCount, equals(arcadeResult.caughtCount));
      expect(reefResult.scoreDelta, equals(arcadeResult.scoreDelta));
      expect(tokenResult.caughtCount, equals(arcadeResult.caughtCount));
      expect(tokenResult.scoreDelta, equals(arcadeResult.scoreDelta));
    });

    test('Arcade difficulty and payout delegation matches', () {
      const score = 250;
      final payout = FerrisArcadeSimulator.calculateArcadePayout(
        finalScore: score,
        achievedMilestones: const <int>{},
      );
      final reefPayout = FerrisReefSimulator.calculateArcadePayout(
        finalScore: score,
        achievedMilestones: const <int>{},
      );

      expect(payout.shellsAwarded, equals(score));
      expect(reefPayout.shellsAwarded, equals(score));
      expect(payout.newMilestones, equals(reefPayout.newMilestones));
      expect(
        FerrisReefSimulator.resolveWaveArchetype(1),
        equals(FerrisArcadeSimulator.resolveWaveArchetype(1)),
      );
    });
  });

  group('FerrisGameNotifierLogbook Extension & Providers', () {
    late Directory tempDir;
    late FerrisSessionStorage storage;
    late ProviderContainer container;

    setUp(() {
      tempDir = Directory.systemTemp.createTempSync('ferris_modular_test_');
      storage = FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
      container = ProviderContainer(
        overrides: [
          ferrisSessionStorageProvider.overrideWithValue(storage),
        ],
      );
    });

    tearDown(() {
      container.dispose();
      if (tempDir.existsSync()) {
        tempDir.deleteSync(recursive: true);
      }
    });

    test('logbookAchievements returns all catalog achievements via extension',
        () {
      final notifier = container.read(ferrisGameProvider.notifier);
      final achievements = notifier.logbookAchievements;

      expect(achievements.length,
          equals(FerrisLogbookConstants.totalAchievementsCount));
      expect(achievements.every((a) => !a.isClaimed), isTrue);
    });

    test(
        'claimLogbookReward rejects ineligible achievements and handles claims',
        () {
      final notifier = container.read(ferrisGameProvider.notifier);

      // Cannot claim achievement with 0 progress
      final claimedIneligible =
          notifier.claimLogbookReward('reef_pipeline_pioneer');
      expect(claimedIneligible, isFalse);

      // Cannot claim nonexistent achievement
      final claimedNonexistent = notifier.claimLogbookReward('nonexistent_id');
      expect(claimedNonexistent, isFalse);
    });

    test(
        'All feature providers resolve cleanly from ferris_game_providers.dart',
        () {
      final gameState = container.read(ferrisGameProvider);
      expect(gameState.computeTokens, greaterThanOrEqualTo(0));

      final quests = container.read(dailyQuestsProvider);
      expect(quests.length, equals(FerrisDailyQuestConstants.questsPerDay));

      final streak = container.read(dailyStreakProvider);
      expect(streak.streakDays, greaterThanOrEqualTo(0));

      final achievements = container.read(logbookAchievementsProvider);
      expect(achievements.length,
          equals(FerrisLogbookConstants.totalAchievementsCount));

      final report = container.read(welcomeBackReportProvider);
      expect(report, isNull);
    });
  });
}
