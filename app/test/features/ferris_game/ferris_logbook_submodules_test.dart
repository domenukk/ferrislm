import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_logbook.dart';

void main() {
  group('FerrisLogbookConstants & LogbookCategory Tests', () {
    test('constants have valid values and tiers', () {
      expect(FerrisLogbookConstants.totalAchievementsCount, equals(24));
      expect(FerrisLogbookConstants.achievementsPerCategory, equals(6));
      expect(FerrisLogbookConstants.rewardSparksTier1, equals(25));
      expect(FerrisLogbookConstants.rewardSparksTier13, equals(250));
      expect(FerrisLogbookConstants.claimedAchievementsKey,
          equals('claimedLogbookAchievements'));
    });

    test('LogbookCategory enum values and fromId resolution', () {
      expect(LogbookCategory.values.length, equals(4));

      final reef = LogbookCategory.fromId('reef');
      expect(reef, equals(LogbookCategory.reef));
      expect(reef?.displayName, equals('Reef'));
      expect(reef?.tag, equals('[REEF]'));

      final arcade = LogbookCategory.fromId('arcade');
      expect(arcade, equals(LogbookCategory.arcade));
      expect(arcade?.displayName, equals('Arcade'));
      expect(arcade?.tag, equals('[ARCADE]'));

      final pocket = LogbookCategory.fromId('pocket');
      expect(pocket, equals(LogbookCategory.pocket));
      expect(pocket?.displayName, equals('Battle'));
      expect(pocket?.tag, equals('[BATTLE]'));

      final sanctuary = LogbookCategory.fromId('sanctuary');
      expect(sanctuary, equals(LogbookCategory.sanctuary));
      expect(sanctuary?.displayName, equals('Cozy'));
      expect(sanctuary?.tag, equals('[COZY]'));

      expect(LogbookCategory.fromId('non_existent'), isNull);
    });
  });

  group('LogbookAchievement Model Tests', () {
    test('empty constructor defaults', () {
      const empty = LogbookAchievement.empty();
      expect(empty.id, isEmpty);
      expect(empty.title, isEmpty);
      expect(empty.category, equals(LogbookCategory.reef));
      expect(empty.targetCount, equals(1));
      expect(empty.currentCount, equals(0));
      expect(empty.rewardSparks, equals(0));
      expect(empty.rewardCosmeticHat, isNull);
      expect(empty.isClaimed, isFalse);
      expect(empty.isCompleted, isFalse);
      expect(empty.canClaim, isFalse);
      expect(empty.progressFraction, equals(0.0));
    });

    test('progress fraction, isCompleted, and canClaim logic', () {
      const achievement = LogbookAchievement(
        id: 'test_ach',
        title: 'Test Ach',
        description: 'Test Description',
        category: LogbookCategory.reef,
        targetCount: 10,
        currentCount: 5,
        rewardSparks: 50,
      );

      expect(achievement.progressFraction, equals(0.5));
      expect(achievement.isCompleted, isFalse);
      expect(achievement.canClaim, isFalse);

      final completed = achievement.copyWith(currentCount: 10);
      expect(completed.progressFraction, equals(1.0));
      expect(completed.isCompleted, isTrue);
      expect(completed.canClaim, isTrue);

      final claimed = completed.copyWith(isClaimed: true);
      expect(claimed.isCompleted, isTrue);
      expect(claimed.canClaim, isFalse);
    });

    test('rewardPillText formatting with and without hat', () {
      const sparksOnly = LogbookAchievement(
        id: 'sparks_only',
        title: 'Sparks Only',
        description: 'Desc',
        category: LogbookCategory.arcade,
        targetCount: 100,
        rewardSparks: 75,
      );
      expect(sparksOnly.rewardPillText, equals('+75 Sparks'));
    });

    test('JSON serialization round-trip', () {
      const original = LogbookAchievement(
        id: 'json_test',
        title: 'JSON Test Title',
        description: 'JSON Test Desc',
        category: LogbookCategory.pocket,
        targetCount: 12,
        currentCount: 8,
        rewardSparks: 100,
        isClaimed: true,
      );

      final json = original.toJson();
      expect(json['id'], equals('json_test'));
      expect(json['category'], equals('pocket'));
      expect(json['currentCount'], equals(8));
      expect(json['isClaimed'], isTrue);

      final restored = LogbookAchievement.fromJson(json);
      expect(restored.id, equals(original.id));
      expect(restored.title, equals(original.title));
      expect(restored.category, equals(original.category));
      expect(restored.targetCount, equals(original.targetCount));
      expect(restored.currentCount, equals(original.currentCount));
      expect(restored.rewardSparks, equals(original.rewardSparks));
      expect(restored.isClaimed, equals(original.isClaimed));
    });
  });

  group('LogbookCatalog Tests', () {
    test('catalog templates contain exactly 24 achievements (6 per category)',
        () {
      expect(LogbookCatalog.templates.length, equals(24));

      final reefAchs = LogbookCatalog.templates
          .where((a) => a.category == LogbookCategory.reef)
          .toList();
      expect(reefAchs.length, equals(6));

      final arcadeAchs = LogbookCatalog.templates
          .where((a) => a.category == LogbookCategory.arcade)
          .toList();
      expect(arcadeAchs.length, equals(6));

      final pocketAchs = LogbookCatalog.templates
          .where((a) => a.category == LogbookCategory.pocket)
          .toList();
      expect(pocketAchs.length, equals(6));

      final sanctuaryAchs = LogbookCatalog.templates
          .where((a) => a.category == LogbookCategory.sanctuary)
          .toList();
      expect(sanctuaryAchs.length, equals(6));
    });

    test('all achievements have unique IDs', () {
      final ids = LogbookCatalog.templates.map((a) => a.id).toSet();
      expect(ids.length, equals(LogbookCatalog.templates.length));
    });

    test('buildAchievements attaches progress and claimed states', () {
      const gameState = FerrisGameState(
        gridTiles: <ReefTile>[],
        computeTokens: 150,
        happiness: 0.8,
      );

      final claimedSet = <String>{
        FerrisLogbookConstants.idArcadeFirstCatch,
      };

      final built = LogbookCatalog.buildAchievements(
        gameState,
        claimedIds: claimedSet,
      );

      expect(built.length, equals(24));

      final arcadeFirst = built.firstWhere(
        (a) => a.id == FerrisLogbookConstants.idArcadeFirstCatch,
      );
      expect(arcadeFirst.isClaimed, isTrue);

      final sanctuaryHappiness = built.firstWhere(
        (a) => a.id == FerrisLogbookConstants.idSanctuary100Happiness,
      );
      expect(sanctuaryHappiness.currentCount, equals(80));
    });
  });
}
