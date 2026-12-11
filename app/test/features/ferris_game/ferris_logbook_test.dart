import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_logbook_dialog.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'ferris_game_test_harness.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('L156.F.2: Logbook Domain Models & Catalog', () {
    test('Catalog contains exactly 24 achievements with 6 in each category',
        () {
      final catalog = LogbookCatalog.allAchievements;
      expect(catalog.length,
          equals(FerrisLogbookConstants.totalAchievementsCount));

      for (final category in LogbookCategory.values) {
        final categoryItems = catalog
            .where((a) => a.category == category)
            .toList(growable: false);
        expect(
          categoryItems.length,
          equals(FerrisLogbookConstants.achievementsPerCategory),
          reason:
              'Category ${category.displayName} must have exactly 6 achievements',
        );
      }
    });

    test('All 24 achievements have valid metadata, IDs, targets, and sparks',
        () {
      final catalog = LogbookCatalog.allAchievements;
      final ids = <String>{};

      for (final a in catalog) {
        expect(a.id, isNotEmpty);
        expect(ids.add(a.id), isTrue, reason: 'Duplicate ID found: ${a.id}');
        expect(a.title, isNotEmpty);
        expect(a.description, isNotEmpty);
        expect(a.targetCount, greaterThan(0));
        expect(a.rewardSparks,
            greaterThanOrEqualTo(FerrisLogbookConstants.rewardSparksTier1));
        expect(a.currentCount, equals(0));
        expect(a.isClaimed, isFalse);
        expect(a.canClaim, isFalse);
      }
    });

    test('Exclusive cosmetic hats are assigned to milestone achievements', () {
      final catalog = LogbookCatalog.allAchievements;
      final hatAchievements = catalog
          .where((a) => a.rewardCosmeticHat != null)
          .toList(growable: false);

      expect(hatAchievements.length, greaterThanOrEqualTo(5));

      final hatIds = hatAchievements.map((a) => a.id).toSet();
      expect(
          hatIds.contains(FerrisLogbookConstants.idReefSurviveWeeks), isTrue);
      expect(
          hatIds.contains(FerrisLogbookConstants.idReefShellsRefined), isTrue);
      expect(hatIds.contains(FerrisLogbookConstants.idArcade500Score), isTrue);
      expect(hatIds.contains(FerrisLogbookConstants.idPocket12Species), isTrue);
      expect(
          hatIds.contains(FerrisLogbookConstants.idSanctuaryLevel15), isTrue);

      final surviveAchievement = catalog.firstWhere(
        (a) => a.id == FerrisLogbookConstants.idReefSurviveWeeks,
      );
      expect(surviveAchievement.rewardCosmeticHat,
          equals(FerrisHatVariant.captainCap));

      final dexMasterAchievement = catalog.firstWhere(
        (a) => a.id == FerrisLogbookConstants.idPocket12Species,
      );
      expect(dexMasterAchievement.rewardCosmeticHat,
          equals(FerrisHatVariant.rustCrown));
    });

    test('LogbookCategory parses IDs and names correctly', () {
      expect(LogbookCategory.fromId('reef'), equals(LogbookCategory.reef));
      expect(LogbookCategory.fromId('arcade'), equals(LogbookCategory.arcade));
      expect(LogbookCategory.fromId('pocket'), equals(LogbookCategory.pocket));
      expect(LogbookCategory.fromId('sanctuary'),
          equals(LogbookCategory.sanctuary));
      expect(LogbookCategory.fromId('nonexistent'), isNull);
    });

    test('LogbookAchievement serialization round-trips correctly', () {
      const template = LogbookAchievement(
        id: FerrisLogbookConstants.idReefSurviveWeeks,
        title: FerrisLogbookConstants.titleReefSurviveWeeks,
        description: FerrisLogbookConstants.descReefSurviveWeeks,
        category: LogbookCategory.reef,
        targetCount: FerrisLogbookConstants.targetReefSurviveWeeks,
        currentCount: 2,
        rewardSparks: FerrisLogbookConstants.rewardSparksTier7,
        rewardCosmeticHat: FerrisHatVariant.captainCap,
        isClaimed: false,
      );

      final json = template.toJson();
      final restored = LogbookAchievement.fromJson(json);

      expect(restored.id, equals(template.id));
      expect(restored.title, equals(template.title));
      expect(restored.description, equals(template.description));
      expect(restored.category, equals(template.category));
      expect(restored.targetCount, equals(template.targetCount));
      expect(restored.currentCount, equals(template.currentCount));
      expect(restored.rewardSparks, equals(template.rewardSparks));
      expect(restored.rewardCosmeticHat, equals(template.rewardCosmeticHat));
      expect(restored.isClaimed, equals(template.isClaimed));
    });
  });

  group('L156.F.2: Progress Derivation Across 4 Pillars', () {
    test('Derives Reef Foundry progress accurately', () {
      final base = FerrisGameState(
        gridTiles: List<ReefTile>.generate(
          24,
          (i) => ReefTile(
            col: i % 6,
            row: i ~/ 6,
            kind: i < 10 ? ReefNodeKind.conveyor : ReefNodeKind.empty,
          ),
        ),
        totalTokensRefined: 1200,
        researchLevels: const <ReefResearchPerk, int>{
          ReefResearchPerk.reefStartStreams: 1,
          ReefResearchPerk.reefQueueCapacity: 2,
          ReefResearchPerk.reefFourthDraftCard: 1,
          ReefResearchPerk.arcadeBonusShield: 1,
          ReefResearchPerk.arcadeLongerFever: 1,
        },
        pocketRpgState: const <String, Object?>{
          FerrisLogbookConstants.keyTideRunsCount: 2,
          FerrisLogbookConstants.keyTideRunsMaxWeeks: 4,
          FerrisLogbookConstants.keyTideRunsPearlsDelivered: 80,
          FerrisLogbookConstants.keyReefNodesPlacedByPlayer: 10,
        },
      );

      final catalog = LogbookCatalog.allAchievements;
      final reefItems =
          catalog.where((a) => a.category == LogbookCategory.reef).toList();

      for (final template in reefItems) {
        final progress = calculateAchievementProgress(template, base);
        expect(progress, greaterThanOrEqualTo(template.targetCount),
            reason: '${template.id} should meet target under seeded state');
      }
    });

    test('Derives Arcade Catcher progress accurately', () {
      final base = FerrisGameState(
        gridTiles: const <ReefTile>[],
        highScoreCatcher: 650,
        catcherScore: 120,
        catcherCombo: 12,
        pocketRpgState: const <String, Object?>{
          FerrisLogbookConstants.keyArcadeTotalTokensCaught: 600,
          FerrisLogbookConstants.keyArcadeFeverModesCount: 2,
          FerrisLogbookConstants.keyArcadeStarfishCaught: 6,
        },
      );

      final catalog = LogbookCatalog.allAchievements;
      final arcadeItems =
          catalog.where((a) => a.category == LogbookCategory.arcade).toList();

      for (final template in arcadeItems) {
        final progress = calculateAchievementProgress(template, base);
        expect(progress, greaterThanOrEqualTo(template.targetCount),
            reason:
                '${template.id} should meet target under seeded arcade state');
      }
    });

    test('Derives Pocket Crabs progress accurately', () {
      final base = FerrisGameState(
        gridTiles: const <ReefTile>[],
        pocketRpgState: const <String, Object?>{
          FerrisLogbookConstants.keyDefeatedTrainerIds: <String>[
            FerrisLogbookConstants.firstGymTrainerId,
            FerrisLogbookConstants.championTrainerId,
            'rematch_trainer_bea',
          ],
          FerrisLogbookConstants.keyCaughtRoster: <String>[
            'prime_ferris',
            'dart_raptor',
            'cryo_ferris',
            'blaze_ferris',
            'quantum_ferris',
            'cyber_ferris',
            'void_ferris',
            'solar_ferris',
            'terra_ferris',
            'aero_ferris',
            'chrono_ferris',
            'omega_ferris',
          ],
          FerrisLogbookConstants.keyShinyEncounters: 1,
        },
      );

      final catalog = LogbookCatalog.allAchievements;
      final pocketItems =
          catalog.where((a) => a.category == LogbookCategory.pocket).toList();

      for (final template in pocketItems) {
        final progress = calculateAchievementProgress(template, base);
        expect(progress, greaterThanOrEqualTo(template.targetCount),
            reason:
                '${template.id} should meet target under seeded pocket state');
      }
    });

    test('Derives Sanctuary Care progress accurately', () {
      final base = FerrisGameState(
        gridTiles: const <ReefTile>[],
        level: 15,
        happiness: 1.0,
        petInteractionsCount: 5,
        equippedCosmetics: const FerrisCosmeticLoadout(
          hat: FerrisHatVariant.captainCap,
        ),
        pocketRpgState: const <String, Object?>{
          FerrisLogbookConstants.keySanctuarySnacksFed: 3,
          FerrisDailyQuestConstants.jsonKeyDailyQuestsData: <String, Object?>{
            FerrisDailyQuestConstants.jsonKeyStreak: <String, Object?>{
              FerrisLogbookConstants.jsonKeyStreakDays: 3,
            },
          },
        },
      );

      final catalog = LogbookCatalog.allAchievements;
      final careItems = catalog
          .where((a) => a.category == LogbookCategory.sanctuary)
          .toList();

      for (final template in careItems) {
        final progress = calculateAchievementProgress(template, base);
        expect(progress, greaterThanOrEqualTo(template.targetCount),
            reason:
                '${template.id} should meet target under seeded care state');
      }
    });
  });

  group('L156.F.2: FerrisGameNotifier Logbook Claims & Rewards', () {
    test('Claiming completed achievement awards Sparks and unlocks cosmetic',
        () {
      final storage = FerrisSessionStorage();
      final container = ProviderContainer(
        overrides: [
          seededFerrisGameOverride(
            storage: storage,
            seed: (base) => base.copyWith(
              goldenSparks: 50,
              unlockedHats: const <FerrisHatVariant>{FerrisHatVariant.none},
              pocketRpgState: const <String, Object?>{
                FerrisLogbookConstants.keyTideRunsMaxWeeks: 3,
              },
            ),
          ),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);
      final achievementsBefore = notifier.logbookAchievements;

      final target = achievementsBefore.firstWhere(
        (a) => a.id == FerrisLogbookConstants.idReefSurviveWeeks,
      );
      expect(target.isCompleted, isTrue);
      expect(target.canClaim, isTrue);
      expect(target.isClaimed, isFalse);

      final success = notifier.claimLogbookReward(target.id);
      expect(success, isTrue);

      final stateAfter = container.read(ferrisGameProvider);
      expect(
        stateAfter.goldenSparks,
        equals(50 + FerrisLogbookConstants.rewardSparksTier7),
      );
      expect(
        stateAfter.unlockedHats.contains(FerrisHatVariant.captainCap),
        isTrue,
        reason: 'Cosmetic hat should be unlocked upon claim',
      );

      final achievementsAfter = notifier.logbookAchievements;
      final claimedItem =
          achievementsAfter.firstWhere((a) => a.id == target.id);
      expect(claimedItem.isClaimed, isTrue);
      expect(claimedItem.canClaim, isFalse);

      // Verify persisted in pocketRpgState
      final claimedList = stateAfter.pocketRpgState[
          FerrisLogbookConstants.jsonKeyClaimedLogbookAchievements];
      expect(claimedList is List, isTrue);
      expect((claimedList! as List).contains(target.id), isTrue);
    });

    test('Duplicate claim attempt is rejected and awards no extra rewards', () {
      final storage = FerrisSessionStorage();
      final container = ProviderContainer(
        overrides: [
          seededFerrisGameOverride(
            storage: storage,
            seed: (base) => base.copyWith(
              goldenSparks: 100,
              pocketRpgState: const <String, Object?>{
                FerrisLogbookConstants.keyTideRunsMaxWeeks: 3,
              },
            ),
          ),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);
      final firstClaim = notifier
          .claimLogbookReward(FerrisLogbookConstants.idReefSurviveWeeks);
      expect(firstClaim, isTrue);

      final sparksAfterFirst = container.read(ferrisGameProvider).sparks;

      // Duplicate attempt
      final secondClaim = notifier
          .claimLogbookReward(FerrisLogbookConstants.idReefSurviveWeeks);
      expect(secondClaim, isFalse);

      final sparksAfterSecond = container.read(ferrisGameProvider).sparks;
      expect(sparksAfterSecond, equals(sparksAfterFirst));
    });

    test('Cannot claim an incomplete achievement', () {
      final storage = FerrisSessionStorage();
      final container = ProviderContainer(
        overrides: [
          seededFerrisGameOverride(
            storage: storage,
            seed: (base) => base.copyWith(
              level: 1,
              goldenSparks: 10,
            ),
          ),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);
      final result = notifier
          .claimLogbookReward(FerrisLogbookConstants.idSanctuaryLevel15);
      expect(result, isFalse);
      expect(container.read(ferrisGameProvider).sparks, equals(10));
    });
  });

  group('L156.F.2: FerrisLogbookDialog UI & D-pad Navigation', () {
    testWidgets('Renders header, Sparks badge, category tabs, and cards',
        (tester) async {
      final storage = FerrisSessionStorage();

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            seededFerrisGameOverride(
              storage: storage,
              seed: (base) => base.copyWith(
                goldenSparks: 120,
              ),
            ),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: FerrisLogbookDialog(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('ferris_logbook_dialog')), findsOneWidget);
      expect(
          find.byKey(const Key('ferris_logbook_sparks_badge')), findsOneWidget);
      expect(find.textContaining('120'), findsOneWidget);

      expect(find.byKey(const Key('logbook_tab_all')), findsOneWidget);
      expect(find.byKey(const Key('logbook_tab_reef')), findsOneWidget);
      expect(find.byKey(const Key('logbook_tab_arcade')), findsOneWidget);
      expect(find.byKey(const Key('logbook_tab_pocket')), findsOneWidget);
      expect(find.byKey(const Key('logbook_tab_care')), findsOneWidget);
      expect(find.byKey(const Key('logbook_close_button')), findsOneWidget);
    });

    testWidgets('Tapping category tabs filters achievement list',
        (tester) async {
      final storage = FerrisSessionStorage();

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            seededFerrisGameOverride(
              storage: storage,
              seed: (base) => base,
            ),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: FerrisLogbookDialog(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Tap REEF tab
      await tester.tap(find.byKey(const Key('logbook_tab_reef')));
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('logbook_card_reef_first_tide_run')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('logbook_card_arcade_first_catch')),
        findsNothing,
      );

      // Tap ARCADE tab
      await tester.tap(find.byKey(const Key('logbook_tab_arcade')));
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('logbook_card_arcade_first_catch')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('logbook_card_reef_first_tide_run')),
        findsNothing,
      );
    });

    testWidgets('D-pad Left / Right cycles filter tabs', (tester) async {
      final storage = FerrisSessionStorage();

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            seededFerrisGameOverride(
              storage: storage,
              seed: (base) => base,
            ),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: FerrisLogbookDialog(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Press Right Arrow (switch from ALL to REEF)
      await tester.sendKeyEvent(LogicalKeyboardKey.arrowRight);
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('logbook_card_reef_first_tide_run')),
        findsOneWidget,
      );

      // Press Right Arrow (switch from REEF to ARCADE)
      await tester.sendKeyEvent(LogicalKeyboardKey.arrowRight);
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('logbook_card_arcade_first_catch')),
        findsOneWidget,
      );

      // Press Left Arrow (switch back to REEF)
      await tester.sendKeyEvent(LogicalKeyboardKey.arrowLeft);
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('logbook_card_reef_first_tide_run')),
        findsOneWidget,
      );
    });

    testWidgets('D-pad A button claims completed achievement and updates UI',
        (tester) async {
      final storage = FerrisSessionStorage();

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            seededFerrisGameOverride(
              storage: storage,
              seed: (base) => base.copyWith(
                goldenSparks: 40,
                pocketRpgState: const <String, Object?>{
                  FerrisLogbookConstants.keyTideRunsCount: 1,
                },
              ),
            ),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: FerrisLogbookDialog(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Switch to REEF tab
      await tester.tap(find.byKey(const Key('logbook_tab_reef')));
      await tester.pumpAndSettle();

      // Reef First Tide Run should be completed and claimable
      expect(
        find.byKey(const Key('logbook_claim_button_reef_first_tide_run')),
        findsOneWidget,
      );

      // Focus is at index 0 (reef_first_tide_run)
      // Press A button (Enter)
      await tester.sendKeyEvent(LogicalKeyboardKey.enter);
      await tester.pumpAndSettle();

      // Should now show claimed badge
      expect(
        find.byKey(const Key('logbook_claimed_reef_first_tide_run')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('logbook_claim_button_reef_first_tide_run')),
        findsNothing,
      );
    });

    testWidgets('B button (Escape) dismisses dialog', (tester) async {
      final storage = FerrisSessionStorage();

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            seededFerrisGameOverride(
              storage: storage,
              seed: (base) => base,
            ),
          ],
          child: MaterialApp(
            home: Builder(
              builder: (ctx) => Scaffold(
                body: ElevatedButton(
                  key: const Key('open_logbook_button'),
                  onPressed: () => FerrisLogbookDialog.show(ctx),
                  child: const Text('OPEN LOGBOOK'),
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('open_logbook_button')));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('ferris_logbook_dialog')), findsOneWidget);

      await tester.sendKeyEvent(LogicalKeyboardKey.escape);
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('ferris_logbook_dialog')), findsNothing);
    });

    test(
        'Grid Architect starts at 0/10 on pre-filled starter board and Snack Time requires real snack',
        () {
      final storage = FerrisSessionStorage();
      final clock = FakeGameClock();
      final container = ProviderContainer(
        overrides: [
          clockedFerrisGameOverride(storage: storage, clock: clock),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);
      final initialLogbook = notifier.logbookAchievements;
      final gridArch = initialLogbook.firstWhere(
        (a) => a.id == FerrisLogbookConstants.idReefNodesPlaced,
      );
      expect(gridArch.currentCount, equals(0));

      final snackAch = initialLogbook.firstWhere(
        (a) => a.id == FerrisLogbookConstants.idSanctuaryFirstSnack,
      );
      expect(snackAch.currentCount, equals(0));

      // Petting does NOT complete Snack Time
      notifier.performCompanionAction(FerrisCompanionAction.petHead);
      expect(
        notifier.logbookAchievements
            .firstWhere(
                (a) => a.id == FerrisLogbookConstants.idSanctuaryFirstSnack)
            .currentCount,
        equals(0),
      );

      // Feeding a real snack DOES complete Snack Time
      notifier.performCompanionAction(FerrisCompanionAction.feedRustTreat);
      expect(
        notifier.logbookAchievements
            .firstWhere(
                (a) => a.id == FerrisLogbookConstants.idSanctuaryFirstSnack)
            .currentCount,
        equals(1),
      );

      // Arcade starfish catch actually increments keyArcadeStarfishCaught
      notifier.commitArcadeCatcherOutcome(
        rawScoreDelta: 45,
        caughtCount: 1,
        starfishCaughtDelta: 1,
        feverActivated: true,
        xpDelta: 35,
        happinessDelta: 0.1,
        hitHazard: false,
        liveItems: const <FallingArcadeItem>[],
        liveCatcherX: 0.5,
      );
      expect(
        notifier.logbookAchievements
            .firstWhere((a) => a.id == FerrisLogbookConstants.idArcade5Starfish)
            .currentCount,
        equals(1),
      );
    });
  });
}
