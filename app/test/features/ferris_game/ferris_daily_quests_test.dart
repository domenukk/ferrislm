import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_daily_quests_dialog.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'ferris_game_test_harness.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('L156.F.1: Daily Quests Model & Generator', () {
    test(
        'Deterministic date-seeded generation produces identical quests for same date',
        () {
      final dateA = DateTime.utc(2026, 10, 1, 8, 30);
      final dateB = DateTime.utc(2026, 10, 1, 23, 45);

      final questsA = DailyQuestGenerator.generateForDate(dateA);
      final questsB = DailyQuestGenerator.generateForDate(dateB);

      expect(questsA.length, equals(FerrisDailyQuestConstants.questsPerDay));
      expect(questsB.length, equals(FerrisDailyQuestConstants.questsPerDay));

      for (int i = 0; i < FerrisDailyQuestConstants.questsPerDay; i++) {
        expect(questsA[i].id, equals(questsB[i].id));
        expect(questsA[i].title, equals(questsB[i].title));
        expect(questsA[i].category, equals(questsB[i].category));
        expect(questsA[i].targetCount, equals(questsB[i].targetCount));
        expect(questsA[i].rewardSparks, equals(questsB[i].rewardSparks));
      }
    });

    test('Different calendar dates produce different quest selections', () {
      final date1 = DateTime.utc(2026, 10, 1);
      final date2 = DateTime.utc(2026, 10, 2);
      final date3 = DateTime.utc(2026, 10, 3);

      final quests1 = DailyQuestGenerator.generateForDate(date1);
      final quests2 = DailyQuestGenerator.generateForDate(date2);
      final quests3 = DailyQuestGenerator.generateForDate(date3);

      final ids1 = quests1.map((q) => q.id).toList();
      final ids2 = quests2.map((q) => q.id).toList();
      final ids3 = quests3.map((q) => q.id).toList();

      expect(ids1, isNot(equals(ids2)));
      expect(ids2, isNot(equals(ids3)));
    });

    test('Each day generates quests from exactly 3 distinct categories', () {
      for (int day = 1; day <= 15; day++) {
        final date = DateTime.utc(2026, 10, day);
        final quests = DailyQuestGenerator.generateForDate(date);

        expect(quests.length, equals(FerrisDailyQuestConstants.questsPerDay));
        final categories = quests.map((q) => q.category).toSet();
        expect(
            categories.length, equals(FerrisDailyQuestConstants.questsPerDay),
            reason: 'Day $day must pick 3 distinct categories');

        for (final q in quests) {
          expect(
              q.rewardSparks,
              greaterThanOrEqualTo(
                  FerrisDailyQuestConstants.rewardSparksTier1));
          expect(q.targetCount, greaterThan(0));
          expect(q.currentCount, equals(0));
          expect(q.isClaimed, isFalse);
          expect(q.canClaim, isFalse);
        }
      }
    });

    test('Quest progress ratio and completion state transitions correctly', () {
      const quest = DailyQuest(
        id: '2026-10-01_reef_pearls',
        title: 'Foundry Pearl Refinement',
        description: 'Refine 15 compute packets or pearls.',
        category: DailyQuestCategory.reef,
        targetCount: 15,
        currentCount: 0,
        rewardSparks: 20,
      );

      expect(quest.progressRatio, equals(0.0));
      expect(quest.isCompleted, isFalse);
      expect(quest.canClaim, isFalse);

      final partial = quest.copyWith(currentCount: 5);
      expect(partial.progressRatio, closeTo(5.0 / 15.0, 0.001));
      expect(partial.isCompleted, isFalse);
      expect(partial.canClaim, isFalse);

      final completed = quest.copyWith(currentCount: 15);
      expect(completed.progressRatio, equals(1.0));
      expect(completed.isCompleted, isTrue);
      expect(completed.canClaim, isTrue);

      final overflow = quest.copyWith(currentCount: 20);
      expect(overflow.progressRatio, equals(1.0));
      expect(overflow.isCompleted, isTrue);
      expect(overflow.canClaim, isTrue);

      final claimed = completed.copyWith(isClaimed: true);
      expect(claimed.isCompleted, isTrue);
      expect(claimed.canClaim, isFalse);
    });

    test('DailyQuest JSON roundtrip serializes and restores cleanly', () {
      const original = DailyQuest(
        id: '2026-10-01_arcade_catch',
        title: 'Arcade Catch Test',
        description: 'Catch test items',
        category: DailyQuestCategory.arcade,
        targetCount: 20,
        currentCount: 12,
        rewardSparks: 25,
        isClaimed: true,
      );

      final json = original.toJson();
      final restored = DailyQuest.fromJson(json);

      expect(restored, equals(original));
      expect(restored.id, equals('2026-10-01_arcade_catch'));
      expect(restored.currentCount, equals(12));
      expect(restored.isClaimed, isTrue);
    });
  });

  group('L156.F.1: Daily Streak Progression & Bonuses', () {
    test('Initial streak starts at Day 1 and can claim first bonus', () {
      final state =
          const DailyStreakState().advanceToDate(DateTime.utc(2026, 10, 1));

      expect(state.streakDays, equals(1));
      expect(state.lastActiveDate, equals('2026-10-01'));
      expect(state.isBonusClaimedToday, isFalse);
      expect(state.canClaimBonus, isTrue);
      expect(state.streakBonusSparks, equals(5));
    });

    test('Same calendar date maintains streak and bonus status', () {
      var state =
          const DailyStreakState().advanceToDate(DateTime.utc(2026, 10, 1));
      state = state.claimBonus();

      expect(state.isBonusClaimedToday, isTrue);
      expect(state.canClaimBonus, isFalse);

      // Same day later in time
      final rechecked = state.advanceToDate(DateTime.utc(2026, 10, 1, 18, 0));
      expect(rechecked.streakDays, equals(1));
      expect(rechecked.isBonusClaimedToday, isTrue);
      expect(rechecked.canClaimBonus, isFalse);
    });

    test('Consecutive day increments streak and resets bonus eligibility', () {
      var state =
          const DailyStreakState().advanceToDate(DateTime.utc(2026, 10, 1));
      state = state.claimBonus();
      expect(state.streakDays, equals(1));

      // Day 2
      state = state.advanceToDate(DateTime.utc(2026, 10, 2));
      expect(state.streakDays, equals(2));
      expect(state.lastActiveDate, equals('2026-10-02'));
      expect(state.isBonusClaimedToday, isFalse);
      expect(state.canClaimBonus, isTrue);
      expect(state.streakBonusSparks, equals(10));

      // Day 3
      state = state.advanceToDate(DateTime.utc(2026, 10, 3));
      expect(state.streakDays, equals(3));
      expect(state.streakBonusSparks, equals(15));
    });

    test('Streak bonus scales up to 7-day cap of 35 Sparks', () {
      var state = const DailyStreakState();
      for (int day = 1; day <= 10; day++) {
        state = state.advanceToDate(DateTime.utc(2026, 10, day));
      }

      expect(state.streakDays, equals(10));
      // 5 * min(10, 7) = 35 Sparks
      expect(state.streakBonusSparks, equals(35));
    });

    test('Skipping more than 1 calendar day resets streak to 1', () {
      var state =
          const DailyStreakState().advanceToDate(DateTime.utc(2026, 10, 1));
      state = state.advanceToDate(DateTime.utc(2026, 10, 2));
      state = state.advanceToDate(DateTime.utc(2026, 10, 3));
      expect(state.streakDays, equals(3));

      // Skip to October 6 (3 days skipped)
      state = state.advanceToDate(DateTime.utc(2026, 10, 6));
      expect(state.streakDays, equals(1));
      expect(state.lastActiveDate, equals('2026-10-06'));
      expect(state.isBonusClaimedToday, isFalse);
      expect(state.streakBonusSparks, equals(5));
    });

    test('DailyStreakState JSON roundtrip serializes and restores cleanly', () {
      const original = DailyStreakState(
        streakDays: 4,
        lastActiveDate: '2026-10-04',
        isBonusClaimedToday: true,
      );

      final json = original.toJson();
      final restored = DailyStreakState.fromJson(json);

      expect(restored, equals(original));
      expect(restored.streakDays, equals(4));
      expect(restored.lastActiveDate, equals('2026-10-04'));
      expect(restored.isBonusClaimedToday, isTrue);
    });
  });

  group('L156.F.1: FerrisGameNotifier Quests & Streak Integration', () {
    test('Notifier initializes daily quests and streak state for current clock',
        () {
      final clock = FakeGameClock();
      final container = ProviderContainer(
        overrides: [
          clockedFerrisGameOverride(
            storage: FerrisSessionStorage(),
            clock: clock,
          ),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);
      final quests = notifier.dailyQuests;
      final streak = notifier.streakState;

      expect(quests.length, equals(FerrisDailyQuestConstants.questsPerDay));
      expect(streak.streakDays, equals(1));
      expect(streak.lastActiveDate,
          equals(DailyQuestGenerator.formatDate(clock())));
      expect(streak.canClaimBonus, isTrue);
    });

    test(
        'recordQuestProgress increments matching quest counters and updates completion',
        () {
      final clock = FakeGameClock();
      final container = ProviderContainer(
        overrides: [
          clockedFerrisGameOverride(
            storage: FerrisSessionStorage(),
            clock: clock,
          ),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);
      final initialQuests = notifier.dailyQuests;
      final targetQuest = initialQuests.first;

      notifier.recordQuestProgress(targetQuest.category, 5);

      final updatedQuests = notifier.dailyQuests;
      final updatedTarget =
          updatedQuests.firstWhere((q) => q.id == targetQuest.id);

      expect(updatedTarget.currentCount, equals(5));

      // Add remaining progress to complete it
      notifier.recordQuestProgress(
          targetQuest.category, updatedTarget.targetCount);
      final completedTarget =
          notifier.dailyQuests.firstWhere((q) => q.id == targetQuest.id);

      expect(completedTarget.isCompleted, isTrue);
      expect(completedTarget.canClaim, isTrue);
    });

    test(
        'claimQuestReward awards Sparks, marks claimed, and prevents duplicate claims',
        () {
      final clock = FakeGameClock();
      final container = ProviderContainer(
        overrides: [
          clockedFerrisGameOverride(
            storage: FerrisSessionStorage(),
            clock: clock,
          ),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);
      final initialSparks = container.read(ferrisGameProvider).sparks;
      final targetQuest = notifier.dailyQuests.first;

      // Incomplete quest cannot be claimed
      expect(notifier.claimQuestReward(targetQuest.id), isFalse);
      expect(container.read(ferrisGameProvider).sparks, equals(initialSparks));

      // Complete quest
      notifier.recordQuestProgress(
          targetQuest.category, targetQuest.targetCount);
      expect(
          notifier.dailyQuests
              .firstWhere((q) => q.id == targetQuest.id)
              .canClaim,
          isTrue);

      // Claim quest
      final claimed = notifier.claimQuestReward(targetQuest.id);
      expect(claimed, isTrue);

      final nextSparks = container.read(ferrisGameProvider).sparks;
      expect(nextSparks, equals(initialSparks + targetQuest.rewardSparks));

      final claimedQuest =
          notifier.dailyQuests.firstWhere((q) => q.id == targetQuest.id);
      expect(claimedQuest.isClaimed, isTrue);
      expect(claimedQuest.canClaim, isFalse);

      // Duplicate claim must be rejected
      expect(notifier.claimQuestReward(targetQuest.id), isFalse);
      expect(container.read(ferrisGameProvider).sparks, equals(nextSparks));
    });

    test(
        'claimDailyStreakBonus awards Sparks and prevents duplicate claim today',
        () {
      final clock = FakeGameClock();
      final container = ProviderContainer(
        overrides: [
          clockedFerrisGameOverride(
            storage: FerrisSessionStorage(),
            clock: clock,
          ),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);
      final initialSparks = container.read(ferrisGameProvider).sparks;
      final expectedBonus = notifier.streakState.streakBonusSparks;

      expect(notifier.claimDailyStreakBonus(), isTrue);
      expect(container.read(ferrisGameProvider).sparks,
          equals(initialSparks + expectedBonus));
      expect(notifier.streakState.isBonusClaimedToday, isTrue);
      expect(notifier.streakState.canClaimBonus, isFalse);

      // Duplicate claim today rejected
      expect(notifier.claimDailyStreakBonus(), isFalse);
    });

    test(
        'advancing clock across days rolls over quests and updates streak in notifier',
        () {
      final clock = FakeGameClock();
      final container = ProviderContainer(
        overrides: [
          clockedFerrisGameOverride(
            storage: FerrisSessionStorage(),
            clock: clock,
          ),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);
      expect(notifier.claimDailyStreakBonus(), isTrue);
      expect(notifier.streakState.streakDays, equals(1));
      expect(notifier.streakState.isBonusClaimedToday, isTrue);

      // Advance clock by 1 day
      clock.advance(const Duration(days: 1));

      expect(notifier.streakState.streakDays, equals(2));
      expect(notifier.streakState.isBonusClaimedToday, isFalse);
      expect(notifier.streakState.canClaimBonus, isTrue);
      expect(notifier.streakState.streakBonusSparks, equals(10));
    });

    test(
        'recordQuestProgress with eventKind only updates exact matching template',
        () {
      final clock = FakeGameClock();
      final container = ProviderContainer(
        overrides: [
          clockedFerrisGameOverride(
            storage: FerrisSessionStorage(),
            clock: clock,
          ),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);
      final List<DailyQuest> quests = notifier.dailyQuests;
      for (final DailyQuest q in quests) {
        final DailyQuestEventKind mismatched = switch (q.category) {
          DailyQuestCategory.reef => q.id.endsWith('_reef_pearls')
              ? DailyQuestEventKind.reefTideRunCompleted
              : DailyQuestEventKind.reefPearlsRefined,
          DailyQuestCategory.arcade => q.id.endsWith('_arcade_score')
              ? DailyQuestEventKind.arcadeComboReached
              : DailyQuestEventKind.arcadeScoreReached,
          DailyQuestCategory.pocket => q.id.endsWith('_pocket_battle_win')
              ? DailyQuestEventKind.pocketWildCaught
              : DailyQuestEventKind.pocketBattleWon,
          DailyQuestCategory.sanctuary =>
            q.id.endsWith('_sanctuary_feed_treats')
                ? DailyQuestEventKind.sanctuaryRaveOrZoomies
                : DailyQuestEventKind.sanctuarySnackFed,
        };
        notifier.recordQuestProgress(q.category, 5, eventKind: mismatched);
        final after = notifier.dailyQuests.firstWhere((e) => e.id == q.id);
        expect(after.currentCount, equals(0));
      }
    });
  });

  group('L156.F.1: FerrisDailyQuestsDialog UI & D-pad Navigation', () {
    testWidgets('Renders Game Boy LCD header, streak badge, and 3 quest cards',
        (tester) async {
      final clock = FakeGameClock();
      final storage = FerrisSessionStorage();

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            clockedFerrisGameOverride(
              storage: storage,
              clock: clock,
            ),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: FerrisDailyQuestsDialog(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(
          find.byKey(const Key('ferris_daily_quests_dialog')), findsOneWidget);
      expect(find.text(FerrisDailyQuestConstants.dialogTitle), findsOneWidget);
      expect(find.byKey(const Key('daily_streak_badge')), findsOneWidget);
      expect(
          find.byKey(const Key('daily_streak_claim_button')), findsOneWidget);
      expect(find.byKey(const Key('daily_quest_card_0')), findsOneWidget);
      expect(find.byKey(const Key('daily_quest_card_1')), findsOneWidget);
      expect(find.byKey(const Key('daily_quest_card_2')), findsOneWidget);
      expect(
          find.byKey(const Key('daily_quests_close_button')), findsOneWidget);
    });

    testWidgets('D-pad Down / Up navigates focus and A button triggers claims',
        (tester) async {
      final clock = FakeGameClock();
      final storage = FerrisSessionStorage();

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            clockedFerrisGameOverride(
              storage: storage,
              clock: clock,
            ),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: FerrisDailyQuestsDialog(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Focus starts on streak bonus banner (index 0)
      // Press A button (Enter) to claim streak bonus
      await tester.sendKeyEvent(LogicalKeyboardKey.enter);
      await tester.pumpAndSettle();

      expect(find.textContaining(FerrisDailyQuestConstants.bonusClaimedLabel),
          findsOneWidget);

      // Press Down arrow to move focus to Quest 0 (index 1)
      await tester.sendKeyEvent(LogicalKeyboardKey.arrowDown);
      await tester.pumpAndSettle();

      // Press Down arrow to move focus to Quest 1 (index 2)
      await tester.sendKeyEvent(LogicalKeyboardKey.arrowDown);
      await tester.pumpAndSettle();

      // Press Up arrow to return focus to Quest 0 (index 1)
      await tester.sendKeyEvent(LogicalKeyboardKey.arrowUp);
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('daily_quest_card_0')), findsOneWidget);
    });

    testWidgets('B button (Escape) dismisses dialog', (tester) async {
      final clock = FakeGameClock();
      final storage = FerrisSessionStorage();

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            clockedFerrisGameOverride(
              storage: storage,
              clock: clock,
            ),
          ],
          child: MaterialApp(
            home: Builder(
              builder: (ctx) => Scaffold(
                body: ElevatedButton(
                  key: const Key('open_dialog_button'),
                  onPressed: () => FerrisDailyQuestsDialog.show(ctx),
                  child: const Text('OPEN'),
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Open dialog
      await tester.tap(find.byKey(const Key('open_dialog_button')));
      await tester.pumpAndSettle();

      expect(
          find.byKey(const Key('ferris_daily_quests_dialog')), findsOneWidget);

      // Press Escape (B button)
      await tester.sendKeyEvent(LogicalKeyboardKey.escape);
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('ferris_daily_quests_dialog')), findsNothing);
    });
  });
}
