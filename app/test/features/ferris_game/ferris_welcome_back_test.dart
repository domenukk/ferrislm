import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_welcome_back_card.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'ferris_game_test_harness.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('L156.F.3: Welcome Back Models & Anti-Exploit Clamp', () {
    test('sanitizeElapsedDelta clamps future clock tampering to 8 hours max',
        () {
      const int baselineMs = 1700000000000;
      // 10 days in the future (864,000,000 ms)
      const int futureJumpMs = baselineMs + 10 * 24 * 3600 * 1000;

      final int sanitizedDelta = sanitizeElapsedDelta(futureJumpMs, baselineMs);
      expect(
        sanitizedDelta,
        equals(FerrisWelcomeBackConstants.kMaxOfflineCatchupMs),
        reason:
            'Future clock jumps must clamp strictly to 8 hours (28,800,000 ms)',
      );

      // Exactly 8 hours in future
      const int exact8HoursMs =
          baselineMs + FerrisWelcomeBackConstants.kMaxOfflineCatchupMs;
      expect(
        sanitizeElapsedDelta(exact8HoursMs, baselineMs),
        equals(FerrisWelcomeBackConstants.kMaxOfflineCatchupMs),
      );

      // Normal 30 minutes in future (1,800,000 ms)
      const int normal30MinMs = baselineMs + 30 * 60 * 1000;
      expect(
        sanitizeElapsedDelta(normal30MinMs, baselineMs),
        equals(30 * 60 * 1000),
      );
    });

    test('sanitizeElapsedDelta clamps backwards clock tampering to 0', () {
      const int baselineMs = 1700000000000;
      // 1 hour in the past
      const int pastTimeMs = baselineMs - 3600 * 1000;

      final int sanitizedDelta = sanitizeElapsedDelta(pastTimeMs, baselineMs);
      expect(
        sanitizedDelta,
        equals(0),
        reason: 'Backwards clock movement must return 0 delta',
      );
    });

    test(
        'While you waited reward calculations scale and clamp deterministically',
        () {
      // Tokens -> Shells (50 tokens = 1 shell, cap = 100 shells)
      expect(
          FerrisWelcomeBackConstants.calculateWaitedShellsReward(0), equals(0));
      expect(FerrisWelcomeBackConstants.calculateWaitedShellsReward(49),
          equals(0));
      expect(FerrisWelcomeBackConstants.calculateWaitedShellsReward(50),
          equals(1));
      expect(FerrisWelcomeBackConstants.calculateWaitedShellsReward(100),
          equals(2));
      expect(FerrisWelcomeBackConstants.calculateWaitedShellsReward(500),
          equals(10));
      expect(FerrisWelcomeBackConstants.calculateWaitedShellsReward(5000),
          equals(100));
      expect(FerrisWelcomeBackConstants.calculateWaitedShellsReward(10000),
          equals(100));

      // Seconds -> Sparks (10 seconds = 1 spark, cap = 25 sparks)
      expect(
          FerrisWelcomeBackConstants.calculateWaitedSparksReward(0), equals(0));
      expect(
          FerrisWelcomeBackConstants.calculateWaitedSparksReward(9), equals(0));
      expect(FerrisWelcomeBackConstants.calculateWaitedSparksReward(10),
          equals(1));
      expect(FerrisWelcomeBackConstants.calculateWaitedSparksReward(50),
          equals(5));
      expect(FerrisWelcomeBackConstants.calculateWaitedSparksReward(250),
          equals(25));
      expect(FerrisWelcomeBackConstants.calculateWaitedSparksReward(600),
          equals(25));
    });

    test(
        'WelcomeBackReport model maintains immutability, totals and value equality',
        () {
      final reportA = WelcomeBackReport.create(
        offlineElapsed: const Duration(hours: 1),
        energyRefilled: 0.5,
        dailyTideReady: true,
        dailyQuestsReady: true,
        streakDays: 3,
        streakBonusSparks: 15,
        streamTokensWaited: 200,
        streamSecondsWaited: 40,
        metroShellsReward: 50,
        metroSparksReward: 10,
      );

      expect(reportA.waitedShellsReward, equals(4)); // 200 ~/ 50
      expect(reportA.waitedSparksReward, equals(4)); // 40 ~/ 10
      expect(reportA.totalShellsEarned, equals(54)); // 4 + 50
      expect(reportA.totalSparksEarned, equals(14)); // 4 + 10

      final reportB = WelcomeBackReport.create(
        offlineElapsed: const Duration(hours: 1),
        energyRefilled: 0.5,
        dailyTideReady: true,
        dailyQuestsReady: true,
        streakDays: 3,
        streakBonusSparks: 15,
        streamTokensWaited: 200,
        streamSecondsWaited: 40,
        metroShellsReward: 50,
        metroSparksReward: 10,
      );

      expect(reportA, equals(reportB));
      expect(reportA.hashCode, equals(reportB.hashCode));
    });
  });

  group('L156.F.3: Double Credit & Save-Slot Timestamp Anti-Exploit', () {
    test(
        'Artificial minFloorDuration double credit is eliminated on minimize and resume',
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
      final t0 = DateTime.utc(2026, 10, 1, 12, 0, 0);

      // Start game and open overlay at t0
      notifier.openFullScreenGame(nowOverride: t0);
      final int initialTokens =
          container.read(ferrisGameProvider).computeTokens;
      final int initialSparks = container.read(ferrisGameProvider).goldenSparks;

      // Minimize to chat at exactly t0 (0 elapsed time)
      notifier.pauseAndMinimizeToChat(nowOverride: t0);

      // Immediately re-open overlay at exactly t0 (0 elapsed time)
      notifier.openFullScreenGame(nowOverride: t0);

      final int afterTokens = container.read(ferrisGameProvider).computeTokens;
      final int afterSparks = container.read(ferrisGameProvider).goldenSparks;

      // ZERO artificial minFloorDuration double credit must be awarded
      expect(
        afterTokens,
        equals(initialTokens),
        reason:
            'Immediate minimize and open with 0s elapsed must award 0 double credit tokens',
      );
      expect(
        afterSparks,
        equals(initialSparks),
        reason:
            'Immediate minimize and open with 0s elapsed must award 0 double credit sparks',
      );
    });

    test('10-day future timestamp exploit is clamped to 8 hours maximum yield',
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
      final t0 = DateTime.utc(2026, 10, 1, 12, 0, 0);

      notifier.openFullScreenGame(nowOverride: t0);
      notifier.pauseAndMinimizeToChat(nowOverride: t0);

      // Advance by 10 days (exploit attempt)
      final t10Days = t0.add(const Duration(days: 10));
      final yieldResult = notifier.applyElapsedTimeYield(nowOverride: t10Days);

      // The 8-hour max catchup rate in ticks
      final int maxExpectedTicks =
          (FerrisWelcomeBackConstants.kMaxOfflineCatchupMs ~/
              FerrisGameConstants.defaultTickIntervalMs);

      expect(
        yieldResult.equivalentTicks,
        lessThanOrEqualTo(maxExpectedTicks + 1),
        reason:
            'Equivalent ticks must not exceed 8 hours cap despite 10-day clock jump',
      );
    });

    test(
        'Backwards clock jump returns 0 yield and resets baseline to current time',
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
      final t0 = DateTime.utc(2026, 10, 1, 12, 0, 0);

      notifier.openFullScreenGame(nowOverride: t0);
      notifier.pauseAndMinimizeToChat(nowOverride: t0);

      // Set clock 2 hours in the past
      final tPast = t0.subtract(const Duration(hours: 2));
      final yieldResult = notifier.applyElapsedTimeYield(nowOverride: tPast);

      expect(yieldResult.earnedPearls, equals(0));
      expect(yieldResult.earnedSparks, equals(0));
      expect(yieldResult.equivalentTicks, equals(0));
      expect(
        container.read(ferrisGameProvider).lastActiveEpochMs,
        equals(tPast.millisecondsSinceEpoch),
      );
    });
  });

  group('L156.F.3: Inactive Chat Streaming & WelcomeBackReport Lifecycle', () {
    test(
        'Tokens and duration streamed while inactive generate report and award on dismiss',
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
      final t0 = DateTime.utc(2026, 10, 1, 12, 0, 0);

      notifier.openFullScreenGame(nowOverride: t0);
      final int initialTokens =
          container.read(ferrisGameProvider).computeTokens;
      final int initialSparks = container.read(ferrisGameProvider).goldenSparks;

      // Minimize to chat
      notifier.pauseAndMinimizeToChat(nowOverride: t0);

      // Record streaming activity while inactive: 300 tokens, 30 seconds
      notifier.recordStreamingActivityWhileInactive(
        tokens: 300,
        durationSeconds: 30,
      );

      expect(notifier.tokensStreamedWhileInactive, equals(300));
      expect(notifier.streamSecondsWhileInactive, equals(30));
      expect(notifier.hasPendingWelcomeReport, isTrue);

      // Resume game after 2 minutes (absence < 15 min, but hasPendingWelcomeReport is true)
      final tResume = t0.add(const Duration(minutes: 2));
      notifier.openFullScreenGame(nowOverride: tResume);

      final report = container.read(welcomeBackReportProvider);
      expect(report, isNotNull);
      expect(report!.streamTokensWaited, equals(300));
      expect(report.streamSecondsWaited, equals(30));
      expect(report.waitedShellsReward, equals(6)); // 300 ~/ 50
      expect(report.waitedSparksReward, equals(3)); // 30 ~/ 10
      expect(report.dailyTideReady, isTrue);
      expect(report.dailyQuestsReady, isTrue);

      // Dismiss report: awards waited rewards and clears pending report
      notifier.dismissWelcomeBackReport();

      expect(container.read(welcomeBackReportProvider), isNull);
      expect(notifier.tokensStreamedWhileInactive, equals(0));
      expect(notifier.streamSecondsWhileInactive, equals(0));
      expect(notifier.hasPendingWelcomeReport, isFalse);

      final int afterTokens = container.read(ferrisGameProvider).computeTokens;
      final int afterSparks = container.read(ferrisGameProvider).goldenSparks;

      expect(afterTokens, greaterThanOrEqualTo(initialTokens + 6));
      expect(afterSparks, greaterThanOrEqualTo(initialSparks + 3));

      // Second dismiss does not double-award
      notifier.dismissWelcomeBackReport();
      expect(container.read(ferrisGameProvider).computeTokens,
          equals(afterTokens));
    });

    test(
        'Absence exceeding 15 minutes automatically generates WelcomeBackReport',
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
      final t0 = DateTime.utc(2026, 10, 1, 12, 0, 0);

      notifier.openFullScreenGame(nowOverride: t0);
      notifier.pauseAndMinimizeToChat(nowOverride: t0);

      // 20 minutes absence (> 15 minutes threshold)
      final t20Min = t0.add(const Duration(minutes: 20));
      notifier.openFullScreenGame(nowOverride: t20Min);

      final report = container.read(welcomeBackReportProvider);
      expect(report, isNotNull);
      expect(report!.offlineElapsed.inMinutes, equals(20));
      expect(report.dailyTideReady, isTrue);
      expect(report.dailyQuestsReady, isTrue);
    });
  });

  group('L156.F.3: FerrisWelcomeBackCard UI & D-Pad Navigation', () {
    testWidgets(
        'Renders header, 4 status badges, while you waited box, and claim button',
        (tester) async {
      final report = WelcomeBackReport.create(
        offlineElapsed: const Duration(minutes: 42),
        energyRefilled: 1.0,
        dailyTideReady: true,
        dailyQuestsReady: true,
        streakDays: 5,
        streakBonusSparks: 25,
        streamTokensWaited: 450,
        streamSecondsWaited: 60,
        metroShellsReward: 80,
        metroSparksReward: 12,
      );

      bool dismissed = false;

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: FerrisWelcomeBackCard(
                report: report,
                onDismiss: () => dismissed = true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Header
      expect(find.text(FerrisWelcomeBackCardConstants.headerTitle),
          findsOneWidget);

      // Badges
      expect(find.byKey(FerrisWelcomeBackCardConstants.badgeEnergyKey),
          findsOneWidget);
      expect(find.text(FerrisWelcomeBackCardConstants.energy100Badge),
          findsOneWidget);
      expect(find.byKey(FerrisWelcomeBackCardConstants.badgeTideKey),
          findsOneWidget);
      expect(find.text(FerrisWelcomeBackCardConstants.dailyTideBadge),
          findsOneWidget);
      expect(find.byKey(FerrisWelcomeBackCardConstants.badgeQuestsKey),
          findsOneWidget);
      expect(find.text(FerrisWelcomeBackCardConstants.questsBadge),
          findsOneWidget);
      expect(find.byKey(FerrisWelcomeBackCardConstants.badgeStreakKey),
          findsOneWidget);
      expect(find.text('🔥 Day 5'), findsOneWidget);

      // While You Waited Box
      expect(find.byKey(FerrisWelcomeBackCardConstants.whileYouWaitedBoxKey),
          findsOneWidget);
      expect(find.textContaining('450 tokens streamed (60s)'), findsOneWidget);

      // Claim button tap interaction
      final claimBtn =
          find.byKey(FerrisWelcomeBackCardConstants.claimButtonKey);
      expect(claimBtn, findsOneWidget);

      await tester.tap(claimBtn);
      await tester.pumpAndSettle();
      expect(dismissed, isTrue);
    });

    testWidgets(
        'D-pad A (Enter / Space / KeyA / KeyZ) triggers claim and dismisses',
        (tester) async {
      final report = WelcomeBackReport.create(
        offlineElapsed: const Duration(minutes: 15),
        energyRefilled: 0.8,
        dailyTideReady: true,
        dailyQuestsReady: true,
        streakDays: 2,
        streakBonusSparks: 10,
        streamTokensWaited: 100,
        streamSecondsWaited: 20,
        metroShellsReward: 20,
        metroSparksReward: 4,
      );

      int dismissCount = 0;

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: FerrisWelcomeBackCard(
                report: report,
                onDismiss: () => dismissCount++,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // D-Pad Enter
      await tester.sendKeyEvent(LogicalKeyboardKey.enter);
      await tester.pumpAndSettle();
      expect(dismissCount, equals(1));

      // D-Pad Space
      await tester.sendKeyEvent(LogicalKeyboardKey.space);
      await tester.pumpAndSettle();
      expect(dismissCount, equals(2));

      // D-Pad KeyA
      await tester.sendKeyEvent(LogicalKeyboardKey.keyA);
      await tester.pumpAndSettle();
      expect(dismissCount, equals(3));
    });

    testWidgets(
      'Status badges are strictly conditional on actual WelcomeBackReport fields',
      (tester) async {
        final emptyReport = WelcomeBackReport.create(
          offlineElapsed: const Duration(minutes: 20),
          energyRefilled: 0.0,
          dailyTideReady: false,
          dailyQuestsReady: false,
          streakDays: 0,
          streakBonusSparks: 0,
          streamTokensWaited: 0,
          streamSecondsWaited: 0,
          metroShellsReward: 10,
          metroSparksReward: 0,
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: FerrisWelcomeBackCard(report: emptyReport),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(FerrisWelcomeBackCardConstants.badgeEnergyKey),
            findsNothing);
        expect(find.byKey(FerrisWelcomeBackCardConstants.badgeTideKey),
            findsNothing);
        expect(find.byKey(FerrisWelcomeBackCardConstants.badgeQuestsKey),
            findsNothing);
        expect(find.byKey(FerrisWelcomeBackCardConstants.badgeStreakKey),
            findsNothing);
      },
    );
  });
}
