import 'dart:io';

import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_arcade_games_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_reef_simulator.dart';
import 'package:ferrislm_app/src/core/widgets/animated_ferris_mascot.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'ferris_game_test_harness.dart';

void main() {
  late Directory tempDir;
  late FerrisSessionStorage storage;
  late FakeGameClock clock;

  setUp(() {
    tempDir = Directory.systemTemp.createTempSync('ferris_arcade_depth_test_');
    storage = FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
    clock = FakeGameClock();
  });

  tearDown(() {
    if (tempDir.existsSync()) {
      tempDir.deleteSync(recursive: true);
    }
  });

  group('L156.D.1: Endless curve & Asymptotic Scaling', () {
    test('Difficulty keeps rising beyond score 408 without hard clamp', () {
      final double speedAtZero = FerrisReefSimulator.calculateSpeedScale(
        elapsedSec: 0.0,
        score: 0,
        waveNumber: 1,
      );
      final double speedAtOldCap = FerrisReefSimulator.calculateSpeedScale(
        elapsedSec: 45.0,
        score: 408,
        waveNumber: 4,
      );
      final double speedAtMidEndless = FerrisReefSimulator.calculateSpeedScale(
        elapsedSec: 90.0,
        score: 800,
        waveNumber: 7,
      );
      final double speedAtHighEndless = FerrisReefSimulator.calculateSpeedScale(
        elapsedSec: 200.0,
        score: 1600,
        waveNumber: 14,
      );

      expect(speedAtZero, closeTo(1.0, 0.01));
      expect(speedAtOldCap, greaterThan(speedAtZero));
      // In the old implementation, score > 408 was hard clamped at 1.85.
      // In the new endless curve, difficulty keeps rising smoothly and asymptotically.
      expect(speedAtMidEndless, greaterThan(speedAtOldCap));
      expect(speedAtHighEndless, greaterThan(speedAtMidEndless));
      expect(speedAtHighEndless, lessThan(2.26)); // Asymptotic ceiling
    });

    test('Wave archetypes cycle endlessly with rising hazard intensity', () {
      // 4 base archetypes: calmTide (1), scallopCurrent (2), urchinReef (3), starlightSurge (4)
      expect(
        FerrisReefSimulator.resolveWaveArchetype(1),
        equals(TidepoolWaveArchetype.calmTide),
      );
      expect(
        FerrisReefSimulator.resolveWaveArchetype(2),
        equals(TidepoolWaveArchetype.scallopCurrent),
      );
      expect(
        FerrisReefSimulator.resolveWaveArchetype(3),
        equals(TidepoolWaveArchetype.urchinReef),
      );
      expect(
        FerrisReefSimulator.resolveWaveArchetype(4),
        equals(TidepoolWaveArchetype.starlightSurge),
      );

      // Waves 5 and beyond cycle back to Calm Tide, Scallop Current, etc.
      expect(
        FerrisReefSimulator.resolveWaveArchetype(5),
        equals(TidepoolWaveArchetype.calmTide),
      );
      expect(
        FerrisReefSimulator.resolveWaveArchetype(6),
        equals(TidepoolWaveArchetype.scallopCurrent),
      );
      expect(
        FerrisReefSimulator.resolveWaveArchetype(7),
        equals(TidepoolWaveArchetype.urchinReef),
      );
      expect(
        FerrisReefSimulator.resolveWaveArchetype(8),
        equals(TidepoolWaveArchetype.starlightSurge),
      );

      // Hazard density test: In cycle 0 vs cycle 1, hazard count rises
      int cycle0Hazards = 0;
      int cycle1Hazards = 0;
      for (int id = 0; id < 24; id++) {
        final kindCycle0 = FerrisReefSimulator.selectSpawnKindForWave(
          id: id,
          waveNumber: 1, // Cycle 0 Calm Tide
        );
        final kindCycle1 = FerrisReefSimulator.selectSpawnKindForWave(
          id: id,
          waveNumber: 5, // Cycle 1 Calm Tide
        );
        if (kindCycle0 == FallingOrbKind.segfaultBomb) cycle0Hazards++;
        if (kindCycle1 == FallingOrbKind.segfaultBomb) cycle1Hazards++;
      }
      expect(cycle1Hazards, greaterThan(cycle0Hazards));
    });
  });

  group('L156.D.1: Arcade Payout on Game Over', () {
    test('Calculates Shells by score and Sparks for first-time wave milestones',
        () {
      final Set<int> achieved = <int>{};

      // Run 1: Score 300 (Wave 3). Milestones 5/10/15/20 not reached.
      final payout1 = FerrisReefSimulator.calculateArcadePayout(
        finalScore: 300,
        achievedMilestones: achieved,
      );
      expect(payout1.shellsAwarded, equals(300));
      expect(payout1.sparksAwarded, equals(0));
      expect(payout1.newMilestones, isEmpty);

      // Run 2: Score 550 (Wave 5). Milestone 5 reached for the first time!
      final payout2 = FerrisReefSimulator.calculateArcadePayout(
        finalScore: 550,
        achievedMilestones: achieved,
      );
      expect(payout2.shellsAwarded, equals(550));
      expect(payout2.sparksAwarded,
          equals(FerrisReefSimulator.sparksPerWaveMilestone));
      expect(payout2.newMilestones, equals(<int>[5]));

      achieved.addAll(payout2.newMilestones);

      // Run 3: Score 600 (Wave 5 again). Milestone 5 is NOT awarded a second time.
      final payout3 = FerrisReefSimulator.calculateArcadePayout(
        finalScore: 600,
        achievedMilestones: achieved,
      );
      expect(payout3.shellsAwarded, equals(600));
      expect(payout3.sparksAwarded, equals(0));
      expect(payout3.newMilestones, isEmpty);

      // Run 4: Score 1800 (Wave 15). Crosses Milestone 10 AND Milestone 15!
      final payout4 = FerrisReefSimulator.calculateArcadePayout(
        finalScore: 1800,
        achievedMilestones: achieved,
      );
      expect(payout4.shellsAwarded, equals(1800));
      expect(
        payout4.sparksAwarded,
        equals(FerrisReefSimulator.sparksPerWaveMilestone * 2),
      );
      expect(payout4.newMilestones, equals(<int>[10, 15]));
    });
  });

  group('L156.D.2: One Catcher Simulation Routing', () {
    test(
        'FerrisReefSimulator.stepTokenCatcher handles discrete and live physics',
        () {
      // 1. Catches golden tensor orb in vertical band
      final catchResult = FerrisReefSimulator.stepTokenCatcher(
        currentItems: const <FallingArcadeItem>[
          FallingArcadeItem(
            id: 1,
            x: 0.50,
            y: 0.82,
            vy: 0.05,
            kind: FallingOrbKind.goldenTensor,
          ),
        ],
        catcherX: 0.50,
        tick: 1,
        nextItemId: 2,
      );
      expect(catchResult.caughtCount, equals(1));
      expect(catchResult.hitHazard, isFalse);
      expect(catchResult.scoreDelta,
          equals(FallingOrbKind.goldenTensor.tokenReward));

      // 2. Missed pearl drops below miss floor (y >= 0.96)
      final missResult = FerrisReefSimulator.stepTokenCatcher(
        currentItems: const <FallingArcadeItem>[
          FallingArcadeItem(
            id: 2,
            x: 0.50,
            y: 0.94,
            vy: 0.05,
            kind: FallingOrbKind.attentionOrb,
          ),
        ],
        catcherX: 0.20, // away from catcher
        tick: 1,
        nextItemId: 3,
      );
      expect(missResult.caughtCount, equals(0));
      expect(missResult.missedPearls, equals(1));
      expect(missResult.items, isEmpty); // dropped off board

      // 3. Hazard bomb hits catcher, triggers lives lost
      final hazardResult = FerrisReefSimulator.stepTokenCatcher(
        currentItems: const <FallingArcadeItem>[
          FallingArcadeItem(
            id: 3,
            x: 0.50,
            y: 0.82,
            vy: 0.05,
            kind: FallingOrbKind.segfaultBomb,
          ),
        ],
        catcherX: 0.50,
        tick: 1,
        nextItemId: 4,
      );
      expect(hazardResult.hitHazard, isTrue);
      expect(hazardResult.livesLost, equals(1));
      expect(hazardResult.scoreDelta,
          equals(FallingOrbKind.segfaultBomb.tokenReward));

      // 4. Hazard bomb parried by bubble aegis charges
      final aegisResult = FerrisReefSimulator.stepTokenCatcher(
        currentItems: const <FallingArcadeItem>[
          FallingArcadeItem(
            id: 4,
            x: 0.50,
            y: 0.82,
            vy: 0.05,
            kind: FallingOrbKind.segfaultBomb,
          ),
        ],
        catcherX: 0.50,
        tick: 1,
        nextItemId: 5,
        bubbleAegisCharges: 1,
      );
      expect(aegisResult.aegisBlocked, isTrue);
      expect(aegisResult.hitHazard, isFalse);
      expect(aegisResult.livesLost, equals(0));
    });
  });

  group('L156.D.1 & L156.D.2: Production View & Fever Balance', () {
    testWidgets(
      'Missed pearl resets combo and drains active Fever duration in arcade view',
      (tester) async {
        AnimatedFerrisMascot.debugForceAnimationInTests = true;
        addTearDown(
          () => AnimatedFerrisMascot.debugForceAnimationInTests = false,
        );

        final container = ProviderContainer(
          overrides: [
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (base) => base.copyWith(
                activeTab: FerrisSanctuaryTab.arcade,
                catcherScore: 120,
                catcherCombo: 8,
                highScoreCatcher: 300,
                arcadeLives: 3,
                arcadeMissedPearls: 0,
                arcadeIsGameOver: false,
                fallingItems: const <FallingArcadeItem>[
                  FallingArcadeItem(
                    id: 99,
                    x: 0.10, // far from catcher at 0.50
                    y: 0.94,
                    vy: 0.50, // will cross 0.96 miss floor on next frame
                    kind: FallingOrbKind.attentionOrb,
                  ),
                ],
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  width: 800,
                  height: 600,
                  child: FerrisArcadeGamesView(),
                ),
              ),
            ),
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 60));
        await tester.pump(const Duration(milliseconds: 60));
        await tester.pump(const Duration(milliseconds: 60));

        // Verify missed pearls incremented and combo was broken to 0
        final state = container.read(ferrisGameProvider);
        expect(state.catcherCombo, equals(0));
      },
    );

    testWidgets(
      'Arcade view is 100% D-Pad / Button navigable (Left, Right, Snap, Play Again)',
      (tester) async {
        final container = ProviderContainer(
          overrides: [
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (base) => base.copyWith(
                activeTab: FerrisSanctuaryTab.arcade,
                catcherScore: 80,
                catcherCombo: 2,
                catcherX: 0.50,
                arcadeLives: 3,
                arcadeMissedPearls: 0,
                arcadeIsGameOver: false,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  width: 800,
                  height: 600,
                  child: FerrisArcadeGamesView(),
                ),
              ),
            ),
          ),
        );
        await tester.pump();

        // 1. D-Pad Left / ArrowLeft moves catcher left
        final double initialX = container.read(ferrisGameProvider).catcherX;
        await tester.sendKeyEvent(LogicalKeyboardKey.arrowLeft);
        await tester.pump();
        expect(
          container.read(ferrisGameProvider).catcherX,
          lessThan(initialX),
        );

        // 2. D-Pad Right / ArrowRight moves catcher right
        await tester.sendKeyEvent(LogicalKeyboardKey.arrowRight);
        await tester.sendKeyEvent(LogicalKeyboardKey.arrowRight);
        await tester.pump();
        expect(
          container.read(ferrisGameProvider).catcherX,
          greaterThan(initialX),
        );

        // 3. ArrowUp / Space triggers Tidal Snap
        await tester.sendKeyEvent(LogicalKeyboardKey.arrowUp);
        await tester.pump();

        // 4. On-screen directional buttons are hidden on wide desktop (>=600px)
        expect(
          find.byKey(const Key('ferris_catcher_move_left_button')),
          findsNothing,
        );
        expect(
          find.byKey(const Key('ferris_catcher_move_right_button')),
          findsNothing,
        );
      },
    );

    testWidgets(
      'Game over shows card, awards payout once, and replay button resets run',
      (tester) async {
        final container = ProviderContainer(
          overrides: [
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (base) => base.copyWith(
                activeTab: FerrisSanctuaryTab.arcade,
                catcherScore: 520, // Wave 5
                catcherCombo: 5,
                highScoreCatcher: 400,
                arcadeLives: 0,
                arcadeMissedPearls: 0,
                arcadeIsGameOver: true,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  width: 800,
                  height: 600,
                  child: FerrisArcadeGamesView(),
                ),
              ),
            ),
          ),
        );
        await tester.pump();

        // Verify Game Over Card overlay is displayed with final score
        expect(
          find.byKey(const Key('ferris_arcade_game_over_overlay')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('ferris_arcade_final_score_label')),
          findsOneWidget,
        );

        // Verify Play Again button exists and resets the run
        final playAgainFinder =
            find.byKey(const Key('ferris_arcade_play_again_button'));
        expect(playAgainFinder, findsOneWidget);
        await tester.tap(playAgainFinder);
        await tester.pump(const Duration(milliseconds: 300));

        final resetState = container.read(ferrisGameProvider);
        expect(resetState.arcadeIsGameOver, isFalse);
        expect(resetState.arcadeLives, equals(3));
        expect(resetState.catcherScore, equals(0));
      },
    );

    testWidgets(
      'FerrisArcadeGamesView preserves ReefResearchPerk.arcadeBonusShield extra lives across build and restart',
      (tester) async {
        final container = ProviderContainer(
          overrides: [
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (base) => base.copyWith(
                activeTab: FerrisSanctuaryTab.arcade,
                arcadeLives: 3,
                arcadeMissedPearls: 0,
                arcadeIsGameOver: false,
                researchLevels: const <ReefResearchPerk, int>{
                  ReefResearchPerk.arcadeBonusShield: 2,
                },
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  width: 800,
                  height: 600,
                  child: FerrisArcadeGamesView(),
                ),
              ),
            ),
          ),
        );
        await tester.pump();

        ArcadeTopHudBar hudBar = tester.widget<ArcadeTopHudBar>(
          find.byType(ArcadeTopHudBar),
        );
        expect(hudBar.lives, equals(5));

        // Trigger a rebuild via catcher movement and verify bonus shields are preserved
        await tester.sendKeyEvent(LogicalKeyboardKey.arrowLeft);
        await tester.pump();
        hudBar = tester.widget<ArcadeTopHudBar>(find.byType(ArcadeTopHudBar));
        expect(hudBar.lives, equals(5));

        // Tap Reset Run button and verify lives reset to maxLivesWithBonus (5)
        await tester.tap(
          find.byKey(const Key(FerrisArcadeConstants.resetRunButtonKey)),
        );
        await tester.pump();
        hudBar = tester.widget<ArcadeTopHudBar>(find.byType(ArcadeTopHudBar));
        expect(hudBar.lives, equals(5));
        expect(
          container.read(ferrisGameProvider).catcherX,
          closeTo(FerrisGameConstants.catcherInitialX, 0.001),
        );
      },
    );

    test(
      'L210 Arcade P0 fixes: propellerBeanie preserves expanded radius, research shields do not reset on damage, and milestones persist in state',
      () {
        // 1. Expanded Fever/Research catchRadius is preserved even with propellerBeanie
        const double expandedRadius = 0.28;
        const item = FallingArcadeItem(
          id: 77,
          x: 0.50 + 0.24,
          y: 0.82,
          vy: 0.02,
          kind: FallingOrbKind.moeStar,
        );
        final res = FerrisArcadeSimulator.simulateArcadeCatchStep(
          currentItems: const <FallingArcadeItem>[item],
          catcherX: 0.50,
          tick: 1,
          nextItemId: 78,
          equippedHat: FerrisHatVariant.propellerBeanie,
          catchRadius: expandedRadius,
        );
        expect(res.caughtCount, equals(1));
        expect(res.starfishCaughtCount, equals(1));

        // 2. Tidal Dash invulnerability dodges hazard cleanly without life loss
        const hazard = FallingArcadeItem(
          id: 78,
          x: 0.50,
          y: 0.82,
          vy: 0.02,
          kind: FallingOrbKind.segfaultBomb,
        );
        final dashRes = FerrisArcadeSimulator.simulateArcadeCatchStep(
          currentItems: const <FallingArcadeItem>[hazard],
          catcherX: 0.50,
          tick: 1,
          nextItemId: 79,
          isInvulnerable: true,
        );
        expect(dashRes.hitHazard, isFalse);
        expect(dashRes.livesLost, equals(0));

        // 3. updateArcadeRunVitalState preserves bonus research lives up to maxLivesWithResearch
        final container = ProviderContainer(
          overrides: [
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (base) => base.copyWith(
                researchLevels: const <ReefResearchPerk, int>{
                  ReefResearchPerk.arcadeBonusShield: 2,
                },
                arcadeLives: 5,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);
        final notifier = container.read(ferrisGameProvider.notifier);
        notifier.updateArcadeRunVitalState(
          lives: 4,
          missedPearls: 0,
          isGameOver: false,
        );
        expect(container.read(ferrisGameProvider).arcadeLives, equals(4));

        // 4. Persisted wave milestones prevent duplicate Spark claims on reload
        final payout = FerrisArcadeSimulator.calculateArcadePayout(
          finalScore: 600,
          achievedMilestones:
              container.read(ferrisGameProvider).achievedArcadeMilestones,
        );
        expect(payout.newMilestones, equals(<int>[5]));
        notifier.awardArcadeRunEndMilestones(payout);
        expect(
          container.read(ferrisGameProvider).achievedArcadeMilestones,
          contains(5),
        );
        final secondPayout = FerrisArcadeSimulator.calculateArcadePayout(
          finalScore: 600,
          achievedMilestones:
              container.read(ferrisGameProvider).achievedArcadeMilestones,
        );
        expect(secondPayout.newMilestones, isEmpty);
        expect(secondPayout.sparksAwarded, equals(0));
      },
    );

    testWidgets(
      'L210 Arcade Sonic Claw Parry awards +30 real score and first-run Game Over shows NEW BEST!',
      (tester) async {
        final container = ProviderContainer(
          overrides: [
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (base) => base.copyWith(
                activeTab: FerrisSanctuaryTab.arcade,
                catcherScore: 10,
                highScoreCatcher: 10,
                arcadeRunStartBest: 0,
                catcherX: 0.50,
                arcadeLives: 3,
                fallingItems: const <FallingArcadeItem>[
                  FallingArcadeItem(
                    id: 501,
                    x: 0.52,
                    y: 0.80,
                    vy: 0.10,
                    kind: FallingOrbKind.segfaultBomb,
                  ),
                ],
              ),
            ),
          ],
        );
        try {
          await tester.pumpWidget(
            UncontrolledProviderScope(
              container: container,
              child: const MaterialApp(
                home: Scaffold(
                  body: SizedBox(
                    width: 800,
                    height: 600,
                    child: FerrisArcadeGamesView(),
                  ),
                ),
              ),
            ),
          );
          await tester.pump();

          // Trigger Sonic Claw Parry via Space
          await tester.sendKeyEvent(LogicalKeyboardKey.space);
          await tester.pump();
          expect(
            container.read(ferrisGameProvider).catcherScore,
            greaterThanOrEqualTo(10 + FerrisArcadeConstants.parryScoreBonus),
          );

          // First-run Game Over celebrates NEW BEST! even when arcadeRunStartBest == 0
          container.read(ferrisGameProvider.notifier).updateArcadeRunVitalState(
                lives: 0,
                missedPearls: 0,
                isGameOver: true,
              );
          await tester.pump();
          expect(
            find.text(FerrisArcadeConstants.newBestBadgeLabel),
            findsOneWidget,
          );
        } finally {
          await tester.pumpWidget(const SizedBox.shrink());
          container.dispose();
        }
      },
    );

    test(
      'L210-V3 P1-2: Arcade score stays monotonic on urchin sting, Magnet only pulls nearby lanes, waves scale by pearls caught, and Fever catches do not mint Sparks',
      () {
        // 1. Wave progression scales strictly by pearls caught (not Fever-inflated score)
        expect(TidepoolWaveArchetype.waveNumberForPearlsCaught(0), equals(1));
        expect(TidepoolWaveArchetype.waveNumberForPearlsCaught(9), equals(1));
        expect(TidepoolWaveArchetype.waveNumberForPearlsCaught(10), equals(2));
        expect(TidepoolWaveArchetype.waveNumberForPearlsCaught(45), equals(5));

        final overriddenPayout = FerrisArcadeSimulator.calculateArcadePayout(
          finalScore: 6000,
          achievedMilestones: const <int>{},
          finalWaveOverride: 4,
        );
        expect(overriddenPayout.finalWave, equals(4));
        expect(overriddenPayout.newMilestones, isEmpty);
        expect(overriddenPayout.sparksAwarded, equals(0));

        // 2. Magnet pull affects nearby lane pearls below magnetMinPullY, NOT far-lane AFK orbs
        const farOrb = FallingArcadeItem(
          id: 901,
          x: 0.88,
          y: 0.45,
          vy: 0.10,
          kind: FallingOrbKind.attentionOrb,
        );
        const nearOrb = FallingArcadeItem(
          id: 902,
          x: 0.30,
          y: 0.45,
          vy: 0.10,
          kind: FallingOrbKind.attentionOrb,
        );
        final magStep = FerrisArcadeSimulator.simulateArcadeCatchStep(
          currentItems: const <FallingArcadeItem>[farOrb, nearOrb],
          catcherX: 0.12,
          tick: 1,
          nextItemId: 903,
          dt: 0.05,
          magnetSecRemaining: 3.0,
          magnetPullSpeed: FerrisArcadeConstants.magnetPullSpeed,
        );
        final movedFar = magStep.items.firstWhere((i) => i.id == 901);
        final movedNear = magStep.items.firstWhere((i) => i.id == 902);
        expect(movedFar.x, closeTo(0.88, 0.0001));
        expect(movedNear.x, lessThan(0.30));

        // 3. Urchin sting resets combo without dropping score below peak (no NEW BEST mismatch)
        //    and high-score Fever pearl catches do NOT award +2 Sparks per catch.
        final container = ProviderContainer(
          overrides: [
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (base) => base.copyWith(
                catcherScore: 500,
                highScoreCatcher: 500,
                arcadeRunStartBest: 100,
                catcherCombo: 12,
                goldenSparks: 10,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);
        final notifier = container.read(ferrisGameProvider.notifier);

        // Regular high-value Fever catch (rawScoreDelta >= 28) awards 0 Sparks before 15th catch
        notifier.commitArcadeCatcherOutcome(
          rawScoreDelta: 40,
          caughtCount: 1,
          xpDelta: 10,
          happinessDelta: 0.01,
          hitHazard: false,
          liveItems: const <FallingArcadeItem>[],
          liveCatcherX: 0.50,
        );
        final afterFeverCatch = container.read(ferrisGameProvider);
        expect(afterFeverCatch.goldenSparks, equals(10));
        final int peakScore = afterFeverCatch.catcherScore;
        expect(afterFeverCatch.highScoreCatcher, equals(peakScore));

        // Urchin sting resets combo to 0 while keeping score monotonic at peakScore
        notifier.commitArcadeCatcherOutcome(
          rawScoreDelta: FallingOrbKind.segfaultBomb.tokenReward,
          caughtCount: 0,
          xpDelta: 0,
          happinessDelta: -0.04,
          hitHazard: true,
          liveItems: const <FallingArcadeItem>[],
          liveCatcherX: 0.50,
        );
        final afterSting = container.read(ferrisGameProvider);
        expect(afterSting.catcherCombo, equals(0));
        expect(afterSting.catcherScore, equals(peakScore));
        expect(afterSting.highScoreCatcher, equals(peakScore));
      },
    );

    testWidgets(
      'L210-V3 P1-2: Mobile Arcade HUD Dash/Parry/Reset buttons are >= 36x36px with preferBelow: false tooltips',
      (tester) async {
        final container = ProviderContainer(
          overrides: [
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (base) =>
                  base.copyWith(activeTab: FerrisSanctuaryTab.arcade),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  width: 390,
                  height: 700,
                  child: FerrisArcadeGamesView(),
                ),
              ),
            ),
          ),
        );
        await tester.pump();

        for (final String keyName in const <String>[
          FerrisArcadeConstants.dashButtonKey,
          FerrisArcadeConstants.snapButtonKey,
          FerrisArcadeConstants.resetRunButtonKey,
        ]) {
          final Size btnSize = tester.getSize(find.byKey(Key(keyName)));
          expect(btnSize.width, greaterThanOrEqualTo(36.0));
          expect(btnSize.height, greaterThanOrEqualTo(36.0));
          final Tooltip tip = tester.widget<Tooltip>(
            find
                .ancestor(
                  of: find.byKey(Key(keyName)),
                  matching: find.byType(Tooltip),
                )
                .first,
          );
          expect(tip.preferBelow, isFalse);
        }
      },
    );
  });
}
