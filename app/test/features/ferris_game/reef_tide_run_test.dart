import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_reef_foundry_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/reef_tide_draft_modal.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/reef_tide_run_end_card.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_reef_simulator.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/reef_tide_run.dart';

void main() {
  group('L156.B.1: Reef Foundry Tide Run Model & Physics', () {
    test(
        'Initial run spawns Cove + exactly 2 unlinked Clams + stream budget with no prebuilt grid',
        () {
      final state = TideRunState.initial(seed: 12345, initialStreams: 12);

      expect(state.week, equals(1));
      expect(state.tick, equals(0));
      expect(state.score, equals(0));
      expect(state.streamBudget, equals(12));
      expect(state.streamsUsed, equals(0));
      expect(state.outcome, equals(TideRunOutcome.inProgress));

      // Core Nest Cove at (5, 0)
      final coveTile = state.grid[FerrisGameConstants.coreNestRow]
          [FerrisGameConstants.coreNestCol];
      expect(coveTile.kind, equals(ReefNodeKind.coreNest));

      // Count harvesters (Clams) and other nodes
      int clamCount = 0;
      int emptyCount = 0;
      int conveyorCount = 0;

      for (int r = 0; r < FerrisGameConstants.gridRows; r++) {
        for (int c = 0; c < FerrisGameConstants.gridCols; c++) {
          final tile = state.grid[r][c];
          if (tile.kind == ReefNodeKind.harvester) clamCount++;
          if (tile.kind == ReefNodeKind.empty) emptyCount++;
          if (tile.kind == ReefNodeKind.conveyor) conveyorCount++;
        }
      }

      expect(clamCount, equals(TideRunConstants.startingClamsCount));
      expect(conveyorCount, equals(0)); // No prebuilt conveyor grid!
      expect(
          emptyCount,
          equals(
              FerrisGameConstants.gridRows * FerrisGameConstants.gridCols - 3));

      // Initial station queues
      expect(state.stationQueues.length, equals(3)); // 2 clams + 1 cove
    });

    test('Gate R: A run with no streams floods after 15s overflow', () {
      TideRunState state = TideRunState.initial(seed: 9999);

      // Step simulation until clams produce and station queues exceed maxCapacity
      // Each production cycle adds packets. Without streams, queue fills up.
      bool hitOverflow = false;
      for (int i = 0; i < 400; i++) {
        state = state.step(dtSeconds: 0.1);
        if (state.outcome == TideRunOutcome.pausedForDraft) {
          state = state.confirmDraftCard();
        }
        for (final q in state.stationQueues.values) {
          if (q.isOverflowing) {
            hitOverflow = true;
            break;
          }
        }
        if (state.outcome == TideRunOutcome.flooded) {
          break;
        }
      }

      expect(hitOverflow, isTrue);

      // Continue stepping with dtSeconds = 1.0 until 15s max overflow threshold is reached
      for (int i = 0; i < 30; i++) {
        state = state.step(dtSeconds: 1.0);
        if (state.outcome == TideRunOutcome.pausedForDraft) {
          state = state.confirmDraftCard();
        }
        if (state.outcome == TideRunOutcome.flooded) {
          break;
        }
      }

      expect(state.outcome, equals(TideRunOutcome.flooded));
    });

    test(
        'Gate R: Removing overflow drain fails (overflow seconds drain when queue <= capacity)',
        () {
      final queueKey = TideRunState.queueKey(1, 1);
      final initialQueues = <String, StationQueueState>{
        queueKey: const StationQueueState(
          col: 1,
          row: 1,
          queueCount: 8, // Over capacity (base capacity is 4)
          level: 1,
          overflowSeconds: 5.0,
        ),
      };

      TideRunState state = TideRunState.initial(seed: 42).copyWith(
        stationQueues: initialQueues,
      );

      // Step while overflowing increases overflowSeconds
      state = state.step(dtSeconds: 1.0);
      expect(
          state.stationQueues[queueKey]!.overflowSeconds, closeTo(6.0, 0.01));

      // Now drain the queue to below capacity (2 <= 4)
      final drainedQueues =
          Map<String, StationQueueState>.from(state.stationQueues);
      drainedQueues[queueKey] =
          drainedQueues[queueKey]!.copyWith(queueCount: 2);
      state = state.copyWith(stationQueues: drainedQueues);

      // Step 2 seconds: overflow seconds must drain down by 2.0 (from 6.0 to 4.0)
      state = state.step(dtSeconds: 2.0);
      expect(
          state.stationQueues[queueKey]!.overflowSeconds, closeTo(4.0, 0.01));

      // Step 10 seconds: drains down to floor of 0.0
      state = state.step(dtSeconds: 10.0);
      expect(state.stationQueues[queueKey]!.overflowSeconds, equals(0.0));
    });

    test('Gate R: Board-edge packet exit pays 0 and Cove delivery pays score',
        () {
      // Create a test state with 1 packet heading off the board edge (col 5, row 0 heading East)
      const edgePacket = TideRunPacket(
        id: 1,
        col: 5,
        row: 0,
        direction: GridDirection.east,
        progress: 0.9,
        value: 2.0,
      );

      final state = TideRunState.initial(seed: 1).copyWith(
        packets: <TideRunPacket>[edgePacket],
        score: 0,
      );

      // Step 0.2s: packet crosses boundary out of grid bounds (5 + 1 = 6 >= cols 6)
      final afterEdgeStep = state.step(dtSeconds: 0.2);
      expect(afterEdgeStep.packets.isEmpty, isTrue);
      expect(afterEdgeStep.score, equals(0)); // Pays 0!

      // Now test delivery into Ferris Cove at (5, 0) heading from (4, 0) East
      const deliveryPacket = TideRunPacket(
        id: 2,
        col: 4,
        row: 0,
        direction: GridDirection.east,
        progress: 0.9,
        value: 1.0,
      );

      final deliveryState = state.copyWith(
        packets: <TideRunPacket>[deliveryPacket],
        score: 0,
      );

      final afterDelivery = deliveryState.step(dtSeconds: 0.2);
      expect(afterDelivery.packets.isEmpty, isTrue);
      expect(afterDelivery.score,
          equals(TideRunConstants.packetDeliveryScore)); // 10 points
    });
  });

  group('L156.B.2: Weekly Card Draft & Build Dock Inventory', () {
    test('Ticks per week triggers draft pause and rolls 3 distinct options',
        () {
      TideRunState state = TideRunState.initial(seed: 777);

      // Step right up to ticksPerWeek - 1
      state = state.copyWith(tick: TideRunConstants.defaultTicksPerWeek - 1);
      expect(state.outcome, equals(TideRunOutcome.inProgress));

      // Next tick triggers week transition
      state = state.step(dtSeconds: 0.1);
      expect(state.outcome, equals(TideRunOutcome.pausedForDraft));
      expect(state.week, equals(2));
      expect(state.currentDraftOptions.length, equals(3));

      // Ensure 3 distinct cards are drafted
      final Set<DraftCardKind> uniqueCards = state.currentDraftOptions.toSet();
      expect(uniqueCards.length, equals(3));
    });

    test(
        'Confirming draft card adds to stream budget or owned cards and resumes run',
        () {
      TideRunState state = TideRunState.initial(seed: 123).copyWith(
        outcome: TideRunOutcome.pausedForDraft,
        currentDraftOptions: <DraftCardKind>[
          DraftCardKind.streams,
          DraftCardKind.coral,
          DraftCardKind.upgrade,
        ],
        selectedDraftIndex: 0,
      );

      // Select and confirm +5 Streams
      final confirmedStreams = state.confirmDraftCard();
      expect(confirmedStreams.outcome, equals(TideRunOutcome.inProgress));
      expect(
        confirmedStreams.streamBudget,
        equals(state.streamBudget + TideRunConstants.streamsPerDraftCard),
      );
      expect(confirmedStreams.currentDraftOptions.isEmpty, isTrue);

      // Select and confirm Coral card
      final coralState = state.selectDraftCard(1).confirmDraftCard();
      expect(coralState.outcome, equals(TideRunOutcome.inProgress));
      expect(coralState.ownedCards[DraftCardKind.coral], equals(1));
    });

    test('Gate R: Building without an owned card is rejected', () {
      final state = TideRunState.initial(seed: 555);

      // Player has 0 Coral cards
      expect(state.canPlaceCard(DraftCardKind.coral), isFalse);
      expect(state.consumeCardForPlacement(DraftCardKind.coral), isNull);

      // Grant 1 Coral card
      final withCard = state.copyWith(
        ownedCards: <DraftCardKind, int>{DraftCardKind.coral: 1},
      );
      expect(withCard.canPlaceCard(DraftCardKind.coral), isTrue);

      final consumed = withCard.consumeCardForPlacement(DraftCardKind.coral);
      expect(consumed, isNotNull);
      expect(consumed!.ownedCards[DraftCardKind.coral], equals(0));
      expect(consumed.canPlaceCard(DraftCardKind.coral), isFalse);
    });

    testWidgets(
        'ReefTideDraftModal renders cards and responds to D-pad and Confirm',
        (WidgetTester tester) async {
      int selectedIdx = 0;
      bool confirmed = false;

      final options = <DraftCardKind>[
        DraftCardKind.streams,
        DraftCardKind.coral,
        DraftCardKind.guard,
      ];

      await tester.pumpWidget(
        MaterialApp(
          home: StatefulBuilder(
            builder: (context, setState) {
              return Scaffold(
                body: ReefTideDraftModal(
                  week: 3,
                  options: options,
                  selectedIndex: selectedIdx,
                  onSelect: (idx) {
                    setState(() {
                      selectedIdx = idx;
                    });
                  },
                  onConfirm: () {
                    confirmed = true;
                  },
                ),
              );
            },
          ),
        ),
      );

      // Verify UI header, accurate Enter/Tap hint (zero broken PRESS A!), and cards
      expect(find.text('WEEK 3 TIDE SURPLUS'), findsOneWidget);
      expect(find.textContaining('PRESS A'), findsNothing);
      expect(find.textContaining('Enter / Tap to Pick'), findsWidgets);
      expect(find.byKey(const Key('reef_tide_draft_card_0')), findsOneWidget);
      expect(find.byKey(const Key('reef_tide_draft_card_1')), findsOneWidget);
      expect(find.byKey(const Key('reef_tide_draft_card_2')), findsOneWidget);

      // Tap card 1 to select
      await tester.tap(find.byKey(const Key('reef_tide_draft_card_1')));
      await tester.pumpAndSettle();
      expect(selectedIdx, equals(1));

      // Press D-pad Right arrow key
      await tester.sendKeyEvent(LogicalKeyboardKey.arrowRight);
      await tester.pumpAndSettle();
      expect(selectedIdx, equals(2));

      // Press Confirm button
      await tester.tap(find.byKey(const Key('reef_tide_draft_confirm_button')));
      await tester.pumpAndSettle();
      expect(confirmed, isTrue);
    });

    testWidgets(
        'ReefTideDraftModal renders 4 draft cards on a 360px phone without overflow',
        (WidgetTester tester) async {
      await tester.binding.setSurfaceSize(const Size(360, 780));
      tester.view.physicalSize = const Size(360, 780);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() async {
        await tester.binding.setSurfaceSize(null);
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      final List<DraftCardKind> fourOptions = <DraftCardKind>[
        DraftCardKind.streams,
        DraftCardKind.coral,
        DraftCardKind.guard,
        DraftCardKind.upgrade,
      ];

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ReefTideDraftModal(
              week: 4,
              options: fourOptions,
              selectedIndex: 0,
              onSelect: (_) {},
              onConfirm: () {},
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(tester.takeException(), isNull);
      expect(find.byKey(const Key('reef_tide_draft_card_3')), findsOneWidget);
      // Keyboard hints are hidden on narrow touch phones (< 600px)
      expect(
        find.byKey(const Key('reef_tide_draft_keyboard_hint')),
        findsNothing,
      );
      expect(find.textContaining('PRESS A'), findsNothing);
    });
  });

  group('L156.B.3: Pressure Visuals & Hazard Localization', () {
    test(
        'Gate R: Guard out of range does not clear hazard while Guard in radius 1 clears it',
        () {
      final initialGrid = List.generate(
        FerrisGameConstants.gridRows * FerrisGameConstants.gridCols,
        (i) => ReefTile(
          col: i % FerrisGameConstants.gridCols,
          row: i ~/ FerrisGameConstants.gridCols,
          kind: ReefNodeKind.empty,
        ),
      );

      // Place a Guard at (0, 0)
      initialGrid[0] = const ReefTile(
        col: 0,
        row: 0,
        kind: ReefNodeKind.turret,
      );

      // Bug at (5, 3) - out of range (radius > 1)
      const distantBug = PacketEntity(
        id: 101,
        col: 5,
        row: 3,
        isBug: true,
      );

      final stateWithDistantBug = FerrisGameState(
        gridTiles: initialGrid,
        packets: <PacketEntity>[distantBug],
        enabledAutoRules: <AutoPilotRuleKind>{},
      );

      final stepDistant = FerrisReefSimulator.stepReefGrid(
        state: stateWithDistantBug,
        initialPacketId: 200,
        nextTick: 1,
      );

      // Distant bug is NOT zapped!
      expect(stepDistant.bugsZappedDelta, equals(0));
      expect(stepDistant.packets.any((p) => p.id == 101), isTrue);

      // Bug at (1, 1) - within radius 1 of Guard at (0, 0)
      const nearBug = PacketEntity(
        id: 102,
        col: 1,
        row: 1,
        isBug: true,
      );

      final stateWithNearBug = FerrisGameState(
        gridTiles: initialGrid,
        packets: <PacketEntity>[nearBug],
        enabledAutoRules: <AutoPilotRuleKind>{},
      );

      final stepNear = FerrisReefSimulator.stepReefGrid(
        state: stateWithNearBug,
        initialPacketId: 200,
        nextTick: 1,
      );

      // Near bug IS zapped by Guard!
      expect(stepNear.bugsZappedDelta, equals(1));
      expect(stepNear.sparksEarned,
          equals(FerrisGameConstants.turretZapBonusSparks));
    });

    test(
        'Bugs reaching the Cove do not pay tokens/sparks and penalize happiness',
        () {
      final initialGrid = List.generate(
        FerrisGameConstants.gridRows * FerrisGameConstants.gridCols,
        (i) => ReefTile(
          col: i % FerrisGameConstants.gridCols,
          row: i ~/ FerrisGameConstants.gridCols,
          kind: ReefNodeKind.empty,
        ),
      );

      // Core Nest Cove at (5, 0)
      const coveCol = FerrisGameConstants.coreNestCol;
      const coveRow = FerrisGameConstants.coreNestRow;
      initialGrid[coveRow * FerrisGameConstants.gridCols + coveCol] =
          const ReefTile(
        col: coveCol,
        row: coveRow,
        kind: ReefNodeKind.coreNest,
      );

      // Bug at (4, 0) heading East with progress 0.9 (arriving at Cove on next tick)
      const arrivingBug = PacketEntity(
        id: 999,
        col: 4,
        row: 0,
        progress: 0.9,
        isBug: true,
        valueMultiplier: 1.0,
      );

      final state = FerrisGameState(
        gridTiles: initialGrid,
        packets: <PacketEntity>[arrivingBug],
        happiness: 0.80,
      );

      final step = FerrisReefSimulator.stepReefGrid(
        state: state,
        initialPacketId: 1000,
        nextTick: 1,
      );

      // Pays 0 tokens and 0 sparks
      expect(step.tokensEarned, equals(0));
      expect(step.sparksEarned, equals(0));
      expect(step.refinedCountDelta, equals(0));

      // Inflicts bugHappinessPenalty
      expect(
        step.happinessDelta,
        lessThanOrEqualTo(-FerrisGameConstants.bugHappinessPenalty),
      );
    });
  });

  group('L156.B.4: Results, maps & Daily Tide', () {
    test(
        'TideRunResults calculates 1-3 stars, XP, and Sparks based on survival and score',
        () {
      final state0 = TideRunState.initial(seed: 1).copyWith(week: 1, score: 10);
      final r0 = TideRunResults.fromRun(state: state0, previousBestScore: 20);
      expect(r0.starsEarned, equals(0));
      expect(r0.isNewBest, isFalse);

      final state1 = TideRunState.initial(seed: 1).copyWith(week: 3, score: 60);
      final r1 = TideRunResults.fromRun(state: state1, previousBestScore: 50);
      expect(r1.starsEarned, equals(1));
      expect(r1.isNewBest, isTrue);
      expect(r1.bestScore, equals(60));
      expect(r1.xpEarned, greaterThan(0));
      expect(r1.sparksEarned, greaterThan(0));

      final state2 =
          TideRunState.initial(seed: 1).copyWith(week: 5, score: 160);
      final r2 = TideRunResults.fromRun(state: state2, previousBestScore: 200);
      expect(r2.starsEarned, equals(2));
      expect(r2.isNewBest, isFalse);

      final state3 =
          TideRunState.initial(seed: 1).copyWith(week: 7, score: 350);
      final r3 = TideRunResults.fromRun(state: state3, previousBestScore: 100);
      expect(r3.starsEarned, equals(3));
      expect(r3.isNewBest, isTrue);
    });

    test(
        '3 Map Layouts have ascending star unlock thresholds and correct mechanics',
        () {
      expect(TideMapLayout.openLagoon.requiredTotalStars, equals(0));
      expect(TideMapLayout.kelpMaze.requiredTotalStars, equals(3));
      expect(TideMapLayout.ventRidge.requiredTotalStars, equals(6));

      // Kelp maze blocks stream placement on rock obstacles
      final kelpState = TideRunState.initial(
        seed: 123,
        mapLayout: TideMapLayout.kelpMaze,
      );
      final rockObstacle = TideMapLayout.kelpMaze.rockObstacles.first;
      final placedOnRock = kelpState.placeStream(
        rockObstacle.x,
        rockObstacle.y,
        GridDirection.east,
      );
      expect(placedOnRock, isNull);

      // Open Lagoon allows placement on non-rock
      final openState = TideRunState.initial(
        seed: 123,
        mapLayout: TideMapLayout.openLagoon,
      );
      final placedOnOpen = openState.placeStream(1, 1, GridDirection.east);
      expect(placedOnOpen, isNotNull);
    });

    test('DailyTide produces deterministic seed from date', () {
      final dateA = DateTime(2026, 10, 1);
      final dateB = DateTime(2026, 10, 2);
      expect(DailyTide.seedForDate(dateA), equals(20261001));
      expect(DailyTide.seedForDate(dateB), equals(20261002));
      expect(DailyTide.seedForDate(dateA),
          isNot(equals(DailyTide.seedForDate(dateB))));
    });

    testWidgets(
        'ReefTideRunEndCard renders summary, stars, and handles D-pad navigation',
        (tester) async {
      bool playAgainTapped = false;
      bool closeTapped = false;

      const results = TideRunResults(
        score: 420,
        weeksSurvived: 5,
        bestScore: 500,
        starsEarned: 2,
        xpEarned: 730,
        sparksEarned: 22,
        isNewBest: true,
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ReefTideRunEndCard(
              results: results,
              onPlayAgain: () => playAgainTapped = true,
              onClose: () => closeTapped = true,
            ),
          ),
        ),
      );
      await tester.pump();

      expect(find.text('TIDE RUN COMPLETED'), findsOneWidget);
      expect(find.text('420'), findsOneWidget);
      expect(find.text('NEW PERSONAL BEST!'), findsOneWidget);
      expect(
          find.byKey(const Key('tide_run_play_again_button')), findsOneWidget);
      expect(find.byKey(const Key('tide_run_close_button')), findsOneWidget);

      // Press Enter to trigger Play Again (default right button)
      await tester.sendKeyEvent(LogicalKeyboardKey.enter);
      await tester.pump();
      expect(playAgainTapped, isTrue);

      // Press left arrow (Close is on the left) and Enter to trigger Close
      await tester.sendKeyEvent(LogicalKeyboardKey.arrowLeft);
      await tester.pump();
      await tester.sendKeyEvent(LogicalKeyboardKey.enter);
      await tester.pump();
      expect(closeTapped, isTrue);

      // Press right arrow (Play Again is on the right) and Enter to trigger Play Again again
      playAgainTapped = false;
      await tester.sendKeyEvent(LogicalKeyboardKey.arrowRight);
      await tester.pump();
      await tester.sendKeyEvent(LogicalKeyboardKey.enter);
      await tester.pump();
      expect(playAgainTapped, isTrue);
    });

    testWidgets(
        'FerrisReefFoundryView handles computeTokens increase via ref.listen without setState-during-build exception',
        (tester) async {
      final container = ProviderContainer();
      addTearDown(container.dispose);

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 960,
                height: 640,
                child: FerrisReefFoundryView(),
              ),
            ),
          ),
        ),
      );
      await tester.pump();
      expect(tester.takeException(), isNull);

      final beforeTokens = container.read(ferrisGameProvider).computeTokens;
      container.read(ferrisGameProvider.notifier).awardPocketBattleOutcome(
            pearlsDelta: 25,
            sparksDelta: 1,
            xpDelta: 10,
            happinessDelta: 0.05,
            statusMessage: 'Cove packet delivered',
          );
      await tester.pump();
      expect(tester.takeException(), isNull);
      expect(
        container.read(ferrisGameProvider).computeTokens,
        greaterThan(beforeTokens),
      );
    });
  });
}
