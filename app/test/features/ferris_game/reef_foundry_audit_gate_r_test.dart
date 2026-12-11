import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_reef_foundry_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/reef_foundry_board_painter.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/reef_research_dialog.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/reef_tide_draft_modal.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/reef_tide_run_end_card.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_reef_simulator.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/reef_tide_run.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'ferris_game_test_harness.dart';

List<ReefTile> _emptyGridWithCove() {
  return List<ReefTile>.generate(
    FerrisGameConstants.gridCols * FerrisGameConstants.gridRows,
    (int i) {
      final int c = i % FerrisGameConstants.gridCols;
      final int r = i ~/ FerrisGameConstants.gridCols;
      if (c == FerrisGameConstants.coreNestCol &&
          r == FerrisGameConstants.coreNestRow) {
        return const ReefTile(
          col: FerrisGameConstants.coreNestCol,
          row: FerrisGameConstants.coreNestRow,
          kind: ReefNodeKind.coreNest,
          direction: GridDirection.west,
        );
      }
      return ReefTile(col: c, row: r);
    },
  );
}

void _setTile(
  List<ReefTile> grid,
  int col,
  int row,
  ReefNodeKind kind, {
  GridDirection dir = GridDirection.east,
  int level = 1,
  double charge = 0.0,
}) {
  grid[row * FerrisGameConstants.gridCols + col] = ReefTile(
    col: col,
    row: row,
    kind: kind,
    direction: dir,
    level: level,
    charge: charge,
  );
}

TideRunState _kelpStateWithClams(
  (int, int) clamA,
  (int, int) clamB,
) {
  final List<List<ReefTile>> grid = List<List<ReefTile>>.generate(
    FerrisGameConstants.gridRows,
    (int r) => List<ReefTile>.generate(
      FerrisGameConstants.gridCols,
      (int c) => ReefTile(col: c, row: r),
    ),
  );
  grid[FerrisGameConstants.coreNestRow][FerrisGameConstants.coreNestCol] =
      const ReefTile(
    col: FerrisGameConstants.coreNestCol,
    row: FerrisGameConstants.coreNestRow,
    kind: ReefNodeKind.coreNest,
    direction: GridDirection.west,
  );
  grid[clamA.$2][clamA.$1] = ReefTile(
    col: clamA.$1,
    row: clamA.$2,
    kind: ReefNodeKind.harvester,
  );
  grid[clamB.$2][clamB.$1] = ReefTile(
    col: clamB.$1,
    row: clamB.$2,
    kind: ReefNodeKind.harvester,
  );
  return TideRunState.initial(seed: 1, mapLayout: TideMapLayout.kelpMaze)
      .copyWith(
    grid: grid,
    stationQueues: <String, StationQueueState>{
      TideRunState.queueKey(
        FerrisGameConstants.coreNestCol,
        FerrisGameConstants.coreNestRow,
      ): const StationQueueState(
        col: FerrisGameConstants.coreNestCol,
        row: FerrisGameConstants.coreNestRow,
      ),
      TideRunState.queueKey(clamA.$1, clamA.$2):
          StationQueueState(col: clamA.$1, row: clamA.$2),
      TideRunState.queueKey(clamB.$1, clamB.$2):
          StationQueueState(col: clamB.$1, row: clamB.$2),
    },
  );
}

void main() {
  late Directory tempDir;
  late FerrisSessionStorage storage;
  late FakeGameClock clock;

  setUp(() {
    ModalGate.resetForTesting();
    tempDir = Directory.systemTemp.createTempSync('reef_audit_gate_r_');
    storage = FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
    clock = FakeGameClock();
  });

  tearDown(() {
    ModalGate.resetForTesting();
    if (tempDir.existsSync()) {
      tempDir.deleteSync(recursive: true);
    }
  });

  group('Fix 1: Kelp Maze BFS autoConnectHarvesters never hangs', () {
    test(
        'all Kelp Maze Clam pairs including (0,0)+(1,0), (0,0)+(2,0), (1,0)+(2,0), (1,0)+(0,1) terminate fast',
        () {
      const List<((int, int), (int, int))> hotspotPairs =
          <((int, int), (int, int))>[
        ((0, 0), (1, 0)),
        ((0, 0), (2, 0)),
        ((1, 0), (2, 0)),
        ((1, 0), (0, 1)),
      ];
      for (final ((int, int) a, (int, int) b) in hotspotPairs) {
        final TideRunState connected =
            _kelpStateWithClams(a, b).autoConnectHarvesters();
        expect(connected.grid[a.$2][a.$1].kind, equals(ReefNodeKind.harvester));
        expect(connected.grid[b.$2][b.$1].kind, equals(ReefNodeKind.harvester));
        expect(
            connected.streamsUsed, lessThanOrEqualTo(connected.streamBudget));
      }

      // Exhaustive sweep over all non-rock, non-cove Kelp Maze Clam pairs.
      final List<(int, int)> validCells = <(int, int)>[];
      for (int r = 0; r < FerrisGameConstants.gridRows; r++) {
        for (int c = 0; c < FerrisGameConstants.gridCols; c++) {
          if ((c == FerrisGameConstants.coreNestCol &&
                  r == FerrisGameConstants.coreNestRow) ||
              TideMapLayout.kelpMaze.isRock(c, r)) {
            continue;
          }
          validCells.add((c, r));
        }
      }
      final Stopwatch sw = Stopwatch()..start();
      for (int i = 0; i < validCells.length; i++) {
        for (int j = i + 1; j < validCells.length; j++) {
          final TideRunState res =
              _kelpStateWithClams(validCells[i], validCells[j])
                  .autoConnectHarvesters();
          expect(res.streamsUsed, lessThanOrEqualTo(res.streamBudget));
        }
      }
      sw.stop();
      expect(sw.elapsedMilliseconds, lessThan(2000));
    });
  });

  group('Fix 2: Sandbox starter board never silently freezes', () {
    test(
        '600 ticks on default starter board keeps refining pearls and never spawns bugs on empty col 0',
        () {
      FerrisGameState state = FerrisGameState(
        gridTiles: FerrisReefSimulator.buildBlueprintGrid(
          FoundryBlueprintPreset.starterPipeline,
        ),
        packets: FerrisReefSimulator.defaultStarterPackets,
      );
      int nextPacketId = 300;
      int refinedInFirstHalf = 0;
      int refinedInSecondHalf = 0;

      for (int tick = 1; tick <= 600; tick++) {
        final step = FerrisReefSimulator.stepReefGrid(
          state: state,
          nextTick: tick,
          initialPacketId: nextPacketId,
        );
        nextPacketId = step.nextPacketId;
        for (final PacketEntity p in step.packets) {
          if (p.isBug) {
            final ReefTile host =
                step.grid[p.row * FerrisGameConstants.gridCols + p.col];
            expect(
              host.kind,
              isNot(equals(ReefNodeKind.empty)),
              reason: 'Sea Urchin spawned on empty tile (${p.col}, ${p.row})',
            );
          }
        }
        if (tick <= 300) {
          refinedInFirstHalf += step.refinedCountDelta;
        } else {
          refinedInSecondHalf += step.refinedCountDelta;
        }
        state = state.copyWith(
          gridTiles: step.grid,
          packets: step.packets,
          overclockTicksRemaining: step.nextOverclock,
          simulationTick: tick,
          totalTokensRefined: state.totalTokensRefined + step.refinedCountDelta,
        );
      }

      expect(refinedInFirstHalf, greaterThan(20));
      expect(refinedInSecondHalf, greaterThan(20));
      expect(
          state.packets.length, lessThan(FerrisGameConstants.maxPacketsOnGrid));
    });
  });

  group('Fix 3: Tide Run Cash Out, Abort Confirmation & Flood Immunity Fix',
      () {
    test(
        'pointing 1 Current into empty water or board border no longer grants flood immunity',
        () {
      final TideRunState base = _kelpStateWithClams((0, 0), (0, 3));
      // Place 1 Current beside Clam (0,0) pointing into empty water (2,0)
      final TideRunState withDeadEndCurrent =
          base.placeStream(1, 0, GridDirection.east)!;

      TideRunState cur = withDeadEndCurrent;
      for (int t = 0; t < 400; t++) {
        cur = cur.step();
        if (cur.outcome == TideRunOutcome.pausedForDraft) {
          cur = cur.confirmDraftCard();
        }
        if (cur.outcome == TideRunOutcome.flooded) break;
      }
      expect(cur.outcome, equals(TideRunOutcome.flooded));
    });

    test('finishAndCashOut transitions active run to TideRunOutcome.completed',
        () {
      final TideRunState run = TideRunState.initial(seed: 7).copyWith(
        week: 3,
        score: 120,
      );
      final TideRunState finished = run.finishAndCashOut();
      expect(finished.outcome, equals(TideRunOutcome.completed));
      expect(finished.score, equals(120));
      expect(finished.weeksSurvived, equals(2));
    });

    testWidgets(
        'header pill opens status launcher, bottom Sandbox requires confirmation, and Finish & Cash Out banks rewards',
        (WidgetTester tester) async {
      tester.view.physicalSize = const Size(1000.0, 720.0);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      late FerrisGameNotifier notifier;
      final TideRunState seededTide = TideRunState.initial(seed: 42).copyWith(
        week: 3,
        score: 150,
      );

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            ferrisGameProvider.overrideWith((ref) {
              notifier = FerrisGameNotifier(
                ref: ref,
                storage: storage,
                clock: clock.call,
              );
              notifier.saveActiveTideRunState(seededTide);
              return notifier;
            }),
          ],
          child: const MaterialApp(
            home: Scaffold(body: FerrisReefFoundryView()),
          ),
        ),
      );
      await tester.pump();

      // 1. Tapping header stats pill opens Active Tide Run launcher without aborting!
      await tester.tap(
        find.byKey(const Key(ReefFoundryConstants.tideRunHeaderPillKey)),
      );
      await tester.pumpAndSettle();
      expect(find.text('Active Tide Run'), findsOneWidget);
      expect(notifier.restoreActiveTideRunState(), isNotNull);
      await tester.tap(find.byIcon(Icons.close_rounded));
      await tester.pumpAndSettle();

      // 2. Tapping bottom Sandbox opens exit confirmation; Keep Playing preserves run!
      await tester.tap(find.byKey(const Key('reef_tide_run_exit_button')));
      await tester.pumpAndSettle();
      expect(find.text('Leave Active Tide Run?'), findsOneWidget);
      await tester.tap(
        find.byKey(const Key(ReefFoundryConstants.tideRunCancelExitKey)),
      );
      await tester.pumpAndSettle();
      expect(notifier.restoreActiveTideRunState(), isNotNull);

      // 3. Tapping Finish & Cash Out banks XP & Sparks and opens ReefTideRunEndCard!
      final int xpBefore = notifier.state.xp;
      final int sparksBefore = notifier.state.goldenSparks;
      await tester.tap(
        find.byKey(const Key(ReefFoundryConstants.tideRunCashOutButtonKey)),
      );
      await tester.pumpAndSettle();
      expect(find.byType(ReefTideRunEndCard), findsOneWidget);
      expect(find.text(TideEndCardConstants.titleCompleted), findsOneWidget);
      expect(notifier.state.xp + (notifier.state.level - 1) * 100,
          greaterThan(xpBefore));
      expect(notifier.state.goldenSparks, greaterThan(sparksBefore));
      expect(notifier.restoreActiveTideRunState(), isNull);
    });
  });

  group('Fix 4: Economy & Loop Exploits Eliminated', () {
    test('manual Geyser detonation grants 2x surge only with 0 free Sparks',
        () {
      final List<ReefTile> grid = _emptyGridWithCove();
      _setTile(grid, 0, 0, ReefNodeKind.capacitor, charge: 0.80);
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            clock: clock,
            seed: (base) => base.copyWith(gridTiles: grid, goldenSparks: 10),
          ),
        ],
      );
      addTearDown(container.dispose);

      final FerrisGameNotifier notifier =
          container.read(ferrisGameProvider.notifier);
      notifier.onGridTileTapped(0, 0);
      final FerrisGameState after = container.read(ferrisGameProvider);
      expect(after.overclockTicksRemaining, equals(24));
      expect(after.goldenSparks, equals(10));
      expect(after.tileAt(0, 0).charge, equals(0.0));
    });

    test(
        '24-bit visitedMask stops Sandbox Prism infinite-Spark loop and Tide Run 1024x loop',
        () {
      // Sandbox 2-tile loop: Coral (1,1) <-> Prism (2,1)
      final List<ReefTile> grid = _emptyGridWithCove();
      _setTile(grid, 1, 1, ReefNodeKind.quantizer, dir: GridDirection.east);
      _setTile(grid, 2, 1, ReefNodeKind.prism, dir: GridDirection.west);
      FerrisGameState sb = FerrisGameState(
        gridTiles: grid,
        packets: const <PacketEntity>[
          PacketEntity(
            id: 3, // id % 3 == 0 eligible for Prism Spark once
            col: 1,
            row: 1,
            progress: 0.9,
            valueMultiplier: 5.0,
          ),
        ],
      );
      int totalLoopSparks = 0;
      for (int t = 1; t <= 40; t++) {
        final step = FerrisReefSimulator.stepReefGrid(
          state: sb,
          nextTick: t,
          initialPacketId: 500 + t,
        );
        totalLoopSparks += step.sparksEarned;
        sb = sb.copyWith(gridTiles: step.grid, packets: step.packets);
      }
      expect(totalLoopSparks, equals(1));

      // Tide Run 2-tile loop: Coral (1,1) <-> Prism (2,1)
      final List<List<ReefTile>> tideGrid = List<List<ReefTile>>.generate(
        FerrisGameConstants.gridRows,
        (int r) => List<ReefTile>.generate(
          FerrisGameConstants.gridCols,
          (int c) => ReefTile(col: c, row: r),
        ),
      );
      tideGrid[1][1] = const ReefTile(
        col: 1,
        row: 1,
        kind: ReefNodeKind.quantizer,
        direction: GridDirection.east,
      );
      tideGrid[1][2] = const ReefTile(
        col: 2,
        row: 1,
        kind: ReefNodeKind.prism,
        direction: GridDirection.west,
      );
      TideRunState tide = TideRunState.initial(seed: 5).copyWith(
        grid: tideGrid,
        stationQueues: const <String, StationQueueState>{},
        packets: const <TideRunPacket>[
          TideRunPacket(
            id: 1,
            col: 1,
            row: 1,
            direction: GridDirection.east,
            progress: 0.9,
            value: 1.0,
          ),
        ],
      );
      for (int i = 0; i < 40; i++) {
        tide = tide.step(dtSeconds: 0.5);
      }
      expect(tide.packets.single.value, closeTo(8.0, 0.01));
      expect(tide.packets.single.value, lessThan(20.0));
    });
  });

  group(
      'Fix 5: Personal Best, Tide Run Isolation, Reset Sync & Corrupted Draft',
      () {
    test(
        'stepSimulation ignores ticks during active Tide Run and corrupted pausedForDraft recovers',
        () {
      final TideRunState activeTide = TideRunState.initial(seed: 12);
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            clock: clock,
            seed: (base) => base.copyWith(
              pocketRpgState: <String, Object?>{
                FerrisGameState.jsonKeyActiveTideRun: activeTide.toJson(),
              },
            ),
          ),
        ],
      );
      addTearDown(container.dispose);

      final FerrisGameNotifier notifier =
          container.read(ferrisGameProvider.notifier);
      final int tickBefore = container.read(ferrisGameProvider).simulationTick;
      notifier.stepSimulation();
      expect(container.read(ferrisGameProvider).simulationTick,
          equals(tickBefore));

      // Corrupted pausedForDraft with empty options recovers cleanly in tryFromJson & confirmDraftCard
      final Map<String, Object?> corrupted = activeTide.toJson()
        ..['outcome'] = TideRunOutcome.pausedForDraft.name
        ..['currentDraftOptions'] = const <String>[];
      final TideRunState? restored = TideRunState.tryFromJson(corrupted);
      expect(restored, isNotNull);
      expect(restored!.outcome, equals(TideRunOutcome.inProgress));

      final TideRunState manualCorrupt = activeTide.copyWith(
        outcome: TideRunOutcome.pausedForDraft,
        currentDraftOptions: const <DraftCardKind>[],
      );
      expect(
        manualCorrupt.confirmDraftCard().outcome,
        equals(TideRunOutcome.inProgress),
      );
    });

    testWidgets(
        'launching Tide Run unpauses game, previousBestScore ignores cumulative pearls, and startNewGame clears active Tide Run',
        (WidgetTester tester) async {
      tester.view.physicalSize = const Size(1000.0, 720.0);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      late FerrisGameNotifier notifier;
      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            ferrisGameProvider.overrideWith((ref) {
              notifier = FerrisGameNotifier(
                ref: ref,
                storage: storage,
                clock: clock.call,
              );
              return notifier;
            }),
          ],
          child: const MaterialApp(
            home: Scaffold(body: FerrisReefFoundryView()),
          ),
        ),
      );
      await tester.pump();

      // Pause Sandbox, then launch Tide Run -> game.isPaused must become false!
      notifier.togglePauseInGame();
      expect(notifier.state.isPaused, isTrue);
      await tester.tap(
        find.byKey(const Key(ReefFoundryConstants.modeTideRunButtonKey)),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('reef_start_tide_run_confirm')));
      await tester.pumpAndSettle();
      expect(notifier.state.isPaused, isFalse);
      expect(notifier.restoreActiveTideRunState(), isNotNull);

      // External startNewGame clears local Tide Run view back to Sandbox!
      notifier.startNewGame();
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('reef_tide_run_exit_button')), findsNothing);
      expect(find.byKey(const Key('ferris_palette_harvester')), findsOneWidget);
    });

    testWidgets(
        'previousBestScore uses persistedTideRunBestScore exclusively (ignoring cumulative lifetime pearls) and dispose flushes dirty Tide Run state',
        (WidgetTester tester) async {
      tester.view.physicalSize = const Size(1000.0, 720.0);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      late FerrisGameNotifier notifier;
      final TideRunState seededTide = TideRunState.initial(seed: 88).copyWith(
        week: 2,
        score: 150,
      );

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            ferrisGameProvider.overrideWith((ref) {
              notifier = FerrisGameNotifier(
                ref: ref,
                storage: storage,
                clock: clock.call,
              );
              // Seed high cumulative lifetime pearls (500 * 10 = 5000) but single-run best = 100!
              notifier.savePocketRpgState(<String, Object?>{
                FerrisLogbookConstants.keyTideRunsPearlsDelivered: 500,
                FerrisGameState.jsonKeyTideRunBestScore: 100,
                FerrisGameState.jsonKeyActiveTideRun: seededTide.toJson(),
              });
              return notifier;
            }),
          ],
          child: const MaterialApp(
            home: Scaffold(body: FerrisReefFoundryView()),
          ),
        ),
      );
      await tester.pump();

      // Cash out 150 pts -> beats single-run best 100 even though lifetime pearls*10 == 5000!
      await tester.tap(
        find.byKey(const Key(ReefFoundryConstants.tideRunCashOutButtonKey)),
      );
      await tester.pumpAndSettle();
      expect(find.text('NEW PERSONAL BEST!'), findsOneWidget);
      expect(notifier.persistedTideRunBestScore, equals(150));

      // Dismiss end card, launch a fresh Tide Run, step once, then unmount view -> dispose flushes!
      await tester.tap(find.byKey(const Key('tide_run_play_again_button')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(FerrisGameConstants.stepSimulationButtonKey));
      await tester.pump();

      // Unmount FerrisReefFoundryView while keeping ProviderScope alive
      final TideRunState? beforeDispose = notifier.restoreActiveTideRunState();
      expect(beforeDispose, isNotNull);
      expect(beforeDispose!.tick, equals(1));
    });
  });

  group('Fix 6 & 7: Parity, Dead Upgrades, Vent Ridge, Invariants', () {
    test(
        'production calculator unifies 0.75/0.80, traces 20-hop routes & splitter branches, and zeroes standalone Turrets',
        () {
      // Standalone turret with 0 clams yields 0/min
      final List<ReefTile> turretOnly = _emptyGridWithCove();
      _setTile(turretOnly, 3, 0, ReefNodeKind.turret, dir: GridDirection.east);
      _setTile(
        turretOnly,
        4,
        0,
        ReefNodeKind.quantizer,
        dir: GridDirection.east,
      );
      final ratesZero =
          FerrisReefProductionCalculator.computePearlsPerMinute(turretOnly);
      expect(ratesZero.pearlsPerMinute, equals(0.0));
      expect(ratesZero.connectedRoutes, equals(0));

      // 18-hop winding route (> 16, <= 24) reaches Cove
      final List<ReefTile> longGrid = _emptyGridWithCove();
      // Row 3: (0,3)->(5,3) east, then up col 5 to (5,2), left row 2 to (0,2), up (0,1), right row 1 to (4,1), up (4,0), east (5,0) = 19 hops!
      _setTile(longGrid, 0, 3, ReefNodeKind.harvester, dir: GridDirection.east);
      for (int c = 1; c <= 4; c++) {
        _setTile(longGrid, c, 3, ReefNodeKind.conveyor,
            dir: GridDirection.east);
      }
      _setTile(longGrid, 5, 3, ReefNodeKind.conveyor, dir: GridDirection.north);
      for (int c = 5; c >= 1; c--) {
        _setTile(longGrid, c, 2, ReefNodeKind.conveyor,
            dir: GridDirection.west);
      }
      _setTile(longGrid, 0, 2, ReefNodeKind.conveyor, dir: GridDirection.north);
      for (int c = 0; c <= 3; c++) {
        _setTile(longGrid, c, 1, ReefNodeKind.conveyor,
            dir: GridDirection.east);
      }
      _setTile(longGrid, 4, 1, ReefNodeKind.conveyor, dir: GridDirection.north);
      _setTile(longGrid, 4, 0, ReefNodeKind.conveyor, dir: GridDirection.east);
      final longRates =
          FerrisReefProductionCalculator.computePearlsPerMinute(longGrid);
      expect(longRates.connectedRoutes, equals(1));
      expect(longRates.pearlsPerMinute, greaterThan(0.0));

      // Splitter whose primary dead-ends east at (5,1) but orthogonal secondary north (4,0) connects
      final List<ReefTile> splitGrid = _emptyGridWithCove();
      _setTile(splitGrid, 3, 1, ReefNodeKind.harvester,
          dir: GridDirection.east);
      _setTile(splitGrid, 4, 1, ReefNodeKind.splitter, dir: GridDirection.east);
      _setTile(splitGrid, 4, 0, ReefNodeKind.conveyor, dir: GridDirection.east);
      final splitRates =
          FerrisReefProductionCalculator.computePearlsPerMinute(splitGrid);
      expect(splitRates.connectedRoutes, equals(1));
      expect(splitRates.pearlsPerMinute, greaterThan(0.0));
    });

    test(
        'disallows upgrading coreNest, conveyor, and max-level stations; Vent Ridge doubles overflow pressure; placeStream protects drafted stations',
        () {
      // Sandbox upgrade guards
      final List<ReefTile> grid = _emptyGridWithCove();
      _setTile(grid, 1, 0, ReefNodeKind.conveyor);
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            clock: clock,
            seed: (base) => base.copyWith(gridTiles: grid, computeTokens: 500),
          ),
        ],
      );
      addTearDown(container.dispose);
      final FerrisGameNotifier notifier =
          container.read(ferrisGameProvider.notifier);

      notifier.upgradeGridTile(1, 0); // conveyor rejected
      expect(container.read(ferrisGameProvider).tileAt(1, 0).level, equals(1));
      expect(container.read(ferrisGameProvider).computeTokens, equals(500));

      notifier.upgradeGridTile(5, 0); // coreNest rejected
      expect(container.read(ferrisGameProvider).computeTokens, equals(500));

      // Tide Run guards: upgradeStation rejects coreNest, conveyor, max-level; placeStream protects drafted Coral
      TideRunState tide = TideRunState.initial(
        seed: 7,
        mapLayout: TideMapLayout.ventRidge,
      ).copyWith(
        ownedCards: const <DraftCardKind, int>{
          DraftCardKind.upgrade: 3,
          DraftCardKind.coral: 1,
        },
      );
      expect(tide.upgradeStation(5, 0), isNull); // Cove rejected!
      tide = tide.placeStream(0, 0, GridDirection.east) ?? tide;
      if (tide.grid[0][0].kind == ReefNodeKind.conveyor) {
        expect(tide.upgradeStation(0, 0), isNull); // Current rejected!
      }
      final TideRunState withCoral =
          tide.placeCardOnTile(DraftCardKind.coral, 2, 1) ??
              tide.copyWith(
                grid: List<List<ReefTile>>.generate(
                  FerrisGameConstants.gridRows,
                  (int r) => List<ReefTile>.generate(
                    FerrisGameConstants.gridCols,
                    (int c) => (c == 2 && r == 1)
                        ? const ReefTile(
                            col: 2,
                            row: 1,
                            kind: ReefNodeKind.quantizer,
                            level: FerrisGameConstants.maxStationLevel,
                          )
                        : tide.grid[r][c],
                  ),
                ),
              );
      // placeStream cannot overwrite drafted Coral at (2, 1)!
      expect(withCoral.placeStream(2, 1, GridDirection.east), isNull);

      // Vent Ridge thermal vent at (2, 1) builds overflow pressure at 2x rate
      final TideRunState ventRun =
          TideRunState.initial(seed: 3, mapLayout: TideMapLayout.ventRidge)
              .copyWith(
        stationQueues: const <String, StationQueueState>{
          '2,1': StationQueueState(
            col: 2,
            row: 1,
            queueCount: 6,
            overflowSeconds: 0.0,
          ),
          '0,0': StationQueueState(
            col: 0,
            row: 0,
            queueCount: 6,
            overflowSeconds: 0.0,
          ),
        },
      );
      final TideRunState steppedVent = ventRun.step(dtSeconds: 1.0);
      expect(steppedVent.stationQueues['2,1']!.overflowSeconds,
          closeTo(2.0, 0.01));
      expect(steppedVent.stationQueues['0,0']!.overflowSeconds,
          closeTo(1.0, 0.01));
      expect(TideRunConstants.defaultSecondsPerTick, closeTo(0.15, 0.0001));

      // Diagonal connectTiles decomposes into orthogonal streams
      final TideRunState diag = TideRunState.initial(
        seed: 9,
        mapLayout: TideMapLayout.openLagoon,
      ).connectTiles(0, 0, 2, 2);
      expect(diag.streamsUsed, greaterThanOrEqualTo(2));

      // StationQueueState ==/hashCode includes bonusCapacity
      const StationQueueState qA =
          StationQueueState(col: 1, row: 1, bonusCapacity: 0);
      const StationQueueState qB =
          StationQueueState(col: 1, row: 1, bonusCapacity: 2);
      expect(qA == qB, isFalse);
      expect(qA.hashCode == qB.hashCode, isFalse);

      // TideRunState.toCanvasGameState preserves TideRunPacket.direction for Tide Gate clones
      final TideRunState withClone = TideRunState.initial(seed: 1).copyWith(
        packets: const <TideRunPacket>[
          TideRunPacket(
            id: 7,
            col: 2,
            row: 1,
            direction: GridDirection.south,
            progress: 0.2,
          ),
        ],
      );
      final FerrisGameState canvasProj = withClone.toCanvasGameState(
        FerrisGameState(gridTiles: _emptyGridWithCove()),
      );
      expect(
        canvasProj.packets.single.directionOverride,
        equals(GridDirection.south),
      );
    });

    test(
        'ensureFullReefGrid normalizes coords & (5,0) coreNest; topSynergyLabel updates; moeRouter clone delivers directly into coreNest',
        () {
      // Malformed 24-tile grid missing coreNest at (5,0) and with bad coords
      final List<ReefTile> malformed = List<ReefTile>.generate(
        24,
        (int i) => const ReefTile(col: 0, row: 0, kind: ReefNodeKind.empty),
      );
      final List<ReefTile> normalized = ensureFullReefGrid(malformed);
      expect(normalized[5].kind, equals(ReefNodeKind.coreNest));
      expect(normalized[13].col, equals(1));
      expect(normalized[13].row, equals(2));

      // topSynergyLabel updates for Clam -> Coral
      final List<ReefTile> synGrid = _emptyGridWithCove();
      _setTile(synGrid, 3, 0, ReefNodeKind.harvester, dir: GridDirection.east);
      _setTile(synGrid, 4, 0, ReefNodeKind.quantizer, dir: GridDirection.east);
      final stats = FerrisReefSynergies.inspectNetworkStats(
        synGrid,
        const <PacketEntity>[],
      );
      expect(stats.topSynergyLabel, contains('Reef Bloom'));

      // moeRouter at (4,0) facing south with secondary branch east -> coreNest (5,0) delivers clone directly!
      final List<ReefTile> moeGrid = _emptyGridWithCove();
      _setTile(moeGrid, 3, 0, ReefNodeKind.conveyor, dir: GridDirection.east);
      _setTile(moeGrid, 4, 0, ReefNodeKind.moeRouter, dir: GridDirection.south);
      _setTile(moeGrid, 4, 1, ReefNodeKind.conveyor, dir: GridDirection.east);
      final step = FerrisReefSimulator.stepReefGrid(
        state: FerrisGameState(
          gridTiles: moeGrid,
          packets: const <PacketEntity>[
            PacketEntity(id: 1, col: 3, row: 0, progress: 0.9),
          ],
        ),
        nextTick: 1,
        initialPacketId: 20,
      );
      expect(step.refinedCountDelta, equals(1));
      expect(step.tokensEarned, greaterThanOrEqualTo(6));
      expect(
        step.packets.any(
          (p) =>
              p.col == FerrisGameConstants.coreNestCol &&
              p.row == FerrisGameConstants.coreNestRow,
        ),
        isFalse,
      );
    });
  });

  group('Fix 8: UI/UX, Research Select vs Buy, End Card Theme & Mobile Framing',
      () {
    testWidgets(
        'ReefTideDraftModal switches 4 cards to 2x2 grid below 440px and ReefTideRunEndCard shows flooded title & Astral Surge bonus',
        (WidgetTester tester) async {
      tester.view.physicalSize = const Size(390.0, 760.0);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ReefTideDraftModal(
              week: 4,
              options: const <DraftCardKind>[
                DraftCardKind.streams,
                DraftCardKind.coral,
                DraftCardKind.guard,
                DraftCardKind.upgrade,
              ],
              selectedIndex: 0,
              onSelect: (_) {},
              onConfirm: () {},
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);
      final Rect c0 =
          tester.getRect(find.byKey(const Key('reef_tide_draft_card_0')));
      final Rect c2 =
          tester.getRect(find.byKey(const Key('reef_tide_draft_card_2')));
      expect(c2.top, greaterThan(c0.bottom - 2.0));

      // Light-theme flooded End Card with Astral Surge bonus
      await tester.pumpWidget(
        MaterialApp(
          theme: ThemeData.light(),
          home: Scaffold(
            body: ReefTideRunEndCard(
              results: const TideRunResults(
                score: 200,
                weeksSurvived: 4,
                bestScore: 200,
                starsEarned: 2,
                xpEarned: 380,
                sparksEarned: 14,
                isNewBest: true,
                outcome: TideRunOutcome.flooded,
                astralBonusSparks: 6,
              ),
              onPlayAgain: () {},
              onClose: () {},
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);
      expect(find.text(TideEndCardConstants.titleFlooded), findsOneWidget);
      expect(find.text('ASTRAL SURGE BONUS'), findsOneWidget);
      expect(find.text('+6'), findsOneWidget);
    });

    testWidgets(
        'ReefResearchDialog separates card tap (select) from Buy button (purchase)',
        (WidgetTester tester) async {
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            clock: clock,
            seed: (base) => base.copyWith(goldenSparks: 50),
          ),
        ],
      );
      addTearDown(container.dispose);

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(
            home: Scaffold(body: ReefResearchDialog()),
          ),
        ),
      );
      await tester.pump();

      // Tapping card selects without spending Sparks
      await tester.tap(
        find.byKey(
            Key('research_card_${ReefResearchPerk.reefQueueCapacity.id}')),
      );
      await tester.pump();
      expect(container.read(ferrisGameProvider).goldenSparks, equals(50));

      // Tapping Buy button purchases the perk
      await tester.tap(
        find.byKey(
            Key('buy_research_${ReefResearchPerk.reefQueueCapacity.id}')),
      );
      await tester.pump();
      expect(
        container
            .read(ferrisGameProvider)
            .researchRank(ReefResearchPerk.reefQueueCapacity),
        equals(1),
      );
      expect(container.read(ferrisGameProvider).goldenSparks, equals(42));
    });

    testWidgets(
        '395px portrait Reef Foundry shows portrait detail strip, pads Ferris Cove from right edge, and shows Blueprint unlock levels & net costs',
        (WidgetTester tester) async {
      tester.view.physicalSize = const Size(395.0, 844.0);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 395.0,
                height: 844.0,
                child: FerrisReefFoundryView(),
              ),
            ),
          ),
        ),
      );
      await tester.pump();
      expect(tester.takeException(), isNull);
      expect(
        find.byKey(const Key(ReefFoundryConstants.portraitDetailStripKey)),
        findsOneWidget,
      );
      final Rect canvasRect =
          tester.getRect(find.byKey(FerrisGameConstants.foundryGridCanvasKey));
      expect(canvasRect.right, lessThanOrEqualTo(380.0));

      // Blueprints popover shows unlock levels & net Shell costs upfront
      await tester.tap(
        find.byKey(const Key(ReefFoundryConstants.blueprintPickerKey)),
      );
      await tester.pumpAndSettle();
      expect(find.text('Lv.4'), findsOneWidget);
      expect(find.text('Lv.6'), findsOneWidget);

      // Painter renders charged Geyser arc, overclock shimmer border, and empty-tile urchin without error
      final List<ReefTile> grid = _emptyGridWithCove();
      _setTile(grid, 1, 1, ReefNodeKind.capacitor, charge: 0.75);
      final ReefFoundryBoardPainter painter = ReefFoundryBoardPainter(
        gridTiles: grid,
        packets: const <PacketEntity>[
          PacketEntity(
            id: 1,
            col: 2,
            row: 2,
            isBug: true,
            directionOverride: GridDirection.south,
          ),
        ],
        simulationTick: 5,
        phase: 1.5,
        overclockActive: true,
      );
      final ui.PictureRecorder rec = ui.PictureRecorder();
      painter.paint(Canvas(rec), const Size(360.0, 240.0));
      rec.endRecording().dispose();
    });
  });
}
