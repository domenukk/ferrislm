import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_game_portal_overlay.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_reef_foundry_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/reef_foundry_board_painter.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/reef_tide_draft_modal.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/reef_tide_run.dart';
import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  late Directory tempDir;

  setUp(() {
    tempDir = Directory.systemTemp.createTempSync('reef_foundry_tactical_');
  });

  tearDown(() {
    if (tempDir.existsSync()) {
      tempDir.deleteSync(recursive: true);
    }
  });

  group('Reef Foundry Tactical Overhaul — Gate R Verification', () {
    test(
        'Gate R: Drafted Tide Run cards place stations, refund replaced streams, dredge rocks, and consume cards via consumeCardForPlacement',
        () {
      final TideRunState kelpBase = TideRunState.initial(
        seed: 77,
        mapLayout: TideMapLayout.kelpMaze,
      ).copyWith(
        ownedCards: const <DraftCardKind, int>{
          DraftCardKind.coral: 1,
          DraftCardKind.guard: 1,
          DraftCardKind.dredge: 1,
          DraftCardKind.upgrade: 1,
        },
      );

      // 1. Placing Coral on an existing stream refunds 1 stream and consumes 1 Coral card
      int emptyCol = -1;
      int emptyRow = -1;
      for (int r = 0; r < FerrisGameConstants.gridRows && emptyCol < 0; r++) {
        for (int c = 0; c < FerrisGameConstants.gridCols; c++) {
          if (kelpBase.grid[r][c].kind == ReefNodeKind.empty &&
              !kelpBase.isRockAt(c, r)) {
            emptyCol = c;
            emptyRow = r;
            break;
          }
        }
      }
      expect(emptyCol, greaterThanOrEqualTo(0));

      final TideRunState? withStream =
          kelpBase.placeStream(emptyCol, emptyRow, GridDirection.east);
      expect(withStream, isNotNull);
      expect(withStream!.streamsUsed, equals(1));

      final TideRunState? withCoral = withStream.placeCardOnTile(
        DraftCardKind.coral,
        emptyCol,
        emptyRow,
      );
      expect(withCoral, isNotNull);
      expect(withCoral!.grid[emptyRow][emptyCol].kind,
          equals(ReefNodeKind.quantizer));
      expect(withCoral.ownedCards[DraftCardKind.coral], equals(0));
      expect(withCoral.streamsUsed, equals(0)); // Refunded replaced stream!

      // Reject second placement once owned count is 0
      expect(
        withCoral.placeCardOnTile(DraftCardKind.coral, 0, 0),
        isNull,
      );

      // 2. Dredge clears a Kelp Maze boulder obstacle so streams can be placed there
      final rockPt = TideMapLayout.kelpMaze.rockObstacles.first;
      expect(withCoral.isRockAt(rockPt.x, rockPt.y), isTrue);
      expect(
        withCoral.placeStream(rockPt.x, rockPt.y, GridDirection.east),
        isNull,
      );

      final TideRunState? afterDredge = withCoral.placeCardOnTile(
        DraftCardKind.dredge,
        rockPt.x,
        rockPt.y,
      );
      expect(afterDredge, isNotNull);
      expect(afterDredge!.isRockAt(rockPt.x, rockPt.y), isFalse);
      expect(afterDredge.ownedCards[DraftCardKind.dredge], equals(0));
      expect(
        afterDredge.placeStream(rockPt.x, rockPt.y, GridDirection.east),
        isNotNull,
      );

      // 3. Upgrade card increases station tile level
      final TideRunState? afterUpgrade = afterDredge.placeCardOnTile(
        DraftCardKind.upgrade,
        emptyCol,
        emptyRow,
      );
      expect(afterUpgrade, isNotNull);
      expect(afterUpgrade!.grid[emptyRow][emptyCol].level, equals(2));
      expect(afterUpgrade.ownedCards[DraftCardKind.upgrade], equals(0));
    });

    test(
        'Gate R: Week 2+ Tide Runs spawn telegraphed Sea Urchin waves that Anemones zap for bonus score',
        () {
      TideRunState state =
          TideRunState.initial(seed: 101).autoConnectHarvesters();
      // Advance into Week 2 right before the first urchin wave interval
      const int interval = TideRunConstants.baseUrchinWaveIntervalTicks;
      state = state.copyWith(
        week: 2,
        tick: interval - 1,
        outcome: TideRunOutcome.inProgress,
      );
      expect(state.ticksUntilNextUrchinWave, equals(1));

      final TideRunState afterWave = state.step();
      expect(afterWave.hasActiveUrchins, isTrue);

      // Place a Sea Anemone (`guard`) within 3×3 of the active urchin -> immediately zapped!
      final TideRunPacket urchin =
          afterWave.packets.firstWhere((TideRunPacket p) => p.isHazard);
      int guardCol = -1;
      int guardRow = -1;
      for (int dr = -1; dr <= 1 && guardCol < 0; dr++) {
        for (int dc = -1; dc <= 1; dc++) {
          final int nc = urchin.col + dc;
          final int nr = urchin.row + dr;
          if (nc >= 0 &&
              nc < FerrisGameConstants.gridCols &&
              nr >= 0 &&
              nr < FerrisGameConstants.gridRows) {
            final ReefNodeKind k = afterWave.grid[nr][nc].kind;
            if (k == ReefNodeKind.empty || k == ReefNodeKind.conveyor) {
              guardCol = nc;
              guardRow = nr;
              break;
            }
          }
        }
      }
      expect(guardCol, greaterThanOrEqualTo(0));

      final TideRunState withGuardCard = afterWave.copyWith(
        ownedCards: const <DraftCardKind, int>{DraftCardKind.guard: 1},
      );
      final TideRunState? afterGuard = withGuardCard.placeCardOnTile(
        DraftCardKind.guard,
        guardCol,
        guardRow,
      );
      expect(afterGuard, isNotNull);
      expect(afterGuard!.urchinsZapped, greaterThan(0));
      expect(afterGuard.score, greaterThan(afterWave.score));
    });

    testWidgets(
        'Gate R: Strict Dual-State Isolation — Tide Run taps, drags, keys, Step, and draft card placements NEVER mutate hidden Sandbox state',
        (WidgetTester tester) async {
      tester.view.physicalSize = const Size(1200.0, 760.0);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      final FerrisSessionStorage storage =
          FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
      late FerrisGameNotifier notifier;

      // Seed a Tide Run with an owned Coral card and an overflowing Clam queue!
      final TideRunState seededTide = TideRunState.initial(
        seed: 202,
        mapLayout: TideMapLayout.ventRidge,
      ).copyWith(
        ownedCards: const <DraftCardKind, int>{
          DraftCardKind.coral: 1,
          DraftCardKind.upgrade: 1,
        },
      );

      // Find one Tide Run Clam and mark it as overflowing so we can verify inspector telemetry
      int tideClamCol = -1;
      int tideClamRow = -1;
      for (int r = 0;
          r < FerrisGameConstants.gridRows && tideClamCol < 0;
          r++) {
        for (int c = 0; c < FerrisGameConstants.gridCols; c++) {
          if (seededTide.grid[r][c].kind == ReefNodeKind.harvester) {
            tideClamCol = c;
            tideClamRow = r;
            break;
          }
        }
      }
      final String clamKey = TideRunState.queueKey(tideClamCol, tideClamRow);
      final Map<String, StationQueueState> overflowingQueues =
          Map<String, StationQueueState>.from(seededTide.stationQueues)
            ..[clamKey] = StationQueueState(
              col: tideClamCol,
              row: tideClamRow,
              queueCount: 6,
              level: 1,
              overflowSeconds: 10.0,
            );
      final TideRunState activeTide =
          seededTide.copyWith(stationQueues: overflowingQueues);

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            ferrisGameProvider.overrideWith((ref) {
              notifier = FerrisGameNotifier(ref: ref, storage: storage);
              notifier.saveActiveTideRunState(activeTide);
              return notifier;
            }),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 1200.0,
                height: 760.0,
                child: FerrisReefFoundryView(),
              ),
            ),
          ),
        ),
      );
      await tester.pump();

      // Snapshot hidden Sandbox state before interacting with Tide Run
      final FerrisGameState sandboxBefore = notifier.state;
      final List<ReefTile> sandboxGridBefore =
          List<ReefTile>.from(sandboxBefore.gridTiles);
      final int sandboxTokensBefore = sandboxBefore.computeTokens;
      final int sandboxTickBefore = sandboxBefore.simulationTick;

      // Verify Tide Run draft card chip renders in bottom bar
      final Finder coralCardFinder = find.byKey(
        const Key('${ReefFoundryConstants.tideCardKeyPrefix}coral'),
      );
      expect(coralCardFinder, findsOneWidget);
      expect(find.text('Coral ×2.5'), findsOneWidget);

      final Finder canvasFinder =
          find.byKey(FerrisGameConstants.foundryGridCanvasKey);
      final Rect canvasRect = tester.getRect(canvasFinder);
      final double cellW = canvasRect.width / FerrisGameConstants.gridCols;
      final double cellH = canvasRect.height / FerrisGameConstants.gridRows;
      Offset cellCenter(int c, int r) => Offset(
            canvasRect.left + (c + 0.5) * cellW,
            canvasRect.top + (r + 0.5) * cellH,
          );

      // 1. Tap Tide Run's overflowing Clam -> Inspector must display Tide Run Clam + live Flood countdown!
      await tester.tapAt(cellCenter(tideClamCol, tideClamRow));
      await tester.pump();
      expect(find.textContaining('Clam +1 · Queue 6/4 · Flood in 5.0s!'),
          findsOneWidget);

      // 2. Select drafted Coral card and tap an empty non-rock Tide Run tile to place it!
      await tester.tap(coralCardFinder);
      await tester.pump();

      int targetC = -1;
      int targetR = -1;
      for (int r = 0; r < FerrisGameConstants.gridRows && targetC < 0; r++) {
        for (int c = 0; c < FerrisGameConstants.gridCols; c++) {
          if (activeTide.grid[r][c].kind == ReefNodeKind.empty &&
              !activeTide.isRockAt(c, r)) {
            targetC = c;
            targetR = r;
            break;
          }
        }
      }
      await tester.tapAt(cellCenter(targetC, targetR));
      await tester.pump();

      // Coral card consumed and placed on Tide Run board!
      final TideRunState? tideAfterPlace = notifier.restoreActiveTideRunState();
      expect(tideAfterPlace, isNotNull);
      expect(tideAfterPlace!.grid[targetR][targetC].kind,
          equals(ReefNodeKind.quantizer));
      expect(tideAfterPlace.ownedCards[DraftCardKind.coral] ?? 0, equals(0));

      // 3. Drag, long-press, press keyboard R/U/Space, and tap Step in Tide Run
      await tester.longPressAt(cellCenter(tideClamCol, tideClamRow));
      await tester.pump();
      await tester.sendKeyEvent(LogicalKeyboardKey.keyR);
      await tester.sendKeyEvent(LogicalKeyboardKey.keyU);
      await tester.sendKeyEvent(LogicalKeyboardKey.space);
      await tester.pump();
      await tester.tap(find.byKey(FerrisGameConstants.stepSimulationButtonKey));
      await tester.pump();

      // Hidden Sandbox grid, tokens, and simulationTick must be 100% UNCHANGED!
      final FerrisGameState sandboxAfter = notifier.state;
      expect(sandboxAfter.computeTokens, equals(sandboxTokensBefore));
      expect(sandboxAfter.simulationTick, equals(sandboxTickBefore));
      for (int i = 0; i < sandboxGridBefore.length; i++) {
        expect(
            sandboxAfter.gridTiles[i].kind, equals(sandboxGridBefore[i].kind));
        expect(sandboxAfter.gridTiles[i].direction,
            equals(sandboxGridBefore[i].direction));
        expect(sandboxAfter.gridTiles[i].level,
            equals(sandboxGridBefore[i].level));
      }
    });

    testWidgets(
        'Mobile 390px viewport maintains 1.5 square-cell aspect ratio, onboarding hint, Blueprints, Auto-Pilot (autoFeedTreat default OFF), and Strategy Guide popovers',
        (WidgetTester tester) async {
      tester.view.physicalSize = const Size(390.0, 844.0);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      final FerrisSessionStorage storage =
          FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
      late FerrisGameNotifier notifier;

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            ferrisGameProvider.overrideWith((ref) {
              notifier = FerrisGameNotifier(ref: ref, storage: storage);
              return notifier;
            }),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 390.0,
                height: 844.0,
                child: FerrisReefFoundryView(),
              ),
            ),
          ),
        ),
      );
      await tester.pump();
      expect(tester.takeException(), isNull);

      // 1. autoFeedTreat defaults OFF until user explicitly opts in
      expect(
        notifier.state.enabledAutoRules
            .contains(AutoPilotRuleKind.autoFeedTreat),
        isFalse,
      );

      // 2. Onboarding hint is visible on clean starter board
      expect(
        find.byKey(const Key(ReefFoundryConstants.onboardingHintKey)),
        findsOneWidget,
      );

      // 3. Mobile board maintains square-cell 1.5 aspect ratio (cellW == cellH)
      final Rect canvasRect =
          tester.getRect(find.byKey(FerrisGameConstants.foundryGridCanvasKey));
      final double cellW = canvasRect.width / FerrisGameConstants.gridCols;
      final double cellH = canvasRect.height / FerrisGameConstants.gridRows;
      expect(cellW / cellH, closeTo(1.0, 0.05));

      // 3b. Every mobile toolbar control meets >= 34×34px touch target floor
      for (final Key controlKey in const <Key>[
        Key(ReefFoundryConstants.modeSandboxButtonKey),
        Key(ReefFoundryConstants.modeTideRunButtonKey),
        Key(ReefFoundryConstants.speedToggleButtonKey),
        FerrisGameConstants.stepSimulationButtonKey,
        Key(ReefFoundryConstants.blueprintPickerKey),
        Key(ReefFoundryConstants.autoPilotButtonKey),
        Key(ReefFoundryConstants.upgradeNodeButtonKey),
        Key(ReefFoundryConstants.paletteEmptyKey),
        Key(ReefFoundryConstants.strategyGuideButtonKey),
      ]) {
        final Size sz = tester.getSize(find.byKey(controlKey));
        expect(
          sz.width,
          greaterThanOrEqualTo(ReefFoundryConstants.minTouchTargetExtent),
          reason: '$controlKey width must be >= 34px on 390px mobile',
        );
        expect(
          sz.height,
          greaterThanOrEqualTo(ReefFoundryConstants.minTouchTargetExtent),
          reason: '$controlKey height must be >= 34px on 390px mobile',
        );
      }

      // 4. Open Blueprints popover: Twin Refiner is gated at Level 1, then unlocks at Level 4 with budget
      await tester
          .tap(find.byKey(const Key(ReefFoundryConstants.blueprintPickerKey)));
      await tester.pump();
      expect(find.text('Twin Refiner'), findsOneWidget);
      await tester.tap(find.text('Twin Refiner'));
      await tester.pump();
      expect(
        notifier.state.gridTiles.any((t) => t.kind == ReefNodeKind.splitter),
        isFalse,
      );

      notifier.loadSessionSlot(
        FerrisSaveSlotSummary(
          slotId: 'mobile_blueprint_unlock',
          displayName: 'Mobile Unlock',
          savedAtIso: DateTime.now().toUtc().toIso8601String(),
          level: 4,
          xp: 0,
          computeTokens: 3000,
          goldenSparks: 10,
          happiness: 0.85,
          energy: 0.85,
          resonance: 0.85,
          cosmetics: const FerrisCosmeticLoadout(),
          filePath: 'mobile_blueprint_unlock.json',
          stateSnapshot: const <String, Object?>{
            FerrisGameState.jsonKeyLevel: 4,
            FerrisGameState.jsonKeyComputeTokens: 3000,
          },
        ),
      );
      await tester.pump();
      await tester
          .tap(find.byKey(const Key(ReefFoundryConstants.blueprintPickerKey)));
      await tester.pump();
      await tester.tap(find.text('Twin Refiner'));
      await tester.pump();
      expect(
        notifier.state.gridTiles.any((t) => t.kind == ReefNodeKind.splitter),
        isTrue,
      );

      // 5. Open Auto-Pilot popover and opt into autoFeedTreat
      await tester
          .tap(find.byKey(const Key(ReefFoundryConstants.autoPilotButtonKey)));
      await tester.pump();
      await tester.tap(
        find.byKey(Key(
            'reef_autopilot_rule_${AutoPilotRuleKind.autoFeedTreat.wireName}')),
      );
      await tester.pump();
      expect(
        notifier.state.enabledAutoRules
            .contains(AutoPilotRuleKind.autoFeedTreat),
        isTrue,
      );
      // Close Auto-Pilot popover
      await tester.tap(find.byIcon(Icons.close_rounded));
      await tester.pump();

      // 6. Open ? Strategy Guide popover
      await tester.tap(
        find.byKey(const Key(ReefFoundryConstants.strategyGuideButtonKey)),
      );
      await tester.pump();
      expect(
          find.text(ReefFoundryConstants.labelStrategyGuide), findsOneWidget);
      await tester.tap(find.byIcon(Icons.close_rounded));
      await tester.pump();

      // 7. Open Tide Run Map Launcher & verify Daily Tide button
      await tester.tap(
        find.byKey(const Key(ReefFoundryConstants.modeTideRunButtonKey)),
      );
      await tester.pump();
      expect(
        find.byKey(const Key(ReefFoundryConstants.dailyTideButtonKey)),
        findsOneWidget,
      );
      expect(find.text('Open Lagoon'), findsOneWidget);
      expect(find.text('Kelp Maze'), findsOneWidget);
      expect(find.text('Vent Ridge'), findsOneWidget);
      await tester.tap(
        find.byKey(const Key(ReefFoundryConstants.dailyTideButtonKey)),
      );
      await tester.pump();
      expect(notifier.restoreActiveTideRunState(), isNotNull);

      // 8. Verify Tide Run bottom controls meet >= 34px touch target floor and
      // switching back to Sandbox clears any selected tile ring/inspector!
      for (final Key tideKey in const <Key>[
        Key('reef_tide_streams_chip'),
        Key('reef_tide_run_exit_button'),
      ]) {
        final Size sz = tester.getSize(find.byKey(tideKey));
        expect(
          sz.height,
          greaterThanOrEqualTo(ReefFoundryConstants.minTouchTargetExtent),
          reason: '$tideKey height must be >= 34px on 390px mobile',
        );
      }

      // Focus a tile in Tide Run, then return to Sandbox -> selected tile must clear!
      final Rect tideCanvasRect =
          tester.getRect(find.byKey(FerrisGameConstants.foundryGridCanvasKey));
      await tester.tapAt(tideCanvasRect.center);
      await tester.pump();
      await tester.tap(find.byKey(const Key('reef_tide_run_exit_button')));
      await tester.pumpAndSettle();
      await tester
          .tap(find.byKey(const Key('reef_tide_run_confirm_abort_button')));
      await tester.pumpAndSettle();
      expect(notifier.restoreActiveTideRunState(), isNull);
      expect(find.byType(InlineStationInspector), findsNothing);
    });

    test(
        'Gate R: Disconnected/looping tiles prioritize CONNECT badge over UPGRADE even when congested',
        () {
      final caption = resolveStationCaptionSpec(
        isDisconnectedOrLooping: true,
        isDeadEndStation: false,
        isCongested: true,
        canUpgrade: true,
        isFocused: true,
        shortRoleLabel: 'Clam +1',
      );
      expect(caption, isNotNull);
      expect(caption!.text, equals(ReefFoundryConstants.labelConnect));
      expect(caption.icon, equals(BoardHintIcon.connectLink));

      // Connected congested tile still shows UPGRADE when upgradeable
      final connectedCaption = resolveStationCaptionSpec(
        isDisconnectedOrLooping: false,
        isDeadEndStation: false,
        isCongested: true,
        canUpgrade: true,
        isFocused: false,
        shortRoleLabel: 'Coral ×2.5',
      );
      expect(connectedCaption, isNotNull);
      expect(
        connectedCaption!.text,
        equals(ReefFoundryConstants.labelUpgrade.toUpperCase()),
      );
    });

    test(
        'ReefFoundryBoardPainter renders Tide Run overflow countdown rings, thermal vents, boulders, previews, and disconnected badges without error',
        () {
      final TideRunState tide = TideRunState.initial(
        seed: 42,
        mapLayout: TideMapLayout.ventRidge,
      );
      final Map<String, StationQueueState> queues =
          Map<String, StationQueueState>.from(tide.stationQueues);
      final String firstKey = queues.keys.first;
      queues[firstKey] = queues[firstKey]!.copyWith(
        queueCount: 6,
        overflowSeconds: 11.5, // > 60% urgent crimson pulse!
      );

      final ReefFoundryBoardPainter painter = ReefFoundryBoardPainter(
        gridTiles: tide
            .toCanvasGameState(
              const FerrisGameState(gridTiles: <ReefTile>[]),
            )
            .gridTiles,
        packets: const <PacketEntity>[
          PacketEntity(id: 1, col: 2, row: 1, isBug: true),
        ],
        simulationTick: 12,
        phase: 1.2,
        overclockActive: true,
        cursorCol: 2,
        cursorRow: 2,
        tideStationQueues: queues,
        tideMapLayout: TideMapLayout.ventRidge,
        disconnectedTileIndices: const <int>{0, 1},
        previewNodeKind: ReefNodeKind.turret,
        previewDirection: GridDirection.east,
        highlightDredgeTargets: true,
        onboardingArrow: (fromCol: 2, fromRow: 1, toCol: 4, toRow: 1),
      );

      final ui.PictureRecorder recorder = ui.PictureRecorder();
      final Canvas canvas = Canvas(recorder);
      painter.paint(canvas, const Size(600.0, 400.0));
      final ui.Picture picture = recorder.endRecording();
      picture.dispose();
    });

    testWidgets(
        'Gate R (P0-7): Re-tapping active tab preserves child keyboard controls and bare KeyN does not open reset modal',
        (tester) async {
      final FerrisSessionStorage storage =
          FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
      late FerrisGameNotifier notifier;
      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            ferrisGameProvider.overrideWith((ref) {
              notifier = FerrisGameNotifier(ref: ref, storage: storage);
              return notifier;
            }),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 960.0,
                height: 700.0,
                child: FerrisGamePortalOverlay(child: SizedBox.shrink()),
              ),
            ),
          ),
        ),
      );
      notifier.openFullScreenGame(initialTab: FerrisSanctuaryTab.foundry);
      await tester.pumpAndSettle();

      // Bare KeyN must NOT trigger Start New Game confirmation dialog
      await tester.sendKeyEvent(LogicalKeyboardKey.keyN);
      await tester.pumpAndSettle();
      expect(find.text(FerrisGamePortalConstants.newGameTitle), findsNothing);

      // Re-tapping the active Foundry tab must NOT kill Reef keyboard cursor controls
      await tester.tap(find.byKey(FerrisGameConstants.foundryTabKey));
      await tester.pumpAndSettle();
      await tester.sendKeyEvent(LogicalKeyboardKey.arrowRight);
      await tester.pump();
      await tester.sendKeyEvent(LogicalKeyboardKey.arrowDown);
      await tester.pump();
      // Pressing R rotates the focused station or build direction via Reef's child key handler
      final GridDirection beforeDir = notifier.state.selectedBuildDirection;
      await tester.sendKeyEvent(LogicalKeyboardKey.keyR);
      await tester.pump();
      expect(
        notifier.state.selectedBuildDirection,
        equals(beforeDir.rotatedClockwise),
      );
    });

    testWidgets(
        'Gate R (P1-8): Hovering does not overwrite selection and single-clicking a station inspects without rotating',
        (tester) async {
      final FerrisSessionStorage storage =
          FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
      late FerrisGameNotifier notifier;
      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            ferrisGameProvider.overrideWith((ref) {
              notifier = FerrisGameNotifier(ref: ref, storage: storage);
              return notifier;
            }),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 960.0,
                height: 640.0,
                child: FerrisReefFoundryView(),
              ),
            ),
          ),
        ),
      );
      await tester.pump();

      final Rect canvasRect =
          tester.getRect(find.byKey(FerrisGameConstants.foundryGridCanvasKey));
      final double cellW = canvasRect.width / FerrisGameConstants.gridCols;
      final double cellH = canvasRect.height / FerrisGameConstants.gridRows;
      // Starter Clam sits at (2, 1) facing east
      final Offset clamCenter = Offset(
        canvasRect.left + (2.5 * cellW),
        canvasRect.top + (1.5 * cellH),
      );
      final Offset row0Cell = Offset(
        canvasRect.left + (0.5 * cellW),
        canvasRect.top + (0.5 * cellH),
      );

      final GridDirection initialDir = notifier.state.tileAt(2, 1).direction;
      final TestGesture mouse =
          await tester.createGesture(kind: PointerDeviceKind.mouse);
      await mouse.addPointer(location: Offset.zero);
      addTearDown(mouse.removePointer);

      // Hover directly over (2, 1) BEFORE clicking -> single click must INSPECT, NOT rotate
      await mouse.moveTo(clamCenter);
      await tester.pump();
      await tester.tapAt(clamCenter);
      await tester.pump();
      expect(notifier.state.tileAt(2, 1).direction, equals(initialDir));
      expect(notifier.state.statusTickerMessage, contains('Selected'));

      // Move mouse across row 0 toward header buttons -> selection stays on (2, 1)
      await mouse.moveTo(row0Cell);
      await tester.pump();
      await tester.sendKeyEvent(LogicalKeyboardKey.keyR);
      await tester.pump();
      expect(
        notifier.state.tileAt(2, 1).direction,
        equals(initialDir.rotatedClockwise),
      );
    });

    testWidgets(
        'Gate R (P1-10): ReefTideDraftModal claims keyboard focus immediately inside FerrisReefFoundryView',
        (tester) async {
      final FerrisSessionStorage storage =
          FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
        ],
      );
      addTearDown(container.dispose);

      // Seed an active Tide Run one tick before Weekly Draft pause
      TideRunState tide =
          TideRunState.initial(seed: 19).autoConnectHarvesters();
      for (int i = 0; i < TideRunConstants.defaultTicksPerWeek - 1; i++) {
        tide = tide.step();
      }
      expect(tide.outcome, equals(TideRunOutcome.inProgress));
      container.read(ferrisGameProvider.notifier).saveActiveTideRunState(tide);

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 960.0,
                height: 640.0,
                child: FerrisReefFoundryView(),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byType(ReefTideDraftModal), findsNothing);

      // Step once into pausedForDraft while FerrisReefFoundryView already holds focus
      await tester.tap(find.byKey(FerrisGameConstants.stepSimulationButtonKey));
      await tester.pumpAndSettle();
      expect(find.byType(ReefTideDraftModal), findsOneWidget);

      // ArrowRight + Enter selects card index 1 and confirms without manual click
      await tester.sendKeyEvent(LogicalKeyboardKey.arrowRight);
      await tester.pump();
      await tester.sendKeyEvent(LogicalKeyboardKey.enter);
      await tester.pumpAndSettle();
      expect(find.byType(ReefTideDraftModal), findsNothing);
    });
  });
}
