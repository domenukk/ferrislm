import 'dart:io';

import 'package:ferrislm_app/src/core/constants/ferris_arcade_constants.dart';
import 'package:ferrislm_app/src/core/constants/reef_foundry_constants.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen_panels.dart';
import 'package:ferrislm_app/src/features/composer/models/composer_routing_policy.dart';
import 'package:ferrislm_app/src/features/composer/models/context_budget.dart';
import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_arcade_hud_widgets.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_game_portal_overlay.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_battle_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_reef_foundry_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/reef_foundry_transit_painter.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/reef_tide_draft_modal.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/reef_tide_run_end_card.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_companion_mechanics.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_reef_simulator.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/reef_tide_run.dart';
import 'package:ferrislm_app/src/features/layout/providers/desktop_layout_provider.dart';
import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  const FerrisGameThemePalette palette = FerrisGameThemePalette.dark;

  group('ReefFoundryTransitPainter Unit Tests', () {
    test('nodeCenter clamps col and row to valid grid ranges', () {
      final Offset center0 =
          ReefFoundryTransitPainter.nodeCenter(0, 0, 100.0, 80.0);
      expect(center0.dx, closeTo(50.0, 1e-4));
      expect(center0.dy, closeTo(40.0, 1e-4));

      final Offset clampedMax =
          ReefFoundryTransitPainter.nodeCenter(999, 999, 100.0, 80.0);
      expect(
        clampedMax.dx,
        closeTo((FerrisGameConstants.gridCols - 0.5) * 100.0, 1e-4),
      );
      expect(
        clampedMax.dy,
        closeTo((FerrisGameConstants.gridRows - 0.5) * 80.0, 1e-4),
      );
    });

    test('resolveMetroLineColor assigns signature colors based on node kinds',
        () {
      const ReefTile prismTile = ReefTile(
        col: 0,
        row: 0,
        kind: ReefNodeKind.prism,
        direction: GridDirection.east,
      );
      const ReefTile emptyTile = ReefTile(
        col: 1,
        row: 0,
        kind: ReefNodeKind.empty,
        direction: GridDirection.east,
      );
      expect(
        ReefFoundryTransitPainter.resolveMetroLineColor(prismTile, emptyTile),
        ReefFoundryTransitPainter.violetLineColor,
      );

      const ReefTile quantizerTile = ReefTile(
        col: 0,
        row: 0,
        kind: ReefNodeKind.quantizer,
        direction: GridDirection.east,
      );
      expect(
        ReefFoundryTransitPainter.resolveMetroLineColor(
          quantizerTile,
          emptyTile,
        ),
        ReefFoundryTransitPainter.amberLineColor,
      );

      const ReefTile capacitorTile = ReefTile(
        col: 0,
        row: 0,
        kind: ReefNodeKind.capacitor,
        direction: GridDirection.east,
      );
      expect(
        ReefFoundryTransitPainter.resolveMetroLineColor(
          capacitorTile,
          emptyTile,
        ),
        ReefFoundryTransitPainter.tealLineColor,
      );
    });
  });

  List<ReefTile> createTestGrid() => List<ReefTile>.generate(
        FerrisGameConstants.gridRows * FerrisGameConstants.gridCols,
        (i) => ReefTile(
          col: i % FerrisGameConstants.gridCols,
          row: i ~/ FerrisGameConstants.gridCols,
          kind: ReefNodeKind.empty,
        ),
      );

  group('ReefFoundryHeaderBar Widget Tests', () {
    testWidgets('renders wide header layout with income and tide run telemetry',
        (tester) async {
      tester.view.physicalSize = const Size(1200.0, 600.0);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      bool stepped = false;
      bool upgraded = false;
      bool erased = false;

      final FerrisGameState game = FerrisGameState(gridTiles: createTestGrid());
      final TideRunState tideState = TideRunState.initial();

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ReefFoundryHeaderBar(
              palette: palette,
              game: game,
              pearlsPerMin: 142,
              tideRunState: tideState,
              onStepSimulation: () => stepped = true,
              onUpgradeNode: () => upgraded = true,
              onEraseModeToggle: () => erased = true,
            ),
          ),
        ),
      );

      expect(find.byType(ReefTideRunHeaderPill), findsOneWidget);
      expect(
        find.byKey(const Key(ReefFoundryConstants.modeSandboxButtonKey)),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key(ReefFoundryConstants.modeTideRunButtonKey)),
        findsOneWidget,
      );
      expect(
        find.byKey(FerrisGameConstants.stepSimulationButtonKey),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key(ReefFoundryConstants.upgradeNodeButtonKey)),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key(ReefFoundryConstants.paletteEmptyKey)),
        findsOneWidget,
      );

      await tester.tap(find.byKey(FerrisGameConstants.stepSimulationButtonKey));
      expect(stepped, isTrue);

      await tester.tap(
        find.byKey(const Key(ReefFoundryConstants.upgradeNodeButtonKey)),
      );
      expect(upgraded, isTrue);

      await tester.tap(
        find.byKey(const Key(ReefFoundryConstants.paletteEmptyKey)),
      );
      expect(erased, isTrue);
    });

    testWidgets(
        'displays dynamic upgrade cost, Rotate button, and idle yield telemetry when focused station is selected',
        (tester) async {
      tester.view.physicalSize = const Size(1200.0, 600.0);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      bool rotated = false;
      final List<ReefTile> tiles = <ReefTile>[
        for (int r = 0; r < FerrisGameConstants.gridRows; r++)
          for (int c = 0; c < FerrisGameConstants.gridCols; c++)
            if (c == 2 && r == 1)
              const ReefTile(
                col: 2,
                row: 1,
                kind: ReefNodeKind.quantizer,
                level: 2,
                direction: GridDirection.south,
              )
            else
              ReefTile(
                col: c,
                row: r,
                kind: ReefNodeKind.empty,
                direction: GridDirection.east,
              ),
      ];

      final FerrisGameState game = FerrisGameState(gridTiles: tiles);

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ReefFoundryHeaderBar(
              palette: palette,
              game: game,
              pearlsPerMin: 80,
              sparksPerMin: 14,
              cursorCol: 2,
              cursorRow: 1,
              onRotateNode: () => rotated = true,
            ),
          ),
        ),
      );

      // Level 2 station upgrade cost = manualUpgradeCostStep * 2 = 30 * 2 = 60 + Shell SVG
      expect(find.text('60'), findsOneWidget);
      expect(
          find.byKey(FerrisGameConstants.rotateNodeButtonKey), findsOneWidget);
      expect(find.text('+80/m'), findsOneWidget);
      expect(find.text('+14/m'), findsOneWidget);
      expect(find.byType(InlineStationInspector), findsOneWidget);

      await tester.tap(find.byKey(FerrisGameConstants.rotateNodeButtonKey));
      expect(rotated, isTrue);
    });

    testWidgets('renders narrow layout below breakpoint', (tester) async {
      tester.view.physicalSize = const Size(400.0, 800.0);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      final FerrisGameState game = FerrisGameState(gridTiles: createTestGrid());

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ReefFoundryHeaderBar(
              palette: palette,
              game: game,
              pearlsPerMin: 55,
              sparksPerMin: 9,
            ),
          ),
        ),
      );

      expect(find.text('+55/m'), findsOneWidget);
      expect(find.text('+9/m'), findsOneWidget);
      expect(find.byType(ReefTideRunHeaderPill), findsOneWidget);
    });
  });

  group('ReefFoundryLagoonCanvas Widget Tests', () {
    test('resolveCell correctly maps pixels to grid coordinates', () {
      const double cellW = 100.0;
      const double cellH = 100.0;

      final cell0 = ReefFoundryLagoonCanvas.resolveCell(
        const Offset(50.0, 50.0),
        cellW,
        cellH,
      );
      expect(cell0.col, equals(0));
      expect(cell0.row, equals(0));

      final cellFar = ReefFoundryLagoonCanvas.resolveCell(
        const Offset(350.0, 250.0),
        cellW,
        cellH,
      );
      expect(cellFar.col, equals(3));
      expect(cellFar.row, equals(2));
    });

    testWidgets('handles tap, hover, and drag gestures', (tester) async {
      tester.view.physicalSize = const Size(600.0, 400.0);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      int tappedCol = -1;
      int tappedRow = -1;
      int hoveredCol = -1;
      int hoveredRow = -1;
      int longPressedCol = -1;
      int longPressedRow = -1;

      final FerrisGameState game = FerrisGameState(gridTiles: createTestGrid());
      final AnimationController anim = AnimationController(
        vsync: const TestVSync(),
        duration: const Duration(seconds: 2),
      );
      anim.value = 0.5;
      addTearDown(anim.dispose);

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SizedBox(
              width: 600.0,
              height: 400.0,
              child: ReefFoundryLagoonCanvas(
                palette: palette,
                game: game,
                animController: anim,
                onTapTile: (c, r) {
                  tappedCol = c;
                  tappedRow = r;
                },
                onHover: (c, r) {
                  hoveredCol = c;
                  hoveredRow = r;
                },
                onLongPressTile: (c, r) {
                  longPressedCol = c;
                  longPressedRow = r;
                },
              ),
            ),
          ),
        ),
      );

      // Tap on canvas at (50, 50) -> col 0, row 0
      await tester.tapAt(const Offset(50.0, 50.0));
      expect(tappedCol, equals(0));
      expect(tappedRow, equals(0));

      // Mouse hover on canvas at (50, 50) -> col 0, row 0
      final TestGesture hoverGesture =
          await tester.createGesture(kind: PointerDeviceKind.mouse);
      await hoverGesture.addPointer(location: Offset.zero);
      addTearDown(hoverGesture.removePointer);
      await hoverGesture.moveTo(const Offset(50.0, 50.0));
      await tester.pump();
      expect(hoveredCol, equals(0));
      expect(hoveredRow, equals(0));

      // Long press at (150, 150) -> col 1, row 1
      await tester.longPressAt(const Offset(150.0, 150.0));
      expect(longPressedCol, equals(1));
      expect(longPressedRow, equals(1));
    });
  });

  group('FerrisReefFoundryView Calm Sandbox & Tap Ergonomics Tests', () {
    late Directory tempDir;

    setUp(() {
      tempDir = Directory.systemTemp.createTempSync('ferris_reef_sandbox_');
    });

    tearDown(() {
      if (tempDir.existsSync()) {
        tempDir.deleteSync(recursive: true);
      }
    });

    testWidgets(
        'default persistent sandbox never silently floods or pops draft modal and focuses station on first tap before rotating on second tap',
        (tester) async {
      tester.view.physicalSize = const Size(1200.0, 720.0);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      final FerrisSessionStorage storage =
          FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
      late FerrisGameNotifier capturedNotifier;

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            ferrisGameProvider.overrideWith((ref) {
              capturedNotifier = FerrisGameNotifier(ref: ref, storage: storage);
              return capturedNotifier;
            }),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 1200.0,
                height: 720.0,
                child: FerrisReefFoundryView(),
              ),
            ),
          ),
        ),
      );
      await tester.pump();

      // Default starter grid has a connected route; header pill shows idle /m rates + custom SVGs
      expect(find.byType(ReefTideRunHeaderPill), findsOneWidget);
      expect(find.textContaining('/m'), findsWidgets);

      // Step 80 simulation ticks: default sandbox should NEVER pop up ReefTideDraftModal or ReefTideRunEndCard
      for (int i = 0; i < 80; i++) {
        capturedNotifier.stepSimulation(forceWhenPaused: true);
      }
      await tester.pump();
      expect(find.byType(ReefTideDraftModal), findsNothing);
      expect(find.byType(ReefTideRunEndCard), findsNothing);

      // Verify starter tile at (4, 0) is an occupied Coral facing east
      expect(capturedNotifier.state.tileAt(4, 0).kind, ReefNodeKind.quantizer);
      expect(
        capturedNotifier.state.tileAt(4, 0).direction,
        GridDirection.east,
      );

      final Finder canvasFinder =
          find.byKey(FerrisGameConstants.foundryGridCanvasKey);
      final Rect canvasRect = tester.getRect(canvasFinder);
      final double cellW = canvasRect.width / FerrisGameConstants.gridCols;
      final double cellH = canvasRect.height / FerrisGameConstants.gridRows;
      final Offset tile40Center = Offset(
        canvasRect.left + 4.5 * cellW,
        canvasRect.top + 0.5 * cellH,
      );

      // 1st tap on unfocused occupied station (4, 0): focuses & inspects WITHOUT rotating
      await tester.tapAt(tile40Center);
      await tester.pump();
      expect(find.byType(InlineStationInspector), findsOneWidget);
      expect(
        find.byKey(FerrisGameConstants.rotateNodeButtonKey),
        findsOneWidget,
      );
      expect(
        capturedNotifier.state.tileAt(4, 0).direction,
        GridDirection.east,
      );

      // 2nd tap on already-focused station (4, 0): rotates 90° clockwise to south
      await tester.tapAt(tile40Center);
      await tester.pump();
      expect(
        capturedNotifier.state.tileAt(4, 0).direction,
        GridDirection.south,
      );

      // Tapping the Rotate badge in the header bar rotates another 90° clockwise to west
      await tester.tap(find.byKey(FerrisGameConstants.rotateNodeButtonKey));
      await tester.pump();
      expect(
        capturedNotifier.state.tileAt(4, 0).direction,
        GridDirection.west,
      );
    });

    testWidgets(
        'opening game portal and switching to Reef Foundry unfocuses underlying TextField and never re-focuses it',
        (tester) async {
      final FerrisSessionStorage storage =
          FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
      final FocusNode chatFieldFocusNode = FocusNode(debugLabel: 'ChatInput');
      addTearDown(chatFieldFocusNode.dispose);
      late FerrisGameNotifier notifier;

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            ferrisObservedChatStateProvider
                .overrideWith((ref) => FerrisObservedChatNotifier()),
            ferrisGameProvider.overrideWith((ref) {
              notifier = FerrisGameNotifier(ref: ref, storage: storage);
              return notifier;
            }),
          ],
          child: MaterialApp(
            home: FerrisGamePortalOverlay(
              child: Scaffold(
                body: TextField(
                  key: const Key('underlying_chat_text_field'),
                  focusNode: chatFieldFocusNode,
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pump();

      // Focus the underlying chat TextField as if the user was typing on Android
      chatFieldFocusNode.requestFocus();
      await tester.pump();
      expect(chatFieldFocusNode.hasFocus, isTrue);

      // Open the Ferris Game Portal overlay -> must unfocus the underlying TextField
      notifier.openFullScreenGame(initialTab: FerrisSanctuaryTab.sanctuary);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 50));
      expect(chatFieldFocusNode.hasFocus, isFalse);

      // Switch to Reef Foundry -> disposing Sanctuary's FocusNode must NOT pop focus back to chatFieldFocusNode!
      notifier.selectTab(FerrisSanctuaryTab.foundry);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 50));
      expect(chatFieldFocusNode.hasFocus, isFalse);

      // Switch to Arcade -> back to Reef Foundry -> still never focuses chatFieldFocusNode
      notifier.selectTab(FerrisSanctuaryTab.arcade);
      await tester.pump();
      notifier.selectTab(FerrisSanctuaryTab.foundry);
      await tester.pump();
      expect(chatFieldFocusNode.hasFocus, isFalse);
      await tester.pump(const Duration(seconds: 5));
    });

    test(
        'smart placement, auto-connect harvesters, and full state & Tide Run persistence work end-to-end',
        () {
      final FerrisSessionStorage storage =
          FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          ferrisObservedChatStateProvider
              .overrideWith((ref) => FerrisObservedChatNotifier()),
        ],
      );
      addTearDown(container.dispose);

      final FerrisGameNotifier notifier =
          container.read(ferrisGameProvider.notifier);

      // All 8 ReefNodeKind buildable stations are unlocked at Level 1 with 180 initial Shells
      expect(
        container.read(ferrisGameProvider).computeTokens,
        equals(FerrisGameConstants.initialComputeTokens),
      );
      for (final ReefNodeKind kind in ReefFoundryControlsBar.dockItems) {
        expect(kind.unlockLevel, equals(1));
      }

      // Smart Tide Run auto-connect routes starting Clams to Ferris Cove without overwriting Clams
      final TideRunState initialTide =
          TideRunState.initial(seed: 101).autoConnectHarvesters();
      expect(initialTide.streamsUsed, greaterThan(0));
      int clamCount = 0;
      for (final List<ReefTile> row in initialTide.grid) {
        for (final ReefTile tile in row) {
          if (tile.kind == ReefNodeKind.harvester) clamCount++;
        }
      }
      expect(clamCount, equals(TideRunConstants.startingClamsCount));

      // TideRunState JSON round-trip and persistence via FerrisGameNotifier
      notifier.saveActiveTideRunState(initialTide, bestScore: 320);
      notifier.selectTab(FerrisSanctuaryTab.foundry);
      notifier.toggleSoundEffects();
      notifier.selectBuildNodeKind(ReefNodeKind.prism);
      notifier.rotateBuildDirection();

      // Reload from disk into a fresh ProviderContainer
      final ProviderContainer restoredContainer = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          ferrisObservedChatStateProvider
              .overrideWith((ref) => FerrisObservedChatNotifier()),
        ],
      );
      addTearDown(restoredContainer.dispose);

      final FerrisGameState restoredState =
          restoredContainer.read(ferrisGameProvider);
      final FerrisGameNotifier restoredNotifier =
          restoredContainer.read(ferrisGameProvider.notifier);
      expect(restoredState.activeTab, equals(FerrisSanctuaryTab.foundry));
      expect(restoredState.soundEnabled, isFalse);
      expect(restoredState.selectedBuildKind, equals(ReefNodeKind.prism));
      expect(restoredState.selectedBuildDirection, equals(GridDirection.south));
      expect(restoredNotifier.persistedTideRunBestScore, equals(320));
      final TideRunState? restoredTide =
          restoredNotifier.restoreActiveTideRunState();
      expect(restoredTide, isNotNull);
      expect(restoredTide!.streamsUsed, equals(initialTide.streamsUsed));
    });

    test(
        'adversarial corner cases (malformed JSON, NaN/Infinity floats, empty grids, negative coords, zero canvas) never crash',
        () {
      // 1. Malformed/corrupted JSON payloads across all persistent models
      const FerrisGameState baseState = FerrisGameState(
        gridTiles: <ReefTile>[],
      );
      final FerrisGameState restoredBadJson = baseState.applyPersistentJson(
        <String, Object?>{
          'computeTokens': double.nan,
          'goldenSparks': 'not_a_number',
          'xp': -999,
          'level': double.infinity,
          'happiness': double.nan,
          'energy': double.negativeInfinity,
          'resonanceProgress': '0.75',
          'petInteractionsCount': <int>[1, 2],
          'totalTokensRefined': true,
          'totalBugsZapped': null,
          'highScoreCatcher': double.nan,
          'simulationTick': -10,
          'overclockTicksRemaining': double.infinity,
          'lastActiveEpochMs': 'invalid',
          'careReadyAtEpochMs': <String, Object?>{
            'petHead': -5000,
            'feedRustTreat': 'bad',
            'unknownAction': 12345,
          },
          'careDayUtc': 'bad',
          'careActionsTodayCount': double.nan,
          'activeTab': 999,
          'soundEnabled': 'false',
          'selectedBuildKind': <String>['bad'],
          'selectedBuildDirection': 42,
          'equippedCosmetics': <String, Object?>{
            'hat': 123,
            'hair': false,
            'accessory': <String>[],
            'shellColor': <String, int>{'a': 1},
            'activePose': 99,
          },
          'unlockedHats': <Object?>[123, null, 'rustCrown'],
          'unlockedHair': 'not_a_list',
          'unlockedAccessories': <Object?>[true],
          'unlockedShellColors': <Object?>[double.nan],
          'enabledAutoRules': <Object?>[42],
          'researchLevels': <String, Object?>{
            'startingStreams': double.nan,
            'overclockEfficiency': 999,
          },
          'gridTiles': <Object?>[
            'not_a_map',
            <String, Object?>{
              'col': -50,
              'row': 999,
              'kind': 123,
              'direction': false,
              'level': -10,
              'processedCount': double.nan,
              'hasBug': 'yes',
              'capacitorCharge': double.infinity,
            },
          ],
          'pocketRpgState': <String, Object?>{
            'activeParty': <Object?>[123, null, 'not_a_species'],
            'partyLevels': <String, Object?>{'primeFerris': double.nan},
            'partyHp': <String, Object?>{'primeFerris': 'bad'},
            'permAtkBonus': 'bad',
            'permDefBonus': double.nan,
            'tideRunBestScore': 'not_an_int',
            'tideRunsCount': double.infinity,
          },
        },
      );
      expect(
        restoredBadJson.gridTiles.length,
        equals(FerrisGameConstants.gridCols * FerrisGameConstants.gridRows),
      );
      expect(restoredBadJson.happiness.isFinite, isTrue);
      expect(restoredBadJson.energy.isFinite, isTrue);
      expect(restoredBadJson.levelProgress.isFinite, isTrue);
      expect(restoredBadJson.soundEnabled, isFalse);
      expect(
        restoredBadJson.careCooldownRemaining(
          FerrisCompanionAction.petHead,
          1000,
        ),
        equals(Duration.zero),
      );
      expect(restoredBadJson.tileAt(-1, 1).col, equals(0));
      expect(
        restoredBadJson.tileAt(99, 99).col,
        equals(FerrisGameConstants.gridCols - 1),
      );

      // 2. PacketEntity, SaveSlot, DailyQuest, DailyStreak, Logbook, TideRun, Cosmetics malformed JSON
      final PacketEntity badPacket = PacketEntity.fromJson(<String, Object?>{
        'id': double.nan,
        'col': -99,
        'row': 999,
        'direction': 123,
        'progress': double.infinity,
        'valueMultiplier': double.nan,
        'isCorrupted': 'true',
        'colorIndex': -5,
      });
      expect(
          badPacket.col, inInclusiveRange(0, FerrisGameConstants.gridCols - 1));
      expect(
          badPacket.row, inInclusiveRange(0, FerrisGameConstants.gridRows - 1));
      expect(badPacket.progress.isFinite, isTrue);
      expect(badPacket.valueMultiplier.isFinite, isTrue);

      final FerrisSaveSlotSummary badSlot =
          FerrisSaveSlotSummary.fromJson(<String, Object?>{
        'slotId': 123,
        'displayName': false,
        'savedAtIso': null,
        'level': double.nan,
        'computeTokens': 'bad',
        'totalTokensRefined': double.infinity,
        'hat': 99,
        'shellColor': true,
        'filePath': 42,
        'stateSnapshot': 'not_a_map',
      });
      expect(badSlot.level, greaterThanOrEqualTo(1));

      final DailyQuest badQuest = DailyQuest.fromJson(<String, Object?>{
        'id': 99,
        'category': false,
        'title': null,
        'targetCount': -10,
        'currentCount': double.nan,
        'rewardSparks': 'bad',
        'isClaimed': 'true',
      });
      expect(badQuest.progressRatio.isFinite, isTrue);
      expect(badQuest.isClaimed, isTrue);

      final DailyStreakState badStreak =
          DailyStreakState.fromJson(<String, Object?>{
        'streakDays': -50,
        'lastActiveDate': 12345,
        'isBonusClaimedToday': 1,
      });
      expect(badStreak.streakDays, greaterThanOrEqualTo(0));
      expect(badStreak.isBonusClaimedToday, isTrue);

      final LogbookAchievement badAchievement =
          LogbookAchievement.fromJson(<String, Object?>{
        'id': 123,
        'category': true,
        'title': 456,
        'targetValue': 0,
        'currentValue': double.infinity,
        'rewardSparks': double.nan,
      });
      expect(badAchievement.progressRatio.isFinite, isTrue);

      // 3. Empty/short gridTiles and negative coordinate wrap protection
      const FerrisGameState emptyGridState = FerrisGameState(
        gridTiles: <ReefTile>[],
        happiness: double.nan,
        energy: double.infinity,
        packets: <PacketEntity>[
          PacketEntity(
            id: 1,
            col: -10,
            row: 99,
            progress: double.nan,
            valueMultiplier: double.infinity,
          ),
        ],
      );
      final steppedGrid = FerrisReefSimulator.stepReefGrid(
        state: emptyGridState,
        nextTick: 1,
        initialPacketId: 10,
      );
      expect(
        steppedGrid.grid.length,
        equals(FerrisGameConstants.gridCols * FerrisGameConstants.gridRows),
      );

      final prodRates = FerrisReefProductionCalculator.computePearlsPerMinute(
        const <ReefTile>[],
        moodMultiplier: double.nan,
      );
      expect(prodRates.pearlsPerMinute.isFinite, isTrue);
      expect(prodRates.sparksPerMinute.isFinite, isTrue);

      final offlineCatchup = computeOfflineCatchup(
        gridTiles: const <ReefTile>[],
        effectiveFoundryMultiplier: double.nan,
        nowMs: 600000,
        baselineMs: 0,
      );
      expect(offlineCatchup.earnedPearls, greaterThanOrEqualTo(0));

      final netStats = FerrisReefSynergies.inspectNetworkStats(
        const <ReefTile>[],
        const <PacketEntity>[],
      );
      expect(netStats.activeSynergyCount, equals(0));

      // Negative col = -1, row = 1 must NOT alias to idx = 5 (col 5, row 0)
      final FerrisGameState? badConnect =
          FerrisCompanionMechanics.connectAdjacentMetroTiles(
        const FerrisGameState(gridTiles: <ReefTile>[]),
        fromCol: -1,
        fromRow: 1,
        toCol: 0,
        toRow: 1,
      );
      expect(badConnect, isNull);

      // 4. Lagoon canvas zero/NaN size & offsets, TideRun NaN dt, and Arcade NaN inputs
      expect(
        ReefFoundryLagoonCanvas.resolveCell(
          const Offset(10, 10),
          0.0,
          0.0,
        ),
        equals((col: 0, row: 0)),
      );
      expect(
        ReefFoundryLagoonCanvas.resolveCell(
          const Offset(double.nan, double.infinity),
          100.0,
          80.0,
        ),
        equals((col: 0, row: 0)),
      );

      final TideRunState tide = TideRunState.initial(seed: 7);
      final TideRunState tideAfterNan =
          tide.step(dtSeconds: double.nan).step(dtSeconds: -10.0);
      expect(tideAfterNan.tick, equals(2));

      final double intensity =
          FerrisArcadeSimulator.calculateAsymptoticIntensity(
        elapsedSec: -90.0,
        score: -100,
        waveNumber: -5,
      );
      expect(intensity.isFinite, isTrue);
      expect(
        FerrisArcadeSimulator.selectSpawnKindForWave(
          id: -7,
          waveNumber: -2,
          asymptoticIntensity: double.nan,
        ),
        isNotNull,
      );
      final ArcadeCatchStepResult catchStep =
          FerrisArcadeSimulator.simulateArcadeCatchStep(
        currentItems: const <FallingArcadeItem>[
          FallingArcadeItem(
            id: 1,
            x: double.nan,
            y: 0.80,
            vy: double.infinity,
            kind: FallingOrbKind.attentionOrb,
          ),
        ],
        catcherX: double.nan,
        tick: -3,
        nextItemId: 2,
        dt: double.nan,
        elapsedSec: double.infinity,
        feverSecRemaining: 5.0,
        feverMultiplier: double.nan,
      );
      expect(catchStep.scoreDelta, greaterThanOrEqualTo(0));

      // 5. Composer, ContextBudget, DesktopLayout, and ChatScreenPanels corner-case JSON
      final ContextCompactionConfig compaction =
          ContextCompactionConfig.fromJson(<String, Object?>{
        'autoCompactTriggerPct': double.nan,
        'preservedRecentTurns': 'invalid',
        'minElidedToolResultBytes': double.infinity,
        'stripHistoricalReasoning': 'false',
        'elideUnbookmarkedToolResults': 0,
        'preserveSalientUserPrompts': 1,
      });
      expect(compaction.autoCompactTriggerPct, inInclusiveRange(50, 100));
      expect(compaction.stripHistoricalReasoning, isFalse);
      expect(compaction.elideUnbookmarkedToolResults, isFalse);
      expect(compaction.preserveSalientUserPrompts, isTrue);

      final BaselineContextBreakdown breakdown =
          BaselineContextBreakdown.fromInspectorReportJson(<String, dynamic>{
        'per_tool_usage': 'not_a_list',
        'per_skill_usage': <Object?>[
          'not_a_map',
          <String, Object?>{
            'name': 123,
            'tokens': double.nan,
            'bytes': '256',
            'cached_in_zone0': 'false',
          },
        ],
        'system_instructions_tokens': '512',
        'tools_tokens': double.infinity,
      });
      expect(breakdown.systemPromptTokens, equals(512));
      expect(breakdown.perSkillEntries.single.bytes, equals(256));
      expect(breakdown.perSkillEntries.single.cachedInZone0, isFalse);

      final ComposerRoutingOverrideState? routing =
          ComposerRoutingOverrideState.tryFromJson(<String, Object?>{
        'policy': 12345,
        'pinnedTier': false,
        'pinnedModelId': <int>[1],
        'latestTrace': <String, Object?>{
          'answered_directly_by_pre_agent': 'true',
          'coalesced_into_active_prefill': 0,
          'triage_attempts': double.nan,
        },
      });
      expect(routing, isNotNull);
      expect(routing!.policy, equals(ComposerRoutingPolicy.auto));
      expect(routing.latestTrace!.answeredDirectlyByPreAgent, isTrue);

      final DesktopLayoutNotifier layoutNotifier = DesktopLayoutNotifier();
      layoutNotifier.resizeLeft(10.0, 0.0);
      layoutNotifier.resizeLeft(double.nan, double.infinity);
      layoutNotifier.resizeRight(10.0, 0.0);
      expect(layoutNotifier.state.leftPanelWidth.isFinite, isTrue);
      expect(layoutNotifier.state.rightPanelWidth.isFinite, isTrue);

      final ChatScreenPanelsNotifier panelsNotifier =
          ChatScreenPanelsNotifier();
      panelsNotifier.restoreFromJsonMap(<String, Object?>{
        'workbenchDrawerMode': 999,
        'isContextInspectorOpen': 'true',
        'isRightInspectorExplicitlyOpened': 0,
      });
      expect(panelsNotifier.state.isContextInspectorOpen, isTrue);
      expect(panelsNotifier.state.isRightInspectorExplicitlyOpened, isFalse);

      // 6. Single-sided min/max clamping in safeJsonInt / safeJsonDouble
      expect(safeJsonInt(-50, 0, min: 0), equals(0));
      expect(safeJsonInt(500, 0, max: 100), equals(100));
      expect(safeJsonDouble(-5.0, 0.0, min: 0.0), equals(0.0));
      expect(safeJsonDouble(50.0, 0.0, max: 10.0), equals(10.0));

      // 7. TideRunState.tryFromJson with non-Map cells in a 6-element row & confirmDraftCard out-of-bounds
      final List<Object?> badRow = <Object?>[
        'not_a_map',
        null,
        123,
        false,
        <String, Object?>{'kind': 999, 'level': -5},
        <String, Object?>{'kind': 'coreNest'},
      ];
      final TideRunState? restoredTideBadCells =
          TideRunState.tryFromJson(<String, Object?>{
        'seed': 'not_int',
        'week': -10,
        'tick': double.nan,
        'streamBudget': double.infinity,
        'streamsUsed': -5,
        'score': -999,
        'outcome': 123,
        'grid': <Object?>[badRow, badRow, badRow, badRow],
        'stationQueues': <String, Object?>{
          '0_0': <String, Object?>{
            'col': -5,
            'row': 99,
            'queueCount': -10,
            'overflowSeconds': double.nan,
          },
        },
        'packets': <Object?>[
          'bad',
          <String, Object?>{
            'col': -9,
            'row': 99,
            'progress': double.nan,
            'value': double.infinity,
          },
        ],
        'currentDraftOptions': <Object?>['streams', 999],
        'selectedDraftIndex': 999,
        'mapLayout': 456,
        'coveDeliveryMultiplier': double.nan,
      });
      expect(restoredTideBadCells, isNotNull);
      expect(
        restoredTideBadCells!.grid.every(
          (List<ReefTile> r) => r.length == FerrisGameConstants.gridCols,
        ),
        isTrue,
      );
      final TideRunState confirmedAfterOutOfBounds = restoredTideBadCells
          .copyWith(selectedDraftIndex: 999)
          .confirmDraftCard();
      expect(confirmedAfterOutOfBounds.currentDraftOptions, isEmpty);

      // 8. FerrisGameNotifier grid operations with negative/out-of-bounds coords
      final FerrisSessionStorage storage =
          FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          ferrisObservedChatStateProvider
              .overrideWith((ref) => FerrisObservedChatNotifier()),
        ],
      );
      addTearDown(container.dispose);
      final FerrisGameNotifier notifier =
          container.read(ferrisGameProvider.notifier);
      notifier.onGridTileTapped(-1, 1);
      notifier.onGridTileTapped(99, 99);
      notifier.rotateGridTile(-1, 1);
      notifier.upgradeGridTile(-1, 1);
      notifier.inspectOccupiedTile(-1, 1);
      notifier.autoConnectUnlinkedReefStations();
      expect(
        container.read(ferrisGameProvider).gridTiles.length,
        equals(FerrisGameConstants.gridCols * FerrisGameConstants.gridRows),
      );
    });

    testWidgets(
        'ArcadeTopHudBar, ArcadeGameOverCard, and FerrisPocketBattleView handle negative/NaN/corrupted state without crashing',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Column(
              children: <Widget>[
                ArcadeTopHudBar(
                  palette: palette,
                  currentScore: -250,
                  bestScore: -100,
                  isNewBest: false,
                  waveNumber: -5,
                  waveArchetype: TidepoolWaveArchetype.values.first,
                  catcherCombo: -10,
                  comboMult: double.nan,
                  feverSecRemaining: double.nan,
                  magnetSecRemaining: double.infinity,
                  slowMoSecRemaining: -3.0,
                  bubbleAegisCharges: -2,
                  lives: 99999,
                  gracePipsRemaining: -5,
                  isCompactWidth: false,
                  snapCooldownRemaining: double.nan,
                  isGameOver: false,
                  onRestartRun: () {},
                  onTriggerSnap: () {},
                ),
                Expanded(
                  child: ArcadeGameOverCard(
                    palette: palette,
                    isNewBest: false,
                    currentScore: -999,
                    bestScore: -50,
                    payout: const ArcadeRunPayout(
                      finalScore: -999,
                      finalWave: -3,
                      shellsAwarded: -120,
                      sparksAwarded: -5,
                      newMilestones: <int>[],
                    ),
                    onPlayAgain: () {},
                  ),
                ),
              ],
            ),
          ),
        ),
      );
      await tester.pump();
      expect(tester.takeException(), isNull);
      expect(
        (tester.widget<Text>(
          find.byKey(const Key(FerrisArcadeConstants.scoreLabelKey)),
        )).data,
        equals('0'),
      );
      expect(
        (tester.widget<Text>(
          find.byKey(const Key(FerrisArcadeConstants.finalScoreLabelKey)),
        )).data,
        equals('0'),
      );
      expect(
        (tester.widget<Text>(
          find.byKey(const Key(FerrisArcadeConstants.payoutRewardPillKey)),
        )).data,
        equals('Run Earned: +0 Shells'),
      );

      final FerrisSessionStorage storage =
          FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          ferrisObservedChatStateProvider
              .overrideWith((ref) => FerrisObservedChatNotifier()),
        ],
      );
      addTearDown(container.dispose);
      container.read(ferrisGameProvider.notifier).savePocketRpgState(
        <String, Object?>{
          'activeParty': <Object?>[123, null],
          'permDefBonus': double.nan,
          'partyHp': <String, Object?>{'primeFerris': double.nan},
        },
      );
      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 800,
                height: 600,
                child: FerrisPocketBattleView(),
              ),
            ),
          ),
        ),
      );
      await tester.pump();
      expect(tester.takeException(), isNull);
    });
  });
}
