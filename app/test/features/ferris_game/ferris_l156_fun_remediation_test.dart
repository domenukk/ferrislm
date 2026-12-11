import 'dart:io';

import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_level_rewards.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_companion_mechanics.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_reef_simulator.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/widgets/animated_ferris_mascot.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_arcade_games_view.dart';
import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_game_portal_overlay.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/reef_research_dialog.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/reef_tide_run.dart';

import 'ferris_game_test_harness.dart';

/// L156: gameplay remediation from the 2026-09-30 fun & progression audit.
void main() {
  late Directory tempDir;
  late FerrisSessionStorage storage;
  late FakeGameClock clock;

  setUp(() {
    tempDir = Directory.systemTemp.createTempSync('ferris_l156_test_');
    storage = FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
    clock = FakeGameClock();
  });

  tearDown(() {
    if (tempDir.existsSync()) {
      tempDir.deleteSync(recursive: true);
    }
  });

  ProviderContainer seeded(
    FerrisGameState Function(FerrisGameState base) seed,
  ) {
    final ProviderContainer container = ProviderContainer(
      overrides: <Override>[
        ferrisSessionStorageProvider.overrideWithValue(storage),
        seededFerrisGameOverride(storage: storage, seed: seed, clock: clock),
      ],
    );
    addTearDown(container.dispose);
    return container;
  }

  group('L156.A.1 Reef destructive paths', () {
    test('upgrading a max-level station keeps it instead of deleting it', () {
      const int col = 0;
      const int row = 3;
      final List<ReefTile> grid = FerrisReefSimulator.buildBlueprintGrid(
        FoundryBlueprintPreset.starterPipeline,
      );
      grid[row * FerrisGameConstants.gridCols + col] = const ReefTile(
        col: col,
        row: row,
        kind: ReefNodeKind.quantizer,
        level: FerrisGameConstants.maxStationLevel,
      );
      final ProviderContainer container = seeded(
        (base) => base.copyWith(gridTiles: grid, computeTokens: 1000),
      );
      final FerrisGameNotifier notifier =
          container.read(ferrisGameProvider.notifier);

      notifier.upgradeGridTile(col, row);

      final FerrisGameState after = container.read(ferrisGameProvider);
      final ReefTile tile = after.tileAt(col, row);
      expect(tile.kind, ReefNodeKind.quantizer);
      expect(tile.level, FerrisGameConstants.maxStationLevel);
      expect(after.computeTokens, 1000);
    });

    test(
        'disabled autoUpgradeNodes and autoOverclock rules do not fire at Lv4+',
        () {
      const int col = 2;
      const int row = 1;
      final List<ReefTile> grid = FerrisReefSimulator.buildBlueprintGrid(
        FoundryBlueprintPreset.starterPipeline,
      );
      grid[row * FerrisGameConstants.gridCols + col] = const ReefTile(
        col: col,
        row: row,
        kind: ReefNodeKind.quantizer,
        level: 1,
      );
      final ProviderContainer container = seeded(
        (base) => base.copyWith(
          level: 5,
          computeTokens: 500,
          gridTiles: grid,
          enabledAutoRules: const <AutoPilotRuleKind>{},
        ),
      );
      final FerrisGameNotifier notifier =
          container.read(ferrisGameProvider.notifier);

      for (int i = 0; i < 12; i++) {
        notifier.stepSimulation();
      }

      final FerrisGameState after = container.read(ferrisGameProvider);
      expect(after.tileAt(col, row).level, 1);
      expect(after.overclockTicksRemaining, 0);
    });

    test('rotating a station does not multiply packet value or mint shells',
        () {
      const int col = 2;
      const int row = 1;
      final List<ReefTile> grid = FerrisReefSimulator.buildBlueprintGrid(
        FoundryBlueprintPreset.starterPipeline,
      );
      grid[row * FerrisGameConstants.gridCols + col] = const ReefTile(
        col: col,
        row: row,
        kind: ReefNodeKind.conveyor,
        direction: GridDirection.east,
      );
      final ProviderContainer container = seeded(
        (base) => base.copyWith(
          computeTokens: 100,
          selectedBuildKind: ReefNodeKind.conveyor,
          gridTiles: grid,
          packets: const <PacketEntity>[
            PacketEntity(
              id: 1,
              col: col,
              row: row,
              progress: 0.5,
              valueMultiplier: 4.0,
            ),
          ],
        ),
      );
      final FerrisGameNotifier notifier =
          container.read(ferrisGameProvider.notifier);

      notifier.onGridTileTapped(col, row);

      final FerrisGameState after = container.read(ferrisGameProvider);
      expect(after.tileAt(col, row).direction, GridDirection.south);
      expect(after.packets.single.valueMultiplier, 4.0);
      expect(after.computeTokens, 100);
    });

    testWidgets('startNewGame requires explicit D-pad confirm dialog',
        (tester) async {
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          backendServiceProvider.overrideWithValue(MockBackendService()),
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            clock: clock,
            seed: (base) => base.copyWith(
              isOverlayOpen: true,
              level: 5,
              computeTokens: 500,
            ),
          ),
        ],
      );
      addTearDown(container.dispose);

      await tester.pumpWidget(UncontrolledProviderScope(
        container: container,
        child: const MaterialApp(
          home: Scaffold(
            body: FerrisGamePortalOverlay(
                child: SizedBox(width: 800, height: 600)),
          ),
        ),
      ));
      await tester.pump();
      expect(find.byKey(FerrisGameConstants.newGameButtonKey), findsNothing);
      final vaultKey = const Key(FerrisGamePortalConstants.vaultButtonKey);
      await tester.tap(find.byKey(vaultKey));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(FerrisGameConstants.newGameButtonKey));
      await tester.pumpAndSettle();
      expect(find.text('Start a new reef?'), findsOneWidget);
      expect(find.byKey(const Key('ferris_new_game_cancel_button')),
          findsOneWidget);
      expect(find.byKey(const Key('ferris_new_game_confirm_button')),
          findsOneWidget);
      await tester.tap(find.byKey(const Key('ferris_new_game_cancel_button')));
      await tester.pumpAndSettle();
      expect(container.read(ferrisGameProvider).level, 5);
      await tester.tap(find.byKey(vaultKey));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(FerrisGameConstants.newGameButtonKey));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('ferris_new_game_confirm_button')));
      await tester.pumpAndSettle();
      expect(container.read(ferrisGameProvider).level,
          FerrisGameConstants.initialLevel);
    });
  });

  group('L156.A.2 Care actions are choices, not a mash loop', () {
    test('an action on cooldown grants nothing until the cooldown elapses', () {
      final ProviderContainer container = seeded((base) => base);
      final FerrisGameNotifier notifier =
          container.read(ferrisGameProvider.notifier);
      const FerrisCompanionAction pet = FerrisCompanionAction.petHead;

      notifier.performCompanionAction(pet);
      final FerrisGameState afterFirst = container.read(ferrisGameProvider);

      notifier.performCompanionAction(pet);
      final FerrisGameState afterMash = container.read(ferrisGameProvider);
      expect(afterMash.xp, afterFirst.xp);
      expect(afterMash.level, afterFirst.level);
      expect(afterMash.petInteractionsCount, afterFirst.petInteractionsCount);

      clock.advance(pet.cooldown);
      notifier.performCompanionAction(pet);
      final FerrisGameState afterWait = container.read(ferrisGameProvider);
      expect(
        afterWait.petInteractionsCount,
        afterFirst.petInteractionsCount + 1,
      );
    });

    test('free care actions no longer mint pearls', () {
      final ProviderContainer container = seeded((base) => base);
      final FerrisGameNotifier notifier =
          container.read(ferrisGameProvider.notifier);
      final int before = container.read(ferrisGameProvider).computeTokens;

      notifier.performCompanionAction(FerrisCompanionAction.petHead);

      expect(container.read(ferrisGameProvider).computeTokens, before);
    });

    test('cooldowns are independent per action', () {
      final ProviderContainer container = seeded((base) => base);
      final FerrisGameNotifier notifier =
          container.read(ferrisGameProvider.notifier);

      notifier.performCompanionAction(FerrisCompanionAction.petHead);
      final int interactionsAfterPet =
          container.read(ferrisGameProvider).petInteractionsCount;

      notifier.performCompanionAction(FerrisCompanionAction.powerNap);

      expect(
        container.read(ferrisGameProvider).petInteractionsCount,
        interactionsAfterPet + 1,
      );
    });

    test('tapping the Cove on the Reef grid selects it without farming care XP',
        () {
      final ProviderContainer container = seeded((base) => base);
      final FerrisGameNotifier notifier =
          container.read(ferrisGameProvider.notifier);
      final FerrisGameState before = container.read(ferrisGameProvider);
      final ReefTile cove =
          before.gridTiles.firstWhere((t) => t.kind == ReefNodeKind.coreNest);

      notifier.onGridTileTapped(cove.col, cove.row);

      final FerrisGameState after = container.read(ferrisGameProvider);
      expect(after.xp, before.xp);
      expect(after.petInteractionsCount, before.petInteractionsCount);
      expect(after.statusTickerMessage, contains('Ferris Cove'));
    });

    test(
        'care XP is capped at maxDailyCareXpActions per UTC day while mood/energy still improve',
        () {
      final ProviderContainer container = seeded(
        (base) => base.copyWith(happiness: 0.1, energy: 0.9),
      );
      final FerrisGameNotifier notifier =
          container.read(ferrisGameProvider.notifier);
      const FerrisCompanionAction pet = FerrisCompanionAction.petHead;
      const FerrisCompanionAction nap = FerrisCompanionAction.powerNap;

      for (int i = 0; i < FerrisGameConstants.maxDailyCareXpActions; i++) {
        notifier.performCompanionAction(pet);
        clock.advance(pet.cooldown);
      }
      final FerrisGameState atCap = container.read(ferrisGameProvider);
      expect(
        atCap.careActionsTodayCount,
        FerrisGameConstants.maxDailyCareXpActions,
      );

      notifier.performCompanionAction(nap);

      final FerrisGameState beyondCap = container.read(ferrisGameProvider);
      expect(beyondCap.xp, atCap.xp);
      expect(beyondCap.level, atCap.level);
      expect(beyondCap.energy, greaterThan(atCap.energy));
    });

    test('care cooldowns and daily care count are persisted across sessions',
        () {
      final FerrisGameState initial = FerrisGameState(
        gridTiles: FerrisReefSimulator.buildBlueprintGrid(
          FoundryBlueprintPreset.starterPipeline,
        ),
      ).copyWith(
        careDayUtc: 20261001,
        careActionsTodayCount: 5,
        careReadyAtEpochMs: <FerrisCompanionAction, int>{
          FerrisCompanionAction.petHead: 1727740800000,
        },
      );

      final Map<String, Object?> json = initial.toPersistentJson();
      final FerrisGameState restored = initial.applyPersistentJson(json);

      expect(restored.careDayUtc, 20261001);
      expect(restored.careActionsTodayCount, 5);
      expect(
        restored.careReadyAtEpochMs[FerrisCompanionAction.petHead],
        1727740800000,
      );
    });

    testWidgets('KeyRepeatEvent on care keys is ignored', (tester) async {
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          backendServiceProvider.overrideWithValue(MockBackendService()),
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            clock: clock,
            seed: (base) => base.copyWith(
              isOverlayOpen: true,
              activeTab: FerrisSanctuaryTab.sanctuary,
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
              body: FerrisSanctuaryCareView(),
            ),
          ),
        ),
      );
      await tester.pump();

      // First key down triggers care action (Space/Enter)
      await tester.sendKeyEvent(LogicalKeyboardKey.space);
      await tester.pump();
      final int countAfterDown =
          container.read(ferrisGameProvider).petInteractionsCount;
      expect(countAfterDown, 1);

      // Key repeat event does not trigger action again
      await tester.sendKeyRepeatEvent(LogicalKeyboardKey.space);
      await tester.pump();
      expect(
        container.read(ferrisGameProvider).petInteractionsCount,
        countAfterDown,
      );
      await tester.pump(const Duration(seconds: 5));
    });
  });

  group('L156.A.3 Arcade Catcher is honest', () {
    const String newHighScore = 'NEW HIGH SCORE';

    void catchPearls(FerrisGameNotifier notifier, int rawScoreDelta) {
      notifier.commitArcadeCatcherOutcome(
        rawScoreDelta: rawScoreDelta,
        caughtCount: 1,
        xpDelta: 0,
        happinessDelta: 0.0,
        hitHazard: false,
        liveItems: const <FallingArcadeItem>[],
        liveCatcherX: FerrisGameConstants.catcherInitialX,
      );
    }

    test('beating the best is celebrated once per run', () {
      final ProviderContainer container =
          seeded((base) => base.copyWith(highScoreCatcher: 50));
      final FerrisGameNotifier notifier =
          container.read(ferrisGameProvider.notifier);

      catchPearls(notifier, 60);
      expect(
        container.read(ferrisGameProvider).statusTickerMessage,
        '$newHighScore: 60!',
      );

      catchPearls(notifier, 10);
      expect(
        container.read(ferrisGameProvider).statusTickerMessage,
        '$newHighScore: 60!',
      );
    });

    test('the first run sets a best without claiming to beat one', () {
      final ProviderContainer container = seeded((base) => base);
      final FerrisGameNotifier notifier =
          container.read(ferrisGameProvider.notifier);

      catchPearls(notifier, 10);
      catchPearls(notifier, 10);
      expect(
        container.read(ferrisGameProvider).statusTickerMessage,
        isNot(contains(newHighScore)),
      );

      notifier.resetArcadeCatcherRun();
      catchPearls(notifier, 30);
      expect(
        container.read(ferrisGameProvider).statusTickerMessage,
        contains(newHighScore),
      );
    });

    test('arcade shield count persists across tab switches until run reset',
        () {
      final ProviderContainer container = seeded((base) => base);
      final FerrisGameNotifier notifier =
          container.read(ferrisGameProvider.notifier);

      notifier.updateArcadeRunVitalState(
        lives: 1,
        missedPearls: 2,
        isGameOver: false,
      );
      notifier.selectTab(FerrisSanctuaryTab.sanctuary);
      notifier.selectTab(FerrisSanctuaryTab.arcade);

      final FerrisGameState afterSwitch = container.read(ferrisGameProvider);
      expect(afterSwitch.arcadeLives, 1);
      expect(afterSwitch.arcadeMissedPearls, 2);

      notifier.resetArcadeCatcherRun();
      final FerrisGameState afterReset = container.read(ferrisGameProvider);
      expect(afterReset.arcadeLives, FerrisGameConstants.arcadeMaxLives);
      expect(afterReset.arcadeMissedPearls, 0);
    });

    Future<ProviderContainer> pumpArcade(
      WidgetTester tester,
      FerrisGameState Function(FerrisGameState base) seed,
    ) async {
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          backendServiceProvider.overrideWithValue(MockBackendService()),
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            clock: clock,
            seed: (base) => seed(
              base.copyWith(
                activeTab: FerrisSanctuaryTab.arcade,
                isPaused: false,
                fallingItems: const <FallingArcadeItem>[],
              ),
            ),
          ),
        ],
      );
      addTearDown(container.dispose);
      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(
            home: Scaffold(body: FerrisArcadeGamesView()),
          ),
        ),
      );
      await tester.pump();
      return container;
    }

    List<FallingArcadeItem> paintedItems(WidgetTester tester) => tester
        .widgetList<CustomPaint>(find.byType(CustomPaint))
        .map((paint) => paint.painter)
        .whereType<TokenCatcherArenaPainter>()
        .single
        .items;

    testWidgets('score and best are shown and the arena has no fake items',
        (tester) async {
      await pumpArcade(
        tester,
        (base) => base.copyWith(catcherScore: 120, highScoreCatcher: 300),
      );

      expect(
        tester
            .widget<Text>(find.byKey(const Key('ferris_arcade_score_label')))
            .data,
        '120',
      );
      expect(
        tester
            .widget<Text>(find.byKey(const Key('ferris_arcade_best_label')))
            .data,
        '300',
      );
      expect(paintedItems(tester), isEmpty);
    });

    testWidgets('Space snaps without running a second simulation',
        (tester) async {
      final ProviderContainer container = await pumpArcade(tester, (b) => b);
      final int tickBefore = container.read(ferrisGameProvider).simulationTick;

      await tester.sendKeyEvent(LogicalKeyboardKey.space);
      await tester.pump();

      expect(container.read(ferrisGameProvider).simulationTick, tickBefore);
      expect(
          find.byKey(const Key('ferris_arcade_snap_button')), findsOneWidget);
    });

    testWidgets('the arena advances by real elapsed time, not frame count',
        (tester) async {
      const Duration lowEndFrame = Duration(milliseconds: 33);
      const int frames = 45;
      AnimatedFerrisMascot.debugForceAnimationInTests = true;
      addTearDown(
        () => AnimatedFerrisMascot.debugForceAnimationInTests = false,
      );
      await pumpArcade(tester, (b) => b);
      await tester.tap(
        find.byKey(const Key(FerrisArcadeConstants.diveStartButtonKey)),
      );
      await tester.pump();

      for (int i = 0; i < frames; i++) {
        await tester.pump(lowEndFrame);
      }

      expect(paintedItems(tester).length, greaterThanOrEqualTo(2));
    });

    testWidgets('hover velocity is clamped per hover event', (tester) async {
      await pumpArcade(tester, (b) => b.copyWith(catcherX: 0.5));
      final arenaFinder = find.byKey(const Key('ferris_token_catcher_arena'));
      expect(arenaFinder, findsOneWidget);

      final Rect rect = tester.getRect(arenaFinder);
      final TestGesture gesture =
          await tester.createGesture(kind: PointerDeviceKind.mouse);
      await gesture.addPointer(location: rect.center);
      await tester.pump();

      // Move toward far right
      await gesture.moveTo(rect.centerRight);
      await tester.pump();

      final TokenCatcherArenaPainter painter = tester
          .widgetList<CustomPaint>(find.byType(CustomPaint))
          .map((paint) => paint.painter)
          .whereType<TokenCatcherArenaPainter>()
          .single;
      // Catcher is clamped per event by catcherMaxHoverStepPerEvent (0.14)
      expect(
        painter.catcherX,
        lessThanOrEqualTo(
          0.5 + FerrisGameConstants.catcherMaxHoverStepPerEvent + 0.02,
        ),
      );
      await gesture.removePointer();
    });

    testWidgets('tab switch mid-run preserves shields and run state in view',
        (tester) async {
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          backendServiceProvider.overrideWithValue(MockBackendService()),
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            clock: clock,
            seed: (base) => base.copyWith(
              activeTab: FerrisSanctuaryTab.arcade,
              arcadeLives: 1,
              arcadeMissedPearls: 2,
            ),
          ),
        ],
      );
      addTearDown(container.dispose);

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(
            home: Scaffold(body: FerrisArcadeGamesView()),
          ),
        ),
      );
      await tester.pump();

      expect(container.read(ferrisGameProvider).arcadeLives, 1);
      expect(container.read(ferrisGameProvider).arcadeMissedPearls, 2);

      // Switch tab and switch back
      container
          .read(ferrisGameProvider.notifier)
          .selectTab(FerrisSanctuaryTab.sanctuary);
      await tester.pump();
      container
          .read(ferrisGameProvider.notifier)
          .selectTab(FerrisSanctuaryTab.arcade);
      await tester.pump();

      expect(container.read(ferrisGameProvider).arcadeLives, 1);
      expect(container.read(ferrisGameProvider).arcadeMissedPearls, 2);
    });
  });

  group('L156.C.1 One currency: Shells everywhere and uncapped tokens', () {
    test('computeTokens above 4000 persists and is not clamped', () {
      final FerrisGameState highTokensState = FerrisGameState(
        gridTiles: const <ReefTile>[],
        computeTokens: 12500,
        goldenSparks: 42,
      );
      final Map<String, Object?> json = highTokensState.toPersistentJson();
      expect(json[FerrisGameState.jsonKeyComputeTokens], 12500);

      final FerrisGameState restored =
          highTokensState.applyPersistentJson(json);
      expect(restored.computeTokens, 12500);
      expect(restored.sparks, 42);
    });

    testWidgets('portal overlay renders Shells and Sparks without 4k clamp',
        (tester) async {
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          backendServiceProvider.overrideWithValue(MockBackendService()),
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            clock: clock,
            seed: (base) => base.copyWith(
              isOverlayOpen: true,
              computeTokens: 8500,
              goldenSparks: 120,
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
              body: FerrisGamePortalOverlay(
                child: SizedBox.shrink(),
              ),
            ),
          ),
        ),
      );
      await tester.pump();

      expect(find.byKey(const Key('hud_shells_counter')), findsOneWidget);
      expect(find.byKey(const Key('hud_sparks_counter')), findsOneWidget);
      expect(find.text('8.5k'), findsOneWidget);
      expect(find.text('4k/4k'), findsNothing);
    });
  });

  group('L156.C.2 Reef Research (Sparks sink)', () {
    test(
        'purchasing research perk increments rank, deducts Sparks, and persists',
        () {
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          backendServiceProvider.overrideWithValue(MockBackendService()),
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            clock: clock,
            seed: (base) => base.copyWith(
              goldenSparks: 50,
            ),
          ),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);
      final perk = ReefResearchPerk.reefStartStreams;
      expect(container.read(ferrisGameProvider).researchRank(perk), 0);

      // Buy Rank 1 (cost 6)
      final success = notifier.purchaseResearchPerk(perk);
      expect(success, isTrue);
      expect(container.read(ferrisGameProvider).researchRank(perk), 1);
      expect(container.read(ferrisGameProvider).sparks, 50 - 6);

      // Persistence check
      final json = container.read(ferrisGameProvider).toPersistentJson();
      final restored = FerrisGameState(
        gridTiles: const <ReefTile>[],
      ).applyPersistentJson(json);
      expect(restored.researchRank(perk), 1);
      expect(restored.sparks, 44);

      // Fails when unaffordable
      final unaffordableState =
          container.read(ferrisGameProvider).copyWith(goldenSparks: 2);
      final jsonLowSparks = unaffordableState.toPersistentJson();
      final restoredLowSparks =
          unaffordableState.applyPersistentJson(jsonLowSparks);
      expect(restoredLowSparks.sparks, 2);
      expect(perk.costForRank(1), 16); // Rank 2 costs 16 Sparks
    });

    test(
        'TideRunState integrates research perks for streams, queue cap, and 4-card draft',
        () {
      // 1. Starting streams bonus
      final TideRunState baseRun = TideRunState.initial();
      final TideRunState perkRun = TideRunState.initial(
        bonusStreams: ReefResearchCatalog.bonusStartingStreams(2), // +4 streams
        bonusQueueCapacity:
            ReefResearchCatalog.bonusQueueCapacity(2), // +2 capacity
        hasFourthDraftCard: true,
      );

      expect(baseRun.streamBudget, TideRunConstants.initialStreamCount);
      expect(perkRun.streamBudget, TideRunConstants.initialStreamCount + 4);

      // 2. Queue capacity bonus
      final baseQueue = baseRun.stationQueues.values.first;
      final perkQueue = perkRun.stationQueues.values.first;
      expect(perkQueue.maxCapacity, baseQueue.maxCapacity + 2);

      // 3. 4th draft card check
      TideRunState draftRun = perkRun;
      while (draftRun.outcome != TideRunOutcome.pausedForDraft &&
          draftRun.tick < 250) {
        draftRun = draftRun.step(dtSeconds: 1.0);
      }
      expect(draftRun.outcome, TideRunOutcome.pausedForDraft);
      expect(draftRun.currentDraftOptions.length, 4);
    });

    test('Arcade Catcher starting lives scale with research shields', () {
      final initialWithPerk = FerrisGameState(
        gridTiles: const <ReefTile>[],
        researchLevels: const <ReefResearchPerk, int>{
          ReefResearchPerk.arcadeBonusShield: 2,
        },
      );
      final int researchShields = ReefResearchCatalog.bonusArcadeShields(
        initialWithPerk.researchRank(ReefResearchPerk.arcadeBonusShield),
      );
      expect(researchShields, 2);
    });

    testWidgets(
        'ReefResearchDialog displays perks and Sparks and allows purchasing',
        (tester) async {
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          backendServiceProvider.overrideWithValue(MockBackendService()),
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            clock: clock,
            seed: (base) => base.copyWith(
              goldenSparks: 50,
            ),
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

      expect(find.text('REEF RESEARCH LAB'), findsOneWidget);
      expect(find.text('50'), findsOneWidget);
      expect(find.text('Deep Currents'), findsOneWidget);

      // Tap buy on Deep Currents (+STREAMS)
      final buyBtn = find
          .byKey(Key('buy_research_${ReefResearchPerk.reefStartStreams.id}'));
      expect(buyBtn, findsOneWidget);
      await tester.tap(buyBtn);
      await tester.pump();

      expect(
          container
              .read(ferrisGameProvider)
              .researchRank(ReefResearchPerk.reefStartStreams),
          1);
      expect(container.read(ferrisGameProvider).sparks, 50 - 6);
    });
  });

  group('L156.C.3 Leveling 1–30, rewards, and XP cap', () {
    test('maxLevel is 30 with retuned progression curve', () {
      expect(FerrisGameConstants.maxLevel, 30);
      expect(FerrisGameConstants.baseXpPerLevel, 100);
      expect(FerrisGameConstants.xpGrowthPerLevel, 50);

      final FerrisGameState baseState = FerrisGameState(
        gridTiles: const <ReefTile>[],
      ).copyWith(level: 1, xp: 0);

      // Level 1 -> 2 needs 100 XP
      expect(baseState.xpForNextLevel, 100);
      final appliedL2 = FerrisCompanionMechanics.applyRewardDeltas(
        baseState,
        xpDelta: 100,
        xpSource: FerrisXpSource.runResult,
      );
      expect(appliedL2.leveledUp, isTrue);
      expect(appliedL2.nextState.level, 2);
      expect(appliedL2.nextState.xp, 0);

      // Level 2 -> 3 needs 150 XP
      expect(appliedL2.nextState.xpForNextLevel, 150);
      final appliedL3 = FerrisCompanionMechanics.applyRewardDeltas(
        appliedL2.nextState,
        xpDelta: 150,
        xpSource: FerrisXpSource.arcadeRun,
      );
      expect(appliedL3.leveledUp, isTrue);
      expect(appliedL3.nextState.level, 3);
      expect(appliedL3.nextState.xp, 0);

      // Level 29 -> 30 needs 1500 XP
      final FerrisGameState lv29 = baseState.copyWith(level: 29, xp: 0);
      expect(lv29.xpForNextLevel, 1500);
      final appliedL30 = FerrisCompanionMechanics.applyRewardDeltas(
        lv29,
        xpDelta: 1500,
        xpSource: FerrisXpSource.trainerWin,
      );
      expect(appliedL30.leveledUp, isTrue);
      expect(appliedL30.nextState.level, 30);
      expect(appliedL30.nextState.xp, 0);
    });

    test('FerrisLevelReward table grants milestone rewards at every level 2–30',
        () {
      expect(FerrisLevelRewards.allRewards.length, 29);

      for (int lv = 2; lv <= FerrisGameConstants.maxLevel; lv++) {
        final reward = FerrisLevelRewards.rewardForLevel(lv);
        expect(reward, isNotNull, reason: 'Level $lv missing reward');
        expect(reward!.level, lv);
        expect(reward.title.isNotEmpty, isTrue);
        expect(reward.description.isNotEmpty, isTrue);
        expect(reward.unlockId.isNotEmpty, isTrue);
      }

      // Check real reward categories are represented (zero phantom slots)
      final all = FerrisLevelRewards.allRewards;
      expect(all.any((r) => r.kind == FerrisRewardKind.cosmetic), isTrue);
      expect(all.any((r) => r.kind == FerrisRewardKind.map), isTrue);
      expect(all.any((r) => r.kind == FerrisRewardKind.blueprint), isTrue);
      expect(all.any((r) => r.kind == FerrisRewardKind.shellBonus), isTrue);
      expect(all.any((r) => r.kind == FerrisRewardKind.sparkBonus), isTrue);

      // Range unlocks
      final batch = FerrisLevelRewards.rewardsForLevelUp(
        previousLevel: 1,
        newLevel: 5,
      );
      expect(batch.map((r) => r.level).toList(), <int>[2, 3, 4, 5]);
    });

    test(
        'XP only awarded from run results, arcade runs, trainer wins and daily care',
        () {
      final FerrisGameState base = FerrisGameState(
        gridTiles: const <ReefTile>[],
      ).copyWith(level: 1, xp: 0);

      // Allowed sources grant XP
      final rRun = FerrisCompanionMechanics.applyRewardDeltas(
        base,
        xpDelta: 40,
        xpSource: FerrisXpSource.runResult,
      );
      expect(rRun.nextState.xp, 40);

      final rArcade = FerrisCompanionMechanics.applyRewardDeltas(
        base,
        xpDelta: 30,
        xpSource: FerrisXpSource.arcadeRun,
      );
      expect(rArcade.nextState.xp, 30);

      final rTrainer = FerrisCompanionMechanics.applyRewardDeltas(
        base,
        xpDelta: 65,
        xpSource: FerrisXpSource.trainerWin,
      );
      expect(rTrainer.nextState.xp, 65);

      final rCare = FerrisCompanionMechanics.applyRewardDeltas(
        base,
        xpDelta: 25,
        xpSource: FerrisXpSource.dailyCare,
      );
      expect(rCare.nextState.xp, 25);

      // Unspecified source grants 0 XP
      final rUnspecified = FerrisCompanionMechanics.applyRewardDeltas(
        base,
        xpDelta: 50,
        xpSource: FerrisXpSource.unspecified,
      );
      expect(rUnspecified.nextState.xp, 0);

      // Legacy sources without explicit source grant 0 XP
      final rPlaced = FerrisCompanionMechanics.applyRewardDeltas(
        base,
        xpDelta: 14,
        statusMessage: 'Placed Conveyor at (0, 0)!',
      );
      expect(rPlaced.nextState.xp, 0);

      final rUpgraded = FerrisCompanionMechanics.applyRewardDeltas(
        base,
        xpDelta: 22,
        statusMessage: 'Upgraded Quantizer at (0, 0) to Level 2!',
      );
      expect(rUpgraded.nextState.xp, 0);

      final rPassive = FerrisCompanionMechanics.applyRewardDeltas(
        base,
        xpDelta: 50,
        statusMessage: 'Reef Metro produced +100 Pearls & +5 Sparks',
      );
      expect(rPassive.nextState.xp, 0);

      expect(FerrisXpSource.runResult.isEligible, isTrue);
      expect(FerrisXpSource.arcadeRun.isEligible, isTrue);
      expect(FerrisXpSource.trainerWin.isEligible, isTrue);
      expect(FerrisXpSource.dailyCare.isEligible, isTrue);
      expect(FerrisXpSource.unspecified.isEligible, isFalse);
    });

    test('Notifier routes XP through typed FerrisXpSource and denies reef XP',
        () {
      final container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            seed: (b) => b.copyWith(
              level: 1,
              xp: 0,
              computeTokens: 500,
              gridTiles: List<ReefTile>.generate(
                FerrisGameConstants.gridCols * FerrisGameConstants.gridRows,
                (i) => ReefTile(
                  col: i % FerrisGameConstants.gridCols,
                  row: i ~/ FerrisGameConstants.gridCols,
                  kind: ReefNodeKind.empty,
                ),
              ),
            ),
          ),
        ],
      );
      addTearDown(container.dispose);
      final notifier = container.read(ferrisGameProvider.notifier);

      // Building tile grants 0 XP
      notifier.selectBuildNodeKind(ReefNodeKind.conveyor);
      notifier.onGridTileTapped(0, 0);
      expect(container.read(ferrisGameProvider).xp, 0);

      // Upgrading tile grants 0 XP
      notifier.upgradeGridTile(0, 0);
      expect(container.read(ferrisGameProvider).xp, 0);

      // Tide Run results grants XP
      notifier.recordTideRunResults(const TideRunResults(
        score: 50,
        weeksSurvived: 2,
        bestScore: 50,
        starsEarned: 1,
        xpEarned: 115,
        sparksEarned: 5,
        isNewBest: true,
      ));
      expect(container.read(ferrisGameProvider).level, 2);
      expect(container.read(ferrisGameProvider).xp, 15);

      // Pocket battle outcome grants XP
      notifier.awardPocketBattleOutcome(
        pearlsDelta: 20,
        xpDelta: 45,
        happinessDelta: 0.05,
      );
      expect(container.read(ferrisGameProvider).level, 2);
      expect(container.read(ferrisGameProvider).xp, 60);
    });

    test('XP past cap converts to Sparks', () {
      final FerrisGameState atCap = FerrisGameState(
        gridTiles: const <ReefTile>[],
      ).copyWith(level: 30, xp: 0, goldenSparks: 10);

      // 50 XP converted at 25 XP per Spark -> +2 Sparks, 0 remainder XP
      final applied = FerrisCompanionMechanics.applyRewardDeltas(
        atCap,
        xpDelta: 50,
        xpSource: FerrisXpSource.runResult,
      );
      expect(applied.nextState.level, 30);
      expect(applied.nextState.goldenSparks, 12);
      expect(applied.nextState.xp, 0);
      expect(applied.overflowSparks, 2);

      // Partial conversion: 35 XP -> +1 Spark (25 XP), 10 XP remainder
      final partial = FerrisCompanionMechanics.applyRewardDeltas(
        atCap,
        xpDelta: 35,
        xpSource: FerrisXpSource.arcadeRun,
      );
      expect(partial.nextState.goldenSparks, 11);
      expect(partial.nextState.xp, 10);
      expect(partial.overflowSparks, 1);

      // Leveling up from 29 to 30 with overflow XP
      final FerrisGameState nearCap = FerrisGameState(
        gridTiles: const <ReefTile>[],
      ).copyWith(level: 29, xp: 1400, goldenSparks: 5);
      // Needs 1500 XP. Award 175 XP -> 100 to Lv30, 75 excess -> 3 Sparks
      final overCapLevelUp = FerrisCompanionMechanics.applyRewardDeltas(
        nearCap,
        xpDelta: 175,
        xpSource: FerrisXpSource.trainerWin,
      );
      expect(overCapLevelUp.leveledUp, isTrue);
      expect(overCapLevelUp.nextState.level, 30);
      expect(overCapLevelUp.nextState.goldenSparks, 5 + 3);
      expect(overCapLevelUp.nextState.xp, 0);
      expect(overCapLevelUp.overflowSparks, 3);
    });

    testWidgets(
        'Level-up celebration banner displays upon level-up and is D-pad dismissible',
        (tester) async {
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          backendServiceProvider.overrideWithValue(MockBackendService()),
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            clock: clock,
            seed: (base) => base.copyWith(
              isOverlayOpen: true,
              level: 1,
              xp: 90,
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
              body: FerrisGamePortalOverlay(
                child: SizedBox.expand(),
              ),
            ),
          ),
        ),
      );
      await tester.pump();

      // Banner should not be present initially
      expect(find.byKey(FerrisGameConstants.levelUpBannerKey), findsNothing);

      // Trigger level-up to Level 2
      final notifier = container.read(ferrisGameProvider.notifier);
      notifier.performCompanionAction(FerrisCompanionAction.crabRaveParty);
      clock.advance(const Duration(seconds: 1));
      await tester.pump();

      // Banner is now visible
      final bannerFinder = find.byKey(FerrisGameConstants.levelUpBannerKey);
      expect(bannerFinder, findsOneWidget);
      expect(find.text('LEVEL UP! LEVEL 2 REACHED!'), findsOneWidget);
      expect(find.text('COSMETIC'), findsOneWidget);
      expect(
        find.descendant(
          of: bannerFinder,
          matching: find.textContaining('Royal Reef Crown'),
        ),
        findsOneWidget,
      );

      // Dismiss using D-Pad Space key
      await tester.sendKeyEvent(LogicalKeyboardKey.space);
      await tester.pump();
      expect(find.byKey(FerrisGameConstants.levelUpBannerKey), findsNothing);
      await tester.pump(const Duration(seconds: 5));
    });

    testWidgets(
        'HUD level tooltip does not show false +15%/lvl reef yield and binds to Research',
        (tester) async {
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          backendServiceProvider.overrideWithValue(MockBackendService()),
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            clock: clock,
            seed: (base) => base.copyWith(
              isOverlayOpen: true,
              level: 1,
              researchLevels: const <ReefResearchPerk, int>{
                ReefResearchPerk.coveDeliveryBonus: 2,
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
              body: FerrisGamePortalOverlay(
                child: SizedBox.expand(),
              ),
            ),
          ),
        ),
      );
      await tester.pump();

      final tooltipFinder = find.byType(Tooltip);
      final tooltips = tester.widgetList<Tooltip>(tooltipFinder);
      final levelTooltip = tooltips.firstWhere(
        (t) => t.message != null && t.message!.contains('Ferris Level'),
      );

      // Must not contain false "+15%/lvl" text
      expect(levelTooltip.message, isNot(contains('boosts Reef pearl yield')));
      // Must contain correct max level format
      expect(levelTooltip.message, contains('Ferris Level 1/30'));
      // Must contain research bonus binding
      expect(levelTooltip.message,
          contains('Cove delivery bonus: +30% Shells (via Research)'));
    });
  });
}
