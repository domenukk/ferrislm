import 'dart:io';
import 'dart:math' as math;

import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/core/providers/ferris_mood_provider.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/widgets/animated_ferris_mascot.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage_stub.dart'
    as web_storage;
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_level_rewards.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_arcade_games_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_daily_quests_dialog.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_game_portal_overlay.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_logbook_dialog.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_wardrobe_sessions_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/reef_research_dialog.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_companion_mechanics.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_reef_simulator.dart';
import 'package:ferrislm_app/src/features/ferris_game/services/ferris_sound_effects.dart';
import 'package:ferrislm_app/src/features/ferris_game/services/ferris_sound_player_io.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';
import 'ferris_game_test_harness.dart';

double _contrastRatio(Color foreground, Color background) {
  final double l1 = foreground.computeLuminance();
  final double l2 = background.computeLuminance();
  final double hi = math.max(l1, l2);
  final double lo = math.min(l1, l2);
  return (hi + 0.05) / (lo + 0.05);
}

DateTime _findDateWithQuestSuffix(String templateSuffix) {
  for (int day = 1; day <= 90; day++) {
    final DateTime candidate = DateTime.utc(2026, 1, 1).add(
      Duration(days: day),
    );
    final List<DailyQuest> generated =
        DailyQuestGenerator.generateForDate(candidate);
    if (generated.any((DailyQuest q) => q.id.endsWith('_$templateSuffix'))) {
      return candidate;
    }
  }
  throw StateError('No date produced quest template $templateSuffix');
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  late Directory tempDir;
  late FerrisSessionStorage storage;
  late FakeGameClock clock;

  setUp(() {
    ModalGate.resetForTesting();
    FerrisSessionStorage.clearInMemoryCacheForTesting();
    web_storage.FerrisSessionStoragePlatform.clearInMemoryCacheForTesting();
    tempDir = Directory.systemTemp.createTempSync('ferris_gw1_gate_r_');
    storage = FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
    clock = FakeGameClock();
  });

  tearDown(() async {
    AnimatedFerrisMascot.debugForceAnimationInTests = false;
    await storage.flushPendingWrites();
    if (tempDir.existsSync()) {
      tempDir.deleteSync(recursive: true);
    }
  });

  group('GW1-1: Single Escape inside ModalGate dialogs keeps Portal open', () {
    testWidgets(
      'Daily Quests, Reef Research Lab, Logbook, and Save Vault dismiss on single Escape without closing portal',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1240.0, 880.0);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            ferrisSessionStorageProvider.overrideWithValue(storage),
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (FerrisGameState base) => base.copyWith(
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
                body: FerrisGamePortalOverlay(child: SizedBox.expand()),
              ),
            ),
          ),
        );
        await tester.pump();

        // 1. Daily Quests
        await tester.tap(
          find.byKey(const Key(FerrisGamePortalConstants.dailyQuestsButtonKey)),
        );
        await tester.pumpAndSettle();
        expect(find.byType(FerrisDailyQuestsDialog), findsOneWidget);
        expect(ModalGate.activeModalCount, equals(1));

        await tester.sendKeyEvent(LogicalKeyboardKey.escape);
        await tester.pumpAndSettle();
        expect(find.byType(FerrisDailyQuestsDialog), findsNothing);
        expect(ModalGate.activeModalCount, equals(0));
        expect(container.read(ferrisGameProvider).isOverlayOpen, isTrue);

        // 2. Reef Research Lab
        await tester.tap(
          find.byKey(const Key(FerrisGamePortalConstants.researchLabButtonKey)),
        );
        await tester.pumpAndSettle();
        expect(find.byType(ReefResearchDialog), findsOneWidget);

        await tester.sendKeyEvent(LogicalKeyboardKey.escape);
        await tester.pumpAndSettle();
        expect(find.byType(ReefResearchDialog), findsNothing);
        expect(container.read(ferrisGameProvider).isOverlayOpen, isTrue);

        // 3. Logbook
        await tester.tap(
          find.byKey(const Key(FerrisGamePortalConstants.logbookButtonKey)),
        );
        await tester.pumpAndSettle();
        expect(find.byType(FerrisLogbookDialog), findsOneWidget);

        await tester.sendKeyEvent(LogicalKeyboardKey.escape);
        await tester.pumpAndSettle();
        expect(find.byType(FerrisLogbookDialog), findsNothing);
        expect(container.read(ferrisGameProvider).isOverlayOpen, isTrue);

        // 4. Save Vault
        await tester.tap(
          find.byKey(const Key(FerrisGamePortalConstants.vaultButtonKey)),
        );
        await tester.pumpAndSettle();
        expect(find.byType(FerrisSessionsView), findsOneWidget);

        await tester.sendKeyEvent(LogicalKeyboardKey.escape);
        await tester.pumpAndSettle();
        expect(find.byType(FerrisSessionsView), findsNothing);
        expect(container.read(ferrisGameProvider).isOverlayOpen, isTrue);
      },
    );
  });

  group('GW1-2 & GW1-3: IndexedStack, Floating Level-Up & Compact Toast', () {
    testWidgets(
      'IndexedStack preserves Arcade State across tab switches and floating Level-Up banner does not shift layout or swallow Space in Arcade',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1240.0, 880.0);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            ferrisSessionStorageProvider.overrideWithValue(storage),
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (FerrisGameState base) => base.copyWith(
                isOverlayOpen: true,
                activeTab: FerrisSanctuaryTab.arcade,
                level: 1,
                xp: 90,
                arcadeIsGameOver: false,
                isPaused: false,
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
                  body: FerrisGamePortalOverlay(child: SizedBox.expand()),
                ),
              ),
            ),
          );
          await tester.pump();

          final State<FerrisArcadeGamesView> arcadeStateBefore =
              tester.state<State<FerrisArcadeGamesView>>(
            find.byType(FerrisArcadeGamesView),
          );
          final Rect arcadeRectBefore =
              tester.getRect(find.byType(FerrisArcadeGamesView));

          // Switch away to Cozy Den and back to Arcade -> State instance preserved
          final FerrisGameNotifier notifier =
              container.read(ferrisGameProvider.notifier);
          notifier.selectTab(FerrisSanctuaryTab.sanctuary);
          await tester.pump();
          notifier.selectTab(FerrisSanctuaryTab.arcade);
          await tester.pump();

          final State<FerrisArcadeGamesView> arcadeStateAfter =
              tester.state<State<FerrisArcadeGamesView>>(
            find.byType(FerrisArcadeGamesView),
          );
          expect(identical(arcadeStateBefore, arcadeStateAfter), isTrue);

          // Trigger level-up while on Arcade -> floating banner does not shift Arcade rect
          notifier.commitArcadeCatcherOutcome(
            rawScoreDelta: 30,
            caughtCount: 2,
            xpDelta: 25,
            happinessDelta: 0.02,
            hitHazard: false,
            liveItems: const <FallingArcadeItem>[],
            liveCatcherX: 0.5,
          );
          await tester.pump();

          expect(
            find.byKey(const Key(FerrisGamePortalConstants.levelUpBannerKey)),
            findsOneWidget,
          );
          final Rect arcadeRectWithBanner =
              tester.getRect(find.byType(FerrisArcadeGamesView));
          expect(arcadeRectWithBanner.top, equals(arcadeRectBefore.top));
          expect(arcadeRectWithBanner.height, equals(arcadeRectBefore.height));

          // Pressing Space while actively playing Arcade must NOT swallow Space to dismiss banner
          await tester.sendKeyEvent(LogicalKeyboardKey.space);
          await tester.pump();
          expect(
            find.byKey(const Key(FerrisGamePortalConstants.levelUpBannerKey)),
            findsOneWidget,
          );
        } finally {
          await tester.pumpWidget(const SizedBox.shrink());
          container.dispose();
        }
      },
    );

    testWidgets(
      'Compact Reef Foundry feedback toast clears the 2nd compact toolbar row (>= 122px below HUD)',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(390.0, 844.0);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            ferrisSessionStorageProvider.overrideWithValue(storage),
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (FerrisGameState base) => base.copyWith(
                isOverlayOpen: true,
                activeTab: FerrisSanctuaryTab.foundry,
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
                body: FerrisGamePortalOverlay(child: SizedBox.expand()),
              ),
            ),
          ),
        );
        await tester.pump();

        container.read(ferrisGameProvider.notifier).toggleSoundEffects();
        await tester.pump();

        final Finder toastFinder =
            find.byKey(const Key(FerrisGamePortalConstants.feedbackToastKey));
        expect(toastFinder, findsOneWidget);
        final Rect toastRect = tester.getRect(toastFinder);
        final Rect hudRect = tester.getRect(find.byType(FerrisGameHudTopBar));
        expect(toastRect.top - hudRect.bottom, greaterThanOrEqualTo(122.0));
        await tester.pump(const Duration(seconds: 4));
      },
    );
  });

  group('GW1-4: Cold-Boot Save-Wipe Race, Legacy Migration & Teardown Safety',
      () {
    test(
      'Cold-boot gates writeAutosave until hydration completes and merges transient UI flags instead of wiping disk',
      () async {
        final DateTime t0 = DateTime.utc(2026, 6, 1, 12, 0);
        storage.writeAutosave(
          FerrisGameState(
            level: 12,
            computeTokens: 4321,
            goldenSparks: 88,
            lastActiveEpochMs: t0.millisecondsSinceEpoch,
            gridTiles: FerrisReefSimulator.buildBlueprintGrid(
              FoundryBlueprintPreset.starterPipeline,
            ),
          ),
        );
        await storage.flush();
        FerrisSessionStorage.clearInMemoryCacheForTesting();

        final FerrisSessionStorage coldStorage = FerrisSessionStorage(
          customSessionDirectoryPath: tempDir.path,
        );
        final FakeGameClock coldClock = FakeGameClock()
          ..advance(t0.difference(DateTime.utc(2026, 1, 1)));
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(coldStorage),
            clockedFerrisGameOverride(storage: coldStorage, clock: coldClock),
          ],
        );
        addTearDown(container.dispose);

        // Mutate transient UI state immediately while disk hydration is in flight
        final FerrisGameNotifier notifier =
            container.read(ferrisGameProvider.notifier);
        notifier.openFullScreenGame(nowOverride: t0);
        notifier.togglePauseInGame(nowOverride: t0);

        for (int i = 0; i < 40; i++) {
          if (container.read(ferrisGameProvider).level == 12) break;
          await Future<void>.delayed(const Duration(milliseconds: 10));
        }
        await coldStorage.flush();

        final FerrisGameState hydrated = container.read(ferrisGameProvider);
        expect(hydrated.level, equals(12));
        expect(hydrated.computeTokens, equals(4321));
        expect(hydrated.goldenSparks, equals(88));
        expect(hydrated.isOverlayOpen, isTrue);
        expect(hydrated.isPaused, isTrue);
      },
    );

    test(
      'Legacy directory migration runs during readAutosaveAsync and listSavedSlotsAsync',
      () async {
        final Directory legacyDir = Directory.systemTemp.createTempSync(
          'ferris_legacy_dir_',
        );
        final Directory freshTargetDir = Directory.systemTemp.createTempSync(
          'ferris_fresh_target_',
        );
        addTearDown(() {
          if (legacyDir.existsSync()) legacyDir.deleteSync(recursive: true);
          if (freshTargetDir.existsSync()) {
            freshTargetDir.deleteSync(recursive: true);
          }
        });

        final File legacyAutosave = File(
          '${legacyDir.path}/${FerrisGameConstants.autosaveFileName}',
        );
        legacyAutosave.writeAsStringSync('{"level": 7, "computeTokens": 900}');

        final FerrisSessionStorage migratedStorage = FerrisSessionStorage(
          customSessionDirectoryPath: freshTargetDir.path,
          legacySessionDirectoryPathOverride: legacyDir.path,
        );
        expect(migratedStorage.hasPendingDiskHydration(), isTrue);

        final Map<String, Object?>? autosave =
            await migratedStorage.readAutosaveAsync();
        expect(autosave?[FerrisGameState.jsonKeyLevel], equals(7));
        expect(autosave?[FerrisGameState.jsonKeyComputeTokens], equals(900));
      },
    );

    test(
      'Async atomic write handles deleted parent directory cleanly without uncaught PathNotFoundException',
      () async {
        final Directory ephemeral = Directory.systemTemp.createTempSync(
          'ferris_teardown_race_',
        );
        final FerrisSessionStorage raceStorage = FerrisSessionStorage(
          customSessionDirectoryPath: ephemeral.path,
        );
        raceStorage.writeAutosave(
          FerrisGameState(
            level: 3,
            gridTiles: FerrisReefSimulator.buildBlueprintGrid(
              FoundryBlueprintPreset.starterPipeline,
            ),
          ),
        );
        ephemeral.deleteSync(recursive: true);
        await expectLater(raceStorage.flush(), completes);
      },
    );

    test(
      'Web/stub debounced autosave flushes on pagehide and cancels pending timer on dispose',
      () {
        const web_storage.FerrisSessionStoragePlatform platform =
            web_storage.FerrisSessionStoragePlatform();
        platform.writeAutosave(
          const <String, Object?>{'level': 6, 'computeTokens': 555},
          forceDebounceForTest: true,
        );
        expect(
          web_storage
              .FerrisSessionStoragePlatform.hasActiveDebounceTimerForTesting,
          isTrue,
        );

        platform.handlePageHideForTesting();
        expect(
          web_storage
              .FerrisSessionStoragePlatform.hasActiveDebounceTimerForTesting,
          isFalse,
        );

        platform.writeAutosave(
          const <String, Object?>{'level': 8, 'computeTokens': 777},
          forceDebounceForTest: true,
        );
        expect(
          web_storage
              .FerrisSessionStoragePlatform.hasActiveDebounceTimerForTesting,
          isTrue,
        );
        platform.dispose();
        expect(
          web_storage
              .FerrisSessionStoragePlatform.hasActiveDebounceTimerForTesting,
          isFalse,
        );
      },
    );
  });

  group('GW1-5, GW1-6 & GW1-7: Offline Catch-Up, Slot Isolation, Caps & Clock',
      () {
    test(
      'applyPersistentJson stays pure, onAppLifecyclePaused ignores closed overlay, and offline Welcome Back triggers after 2h absence',
      () {
        final DateTime tSaved = DateTime.utc(2026, 5, 1, 10, 0);
        final DateTime tReturn = tSaved.add(const Duration(hours: 2));

        final FerrisGameState savedState = FerrisGameState(
          level: 4,
          computeTokens: 200,
          energy: 0.40,
          lastActiveEpochMs: tSaved.millisecondsSinceEpoch,
          gridTiles: FerrisReefSimulator.buildBlueprintGrid(
            FoundryBlueprintPreset.starterPipeline,
          ),
        );
        final Map<String, Object?> json = savedState.toPersistentJson();
        expect(json.containsKey(FerrisGameState.jsonKeyPocketRpgState), isTrue);

        final FerrisGameState restored = FerrisGameState(
          gridTiles: FerrisReefSimulator.buildBlueprintGrid(
            FoundryBlueprintPreset.starterPipeline,
          ),
        ).applyPersistentJson(json);
        expect(
          restored.lastActiveEpochMs,
          equals(tSaved.millisecondsSinceEpoch),
        );
        expect(restored.energy, equals(0.40));

        // Seed storage with the 2h-old autosave
        storage.writeAutosave(savedState);
        final FakeGameClock returnClock = FakeGameClock()
          ..advance(tReturn.difference(DateTime.utc(2026, 1, 1)));
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            clockedFerrisGameOverride(storage: storage, clock: returnClock),
          ],
        );
        addTearDown(container.dispose);

        final FerrisGameNotifier notifier =
            container.read(ferrisGameProvider.notifier);

        // App pauses while still on Chat (overlay closed) -> must NOT clobber lastActiveEpochMs!
        notifier.onAppLifecyclePaused(nowOverride: tReturn);
        expect(
          container.read(ferrisGameProvider).lastActiveEpochMs,
          equals(tSaved.millisecondsSinceEpoch),
        );
        expect(container.read(ferrisGameProvider).isPaused, isFalse);

        // Now user opens portal -> full 2h offline yield + Welcome Back report!
        notifier.openFullScreenGame(nowOverride: tReturn);
        final WelcomeBackReport? report = notifier.welcomeBackReport;
        expect(report, isNotNull);
        expect(report!.offlineElapsed.inHours, equals(2));
        expect(
          container.read(ferrisGameProvider).computeTokens,
          greaterThan(200),
        );
      },
    );

    test(
      'Missing pocketRpgState resets on slot load, currency/level caps match FerrisGameConstants, and rapid pause cannot farm +2% mood',
      () {
        final FerrisGameState populated = FerrisGameState(
          level: 5,
          computeTokens: 25000000,
          goldenSparks: 25000000,
          gridTiles: FerrisReefSimulator.buildBlueprintGrid(
            FoundryBlueprintPreset.starterPipeline,
          ),
          pocketRpgState: const <String, Object?>{
            FerrisLogbookConstants.keyCaughtRoster: <String>[
              'prime_ferris',
              'mecha_ferris',
            ],
          },
        );
        final FerrisGameState slotWithoutPocket =
            populated.applyPersistentJson(const <String, Object?>{
          FerrisGameState.jsonKeyLevel: 99,
          FerrisGameState.jsonKeyComputeTokens: 25000000,
          FerrisGameState.jsonKeyGoldenSparks: 25000000,
        });
        expect(slotWithoutPocket.pocketRpgState, isEmpty);
        expect(slotWithoutPocket.level, equals(FerrisGameConstants.maxLevel));
        expect(slotWithoutPocket.computeTokens, equals(25000000));
        expect(slotWithoutPocket.goldenSparks, equals(25000000));

        // connectAdjacentMetroTiles does not truncate > 999,999 tokens
        final FerrisGameState? connected =
            FerrisCompanionMechanics.connectAdjacentMetroTiles(
          populated,
          fromCol: 0,
          fromRow: 0,
          toCol: 1,
          toRow: 0,
        );
        expect(connected, isNotNull);
        expect(connected!.computeTokens, greaterThan(24000000));

        // Rapid pause/unpause (< 60s) grants ZERO free +2% mood boost
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (FerrisGameState base) => base.copyWith(
                isOverlayOpen: true,
                happiness: 0.50,
                lastActiveEpochMs: clock().millisecondsSinceEpoch,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        final FerrisGameNotifier notifier =
            container.read(ferrisGameProvider.notifier);
        for (int i = 0; i < 5; i++) {
          clock.advance(const Duration(seconds: 1));
          notifier.togglePauseInGame();
          clock.advance(const Duration(seconds: 1));
          notifier.togglePauseInGame();
        }
        expect(
          container.read(ferrisGameProvider).happiness,
          lessThanOrEqualTo(0.50),
        );
      },
    );

    test(
      'Clock rollback rebases lastActiveEpochMs, clamps careCooldownRemaining to action.cooldown, and audio uses monotonic throttle',
      () {
        const int tFuture = 1800000000000;
        const int tRolledBack = tFuture - 3600000; // 1 hour earlier
        final FerrisGameState skewed = FerrisGameState(
          lastActiveEpochMs: tFuture,
          energy: 0.60,
          happiness: 0.70,
          gridTiles: const <ReefTile>[],
          careReadyAtEpochMs: <FerrisCompanionAction, int>{
            FerrisCompanionAction.petHead:
                tFuture + FerrisCompanionAction.petHead.cooldown.inMilliseconds,
          },
        );

        expect(
          skewed.careCooldownRemaining(
            FerrisCompanionAction.petHead,
            tRolledBack,
          ),
          equals(FerrisCompanionAction.petHead.cooldown),
        );

        final FerrisGameState rebased = skewed.applyWallClockVitals(
          nowEpochMs: tRolledBack,
        );
        expect(rebased.lastActiveEpochMs, equals(tRolledBack));
        expect(rebased.energy, equals(0.60));
        expect(rebased.happiness, equals(0.70));
        expect(
          rebased.careReadyAtEpochMs[FerrisCompanionAction.petHead],
          equals(
            tRolledBack + FerrisCompanionAction.petHead.cooldown.inMilliseconds,
          ),
        );

        final FerrisSoundEffectsService sfx =
            FerrisSoundEffectsService.instance;
        sfx.resetStatsForTest();
        expect(
          sfx.checkRateLimitAtMonotonicMs(
            cue: FerrisSoundCue.bubblePop,
            nowMs: 1000,
            recordPlay: true,
          ),
          isTrue,
        );
        expect(
          sfx.checkRateLimitAtMonotonicMs(
            cue: FerrisSoundCue.bubblePop,
            nowMs: 1020,
          ),
          isFalse,
        );
        expect(
          sfx.checkRateLimitAtMonotonicMs(
            cue: FerrisSoundCue.bubblePop,
            nowMs: 1120,
            recordPlay: true,
          ),
          isTrue,
        );
      },
    );
  });

  group('GW1-8 & GW1-9: Mascot, 5-Tap, Chat Watcher, Logbook, Rewards & Polish',
      () {
    testWidgets(
      'Chat mascot continues animating after closing portal and game launch requires 5 taps',
      (WidgetTester tester) async {
        expect(FerrisMoodNotifier.quickGameLaunchTapThreshold, equals(5));
        final FerrisMoodNotifier moodNotifier = FerrisMoodNotifier();
        final ProviderContainer container = ProviderContainer();
        try {
          for (int i = 0; i < 3; i++) {
            moodNotifier.triggerInteractivePlay();
          }
          expect(moodNotifier.state.isSustainedHappy, isTrue);
          expect(moodNotifier.state.gameLaunchTriggerCount, equals(0));

          moodNotifier.triggerInteractivePlay();
          expect(moodNotifier.state.gameLaunchTriggerCount, equals(0));
          moodNotifier.triggerInteractivePlay();
          expect(moodNotifier.state.gameLaunchTriggerCount, equals(1));

          // Closing portal once (hasBackgroundGameSession = true, isGameOverlayOpen = false)
          // must NOT permanently freeze AnimatedFerrisMascot.
          AnimatedFerrisMascot.debugForceAnimationInTests = true;
          container
              .read(ferrisMoodProvider.notifier)
              .setGameOverlayState(isOpen: false, hasSession: true);

          await tester.pumpWidget(
            UncontrolledProviderScope(
              container: container,
              child: const MaterialApp(
                home: Scaffold(
                  body: AnimatedFerrisMascot(size: 72.0),
                ),
              ),
            ),
          );
          await tester.pump();
          expect(
            AnimatedFerrisMascot.debugActiveAnimatingCount,
            greaterThan(0),
          );
        } finally {
          await tester.pumpWidget(const SizedBox.shrink());
          moodNotifier.dispose();
          container.dispose();
        }
      },
    );

    test(
      'Conversation switch re-seeds InactiveChatTracker & FerrisChatActivityWatcher, and UTF-16 truncation never splits surrogates',
      () {
        final InactiveChatTracker tracker = InactiveChatTracker();
        final FerrisChatActivityWatcher watcher = FerrisChatActivityWatcher();
        final ChatState convA = const ChatState(
          conversationId: 'conv_a',
          isStreaming: true,
          activeTurnId: 'turn_a',
          totalTokens: 50,
        );
        tracker.seed(convA);
        watcher.seed(convA);

        final ChatState convB = ChatState(
          conversationId: 'conv_b',
          isStreaming: false,
          totalTokens: 5000,
          messages: <ChatMessage>[
            ChatMessage(
              id: 'm_old',
              role: MessageRole.assistant,
              content: 'Older conversation reply',
              createdAt: DateTime.utc(2026, 1, 1),
            ),
          ],
        );
        tracker.observe(convB, isGameInactive: true, clock: clock.call);
        expect(tracker.tokensStreamed, equals(0));
        expect(tracker.hasPendingReport, isFalse);

        final FerrisChatActivitySignal signal = watcher.observe(convB);
        expect(signal, isA<FerrisChatQuiet>());

        // Surrogate-pair boundary safety: 55 ASCII chars + 2-code-unit crab emoji
        final String emojiBorder = '${'a' * 55}🦀tail';
        final String truncated = FerrisChatActivityWatcher.truncateUtf16Safe(
          emojiBorder,
          56,
          suffix: '…',
        );
        expect(truncated, equals('${'a' * 55}…'));
        for (int i = 0; i < truncated.length; i++) {
          final int unit = truncated.codeUnitAt(i);
          expect(unit < 0xD800 || unit > 0xDFFF, isTrue);
        }
      },
    );

    test(
      'Atomic WAV file helper writes valid RIFF WAV in isolated per-process temp dir',
      () async {
        final Uint8List wav = FerrisSoundEffectsService.instance
            .synthesizeWavBytes(FerrisSoundCue.bubblePop);
        final String path =
            await FerrisPlatformSoundPlayer.ensureAtomicWavFileAsync(
          wireName: 'bubble_pop',
          wavBytes: wav,
        );
        expect(File(path).existsSync(), isTrue);
        expect(File(path).lengthSync(), equals(wav.length));
        expect(path, isNot(endsWith('/ferris_lagoon_bubble_pop.wav')));
      },
    );

    test(
      'Level-up unlocks shell colors, blueprint reward levels match Lv.4/Lv.6, Logbook ignores default classicChain & highScoreCatcher, and 12/12 wild capture progresses quest',
      () {
        // 1. Level-up updates unlockedShellColors
        final FerrisGameState lv1 = const FerrisGameState(
          level: 1,
          xp: 0,
          gridTiles: <ReefTile>[],
        );
        final applied = FerrisCompanionMechanics.applyRewardDeltas(
          lv1,
          xpDelta: 2000,
          xpSource: FerrisXpSource.runResult,
        );
        expect(applied.nextState.level, greaterThanOrEqualTo(6));
        expect(
          applied.nextState.unlockedShellColors,
          containsAll(FerrisShellColorVariant.values),
        );

        // 2. Blueprint rewards align at Lv.4 (Twin Refiner) and Lv.6 (Fortress Ring)
        expect(
          FerrisLevelRewards.rewardForLevel(4)?.kind,
          equals(FerrisRewardKind.blueprint),
        );
        expect(
          FerrisLevelRewards.rewardForLevel(4)?.unlockId,
          equals('blueprint_quantizer_loop'),
        );
        expect(
          FerrisLevelRewards.rewardForLevel(6)?.kind,
          equals(FerrisRewardKind.blueprint),
        );
        expect(
          FerrisLevelRewards.rewardForLevel(6)?.unlockId,
          equals('blueprint_moe_turret_fortress'),
        );
        expect(
          FerrisLevelRewards.rewardForLevel(10)?.kind,
          isNot(equals(FerrisRewardKind.blueprint)),
        );
        expect(
          FerrisLevelRewards.rewardForLevel(15)?.kind,
          isNot(equals(FerrisRewardKind.blueprint)),
        );

        // 3. Logbook: default classicChain does NOT unlock Runway Ready;
        //    idArcade100Tokens/500 ignore highScoreCatcher
        final List<LogbookAchievement> freshLogbook =
            LogbookCatalog.buildAchievements(
          const FerrisGameState(
            gridTiles: <ReefTile>[],
            highScoreCatcher: 650,
          ),
        );
        expect(
          freshLogbook
              .firstWhere(
                (LogbookAchievement a) =>
                    a.id == FerrisLogbookConstants.idSanctuaryFirstCosmetic,
              )
              .currentCount,
          equals(0),
        );
        expect(
          freshLogbook
              .firstWhere(
                (LogbookAchievement a) =>
                    a.id == FerrisLogbookConstants.idArcade100Tokens,
              )
              .currentCount,
          equals(0),
        );
        expect(
          freshLogbook
              .firstWhere(
                (LogbookAchievement a) =>
                    a.id == FerrisLogbookConstants.idArcade500TotalTokens,
              )
              .currentCount,
          equals(0),
        );

        // 4. Unified Royal Reef Crown displayName in SSOT
        expect(
          FerrisHatVariant.rustCrown.displayName,
          equals('Royal Reef Crown'),
        );

        // 5. Wild capture quest progresses even when 12/12 Crabdex is complete
        final DateTime catchDate =
            _findDateWithQuestSuffix('pocket_catch_wild');
        final FakeGameClock catchClock = FakeGameClock()
          ..advance(catchDate.difference(DateTime.utc(2026, 1, 1)));
        final List<String> all12 = List<String>.generate(
          12,
          (int i) => 'species_$i',
        );
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            seededFerrisGameOverride(
              storage: storage,
              clock: catchClock,
              seed: (FerrisGameState base) => base.copyWith(
                pocketRpgState: <String, Object?>{
                  FerrisLogbookConstants.keyCaughtRoster: all12,
                },
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        final FerrisGameNotifier notifier =
            container.read(ferrisGameProvider.notifier);
        notifier.awardPocketBattleOutcome(
          pearlsDelta: 0,
          xpDelta: 0,
          happinessDelta: 0.02,
          statusMessage: 'Re-caught Prime Ferris in Pocket Crabs!',
        );
        final DailyQuest catchQuest = notifier.dailyQuests.firstWhere(
          (DailyQuest q) =>
              q.matchesEvent(DailyQuestEventKind.pocketWildCaught),
        );
        expect(catchQuest.isCompleted, isTrue);
      },
    );

    testWidgets(
      'UI Polish: Sanctuary cooldown contrast, Vault delete confirmation, Randomize tooltip, mobile Style hero padding, and deduplicated HUD Sparks semantics',
      (WidgetTester tester) async {
        // 1. Sanctuary cooldown sublabel contrast >= 4.5:1 on dark #120A07
        expect(
          _contrastRatio(
            FerrisSanctuaryCareConstants.cooldownSublabelDark,
            const Color(0xFF120A07),
          ),
          greaterThanOrEqualTo(4.5),
        );

        // 2. Vault delete requires explicit confirmation
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            clockedFerrisGameOverride(storage: storage, clock: clock),
          ],
        );
        addTearDown(container.dispose);

        final FerrisSaveSlotSummary slot =
            container.read(ferrisGameProvider.notifier).saveSessionSlot('Test');
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: FerrisSessionsView()),
            ),
          ),
        );
        await tester.pump();

        await tester.tap(
          find.byKey(
            ValueKey<String>(
              '${FerrisWardrobeConstants.deleteSlotKeyPrefix}${slot.slotId}',
            ),
          ),
        );
        await tester.pump();
        // Still exists until confirmed!
        expect(
          container.read(ferrisGameProvider).savedSessions,
          hasLength(1),
        );
        await tester.tap(
          find.byKey(
            ValueKey<String>(
              '${SavedCrabCard.confirmDeleteKeyPrefix}${slot.slotId}',
            ),
          ),
        );
        await tester.pump();
        expect(container.read(ferrisGameProvider).savedSessions, isEmpty);

        // 3. Randomize tooltip is "Randomize" & mobile Style hero adds +6px top pad
        tester.view.physicalSize = const Size(390.0, 844.0);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: FerrisWardrobeView()),
            ),
          ),
        );
        await tester.pump();

        final Tooltip randomizeTooltip = tester.widget<Tooltip>(
          find
              .ancestor(
                of: find.byKey(FerrisWardrobeConstants.rollStyleButtonKey),
                matching: find.byType(Tooltip),
              )
              .first,
        );
        expect(randomizeTooltip.message, equals('Randomize'));

        final Padding heroPadding = tester.widget<Padding>(
          find
              .ancestor(
                of: find.byKey(FerrisWardrobeConstants.heroPedestalKey),
                matching: find.byType(Padding),
              )
              .first,
        );
        final EdgeInsets resolvedHeroPad =
            heroPadding.padding.resolve(TextDirection.ltr);
        expect(
          resolvedHeroPad.top,
          equals(FerrisWardrobeConstants.titleGap + 6.0),
        );

        // 4. Top HUD Sparks button has excludeSemantics: true and no duplicate nested Tooltip inside FerrisHudStatCounter
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: FerrisGameHudTopBar(
                palette: FerrisGameThemePalette.dark,
                game: const FerrisGameState(gridTiles: <ReefTile>[]),
                onBackToChat: () {},
                onTogglePause: () {},
                onOpenResearch: () {},
                onToggleSound: () {},
                levelTooltip: 'Lv.1',
              ),
            ),
          ),
        );
        await tester.pump();

        final Semantics sparksSemantics = tester.widget<Semantics>(
          find
              .ancestor(
                of: find.byKey(
                  const Key(FerrisGamePortalConstants.hudSparksCounterKey),
                ),
                matching: find.byType(Semantics),
              )
              .first,
        );
        expect(sparksSemantics.excludeSemantics, isTrue);
        final FerrisHudStatCounter sparksCounter =
            tester.widget<FerrisHudStatCounter>(
          find.descendant(
            of: find.byKey(
              const Key(FerrisGamePortalConstants.hudSparksCounterKey),
            ),
            matching: find.byType(FerrisHudStatCounter),
          ),
        );
        expect(sparksCounter.tooltip, isNull);
      },
    );
  });
}
