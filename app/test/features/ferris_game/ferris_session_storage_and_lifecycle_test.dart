import 'dart:io';

import 'package:ferrislm_app/src/core/providers/ferris_mood_provider.dart';
import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_sanctuary_dock_widgets.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_sanctuary_stage_painter.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/reef_foundry_lagoon_canvas.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_reef_simulator.dart';
import 'package:ferrislm_app/src/features/ferris_game/services/ferris_sound_effects.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'ferris_game_test_harness.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  late Directory tempDir;
  late FerrisSessionStorage storage;
  late FakeGameClock gameClock;

  setUp(() {
    tempDir =
        Directory.systemTemp.createTempSync('ferris_session_storage_test_');
    storage = FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
    gameClock = FakeGameClock();
  });

  tearDown(() async {
    await storage.flushPendingWrites();
    if (tempDir.existsSync()) {
      tempDir.deleteSync(recursive: true);
    }
  });

  group('Session Directory Persistence & Pause/Resume Lifecycle', () {
    test(
        'Autosave persists to sessionDir and automatically restores on new session startup',
        () async {
      final container1 = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          clockedFerrisGameOverride(storage: storage, clock: gameClock),
        ],
      );

      final notifier1 = container1.read(ferrisGameProvider.notifier);
      notifier1.openFullScreenGame();

      // Advance level, equip cosmetics, and place custom Reef node
      for (int i = 0; i < 10; i++) {
        gameClock.advance(const Duration(hours: 4));
        notifier1.performCompanionAction(FerrisCompanionAction.crabRaveParty);
      }
      notifier1.selectOrUnlockHat(FerrisHatVariant.wizardHat);
      notifier1.selectOrUnlockHair(FerrisHairVariant.cosmicCurls);
      notifier1.selectOrUnlockAccessory(FerrisAccessoryVariant.silkBowtie);
      notifier1.pauseAndMinimizeToChat();

      final int savedLevel = container1.read(ferrisGameProvider).level;
      final int savedTokens = container1.read(ferrisGameProvider).computeTokens;
      container1.dispose();

      // Verify ferris_sanctuary_autosave.json exists on disk inside sessionDir
      final autosaveJson = storage.readAutosave();
      expect(autosaveJson, isNotNull);

      // Create a brand-new ProviderContainer pointing to the same sessionDir
      final container2 = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          clockedFerrisGameOverride(storage: storage, clock: gameClock),
        ],
      );
      addTearDown(container2.dispose);

      final restoredState = container2.read(ferrisGameProvider);
      expect(restoredState.level, equals(savedLevel));
      expect(restoredState.computeTokens, equals(savedTokens));
      expect(
        restoredState.equippedCosmetics.hat,
        equals(FerrisHatVariant.wizardHat),
      );
      expect(
        restoredState.equippedCosmetics.hair,
        equals(FerrisHairVariant.cosmicCurls),
      );
      expect(
        restoredState.equippedCosmetics.accessory,
        equals(FerrisAccessoryVariant.silkBowtie),
      );

      // Allow microtask to sync restored cosmetics to main Chat ferrisMoodProvider
      await Future<void>.delayed(Duration.zero);
      expect(
        container2.read(ferrisMoodProvider).cosmetics.hat,
        equals(FerrisHatVariant.wizardHat),
      );
      expect(
        container2.read(ferrisMoodProvider).cosmetics.hair,
        equals(FerrisHairVariant.cosmicCurls),
      );
    });

    test(
        'Named save slots can be created, listed, loaded, and deleted in sessionDir',
        () async {
      final container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          clockedFerrisGameOverride(storage: storage, clock: gameClock),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);
      for (int i = 0; i < 6; i++) {
        gameClock.advance(kSkipCareCooldown);
        notifier.performCompanionAction(FerrisCompanionAction.petHead);
      }

      final slotA = notifier.saveSessionSlot('Quantizer Alpha');
      expect(
          container.read(ferrisGameProvider).savedSessions.length, equals(1));
      await storage.flushPendingWrites();
      expect(File(slotA.filePath).existsSync(), isTrue);

      // Delete slot and verify removal from state and disk
      notifier.deleteSessionSlot(slotA.slotId);
      expect(container.read(ferrisGameProvider).savedSessions, isEmpty);
      await storage.flushPendingWrites();
      expect(File(slotA.filePath).existsSync(), isFalse);
    });

    test(
        'onAppLifecyclePaused freezes simulation and resumeGameFromChat restores active play',
        () {
      final container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          clockedFerrisGameOverride(storage: storage, clock: gameClock),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);
      notifier.openFullScreenGame();
      notifier.stepSimulation(forceWhenPaused: true);
      final int tickBeforePause =
          container.read(ferrisGameProvider).simulationTick;

      // Simulate app backgrounding / window switch
      notifier.onAppLifecyclePaused();
      expect(container.read(ferrisGameProvider).isPaused, isTrue);

      // Unforced simulation ticks do not advance while paused
      notifier.stepSimulation();
      expect(
        container.read(ferrisGameProvider).simulationTick,
        equals(tickBeforePause),
      );

      // Resuming unpauses and continues from exact tick
      notifier.resumeGameFromChat();
      expect(container.read(ferrisGameProvider).isPaused, isFalse);
      notifier.stepSimulation();
      expect(
        container.read(ferrisGameProvider).simulationTick,
        equals(tickBeforePause + 1),
      );
    });
  });

  group('Gate R: Hardening Regressions (P0/P1/P2)', () {
    test('P0-1: 5-tap mascot launch trigger is ignored off the Chat route', () {
      final container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          clockedFerrisGameOverride(storage: storage, clock: gameClock),
        ],
      );
      addTearDown(container.dispose);

      // Initialize provider and navigate off Chat
      container.read(ferrisGameProvider.notifier);
      container.read(routerProvider.notifier).navigateTo(AppRoute.settings);

      final mood = container.read(ferrisMoodProvider.notifier);
      for (int i = 0; i < FerrisMoodNotifier.quickGameLaunchTapThreshold; i++) {
        mood.triggerInteractivePlay();
      }

      expect(container.read(ferrisGameProvider).isOverlayOpen, isFalse);

      // Navigating back to Chat enables 5-tap launch again
      container.read(routerProvider.notifier).navigateTo(AppRoute.chat);
      for (int i = 0; i < FerrisMoodNotifier.quickGameLaunchTapThreshold; i++) {
        mood.triggerInteractivePlay();
      }
      expect(container.read(ferrisGameProvider).isOverlayOpen, isTrue);
    });

    test(
        'P0-2: chat turn completion plays zero SFX when game overlay is closed',
        () {
      final container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          clockedFerrisGameOverride(storage: storage, clock: gameClock),
        ],
      );
      addTearDown(container.dispose);

      container.read(ferrisGameProvider.notifier);
      expect(container.read(ferrisGameProvider).isOverlayOpen, isFalse);

      final sfx = FerrisSoundEffectsService.instance;
      sfx.resetStatsForTest();

      // Stream starts then completes while overlay is closed
      final chatNotifier =
          container.read(ferrisObservedChatStateProvider.notifier);
      chatNotifier.emitState(
        const ChatState(isStreaming: true, activeTurnId: 'turn-1'),
      );
      chatNotifier.emitState(const ChatState(isStreaming: false));

      expect(sfx.playedCueCount, equals(0));
    });

    test(
        'P0-3: banner-only seedInitialChatState does not abort async disk hydration',
        () async {
      storage.writeAutosave(
        FerrisGameState(
          level: 9,
          computeTokens: 777,
          gridTiles: FerrisReefSimulator.buildBlueprintGrid(
            FoundryBlueprintPreset.starterPipeline,
          ),
        ),
      );
      await storage.flush();
      FerrisSessionStorage.clearInMemoryCacheForTesting();

      final coldStorage =
          FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
      final container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(coldStorage),
          clockedFerrisGameOverride(storage: coldStorage, clock: gameClock),
        ],
      );
      addTearDown(container.dispose);

      // Immediately emit banner-only state while async disk hydration is in flight
      final notifier = container.read(ferrisGameProvider.notifier);
      notifier.seedInitialChatState(
        const ChatState(isStreaming: true, activeTurnId: 'cold-start-turn'),
      );
      expect(
        container.read(ferrisGameProvider).inferenceBanner,
        isA<InferenceStreamingBanner>(),
      );

      // Wait for real async disk hydration to complete
      for (int i = 0; i < 30; i++) {
        if (container.read(ferrisGameProvider).level == 9) break;
        await Future<void>.delayed(const Duration(milliseconds: 10));
      }

      final hydrated = container.read(ferrisGameProvider);
      expect(hydrated.level, equals(9));
      expect(hydrated.computeTokens, equals(777));
    });

    test('P0-5: blueprint loading enforces unlock levels and net Shell cost',
        () {
      final container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          clockedFerrisGameOverride(storage: storage, clock: gameClock),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);
      final int initialShells =
          container.read(ferrisGameProvider).computeTokens;

      // Level 1 cannot load Fortress Ring or Twin Refiner
      notifier.applyBlueprint(FoundryBlueprintPreset.moeTurretFortress);
      expect(
        container
            .read(ferrisGameProvider)
            .gridTiles
            .any((t) => t.kind == ReefNodeKind.moeRouter),
        isFalse,
      );
      expect(
        container.read(ferrisGameProvider).computeTokens,
        equals(initialShells),
      );

      // Recycling starter tiles then reloading Starter Line costs full build cost (no profit)
      notifier.selectBuildNodeKind(ReefNodeKind.empty);
      notifier.onGridTileTapped(3, 0);
      notifier.onGridTileTapped(4, 0);
      final int afterRecycle = container.read(ferrisGameProvider).computeTokens;
      expect(afterRecycle, greaterThan(initialShells));

      notifier.applyBlueprint(FoundryBlueprintPreset.starterPipeline);
      expect(
        container.read(ferrisGameProvider).computeTokens,
        lessThan(initialShells),
      );
    });

    test(
        'P0-6: startNewGame preserves unlockedShellColors and loadSessionSlot clears stale logbook claims',
        () {
      final container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          clockedFerrisGameOverride(storage: storage, clock: gameClock),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);
      final String targetAchievementId = notifier.logbookAchievements.first.id;
      // Seed unlocked shell color + claimed logbook achievement
      final slotWithClaim = FerrisSaveSlotSummary(
        slotId: 'slot_claimed',
        displayName: 'Claimed Slot',
        savedAtIso: DateTime.now().toUtc().toIso8601String(),
        level: 5,
        xp: 0,
        computeTokens: 500,
        goldenSparks: 10,
        happiness: 0.9,
        energy: 0.9,
        resonance: 0.9,
        cosmetics: const FerrisCosmeticLoadout(),
        filePath: 'slot_claimed.json',
        stateSnapshot: <String, Object?>{
          FerrisGameState.jsonKeyLevel: 5,
          FerrisGameState.jsonKeyComputeTokens: 500,
          FerrisGameState.jsonKeyUnlockedShellColors: <String>[
            FerrisShellColorVariant.classicRust.wireName,
            FerrisShellColorVariant.sakuraCoral.wireName,
          ],
          FerrisGameState.jsonKeyPocketRpgState: <String, Object?>{
            FerrisLogbookConstants.jsonKeyClaimedLogbookAchievements: <String>[
              targetAchievementId,
            ],
          },
        },
      );
      notifier.loadSessionSlot(slotWithClaim);
      expect(
        container
            .read(ferrisGameProvider)
            .unlockedShellColors
            .contains(FerrisShellColorVariant.sakuraCoral),
        isTrue,
      );
      expect(
        notifier.logbookAchievements
            .firstWhere((a) => a.id == targetAchievementId)
            .isClaimed,
        isTrue,
      );

      // startNewGame(keepUnlockedCosmetics: true) preserves unlockedShellColors & resets claims
      notifier.startNewGame(keepUnlockedCosmetics: true);
      expect(
        container
            .read(ferrisGameProvider)
            .unlockedShellColors
            .contains(FerrisShellColorVariant.sakuraCoral),
        isTrue,
      );
      expect(
        notifier.logbookAchievements
            .firstWhere((a) => a.id == targetAchievementId)
            .isClaimed,
        isFalse,
      );

      // Re-load claimed slot, then load clean slot without claimed list -> must clear stale IDs
      notifier.loadSessionSlot(slotWithClaim);
      expect(
        notifier.logbookAchievements
            .firstWhere((a) => a.id == targetAchievementId)
            .isClaimed,
        isTrue,
      );
      final cleanSlot = FerrisSaveSlotSummary(
        slotId: 'slot_clean',
        displayName: 'Clean Slot',
        savedAtIso: DateTime.now().toUtc().toIso8601String(),
        level: 2,
        xp: 0,
        computeTokens: 150,
        goldenSparks: 5,
        happiness: 0.8,
        energy: 0.8,
        resonance: 0.8,
        cosmetics: const FerrisCosmeticLoadout(),
        filePath: 'slot_clean.json',
        stateSnapshot: const <String, Object?>{
          FerrisGameState.jsonKeyLevel: 2,
          FerrisGameState.jsonKeyComputeTokens: 150,
          FerrisGameState.jsonKeyPocketRpgState: <String, Object?>{},
        },
      );
      notifier.loadSessionSlot(cleanSlot);
      expect(
        notifier.logbookAchievements
            .firstWhere((a) => a.id == targetAchievementId)
            .isClaimed,
        isFalse,
      );
    });

    test('P1-17: stepSimulation does not double-apply coveDeliveryMultiplier',
        () {
      final container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          clockedFerrisGameOverride(storage: storage, clock: gameClock),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);
      final List<ReefTile> grid = FerrisReefSimulator.buildBlueprintGrid(
        FoundryBlueprintPreset.starterPipeline,
      );
      notifier.loadSessionSlot(
        FerrisSaveSlotSummary(
          slotId: 'cove_mult_check',
          displayName: 'Cove Mult Check',
          savedAtIso: DateTime.now().toUtc().toIso8601String(),
          level: 3,
          xp: 0,
          computeTokens: 100,
          goldenSparks: 0,
          happiness: 0.85,
          energy: 0.85,
          resonance: 0.85,
          cosmetics: const FerrisCosmeticLoadout(),
          filePath: 'cove_mult_check.json',
          stateSnapshot: <String, Object?>{
            FerrisGameState.jsonKeyLevel: 3,
            FerrisGameState.jsonKeyComputeTokens: 100,
            FerrisGameState.jsonKeyGridTiles:
                grid.map((t) => t.toJson()).toList(),
            FerrisGameState.jsonKeyPackets: <Map<String, Object?>>[
              const PacketEntity(
                id: 1,
                col: 4,
                row: 0,
                progress: 0.95,
                valueMultiplier: 2.0,
              ).toJson(),
            ],
            FerrisGameState.jsonKeyResearchLevels: <String, Object?>{
              ReefResearchPerk.coveDeliveryBonus.id: 3,
            },
          },
        ),
      );

      final FerrisGameState before = container.read(ferrisGameProvider);
      final expectedStep = FerrisReefSimulator.stepReefGrid(
        state: before,
        nextTick: before.simulationTick + 1,
        initialPacketId: 200,
      );
      notifier.stepSimulation(forceWhenPaused: true);
      final FerrisGameState after = container.read(ferrisGameProvider);

      expect(expectedStep.refinedCountDelta, equals(1));
      expect(
        after.computeTokens - before.computeTokens,
        equals(expectedStep.tokensEarned),
      );
    });

    test('P2-20: particle bursts expire monotonically and never ghost-loop',
        () {
      const TapTreatBurst sanctuaryBurst = TapTreatBurst(
        normPos: Offset(0.5, 0.5),
        createdAtElapsedMs: 1000,
        color: Color(0xFFD97757),
      );
      expect(sanctuaryBurst.progressAt(1000), closeTo(0.0, 0.001));
      expect(sanctuaryBurst.progressAt(1405), closeTo(0.5, 0.01));
      expect(
        sanctuaryBurst.progressAt(1000 + TapTreatBurst.lifetimeMs),
        isNull,
      );
      // One full animation loop later (same phase), burst remains expired
      expect(sanctuaryBurst.progressAt(1000 + 1800), isNull);

      const ReefBoardBurstEvent boardBurst = ReefBoardBurstEvent(
        col: 2,
        row: 1,
        createdAtElapsedMs: 500,
        color: Color(0xFF38C6D9),
      );
      expect(boardBurst.progressAt(500), closeTo(0.0, 0.001));
      expect(
        boardBurst.progressAt(500 + ReefBoardBurstEvent.lifetimeMs),
        isNull,
      );
      expect(boardBurst.progressAt(500 + 2400), isNull);
    });

    testWidgets(
        'P2-21: still pose preserved on care, low energy blocked in notifier, and tokenCost stays visible when selected',
        (tester) async {
      final container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          clockedFerrisGameOverride(storage: storage, clock: gameClock),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);
      notifier.toggleNoDancing();
      expect(
        container.read(ferrisGameProvider).equippedCosmetics.activePose,
        equals(FerrisCompanionPose.still),
      );

      // Performing Rave while No Dancing is active preserves still pose
      notifier.performCompanionAction(FerrisCompanionAction.crabRaveParty);
      expect(
        container.read(ferrisGameProvider).equippedCosmetics.activePose,
        equals(FerrisCompanionPose.still),
      );

      // Programmatic call to performCompanionAction with insufficient energy is blocked
      notifier.loadSessionSlot(
        FerrisSaveSlotSummary(
          slotId: 'low_energy',
          displayName: 'Low Energy',
          savedAtIso: DateTime.now().toUtc().toIso8601String(),
          level: 1,
          xp: 0,
          computeTokens: 200,
          goldenSparks: 0,
          happiness: 0.5,
          energy: 0.02,
          resonance: 0.5,
          cosmetics: const FerrisCosmeticLoadout(
            activePose: FerrisCompanionPose.feast,
          ),
          filePath: 'low_energy.json',
          stateSnapshot: const <String, Object?>{
            FerrisGameState.jsonKeyEnergy: 0.02,
            FerrisGameState.jsonKeyComputeTokens: 200,
          },
        ),
      );
      final int petsBefore =
          container.read(ferrisGameProvider).petInteractionsCount;
      notifier.performCompanionAction(FerrisCompanionAction.crabRaveParty);
      expect(
        container.read(ferrisGameProvider).petInteractionsCount,
        equals(petsBefore),
      );

      // Selected Snack action with sufficient energy & off cooldown still displays Shell cost
      final FerrisGameState selectedSnackState = FerrisGameState(
        gridTiles: FerrisReefSimulator.buildBlueprintGrid(
          FoundryBlueprintPreset.starterPipeline,
        ),
        computeTokens: 200,
        energy: 0.85,
        equippedCosmetics: const FerrisCosmeticLoadout(
          activePose: FerrisCompanionPose.feast,
        ),
      );
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SanctuaryCareDock(
              palette: FerrisGameThemePalette.dark,
              game: selectedSnackState,
              activePose: FerrisCompanionPose.feast,
              selectedDockIndex: 1,
              onSelectDockIndex: (_) {},
              onTriggerCareAction: (_) {},
            ),
          ),
        ),
      );
      expect(
        find.textContaining('${FerrisCompanionAction.feedRustTreat.tokenCost}'),
        findsOneWidget,
      );
    });
  });
}
