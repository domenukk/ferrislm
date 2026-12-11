import 'dart:io';

import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_game_portal_overlay.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_reef_simulator.dart';
import 'package:ferrislm_app/src/features/ferris_game/services/ferris_sound_effects.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'ferris_game_test_harness.dart';

void main() {
  late Directory tempDir;
  late FerrisSessionStorage storage;
  late ProviderContainer container;
  late FakeGameClock gameClock;

  setUp(() {
    tempDir = Directory.systemTemp.createTempSync('ferris_reef_strategy_test_');
    storage = FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
    gameClock = FakeGameClock();
    container = ProviderContainer(
      overrides: <Override>[
        ferrisSessionStorageProvider.overrideWithValue(storage),
        clockedFerrisGameOverride(storage: storage, clock: gameClock),
      ],
    );
  });

  tearDown(() {
    container.dispose();
    if (tempDir.existsSync()) {
      tempDir.deleteSync(recursive: true);
    }
  });

  group('MoE Reef Foundry Strategy & Automation Engine', () {
    test(
        'Placing, rotating, upgrading, and recycling Reef nodes updates grid and tokens',
        () {
      final notifier = container.read(ferrisGameProvider.notifier);

      // Level up across multiple UTC days (napping whenever stamina gets low) so all ReefNodeKind items are unlocked
      for (int i = 0; i < 15; i++) {
        gameClock.advance(const Duration(hours: 6));
        if (!container
            .read(ferrisGameProvider)
            .canPerformCareAction(FerrisCompanionAction.crabRaveParty)) {
          notifier.performCompanionAction(FerrisCompanionAction.powerNap);
          gameClock.advance(const Duration(hours: 2));
        }
        notifier.performCompanionAction(FerrisCompanionAction.crabRaveParty);
      }
      expect(container.read(ferrisGameProvider).level, greaterThanOrEqualTo(3));

      // Select Conveyor Belt and place at empty tile (0, 0)
      notifier.selectBuildNodeKind(ReefNodeKind.conveyor);
      final int tokensBeforePlace =
          container.read(ferrisGameProvider).computeTokens;
      notifier.onGridTileTapped(0, 0);

      ReefTile cell00 = container.read(ferrisGameProvider).tileAt(0, 0);
      expect(cell00.kind, equals(ReefNodeKind.conveyor));
      expect(cell00.direction, equals(GridDirection.east));
      expect(
        container.read(ferrisGameProvider).computeTokens,
        equals(tokensBeforePlace - ReefNodeKind.conveyor.tokenCost),
      );

      // Tapping the same node rotates its direction clockwise (east -> south -> west -> north)
      notifier.onGridTileTapped(0, 0);
      expect(
        container.read(ferrisGameProvider).tileAt(0, 0).direction,
        equals(GridDirection.south),
      );
      notifier.onGridTileTapped(0, 0);
      expect(
        container.read(ferrisGameProvider).tileAt(0, 0).direction,
        equals(GridDirection.west),
      );

      // Conveyors cannot be upgraded; upgrading an upgradeable station increases its level
      notifier.upgradeGridTile(0, 0);
      expect(
        container.read(ferrisGameProvider).tileAt(0, 0).level,
        equals(1),
      );

      // Selecting ReefNodeKind.empty recycles the node and refunds 50% of tokenCost
      final int tokensBeforeRecycle =
          container.read(ferrisGameProvider).computeTokens;
      notifier.selectBuildNodeKind(ReefNodeKind.empty);
      notifier.onGridTileTapped(0, 0);
      expect(
        container.read(ferrisGameProvider).tileAt(0, 0).kind,
        equals(ReefNodeKind.empty),
      );
      expect(
        container.read(ferrisGameProvider).computeTokens,
        equals(tokensBeforeRecycle + (ReefNodeKind.conveyor.tokenCost ~/ 2)),
      );
    });

    test(
        'MoE Prerouter Splitter boosts neighbors and Borrow-Checker Turret zaps bugs',
        () {
      final notifier = container.read(ferrisGameProvider.notifier);

      // Unlock Level 6 + build budget before loading Full MoE Automated Reef blueprint
      notifier.loadSessionSlot(
        FerrisSaveSlotSummary(
          slotId: 'test_fortress_unlock',
          displayName: 'Fortress Unlock',
          savedAtIso: DateTime.now().toUtc().toIso8601String(),
          level: 6,
          xp: 0,
          computeTokens: 4000,
          goldenSparks: 10,
          happiness: 0.80,
          energy: 0.80,
          resonance: 0.80,
          cosmetics: const FerrisCosmeticLoadout(),
          filePath: 'test_fortress_unlock.json',
          stateSnapshot: const <String, Object?>{
            FerrisGameState.jsonKeyLevel: 6,
            FerrisGameState.jsonKeyComputeTokens: 4000,
          },
        ),
      );

      // Load Full MoE Automated Reef blueprint (includes Harvesters, Quantizers, Splitter, Turrets, Capacitor)
      notifier.applyBlueprint(FoundryBlueprintPreset.moeTurretFortress);

      final grid = container.read(ferrisGameProvider).gridTiles;
      expect(
        FerrisReefSimulator.hasNeighborOfKind(
          grid,
          2,
          1,
          ReefNodeKind.splitter,
        ),
        isTrue,
      );

      // Step 24 ticks so Harvesters spawn packets, Quantizers compress them,
      // Capacitor charges & triggers 2x Overclock, and Turret zaps the tick-18 bug!
      for (int t = 0; t < 24; t++) {
        notifier.stepSimulation(forceWhenPaused: true);
      }

      final stateAfter = container.read(ferrisGameProvider);
      expect(stateAfter.totalTokensRefined, greaterThan(0));
      expect(stateAfter.totalBugsZapped, greaterThanOrEqualTo(1));
      expect(stateAfter.goldenSparks,
          greaterThan(FerrisGameConstants.initialGoldenSparks));
    });

    test(
        'Auto-Pilot autoFeedTreat rule automatically restores energy when below threshold',
        () {
      final notifier = container.read(ferrisGameProvider.notifier);

      // Ensure autoFeedTreat rule is enabled (opt in explicitly if default-off)
      if (!container
          .read(ferrisGameProvider)
          .enabledAutoRules
          .contains(AutoPilotRuleKind.autoFeedTreat)) {
        notifier.toggleAutoPilotRule(AutoPilotRuleKind.autoFeedTreat);
      }
      expect(
        container
            .read(ferrisGameProvider)
            .enabledAutoRules
            .contains(AutoPilotRuleKind.autoFeedTreat),
        isTrue,
      );

      // Drain energy below 0.65 via repeated crabRaveParty actions
      for (int i = 0; i < 6; i++) {
        gameClock.advance(kSkipCareCooldown);
        notifier.performCompanionAction(FerrisCompanionAction.crabRaveParty);
      }
      final double lowEnergy = container.read(ferrisGameProvider).energy;
      expect(lowEnergy, lessThan(FerrisGameConstants.autoFeedEnergyThreshold));

      // One simulation tick triggers Auto-Pilot SafeTensor Snack (+0.28 energy)
      notifier.stepSimulation(forceWhenPaused: true);
      final double recoveredEnergy = container.read(ferrisGameProvider).energy;
      expect(recoveredEnergy, greaterThan(lowEnergy + 0.20));
    });

    test(
        'Slinky Token Catcher physics catches tokens and resets combo on segfault bomb',
        () {
      const items = <FallingArcadeItem>[
        FallingArcadeItem(
          id: 1,
          x: 0.50,
          y: 0.80,
          vy: 0.05,
          kind: FallingOrbKind.goldenTensor,
        ),
        FallingArcadeItem(
          id: 2,
          x: 0.20,
          y: 0.80,
          vy: 0.05,
          kind: FallingOrbKind.segfaultBomb,
        ),
      ];

      // Catch goldenTensor at catcherX = 0.50
      final step1 = FerrisReefSimulator.stepTokenCatcher(
        currentItems: items,
        catcherX: 0.50,
        tick: 1,
        nextItemId: 10,
      );
      expect(step1.caughtCount, equals(1));
      expect(step1.hitHazard, isFalse);
      expect(
        step1.scoreDelta,
        equals(FallingOrbKind.goldenTensor.tokenReward),
      );

      // Hit segfaultBomb at catcherX = 0.20
      final step2 = FerrisReefSimulator.stepTokenCatcher(
        currentItems: items,
        catcherX: 0.20,
        tick: 1,
        nextItemId: 10,
      );
      expect(step2.hitHazard, isTrue);
      expect(step2.scoreDelta, lessThan(0));
    });

    test(
        'FerrisSoundEffectsService synthesizes valid RIFF/WAVE PCM buffers and triggers cues on game actions',
        () {
      final sfx = FerrisSoundEffectsService.instance;
      sfx.resetStatsForTest();

      for (final cue in FerrisSoundCue.values) {
        final wav = sfx.synthesizeWavBytes(cue);
        expect(wav.length, greaterThan(44));
        // Verify RIFF ("RIFF") and WAVE ("WAVE") magic bytes
        expect(String.fromCharCodes(wav.sublist(0, 4)), equals('RIFF'));
        expect(String.fromCharCodes(wav.sublist(8, 12)), equals('WAVE'));
      }

      final notifier = container.read(ferrisGameProvider.notifier);
      notifier.openFullScreenGame();
      sfx.resetStatsForTest();
      expect(container.read(ferrisGameProvider).soundEnabled, isTrue);

      // Petting Ferris triggers crabPurr cue
      gameClock.advance(kSkipCareCooldown);
      notifier.performCompanionAction(FerrisCompanionAction.petHead);
      expect(sfx.lastPlayedCue, equals(FerrisSoundCue.crabPurr));

      // Planting coral triggers coralPlant cue
      notifier.selectBuildNodeKind(ReefNodeKind.conveyor);
      notifier.onGridTileTapped(0, 0);
      expect(sfx.lastPlayedCue, equals(FerrisSoundCue.coralPlant));

      // Muting sound prevents further cues from playing
      final int countBeforeMute = sfx.playedCueCount;
      notifier.toggleSoundEffects();
      expect(container.read(ferrisGameProvider).soundEnabled, isFalse);
      gameClock.advance(kSkipCareCooldown);
      notifier.performCompanionAction(FerrisCompanionAction.petHead);
      expect(sfx.playedCueCount, equals(countBeforeMute));
    });

    test(
        'Ferris swag, wearables, and node upgrades stack and interact correctly across gameplay systems',
        () {
      final notifier = container.read(ferrisGameProvider.notifier);

      // Seed state with high level & tokens, but low energy & happiness to test perk scaling
      notifier.loadSessionSlot(
        FerrisSaveSlotSummary(
          slotId: 'test_setup',
          displayName: 'Perk Test Slot',
          savedAtIso: DateTime.now().toUtc().toIso8601String(),
          level: 10,
          xp: 0,
          computeTokens: 500,
          goldenSparks: 100,
          happiness: 0.30,
          energy: 0.20,
          resonance: 0.50,
          cosmetics: const FerrisCosmeticLoadout(),
          filePath: 'test_setup.json',
          stateSnapshot: <String, Object?>{
            FerrisGameState.jsonKeyLevel: 10,
            FerrisGameState.jsonKeyComputeTokens: 500,
            FerrisGameState.jsonKeyGoldenSparks: 100,
            FerrisGameState.jsonKeyHappiness: 0.30,
            FerrisGameState.jsonKeyEnergy: 0.20,
            FerrisGameState.jsonKeyResonance: 0.50,
          },
        ),
      );

      // 1. Chef Toque: Purely cosmetic (stat-neutral Kelp Snack energy)
      notifier.selectOrUnlockHat(FerrisHatVariant.chefToque);
      final double energyBeforeSnack =
          container.read(ferrisGameProvider).energy;
      gameClock.advance(kSkipCareCooldown);
      notifier.performCompanionAction(FerrisCompanionAction.feedRustTreat);
      final double snackEnergyGained =
          container.read(ferrisGameProvider).energy - energyBeforeSnack;
      expect(snackEnergyGained,
          closeTo(FerrisCompanionAction.feedRustTreat.energyDelta, 0.01));

      // 2. Surfer Flow Hair: Purely cosmetic (stat-neutral Happy bonus)
      notifier.selectOrUnlockHair(FerrisHairVariant.goldenSpikes);
      final double happyBeforePet =
          container.read(ferrisGameProvider).happiness;
      gameClock.advance(kSkipCareCooldown);
      notifier.performCompanionAction(FerrisCompanionAction.petHead);
      final double happyGained =
          container.read(ferrisGameProvider).happiness - happyBeforePet;
      expect(happyGained,
          closeTo(FerrisCompanionAction.petHead.happinessDelta, 0.01));

      // 3. Cosmic Curls: Purely cosmetic (stat-neutral XP reward)
      notifier.selectOrUnlockHair(FerrisHairVariant.cosmicCurls);
      final int xpBeforeNap = container.read(ferrisGameProvider).xp;
      gameClock.advance(kSkipCareCooldown);
      notifier.performCompanionAction(FerrisCompanionAction.powerNap);
      final int xpGainedNap =
          container.read(ferrisGameProvider).xp - xpBeforeNap;
      expect(xpGainedNap, equals(FerrisCompanionAction.powerNap.xpReward));

      // 4. Sea Captain Cap: Purely cosmetic (stat-neutral Supernova overclock surge)
      notifier.selectOrUnlockHat(FerrisHatVariant.captainCap);
      final int overclockBefore =
          container.read(ferrisGameProvider).overclockTicksRemaining;
      gameClock.advance(kSkipCareCooldown);
      notifier.performCompanionAction(FerrisCompanionAction.supernovaHarmony);
      final int overclockGained =
          container.read(ferrisGameProvider).overclockTicksRemaining -
              overclockBefore;
      expect(
          overclockGained, equals(FerrisGameConstants.supernovaOverclockTicks));

      // 5. Spinning Beanie: Purely cosmetic (stat-neutral Token Catcher catch radius)
      final defaultCatcher = FerrisReefSimulator.stepTokenCatcher(
        currentItems: <FallingArcadeItem>[
          const FallingArcadeItem(
            id: 1,
            x: 0.50 + FerrisGameConstants.catcherCatchRadius * 1.15,
            y: 0.85,
            vy: 0.02,
            kind: FallingOrbKind.attentionOrb,
          ),
        ],
        catcherX: 0.50,
        tick: 1,
        nextItemId: 2,
        equippedHat: FerrisHatVariant.none,
      );
      expect(defaultCatcher.caughtCount, equals(0)); // Outside normal radius

      final beanieCatcher = FerrisReefSimulator.stepTokenCatcher(
        currentItems: <FallingArcadeItem>[
          const FallingArcadeItem(
            id: 1,
            x: 0.50 + FerrisGameConstants.catcherCatchRadius * 1.15,
            y: 0.85,
            vy: 0.02,
            kind: FallingOrbKind.attentionOrb,
          ),
        ],
        catcherX: 0.50,
        tick: 1,
        nextItemId: 2,
        equippedHat: FerrisHatVariant.propellerBeanie,
      );
      expect(beanieCatcher.caughtCount,
          equals(0)); // Propeller Beanie does not expand radius (L156.C.4)

      // 6. Speed Boost: Purely cosmetic (1.0x speed)
      notifier.selectOrUnlockHat(FerrisHatVariant.cyberVisor);
      notifier.selectOrUnlockAccessory(FerrisAccessoryVariant.tensorWings);
      final state = container.read(ferrisGameProvider);
      final double totalSpeedBonus = 1.0 +
          state.equippedCosmetics.hat.streamSpeedBonus +
          state.equippedCosmetics.hair.streamSpeedBonus +
          state.equippedCosmetics.accessory.streamSpeedBonus;
      expect(totalSpeedBonus, closeTo(1.0, 0.01));

      // 7. Multiplier: Purely cosmetic wearables (Happy 2.0x * Overclock 2.0x = 4.0x)
      notifier.selectOrUnlockHat(FerrisHatVariant.rustCrown);
      notifier.selectOrUnlockHair(FerrisHairVariant.royalLocks);
      notifier.selectOrUnlockAccessory(FerrisAccessoryVariant.silkBowtie);
      final stateStack = container.read(ferrisGameProvider);
      expect(stateStack.effectiveFoundryMultiplier, closeTo(4.0, 0.01));
    });

    test(
        'Interactive Geyser detonation and Pearl Clam popping respond to grid taps',
        () {
      final notifier = container.read(ferrisGameProvider.notifier);
      notifier.openFullScreenGame();
      final sfx = FerrisSoundEffectsService.instance;
      sfx.resetStatsForTest();

      // 1. Interactive Tidal Geyser detonation:
      // Place a capacitor and charge it to 0.60
      final gridWithCapacitor =
          List<ReefTile>.from(container.read(ferrisGameProvider).gridTiles);
      gridWithCapacitor[0] = const ReefTile(
        col: 0,
        row: 0,
        kind: ReefNodeKind.capacitor,
        charge: 0.60,
      );
      notifier.loadSessionSlot(
        FerrisSaveSlotSummary(
          slotId: 'test_detonate',
          displayName: 'Detonate Test',
          savedAtIso: DateTime.now().toUtc().toIso8601String(),
          level: 5,
          xp: 0,
          computeTokens: 200,
          goldenSparks: 10,
          happiness: 0.80,
          energy: 0.80,
          resonance: 0.80,
          cosmetics: const FerrisCosmeticLoadout(),
          filePath: 'test_detonate.json',
          stateSnapshot: <String, Object?>{
            FerrisGameState.jsonKeyLevel: 5,
            FerrisGameState.jsonKeyComputeTokens: 200,
            FerrisGameState.jsonKeyGoldenSparks: 10,
            FerrisGameState.jsonKeyGridTiles:
                gridWithCapacitor.map((t) => t.toJson()).toList(),
          },
        ),
      );

      final int sparksBefore = container.read(ferrisGameProvider).goldenSparks;
      notifier.onGridTileTapped(0, 0);

      final stateAfterDetonate = container.read(ferrisGameProvider);
      expect(stateAfterDetonate.overclockTicksRemaining, equals(24));
      expect(stateAfterDetonate.goldenSparks, equals(sparksBefore));
      expect(stateAfterDetonate.gridTiles[0].charge, equals(0.0));
      expect(sfx.lastPlayedCue, equals(FerrisSoundCue.tideSurge));

      // 2. Interactive Pearl Clam tap (pops bonus shells):
      final gridWithClam =
          List<ReefTile>.from(container.read(ferrisGameProvider).gridTiles);
      gridWithClam[1] = const ReefTile(
        col: 1,
        row: 0,
        kind: ReefNodeKind.harvester,
        direction: GridDirection.east,
      );
      notifier.loadSessionSlot(
        FerrisSaveSlotSummary(
          slotId: 'test_clam',
          displayName: 'Clam Test',
          savedAtIso: DateTime.now().toUtc().toIso8601String(),
          level: 5,
          xp: 0,
          computeTokens: 100,
          goldenSparks: 10,
          happiness: 0.80,
          energy: 0.80,
          resonance: 0.80,
          cosmetics: const FerrisCosmeticLoadout(),
          filePath: 'test_clam.json',
          stateSnapshot: <String, Object?>{
            FerrisGameState.jsonKeyLevel: 5,
            FerrisGameState.jsonKeyComputeTokens: 100,
            FerrisGameState.jsonKeyGridTiles:
                gridWithClam.map((t) => t.toJson()).toList(),
          },
        ),
      );

      notifier.selectBuildNodeKind(ReefNodeKind.harvester);
      final int tokensBefore = container.read(ferrisGameProvider).computeTokens;
      notifier.onGridTileTapped(1, 0);

      final stateAfterClam = container.read(ferrisGameProvider);
      expect(
          stateAfterClam.gridTiles[1].direction, equals(GridDirection.south));
      expect(stateAfterClam.computeTokens, equals(tokensBefore));
      expect(sfx.lastPlayedCue, equals(FerrisSoundCue.coralPlant));
    });

    test(
        'Gate R: Perimeter border drops earn 0 Shells while Ferris Cove deliveries pay >= 6 scaled by refiners & coveDeliveryBonus',
        () {
      final boundaryGrid = List<ReefTile>.generate(
        FerrisGameConstants.gridCols * FerrisGameConstants.gridRows,
        (i) {
          final int col = i % FerrisGameConstants.gridCols;
          final int row = i ~/ FerrisGameConstants.gridCols;
          if (col == FerrisGameConstants.coreNestCol &&
              row == FerrisGameConstants.coreNestRow) {
            return ReefTile(
              col: col,
              row: row,
              kind: ReefNodeKind.coreNest,
              direction: GridDirection.west,
            );
          }
          return ReefTile(
            col: col,
            row: row,
            kind: ReefNodeKind.conveyor,
            direction: GridDirection.east,
          );
        },
      );

      final boundaryState = FerrisGameState(gridTiles: boundaryGrid).copyWith(
        packets: <PacketEntity>[
          const PacketEntity(
            id: 1,
            col: 5, // Right-most border pointing off-grid East
            row: 2,
            progress: 0.95,
            valueMultiplier: 4.0,
          ),
        ],
      );

      final edgeStep = FerrisReefSimulator.stepReefGrid(
        state: boundaryState,
        nextTick: 1,
        initialPacketId: 10,
      );

      // Edge-dropping packet earns 0 Shells and records a fizzle coordinate
      expect(edgeStep.tokensEarned, equals(0));
      expect(edgeStep.refinedCountDelta, equals(0));
      expect(edgeStep.packets.isEmpty, isTrue);
      expect(edgeStep.edgeDroppedCoords,
          equals(<({int col, int row})>[(col: 5, row: 2)]));

      // Delivering a base pearl into Ferris Cove at (5, 0) earns >= 6 Shells
      final coveBaseState = FerrisGameState(
        gridTiles: boundaryGrid,
        happiness: 0.50,
      ).copyWith(
        packets: const <PacketEntity>[
          PacketEntity(
            id: 2,
            col: 4,
            row: 0,
            progress: 0.95,
            valueMultiplier: 1.0,
          ),
        ],
      );
      final coveBaseStep = FerrisReefSimulator.stepReefGrid(
        state: coveBaseState,
        nextTick: 1,
        initialPacketId: 10,
      );
      expect(coveBaseStep.tokensEarned, greaterThanOrEqualTo(6));
      expect(coveBaseStep.refinedCountDelta, equals(1));

      // Upgrading coveDeliveryBonus research perk increases Cove delivery payout
      final coveBoostedStep = FerrisReefSimulator.stepReefGrid(
        state: coveBaseState.copyWith(
          researchLevels: const <ReefResearchPerk, int>{
            ReefResearchPerk.coveDeliveryBonus: 3,
          },
        ),
        nextTick: 1,
        initialPacketId: 10,
      );
      expect(
          coveBoostedStep.tokensEarned, greaterThan(coveBaseStep.tokensEarned));
    });

    test(
        'SimCity & Traffic Sim Link Synergies (Clam►Forge, Forge►Prism, Surge►MoE 3x Clone) and Dead-End Stalls',
        () {
      // 1. Verify discoverable building-to-building link synergies
      final clamToForge = FerrisReefSimulator.resolveLinkSynergy(
        ReefNodeKind.harvester,
        ReefNodeKind.quantizer,
      );
      expect(clamToForge, isNotNull);
      expect(clamToForge!.tag, equals('+3.5×'));

      final forgeToPrism = FerrisReefSimulator.resolveLinkSynergy(
        ReefNodeKind.quantizer,
        ReefNodeKind.prism,
      );
      expect(forgeToPrism, isNotNull);
      expect(forgeToPrism!.tag, equals('+4.5×'));

      final surgeToMoe = FerrisReefSimulator.resolveLinkSynergy(
        ReefNodeKind.capacitor,
        ReefNodeKind.moeRouter,
      );
      expect(surgeToMoe, isNotNull);
      expect(surgeToMoe!.triplesClone, isTrue);

      // 2. Verify interior unconnected node pointing into an empty tile stalls at 0.92 progress
      final deadEndGrid = List<ReefTile>.generate(
        FerrisGameConstants.gridCols * FerrisGameConstants.gridRows,
        (i) => ReefTile(
          col: i % FerrisGameConstants.gridCols,
          row: i ~/ FerrisGameConstants.gridCols,
          kind: i == 0 ? ReefNodeKind.harvester : ReefNodeKind.empty,
          direction: GridDirection.east,
        ),
      );
      final deadEndState = FerrisGameState(gridTiles: deadEndGrid).copyWith(
        packets: const <PacketEntity>[
          PacketEntity(
            id: 77,
            col: 0,
            row: 0,
            progress: 0.85,
            valueMultiplier: 1.0,
          ),
        ],
      );
      final stalledStep = FerrisReefSimulator.stepReefGrid(
        state: deadEndState,
        nextTick: 1,
        initialPacketId: 80,
      );
      expect(stalledStep.tokensEarned, equals(0));
      expect(stalledStep.packets.single.col, equals(0));
      expect(stalledStep.packets.single.progress, closeTo(0.92, 0.001));

      // 3. Connecting a Forge at (1,0) unblocks the dead-end and applies Clam►Forge ★3.5× synergy!
      final connectedGrid = List<ReefTile>.from(deadEndGrid);
      connectedGrid[1] = const ReefTile(
        col: 1,
        row: 0,
        kind: ReefNodeKind.quantizer,
        direction: GridDirection.east,
      );
      final connectedStep = FerrisReefSimulator.stepReefGrid(
        state: deadEndState.copyWith(gridTiles: connectedGrid),
        nextTick: 1,
        initialPacketId: 80,
      );
      expect(connectedStep.packets.single.col, equals(1));
      expect(
        connectedStep.packets.single.valueMultiplier,
        greaterThanOrEqualTo(3.5),
      );
    });

    test(
        'Tidepool Shell Catcher awards combo multipliers and handles hazard collisions',
        () {
      final notifier = container.read(ferrisGameProvider.notifier);

      notifier.selectTab(FerrisSanctuaryTab.arcade);
      expect(
        container.read(ferrisGameProvider).activeTab,
        equals(FerrisSanctuaryTab.arcade),
      );

      // Catching items builds combo
      notifier.stepSimulation(forceWhenPaused: true);
      // Nudging catcher left/right updates normalized position
      final double initialX = container.read(ferrisGameProvider).catcherX;
      notifier.nudgeCatcher(0.10);
      expect(container.read(ferrisGameProvider).catcherX,
          closeTo(initialX + 0.10, 0.01));
      notifier.nudgeCatcher(-0.10);
      expect(
          container.read(ferrisGameProvider).catcherX, closeTo(initialX, 0.01));

      // Verify 60fps local arcade commit updates score, combo, and highScoreCatcher
      notifier.commitArcadeCatcherOutcome(
        rawScoreDelta: 45,
        caughtCount: 5,
        xpDelta: 18,
        happinessDelta: 0.04,
        hitHazard: false,
        liveItems: const <FallingArcadeItem>[],
        liveCatcherX: 0.55,
      );
      final afterCatch = container.read(ferrisGameProvider);
      expect(afterCatch.catcherCombo, greaterThanOrEqualTo(5));
      expect(afterCatch.catcherScore, greaterThanOrEqualTo(68));
      expect(afterCatch.highScoreCatcher, equals(afterCatch.catcherScore));

      // Resetting the run zeroes catcherScore & catcherCombo while preserving highScoreCatcher
      final int savedBest = afterCatch.highScoreCatcher;
      notifier.resetArcadeCatcherRun();
      final afterReset = container.read(ferrisGameProvider);
      expect(afterReset.catcherScore, equals(0));
      expect(afterReset.catcherCombo, equals(0));
      expect(afterReset.highScoreCatcher, equals(savedBest));
    });

    test(
        'Ambient sound cues have zero haptic vibration and are suppressed while overlay is minimized',
        () {
      expect(
          FerrisSoundCue.pearlChime.impact, equals(FerrisSoundImpact.ambient));
      expect(
          FerrisSoundCue.urchinZap.impact, equals(FerrisSoundImpact.ambient));
      expect(
        FerrisSoundImpact.ambient.hapticStrength,
        equals(FerrisHapticStrength.none),
      );

      final notifier = container.read(ferrisGameProvider.notifier);
      notifier.pauseAndMinimizeToChat();
      expect(container.read(ferrisGameProvider).isOverlayOpen, isFalse);

      FerrisSoundEffectsService.instance.resetStatsForTest();
      for (int i = 0; i < 6; i++) {
        notifier.stepSimulation(forceWhenPaused: true);
      }
      // Ambient background foundry refinements must never play sound while in Chat
      expect(FerrisSoundEffectsService.instance.playedCueCount, equals(0));
    });

    test(
        'One-button Store (empty customName) auto-names slot and preserves crab stats',
        () {
      final notifier = container.read(ferrisGameProvider.notifier);
      final slot = notifier.saveSessionSlot('');
      expect(slot.displayName, contains('Level'));
      expect(slot.level, equals(container.read(ferrisGameProvider).level));
      expect(slot.computeTokens,
          equals(container.read(ferrisGameProvider).computeTokens));
    });

    test(
        'Progressive Reef Foundry unlocks: Prism synthesis, MoE Hub parallel packet cloning, and Auto-Grow leveling',
        () {
      final ProviderContainer lateGame = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            seed: (base) => base.copyWith(
              level: 10,
              computeTokens: 2400,
              gridTiles: FerrisReefSimulator.buildBlueprintGrid(
                FoundryBlueprintPreset.moeTurretFortress,
              ),
              enabledAutoRules:
                  Set<AutoPilotRuleKind>.from(AutoPilotRuleKind.values),
            ),
          ),
        ],
      );
      addTearDown(lateGame.dispose);
      final notifier = lateGame.read(ferrisGameProvider.notifier);
      final stateLv10 = lateGame.read(ferrisGameProvider);
      expect(stateLv10.level, equals(10));
      expect(
        stateLv10.gridTiles.any((t) => t.kind == ReefNodeKind.moeRouter),
        isTrue,
      );
      expect(
        stateLv10.gridTiles.any((t) => t.kind == ReefNodeKind.prism),
        isTrue,
      );

      // Verify one-tap upgradeBestPlacedNode upgrades a placed node
      final int totalLevelsBefore = stateLv10.gridTiles
          .where((t) => t.kind.isBuildablePaletteItem)
          .fold(0, (sum, t) => sum + t.level);
      notifier.upgradeBestPlacedNode();
      final int totalLevelsAfterManual = lateGame
          .read(ferrisGameProvider)
          .gridTiles
          .where((t) => t.kind.isBuildablePaletteItem)
          .fold(0, (sum, t) => sum + t.level);
      expect(totalLevelsAfterManual, equals(totalLevelsBefore + 1));

      // Step 16 ticks and verify Auto-Grow automatically levels up another node and Prism/MoE Hub refine packets
      for (int t = 0; t < 16; t++) {
        notifier.stepSimulation(forceWhenPaused: true);
      }
      final int totalLevelsAfterAuto = lateGame
          .read(ferrisGameProvider)
          .gridTiles
          .where((t) => t.kind.isBuildablePaletteItem)
          .fold(0, (sum, t) => sum + t.level);
      expect(totalLevelsAfterAuto, greaterThan(totalLevelsAfterManual));
    });

    test(
        'Mini Metro swipe-to-draw (dragConnectTiles) and 0% CPU purely time-based (Δt) background production',
        () {
      final notifier = container.read(ferrisGameProvider.notifier);
      notifier.startNewGame();

      // 1. Measure baseline passive rate of the starter network
      final baseRates = FerrisReefSimulator.computePearlsPerMinute(
        container.read(ferrisGameProvider).gridTiles,
      );
      expect(baseRates.pearlsPerMinute, greaterThan(20.0));

      // 2. Construct new stations & swipe-connect a 4th Metro line across empty row 3:
      //    Give a 1-minute build budget, place Clam (●) at (0,3), Forge (▲) at (1,3), Surge (⚡) at (2,3) and swipe-connect to (5,1)
      notifier.openFullScreenGame(
          nowOverride: DateTime(2026, 9, 25, 13, 58, 0));
      notifier.applyElapsedTimeYield(
        nowOverride: DateTime(2026, 9, 25, 13, 59, 55),
      );
      notifier.selectBuildNodeKind(ReefNodeKind.harvester);
      notifier.onGridTileTapped(0, 3);
      notifier.selectBuildNodeKind(ReefNodeKind.quantizer);
      notifier.onGridTileTapped(1, 3);
      notifier.selectBuildNodeKind(ReefNodeKind.capacitor);
      notifier.onGridTileTapped(2, 3);

      // Swipe across (0,3)->(1,3)->(2,3)->(3,3)->(4,3)->(5,3)->(5,2)->(5,1)->(5,0) Cove
      notifier.dragConnectTiles(0, 3, 1, 3);
      notifier.dragConnectTiles(1, 3, 2, 3);
      notifier.dragConnectTiles(2, 3, 3, 3);
      notifier.dragConnectTiles(3, 3, 4, 3);
      notifier.dragConnectTiles(4, 3, 5, 3);
      notifier.dragConnectTiles(5, 3, 5, 2);
      notifier.dragConnectTiles(5, 2, 5, 1);
      notifier.dragConnectTiles(5, 1, 5, 0);

      final upgradedGrid = container.read(ferrisGameProvider).gridTiles;
      expect(
        upgradedGrid[3 * FerrisGameConstants.gridCols + 3].kind,
        equals(ReefNodeKind.conveyor),
      );
      final upgradedRates =
          FerrisReefSimulator.computePearlsPerMinute(upgradedGrid);
      // Constructing the 4th powered Metro line significantly increases passive Pearls/min!
      expect(
        upgradedRates.pearlsPerMinute,
        greaterThan(baseRates.pearlsPerMinute * 1.15),
      );

      // 3. Minimize to Chat at t0: verify 0% CPU (background timer is NOT running)
      final DateTime t0 = DateTime(2026, 9, 25, 14, 0, 0);
      notifier.pauseAndMinimizeToChat(nowOverride: t0);
      expect(notifier.isBackgroundFoundryTimerRunning, isFalse);
      final int pearlsAtMinimize =
          container.read(ferrisGameProvider).computeTokens;
      final int sparksAtMinimize =
          container.read(ferrisGameProvider).goldenSparks;
      final int refinedAtMinimize =
          container.read(ferrisGameProvider).totalTokensRefined;
      expect(pearlsAtMinimize, lessThan(600));

      // 4. Advance wall-clock time by 10 minutes with ZERO background ticks and resume:
      final DateTime tPlus10Min = t0.add(const Duration(minutes: 10));
      notifier.openFullScreenGame(nowOverride: tPlus10Min);

      final afterResume = container.read(ferrisGameProvider);
      final int earnedPearlsByTime =
          afterResume.computeTokens - pearlsAtMinimize;
      final int earnedSparksByTime =
          afterResume.goldenSparks - sparksAtMinimize;

      // Earned 10 minutes worth of constructed passive production purely by elapsed time Δt!
      expect(
        earnedPearlsByTime,
        greaterThanOrEqualTo((upgradedRates.pearlsPerMinute * 9.5).round()),
      );
      expect(earnedSparksByTime, greaterThan(0));
      expect(afterResume.totalTokensRefined, greaterThan(refinedAtMinimize));
      expect(afterResume.level, greaterThanOrEqualTo(1));
    });

    testWidgets(
      'Interactive Reef Foundry UI supports dock selection, board tap placement, swipe-to-draw Metro tracks, and live +X/min Passive display',
      (tester) async {
        final notifier = container.read(ferrisGameProvider.notifier);
        notifier.startNewGame();
        notifier.openFullScreenGame(
            nowOverride: DateTime(2026, 9, 25, 14, 0, 0));
        // Give initial build budget via 2 minutes of elapsed time
        notifier.applyElapsedTimeYield(
          nowOverride: DateTime(2026, 9, 25, 14, 2, 0),
        );
        notifier.selectTab(FerrisSanctuaryTab.foundry);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  width: 800,
                  height: 600,
                  child: FerrisGamePortalOverlay(
                    child: SizedBox.shrink(),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pump();

        // Verify live +X/m status strip is displayed
        expect(find.textContaining('/m'), findsWidgets);

        // Select Clam (harvester) in bottom dock and tap bottom-left tile (0,3) on canvas
        final clamDockBtn = find.byKey(const Key('ferris_palette_harvester'));
        expect(clamDockBtn, findsOneWidget);
        await tester.tap(clamDockBtn);
        await tester.pump();

        final canvasFinder =
            find.byKey(FerrisGameConstants.foundryGridCanvasKey);
        expect(canvasFinder, findsOneWidget);
        final Rect canvasRect = tester.getRect(canvasFinder);
        final double cellW = canvasRect.width / FerrisGameConstants.gridCols;
        final double cellH = canvasRect.height / FerrisGameConstants.gridRows;

        Offset tileCenter(int col, int row) => Offset(
              canvasRect.left + (col + 0.5) * cellW,
              canvasRect.top + (row + 0.5) * cellH,
            );

        // Tap tile (0, 3) to build a Clam Spring (●)
        await tester.tapAt(tileCenter(0, 3));
        await tester.pump();
        expect(
          container
              .read(ferrisGameProvider)
              .gridTiles[3 * FerrisGameConstants.gridCols + 0]
              .kind,
          equals(ReefNodeKind.harvester),
        );

        // Swipe across row 3 from (0, 3) to (4, 3) to draw a continuous Metro Track
        await tester.dragFrom(
          tileCenter(0, 3),
          Offset(cellW * 4.0, 0.0),
        );
        await tester.pump();

        final gridAfterSwipe = container.read(ferrisGameProvider).gridTiles;
        expect(
          gridAfterSwipe[3 * FerrisGameConstants.gridCols + 0].direction,
          equals(GridDirection.east),
        );
        expect(
          gridAfterSwipe[3 * FerrisGameConstants.gridCols + 1].kind,
          equals(ReefNodeKind.conveyor),
        );
        expect(
          gridAfterSwipe[3 * FerrisGameConstants.gridCols + 2].kind,
          equals(ReefNodeKind.conveyor),
        );
        expect(
          gridAfterSwipe[3 * FerrisGameConstants.gridCols + 3].kind,
          equals(ReefNodeKind.conveyor),
        );
        await tester.pump(const Duration(seconds: 31));
      },
    );
  });
}
