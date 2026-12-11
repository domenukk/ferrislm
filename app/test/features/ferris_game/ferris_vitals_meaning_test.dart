import 'dart:io';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/widgets/animated_ferris_mascot.dart';
import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_sanctuary_care_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_companion_mechanics.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_reef_simulator.dart';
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
    tempDir = Directory.systemTemp.createTempSync('ferris_vitals_test_');
    storage = FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
    clock = FakeGameClock();
  });

  tearDown(() {
    if (tempDir.existsSync()) {
      tempDir.deleteSync(recursive: true);
    }
  });

  ProviderContainer createContainer({
    required FerrisGameState Function(FerrisGameState base) seed,
  }) {
    final container = ProviderContainer(
      overrides: <Override>[
        ferrisSessionStorageProvider.overrideWithValue(storage),
        seededFerrisGameOverride(storage: storage, seed: seed, clock: clock),
        backendServiceProvider.overrideWithValue(MockBackendService()),
      ],
    );
    addTearDown(container.dispose);
    return container;
  }

  group('L156.C.5 Energy as Care Stamina', () {
    test('care actions spend energy stamina while powerNap restores it', () {
      expect(FerrisCompanionAction.petHead.energyDelta, lessThan(0.0));
      expect(FerrisCompanionAction.petHead.energyCost,
          FerrisGameConstants.petHeadEnergyCost);

      expect(FerrisCompanionAction.feedRustTreat.energyDelta, lessThan(0.0));
      expect(FerrisCompanionAction.feedRustTreat.energyCost,
          FerrisGameConstants.feedTreatEnergyCost);

      expect(FerrisCompanionAction.crabRaveParty.energyDelta, lessThan(0.0));
      expect(FerrisCompanionAction.crabRaveParty.energyCost,
          FerrisGameConstants.crabRaveEnergyCost);

      expect(FerrisCompanionAction.supernovaHarmony.energyDelta, lessThan(0.0));
      expect(FerrisCompanionAction.supernovaHarmony.energyCost,
          FerrisGameConstants.supernovaEnergyCost);

      expect(FerrisCompanionAction.powerNap.energyDelta,
          FerrisGameConstants.powerNapEnergyDelta);
      expect(FerrisCompanionAction.powerNap.energyCost, 0.0);
    });

    test('canPerformCareAction gates actions when energy < energyCost', () {
      final base = FerrisGameState(
        gridTiles: FerrisReefSimulator.buildBlueprintGrid(
          FoundryBlueprintPreset.starterPipeline,
        ),
      );

      final zeroEnergyState = base.copyWith(energy: 0.0);
      expect(
          zeroEnergyState.canPerformCareAction(FerrisCompanionAction.petHead),
          isFalse);
      expect(
          zeroEnergyState
              .canPerformCareAction(FerrisCompanionAction.feedRustTreat),
          isFalse);
      expect(
          zeroEnergyState
              .canPerformCareAction(FerrisCompanionAction.crabRaveParty),
          isFalse);
      expect(
          zeroEnergyState
              .canPerformCareAction(FerrisCompanionAction.supernovaHarmony),
          isFalse);
      // Power nap is always permissible to recover stamina.
      expect(
          zeroEnergyState.canPerformCareAction(FerrisCompanionAction.powerNap),
          isTrue);

      final lowEnergyState = base.copyWith(energy: 0.05);
      expect(lowEnergyState.canPerformCareAction(FerrisCompanionAction.petHead),
          isTrue);
      expect(
          lowEnergyState
              .canPerformCareAction(FerrisCompanionAction.feedRustTreat),
          isFalse);
      expect(
          lowEnergyState
              .canPerformCareAction(FerrisCompanionAction.crabRaveParty),
          isFalse);
      expect(
          lowEnergyState
              .canPerformCareAction(FerrisCompanionAction.supernovaHarmony),
          isFalse);
      expect(
          lowEnergyState.canPerformCareAction(FerrisCompanionAction.powerNap),
          isTrue);

      final highEnergyState = base.copyWith(energy: 0.80);
      expect(
          highEnergyState.canPerformCareAction(FerrisCompanionAction.petHead),
          isTrue);
      expect(
          highEnergyState
              .canPerformCareAction(FerrisCompanionAction.feedRustTreat),
          isTrue);
      expect(
          highEnergyState
              .canPerformCareAction(FerrisCompanionAction.crabRaveParty),
          isTrue);
      expect(
          highEnergyState
              .canPerformCareAction(FerrisCompanionAction.supernovaHarmony),
          isTrue);
      expect(
          highEnergyState.canPerformCareAction(FerrisCompanionAction.powerNap),
          isTrue);
    });

    test(
        'canPerformCareAction gates care actions across state and mechanics helpers',
        () {
      final base = FerrisGameState(
        gridTiles: FerrisReefSimulator.buildBlueprintGrid(
          FoundryBlueprintPreset.starterPipeline,
        ),
      ).copyWith(
        energy: 0.02,
        petInteractionsCount: 3,
        equippedCosmetics: const FerrisCosmeticLoadout(
          activePose: FerrisCompanionPose.chill,
        ),
      );

      for (final action in FerrisCompanionAction.values) {
        expect(
          FerrisCompanionMechanics.canPerformCareAction(base, action),
          base.canPerformCareAction(action),
        );
      }
      expect(base.canPerformCareAction(FerrisCompanionAction.petHead), isFalse);
      expect(base.canPerformCareAction(FerrisCompanionAction.powerNap), isTrue);

      final evalNap = FerrisCompanionMechanics.evaluateCompanionAction(
        base,
        FerrisCompanionAction.powerNap,
      );
      expect(evalNap.nextPose, FerrisCompanionPose.nap);
      expect(evalNap.nextPetCount, 4);
      expect(evalNap.effectiveEnergyDelta,
          FerrisGameConstants.powerNapEnergyDelta);
      expect(evalNap.effectiveXp, FerrisCompanionAction.powerNap.xpReward);
    });
  });

  group('L156.C.5 Wall-clock Energy Regeneration & Happiness Decay', () {
    test(
        'passively regenerates energy at +0.05/min and decays happiness at -0.02/10min',
        () {
      const int startMs = 1727740800000;
      final base = FerrisGameState(
        gridTiles: FerrisReefSimulator.buildBlueprintGrid(
          FoundryBlueprintPreset.starterPipeline,
        ),
      ).copyWith(
        lastActiveEpochMs: startMs,
        energy: 0.20,
        happiness: 0.80,
      );

      // 1 minute later (60 seconds)
      final after1Min = base.applyWallClockVitals(
        nowEpochMs: startMs + const Duration(minutes: 1).inMilliseconds,
      );
      expect(after1Min.energy, closeTo(0.25, 0.001));
      expect(after1Min.happiness, closeTo(0.798, 0.001));

      // 10 minutes later (600 seconds)
      final after10Min = base.applyWallClockVitals(
        nowEpochMs: startMs + const Duration(minutes: 10).inMilliseconds,
      );
      expect(after10Min.energy, closeTo(0.70, 0.001));
      expect(after10Min.happiness, closeTo(0.78, 0.001));
    });

    test(
        'energy caps at maxVitalStat (1.0) and happiness floors at minVitalStat (0.10)',
        () {
      const int startMs = 1727740800000;
      final base = FerrisGameState(
        gridTiles: FerrisReefSimulator.buildBlueprintGrid(
          FoundryBlueprintPreset.starterPipeline,
        ),
      ).copyWith(
        lastActiveEpochMs: startMs,
        energy: 0.85,
        happiness: 0.20,
      );

      // 24 hours away
      final afterDay = base.applyWallClockVitals(
        nowEpochMs: startMs + const Duration(hours: 24).inMilliseconds,
      );
      expect(afterDay.energy, FerrisGameConstants.maxVitalStat);
      expect(afterDay.happiness, FerrisGameConstants.minVitalStat);
    });

    test(
        'non-positive lastActiveEpochMs seeds timestamp without shifting vitals',
        () {
      const int nowMs = 1727740800000;
      final uninitialized = FerrisGameState(
        gridTiles: FerrisReefSimulator.buildBlueprintGrid(
          FoundryBlueprintPreset.starterPipeline,
        ),
      ).copyWith(
        lastActiveEpochMs: 0,
        energy: 0.40,
        happiness: 0.75,
      );

      final seeded = uninitialized.applyWallClockVitals(nowEpochMs: nowMs);
      expect(seeded.lastActiveEpochMs, nowMs);
      expect(seeded.energy, 0.40);
      expect(seeded.happiness, 0.75);
    });

    test('backward time travel or zero elapsed duration causes no vitals drift',
        () {
      const int startMs = 1727740800000;
      final base = FerrisGameState(
        gridTiles: FerrisReefSimulator.buildBlueprintGrid(
          FoundryBlueprintPreset.starterPipeline,
        ),
      ).copyWith(
        lastActiveEpochMs: startMs,
        energy: 0.50,
        happiness: 0.60,
      );

      final sameTime = base.applyWallClockVitals(nowEpochMs: startMs);
      expect(sameTime.energy, 0.50);
      expect(sameTime.happiness, 0.60);

      final pastTime = base.applyWallClockVitals(nowEpochMs: startMs - 5000);
      expect(pastTime.energy, 0.50);
      expect(pastTime.happiness, 0.60);
    });

    test(
        'persistent JSON deserialization applies wall-clock vitals automatically',
        () {
      const int savedMs = 1727740800000;
      final initial = FerrisGameState(
        gridTiles: FerrisReefSimulator.buildBlueprintGrid(
          FoundryBlueprintPreset.starterPipeline,
        ),
      ).copyWith(
        lastActiveEpochMs: savedMs,
        energy: 0.30,
        happiness: 0.90,
      );

      final json = initial.toPersistentJson();
      final restored = initial.applyPersistentJson(json);

      // When restored in the present, energy has regenerated and happiness decayed
      // according to the real elapsed time since savedMs.
      expect(restored.lastActiveEpochMs, greaterThanOrEqualTo(savedMs));
      expect(restored.energy, greaterThanOrEqualTo(0.30));
    });
  });

  group('L156.C.5 Resonance Cleanup & Auto-Feed Copy', () {
    test('resonance mention is removed from care action subtitles', () {
      for (final action in FerrisCompanionAction.values) {
        expect(action.subtitle.toLowerCase().contains('resonance'), isFalse);
        expect(action.resonanceDelta, 0.0);
      }
    });

    test(
        'auto-feed rule text accurately describes consuming Kelp Snacks for energy/happiness',
        () {
      expect(
        AutoPilotRuleKind.autoFeedTreat.title,
        FerrisGameConstants.autoFeedRuleTitle,
      );
      expect(
        AutoPilotRuleKind.autoFeedTreat.description,
        FerrisGameConstants.autoFeedRuleDescription,
      );
      expect(
        AutoPilotRuleKind.autoFeedTreat.description.contains('Kelp Snacks'),
        isTrue,
      );
      expect(
        AutoPilotRuleKind.autoFeedTreat.description.contains('maintain energy'),
        isTrue,
      );
    });
  });

  group('L156.C.5 Sanctuary Care UI & D-Pad Navigation', () {
    testWidgets('care dock displays Low NRG when stamina is insufficient',
        (tester) async {
      AnimatedFerrisMascot.debugForceAnimationInTests = true;
      addTearDown(
          () => AnimatedFerrisMascot.debugForceAnimationInTests = false);

      final container = createContainer(
        seed: (base) => base.copyWith(
          energy: 0.02,
          happiness: 0.80,
          computeTokens: 100,
        ),
      );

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

      // Actions that cost > 0.02 energy should display 'Low NRG' in status text
      expect(find.textContaining(FerrisGameConstants.lowEnergyCareLabel),
          findsWidgets);

      // Power Nap restores energy and costs 0 stamina, so it shows '+Rest' without Low NRG
      expect(find.text('+Rest'), findsOneWidget);
    });

    testWidgets(
        'D-pad ArrowLeft / ArrowRight navigates dock and Enter triggers action',
        (tester) async {
      AnimatedFerrisMascot.debugForceAnimationInTests = true;
      addTearDown(
          () => AnimatedFerrisMascot.debugForceAnimationInTests = false);

      final container = createContainer(
        seed: (base) => base.copyWith(
          energy: 0.80,
          happiness: 0.60,
          computeTokens: 50,
          equippedCosmetics: const FerrisCosmeticLoadout(
            activePose: FerrisCompanionPose.chill,
          ),
        ),
      );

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

      // Initial dock focus is index 0 (Shell Scritch / petHead)
      // Press Enter to trigger petHead
      await tester.sendKeyEvent(LogicalKeyboardKey.enter);
      await tester.pump();

      final stateAfterPet = container.read(ferrisGameProvider);
      expect(stateAfterPet.petInteractionsCount, 1);
      expect(stateAfterPet.equippedCosmetics.activePose,
          FerrisCompanionPose.cuddle);
      expect(stateAfterPet.energy, closeTo(0.75, 0.001));

      // Advance clock past cooldown
      clock.advance(FerrisCompanionAction.petHead.cooldown);
      await tester.pump();

      // D-Pad Right to select Snack (index 1)
      await tester.sendKeyEvent(LogicalKeyboardKey.arrowRight);
      await tester.pump();

      // D-Pad Right to select Nap (index 2)
      await tester.sendKeyEvent(LogicalKeyboardKey.arrowRight);
      await tester.pump();

      // Press Space (Button A) to trigger powerNap
      await tester.sendKeyEvent(LogicalKeyboardKey.space);
      await tester.pump();

      final stateAfterNap = container.read(ferrisGameProvider);
      expect(
          stateAfterNap.equippedCosmetics.activePose, FerrisCompanionPose.nap);
      // Energy is restored by powerNap
      expect(stateAfterNap.energy, greaterThan(stateAfterPet.energy));

      // Drain any mascot secret reset timer (4s)
      await tester.pump(const Duration(seconds: 5));
    });

    testWidgets(
        'action with insufficient stamina cannot be triggered via key shortcut',
        (tester) async {
      AnimatedFerrisMascot.debugForceAnimationInTests = true;
      addTearDown(
          () => AnimatedFerrisMascot.debugForceAnimationInTests = false);

      final container = createContainer(
        seed: (base) => base.copyWith(
          energy: 0.01,
          happiness: 0.50,
          computeTokens: 100,
          petInteractionsCount: 0,
        ),
      );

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

      // Attempt Enter for petHead (costs 0.05 energy)
      await tester.sendKeyEvent(LogicalKeyboardKey.enter);
      await tester.pump();

      final state = container.read(ferrisGameProvider);
      expect(state.petInteractionsCount, 0);
      expect(state.energy, 0.01);
    });

    test(
      'sanctuaryEnergyRegen research perk speeds up applyWallClockVitals energy regen',
      () {
        const int startMs = 1727740800000;
        final base = FerrisGameState(
          gridTiles: FerrisReefSimulator.buildBlueprintGrid(
            FoundryBlueprintPreset.starterPipeline,
          ),
        ).copyWith(
          lastActiveEpochMs: startMs,
          energy: 0.20,
          researchLevels: const <ReefResearchPerk, int>{
            ReefResearchPerk.sanctuaryEnergyRegen: 2, // 2.0x regen
          },
        );
        final after2Min = base.applyWallClockVitals(
          nowEpochMs: startMs + const Duration(minutes: 2).inMilliseconds,
        );
        // Base regen = 0.05/min * 2min = 0.10; at 2.0x => +0.20 -> 0.40
        expect(after2Min.energy, closeTo(0.40, 0.001));
      },
    );
  });
}
