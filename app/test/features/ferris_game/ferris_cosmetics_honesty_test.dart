import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/models/ferris_mood.dart';
import 'package:ferrislm_app/src/core/widgets/ferris_mascot_painter.dart';
import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_sanctuary_care_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_wardrobe_sessions_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_companion_mechanics.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_reef_simulator.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'ferris_game_test_harness.dart';

void main() {
  late Directory tempDir;
  late FerrisSessionStorage storage;

  setUp(() {
    tempDir =
        Directory.systemTemp.createTempSync('ferris_cosmetics_honesty_test_');
    storage = FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
  });

  tearDown(() {
    if (tempDir.existsSync()) {
      tempDir.deleteSync(recursive: true);
    }
  });

  group('L156.C.4: Cosmetics are purely cosmetic (stat neutrality)', () {
    test(
        'effectiveFoundryMultiplier is 1.0 regardless of equipped cosmetic loadout',
        () {
      final container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            seed: (base) => base.copyWith(
              happiness: 0.50,
              overclockTicksRemaining: 0,
            ),
          ),
        ],
      );
      addTearDown(container.dispose);

      final state = container.read(ferrisGameProvider);
      expect(state.effectiveFoundryMultiplier, equals(1.0));

      const hatsToTest = <FerrisHatVariant>[
        FerrisHatVariant.none,
        FerrisHatVariant.rustCrown,
        FerrisHatVariant.wizardHat,
        FerrisHatVariant.cyberVisor,
        FerrisHatVariant.chefToque,
        FerrisHatVariant.captainCap,
        FerrisHatVariant.propellerBeanie,
      ];
      const hairToTest = <FerrisHairVariant>[
        FerrisHairVariant.none,
        FerrisHairVariant.goldenSpikes,
        FerrisHairVariant.cosmicCurls,
        FerrisHairVariant.cyberMohawk,
        FerrisHairVariant.royalLocks,
      ];
      const accToTest = <FerrisAccessoryVariant>[
        FerrisAccessoryVariant.none,
        FerrisAccessoryVariant.pixelShades,
        FerrisAccessoryVariant.silkBowtie,
        FerrisAccessoryVariant.sirMonocle,
        FerrisAccessoryVariant.tensorWings,
      ];
      const shellToTest = <FerrisShellColorVariant>[
        FerrisShellColorVariant.classicRust,
        FerrisShellColorVariant.sakuraCoral,
        FerrisShellColorVariant.lagoonCyan,
        FerrisShellColorVariant.goldenKing,
      ];

      for (final hat in hatsToTest) {
        expect(hat.pearlValueMultiplier, equals(1.0));
        expect(hat.streamSpeedBonus, equals(0.0));
      }
      for (final hair in hairToTest) {
        expect(hair.pearlValueMultiplier, equals(1.0));
        expect(hair.streamSpeedBonus, equals(0.0));
      }
      for (final acc in accToTest) {
        expect(acc.pearlValueMultiplier, equals(1.0));
        expect(acc.streamSpeedBonus, equals(0.0));
      }

      for (int i = 0; i < hatsToTest.length; i++) {
        final loadout = FerrisCosmeticLoadout(
          hat: hatsToTest[i],
          hair: hairToTest[i % hairToTest.length],
          accessory: accToTest[i % accToTest.length],
          shellColor: shellToTest[i % shellToTest.length],
        );
        final configured = state.copyWith(equippedCosmetics: loadout);
        expect(
          configured.effectiveFoundryMultiplier,
          equals(1.0),
          reason:
              'Loadout with ${hatsToTest[i].displayName} must not multiply yield',
        );
      }
    });

    test(
        'Happy production and capacitor overclock multiply independently of cosmetics',
        () {
      final container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            seed: (base) => base.copyWith(
              happiness: FerrisGameConstants.happyMultiplierThreshold + 0.1,
              overclockTicksRemaining: 10,
              equippedCosmetics: const FerrisCosmeticLoadout(
                hat: FerrisHatVariant.rustCrown,
                hair: FerrisHairVariant.royalLocks,
                accessory: FerrisAccessoryVariant.tensorWings,
                shellColor: FerrisShellColorVariant.goldenKing,
              ),
            ),
          ),
        ],
      );
      addTearDown(container.dispose);

      final state = container.read(ferrisGameProvider);
      expect(
        state.effectiveFoundryMultiplier,
        equals(
          FerrisGameConstants.happyProductionMultiplier *
              FerrisGameConstants.capacitorOverclockMultiplier,
        ),
      );
    });
  });

  group('L156.C.4: 50-Shell bypass applies to level-gated items only', () {
    test('Level-gated hats, hair, and gear spend 50 Shells when under-leveled',
        () {
      final container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            seed: (base) => base.copyWith(
              level: 1,
              computeTokens: 110,
              unlockedHats: const <FerrisHatVariant>{FerrisHatVariant.none},
              unlockedHair: const <FerrisHairVariant>{FerrisHairVariant.none},
              unlockedAccessories: const <FerrisAccessoryVariant>{
                FerrisAccessoryVariant.none,
              },
            ),
          ),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);

      // 1. Hat bypass: rustCrown requires Lv.2, current Lv.1 -> spends 50 Shells
      notifier.selectOrUnlockHat(FerrisHatVariant.rustCrown);
      var state = container.read(ferrisGameProvider);
      expect(state.computeTokens, equals(60));
      expect(state.unlockedHats.contains(FerrisHatVariant.rustCrown), isTrue);
      expect(state.equippedCosmetics.hat, equals(FerrisHatVariant.rustCrown));

      // 2. Hair bypass: cosmicCurls requires Lv.3, current Lv.1 -> spends 50 Shells
      notifier.selectOrUnlockHair(FerrisHairVariant.cosmicCurls);
      state = container.read(ferrisGameProvider);
      expect(state.computeTokens, equals(10));
      expect(
          state.unlockedHair.contains(FerrisHairVariant.cosmicCurls), isTrue);
      expect(
          state.equippedCosmetics.hair, equals(FerrisHairVariant.cosmicCurls));

      // 3. Insufficient Shells: tensorWings requires Lv.5, costs 50, but user only has 10
      notifier.selectOrUnlockAccessory(FerrisAccessoryVariant.tensorWings);
      state = container.read(ferrisGameProvider);
      expect(state.computeTokens, equals(10)); // unchanged
      expect(
        state.unlockedAccessories.contains(FerrisAccessoryVariant.tensorWings),
        isFalse,
      );
      expect(
        state.equippedCosmetics.accessory,
        equals(FerrisAccessoryVariant.classicChain),
      );
    });

    test('50-Shell bypass is rejected for achievement-gated shell tints', () {
      final container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            seed: (base) => base.copyWith(
              level: 1,
              computeTokens: 200,
              petInteractionsCount: 0,
              unlockedShellColors: const <FerrisShellColorVariant>{
                FerrisShellColorVariant.classicRust,
              },
            ),
          ),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);

      // sakuraCoral requires 3 pet care interactions; user has 0 and level 1.
      // 50-Shell bypass must NOT apply to achievement-gated shells.
      notifier.selectOrUnlockShellColor(FerrisShellColorVariant.sakuraCoral);
      var state = container.read(ferrisGameProvider);
      expect(state.computeTokens, equals(200)); // Zero shells charged!
      expect(
        state.unlockedShellColors.contains(FerrisShellColorVariant.sakuraCoral),
        isFalse,
      );
      expect(
        state.equippedCosmetics.shellColor,
        equals(FerrisShellColorVariant.classicRust),
      );

      // Now test with the required pet interactions threshold met (achievement earned)
      final achievedContainer = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            seed: (base) => base.copyWith(
              level: 1,
              computeTokens: 200,
              petInteractionsCount: 3,
              unlockedShellColors: const <FerrisShellColorVariant>{
                FerrisShellColorVariant.classicRust,
              },
            ),
          ),
        ],
      );
      addTearDown(achievedContainer.dispose);

      final achievedNotifier =
          achievedContainer.read(ferrisGameProvider.notifier);

      // Now selecting sakuraCoral succeeds for FREE (0 Shells charged)
      achievedNotifier
          .selectOrUnlockShellColor(FerrisShellColorVariant.sakuraCoral);
      state = achievedContainer.read(ferrisGameProvider);
      expect(state.computeTokens, equals(200));
      expect(
        state.unlockedShellColors.contains(FerrisShellColorVariant.sakuraCoral),
        isTrue,
      );
      expect(
        state.equippedCosmetics.shellColor,
        equals(FerrisShellColorVariant.sakuraCoral),
      );
    });
  });

  group('L156.C.4: Already unlocked items equip without charging Shells', () {
    test('Unlocked items from level table equip with zero token cost', () {
      final container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            seed: (base) => base.copyWith(
              level: 5,
              computeTokens: 80,
              unlockedHats: const <FerrisHatVariant>{FerrisHatVariant.none},
              unlockedHair: const <FerrisHairVariant>{FerrisHairVariant.none},
              unlockedAccessories: const <FerrisAccessoryVariant>{
                FerrisAccessoryVariant.none,
              },
            ),
          ),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);

      // Level 5 equips Lv.2 crown, Lv.3 curls, Lv.4 monocle, Lv.5 toque for 0 shells
      notifier.selectOrUnlockHat(FerrisHatVariant.rustCrown);
      notifier.selectOrUnlockHair(FerrisHairVariant.cosmicCurls);
      notifier.selectOrUnlockAccessory(FerrisAccessoryVariant.sirMonocle);
      notifier.selectOrUnlockHat(FerrisHatVariant.chefToque);

      final state = container.read(ferrisGameProvider);
      expect(state.computeTokens, equals(80)); // 0 Shells deducted
      expect(state.equippedCosmetics.hat, equals(FerrisHatVariant.chefToque));
      expect(
          state.equippedCosmetics.hair, equals(FerrisHairVariant.cosmicCurls));
      expect(
        state.equippedCosmetics.accessory,
        equals(FerrisAccessoryVariant.sirMonocle),
      );
    });

    test('Previously purchased or unlocked item equips for 0 Shells at level 1',
        () {
      final container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            seed: (base) => base.copyWith(
              level: 1,
              computeTokens: 60,
              unlockedHats: const <FerrisHatVariant>{
                FerrisHatVariant.none,
                FerrisHatVariant.propellerBeanie,
              },
            ),
          ),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);

      notifier.selectOrUnlockHat(FerrisHatVariant.propellerBeanie);
      final state = container.read(ferrisGameProvider);
      expect(state.computeTokens, equals(60));
      expect(
        state.equippedCosmetics.hat,
        equals(FerrisHatVariant.propellerBeanie),
      );
    });
  });

  group('L156.C.4: Wardrobe UI and provider agree on unlock state', () {
    testWidgets(
        'Wardrobe UI does not show "Tap to equip" for care points on level-gated hats/hair',
        (tester) async {
      final container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            seed: (base) => base.copyWith(
              level: 1,
              computeTokens: 0,
              petInteractionsCount: 10,
              unlockedHats: const <FerrisHatVariant>{FerrisHatVariant.none},
              unlockedHair: const <FerrisHairVariant>{FerrisHairVariant.none},
              unlockedAccessories: const <FerrisAccessoryVariant>{
                FerrisAccessoryVariant.none,
              },
              unlockedShellColors: const <FerrisShellColorVariant>{
                FerrisShellColorVariant.classicRust,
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
              body: FerrisWardrobeView(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Hat rustCrown (Lv.2) is level-gated: despite 10 care points, it MUST be locked
      final rustCrownCard = find.byKey(
        const Key('ferris_cosmetic_hat_rust_crown'),
      );
      expect(rustCrownCard, findsOneWidget);

      final Tooltip hatTooltip = tester.widget(
        find.ancestor(
          of: rustCrownCard,
          matching: find.byType(Tooltip),
        ),
      );
      expect(
        hatTooltip.message,
        contains('Locked — reach Lv.2 or spend 50 Shells'),
      );
      expect(hatTooltip.message, isNot(contains('Tap to equip')));

      // Tapping locked hat when tokens == 0 does nothing in provider
      await tester.tap(rustCrownCard);
      await tester.pumpAndSettle();
      expect(
        container.read(ferrisGameProvider).equippedCosmetics.hat,
        equals(FerrisHatVariant.none),
      );

      // Shell sakuraCoral requires 3 care points: with 10 care points, it IS unlocked!
      final sakuraCoralCard = find.byKey(
        const Key('ferris_cosmetic_color_sakura_coral'),
      );
      expect(sakuraCoralCard, findsOneWidget);

      final Tooltip shellTooltip = tester.widget(
        find.ancestor(
          of: sakuraCoralCard,
          matching: find.byType(Tooltip),
        ),
      );
      expect(shellTooltip.message, contains('Tap to equip'));

      // Tapping unlocked shell equips it without charging Shells
      await tester.tap(sakuraCoralCard);
      await tester.pump(const Duration(seconds: 4));
      expect(
        container.read(ferrisGameProvider).equippedCosmetics.shellColor,
        equals(FerrisShellColorVariant.sakuraCoral),
      );
    });

    testWidgets(
        'Wardrobe UI and provider agree on 50-Shell bypass purchase and equip',
        (tester) async {
      final container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            seed: (base) => base.copyWith(
              level: 1,
              computeTokens: 50,
              petInteractionsCount: 0,
              unlockedHats: const <FerrisHatVariant>{FerrisHatVariant.none},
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
              body: FerrisWardrobeView(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final rustCrownCard = find.byKey(
        const Key('ferris_cosmetic_hat_rust_crown'),
      );
      expect(rustCrownCard, findsOneWidget);

      // User has 50 Shells, taps locked Lv.2 hat -> spends 50 Shells and equips it
      await tester.tap(rustCrownCard);
      await tester.pump(const Duration(seconds: 4));

      final state = container.read(ferrisGameProvider);
      expect(state.computeTokens, equals(0));
      expect(state.equippedCosmetics.hat, equals(FerrisHatVariant.rustCrown));
      expect(state.unlockedHats.contains(FerrisHatVariant.rustCrown), isTrue);

      // Now tooltip should update to Equipped
      final Tooltip updatedTooltip = tester.widget(
        find.ancestor(
          of: rustCrownCard,
          matching: find.byType(Tooltip),
        ),
      );
      expect(updatedTooltip.message, contains('Equipped'));
    });
  });

  group('L156.C.4: Companion care and arcade paddle stat neutrality', () {
    test(
        'Companion care deltas are 100% stat-neutral across all cosmetic loadouts',
        () {
      final baseState = FerrisGameState(
        gridTiles: const <ReefTile>[],
      ).copyWith(
        equippedCosmetics: const FerrisCosmeticLoadout(),
        overclockTicksRemaining: 0,
      );

      final chefState = baseState.copyWith(
        equippedCosmetics: const FerrisCosmeticLoadout(
          hat: FerrisHatVariant.chefToque,
        ),
      );
      final captainState = baseState.copyWith(
        equippedCosmetics: const FerrisCosmeticLoadout(
          hat: FerrisHatVariant.captainCap,
        ),
      );
      final spikesState = baseState.copyWith(
        equippedCosmetics: const FerrisCosmeticLoadout(
          hair: FerrisHairVariant.goldenSpikes,
        ),
      );
      final curlsState = baseState.copyWith(
        equippedCosmetics: const FerrisCosmeticLoadout(
          hair: FerrisHairVariant.cosmicCurls,
        ),
      );

      for (final action in FerrisCompanionAction.values) {
        final baseEval = FerrisCompanionMechanics.evaluateCompanionAction(
          baseState,
          action,
        );
        final chefEval = FerrisCompanionMechanics.evaluateCompanionAction(
          chefState,
          action,
        );
        final captainEval = FerrisCompanionMechanics.evaluateCompanionAction(
          captainState,
          action,
        );
        final spikesEval = FerrisCompanionMechanics.evaluateCompanionAction(
          spikesState,
          action,
        );
        final curlsEval = FerrisCompanionMechanics.evaluateCompanionAction(
          curlsState,
          action,
        );

        // Chef Toque must not double snack energy
        expect(chefEval.effectiveEnergyDelta, equals(action.energyDelta));
        expect(
          chefEval.effectiveEnergyDelta,
          equals(baseEval.effectiveEnergyDelta),
        );

        // Golden Spikes must not boost interaction happiness
        expect(
          spikesEval.effectiveHappinessDelta,
          equals(action.happinessDelta),
        );
        expect(
          spikesEval.effectiveHappinessDelta,
          equals(baseEval.effectiveHappinessDelta),
        );

        // Cosmic Curls must not boost interaction XP
        expect(curlsEval.effectiveXp, equals(action.xpReward));
        expect(curlsEval.effectiveXp, equals(baseEval.effectiveXp));

        // Captain Cap must not surge supernova overclock ticks
        final expectedOverclock =
            action == FerrisCompanionAction.supernovaHarmony
                ? FerrisGameConstants.supernovaOverclockTicks
                : 0;
        expect(captainEval.nextOverclockTicks, equals(expectedOverclock));
        expect(
          captainEval.nextOverclockTicks,
          equals(baseEval.nextOverclockTicks),
        );
      }
    });

    test(
        'Arcade Catcher catch radius and paddle width remain identical with and without propellerBeanie',
        () {
      // Item positioned outside base radius (1.15x), which would have been caught with +30% beanie
      const testItemOutside = FallingArcadeItem(
        id: 1,
        x: FerrisGameConstants.catcherInitialX +
            FerrisGameConstants.catcherCatchRadius * 1.15,
        y: 0.85,
        vy: 0.02,
        kind: FallingOrbKind.attentionOrb,
      );

      final resultNoneOutside = FerrisReefSimulator.stepTokenCatcher(
        currentItems: const <FallingArcadeItem>[testItemOutside],
        catcherX: FerrisGameConstants.catcherInitialX,
        tick: 1,
        nextItemId: 2,
        equippedHat: FerrisHatVariant.none,
      );
      final resultBeanieOutside = FerrisReefSimulator.stepTokenCatcher(
        currentItems: const <FallingArcadeItem>[testItemOutside],
        catcherX: FerrisGameConstants.catcherInitialX,
        tick: 1,
        nextItemId: 2,
        equippedHat: FerrisHatVariant.propellerBeanie,
      );

      expect(resultNoneOutside.caughtCount, equals(0));
      expect(resultBeanieOutside.caughtCount, equals(0));
      expect(
        resultBeanieOutside.scoreDelta,
        equals(resultNoneOutside.scoreDelta),
      );

      // Item positioned inside base radius (0.80x), caught identically
      const testItemInside = FallingArcadeItem(
        id: 3,
        x: FerrisGameConstants.catcherInitialX +
            FerrisGameConstants.catcherCatchRadius * 0.80,
        y: 0.85,
        vy: 0.02,
        kind: FallingOrbKind.attentionOrb,
      );

      final resultNoneInside = FerrisReefSimulator.stepTokenCatcher(
        currentItems: const <FallingArcadeItem>[testItemInside],
        catcherX: FerrisGameConstants.catcherInitialX,
        tick: 1,
        nextItemId: 4,
        equippedHat: FerrisHatVariant.none,
      );
      final resultBeanieInside = FerrisReefSimulator.stepTokenCatcher(
        currentItems: const <FallingArcadeItem>[testItemInside],
        catcherX: FerrisGameConstants.catcherInitialX,
        tick: 1,
        nextItemId: 4,
        equippedHat: FerrisHatVariant.propellerBeanie,
      );

      expect(resultNoneInside.caughtCount, equals(1));
      expect(resultBeanieInside.caughtCount, equals(1));
      expect(
        resultBeanieInside.scoreDelta,
        equals(resultNoneInside.scoreDelta),
      );
      expect(
        resultBeanieInside.scoreDelta,
        equals(FallingOrbKind.attentionOrb.tokenReward),
      );
    });
  });

  group('Tamagotchi Sanctuary, Unclipped Previews, Nothing Reset & No Dancing',
      () {
    test(
        'Default FerrisCosmeticLoadout has Classic Chain and Sanctuary is default tab',
        () {
      const loadout = FerrisCosmeticLoadout();
      expect(loadout.hat, equals(FerrisHatVariant.none));
      expect(loadout.hair, equals(FerrisHairVariant.none));
      expect(loadout.accessory, equals(FerrisAccessoryVariant.classicChain));
      expect(
        FerrisAccessoryVariant.classicChain.displayName,
        equals('Classic Reef Chain'),
      );
      expect(
        FerrisSanctuaryTab.fromWireName(null),
        equals(FerrisSanctuaryTab.sanctuary),
      );

      final container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
        ],
      );
      addTearDown(container.dispose);

      expect(
        container.read(ferrisGameProvider).activeTab,
        equals(FerrisSanctuaryTab.sanctuary),
      );
    });

    test(
        'FerrisCompanionPose.still (No Dancing) eliminates all scuttle, bounce, and tilt',
        () {
      for (final double rad in <double>[0.0, 0.8, 1.7, 3.14, 5.2]) {
        final offset = FerrisPoseKinematics.computeBodyOffset(
          pose: FerrisCompanionPose.still,
          rad: rad,
          mood: FerrisMood.typing,
          secretMode: FerrisSecretMode.crabRave,
          physics: null,
        );
        expect(offset.scuttleX, equals(0.0));
        expect(offset.bounceY, equals(0.0));
        expect(
          FerrisPoseKinematics.computeBodyTilt(
            pose: FerrisCompanionPose.still,
            rad: rad,
          ),
          equals(0.0),
        );
        expect(
          FerrisPoseKinematics.isRaveActive(
            pose: FerrisCompanionPose.still,
            secretMode: FerrisSecretMode.crabRave,
          ),
          isFalse,
        );
      }
    });

    test(
        'resetCosmeticsToNothing and toggleNoDancing update equippedCosmetics cleanly',
        () {
      final container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            seed: (base) => base.copyWith(
              level: 10,
              equippedCosmetics: const FerrisCosmeticLoadout(
                hat: FerrisHatVariant.rustCrown,
                hair: FerrisHairVariant.goldenSpikes,
                accessory: FerrisAccessoryVariant.pixelShades,
                shellColor: FerrisShellColorVariant.goldenKing,
              ),
            ),
          ),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);
      notifier.toggleNoDancing();
      expect(
        container.read(ferrisGameProvider).equippedCosmetics.activePose,
        equals(FerrisCompanionPose.still),
      );

      notifier.resetCosmeticsToNothing();
      final afterReset = container.read(ferrisGameProvider).equippedCosmetics;
      expect(afterReset.hat, equals(FerrisHatVariant.none));
      expect(afterReset.hair, equals(FerrisHairVariant.none));
      expect(afterReset.accessory, equals(FerrisAccessoryVariant.none));
      expect(
        afterReset.shellColor,
        equals(FerrisShellColorVariant.classicRust),
      );
      // Preserves No Dancing preference when resetting gear to Nothing
      expect(afterReset.activePose, equals(FerrisCompanionPose.still));

      notifier.toggleNoDancing();
      expect(
        container.read(ferrisGameProvider).equippedCosmetics.activePose,
        equals(FerrisCompanionPose.chill),
      );
    });

    testWidgets(
        'Wardrobe HeroPedestal and CosmeticCards are unclipped and support Nothing + No Dancing + tap-to-unequip',
        (tester) async {
      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            seededFerrisGameOverride(
              storage: storage,
              seed: (base) => base.copyWith(
                level: 10,
                computeTokens: 200,
                equippedCosmetics: const FerrisCosmeticLoadout(
                  hat: FerrisHatVariant.rustCrown,
                  hair: FerrisHairVariant.goldenSpikes,
                  accessory: FerrisAccessoryVariant.pixelShades,
                  shellColor: FerrisShellColorVariant.lagoonCyan,
                ),
              ),
            ),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 900,
                height: 800,
                child: FerrisWardrobeView(),
              ),
            ),
          ),
        ),
      );
      await tester.pump();

      final heroContainer = tester.widget<Container>(
        find.byKey(FerrisWardrobeConstants.heroPedestalKey),
      );
      expect(heroContainer.clipBehavior, equals(Clip.none));
      final BoxDecoration heroDecoration =
          heroContainer.decoration! as BoxDecoration;
      expect(heroDecoration.shape, isNot(equals(BoxShape.circle)));

      final Element element = tester.element(find.byType(FerrisWardrobeView));
      final ProviderContainer container = ProviderScope.containerOf(element);

      // Tap already-equipped hat card to toggle it back to none
      final crownCard = find.byKey(
        Key(
          '${FerrisWardrobeConstants.hatKeyPrefix}${FerrisHatVariant.rustCrown.wireName}',
        ),
      );
      await tester.ensureVisible(crownCard);
      await tester.tap(crownCard);
      await tester.pump();
      expect(
        container.read(ferrisGameProvider).equippedCosmetics.hat,
        equals(FerrisHatVariant.none),
      );

      // Tap Nothing button to clear all remaining items & tint
      await tester
          .tap(find.byKey(FerrisWardrobeConstants.resetNothingButtonKey));
      await tester.pump();
      final cleared = container.read(ferrisGameProvider).equippedCosmetics;
      expect(cleared.hat, equals(FerrisHatVariant.none));
      expect(cleared.hair, equals(FerrisHairVariant.none));
      expect(cleared.accessory, equals(FerrisAccessoryVariant.none));
      expect(cleared.shellColor, equals(FerrisShellColorVariant.classicRust));

      // Tap No Dancing button in Wardrobe
      await tester.tap(find.byKey(FerrisWardrobeConstants.noDancingButtonKey));
      await tester.pump();
      expect(
        container.read(ferrisGameProvider).equippedCosmetics.activePose,
        equals(FerrisCompanionPose.still),
      );
    });

    testWidgets(
        'Sanctuary Care View exposes No Dancing toggle and paints Snack Feast pose across phases cleanly',
        (tester) async {
      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 800,
                height: 700,
                child: FerrisSanctuaryCareView(),
              ),
            ),
          ),
        ),
      );
      await tester.pump();

      final Element element =
          tester.element(find.byType(FerrisSanctuaryCareView));
      final ProviderContainer container = ProviderScope.containerOf(element);

      final noDancingBtn = find.byKey(
        const Key(FerrisSanctuaryCareConstants.noDancingToggleKey),
      );
      expect(noDancingBtn, findsOneWidget);
      await tester.tap(noDancingBtn);
      await tester.pump();
      expect(
        container.read(ferrisGameProvider).equippedCosmetics.activePose,
        equals(FerrisCompanionPose.still),
      );

      // Verify FerrisMascotPainter and SanctuaryHaloStagePainter paint feast & still poses without error
      for (final pose in <FerrisCompanionPose>[
        FerrisCompanionPose.still,
        FerrisCompanionPose.feast,
        FerrisCompanionPose.cuddle,
        FerrisCompanionPose.nap,
      ]) {
        for (final double phase in <double>[0.0, 0.25, 0.55, 0.85]) {
          final recorder = ui.PictureRecorder();
          final canvas = Canvas(recorder);
          FerrisMascotPainter(
            phase: phase,
            mood: FerrisMood.typing,
            keystrokeCounter: 0,
            chainPlayCombo: 0,
            cosmetics: FerrisCosmeticLoadout(activePose: pose),
          ).paint(canvas, const Size(200, 200));
          SanctuaryHaloStagePainter(
            happiness: 0.9,
            energy: 0.9,
            levelProgress: 0.5,
            activePose: pose,
            phase: phase * 6.28,
            isDark: true,
          ).paint(canvas, const Size(240, 240));
          recorder.endRecording().dispose();
        }
      }
    });
  });
}
