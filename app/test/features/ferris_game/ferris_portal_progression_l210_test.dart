import 'dart:io';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_level_rewards.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_game_portal_overlay.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_sanctuary_care_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_wardrobe_sessions_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/reef_research_dialog.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/reef_tide_run.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';
import 'ferris_game_test_harness.dart';

void main() {
  late Directory tempDir;
  late FerrisSessionStorage storage;
  late FakeGameClock clock;

  setUp(() {
    tempDir = Directory.systemTemp.createTempSync('ferris_l210_portal_test_');
    storage = FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
    clock = FakeGameClock();
  });

  tearDown(() {
    if (tempDir.existsSync()) {
      tempDir.deleteSync(recursive: true);
    }
  });

  group('L210 Gate P+ Honest Meta-Progression & Research Perks', () {
    test('autoFeedTreat defaults to false so starter Shells are not drained',
        () {
      const state = FerrisGameState(gridTiles: <ReefTile>[]);
      expect(
        state.enabledAutoRules.contains(AutoPilotRuleKind.autoFeedTreat),
        isFalse,
      );
      expect(
        state.enabledAutoRules.contains(AutoPilotRuleKind.autoOverclock),
        isTrue,
      );
    });

    test(
      'All 5 newly wired Research Perks have real mechanical effects and getters',
      () {
        final container = ProviderContainer(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (base) => base.copyWith(
                goldenSparks: 120,
                computeTokens: 100,
                researchLevels: const <ReefResearchPerk, int>{
                  ReefResearchPerk.sanctuaryEnergyRegen: 2,
                  ReefResearchPerk.coveDeliveryBonus: 2,
                  ReefResearchPerk.dailyTideBonusSparks: 2,
                  ReefResearchPerk.pocketWildScout: 2,
                },
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        final notifier = container.read(ferrisGameProvider.notifier);
        final state = container.read(ferrisGameProvider);

        // 1. Clean research getters exposed on FerrisGameState
        expect(state.energyRegenMultiplier, closeTo(2.0, 0.001));
        expect(state.coveDeliveryMultiplier, closeTo(1.30, 0.001));
        expect(state.dailyTideBonusSparks, equals(6));
        expect(state.pocketWildLevelOffset, equals(4));
        expect(state.pocketWildShellsMultiplier, closeTo(1.50, 0.001));

        // 2. dailyTideBonusSparks awards +6 once per day on Tide Run finish
        final int sparksBefore = state.goldenSparks;
        notifier.recordTideRunResults(const TideRunResults(
          score: 50,
          weeksSurvived: 1,
          bestScore: 50,
          starsEarned: 1,
          xpEarned: 30,
          sparksEarned: 5,
          isNewBest: true,
        ));
        expect(
          container.read(ferrisGameProvider).goldenSparks,
          equals(sparksBefore + 5 + 6),
        );
        // Second Tide Run same day does not double-grant Astral Surge
        final int sparksAfterFirst =
            container.read(ferrisGameProvider).goldenSparks;
        notifier.recordTideRunResults(const TideRunResults(
          score: 50,
          weeksSurvived: 1,
          bestScore: 50,
          starsEarned: 1,
          xpEarned: 30,
          sparksEarned: 5,
          isNewBest: false,
        ));
        expect(
          container.read(ferrisGameProvider).goldenSparks,
          equals(sparksAfterFirst + 5),
        );

        // 3. pocketWildScout scales positive Battle Shell payouts by 1.5x
        final int shellsBeforeBattle =
            container.read(ferrisGameProvider).computeTokens;
        notifier.awardPocketBattleOutcome(
          pearlsDelta: 20,
          xpDelta: 10,
          happinessDelta: 0.0,
        );
        expect(
          container.read(ferrisGameProvider).computeTokens,
          equals(shellsBeforeBattle + 30),
        );

        // 4. pocketFieldPotions grants +1 immediate field potion in pocketRpgState
        expect(
            notifier.purchaseResearchPerk(ReefResearchPerk.pocketFieldPotions),
            isTrue);
        expect(
          container.read(ferrisGameProvider).pocketExtraPotionUses,
          equals(1),
        );
        expect(
          container.read(ferrisGameProvider).pocketRpgState['fieldPotions'],
          equals(3),
        );
      },
    );

    test(
      'FerrisLevelRewards has zero phantom rewards, matches Style 1:1, and credits real bonuses',
      () {
        final Map<String, int> cosmeticLevels = <String, int>{
          'hat_rust_crown': FerrisHatVariant.rustCrown.unlockLevel,
          'hat_wizard_hat': FerrisHatVariant.wizardHat.unlockLevel,
          'hat_cyber_visor': FerrisHatVariant.cyberVisor.unlockLevel,
          'hat_chef_toque': FerrisHatVariant.chefToque.unlockLevel,
          'hat_captain_cap': FerrisHatVariant.captainCap.unlockLevel,
          'hat_propeller_beanie': FerrisHatVariant.propellerBeanie.unlockLevel,
        };
        for (final reward in FerrisLevelRewards.allRewards) {
          if (reward.kind == FerrisRewardKind.cosmetic) {
            expect(cosmeticLevels[reward.unlockId], equals(reward.level));
          }
          expect(reward.title, isNot(contains('Sunken Atoll')));
          expect(reward.title, isNot(contains('Breakthrough Matrix')));
          expect(reward.title, isNot(contains('Dual Splitter')));
          expect(reward.title, isNot(contains('Borrow-Checker')));
        }
      },
    );

    test('Re-equipping owned cosmetics grants zero free Happiness exploit', () {
      final container = ProviderContainer(
        overrides: <Override>[
          ferrisSessionStorageProvider.overrideWithValue(storage),
          seededFerrisGameOverride(
            storage: storage,
            clock: clock,
            seed: (base) => base.copyWith(
              level: 10,
              happiness: 0.30,
              unlockedHats: FerrisHatVariant.values.toSet(),
              unlockedShellColors: FerrisShellColorVariant.values.toSet(),
            ),
          ),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(ferrisGameProvider.notifier);
      notifier.selectOrUnlockHat(FerrisHatVariant.rustCrown);
      notifier.selectOrUnlockHat(FerrisHatVariant.wizardHat);
      notifier.selectOrUnlockShellColor(FerrisShellColorVariant.sakuraCoral);
      expect(
          container.read(ferrisGameProvider).happiness, closeTo(0.30, 0.001));
    });
  });

  group('L210 Portal Shell, Cozy Den, Style & Dialog Polish', () {
    testWidgets(
      'Digit 1-5 switch tabs consistently from Cozy Den without spending Shells, and toast renders on status updates',
      (tester) async {
        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            ferrisSessionStorageProvider.overrideWithValue(storage),
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (base) => base.copyWith(
                isOverlayOpen: true,
                activeTab: FerrisSanctuaryTab.sanctuary,
                computeTokens: 100,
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

        // Explicit Research Lab Flask button & Vault button are in the top bar
        expect(
          find.byKey(const Key(FerrisGamePortalConstants.researchLabButtonKey)),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key(FerrisGamePortalConstants.vaultButtonKey)),
          findsOneWidget,
        );

        // Pressing Digit2 on Cozy Den switches to Reef Foundry and spends 0 Shells!
        await tester.sendKeyEvent(LogicalKeyboardKey.digit2);
        await tester.pump();
        expect(
          container.read(ferrisGameProvider).activeTab,
          equals(FerrisSanctuaryTab.foundry),
        );
        expect(container.read(ferrisGameProvider).computeTokens, equals(100));

        // Status ticker triggers inline feedback toast
        container.read(ferrisGameProvider.notifier).toggleSoundEffects();
        await tester.pump();
        expect(
          find.byKey(const Key(FerrisGamePortalConstants.feedbackToastKey)),
          findsOneWidget,
        );
        await tester.pump(const Duration(seconds: 4));
      },
    );

    testWidgets(
      'Cozy Den does not increment care streak when tapping on cooldown',
      (tester) async {
        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            ferrisSessionStorageProvider.overrideWithValue(storage),
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (base) => base.copyWith(energy: 0.90, happiness: 0.60),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: FerrisSanctuaryCareView()),
            ),
          ),
        );
        await tester.pump();

        final petFinder = find.byKey(
          const Key('ferris_care_action_pet_head'),
        );
        await tester.tap(petFinder);
        await tester.pump();
        // Second tap immediately while on cooldown must NOT show streak >= 2
        await tester.tap(petFinder);
        await tester.pump();
        expect(
          find.byKey(const Key(FerrisSanctuaryCareConstants.comboStreakKey)),
          findsNothing,
        );
        await tester.pump(const Duration(seconds: 5));
      },
    );

    testWidgets(
      'Style shows uniform None labels and labeled actions, and Vault hides opfs:// paths',
      (tester) async {
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });
        tester.view.physicalSize = const Size(960.0, 1400.0);
        tester.view.devicePixelRatio = 1.0;

        final container = ProviderContainer(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (base) => base.copyWith(
                sessionDirectoryPath: 'opfs://sessions/ferris_sanctuary',
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: FerrisWardrobeView()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('Randomize'), findsOneWidget);
        expect(find.text('Reset Look'), findsOneWidget);
        expect(find.text('Dance Preview'), findsOneWidget);
        expect(find.text('None'), findsNWidgets(3));

        // Mount Vault view and verify Save Slot label & hidden opfs:// path
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: FerrisSessionsView()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('Save Slot'), findsOneWidget);
        expect(find.text('Start Over'), findsOneWidget);
        expect(find.textContaining('opfs://'), findsNothing);
      },
    );

    testWidgets(
      'ReefResearchDialog shows clean Enter/Esc hint on desktop and hides it on touch viewports',
      (tester) async {
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });
        tester.view.physicalSize = const Size(900.0, 700.0);
        tester.view.devicePixelRatio = 1.0;

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              ferrisSessionStorageProvider.overrideWithValue(storage),
            ],
            child: const MaterialApp(
              home: Scaffold(body: ReefResearchDialog()),
            ),
          ),
        );
        await tester.pump();
        expect(find.text('Enter: Research · Esc: Close'), findsOneWidget);

        tester.view.physicalSize = const Size(390.0, 844.0);
        await tester.pump();
        expect(find.text('Enter: Research · Esc: Close'), findsNothing);

        // All 5 domain filter chips fit unclipped inside 390px mobile dialog
        for (final String label in const <String>[
          'All',
          'Reef',
          'Arcade',
          'Battle',
          'Cozy',
        ]) {
          final Finder chipFinder = find.text(label);
          expect(chipFinder, findsOneWidget);
          final Rect rect = tester.getRect(chipFinder);
          expect(rect.right, lessThanOrEqualTo(390.0));
          expect(rect.left, greaterThanOrEqualTo(0.0));
        }
      },
    );

    testWidgets(
      'L210-V3 P1-1 & P2: Portal excludes background semantics, places 2-line toast at top-center, aligns Auto-Pilot Snack cost & Bond copy',
      (tester) async {
        // P2-2: Auto-Pilot Kelp Snack cost matches manualTreatCost (12 Shells) and Bond label
        expect(
          FerrisGameConstants.autoFeedTokenCost,
          equals(FerrisGameConstants.manualTreatCost),
        );
        expect(FerrisGameConstants.autoFeedTokenCost, equals(12));
        expect(
          AutoPilotRuleKind.autoFeedTreat.description,
          contains('12 Shells'),
        );
        expect(FerrisWardrobeConstants.carePoints, equals('Bond'));
        expect(
          FerrisWardrobeConstants.unlockByCare(2, 10),
          contains('Bond'),
        );

        // P1-1: Background chat ExcludeSemantics & bottom-center 2-line toast
        final container = ProviderContainer(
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

        // P2-1: Offline catchup copy omits +0 Sparks & legacy jargon
        final offline = computeOfflineCatchup(
          gridTiles: container.read(ferrisGameProvider).gridTiles,
          effectiveFoundryMultiplier: 1.0,
          nowMs: 120000,
          baselineMs: 0,
        );
        expect(offline.statusMessage, isNot(contains('Metro')));
        expect(offline.statusMessage, isNot(contains('by time')));
        expect(offline.statusMessage, isNot(contains('+0 Sparks')));
        expect(offline.statusMessage, contains('Shells'));

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: FerrisGamePortalOverlay(
                  child: Center(
                    key: Key('background_chat_marker'),
                    child: Text('Background Chat Prompt'),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pump();

        final ExcludeSemantics bgSemantics = tester.widget<ExcludeSemantics>(
          find
              .ancestor(
                of: find.byKey(const Key('background_chat_marker')),
                matching: find.byType(ExcludeSemantics),
              )
              .first,
        );
        expect(bgSemantics.excluding, isTrue);

        // Trigger toast and verify it sits near top-center below the HUD bar with maxLines == 2
        // so it never overlaps Reef tutorial hints or portrait Pocket Crabs D-pad / B controls.
        container.read(ferrisGameProvider.notifier).toggleSoundEffects();
        await tester.pump();
        final Finder toastFinder =
            find.byKey(const Key(FerrisGamePortalConstants.feedbackToastKey));
        expect(toastFinder, findsOneWidget);
        final Rect toastRect = tester.getRect(toastFinder);
        final Rect screenRect = tester.getRect(find.byType(Scaffold));
        expect(toastRect.top, greaterThanOrEqualTo(54.0));
        expect(toastRect.center.dy, lessThan(screenRect.center.dy));
        final Text toastText = tester.widget<Text>(
          find.descendant(of: toastFinder, matching: find.byType(Text)),
        );
        expect(toastText.maxLines, equals(2));
        await tester.pump(const Duration(seconds: 4));
      },
    );
  });
}
