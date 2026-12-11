import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_game_portal_overlay.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_multiverse_svg_painter.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_overworld_map.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_spec_tree_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_starter_modal.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';

void main() {
  late Directory tempDir;
  late FerrisSessionStorage storage;

  setUp(() {
    tempDir =
        Directory.systemTemp.createTempSync('ferris_pocket_journey_test_');
    storage = FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
  });

  tearDown(() {
    if (tempDir.existsSync()) {
      tempDir.deleteSync(recursive: true);
    }
  });

  Widget buildStarterModalHarness({
    MultiverseFerrisId? initialStarter,
    required ValueChanged<MultiverseFerrisId> onStarterChosen,
    VoidCallback? onCancel,
    bool isRestart = false,
  }) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      theme: AppTheme.dark(),
      home: Scaffold(
        body: Center(
          child: SizedBox(
            width: 320.0,
            height: 240.0,
            child: FerrisPocketStarterModal(
              initialStarter: initialStarter,
              onStarterChosen: onStarterChosen,
              onCancel: onCancel,
              isRestart: isRestart,
            ),
          ),
        ),
      ),
    );
  }

  Widget buildFullConsoleHarness() {
    return ProviderScope(
      overrides: <Override>[
        ferrisSessionStorageProvider.overrideWithValue(storage),
        ferrisObservedChatStateProvider
            .overrideWith((ref) => FerrisObservedChatNotifier()),
      ],
      child: MaterialApp(
        debugShowCheckedModeBanner: false,
        theme: AppTheme.dark(),
        home: const FerrisGamePortalOverlay(
          child: Scaffold(body: Center(child: Text('Console Harness'))),
        ),
      ),
    );
  }

  group('L156.E.1: Pocket Crabs Starting Constants & Starter Selection', () {
    test(
      'PocketJourneyConstants defines explicit initial resources and Lv5 starters',
      () {
        expect(PocketJourneyConstants.initialShellBucks, equals(150));
        expect(PocketJourneyConstants.initialCrabPods, equals(5));
        expect(PocketJourneyConstants.initialFieldPotions, equals(2));
        expect(PocketJourneyConstants.initialSpecPoints, equals(0));
        expect(PocketJourneyConstants.starterLevel, equals(5));
        expect(PocketJourneyConstants.initialPlayerX, equals(1));
        expect(PocketJourneyConstants.initialPlayerY, equals(1));

        expect(
          PocketJourneyConstants.starters,
          equals(<MultiverseFerrisId>[
            MultiverseFerrisId.primeFerris,
            MultiverseFerrisId.mechaFerris,
            MultiverseFerrisId.chronoFerris,
          ]),
        );

        for (final starter in PocketJourneyConstants.starters) {
          expect(
            PocketJourneyConstants.starterDescriptions.containsKey(starter),
            isTrue,
          );
        }
      },
    );

    testWidgets(
      'Starter Modal cycles 3 starters with D-Pad, opens confirm overlay, and confirms with Lv5 starter',
      (WidgetTester tester) async {
        MultiverseFerrisId? chosenStarter;
        bool cancelInvoked = false;

        await tester.pumpWidget(
          buildStarterModalHarness(
            initialStarter: MultiverseFerrisId.primeFerris,
            onStarterChosen: (starter) => chosenStarter = starter,
            onCancel: () => cancelInvoked = true,
          ),
        );
        await tester.pumpAndSettle();

        // 1. Initial State: modal visible, displays Prime Ferris
        expect(find.byKey(const Key('ferris_pocket_starter_modal')),
            findsOneWidget);
        expect(find.text('LV 5'), findsOneWidget);
        expect(
          find.text(MultiverseFerrisId.primeFerris.displayName.toUpperCase()),
          findsWidgets,
        );
        expect(find.byKey(const Key('pocket_starter_confirm_dialog')),
            findsNothing);

        // 2. D-pad Right navigates to Mecha Ferris
        final modalState = tester.state<FerrisPocketStarterModalState>(
          find.byType(FerrisPocketStarterModal),
        );
        modalState.handleDirection(1, 0);
        await tester.pumpAndSettle();

        expect(
          find.text(MultiverseFerrisId.mechaFerris.displayName.toUpperCase()),
          findsWidgets,
        );

        // 3. D-pad Right navigates to Chrono Ferris
        modalState.handleDirection(1, 0);
        await tester.pumpAndSettle();

        expect(
          find.text(MultiverseFerrisId.chronoFerris.displayName.toUpperCase()),
          findsWidgets,
        );

        // 4. Press A opens confirmation overlay
        modalState.handlePressA();
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('pocket_starter_confirm_dialog')),
            findsOneWidget);
        expect(
          find.textContaining(
            'BEGIN WITH ${MultiverseFerrisId.chronoFerris.displayName.toUpperCase()}?',
          ),
          findsOneWidget,
        );

        // 5. In confirm overlay, D-pad toggles between CONFIRM and CANCEL
        expect(modalState.confirmChoiceIndex, equals(0));
        modalState.handleDirection(0, 1);
        await tester.pumpAndSettle();
        expect(modalState.confirmChoiceIndex, equals(1));

        // Pressing A on CANCEL closes confirm dialog without choosing
        modalState.handlePressA();
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('pocket_starter_confirm_dialog')),
            findsNothing);
        expect(chosenStarter, isNull);

        // 6. Re-open confirm overlay, ensure CONFIRM is selected, and press A
        modalState.handlePressA();
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('pocket_starter_confirm_dialog')),
            findsOneWidget);

        modalState.handlePressA();
        await tester.pumpAndSettle();

        expect(chosenStarter, equals(MultiverseFerrisId.chronoFerris));
        expect(cancelInvoked, isFalse);
      },
    );

    testWidgets(
      'Starter Modal B button dismisses confirm prompt then triggers onCancel',
      (WidgetTester tester) async {
        bool cancelled = false;
        await tester.pumpWidget(
          buildStarterModalHarness(
            onStarterChosen: (_) {},
            onCancel: () => cancelled = true,
          ),
        );
        await tester.pumpAndSettle();

        final modalState = tester.state<FerrisPocketStarterModalState>(
          find.byType(FerrisPocketStarterModal),
        );

        // Open confirm prompt
        modalState.handlePressA();
        await tester.pumpAndSettle();
        expect(modalState.isConfirmPromptOpen, isTrue);

        // Press B: dismisses confirm prompt, doesn't cancel modal yet
        modalState.handlePressB();
        await tester.pumpAndSettle();
        expect(modalState.isConfirmPromptOpen, isFalse);
        expect(cancelled, isFalse);

        // Press B again: cancels modal
        modalState.handlePressB();
        await tester.pumpAndSettle();
        expect(cancelled, isTrue);
      },
    );
  });

  group('L156.E.2: Biome Gating & Wild Pool Scaling', () {
    test(
      'Biomes & Top 4 require badges: Tidepool = 0, Deep Abyss = 1, Volcanic Vent = 2, Top 4 League = 4',
      () {
        expect(PocketOverworldBiome.shallowTidepool.requiredBadges, equals(0));
        expect(PocketOverworldBiome.shallowTidepool.isUnlocked(0), isTrue);
        // Tidepool Town hub buildings & Gym #1 are all accessible at 0 Badges!
        expect(OverworldLandmarkKind.center.isUnlocked(0), isTrue);
        expect(OverworldLandmarkKind.mart.isUnlocked(0), isTrue);
        expect(OverworldLandmarkKind.dexLab.isUnlocked(0), isTrue);
        expect(OverworldLandmarkKind.gym.isUnlocked(0), isTrue);

        expect(PocketOverworldBiome.deepAbyssTrench.requiredBadges, equals(1));
        expect(PocketOverworldBiome.deepAbyssTrench.isUnlocked(0), isFalse);
        expect(PocketOverworldBiome.deepAbyssTrench.isUnlocked(1), isTrue);
        expect(PocketOverworldBiome.deepAbyssTrench.isUnlocked(5), isTrue);

        expect(
          PocketOverworldBiome.volcanicHydrothermalVent.requiredBadges,
          equals(2),
        );
        expect(
          PocketOverworldBiome.volcanicHydrothermalVent.isUnlocked(0),
          isFalse,
        );
        expect(
          PocketOverworldBiome.volcanicHydrothermalVent.isUnlocked(1),
          isFalse,
        );
        expect(
          PocketOverworldBiome.volcanicHydrothermalVent.isUnlocked(2),
          isTrue,
        );
        expect(
          PocketOverworldBiome.volcanicHydrothermalVent.isUnlocked(8),
          isTrue,
        );

        // Top 4 League landmark requires 4 Badges
        expect(OverworldLandmarkKind.specs.requiredBadges, equals(4));
        expect(OverworldLandmarkKind.specs.isUnlocked(3), isFalse);
        expect(OverworldLandmarkKind.specs.isUnlocked(4), isTrue);
      },
    );

    test(
      'Biome wild pools contain themed species and distinct wildLevel offsets',
      () {
        // Tidepool
        final tidepool = PocketOverworldBiome.shallowTidepool;
        expect(tidepool.levelOffset, equals(0));
        expect(tidepool.minWildLevel, equals(3));
        expect(tidepool.maxWildLevel, equals(10));
        expect(tidepool.wildPool, contains(MultiverseFerrisId.primeFerris));
        expect(tidepool.wildPool, contains(MultiverseFerrisId.mechaFerris));

        // Trench
        final trench = PocketOverworldBiome.deepAbyssTrench;
        expect(trench.levelOffset, equals(3));
        expect(trench.minWildLevel, equals(8));
        expect(trench.maxWildLevel, equals(16));
        expect(trench.wildPool, contains(MultiverseFerrisId.unsafeFerris));
        expect(trench.wildPool, contains(MultiverseFerrisId.kernelPenguin));

        // Vent
        final vent = PocketOverworldBiome.volcanicHydrothermalVent;
        expect(vent.levelOffset, equals(6));
        expect(vent.minWildLevel, equals(14));
        expect(vent.maxWildLevel, equals(25));
        expect(vent.wildPool, contains(MultiverseFerrisId.magmaFerris));
        expect(vent.wildPool, contains(MultiverseFerrisId.shogunFerris));
      },
    );

    test(
      'wildLevelForParty scales with party average + biome offset clamped within range',
      () {
        final tidepool = PocketOverworldBiome.shallowTidepool;
        expect(tidepool.wildLevelForParty(5), equals(5)); // 5 + 0 = 5
        expect(tidepool.wildLevelForParty(1), equals(3)); // clamped to min 3
        expect(tidepool.wildLevelForParty(50), equals(10)); // clamped to max 10

        final trench = PocketOverworldBiome.deepAbyssTrench;
        expect(trench.wildLevelForParty(10), equals(13)); // 10 + 3 = 13
        expect(trench.wildLevelForParty(2), equals(8)); // clamped to min 8
        expect(trench.wildLevelForParty(25), equals(16)); // clamped to max 16

        final vent = PocketOverworldBiome.volcanicHydrothermalVent;
        expect(vent.wildLevelForParty(12), equals(18)); // 12 + 6 = 18
        expect(vent.wildLevelForParty(5), equals(14)); // clamped to min 14
        expect(vent.wildLevelForParty(35), equals(25)); // clamped to max 25
      },
    );
  });

  group('L156.E.2: Boss Ladder Progression & Gating', () {
    test(
      'Boss ladder consists of Gym 1-4, Top 4, and Champion',
      () {
        expect(RivalTrainerSpec.allTrainers.length, equals(8));

        // 4 Regional Gyms
        expect(RivalTrainerSpec.allTrainers[0].id, equals('trainer_bea'));
        expect(RivalTrainerSpec.allTrainers[1].id, equals('trainer_kaito'));
        expect(RivalTrainerSpec.allTrainers[2].id, equals('trainer_sora'));
        expect(RivalTrainerSpec.allTrainers[3].id, equals('trainer_graydon'));

        // Top 4 Pantheon & Champion
        expect(RivalTrainerSpec.allTrainers[4].id, equals('top4_jens'));
        expect(RivalTrainerSpec.allTrainers[5].id, equals('top4_dario'));
        expect(RivalTrainerSpec.allTrainers[6].id, equals('top4_demis'));
        expect(RivalTrainerSpec.allTrainers[7].id, equals('top4_sammy'));
      },
    );

    test(
      'isTrainerUnlocked enforces strictly sequential progression from Gym 1 to Champion',
      () {
        const defeatedNone = <String>{};
        expect(RivalTrainerSpec.isTrainerUnlocked(0, defeatedNone), isTrue);
        expect(RivalTrainerSpec.isTrainerUnlocked(1, defeatedNone), isFalse);
        expect(RivalTrainerSpec.isTrainerUnlocked(4, defeatedNone), isFalse);
        expect(RivalTrainerSpec.isTrainerUnlocked(7, defeatedNone), isFalse);
        expect(RivalTrainerSpec.nextUndefeatedIndex(defeatedNone), equals(0));

        // Defeat Gym 1
        const defeatedGym1 = <String>{'trainer_bea'};
        expect(RivalTrainerSpec.isTrainerUnlocked(1, defeatedGym1), isTrue);
        expect(RivalTrainerSpec.isTrainerUnlocked(2, defeatedGym1), isFalse);
        expect(RivalTrainerSpec.nextUndefeatedIndex(defeatedGym1), equals(1));

        // Defeat Gym 1-4
        const defeatedGyms1To4 = <String>{
          'trainer_bea',
          'trainer_kaito',
          'trainer_sora',
          'trainer_graydon',
        };
        expect(RivalTrainerSpec.isTrainerUnlocked(4, defeatedGyms1To4), isTrue);
        expect(
            RivalTrainerSpec.isTrainerUnlocked(5, defeatedGyms1To4), isFalse);
        expect(
          RivalTrainerSpec.nextUndefeatedIndex(defeatedGyms1To4),
          equals(4),
        );

        // Defeat through Top 4
        final defeatedTop4 = <String>{
          ...defeatedGyms1To4,
          'top4_jens',
          'top4_dario',
          'top4_demis',
        };
        expect(RivalTrainerSpec.isTrainerUnlocked(7, defeatedTop4), isTrue);
        expect(RivalTrainerSpec.nextUndefeatedIndex(defeatedTop4), equals(7));
      },
    );

    testWidgets(
      'PocketBossLadderCard displays PocketBossLockBadge when locked',
      (WidgetTester tester) async {
        final trainer = RivalTrainerSpec.allTrainers[2]; // Gym 3
        bool cardTapped = false;

        await tester.pumpWidget(
          MaterialApp(
            debugShowCheckedModeBanner: false,
            home: Scaffold(
              body: Center(
                child: SizedBox(
                  width: 300,
                  height: 120,
                  child: PocketBossLadderCard(
                    trainer: trainer,
                    index: 2,
                    isUnlocked: false,
                    isDefeated: false,
                    onTap: () => cardTapped = true,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Locked badge should be rendered
        expect(find.byType(PocketBossLockBadge), findsOneWidget);
        expect(find.text('LOCKED'), findsOneWidget);

        // Tap triggers onTap callback
        await tester.tap(find.byType(PocketBossLadderCard));
        expect(cardTapped, isTrue);
      },
    );

    testWidgets(
      'PocketSpecAndLeagueView displays locked status for locked bosses and disables challenge button',
      (WidgetTester tester) async {
        int? challengedIndex;

        Widget buildSpecView(Set<String> defeated) {
          return MaterialApp(
            debugShowCheckedModeBanner: false,
            home: Scaffold(
              body: Center(
                child: SizedBox(
                  width: 380.0,
                  height: 440.0,
                  child: PocketSpecAndLeagueView(
                    specPoints: 3,
                    unlockedSpecs: const <PocketSpecNodeId>{},
                    defeatedTrainerIds: defeated,
                    selectedTrainerIndex: 0,
                    permAtkBonus: 0.0,
                    permDefBonus: 0.0,
                    catchBonus: 0.0,
                    elementalMasteryRank: 0,
                    onUnlockSpec: (_) {},
                    onChallengeTrainer: (idx) => challengedIndex = idx,
                  ),
                ),
              ),
            ),
          );
        }

        // Mount with 0 defeated trainers (Portrait layout exercises subtab switcher)
        await tester.pumpWidget(buildSpecView(const <String>{}));
        await tester.pumpAndSettle();

        // Switch to League tab
        final leagueSubTab = find.byKey(const Key('pocket_spec_subtab_league'));
        if (leagueSubTab.evaluate().isNotEmpty) {
          await tester.tap(leagueSubTab);
          await tester.pumpAndSettle();
        }

        // Boss 0 (Vaswani & Dash) is unlocked and ready to challenge
        expect(find.textContaining('CHALLENGE LEVEL 6'), findsOneWidget);
        await tester.tap(
          find.byKey(const Key('pocket_challenge_focused_trainer_bea')),
        );
        expect(challengedIndex, equals(0));
        challengedIndex = null;

        // Focus locked Boss 1 (Kaito) by tapping its item in the horizontal boss strip
        await tester.tap(
          find.byKey(const Key('pocket_challenge_trainer_kaito')),
        );
        await tester.pumpAndSettle();

        // Verify Boss 1 is shown as LOCKED
        expect(find.byType(PocketBossLockBadge), findsOneWidget);
        expect(
            find.text('>LOCKED (DEFEAT PREVIOUS BOSS FIRST)'), findsOneWidget);

        // Attempting to tap the challenge button on locked Boss 1 does NOT invoke callback
        await tester.tap(
          find.byKey(const Key('pocket_challenge_focused_trainer_kaito')),
        );
        expect(challengedIndex, isNull);

        // Now mount with Boss 0 defeated -> Boss 1 is unlocked!
        await tester.pumpWidget(
          buildSpecView(const <String>{'trainer_bea'}),
        );
        await tester.pumpAndSettle();
        final leagueSubTab2 =
            find.byKey(const Key('pocket_spec_subtab_league'));
        if (leagueSubTab2.evaluate().isNotEmpty) {
          await tester.tap(leagueSubTab2);
          await tester.pumpAndSettle();
        }

        // Focus Boss 1 in ladder strip
        await tester.tap(
          find.byKey(const Key('pocket_challenge_trainer_kaito')),
        );
        await tester.pumpAndSettle();

        // Now Boss 1 shows challenge button with Level 8 and invokes callback
        expect(find.textContaining('CHALLENGE LEVEL 8'), findsOneWidget);
        await tester.tap(
          find.byKey(const Key('pocket_challenge_focused_trainer_kaito')),
        );
        expect(challengedIndex, equals(1));
      },
    );

    testWidgets(
      'PocketWildExploreGrid receives badgeCount and unlocks Deep Abyss at 1 badge and Volcanic Vent at 2 badges',
      (WidgetTester tester) async {
        Widget buildExploreGrid({
          required int playerX,
          required int playerY,
          required int badgeCount,
        }) {
          return MaterialApp(
            debugShowCheckedModeBanner: false,
            home: Scaffold(
              body: Center(
                child: SizedBox(
                  width: 320.0,
                  height: 240.0,
                  child: PocketWildExploreGrid(
                    wildPlayerX: playerX,
                    wildPlayerY: playerY,
                    facingX: 0,
                    facingY: 1,
                    chestX: 1,
                    chestY: 1,
                    leadFerris: MultiverseFerrisId.primeFerris,
                    badgeCount: badgeCount,
                    onDpadDirection: (_, __) {},
                  ),
                ),
              ),
            ),
          );
        }

        // 1. Deep Abyss (3, 2): locked at 0 badges, shows signpost gate 'Need 1 Badge'
        await tester.pumpWidget(
          buildExploreGrid(playerX: 3, playerY: 2, badgeCount: 0),
        );
        await tester.pumpAndSettle();
        expect(
          find.textContaining('LOCKED: DEEP ABYSS & ROUTE 2 REQUIRES 1 BADGE!'),
          findsOneWidget,
        );
        expect(find.text('Need 1 Badge'), findsOneWidget);

        // Deep Abyss unlocks at 1 badge
        await tester.pumpWidget(
          buildExploreGrid(playerX: 3, playerY: 2, badgeCount: 1),
        );
        await tester.pumpAndSettle();
        expect(
          find.textContaining('LOCKED: DEEP ABYSS & ROUTE 2 REQUIRES 1 BADGE!'),
          findsNothing,
        );

        // 2. Volcanic Vent (5, 2): locked at 1 badge
        await tester.pumpWidget(
          buildExploreGrid(playerX: 5, playerY: 2, badgeCount: 1),
        );
        await tester.pumpAndSettle();
        expect(
          find.textContaining(
              'LOCKED: VOLCANIC VENT & ROUTE 3 REQUIRES 2 BADGES!'),
          findsOneWidget,
        );
        expect(find.text('Need 2 Badges'), findsOneWidget);

        // Volcanic Vent unlocks at 2 badges
        await tester.pumpWidget(
          buildExploreGrid(playerX: 5, playerY: 2, badgeCount: 2),
        );
        await tester.pumpAndSettle();
        expect(
          find.textContaining(
              'LOCKED: VOLCANIC VENT & ROUTE 3 REQUIRES 2 BADGES!'),
          findsNothing,
        );
      },
    );
  });

  group('L156.E.1 & L156.E.2 Console Integration: New Journey & Biome Gating',
      () {
    testWidgets(
      'Fresh launch shows Starter Ceremony -> Tidepool Town, and Start Menu NEW JOURNEY resets journey',
      (WidgetTester tester) async {
        await tester.pumpWidget(buildFullConsoleHarness());
        final container = ProviderScope.containerOf(
          tester.element(find.byType(FerrisGamePortalOverlay)),
        );
        final notifier = container.read(ferrisGameProvider.notifier);
        notifier.openFullScreenGame();
        notifier.selectTab(FerrisSanctuaryTab.sessions);
        await tester.pumpAndSettle();

        // Fresh journey starts in Starter Ceremony
        expect(
          find.byKey(const Key('ferris_pocket_starter_modal')),
          findsOneWidget,
        );
        await tester.tap(find.byKey(const Key('pocket_starter_choose_button')));
        await tester.pumpAndSettle();
        await tester
            .tap(find.byKey(const Key('pocket_starter_confirm_button')));
        await tester.pumpAndSettle();

        // Lands in Tidepool Town Overworld with 1-line objective banner!
        expect(
          find.byKey(const Key('ferris_pocket_starter_modal')),
          findsNothing,
        );
        expect(
          find.textContaining(
            'Walk into Tall Kelp to battle & catch, or visit Gym #1!',
          ),
          findsWidgets,
        );

        // Open Start Menu
        final startBtn = find.byKey(const Key('pocket_btn_start'));
        if (startBtn.evaluate().isNotEmpty) {
          await tester.tap(startBtn);
        } else {
          await tester.sendKeyEvent(LogicalKeyboardKey.keyM);
        }
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('pocket_start_menu_modal')),
          findsOneWidget,
        );
        expect(find.textContaining('NEW JOURNEY'), findsWidgets);

        // Select NEW JOURNEY via item key
        final newJourneyItemKey = Key(
          'pocket_start_menu_item_${PocketStartMenuItem.newJourney.index}',
        );
        await tester.tap(find.byKey(newJourneyItemKey));
        await tester.pumpAndSettle();

        // Starter modal is now open!
        expect(
          find.byKey(const Key('ferris_pocket_starter_modal')),
          findsOneWidget,
        );

        // Choose Mecha Ferris
        final mechaCard = find.byKey(
          Key('pocket_starter_card_${MultiverseFerrisId.mechaFerris.wireName}'),
        );
        expect(mechaCard, findsOneWidget);
        await tester.tap(mechaCard);
        await tester.pumpAndSettle();

        // Tap Choose Partner
        final chooseBtn = find.byKey(const Key('pocket_starter_choose_button'));
        await tester.tap(chooseBtn);
        await tester.pumpAndSettle();

        // Confirm Dialog is open
        expect(
          find.byKey(const Key('pocket_starter_confirm_dialog')),
          findsOneWidget,
        );

        // Tap Confirm
        final confirmBtn =
            find.byKey(const Key('pocket_starter_confirm_button'));
        await tester.tap(confirmBtn);
        await tester.pumpAndSettle();

        // Starter modal is closed and new journey begins in Tidepool Town with Mecha-Ferris
        expect(
          find.byKey(const Key('ferris_pocket_starter_modal')),
          findsNothing,
        );
        expect(
          container.read(ferrisGameProvider).pocketRpgState['activeParty'],
          equals(<String>[MultiverseFerrisId.mechaFerris.wireName]),
        );
      },
    );
  });

  group('L156.E.2: Decoupling from Reef Level', () {
    test(
      'Boss levels and wild encounter levels are strictly decoupled from main Reef level',
      () {
        // Trainer base levels are fixed across the ladder regardless of Reef level
        final levels =
            RivalTrainerSpec.allTrainers.map((t) => t.baseLevel).toList();
        expect(levels, equals(<int>[6, 8, 10, 12, 14, 15, 16, 18]));

        // Shallow Tidepool wild level at party Lv5 is 5 (independent of reef level)
        expect(
          PocketOverworldBiome.shallowTidepool.wildLevelForParty(5),
          equals(5),
        );

        // Deep Abyss Trench wild level at party Lv10 is 13 (independent of reef level)
        expect(
          PocketOverworldBiome.deepAbyssTrench.wildLevelForParty(10),
          equals(13),
        );

        // Volcanic Hydrothermal Vent wild level at party Lv15 is 21 (independent of reef level)
        expect(
          PocketOverworldBiome.volcanicHydrothermalVent.wildLevelForParty(15),
          equals(21),
        );
      },
    );
  });
}
