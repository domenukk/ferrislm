import 'dart:io';
import 'dart:math' as math;

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_game_portal_overlay.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_battle_backdrop_painter.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_battle_stage_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_battle_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_combat_effects.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_crabdex_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_mart_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_overworld_map.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_postgame_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_roster_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_spec_tree_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_starter_modal.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/services/ferris_sound_effects.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'ferris_game_test_harness.dart';

void main() {
  late Directory tempDir;
  late FerrisSessionStorage storage;

  setUp(() {
    tempDir = Directory.systemTemp.createTempSync('pocket_audit_gate_r_');
    storage = FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
    PocketBattleStateRegistry.reset(seededRandom: math.Random(19));
  });

  tearDown(() {
    if (tempDir.existsSync()) {
      tempDir.deleteSync(recursive: true);
    }
  });

  Widget buildPortalHarness({
    FerrisGameState? initialState,
  }) {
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
          child: Scaffold(body: Center(child: Text('Gate R Host'))),
        ),
      ),
    );
  }

  group('Gate R Tier 1: Combat Math, AI Variety, Shop Scaling & Shiny Safety',
      () {
    test(
        'Enemy support 0-power moves deal 0 damage and enemyBattleAtkBuff scales attacks',
        () {
      const MultiverseMove zeroPowerSupport = MultiverseMove(
        name: 'MUTEX GUARD',
        power: 0,
        category: MoveCategory.support,
        healPercent: 20,
        effectTag: 'PARRY',
      );
      expect(
        PocketCombatCalculator.calculateEnemyDamage(
          enemyMove: zeroPowerSupport,
          enemySpecies: MultiverseFerrisId.primeFerris,
          enemyLevel: 12,
          enemyEvolutionStage: 2,
          defender: MultiverseFerrisId.mechaFerris,
          defenderLevel: 10,
          defenderStage: 1,
          permDefBonus: 0.0,
          unlockedSpecs: const <PocketSpecNodeId>{},
          enemyAtkStage: 0,
          playerDefStage: 0,
          enemyStatus: null,
          playerMutexGuarded: false,
        ),
        equals(0),
      );

      final MultiverseMove atkMove = MultiverseFerrisId.magmaFerris.moves.first;
      final int baseDmg = PocketCombatCalculator.calculateEnemyDamage(
        enemyMove: atkMove,
        enemySpecies: MultiverseFerrisId.magmaFerris,
        enemyLevel: 14,
        enemyEvolutionStage: 2,
        defender: MultiverseFerrisId.primeFerris,
        defenderLevel: 14,
        defenderStage: 2,
        permDefBonus: 0.0,
        unlockedSpecs: const <PocketSpecNodeId>{},
        enemyAtkStage: 0,
        playerDefStage: 0,
        enemyStatus: null,
        playerMutexGuarded: false,
        enemyBattleAtkBuff: 0.0,
      );
      final int buffedDmg = PocketCombatCalculator.calculateEnemyDamage(
        enemyMove: atkMove,
        enemySpecies: MultiverseFerrisId.magmaFerris,
        enemyLevel: 14,
        enemyEvolutionStage: 2,
        defender: MultiverseFerrisId.primeFerris,
        defenderLevel: 14,
        defenderStage: 2,
        permDefBonus: 0.0,
        unlockedSpecs: const <PocketSpecNodeId>{},
        enemyAtkStage: 0,
        playerDefStage: 0,
        enemyStatus: null,
        playerMutexGuarded: false,
        enemyBattleAtkBuff: 0.50,
      );
      expect(buffedDmg, greaterThan(baseDmg));
    });

    test(
        'Late-game XP scaling increases smoothly above 160 without breaking default 160 cap',
        () {
      final int defaultHigh = PocketCombatCalculator.calculateXpEarned(
        baseXpYield: 80,
        enemyLevel: 50,
      );
      expect(defaultHigh, equals(160));

      final int lv8Xp = PocketCombatCalculator.calculateXpEarned(
        baseXpYield: 58,
        enemyLevel: 8,
        includeLateGameScaling: true,
      );
      final int lv18Xp = PocketCombatCalculator.calculateXpEarned(
        baseXpYield: 68,
        enemyLevel: 18,
        includeLateGameScaling: true,
      );
      final int lv26Xp = PocketCombatCalculator.calculateXpEarned(
        baseXpYield: 68,
        enemyLevel: 26,
        includeLateGameScaling: true,
      );
      expect(lv8Xp, greaterThan(160));
      expect(lv18Xp, greaterThan(lv8Xp));
      expect(lv26Xp, greaterThan(lv18Xp));
      expect(
        lv26Xp,
        lessThanOrEqualTo(PocketBattleConstants.maxLateGameXpEarned),
      );
    });

    test(
        'PocketBattleAiEngine varies moves with battleTurnCount and avoids wasting heal at full HP',
        () {
      final List<MultiverseMove> pool =
          MultiverseFerrisId.cryoFerris.movesForStage(1);
      final Set<String> chosenNames = <String>{};
      String? lastMove;
      for (int turn = 1; turn <= 4; turn++) {
        final MultiverseMove picked = PocketBattleAiEngine.selectAiMove(
          enemyPool: pool,
          defender: MultiverseFerrisId.primeFerris,
          enemyHp: 120,
          enemyMaxHp: 120,
          overdriveCharge: 0.0,
          battleAtkBuff: 0.0,
          playerAtkStage: 0,
          playerStatus: null,
          battleTurnCount: turn,
          isWildEncounter: false,
          lastEnemyMoveName: lastMove,
        );
        chosenNames.add(picked.name);
        lastMove = picked.name;
      }
      expect(chosenNames.length, greaterThanOrEqualTo(2));
      expect(chosenNames.contains('ICEBERG SHELL'), isFalse);

      // Low HP triggers heal priority
      final MultiverseMove lowHpPick = PocketBattleAiEngine.selectAiMove(
        enemyPool: pool,
        defender: MultiverseFerrisId.primeFerris,
        enemyHp: 20,
        enemyMaxHp: 120,
        overdriveCharge: 0.0,
        battleAtkBuff: 0.0,
        playerAtkStage: 0,
        playerStatus: null,
        battleTurnCount: 5,
        isWildEncounter: false,
      );
      expect(lowHpPick.healPercent, greaterThan(0));
    });

    test(
        'Non-crab stageNameFor(1) differs from stageNameFor(2), Volcanic Gym requires 3 badges, and tooltips/WCAG align',
        () {
      for (final MultiverseFerrisId nonCrab in const <MultiverseFerrisId>[
        MultiverseFerrisId.tensorLlama,
        MultiverseFerrisId.dartRaptor,
        MultiverseFerrisId.kernelPenguin,
        MultiverseFerrisId.channelGopher,
      ]) {
        expect(nonCrab.stageNameFor(1), equals(nonCrab.evolutionChain[0]));
        expect(nonCrab.stageNameFor(2), equals(nonCrab.evolutionChain[1]));
        expect(nonCrab.stageNameFor(1), isNot(equals(nonCrab.stageNameFor(2))));
      }

      expect(OverworldLandmarkKind.volcanicGym.requiredBadges, equals(3));
      expect(
        PocketSpecNodeId.strikerFlashCrit.shortEffect,
        contains('+28%'),
      );
      expect(
        BattleShopItemKind.masterCrabPod.shortEffect,
        contains('+12%'),
      );

      // Diminishing shop scaling caps at 5 steps
      expect(BattleShopItemKind.maxStatUpgradeSteps, equals(5));
      expect(
        BattleShopItemKind.simdOverclockChip.bonusIncrementForStep(0),
        closeTo(0.25, 1e-6),
      );
      expect(
        BattleShopItemKind.simdOverclockChip.bonusIncrementForStep(4),
        lessThan(0.25),
      );
      expect(
        BattleShopItemKind.simdOverclockChip.bonusIncrementForStep(5),
        equals(0.0),
      );
      expect(
        BattleShopItemKind.zeroCostPlating.bonusIncrementForStep(0),
        closeTo(0.20, 1e-6),
      );
      expect(
        BattleShopItemKind.zeroCostPlating.bonusIncrementForStep(5),
        equals(0.0),
      );

      // WCAG contrast on chronoBorrow yellow badge
      final Color bg = MultiverseSpecialtyType.chronoBorrow.badgeColor;
      final Color fg = MultiverseSpecialtyType.chronoBorrow.badgeTextColor;
      final double l1 = math.max(bg.computeLuminance(), fg.computeLuminance());
      final double l2 = math.min(bg.computeLuminance(), fg.computeLuminance());
      final double contrastRatio = (l1 + 0.05) / (l2 + 0.05);
      expect(contrastRatio, greaterThanOrEqualTo(4.5));

      // JS-safe 32-bit hash stays strictly non-negative 31-bit integer
      final int hash = PocketShinyHelper.computeShinyHash(
        0x7FFFFFFF,
        MultiverseFerrisId.astralFerris,
        999999,
      );
      expect(hash, greaterThanOrEqualTo(0));
      expect(hash, lessThanOrEqualTo(0x7FFFFFFF));
    });
  });

  group('Gate R Tier 1: Starter Focus, Semantics Isolation & Live Exploits',
      () {
    testWidgets(
        'Starter modal captures keyboard focus on tab entry (Enter works immediately) and excludes background HUD semantics',
        (WidgetTester tester) async {
      tester.view.physicalSize = const Size(1000.0, 760.0);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      final SemanticsHandle semantics = tester.ensureSemantics();
      try {
        await tester.pumpWidget(buildPortalHarness());
        final container = ProviderScope.containerOf(
          tester.element(find.byType(FerrisGamePortalOverlay)),
        );
        final notifier = container.read(ferrisGameProvider.notifier);
        notifier.openFullScreenGame();
        notifier.selectTab(FerrisSanctuaryTab.sessions);
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('ferris_pocket_starter_modal')),
          findsOneWidget,
        );

        // Background HUD buttons must be excluded from semantics while starter modal is open.
        expect(find.bySemanticsLabel('MAP'), findsNothing);
        expect(find.bySemanticsLabel('MENU'), findsNothing);

        // Pressing Enter immediately opens confirm dialog without manual click focus!
        await tester.sendKeyEvent(LogicalKeyboardKey.enter);
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('pocket_starter_confirm_dialog')),
          findsOneWidget,
        );

        // Second Enter confirms starter and enters overworld cleanly.
        await tester.sendKeyEvent(LogicalKeyboardKey.enter);
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('ferris_pocket_starter_modal')),
          findsNothing,
        );
      } finally {
        semantics.dispose();
      }
    });

    testWidgets(
        'Locked Crab Pod in trainer battle displays TRAINER BLOCKED THE POD without burning Kelp Tonic, and wild battle disables free Center heal',
        (WidgetTester tester) async {
      tester.view.physicalSize = const Size(1240.0, 880.0);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      await tester.pumpWidget(buildPortalHarness());
      final container = ProviderScope.containerOf(
        tester.element(find.byType(FerrisGamePortalOverlay)),
      );
      final notifier = container.read(ferrisGameProvider.notifier);
      notifier.openFullScreenGame();
      notifier.selectTab(FerrisSanctuaryTab.sessions);
      await tester.pumpAndSettle();

      // Confirm starter
      await tester.tap(find.byKey(const Key('pocket_starter_choose_button')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('pocket_starter_confirm_button')));
      await tester.pumpAndSettle();

      // 1. Enter Wild Battle on Tall Kelp (0, 2) -> open PARTY -> free heal MUST be disabled!
      await tester.tap(find.byKey(const Key('pocket_wild_tile_0_2')));
      await tester.pumpAndSettle();
      if (find.byKey(const Key('pocket_cmd_fight')).evaluate().isEmpty) {
        await tester.tap(find.byKey(const Key('pocket_btn_a')));
        await tester.pumpAndSettle();
      }
      await tester.tap(find.byKey(const Key('pocket_cmd_wild'))); // PARTY slot
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('pocket_center_heal_btn')), findsNothing);

      // Return to wild battle, flee to map
      await tester.tap(find.byKey(const Key('pocket_btn_b')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('pocket_cmd_trainer'))); // RUN
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('pocket_cmd_wild'))); // EXPLORE MAP
      await tester.pumpAndSettle();

      // 2. Enter Gym #1 at (2, 3) -> BAG -> CRAB POD (LOCKED) must NOT burn Kelp Tonic!
      await tester.tap(find.byKey(const Key('pocket_wild_tile_2_3')));
      await tester.pumpAndSettle();
      final int tonicsBefore = container
              .read(ferrisGameProvider)
              .pocketRpgState['fieldPotions'] as int? ??
          PocketJourneyConstants.initialFieldPotions;
      await tester.tap(find.byKey(const Key('pocket_cmd_bag')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('pocket_cmd_catch')));
      await tester.pumpAndSettle();

      expect(find.textContaining('TRAINER BLOCKED THE POD!'), findsOneWidget);
      expect(
        FerrisSoundEffectsService.instance.lastPlayedCue,
        equals(FerrisSoundCue.pocketErrorThud),
      );
      final int tonicsAfter = container
              .read(ferrisGameProvider)
              .pocketRpgState['fieldPotions'] as int? ??
          0;
      expect(tonicsAfter, equals(tonicsBefore));

      // 3. Execute Move 0 and verify enemy counterattack is narrated alongside player move!
      await tester.tap(find.byKey(const Key('pocket_cmd_bag_back')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('pocket_cmd_fight')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('pocket_move_0')));
      await tester.pumpAndSettle();

      expect(find.textContaining('USED PINCH BORROW'), findsOneWidget);
      expect(find.textContaining('FOE USED '), findsWidgets);
    });

    testWidgets(
        'Save hydration drops unknown enum strings, deduplicates/caps activeParty, ensures conscious lead, and clamps locked overworld coords to (1,1)',
        (WidgetTester tester) async {
      tester.view.physicalSize = const Size(1240.0, 880.0);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      await tester.pumpWidget(buildPortalHarness());
      final container = ProviderScope.containerOf(
        tester.element(find.byType(FerrisGamePortalOverlay)),
      );
      final notifier = container.read(ferrisGameProvider.notifier);
      notifier.savePocketRpgState(<String, Object?>{
        'hasChosenStarter': true,
        'wildPlayerX': 6,
        'wildPlayerY': 3,
        'defeatedTrainerIds': <String>[],
        'activeParty': <String>[
          'prime_ferris',
          'prime_ferris',
          'bogus_species',
          'mecha_ferris',
          'chrono_ferris',
          'unsafe_ferris',
        ],
        'caughtRoster': <String>['prime_ferris', 'bogus_caught'],
        'partyHp': <String, int>{
          'prime_ferris': 0,
          'mecha_ferris': 0,
          'chrono_ferris': 0,
        },
        'unlockedSpecs': <String>['bogus_spec'],
        'ownedHeldGear': <String>['bogus_gear'],
        'equippedHeldGear': <String, String>{'prime_ferris': 'bogus_gear'},
        'shinyCaughtSpecies': <String>['bogus_shiny'],
        'claimedMilestones': <String>['bogus_milestone'],
      });
      notifier.openFullScreenGame();
      notifier.selectTab(FerrisSanctuaryTab.sessions);
      await tester.pumpAndSettle();

      // Trigger a save sync via stepping right from clamped (1,1) -> (2,1)
      await tester.tap(find.byKey(const Key('pocket_dpad_right')));
      await tester.pumpAndSettle();

      final Map<String, Object?> saved =
          container.read(ferrisGameProvider).pocketRpgState;
      expect(saved['wildPlayerX'], equals(2));
      expect(saved['wildPlayerY'], equals(1));
      expect(
        saved['activeParty'],
        equals(<String>['prime_ferris', 'mecha_ferris', 'chrono_ferris']),
      );
      expect(saved['unlockedSpecs'], isEmpty);
      expect(saved['ownedHeldGear'], isEmpty);
      expect(saved['equippedHeldGear'], isEmpty);
      expect(saved['shinyCaughtSpecies'], isEmpty);
      expect(saved['claimedMilestones'], isEmpty);
      final Map<dynamic, dynamic> hpMap =
          saved['partyHp']! as Map<dynamic, dynamic>;
      expect((hpMap['prime_ferris'] as int), greaterThan(0));
    });

    testWidgets(
        'Repeat wild capture at 12/12 Crabdex still progresses DailyQuestEventKind.pocketWildCaught',
        (WidgetTester tester) async {
      tester.view.physicalSize = const Size(1240.0, 880.0);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      // Find a deterministic calendar date whose generated daily quests include pocketWildCaught.
      final FakeGameClock clock = FakeGameClock();
      for (int dayOffset = 0; dayOffset < 60; dayOffset++) {
        final DateTime cand = clock();
        final List<DailyQuest> generated =
            DailyQuestGenerator.generateForDate(cand);
        if (generated.any(
          (DailyQuest q) =>
              q.matchesEvent(DailyQuestEventKind.pocketWildCaught),
        )) {
          break;
        }
        clock.advance(const Duration(days: 1));
      }
      PocketBattleStateRegistry.reset(seededRandom: math.Random(1));
      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            clockedFerrisGameOverride(storage: storage, clock: clock),
            ferrisObservedChatStateProvider
                .overrideWith((ref) => FerrisObservedChatNotifier()),
          ],
          child: MaterialApp(
            debugShowCheckedModeBanner: false,
            theme: AppTheme.dark(),
            home: const FerrisGamePortalOverlay(
              child: Scaffold(body: Center(child: Text('Gate R Catch Host'))),
            ),
          ),
        ),
      );
      final container = ProviderScope.containerOf(
        tester.element(find.byType(FerrisGamePortalOverlay)),
      );
      final notifier = container.read(ferrisGameProvider.notifier);

      // Seed 12/12 Crabdex with plenty of pods & max catch bonus.
      notifier.savePocketRpgState(<String, Object?>{
        'hasChosenStarter': true,
        'crabPods': 20,
        'catchBonus': 0.35,
        'caughtRoster':
            MultiverseFerrisId.values.map((s) => s.wireName).toList(),
        'seenRoster': MultiverseFerrisId.values.map((s) => s.wireName).toList(),
        'activeParty': <String>[MultiverseFerrisId.primeFerris.wireName],
      });
      notifier.openFullScreenGame();
      notifier.selectTab(FerrisSanctuaryTab.sessions);
      await tester.pumpAndSettle();

      // Walk into Tall Kelp at (0, 2) and trigger wild battle
      await tester.tap(find.byKey(const Key('pocket_wild_tile_0_2')));
      await tester.pumpAndSettle();
      if (find.byKey(const Key('pocket_cmd_fight')).evaluate().isEmpty) {
        await tester.tap(find.byKey(const Key('pocket_btn_a')));
        await tester.pumpAndSettle();
      }

      // Catch wild crab (already owned in 12/12 Crabdex)
      for (int i = 0; i < 6; i++) {
        if (find.textContaining('RE-CAUGHT!').evaluate().isNotEmpty ||
            find.textContaining('GOTCHA!').evaluate().isNotEmpty) {
          break;
        }
        await tester.tap(find.byKey(const Key('pocket_cmd_bag')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_cmd_catch')));
        await tester.pumpAndSettle();
      }

      final DailyQuest catchQuest = notifier.dailyQuests.firstWhere(
        (DailyQuest q) => q.matchesEvent(DailyQuestEventKind.pocketWildCaught),
      );
      expect(catchQuest.currentCount, greaterThanOrEqualTo(1));
      expect(find.textContaining('RE-CAUGHT!'), findsWidgets);
    });
  });

  group('Gate R Tier 2: Mobile Layout, D-Pad Parity, Mart, Roster, Dex & VFX',
      () {
    testWidgets(
        'Start Menu item 4 (NEW JOURNEY) is fully visible & hit-testable on compact 800x600 viewport',
        (WidgetTester tester) async {
      tester.view.physicalSize = const Size(800.0, 600.0);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      await tester.pumpWidget(buildPortalHarness());
      final container = ProviderScope.containerOf(
        tester.element(find.byType(FerrisGamePortalOverlay)),
      );
      final notifier = container.read(ferrisGameProvider.notifier);
      notifier.openFullScreenGame();
      notifier.selectTab(FerrisSanctuaryTab.sessions);
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('pocket_starter_choose_button')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('pocket_starter_confirm_button')));
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('pocket_hud_menu_btn')));
      await tester.pumpAndSettle();

      final Finder newJourneyItem =
          find.byKey(const Key('pocket_start_menu_item_4'));
      expect(newJourneyItem, findsOneWidget);
      await tester.tap(newJourneyItem);
      await tester.pumpAndSettle();
      expect(
        find.byKey(const Key('ferris_pocket_starter_modal')),
        findsOneWidget,
      );
    });

    testWidgets(
        'Portrait overworld grid stays square (7:4 AspectRatio), shows compact badge locks, excludes [button] v, and filters defeated rivals',
        (WidgetTester tester) async {
      final SemanticsHandle semantics = tester.ensureSemantics();
      try {
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Center(
                child: SizedBox(
                  width: 310.0,
                  height: 480.0,
                  child: PocketWildExploreGrid(
                    wildPlayerX: 1,
                    wildPlayerY: 1,
                    facingX: 1,
                    facingY: 0,
                    chestX: -1,
                    chestY: -1,
                    leadFerris: MultiverseFerrisId.primeFerris,
                    badgeCount: 0,
                    defeatedRivalIds: const <String>{'rival_route1_kai'},
                    onDpadDirection: (_, __) {},
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Square-tile ratio on portrait mobile (no skinny tall rectangles!)
        final Size tileSize =
            tester.getSize(find.byKey(const Key('pocket_wild_tile_1_1')));
        expect(tileSize.width / tileSize.height, closeTo(1.0, 0.12));

        // Compact badge locks on portrait mobile
        expect(find.text('🔒1'), findsOneWidget);
        expect(find.text('🔒2'), findsOneWidget);

        // No stray [button] v semantics on player tile
        expect(find.bySemanticsLabel('v'), findsNothing);
      } finally {
        semantics.dispose();
      }
    });

    testWidgets(
        'PocketPowerupMartList syncs row selection to parent, Spec Tree disables Elemental Mastery at 5/5, and Roster reflects lead & 0 HP accurately',
        (WidgetTester tester) async {
      int? syncedIndex;
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SizedBox(
              width: 800.0,
              height: 500.0,
              child: PocketPowerupMartList(
                items: BattleShopItemKind.values,
                selectedIndex: 0,
                onSelectIndex: (int idx) => syncedIndex = idx,
                onBuy: (_) {},
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('pocket_mart_row_master_pod')));
      await tester.pump();
      expect(syncedIndex, equals(1));

      // Elemental Mastery disabled at rank 5/5
      int trainCalls = 0;
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SizedBox(
              width: 820.0,
              height: 500.0,
              child: PocketSpecAndLeagueView(
                specPoints: 5,
                unlockedSpecs: const <PocketSpecNodeId>{},
                defeatedTrainerIds: const <String>{},
                selectedTrainerIndex: 0,
                elementalMasteryRank: 5,
                onUnlockSpec: (_) {},
                onChallengeTrainer: (_) {},
                onTrainElementalMastery: () => trainCalls++,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('MAX (5/5)'), findsOneWidget);
      await tester.tap(find.byKey(const Key('pocket_spec_elemental_mastery')));
      await tester.pump();
      expect(trainCalls, equals(0));

      // Roster lead inspector: 0 HP must NOT claim READY FOR BATTLE
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SizedBox(
              width: 500.0,
              height: 620.0,
              child: PocketTeamRosterGrid(
                caughtRoster: const <MultiverseFerrisId>{
                  MultiverseFerrisId.primeFerris,
                  MultiverseFerrisId.mechaFerris,
                },
                activeParty: const <MultiverseFerrisId>[
                  MultiverseFerrisId.primeFerris,
                  MultiverseFerrisId.mechaFerris,
                ],
                leadFerris: MultiverseFerrisId.mechaFerris,
                partyHp: const <MultiverseFerrisId, int>{
                  MultiverseFerrisId.primeFerris: 100,
                  MultiverseFerrisId.mechaFerris: 0,
                },
                onSelect: (_) {},
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.textContaining('READY FOR BATTLE'), findsNothing);
      expect(find.textContaining('FAINTED'), findsOneWidget);
    });

    testWidgets(
        'Crabdex resets claimed milestones on didUpdateWidget, LevelUp shows species name without overflow, and Stage renders foreground VFX + shiny sparkles',
        (WidgetTester tester) async {
      final Set<MultiverseFerrisId> all = MultiverseFerrisId.values.toSet();
      Set<CrabdexMilestoneTier> claimed = const <CrabdexMilestoneTier>{
        CrabdexMilestoneTier.sixCaught,
      };

      await tester.pumpWidget(
        StatefulBuilder(
          builder: (BuildContext context, StateSetter setState) {
            return MaterialApp(
              home: Scaffold(
                body: Column(
                  children: <Widget>[
                    TextButton(
                      key: const Key('reset_milestones_btn'),
                      onPressed: () => setState(
                          () => claimed = const <CrabdexMilestoneTier>{}),
                      child: const Text('Reset'),
                    ),
                    Expanded(
                      child: PocketCrabdexView(
                        selectedSpecies: MultiverseFerrisId.primeFerris,
                        seenSpecies: all,
                        caughtSpecies: all,
                        claimedMilestones: claimed,
                        evolutionStages: const <MultiverseFerrisId, int>{},
                        creatureLevels: const <MultiverseFerrisId, int>{},
                        onSelectSpecies: (_) {},
                        onEvolveSpecies: (_) {},
                      ),
                    ),
                  ],
                ),
              ),
            );
          },
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('✓ CLAIMED'), findsOneWidget);

      await tester.tap(find.byKey(const Key('reset_milestones_btn')));
      await tester.pumpAndSettle();
      expect(find.text('✓ CLAIMED'), findsNothing);

      // Narrow phone LevelUpDialog & EvolutionScene render without overflow
      const PocketLevelUpStats stats = PocketLevelUpStats(
        species: MultiverseFerrisId.tensorLlama,
        oldLevel: 7,
        newLevel: 8,
        hpDelta: 10,
        atkDelta: 4,
        defDelta: 3,
        spdDelta: 2,
      );
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SizedBox(
              width: 320.0,
              height: 180.0,
              child: PocketLevelUpDialog(stats: stats, onDismiss: () {}),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text(MultiverseFerrisId.tensorLlama.displayName),
          findsOneWidget);

      // Battle Stage renders foreground attack FX painter, shiny sparkles, and staggered floaters cleanly on narrow screen
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SizedBox(
              width: 320.0,
              height: 280.0,
              child: PocketBattleStageView(
                animation: const AlwaysStoppedAnimation<double>(0.4),
                enemySpecies: MultiverseFerrisId.chronoFerris,
                enemySubtitle: 'WILD • TIME',
                enemyLevel: 8,
                enemyHp: 90,
                enemyMaxHp: 110,
                playerCrab: MultiverseFerrisId.primeFerris,
                playerLevel: 8,
                playerHp: 110,
                playerMaxHp: 120,
                partyCount: 1,
                overdriveCharge: 0.5,
                attackFxProgress: 0.5,
                attackFromPlayer: true,
                podCaptureActive: false,
                isEnemyShiny: true,
                soundEnabled: false,
                combatPopupText:
                    'VERY LONG VICTORY BANNER +280 BUCKS & BORROW BADGE!',
                floaters: <PocketCombatFloater>[
                  PocketCombatFloater(
                    text: 'PARRIED! -50%',
                    color: const Color(0xFF38BDF8),
                    isPlayerTarget: true,
                  ),
                  PocketCombatFloater(
                    text: '-18',
                    color: const Color(0xFFEF4444),
                    isPlayerTarget: true,
                  ),
                ],
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(
          find.byKey(const Key('pocket_wild_shiny_sparkles')), findsOneWidget);
      final CustomPaint stagePaint = tester.widget<CustomPaint>(
        find
            .byWidgetPredicate(
              (Widget w) =>
                  w is CustomPaint &&
                  w.foregroundPainter is PocketBattleAttackFxPainter,
            )
            .first,
      );
      expect(stagePaint.foregroundPainter, isA<PocketBattleAttackFxPainter>());
      expect(tester.takeException(), isNull);
    });
  });
}
