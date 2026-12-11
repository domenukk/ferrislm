import 'dart:io';
import 'dart:math' as math;

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_arcade_games_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_game_portal_overlay.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_battle_stage_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_battle_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_journey_types.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_mart_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_postgame_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_spec_tree_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_welcome_back_card.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';
import 'ferris_game_test_harness.dart';

DateTime _findDateWithQuestSuffix(String templateSuffix) {
  for (int day = 1; day <= 60; day++) {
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
  late Directory tempDir;
  late FerrisSessionStorage storage;
  late FakeGameClock clock;

  setUp(() {
    tempDir = Directory.systemTemp.createTempSync('ferris_polish_test_');
    storage = FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
    clock = FakeGameClock();
    PocketBattleStateRegistry.reset(seededRandom: math.Random(17));
  });

  tearDown(() {
    if (tempDir.existsSync()) {
      tempDir.deleteSync(recursive: true);
    }
  });

  group('P1-12: Arcade arcadePearlsCaughtThisRun persistence & wave integrity',
      () {
    test(
      'Persists arcadePearlsCaughtThisRun across JSON round-trip and resets on reset/new game',
      () {
        final container = ProviderContainer(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            clockedFerrisGameOverride(storage: storage, clock: clock),
          ],
        );
        addTearDown(container.dispose);

        final notifier = container.read(ferrisGameProvider.notifier);
        expect(
          container.read(ferrisGameProvider).arcadePearlsCaughtThisRun,
          equals(0),
        );

        // High fever score (120+) from only 2 caught pearls must keep count == 2
        notifier.commitArcadeCatcherOutcome(
          rawScoreDelta: 150,
          caughtCount: 2,
          xpDelta: 20,
          happinessDelta: 0.04,
          hitHazard: false,
          liveItems: const <FallingArcadeItem>[],
          liveCatcherX: 0.5,
        );
        final FerrisGameState afterCatch = container.read(ferrisGameProvider);
        expect(afterCatch.catcherScore, greaterThanOrEqualTo(150));
        expect(afterCatch.arcadePearlsCaughtThisRun, equals(2));

        // JSON serialization & restore preserve arcadePearlsCaughtThisRun
        final Map<String, Object?> saved = afterCatch.toPersistentJson();
        expect(
          saved[FerrisGameState.jsonKeyArcadePearlsCaughtThisRun],
          equals(2),
        );
        final FerrisGameState restored =
            const FerrisGameState(gridTiles: <ReefTile>[])
                .applyPersistentJson(saved);
        expect(restored.arcadePearlsCaughtThisRun, equals(2));

        // Reset run clears arcadePearlsCaughtThisRun
        notifier.resetArcadeCatcherRun();
        expect(
          container.read(ferrisGameProvider).arcadePearlsCaughtThisRun,
          equals(0),
        );

        // Catch again, then startNewGame resets to 0
        notifier.commitArcadeCatcherOutcome(
          rawScoreDelta: 80,
          caughtCount: 5,
          xpDelta: 10,
          happinessDelta: 0.02,
          hitHazard: false,
          liveItems: const <FallingArcadeItem>[],
          liveCatcherX: 0.5,
        );
        expect(
          container.read(ferrisGameProvider).arcadePearlsCaughtThisRun,
          equals(5),
        );
        notifier.startNewGame();
        expect(
          container.read(ferrisGameProvider).arcadePearlsCaughtThisRun,
          equals(0),
        );
      },
    );

    testWidgets(
      'Switching tabs away from Arcade and back does not skip waves from high score',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1240.0, 880.0);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            ferrisSessionStorageProvider.overrideWithValue(storage),
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (base) => base.copyWith(
                isOverlayOpen: true,
                activeTab: FerrisSanctuaryTab.arcade,
                catcherScore: 240,
                arcadePearlsCaughtThisRun: 3,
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
                body: FerrisGamePortalOverlay(child: SizedBox.shrink()),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 3 caught pearls => Wave 1 (not 240 ~/ 12 = 20 => Wave 3!)
        expect(find.textContaining('W1'), findsWidgets);
        expect(find.textContaining('W3'), findsNothing);

        // Switch away to Cozy Den and back to Arcade
        final notifier = container.read(ferrisGameProvider.notifier);
        notifier.selectTab(FerrisSanctuaryTab.sanctuary);
        await tester.pumpAndSettle();
        notifier.selectTab(FerrisSanctuaryTab.arcade);
        await tester.pumpAndSettle();

        expect(find.textContaining('W1'), findsWidgets);
        expect(find.textContaining('W3'), findsNothing);
      },
    );
  });

  group('P2-18: Paid perks, held gear, milestone crown, mastery DEF & hazard',
      () {
    test(
      'Thermal Heatsink halves burn damage and boosts Cryo/Mecha moves +15% only',
      () {
        expect(
          PocketCombatCalculator.calculateBurnDamage(100),
          equals(10),
        );
        expect(
          PocketCombatCalculator.calculateBurnDamage(
            100,
            hasThermalHeatsink: true,
          ),
          equals(5),
        );

        const MultiverseMove cryoMove = MultiverseMove(
          name: 'GLACIER CLAW',
          type: MultiverseSpecialtyType.cryoZeroCost,
          category: MoveCategory.physical,
          power: 50,
          effectTag: 'CRYO',
        );
        const MultiverseMove mechaMove = MultiverseMove(
          name: 'FOCUS BEAM',
          type: MultiverseSpecialtyType.quantumSimd,
          category: MoveCategory.special,
          power: 50,
          effectTag: 'MECHA',
        );
        const MultiverseMove rustMove = MultiverseMove(
          name: 'PINCH BORROW',
          type: MultiverseSpecialtyType.rustCore,
          category: MoveCategory.physical,
          power: 50,
          effectTag: 'RUST',
        );

        int calc(MultiverseMove move, bool heatsink) =>
            PocketCombatCalculator.calculatePlayerDamage(
              move: move,
              attacker: MultiverseFerrisId.primeFerris,
              attackerLevel: 12,
              attackerStage: 2,
              defender: MultiverseFerrisId.chronoFerris,
              defenderLevel: 12,
              defenderStage: 2,
              permAtkBonus: 0.0,
              battleAtkBuff: 0.0,
              unlockedSpecs: const <PocketSpecNodeId>{},
              playerAtkStage: 0,
              enemyDefStage: 0,
              playerStatus: null,
              enemyMutexGuarded: false,
              happyMoodBonus: 1.0,
              overdriveCharge: 0.0,
              masteryRank: 0,
              hasThermalHeatsink: heatsink,
            );

        expect(calc(cryoMove, true), greaterThan(calc(cryoMove, false)));
        expect(calc(mechaMove, true), greaterThan(calc(mechaMove, false)));
        expect(calc(rustMove, true), equals(calc(rustMove, false)));
      },
    );

    test(
      'Elemental Mastery rank reduces incoming enemy damage in calculateEnemyDamage',
      () {
        const MultiverseMove foeMove = MultiverseMove(
          name: 'ANVIL CRUSH',
          type: MultiverseSpecialtyType.volcanicForge,
          category: MoveCategory.physical,
          power: 55,
          effectTag: 'MAGMA',
        );

        final int rank0Dmg = PocketCombatCalculator.calculateEnemyDamage(
          enemyMove: foeMove,
          enemySpecies: MultiverseFerrisId.magmaFerris,
          enemyLevel: 14,
          enemyEvolutionStage: 2,
          defender: MultiverseFerrisId.primeFerris,
          defenderLevel: 12,
          defenderStage: 1,
          permDefBonus: 0.0,
          unlockedSpecs: const <PocketSpecNodeId>{},
          enemyAtkStage: 0,
          playerDefStage: 0,
          enemyStatus: null,
          playerMutexGuarded: false,
          masteryRank: 0,
        );

        final int rank5Dmg = PocketCombatCalculator.calculateEnemyDamage(
          enemyMove: foeMove,
          enemySpecies: MultiverseFerrisId.magmaFerris,
          enemyLevel: 14,
          enemyEvolutionStage: 2,
          defender: MultiverseFerrisId.primeFerris,
          defenderLevel: 12,
          defenderStage: 1,
          permDefBonus: 0.0,
          unlockedSpecs: const <PocketSpecNodeId>{},
          enemyAtkStage: 0,
          playerDefStage: 0,
          enemyStatus: null,
          playerMutexGuarded: false,
          masteryRank: 5,
        );

        expect(rank5Dmg, lessThan(rank0Dmg));
      },
    );

    testWidgets(
      'Wild scout raises wild level, Herbal Infusion adds Mart tonics, held gear blocks re-buy & isolates to equipped crab, and Crabdex 12 unlocks rustCrown',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1240.0, 880.0);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final DateTime questDate =
            _findDateWithQuestSuffix('pocket_combat_damage');
        final FakeGameClock questClock = FakeGameClock()
          ..advance(questDate.difference(clock()));
        final List<String> all12Wire =
            MultiverseFerrisId.values.map((s) => s.wireName).toList();
        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            ferrisSessionStorageProvider.overrideWithValue(storage),
            seededFerrisGameOverride(
              storage: storage,
              clock: questClock,
              seed: (base) => base.copyWith(
                isOverlayOpen: true,
                activeTab: FerrisSanctuaryTab.sessions,
                computeTokens: 0,
                unlockedHats: const <FerrisHatVariant>{FerrisHatVariant.none},
                researchLevels: const <ReefResearchPerk, int>{
                  ReefResearchPerk.pocketWildScout: 2, // +4 wild level
                  ReefResearchPerk.pocketFieldPotions: 2, // +2 extra tonics
                },
                pocketRpgState: <String, Object?>{
                  'hasChosenStarter': true,
                  'shellBucks': 500,
                  'fieldPotions': 2,
                  'crabPods': 5,
                  'activeParty': <String>['prime_ferris', 'mecha_ferris'],
                  'caughtRoster': all12Wire,
                  'seenRoster': all12Wire,
                  'creatureLevels': <String, int>{
                    'prime_ferris': 5,
                    'mecha_ferris': 5,
                  },
                },
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: FerrisPocketBattleView(random: math.Random(11)),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Open Shell Mart at (1, 0): buy Kelp Tonic -> +4 potions (2 base + 2 research)
        await tester.tap(find.byKey(const Key('pocket_wild_tile_1_0')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_mart_buy_kelp_potion')));
        await tester.pumpAndSettle();
        expect(
          container.read(ferrisGameProvider).pocketRpgState['fieldPotions'],
          equals(6),
        );
        expect(find.textContaining('+4 TONIC IN BAG'), findsOneWidget);

        // 2. Buy Overdrive Battery ($200) -> bucks go 460 -> 260; second buy blocked (still 260)
        final Finder batteryBuyBtn =
            find.byKey(const Key('pocket_mart_buy_overdrive_battery'));
        await tester.ensureVisible(batteryBuyBtn);
        await tester.tap(batteryBuyBtn);
        await tester.pumpAndSettle();
        expect(
          container.read(ferrisGameProvider).pocketRpgState['shellBucks'],
          equals(260),
        );
        await tester.tap(batteryBuyBtn);
        await tester.pumpAndSettle();
        expect(
          container.read(ferrisGameProvider).pocketRpgState['shellBucks'],
          equals(260),
        );

        // 3. Open Crabdex via Start Menu and claim 12-caught milestone -> unlocks rustCrown
        //    and does NOT credit pocketSuperEffective or pocketBattleWon!
        await tester.tap(find.byKey(const Key('pocket_hud_menu_btn')));
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(
            Key('pocket_start_menu_item_${PocketStartMenuItem.crabdex.index}'),
          ),
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_crabdex_claim_12')));
        await tester.pumpAndSettle();

        final FerrisGameState afterMilestone =
            container.read(ferrisGameProvider);
        expect(
          afterMilestone.unlockedHats.contains(FerrisHatVariant.rustCrown),
          isTrue,
        );
        final notifier = container.read(ferrisGameProvider.notifier);
        expect(
          notifier.dailyQuests
              .firstWhere((q) => q.id.endsWith('_pocket_combat_damage'))
              .currentCount,
          equals(0),
        );

        // 4. Switch to unequipped Mecha-Ferris (lead index 1) and spawn wild encounter in Kelp:
        //    - Wild enemy level should be 5 + 4 = 9 (from pocketWildScout rank 2)
        //    - Unequipped Mecha-Ferris should NOT inherit primeFerris's Overdrive Battery (OD == 0%)
        await tester.tap(find.byKey(const Key('pocket_hud_map_btn')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_wild_tile_0_0')));
        await tester.pumpAndSettle();
        await tester.tap(find.textContaining('MECHA-FERRIS').first);
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('pocket_wild_tile_0_2')));
        await tester.pumpAndSettle();
        if (find.byKey(const Key('pocket_cmd_fight')).evaluate().isEmpty) {
          await tester.tap(find.byKey(const Key('pocket_btn_a')));
          await tester.pumpAndSettle();
        }

        // Enemy level should reflect +4 wildLevelOffset (:L9) and unequipped crab OD == 0.0
        final PocketBattleStageView stage =
            tester.widget<PocketBattleStageView>(
          find.byType(PocketBattleStageView),
        );
        expect(stage.enemyLevel, equals(9));
        expect(find.text(':L9'), findsOneWidget);
        expect(stage.overdriveCharge, equals(0.0));

        // 5. Set playerTracepointHazard and switch party crab -> incoming crab takes chip damage!
        PocketBattleStateRegistry.playerTracepointHazard = true;
        final Map<Object?, Object?> hpBeforeSwitch = container
            .read(ferrisGameProvider)
            .pocketRpgState['partyHp']! as Map<Object?, Object?>;
        final int primeHpBefore = hpBeforeSwitch['prime_ferris']! as int;
        await tester.tap(find.byKey(const Key('pocket_cmd_wild')));
        await tester.pumpAndSettle();
        await tester.tap(find.textContaining('PRIME FERRIS').first);
        await tester.pumpAndSettle();

        final Map<Object?, Object?> hpAfterSwitch = container
            .read(ferrisGameProvider)
            .pocketRpgState['partyHp']! as Map<Object?, Object?>;
        final int primeHpAfter = hpAfterSwitch['prime_ferris']! as int;
        expect(primeHpAfter, lessThan(primeHpBefore));
        expect(find.textContaining('EBPF TRACEPOINT TRIPPED!'), findsOneWidget);
      },
    );
  });

  group('P2-19: Welcome Back energy refill + HUD refresh', () {
    test(
      'openFullScreenGame applies wall-clock energy regen so state.energy matches advertised refill',
      () {
        final container = ProviderContainer(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (base) => base.copyWith(energy: 0.25, happiness: 0.80),
            ),
          ],
        );
        addTearDown(container.dispose);

        final notifier = container.read(ferrisGameProvider.notifier);
        final DateTime t0 = DateTime.utc(2026, 10, 1, 12, 0, 0);
        notifier.openFullScreenGame(nowOverride: t0);
        notifier.pauseAndMinimizeToChat(nowOverride: t0);

        // 10 minutes away -> +0.50 energy (0.25 -> 0.75) with pending chat activity
        notifier.recordStreamingActivityWhileInactive(
          tokens: 100,
          durationSeconds: 10,
        );
        final DateTime t10Min = t0.add(const Duration(minutes: 10));
        notifier.openFullScreenGame(nowOverride: t10Min);

        final FerrisGameState after = container.read(ferrisGameProvider);
        final WelcomeBackReport? report =
            container.read(welcomeBackReportProvider);
        expect(after.energy, closeTo(0.75, 0.001));
        expect(report, isNotNull);
        expect(report!.energyRefilled, closeTo(0.50, 0.001));
      },
    );

    testWidgets(
      'Dismissing Welcome Back report immediately hides top-bar icon and mood HUD refreshes on happiness updates',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1240.0, 880.0);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            ferrisSessionStorageProvider.overrideWithValue(storage),
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (base) => base.copyWith(
                activeTab: FerrisSanctuaryTab.foundry,
                energy: 0.30,
                happiness: 0.60,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        final notifier = container.read(ferrisGameProvider.notifier);
        final DateTime t0 = DateTime.utc(2026, 10, 1, 12, 0, 0);
        notifier.openFullScreenGame(nowOverride: t0);
        notifier.pauseAndMinimizeToChat(nowOverride: t0);
        // Return after 20 min with ZERO waited streaming rewards -> report has 0 waited rewards
        notifier.openFullScreenGame(
          nowOverride: t0.add(const Duration(minutes: 20)),
          initialTab: FerrisSanctuaryTab.foundry,
        );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: FerrisGamePortalOverlay(child: SizedBox.shrink()),
              ),
            ),
          ),
        );
        await tester.pump();

        final Finder welcomeBtn = find.byKey(
          const Key(FerrisGamePortalConstants.welcomeBackButtonKey),
        );
        expect(welcomeBtn, findsOneWidget);

        // Open card & claim/dismiss -> icon MUST disappear immediately
        await tester.tap(welcomeBtn);
        await tester.pumpAndSettle();
        await tester
            .tap(find.byKey(FerrisWelcomeBackCardConstants.claimButtonKey));
        await tester.pumpAndSettle();

        expect(welcomeBtn, findsNothing);

        // Verify top-bar Mood % updates when happiness changes (e.g. feed/care)
        final int moodBeforePct =
            (container.read(ferrisGameProvider).happiness * 100).round();
        expect(find.text('$moodBeforePct%'), findsOneWidget);
        notifier.performCompanionAction(FerrisCompanionAction.petHead);
        await tester.pump();
        final int moodAfterPct =
            (container.read(ferrisGameProvider).happiness * 100).round();
        expect(moodAfterPct, greaterThan(moodBeforePct));
        expect(find.text('$moodAfterPct%'), findsOneWidget);
        await tester.pump(const Duration(seconds: 5));
      },
    );
  });

  group('P2-22 remainder: Pocket Crabs UX, badge cap, stale copy & SE quest',
      () {
    testWidgets(
      'Shell Mart row tap inspects first, Buy button or second tap on selected row buys, and Bliss copy matches mechanics',
      (WidgetTester tester) async {
        final List<dynamic> bought = <dynamic>[];

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 800.0,
                height: 500.0,
                child: PocketPowerupMartList(
                  items: BattleShopItemKind.values,
                  selectedIndex: 0,
                  shellBucks: 500,
                  sanctuaryMood: 0.85,
                  onBuy: bought.add,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Stale copy fixed
        expect(
          find.text('SANCTUARY BLISS: +15% DMG • +6% CATCH'),
          findsOneWidget,
        );
        expect(find.textContaining('+20% STARTING OD'), findsNothing);

        // Tap unselected item 1 name (row tap) -> inspects without buying!
        await tester.tap(find.text(BattleShopItemKind.masterCrabPod.name));
        await tester.pump();
        expect(bought, isEmpty);
        expect(
          find.textContaining('> ${BattleShopItemKind.masterCrabPod.name}:'),
          findsOneWidget,
        );

        // Second tap on now-selected row buys it
        await tester.tap(find.text(BattleShopItemKind.masterCrabPod.name));
        await tester.pump();
        expect(bought, equals(<dynamic>[BattleShopItemKind.masterCrabPod]));

        // Tapping Buy button directly on unselected item 2 buys immediately
        await tester
            .tap(find.byKey(const Key('pocket_mart_buy_zero_cost_armor')));
        await tester.pump();
        expect(
          bought,
          equals(<dynamic>[
            BattleShopItemKind.masterCrabPod,
            BattleShopItemKind.zeroCostPlating,
          ]),
        );
      },
    );

    testWidgets(
      'Spec/League boss pill inspects first, second tap/Challenge starts battle, badge counter caps at 8/8, and Magnet copy shows +12% CATCH',
      (WidgetTester tester) async {
        int? challenged;
        final Set<String> all8Plus3Rematch = <String>{
          for (final t in RivalTrainerSpec.allTrainers) t.id,
          PocketRematchLeague.rematchTrainers[0].id,
          PocketRematchLeague.rematchTrainers[1].id,
          PocketRematchLeague.rematchTrainers[2].id,
        };

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 860.0,
                height: 520.0,
                child: PocketSpecAndLeagueView(
                  specPoints: 2,
                  unlockedSpecs: const <PocketSpecNodeId>{
                    PocketSpecNodeId.fieldMagnetPod,
                  },
                  defeatedTrainerIds: all8Plus3Rematch,
                  selectedTrainerIndex: 0,
                  onUnlockSpec: (_) {},
                  onChallengeTrainer: (int idx) => challenged = idx,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Standard badge counter must show B: 8/8, never B: 11/8!
        expect(find.text('B: 8/8'), findsOneWidget);
        expect(find.text('B: 11/8'), findsNothing);

        // Active bonus summary reflects true +12% CATCH (not +40% CATCH)
        expect(find.textContaining('+12% CATCH'), findsWidgets);
        expect(find.textContaining('+40% CATCH'), findsNothing);

        // First tap on unselected unlocked boss pill (index 1: Kaito) selects/inspects only
        await tester
            .tap(find.byKey(const Key('pocket_challenge_trainer_kaito')));
        await tester.pumpAndSettle();
        expect(challenged, isNull);
        expect(find.text('WAUWOBOT & TUX'), findsOneWidget);

        // Second tap on now-selected unlocked boss pill starts battle
        await tester
            .tap(find.byKey(const Key('pocket_challenge_trainer_kaito')));
        await tester.pumpAndSettle();
        expect(challenged, equals(1));
      },
    );

    test('Logbook First Badge description names Vaswani & Dash (not Bea)', () {
      expect(
        FerrisLogbookConstants.descPocketFirstGym,
        contains('Vaswani & Dash'),
      );
      expect(
        FerrisLogbookConstants.descPocketFirstGym,
        isNot(contains('Gym Leader Bea')),
      );
    });

    testWidgets(
      'pocketSuperEffective quest increments on actual super-effective battle hits',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1240.0, 880.0);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final DateTime questDate =
            _findDateWithQuestSuffix('pocket_combat_damage');
        final FakeGameClock questClock = FakeGameClock()
          ..advance(questDate.difference(clock()));
        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            ferrisSessionStorageProvider.overrideWithValue(storage),
            seededFerrisGameOverride(
              storage: storage,
              clock: questClock,
              seed: (base) => base.copyWith(
                isOverlayOpen: true,
                activeTab: FerrisSanctuaryTab.sessions,
                pocketRpgState: <String, Object?>{
                  'hasChosenStarter': true,
                  'activeParty': <String>['prime_ferris'],
                  'caughtRoster': <String>['prime_ferris'],
                  'seenRoster': <String>['prime_ferris'],
                  'creatureLevels': <String, int>{'prime_ferris': 10},
                },
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: FerrisPocketBattleView(random: math.Random(1)),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Challenge Gym 1 (leads with Cryo-Ferris; Prime Ferris Move 0 PINCH BORROW is RUST = 2x vs CRYO!)
        await tester.tap(find.byKey(const Key('pocket_wild_tile_2_3')));
        await tester.pumpAndSettle();

        final notifier = container.read(ferrisGameProvider.notifier);
        expect(
          notifier.dailyQuests
              .firstWhere((q) => q.id.endsWith('_pocket_combat_damage'))
              .currentCount,
          equals(0),
        );

        await tester.tap(find.byKey(const Key('pocket_cmd_fight')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_move_0')));
        await tester.pumpAndSettle();

        expect(
          notifier.dailyQuests
              .firstWhere((q) => q.id.endsWith('_pocket_combat_damage'))
              .currentCount,
          equals(1),
        );
      },
    );
  });

  group('P3-24: Cozy Den cooldown wiggle on direct stage tap', () {
    testWidgets(
      'Tapping Ferris on stage during Cuddle cooldown plays visual wiggle & heart burst without granting rewards',
      (WidgetTester tester) async {
        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            ferrisSessionStorageProvider.overrideWithValue(storage),
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (base) => base.copyWith(
                energy: 0.90,
                happiness: 0.60,
                xp: 0,
                computeTokens: 50,
                goldenSparks: 10,
                petInteractionsCount: 0,
              ),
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

        final Finder mascotTarget = find.byKey(
          const Key(FerrisSanctuaryCareConstants.mascotTouchTargetKey),
        );
        expect(mascotTarget, findsOneWidget);

        // First tap performs normal Cuddle (grants XP & enters cooldown)
        await tester.tap(mascotTarget);
        await tester.pump();
        final FerrisGameState afterFirst = container.read(ferrisGameProvider);
        expect(afterFirst.petInteractionsCount, equals(1));
        expect(afterFirst.xp, greaterThan(0));

        // Second tap immediately on stage during Cuddle cooldown triggers wiggle without rewards
        await tester.tap(mascotTarget);
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 50));

        final Transform wiggleTransform = tester.widget<Transform>(
          find.byKey(
            const Key(FerrisSanctuaryCareConstants.cooldownWiggleTransformKey),
          ),
        );
        expect(wiggleTransform.transform, isNot(equals(Matrix4.identity())));

        final SanctuaryHaloStagePainter haloPainter = tester
            .widgetList<CustomPaint>(find.byType(CustomPaint))
            .map((CustomPaint cp) => cp.painter)
            .whereType<SanctuaryHaloStagePainter>()
            .single;
        expect(haloPainter.tapBursts.length, equals(2));

        final FerrisGameState afterCooldownTap =
            container.read(ferrisGameProvider);
        expect(afterCooldownTap.petInteractionsCount, equals(1));
        expect(afterCooldownTap.xp, equals(afterFirst.xp));
        expect(
            afterCooldownTap.computeTokens, equals(afterFirst.computeTokens));
        expect(afterCooldownTap.goldenSparks, equals(afterFirst.goldenSparks));
        expect(
          find.byKey(const Key(FerrisSanctuaryCareConstants.comboStreakKey)),
          findsNothing,
        );

        await tester.pump(const Duration(seconds: 5));
      },
    );
  });
}
