import 'dart:io';
import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_game_portal_overlay.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_battle_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_starter_modal.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/services/ferris_sound_effects.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

Future<void> _loadRealFonts() async {
  final Directory cacheDir =
      File(Platform.resolvedExecutable).parent.parent.parent;
  final String fontRoot =
      (Directory("${cacheDir.path}/material_fonts").existsSync()
          ? "${cacheDir.path}/material_fonts"
          : "${cacheDir.path}/artifacts/material_fonts");
  final File regularFile = File('$fontRoot/Roboto-Regular.ttf');
  final File boldFile = File('$fontRoot/Roboto-Bold.ttf');
  final File iconsFile = File('$fontRoot/MaterialIcons-Regular.otf');

  if (regularFile.existsSync()) {
    for (final String family in <String>[
      'Roboto',
      'FlutterTest',
      'JetBrains Mono',
      'monospace'
    ]) {
      final FontLoader loader = FontLoader(family)
        ..addFont(
          Future<ByteData>.value(
            ByteData.sublistView(regularFile.readAsBytesSync()),
          ),
        );
      if (boldFile.existsSync()) {
        loader.addFont(
          Future<ByteData>.value(
            ByteData.sublistView(boldFile.readAsBytesSync()),
          ),
        );
      }
      await loader.load();
    }
  }
  if (iconsFile.existsSync()) {
    final FontLoader icons = FontLoader('MaterialIcons')
      ..addFont(
        Future<ByteData>.value(
          ByteData.sublistView(iconsFile.readAsBytesSync()),
        ),
      );
    await icons.load();
  }
}

Future<void> _savePng({
  required WidgetTester tester,
  required GlobalKey boundaryKey,
  required String path,
}) async {
  await tester.pump(const Duration(milliseconds: 32));
  await tester.runAsync(() async {
    final RenderRepaintBoundary boundary = boundaryKey.currentContext!
        .findRenderObject()! as RenderRepaintBoundary;
    final ui.Image image = await boundary.toImage(pixelRatio: 1.5);
    final ByteData? bytes =
        await image.toByteData(format: ui.ImageByteFormat.png);
    image.dispose();
    if (bytes != null) {
      final File f = File(path);
      f.parent.createSync(recursive: true);
      await f.writeAsBytes(bytes.buffer.asUint8List(), flush: true);
    }
  });
}

void main() {
  late Directory tempDir;
  late FerrisSessionStorage storage;

  setUp(() {
    tempDir = Directory.systemTemp.createTempSync('ferris_pocket_battle_test_');
    storage = FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
  });

  tearDown(() {
    if (tempDir.existsSync()) {
      tempDir.deleteSync(recursive: true);
    }
  });

  Widget buildOverlayHarness({GlobalKey? boundaryKey}) {
    final Widget overlay = FerrisGamePortalOverlay(
      child: const Scaffold(body: Center(child: Text('Chat Host'))),
    );
    return ProviderScope(
      overrides: <Override>[
        ferrisSessionStorageProvider.overrideWithValue(storage),
        ferrisObservedChatStateProvider
            .overrideWith((ref) => FerrisObservedChatNotifier()),
      ],
      child: MaterialApp(
        debugShowCheckedModeBanner: false,
        theme: AppTheme.dark(),
        home: boundaryKey != null
            ? RepaintBoundary(key: boundaryKey, child: overlay)
            : overlay,
      ),
    );
  }

  group(
      'Pocket Crabs Game Boy Battle Mode, SVG Ferrises & Keyboard Playability',
      () {
    test(
      'All 12 MultiverseFerrisId species (8 Crabs + 4 Non-Crabs), 3-stage evolutions, Top 4 portraits, and 8-type effectiveness matrix are valid',
      () {
        expect(MultiverseFerrisId.values.length, equals(12));
        final nonCrabs = MultiverseFerrisId.values
            .where((s) => s.archetype != CreatureArchetype.crab)
            .toList();
        expect(
          nonCrabs,
          containsAll(<MultiverseFerrisId>[
            MultiverseFerrisId.tensorLlama,
            MultiverseFerrisId.dartRaptor,
            MultiverseFerrisId.kernelPenguin,
            MultiverseFerrisId.channelGopher,
          ]),
        );

        for (final species in MultiverseFerrisId.values) {
          expect(species.moves.length, equals(3));
          expect(species.allFourMoves.length, equals(4));
          expect(
            species.ultimateMove.category,
            equals(MoveCategory.special),
          );
          expect(species.movesForStage(1).length, equals(3));
          expect(species.movesForStage(3).length, equals(4));
          expect(species.evolutionChain.length, equals(3));
          expect(species.baseHp, greaterThan(80));
          expect(species.baseSpc, greaterThan(20));
          expect(species.baseXpYield, greaterThanOrEqualTo(45));
          expect(species.realityCode, startsWith('R-'));

          for (int stage = 1; stage <= 3; stage++) {
            final ui.PictureRecorder recorder = ui.PictureRecorder();
            final Canvas canvas = Canvas(recorder);
            final painter = FerrisMultiverseSvgPainter(
              species: species,
              phase: 0.4,
              retroLcdTint: true,
              evolutionStage: stage,
            );
            painter.paint(canvas, const Size(140.0, 140.0));
            final ui.Picture picture = recorder.endRecording();
            picture.dispose();
          }
        }

        // Verify all 4 Regional Gyms + 4 Top-4 Silicon Pantheon portrait painters render cleanly
        expect(RivalTrainerSpec.allTrainers.length, equals(8));
        expect(
          RivalTrainerSpec.allTrainers.where((t) => t.isTopFour).length,
          equals(4),
        );
        for (final trainer in RivalTrainerSpec.allTrainers) {
          final ui.PictureRecorder recorder = ui.PictureRecorder();
          final Canvas canvas = Canvas(recorder);
          final portraitPainter =
              PocketTrainerPortraitPainter(portrait: trainer.portrait);
          portraitPainter.paint(canvas, const Size(64.0, 64.0));
          recorder.endRecording().dispose();
        }

        for (final type in MultiverseSpecialtyType.values) {
          expect(type.strongAgainstAll, isNotEmpty);
          expect(type.weakAgainstAll, isNotEmpty);
          expect(type.matchupSummary, contains('2x VS'));
          // Verify strict symmetry: A beats B (2.0x) iff B is weak to A (0.5x)
          for (final other in MultiverseSpecialtyType.values) {
            final double ab = type.effectivenessAgainst(other);
            final double ba = other.effectivenessAgainst(type);
            if (ab == 2.0) {
              expect(ba, equals(0.5),
                  reason:
                      '${type.label} beats ${other.label} so reverse must be 0.5x');
            } else if (ab == 0.5) {
              expect(ba, equals(2.0),
                  reason:
                      '${type.label} weak to ${other.label} so reverse must be 2.0x');
            }
          }
        }

        expect(
          MultiverseSpecialtyType.rustCore
              .effectivenessAgainst(MultiverseSpecialtyType.cryoZeroCost),
          equals(2.0),
        );
        expect(
          MultiverseSpecialtyType.cryoZeroCost
              .effectivenessAgainst(MultiverseSpecialtyType.rustCore),
          equals(0.5),
        );
      },
    );

    testWidgets(
      'Responsive handheld layout places D-Pad left & A/B right on Tablet/Landscape and below LCD on Portrait',
      (WidgetTester tester) async {
        await tester.runAsync(_loadRealFonts);
        final GlobalKey boundaryKey = GlobalKey();
        final String outDir = Platform.environment['FERRIS_SCREENSHOT_DIR'] ??
            Platform.environment['FLM_SCREENSHOT_DIR'] ??
            Directory.systemTemp.path;

        // 1. Landscape / Tablet (1240x880)
        tester.view.physicalSize = const Size(1240.0, 880.0);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(buildOverlayHarness(boundaryKey: boundaryKey));
        final container = ProviderScope.containerOf(
          tester.element(find.byType(FerrisGamePortalOverlay)),
        );
        final notifier = container.read(ferrisGameProvider.notifier);
        notifier.openFullScreenGame();
        notifier.selectTab(FerrisSanctuaryTab.sessions);
        await tester.pumpAndSettle();

        final Offset dpadCenterLandscape =
            tester.getCenter(find.byKey(const Key('pocket_dpad_up')));
        final Offset btnACenterLandscape =
            tester.getCenter(find.byKey(const Key('pocket_btn_a')));
        // On Landscape, D-Pad is on the left wing (dx < 300) and A button is on the right wing (dx > 900)
        expect(dpadCenterLandscape.dx, lessThan(300.0));
        expect(btnACenterLandscape.dx, greaterThan(900.0));

        // Complete Starter Ceremony -> Tidepool Town Overworld -> enter Gym #1 at (2, 3) (0 badges!)
        await tester.tap(find.byKey(const Key('pocket_starter_choose_button')));
        await tester.pumpAndSettle();
        await tester
            .tap(find.byKey(const Key('pocket_starter_confirm_button')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_wild_tile_2_3')));
        await tester.pumpAndSettle();

        // Open FIGHT move menu (3 moves + ← BACK) and capture Trainer Duel + Moves screenshot
        await tester.tap(find.byKey(const Key('pocket_cmd_fight')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('pocket_move_0')), findsOneWidget);
        expect(find.byKey(const Key('pocket_move_1')), findsOneWidget);
        expect(find.byKey(const Key('pocket_move_back')), findsOneWidget);
        await _savePng(
          tester: tester,
          boundaryKey: boundaryKey,
          path: '$outDir/13_pocket_crabs_trainer_duel_moves.png',
        );

        // Execute Move 0 to damage Vaswani & Dash's Cryo Ferris (2x Super Effective!)
        await tester.tap(find.byKey(const Key('pocket_move_0')));
        await tester.pumpAndSettle();
        expect(find.textContaining('USED PINCH BORROW'), findsOneWidget);

        // Verify Trainer Battle Lock: cannot flee or switch to MAP mid-trainer-battle!
        await tester.tap(find.byKey(const Key('pocket_cmd_trainer')));
        await tester.pumpAndSettle();
        expect(
          find.textContaining("NO! THERE'S NO RUNNING FROM A TRAINER BATTLE"),
          findsOneWidget,
        );
        await tester.tap(find.byKey(const Key('pocket_hud_map_btn')));
        await tester.pumpAndSettle();
        expect(
          find.textContaining('NO RUNNING FROM A TRAINER BATTLE'),
          findsOneWidget,
        );

        // Verify BAG -> KELP TONIC heals lead crab during Trainer Battle
        await tester.tap(find.byKey(const Key('pocket_cmd_bag')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_cmd_tonic')));
        await tester.pumpAndSettle();
        expect(
          find.textContaining('USED KELP TONIC!'),
          findsOneWidget,
        );

        // Finish defeating Vaswani & Dash's gym party so the Trainer battle completes!
        for (int turn = 0; turn < 12; turn++) {
          if (find
              .textContaining('BEAT VASWANI & DASH')
              .evaluate()
              .isNotEmpty) {
            break;
          }
          await tester.tap(find.byKey(const Key('pocket_cmd_fight')));
          await tester.pumpAndSettle();
          await tester.tap(find.byKey(const Key('pocket_move_2')));
          await tester.pumpAndSettle();
          if (find
              .byKey(PocketBattleAnimationKeys.levelUpDialog)
              .evaluate()
              .isNotEmpty) {
            await tester.tap(find.byKey(const Key('pocket_btn_a')));
            await tester.pumpAndSettle();
          }
        }
        expect(find.textContaining('BEAT VASWANI & DASH'), findsOneWidget);

        // Post-battle top-left slot (pocket_cmd_wild) is EXPLORE MAP, not WILD ENCOUNTER
        await tester.tap(find.byKey(const Key('pocket_cmd_wild')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('pocket_wild_tile_3_2')), findsOneWidget);
        await _savePng(
          tester: tester,
          boundaryKey: boundaryKey,
          path: '$outDir/11_pocket_crabs_wild_kelp_explore.png',
        );

        // Enter SHELL MART directly at (1, 0) in Tidepool Town, buy Kelp Tonic ($40)
        await tester.tap(find.byKey(const Key('pocket_wild_tile_1_0')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_mart_buy_kelp_potion')));
        await tester.pumpAndSettle();
        expect(
          find.textContaining('TEAM HP 100% RESTORED WITH KELP POTION!'),
          findsOneWidget,
        );
        await _savePng(
          tester: tester,
          boundaryKey: boundaryKey,
          path: '$outDir/12_pocket_crabs_powerup_mart.png',
        );

        // 2. Portrait / Mobile (430x880): D-Pad and A/B move below the LCD screen
        tester.view.physicalSize = const Size(430.0, 880.0);
        await tester.pumpAndSettle();

        final Offset dpadCenterPortrait =
            tester.getCenter(find.byKey(const Key('pocket_dpad_up')));
        final Offset btnACenterPortrait =
            tester.getCenter(find.byKey(const Key('pocket_btn_a')));
        // On Portrait, both D-Pad and A button are in the lower half of the handheld (dy > 520)
        expect(dpadCenterPortrait.dy, greaterThan(520.0));
        expect(btnACenterPortrait.dy, greaterThan(520.0));
      },
    );

    testWidgets(
      'Wild Ferris catching with Crab-Pod adds caught species to TEAM roster and Keyboard controls work across Battle, Arcade, and Pet tabs',
      (WidgetTester tester) async {
        await tester.runAsync(_loadRealFonts);
        tester.view.physicalSize = const Size(1240.0, 880.0);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        PocketBattleStateRegistry.reset(seededRandom: math.Random(7));
        await tester.pumpWidget(buildOverlayHarness());
        final container = ProviderScope.containerOf(
          tester.element(find.byType(FerrisGamePortalOverlay)),
        );
        final notifier = container.read(ferrisGameProvider.notifier);
        notifier.openFullScreenGame();
        notifier.selectTab(FerrisSanctuaryTab.sessions);
        await tester.pumpAndSettle();

        // Complete Starter Ceremony -> Tidepool Town Overworld (1/12 Dex)
        await tester.tap(find.byKey(const Key('pocket_starter_choose_button')));
        await tester.pumpAndSettle();
        await tester
            .tap(find.byKey(const Key('pocket_starter_confirm_button')));
        await tester.pumpAndSettle();
        expect(find.textContaining('1/12'), findsOneWidget);

        // Walk into Route 1 Tall Kelp at (0, 2) and search if not immediately encountered
        await tester.tap(find.byKey(const Key('pocket_wild_tile_0_2')));
        await tester.pumpAndSettle();
        if (find.byKey(const Key('pocket_cmd_fight')).evaluate().isEmpty) {
          await tester.tap(find.byKey(const Key('pocket_btn_a')));
          await tester.pumpAndSettle();
        }

        // Weaken wild crab with Move 0, then open BAG and throw CRAB POD (with live %!)
        await tester.tap(find.byKey(const Key('pocket_cmd_fight')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_move_0')));
        await tester.pumpAndSettle();

        for (int attempt = 0; attempt < 5; attempt++) {
          if (find.textContaining('GOTCHA!').evaluate().isNotEmpty) break;
          await tester.tap(find.byKey(const Key('pocket_cmd_bag')));
          await tester.pumpAndSettle();
          expect(find.textContaining('%'), findsWidgets);
          await tester.tap(find.byKey(const Key('pocket_cmd_catch')));
          await tester.pumpAndSettle();
        }

        // Verify wild crab was caught and chiptune cue fired!
        expect(find.textContaining('GOTCHA!'), findsAtLeastNWidgets(1));
        expect(
          FerrisSoundEffectsService.instance.lastPlayedCue,
          equals(FerrisSoundCue.pocketPodGotcha),
        );

        // Open START Menu -> CRABDEX, inspect TENSOR LLAMA, and evolve PRIME FERRIS
        await tester.tap(find.byKey(const Key('pocket_hud_menu_btn')));
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(
            Key('pocket_start_menu_item_${PocketStartMenuItem.crabdex.index}'),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('pocket_crabdex_screen')), findsOneWidget);
        await tester.tap(
          find.byKey(const Key('pocket_crabdex_slot_tensor_llama')),
        );
        await tester.pumpAndSettle();
        expect(find.textContaining('TENSOR LLAMA'), findsWidgets);

        await tester.tap(
          find.byKey(const Key('pocket_crabdex_slot_prime_ferris')),
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_crabdex_evolve_btn')));
        await tester.pumpAndSettle();
        expect(
          FerrisSoundEffectsService.instance.lastPlayedCue,
          equals(FerrisSoundCue.pocketEvolutionFanfare),
        );

        // Dismiss evolution overlay before navigating to BADGES & TALENTS
        if (find
            .byKey(PocketBattleAnimationKeys.evolutionScene)
            .evaluate()
            .isNotEmpty) {
          await tester.tap(find.byKey(const Key('pocket_btn_a')));
          await tester.pumpAndSettle();
          if (find
              .byKey(PocketBattleAnimationKeys.evolutionScene)
              .evaluate()
              .isNotEmpty) {
            await tester.tap(find.byKey(const Key('pocket_btn_a')));
            await tester.pumpAndSettle();
          }
        }

        // Open START Menu -> BADGES & TALENTS, unlock a Spec node, and challenge Gym 1 VASWANI & DASH
        await tester.tap(find.byKey(const Key('pocket_hud_menu_btn')));
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(
            Key('pocket_start_menu_item_${PocketStartMenuItem.badgesTalents.index}'),
          ),
        );
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(const Key('pocket_spec_node_aegisCarapace')),
        );
        await tester.pumpAndSettle();
        expect(find.textContaining('SPEC TREE: UNLOCKED'), findsOneWidget);

        await tester.tap(
          find.byKey(const Key('pocket_challenge_trainer_bea')),
        );
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('pocket_active_trainer_portrait')),
          findsOneWidget,
        );
        expect(find.textContaining('VASWANI & DASH'), findsWidgets);

        // Switch to Arcade tab and verify ArrowRight key steers catcherX right
        notifier.selectTab(FerrisSanctuaryTab.arcade);
        await tester.pumpAndSettle();
        final double initialX = container.read(ferrisGameProvider).catcherX;
        await tester.sendKeyEvent(LogicalKeyboardKey.arrowRight);
        await tester.pump();
        expect(
          container.read(ferrisGameProvider).catcherX,
          greaterThan(initialX),
        );

        // Switch to Cozy Den tab and verify Rave care action triggers rave pose
        // while Digit4 consistently switches tabs (Battle Arena) without hijack.
        notifier.selectTab(FerrisSanctuaryTab.sanctuary);
        await tester.pumpAndSettle();
        await tester.tap(find.text('Rave').first);
        await tester.pump();
        expect(
          container.read(ferrisGameProvider).equippedCosmetics.activePose,
          equals(FerrisCompanionPose.rave),
        );
        await tester.sendKeyEvent(LogicalKeyboardKey.digit4);
        await tester.pump();
        expect(
          container.read(ferrisGameProvider).activeTab,
          equals(FerrisSanctuaryTab.sessions),
        );
        await tester.pump(const Duration(seconds: 31));
      },
    );

    testWidgets(
      'All 5 games (Cozy Sanctuary, Reef Foundry, Tidepool Shell Catcher Arcade, Pocket Crabs Battle RPG, and Style Wardrobe) play into each other end-to-end',
      (WidgetTester tester) async {
        await tester.runAsync(_loadRealFonts);
        tester.view.physicalSize = const Size(1240.0, 880.0);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(buildOverlayHarness());
        final container = ProviderScope.containerOf(
          tester.element(find.byType(FerrisGamePortalOverlay)),
        );
        final notifier = container.read(ferrisGameProvider.notifier);
        notifier.openFullScreenGame(
            nowOverride: DateTime(2026, 9, 25, 12, 0, 0));
        // Seed initial Pearls via 3 minutes of passive Metro production
        notifier.applyElapsedTimeYield(
          nowOverride: DateTime(2026, 9, 25, 12, 3, 0),
        );

        // 1. COZY SANCTUARY: Test all 5 companion care buttons (Cuddle, Snack, Nap, Rave, Zoomies)
        notifier.selectTab(FerrisSanctuaryTab.sanctuary);
        await tester.pumpAndSettle();
        for (final action in FerrisCompanionAction.values) {
          final btn = find.byKey(Key('ferris_care_action_${action.wireName}'));
          expect(btn, findsOneWidget);
          await tester.tap(btn);
          await tester.pump(const Duration(milliseconds: 50));
        }
        expect(container.read(ferrisGameProvider).happiness, greaterThan(0.90));
        expect(
          container.read(ferrisGameProvider).effectiveFoundryMultiplier,
          greaterThan(1.3),
        );

        // 2. REEF FOUNDRY: Build a station & swipe-connect a Metro track
        notifier.selectTab(FerrisSanctuaryTab.foundry);
        await tester.pumpAndSettle();
        expect(find.textContaining('/m'), findsWidgets);
        await tester.tap(find.byKey(const Key('ferris_palette_harvester')));
        await tester.pump();
        final Rect boardRect = tester.getRect(
          find.byKey(FerrisGameConstants.foundryGridCanvasKey),
        );
        final double cellW = boardRect.width / 6.0;
        final double cellH = boardRect.height / 4.0;
        await tester.tapAt(
          Offset(boardRect.left + 0.5 * cellW, boardRect.top + 3.5 * cellH),
        );
        await tester.pump();
        await tester.dragFrom(
          Offset(boardRect.left + 0.5 * cellW, boardRect.top + 3.5 * cellH),
          Offset(cellW * 3.0, 0.0),
        );
        await tester.pump();
        expect(
          container.read(ferrisGameProvider).gridTiles[3 * 6 + 2].kind,
          equals(ReefNodeKind.conveyor),
        );

        // 3. ARCADE (Tidepool Shell Catcher): Steer basket with keyboard, trigger parry, and reset run
        notifier.selectTab(FerrisSanctuaryTab.arcade);
        await tester.pumpAndSettle();
        await tester.sendKeyDownEvent(LogicalKeyboardKey.arrowLeft);
        await tester.pump(const Duration(milliseconds: 40));
        await tester.sendKeyUpEvent(LogicalKeyboardKey.arrowLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.arrowRight);
        await tester.pump(const Duration(milliseconds: 40));
        await tester.sendKeyUpEvent(LogicalKeyboardKey.arrowRight);
        for (int i = 0; i < 12; i++) {
          await tester.tap(find.byKey(const Key('ferris_arcade_snap_button')));
          await tester.pump(const Duration(milliseconds: 20));
        }
        expect(
          container.read(ferrisGameProvider).highScoreCatcher,
          greaterThanOrEqualTo(0),
        );
        await tester
            .tap(find.byKey(const Key('ferris_arcade_reset_run_button')));
        await tester.pump();

        // 4. BATTLE MODE (Pocket Crabs 8-Bit RPG): Starter -> Overworld -> Kelp -> Catch -> Mart
        PocketBattleStateRegistry.reset(seededRandom: math.Random(7));
        notifier.selectTab(FerrisSanctuaryTab.sessions);
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_starter_choose_button')));
        await tester.pumpAndSettle();
        await tester
            .tap(find.byKey(const Key('pocket_starter_confirm_button')));
        await tester.pumpAndSettle();

        // Walk into Route 1 Tall Kelp at (0, 2) -> Battle -> Weaken -> BAG -> Catch
        await tester.tap(find.byKey(const Key('pocket_wild_tile_0_2')));
        await tester.pumpAndSettle();
        if (find.byKey(const Key('pocket_cmd_fight')).evaluate().isEmpty) {
          await tester.tap(find.byKey(const Key('pocket_btn_a')));
          await tester.pumpAndSettle();
        }
        await tester.tap(find.byKey(const Key('pocket_cmd_fight')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_move_0')));
        await tester.pumpAndSettle();
        for (int attempt = 0; attempt < 5; attempt++) {
          if (find.textContaining('GOTCHA!').evaluate().isNotEmpty) break;
          await tester.tap(find.byKey(const Key('pocket_cmd_bag')));
          await tester.pumpAndSettle();
          await tester.tap(find.byKey(const Key('pocket_cmd_catch')));
          await tester.pumpAndSettle();
        }

        // Overworld Map via Top HUD MAP button -> step UP onto safe town road (0, 1)
        await tester.tap(find.byKey(const Key('pocket_hud_map_btn')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_dpad_up')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('pocket_wild_tile_3_2')), findsOneWidget);

        // Power-Up Mart purchase via Tidepool Town SHELL MART at (1, 0)
        await tester.tap(find.byKey(const Key('pocket_wild_tile_1_0')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_mart_buy_kelp_potion')));
        await tester.pumpAndSettle();
        expect(
          find.textContaining('TEAM HP 100% RESTORED WITH KELP POTION!'),
          findsOneWidget,
        );
        expect(
          container.read(ferrisGameProvider).pocketRpgState['fieldPotions'],
          greaterThanOrEqualTo(4),
        );
        await tester.tap(find.byKey(const Key('pocket_mart_buy_master_pod')));
        await tester.pumpAndSettle();
        expect(
          container.read(ferrisGameProvider).pocketRpgState['crabPods'],
          greaterThanOrEqualTo(3),
        );
        await tester
            .tap(find.byKey(const Key('pocket_mart_buy_zero_cost_armor')));
        await tester.pumpAndSettle();
        expect(
          container.read(ferrisGameProvider).pocketRpgState['permDefBonus'],
          closeTo(0.20, 0.01),
        );
        await tester
            .tap(find.byKey(const Key('pocket_mart_buy_simd_overclock')));
        await tester.pumpAndSettle();
        expect(
          container.read(ferrisGameProvider).pocketRpgState['permAtkBonus'],
          closeTo(0.25, 0.01),
        );

        // 5. STYLE WARDROBE: Roll Style & Store session snapshot via Vault modal
        notifier.selectTab(FerrisSanctuaryTab.wardrobe);
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('ferris_style_roll_button')));
        await tester.pumpAndSettle();
        await tester
            .tap(find.byKey(const Key('ferris_style_open_vault_button')));
        await tester.pumpAndSettle();
        await tester
            .tap(find.byKey(FerrisGameConstants.saveNewSessionButtonKey).last);
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('ferris_vault_close_button')));
        await tester.pumpAndSettle();
        expect(
          container.read(ferrisGameProvider).savedSessions,
          isNotEmpty,
        );

        // 6. Verify Pocket Crabs RPG state persists across tab switches,
        //    and evolve PRIME FERRIS to Stage 3 -> execute Stage-3 *ULT move!
        notifier.selectTab(FerrisSanctuaryTab.sessions);
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('pocket_hud_menu_btn')));
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(
            Key('pocket_start_menu_item_${PocketStartMenuItem.crabdex.index}'),
          ),
        );
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(const Key('pocket_crabdex_slot_prime_ferris')),
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_crabdex_evolve_btn')));
        await tester.pumpAndSettle();
        if (find
            .byKey(PocketBattleAnimationKeys.evolutionScene)
            .evaluate()
            .isNotEmpty) {
          await tester.tap(find.byKey(const Key('pocket_btn_a')));
          await tester.pumpAndSettle();
          if (find
              .byKey(PocketBattleAnimationKeys.evolutionScene)
              .evaluate()
              .isNotEmpty) {
            await tester.tap(find.byKey(const Key('pocket_btn_a')));
            await tester.pumpAndSettle();
          }
        }
        await tester.tap(find.byKey(const Key('pocket_crabdex_evolve_btn')));
        await tester.pumpAndSettle();
        if (find
            .byKey(PocketBattleAnimationKeys.evolutionScene)
            .evaluate()
            .isNotEmpty) {
          await tester.tap(find.byKey(const Key('pocket_btn_a')));
          await tester.pumpAndSettle();
          if (find
              .byKey(PocketBattleAnimationKeys.evolutionScene)
              .evaluate()
              .isNotEmpty) {
            await tester.tap(find.byKey(const Key('pocket_btn_a')));
            await tester.pumpAndSettle();
          }
        }
        expect(find.textContaining('MAX EVO'), findsOneWidget);

        // Return to Map -> enter Gym #1 at (2, 3), open Fight menu, and fire Stage-3 *ULT move (slot 2)!
        await tester.tap(find.byKey(const Key('pocket_hud_map_btn')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_wild_tile_2_3')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_cmd_fight')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('pocket_move_2')), findsOneWidget);
        expect(find.byKey(const Key('pocket_move_back')), findsOneWidget);
        await tester.tap(find.byKey(const Key('pocket_move_2')));
        await tester.pumpAndSettle();
        expect(find.textContaining('USED FEARLESS MONOMORPH'), findsOneWidget);

        await tester.pump(const Duration(seconds: 31));
      },
    );
  });
}
