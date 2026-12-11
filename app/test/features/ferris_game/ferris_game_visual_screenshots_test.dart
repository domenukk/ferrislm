import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/providers/ferris_mood_provider.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/core/widgets/animated_ferris_mascot.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_daily_quests_dialog.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_game_portal_overlay.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_logbook_dialog.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_starter_modal.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/reef_research_dialog.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/reef_tide_draft_modal.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/reef_tide_run_end_card.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/reef_tide_run.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'ferris_game_test_harness.dart';

part 'ferris_game_visual_screenshot_tokens.dart';

typedef PocketStarterSelectionModal = FerrisPocketStarterModal;

class _ScreenshotChatController extends FerrisObservedChatNotifier {
  _ScreenshotChatController();
}

Future<void> _completePocketStarterIfOpen(WidgetTester tester) async {
  final chooseBtn = find.byKey(const Key('pocket_starter_choose_button'));
  if (chooseBtn.evaluate().isNotEmpty) {
    await tester.tap(chooseBtn);
    await tester.pumpAndSettle();
  }
  final confirmBtn = find.byKey(const Key('pocket_starter_confirm_button'));
  if (confirmBtn.evaluate().isNotEmpty) {
    await tester.tap(confirmBtn);
    await tester.pumpAndSettle();
  }
}

Future<void> _openPocketScreen(
  WidgetTester tester,
  PocketBattleScreenMode mode,
) async {
  await _completePocketStarterIfOpen(tester);
  while (find.text('[A] CONTINUE').evaluate().isNotEmpty) {
    await tester.tap(find.text('[A] CONTINUE').first);
    await tester.pumpAndSettle();
  }
  if (mode != PocketBattleScreenMode.battle) {
    if (find.byKey(const Key('pocket_move_back')).evaluate().isNotEmpty) {
      await tester.tap(find.byKey(const Key('pocket_move_back')));
      await tester.pumpAndSettle();
    }
    if (find.byKey(const Key('pocket_cmd_bag_back')).evaluate().isNotEmpty) {
      await tester.tap(find.byKey(const Key('pocket_cmd_bag_back')));
      await tester.pumpAndSettle();
    }
    final runBtn = find.byKey(const Key('pocket_cmd_trainer'));
    if (runBtn.evaluate().isNotEmpty &&
        find.textContaining('RUN').evaluate().isNotEmpty) {
      await tester.tap(runBtn);
      await tester.pumpAndSettle();
    }
    final exploreBtn = find.byKey(const Key('pocket_cmd_wild'));
    if (exploreBtn.evaluate().isNotEmpty) {
      await tester.tap(exploreBtn.first);
      await tester.pumpAndSettle();
    }
    while (find.text('[A] CONTINUE').evaluate().isNotEmpty) {
      await tester.tap(find.text('[A] CONTINUE').first);
      await tester.pumpAndSettle();
    }
  }
  if (mode == PocketBattleScreenMode.wildExplore) {
    await tester.tap(find.byKey(const Key('pocket_hud_map_btn')));
    await tester.pumpAndSettle();
    return;
  }
  if (mode == PocketBattleScreenMode.battle) {
    if (find.byKey(const Key('pocket_cmd_fight')).evaluate().isEmpty) {
      await tester.tap(find.byKey(const Key('pocket_hud_map_btn')));
      await tester.pumpAndSettle();
      for (int i = 0;
          i < 3 && find.byKey(const Key('pocket_cmd_fight')).evaluate().isEmpty;
          i++) {
        await tester.tap(find.byKey(const Key('pocket_dpad_down')));
        await tester.pumpAndSettle();
        if (find.byKey(const Key('pocket_cmd_fight')).evaluate().isEmpty) {
          await tester.tap(find.byKey(const Key('pocket_btn_a')));
          await tester.pumpAndSettle();
        }
      }
    }
    return;
  }
  final PocketStartMenuItem menuItem = switch (mode) {
    PocketBattleScreenMode.teamRoster => PocketStartMenuItem.party,
    PocketBattleScreenMode.powerupMart => PocketStartMenuItem.bag,
    PocketBattleScreenMode.crabdex => PocketStartMenuItem.crabdex,
    PocketBattleScreenMode.specTree => PocketStartMenuItem.badgesTalents,
    _ => PocketStartMenuItem.close,
  };
  final Finder targetItem =
      find.byKey(Key('pocket_start_menu_item_${menuItem.index}'));
  if (targetItem.evaluate().isEmpty) {
    await tester.tap(find.byKey(const Key('pocket_hud_menu_btn')));
    await tester.pumpAndSettle();
  }
  await tester.tap(targetItem);
  await tester.pumpAndSettle();
}

Future<void> _loadRealMaterialAndRobotoFonts() async {
  final String homeDir = Platform.environment['HOME'] ?? '';
  final String flutterRoot =
      Platform.environment['FLUTTER_ROOT'] ?? '$homeDir/.local/share/flutter';
  final String fontRoot = '$flutterRoot/bin/cache/artifacts/material_fonts';
  final File regularFile = File('$fontRoot/Roboto-Regular.ttf');
  final File mediumFile = File('$fontRoot/Roboto-Medium.ttf');
  final File boldFile = File('$fontRoot/Roboto-Bold.ttf');
  final File blackFile = File('$fontRoot/Roboto-Black.ttf');
  final File iconsFile = File('$fontRoot/MaterialIcons-Regular.otf');

  if (regularFile.existsSync()) {
    for (final String family in <String>[
      'Roboto',
      'FlutterTest',
      'monospace',
    ]) {
      final FontLoader loader = FontLoader(family)
        ..addFont(
          Future<ByteData>.value(
            ByteData.sublistView(regularFile.readAsBytesSync()),
          ),
        );
      if (mediumFile.existsSync()) {
        loader.addFont(
          Future<ByteData>.value(
            ByteData.sublistView(mediumFile.readAsBytesSync()),
          ),
        );
      }
      if (boldFile.existsSync()) {
        loader.addFont(
          Future<ByteData>.value(
            ByteData.sublistView(boldFile.readAsBytesSync()),
          ),
        );
      }
      if (blackFile.existsSync()) {
        loader.addFont(
          Future<ByteData>.value(
            ByteData.sublistView(blackFile.readAsBytesSync()),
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

Future<void> _captureBoundaryToPng({
  required WidgetTester tester,
  required GlobalKey boundaryKey,
  required String outputPath,
}) async {
  await tester.pump(const Duration(milliseconds: 32));
  await tester.runAsync(() async {
    final RenderRepaintBoundary boundary = boundaryKey.currentContext!
        .findRenderObject()! as RenderRepaintBoundary;
    final ui.Image image = await boundary.toImage(pixelRatio: 1.5);
    final ByteData? byteData = await image.toByteData(
      format: ui.ImageByteFormat.png,
    );
    image.dispose();
    if (byteData != null) {
      final File outFile = File(outputPath);
      outFile.parent.createSync(recursive: true);
      await outFile.writeAsBytes(byteData.buffer.asUint8List(), flush: true);
    }
  });
}

void main() {
  testWidgets(
    'Captures visual screenshots across Desktop & Mobile (390x844) in Dark (Rust Oxblood), Light, and Lights Out themes',
    (WidgetTester tester) async {
      await tester.runAsync(_loadRealMaterialAndRobotoFonts);

      final String outDir = Platform.environment['FERRIS_SCREENSHOT_DIR'] ??
          '${Directory.systemTemp.path}/ferrislm_visual_audit';
      final Directory tempSessionDir =
          Directory.systemTemp.createTempSync('ferris_visual_capture_');
      final FerrisSessionStorage storage = FerrisSessionStorage(
        customSessionDirectoryPath: tempSessionDir.path,
      );
      addTearDown(() async {
        await storage.flush();
        if (tempSessionDir.existsSync()) {
          tempSessionDir.deleteSync(recursive: true);
        }
      });
      final FakeGameClock gameClock = FakeGameClock();
      final _ScreenshotChatController chatController =
          _ScreenshotChatController();
      final GlobalKey boundaryKey = GlobalKey();
      final ValueNotifier<ThemeData> activeThemeNotifier =
          ValueNotifier<ThemeData>(AppTheme.dark());

      tester.view.physicalSize = const Size(1240.0, 880.0);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
        activeThemeNotifier.dispose();
      });

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            clockedFerrisGameOverride(storage: storage, clock: gameClock),
            ferrisObservedChatStateProvider
                .overrideWith((ref) => chatController),
          ],
          child: RepaintBoundary(
            key: boundaryKey,
            child: ValueListenableBuilder<ThemeData>(
              valueListenable: activeThemeNotifier,
              builder: (context, activeTheme, _) {
                return MaterialApp(
                  debugShowCheckedModeBanner: false,
                  theme: activeTheme,
                  home: FerrisGamePortalOverlay(
                    child: Scaffold(
                      appBar: AppBar(
                        title:
                            const Text('ferrisLM • Everyday AI & MoE Engine'),
                      ),
                      body: const Center(
                        child: Column(
                          mainAxisSize: MainAxisSize.min,
                          children: <Widget>[
                            AnimatedFerrisMascot(
                              key: Key('visual_chat_hero_ferris'),
                              size: 136.0,
                              showGlow: true,
                            ),
                            SizedBox(height: 16.0),
                            Text(
                              'Tap Ferris 3 times in quick succession to enter the Sanctuary & Reef Foundry!',
                              style: TextStyle(
                                fontFamily: 'Roboto',
                                fontSize: 15.0,
                                fontWeight: FontWeight.w600,
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                  ),
                );
              },
            ),
          ),
        ),
      );

      // 1. Launch game via quick taps
      final Finder heroFerris =
          find.byKey(const Key('visual_chat_hero_ferris'));
      for (int i = 0; i < FerrisMoodNotifier.quickGameLaunchTapThreshold; i++) {
        await tester.tap(heroFerris);
        await tester.pump(const Duration(milliseconds: 40));
      }
      await tester.pumpAndSettle();

      final ProviderContainer container = ProviderScope.containerOf(
        tester.element(find.byKey(FerrisGameConstants.fullScreenOverlayKey)),
      );
      final FerrisGameNotifier notifier =
          container.read(ferrisGameProvider.notifier);

      // Seed gym progression so Top-4 bosses are unlocked when challenged later
      notifier.savePocketRpgState(<String, Object?>{
        'defeatedTrainerIds': <String>[
          'trainer_bea',
          'trainer_kaito',
          'trainer_sora',
          'trainer_graydon',
          'top4_dario',
          'top4_demis',
        ],
        'gymsDefeated': 4,
      });

      // 28: Early-game Wardrobe showing locked cosmetics with Lv.X • 120p chips before unlocking all
      await tester.tap(find.byKey(FerrisGameConstants.wardrobeTabKey));
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/28_wardrobe_locked_unlock_chips.png',
      );

      // 29: Crab Vault modal with quick-preset snapshot pills and saved ACTIVE slot
      await tester.tap(find.byKey(const Key('ferris_style_open_vault_button')));
      await tester.pumpAndSettle();
      await tester
          .tap(find.byKey(FerrisGameConstants.saveNewSessionButtonKey).last);
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/29_crab_vault_snapshots.png',
      );
      await tester.tap(find.byKey(const Key('ferris_vault_close_button')));
      await tester.pumpAndSettle();

      // Return to Foundry tab before leveling up
      await tester.tap(find.byKey(FerrisGameConstants.foundryTabKey));
      await tester.pumpAndSettle();

      // Level up & unlock all Shell Colors and Pet Bond rewards via Pet interactions!
      for (int i = 0; i < 20; i++) {
        gameClock.advance(kSkipCareCooldown);
        notifier.performCompanionAction(FerrisCompanionAction.crabRaveParty);
      }
      gameClock.advance(kSkipCareCooldown);
      notifier.performCompanionAction(FerrisCompanionAction.petHead);
      notifier.selectOrUnlockShellColor(FerrisShellColorVariant.sakuraCoral);
      notifier.selectOrUnlockHat(FerrisHatVariant.cyberVisor);
      notifier.selectOrUnlockHair(FerrisHairVariant.royalLocks);
      notifier.selectOrUnlockAccessory(FerrisAccessoryVariant.silkBowtie);

      // Step simulation a few ticks so pearls glide smoothly along the default Coral Stream
      for (int t = 0; t < 6; t++) {
        notifier.stepSimulation(forceWhenPaused: true);
      }
      await tester.pumpAndSettle();

      Future<void> claimLevelUpIfPresent() async {
        while (find.text('Claim').evaluate().isNotEmpty) {
          await tester.tap(find.text('Claim').first);
          await tester.pumpAndSettle();
        }
      }

      // 01: Desktop Dark (Signature Rust Oxblood) — Calm, Smooth Coral Stream Reef
      await claimLevelUpIfPresent();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/01_moe_reef_foundry_strategy.png',
      );

      // 02: Desktop Dark — Pet Sanctuary Stage with Bespoke Rave Party Pose + 3D Disco Ball + 6x Crab Sneakers
      notifier.selectOrUnlockAccessory(FerrisAccessoryVariant.tensorWings);
      await tester.tap(find.byKey(FerrisGameConstants.sanctuaryTabKey));
      gameClock.advance(kSkipCareCooldown);
      notifier.performCompanionAction(FerrisCompanionAction.crabRaveParty);
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/02_tamagotchi_sanctuary_stage.png',
      );

      // Switch to Cuddle pose for Arcade, Foundry, and Wardrobe screenshots
      gameClock.advance(kSkipCareCooldown);
      notifier.performCompanionAction(FerrisCompanionAction.petHead);

      // 03_arcade: Desktop Dark — Ferris Beach Treat Catch Arcade Game
      await tester.tap(find.byKey(FerrisGameConstants.arcadeTabKey));
      for (int t = 0; t < 4; t++) {
        notifier.stepSimulation(forceWhenPaused: true);
      }
      notifier.commitArcadeCatcherOutcome(
        rawScoreDelta: 85,
        caughtCount: 5,
        xpDelta: 40,
        happinessDelta: 0.12,
        hitHazard: false,
        liveCatcherX: 0.42,
        liveItems: notifier.state.fallingItems,
      );
      await tester.pumpAndSettle();
      await claimLevelUpIfPresent();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/03_arcade_slinky_token_catcher.png',
      );

      // 03_light: Desktop Light Theme — Stage 3 (Lv.6) showcasing unlocked MoE Hub & Resonance Prism workflows
      activeThemeNotifier.value = AppTheme.light();
      notifier.applyBlueprint(FoundryBlueprintPreset.moeTurretFortress);
      for (int t = 0; t < 5; t++) {
        notifier.stepSimulation(forceWhenPaused: true);
      }
      await tester.tap(find.byKey(FerrisGameConstants.foundryTabKey));
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/03_light_theme_reef_foundry.png',
      );

      // 04: Desktop Landscape (1240x880) — Pocket Crabs Retro Game Boy Battle Mode (D-Pad left, A/B right)
      activeThemeNotifier.value = AppTheme.dark();
      await tester.tap(find.byKey(FerrisGameConstants.sessionsTabKey));
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/04_pocket_crabs_gameboy_landscape.png',
      );

      // 10: Desktop Landscape — Pocket Crabs Crab Center & PC Storage Box (8 Alternate-Reality Ferrises)
      await _openPocketScreen(tester, PocketBattleScreenMode.teamRoster);
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/10_pocket_crabs_team_svg_roster.png',
      );

      // 11: Desktop Landscape — Pocket Crabs 8-Bit Overworld Map (Crab Center, Shell Mart, Gym Arena & Tall Kelp)
      await _openPocketScreen(tester, PocketBattleScreenMode.wildExplore);
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/11_pocket_crabs_wild_kelp_explore.png',
      );

      // 30: Desktop Landscape — Reef Foundry Blueprint B2 + Station & Synergy Inspector
      await tester.tap(find.byKey(FerrisGameConstants.foundryTabKey));
      await tester.pumpAndSettle();
      notifier.applyBlueprint(FoundryBlueprintPreset.quantizerLoop);
      await tester.pumpAndSettle();
      await tester.sendKeyEvent(LogicalKeyboardKey.arrowLeft);
      await tester.pumpAndSettle();
      await tester.sendKeyEvent(LogicalKeyboardKey.arrowUp);
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/30_reef_foundry_blueprint_and_inspector.png',
      );
      await tester.tap(find.byKey(FerrisGameConstants.sessionsTabKey));
      await tester.pumpAndSettle();

      // 12: Desktop Landscape — Pocket Crabs 8-Bit Shell Mart (Shopkeeper Scene + Pixel Item Catalog)
      await _openPocketScreen(tester, PocketBattleScreenMode.powerupMart);
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/12_pocket_crabs_powerup_mart.png',
      );

      // 13: Desktop Landscape — Pocket Crabs Wild Battle & Move Menu
      await _openPocketScreen(tester, PocketBattleScreenMode.battle);
      await tester.tap(find.byKey(const Key('pocket_cmd_fight')));
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/13_pocket_crabs_trainer_duel_moves.png',
      );
      await tester.tap(find.byKey(const Key('pocket_move_0')));
      await tester.pumpAndSettle();
      if (find.byKey(const Key('pocket_cmd_bag')).evaluate().isNotEmpty) {
        await tester.tap(find.byKey(const Key('pocket_cmd_bag')));
        await tester.pumpAndSettle();
      }
      if (find.byKey(const Key('pocket_cmd_catch')).evaluate().isNotEmpty) {
        await tester.tap(find.byKey(const Key('pocket_cmd_catch')));
        await tester.pumpAndSettle();
      }

      // 17: Desktop Landscape — Pocket Crabs CRABDEX Encyclopedia (Inspecting & Evolving TENSOR LLAMA)
      await _openPocketScreen(tester, PocketBattleScreenMode.crabdex);
      final Finder llamaSlot = find.byKey(
        const Key('pocket_crabdex_slot_tensor_llama'),
      );
      if (llamaSlot.evaluate().isEmpty) {
        await tester.scrollUntilVisible(
          llamaSlot,
          80.0,
          scrollable: find.byType(Scrollable).last,
        );
      }
      await tester.tap(llamaSlot);
      await tester.pumpAndSettle();
      if (find
          .byKey(const Key('pocket_crabdex_evolve_btn'))
          .evaluate()
          .isNotEmpty) {
        await tester.tap(find.byKey(const Key('pocket_crabdex_evolve_btn')));
        await tester.pumpAndSettle();
      }
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/17_pocket_crabs_crabdex_llama_evolution.png',
      );

      // Also evolve Prime Ferris to Stage 3 so its Ultimate Move & Sovereign Crown show in battle!
      await tester.tap(
        find.byKey(const Key('pocket_crabdex_slot_prime_ferris')),
      );
      await tester.pumpAndSettle();
      for (int e = 0; e < 2; e++) {
        if (find
            .byKey(const Key('pocket_crabdex_evolve_btn'))
            .evaluate()
            .isNotEmpty) {
          await tester.tap(find.byKey(const Key('pocket_crabdex_evolve_btn')));
          await tester.pumpAndSettle();
        }
      }

      // 18: Desktop Landscape — Pocket Crabs 3-Branch SPEC TREE & THE TOP 4 SILICON PANTHEON
      await _openPocketScreen(tester, PocketBattleScreenMode.specTree);
      if (find
          .byKey(const Key('pocket_spec_node_aegisCarapace'))
          .evaluate()
          .isNotEmpty) {
        await tester
            .tap(find.byKey(const Key('pocket_spec_node_aegisCarapace')));
        await tester.pumpAndSettle();
      }
      if (find
          .byKey(const Key('pocket_spec_node_strikerFlashCrit'))
          .evaluate()
          .isNotEmpty) {
        await tester
            .tap(find.byKey(const Key('pocket_spec_node_strikerFlashCrit')));
        await tester.pumpAndSettle();
      }
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/18_pocket_crabs_spec_tree_and_top4_pantheon.png',
      );

      // 19: Desktop Landscape — Challenging TOP 4 #1 FORGEFATHER JENS + Attack Animation
      await tester.tap(find.byKey(const Key('pocket_challenge_top4_jens')));
      await tester.pumpAndSettle();
      await tester
          .tap(find.byKey(const Key('pocket_challenge_focused_top4_jens')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('pocket_cmd_fight')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('pocket_move_0')));
      await tester.pumpAndSettle();
      while (find.text('[A] CONTINUE').evaluate().isNotEmpty) {
        await tester.tap(find.text('[A] CONTINUE').first);
        await tester.pumpAndSettle();
      }
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/19_pocket_crabs_top4_jens_battle_stage.png',
      );
      for (int turn = 0; turn < 12; turn++) {
        while (find.text('[A] CONTINUE').evaluate().isNotEmpty) {
          await tester.tap(find.text('[A] CONTINUE').first);
          await tester.pumpAndSettle();
        }
        if (find
                .textContaining('BEAT FORGEFATHER JENS')
                .evaluate()
                .isNotEmpty ||
            find.byKey(const Key('pocket_cmd_fight')).evaluate().isEmpty) {
          break;
        }
        await tester.tap(find.byKey(const Key('pocket_cmd_fight')));
        await tester.pumpAndSettle();
        final moveBtn =
            find.byKey(const Key('pocket_move_2')).evaluate().isNotEmpty
                ? find.byKey(const Key('pocket_move_2'))
                : find.byKey(const Key('pocket_move_0'));
        if (moveBtn.evaluate().isNotEmpty) {
          await tester.tap(moveBtn);
          await tester.pumpAndSettle();
        }
      }

      // 20: Desktop Landscape — Challenging TOP 4 CHAMPION CHAIRMAN SAMMY
      await _openPocketScreen(tester, PocketBattleScreenMode.specTree);
      if (find
          .byKey(const Key('pocket_challenge_top4_sammy'))
          .evaluate()
          .isNotEmpty) {
        await tester.tap(find.byKey(const Key('pocket_challenge_top4_sammy')));
        await tester.pumpAndSettle();
        await tester
            .tap(find.byKey(const Key('pocket_challenge_focused_top4_sammy')));
        await tester.pumpAndSettle();
      }
      if (find.byKey(const Key('pocket_cmd_fight')).evaluate().isNotEmpty) {
        await tester.tap(find.byKey(const Key('pocket_cmd_fight')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_move_2')));
        await tester.pumpAndSettle();
      }
      while (find.text('[A] CONTINUE').evaluate().isNotEmpty) {
        await tester.tap(find.text('[A] CONTINUE').first);
        await tester.pumpAndSettle();
      }
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/20_pocket_crabs_top4_sammy_world_orb_champion.png',
      );
      for (int turn = 0; turn < 14; turn++) {
        while (find.text('[A] CONTINUE').evaluate().isNotEmpty) {
          await tester.tap(find.text('[A] CONTINUE').first);
          await tester.pumpAndSettle();
        }
        if (find.textContaining('BEAT CHAIRMAN SAMMY').evaluate().isNotEmpty ||
            find.byKey(const Key('pocket_cmd_fight')).evaluate().isEmpty) {
          break;
        }
        await tester.tap(find.byKey(const Key('pocket_cmd_fight')));
        await tester.pumpAndSettle();
        final moveBtn =
            find.byKey(const Key('pocket_move_2')).evaluate().isNotEmpty
                ? find.byKey(const Key('pocket_move_2'))
                : find.byKey(const Key('pocket_move_0'));
        if (moveBtn.evaluate().isNotEmpty) {
          await tester.tap(moveBtn);
          await tester.pumpAndSettle();
        }
      }
      await claimLevelUpIfPresent();

      // 05: Desktop Lights Out OLED Theme — Wardrobe + Savefile Store/Vault in top-right
      activeThemeNotifier.value = AppTheme.lightsOut();
      await tester.tap(find.byKey(FerrisGameConstants.wardrobeTabKey));
      chatController.emitState(
        ChatState(
          isStreaming: true,
          totalTokens: 64,
          messages: <ChatMessage>[
            ChatMessage(
              id: 'm_vis',
              role: MessageRole.assistant,
              content: 'Running 4-bit MoE expert gather...',
              isStreaming: true,
              createdAt: DateTime.utc(2026, 9, 23),
            ),
          ],
        ),
      );
      await tester.pump();
      chatController.emitState(
        ChatState(
          isStreaming: false,
          totalTokens: 214,
          messages: <ChatMessage>[
            ChatMessage(
              id: 'm_vis',
              role: MessageRole.assistant,
              content:
                  'Complete! 8 routed MoE experts synthesized your answer at 68.4 tok/s.',
              isStreaming: false,
              createdAt: DateTime.utc(2026, 9, 23),
            ),
          ],
        ),
      );
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/05_wardrobe_and_inference_banner.png',
      );
      notifier.dismissInferenceBanner();
      await tester.pumpAndSettle();

      // 31: Crab Vault with multiple named presets (Reef Build & Rave Style) in Dark theme
      activeThemeNotifier.value = AppTheme.dark();
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('ferris_style_open_vault_button')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('ferris_vault_preset_reef_build')));
      await tester.pumpAndSettle();
      notifier.selectOrUnlockShellColor(FerrisShellColorVariant.sakuraCoral);
      notifier.selectOrUnlockHat(FerrisHatVariant.rustCrown);
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('ferris_vault_preset_rave_style')));
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/31_crab_vault_multi_presets.png',
      );
      await tester.tap(find.byKey(const Key('ferris_vault_close_button')));
      await tester.pumpAndSettle();

      // 38: Desktop Arcade Tidepool Shell Catcher — Wave 3 Urchin Reef high-combo run
      await tester.tap(find.byKey(FerrisGameConstants.arcadeTabKey));
      await tester.pumpAndSettle();
      notifier.commitArcadeCatcherOutcome(
        rawScoreDelta: 210,
        caughtCount: 8,
        xpDelta: 60,
        happinessDelta: 0.15,
        hitHazard: false,
        liveCatcherX: 0.56,
        liveItems: notifier.state.fallingItems,
      );
      await tester.pumpAndSettle();
      await claimLevelUpIfPresent();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/38_arcade_catcher_starfish_fever.png',
      );

      // 06: Mobile Phone (390x844) in Dark Rust Oxblood Theme — Calm Coral Stream Reef
      activeThemeNotifier.value = AppTheme.dark();
      tester.view.physicalSize = const Size(390.0, 844.0);
      await tester.tap(find.byKey(FerrisGameConstants.foundryTabKey));
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/06_mobile_390x844_reef_foundry.png',
      );

      // 39: Mobile Phone (390x844) — Sanctuary Snack / Feast Pose with Bitten Cookie, Feeding Claw & Chomping Mouth
      await tester.tap(find.byKey(FerrisGameConstants.sanctuaryTabKey));
      notifier.selectOrUnlockHair(FerrisHairVariant.none);
      gameClock.advance(kSkipCareCooldown);
      notifier.performCompanionAction(FerrisCompanionAction.feedRustTreat);
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/39_mobile_390x844_sanctuary_snack_feast.png',
      );

      // 32: Mobile Phone (390x844) — Sanctuary Care View (Cozy Cuddle Pose)
      gameClock.advance(kSkipCareCooldown);
      notifier.performCompanionAction(FerrisCompanionAction.petHead);
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/32_mobile_390x844_sanctuary.png',
      );
      notifier.selectOrUnlockHair(FerrisHairVariant.royalLocks);

      // 33: Mobile Phone (390x844) — Arcade Tidepool Shell Catcher (already active from 38)
      await tester.tap(find.byKey(FerrisGameConstants.arcadeTabKey));
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/33_mobile_390x844_arcade_catcher.png',
      );

      // 35: Mobile Phone (390x844) — Wardrobe Studio
      await tester.tap(find.byKey(FerrisGameConstants.wardrobeTabKey));
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/35_mobile_390x844_wardrobe.png',
      );

      // 09: Mobile Portrait (430x880) — Pocket Crabs Classic Game Boy Portrait Shell (LCD top, D-Pad & A/B bottom)
      tester.view.physicalSize = const Size(430.0, 880.0);
      await tester.tap(find.byKey(FerrisGameConstants.sessionsTabKey));
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/09_pocket_crabs_gameboy_portrait.png',
      );

      // 14: Mobile Portrait — Pocket Crabs 8-Bit Overworld Map
      await _openPocketScreen(tester, PocketBattleScreenMode.wildExplore);
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/14_pocket_crabs_portrait_map.png',
      );

      // 15: Mobile Portrait — Pocket Crabs Crab Center & PC Storage Box
      await _openPocketScreen(tester, PocketBattleScreenMode.teamRoster);
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/15_pocket_crabs_portrait_center.png',
      );

      // 16: Mobile Portrait — Pocket Crabs Shell Mart (with all 4 items purchased & active)
      await _openPocketScreen(tester, PocketBattleScreenMode.powerupMart);
      await tester.tap(find.byKey(const Key('pocket_mart_buy_kelp_potion')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('pocket_mart_buy_master_pod')));
      await tester.pumpAndSettle();
      await tester
          .tap(find.byKey(const Key('pocket_mart_buy_zero_cost_armor')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('pocket_mart_buy_simd_overclock')));
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/16_pocket_crabs_portrait_mart.png',
      );

      // 36: Mobile Portrait — Pocket Crabs CrabDex Encyclopedia
      await _openPocketScreen(tester, PocketBattleScreenMode.crabdex);
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/36_pocket_crabs_portrait_crabdex.png',
      );

      // 37: Mobile Portrait — Pocket Crabs Spec Tree (Talents Sub-Tab)
      await _openPocketScreen(tester, PocketBattleScreenMode.specTree);
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/37_pocket_crabs_portrait_specs.png',
      );

      // 37b: Mobile Portrait — Pocket Crabs Silicon League & Top 4 Pantheon Sub-Tab
      await tester.tap(find.byKey(const Key('pocket_spec_subtab_league')));
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/37b_pocket_crabs_portrait_league.png',
      );
      await tester.tap(find.byKey(const Key('pocket_spec_subtab_talents')));
      await tester.pumpAndSettle();

      // 08: Desktop Dark — Sanctuary Cozy Nap Sleep Mode with Classic Reef Chain synced to lowered pincers
      tester.view.physicalSize = const Size(1240.0, 880.0);
      notifier.selectOrUnlockHat(FerrisHatVariant.none);
      notifier.selectOrUnlockHair(FerrisHairVariant.none);
      notifier.selectOrUnlockAccessory(FerrisAccessoryVariant.none);
      notifier.selectOrUnlockShellColor(FerrisShellColorVariant.classicRust);
      await tester.tap(find.byKey(FerrisGameConstants.sanctuaryTabKey));
      gameClock.advance(kSkipCareCooldown);
      notifier.performCompanionAction(FerrisCompanionAction.powerNap);
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/08_nap_sleep_chain_sync.png',
      );

      // 07: Enter Cuddle Pet Mode, then leave game -> Ferris in main Chat stays in Cuddle Mode + Sakura Pink Shell, ZERO Lv. 5 banner!
      notifier.selectOrUnlockShellColor(FerrisShellColorVariant.sakuraCoral);
      notifier.selectOrUnlockHat(FerrisHatVariant.cyberVisor);
      notifier.selectOrUnlockHair(FerrisHairVariant.royalLocks);
      notifier.selectOrUnlockAccessory(FerrisAccessoryVariant.tensorWings);
      gameClock.advance(kSkipCareCooldown);
      notifier.performCompanionAction(FerrisCompanionAction.petHead);
      await tester.tap(find.byKey(FerrisGameConstants.closeAndPauseButtonKey));
      await tester.pumpAndSettle();

      // Verify Ferris in the main Chat app kept his active Pet Pose & Shell Color!
      expect(
        container.read(ferrisMoodProvider).cosmetics.activePose,
        FerrisCompanionPose.cuddle,
      );
      expect(
        container.read(ferrisMoodProvider).cosmetics.shellColor,
        FerrisShellColorVariant.sakuraCoral,
      );

      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/07_chat_ferris_cosmetics_and_resume_pill.png',
      );

      await tester.pump(const Duration(seconds: 31));
      await tester.pumpWidget(const SizedBox.shrink());
      await tester.pump();
      await tester.runAsync(() => storage.flush());
    },
  );

  testWidgets(
    'Captures visual screenshots of new L156 feature surfaces (Draft Modal, Results Card, Research, Logbook, Quests, Starter Pick, Locked League)',
    (WidgetTester tester) async {
      await tester.runAsync(_loadRealMaterialAndRobotoFonts);

      final String outDir = Platform.environment['FERRIS_SCREENSHOT_DIR'] ??
          '${Directory.systemTemp.path}/ferrislm_visual_audit';
      final Directory tempSessionDir =
          Directory.systemTemp.createTempSync('ferris_l156_visual_capture_');
      final FerrisSessionStorage storage = FerrisSessionStorage(
        customSessionDirectoryPath: tempSessionDir.path,
      );
      addTearDown(() async {
        await storage.flush();
        if (tempSessionDir.existsSync()) {
          tempSessionDir.deleteSync(recursive: true);
        }
      });
      final FakeGameClock gameClock = FakeGameClock();
      final GlobalKey boundaryKey = GlobalKey();

      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      Widget wrapWithHarness({
        required Widget child,
        int sparks = 0,
        FerrisSanctuaryTab activeTab = FerrisSanctuaryTab.foundry,
      }) {
        return ProviderScope(
          key: UniqueKey(),
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            seededFerrisGameOverride(
              storage: storage,
              clock: gameClock,
              seed: (base) => base.copyWith(
                isOverlayOpen: true,
                activeTab: activeTab,
                computeTokens: 1200,
                goldenSparks: sparks,
              ),
            ),
          ],
          child: RepaintBoundary(
            key: boundaryKey,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: Scaffold(
                backgroundColor: _L156VisualScreenshotTokens.darkCanvasBg,
                body: Stack(
                  fit: StackFit.expand,
                  children: <Widget>[
                    const FerrisGamePortalOverlay(
                      child: SizedBox.shrink(),
                    ),
                    Container(
                      color: const Color(0x88120806),
                      alignment: Alignment.center,
                      child: child,
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
      }

      Widget wrapGameBoyPortal({
        Map<String, Object?> pocketState = const <String, Object?>{},
        bool isPortrait = false,
      }) {
        return ProviderScope(
          key: UniqueKey(),
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            seededFerrisGameOverride(
              storage: storage,
              clock: gameClock,
              seed: (base) => base.copyWith(
                isOverlayOpen: true,
                activeTab: FerrisSanctuaryTab.sessions,
                computeTokens: 1200,
                goldenSparks: 90,
                pocketRpgState: pocketState,
              ),
            ),
          ],
          child: RepaintBoundary(
            key: boundaryKey,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: Scaffold(
                body: FerrisGamePortalOverlay(
                  key: UniqueKey(),
                  child: const SizedBox.shrink(),
                ),
              ),
            ),
          ),
        );
      }

      // 40: ReefTideDraftModal (presentation/reef_tide_draft_modal.dart)
      tester.view.physicalSize = const Size(
        _L156VisualScreenshotTokens.desktopModalWidth,
        _L156VisualScreenshotTokens.desktopModalHeight,
      );
      await tester.pumpWidget(
        wrapWithHarness(
          child: ReefTideDraftModal(
            week: _L156VisualScreenshotTokens.draftWeek,
            options: const <DraftCardKind>[
              DraftCardKind.streams,
              DraftCardKind.coral,
              DraftCardKind.guard,
            ],
            selectedIndex: _L156VisualScreenshotTokens.draftSelectedIndex,
            onSelect: (_) {},
            onConfirm: () {},
          ),
        ),
      );
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/${_L156VisualScreenshotTokens.fileDraftModal}',
      );

      // 41: ReefTideRunEndCard (presentation/reef_tide_run_end_card.dart)
      await tester.pumpWidget(
        wrapWithHarness(
          child: ReefTideRunEndCard(
            results: const TideRunResults(
              score: _L156VisualScreenshotTokens.tideRunScore,
              weeksSurvived: _L156VisualScreenshotTokens.tideRunWeeks,
              bestScore: _L156VisualScreenshotTokens.tideRunBest,
              starsEarned: _L156VisualScreenshotTokens.tideRunStars,
              xpEarned: _L156VisualScreenshotTokens.tideRunXp,
              sparksEarned: _L156VisualScreenshotTokens.tideRunSparks,
              isNewBest: true,
            ),
            onPlayAgain: () {},
            onClose: () {},
          ),
        ),
      );
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/${_L156VisualScreenshotTokens.fileRunEndCard}',
      );

      // 42: ReefResearchDialog (presentation/reef_research_dialog.dart)
      tester.view.physicalSize = const Size(
        _L156VisualScreenshotTokens.researchWidth,
        _L156VisualScreenshotTokens.researchHeight,
      );
      await tester.pumpWidget(
        wrapWithHarness(
          sparks: _L156VisualScreenshotTokens.researchSeedSparks,
          child: const ReefResearchDialog(),
        ),
      );
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/${_L156VisualScreenshotTokens.fileResearchDialog}',
      );

      // 43: FerrisLogbookDialog (presentation/ferris_logbook_dialog.dart)
      tester.view.physicalSize = const Size(
        _L156VisualScreenshotTokens.logbookWidth,
        _L156VisualScreenshotTokens.logbookHeight,
      );
      await tester.pumpWidget(
        wrapWithHarness(
          sparks: _L156VisualScreenshotTokens.logbookSeedSparks,
          child: const FerrisLogbookDialog(),
        ),
      );
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/${_L156VisualScreenshotTokens.fileLogbookDialog}',
      );

      // 44: FerrisDailyQuestsDialog (presentation/ferris_daily_quests_dialog.dart)
      tester.view.physicalSize = const Size(
        _L156VisualScreenshotTokens.questsWidth,
        _L156VisualScreenshotTokens.questsHeight,
      );
      await tester.pumpWidget(
        wrapWithHarness(
          child: const FerrisDailyQuestsDialog(),
        ),
      );
      await tester.pumpAndSettle();
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/${_L156VisualScreenshotTokens.fileQuestsDialog}',
      );

      // 45: PocketStarterSelectionModal inside the Game Boy Console Shell
      tester.view.physicalSize = const Size(
        _L156VisualScreenshotTokens.starterModalViewportWidth,
        _L156VisualScreenshotTokens.starterModalViewportHeight,
      );
      await tester.pumpWidget(wrapGameBoyPortal());
      await tester.pumpAndSettle();
      // Fresh Battle tab opens PocketStarterSelectionModal inside the Game Boy LCD automatically.
      expect(
        find.byKey(const Key('ferris_pocket_starter_modal')),
        findsOneWidget,
      );
      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/${_L156VisualScreenshotTokens.fileStarterModal}',
      );

      // 46: PocketSpecAndLeagueView with locked badges / boss lock carousel inside the Game Boy Console Shell
      if (find.textContaining('CHOOSE PARTNER').evaluate().isNotEmpty) {
        await tester.tap(find.textContaining('CHOOSE PARTNER').first);
        await tester.pumpAndSettle();
      }
      tester.view.physicalSize = const Size(
        _L156VisualScreenshotTokens.lockedLeagueViewportWidth,
        _L156VisualScreenshotTokens.lockedLeagueViewportHeight,
      );
      await tester.pumpWidget(
        wrapGameBoyPortal(
          pocketState: const <String, Object?>{
            'defeatedTrainerIds': <String>[],
            'gymsDefeated': 0,
            'specPoints': _L156VisualScreenshotTokens.lockedLeagueSp,
          },
        ),
      );
      await tester.pumpAndSettle();
      await _openPocketScreen(tester, PocketBattleScreenMode.specTree);

      // Switch to Silicon League sub-tab and focus Gym #2 (locked) inside the Game Boy LCD
      final Finder leagueSubTab =
          find.byKey(_L156VisualScreenshotTokens.leagueSubTabKey);
      if (leagueSubTab.evaluate().isNotEmpty) {
        await tester.tap(leagueSubTab);
        await tester.pumpAndSettle();
      }
      final Finder gym2Pill = find.textContaining('G#2');
      if (gym2Pill.evaluate().isNotEmpty) {
        await tester.tap(gym2Pill.first);
        await tester.pumpAndSettle();
      }

      await _captureBoundaryToPng(
        tester: tester,
        boundaryKey: boundaryKey,
        outputPath: '$outDir/${_L156VisualScreenshotTokens.fileLockedLeague}',
      );
      await tester.pump(const Duration(seconds: 31));
      await tester.pumpWidget(const SizedBox.shrink());
      await tester.pump();
      await tester.runAsync(() => storage.flush());
    },
  );
}
