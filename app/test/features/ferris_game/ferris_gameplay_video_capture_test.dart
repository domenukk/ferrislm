import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/core/widgets/animated_ferris_mascot.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_game_portal_overlay.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'ferris_game_test_harness.dart';

Future<void> _loadFonts() async {
  final Directory cacheDir =
      File(Platform.resolvedExecutable).parent.parent.parent;
  final String fontRoot =
      (Directory("${cacheDir.path}/material_fonts").existsSync()
          ? "${cacheDir.path}/material_fonts"
          : "${cacheDir.path}/artifacts/material_fonts");
  final regularFile = File('$fontRoot/Roboto-Regular.ttf');
  final mediumFile = File('$fontRoot/Roboto-Medium.ttf');
  final boldFile = File('$fontRoot/Roboto-Bold.ttf');
  final iconsFile = File('$fontRoot/MaterialIcons-Regular.otf');

  if (regularFile.existsSync()) {
    for (final fam in <String>['Roboto', 'FlutterTest', 'monospace']) {
      final loader = FontLoader(fam)
        ..addFont(Future<ByteData>.value(
            ByteData.sublistView(regularFile.readAsBytesSync())));
      if (mediumFile.existsSync()) {
        loader.addFont(Future<ByteData>.value(
            ByteData.sublistView(mediumFile.readAsBytesSync())));
      }
      if (boldFile.existsSync()) {
        loader.addFont(Future<ByteData>.value(
            ByteData.sublistView(boldFile.readAsBytesSync())));
      }
      await loader.load();
    }
  }
  if (iconsFile.existsSync()) {
    final icons = FontLoader('MaterialIcons')
      ..addFont(Future<ByteData>.value(
          ByteData.sublistView(iconsFile.readAsBytesSync())));
    await icons.load();
  }
}

Future<void> _captureFrame({
  required WidgetTester tester,
  required GlobalKey boundaryKey,
  required String outputPath,
}) async {
  await tester.runAsync(() async {
    final boundary = boundaryKey.currentContext!.findRenderObject()!
        as RenderRepaintBoundary;
    final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    if (byteData != null) {
      File(outputPath).writeAsBytesSync(byteData.buffer.asUint8List());
    }
  });
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  testWidgets(
    'Captures sequential frames and compiles 08_ferris_sanctuary_gameplay.mp4 video',
    (WidgetTester tester) async {
      AnimatedFerrisMascot.debugForceAnimationInTests = true;
      tester.view.devicePixelRatio = 1.0;
      tester.view.physicalSize = const Size(1240.0, 880.0);
      addTearDown(() {
        AnimatedFerrisMascot.debugForceAnimationInTests = false;
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      await _loadFonts();

      final Directory framesDir =
          Directory.systemTemp.createTempSync('ferris_video_capture_');

      final GlobalKey boundaryKey = GlobalKey();
      final tempStorageDir =
          Directory.systemTemp.createTempSync('ferris_video_test_');
      addTearDown(() {
        if (framesDir.existsSync()) {
          framesDir.deleteSync(recursive: true);
        }
        if (tempStorageDir.existsSync()) {
          tempStorageDir.deleteSync(recursive: true);
        }
      });

      final storage =
          FerrisSessionStorage(customSessionDirectoryPath: tempStorageDir.path);
      final FakeGameClock gameClock = FakeGameClock();

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            clockedFerrisGameOverride(storage: storage, clock: gameClock),
          ],
          child: MaterialApp(
            theme: AppTheme.dark(),
            home: RepaintBoundary(
              key: boundaryKey,
              child: Scaffold(
                body: FerrisGamePortalOverlay(
                  child: Center(
                    child: GestureDetector(
                      key: const Key('video_launch_ferris'),
                      onTap: () {},
                      child: const AnimatedFerrisMascot(size: 120.0),
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
      );

      final container = ProviderScope.containerOf(
        tester.element(find.byKey(const Key('video_launch_ferris'))),
      );
      final notifier = container.read(ferrisGameProvider.notifier);

      // Launch full-screen game
      notifier.resumeGameFromChat();
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 100));

      // Equip Street Base Cap, Captain Beard, and Denim Crab Pants
      for (int i = 0; i < 20; i++) {
        gameClock.advance(kSkipCareCooldown);
        notifier.performCompanionAction(FerrisCompanionAction.crabRaveParty);
      }
      notifier.selectOrUnlockShellColor(FerrisShellColorVariant.sakuraCoral);
      notifier.selectOrUnlockHat(FerrisHatVariant.cyberVisor);
      notifier.selectOrUnlockHair(FerrisHairVariant.royalLocks);
      notifier.selectOrUnlockAccessory(FerrisAccessoryVariant.silkBowtie);
      notifier.selectTab(FerrisSanctuaryTab.foundry);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 100));

      int frameIndex = 0;

      // 1. Reef Foundry Animation (Frames 0..39: brisk water flow, packet currents, quantizer pulses)
      notifier.selectTab(FerrisSanctuaryTab.foundry);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 100));

      for (int i = 0; i < 40; i++) {
        if (i % 2 == 0) {
          notifier.stepSimulation(forceWhenPaused: true);
        }
        await tester.pump(const Duration(milliseconds: 40));
        final framePath =
            '${framesDir.path}/frame_${frameIndex.toString().padLeft(3, '0')}.png';
        await _captureFrame(
            tester: tester, boundaryKey: boundaryKey, outputPath: framePath);
        frameIndex++;
      }

      // 2. Pet Sanctuary Animation (Frames 40..99: cuddle hearts, feeding munching, Crab Rave party dance!)
      notifier.selectOrUnlockAccessory(FerrisAccessoryVariant.tensorWings);
      notifier.selectTab(FerrisSanctuaryTab.sanctuary);
      gameClock.advance(kSkipCareCooldown);
      notifier.performCompanionAction(FerrisCompanionAction.petHead);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 40));

      for (int i = 0; i < 20; i++) {
        await tester.pump(const Duration(milliseconds: 40));
        final framePath =
            '${framesDir.path}/frame_${frameIndex.toString().padLeft(3, '0')}.png';
        await _captureFrame(
            tester: tester, boundaryKey: boundaryKey, outputPath: framePath);
        frameIndex++;
      }

      // Feed Rust Treat (Munching & crumbs animation)
      gameClock.advance(kSkipCareCooldown);
      notifier.performCompanionAction(FerrisCompanionAction.feedRustTreat);
      for (int i = 0; i < 20; i++) {
        await tester.pump(const Duration(milliseconds: 40));
        final framePath =
            '${framesDir.path}/frame_${frameIndex.toString().padLeft(3, '0')}.png';
        await _captureFrame(
            tester: tester, boundaryKey: boundaryKey, outputPath: framePath);
        frameIndex++;
      }

      // Crab Rave Party (Disco ball lowers, multicolor sweep, 6 sneakers dancing!)
      gameClock.advance(kSkipCareCooldown);
      notifier.performCompanionAction(FerrisCompanionAction.crabRaveParty);
      for (int i = 0; i < 20; i++) {
        await tester.pump(const Duration(milliseconds: 40));
        final framePath =
            '${framesDir.path}/frame_${frameIndex.toString().padLeft(3, '0')}.png';
        await _captureFrame(
            tester: tester, boundaryKey: boundaryKey, outputPath: framePath);
        frameIndex++;
      }

      // 3. Arcade Tidepool Shell Catcher (Frames 100..159: falling pearls & combo bursts)
      notifier.selectTab(FerrisSanctuaryTab.arcade);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 60));

      for (int i = 0; i < 60; i++) {
        notifier.stepSimulation(forceWhenPaused: true);
        await tester.pump(const Duration(milliseconds: 40));
        final framePath =
            '${framesDir.path}/frame_${frameIndex.toString().padLeft(3, '0')}.png';
        await _captureFrame(
            tester: tester, boundaryKey: boundaryKey, outputPath: framePath);
        frameIndex++;
      }

      // 4. Pocket Crabs Retro Game Boy Battle (Frames 160..209: 3D Arena, Overdrive HUD, Move Menu & Projectiles)
      notifier.selectTab(FerrisSanctuaryTab.sessions);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 60));
      // Complete Starter Ceremony if shown on fresh journey
      if (find
          .byKey(const Key('pocket_starter_choose_button'))
          .evaluate()
          .isNotEmpty) {
        await tester.tap(find.byKey(const Key('pocket_starter_choose_button')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 60));
        await tester
            .tap(find.byKey(const Key('pocket_starter_confirm_button')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 60));
      }
      // Step into Tall Kelp (1,2) and trigger a wild encounter if not already in battle
      if (find.byKey(const Key('pocket_cmd_fight')).evaluate().isEmpty) {
        await tester.tap(find.byKey(const Key('pocket_dpad_down')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 60));
        if (find.byKey(const Key('pocket_cmd_fight')).evaluate().isEmpty) {
          await tester.tap(find.byKey(const Key('pocket_btn_a')));
          await tester.pump();
          await tester.pump(const Duration(milliseconds: 60));
        }
      }
      await tester.tap(find.byKey(const Key('pocket_cmd_fight')));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 60));

      for (int i = 0; i < 30; i++) {
        await tester.pump(const Duration(milliseconds: 40));
        final framePath =
            '${framesDir.path}/frame_${frameIndex.toString().padLeft(3, '0')}.png';
        await _captureFrame(
            tester: tester, boundaryKey: boundaryKey, outputPath: framePath);
        frameIndex++;
      }

      // Execute attack move and capture damage animation & HP drain
      await tester.tap(find.byKey(const Key('pocket_move_0')));
      for (int i = 0; i < 20; i++) {
        await tester.pump(const Duration(milliseconds: 40));
        final framePath =
            '${framesDir.path}/frame_${frameIndex.toString().padLeft(3, '0')}.png';
        await _captureFrame(
            tester: tester, boundaryKey: boundaryKey, outputPath: framePath);
        frameIndex++;
      }

      // 6. Pocket Crabs Wild Reef Exploration (Frames 210..239: 7x4 kelp grid walking)
      if (find.byKey(const Key('pocket_cmd_trainer')).evaluate().isNotEmpty) {
        await tester.tap(find.byKey(const Key('pocket_cmd_trainer')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 60));
      }
      if (find.byKey(const Key('pocket_hud_map_btn')).evaluate().isNotEmpty) {
        await tester.tap(find.byKey(const Key('pocket_hud_map_btn')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 60));
      }

      for (int i = 0; i < 30; i++) {
        await tester.pump(const Duration(milliseconds: 40));
        final framePath =
            '${framesDir.path}/frame_${frameIndex.toString().padLeft(3, '0')}.png';
        await _captureFrame(
            tester: tester, boundaryKey: boundaryKey, outputPath: framePath);
        frameIndex++;
      }

      // 7. Wardrobe Studio (Frames 240..269: item grid, style unlocks)
      notifier.selectTab(FerrisSanctuaryTab.wardrobe);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 60));

      for (int i = 0; i < 30; i++) {
        await tester.pump(const Duration(milliseconds: 40));
        final framePath =
            '${framesDir.path}/frame_${frameIndex.toString().padLeft(3, '0')}.png';
        await _captureFrame(
            tester: tester, boundaryKey: boundaryKey, outputPath: framePath);
        frameIndex++;
      }

      final String? exportDir =
          Platform.environment['FERRIS_EXPORT_SCREENSHOT_DIR'];
      if (exportDir != null && exportDir.isNotEmpty) {
        Directory(exportDir).createSync(recursive: true);
        File('${framesDir.path}/frame_015.png')
            .copySync('$exportDir/21_reef_foundry_upgraded.png');
        File('${framesDir.path}/frame_055.png')
            .copySync('$exportDir/22_sanctuary_care_upgraded.png');
        File('${framesDir.path}/frame_125.png')
            .copySync('$exportDir/23_arcade_shell_catcher_upgraded.png');
        File('${framesDir.path}/frame_255.png')
            .copySync('$exportDir/25_wardrobe_studio_upgraded.png');
      }

      // Compile all frames to MP4 using ffmpeg at 25 FPS
      bool hasFfmpeg = false;
      try {
        final probe = Process.runSync(
          Platform.isWindows ? 'where.exe' : 'which',
          const <String>['ffmpeg'],
        );
        hasFfmpeg = probe.exitCode == 0;
      } on Object catch (e, st) {
        debugPrint('ffmpeg probe note: $e\n$st');
        hasFfmpeg = false;
      }

      if (!hasFfmpeg) {
        debugPrint(
          'ffmpeg not available on host; frames 0..270 generated successfully.',
        );
        return;
      }

      final String outputMp4 = Platform.environment['FERRIS_VIDEO_PATH'] ??
          '${Platform.environment['FLM_SCREENSHOT_DIR'] ?? Directory.systemTemp.path}/08_ferris_sanctuary_gameplay.mp4';
      final File targetFile = File(outputMp4);
      targetFile.parent.createSync(recursive: true);

      final result = Process.runSync(
        'ffmpeg',
        <String>[
          '-y',
          '-framerate',
          '25',
          '-i',
          '${framesDir.path}/frame_%03d.png',
          '-c:v',
          'libx264',
          '-pix_fmt',
          'yuv420p',
          outputMp4,
        ],
      );
      expect(result.exitCode, equals(0),
          reason: 'ffmpeg failed: ${result.stderr}');
      expect(File(outputMp4).existsSync(), isTrue);
      expect(File(outputMp4).lengthSync(), greaterThan(20000));
    },
  );
}
