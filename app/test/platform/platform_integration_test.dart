import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_battle_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_screens.dart';
import 'package:ferrislm_app/src/features/platform/clipboard_service.dart';
import 'package:ferrislm_app/src/features/platform/long_paste_dialog.dart';
import 'package:ferrislm_app/src/features/platform/share_intake_sheet.dart';
import 'package:ferrislm_app/src/features/platform/capability_gap_card.dart';
import 'package:ferrislm_app/src/features/composer/presentation/tts_player_bar.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';

bool _fontsLoaded = false;

Future<void> _loadSdkFonts() async {
  if (_fontsLoaded) return;
  final Directory cacheDir =
      File(Platform.resolvedExecutable).parent.parent.parent;
  final String sdkCache =
      (Directory("${cacheDir.path}/material_fonts").existsSync()
          ? "${cacheDir.path}/material_fonts"
          : "${cacheDir.path}/artifacts/material_fonts");
  final Map<String, List<String>> families = <String, List<String>>{
    'Roboto': <String>[
      '$sdkCache/Roboto-Regular.ttf',
      '$sdkCache/Roboto-Medium.ttf',
      '$sdkCache/Roboto-Bold.ttf',
    ],
    'monospace': <String>[
      '$sdkCache/Roboto-Regular.ttf',
      '$sdkCache/Roboto-Medium.ttf',
      '$sdkCache/Roboto-Bold.ttf',
    ],
    'RobotoMono': <String>[
      '$sdkCache/Roboto-Regular.ttf',
      '$sdkCache/Roboto-Medium.ttf',
      '$sdkCache/Roboto-Bold.ttf',
    ],
    'MaterialIcons': <String>[
      '$sdkCache/MaterialIcons-Regular.otf',
    ],
  };

  for (final MapEntry<String, List<String>> entry in families.entries) {
    final FontLoader loader = FontLoader(entry.key);
    bool anyAdded = false;
    for (final String path in entry.value) {
      final File file = File(path);
      if (file.existsSync()) {
        final Uint8List bytes = await file.readAsBytes();
        loader.addFont(Future<ByteData>.value(ByteData.sublistView(bytes)));
        anyAdded = true;
      }
    }
    if (anyAdded) {
      await loader.load();
    }
  }
  _fontsLoaded = true;
}

class _ViewportSpec {
  const _ViewportSpec(this.name, this.size);
  final String name;
  final Size size;
}

const List<_ViewportSpec> _viewports = <_ViewportSpec>[
  _ViewportSpec('desktop', Size(1440, 900)),
  _ViewportSpec('tablet', Size(834, 1194)),
  _ViewportSpec('phone', Size(390, 844)),
];

Future<void> _captureScreenshot(
  WidgetTester tester,
  GlobalKey repaintKey,
  String filename,
) async {
  final String? outDir = Platform.environment['FLM_SCREENSHOT_DIR'];
  if (outDir == null || outDir.isEmpty) {
    return;
  }
  await tester.runAsync(() async {
    final RenderRepaintBoundary boundary =
        repaintKey.currentContext!.findRenderObject()! as RenderRepaintBoundary;
    final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
    final byteData = await image.toByteData(format: ui.ImageByteFormat.png);
    if (byteData != null) {
      final file = File('$outDir/$filename');
      await file.writeAsBytes(byteData.buffer.asUint8List(), flush: true);
    }
    image.dispose();
  });
}

void main() {
  setUpAll(() async {
    await _loadSdkFonts();
  });

  group('PlatformClipboardService & LongPastePromptDialog', () {
    test('exceedsLongPasteThreshold detects long texts', () {
      const service = PlatformClipboardService();

      // Short text
      expect(service.exceedsLongPasteThreshold('hello'), isFalse);

      // Long by characters
      final longChars = 'a' * 2501;
      expect(service.exceedsLongPasteThreshold(longChars), isTrue);

      // Long by lines
      final longLines = List.generate(61, (index) => 'line').join('\n');
      expect(service.exceedsLongPasteThreshold(longLines), isTrue);
    });

    testWidgets('LongPastePromptDialog choices', (tester) async {
      PasteAction? result;
      await tester.pumpWidget(
        MaterialApp(
          home: Builder(
            builder: (context) {
              return ElevatedButton(
                onPressed: () async {
                  result = await showDialog<PasteAction>(
                    context: context,
                    builder: (_) =>
                        const LongPastePromptDialog(textToPaste: 'test'),
                  );
                },
                child: const Text('Open'),
              );
            },
          ),
        ),
      );

      await tester.tap(find.text('Open'));
      await tester.pumpAndSettle();

      expect(find.text('Long Text Detected'), findsOneWidget);
      await tester.tap(find.text(StringConstants.attachSandboxedFile));
      await tester.pumpAndSettle();

      expect(result, PasteAction.attachAsFile);
    });
  });

  group('ShareIntakeSheet', () {
    testWidgets('Renders URL actions and payload preview without Scaffold',
        (tester) async {
      SharedUrlAction? result;
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Builder(
              builder: (context) {
                return ElevatedButton(
                  onPressed: () async {
                    result = await showModalBottomSheet<SharedUrlAction>(
                      context: context,
                      builder: (_) => ShareIntakeSheet(
                        payload: SharedUrl(Uri.parse('https://example.com')),
                      ),
                    );
                  },
                  child: const Text('Open'),
                );
              },
            ),
          ),
        ),
      );

      await tester.tap(find.text('Open'));
      await tester.pumpAndSettle();

      expect(find.text('https://example.com'), findsOneWidget);
      expect(
        find.text('Fetch & Summarize Page'),
        findsOneWidget,
      );
      await tester.tap(find.text('Fetch & Summarize Page'));
      await tester.pumpAndSettle();
      expect(result, SharedUrlAction.fetchAndSummarize);
    });

    testWidgets('Renders text actions', (tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: ShareIntakeSheet(payload: SharedText('test')),
        ),
      );
      expect(find.text('test'), findsOneWidget);
      expect(find.text('Summarize'), findsOneWidget);
    });

    testWidgets('Renders file actions', (tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: ShareIntakeSheet(payload: SharedFiles(['test.txt'])),
        ),
      );
      expect(find.text('test.txt'), findsOneWidget);
      expect(find.text('Import to Workspace'), findsOneWidget);
    });
  });

  group('VisionCapabilityGapCard', () {
    testWidgets('Displays gap card and callbacks fire', (tester) async {
      bool switched = false;
      bool removed = false;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: VisionCapabilityGapCard(
              modelName: 'gpt-3',
              onSwitchModel: () => switched = true,
              onRemoveAttachments: () => removed = true,
            ),
          ),
        ),
      );

      expect(
        find.textContaining('gpt-3 cannot read images'),
        findsOneWidget,
      );

      await tester.tap(find.text('Switch to Vision Model'));
      expect(switched, isTrue);

      await tester.tap(find.text('Remove Image Attachments'));
      expect(removed, isTrue);
    });
  });

  group('Audio & TTS', () {
    testWidgets('TtsPlayerBar renders speed and sentences without Scaffold',
        (tester) async {
      final controller = TtsReadAloudController();
      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: TtsPlayerBar(controller: controller),
          ),
        ),
      );

      expect(find.text('1.0x'), findsOneWidget);

      controller.play();
      controller.updateHighlight(2);
      await tester.pumpAndSettle();

      expect(find.text('Reading sentence 3...'), findsOneWidget);
    });
  });

  group('Multi-Viewport Layout & Visual Verification', () {
    testWidgets(
        'VisionCapabilityGapCard, ShareIntakeSheet, TtsPlayerBar, and LongPastePromptDialog render with zero overflow across viewports',
        (tester) async {
      for (final vp in _viewports) {
        tester.view.physicalSize = vp.size;
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final ttsController = TtsReadAloudController()
          ..play()
          ..updateHighlight(4);

        final repaintKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: RepaintBoundary(
                key: repaintKey,
                child: Scaffold(
                  bottomNavigationBar: TtsPlayerBar(controller: ttsController),
                  body: SingleChildScrollView(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        VisionCapabilityGapCard(
                          modelName: 'qwen3.5-0.8b',
                          onSwitchModel: () {},
                          onRemoveAttachments: () {},
                        ),
                        Card(
                          margin: const EdgeInsets.symmetric(
                            horizontal: 16,
                            vertical: 8,
                          ),
                          child: ShareIntakeSheet(
                            payload: SharedUrl(
                              Uri.parse(
                                'https://docs.rs/flm-engine/latest/flm_engine/struct.ExecutionPlan.html',
                              ),
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        await _captureScreenshot(
          tester,
          repaintKey,
          'platform_share_and_capability_gap_${vp.name}.png',
        );

        final dialogKey = GlobalKey();
        await tester.pumpWidget(
          MaterialApp(
            debugShowCheckedModeBanner: false,
            theme: AppTheme.dark(),
            home: RepaintBoundary(
              key: dialogKey,
              child: Scaffold(
                body: Center(
                  child: LongPastePromptDialog(
                    textToPaste:
                        'fn record_forward() { /* 4,820 chars */ }' * 96,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        await _captureScreenshot(
          tester,
          dialogKey,
          'long_paste_prompt_dialog_${vp.name}.png',
        );

        final pocketKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: RepaintBoundary(
                key: pocketKey,
                child: const Scaffold(
                  body: FerrisPocketBattleView(),
                ),
              ),
            ),
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 200));
        expect(tester.takeException(), isNull);
        // Complete starter ceremony (if shown) and enter Gym #1 at (2, 3) to render both HP cards.
        final Finder chooseStarter =
            find.byKey(const Key('pocket_starter_choose_button'));
        if (chooseStarter.evaluate().isNotEmpty) {
          await tester.tap(chooseStarter);
          await tester.pumpAndSettle();
        }
        final Finder confirmStarter =
            find.byKey(const Key('pocket_starter_confirm_button'));
        if (confirmStarter.evaluate().isNotEmpty) {
          await tester.tap(confirmStarter);
          await tester.pumpAndSettle();
        }
        final Finder gymTile = find.byKey(const Key('pocket_wild_tile_2_3'));
        if (gymTile.evaluate().isNotEmpty) {
          await tester.tap(gymTile);
          await tester.pumpAndSettle();
        }
        // Verify that the 16-block HP bar and Overdrive gauge inside PocketRetroHpCard render with non-zero height
        final hpCards = tester.widgetList<PocketRetroHpCard>(
          find.byType(PocketRetroHpCard),
        );
        expect(hpCards.length, greaterThanOrEqualTo(2));
        for (final element in find.byType(FractionallySizedBox).evaluate()) {
          final box = element.renderObject as RenderBox?;
          if (box != null && box.hasSize) {
            expect(box.size.height, greaterThan(0.0));
          }
        }
        await _captureScreenshot(
          tester,
          pocketKey,
          'ferris_pocket_battle_${vp.name}.png',
        );
      }
    });
  });
}
