import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_manager_screen.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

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

Future<void> _capturePng(
  WidgetTester tester,
  GlobalKey repaintKey,
  String filename,
) async {
  final String? outDir = Platform.environment['FLM_SCREENSHOT_DIR'];
  if (outDir == null || outDir.isEmpty) return;
  final RenderRepaintBoundary? boundary =
      repaintKey.currentContext?.findRenderObject() as RenderRepaintBoundary?;
  if (boundary == null) return;
  await tester.runAsync(() async {
    final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    if (byteData == null) return;
    final File outFile = File('$outDir/$filename');
    await outFile.parent.create(recursive: true);
    await outFile.writeAsBytes(byteData.buffer.asUint8List());
  });
}

void main() {
  setUpAll(() async {
    await _loadSdkFonts();
  });

  final List<({String name, Size size})> viewports =
      <({String name, Size size})>[
    (name: 'desktop', size: const Size(1440, 900)),
    (name: 'tablet', size: const Size(834, 1194)),
    (name: 'phone', size: const Size(390, 844)),
  ];

  for (final ({String name, Size size}) vp in viewports) {
    testWidgets(
      'ModelManagerScreen and HubExplorerPanel render cleanly on ${vp.name}',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(vp.size);
        tester.view.physicalSize = vp.size;
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() async {
          await tester.binding.setSurfaceSize(null);
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final GlobalKey rootKey = GlobalKey();
        final TargetPlatform vpPlatform = vp.name == 'desktop'
            ? TargetPlatform.linux
            : TargetPlatform.android;
        final MockBackendService mockBackend = MockBackendService(
          catalogue: <ModelCatalogueEntry>[
            ModelCatalogueEntry(
              id: 'edge0-8b',
              displayName: 'Edge0-8B-A1B-preview',
              hubRepo: 'Edge0/Edge0-8B-A1B-preview',
              installState: ModelInstallState.ready,
              statusMessage: null,
              localPath: 'models/edge0-8b',
              diskUsageBytes: BigInt.from(4500000000),
              appRamOverheadBytes: BigInt.from(1500000000),
              architecture: 'edge0_moe',
              numHiddenLayers: BigInt.from(32),
              quantization: ModelQuantization.affine4Bit(
                groupSize: BigInt.from(64),
              ),
              supportsVision: true,
              supportsAudio: true,
              supportsThinking: true,
              supportsTools: true,
            ),
            ModelCatalogueEntry(
              id: 'qwen3.5-4b',
              displayName: 'Qwen3.5-4B-MLX-4bit',
              hubRepo: 'mlx-community/Qwen3.5-4B-MLX-4bit',
              installState: ModelInstallState.ready,
              statusMessage: null,
              localPath: 'models/qwen3.5-4b',
              diskUsageBytes: BigInt.from(2650000000),
              appRamOverheadBytes: BigInt.from(2650000000),
              architecture: 'qwen3',
              numHiddenLayers: BigInt.from(36),
              quantization: ModelQuantization.affine4Bit(
                groupSize: BigInt.from(64),
              ),
              supportsVision: true,
              supportsAudio: false,
              supportsThinking: true,
              supportsTools: true,
            ),
            ModelCatalogueEntry(
              id: 'qwen3.5-0.8b',
              displayName: 'Qwen3.5-0.8B-MLX-4bit',
              hubRepo: 'mlx-community/Qwen3.5-0.8B-MLX-4bit',
              installState: ModelInstallState.notInstalled,
              statusMessage: null,
              localPath: null,
              diskUsageBytes: BigInt.from(550000000),
              appRamOverheadBytes: BigInt.zero,
              architecture: 'qwen3',
              numHiddenLayers: BigInt.from(28),
              quantization: ModelQuantization.affine4Bit(
                groupSize: BigInt.from(64),
              ),
              supportsVision: true,
              supportsAudio: false,
              supportsThinking: true,
              supportsTools: true,
            ),
            ModelCatalogueEntry(
              id: 'edge0-35b',
              displayName: 'Edge0-35B-A3B-preview',
              hubRepo: 'Edge0/Edge0-35B-A3B-preview',
              installState: ModelInstallState.notInstalled,
              statusMessage: null,
              localPath: null,
              diskUsageBytes: BigInt.from(19250000000),
              appRamOverheadBytes: BigInt.from(3300000000),
              architecture: 'edge0_moe',
              numHiddenLayers: BigInt.from(40),
              quantization: ModelQuantization.affine4Bit(
                groupSize: BigInt.from(64),
              ),
              supportsVision: true,
              supportsAudio: true,
              supportsThinking: true,
              supportsTools: true,
            ),
          ],
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(mockBackend),
            ],
            child: RepaintBoundary(
              key: rootKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark().copyWith(platform: vpPlatform),
                home: const ModelManagerScreen(),
              ),
            ),
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 300));

        expect(tester.takeException(), isNull);
        expect(find.byKey(const Key('model_manager_add_menu')), findsOneWidget);
        expect(
            find.byKey(const Key('model_manager_more_menu')), findsOneWidget);
        // The tier bar stays hidden until a tier is assigned (assignment lives in the card menu).
        expect(
          find.byKey(const Key('model_manager_active_tier_assignment_bar')),
          findsNothing,
        );
        // Apple Foundation Models must never appear on Linux desktop or Android mobile/tablet.
        expect(
          find.text('Apple Foundation Models (3B ANE)'),
          findsNothing,
        );

        await _capturePng(
          tester,
          rootKey,
          'model_manager_screen_${vp.name}.png',
        );

        // Switch to Explore Hugging Face Hub tab
        final Finder hubTab =
            find.byKey(const Key('model_manager_tab_hub_explorer'));
        await tester.ensureVisible(hubTab);
        await tester.tap(hubTab);
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 300));

        expect(tester.takeException(), isNull);
        expect(
          find.byKey(const Key('model_manager_hub_explorer_panel')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('hub_explorer_search_field')),
          findsOneWidget,
        );

        await _capturePng(
          tester,
          rootKey,
          'hub_explorer_panel_${vp.name}.png',
        );
      },
    );
  }
}
