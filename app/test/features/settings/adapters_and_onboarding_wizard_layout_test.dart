import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/model/presentation/onboarding_wizard_modal.dart';
import 'package:ferrislm_app/src/features/settings/presentation/adapters_screen.dart';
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
      'AdaptersScreen and OnboardingWizardModal render cleanly on ${vp.name}',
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
        final MockBackendService mockBackend = MockBackendService();

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(mockBackend),
            ],
            child: RepaintBoundary(
              key: rootKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: const AdaptersScreen(
                  initialAdapters: <AdapterItemViewModel>[
                    AdapterItemViewModel(
                      name: 'rust-kernel-coder-sft',
                      path:
                          'adapters/rust-kernel-coder-sft/adapter_model.safetensors',
                      rank: 16,
                      scale: 2.0,
                      sha256HexPrefix: '9a8f14c2e10b',
                      isActiveForConversation: true,
                    ),
                    AdapterItemViewModel(
                      name: 'qwen35-tool-router-orpo',
                      path:
                          'adapters/qwen35-tool-router-orpo/adapter_model.safetensors',
                      rank: 8,
                      scale: 1.5,
                      sha256HexPrefix: '4b7c0913d2fa',
                      isActiveForConversation: false,
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 300));

        expect(tester.takeException(), isNull);
        expect(
          find.byKey(const Key('adapter_card_rust-kernel-coder-sft')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('adapter_card_qwen35-tool-router-orpo')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('finetune_resource_plan_card')),
          findsOneWidget,
        );

        await _capturePng(
          tester,
          rootKey,
          'adapters_screen_${vp.name}.png',
        );

        // Now render OnboardingWizardModal on the same viewport
        final GlobalKey onboardingKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(mockBackend),
            ],
            child: RepaintBoundary(
              key: onboardingKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: Scaffold(
                  body: Center(
                    child: ConstrainedBox(
                      constraints: const BoxConstraints(maxWidth: 580),
                      child: OnboardingWizardModal(
                        onComplete: (_, __) {},
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 300));

        expect(tester.takeException(), isNull);
        expect(
          find.byKey(const Key('onboarding_modal_hardware_banner')),
          findsOneWidget,
        );
        expect(
          find.byKey(
              const Key('onboarding_modal_configure_permissions_button')),
          findsOneWidget,
        );

        await _capturePng(
          tester,
          onboardingKey,
          'onboarding_wizard_modal_${vp.name}.png',
        );
      },
    );
  }
}
