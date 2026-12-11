import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/benchmark/models/model_benchmark_report.dart';
import 'package:ferrislm_app/src/features/benchmark/presentation/model_benchmark_sheet.dart';
import 'package:ferrislm_app/src/features/benchmark/providers/model_benchmark_provider.dart';
import 'package:ferrislm_app/src/features/command_palette/desktop_command_palette_dialog.dart';
import 'package:ferrislm_app/src/features/command_palette/goal_setup_sheet.dart';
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

const Map<String, Size> _viewports = <String, Size>{
  'desktop': Size(1440, 900),
  'tablet': Size(834, 1194),
  'phone': Size(390, 844),
};

Future<void> _captureScreenshot(
  WidgetTester tester,
  GlobalKey repaintKey,
  String filename,
) async {
  final String? dirPath = Platform.environment['FLM_SCREENSHOT_DIR'];
  if (dirPath == null || dirPath.isEmpty) {
    return;
  }
  final RenderRepaintBoundary? boundary =
      repaintKey.currentContext?.findRenderObject() as RenderRepaintBoundary?;
  if (boundary == null) {
    return;
  }
  await tester.runAsync(() async {
    final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    if (byteData == null) {
      return;
    }
    final File file = File('$dirPath/$filename');
    await file.parent.create(recursive: true);
    await file.writeAsBytes(byteData.buffer.asUint8List());
  });
}

class _SeededBenchmarkNotifier extends ModelBenchmarkNotifier {
  final ModelBenchmarkSessionState initial;
  _SeededBenchmarkNotifier(this.initial);

  @override
  ModelBenchmarkSessionState build() => initial;

  @override
  void setModelId(String modelId) {}
}

void main() {
  testWidgets(
    'ModelBenchmarkSheet and DesktopCommandPaletteDialog render cleanly across desktop, tablet, and phone',
    (WidgetTester tester) async {
      await tester.runAsync(_loadSdkFonts);

      const ModelBenchmarkReport sampleReport = ModelBenchmarkReport(
        modelId: 'qwen3.5-2b',
        presetName: 'Quick 16-Token Probe',
        promptTokens: 35,
        decodeTokens: 32,
        warmupTokens: 4,
        prefillTokPerS: 30.56,
        decodeTokPerS: 27.94,
        ttftMs: 1145.31,
        itlP10Ms: 32.4,
        itlP50Ms: 35.8,
        itlP90Ms: 41.2,
        itlMpr: 1.15,
        gpuSaturationPct: 88.4,
        peakRssBytes: 724566016,
        peakVramBytes: 167772160,
        phaseBreakdown: <PhaseBreakdownEntry>[
          PhaseBreakdownEntry(
            phaseKey: 'attention',
            label: 'Attention',
            durationUs: 18420.0,
            percentage: 48.5,
          ),
          PhaseBreakdownEntry(
            phaseKey: 'ffn_gemv',
            label: 'FFN GEMV',
            durationUs: 15200.0,
            percentage: 40.0,
          ),
          PhaseBreakdownEntry(
            phaseKey: 'rmsnorm_rope',
            label: 'RMSNorm + RoPE',
            durationUs: 4370.0,
            percentage: 11.5,
          ),
        ],
        residencyReceipt: ResidencyAndMemoryReceipt(
          residencyClass: 'D (Dense T3)',
          streamMode: 'FullDeviceResident',
          expertHitRatePct: 100.0,
          slotPoolAdmittedSlots: 0,
          slotPoolCapacitySlots: 0,
          peakRssBytes: 724566016,
          rssBudgetBytes: 8589934592,
          peakVramBytes: 167772160,
          vramBudgetBytes: 4294967296,
        ),
        generatedPreview:
            'Keyboard command palettes and automated benchmark suites enable engineers to verify local LLM deployments...',
        markdownReceipt: '# Benchmark Receipt (qwen3.5-2b)',
        jsonReceipt: '{"model_id":"qwen3.5-2b"}',
      );

      const ModelBenchmarkSessionState seededState = ModelBenchmarkSessionState(
        modelId: 'qwen3.5-2b',
        selectedPreset: ModelBenchmarkPresetKind.quick16TokenProbe,
        promptTokens: 35,
        decodeTokens: 32,
        isRunning: false,
        currentPhaseLabel: 'Completed (32/32 decode tokens)',
        completedDecodeTokens: 32,
        totalDecodeTokens: 32,
        liveTokenStreamPreview:
            'Keyboard command palettes and automated benchmark suites enable engineers to verify local LLM deployments...',
        instantaneousTokPerSHistory: <double>[
          24.2,
          26.8,
          27.5,
          28.1,
          27.9,
          28.4,
          27.94,
        ],
        liveRssBytes: 724566016,
        rssBudgetBytes: 8589934592,
        liveVramBytes: 167772160,
        vramBudgetBytes: 4294967296,
        completedReport: sampleReport,
      );

      for (final MapEntry<String, Size> entry in _viewports.entries) {
        final String label = entry.key;
        final Size size = entry.value;
        await tester.binding.setSurfaceSize(size);
        tester.view.physicalSize = size;
        tester.view.devicePixelRatio = 1.0;

        final GlobalKey benchRepaintKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            key: UniqueKey(),
            overrides: <Override>[
              modelBenchmarkProvider.overrideWith(
                () => _SeededBenchmarkNotifier(seededState),
              ),
            ],
            child: RepaintBoundary(
              key: benchRepaintKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: const ModelBenchmarkSheet(
                  modelId: 'qwen3.5-2b',
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(find.byType(ModelBenchmarkSheet), findsOneWidget);
        expect(find.byKey(const Key('benchmark_completed_scorecard')),
            findsOneWidget);

        await _captureScreenshot(
          tester,
          benchRepaintKey,
          'model_benchmark_sheet_$label.png',
        );

        final GlobalKey paletteRepaintKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            key: UniqueKey(),
            child: RepaintBoundary(
              key: paletteRepaintKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: const Scaffold(
                  body: Center(
                    child: DesktopCommandPaletteDialog(),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(find.byType(DesktopCommandPaletteDialog), findsOneWidget);

        await _captureScreenshot(
          tester,
          paletteRepaintKey,
          'desktop_command_palette_$label.png',
        );

        final GlobalKey goalRepaintKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            key: UniqueKey(),
            child: RepaintBoundary(
              key: goalRepaintKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: Scaffold(
                  body: GoalSetupSheet(
                    onSubmit: (
                      int budgetTokens,
                      int maxMinutes,
                      String stopConditions,
                    ) {},
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(find.byType(GoalSetupSheet), findsOneWidget);

        await _captureScreenshot(
          tester,
          goalRepaintKey,
          'goal_setup_sheet_$label.png',
        );
      }

      await tester.binding.setSurfaceSize(null);
      tester.view.resetPhysicalSize();
      tester.view.resetDevicePixelRatio();
    },
  );
}
