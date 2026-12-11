import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/benchmark/models/model_benchmark_report.dart';
import 'package:ferrislm_app/src/features/benchmark/presentation/model_benchmark_sheet.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_training_studio_sheet.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _BenchmarkMockBackendService extends MockBackendService
    implements BenchmarkCapableBackendService {
  @override
  Future<bool> cancelModelBenchmark() async => true;

  @override
  Stream<ModelBenchmarkEvent> runModelBenchmark(ModelBenchmarkConfig config) {
    return Stream<ModelBenchmarkEvent>.fromIterable(<ModelBenchmarkEvent>[
      const ModelBenchmarkDecodeTokenEvent(
        index: 8,
        total: 16,
        tokenText: ' Prefill',
        instantaneousTokPerS: 64.2,
        rssBytes: 268435456,
        vramBytes: 167772160,
      ),
      const ModelBenchmarkDecodeTokenEvent(
        index: 16,
        total: 16,
        tokenText: ' and decode throughput verified.',
        instantaneousTokPerS: 68.4,
        rssBytes: 285212672,
        vramBytes: 167772160,
      ),
      ModelBenchmarkCompletedEvent(
        ModelBenchmarkReport(
          modelId: config.modelId,
          presetName: config.presetName,
          promptTokens: config.promptTokens,
          decodeTokens: config.decodeTokens,
          warmupTokens: config.warmupTokens,
          prefillTokPerS: 29.07,
          decodeTokPerS: 68.40,
          ttftMs: 1100.88,
          itlP10Ms: 13.9,
          itlP50Ms: 14.6,
          itlP90Ms: 15.8,
          itlMpr: 1.13,
          gpuSaturationPct: 88.5,
          peakRssBytes: 285212672,
          peakVramBytes: 167772160,
          phaseBreakdown: const <PhaseBreakdownEntry>[
            PhaseBreakdownEntry(
              phaseKey: 'attention',
              label: 'Attention',
              durationUs: 5420.0,
              percentage: 37.1,
            ),
            PhaseBreakdownEntry(
              phaseKey: 'ffn',
              label: 'Dense FFN',
              durationUs: 7180.0,
              percentage: 49.2,
            ),
            PhaseBreakdownEntry(
              phaseKey: 'lm_head',
              label: 'LM Head',
              durationUs: 2000.0,
              percentage: 13.7,
            ),
          ],
          residencyReceipt: const ResidencyAndMemoryReceipt(
            residencyClass: 'Class D (Dense)',
            streamMode: 'ZeroIo',
            expertHitRatePct: 100.0,
            slotPoolAdmittedSlots: 0,
            slotPoolCapacitySlots: 0,
            peakRssBytes: 285212672,
            rssBudgetBytes: 1073741824,
            peakVramBytes: 167772160,
            vramBudgetBytes: 536870912,
          ),
          generatedPreview: 'Prefill and decode throughput verified.',
          markdownReceipt: '### Qwen3.5-2B Benchmark Receipt',
          jsonReceipt: '{"model_id":"qwen3.5-2b"}',
        ),
      ),
    ]);
  }
}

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
  final String label;
  final Size size;

  const _ViewportSpec(this.label, this.size);
}

const List<_ViewportSpec> _viewports = <_ViewportSpec>[
  _ViewportSpec('desktop', Size(1440, 900)),
  _ViewportSpec('tablet', Size(834, 1194)),
  _ViewportSpec('phone', Size(390, 844)),
];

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
    final File file = File('$outDir/$filename');
    await file.parent.create(recursive: true);
    await file.writeAsBytes(byteData.buffer.asUint8List(), flush: true);
  });
}

void main() {
  setUpAll(() async {
    await _loadSdkFonts();
  });

  for (final _ViewportSpec vp in _viewports) {
    testWidgets(
      'ModelBenchmarkSheet and ModelTrainingStudioSheet render cleanly on ${vp.label}',
      (WidgetTester tester) async {
        tester.view.physicalSize = vp.size;
        tester.view.devicePixelRatio = 1.0;
        await tester.binding.setSurfaceSize(vp.size);
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
          return tester.binding.setSurfaceSize(null);
        });

        final GlobalKey benchmarkKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(
                _BenchmarkMockBackendService(),
              ),
            ],
            child: RepaintBoundary(
              key: benchmarkKey,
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

        await tester.tap(find.byKey(const Key('benchmark_run_button')));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        await _capturePng(
          tester,
          benchmarkKey,
          'model_benchmark_sheet_${vp.label}.png',
        );

        final GlobalKey trainingKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
            ],
            child: RepaintBoundary(
              key: trainingKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: const Scaffold(
                  body: ModelTrainingStudioSheet(
                    initialModelId: 'qwen3.5-2b',
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        await _capturePng(
          tester,
          trainingKey,
          'model_training_studio_sheet_${vp.label}.png',
        );
      },
    );
  }
}
