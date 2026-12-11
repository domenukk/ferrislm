import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:ferrislm_app/src/core/constants/studio_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/nerd_stats_data.dart';
import 'package:ferrislm_app/src/features/nerd_stats/presentation/turn_nerd_stats_modal.dart';
import 'package:ferrislm_app/src/features/nerd_stats/state/nerd_stats_providers.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/expert_activation_heatmap.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/nerd_stats_hud.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/nerd_stats_panel.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact_kind.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact_record.dart';
import 'package:ferrislm_app/src/features/studio/models/studio_tab.dart';
import 'package:ferrislm_app/src/features/studio/presentation/studio_screen.dart';
import 'package:ferrislm_app/src/features/studio/providers/studio_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _screenshotDir = '/tmp/ferrislm_visual_audit';

bool _fontsLoaded = false;

Future<void> _loadSdkFonts() async {
  if (_fontsLoaded) return;
  final String sdkParent =
      File(Platform.resolvedExecutable).parent.parent.parent.path;
  final String sdkCache = Directory('$sdkParent/material_fonts').existsSync()
      ? '$sdkParent/material_fonts'
      : '$sdkParent/artifacts/material_fonts';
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
  final RenderRepaintBoundary? boundary =
      repaintKey.currentContext?.findRenderObject() as RenderRepaintBoundary?;
  if (boundary == null) return;
  await tester.runAsync(() async {
    final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    if (byteData == null) return;
    final File outFile = File('$_screenshotDir/$filename');
    await outFile.parent.create(recursive: true);
    await outFile.writeAsBytes(byteData.buffer.asUint8List());
  });
}

class _FixedNerdStatsNotifier extends NerdStatsNotifier {
  _FixedNerdStatsNotifier(super.ref, NerdStatsData initialData) {
    state = initialData;
  }
}

void main() {
  setUpAll(() async {
    await _loadSdkFonts();
  });

  const List<({String name, Size size})> viewports =
      <({String name, Size size})>[
    (name: 'desktop', size: Size(1280, 900)),
    (name: 'tablet', size: Size(800, 1024)),
    (name: 'phone', size: Size(390, 844)),
    (name: 'ultra_narrow', size: Size(320, 740)),
  ];

  testWidgets(
    'TurnNerdStatsModal renders cleanly across 1280/800/390/320 viewports',
    (WidgetTester tester) async {
      const List<List<int>> heatmapGrid = <List<int>>[
        <int>[14, 2, 11, 0, 8, 1, 6, 3],
        <int>[3, 15, 0, 12, 2, 9, 1, 4],
        <int>[10, 1, 13, 4, 11, 0, 5, 2],
        <int>[2, 12, 5, 14, 1, 8, 11, 0],
      ];
      const List<LayerTimingBreakdownModel> timings =
          <LayerTimingBreakdownModel>[
        LayerTimingBreakdownModel(
          layerIdx: 0,
          attentionUs: 420,
          moeRoutingUs: 65,
          moeDispatchUs: 680,
          repairIoUs: 0,
        ),
        LayerTimingBreakdownModel(
          layerIdx: 1,
          attentionUs: 435,
          moeRoutingUs: 68,
          moeDispatchUs: 710,
          repairIoUs: 190,
        ),
        LayerTimingBreakdownModel(
          layerIdx: 2,
          attentionUs: 410,
          moeRoutingUs: 62,
          moeDispatchUs: 695,
          repairIoUs: 0,
        ),
        LayerTimingBreakdownModel(
          layerIdx: 3,
          attentionUs: 428,
          moeRoutingUs: 64,
          moeDispatchUs: 702,
          repairIoUs: 85,
        ),
      ];
      const MessageStats stats = MessageStats(
        tokensPerSecond: 48.4,
        totalDuration: Duration(milliseconds: 1280),
        ttftMs: 84.5,
        promptTokens: 192,
        completionTokens: 64,
        totalTokens: 256,
        modelId: 'qwen3-30b-a3b-q4',
        weightsFormat: 'Q4_K_M affine group=64 (SafeTensors)',
        peakRssBytes: 1503238553,
        peakVramBytes: 671088640,
        expertsLoadedFromDiskCount: 3,
        bytesStreamedFromDisk: 25165824,
        expertActivationHeatmap: heatmapGrid,
        layerTimings: timings,
      );
      final ExpertActivationSummary summary =
          ExpertActivationSummary.fromHeatmap(heatmapGrid);

      for (final ({String name, Size size}) vp in viewports) {
        await tester.binding.setSurfaceSize(vp.size);
        tester.view.physicalSize = vp.size;
        tester.view.devicePixelRatio = 1.0;

        final GlobalKey repaintKey = GlobalKey();
        await tester.pumpWidget(
          RepaintBoundary(
            key: repaintKey,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: const Scaffold(
                body: Center(
                  child: TurnNerdStatsModal(stats: stats),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(find.byKey(const Key('turn_nerd_stats_modal')), findsOneWidget);
        if (vp.size.width < NerdStatsConstants.compactSectionHeaderBreakpoint) {
          expect(find.text(summary.routedPairsCompactLabel), findsOneWidget);
        }

        await _capturePng(
          tester,
          repaintKey,
          'turn_nerd_stats_modal_${vp.name}.png',
        );
      }

      await tester.binding.setSurfaceSize(null);
      tester.view.resetPhysicalSize();
      tester.view.resetDevicePixelRatio();
    },
  );

  testWidgets(
    'NerdStatsPanel and NerdStatsHud render cleanly across 1280/800/390/320 viewports',
    (WidgetTester tester) async {
      final NerdStatsData snapshot = NerdStatsData(
        tokensPerSecond: 54.2,
        prefillTokensPerSecond: 312.8,
        ttftMs: 76.4,
        interTokenLatencyP50Ms: 18.4,
        interTokenLatencyP95Ms: 22.1,
        activeSessions: 2,
        queueDepth: 0,
        turnTokensIn: 164,
        turnTokensOut: 92,
        turnTokensTotal: 256,
        convTokensIn: 820,
        convTokensOut: 490,
        convTokensTotal: 1310,
        lifetimeTokensIn: 4820,
        lifetimeTokensOut: 3190,
        lifetimeTokensTotal: 8010,
        contextUsed: 1310,
        contextBudget: 8192,
        compactionCount: 1,
        memoryReclaimedBytes: 16777216,
        hostRssMb: 1360.0,
        cpuUsagePercent: 42.5,
        thermalState: DeviceThermalState.nominal,
        frameRasterMs: 4.2,
        frameBuildMs: 2.1,
        droppedFrames: 0,
        timestamp: DateTime.utc(2026, 10, 7, 17, 0),
      );

      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          nerdStatsEnabledProvider.overrideWith((_) => true),
          nerdStatsNotifierProvider.overrideWith(
            (Ref ref) => _FixedNerdStatsNotifier(ref, snapshot),
          ),
          rollingThroughputHistoryProvider.overrideWithValue(
            const <double>[48.0, 50.2, 51.8, 53.1, 54.2],
          ),
          rollingLatencyHistoryProvider.overrideWithValue(
            const <double>[20.8, 19.9, 19.2, 18.8, 18.4],
          ),
          rollingRssHistoryProvider.overrideWithValue(
            const <double>[1310.0, 1325.0, 1340.0, 1352.0, 1360.0],
          ),
        ],
      );
      addTearDown(container.dispose);

      for (final ({String name, Size size}) vp in viewports) {
        await tester.binding.setSurfaceSize(vp.size);
        tester.view.physicalSize = vp.size;
        tester.view.devicePixelRatio = 1.0;

        final GlobalKey repaintKey = GlobalKey();
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: RepaintBoundary(
              key: repaintKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: const Scaffold(
                  body: Column(
                    children: <Widget>[
                      Padding(
                        padding: EdgeInsets.all(8.0),
                        child: NerdStatsHud(),
                      ),
                      Expanded(
                        child: SingleChildScrollView(
                          padding: EdgeInsets.all(12.0),
                          child: NerdStatsPanel(),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        if (vp.size.width < NerdStatsConstants.compactSearchBreakpoint) {
          expect(
            find.text(NerdStatsConstants.compactSearchPlaceholder),
            findsOneWidget,
          );
        }

        await _capturePng(
          tester,
          repaintKey,
          'nerd_stats_panel_${vp.name}.png',
        );
      }

      await tester.binding.setSurfaceSize(null);
      tester.view.resetPhysicalSize();
      tester.view.resetDevicePixelRatio();
    },
  );

  testWidgets(
    'StudioScreen renders cleanly across 1280/800/390/320 viewports',
    (WidgetTester tester) async {
      const String sampleCsv = 'Model,Decode tok/s,Prefill tok/s,Peak RSS MiB\n'
          'Qwen3.5-0.8B-MLX-4bit,118.4,54.2,184.0\n'
          'Qwen3.5-2B-MLX-4bit,68.4,29.1,272.0\n'
          'Qwen2.5-0.5B-Instruct,52.8,24.6,348.0\n';

      final MockBackendService mockBackend = MockBackendService();
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          backendServiceProvider.overrideWithValue(mockBackend),
        ],
      );
      addTearDown(container.dispose);

      final StudioNotifier notifier = container.read(studioProvider.notifier);
      notifier.openArtifact(
        ArtifactRecord.initial(
          id: 'sheet_bench',
          title: 'edge0_throughput_matrix.csv',
          kind: ArtifactKind.dataSheet,
          content: sampleCsv,
        ),
      );
      notifier.patchArtifact(
        newContent: '${sampleCsv}Qwen3-0.6B-Instruct,49.2,23.1,412.0\n',
        summary: 'Add Qwen3-0.6B-Instruct benchmark row',
      );
      notifier.selectTab(StudioTab.preview);

      for (final ({String name, Size size}) vp in viewports) {
        await tester.binding.setSurfaceSize(vp.size);
        tester.view.physicalSize = vp.size;
        tester.view.devicePixelRatio = 1.0;

        final GlobalKey repaintKey = GlobalKey();
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: RepaintBoundary(
              key: repaintKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: const StudioScreen(),
              ),
            ),
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 300));

        expect(tester.takeException(), isNull);
        if (vp.size.width >= 900.0) {
          expect(
            find.text(StudioConstants.compactArtifactSearchPlaceholder),
            findsOneWidget,
          );
        }

        await _capturePng(
          tester,
          repaintKey,
          'studio_screen_${vp.name}.png',
        );
      }

      await tester.binding.setSurfaceSize(null);
      tester.view.resetPhysicalSize();
      tester.view.resetDevicePixelRatio();
    },
  );
}
