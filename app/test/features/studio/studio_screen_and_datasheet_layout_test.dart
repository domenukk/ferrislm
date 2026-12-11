import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact_kind.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact_record.dart';
import 'package:ferrislm_app/src/features/studio/models/studio_tab.dart';
import 'package:ferrislm_app/src/features/studio/models/webview_observation_event.dart';
import 'package:ferrislm_app/src/features/studio/presentation/datasheet_view.dart';
import 'package:ferrislm_app/src/features/studio/presentation/document_reader_view.dart';
import 'package:ferrislm_app/src/features/studio/presentation/studio_screen.dart';
import 'package:ferrislm_app/src/features/studio/presentation/study_deck_view.dart';
import 'package:ferrislm_app/src/features/studio/presentation/visual_diagram_view.dart';
import 'package:ferrislm_app/src/features/studio/providers/studio_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

bool _fontsLoaded = false;

Future<void> _loadSdkFonts() async {
  if (_fontsLoaded) return;
  final String sdkCache = (Directory(
              "${File(Platform.resolvedExecutable).parent.parent.parent.path}/material_fonts")
          .existsSync()
      ? "${File(Platform.resolvedExecutable).parent.parent.parent.path}/material_fonts"
      : "${File(Platform.resolvedExecutable).parent.parent.parent.path}/artifacts/material_fonts");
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

  const String sampleCsv = 'Model,Decode tok/s,Prefill tok/s,Peak RSS MiB\n'
      'Qwen3.5-0.8B-MLX-4bit,118.4,54.2,184.0\n'
      'Qwen3.5-2B-MLX-4bit,68.4,29.1,272.0\n'
      'Qwen2.5-0.5B-Instruct,52.8,24.6,348.0\n'
      'Qwen2.5-VL-3B-Instruct,21.5,11.2,1420.0\n';

  for (final ({String name, Size size}) vp in viewports) {
    testWidgets(
      'StudioScreen and DataSheetView render table and pie chart cleanly on ${vp.name}',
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
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(mockBackend),
          ],
        );
        addTearDown(container.dispose);

        container.read(studioProvider.notifier).openArtifact(
              ArtifactRecord.initial(
                id: 'sheet_benchmark_matrix',
                title: 'edge0_benchmark_matrix.csv',
                kind: ArtifactKind.dataSheet,
                content: sampleCsv,
              ),
            );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: RepaintBoundary(
              key: rootKey,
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
        expect(find.byType(DataSheetView), findsOneWidget);
        expect(find.text('Qwen3.5-0.8B-MLX-4bit'), findsOneWidget);

        await _capturePng(
          tester,
          rootKey,
          'studio_datasheet_table_${vp.name}.png',
        );

        // Switch DataSheetView to Pie Chart mode
        final Finder pieChartSegment = find.byIcon(Icons.pie_chart_outline);
        await tester.tap(pieChartSegment);
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 300));

        expect(tester.takeException(), isNull);
        expect(find.text('Qwen3.5-0.8B-MLX-4bit'), findsOneWidget);

        await _capturePng(
          tester,
          rootKey,
          'studio_datasheet_pie_chart_${vp.name}.png',
        );

        // Add v2 revision and switch to Code tab with compareDiff enabled
        final StudioNotifier notifier = container.read(studioProvider.notifier);
        notifier.patchArtifact(
          newContent: '${sampleCsv}Qwen3-0.6B-Instruct,49.2,23.1,412.0\n',
          summary: 'Added Qwen3-0.6B-Instruct row',
        );
        notifier.selectTab(StudioTab.source);
        notifier.toggleCompareDiff(enabled: true, oldVersion: 1);
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 300));

        expect(tester.takeException(), isNull);
        await _capturePng(
          tester,
          rootKey,
          'studio_code_diff_${vp.name}.png',
        );

        // Record console + runtime error events and switch to Activity tab
        notifier.recordObservationEvent(
          const ConsoleLogObservationEvent(
            level: LogLevel.info,
            message: 'Loaded 5 rows into benchmark matrix (peak RSS 1420 MiB)',
            timestampMs: 1727200000120,
          ),
        );
        notifier.recordObservationEvent(
          const RuntimeErrorObservationEvent(
            message:
                'TypeError: Cannot read properties of undefined (reading "tokPerSec")',
            sourceLine: 42,
            sourceColumn: 18,
            sourceUrl: 'sandbox://app.js',
            stackTrace:
                'at renderChart (sandbox://app.js:42:18)\nat main (sandbox://app.js:12:5)',
            timestampMs: 1727200000450,
          ),
        );
        notifier.selectTab(StudioTab.activity);
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 300));

        expect(tester.takeException(), isNull);
        await _capturePng(
          tester,
          rootKey,
          'studio_activity_tab_${vp.name}.png',
        );
      },
    );

    testWidgets(
      'StudyDeckView, DocumentReaderView, and VisualDiagramView render without parent Scaffold on ${vp.name}',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(vp.size);
        tester.view.physicalSize = vp.size;
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() async {
          await tester.binding.setSurfaceSize(null);
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final GlobalKey deckKey = GlobalKey();
        final ArtifactRecord deckArtifact = ArtifactRecord.initial(
          id: 'deck_kv_cache',
          title: 'KV Cache & PagedAttention Study Deck',
          kind: ArtifactKind.studyDeck,
          content:
              'Q: What does Q4_0 block quantization store per 32 weights?\n'
              'A: One f16 scale factor and 16 packed nibbles (18 bytes per block).\n'
              'Hint: Think 32 * 0.5 bytes + 2 bytes\n'
              '---\n'
              'Q: Why does Prerouter staging improve MoE decode throughput?\n'
              'A: It overlaps PCIe/DMA expert prefetch with the preceding layer compute.',
        );

        await tester.pumpWidget(
          MaterialApp(
            debugShowCheckedModeBanner: false,
            theme: AppTheme.dark(),
            home: RepaintBoundary(
              key: deckKey,
              child: StudyDeckView(artifact: deckArtifact),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        await _capturePng(
          tester,
          deckKey,
          'study_deck_view_${vp.name}.png',
        );

        // Switch StudyDeckView to Quiz mode
        await tester.tap(find.byIcon(Icons.quiz_outlined));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        await _capturePng(
          tester,
          deckKey,
          'study_deck_quiz_${vp.name}.png',
        );

        // Test DocumentReaderView with TOC and Diff mode
        final GlobalKey docKey = GlobalKey();
        final ArtifactRecord docArtifact = ArtifactRecord.initial(
          id: 'doc_arch',
          title: 'Architecture Notes',
          kind: ArtifactKind.document,
          content: '# FerrisLM Engine Architecture\n\n'
              '## KV Budget Allocation\n'
              'The synchronous decode thread preallocates paged KV slots.\n\n'
              '## MoE Prerouter Prefetch\n'
              'Expert weights stream asynchronously into ring-buffer slots.',
        ).addVersion(
          '# FerrisLM Engine Architecture\n\n'
          '## KV Budget Allocation\n'
          'The synchronous decode thread preallocates paged KV slots with zero heap allocations.\n\n'
          '## MoE Prerouter Prefetch\n'
          'Expert weights stream asynchronously into ring-buffer slots.',
          summary: 'Clarify zero heap allocations',
        );

        await tester.pumpWidget(
          MaterialApp(
            debugShowCheckedModeBanner: false,
            theme: AppTheme.dark(),
            home: RepaintBoundary(
              key: docKey,
              child: DocumentReaderView(
                artifact: docArtifact,
                compareDiff: true,
                compareOldVersion: 1,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        await _capturePng(
          tester,
          docKey,
          'document_reader_diff_${vp.name}.png',
        );

        // Test VisualDiagramView
        final GlobalKey diagKey = GlobalKey();
        final ArtifactRecord diagArtifact = ArtifactRecord.initial(
          id: 'diag_pipeline',
          title: 'Decode Pipeline',
          kind: ArtifactKind.visualDiagram,
          content: 'graph TD\n'
              '  Embed["Token Embedding"] --> Attn["GQA Attention + RoPE"]\n'
              '  Attn --> MoE["Sparse MoE / SwiGLU"]\n'
              '  MoE --> Head["LM Head Logits"]',
        );

        await tester.pumpWidget(
          MaterialApp(
            debugShowCheckedModeBanner: false,
            theme: AppTheme.dark(),
            home: RepaintBoundary(
              key: diagKey,
              child: VisualDiagramView(artifact: diagArtifact),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        await _capturePng(
          tester,
          diagKey,
          'visual_diagram_view_${vp.name}.png',
        );
      },
    );
  }
}
