import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/project/presentation/storage_analyzer_workbench.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact.dart';
import 'package:ferrislm_app/src/features/studio/presentation/datasheet_view.dart';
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

  testWidgets(
    'StorageAnalyzerWorkbench stacked bar renders at full 10px height and DataSheetView switches chart modes without Scaffold across viewports',
    (WidgetTester tester) async {
      final ArtifactRecord csvArtifact = ArtifactRecord.initial(
        id: 'art_datasheet_bench',
        title: 'Model Throughput Scorecard',
        kind: ArtifactKind.dataSheet,
        createdAt: DateTime.utc(2026, 9, 25),
        content: 'Model,Prefill_ms,Decode_tok_s,KV_MiB\n'
            'Qwen3.5-0.8B,638.7,42.5,90.0\n'
            'Qwen3.5-2B,1066.9,28.4,160.0\n'
            'Qwen2.5-0.5B,979.8,31.2,48.0\n'
            'Qwen2.5-VL-3B,2140.5,14.8,320.0',
      );

      for (final vp in _viewports) {
        tester.view.physicalSize = vp.size;
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final storageKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: RepaintBoundary(
                key: storageKey,
                child: const StorageAnalyzerWorkbench(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        // Verify stacked bar exists and its colored segment Containers have height == 10.0 (> 0.0)
        final stackedBarFinder = find.byKey(
          const Key('storage_analyzer_stacked_bar'),
        );
        expect(stackedBarFinder, findsOneWidget);
        final stackedBarRow = find.descendant(
          of: stackedBarFinder,
          matching: find.byType(Row),
        );
        final segmentContainers = find.descendant(
          of: stackedBarRow,
          matching: find.byType(Container),
        );
        expect(segmentContainers, findsWidgets);
        for (final element in segmentContainers.evaluate()) {
          final box = element.renderObject as RenderBox?;
          if (box != null && box.hasSize) {
            expect(box.size.height, closeTo(10.0, 0.1));
          }
        }

        await _captureScreenshot(
          tester,
          storageKey,
          'storage_analyzer_workbench_${vp.name}.png',
        );

        final sheetKey = GlobalKey();
        await tester.pumpWidget(
          MaterialApp(
            debugShowCheckedModeBanner: false,
            theme: AppTheme.dark(),
            home: RepaintBoundary(
              key: sheetKey,
              child: DataSheetView(artifact: csvArtifact),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        await _captureScreenshot(
          tester,
          sheetKey,
          'datasheet_view_${vp.name}.png',
        );

        // Switch to Bar Chart mode and Pie Chart mode
        await tester.tap(find.byIcon(Icons.bar_chart_outlined));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        await tester.tap(find.byIcon(Icons.pie_chart_outline));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
      }
    },
  );
}
