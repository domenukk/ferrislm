import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/project/presentation/workspace_browser.dart';
import 'package:ferrislm_app/src/features/swarm/run_tree_sheet.dart';
import 'package:ferrislm_app/src/features/swarm/swarm_models.dart';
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

  const RunNodeModel sampleRootRun = RunNodeModel(
    runId: 'root_supervisor',
    role: 'Supervisor (Qwen3.5-0.8B-MLX-4bit)',
    state: RunStateKind.running,
    priority: RunPriorityKind.interactive,
    tokensUsed: 420,
    tokenBudget: 2048,
    toolCallsUsed: 3,
    toolCallBudget: 12,
    wallClockMs: 2000,
    latestActivitySnippet:
        'Multi-agent swarm orchestration and virtual filesystem inspection improve developer productivity by automating analysis.',
    children: <RunNodeModel>[
      RunNodeModel(
        runId: 'child_vfs_inspector',
        parentRunId: 'root_supervisor',
        role: 'VFS Codebase Researcher',
        state: RunStateKind.running,
        priority: RunPriorityKind.background,
        tokensUsed: 280,
        tokenBudget: 1024,
        toolCallsUsed: 2,
        toolCallBudget: 8,
        wallClockMs: 1400,
        latestActivitySnippet: 'Scanning crates/flm-engine/src/lib.rs...',
      ),
      RunNodeModel(
        runId: 'child_verifier',
        parentRunId: 'root_supervisor',
        role: 'Kernel Parity Verifier',
        state: RunStateKind.suspendedBudgetExhausted,
        priority: RunPriorityKind.bulk,
        tokensUsed: 500,
        tokenBudget: 500,
        toolCallsUsed: 4,
        toolCallBudget: 4,
        wallClockMs: 1800,
        latestActivitySnippet: 'Completed Q4_0 matmul parity check on WGPU.',
      ),
    ],
  );

  for (final ({String name, Size size}) vp in viewports) {
    testWidgets(
      'RunTreeSheet and WorkspaceBrowser render cleanly with measured telemetry on ${vp.name}',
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
        final SandboxMemoryWorkspaceService sandboxWorkspace =
            SandboxMemoryWorkspaceService(
          files: const <String, Map<String, String>>{
            'sandbox': defaultWorkspaceStarterFiles,
          },
        );
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(mockBackend),
            workspaceServiceProvider.overrideWithValue(sandboxWorkspace),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: RepaintBoundary(
              key: rootKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: Scaffold(
                  body: SafeArea(
                    child: RunTreeSheet(
                      rootRun: sampleRootRun,
                      onPause: (_) {},
                      onCancel: (_) {},
                      onSteer: (_) {},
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
        // Total tokens = 420 + 280 + 500 = 1200; maxWallClockMs = 2000ms -> 600.0 tok/s (not hardcoded 38.5)
        expect(find.text('1200 tokens · 600.0 tok/s'), findsOneWidget);
        expect(find.textContaining('38.5'), findsNothing);

        await _capturePng(
          tester,
          rootKey,
          'swarm_run_tree_sheet_${vp.name}.png',
        );

        // Now render WorkspaceBrowser with populated starter files across the same viewport
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: RepaintBoundary(
              key: rootKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: const Scaffold(
                  body: SafeArea(
                    child: WorkspaceBrowser(diffCount: 3),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 400));

        expect(tester.takeException(), isNull);
        expect(find.text('README.md'), findsWidgets);
        expect(find.textContaining('tok'), findsNothing);

        await _capturePng(
          tester,
          rootKey,
          'workspace_browser_${vp.name}.png',
        );

        // Select eval_pipeline.py to also exercise FilePreviewWorkbench across desktop, tablet, and phone
        container.read(selectedWorkspaceFilePathProvider.notifier).state =
            'eval_pipeline.py';
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 400));

        expect(tester.takeException(), isNull);

        await _capturePng(
          tester,
          rootKey,
          'file_preview_workbench_${vp.name}.png',
        );
      },
    );
  }
}
