import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench.dart';
import 'package:ferrislm_app/src/features/project/presentation/files_and_scripts_screen.dart';
import 'package:ferrislm_app/src/features/project/presentation/project_artifacts_gallery.dart';
import 'package:ferrislm_app/src/features/project/presentation/storage_analyzer_workbench.dart';
import 'package:ferrislm_app/src/features/project/providers/project_provider.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact_kind.dart';
import 'package:ferrislm_app/src/rust/api/storage.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../tasks/fake_script_runner_service.dart';
import 'in_memory_workspace_service.dart';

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

const String _rootId = 'sandbox';

WorkspaceRoot _sandboxRoot() => const WorkspaceRoot(
      id: _rootId,
      kind: WorkspaceRootKind.sandboxWorkspace,
      access: WorkspaceRootAccess.nativeFs,
      displayName: 'Sandbox Workspace',
      pathOrUri: '/workspace/ferrislm',
      writable: true,
    );

InMemoryWorkspaceService _buildWorkspaceService() {
  return InMemoryWorkspaceService(
    roots: <WorkspaceRoot>[_sandboxRoot()],
    files: <String, Map<String, String>>{
      _rootId: <String, String>{
        'eval_pipeline.py': 'import json\n\n'
            'def run_benchmark(batch_size: int = 16) -> dict[str, float]:\n'
            '    return {"tok_per_s": 142.8, "batch": float(batch_size)}\n\n'
            'if __name__ == "__main__":\n'
            '    print(json.dumps(run_benchmark()))\n',
        'kernel_dispatch.rs':
            'pub fn dispatch_matmul_q4k(rows: usize, cols: usize) -> usize {\n'
                '    rows.saturating_mul(cols)\n'
                '}\n',
        'release_notes.md': '# ferrisLM v0.9 Release Notes\n\n'
            '- Added zero-copy KV cache paging.\n'
            '- Reduced first-token latency by 28%.\n',
        'benchmarks.csv': 'model,quant,tok_s,vram_mb\n'
            'Gemma-4-E2B,Q4_K_M,142.8,1620\n'
            'Qwen2.5-Coder-3B,Q4_K_M,118.4,2140\n',
        'src/lib.rs': 'pub mod engine;\n',
      },
    },
  );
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
    'FilesAndScriptsScreen (WorkspaceBrowser) renders cleanly across 1280/800/390/320 viewports',
    (WidgetTester tester) async {
      for (final ({String name, Size size}) vp in viewports) {
        await tester.binding.setSurfaceSize(vp.size);
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final InMemoryWorkspaceService workspace = _buildWorkspaceService();
        final FakeScriptRunnerService runner = FakeScriptRunnerService(
          caps: embeddedOnlyCaps,
          eventsFor: (request) => successfulRunEvents(
            request,
            stdoutLine: '{"tok_per_s": 142.8}',
            durationMs: 18,
          ),
        );
        final GlobalKey repaintKey = GlobalKey();

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              workspaceServiceProvider.overrideWithValue(workspace),
              scriptRunnerServiceProvider.overrideWithValue(runner),
            ],
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: MediaQuery(
                data: MediaQueryData(size: vp.size),
                child: RepaintBoundary(
                  key: repaintKey,
                  child: const FilesAndScriptsScreen(),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        await _capturePng(
          tester,
          repaintKey,
          'project_workspace_browser_${vp.name}.png',
        );
      }
    },
  );

  testWidgets(
    'ProjectArtifactsGallery renders cleanly across 1280/800/390/320 viewports',
    (WidgetTester tester) async {
      for (final ({String name, Size size}) vp in viewports) {
        await tester.binding.setSurfaceSize(vp.size);
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final InMemoryWorkspaceService workspace = _buildWorkspaceService();
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            workspaceServiceProvider.overrideWithValue(workspace),
          ],
        );
        addTearDown(container.dispose);

        await container.read(projectProvider.notifier).refreshRoots();
        container.read(projectProvider.notifier).addArtifact(
              const ProjectArtifact(
                id: 'art_svg_arch',
                title: 'KV Cache Ring Topology',
                kind: ArtifactKind.visualDiagram,
                version: 3,
                parentTurnId: 'turn_1',
                createdAtMs: 1730000000000,
                tokenCount: 420,
                previewSnippet:
                    '<svg viewBox="0 0 240 120"><rect width="240" height="120"/></svg>',
              ),
            );
        container.read(projectProvider.notifier).addArtifact(
              const ProjectArtifact(
                id: 'art_md_spec',
                title: 'Speculative Decoding Design Note',
                kind: ArtifactKind.document,
                version: 2,
                parentTurnId: 'turn_2',
                createdAtMs: 1730000050000,
                tokenCount: 680,
                previewSnippet:
                    'Draft verification tree depth = 4 with acceptance threshold 0.82.',
              ),
            );

        final GlobalKey repaintKey = GlobalKey();
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: MediaQuery(
                data: MediaQueryData(size: vp.size),
                child: RepaintBoundary(
                  key: repaintKey,
                  child: const Scaffold(
                    body: ProjectArtifactsGallery(),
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
          repaintKey,
          'project_artifacts_gallery_${vp.name}.png',
        );
      }
    },
  );

  testWidgets(
    'StorageAnalyzerWorkbench renders cleanly across 1280/800/390/320 viewports',
    (WidgetTester tester) async {
      StorageAnalyzerFfiBindings.active = StorageAnalyzerFfiBindings(
        scanStorage: ({
          required List<String> workspaceRoots,
          int? freeDiskBytes,
        }) async =>
            const StorageBreakdownReportDto(
          totalBytes: 0,
          freeBytes: 0,
          reclaimableBytes: 0,
          categories: <StorageCategoryBreakdownDto>[],
          items: <StorageItemEntryDto>[],
        ),
        cleanStorageItems: ({
          required List<StorageCleanupActionDto> actions,
        }) async =>
            StorageCleanupReceiptDto(
          reclaimedBytes: 0,
          compressedTrajectories: actions.length,
        ),
        pruneOrphanedStorage: ({required List<String> workspaceRoots}) async =>
            const StorageCleanupReceiptDto(reclaimedBytes: 0, deletedBlobs: 1),
        pruneColdPrefixCaches: ({required List<String> workspaceRoots}) async =>
            const StorageCleanupReceiptDto(
          reclaimedBytes: 0,
          deletedPrefixCaches: 1,
        ),
        compactJujutsuStores: ({required List<String> workspaceRoots}) async =>
            const StorageCleanupReceiptDto(
          reclaimedBytes: 0,
          compactedJjRepos: 1,
        ),
      );
      addTearDown(() => StorageAnalyzerFfiBindings.active = null);

      for (final ({String name, Size size}) vp in viewports) {
        await tester.binding.setSurfaceSize(vp.size);
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final GlobalKey repaintKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: MediaQuery(
                data: MediaQueryData(size: vp.size),
                child: RepaintBoundary(
                  key: repaintKey,
                  child: const Scaffold(
                    body: StorageAnalyzerWorkbench(),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(
          find.byKey(const Key('storage_category_chip_model_cache')),
          findsOneWidget,
        );
        await _capturePng(
          tester,
          repaintKey,
          'project_storage_analyzer_${vp.name}.png',
        );
      }
    },
  );

  testWidgets(
    'FilePreviewWorkbench (Preview, Edit, History) renders cleanly across 1280/800/390/320 viewports',
    (WidgetTester tester) async {
      const ProjectFileItem sampleFile = ProjectFileItem(
        name: 'eval_pipeline.py',
        path: '/eval_pipeline.py',
        isDirectory: false,
        sizeBytes: 248,
        mimeType: 'text/x-python',
        modifiedAtMs: 1730000000000,
        isPinned: true,
        content: 'import json\n\n'
            'def run_benchmark(batch_size: int = 16) -> dict[str, float]:\n'
            '    return {"tok_per_s": 142.8, "batch": float(batch_size)}\n\n'
            'if __name__ == "__main__":\n'
            '    print(json.dumps(run_benchmark()))\n',
        history: <FileRevisionEntry>[
          FileRevisionEntry(
            version: 1,
            timestampMs: 1729996400000,
            author: WorkspaceRevisionAuthor.user,
            summary: 'Initial benchmark runner',
            sizeBytes: 180,
            linesAdded: 5,
            contentSnapshot: 'print("hello")\n',
          ),
          FileRevisionEntry(
            version: 2,
            timestampMs: 1730000000000,
            author: WorkspaceRevisionAuthor.aiAgent,
            summary: 'Added structured JSON output and batch parameter',
            sizeBytes: 248,
            linesAdded: 7,
            linesRemoved: 1,
            contentSnapshot: 'import json\n\n'
                'def run_benchmark(batch_size: int = 16) -> dict[str, float]:\n'
                '    return {"tok_per_s": 142.8, "batch": float(batch_size)}\n\n'
                'if __name__ == "__main__":\n'
                '    print(json.dumps(run_benchmark()))\n',
          ),
        ],
      );
      expect(
        sampleFile.effectiveHistory.first.version,
        equals(sampleFile.latestVersion),
      );
      expect(
        sampleFile.revisionCount,
        equals(sampleFile.effectiveHistory.length),
      );

      for (final FilePreviewMode mode in <FilePreviewMode>[
        FilePreviewMode.preview,
        FilePreviewMode.edit,
        FilePreviewMode.history,
      ]) {
        for (final ({String name, Size size}) vp in viewports) {
          await tester.binding.setSurfaceSize(vp.size);
          addTearDown(() => tester.binding.setSurfaceSize(null));

          final InMemoryWorkspaceService workspace = _buildWorkspaceService();
          final FakeScriptRunnerService runner = FakeScriptRunnerService(
            caps: embeddedOnlyCaps,
            eventsFor: (request) => successfulRunEvents(
              request,
              stdoutLine: '{"tok_per_s": 142.8}',
              durationMs: 18,
            ),
          );
          final GlobalKey repaintKey = GlobalKey();

          await tester.pumpWidget(
            ProviderScope(
              overrides: <Override>[
                workspaceServiceProvider.overrideWithValue(workspace),
                scriptRunnerServiceProvider.overrideWithValue(runner),
              ],
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: MediaQuery(
                  data: MediaQueryData(size: vp.size),
                  child: RepaintBoundary(
                    key: repaintKey,
                    child: Scaffold(
                      body: FilePreviewWorkbench(
                        item: sampleFile,
                        forcedMode: mode,
                      ),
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
            repaintKey,
            'file_preview_workbench_${mode.wireName}_${vp.name}.png',
          );
        }
      }
    },
  );
}
