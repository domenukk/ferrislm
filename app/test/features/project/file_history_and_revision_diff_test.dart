import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench/file_history_panel.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench/file_line_comment_sheet.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench/file_revision_diff_sheet.dart';
import 'package:ferrislm_app/src/features/timeline/rewind_confirm_dialog.dart';
import 'package:ferrislm_app/src/features/timeline/timeline_models.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _kScreenshotEnvVar = 'FLM_SCREENSHOT_DIR';

Future<void> _loadAppFonts(WidgetTester tester) async {
  await tester.runAsync(() async {
    final List<String> candidates = <String>[
      if (Platform.environment['FLUTTER_ROOT'] != null)
        '${Platform.environment['FLUTTER_ROOT']}/bin/cache/artifacts/material_fonts',
    ];
    Directory cur = File(Platform.resolvedExecutable).parent;
    for (int i = 0; i < 8; i++) {
      candidates.add('${cur.path}/artifacts/material_fonts');
      candidates.add('${cur.path}/cache/artifacts/material_fonts');
      candidates.add('${cur.path}/bin/cache/artifacts/material_fonts');
      final Directory parent = cur.parent;
      if (parent.path == cur.path) break;
      cur = parent;
    }
    Directory? dir;
    for (final String c in candidates) {
      final Directory d = Directory(c);
      if (d.existsSync()) {
        dir = d;
        break;
      }
    }
    if (dir == null) return;

    final Map<String, String> filesByLower = <String, String>{
      for (final FileSystemEntity e in dir.listSync())
        if (e is File) e.uri.pathSegments.last.toLowerCase(): e.path,
    };
    Future<ByteData> readFont(String filename) async {
      final String? resolved = filesByLower[filename.toLowerCase()];
      final Uint8List bytes =
          await File(resolved ?? '${dir!.path}/$filename').readAsBytes();
      return ByteData.view(bytes.buffer);
    }

    for (final String family in <String>[
      'Inter',
      'Roboto',
      '.SF Pro Text',
      '.SF UI Text',
      'Segoe UI',
      'JetBrains Mono',
      'JetBrainsMono',
      'RobotoMono',
      'monospace',
      'Consolas',
      'FlutterTest',
    ]) {
      final FontLoader loader = FontLoader(family)
        ..addFont(readFont('Roboto-Regular.ttf'))
        ..addFont(readFont('Roboto-Medium.ttf'))
        ..addFont(readFont('Roboto-Bold.ttf'))
        ..addFont(readFont('Roboto-Light.ttf'));
      await loader.load();
    }

    if (filesByLower.containsKey('materialicons-regular.otf')) {
      final FontLoader materialIcons = FontLoader('MaterialIcons')
        ..addFont(readFont('MaterialIcons-Regular.otf'));
      await materialIcons.load();
    }
  });
}

Future<void> _capturePng(
  WidgetTester tester,
  GlobalKey repaintKey,
  String filename,
) async {
  final String outDir = Platform.environment[_kScreenshotEnvVar] ?? '';
  if (outDir.isEmpty) return;

  final RenderObject? ro = repaintKey.currentContext?.findRenderObject();
  if (ro is! RenderRepaintBoundary) return;

  await tester.runAsync(() async {
    final ui.Image image = await ro.toImage(pixelRatio: 1.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    image.dispose();
    if (byteData == null) return;
    final File outFile = File('$outDir/$filename');
    await outFile.parent.create(recursive: true);
    await outFile.writeAsBytes(byteData.buffer.asUint8List(), flush: true);
  });
}

void main() {
  const ProjectFileItem sampleFile = ProjectFileItem(
    name: 'prerouter.rs',
    path: 'crates/flm-engine/src/prerouter.rs',
    isDirectory: false,
    sizeBytes: 4280,
    mimeType: 'text/x-rust',
    isModifiedByAi: true,
    createdAtMs: 1727210000000,
    modifiedAtMs: 1727213600000,
    content: 'pub struct PrerouterPlan {\n'
        '    pub owner_layer: usize,\n'
        '    pub top_k_experts: Vec<u16>,\n'
        '    pub verified_on_cpu: bool,\n'
        '}\n',
    history: <FileRevisionEntry>[
      FileRevisionEntry(
        version: 2,
        timestampMs: 1727213600000,
        author: WorkspaceRevisionAuthor.aiAgent,
        summary: 'Add verified_on_cpu field for Qwen2.5-0.5B-Instruct audit',
        sizeBytes: 4280,
        linesAdded: 2,
        linesRemoved: 1,
        contentSnapshot: 'pub struct PrerouterPlan {\n'
            '    pub owner_layer: usize,\n'
            '    pub top_k_experts: Vec<u16>,\n'
            '    pub verified_on_cpu: bool,\n'
            '}\n',
      ),
      FileRevisionEntry(
        version: 1,
        timestampMs: 1727210000000,
        author: WorkspaceRevisionAuthor.user,
        summary: 'Initial PrerouterPlan definition',
        sizeBytes: 4120,
        linesAdded: 4,
        linesRemoved: 0,
        contentSnapshot: 'pub struct PrerouterPlan {\n'
            '    pub owner_layer: usize,\n'
            '    pub top_k: usize,\n'
            '}\n',
      ),
    ],
  );

  for (final ({String name, Size size}) vp in <({String name, Size size})>[
    (name: 'desktop', size: const Size(1440, 900)),
    (name: 'tablet', size: const Size(834, 1194)),
    (name: 'phone', size: const Size(390, 844)),
  ]) {
    testWidgets(
      'FileHistoryAndInfoPanel, FileRevisionDiffSheet, FileLineCommentSheet, and RewindConfirmDialog layout & honesty on ${vp.name}',
      (WidgetTester tester) async {
        await _loadAppFonts(tester);
        tester.view.physicalSize = vp.size;
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        // 1. FileHistoryAndInfoPanel (exact line count, no fake ~tokens heuristic, responsive 2x2/4x1 tiles)
        {
          final GlobalKey repaintKey = GlobalKey();
          await tester.pumpWidget(
            ProviderScope(
              key: UniqueKey(),
              child: RepaintBoundary(
                key: repaintKey,
                child: MaterialApp(
                  debugShowCheckedModeBanner: false,
                  theme: AppTheme.dark(),
                  home: Scaffold(
                    appBar: AppBar(
                      title: const Text('File Provenance & History'),
                    ),
                    body: const Padding(
                      padding: EdgeInsets.all(12.0),
                      child: FileHistoryAndInfoPanel(item: sampleFile),
                    ),
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();
          expect(find.text('5 lines'), findsOneWidget);
          expect(find.textContaining('tokens'), findsNothing);
          await _capturePng(
            tester,
            repaintKey,
            'file_history_panel_${vp.name}.png',
          );
        }

        // 2. FileRevisionDiffSheet & FileLineCommentSheet
        {
          final GlobalKey repaintKey = GlobalKey();
          await tester.pumpWidget(
            ProviderScope(
              key: UniqueKey(),
              child: RepaintBoundary(
                key: repaintKey,
                child: MaterialApp(
                  debugShowCheckedModeBanner: false,
                  theme: AppTheme.dark(),
                  home: Scaffold(
                    appBar: AppBar(
                      title: const Text('Revision Diff & Line Review'),
                    ),
                    body: SingleChildScrollView(
                      padding: const EdgeInsets.all(12.0),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: <Widget>[
                          FileRevisionDiffSheet(
                            item: sampleFile,
                            revision: sampleFile.history.last,
                          ),
                          const SizedBox(height: 12.0),
                          const FileLineCommentSheet(
                            item: sampleFile,
                            initialLineNumber: 3,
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
          expect(find.textContaining('Diff: prerouter.rs'), findsOneWidget);
          expect(find.text('L3 / 6'), findsOneWidget);
          await _capturePng(
            tester,
            repaintKey,
            'file_revision_diff_and_comment_${vp.name}.png',
          );
        }

        // 3. RewindConfirmDialog
        {
          final GlobalKey repaintKey = GlobalKey();
          await tester.pumpWidget(
            ProviderScope(
              key: UniqueKey(),
              child: RepaintBoundary(
                key: repaintKey,
                child: MaterialApp(
                  debugShowCheckedModeBanner: false,
                  theme: AppTheme.dark(),
                  home: const Scaffold(
                    body: Center(
                      child: RewindConfirmDialog(
                        plan: RewindPlan(
                          mode: RewindMode.restoreAndContinue,
                          filesRestored: <FileChange>[
                            FileChange(
                              path: 'crates/flm-engine/src/prerouter.rs',
                              changeType: FileChangeType.modified,
                            ),
                            FileChange(
                              path:
                                  'app/lib/src/features/timeline/branch_graph_view.dart',
                              changeType: FileChangeType.modified,
                            ),
                          ],
                          irreversible: <SideEffectRecord>[
                            SideEffectRecord(
                              kind: SideEffectKind.shellExecution,
                              description:
                                  'Executed flm.exe run qwen2.5-0.5b-instruct (32 prompt tokens)',
                            ),
                          ],
                        ),
                        conversationId: 'conv-qwen25-audit',
                        branchId: 'main',
                        turnId: 'turn_2',
                      ),
                    ),
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();
          expect(
            find.text('modified crates/flm-engine/src/prerouter.rs'),
            findsOneWidget,
          );
          await _capturePng(
            tester,
            repaintKey,
            'rewind_confirm_dialog_${vp.name}.png',
          );
        }
      },
    );
  }
}
