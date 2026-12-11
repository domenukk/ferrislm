import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/services/workspace_service.dart'
    show WorkspaceRootAccess, WorkspaceRootKind;
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench/forward_to_editor_panel.dart';
import 'package:ferrislm_app/src/features/review/diff_view.dart';
import 'package:ferrislm_app/src/features/review/review_models.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/features/tool/presentation/trajectory_step_group_card.dart';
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

  final List<ToolExecution> sampleStepGroupTools = <ToolExecution>[
    const ToolExecution(
      id: 'step-read-1',
      name: 'read_file',
      rawArgs:
          '{"path":"crates/flm-runtime/src/engine/speculative_decode_verifier_kernel_bridge.rs"}',
      lifecycle: ToolLifecycleState.done,
      duration: Duration(milliseconds: 14),
      resultPreview: 'Read 342 lines (12.8 KB)',
    ),
    const ToolExecution(
      id: 'step-edit-2',
      name: 'edit_file',
      rawArgs:
          '{"path":"crates/flm-runtime/src/engine/speculative_decode_verifier_kernel_bridge.rs"}',
      lifecycle: ToolLifecycleState.done,
      duration: Duration(milliseconds: 38),
      resultPreview: 'Updated speculative tree verification mask alignment',
    ),
    const ToolExecution(
      id: 'step-bash-3',
      name: 'bash',
      rawArgs:
          '{"command":"cargo test -p flm-runtime --test speculative_decode_parity_test -- --nocapture"}',
      lifecycle: ToolLifecycleState.done,
      duration: Duration(milliseconds: 620),
      resultPreview: 'test result: ok. 6 passed; 0 failed; 0 ignored',
    ),
  ];

  final FileChangeSet sampleChangeSet = FileChangeSet(
    turnId: 'turn-spec-verifier',
    authorRunText: 'qwen2.5-0.5b-instruct',
    timestamp: DateTime.utc(2026, 9, 24),
    isApproved: true,
    filePath: 'crates/flm-runtime/src/engine/speculative_decode_verifier.rs',
    comments: const <ReviewCommentModel>[
      ReviewCommentModel(
        id: 'rc-1',
        lineNumber: 42,
        text: 'Verified against Qwen2.5-0.5B-Instruct greedy draft token tree.',
        isDeletion: false,
        isObsolete: false,
      ),
    ],
    hunks: const <DiffHunk>[
      DiffHunk(
        header: '@@ -40,4 +40,5 @@ impl SpeculativeVerifier {',
        lines: <DiffLine>[
          ContextDiffLine(
            oldLineNumber: 40,
            newLineNumber: 40,
            text:
                '    pub fn verify_draft_tokens(&mut self) -> Result<usize> {',
          ),
          RemovedDiffLine(
            oldLineNumber: 41,
            text: '        let stride = 16;',
          ),
          AddedDiffLine(
            newLineNumber: 41,
            text: '        let stride = self.config.max_draft_tree_width;',
          ),
          AddedDiffLine(
            newLineNumber: 42,
            text: '        self.metrics.record_tree_width(stride);',
          ),
        ],
      ),
    ],
  );

  const ProjectFileItem sampleFileItem = ProjectFileItem(
    name: 'speculative_decode_verifier.rs',
    path: 'crates/flm-runtime/src/engine/speculative_decode_verifier.rs',
    isDirectory: false,
    sizeBytes: 4096,
    content:
        'pub struct SpeculativeVerifier {\n    pub max_tree_width: usize,\n}\n',
  );

  const ProjectWorkspace sampleWorkspace = ProjectWorkspace(
    id: 'ws-ferrislm',
    name: 'ferrislm',
    kind: WorkspaceRootKind.userGrantedFolder,
    access: WorkspaceRootAccess.nativeFs,
    rootPath: '/workspace/ferrislm',
    writable: true,
  );

  for (final _ViewportSpec vp in _viewports) {
    testWidgets(
      'TrajectoryStepGroupCard, DiffView, and ForwardToEditorPanel layout cleanly on ${vp.label}',
      (WidgetTester tester) async {
        tester.view.physicalSize = vp.size;
        tester.view.devicePixelRatio = 1.0;
        await tester.binding.setSurfaceSize(vp.size);
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
          return tester.binding.setSurfaceSize(null);
        });

        final GlobalKey repaintKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: RepaintBoundary(
                key: repaintKey,
                child: Scaffold(
                  body: SingleChildScrollView(
                    padding: const EdgeInsets.all(12.0),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: <Widget>[
                        TrajectoryStepGroupCard(
                          tools: sampleStepGroupTools,
                          alwaysShowHeader: true,
                          initiallyExpanded: false,
                        ),
                        const SizedBox(height: 10.0),
                        TrajectoryStepGroupCard(
                          tools: sampleStepGroupTools,
                          alwaysShowHeader: true,
                          initiallyExpanded: true,
                        ),
                        const SizedBox(height: 10.0),
                        SizedBox(
                          height: 250.0,
                          child: DiffView(changeSet: sampleChangeSet),
                        ),
                        const SizedBox(height: 10.0),
                        ForwardToEditorPanel(
                          item: sampleFileItem,
                          root: sampleWorkspace,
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

        expect(tester.takeException(), isNull);
        expect(find.byType(TrajectoryStepGroupCard), findsNWidgets(2));
        expect(find.byType(DiffView), findsOneWidget);
        expect(find.byType(ForwardToEditorPanel), findsOneWidget);

        await _capturePng(
          tester,
          repaintKey,
          'trajectory_step_group_and_diff_${vp.label}.png',
        );

        await tester.drag(
          find.byType(SingleChildScrollView).first,
          const Offset(0.0, -920.0),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        await _capturePng(
          tester,
          repaintKey,
          'diff_view_and_forward_editor_${vp.label}.png',
        );
      },
    );
  }
}
