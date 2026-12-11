import 'dart:io';

import 'package:ferrislm_app/src/core/constants/file_preview_workbench_constants.dart';
import 'package:ferrislm_app/src/core/constants/rich_editor_constants.dart';
import 'package:ferrislm_app/src/core/constants/rich_media_and_data_constants.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench/code_editor_actions.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench/forward_to_editor_panel.dart';
import 'package:ferrislm_app/src/features/project/providers/project_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../support/test_fonts.dart';
import '../tasks/fake_script_runner_service.dart';
import 'in_memory_workspace_service.dart';

const WorkspaceRoot _rootA = WorkspaceRoot(
  id: 'root-a',
  kind: WorkspaceRootKind.sandboxWorkspace,
  access: WorkspaceRootAccess.nativeFs,
  displayName: 'Project Alpha',
  pathOrUri: '/workspace',
  writable: true,
);

const WorkspaceRoot _rootB = WorkspaceRoot(
  id: 'root-b',
  kind: WorkspaceRootKind.userGrantedFolder,
  access: WorkspaceRootAccess.nativeFs,
  displayName: 'Project Beta',
  pathOrUri: '/home/user/beta',
  writable: true,
);

KeyDownEvent _keyDown(LogicalKeyboardKey key, {String? character}) {
  return KeyDownEvent(
    physicalKey: PhysicalKeyboardKey.keyX,
    logicalKey: key,
    character: character,
    timeStamp: Duration.zero,
  );
}

void main() {
  group('Vim Normal/Visual mode key suppression & Smart Input bounds', () {
    test(
      'consumes unmapped printable keys in Normal and Visual modes while allowing Insert mode',
      () {
        const TextEditingValue initial = TextEditingValue(
          text: 'fn main() {}',
          selection: TextSelection.collapsed(offset: 3),
        );

        final VimModalKeyResult normalUnmapped =
            CodeEditorVimActions.handleVimModalKey(
          event: _keyDown(LogicalKeyboardKey.keyX, character: 'x'),
          vimModeEnabled: true,
          currentMode: VimEditorMode.normal,
          value: initial,
        );
        expect(normalUnmapped.handled, isTrue);
        expect(normalUnmapped.mode, equals(VimEditorMode.normal));
        expect(normalUnmapped.value.text, equals('fn main() {}'));

        final VimModalKeyResult visualUnmapped =
            CodeEditorVimActions.handleVimModalKey(
          event: _keyDown(LogicalKeyboardKey.keyZ, character: 'z'),
          vimModeEnabled: true,
          currentMode: VimEditorMode.visual,
          value: initial,
        );
        expect(visualUnmapped.handled, isTrue);
        expect(visualUnmapped.mode, equals(VimEditorMode.visual));
        expect(visualUnmapped.value.text, equals('fn main() {}'));

        final VimModalKeyResult insertUnmapped =
            CodeEditorVimActions.handleVimModalKey(
          event: _keyDown(LogicalKeyboardKey.keyX, character: 'x'),
          vimModeEnabled: true,
          currentMode: VimEditorMode.insert,
          value: initial,
        );
        expect(insertUnmapped.handled, isFalse);
        expect(insertUnmapped.mode, equals(VimEditorMode.insert));
      },
    );

    test(
      'clamps out-of-range oldValue selection in applySmartInputUpdate and respects effectiveEnd in duplicateLineOrSelection',
      () {
        const TextEditingValue outOfBoundsOld = TextEditingValue(
          text: 'abc',
          selection: TextSelection(baseOffset: 0, extentOffset: 99),
        );
        const TextEditingValue nextVal = TextEditingValue(
          text: 'abcd',
          selection: TextSelection.collapsed(offset: 4),
        );
        final TextEditingValue updated =
            CodeEditorTextActions.applySmartInputUpdate(
          outOfBoundsOld,
          nextVal,
          CodeLanguageProfile.python,
        );
        expect(updated.text, equals('abcd'));

        const TextEditingValue lineWithTrailingNewline = TextEditingValue(
          text: 'first = 1\nsecond = 2',
          selection: TextSelection(baseOffset: 0, extentOffset: 10),
        );
        final TextEditingValue duplicated =
            CodeEditorTextActions.duplicateLineOrSelection(
          lineWithTrailingNewline,
        );
        expect(duplicated.text, equals('first = 1\nfirst = 1\nsecond = 2'));
      },
    );
  });

  group('FlmInteractiveJsonTreeCard .jsonl multi-line parsing', () {
    testWidgets(
      'parses multi-line .jsonl records into a clean tree without FormatException notice',
      (WidgetTester tester) async {
        const String jsonlContent =
            '{"step": 1, "loss": 1.42, "phase": "warmup"}\n'
            '{"step": 2, "loss": 0.91, "phase": "train"}\n';

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: FlmInteractiveJsonTreeCard(
                fileName: 'metrics.jsonl',
                jsonSource: jsonlContent,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(RichMediaAndDataConstants.jsonTreeViewKey),
          findsOneWidget,
        );
        expect(
          find.byKey(RichMediaAndDataConstants.jsonParseErrorNoticeKey),
          findsNothing,
        );
        expect(find.textContaining('[0]'), findsOneWidget);
        expect(find.textContaining('[1]'), findsOneWidget);
        expect(find.textContaining('"warmup"'), findsOneWidget);
        expect(find.textContaining('"train"'), findsOneWidget);
      },
    );
  });

  group('ProjectNotifier multi-root cache isolation & diff stats', () {
    test(
      'isolates loaded files per active root and cleans up cache on deleteFile / unregisterRoot',
      () async {
        final InMemoryWorkspaceService service = InMemoryWorkspaceService(
          roots: const <WorkspaceRoot>[_rootA, _rootB],
          files: <String, Map<String, String>>{
            'root-a': <String, String>{
              'alpha_only.py': 'print("alpha")',
              'scripts/sub.py': 'print("sub")',
            },
            'root-b': <String, String>{
              'beta_only.py': 'print("beta")',
            },
          },
        );
        final ProjectNotifier notifier = ProjectNotifier(service);
        addTearDown(notifier.dispose);
        await notifier.refreshRoots();
        await Future<void>.delayed(Duration.zero);

        expect(notifier.state.activeProject?.id, equals('root-a'));
        expect(notifier.findLoadedFile('alpha_only.py')?.content,
            equals('print("alpha")'));
        expect(notifier.findLoadedFile('scripts/sub.py')?.content,
            equals('print("sub")'));

        await notifier.selectProject('root-b');
        await Future<void>.delayed(Duration.zero);

        expect(notifier.state.activeProject?.id, equals('root-b'));
        expect(notifier.findLoadedFile('alpha_only.py'), isNull);
        expect(notifier.findLoadedFile('scripts/sub.py'), isNull);
        expect(
          notifier.allLoadedFileItems
              .map((ProjectFileItem f) => f.path)
              .toSet(),
          equals(<String>{'beta_only.py'}),
        );

        await notifier.selectProject('root-a');
        await Future<void>.delayed(Duration.zero);
        await notifier.deleteFile('alpha_only.py');
        expect(notifier.findLoadedFile('alpha_only.py'), isNull);

        await notifier.unregisterRoot('root-a');
        expect(notifier.state.activeProject?.id, equals('root-b'));
        expect(notifier.findLoadedFile('scripts/sub.py'), isNull);
      },
    );

    test(
      'applyRevisionToItem preserves zero linesAdded when lines are only deleted',
      () {
        const ProjectFileItem item = ProjectFileItem(
          name: 'notes.md',
          path: 'notes.md',
          isDirectory: false,
          sizeBytes: 14,
          content: 'line 1\nline 2',
        );
        final ProjectFileItem updated =
            ProjectFileRevisionCoordinator.applyRevisionToItem(
          item: item,
          newContent: 'line 1',
          newSizeBytes: 6,
          modifiedMs: 1730000000000,
          author: WorkspaceRevisionAuthor.user,
        );
        expect(updated.history.first.linesAdded, equals(0));
        expect(updated.history.first.linesRemoved, equals(1));
      },
    );
  });

  group('FilePreviewWorkbench 390x844 phone & ForwardToEditorPanel safety', () {
    testWidgets(
      'renders 2-row compact toolbar on 390x844 phone with mode pill and actions on the same row',
      (WidgetTester tester) async {
        await tester.runAsync(loadRealTestFonts);
        const Size phoneSize = Size(390, 844);
        tester.view.physicalSize = phoneSize;
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.reset);

        const ProjectFileItem scriptItem = ProjectFileItem(
          name: 'eval_pipeline.py',
          path: 'eval_pipeline.py',
          isDirectory: false,
          sizeBytes: 32,
          content: 'print("ok")\n',
        );
        final InMemoryWorkspaceService workspace = InMemoryWorkspaceService(
          roots: const <WorkspaceRoot>[_rootA],
          files: const <String, Map<String, String>>{
            'root-a': <String, String>{'eval_pipeline.py': 'print("ok")\n'},
          },
        );
        final FakeScriptRunnerService runner = FakeScriptRunnerService(
          caps: embeddedOnlyCaps,
          eventsFor: (RunScriptRequest req) =>
              successfulRunEvents(req, stdoutLine: 'ok', durationMs: 5),
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              workspaceServiceProvider.overrideWithValue(workspace),
              scriptRunnerServiceProvider.overrideWithValue(runner),
            ],
            child: const MaterialApp(
              home: MediaQuery(
                data: MediaQueryData(size: phoneSize),
                child: Scaffold(
                  body: FilePreviewWorkbench(item: scriptItem),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        final Finder modeSelector =
            find.byKey(FilePreviewWorkbenchConstants.modeSelectorKey);
        final Finder runBtn =
            find.byKey(FilePreviewWorkbenchConstants.runScriptButtonKey);
        final Finder addToChatBtn =
            find.byKey(FilePreviewWorkbenchConstants.addToChatButtonKey);

        expect(modeSelector, findsOneWidget);
        expect(runBtn, findsOneWidget);
        expect(addToChatBtn, findsOneWidget);

        final double modeCenterY = tester.getCenter(modeSelector).dy;
        final double runCenterY = tester.getCenter(runBtn).dy;
        final double attachCenterY = tester.getCenter(addToChatBtn).dy;
        expect((modeCenterY - runCenterY).abs(), lessThan(8.0));
        expect((modeCenterY - attachCenterY).abs(), lessThan(8.0));
      },
    );

    testWidgets(
      'renders single-row slim toolbar at 540 dp foldable split-pane width with zero overflow',
      (WidgetTester tester) async {
        await tester.runAsync(loadRealTestFonts);
        const Size paneSize = Size(540, 920);
        tester.view.physicalSize = paneSize;
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.reset);

        const ProjectFileItem scriptItem = ProjectFileItem(
          name: 'script.py',
          path: 'script.py',
          isDirectory: false,
          sizeBytes: 32,
          content: 'print("ok")\n',
        );
        final InMemoryWorkspaceService workspace = InMemoryWorkspaceService(
          roots: const <WorkspaceRoot>[_rootA],
          files: const <String, Map<String, String>>{
            'root-a': <String, String>{'script.py': 'print("ok")\n'},
          },
        );
        final FakeScriptRunnerService runner = FakeScriptRunnerService(
          caps: embeddedOnlyCaps,
          eventsFor: (RunScriptRequest req) =>
              successfulRunEvents(req, stdoutLine: 'ok', durationMs: 5),
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              workspaceServiceProvider.overrideWithValue(workspace),
              scriptRunnerServiceProvider.overrideWithValue(runner),
            ],
            child: const MaterialApp(
              home: MediaQuery(
                data: MediaQueryData(size: paneSize),
                child: Scaffold(
                  body: FilePreviewWorkbench(
                    item: scriptItem,
                    forcedMode: FilePreviewMode.edit,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        final double titleY = tester.getCenter(find.text('script.py')).dy;
        final double modeY = tester
            .getCenter(
                find.byKey(FilePreviewWorkbenchConstants.modeSelectorKey))
            .dy;
        final double attachY = tester
            .getCenter(
              find.byKey(FilePreviewWorkbenchConstants.addToChatButtonKey),
            )
            .dy;
        final double moreY = tester
            .getCenter(
              find.byKey(FilePreviewWorkbenchConstants.moreActionsButtonKey),
            )
            .dy;
        expect((titleY - modeY).abs(), lessThan(6.0));
        expect((titleY - attachY).abs(), lessThan(6.0));
        expect((titleY - moreY).abs(), lessThan(6.0));
      },
    );

    testWidgets(
      'keeps multiple lines of code visible in full FilePreviewWorkbench Edit mode on 390x844 phone with 290 dp IME and completion popup',
      (WidgetTester tester) async {
        await tester.runAsync(loadRealTestFonts);
        const Size phoneSize = Size(390, 844);
        tester.view.physicalSize = phoneSize;
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.reset);

        const String initialSource = 'import sys\n'
            'a = 1\n'
            'b = 2\n'
            'c = a + b\n'
            'print(c)\n';
        const ProjectFileItem scriptItem = ProjectFileItem(
          name: 'script.py',
          path: 'script.py',
          isDirectory: false,
          sizeBytes: 42,
          content: initialSource,
        );
        final InMemoryWorkspaceService workspace = InMemoryWorkspaceService(
          roots: const <WorkspaceRoot>[_rootA],
          files: const <String, Map<String, String>>{
            'root-a': <String, String>{'script.py': initialSource},
          },
        );
        final FakeScriptRunnerService runner = FakeScriptRunnerService(
          caps: embeddedOnlyCaps,
          eventsFor: (RunScriptRequest req) =>
              successfulRunEvents(req, stdoutLine: '3', durationMs: 5),
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              workspaceServiceProvider.overrideWithValue(workspace),
              scriptRunnerServiceProvider.overrideWithValue(runner),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: FilePreviewWorkbench(
                  item: scriptItem,
                  forcedMode: FilePreviewMode.edit,
                  onBackToFiles: () {},
                  onToggleTerminal: () {},
                ),
              ),
            ),
          ),
        );
        tester.view.viewInsets = const FakeViewPadding(bottom: 290);
        await tester.pumpAndSettle();

        // Trigger completion popup by typing `de` at end of file.
        final Finder editorField =
            find.byKey(RichEditorConstants.editorFieldKey);
        final TextEditingController ctrl =
            tester.widget<TextField>(editorField).controller!;
        const String editedSource = '${initialSource}de';
        ctrl.value = const TextEditingValue(
          text: editedSource,
          selection: TextSelection.collapsed(offset: editedSource.length),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(
          find.byKey(RichEditorConstants.completionPopupKey),
          findsOneWidget,
        );
        expect(
          find.byKey(RichEditorConstants.touchBarGhostPillKey),
          findsNothing,
        );

        // Editor code canvas keeps generous multi-line height even with full workbench chrome + popup + touch bar + IME.
        final double fieldHeight = tester.getSize(editorField).height;
        expect(
          fieldHeight,
          greaterThanOrEqualTo(RichEditorConstants.gutterLineHeight * 5),
        );

        // Footer remains single-row at 390 dp with Revert, Save & Run, and Save aligned.
        final double statusY = tester
            .getCenter(find.byKey(RichEditorConstants.cursorPositionLabelKey))
            .dy;
        final double saveAndRunY = tester
            .getCenter(find.byKey(RichEditorConstants.saveAndRunButtonKey))
            .dy;
        final double saveY =
            tester.getCenter(find.byKey(RichEditorConstants.saveButtonKey)).dy;
        expect((statusY - saveAndRunY).abs(), lessThan(4.0));
        expect((statusY - saveY).abs(), lessThan(4.0));
      },
    );

    testWidgets(
      'ForwardToEditorPanel does not overwrite non-/workspace host files and shows editor cards in 549px split pane on tablet/desktop',
      (WidgetTester tester) async {
        final Directory tempDir =
            Directory.systemTemp.createTempSync('flm_host_safety_test_');
        addTearDown(() {
          if (tempDir.existsSync()) {
            tempDir.deleteSync(recursive: true);
          }
        });
        final File hostFile = File('${tempDir.path}/important.rs');
        hostFile.writeAsStringSync('fn full_untruncated_host_code() {}\n');

        final ProjectWorkspace hostRoot = ProjectWorkspace(
          id: 'host-root',
          name: 'Host Root',
          kind: WorkspaceRootKind.userGrantedFolder,
          access: WorkspaceRootAccess.nativeFs,
          rootPath: tempDir.path,
          writable: true,
        );
        const ProjectFileItem truncatedItem = ProjectFileItem(
          name: 'important.rs',
          path: 'important.rs',
          isDirectory: false,
          sizeBytes: 35,
          content: 'fn preview_only()',
          contentTruncated: true,
        );

        await tester.pumpWidget(
          MaterialApp(
            home: MediaQuery(
              data: const MediaQueryData(size: Size(800, 1280)),
              child: Scaffold(
                body: SizedBox(
                  width: 549,
                  child: ForwardToEditorPanel(
                    item: truncatedItem,
                    root: hostRoot,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          hostFile.readAsStringSync(),
          equals('fn full_untruncated_host_code() {}\n'),
        );
        expect(find.text('Visual Studio Code'), findsOneWidget);
        expect(find.text('Zed (Rust GPU IDE)'), findsOneWidget);
        expect(find.text('Cursor AI Editor'), findsOneWidget);
      },
    );
  });
}
