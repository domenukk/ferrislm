import 'package:ferrislm_app/src/core/constants/file_preview_workbench_constants.dart';
import 'package:ferrislm_app/src/core/constants/rich_editor_constants.dart';
import 'package:ferrislm_app/src/core/constants/workspace_browser_constants.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../support/test_fonts.dart';
import '../tasks/fake_script_runner_service.dart';
import 'in_memory_workspace_service.dart';

@immutable
class _ViewportScenario {
  final Size size;
  final TargetPlatform platform;

  const _ViewportScenario({required this.size, required this.platform});
}

const WorkspaceRoot _sandboxRoot = WorkspaceRoot(
  id: 'root-touch',
  kind: WorkspaceRootKind.sandboxWorkspace,
  access: WorkspaceRootAccess.nativeFs,
  displayName: 'Touch Audit Workspace',
  pathOrUri: '/workspace',
  writable: true,
);

ProjectFileItem _fileItem(String name, String content) => ProjectFileItem(
      name: name,
      path: name,
      isDirectory: false,
      sizeBytes: content.length,
      content: content,
    );

Future<void> _pumpAdaptiveEditor(
  WidgetTester tester, {
  required ProjectFileItem item,
  required TextEditingController controller,
  required Size surfaceSize,
  required TargetPlatform platform,
  bool initialWordWrap = true,
  ValueChanged<bool>? onWordWrapChanged,
  VoidCallback? onSaveAndRun,
}) async {
  tester.view.physicalSize = surfaceSize;
  tester.view.devicePixelRatio = 1.0;
  addTearDown(tester.view.reset);

  bool wordWrap = initialWordWrap;
  await tester.pumpWidget(
    MaterialApp(
      theme: AppTheme.dark().copyWith(platform: platform),
      home: StatefulBuilder(
        builder: (BuildContext context, StateSetter setState) => Scaffold(
          body: SizedBox(
            width: surfaceSize.width,
            height: surfaceSize.height,
            child: FlmRichCodeEditor(
              item: item,
              controller: controller,
              wordWrap: wordWrap,
              onWordWrapChanged: (bool next) {
                setState(() => wordWrap = next);
                onWordWrapChanged?.call(next);
              },
              onSave: () {},
              onSaveAndRun: onSaveAndRun,
            ),
          ),
        ),
      ),
    ),
  );
  await tester.pumpAndSettle();
}

void main() {
  group('Adaptive _EditorHeaderToolbar & thumb-ergonomic touch targets', () {
    testWidgets(
      '390x844 Android phone keeps Undo, Redo, Outdent, Indent, Comment, Find directly clickable (>=38x36) and overflows only Format/Hints/Wrap',
      (WidgetTester tester) async {
        const String rawPython =
            'def greet():   \n\treturn "hi"  \n\n\n\nx = 1';
        final SyntaxHighlightingTextEditingController controller =
            SyntaxHighlightingTextEditingController(
          text: rawPython,
          filenameOrLang: 'script.py',
        );
        addTearDown(controller.dispose);

        bool wordWrapState = true;
        await _pumpAdaptiveEditor(
          tester,
          item: _fileItem('script.py', rawPython),
          controller: controller,
          surfaceSize: const Size(390, 844),
          platform: TargetPlatform.android,
          initialWordWrap: wordWrapState,
          onWordWrapChanged: (bool next) => wordWrapState = next,
          onSaveAndRun: () {},
        );

        // Toolbar stays single-row (38 px) with all 6 frequent editing buttons + overflow directly clickable.
        final Size toolbarSize =
            tester.getSize(find.byKey(RichEditorConstants.toolbarKey));
        expect(toolbarSize.height,
            equals(RichEditorConstants.editorToolbarHeight));

        const List<Key> visiblePhoneKeys = <Key>[
          RichEditorConstants.undoButtonKey,
          RichEditorConstants.redoButtonKey,
          RichEditorConstants.outdentButtonKey,
          RichEditorConstants.insertTabButtonKey,
          RichEditorConstants.toggleCommentButtonKey,
          RichEditorConstants.findReplaceToggleKey,
          RichEditorConstants.moreToolsMenuKey,
        ];
        for (final Key key in visiblePhoneKeys) {
          final Finder finder = find.byKey(key);
          expect(finder, findsOneWidget, reason: '$key must be visible');
          final Size size = tester.getSize(finder);
          expect(size.width, greaterThanOrEqualTo(38.0),
              reason: '$key width ${size.width}');
          expect(size.height, greaterThanOrEqualTo(36.0),
              reason: '$key height ${size.height}');
        }

        // Only secondary actions overflow into `⋮` on 390 dp phones.
        const List<Key> overflowActionKeys = <Key>[
          RichEditorConstants.formatButtonKey,
          RichEditorConstants.completionTriggerButtonKey,
          RichEditorConstants.wordWrapToggleKey,
        ];
        for (final Key key in overflowActionKeys) {
          expect(find.byKey(key), findsNothing,
              reason: '$key should live in the overflow menu on 390 dp phones');
        }

        // 1. One-tap `Toggle # comment`, `Indent`, and `Outdent` directly from the toolbar (no menu tap!).
        controller.selection = const TextSelection.collapsed(offset: 0);
        await tester.pumpAndSettle();
        await tester
            .tap(find.byKey(RichEditorConstants.toggleCommentButtonKey));
        await tester.pumpAndSettle();
        expect(controller.text, startsWith('# def greet():'));

        controller.selection = const TextSelection.collapsed(offset: 0);
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(RichEditorConstants.insertTabButtonKey));
        await tester.pumpAndSettle();
        expect(controller.text, startsWith('    # def greet():'));

        await tester.tap(find.byKey(RichEditorConstants.outdentButtonKey));
        await tester.pumpAndSettle();
        expect(controller.text, startsWith('# def greet():'));

        // Uncomment again before verifying formatting.
        await tester
            .tap(find.byKey(RichEditorConstants.toggleCommentButtonKey));
        await tester.pumpAndSettle();
        expect(controller.text, startsWith('def greet():'));

        // 2. Open `Editor tools` overflow menu and verify ONLY the 3 secondary 44 px rows appear.
        await tester.tap(find.byKey(RichEditorConstants.moreToolsMenuKey));
        await tester.pumpAndSettle();

        expect(find.text(RichEditorConstants.formatMenuLabel), findsOneWidget);
        expect(
            find.text(RichEditorConstants.completionMenuLabel), findsOneWidget);
        expect(
            find.text(RichEditorConstants.wordWrapMenuLabel), findsOneWidget);
        expect(find.text(RichEditorConstants.indentMenuLabel), findsNothing);
        expect(find.text(RichEditorConstants.outdentMenuLabel), findsNothing);
        expect(find.text(RichEditorConstants.toggleCommentMenuLabel('#')),
            findsNothing);
        expect(find.text(RichEditorConstants.wordWrapOnBadge), findsOneWidget);
        expect(find.byIcon(Icons.check_rounded), findsOneWidget);

        for (final Key key in overflowActionKeys) {
          final Finder itemFinder = find.byKey(key);
          expect(itemFinder, findsOneWidget);
          expect(
            tester.getSize(itemFinder).height,
            greaterThanOrEqualTo(RichEditorConstants.moreToolsMenuItemHeight),
            reason: '$key menu row should be >= 44 px tall',
          );
        }

        // 3. Tap `Format code` -> formats tabs/whitespace end-to-end.
        await tester.tap(find.byKey(RichEditorConstants.formatButtonKey));
        await tester.pumpAndSettle();
        expect(controller.text,
            equals('def greet():\n    return "hi"\n\nx = 1\n'));
        ScaffoldMessenger.of(tester.element(find.byType(Scaffold)))
            .clearSnackBars();
        await tester.pumpAndSettle();

        // 4. Tap `Word wrap` -> toggles wordWrap OFF and shows horizontal scroll view.
        await tester.tap(find.byKey(RichEditorConstants.moreToolsMenuKey));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(RichEditorConstants.wordWrapToggleKey));
        await tester.pumpAndSettle();
        expect(wordWrapState, isFalse);
        expect(
          find.byKey(RichEditorConstants.horizontalScrollViewKey),
          findsOneWidget,
        );

        // Re-open menu and confirm `Off` state without checkmark, then trigger `Code hints`.
        await tester.tap(find.byKey(RichEditorConstants.moreToolsMenuKey));
        await tester.pumpAndSettle();
        expect(find.text(RichEditorConstants.wordWrapOffBadge), findsOneWidget);
        expect(find.byIcon(Icons.check_rounded), findsNothing);
        await tester
            .tap(find.byKey(RichEditorConstants.completionTriggerButtonKey));
        await tester.pumpAndSettle();
        expect(
          find.byKey(RichEditorConstants.completionPopupKey),
          findsOneWidget,
        );
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'Priority+ spills Find cleanly at 320 dp split-screen while promoting all 9 touch buttons at 540 dp foldable and 480 dp pane',
      (WidgetTester tester) async {
        // Ultra-narrow 320 dp split-screen keeps 5 core edit buttons + `⋮` at >=38x36.
        final SyntaxHighlightingTextEditingController narrowController =
            SyntaxHighlightingTextEditingController(
          text: 'fn main() {}\n',
          filenameOrLang: 'main.rs',
        );
        addTearDown(narrowController.dispose);
        await _pumpAdaptiveEditor(
          tester,
          item: _fileItem('main.rs', narrowController.text),
          controller: narrowController,
          surfaceSize: const Size(320, 640),
          platform: TargetPlatform.android,
        );
        for (final Key key in const <Key>[
          RichEditorConstants.undoButtonKey,
          RichEditorConstants.redoButtonKey,
          RichEditorConstants.outdentButtonKey,
          RichEditorConstants.insertTabButtonKey,
          RichEditorConstants.toggleCommentButtonKey,
          RichEditorConstants.moreToolsMenuKey,
        ]) {
          final Size btnSize = tester.getSize(find.byKey(key));
          expect(btnSize.width, greaterThanOrEqualTo(38.0));
          expect(btnSize.height, greaterThanOrEqualTo(36.0));
        }
        expect(
            find.byKey(RichEditorConstants.findReplaceToggleKey), findsNothing);
        expect(tester.takeException(), isNull);

        // 540 dp foldable & 480 dp pane fit all 9 buttons directly with zero overflow menu.
        const List<_ViewportScenario> roomyScenarios = <_ViewportScenario>[
          _ViewportScenario(
            size: Size(540, 920),
            platform: TargetPlatform.android,
          ),
          _ViewportScenario(
            size: Size(480, 720),
            platform: TargetPlatform.linux,
          ),
        ];
        for (final _ViewportScenario scenario in roomyScenarios) {
          final SyntaxHighlightingTextEditingController controller =
              SyntaxHighlightingTextEditingController(
            text: 'fn main() {}\n',
            filenameOrLang: 'main.rs',
          );
          addTearDown(controller.dispose);

          await _pumpAdaptiveEditor(
            tester,
            item: _fileItem('main.rs', controller.text),
            controller: controller,
            surfaceSize: scenario.size,
            platform: scenario.platform,
          );

          expect(
              find.byKey(RichEditorConstants.moreToolsMenuKey), findsNothing);
          for (final Key key in const <Key>[
            RichEditorConstants.undoButtonKey,
            RichEditorConstants.redoButtonKey,
            RichEditorConstants.outdentButtonKey,
            RichEditorConstants.insertTabButtonKey,
            RichEditorConstants.toggleCommentButtonKey,
            RichEditorConstants.findReplaceToggleKey,
            RichEditorConstants.formatButtonKey,
            RichEditorConstants.completionTriggerButtonKey,
            RichEditorConstants.wordWrapToggleKey,
          ]) {
            final Size btnSize = tester.getSize(find.byKey(key));
            expect(btnSize.width, greaterThanOrEqualTo(38.0));
            expect(btnSize.height, greaterThanOrEqualTo(36.0));
          }
          expect(tester.takeException(), isNull);
        }
      },
    );

    testWidgets(
      'wide desktop (900x700 Linux) renders all 9 direct toolbar buttons at >=30x30 without overflow menu',
      (WidgetTester tester) async {
        final SyntaxHighlightingTextEditingController controller =
            SyntaxHighlightingTextEditingController(
          text: 'def run():\n    return 1\n',
          filenameOrLang: 'run.py',
        );
        addTearDown(controller.dispose);

        await _pumpAdaptiveEditor(
          tester,
          item: _fileItem('run.py', controller.text),
          controller: controller,
          surfaceSize: const Size(900, 700),
          platform: TargetPlatform.linux,
        );

        expect(find.byKey(RichEditorConstants.moreToolsMenuKey), findsNothing);

        const List<Key> desktopKeys = <Key>[
          RichEditorConstants.insertTabButtonKey,
          RichEditorConstants.outdentButtonKey,
          RichEditorConstants.toggleCommentButtonKey,
          RichEditorConstants.formatButtonKey,
          RichEditorConstants.completionTriggerButtonKey,
          RichEditorConstants.undoButtonKey,
          RichEditorConstants.redoButtonKey,
          RichEditorConstants.findReplaceToggleKey,
          RichEditorConstants.wordWrapToggleKey,
        ];
        for (final Key key in desktopKeys) {
          final Finder finder = find.byKey(key);
          expect(finder, findsOneWidget,
              reason: '$key must be direct on desktop');
          final Size btnSize = tester.getSize(finder);
          expect(btnSize.width, greaterThanOrEqualTo(30.0));
          expect(btnSize.height, greaterThanOrEqualTo(30.0));
        }
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'touch bar keys (>=34x30) and footer actions (>=34 px) stay thumb-friendly with >=5 visible lines under 290 dp IME on 390x844 phone',
      (WidgetTester tester) async {
        const String initialText = 'import math\n'
            'a = 1\n'
            'b = 2\n'
            'c = a + b\n'
            'd = c * 2\n';
        final SyntaxHighlightingTextEditingController controller =
            SyntaxHighlightingTextEditingController(
          text: initialText,
          filenameOrLang: 'calc.py',
        );
        addTearDown(controller.dispose);

        await _pumpAdaptiveEditor(
          tester,
          item: _fileItem('calc.py', initialText),
          controller: controller,
          surfaceSize: const Size(390, 844),
          platform: TargetPlatform.android,
          onSaveAndRun: () {},
        );
        tester.view.viewInsets = const FakeViewPadding(bottom: 290);
        await tester.pumpAndSettle();

        // Trigger dirty state + completion popup simultaneously.
        const String editedText = '${initialText}de';
        controller.value = const TextEditingValue(
          text: editedText,
          selection: TextSelection.collapsed(offset: editedText.length),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(
          find.byKey(RichEditorConstants.completionPopupKey),
          findsOneWidget,
        );

        // Code canvas retains >= 5 visible lines with popup + touch bar + IME.
        final double fieldHeight = tester
            .getSize(find.byKey(RichEditorConstants.editorFieldKey))
            .height;
        expect(
          fieldHeight,
          greaterThanOrEqualTo(RichEditorConstants.gutterLineHeight * 5),
        );

        // Touch bar and its chips meet enlarged thumb target sizing.
        expect(
          tester.getSize(find.byKey(RichEditorConstants.touchBarKey)).height,
          equals(RichEditorConstants.touchBarHeight),
        );
        for (final String chipId in const <String>[
          'tab',
          'left',
          'right',
          'parens',
          'brackets',
        ]) {
          final Size chipSize = tester.getSize(
            find.byKey(RichEditorConstants.touchBarActionKey(chipId)),
          );
          expect(chipSize.width, greaterThanOrEqualTo(34.0),
              reason: 'touch chip $chipId width');
          expect(chipSize.height, greaterThanOrEqualTo(30.0),
              reason: 'touch chip $chipId height');
        }

        // Footer bar actions (`Revert`, `Save & Run`, `Save`) are >= 34 px tall.
        for (final Key key in const <Key>[
          RichEditorConstants.revertButtonKey,
          RichEditorConstants.saveAndRunButtonKey,
          RichEditorConstants.saveButtonKey,
        ]) {
          final Size actionSize = tester.getSize(find.byKey(key));
          expect(actionSize.height, greaterThanOrEqualTo(34.0),
              reason: '$key height');
        }
        expect(
          tester.getSize(find.byKey(RichEditorConstants.revertButtonKey)).width,
          greaterThanOrEqualTo(34.0),
        );
        expect(
          tester
              .getSize(find.byKey(RichEditorConstants.saveAndRunButtonKey))
              .width,
          greaterThanOrEqualTo(34.0),
        );
      },
    );

    testWidgets(
      'WorkbenchToolbar provides >=34-36 px touch targets with zero overflow on 360 dp and 390 dp phones',
      (WidgetTester tester) async {
        await tester.runAsync(loadRealTestFonts);
        const ProjectFileItem scriptItem = ProjectFileItem(
          name: 'pipeline_eval.py',
          path: 'pipeline_eval.py',
          isDirectory: false,
          sizeBytes: 32,
          content: 'print("ready")\n',
        );

        for (final Size phoneSize in const <Size>[
          Size(360, 640),
          Size(390, 844),
        ]) {
          tester.view.physicalSize = phoneSize;
          tester.view.devicePixelRatio = 1.0;
          addTearDown(tester.view.reset);

          final InMemoryWorkspaceService workspace = InMemoryWorkspaceService(
            roots: const <WorkspaceRoot>[_sandboxRoot],
            files: const <String, Map<String, String>>{
              'root-touch': <String, String>{
                'pipeline_eval.py': 'print("ready")\n',
              },
            },
          );
          final FakeScriptRunnerService runner = FakeScriptRunnerService(
            caps: embeddedOnlyCaps,
            eventsFor: (RunScriptRequest req) =>
                successfulRunEvents(req, stdoutLine: 'ready', durationMs: 4),
          );

          await tester.pumpWidget(
            ProviderScope(
              overrides: <Override>[
                workspaceServiceProvider.overrideWithValue(workspace),
                scriptRunnerServiceProvider.overrideWithValue(runner),
              ],
              child: MaterialApp(
                theme:
                    AppTheme.dark().copyWith(platform: TargetPlatform.android),
                home: Scaffold(
                  body: FilePreviewWorkbench(
                    item: scriptItem,
                    onBackToFiles: () {},
                    onToggleTerminal: () {},
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();
          expect(tester.takeException(), isNull);

          // Icon buttons are >= 36x36 on phones.
          for (final Key key in const <Key>[
            FilePreviewWorkbenchConstants.backButtonKey,
            FilePreviewWorkbenchConstants.runScriptButtonKey,
            FilePreviewWorkbenchConstants.addToChatButtonKey,
            WorkspaceBrowserConstants.toggleTerminalKey,
            FilePreviewWorkbenchConstants.moreActionsButtonKey,
          ]) {
            final Size btnSize = tester.getSize(find.byKey(key));
            expect(btnSize.width, greaterThanOrEqualTo(36.0),
                reason: '$key width at ${phoneSize.width}');
            expect(btnSize.height, greaterThanOrEqualTo(36.0),
                reason: '$key height at ${phoneSize.width}');
          }

          // Mode tabs (`Preview | Console | Edit | History`) are >= 34 px tall.
          for (final FilePreviewMode mode in const <FilePreviewMode>[
            FilePreviewMode.preview,
            FilePreviewMode.console,
            FilePreviewMode.edit,
            FilePreviewMode.history,
          ]) {
            final Key tabKey =
                FilePreviewWorkbenchConstants.modeTabKey(mode.wireName);
            final Size tabSize = tester.getSize(find.byKey(tabKey));
            expect(tabSize.height, greaterThanOrEqualTo(34.0),
                reason: '${mode.label} tab height at ${phoneSize.width}');
          }
        }
      },
    );
  });
}
