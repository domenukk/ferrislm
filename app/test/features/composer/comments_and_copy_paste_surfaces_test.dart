import 'dart:async';

import 'package:ferrislm_app/src/core/markdown/code_block_expanded_modal.dart';
import 'package:ferrislm_app/src/core/markdown/flm_markdown_view.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/widgets/flm_commentable_selection_area.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/code_block_view.dart';
import 'package:ferrislm_app/src/features/chat/presentation/markdown_fullscreen_modal.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_list_view.dart';
import 'package:ferrislm_app/src/features/chat/presentation/tool_call_card.dart';
import 'package:ferrislm_app/src/features/chat/widgets/resource_navigation_controller.dart';
import 'package:ferrislm_app/src/features/chat/widgets/source_diff_viewer.dart';
import 'package:ferrislm_app/src/features/chat/widgets/wire_resource_link.dart';
import 'package:ferrislm_app/src/features/composer/models/line_review_comment.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/execution_console.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact.dart';
import 'package:ferrislm_app/src/features/studio/presentation/code_snippet_view.dart';
import 'package:ferrislm_app/src/features/studio/presentation/document_reader_view.dart';
import 'package:ferrislm_app/src/features/studio/presentation/visual_diagram_view.dart';
import 'package:ferrislm_app/src/features/terminal/widgets/terminal_command_block_card.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/features/tool/presentation/interactive_file_diff_modal.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakeScriptRunnerService implements ScriptRunnerService {
  final List<ScriptRunEvent> events;

  const _FakeScriptRunnerService(this.events);

  @override
  Future<ScriptRunnerCaps> capabilities() async => const ScriptRunnerCaps(
        embeddedPython: true,
        systemShell: true,
      );

  @override
  Stream<ScriptRunEvent> runScript(RunScriptRequest request) =>
      Stream<ScriptRunEvent>.fromIterable(events);

  @override
  Future<bool> cancelScriptRun() async => true;

  @override
  Future<void> startScheduler() async {}

  @override
  Future<List<ScheduledScriptTask>> listScheduledTasks() async =>
      const <ScheduledScriptTask>[];

  @override
  Future<ScheduledScriptTask> scheduleScriptTask(ScheduleScriptRequest req) =>
      throw UnimplementedError();

  @override
  Future<bool> cancelScheduledTask(String taskId) async => false;

  @override
  Future<ScheduledScriptTask> removeScheduledTask(String taskId) =>
      throw UnimplementedError();

  @override
  Future<ScriptRunSummary> runScheduledTaskNow(String taskId) =>
      throw UnimplementedError();
}

void _installClipboardCapture(
  WidgetTester tester,
  ValueChanged<String?> onCopy,
) {
  tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
    SystemChannels.platform,
    (MethodCall call) async {
      if (call.method == 'Clipboard.setData') {
        final Map<Object?, Object?>? args =
            call.arguments as Map<Object?, Object?>?;
        onCopy(args?['text'] as String?);
      }
      return null;
    },
  );
  addTearDown(
    () => tester.binding.defaultBinaryMessenger
        .setMockMethodCallHandler(SystemChannels.platform, null),
  );
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUp(ModalGate.resetForTesting);
  tearDown(ModalGate.resetForTesting);

  group('Everything-to-Everything Surface Comment & Copy Matrix', () {
    testWidgets(
      'Chat CodeBlockView (Wrap ON and Wrap OFF) & CodeBlockExpandedModal anchor inline comments, reopen in diff modal, and copy code',
      (WidgetTester tester) async {
        String? copiedText;
        _installClipboardCapture(tester, (String? v) => copiedText = v);

        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        const String rustSnippet =
            'fn first() {}\nfn second() {}\nfn third() {}';

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: CodeBlockView(
                    language: 'rust',
                    code: rustSnippet,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Copy button copies exact code
        await tester.tap(find.byKey(const Key('code_copy_button')));
        await tester.pumpAndSettle();
        expect(copiedText, rustSnippet);

        // 2. Wrap ON: tap + on line 2 -> submit inline comment -> updates composerProvider
        await tester.tap(find.byKey(const Key('code_line_comment_button_2')));
        await tester.pumpAndSettle();
        final Finder editor2 =
            find.byKey(const Key('inline_line_comment_editor_2'));
        expect(editor2, findsOneWidget);
        await tester.enterText(
          find.descendant(of: editor2, matching: find.byType(TextField)),
          'Inline this helper',
        );
        await tester.tap(
          find.descendant(of: editor2, matching: find.text('Comment')),
        );
        await tester.pumpAndSettle();

        expect(container.read(composerProvider).lineComments, hasLength(1));
        expect(
          container.read(composerProvider).lineComments.first.comment,
          'Inline this helper',
        );
        expect(
          find.byKey(const Key('inline_line_comment_thread_2')),
          findsOneWidget,
        );

        // Plain-text fullFileSource comment re-opens cleanly in FileInspection.fromComment!
        final FileInspection plainInspection = FileInspection.fromComment(
          container.read(composerProvider).lineComments.first,
        );
        expect(plainInspection.isEmpty, isFalse);
        expect(plainInspection.lines, hasLength(3));
        expect(plainInspection.lines[1].text, 'fn second() {}');

        // 3. Toggle Wrap OFF -> unwrapped gutter + button ALSO opens inline comment box!
        await tester.tap(find.byKey(const Key('code_word_wrap_toggle')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('code_unwrapped_body')), findsOneWidget);

        await tester.tap(find.byKey(const Key('code_line_comment_button_3')));
        await tester.pumpAndSettle();
        final Finder editor3 =
            find.byKey(const Key('inline_line_comment_editor_3'));
        await tester.enterText(
          find.descendant(of: editor3, matching: find.byType(TextField)),
          'Unwrapped line 3 comment',
        );
        await tester.tap(
          find.descendant(of: editor3, matching: find.text('Comment')),
        );
        await tester.pumpAndSettle();

        expect(container.read(composerProvider).lineComments, hasLength(2));
        expect(
          container.read(composerProvider).lineComments.last.lineNumber,
          3,
        );

        // 4. Expand modal -> add comment from expanded code modal
        await tester.tap(find.byKey(const Key('code_expand_button')));
        await tester.pumpAndSettle();
        expect(find.byType(CodeBlockExpandedModal), findsOneWidget);
        await tester
            .tap(find.byKey(const Key('code_line_comment_button_1')).last);
        await tester.pumpAndSettle();
        final Finder editor1 =
            find.byKey(const Key('inline_line_comment_editor_1'));
        await tester.enterText(
          find.descendant(of: editor1, matching: find.byType(TextField)),
          'Comment from expanded modal',
        );
        await tester.tap(
          find.descendant(of: editor1, matching: find.text('Comment')),
        );
        await tester.pumpAndSettle();

        expect(container.read(composerProvider).lineComments, hasLength(3));
      },
    );

    testWidgets(
      'Inline ToolCallCard DiffView & InteractiveFileDiffModal copy lines, reflect live composer line comments, and reopen snippet-only comments',
      (WidgetTester tester) async {
        String? copiedText;
        _installClipboardCapture(tester, (String? v) => copiedText = v);

        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        const ToolExecution editTool = ToolExecution(
          id: 'tool_edit_1',
          name: 'edit_file',
          rawArgs: '{"path":"crates/core/lib.rs"}',
          lifecycle: ToolLifecycleState.done,
          resultPreview: '@@ -1,2 +1,2 @@\n-old_call();\n+new_call();',
        );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: ToolCallCard(
                    tool: editTool,
                    initialTier: ToolDisclosureTier.tier2InlineDiff,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder diffViewFinder =
            find.byKey(const Key('tool_call_mounted_diff_view_tool_edit_1'));
        expect(diffViewFinder, findsOneWidget);
        final Finder addCommentIcons = find.descendant(
          of: diffViewFinder,
          matching: find.byIcon(Icons.add_comment_outlined),
        );
        expect(addCommentIcons, findsWidgets);
        await tester.tap(addCommentIcons.first);
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byType(TextField).last,
          'Verify new_call error path',
        );
        await tester.tap(find.widgetWithText(FilledButton, 'Add Comment'));
        await tester.pumpAndSettle();

        // Comment is added to composerProvider AND immediately rendered inside DiffView!
        expect(container.read(composerProvider).lineComments, hasLength(1));
        expect(
          find.textContaining('Verify new_call error path'),
          findsOneWidget,
        );

        // Reopen snippet-only comment in InteractiveFileDiffModal and verify it renders the line + Copy button!
        unawaited(
          InteractiveFileDiffModal.showForComment(
            tester.element(diffViewFinder),
            comment: container.read(composerProvider).lineComments.first,
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(InteractiveFileDiffModal.emptyStateKey),
          findsNothing,
        );
        await tester.tap(find.byKey(const Key('copy_file_diff_modal_button')));
        await tester.pumpAndSettle();
        expect(copiedText, contains('old_call();'));
        await tester.tap(find.byKey(const Key('close_file_diff_modal_button')));
        await tester.pumpAndSettle();
      },
    );

    testWidgets(
      'FilePreviewWorkbench isolates same-basename files and supports JSON, CSV, and Markdown copy & commenting',
      (WidgetTester tester) async {
        String? copiedText;
        _installClipboardCapture(tester, (String? v) => copiedText = v);

        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        container.read(composerProvider.notifier).addLineComment(
              const LineReviewComment(
                id: 'alpha_only',
                filePath: 'crates/alpha/mod.rs',
                lineNumber: 1,
                lineContent: 'pub mod alpha;',
                comment: 'Alpha-only review note',
              ),
            );

        const ProjectFileItem betaMod = ProjectFileItem(
          path: 'crates/beta/mod.rs',
          name: 'mod.rs',
          isDirectory: false,
          sizeBytes: 34,
          content: 'pub mod beta;\npub fn run_beta() {}',
        );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: FilePreviewWorkbench(item: betaMod),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.textContaining('Alpha-only review note'), findsNothing);

        // JSON file preview: Copy button + Raw JSON line commenting
        const ProjectFileItem jsonItem = ProjectFileItem(
          path: 'config/model.json',
          name: 'model.json',
          isDirectory: false,
          sizeBytes: 36,
          content: '{\n  "layers": 32,\n  "heads": 16\n}',
        );
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: FilePreviewWorkbench(item: jsonItem),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('json_preview_copy_button')));
        await tester.pumpAndSettle();
        expect(copiedText, contains('"layers": 32'));

        await tester.tap(find.text('Tree View'));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('code_line_comment_button_2')));
        await tester.pumpAndSettle();
        final Finder jsonEditor2 =
            find.byKey(const Key('inline_line_comment_editor_2'));
        await tester.enterText(
          find.descendant(of: jsonEditor2, matching: find.byType(TextField)),
          'Increase layers to 48',
        );
        await tester.tap(
          find.descendant(of: jsonEditor2, matching: find.text('Comment')),
        );
        await tester.pumpAndSettle();
        expect(
          container.read(composerProvider).lineComments.any(
                (LineReviewComment c) =>
                    c.filePath == 'config/model.json' &&
                    c.comment == 'Increase layers to 48',
              ),
          isTrue,
        );

        // CSV file preview: Copy button copies CSV source
        const ProjectFileItem csvItem = ProjectFileItem(
          path: 'bench/results.csv',
          name: 'results.csv',
          isDirectory: false,
          sizeBytes: 23,
          content: 'model,tok_s\nqwen3,142.5',
        );
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: FilePreviewWorkbench(item: csvItem),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('csv_preview_copy_button')));
        await tester.pumpAndSettle();
        expect(copiedText, 'model,tok_s\nqwen3,142.5');
      },
    );

    testWidgets(
      'Studio artifacts, SourceDiffViewer, ExecutionConsole, TerminalCommandBlockCard, and MarkdownFullscreenModal copy and comment to composer',
      (WidgetTester tester) async {
        String? copiedText;
        _installClipboardCapture(tester, (String? v) => copiedText = v);

        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        final ArtifactRecord codeArtifact = ArtifactRecord(
          id: 'art_code_1',
          projectId: 'proj',
          title: 'kernel.wgsl',
          kind: ArtifactKind.codeSnippet,
          currentVersion: 2,
          versions: <ArtifactVersion>[
            ArtifactVersion(
              versionNumber: 1,
              content: 'fn main() {\n  let x = 1;\n}',
              createdAt: DateTime.utc(2026, 1, 1),
            ),
            ArtifactVersion(
              versionNumber: 2,
              content: 'fn main() {\n  let x = 2;\n}',
              createdAt: DateTime.utc(2026, 1, 2),
            ),
          ],
        );

        // 1. Studio CodeSnippetView diff mode comment
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: CodeSnippetView(
                  artifact: codeArtifact,
                  isDiffMode: true,
                  baselineVersion: 1,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('studio_code_diff_comment_1')));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(SelectionCommentConstants.commentDialogInputKey),
          'Use workgroup_size(64) constant',
        );
        await tester.tap(
          find.byKey(SelectionCommentConstants.commentDialogSubmitKey),
        );
        await tester.pumpAndSettle();
        expect(
          container
              .read(composerProvider)
              .lineComments
              .any((LineReviewComment c) => c.filePath == 'kernel.wgsl'),
          isTrue,
        );

        // 2. Studio DocumentReaderView diff mode comment
        final ArtifactRecord docArtifact = ArtifactRecord(
          id: 'art_doc_1',
          projectId: 'proj',
          title: 'ARCHITECTURE.md',
          kind: ArtifactKind.document,
          currentVersion: 2,
          versions: <ArtifactVersion>[
            ArtifactVersion(
              versionNumber: 1,
              content: '# Intro\nOld architecture',
              createdAt: DateTime.utc(2026, 1, 1),
            ),
            ArtifactVersion(
              versionNumber: 2,
              content: '# Intro\nNew SSoT architecture',
              createdAt: DateTime.utc(2026, 1, 2),
            ),
          ],
        );
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: DocumentReaderView(
                  artifact: docArtifact,
                  compareDiff: true,
                  compareOldVersion: 1,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('studio_doc_diff_comment_1')));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(SelectionCommentConstants.commentDialogInputKey),
          'Document FFI invariants too',
        );
        await tester.tap(
          find.byKey(SelectionCommentConstants.commentDialogSubmitKey),
        );
        await tester.pumpAndSettle();
        expect(
          container
              .read(composerProvider)
              .lineComments
              .any((LineReviewComment c) => c.filePath == 'ARCHITECTURE.md'),
          isTrue,
        );

        // 3. VisualDiagramView Copy Source button
        final ArtifactRecord diagramArtifact = ArtifactRecord(
          id: 'art_diag_1',
          projectId: 'proj',
          title: 'flow.mmd',
          kind: ArtifactKind.visualDiagram,
          currentVersion: 1,
          versions: <ArtifactVersion>[
            ArtifactVersion(
              versionNumber: 1,
              content: 'flowchart LR\n  A["Client"] --> B["Rust Core"]',
              createdAt: DateTime.utc(2026, 1, 1),
            ),
          ],
        );
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: VisualDiagramView(artifact: diagramArtifact),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(const Key('visual_diagram_copy_source_button')),
        );
        await tester.pumpAndSettle();
        expect(copiedText, contains('flowchart LR'));

        // 4. SourceDiffViewer copy & line comment
        final ResourceNavigationController nav = ResourceNavigationController()
          ..navigate(
            const WireResourceLink(
              kind: ResourceLinkKind.file,
              rawPath: 'crates/flm-cli/src/main.rs',
              line: 2,
            ),
          );
        addTearDown(nav.dispose);
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: SourceDiffViewer(
                  controller: nav,
                  files: const <String, List<String>>{
                    'crates/flm-cli/src/main.rs': <String>[
                      'fn main() {',
                      '    println!("boot");',
                      '}',
                    ],
                  },
                ),
              ),
            ),
          ),
        );
        await tester.pump(const Duration(seconds: 2));
        await tester.tap(
          find.byKey(const Key('source_diff_viewer_copy_button')),
        );
        await tester.pump();
        expect(copiedText, contains('println!("boot");'));

        await tester.tap(find.byKey(const Key('source_line_comment_2')));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(SelectionCommentConstants.commentDialogInputKey),
          'Use tracing::info! instead of println!',
        );
        await tester.tap(
          find.byKey(SelectionCommentConstants.commentDialogSubmitKey),
        );
        await tester.pumpAndSettle();
        expect(
          container.read(composerProvider).lineComments.any(
                (LineReviewComment c) =>
                    c.filePath == 'crates/flm-cli/src/main.rs',
              ),
          isTrue,
        );

        // 5. ExecutionConsole copy output & TerminalCommandBlockCard Ask-AI + Copy
        final _FakeScriptRunnerService fakeRunner = _FakeScriptRunnerService(
          <ScriptRunEvent>[
            ScriptRunEvent.started(
              commandLine: 'python3 bench.py',
              runner: ScriptRunner.embeddedPython,
              startedAtMs: BigInt.from(1000),
            ),
            const ScriptRunEvent.stdout(line: 'throughput=185.2 tok/s'),
            const ScriptRunEvent.stderr(line: 'warn: warmup skipped'),
            ScriptRunEvent.exited(code: 0, durationMs: BigInt.from(42)),
          ],
        );
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: ExecutionConsole(
                  service: fakeRunner,
                  request: const RunScriptRequest(
                    rootId: 'ws',
                    relPath: 'bench.py',
                    runner: ScriptRunner.embeddedPython,
                    args: <String>[],
                  ),
                  runNonce: 1,
                  onRerun: () {},
                  onAttachToChat: (_) {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(const Key('execution_console_copy_output_button')),
        );
        await tester.pumpAndSettle();
        expect(copiedText, contains('throughput=185.2 tok/s'));
        expect(copiedText, contains('! warn: warmup skipped'));

        String? terminalAiPrompt;
        const TerminalCommandBlock termBlock = TerminalCommandBlock(
          id: 7,
          command: 'cargo test -p flm-chat',
          cwd: '/workspace',
          stdout: 'running 4 tests\ntest ok',
          stderr: 'warning: 0 issues',
          exitCode: 0,
          durationMs: 120,
          status: TerminalBlockStatus.succeeded,
        );
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: TerminalCommandBlockCard(
                  block: termBlock,
                  onFixWithAi: (_, String prompt) {
                    terminalAiPrompt = prompt;
                  },
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('copy_block_button_7')));
        await tester.pumpAndSettle();
        expect(copiedText, contains('cargo test -p flm-chat'));
        expect(copiedText, contains('running 4 tests'));

        await tester.tap(find.byKey(const Key('comment_with_ai_button_7')));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('comment_with_ai_input_7')),
          'Add timing breakdown to this test output',
        );
        await tester.tap(find.byKey(const Key('comment_with_ai_submit_7')));
        await tester.pumpAndSettle();
        expect(
          terminalAiPrompt,
          contains('Add timing breakdown to this test output'),
        );

        // 6. FlmCommentableSelectionArea direct Quote (workspace file vs non-file) & Drop & MarkdownFullscreenModal copy
        final BuildContext hostCtx =
            tester.element(find.byType(TerminalCommandBlockCard));
        FlmCommentableSelectionArea.tryQuoteSelection(
          hostCtx,
          sourceLabel: 'docs/SPEC.md',
          selectedText: 'Zero-copy KV cache paging',
          fullSourceText: 'Line 1\nLine 2\nZero-copy KV cache paging\nLine 4',
          isWorkspaceFile: true,
        );
        expect(
          container
              .read(composerProvider)
              .references
              .any((r) => r.handle.contains('SPEC.md:3')),
          isTrue,
        );
        // Non-file surface (isWorkspaceFile: false) quotes as TrajectoryQuoteLink instead of bogus @file: ref
        final int refsBefore =
            container.read(composerProvider).references.length;
        FlmCommentableSelectionArea.tryQuoteSelection(
          hostCtx,
          sourceLabel: 'terminal:cargo test',
          selectedText: 'test ok',
          isWorkspaceFile: false,
        );
        expect(
            container.read(composerProvider).references, hasLength(refsBefore));
        expect(
          container
              .read(composerProvider)
              .quoteLinks
              .any((q) => q.messageId == 'terminal:cargo test'),
          isTrue,
        );

        ComposerDropHandler.applyDropToNotifier(
          notifier: container.read(composerProvider.notifier),
          currentText: container.read(composerProvider).displayText,
          data: const SelectedTextDropPayload(
            selectedText: 'Dropped selection from assistant turn',
            messageId: 'msg-drop-42',
            turnNumber: 2,
            roleName: 'Assistant',
          ),
        );
        expect(
          container
              .read(composerProvider)
              .quoteLinks
              .any((q) => q.messageId == 'msg-drop-42'),
          isTrue,
        );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: MarkdownFullscreenModal(
                title: 'Turn #2',
                markdown: '# Fullscreen Heading\n\nParagraph text to copy.',
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byIcon(Icons.copy_rounded));
        await tester.pumpAndSettle();
        expect(
          copiedText,
          '# Fullscreen Heading\n\nParagraph text to copy.',
        );
      },
    );

    testWidgets(
      'Gate R regressions: zero-comment Wrap OFF & ASCII art, multi-block isolation, ListView Select-All newline/TSV copy, JSON array snapshot disambiguation, and MessageListView selection Comment',
      (WidgetTester tester) async {
        String? copiedText;
        _installClipboardCapture(tester, (String? v) => copiedText = v);

        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        // 1. Multi-block Markdown with ASCII art (unwrapped zero-comments!) + two Rust blocks (zero cross-block bleeding!)
        const String multiBlockMd = '''
```text
+-------+     +-------+
| Alpha | --> | Beta  |
+-------+     +-------+
```

```rust
fn block_one() {}
```

```rust
fn block_two() {}
```
''';
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: FlmMarkdownDocumentView(markdown: multiBlockMd),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Toggling Wrap OFF on a zero-comment Rust block must NOT throw UnsupportedError!
        await tester.tap(find.byKey(const Key('code_word_wrap_toggle')).at(1));
        await tester.pumpAndSettle();

        // Comment on line 1 of the first Rust block (`rust#2`) -> must NOT bleed onto the second Rust block (`rust#3`)!
        await tester
            .tap(find.byKey(const Key('code_line_comment_button_1')).at(1));
        await tester.pumpAndSettle();
        final Finder firstRustEditor =
            find.byKey(const Key('inline_line_comment_editor_1'));
        await tester.enterText(
          find.descendant(
              of: firstRustEditor, matching: find.byType(TextField)),
          'Only on block_one',
        );
        await tester.tap(
          find.descendant(of: firstRustEditor, matching: find.text('Comment')),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('inline_line_comment_thread_1')),
          findsOneWidget,
        );
        // Exercise the onAddMore `+` button on the inline thread!
        await tester.tap(
          find.byKey(const Key('inline_line_comment_add_more_1')),
        );
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('inline_line_comment_editor_1')),
          findsOneWidget,
        );

        // 2. Real SelectionArea Select-All + Copy across SourceDiffViewer ListView preserves `\n` and excludes `1:` gutter!
        final ResourceNavigationController nav = ResourceNavigationController()
          ..navigate(
            const WireResourceLink(
              kind: ResourceLinkKind.file,
              rawPath: 'src/lib.rs',
              line: 1,
            ),
          );
        addTearDown(nav.dispose);
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  height: 300,
                  child: SourceDiffViewer(
                    controller: nav,
                    files: const <String, List<String>>{
                      'src/lib.rs': <String>[
                        'alpha_line',
                        'beta_line',
                        'gamma_line'
                      ],
                    },
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle(const Duration(milliseconds: 1600));
        await tester.tap(find.text('alpha_line'));
        await tester.pumpAndSettle();
        await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyEvent(LogicalKeyboardKey.keyA);
        await tester.sendKeyEvent(LogicalKeyboardKey.keyC);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
        await tester.pumpAndSettle();
        expect(copiedText, 'alpha_line\nbeta_line\ngamma_line');

        // 3. Real SelectionArea Ctrl+A / Ctrl+C on CSV DataTable produces TSV (`\t` columns, `\n` rows)!
        const ProjectFileItem csvItem = ProjectFileItem(
          path: 'metrics.csv',
          name: 'metrics.csv',
          isDirectory: false,
          sizeBytes: 24,
          content: 'colA,colB\nval1,val2',
        );
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: FilePreviewWorkbench(item: csvItem),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        await tester.tap(find.text('val1'));
        await tester.pumpAndSettle();
        await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyEvent(LogicalKeyboardKey.keyA);
        await tester.sendKeyEvent(LogicalKeyboardKey.keyC);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
        await tester.pumpAndSettle();
        expect(copiedText, 'colA\tcolB\nval1\tval2');

        // 4. FileInspection.fromComment treats `[]`, `[package]`, and `#[derive]` as plain-text files, not empty DiffHunkLine JSON!
        for (final String trickySource in <String>[
          '[]',
          '[package]\nname = "flm"',
          '#[derive(Debug)]\nstruct Node;',
        ]) {
          final FileInspection inspected = FileInspection.fromComment(
            LineReviewComment(
              id: 'tricky',
              filePath: 'config.toml',
              lineNumber: 1,
              lineContent: trickySource.split('\n').first,
              comment: 'Check header',
              fullFileSource: trickySource,
            ),
          );
          expect(inspected.isEmpty, isFalse);
          expect(inspected.lines.first.text, trickySource.split('\n').first);
        }

        // 5. MessageListView selection toolbar exposes Comment action (`comment_trajectory_selection_btn`)!
        final ScrollController scrollCtrl = ScrollController();
        addTearDown(scrollCtrl.dispose);
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  height: 400,
                  child: MessageListView(
                    scrollController: scrollCtrl,
                    messages: <ChatMessage>[
                      ChatMessage(
                        id: 'msg_assistant_1',
                        role: MessageRole.assistant,
                        content: 'Inspect this assistant paragraph.',
                        createdAt: DateTime.utc(2026, 1, 1),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        // Long-press on the assistant paragraph to open TrajectorySelectionToolbar
        final TestGesture gesture = await tester.startGesture(
          tester.getCenter(find.textContaining('Inspect this assistant')),
        );
        await tester.pump(const Duration(milliseconds: 600));
        await gesture.up();
        await tester.pumpAndSettle();
        final Finder commentToolbarBtn =
            find.byKey(const Key('comment_trajectory_selection_btn'));
        expect(commentToolbarBtn, findsOneWidget);
        await tester.tap(commentToolbarBtn);
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(SelectionCommentConstants.commentDialogInputKey),
          'Clarify this paragraph',
        );
        await tester.tap(
          find.byKey(SelectionCommentConstants.commentDialogSubmitKey),
        );
        await tester.pumpAndSettle();
        expect(
          container.read(composerProvider).lineComments.any(
                (LineReviewComment c) => c.comment == 'Clarify this paragraph',
              ),
          isTrue,
        );
      },
    );
  });
}
