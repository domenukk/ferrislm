import 'package:ferrislm_app/src/features/composer/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/models/line_review_comment.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('Keyboard Input & Gestures for Prompt History', () {
    testWidgets(
      'ArrowUp and ArrowDown cycle prompt history and restore draft verbatim',
      (WidgetTester tester) async {
        final historyController = PromptHistoryController(
          initialEntries: <String>[
            'First prompt: inspect eval_pipeline.py',
            'Second prompt: benchmark latency with 128k context',
          ],
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 0,
                  promptHistoryController: historyController,
                  onSubmit: (_) {},
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final textFieldFinder =
            find.byKey(const Key('chat_composer_text_field'));
        expect(textFieldFinder, findsOneWidget);

        // Type an unsubmitted draft
        const draftText = 'My work in progress prompt';
        await tester.enterText(textFieldFinder, draftText);
        await tester.pump();

        // 1. Press ArrowUp -> recalls second prompt (most recent)
        await tester.sendKeyEvent(LogicalKeyboardKey.arrowUp);
        await tester.pump();
        TextField tf = tester.widget<TextField>(textFieldFinder);
        expect(tf.controller?.text,
            'Second prompt: benchmark latency with 128k context');

        // 2. Press ArrowUp again -> recalls first prompt
        await tester.sendKeyEvent(LogicalKeyboardKey.arrowUp);
        await tester.pump();
        tf = tester.widget<TextField>(textFieldFinder);
        expect(tf.controller?.text, 'First prompt: inspect eval_pipeline.py');

        // 3. Press ArrowDown -> goes forward to second prompt
        await tester.sendKeyEvent(LogicalKeyboardKey.arrowDown);
        await tester.pump();
        tf = tester.widget<TextField>(textFieldFinder);
        expect(tf.controller?.text,
            'Second prompt: benchmark latency with 128k context');

        // 4. Press ArrowDown again -> restores draftText verbatim
        await tester.sendKeyEvent(LogicalKeyboardKey.arrowDown);
        await tester.pump();
        tf = tester.widget<TextField>(textFieldFinder);
        expect(tf.controller?.text, draftText);
      },
    );

    testWidgets(
      'Swiping up and down on composer input cycles prompt history',
      (WidgetTester tester) async {
        final historyController = PromptHistoryController(
          initialEntries: <String>[
            'Initial prompt 1',
            'Initial prompt 2',
          ],
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 0,
                  promptHistoryController: historyController,
                  onSubmit: (_) {},
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final textFieldFinder =
            find.byKey(const Key('chat_composer_text_field'));
        expect(textFieldFinder, findsOneWidget);

        // Swipe up on the composer text field (negative Y delta / velocity)
        await tester.fling(textFieldFinder, const Offset(0.0, -200.0), 2000.0);
        await tester.pumpAndSettle();

        TextField tf = tester.widget<TextField>(textFieldFinder);
        expect(tf.controller?.text, 'Initial prompt 2');

        // Swipe up again -> recalls prompt 1
        await tester.fling(textFieldFinder, const Offset(0.0, -200.0), 2000.0);
        await tester.pumpAndSettle();

        tf = tester.widget<TextField>(textFieldFinder);
        expect(tf.controller?.text, 'Initial prompt 1');

        // Swipe down -> moves forward to prompt 2
        await tester.fling(textFieldFinder, const Offset(0.0, 200.0), 2000.0);
        await tester.pumpAndSettle();

        tf = tester.widget<TextField>(textFieldFinder);
        expect(tf.controller?.text, 'Initial prompt 2');
      },
    );

    testWidgets(
      'Tapping composer_prompt_history_button unfolds PromptHistorySheet and allows insert/send',
      (WidgetTester tester) async {
        final submittedList = <String>[];
        final historyController = PromptHistoryController(
          initialEntries: <String>[
            'Alpha prompt: test pipeline',
            'Beta prompt: review diff',
          ],
        );

        final container = ProviderContainer();
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 0,
                  promptHistoryController: historyController,
                  onSubmit: submittedList.add,
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Toolbar hides history button when backlog == 0 and hides 0% ring when usedTokens == 0
        final historyBtn =
            find.byKey(const Key('composer_prompt_history_button'));
        expect(historyBtn, findsNothing);
        expect(find.text('0%'), findsNothing);

        // Stash a draft into backlog so the single clockHistory toolbar button appears
        container.read(composerProvider.notifier)
          ..updateText('Draft waiting in backlog')
          ..movePromptToInput('Edited draft');
        await tester.pumpAndSettle();

        expect(historyBtn, findsOneWidget);

        // 2. Tap to unfold PromptHistorySheet
        await tester.tap(historyBtn);
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('composer_prompt_history_sheet')),
            findsOneWidget);
        expect(find.byKey(const Key('prompt_history_search_input')),
            findsOneWidget);
        expect(find.byKey(const Key('prompt_history_list')), findsOneWidget);

        // 3. Search past prompts
        await tester.enterText(
          find.byKey(const Key('prompt_history_search_input')),
          'Alpha',
        );
        await tester.pumpAndSettle();

        expect(find.text('Alpha prompt: test pipeline'), findsOneWidget);

        // 4. Tap "Insert" on item 0
        final insertBtn =
            find.byKey(const Key('prompt_history_insert_button_0'));
        expect(insertBtn, findsOneWidget);
        await tester.tap(insertBtn);
        await tester.pumpAndSettle();

        // Sheet closed and text inserted into composer
        expect(find.byKey(const Key('composer_prompt_history_sheet')),
            findsNothing);
        final tf = tester.widget<TextField>(
            find.byKey(const Key('chat_composer_text_field')));
        expect(tf.controller?.text, 'Alpha prompt: test pipeline');
      },
    );
  });

  group('File Line Comments & Diff Line Comments to Chat', () {
    const samplePythonContent = 'import sys\n'
        'import time\n'
        '\n'
        'def evaluate_samples(samples):\n'
        '    """Computes throughput metrics across model evaluations."""\n'
        '    start = time.monotonic()\n'
        '    total_tokens = sum(len(sample.tokens) for sample in samples)\n'
        '    elapsed = time.monotonic() - start\n'
        '    \n'
        '    # Line 10\n'
        '    tokens_per_sec = total_tokens / elapsed if elapsed > 0 else 0.0\n'
        '    print(f"Throughput: {tokens_per_sec:.2f} t/s")\n'
        '    \n'
        '    rates = [sample.tokens_per_second for sample in samples]\n'
        '    return {\n'
        '        "mean_tokens_per_sec": tokens_per_sec,\n'
        '        "sample_rates": rates,\n'
        '    }';

    testWidgets(
      'FileLineCommentSheet anchors comment on specific line and adds to composerProvider',
      (WidgetTester tester) async {
        late final ProviderContainer container;

        final item = ProjectFileItem(
          path: 'eval_pipeline.py',
          name: 'eval_pipeline.py',
          isDirectory: false,
          content: samplePythonContent,
          sizeBytes: samplePythonContent.length,
          history: <FileRevisionEntry>[
            FileRevisionEntry(
              version: 2,
              author: WorkspaceRevisionAuthor.user,
              summary: 'Add per-sample rate metrics',
              timestampMs: DateTime.now().millisecondsSinceEpoch,
              sizeBytes: samplePythonContent.length,
              linesAdded: 4,
              linesRemoved: 1,
              contentSnapshot: samplePythonContent,
            ),
          ],
        );

        container = ProviderContainer();
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: FilePreviewWorkbench(
                  item: item,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 1. "Comment on a line…" lives in the toolbar ⋯ menu
        await tester.tap(find.byKey(const Key('file_more_actions_button')));
        await tester.pumpAndSettle();
        final commentLineBtn =
            find.byKey(const Key('file_preview_add_line_comment_button')).first;
        expect(commentLineBtn, findsOneWidget);

        // 2. Open FileLineCommentSheet
        await tester.tap(commentLineBtn);
        await tester.pumpAndSettle();

        expect(
            find.byKey(const Key('file_line_comment_sheet')), findsOneWidget);

        // 3. Move to line 14 using next line button
        final nextLineBtn =
            find.byKey(const Key('line_comment_next_line_button'));
        for (int i = 1; i < 14; i++) {
          await tester.tap(nextLineBtn);
          await tester.pump();
        }
        await tester.pumpAndSettle();

        expect(find.text('L14 / 18'), findsOneWidget);
        expect(
            find.descendant(
              of: find.byKey(const Key('file_line_comment_sheet')),
              matching: find.textContaining(
                  'rates = [sample.tokens_per_second for sample in samples]'),
            ),
            findsOneWidget);

        // 4. Enter review comment
        const commentNote =
            'Why are we using average throughput instead of p95?';
        await tester.enterText(
          find.byKey(const Key('file_line_comment_input')),
          commentNote,
        );
        await tester.pump();

        // 5. Tap "Add Comment to Chat"
        await tester
            .tap(find.byKey(const Key('file_line_comment_add_to_chat_button')));
        await tester.pumpAndSettle();

        // Sheet closed
        expect(find.byKey(const Key('file_line_comment_sheet')), findsNothing);

        // 6. Verify comment is attached to composerProvider
        final composerState = container.read(composerProvider);
        expect(composerState.lineComments.length, 1);
        final added = composerState.lineComments.first;
        expect(added.filePath, 'eval_pipeline.py');
        expect(added.lineNumber, 14);
        expect(added.comment, commentNote);

        // 7. Verify formatted XML block
        final xmlBlock =
            LineReviewComment.formatPromptBlock(composerState.lineComments);
        expect(xmlBlock, contains('<code_review_comments>'));
        expect(xmlBlock, contains('- file: `eval_pipeline.py`, line: 14'));
        expect(
            xmlBlock,
            contains(
                'code: `rates = [sample.tokens_per_second for sample in samples]`'));
        expect(
            xmlBlock,
            contains(
                'comment: Why are we using average throughput instead of p95?'));
      },
    );

    testWidgets(
      'FileHistoryAndInfoPanel Diff button opens FileRevisionDiffSheet and allows commenting on diff lines',
      (WidgetTester tester) async {
        late final ProviderContainer container;

        const oldContent = '''
import sys
import time

def evaluate_samples(samples):
    return {}
''';

        final item = ProjectFileItem(
          path: 'eval_pipeline.py',
          name: 'eval_pipeline.py',
          isDirectory: false,
          content: samplePythonContent,
          sizeBytes: samplePythonContent.length,
          history: <FileRevisionEntry>[
            FileRevisionEntry(
              version: 2,
              author: WorkspaceRevisionAuthor.user,
              summary: 'Add per-sample rate metrics',
              timestampMs: DateTime.now().millisecondsSinceEpoch,
              sizeBytes: samplePythonContent.length,
              linesAdded: 15,
              linesRemoved: 1,
              contentSnapshot: samplePythonContent,
            ),
            FileRevisionEntry(
              version: 1,
              author: WorkspaceRevisionAuthor.aiAgent,
              summary: 'Initial stub',
              timestampMs: DateTime.now().millisecondsSinceEpoch - 60000,
              sizeBytes: oldContent.length,
              linesAdded: 6,
              linesRemoved: 0,
              contentSnapshot: oldContent,
            ),
          ],
        );

        container = ProviderContainer();
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: FileHistoryAndInfoPanel(
                  item: item,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Verify Diff button for revision v1 exists
        final diffBtn = find.byKey(const Key('file_revision_diff_button_v1'));
        expect(diffBtn, findsOneWidget);

        // 2. Tap to open FileRevisionDiffSheet
        await tester.tap(diffBtn);
        await tester.pumpAndSettle();

        expect(
            find.byKey(const Key('file_revision_diff_sheet')), findsOneWidget);
        expect(
            find.byKey(const Key('file_revision_diff_list')), findsOneWidget);

        // 3. Find a diff line comment button
        final commentOnDiffBtn =
            find.byKey(const Key('diff_line_comment_button_0'));
        expect(commentOnDiffBtn, findsOneWidget);
        await tester.tap(commentOnDiffBtn);
        await tester.pumpAndSettle();

        // 4. Enter diff line comment
        const diffFeedback = 'Reviewing this diff line change';
        await tester.enterText(
          find.byKey(const Key('diff_line_comment_input')),
          diffFeedback,
        );
        await tester.pump();

        // 5. Submit comment to chat
        await tester
            .tap(find.byKey(const Key('diff_comment_add_to_chat_button')));
        await tester.pumpAndSettle();

        // 6. Verify comment added to composerProvider
        final composerState = container.read(composerProvider);
        expect(composerState.lineComments.length, 1);
        final diffComment = composerState.lineComments.first;
        expect(diffComment.filePath, 'eval_pipeline.py');
        expect(diffComment.comment, diffFeedback);
      },
    );
  });
}
