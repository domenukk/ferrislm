import 'dart:convert';

import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/composer/models/line_review_comment.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_visualization.dart';
import 'package:ferrislm_app/src/features/tool/presentation/tool_card.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _slotsPath = 'crates/flm-engine/src/slots.rs';
const String _slotsBefore = 'pub struct SlotManager {\n'
    '    max_slots: usize,\n'
    '}\n';
const String _slotsAfter = 'pub struct SlotManager {\n'
    '    max_slots: AtomicUsize,\n'
    '    active_slots: AtomicUsize,\n'
    '}\n';

Map<String, Object?> _hunkLine(
  DiffLineKind kind, {
  int? before,
  int? after,
  required String text,
}) {
  return <String, Object?>{
    ToolVisualizationJson.kindKey: kind.wireName,
    ToolVisualizationJson.lineNumberBefore: before,
    ToolVisualizationJson.lineNumberAfter: after,
    ToolVisualizationJson.text: text,
  };
}

/// Result JSON as `execute_and_record_tool` serialises a `file_view` payload.
final String _readResultPreview = jsonEncode(<String, Object?>{
  ToolVisualizationJson.resultKey: <String, Object?>{
    ToolVisualizationJson.kindKey: ToolVisualizationJson.kindFileView,
    ToolVisualizationJson.path: _slotsPath,
    ToolVisualizationJson.content: 'use crate::kv_cache::PagedKvPool;\n'
        '$_slotsBefore',
    ToolVisualizationJson.startLine: 1,
    ToolVisualizationJson.endLine: 4,
    ToolVisualizationJson.totalLines: 4,
    ToolVisualizationJson.language: 'rust',
    ToolVisualizationJson.truncated: false,
  },
});

/// Result JSON as `execute_and_record_tool` serialises a `file_diff` payload.
final String _editResultPreview = jsonEncode(<String, Object?>{
  ToolVisualizationJson.resultKey: <String, Object?>{
    ToolVisualizationJson.kindKey: ToolVisualizationJson.kindFileDiff,
    ToolVisualizationJson.path: _slotsPath,
    ToolVisualizationJson.beforeContent: _slotsBefore,
    ToolVisualizationJson.afterContent: _slotsAfter,
    ToolVisualizationJson.unifiedDiff: '@@ -1,3 +1,4 @@\n'
        ' pub struct SlotManager {\n'
        '-    max_slots: usize,\n'
        '+    max_slots: AtomicUsize,\n'
        '+    active_slots: AtomicUsize,\n'
        ' }\n',
    ToolVisualizationJson.hunks: <Map<String, Object?>>[
      <String, Object?>{
        ToolVisualizationJson.header: '@@ -1,3 +1,4 @@',
        ToolVisualizationJson.lines: <Map<String, Object?>>[
          _hunkLine(
            DiffLineKind.context,
            before: 1,
            after: 1,
            text: 'pub struct SlotManager {',
          ),
          _hunkLine(
            DiffLineKind.removed,
            before: 2,
            text: '    max_slots: usize,',
          ),
          _hunkLine(
            DiffLineKind.added,
            after: 2,
            text: '    max_slots: AtomicUsize,',
          ),
          _hunkLine(
            DiffLineKind.added,
            after: 3,
            text: '    active_slots: AtomicUsize,',
          ),
          _hunkLine(DiffLineKind.context, before: 3, after: 4, text: '}'),
        ],
      },
    ],
    ToolVisualizationJson.linesAdded: 2,
    ToolVisualizationJson.linesRemoved: 1,
    ToolVisualizationJson.canRevert: true,
  },
});

void main() {
  group(
      'Shrunken File Tool Pill, Syntax-Highlighted Diff Viewer & Tap-Line Commenting',
      () {
    testWidgets(
      'File read and edit tool executions shrink into compact 1-line pills with diff counts and open syntax-highlighted viewer on tap',
      (tester) async {
        final readTool = ToolExecution(
          id: 'tool-read-slots',
          isCollapsed: true,
          name: 'read_file',
          rawArgs: '{"path": "$_slotsPath", "start_line": 1, "end_line": 4}',
          lifecycle: ToolLifecycleState.done,
          resultPreview: _readResultPreview,
        );

        final editTool = ToolExecution(
          id: 'tool-edit-slots',
          isCollapsed: true,
          name: 'edit_file',
          rawArgs: '{"path": "$_slotsPath", "start_line": 1, "end_line": 3, '
              '"target_content": "pub struct SlotManager {\\n    max_slots: usize,\\n}", '
              '"replacement_content": "pub struct SlotManager {\\n    max_slots: AtomicUsize,\\n    active_slots: AtomicUsize,\\n}"}',
          lifecycle: ToolLifecycleState.done,
          resultPreview: _editResultPreview,
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: Column(
                    children: <Widget>[
                      ToolCard(tool: readTool),
                      ToolCard(tool: editTool),
                      ChatComposer(
                        isStreaming: false,
                        totalContextTokens: 128,
                        onSubmit: (_) {},
                        onStop: () {},
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        );

        // Verify both file tools render as shrunken compact pills instead of bulky multi-line cards
        expect(
          find.byKey(const Key('compact_file_pill_tool-read-slots')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('compact_file_pill_tool-edit-slots')),
          findsOneWidget,
        );
        expect(find.textContaining('Read slots.rs'), findsOneWidget);
        expect(find.textContaining('Edited slots.rs'), findsOneWidget);

        // Verify diff count badges (+added / -removed) appear on the edited file pill
        expect(find.text('+2'), findsOneWidget);
        expect(find.text('-1'), findsOneWidget);

        // Tap the edited file pill to open the InteractiveFileDiffModal
        await tester.tap(
          find.byKey(const Key('compact_file_pill_tool-edit-slots')),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('interactive_file_diff_modal')),
          findsOneWidget,
        );
        expect(find.text('crates/flm-engine/src/slots.rs'), findsOneWidget);

        // Tap line 3 in the diff viewer to add a line review comment
        await tester.tap(find.byKey(const Key('file_line_row_3')));
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('inline_line_comment_input_3')),
          findsOneWidget,
        );
        await tester.enterText(
          find.byKey(const Key('inline_line_comment_input_3')),
          'Ensure active_slots is atomic or guarded by Mutex',
        );
        await tester.tap(find.byKey(const Key('submit_line_comment_button_3')));
        await tester.pumpAndSettle();

        // Close modal and verify comment chip is linked in ChatComposer and injected into next reply
        await tester.tap(find.byIcon(Icons.close).first);
        await tester.pumpAndSettle();

        final container = ProviderScope.containerOf(
          tester.element(find.byType(ChatComposer)),
        );
        final composerState = container.read(composerProvider);
        expect(composerState.lineComments, hasLength(1));
        expect(
          composerState.lineComments.first.filePath,
          'crates/flm-engine/src/slots.rs',
        );
        expect(composerState.lineComments.first.lineNumber, 3);
        expect(
          composerState.lineComments.first.comment,
          'Ensure active_slots is atomic or guarded by Mutex',
        );

        // Verify chip is rendered in ChatComposer
        final commentId = composerState.lineComments.first.id;
        expect(
          find.byKey(Key('composer_line_comment_$commentId')),
          findsOneWidget,
        );

        // Verify buildSubmissionPrompt injects <code_review_comments> with filename and line
        container
            .read(composerProvider.notifier)
            .updateText('Please address this review comment.');
        final submissionPrompt =
            container.read(composerProvider).buildSubmissionPrompt();
        expect(submissionPrompt, contains('<code_review_comments>'));
        expect(
          submissionPrompt,
          contains('- file: `crates/flm-engine/src/slots.rs`, line: 3'),
        );
        expect(
          submissionPrompt,
          contains(
            'comment: Ensure active_slots is atomic or guarded by Mutex',
          ),
        );
        expect(
          submissionPrompt,
          contains('Please address this review comment.'),
        );
      },
    );

    testWidgets(
      'MessageBubble strips raw <code_review_comments> block and renders interactive file:line badge',
      (tester) async {
        const comment = LineReviewComment(
          id: 'lc_1',
          filePath: 'crates/flm-engine/src/slots.rs',
          lineNumber: 12,
          lineContent: '    active_slots: usize,',
          comment: 'Use AtomicUsize for lock-free reads',
        );
        final promptWithReview =
            '${LineReviewComment.formatPromptBlock(<LineReviewComment>[
              comment
            ])}\n\n'
            'Can you refactor this field?';

        final userMessage = ChatMessage(
          id: 'msg-user-review',
          role: MessageRole.user,
          content: promptWithReview,
          createdAt: DateTime.utc(2026, 9, 18),
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: MessageBubble(message: userMessage, promptNumber: 1),
              ),
            ),
          ),
        );

        // Raw XML tags must be hidden from the displayed message text
        expect(find.textContaining('<code_review_comments>'), findsNothing);
        // Clean user text and interactive file:line badge must be shown
        expect(
          find.textContaining('Can you refactor this field?'),
          findsOneWidget,
        );
        expect(
          find.byKey(
            const Key('sent_line_comment_crates/flm-engine/src/slots.rs_12'),
          ),
          findsOneWidget,
        );
        expect(
          find.textContaining(
            'slots.rs:12 — "Use AtomicUsize for lock-free reads"',
          ),
          findsOneWidget,
        );
      },
    );
  });
}
