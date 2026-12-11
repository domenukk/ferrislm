import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/typing_caret.dart';
import 'package:ferrislm_app/src/features/conversation/models/conversation_item.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/widgets/conversation_item_leading_indicator.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/workspace_file_list_widgets.dart';
import 'package:ferrislm_app/src/features/reasoning/models/reasoning_state.dart';
import 'package:ferrislm_app/src/features/reasoning/presentation/reasoning_card.dart';
import 'package:ferrislm_app/src/features/review/review_models.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';

ToolExecution _diffTool({
  required String id,
  required String name,
  required String path,
  required String addedLine,
}) {
  final String preview = jsonEncode(<String, Object?>{
    'visualization': <String, Object?>{
      'kind': 'file_diff',
      'path': path,
      'before_content': '',
      'after_content': '$addedLine\n',
      'unified_diff': '@@ -1,0 +1,1 @@\n+$addedLine\n',
      'lines_added': 1,
      'lines_removed': 0,
      'can_revert': true,
      'hunks': <Map<String, Object?>>[
        <String, Object?>{
          'header': '@@ -1,0 +1,1 @@',
          'lines': <Map<String, Object?>>[
            <String, Object?>{
              'kind': 'added',
              'line_number_before': null,
              'line_number_after': 1,
              'text': addedLine,
            },
          ],
        },
      ],
    },
  });
  return ToolExecution(
    id: id,
    name: name,
    rawArgs: jsonEncode(<String, Object?>{'path': path}),
    lifecycle: ToolLifecycleState.done,
    resultPreview: preview,
  );
}

void main() {
  group('FileChangeSet.fromConversation path deduplication', () {
    test(
      'merges repeated cross-turn overwrites and path variants into one entry per file',
      () {
        final DateTime t1 = DateTime.utc(2026, 12, 4, 13, 45);
        final DateTime t2 = DateTime.utc(2026, 12, 4, 13, 50);
        final List<ChatMessage> messages = <ChatMessage>[
          ChatMessage(
            id: 'm1',
            role: MessageRole.assistant,
            content: '',
            createdAt: t1,
            tools: <ToolExecution>[
              _diffTool(
                id: 'tc1',
                name: 'file_write',
                path: 'v3_app/server.py',
                addedLine: 'PORT = 8000',
              ),
              _diffTool(
                id: 'tc2',
                name: 'file_write',
                path: './v3_app/styles.css',
                addedLine: 'body {}',
              ),
            ],
          ),
          ChatMessage(
            id: 'm2',
            role: MessageRole.assistant,
            content: '',
            createdAt: t2,
            tools: <ToolExecution>[
              _diffTool(
                id: 'tc3',
                name: 'file_write',
                path: './v3_app//server.py',
                addedLine: 'PORT = 8080',
              ),
              _diffTool(
                id: 'tc4',
                name: 'edit_file',
                path: r'/v3_app\server.py',
                addedLine: 'HOST = "127.0.0.1"',
              ),
            ],
          ),
        ];

        final List<FileChangeSet> merged =
            FileChangeSet.fromConversation(messages);
        expect(merged, hasLength(2));
        expect(merged[0].filePath, equals('v3_app/server.py'));
        expect(merged[0].hunks, hasLength(3));
        expect(merged[0].totalLinesAdded, equals(3));
        expect(merged[0].turnId, equals('2'));
        expect(merged[0].authorRunText, equals('edit_file'));
        expect(merged[1].filePath, equals('./v3_app/styles.css'));
        expect(merged[1].hunks, hasLength(1));
      },
    );
  });

  group('ProjectFileItem effectiveCreatedAtMs & directory row age', () {
    test(
      'returns real modifiedAtMs instead of fabricating a hash offset when createdAtMs is null',
      () {
        final int modMs =
            DateTime.utc(2026, 12, 4, 13, 53).millisecondsSinceEpoch;
        final int nowMs =
            DateTime.utc(2026, 12, 4, 13, 59).millisecondsSinceEpoch;
        final ProjectFileItem dir = ProjectFileItem(
          path: 'v3_app',
          name: 'v3_app',
          isDirectory: true,
          sizeBytes: 0,
          modifiedAtMs: modMs,
        );
        expect(dir.effectiveCreatedAtMs, equals(modMs));
        expect(
          ProjectFileItem.formatCompactAge(dir.effectiveCreatedAtMs,
              nowMs: nowMs),
          equals('6m'),
        );

        final int explicitCreated =
            DateTime.utc(2026, 12, 4, 12, 0).millisecondsSinceEpoch;
        final ProjectFileItem withExplicit = dir.copyWith(
          createdAtMs: () => explicitCreated,
        );
        expect(withExplicit.effectiveCreatedAtMs, equals(explicitCreated));
      },
    );

    testWidgets(
      'WorkspaceFileListTile displays real compactModifiedAge on directories',
      (WidgetTester tester) async {
        final int nowMs = DateTime.now().millisecondsSinceEpoch;
        final ProjectFileItem freshDir = ProjectFileItem(
          path: 'v3_app',
          name: 'v3_app',
          isDirectory: true,
          sizeBytes: 0,
          modifiedAtMs: nowMs - 10 * 1000,
        );
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: WorkspaceFileItemTile(
                item: freshDir,
                isSelected: false,
                isMobile: false,
                onTap: () {},
                onOpenHistory: () {},
                onRunScript: () {},
                onMenuAction: (_) {},
              ),
            ),
          ),
        );
        expect(find.text('now'), findsOneWidget);
      },
    );
  });

  group('Waiting-state indicators avoid continuous 120 Hz VSync tickers', () {
    testWidgets(
      'ReasoningCard uses determinate CircularProgressIndicator inside RepaintBoundary while streaming',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: ReasoningCard(
                reasoning: ReasoningState(
                  isGenerating: true,
                  text: 'Evaluating metrics...',
                  elapsedDuration: Duration(milliseconds: 1200),
                ),
              ),
            ),
          ),
        );
        final Finder spinnerFinder = find.byType(CircularProgressIndicator);
        expect(spinnerFinder, findsOneWidget);
        final CircularProgressIndicator indicator =
            tester.widget<CircularProgressIndicator>(spinnerFinder);
        expect(
          indicator.value,
          isNotNull,
          reason:
              'Indeterminate CircularProgressIndicator registers an unthrottled VSync ticker',
        );
        expect(
          find.ancestor(
            of: spinnerFinder,
            matching: find.byType(RepaintBoundary),
          ),
          findsWidgets,
        );
      },
    );

    testWidgets(
      'ConversationItemLeadingIndicator and TypingCaret render cleanly without blocking pumpAndSettle',
      (WidgetTester tester) async {
        final ConversationItem runningConv = ConversationItem(
          id: 'conv_live_1',
          title: 'Active Turn',
          createdAt: DateTime.utc(2026, 12, 4),
          updatedAt: DateTime.utc(2026, 12, 4),
          messageCount: 1,
          activeBranch: 'main',
          preset: 'assistant',
          liveState: const ConversationGeneratingState(),
        );
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Row(
                children: <Widget>[
                  ConversationItemLeadingIndicator(conversation: runningConv),
                  const TypingCaret(),
                ],
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byType(ConversationItemLeadingIndicator), findsOneWidget);
        expect(find.byType(TypingCaret), findsOneWidget);
      },
    );
  });
}
