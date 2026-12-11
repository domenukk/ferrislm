import 'package:ferrislm_app/src/features/chat/data/trajectory_json_codec.dart';
import 'package:ferrislm_app/src/features/chat/data/trajectory_mapper.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_state_reducer.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/features/tool/presentation/trajectory_step_group_card.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

/// Regression coverage for a multi-step agent turn (reasoning + 2 parallel tool calls,
/// tool results, then reasoning + final answer):
/// * per-step reasoning segments must render as distinct paragraphs, live and reloaded;
/// * persisted tool durations must reach the tool-steps summary after reload.
void main() {
  const String step0Reasoning =
      'I will write index.html and style.css. Then reply briefly once both files exist.';
  const String step1Reasoning =
      'Both files have been written successfully. Let me confirm to the user.';
  const String joinedReasoning = '$step0Reasoning\n\n$step1Reasoning';
  const String callIndex = 'call_index';
  const String callStyle = 'call_style';
  const int indexMs = 199;
  const int styleMs = 148;

  TrajectoryMessage persistedTurn({required List<ToolCallTiming> timings}) {
    return TrajectoryMessage(
      id: const MessageId(field0: 'msg-asst-website'),
      role: Role.assistant,
      content: const <ContentPart>[
        ContentPart.reasoning(step0Reasoning),
        ContentPart.toolCall(
          id: ToolCallId(field0: callIndex),
          name: 'file_write',
          arguments: '{"path":"index.html"}',
        ),
        ContentPart.toolCall(
          id: ToolCallId(field0: callStyle),
          name: 'file_write',
          arguments: '{"path":"style.css"}',
        ),
        ContentPart.toolResult(
          id: ToolCallId(field0: callIndex),
          output: 'wrote index.html',
          isError: false,
        ),
        ContentPart.toolResult(
          id: ToolCallId(field0: callStyle),
          output: 'wrote style.css',
          isError: false,
        ),
        ContentPart.reasoning(step1Reasoning),
        ContentPart.text('Created index.html and style.css.'),
      ],
      createdAtSecs: BigInt.from(1762300000),
      executionStatus: TurnExecutionStatus.completed,
      attachments: const <AttachmentRef>[],
      siblingBranches: const <BranchId>[],
      activeSiblingIndex: BigInt.zero,
      effectiveTokens: 64,
      toolTimings: timings,
    );
  }

  final List<ToolCallTiming> recordedTimings = <ToolCallTiming>[
    ToolCallTiming(
      id: const ToolCallId(field0: callIndex),
      durationMs: BigInt.from(indexMs),
    ),
    ToolCallTiming(
      id: const ToolCallId(field0: callStyle),
      durationMs: BigInt.from(styleMs),
    ),
  ];

  group('Reloaded multi-step turn (TrajectoryMapper)', () {
    test('separates per-step reasoning parts into distinct paragraphs', () {
      final ChatMessage msg = TrajectoryMapper.toChatMessage(
        persistedTurn(timings: recordedTimings),
      );
      expect(msg.reasoning.text, equals(joinedReasoning));
      expect(msg.reasoning.text, isNot(contains('exist.Both')));
    });

    test('restores persisted tool durations onto the tool cards', () {
      final ChatMessage msg = TrajectoryMapper.toChatMessage(
        persistedTurn(timings: recordedTimings),
      );
      expect(
        msg.tools.map((ToolExecution t) => t.duration),
        equals(const <Duration>[
          Duration(milliseconds: indexMs),
          Duration(milliseconds: styleMs),
        ]),
      );
    });

    test('decodes tool_timings from the flm-serve JSON wire shape', () {
      final TrajectoryMessage decoded = TrajectoryJsonCodec.decodeMessage(
        <String, Object?>{
          'id': 'msg-remote',
          'role': 'Assistant',
          'content': <Object?>[],
          'attachments': <Object?>[],
          'sibling_branches': <Object?>[],
          'active_sibling_index': 0,
          'tool_timings': <Object?>[
            <String, Object?>{'id': callIndex, 'duration_ms': indexMs},
          ],
        },
      );
      expect(decoded.toolTimings, hasLength(1));
      expect(decoded.toolTimings.single.id.field0, equals(callIndex));
      expect(
          decoded.toolTimings.single.durationMs, equals(BigInt.from(indexMs)));

      final TrajectoryMessage legacy = TrajectoryJsonCodec.decodeMessage(
        <String, Object?>{
          'id': 'msg-legacy',
          'role': 'Assistant',
          'content': <Object?>[],
          'attachments': <Object?>[],
          'sibling_branches': <Object?>[],
          'active_sibling_index': 0,
        },
      );
      expect(legacy.toolTimings, isEmpty);
    });
  });

  group('Live multi-step turn (ChatStateReducer)', () {
    ChatState streamingState() => ChatState(
          messages: <ChatMessage>[
            ChatMessage(
              id: 'm_live',
              role: MessageRole.assistant,
              content: '',
              isStreaming: true,
              createdAt: DateTime.fromMillisecondsSinceEpoch(1000),
            ),
          ],
        );

    test('reasoning streamed after tool results starts a new paragraph', () {
      ChatState state = streamingState();
      for (final String chunk in <String>[
        'I will write index.html and style.css.',
        ' Then reply briefly once both files exist.',
      ]) {
        state = state.appendReasoning('m_live', chunk, Duration.zero);
      }
      for (final String id in <String>[callIndex, callStyle]) {
        state = state.appendTool(
          'm_live',
          ToolExecution(
            id: id,
            name: 'file_write',
            rawArgs: '{}',
            lifecycle: ToolLifecycleState.running,
          ),
        );
      }
      state = state
          .completeTool(
            'm_live',
            toolId: callIndex,
            succeeded: true,
            preview: 'ok',
            duration: const Duration(milliseconds: indexMs),
          )
          .completeTool(
            'm_live',
            toolId: callStyle,
            succeeded: true,
            preview: 'ok',
            duration: const Duration(milliseconds: styleMs),
          );
      for (final String chunk in <String>[
        'Both files have been written successfully.',
        ' Let me confirm to the user.',
      ]) {
        state = state.appendReasoning('m_live', chunk, Duration.zero);
      }

      expect(state.messages.single.reasoning.text, equals(joinedReasoning));
    });

    test('consecutive reasoning chunks of one step are not split', () {
      ChatState state = streamingState();
      state = state
          .appendReasoning('m_live', 'Plan', Duration.zero)
          .appendReasoning('m_live', 'ning the files.', Duration.zero);
      expect(
          state.messages.single.reasoning.text, equals('Planning the files.'));
    });
  });

  testWidgets('tool-steps summary shows the persisted duration after reload', (
    WidgetTester tester,
  ) async {
    final ChatMessage msg = TrajectoryMapper.toChatMessage(
      persistedTurn(timings: recordedTimings),
    );

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: SingleChildScrollView(
            // Mirrors MessageBubble, which always shows the summary header.
            child: TrajectoryStepGroupCard(
              tools: msg.tools,
              alwaysShowHeader: true,
            ),
          ),
        ),
      ),
    );

    // 199 ms + 148 ms = 347 ms → 0.3s (previously 0.0s because durations were dropped).
    expect(find.text('Executed 2 tool steps · 0.3s'), findsOneWidget);
    expect(find.text('Executed 2 tool steps · 0.0s'), findsNothing);
  });
}
