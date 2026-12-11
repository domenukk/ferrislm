import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/utils/formatting_utils.dart';
import 'package:ferrislm_app/src/features/chat/data/trajectory_mapper.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_actions_bar.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/message_bubble_media_and_badges.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/reasoning/models/reasoning_state.dart';
import 'package:ferrislm_app/src/features/reasoning/presentation/reasoning_card.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/features/tool/presentation/tool_card.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('Trajectory Timestamps & Memory Bounding Tests', () {
    test('ChatNotifier enforces maxInMemoryUiMessages cap of 200', () {
      expect(ChatNotifier.maxInMemoryUiMessages, equals(200));
    });

    test(
        'TrajectoryMapper.toChatMessage propagates createdAtSecs to message, reasoning, and tools',
        () {
      const int turnEpochSecs = 1726940736;
      final trajectoryMessage = TrajectoryMessage(
        id: const MessageId(field0: 'msg-asst-1'),
        role: Role.assistant,
        content: const <ContentPart>[
          ContentPart.reasoning('Checking bounds and types.'),
          ContentPart.text('Completed analysis.'),
          ContentPart.toolCall(
            id: ToolCallId(field0: 'call-1'),
            name: 'grep_search',
            arguments: '{"query":"timestamp"}',
          ),
          ContentPart.toolResult(
            id: ToolCallId(field0: 'call-1'),
            output: 'match found',
            isError: false,
          ),
        ],
        createdAtSecs: BigInt.from(turnEpochSecs),
        attachments: const <AttachmentRef>[],
        siblingBranches: const <BranchId>[],
        activeSiblingIndex: BigInt.zero,
        effectiveTokens: 42,
      );

      final msg = TrajectoryMapper.toChatMessage(trajectoryMessage);
      final expectedTime = DateTime.fromMillisecondsSinceEpoch(
        turnEpochSecs * 1000,
      );
      expect(msg.createdAt, equals(expectedTime));
      expect(msg.reasoning.timestamp, equals(expectedTime));
      expect(msg.tools, hasLength(1));
      expect(msg.tools.first.timestamp, equals(expectedTime));
    });

    testWidgets(
      'ToolCard never renders a per-call timestamp row, collapsed or expanded',
      (WidgetTester tester) async {
        final timestamp = DateTime.utc(2026, 9, 21, 17, 45, 36);
        final tool = ToolExecution(
          id: 'call-99',
          name: 'code_search',
          rawArgs: '{"query":"SelectNth"}',
          lifecycle: ToolLifecycleState.done,
          resultPreview: '1 result',
          duration: const Duration(milliseconds: 145),
          timestamp: timestamp,
          isCollapsed: true,
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(body: ToolCard(tool: tool)),
          ),
        );

        expect(
          find.byKey(const Key('tool_card_timestamp_call-99')),
          findsNothing,
        );

        await tester.tap(find.text('code_search'));
        await tester.pumpAndSettle();

        // Decluttered ToolCard: the per-call timestamp row was removed from the
        // expanded body (the trajectory already shows turn-level times).
        expect(
          find.byKey(const Key('tool_card_timestamp_call-99')),
          findsNothing,
        );
        expect(
          find.text(
            FormattingUtils.formatRelativeOrShortTimestamp(timestamp),
          ),
          findsNothing,
        );
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'ReasoningCard shows Thoughts header, omits duplicate inner timestamp row, and reveals trace body on click',
      (WidgetTester tester) async {
        final timestamp = DateTime.utc(2026, 9, 21, 17, 45, 36);
        final reasoning = ReasoningState(
          text: 'Verifying O(N) quickselect and bounded UTF-8 slices.',
          isGenerating: false,
          isCollapsed: true,
          elapsedDuration: const Duration(seconds: 2),
          timestamp: timestamp,
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(body: ReasoningCard(reasoning: reasoning)),
          ),
        );

        expect(find.textContaining('Thoughts · 2.0s'), findsOneWidget);
        expect(find.byKey(const Key('reasoning_card_timestamp')), findsNothing);
        expect(
          find.textContaining('Verifying O(N) quickselect'),
          findsNothing,
        );

        await tester.tap(find.byType(ReasoningCard));
        await tester.pumpAndSettle();

        expect(
          find.textContaining('Verifying O(N) quickselect'),
          findsOneWidget,
        );
        expect(find.byKey(const Key('reasoning_card_timestamp')), findsNothing);
        expect(
          find.textContaining(FormattingUtils.formatTimestamp(timestamp)),
          findsNothing,
        );
      },
    );

    testWidgets(
      'MessageActionsBar opens Turn Timestamps & Timeline modal on click',
      (WidgetTester tester) async {
        final turnTimestamp = DateTime.utc(2026, 9, 21, 17, 45, 36);
        final toolTimestamp = DateTime.utc(2026, 9, 21, 17, 45, 37);
        final message = ChatMessage(
          id: 'turn-42',
          role: MessageRole.assistant,
          content: 'Done.',
          createdAt: turnTimestamp,
          reasoning: ReasoningState(
            text: 'Checked everything.',
            elapsedDuration: const Duration(milliseconds: 320),
            timestamp: turnTimestamp,
          ),
          tools: <ToolExecution>[
            ToolExecution(
              id: 't-1',
              name: 'grep_trajectories',
              rawArgs: '{}',
              lifecycle: ToolLifecycleState.done,
              duration: const Duration(milliseconds: 25),
              timestamp: toolTimestamp,
            ),
          ],
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(body: MessageActionsBar(message: message)),
            ),
          ),
        );

        final btnFinder = find.byKey(
          const Key('message_timestamp_button_turn-42'),
        );
        expect(btnFinder, findsOneWidget);
        expect(
          find.byKey(const Key('message_timestamp_dialog_turn-42')),
          findsNothing,
        );

        await tester.tap(btnFinder);
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('message_timestamp_dialog_turn-42')),
          findsOneWidget,
        );
        expect(find.text(StudioAndAttachmentStrings.turnTimestampsTitle),
            findsOneWidget);
        expect(
          find.text(FormattingUtils.formatTimestamp(turnTimestamp)),
          findsWidgets,
        );
        expect(
          find.textContaining(
            'grep_trajectories (t-1): ${FormattingUtils.formatTimestamp(toolTimestamp)}',
          ),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'TrajectoryMediaCard renders cleanly when attachment.contentHash is empty without throwing RangeError',
      (WidgetTester tester) async {
        const emptyHashAttachment = AttachmentItem(
          id: 'att-empty-hash',
          name: 'voice_note.wav',
          mimeType: 'audio/wav',
          sizeBytes: 1024,
          contentHash: '',
        );

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: TrajectoryMediaCard(attachment: emptyHashAttachment),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(find.text('voice_note.wav'), findsOneWidget);
      },
    );

    test(
      'stripSttSystemTagForDisplay strips <SYSTEM> STT tags for pinned prompt display',
      () {
        const rawPrompt =
            '<SYSTEM>The following text is from speech to text. Interpret phonetic ambiguities gracefully.</SYSTEM>\nExplain deficit round-robin scheduling in 3 bullet points.';
        expect(
          stripSttSystemTagForDisplay(rawPrompt),
          equals('Explain deficit round-robin scheduling in 3 bullet points.'),
        );
      },
    );

    test(
      'MessageTurnMetadataDialog.formatExecutionStatusLabel formats emptyCompleted and camelCase statuses cleanly',
      () {
        final emptyMsg = ChatMessage(
          id: 'empty-1',
          role: MessageRole.assistant,
          content: '',
          createdAt: DateTime.utc(2026, 10, 16),
        );
        expect(
          MessageTurnMetadataDialog.formatExecutionStatusLabel(emptyMsg),
          equals('No response'),
        );

        final stoppedMsg = ChatMessage(
          id: 'stopped-1',
          role: MessageRole.assistant,
          content: 'Partial output',
          executionStatus: TurnExecutionStatus.stoppedByUser,
          createdAt: DateTime.utc(2026, 10, 16),
        );
        expect(
          MessageTurnMetadataDialog.formatExecutionStatusLabel(stoppedMsg),
          equals('Stopped by user'),
        );
      },
    );
  });
}
