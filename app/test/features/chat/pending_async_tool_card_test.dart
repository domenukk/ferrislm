import 'dart:convert';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/frb_chat_event_adapter.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_state_reducer.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/features/tool/presentation/tool_card.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('L81.G — PendingAsync ToolCard & FFI Event Parity', () {
    testWidgets(
      'ToolCard renders dedicated PendingAsync badge with asyncTaskId handle',
      (WidgetTester tester) async {
        const tool = ToolExecution(
          id: 'call_async_1',
          name: 'shell_exec',
          rawArgs: '{"command":"cargo test --workspace"}',
          lifecycle: ToolLifecycleState.pendingAsync,
          asyncTaskId: 'task_0042',
          resultPreview:
              '{"status":"PendingAsync","outcome":"PendingAsync","task_id":"task_0042"}',
        );

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(body: ToolCard(tool: tool)),
          ),
        );

        expect(
          find.byKey(const Key('tool_card_pending_async_badge_call_async_1')),
          findsOneWidget,
        );
        expect(
          find.text('${StringConstants.toolStatusPendingAsync} · task_0042'),
          findsOneWidget,
        );
        expect(find.byIcon(Icons.schedule_send_rounded), findsOneWidget);
        expect(tool.isPendingAsync, isTrue);
        expect(tool.lifecycle.isInFlight, isTrue);
        expect(tool.isError, isFalse);
      },
    );

    test(
        'FrbChatEventAdapter decodes PendingAsync tool_result and async_tool_completed without marking turn failed',
        () {
      final pendingWireJson = jsonEncode(<String, dynamic>{
        'event_type': 'tool_result',
        'call_id': 'call_slow_indexer',
        'succeeded': true,
        'pending_async': true,
        'async_task_id': 'task_0007',
        'text': jsonEncode(<String, dynamic>{
          'status': 'PendingAsync',
          'outcome': 'PendingAsync',
          'task_id': 'task_0007',
          'tool_name': 'slow_indexer',
        }),
        'duration_ms': 2500,
      });

      final TurnEvent pendingEvent = FrbChatEventAdapter.decodeWireJson(
        pendingWireJson,
      );
      expect(pendingEvent, isA<ToolCallCompleted>());
      final completed = pendingEvent as ToolCallCompleted;
      expect(completed.isPendingAsync, isTrue);
      expect(completed.asyncTaskId, equals('task_0007'));
      expect(completed.succeeded, isTrue);

      // Even if the background task later completes with is_error=true, FFI emits
      // `async_tool_completed` (not `TurnFailed`), preserving the active turn state.
      final asyncDoneWireJson = jsonEncode(<String, dynamic>{
        'event_type': 'async_tool_completed',
        'call_id': 'task_0007',
        'async_task_id': 'task_0007',
        'tool_name': 'slow_indexer',
        'succeeded': true,
        'pending_async': false,
        'text': 'Indexed 1,420 files in background.',
      });

      final TurnEvent inboxEvent = FrbChatEventAdapter.decodeWireJson(
        asyncDoneWireJson,
      );
      expect(inboxEvent, isNot(isA<TurnFailed>()));
      expect(inboxEvent, isA<AsyncToolCompleted>());
      final asyncDone = inboxEvent as AsyncToolCompleted;
      expect(asyncDone.taskId, equals('task_0007'));
      expect(asyncDone.toolName, equals('slow_indexer'));
      expect(asyncDone.succeeded, isTrue);
      expect(asyncDone.outputText, contains('Indexed 1,420 files'));
    });

    test(
        'ChatState reducer transitions tool from running -> pendingAsync -> done via AsyncToolCompleted without failing turn',
        () {
      final initialMsg = ChatMessage(
        id: 'msg_asst_1',
        role: MessageRole.assistant,
        content: 'Running background indexer...',
        createdAt: DateTime.utc(2026, 9, 21),
        isStreaming: true,
        tools: const <ToolExecution>[
          ToolExecution(
            id: 'call_idx_1',
            name: 'slow_indexer',
            rawArgs: '{"path":"/workspace"}',
            lifecycle: ToolLifecycleState.running,
          ),
        ],
      );

      final initialState = ChatState(
        conversationId: 'conv_1',
        messages: <ChatMessage>[initialMsg],
        isStreaming: true,
        activeTurnId: 'turn_1',
      );

      final promotedState = initialState.completeTool(
        'msg_asst_1',
        toolId: 'call_idx_1',
        succeeded: true,
        preview:
            '{"status":"PendingAsync","outcome":"PendingAsync","task_id":"task_0099"}',
        duration: const Duration(milliseconds: 2500),
        isPendingAsync: true,
        asyncTaskId: 'task_0099',
      );

      final promotedTool = promotedState.messages.first.tools.first;
      expect(promotedTool.lifecycle, equals(ToolLifecycleState.pendingAsync));
      expect(promotedTool.asyncTaskId, equals('task_0099'));
      expect(promotedTool.isError, isFalse);
      expect(promotedState.isStreaming, isTrue);
      expect(promotedState.errorMessage, isNull);

      final resolvedState = promotedState.applyAsyncToolCompleted(
        taskId: 'task_0099',
        callId: 'call_idx_1',
        toolName: 'slow_indexer',
        succeeded: true,
        outputText: 'Index build complete.',
      );

      final resolvedTool = resolvedState.messages.first.tools.first;
      expect(resolvedTool.lifecycle, equals(ToolLifecycleState.done));
      expect(resolvedTool.resultPreview, equals('Index build complete.'));
      expect(resolvedTool.isError, isFalse);
      expect(resolvedState.isStreaming, isTrue);
      expect(resolvedState.errorMessage, isNull);
    });
  });
}
