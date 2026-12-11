import 'dart:convert';

import 'package:ferrislm_app/src/core/services/attachment_store_service.dart';
import 'package:ferrislm_app/src/core/services/frb_chat_event_adapter.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_state_reducer.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_turn_helpers.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/android_exit_info.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/nerd_stats_data.dart';
import 'package:ferrislm_app/src/features/project/domain/attach_file_to_chat.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('FrbChatEventAdapter.decodeWireJson 23-tag parity (L80.H.1)', () {
    test('decodes all 23 ChatEvent wire tags without throwing', () {
      final fixtures = <String, Map<String, dynamic>>{
        'turn_started': <String, dynamic>{
          'event_type': 'turn_started',
          'turn_id': 'turn_1',
          'message_id': 'msg_1',
        },
        'resumed': <String, dynamic>{
          'event_type': 'resumed',
          'turn_id': 'turn_1',
          'message_id': 'msg_1',
        },
        'queued': <String, dynamic>{'event_type': 'queued', 'position': 2},
        'delta': <String, dynamic>{'event_type': 'delta', 'text': 'Hello'},
        'assistant_delta': <String, dynamic>{
          'event_type': 'assistant_delta',
          'turn_id': 'turn_1',
          'text': ' world',
        },
        'reasoning': <String, dynamic>{
          'event_type': 'reasoning',
          'text': 'step 1',
        },
        'thinking_delta': <String, dynamic>{
          'event_type': 'thinking_delta',
          'turn_id': 'turn_1',
          'text': 'step 2',
        },
        'turn_committed': <String, dynamic>{
          'event_type': 'turn_committed',
          'turn_id': 'turn_1',
        },
        'tool_call': <String, dynamic>{
          'event_type': 'tool_call',
          'call_id': 'call_1',
          'tool_name': 'shell',
          'arguments_json': '{"command":"ls"}',
        },
        'approval_request': <String, dynamic>{
          'event_type': 'approval_request',
          'call_id': 'apr_1',
          'tool_name': 'shell',
          'arguments_json': '{"command":"rm"}',
        },
        'approval_withdrawn': <String, dynamic>{
          'event_type': 'approval_withdrawn',
          'call_id': 'apr_1',
          'text': 'approval_withdrawn',
        },
        'user_question_requested': <String, dynamic>{
          'event_type': 'user_question_requested',
          'call_id': 'q_1',
          'tool_name': 'ask_question',
          'text': 'Which target should we build?',
          'options': <String>['android', 'ios'],
        },
        'tool_result': <String, dynamic>{
          'event_type': 'tool_result',
          'call_id': 'call_1',
          'succeeded': true,
          'text': 'ok',
          'duration_ms': 42,
        },
        'context_compacted': <String, dynamic>{
          'event_type': 'context_compacted',
          'removed_messages': 4,
          'before_tokens': 4096,
          'after_tokens': 1024,
          'evicted_turns': 2,
          'preserved_bookmarks_count': 1,
          'preserved_user_prompts_count': 2,
          'summary_preview': 'Compacted 2 turns',
        },
        'stats': <String, dynamic>{
          'event_type': 'stats',
          'tokens_per_second': 32.5,
          'ttft_ms': 120.0,
          'inter_token_latency_ms': 30.7,
        },
        'inference_telemetry': <String, dynamic>{
          'event_type': 'inference_telemetry',
          'tokens_per_second': 38.0,
          'ttft_ms': 95.0,
          'inter_token_latency_ms': 26.3,
          'prompt_tokens': 512,
        },
        'title': <String, dynamic>{
          'event_type': 'title',
          'text': 'Rust FFI Parity',
        },
        'done': <String, dynamic>{
          'event_type': 'done',
          'prompt_tokens': 512,
          'completion_tokens': 128,
          'tokens_per_second': 35.2,
          'ttft_ms': 100.0,
          'tool_calls_count': 1,
        },
        'error': <String, dynamic>{
          'event_type': 'error',
          'text': 'backend error',
        },
        'conflict_resolution_required': <String, dynamic>{
          'event_type': 'conflict_resolution_required',
          'text': 'conflict: src/lib.rs',
          'conflicted_paths': <String>['src/lib.rs'],
        },
        'event_loss': <String, dynamic>{
          'event_type': 'event_loss',
          'dropped_events': 3,
          'since_seq': 19,
        },
        'tool_stream': <String, dynamic>{
          'event_type': 'tool_stream',
          'call_id': 'call_1',
          'since_seq': 7,
          'text': 'Compiling flm-agent v0.1.0',
        },
        'btw_stream_delta': <String, dynamic>{
          'event_type': 'btw_stream_delta',
          'since_seq': 2,
          'text': 'ephemeral answer',
        },
        'operation_progress': <String, dynamic>{
          'event_type': 'operation_progress',
          'tool_name': 'model_mount',
          'since_seq': 3,
          'duration_ms': 5,
          'succeeded': true,
          'text': 'loading_weights',
        },
      };

      expect(fixtures.length, 24);

      expect(
        FrbChatEventAdapter.decodeWireJson(
          jsonEncode(fixtures['turn_started']),
        ),
        isA<TurnStarted>()
            .having((e) => e.turnId, 'turnId', 'turn_1')
            .having((e) => e.messageId, 'messageId', 'msg_1'),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(jsonEncode(fixtures['resumed'])),
        isA<TurnResumed>()
            .having((e) => e.turnId, 'turnId', 'turn_1')
            .having((e) => e.messageId, 'messageId', 'msg_1'),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(jsonEncode(fixtures['queued'])),
        isA<TurnQueued>().having((e) => e.position, 'position', 2),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(jsonEncode(fixtures['delta'])),
        isA<TextDelta>().having((e) => e.text, 'text', 'Hello'),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(
          jsonEncode(fixtures['assistant_delta']),
        ),
        isA<TextDelta>().having((e) => e.text, 'text', ' world'),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(jsonEncode(fixtures['reasoning'])),
        isA<ReasoningDelta>().having((e) => e.text, 'text', 'step 1'),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(
          jsonEncode(fixtures['thinking_delta']),
        ),
        isA<ReasoningDelta>().having((e) => e.text, 'text', 'step 2'),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(
          jsonEncode(fixtures['turn_committed']),
        ),
        isA<TurnCommitted>().having((e) => e.turnId, 'turnId', 'turn_1'),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(jsonEncode(fixtures['tool_call'])),
        isA<ToolCallStarted>()
            .having((e) => e.callId, 'callId', 'call_1')
            .having((e) => e.toolName, 'toolName', 'shell'),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(
          jsonEncode(fixtures['approval_request']),
        ),
        isA<ToolApprovalRequested>().having(
          (e) => e.approvalId,
          'approvalId',
          'apr_1',
        ),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(
          jsonEncode(fixtures['approval_withdrawn']),
        ),
        isA<ApprovalWithdrawn>().having(
          (e) => e.approvalId,
          'approvalId',
          'apr_1',
        ),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(
          jsonEncode(fixtures['user_question_requested']),
        ),
        isA<UserQuestionRequested>()
            .having((e) => e.questionId, 'questionId', 'q_1')
            .having(
              (e) => e.question,
              'question',
              'Which target should we build?',
            )
            .having((e) => e.options, 'options', <String>['android', 'ios']),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(jsonEncode(fixtures['tool_result'])),
        isA<ToolCallCompleted>()
            .having((e) => e.callId, 'callId', 'call_1')
            .having((e) => e.succeeded, 'succeeded', isTrue),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(
          jsonEncode(fixtures['context_compacted']),
        ),
        isA<ContextCompacted>().having(
          (e) => e.removedMessages,
          'removedMessages',
          4,
        ),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(jsonEncode(fixtures['stats'])),
        isA<TurnStatsSampled>().having(
          (e) => e.tokensPerSecond,
          'tokensPerSecond',
          32.5,
        ),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(
          jsonEncode(fixtures['inference_telemetry']),
        ),
        isA<InferenceTelemetry>()
            .having((e) => e.tokensPerSecond, 'tokensPerSecond', 38.0)
            .having((e) => e.promptTokens, 'promptTokens', 512),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(jsonEncode(fixtures['title'])),
        isA<TitleGenerated>().having(
          (e) => e.title,
          'title',
          'Rust FFI Parity',
        ),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(jsonEncode(fixtures['done'])),
        isA<TurnCompleted>().having(
          (e) => e.completionTokens,
          'completionTokens',
          128,
        ),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(jsonEncode(fixtures['error'])),
        isA<TurnFailed>().having((e) => e.message, 'message', 'backend error'),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(
          jsonEncode(fixtures['conflict_resolution_required']),
        ),
        isA<ConflictResolutionRequired>()
            .having((e) => e.summary, 'summary', 'conflict: src/lib.rs')
            .having((e) => e.conflictedPaths, 'conflictedPaths', <String>[
          'src/lib.rs',
        ]),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(jsonEncode(fixtures['event_loss'])),
        isA<EventLoss>()
            .having((e) => e.droppedEvents, 'droppedEvents', 3)
            .having((e) => e.sinceSeq, 'sinceSeq', 19),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(jsonEncode(fixtures['tool_stream'])),
        isA<ToolStreamChunk>()
            .having((e) => e.callId, 'callId', 'call_1')
            .having((e) => e.seq, 'seq', 7)
            .having((e) => e.text, 'text', 'Compiling flm-agent v0.1.0'),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(
          jsonEncode(fixtures['btw_stream_delta']),
        ),
        isA<BtwStreamDelta>()
            .having((e) => e.seq, 'seq', 2)
            .having((e) => e.text, 'text', 'ephemeral answer'),
      );
      expect(
        FrbChatEventAdapter.decodeWireJson(
          jsonEncode(fixtures['operation_progress']),
        ),
        isA<TurnOperationProgress>()
            .having((e) => e.operation, 'operation', 'model_mount')
            .having((e) => e.done, 'done', 3)
            .having((e) => e.total, 'total', 5)
            .having((e) => e.succeeded, 'succeeded', isTrue)
            .having((e) => e.stage, 'stage', 'loading_weights'),
      );
    });

    test(
      'decodes terminal block, conversation summary, attention alert, and ensemble wire tags without returning TurnFailed',
      () {
        final secondaryFixtures = <String, Map<String, dynamic>>{
          'terminal_block_started': <String, dynamic>{
            'event_type': 'terminal_block_started',
            'block_id': 11,
            'origin': 'AgentShell',
            'command': 'cargo test',
            'cwd': '/workspace',
          },
          'terminal_output_delta': <String, dynamic>{
            'event_type': 'terminal_output_delta',
            'block_id': 11,
            'seq': 1,
            'text': 'running 1 test\n',
            'is_stderr': false,
          },
          'terminal_block_finished': <String, dynamic>{
            'event_type': 'terminal_block_finished',
            'block_id': 11,
            'status': 'Succeeded',
            'duration_ms': 125,
          },
          'conversation_summary_updated': <String, dynamic>{
            'event_type': 'conversation_summary_updated',
            'text': 'Updated Chat Title',
          },
          'attention_alert': <String, dynamic>{
            'event_type': 'attention_alert',
            'text': 'Subagent completed task',
          },
          'ensemble_turn_created': <String, dynamic>{
            'event_type': 'ensemble_turn_created',
            'turn_id': 'turn_ens_1',
            'message_id': 'msg_base_1',
            'position': 3,
          },
          'ensemble_branch_updated': <String, dynamic>{
            'event_type': 'ensemble_branch_updated',
            'turn_id': 'turn_ens_1',
            'call_id': 'branch_2',
            'tokens_per_second': 44.5,
            'summary': '44.5 tok/s',
          },
          'ensemble_turn_resolved': <String, dynamic>{
            'event_type': 'ensemble_turn_resolved',
            'turn_id': 'turn_ens_1',
            'text': 'winner_selected',
          },
        };

        var chatState = const ChatState(conversationId: 'conv_1');
        var streamErrorCalled = false;

        for (final entry in secondaryFixtures.entries) {
          final decoded = FrbChatEventAdapter.decodeWireJson(
            jsonEncode(entry.value),
          );
          expect(
            decoded,
            isNot(isA<TurnFailed>()),
            reason: 'Wire event "${entry.key}" must not decode to TurnFailed',
          );
          ChatTurnHelpers.handleIncomingEvent(
            msgId: 'msg_1',
            event: decoded,
            convId: 'conv_1',
            activeConversationId: 'conv_1',
            ref: null,
            completedUsages: <String, TurnCompleted>{},
            applyStateUpdate: (_, fn) {
              chatState = fn(chatState);
            },
            onAppendStreamingDelta: (_, __, {convId}) {},
            onAppendReasoningDelta: (_, __, {convId}) {},
            onAppendToolCall: (_, __, {convId}) {},
            onStreamDone: (_, {convId}) {},
            onStreamError: (_, {convId}) {
              streamErrorCalled = true;
            },
          );
        }

        expect(streamErrorCalled, isFalse);
        expect(chatState.conversationTitle, 'Updated Chat Title');
      },
    );

    test(
      'ChatStateReducer appends ToolStreamChunk lines into tool liveTail',
      () {
        final initial = ChatState(
          messages: <ChatMessage>[
            ChatMessage(
              id: 'msg_1',
              role: MessageRole.assistant,
              content: '',
              createdAt: DateTime.fromMillisecondsSinceEpoch(0),
              tools: const <ToolExecution>[
                ToolExecution(
                  id: 'call_1',
                  name: 'shell',
                  rawArgs: '{}',
                  lifecycle: ToolLifecycleState.running,
                ),
              ],
            ),
          ],
        );

        final updated = initial
            .appendToolStreamChunk('msg_1', toolId: 'call_1', text: 'line 1')
            .appendToolStreamChunk(
              'msg_1',
              toolId: 'call_1',
              text: 'err 1',
              isStderr: true,
            );

        final tool = updated.messages.first.tools.first;
        expect(tool.streamLines.length, 2);
        expect(tool.liveTail.first.text, 'line 1');
        expect(tool.liveTail.first.isStderr, isFalse);
        expect(tool.liveTail.last.text, 'err 1');
        expect(tool.liveTail.last.isStderr, isTrue);
      },
    );

    test(
        'computeWorkspaceFileSha256 and AttachmentStoreService reject mock hashes and fallback bytes (L80.H.4, L80.H.6)',
        () {
      const fileItem = ProjectFileItem(
        path: 'src/main.rs',
        name: 'main.rs',
        isDirectory: false,
        sizeBytes: 14,
        modifiedAtMs: 1000,
        isModifiedByAi: false,
        content: 'fn main() {}\n',
      );
      final digest = computeWorkspaceFileSha256(fileItem);
      expect(digest.length, 64);
      expect(RegExp(r'^[0-9a-f]{64}$').hasMatch(digest), isTrue);

      const missingAttachment = AttachmentItem(
        id: 'att_missing_999_truly_nonexistent',
        name: 'missing.txt',
        mimeType: 'text/plain',
        sizeBytes: 12,
        contentHash:
            'ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff',
      );
      expect(
        AttachmentStoreService.instance.tryGetBytesFor(missingAttachment),
        isNull,
      );
      expect(
        () => AttachmentStoreService.instance.getBytesFor(missingAttachment),
        throwsA(isA<MissingAttachmentException>()),
      );

      final initialStats = NerdStatsData.initial();
      expect(initialStats.slotPoolTargetBytes, 536870912);
      final policy = MemoryBudgetClampPolicy.fromExitRecord(
        defaultContextBudget: 8192,
        defaultSlotPoolTargetBytes: 268435456,
      );
      expect(policy.clampedSlotPoolTargetBytes, 268435456);
    });
  });
}
