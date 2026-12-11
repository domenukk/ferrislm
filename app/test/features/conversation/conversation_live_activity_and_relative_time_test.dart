import 'dart:convert';

import 'package:ferrislm_app/src/core/constants/conversation_rail_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/frb_chat_event_adapter.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_turn_helpers.dart';
import 'package:ferrislm_app/src/features/conversation/models/conversation_item.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_rail.dart';
import 'package:ferrislm_app/src/features/conversation/providers/conversation_list_provider.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('FrbChatEventAdapter ConversationSummaryUpdated decoding', () {
    test('decodes enriched summaryJson and summaryPreview from wire JSON', () {
      final Map<String, dynamic> wireSummary = <String, dynamic>{
        'id': 'conv_wire_99',
        'title': 'Kernel Audit',
        'created_at': 1700000000,
        'updated_at': 1700000060,
        'last_activity_at_ms': 1700000060000,
        'message_count': 4,
        'active_branch': 'main',
        'preset': 'default',
        'last_message_preview': 'Dispatched 2 subagents',
        'last_message_ago': '1m ago',
        'live_status_label': 'Waiting for 2 subagents',
        'live_state': <String, dynamic>{
          'state': 'waiting',
          'reason': 'Waiting for 2 subagents',
          'subagents_running': 2,
        },
      };

      final TurnEvent event = FrbChatEventAdapter.decodeWireJson(
        jsonEncode(<String, dynamic>{
          'event_type': 'conversation_summary_updated',
          'text': 'Kernel Audit',
          'summary_preview': 'Dispatched 2 subagents',
          'arguments_json': jsonEncode(wireSummary),
        }),
      );

      expect(event, isA<ConversationSummaryUpdated>());
      final summaryEv = event as ConversationSummaryUpdated;
      expect(summaryEv.title, 'Kernel Audit');
      expect(summaryEv.summaryPreview, 'Dispatched 2 subagents');
      expect(summaryEv.summaryJson, isNotNull);
      expect(
        summaryEv.summaryJson!['live_status_label'],
        'Waiting for 2 subagents',
      );
      expect(summaryEv.summaryJson!['last_message_ago'], '1m ago');
    });

    test('gracefully handles malformed arguments_json without throwing', () {
      final TurnEvent event = FrbChatEventAdapter.decodeWireJson(
        jsonEncode(<String, dynamic>{
          'event_type': 'conversation_summary_updated',
          'text': 'Fallback Title',
          'summary_preview': 'Fallback preview',
          'arguments_json': '{not valid json',
        }),
      );

      expect(event, isA<ConversationSummaryUpdated>());
      final summaryEv = event as ConversationSummaryUpdated;
      expect(summaryEv.title, 'Fallback Title');
      expect(summaryEv.summaryPreview, 'Fallback preview');
      expect(summaryEv.summaryJson, isNull);
    });
  });

  group('ConversationItem relative time and live state parsing', () {
    test('formatRelativeTimeAgo covers all time buckets and Rust SSOT override',
        () {
      final DateTime refNow = DateTime.utc(2026, 10, 16, 12, 0, 0);

      ConversationItem itemAt(Duration age, {String? rustAgo}) {
        final DateTime ts = refNow.subtract(age);
        return ConversationItem(
          id: 'c_time',
          title: 'Time Test',
          createdAt: ts,
          updatedAt: ts,
          lastActivityAt: ts,
          messageCount: 1,
          activeBranch: 'main',
          preset: 'default',
          lastMessageAgo: rustAgo,
        );
      }

      // Rust SSOT string is preferred when `now` is omitted
      expect(
        itemAt(const Duration(hours: 5), rustAgo: '42s ago')
            .formatRelativeTimeAgo(),
        '42s ago',
      );

      // Explicit `now` evaluates all buckets deterministically
      expect(
        itemAt(const Duration(seconds: 5)).formatRelativeTimeAgo(now: refNow),
        'just now',
      );
      expect(
        itemAt(const Duration(seconds: 45)).formatRelativeTimeAgo(now: refNow),
        '45s ago',
      );
      expect(
        itemAt(const Duration(minutes: 5)).formatRelativeTimeAgo(now: refNow),
        '5m ago',
      );
      expect(
        itemAt(const Duration(hours: 3)).formatRelativeTimeAgo(now: refNow),
        '3h ago',
      );
      expect(
        itemAt(const Duration(hours: 30)).formatRelativeTimeAgo(now: refNow),
        'yesterday',
      );
      expect(
        itemAt(const Duration(days: 4)).formatRelativeTimeAgo(now: refNow),
        '4d ago',
      );
      expect(
        itemAt(const Duration(days: 14)).formatRelativeTimeAgo(now: refNow),
        '2w ago',
      );
      expect(
        itemAt(const Duration(days: 95)).formatRelativeTimeAgo(now: refNow),
        '3mo ago',
      );
      expect(
        itemAt(const Duration(days: 735)).formatRelativeTimeAgo(now: refNow),
        '2y ago',
      );
    });

    test('fromJson and statusSubtitle cover all live_state variants', () {
      ConversationItem parseLiveState(Map<String, dynamic> liveState) {
        return ConversationItem.fromJson(<String, dynamic>{
          'id': 'c_state',
          'title': 'State Test',
          'created_at': 1700000000,
          'updated_at': 1700000010,
          'last_activity_at_ms': 1700000010000,
          'message_count': 2,
          'active_branch': 'main',
          'preset': 'default',
          'live_state': liveState,
        });
      }

      final queuedPos = parseLiveState(<String, dynamic>{
        'state': 'queued',
        'position': 3,
      });
      expect(queuedPos.liveState, isA<ConversationQueuedState>());
      expect(queuedPos.liveState.statusSubtitle, 'Queued (#3)…');

      final inferring = parseLiveState(<String, dynamic>{
        'state': 'inferring',
        'phase': 'Generating',
        'tokens_generated': 42,
      });
      expect(inferring.liveState, isA<ConversationGeneratingState>());
      expect(inferring.liveState.statusSubtitle, 'Generating (42 tok)…');

      final runningTool = parseLiveState(<String, dynamic>{
        'state': 'running_tools',
        'active_tools': <String>['read_file'],
        'subagents_running': 0,
      });
      expect(runningTool.liveState, isA<ConversationRunningToolsState>());
      expect(runningTool.liveState.statusSubtitle, 'Running read_file…');

      final runningSubagents = parseLiveState(<String, dynamic>{
        'state': 'running_tools',
        'active_tools': <String>['spawn_subagent'],
        'subagents_running': 2,
      });
      expect(
        runningSubagents.liveState,
        isA<ConversationRunningSubagentsState>(),
      );
      expect(
        runningSubagents.liveState.statusSubtitle,
        'spawn_subagent · 2 subagents…',
      );

      final waiting = parseLiveState(<String, dynamic>{
        'state': 'waiting',
        'reason': '',
        'subagents_running': 2,
      });
      expect(waiting.liveState, isA<ConversationWaitingState>());
      expect(waiting.liveState.statusSubtitle, 'Waiting for 2 subagents…');

      final failed = parseLiveState(<String, dynamic>{
        'state': 'failed',
        'error_preview': 'Out of memory',
      });
      expect(failed.liveState, isA<ConversationFailedState>());
      expect(failed.liveState.statusSubtitle, 'Failed: Out of memory');
    });
  });

  group('ChatTurnHelpers approval, question, error, and persistence merge', () {
    test(
      'handles ApprovalRequested, ApprovalWithdrawn, UserQuestionRequested, and handleStreamError',
      () {
        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
        );
        addTearDown(container.dispose);

        final notifier = container.read(conversationListProvider.notifier);
        final DateTime now = DateTime.now();
        notifier.setConversationsForTest(<ConversationItem>[
          ConversationItem(
            id: 'conv_decisions',
            title: 'Decision Chat',
            createdAt: now,
            updatedAt: now,
            lastActivityAt: now,
            messageCount: 1,
            activeBranch: 'main',
            preset: 'default',
            lastMessagePreview: 'Run privileged script',
          ),
        ]);

        final probeProvider = Provider<Ref>((ref) => ref);
        final ref = container.read(probeProvider);

        void dispatch(TurnEvent ev) {
          ChatTurnHelpers.handleIncomingEvent(
            msgId: 'msg_1',
            event: ev,
            convId: 'conv_decisions',
            activeConversationId: 'conv_decisions',
            ref: ref,
            completedUsages: <String, TurnCompleted>{},
            applyStateUpdate: (_, __) {},
            onAppendStreamingDelta: (_, __, {String? convId}) {},
            onAppendReasoningDelta: (_, __, {String? convId}) {},
            onAppendToolCall: (_, ToolExecution __, {String? convId}) {},
            onStreamDone: (_, {String? convId}) {},
            onStreamError: (_, {String? convId}) {},
          );
        }

        ConversationItem currentItem() => container
            .read(conversationListProvider)
            .conversations
            .firstWhere((c) => c.id == 'conv_decisions');

        // 1. ToolApprovalRequested -> ConversationAwaitingDecisionState(toolApproval)
        dispatch(
          const ToolApprovalRequested(
            approvalId: 'app_1',
            toolName: 'bash',
            formattedArguments: '{"cmd":"rm -rf /tmp/x"}',
          ),
        );
        expect(
          currentItem().liveState,
          isA<ConversationAwaitingDecisionState>(),
        );
        expect(
          currentItem().effectiveLiveStatusSubtitle,
          equals('Approval: bash · rm -rf /tmp/x'),
        );

        // Verify file_write with large content extracts filename cleanly without raw JSON
        expect(
          ConversationLiveStateModel.summarizeToolApprovalPreview(
            'file_write',
            '{"path":"Kanban/RELEASE.md","content":"# Kanban Board\\nLine 2"}',
          ),
          equals('file_write · RELEASE.md'),
        );

        // 2. ApprovalWithdrawn -> resumes ConversationGeneratingState
        dispatch(const ApprovalWithdrawn(approvalId: 'app_1'));
        expect(currentItem().liveState, isA<ConversationGeneratingState>());

        // 3. UserQuestionRequested -> ConversationAwaitingDecisionState(askQuestion)
        dispatch(
          const UserQuestionRequested(
            questionId: 'q_1',
            question: 'Target architecture?',
            options: <String>['x86_64', 'aarch64'],
            allowFreeText: true,
          ),
        );
        expect(
          currentItem().liveState,
          isA<ConversationAwaitingDecisionState>(),
        );
        expect(
          currentItem().effectiveLiveStatusSubtitle,
          'Question: Target architecture?',
        );

        // 4. Stream error -> ConversationFailedState while preserving lastMessagePreview
        ChatTurnHelpers.handleStreamError(
          error: Exception('Backend connection reset'),
          convId: 'conv_decisions',
          activeConversationId: 'conv_decisions',
          ref: ref,
          onFinalizeActiveAssistant: ({
            required bool canContinue,
            TurnExecutionStatus executionStatus = TurnExecutionStatus.completed,
            String? failureReason,
            String? convId,
          }) {},
          applyStateUpdate: (_, __) {},
        );
        expect(currentItem().liveState, isA<ConversationFailedState>());
        expect(currentItem().lastMessagePreview, 'Run privileged script');

        // 5. Cancellation error -> ConversationIdleState
        ChatTurnHelpers.handleStreamError(
          error: Exception('Turn cancelled by user'),
          convId: 'conv_decisions',
          activeConversationId: 'conv_decisions',
          ref: ref,
          onFinalizeActiveAssistant: ({
            required bool canContinue,
            TurnExecutionStatus executionStatus = TurnExecutionStatus.completed,
            String? failureReason,
            String? convId,
          }) {},
          applyStateUpdate: (_, __) {},
        );
        expect(currentItem().liveState, isA<ConversationIdleState>());
      },
    );

    test(
      'ConversationPersistenceCoordinator.mergeOverviews preserves non-empty preview and clears idle liveStatusLabel',
      () {
        final DateTime t0 = DateTime.utc(2026, 10, 16, 10, 0);
        final DateTime t1 = DateTime.utc(2026, 10, 16, 10, 5);
        final existing = <ConversationItem>[
          ConversationItem(
            id: 'c_merge',
            title: 'Custom Title',
            createdAt: t0,
            updatedAt: t0,
            lastActivityAt: t0,
            messageCount: 2,
            activeBranch: 'main',
            preset: 'default',
            lastMessagePreview: 'Cached non-empty preview',
            lastMessageAgo: '5m ago',
            liveStatusLabel: 'Old running label',
            liveState: const ConversationIdleState(),
          ),
        ];
        final fresh = <ConversationItem>[
          ConversationItem(
            id: 'c_merge',
            title: 'New Conversation',
            createdAt: t0,
            updatedAt: t1,
            lastActivityAt: t1,
            messageCount: 3,
            activeBranch: 'main',
            preset: 'default',
            lastMessagePreview: '   ',
            lastMessageAgo: '',
            liveState: const ConversationIdleState(),
          ),
        ];

        final merged = ConversationPersistenceCoordinator.mergeOverviews(
          loaded: fresh,
          existing: existing,
        );
        expect(merged, hasLength(1));
        expect(merged.first.title, 'Custom Title');
        expect(merged.first.lastMessagePreview, 'Cached non-empty preview');
        expect(merged.first.lastMessageAgo, '5m ago');
        expect(merged.first.liveStatusLabel, isNull);
      },
    );
  });

  group('ConversationRail multi-conversation live animations & relative time',
      () {
    testWidgets(
      'renders simultaneous idle, generating, tools, subagents, waiting, and queued chats in ConversationRail',
      (WidgetTester tester) async {
        final DateTime now = DateTime.now();
        final items = <ConversationItem>[
          ConversationItem(
            id: 'c_gen',
            title: 'Generating Chat',
            createdAt: now,
            updatedAt: now,
            lastActivityAt: now,
            messageCount: 1,
            activeBranch: 'main',
            preset: 'default',
            lastMessagePreview: 'Explain RCU grace periods',
            lastMessageAgo: 'just now',
            liveState: const ConversationGeneratingState(
              phase: 'Generating',
              tokensGenerated: 32,
            ),
          ),
          ConversationItem(
            id: 'c_sub',
            title: 'Subagent Swarm Chat',
            createdAt: now,
            updatedAt: now,
            lastActivityAt: now,
            messageCount: 2,
            activeBranch: 'main',
            preset: 'default',
            lastMessagePreview: 'Audit all crates in workspace',
            lastMessageAgo: '15s ago',
            liveState: const ConversationRunningSubagentsState(
              activeSubagents: 3,
              activeRoleOrTool: 'spawn_subagent',
            ),
          ),
          ConversationItem(
            id: 'c_wait',
            title: 'Waiting Chat',
            createdAt: now,
            updatedAt: now,
            lastActivityAt: now,
            messageCount: 3,
            activeBranch: 'main',
            preset: 'default',
            lastMessagePreview: 'Synthesize verifier results',
            lastMessageAgo: '45s ago',
            liveState: const ConversationWaitingState(
              reason: 'Waiting for 3 subagents',
              subagentsRunning: 3,
            ),
          ),
          ConversationItem(
            id: 'c_idle',
            title: 'Completed Chat',
            createdAt: now,
            updatedAt: now,
            lastActivityAt: now,
            messageCount: 4,
            activeBranch: 'main',
            preset: 'default',
            lastMessagePreview: 'All tests passing.',
            lastMessageAgo: '5m ago',
            liveState: const ConversationIdleState(),
          ),
        ];

        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
        );
        addTearDown(container.dispose);
        await container
            .read(conversationListProvider.notifier)
            .loadConversations();
        container
            .read(conversationListProvider.notifier)
            .setConversationsForTest(items);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  width: 320,
                  height: 700,
                  child: ConversationRail(),
                ),
              ),
            ),
          ),
        );
        await tester.pump(const Duration(milliseconds: 150));

        // Every conversation shows its last message preview and relative time
        expect(find.text('Explain RCU grace periods'), findsOneWidget);
        expect(find.text('Audit all crates in workspace'), findsOneWidget);
        expect(find.text('Synthesize verifier results'), findsOneWidget);
        expect(find.text('All tests passing.'), findsOneWidget);
        expect(find.text('5m'), findsOneWidget);

        // Ongoing conversations show their live status badges and vector animations
        expect(find.text('Generating (32 tok)…'), findsOneWidget);
        expect(find.text('spawn_subagent · 3 subagents…'), findsOneWidget);
        expect(find.text('Waiting for 3 subagents…'), findsOneWidget);

        expect(
          find.byKey(
            Key(
              ConversationRailConstants.liveAnimationKindKey(
                'c_gen',
                ConversationRailConstants.animKindGenerating,
              ),
            ),
          ),
          findsOneWidget,
        );
        expect(
          find.byKey(
            Key(
              ConversationRailConstants.liveAnimationKindKey(
                'c_sub',
                ConversationRailConstants.animKindSubagents,
              ),
            ),
          ),
          findsOneWidget,
        );
        expect(
          find.byKey(
            Key(
              ConversationRailConstants.liveAnimationKindKey(
                'c_wait',
                ConversationRailConstants.animKindWaiting,
              ),
            ),
          ),
          findsOneWidget,
        );
        expect(
          find.byKey(Key(ConversationRailConstants.liveSpinnerKey('c_idle'))),
          findsNothing,
        );
      },
    );
  });
}
