import 'package:ferrislm_app/src/core/constants/conversation_rail_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_control_and_handoff_ffi_bridge.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_decision_queue.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_turn_helpers.dart';
import 'package:ferrislm_app/src/features/conversation/models/conversation_item.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_details_dialog.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_list_item.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_rail.dart';
import 'package:ferrislm_app/src/features/conversation/providers/conversation_list_provider.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('Conversation Item Metrics, Unread Dots & Question Badges', () {
    test(
        'ConversationItem.fromJson parses full Rust overview payload and metrics',
        () {
      final json = <String, dynamic>{
        'id': 'conv_123',
        'title': 'Test Trajectory',
        'created_at': 1700000000,
        'updated_at': 1700000100,
        'last_activity_at_ms': 1700000100000,
        'message_count': 12,
        'active_branch': 'feature_re',
        'preset': 'cyber_security',
        'is_pinned': true,
        'is_archived': false,
        'unread_turn_count': 2,
        'last_read_at_ms': 1700000050000,
        'last_read_message_id': 'msg_turn_10',
        'total_prompt_tokens': 1500,
        'total_completion_tokens': 600,
        'tokens_per_second': 48,
        'ttft_ms': 120,
        'last_message_preview': 'Decompilation complete.',
        'unread_badge': 'completed_unread',
        'live_state': <String, dynamic>{
          'state': 'awaiting_decision',
          'decision': <String, dynamic>{
            'kind': 'user_question',
            'prompt': 'Which function should be targeted next?',
          },
        },
      };

      final item = ConversationItem.fromJson(json);

      expect(item.id, 'conv_123');
      expect(item.title, 'Test Trajectory');
      expect(item.isPinned, isTrue);
      expect(item.isArchived, isFalse);
      expect(item.unreadTurnCount, 2);
      expect(item.hasUnreadIndicator, isTrue);
      expect(item.lastReadMessageId, 'msg_turn_10');
      expect(item.totalPromptTokens, 1500);
      expect(item.totalCompletionTokens, 600);
      expect(item.totalTokens, 2100);
      expect(item.tokensPerSecond, 48);
      expect(item.ttftMs, 120);
      expect(item.liveState.isAwaitingDecision, isTrue);
      if (item.liveState
          case ConversationAwaitingDecisionState(
            :final kind,
            :final promptPreview
          )) {
        expect(kind, PendingDecisionKindModel.askQuestion);
        expect(promptPreview, 'Which function should be targeted next?');
      } else {
        fail('Expected ConversationAwaitingDecisionState');
      }
    });

    testWidgets(
        'ConversationListItem renders Question badge and unread dot indicator',
        (
      WidgetTester tester,
    ) async {
      final base = DateTime(2026, 10, 1, 12, 0);
      final item = ConversationItem(
        id: 'conv_q',
        title: 'Reverse Engineering Session',
        createdAt: base,
        updatedAt: base,
        messageCount: 5,
        activeBranch: 'main',
        preset: 'default',
        unreadTurnCount: 3,
        unreadBadge: UnreadBadgeKindModel.completedUnread,
        liveState: const ConversationAwaitingDecisionState(
          kind: PendingDecisionKindModel.askQuestion,
          promptPreview: 'Approve decompilation filter?',
        ),
      );

      bool toggledRead = false;
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ConversationListItem(
              conversation: item,
              isSelected: false,
              onSelect: () {},
              onTogglePin: () {},
              onToggleArchive: () {},
              onToggleRead: () {
                toggledRead = true;
              },
              onRename: () {},
              onExport: () {},
              onDelete: () {},
            ),
          ),
        ),
      );

      // Verify question badge exists
      expect(find.byKey(const Key('conversation_decision_badge_conv_q')),
          findsOneWidget);
      expect(find.text('Question'), findsOneWidget);

      // Verify decision icon is rendered in leading
      expect(find.byKey(const Key('conversation_decision_icon_conv_q')),
          findsOneWidget);

      // Unhovered mobile/compact rows omit cramped inline quick-action buttons
      expect(
          find.byKey(const Key('conversation_quick_pin_conv_q')), findsNothing);
      expect(find.byKey(const Key('conversation_quick_archive_conv_q')),
          findsNothing);

      // Open context menu and verify "Mark as read" is shown for unread item
      await tester.tap(
          find.byKey(const Key('conversation_context_menu_button_conv_q')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('conversation_menu_toggle_read_conv_q')),
          findsOneWidget);
      expect(find.text('Mark as read'), findsOneWidget);
      await tester
          .tap(find.byKey(const Key('conversation_menu_toggle_read_conv_q')));
      await tester.pumpAndSettle();
      expect(toggledRead, isTrue);
    });

    testWidgets(
        'ConversationDetailsDialog renders deep tokens, perf, and subagents', (
      WidgetTester tester,
    ) async {
      TurnControlAndHandoffFfiBridge.instance.bindRustFfi(
        TurnControlAndHandoffBindings(
          pauseTurn: (_) async {},
          inspectPausedTool: (_) async => null,
          stepTurn: (_, __) async {},
          rejectPausedTool: (_, __) async {},
          steerTurn: (_, __, ___) async {},
          cancelToolCall: (_, __) async {},
          steerRun: (_, __) async {},
          grantRunBudget: (_, __) async {},
          setConversationPinned: (_, __) async {},
          exportConversationHandoff: (_) async => '{}',
          importConversationHandoff: (_) async => 'conv_1',
          handleComposerKeyEvent: (_, __) async => '{}',
          dispatchKeyAction: (_) async => '{}',
          getConversationDetails: (String id) async => <String, dynamic>{
            'id': id,
            'title': 'Binary Triage Analysis',
            'preset': 're_suite',
            'active_branch': 'arm64',
            'message_count': 18,
            'total_prompt_tokens': 3200,
            'total_completion_tokens': 1450,
            'tokens_per_second': 62,
            'ttft_ms': 85,
            'total_duration_ms': 12400.0,
            'total_tool_calls': 8,
            'last_read_message_id': 'msg_arm_08',
            'unread_turn_count': 0,
            'subagents': <Map<String, dynamic>>[
              <String, dynamic>{
                'run_id': 'run_cfg_1',
                'role': 'CFG Explorer',
                'model': 'edge0-35b',
                'status': 'completed',
                'tokens_generated': 980,
              },
              <String, dynamic>{
                'run_id': 'run_cfg_2',
                'role': 'CFG Explorer',
                'model': 'edge0-35b',
                'status': 'completed',
                'tokens_generated': 310,
              },
              <String, dynamic>{
                'run_id': 'run_pcode_1',
                'role': 'P-Code Decompiler',
                'model': 'edge0-35b',
                'status': 'active',
                'tokens_generated': 470,
              },
            ],
          },
        ),
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Builder(
              builder: (context) => ElevatedButton(
                onPressed: () => ConversationDetailsDialog.show(
                    context, 'conv_details_test'),
                child: const Text('Open Details'),
              ),
            ),
          ),
        ),
      );

      await tester.tap(find.text('Open Details'));
      await tester.pumpAndSettle();

      // Verify distinct keys for header close icon vs footer Close button
      expect(
        find.byKey(const Key('conversation_details_header_close_button')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('conversation_details_close_button')),
        findsOneWidget,
      );

      // Check title and metrics
      expect(find.text('Chat Details'), findsOneWidget);
      expect(find.text('Binary Triage Analysis'), findsOneWidget);
      expect(find.text('Preset: re_suite'), findsOneWidget);
      expect(find.text('Branch: arm64'), findsOneWidget);
      expect(find.text('3200 tok'), findsOneWidget);
      expect(find.text('1450 tok'), findsOneWidget);
      expect(find.text('4650 tok'), findsOneWidget); // 3200 + 1450
      expect(find.text('62 tok/s'), findsOneWidget);
      expect(find.text('85 ms'), findsOneWidget);
      expect(find.text('msg_arm_08'), findsOneWidget);

      // Check subagents (including duplicate roles with unique keys)
      expect(find.text('CFG Explorer'), findsNWidgets(2));
      expect(find.text('P-Code Decompiler'), findsOneWidget);
      expect(find.text('980 tok'), findsOneWidget);
      expect(find.text('310 tok'), findsOneWidget);
      expect(find.text('470 tok'), findsOneWidget);
      expect(
        find.byKey(const Key('details_subagent_cfg_explorer')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('details_subagent_cfg_explorer_run_cfg_2')),
        findsOneWidget,
      );

      // Close dialog
      await tester.tap(find.text('Close'));
      await tester.pumpAndSettle();

      expect(find.text('Chat Details'), findsNothing);
    });

    testWidgets(
      'ConversationDetailsDialog falls back cleanly without developer jargon when FFI is uninitialized',
      (WidgetTester tester) async {
        TurnControlAndHandoffFfiBridge.instance.bindRustFfi(
          TurnControlAndHandoffBindings(
            pauseTurn: (_) async {},
            inspectPausedTool: (_) async => null,
            stepTurn: (_, __) async {},
            rejectPausedTool: (_, __) async {},
            steerTurn: (_, __, ___) async {},
            cancelToolCall: (_, __) async {},
            steerRun: (_, __) async {},
            grantRunBudget: (_, __) async {},
            setConversationPinned: (_, __) async {},
            exportConversationHandoff: (_) async => '{}',
            importConversationHandoff: (_) async => 'conv_1',
            handleComposerKeyEvent: (_, __) async => '{}',
            dispatchKeyAction: (_) async => '{}',
            getConversationDetails: (_) async => throw StateError(
              'flutter_rust_bridge has not been initialized. Did you forget to call await RustLib.init();?',
            ),
          ),
        );

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: ConversationDetailsDialog(
                conversationId: 'conv_uninit_test',
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('Conversation Details'), findsOneWidget);
        expect(
          find.textContaining('flutter_rust_bridge has not been initialized'),
          findsNothing,
        );
      },
    );

    test(
        'ConversationListNotifier pin/unpin, archive/unarchive, read/unread toggle, and authoritative overview refresh',
        () async {
      final rustOverviewStore = <String, Map<String, dynamic>>{
        'conv_a': <String, dynamic>{
          'id': 'conv_a',
          'title': 'Kernel Audit',
          'created_at': 1700000000,
          'updated_at': 1700000200,
          'last_activity_at_ms': 1700000200000,
          'message_count': 4,
          'active_branch': 'main',
          'preset': 'default',
          'is_pinned': false,
          'is_archived': false,
          'unread_turn_count': 0,
          'last_read_at_ms': 1700000100000,
          'last_read_message_id': 'msg_a_2',
          'total_prompt_tokens': 512,
          'total_completion_tokens': 256,
          'tokens_per_second': 42,
          'ttft_ms': 95,
          'unread_badge': 'none',
          'live_state': <String, dynamic>{'state': 'idle'},
        },
        'conv_b': <String, dynamic>{
          'id': 'conv_b',
          'title': 'Fuzzing Campaign',
          'created_at': 1700000000,
          'updated_at': 1700000150,
          'last_activity_at_ms': 1700000150000,
          'message_count': 8,
          'active_branch': 'main',
          'preset': 'default',
          'is_pinned': false,
          'is_archived': false,
          'unread_turn_count': 1,
          'last_read_at_ms': 1700000050000,
          'last_read_message_id': 'msg_b_4',
          'total_prompt_tokens': 1024,
          'total_completion_tokens': 512,
          'tokens_per_second': 50,
          'ttft_ms': 80,
          'unread_badge': 'completed_unread',
          'live_state': <String, dynamic>{'state': 'idle'},
        },
      };

      TurnControlAndHandoffFfiBridge.instance.bindRustFfi(
        TurnControlAndHandoffBindings(
          pauseTurn: (_) async {},
          inspectPausedTool: (_) async => null,
          stepTurn: (_, __) async {},
          rejectPausedTool: (_, __) async {},
          steerTurn: (_, __, ___) async {},
          cancelToolCall: (_, __) async {},
          steerRun: (_, __) async {},
          grantRunBudget: (_, __) async {},
          setConversationPinned: (String id, bool pinned) async {
            final entry = rustOverviewStore[id];
            if (entry != null) {
              entry['is_pinned'] = pinned;
              if (pinned) entry['is_archived'] = false;
            }
          },
          setConversationArchived: (String id, bool archived) async {
            final entry = rustOverviewStore[id];
            if (entry != null) {
              entry['is_archived'] = archived;
              if (archived) entry['is_pinned'] = false;
            }
          },
          markConversationUnread: (String id) async {
            final entry = rustOverviewStore[id];
            if (entry != null) {
              entry['unread_turn_count'] = 1;
              entry['unread_badge'] = 'completed_unread';
            }
          },
          markConversationReadAt: (String id, {String? messageId}) async {
            final entry = rustOverviewStore[id];
            if (entry != null) {
              entry['unread_turn_count'] = 0;
              entry['unread_badge'] = 'none';
              if (messageId != null) {
                entry['last_read_message_id'] = messageId;
              }
            }
          },
          renameConversation: (String id, String title) async {
            final entry = rustOverviewStore[id];
            if (entry != null) {
              entry['title'] = title;
            }
          },
          listOverviewConversations: ({bool includeArchived = false}) async {
            return rustOverviewStore.values
                .where((e) =>
                    includeArchived || (e['is_archived'] as bool) == false)
                .map((e) => Map<String, dynamic>.from(e))
                .toList();
          },
          exportConversationHandoff: (_) async => '{}',
          importConversationHandoff: (_) async => 'conv_a',
          handleComposerKeyEvent: (_, __) async => '{}',
          dispatchKeyAction: (_) async => '{}',
        ),
      );

      final backend = MockBackendService();
      final notifier = ConversationListNotifier(backend);
      await notifier.loadConversations();

      expect(notifier.state.conversations.length, 2);
      final convA0 =
          notifier.state.conversations.firstWhere((c) => c.id == 'conv_a');
      expect(convA0.totalTokens, 768);
      expect(convA0.tokensPerSecond, 42);
      expect(convA0.ttftMs, 95);
      expect(convA0.lastReadMessageId, 'msg_a_2');

      // 1. Pin conv_a -> Unpin conv_a -> Refresh from Rust overview must NOT re-pin
      notifier.togglePin('conv_a');
      await Future<void>.delayed(Duration.zero);
      expect(
        notifier.state.conversations
            .firstWhere((c) => c.id == 'conv_a')
            .isPinned,
        isTrue,
      );
      notifier.togglePin('conv_a');
      await Future<void>.delayed(Duration.zero);
      await notifier.loadConversations();
      expect(
        notifier.state.conversations
            .firstWhere((c) => c.id == 'conv_a')
            .isPinned,
        isFalse,
      );

      // 2. Archive conv_a -> disappears from active filteredConversations, appears when showArchived=true
      notifier.toggleArchive('conv_a');
      await Future<void>.delayed(Duration.zero);
      expect(notifier.state.archivedCount, 1);
      expect(
        notifier.state.filteredConversations.any((c) => c.id == 'conv_a'),
        isFalse,
      );
      notifier.setShowArchived(true);
      expect(
        notifier.state.filteredConversations.any((c) => c.id == 'conv_a'),
        isTrue,
      );

      // 3. Unarchive conv_a and refresh -> stays unarchived
      notifier.toggleArchive('conv_a');
      await Future<void>.delayed(Duration.zero);
      notifier.setShowArchived(false);
      await notifier.loadConversations();
      expect(notifier.state.archivedCount, 0);
      expect(
        notifier.state.filteredConversations.any((c) => c.id == 'conv_a'),
        isTrue,
      );

      // 4. Toggle read/unread on conv_a and conv_b
      notifier.toggleConversationRead('conv_a');
      await Future<void>.delayed(Duration.zero);
      expect(
        notifier.state.conversations
            .firstWhere((c) => c.id == 'conv_a')
            .hasUnreadIndicator,
        isTrue,
      );
      await notifier.markConversationReadAt('conv_a', messageId: 'msg_a_4');
      await notifier.loadConversations();
      final convARead =
          notifier.state.conversations.firstWhere((c) => c.id == 'conv_a');
      expect(convARead.hasUnreadIndicator, isFalse);
      expect(convARead.lastReadMessageId, 'msg_a_4');
    });

    test(
        'recordStreamCompletionSideEffects marks focused turn read and unfocused background turn unread',
        () async {
      final container = ProviderContainer(
        overrides: <Override>[
          backendServiceProvider.overrideWithValue(MockBackendService()),
        ],
      );
      addTearDown(container.dispose);

      final listNotifier = container.read(conversationListProvider.notifier);
      await listNotifier.loadConversations();
      final now = DateTime(2026, 10, 4, 1, 0);
      listNotifier.state = ConversationListState(
        conversations: <ConversationItem>[
          ConversationItem(
            id: 'conv_fg',
            title: 'Foreground Trajectory',
            createdAt: now,
            updatedAt: now,
            messageCount: 1,
            activeBranch: 'main',
            preset: 'default',
          ),
          ConversationItem(
            id: 'conv_bg',
            title: 'Background Trajectory',
            createdAt: now,
            updatedAt: now,
            messageCount: 1,
            activeBranch: 'main',
            preset: 'default',
          ),
        ],
      );

      final probeProvider = Provider<Ref>((ref) => ref);
      final ref = container.read(probeProvider);

      final fgState = ChatState(
        conversationId: 'conv_fg',
        messages: <ChatMessage>[
          ChatMessage(
            id: 'msg_fg_user',
            role: MessageRole.user,
            content: 'Hello fg',
            createdAt: now,
          ),
          ChatMessage(
            id: 'msg_fg_asst',
            role: MessageRole.assistant,
            content: 'Foreground reply',
            createdAt: now,
          ),
        ],
      );

      // Focused turn completion -> marks conv_fg read at msg_fg_asst
      ChatProviderHelpers.recordStreamCompletionSideEffects(
        ref: ref,
        msgId: 'msg_fg_asst',
        targetConvId: 'conv_fg',
        updatedConvState: fgState,
        usage: const TurnCompleted(
          promptTokens: 64,
          completionTokens: 32,
          tokensPerSecond: 40.0,
          ttftMs: 50.0,
        ),
        lastTurnUsedSpeechOrVoice: false,
        activePageSize: 50,
        loadConversation: (_, {int pageSize = 50}) async {},
        refreshRuntimeCatalog: () async {},
        isFocused: true,
      );

      final updatedFg = container
          .read(conversationListProvider)
          .conversations
          .firstWhere((c) => c.id == 'conv_fg');
      expect(updatedFg.hasUnreadIndicator, isFalse);
      expect(updatedFg.unreadTurnCount, 0);
      expect(updatedFg.lastReadMessageId, 'msg_fg_asst');

      final bgState = ChatState(
        conversationId: 'conv_bg',
        messages: <ChatMessage>[
          ChatMessage(
            id: 'msg_bg_user',
            role: MessageRole.user,
            content: 'Hello bg',
            createdAt: now,
          ),
          ChatMessage(
            id: 'msg_bg_asst',
            role: MessageRole.assistant,
            content: 'Background job finished!',
            createdAt: now,
          ),
        ],
      );

      // Unfocused background turn completion -> marks conv_bg unread with preview!
      ChatProviderHelpers.recordStreamCompletionSideEffects(
        ref: ref,
        msgId: 'msg_bg_asst',
        targetConvId: 'conv_bg',
        updatedConvState: bgState,
        usage: const TurnCompleted(
          promptTokens: 80,
          completionTokens: 40,
          tokensPerSecond: 45.0,
          ttftMs: 60.0,
        ),
        lastTurnUsedSpeechOrVoice: false,
        activePageSize: 50,
        loadConversation: (_, {int pageSize = 50}) async {},
        refreshRuntimeCatalog: () async {},
        isFocused: false,
      );

      final updatedBg = container
          .read(conversationListProvider)
          .conversations
          .firstWhere((c) => c.id == 'conv_bg');
      expect(updatedBg.hasUnreadIndicator, isTrue);
      expect(updatedBg.unreadTurnCount, 1);
      expect(updatedBg.unreadBadge, UnreadBadgeKindModel.completedUnread);
      expect(updatedBg.lastMessagePreview, 'Background job finished!');
    });

    testWidgets(
        'ConversationRail supports archiving, viewing Archived (N) pill, and opening Trajectory Details from menu',
        (WidgetTester tester) async {
      final railEntry = <String, dynamic>{
        'id': 'conv_rail_1',
        'title': 'Active Trajectory',
        'created_at': 1700000000,
        'updated_at': 1700000100,
        'last_activity_at_ms': 1700000100000,
        'message_count': 6,
        'active_branch': 'main',
        'preset': 'default',
        'is_pinned': false,
        'is_archived': false,
        'unread_turn_count': 1,
        'unread_badge': 'completed_unread',
        'live_state': <String, dynamic>{'state': 'idle'},
      };
      TurnControlAndHandoffFfiBridge.instance.bindRustFfi(
        TurnControlAndHandoffBindings(
          pauseTurn: (_) async {},
          inspectPausedTool: (_) async => null,
          stepTurn: (_, __) async {},
          rejectPausedTool: (_, __) async {},
          steerTurn: (_, __, ___) async {},
          cancelToolCall: (_, __) async {},
          steerRun: (_, __) async {},
          grantRunBudget: (_, __) async {},
          setConversationPinned: (_, __) async {},
          setConversationArchived: (String id, bool archived) async {
            if (id == 'conv_rail_1') {
              railEntry['is_archived'] = archived;
            }
          },
          listOverviewConversations: ({bool includeArchived = false}) async {
            if (!includeArchived && (railEntry['is_archived'] as bool)) {
              return const <Map<String, dynamic>>[];
            }
            return <Map<String, dynamic>>[Map<String, dynamic>.from(railEntry)];
          },
          exportConversationHandoff: (_) async => '{}',
          importConversationHandoff: (_) async => 'conv_rail_1',
          handleComposerKeyEvent: (_, __) async => '{}',
          dispatchKeyAction: (_) async => '{}',
          getConversationDetails: (String id) async => <String, dynamic>{
            'id': id,
            'title': 'Active Trajectory',
            'preset': 'default',
            'active_branch': 'main',
            'message_count': 6,
            'total_prompt_tokens': 900,
            'total_completion_tokens': 300,
            'tokens_per_second': 55,
            'ttft_ms': 70,
            'total_duration_ms': 4200.0,
            'total_tool_calls': 2,
            'last_read_message_id': 'msg_rail_6',
            'unread_turn_count': 1,
            'subagents': const <Map<String, dynamic>>[],
          },
        ),
      );

      final container = ProviderContainer(
        overrides: <Override>[
          backendServiceProvider.overrideWithValue(MockBackendService()),
        ],
      );
      addTearDown(container.dispose);
      await container
          .read(conversationListProvider.notifier)
          .loadConversations();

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
      await tester.pumpAndSettle();

      // Unread dot badge ('● 1') is visible on conv_rail_1
      expect(
        find.byKey(const Key('conversation_unread_badge_conv_rail_1')),
        findsOneWidget,
      );
      expect(find.text('1'), findsWidgets);

      // Open context menu -> open Trajectory details & metrics dialog
      await tester.tap(
        find.byKey(const Key('conversation_context_menu_button_conv_rail_1')),
      );
      await tester.pumpAndSettle();
      await tester.tap(
        find.byKey(const Key('conversation_menu_details_conv_rail_1')),
      );
      await tester.pumpAndSettle();

      expect(find.text('Chat Details'), findsOneWidget);
      expect(find.text('1200 tok'), findsOneWidget); // 900 + 300
      expect(find.text('msg_rail_6'), findsOneWidget);
      await tester.tap(find.text('Close'));
      await tester.pumpAndSettle();

      // Archive conv_rail_1 via overflow menu -> Archived (1) pill appears in rail footer
      await tester.tap(
        find.byKey(const Key('conversation_context_menu_button_conv_rail_1')),
      );
      await tester.pumpAndSettle();
      await tester.tap(
        find.byKey(const Key('conversation_menu_archive_conv_rail_1')),
      );
      await tester.pumpAndSettle();

      expect(find.text('Active Trajectory'), findsNothing);
      expect(find.byKey(const Key('conversation_rail_toggle_archived_button')),
          findsOneWidget);
      expect(find.text('Archived (1)'), findsOneWidget);

      // Tap Archived (1) pill -> switches to archived view showing conv_rail_1
      await tester.tap(
        find.byKey(const Key('conversation_rail_toggle_archived_button')),
      );
      await tester.pumpAndSettle();
      expect(find.text('Active Trajectory'), findsOneWidget);
    });

    testWidgets(
      'ConversationListItem shows last message preview, relative time ago, and animated ongoing state for running, tools, subagents, waiting, and queued',
      (WidgetTester tester) async {
        final DateTime now = DateTime.now();
        final List<(ConversationLiveStateModel, String, String)> cases =
            <(ConversationLiveStateModel, String, String)>[
          (
            const ConversationGeneratingState(
              phase: 'Prefilling',
              tokensGenerated: 42,
            ),
            ConversationRailConstants.animKindGenerating,
            'Prefilling (42 tok)…',
          ),
          (
            const ConversationRunningToolsState(toolName: 'file_read'),
            ConversationRailConstants.animKindTools,
            'Running file_read…',
          ),
          (
            const ConversationRunningSubagentsState(
              activeSubagents: 2,
              activeRoleOrTool: 'spawn_subagent',
            ),
            ConversationRailConstants.animKindSubagents,
            'spawn_subagent · 2 subagents…',
          ),
          (
            const ConversationWaitingState(
              reason: 'Waiting for subagents',
              subagentsRunning: 2,
            ),
            ConversationRailConstants.animKindWaiting,
            'Waiting for subagents…',
          ),
          (
            const ConversationQueuedState(position: 2),
            ConversationRailConstants.animKindQueued,
            'Queued (#2)…',
          ),
        ];

        for (final (liveState, expectedAnimKind, expectedLiveBadge) in cases) {
          final item = ConversationItem(
            id: 'conv_ongoing',
            title: 'Ongoing Swarm Task',
            createdAt: now.subtract(const Duration(minutes: 10)),
            updatedAt: now.subtract(const Duration(minutes: 5)),
            lastActivityAt: now.subtract(const Duration(minutes: 5)),
            messageCount: 4,
            activeBranch: 'main',
            preset: 'default',
            lastMessagePreview: 'Audit the parser for integer overflows',
            lastMessageAgo: '5m ago',
            liveState: liveState,
          );

          await tester.pumpWidget(
            MaterialApp(
              home: Scaffold(
                body: ConversationListItem(
                  conversation: item,
                  isSelected: false,
                  onSelect: () {},
                  onTogglePin: () {},
                  onRename: () {},
                  onExport: () {},
                  onDelete: () {},
                ),
              ),
            ),
          );

          // Pump animation frames and verify the ongoing spinner + specific vector animation mode
          await tester.pump(const Duration(milliseconds: 200));
          expect(
            find.byKey(
              Key(ConversationRailConstants.liveSpinnerKey('conv_ongoing')),
            ),
            findsOneWidget,
          );
          expect(
            find.byKey(
              Key(
                ConversationRailConstants.liveAnimationKindKey(
                  'conv_ongoing',
                  expectedAnimKind,
                ),
              ),
            ),
            findsOneWidget,
          );

          // Verify live status subtitle is rendered
          expect(
            find.byKey(
              Key(ConversationRailConstants.liveStatusBadgeKey('conv_ongoing')),
            ),
            findsOneWidget,
          );
          expect(find.text(expectedLiveBadge), findsOneWidget);

          // Verify BOTH the last message preview AND how long ago it was are still visible!
          expect(
            find.byKey(
              Key(
                ConversationRailConstants.lastMessagePreviewKey('conv_ongoing'),
              ),
            ),
            findsOneWidget,
          );
          expect(
            find.text('Audit the parser for integer overflows'),
            findsOneWidget,
          );
          expect(
            find.byKey(
              Key(ConversationRailConstants.lastActivityAgoKey('conv_ongoing')),
            ),
            findsOneWidget,
          );
          expect(find.text('5m'), findsOneWidget);
        }
      },
    );

    test(
      'ChatTurnHelpers.handleIncomingEvent updates ConversationListNotifier across queued, generating, tools, subagents, waiting, decision, and Rust summaryJson',
      () async {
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
            id: 'conv_live_flow',
            title: 'Live Flow Chat',
            createdAt: now.subtract(const Duration(minutes: 3)),
            updatedAt: now.subtract(const Duration(minutes: 3)),
            lastActivityAt: now.subtract(const Duration(minutes: 3)),
            messageCount: 1,
            activeBranch: 'main',
            preset: 'default',
            lastMessagePreview: 'Initial user prompt',
          ),
        ]);

        final probeProvider = Provider<Ref>((ref) => ref);
        final ref = container.read(probeProvider);

        void dispatch(TurnEvent ev) {
          ChatTurnHelpers.handleIncomingEvent(
            msgId: 'msg_1',
            event: ev,
            convId: 'conv_live_flow',
            activeConversationId: 'conv_live_flow',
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
            .firstWhere((c) => c.id == 'conv_live_flow');

        // 1. Queued
        dispatch(const TurnQueued(position: 2));
        expect(currentItem().liveState, isA<ConversationQueuedState>());
        expect(currentItem().lastMessagePreview, 'Initial user prompt');

        // 2. Generating via TurnLivePhaseChanged
        dispatch(
          const TurnLivePhaseChanged(
            LiveRuntimePhaseSnapshot(
              modelId: 'edge0-8b',
              runtimeFamily: 'local_weights',
              kind: LiveRuntimePhaseKind.prefillingKvCache,
              badgeLabel: 'Prefilling',
              statusLine: 'Prefilling KV cache (128/512)',
            ),
          ),
        );
        expect(currentItem().liveState, isA<ConversationGeneratingState>());
        expect(
          currentItem().effectiveLiveStatusSubtitle,
          'Prefilling KV cache (128/512)',
        );

        // 3. ToolCallStarted -> regular tool
        dispatch(
          const ToolCallStarted(
            callId: 'c1',
            toolName: 'bash',
            argumentsJson: '{}',
          ),
        );
        expect(currentItem().liveState, isA<ConversationRunningToolsState>());

        // 4. ToolCallStarted -> subagent tool
        dispatch(
          const ToolCallStarted(
            callId: 'c2',
            toolName: 'spawn_subagent',
            argumentsJson: '{}',
          ),
        );
        expect(
          currentItem().liveState,
          isA<ConversationRunningSubagentsState>(),
        );

        // 5. ToolCallStarted -> wait_subagents
        dispatch(
          const ToolCallStarted(
            callId: 'c3',
            toolName: 'wait_subagents',
            argumentsJson: '{}',
          ),
        );
        expect(currentItem().liveState, isA<ConversationWaitingState>());

        // 6. Authoritative Rust ConversationSummaryUpdated with summaryJson
        dispatch(
          const ConversationSummaryUpdated(
            title: 'Rust Authoritative Title',
            summaryPreview: 'Completed subagent synthesis.',
            summaryJson: <String, dynamic>{
              'id': 'conv_live_flow',
              'title': 'Rust Authoritative Title',
              'created_at': 1700000000,
              'updated_at': 1700000300,
              'last_activity_at_ms': 1700000300000,
              'message_count': 4,
              'active_branch': 'main',
              'preset': 'default',
              'last_message_preview': 'Completed subagent synthesis.',
              'last_message_ago': 'just now',
              'live_status_label': 'Waiting for 2 subagents',
              'live_state': <String, dynamic>{
                'state': 'waiting',
                'reason': 'Waiting for 2 subagents',
                'subagents_running': 2,
              },
            },
          ),
        );
        final updated = currentItem();
        expect(updated.title, 'Rust Authoritative Title');
        expect(updated.lastMessagePreview, 'Completed subagent synthesis.');
        expect(updated.formatRelativeTimeAgo(), 'just now');
        expect(updated.liveState, isA<ConversationWaitingState>());
        expect(updated.effectiveLiveStatusSubtitle, 'Waiting for 2 subagents');
      },
    );
  });
}
