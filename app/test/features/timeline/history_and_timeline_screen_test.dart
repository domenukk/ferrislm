import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_search_bar.dart';
import 'package:ferrislm_app/src/features/timeline/branch_graph_view.dart';
import 'package:ferrislm_app/src/features/timeline/presentation/history_and_timeline_screen.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('HistoryAndTimelineScreen Widget & Interaction Suite', () {
    Widget buildHistoryApp({List<ChatMessage>? messages}) {
      return ProviderScope(
        overrides: [
          backendServiceProvider.overrideWithValue(MockBackendService()),
          routerProvider.overrideWith(
            (ref) => AppRouterNotifier()..navigateTo(AppRoute.history),
          ),
          if (messages != null)
            chatProvider.overrideWith(
              (ref) => ChatNotifier(MockBackendService())
                ..state = ChatState(messages: messages),
            ),
        ],
        child: const MaterialApp(home: HistoryAndTimelineScreen()),
      );
    }

    testWidgets(
      'Renders HistoryAndTimelineScreen, switches between subtabs, and filters threads',
      (tester) async {
        tester.view.physicalSize = const Size(1280, 800);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        await tester.pumpWidget(buildHistoryApp());
        await tester.pumpAndSettle();

        // Check title and segmented buttons
        expect(find.text('History & Checkpoints'), findsOneWidget);
        expect(
          find.byKey(const Key('history_subtab_selector')),
          findsOneWidget,
        );
        expect(find.text('Saved Threads'), findsOneWidget);
        expect(find.text('Turn Timeline & Snapshots'), findsOneWidget);
        expect(
          find.byKey(const Key('history_open_timeline_sheet_button')),
          findsOneWidget,
        );

        // Verify Saved Threads card and search bar
        expect(
          find.textContaining('Saved Conversation Threads'),
          findsOneWidget,
        );
        expect(find.byType(ConversationSearchBar), findsOneWidget);
        expect(
          find.byKey(const Key('history_new_chat_button')),
          findsOneWidget,
        );

        // Switch to Turn Timeline & Snapshots
        await tester.tap(find.text('Turn Timeline & Snapshots'));
        await tester.pumpAndSettle();

        // Should render Turn Snapshots card and BranchGraphView
        expect(
          find.textContaining('Turn Snapshots'),
          findsOneWidget,
        );
        expect(find.byType(BranchGraphView), findsOneWidget);
      },
    );

    testWidgets(
      'Populated messages display accurate stats and tool execution in timeline',
      (tester) async {
        tester.view.physicalSize = const Size(1280, 800);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final userMsg = ChatMessage(
          id: 'msg_u1',
          role: MessageRole.user,
          content: 'Run git status',
          createdAt: DateTime.now(),
        );

        final assistantMsg = ChatMessage(
          id: 'msg_a1',
          role: MessageRole.assistant,
          content: 'Status check complete.',
          stats: const MessageStats(
            tokensPerSecond: 45.0,
            totalDuration: Duration(milliseconds: 500),
            ttftMs: 25.0,
            promptTokens: 10,
            completionTokens: 20,
            totalTokens: 30,
          ),
          tools: const [
            ToolExecution(id: 'call_1', name: 'git_status', rawArgs: '{}'),
          ],
          createdAt: DateTime.now(),
        );

        await tester.pumpWidget(
          buildHistoryApp(messages: [userMsg, assistantMsg]),
        );
        await tester.pumpAndSettle();

        // Switch to Checkpoints tab
        await tester.tap(find.text('Turn Timeline & Snapshots'));
        await tester.pumpAndSettle();

        // Verify token cost and touched-file badges render cleanly without emoji clutter
        expect(find.textContaining('30 tok'), findsOneWidget);
        expect(find.textContaining('1 file'), findsOneWidget);
      },
    );
  });
}
