import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/widgets/brand_icon.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/chat/presentation/typing_caret.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/chat/providers/scroll_anchor_provider.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_approval_request.dart';
import 'package:ferrislm_app/src/features/tool/presentation/approval_bar.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

void main() {
  group('L18.8 Chat Screen & Streaming Tests', () {
    testWidgets('renders empty state when there are no messages', (
      tester,
    ) async {
      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
          child: const MaterialApp(home: ChatScreen()),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text(StringConstants.appTitle), findsOneWidget);
      expect(find.byType(BrandIcon), findsWidgets);
      expect(find.byType(MessageBubble), findsNothing);
    });

    testWidgets('renders messages with stable ValueKey and RepaintBoundary', (
      tester,
    ) async {
      final messages = [
        ChatMessage(
          id: 'msg_user_1',
          role: MessageRole.user,
          content: 'Hello Flm',
          createdAt: DateTime.now(),
        ),
        ChatMessage(
          id: 'msg_assistant_1',
          role: MessageRole.assistant,
          content: 'Hello! How can I help you today?',
          createdAt: DateTime.now(),
        ),
      ];

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            backendServiceProvider.overrideWithValue(MockBackendService()),
            chatProvider.overrideWith(
              (ref) => ChatNotifier(MockBackendService())
                ..state = ChatState(messages: messages),
            ),
          ],
          child: const MaterialApp(home: ChatScreen()),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const ValueKey('msg_user_1')), findsOneWidget);
      expect(find.byKey(const ValueKey('msg_assistant_1')), findsOneWidget);
      expect(find.byType(RepaintBoundary), findsWidgets);
      expect(find.text('Hello Flm'), findsOneWidget);
      expect(find.text('Hello! How can I help you today?'), findsOneWidget);
    });

    testWidgets('shows TypingCaret and Stop button when streaming', (
      tester,
    ) async {
      final messages = [
        ChatMessage(
          id: 'msg_user_1',
          role: MessageRole.user,
          content: 'Count to 10',
          createdAt: DateTime.now(),
        ),
        ChatMessage(
          id: 'msg_assistant_streaming',
          role: MessageRole.assistant,
          content: '1, 2, 3...',
          isStreaming: true,
          createdAt: DateTime.now(),
        ),
      ];

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            backendServiceProvider.overrideWithValue(MockBackendService()),
            chatProvider.overrideWith(
              (ref) => ChatNotifier(MockBackendService())
                ..state = ChatState(
                  messages: messages,
                  isStreaming: true,
                  activeTurnId: 'turn_123',
                ),
            ),
          ],
          child: const MaterialApp(home: ChatScreen()),
        ),
      );
      await tester.pump();

      expect(find.byType(TypingCaret), findsOneWidget);
      expect(find.byTooltip(StringConstants.stop), findsOneWidget);
    });

    testWidgets('Continue button appears when canContinue is true', (
      tester,
    ) async {
      final messages = [
        ChatMessage(
          id: 'msg_user_1',
          role: MessageRole.user,
          content: 'Write a long essay',
          createdAt: DateTime.now(),
        ),
        ChatMessage(
          id: 'msg_assistant_stopped',
          role: MessageRole.assistant,
          content: 'Here is part 1 of the essay...',
          isStreaming: false,
          createdAt: DateTime.now(),
        ),
      ];

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            backendServiceProvider.overrideWithValue(MockBackendService()),
            chatProvider.overrideWith(
              (ref) => ChatNotifier(MockBackendService())
                ..state = ChatState(
                  messages: messages,
                  isStreaming: false,
                  canContinue: true,
                ),
            ),
          ],
          child: const MaterialApp(home: ChatScreen()),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text(StringConstants.continueGenerating), findsOneWidget);
    });

    testWidgets('displays error banner and pending approval bar when active', (
      tester,
    ) async {
      const approval = ToolApprovalRequest(
        id: 'appr_1',
        toolName: 'shell_exec',
        formattedArgs: '{"command": "ls -la"}',
        provenanceTurnId: 'turn_456',
      );

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            backendServiceProvider.overrideWithValue(MockBackendService()),
            chatProvider.overrideWith(
              (ref) => ChatNotifier(MockBackendService())
                ..state = const ChatState(
                  errorMessage: 'Network timeout',
                  pendingApproval: approval,
                ),
            ),
          ],
          child: const MaterialApp(home: ChatScreen()),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Network timeout'), findsOneWidget);
      expect(find.byType(ApprovalBar), findsOneWidget);
      expect(find.textContaining('Tool Approval'), findsNothing);
      expect(find.text(StringConstants.allowOnce), findsOneWidget);
      expect(find.text(StringConstants.deny), findsOneWidget);
    });

    testWidgets('shows Jump To Latest button when scrolled up', (tester) async {
      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            backendServiceProvider.overrideWithValue(MockBackendService()),
            scrollAnchorProvider.overrideWith(
              (ref) => ScrollAnchorNotifier()
                ..state = const ScrollAnchorState(isScrolledUp: true),
            ),
            chatProvider.overrideWith(
              (ref) => ChatNotifier(MockBackendService())
                ..state = ChatState(
                  messages: List.generate(
                    20,
                    (i) => ChatMessage(
                      id: 'msg_$i',
                      role: i.isEven ? MessageRole.user : MessageRole.assistant,
                      content: 'Message content $i',
                      createdAt: DateTime.now(),
                    ),
                  ),
                ),
            ),
          ],
          child: const MaterialApp(home: ChatScreen()),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text(StringConstants.jumpToLatest), findsOneWidget);
    });

    testWidgets(
      'pressing Enter in composer sends message and triggers turn in ChatScreen',
      (tester) async {
        final backend = MockBackendService.instant();
        await tester.pumpWidget(
          ProviderScope(
            overrides: [backendServiceProvider.overrideWithValue(backend)],
            child: const MaterialApp(home: ChatScreen()),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(MessageBubble), findsNothing);

        await tester.tap(find.byType(TextField));
        await tester.pumpAndSettle();

        await tester.enterText(find.byType(TextField), 'Hello via Enter key');
        await tester.pumpAndSettle();

        // Press Enter alone -> submits turn
        await tester.sendKeyEvent(LogicalKeyboardKey.enter);
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 100));

        expect(find.byType(MessageBubble), findsWidgets);
        expect(
          find.descendant(
            of: find.byType(MessageBubble),
            matching: find.text('Hello via Enter key'),
          ),
          findsOneWidget,
        );
        expect(
          find.descendant(
            of: find.byType(AppBar),
            matching: find.text('Hello via Enter key'),
          ),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'user-stopped turn shows neutral Stopped badge without Failed badge or Inference Notice banner',
      (tester) async {
        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              backendServiceProvider.overrideWithValue(MockBackendService()),
              chatProvider.overrideWith(
                (ref) => ChatNotifier(MockBackendService())
                  ..state = ChatState(
                    messages: <ChatMessage>[
                      ChatMessage(
                        id: 'user_1',
                        role: MessageRole.user,
                        content: 'run a random prompt',
                        createdAt: DateTime.now(),
                      ),
                      ChatMessage(
                        id: 'asst_1',
                        role: MessageRole.assistant,
                        content: '',
                        executionStatus: TurnExecutionStatus.stoppedByUser,
                        createdAt: DateTime.now(),
                      ),
                    ],
                  ),
              ),
            ],
            child: const MaterialApp(home: ChatScreen()),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text(StringConstants.stoppedStatusBadge), findsOneWidget);
        expect(find.text(StringConstants.failedStatusBadge), findsNothing);
        expect(
          find.text(StringConstants.turnFailedDefaultMessage),
          findsNothing,
        );
        expect(find.text('Select or Download Model'), findsNothing);
        expect(find.text('Inference Notice'), findsNothing);
      },
    );

    testWidgets(
      'hides floating scroll-jump pills on phone when soft keyboard is open',
      (tester) async {
        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              backendServiceProvider.overrideWithValue(MockBackendService()),
              scrollAnchorProvider.overrideWith(
                (ref) => ScrollAnchorNotifier()
                  ..state = const ScrollAnchorState(isScrolledUp: true),
              ),
              chatProvider.overrideWith(
                (ref) => ChatNotifier(MockBackendService())
                  ..state = ChatState(
                    messages: List.generate(
                      10,
                      (i) => ChatMessage(
                        id: 'msg_$i',
                        role:
                            i.isEven ? MessageRole.user : MessageRole.assistant,
                        content: 'Message content $i',
                        createdAt: DateTime.now(),
                      ),
                    ),
                  ),
              ),
            ],
            child: MaterialApp(
              builder: (context, child) => MediaQuery(
                data: const MediaQueryData(
                  size: Size(390, 844),
                  viewInsets: EdgeInsets.only(bottom: 320),
                ),
                child: child!,
              ),
              home: const ChatScreen(),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text(StringConstants.jumpToLatest), findsNothing);
        expect(find.text(StringConstants.jumpToLastPrompt), findsNothing);
      },
    );
  });
}
