import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/app.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/chat/widgets/open_question_card.dart';
import 'package:ferrislm_app/src/features/conversation/models/conversation_item.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_rail.dart';
import 'package:ferrislm_app/src/features/conversation/providers/conversation_list_provider.dart';

const double _kDesktopViewportWidth = 1440.0;
const double _kDesktopViewportHeight = 900.0;

const String _kConvIdA = 'conv_decision_alpha';
const String _kConvIdB = 'conv_unread_beta';
const String _kQuestionId = 'qst_arch_review';
const String _kQuestionText = 'Which quantization scheme should we apply?';
const String _kOptionA = 'Q4_K_M (Recommended for balanced speed & perplexity)';
const String _kOptionB = 'Q8_0 (Maximum fidelity, higher memory footprint)';
const String _kWriteInNotes = 'Optimize for 4GB VRAM target device';

Future<void> _pumpFrames(WidgetTester tester, {int frames = 20}) async {
  for (int i = 0; i < frames; i++) {
    await tester.pump(const Duration(milliseconds: 16));
  }
}

void main() {
  group('Agent Decision Inbox, Live States, & Handoff E2E Suite', () {
    testWidgets(
      'E2E: ConversationRail displays Decision Badge [Question] -> User resolves OpenQuestionCard -> State resumes',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(
          _kDesktopViewportWidth,
          _kDesktopViewportHeight,
        );
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final MockBackendService backend = MockBackendService.instant(
          seedConversations: true,
        );

        final OpenQuestionViewModel testQuestion = OpenQuestionViewModel(
          questionId: _kQuestionId,
          question: _kQuestionText,
          options: const <String>[_kOptionA, _kOptionB],
          allowMultiple: false,
          contextWhy: 'Agent reached a model compilation branch point.',
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(backend),
            ],
            child: const FlmApp(),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Verify app initialized with conversation rail and chat screen
        expect(find.byType(ChatScreen), findsOneWidget);
        expect(find.byType(ConversationRail), findsOneWidget);

        final BuildContext context = tester.element(find.byType(ChatScreen));
        final container = ProviderScope.containerOf(context);

        // 2. Inject a conversation awaiting user decision into ConversationListProvider
        final now = DateTime.now();
        final itemA = ConversationItem(
          id: _kConvIdA,
          title: 'Vulkan Quantization Pipeline',
          createdAt: now,
          activeBranch: 'main',
          preset: 'default',
          updatedAt: now,
          messageCount: 3,
          isPinned: false,
          liveState: const ConversationAwaitingDecisionState(
            kind: PendingDecisionKindModel.askQuestion,
            promptPreview: 'Quantization scheme choice',
          ),
          unreadTurnCount: 0,
          lastMessagePreview: 'Awaiting architectural choice...',
        );

        final itemB = ConversationItem(
          id: _kConvIdB,
          title: 'Kernel Benchmark Swarm',
          createdAt: now,
          activeBranch: 'main',
          preset: 'default',
          updatedAt: now.subtract(const Duration(minutes: 5)),
          messageCount: 8,
          isPinned: false,
          liveState: const ConversationIdleState(),
          unreadTurnCount: 2,
          lastMessagePreview: 'Analyzing execution traces...',
        );

        container
            .read(conversationListProvider.notifier)
            .setConversationsForTest(
          <ConversationItem>[itemA, itemB],
        );
        await tester.pumpAndSettle();

        // 3. Verify ConversationRail renders Decision Badge on itemA and Unread Badge on itemB
        expect(find.byKey(const Key('conversation_decision_badge_$_kConvIdA')),
            findsOneWidget);
        expect(find.text(PendingDecisionKindModel.askQuestion.badgeLabel),
            findsOneWidget);

        expect(find.byKey(const Key('conversation_unread_badge_$_kConvIdB')),
            findsOneWidget);
        expect(find.text('2'), findsOneWidget);

        // 4. Select conversation A to review the pending decision question
        await tester
            .tap(find.byKey(const Key('conversation_list_item_$_kConvIdA')));
        await tester.pumpAndSettle();

        // 5. Inject an open question into the chat stream for conversation A
        final ChatNotifier chatNotifier = container.read(chatProvider.notifier);
        chatNotifier.state = chatNotifier.state.copyWith(
          conversationId: _kConvIdA,
          pendingQuestion: testQuestion,
        );
        await tester.pumpAndSettle();

        // 6. Verify OpenQuestionCard is visible with question text and selectable options
        expect(find.byKey(const Key('open_question_card_$_kQuestionId')),
            findsOneWidget);
        expect(find.text(_kQuestionText), findsOneWidget);
        expect(find.text(_kOptionA), findsOneWidget);
        expect(find.text(_kOptionB), findsOneWidget);

        // 7. Select Option A (recommended quantization)
        await tester.tap(find.byKey(
            const Key('open_question_option_${_kQuestionId}_$_kOptionA')));
        await tester.pump();

        // 8. Enter custom write-in instruction
        final writeInField =
            find.byKey(const Key('open_question_write_in_$_kQuestionId'));
        expect(writeInField, findsOneWidget);
        await tester.enterText(writeInField, _kWriteInNotes);
        await tester.pump();

        // 9. Submit decision
        final submitButton =
            find.byKey(const Key('open_question_submit_$_kQuestionId'));
        expect(submitButton, findsOneWidget);
        await tester.ensureVisible(submitButton);
        await tester.pumpAndSettle();
        await tester.tap(submitButton);
        await tester.pumpAndSettle();

        // 10. Verify decision submitted and pending question cleared
        expect(container.read(chatProvider).pendingQuestion, isNull);
        expect(find.byKey(const Key('open_question_card_$_kQuestionId')),
            findsNothing);

        // 11. Transition live state of conversation A from AwaitingDecision to Generating
        container
            .read(conversationListProvider.notifier)
            .updateConversationLiveState(
              _kConvIdA,
              const ConversationGeneratingState(),
            );
        await _pumpFrames(tester, frames: 10);

        expect(find.byKey(const Key('conversation_live_spinner_$_kConvIdA')),
            findsOneWidget);
        expect(find.byKey(const Key('conversation_decision_badge_$_kConvIdA')),
            findsNothing);

        // 12. Transition to Idle
        container
            .read(conversationListProvider.notifier)
            .updateConversationLiveState(
              _kConvIdA,
              const ConversationIdleState(),
            );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('conversation_live_spinner_$_kConvIdA')),
            findsNothing);
      },
    );

    testWidgets(
      'E2E: Multi-conversation state transitions & Unread Badge clearance on selection',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(
          _kDesktopViewportWidth,
          _kDesktopViewportHeight,
        );
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final MockBackendService backend = MockBackendService.instant(
          seedConversations: true,
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(backend),
            ],
            child: const FlmApp(),
          ),
        );
        await tester.pumpAndSettle();

        final BuildContext context = tester.element(find.byType(ChatScreen));
        final container = ProviderScope.containerOf(context);

        final now = DateTime.now();
        final itemA = ConversationItem(
          id: _kConvIdA,
          title: 'Primary Task',
          createdAt: now,
          activeBranch: 'main',
          preset: 'default',
          updatedAt: now,
          messageCount: 5,
          isPinned: true,
          liveState: const ConversationIdleState(),
          unreadTurnCount: 0,
        );

        final itemB = ConversationItem(
          id: _kConvIdB,
          title: 'Background Agent Swarm',
          createdAt: now,
          activeBranch: 'main',
          preset: 'default',
          updatedAt: now,
          messageCount: 12,
          isPinned: false,
          liveState: const ConversationIdleState(),
          unreadTurnCount: 4,
        );

        container
            .read(conversationListProvider.notifier)
            .setConversationsForTest(
          <ConversationItem>[itemA, itemB],
        );
        await tester.pumpAndSettle();

        // Conversation B shows unread count ● 4
        expect(find.byKey(const Key('conversation_unread_badge_$_kConvIdB')),
            findsOneWidget);
        expect(find.text('4'), findsOneWidget);

        // Select Conversation B
        await tester
            .tap(find.byKey(const Key('conversation_list_item_$_kConvIdB')));
        await tester.pumpAndSettle();

        // Mark as read in provider
        container
            .read(conversationListProvider.notifier)
            .markConversationRead(_kConvIdB);
        await tester.pumpAndSettle();

        // Unread badge is now cleared
        expect(find.byKey(const Key('conversation_unread_badge_$_kConvIdB')),
            findsNothing);
      },
    );
  });
}
