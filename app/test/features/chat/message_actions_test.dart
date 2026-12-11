import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_actions_bar.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/chat/presentation/stats_popover.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/presentation/context_budget_bar.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

void main() {
  group('L18.9 Message Actions & Branching Tests', () {
    testWidgets('renders action buttons and copies message text', (
      tester,
    ) async {
      final msg = ChatMessage(
        id: 'msg_1',
        role: MessageRole.user,
        content: 'Test message to copy',
        createdAt: DateTime.now(),
      );

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(body: MessageActionsBar(message: msg)),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final copyBtn = find.byTooltip(StringConstants.copyMessage);
      expect(copyBtn, findsOneWidget);

      await tester.tap(copyBtn);
      await tester.pumpAndSettle();

      expect(find.text(StringConstants.copiedToClipboard), findsOneWidget);
    });

    testWidgets('regenerate button triggers callback for assistant messages', (
      tester,
    ) async {
      var regenerated = false;
      final msg = ChatMessage(
        id: 'msg_assistant_1',
        role: MessageRole.assistant,
        content: 'Assistant output',
        createdAt: DateTime.now(),
      );

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: MessageActionsBar(
                message: msg,
                onRegenerate: () => regenerated = true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final regenBtn = find.byTooltip(StringConstants.regenerate);
      expect(regenBtn, findsOneWidget);

      await tester.tap(regenBtn);
      expect(regenerated, isTrue);
    });

    testWidgets('sibling branch switcher navigates between branches', (
      tester,
    ) async {
      int? switchedBranch;
      final msg = ChatMessage(
        id: 'msg_branched',
        role: MessageRole.assistant,
        content: 'Branch 2 content',
        siblingBranches: const ['br_1', 'br_2', 'br_3'],
        activeBranchIndex: 1,
        createdAt: DateTime.now(),
      );

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: MessageActionsBar(
                message: msg,
                onSwitchBranch: (idx) => switchedBranch = idx,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('2/3'), findsOneWidget);

      final leftArrow = find.byIcon(Icons.chevron_left);
      final rightArrow = find.byIcon(Icons.chevron_right);
      expect(leftArrow, findsOneWidget);
      expect(rightArrow, findsOneWidget);

      await tester.tap(leftArrow);
      expect(switchedBranch, equals(0));

      await tester.tap(rightArrow);
      expect(switchedBranch, equals(2));
    });

    testWidgets('edit and branch dialog triggers callback with new text', (
      tester,
    ) async {
      String? editedText;
      final msg = ChatMessage(
        id: 'msg_edit',
        role: MessageRole.user,
        content: 'Initial user query',
        createdAt: DateTime.now(),
      );

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: MessageActionsBar(
                message: msg,
                onEditAndBranch: (txt) => editedText = txt,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byTooltip(StringConstants.editAndBranch));
      await tester.pumpAndSettle();

      expect(find.text(StringConstants.editPromptTitle), findsOneWidget);
      expect(find.text('Initial user query'), findsOneWidget);

      await tester.enterText(
        find.byType(TextField),
        'Updated branched user query',
      );
      await tester.tap(
        find.widgetWithText(FilledButton, StringConstants.editAndBranch),
      );
      await tester.pumpAndSettle();

      expect(editedText, equals('Updated branched user query'));
    });

    testWidgets('quote reply triggers onQuoteReply callback', (tester) async {
      String? quoted;
      final msg = ChatMessage(
        id: 'msg_quote',
        role: MessageRole.user,
        content: 'Important quote snippet',
        createdAt: DateTime.now(),
      );

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: MessageActionsBar(
                message: msg,
                onQuoteReply: (q) => quoted = q,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byTooltip(StringConstants.quoteReply));
      expect(quoted, equals('Important quote snippet'));
    });

    testWidgets('stats popover displays inference metrics when stats present', (
      tester,
    ) async {
      const stats = MessageStats(
        tokensPerSecond: 32.5,
        totalDuration: Duration(milliseconds: 1500),
        ttftMs: 120.0,
        promptTokens: 40,
        completionTokens: 50,
        totalTokens: 90,
      );
      final msg = ChatMessage(
        id: 'msg_stats',
        role: MessageRole.assistant,
        content: 'Response with stats',
        stats: stats,
        createdAt: DateTime.now(),
      );

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(body: MessageActionsBar(message: msg)),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byTooltip(StringConstants.statsPopoverTitle));
      await tester.pumpAndSettle();

      expect(find.byType(StatsPopover), findsOneWidget);
      expect(find.text('32.5 tok/s'), findsOneWidget);
      expect(find.text('1.5s'), findsOneWidget);
      expect(find.text('120.0 ms'), findsOneWidget);
      expect(find.text('90'), findsOneWidget);
    });

    testWidgets('delete branch shows confirmation dialog before callback', (
      tester,
    ) async {
      var deleted = false;
      final msg = ChatMessage(
        id: 'msg_del',
        role: MessageRole.assistant,
        content: 'Branch to delete',
        siblingBranches: const ['b1', 'b2'],
        activeBranchIndex: 1,
        createdAt: DateTime.now(),
      );

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: MessageActionsBar(
                message: msg,
                onDeleteBranch: () => deleted = true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byTooltip(StringConstants.deleteBranch));
      await tester.pumpAndSettle();

      expect(find.text(StringConstants.deleteBranchWarning), findsOneWidget);
      await tester.tap(
        find.widgetWithText(FilledButton, StringConstants.confirm),
      );
      await tester.pumpAndSettle();

      expect(deleted, isTrue);
    });

    testWidgets(
      'failed assistant turn renders Failed badge with Resend and Edit buttons and moves prompt down to composer input panel',
      (tester) async {
        var resent = false;
        String? movedPrompt;
        final failedMsg = ChatMessage(
          id: 'msg_failed_1',
          role: MessageRole.assistant,
          content: '',
          isStreaming: false,
          executionStatus: TurnExecutionStatus.failed,
          failureReason: 'Stream closed unexpectedly',
          createdAt: DateTime.now(),
        );

        final container = ProviderContainer();
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: MessageBubble(
                  message: failedMsg,
                  associatedUserPrompt: 'speedtest?',
                  onResendPrompt: () => resent = true,
                  onEditPrompt: (updated) => movedPrompt = updated,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text(StringConstants.failedStatusBadge), findsOneWidget);
        expect(find.text('Stream closed unexpectedly'), findsOneWidget);
        expect(find.text(StringConstants.resendPrompt), findsOneWidget);
        expect(find.text(StringConstants.editPrompt), findsOneWidget);

        await tester.tap(find.text(StringConstants.resendPrompt));
        await tester.pumpAndSettle();
        expect(resent, isTrue);

        await tester.tap(find.text(StringConstants.editPrompt));
        await tester.pumpAndSettle();
        expect(movedPrompt, equals('speedtest?'));
        expect(container.read(composerProvider).text, equals('speedtest?'));
      },
    );

    testWidgets(
      'edit button pushes existing composer draft to backlog, restores it after first send, and pulling up/down on tokens used scrolls backlog',
      (tester) async {
        final submittedPrompts = <String>[];
        final failedMsg = ChatMessage(
          id: 'msg_failed_2',
          role: MessageRole.assistant,
          content: '',
          isStreaming: false,
          executionStatus: TurnExecutionStatus.failed,
          failureReason: 'Connection reset',
          createdAt: DateTime.now(),
        );

        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
        );
        addTearDown(container.dispose);

        // Pre-populate composer with an active draft
        container
            .read(composerProvider.notifier)
            .updateText('draft already in input');

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: Column(
                  children: <Widget>[
                    Expanded(
                      child: MessageBubble(
                        message: failedMsg,
                        associatedUserPrompt: 'recalled prompt from edit',
                        onEditPrompt: (_) {},
                      ),
                    ),
                    ChatComposer(
                      isStreaming: false,
                      totalContextTokens: 128,
                      onSubmit: submittedPrompts.add,
                      onStop: () {},
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Clicking Edit moves 'recalled prompt from edit' into the input panel
        // and pushes 'draft already in input' up into the backlog.
        await tester.tap(find.text(StringConstants.editPrompt));
        await tester.pumpAndSettle();

        expect(
          container.read(composerProvider).text,
          equals('recalled prompt from edit'),
        );
        expect(
          container.read(composerProvider).backlogEntries,
          equals(<String>['draft already in input']),
        );
        expect(
          find.byKey(const Key('composer_prompt_history_pill')),
          findsOneWidget,
        );

        // 2. Pulling up/down on the 'tokens used' bar (ContextBudgetBar) scrolls through the backlog.
        await tester.drag(
          find.byType(ContextBudgetBar),
          const Offset(0.0, -24.0),
        );
        await tester.pumpAndSettle();
        expect(
          container.read(composerProvider).text,
          equals('draft already in input'),
        );

        await tester.drag(
          find.byType(ContextBudgetBar),
          const Offset(0.0, 24.0),
        );
        await tester.pumpAndSettle();
        expect(
          container.read(composerProvider).text,
          equals('recalled prompt from edit'),
        );

        // 3. After sending the first prompt ('recalled prompt from edit'),
        // the backlog draft ('draft already in input') automatically reappears in the input panel.
        await tester.tap(find.byTooltip(StringConstants.send));
        await tester.pumpAndSettle();

        expect(submittedPrompts, equals(<String>['recalled prompt from edit']));
        expect(
          container.read(composerProvider).text,
          equals('draft already in input'),
        );
        expect(container.read(composerProvider).backlogEntries, isEmpty);
      },
    );
  });
}
