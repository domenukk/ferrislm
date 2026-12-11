import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/constants/composer_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

void main() {
  group('Edit-to-Composer, Draft Backlog Reappear, & Tokens-Used Drag Scroll',
      () {
    testWidgets(
      'Tapping Edit button next to Resend moves prompt to composer, stashes existing draft in backlog, and restores it after send',
      (WidgetTester tester) async {
        final container = ProviderContainer(
          overrides: [
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
        );
        addTearDown(container.dispose);

        // User already typed a draft in the composer
        container
            .read(composerProvider.notifier)
            .updateText('My existing draft in composer');

        final failedMessage = ChatMessage(
          id: 'msg_failed_1',
          role: MessageRole.assistant,
          content: '',
          executionStatus: TurnExecutionStatus.failed,
          failureReason: 'Connection timeout',
          createdAt: DateTime.now(),
        );

        String? submittedPrompt;

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: Column(
                  children: [
                    Expanded(
                      child: MessageBubble(
                        message: failedMessage,
                        associatedUserPrompt: 'Original prompt that failed',
                        onResendPrompt: () {},
                        onMovePromptToComposer: () {
                          container
                              .read(composerProvider.notifier)
                              .movePromptToInput('Original prompt that failed');
                        },
                      ),
                    ),
                    ChatComposer(
                      isStreaming: false,
                      totalContextTokens: 256,
                      onSubmit: (prompt) {
                        submittedPrompt = prompt;
                      },
                      onStop: () {},
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Verify initial composer text is our existing draft
        expect(find.text('My existing draft in composer'), findsOneWidget);

        // Tap the Edit button next to Resend on the failed message
        final editBtn = find.byKey(
          const Key('edit_failed_prompt_msg_failed_1'),
        );
        expect(editBtn, findsOneWidget);
        await tester.tap(editBtn);
        await tester.pumpAndSettle();

        // 1. Composer input panel now contains 'Original prompt that failed'
        expect(
          container.read(composerProvider).text,
          equals('Original prompt that failed'),
        );
        expect(find.text('Original prompt that failed'), findsOneWidget);

        // 2. Previous draft ('My existing draft in composer') was stashed in backlog
        expect(
          container.read(composerProvider).backlogEntries,
          contains('My existing draft in composer'),
        );
        expect(
          find.byKey(const Key('composer_prompt_history_pill')),
          findsOneWidget,
        );

        // 3. Send the edited prompt
        final sendBtn = find.byIcon(Icons.send);
        await tester.tap(sendBtn);
        await tester.pumpAndSettle();

        expect(submittedPrompt, equals('Original prompt that failed'));

        // 4. Stashed draft ('My existing draft in composer') automatically reappears in composer!
        expect(
          container.read(composerProvider).text,
          equals('My existing draft in composer'),
        );
        expect(find.text('My existing draft in composer'), findsOneWidget);
      },
    );

    testWidgets(
      'Pulling up/down on tokens used (ContextBudgetBar) scrolls through backlog entries',
      (WidgetTester tester) async {
        final container = ProviderContainer(
          overrides: [
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
        );
        addTearDown(container.dispose);

        final notifier = container.read(composerProvider.notifier);
        notifier.updateText('Draft A');
        notifier.movePromptToInput('Draft B');
        notifier.movePromptToInput('Draft C');

        // Current text is Draft C, backlog has [Draft B, Draft A]
        expect(container.read(composerProvider).text, equals('Draft C'));
        expect(
          container.read(composerProvider).backlogEntries,
          equals(['Draft B', 'Draft A']),
        );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 512,
                  onSubmit: (_) {},
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final tokensUsedBar = find.byKey(
          const Key('context_budget_bar_gesture'),
        );
        expect(tokensUsedBar, findsOneWidget);

        // Pull UP (negative dy) on tokens used -> scrolls backlog up to Draft B
        await tester.drag(tokensUsedBar, const Offset(0, -30));
        await tester.pumpAndSettle();

        expect(container.read(composerProvider).text, equals('Draft B'));

        // Pull DOWN (positive dy) on tokens used -> scrolls backlog down back to Draft C
        await tester.drag(tokensUsedBar, const Offset(0, 30));
        await tester.pumpAndSettle();

        expect(container.read(composerProvider).text, equals('Draft C'));
      },
    );

    testWidgets(
      'MessageActionsBar Edit icon button moves prompt down to composer input panel and stashes active draft',
      (WidgetTester tester) async {
        final container = ProviderContainer(
          overrides: [
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
        );
        addTearDown(container.dispose);

        // User already has draft input in composer
        container
            .read(composerProvider.notifier)
            .updateText('Unfinished draft');

        final userMessage = ChatMessage(
          id: 'msg_user_1',
          role: MessageRole.user,
          content: 'Please benchmark the Vulkan QMV kernel',
          createdAt: DateTime.now(),
        );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: Column(
                  children: [
                    Expanded(child: MessageBubble(message: userMessage)),
                    ChatComposer(
                      isStreaming: false,
                      totalContextTokens: 128,
                      onSubmit: (_) {},
                      onStop: () {},
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final editActionBtn = find.byKey(
          const Key('edit_message_to_composer_msg_user_1'),
        );
        // Actions are hidden until the bubble is tapped
        expect(editActionBtn, findsNothing);

        // Tapping the bubble reveals all message action buttons
        await tester.tap(find.byKey(const Key('toggle_actions_msg_user_1')));
        await tester.pumpAndSettle();
        expect(editActionBtn, findsOneWidget);
        expect(
            find.byKey(const Key('share_message_msg_user_1')), findsOneWidget);

        // Tapping outside the bubble (e.g. on the composer) hides the actions again
        await tester.tap(find.byType(ChatComposer));
        await tester.pumpAndSettle();
        expect(editActionBtn, findsNothing);

        // Tap bubble again and invoke edit-to-composer
        await tester.tap(find.byKey(const Key('toggle_actions_msg_user_1')));
        await tester.pumpAndSettle();
        expect(editActionBtn, findsOneWidget);
        await tester.tap(editActionBtn);
        await tester.pumpAndSettle();

        expect(
          container.read(composerProvider).text,
          equals('Please benchmark the Vulkan QMV kernel'),
        );
        expect(
          container.read(composerProvider).backlogEntries,
          contains('Unfinished draft'),
        );
      },
    );

    testWidgets(
      'Mobile composer collapses attachment, mic, and slash buttons behind > when typing and unfolds on tap',
      (tester) async {
        tester.view.physicalSize = const Size(390 * 3, 844 * 3);
        tester.view.devicePixelRatio = 3.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 64,
                  onSubmit: (_) {},
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Initially all three buttons are visible and > unfold button is not
        expect(find.byIcon(Icons.attach_file), findsOneWidget);
        expect(find.byIcon(Icons.mic_none_rounded), findsOneWidget);
        expect(
          find.byKey(const ValueKey<String>('composer_quick_slash_button')),
          findsOneWidget,
        );
        expect(
          find.byKey(const ValueKey<String>('composer_unfold_actions_button')),
          findsNothing,
        );

        // Start typing: buttons collapse behind >
        await tester.enterText(find.byType(TextField), 'Hello world');
        await tester.pumpAndSettle();

        expect(find.byIcon(Icons.attach_file), findsNothing);
        expect(find.byIcon(Icons.mic_none_rounded), findsNothing);
        expect(
          find.byKey(const ValueKey<String>('composer_quick_slash_button')),
          findsNothing,
        );
        final unfoldBtn = find.byKey(
          const ValueKey<String>('composer_unfold_actions_button'),
        );
        expect(unfoldBtn, findsOneWidget);

        // Tap > to unfold the buttons again while keeping text
        await tester.tap(unfoldBtn);
        await tester.pumpAndSettle();

        expect(find.byIcon(Icons.attach_file), findsOneWidget);
        expect(find.byIcon(Icons.mic_none_rounded), findsOneWidget);
        expect(
          find.byKey(const ValueKey<String>('composer_quick_slash_button')),
          findsOneWidget,
        );

        // When unfolded, all 3 SVG actions render directly without a 4th < collapse button
        expect(
          find.byKey(const ValueKey<String>('composer_fold_actions_button')),
          findsNothing,
        );
        expect(
          find.byKey(const ValueKey<String>(ComposerConstants.attachButtonKey)),
          findsOneWidget,
        );
        expect(
          find.byKey(const ValueKey<String>(ComposerConstants.voiceButtonKey)),
          findsOneWidget,
        );

        // Use the / slash command button directly:
        // must ADD the command without replacing 'Hello world', and fold back behind >
        await tester.tap(
          find.byKey(const ValueKey<String>('composer_quick_slash_button')),
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('slash_command_item_model')));
        await tester.pumpAndSettle();

        final textField = tester.widget<TextField>(find.byType(TextField));
        expect(textField.controller?.text, equals('Hello world /model '));
        expect(unfoldBtn, findsOneWidget);
        expect(
          find.byKey(const ValueKey<String>('composer_quick_slash_button')),
          findsNothing,
        );
      },
    );
  });
}
