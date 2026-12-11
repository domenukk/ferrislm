import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/composer/models/trajectory_ref.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/presentation/trajectory_ref_chip.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/reasoning/models/reasoning_state.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('TrajectoryRef Model & Handle Extraction', () {
    test(
        'extractHandles parses @turn, @msg, @think, @tool, and @artifact tokens',
        () {
      const prompt =
          'Can you check why @turn:1 and @think:msg_42 conflicted with @tool:call_99 and @artifact:spec_doc@v2? Also see @msg:node_7#L10-L25.';
      final handles = TrajectoryRef.extractHandles(prompt);

      expect(
        handles,
        equals(<String>[
          '@turn:1',
          '@think:msg_42',
          '@tool:call_99',
          '@artifact:spec_doc@v2',
          '@msg:node_7#L10-L25',
        ]),
      );
    });

    test(
      'factory constructors create canonical handles and concise snippets',
      () {
        final msgRef = TrajectoryRef.message(
          messageId: 'm_101',
          roleName: "user",
          turnNumber: 3,
          content: 'Line 1\nLine 2\nLine 3\nLine 4',
        );
        expect(msgRef.handle, equals('@turn:3'));
        expect(msgRef.kind, equals(TrajectoryRefKind.message));
        expect(msgRef.title, equals('Turn #3 (user)'));

        final thinkRef = TrajectoryRef.thought(
          messageId: 'm_101',
          turnNumber: 3,
          reasoningText: 'First analyze the memory layout, then check bounds.',
        );
        expect(thinkRef.handle, equals('@think:m_101'));
        expect(thinkRef.kind, equals(TrajectoryRefKind.thought));

        final toolRef = TrajectoryRef.toolCall(
          toolCallId: 'call_abc',
          toolName: 'run_shell',
          summary: '{"cmd": "cargo check"}',
        );
        expect(toolRef.handle, equals('@tool:call_abc'));
        expect(toolRef.kind, equals(TrajectoryRefKind.toolCall));

        final artRef = TrajectoryRef.artifact(
          artifactId: 'art_rust',
          title: 'kernel_exploit.rs',
          version: 2,
          content: 'fn main() {}',
        );
        expect(artRef.handle, equals('@artifact:art_rust@v2'));
        expect(artRef.kind, equals(TrajectoryRefKind.artifact));
      },
    );
  });

  group('ComposerNotifier Trajectory Reference State', () {
    test(
      'prefillQuote adds TrajectoryRef chip instead of mutating raw text input',
      () {
        final container = ProviderContainer();
        addTearDown(container.dispose);

        final notifier = container.read(composerProvider.notifier);
        notifier.updateText('Initial draft');
        notifier.prefillQuote(
          'A very long message from the assistant that should not pollute the text field.',
          messageId: 'msg_9',
          turnNumber: 2,
        );

        final state = container.read(composerProvider);
        expect(state.text, equals('Initial draft'));
        expect(state.references.length, equals(1));
        expect(state.references.first.handle, equals('@turn:2'));

        final submission = state.buildSubmissionPrompt();
        expect(submission, equals('@turn:2\nInitial draft'));
      },
    );

    test(
      'addReference deduplicates by handle and removeReference removes item',
      () {
        final container = ProviderContainer();
        addTearDown(container.dispose);

        final notifier = container.read(composerProvider.notifier);
        final toolRef = TrajectoryRef.toolCall(
          toolCallId: 'call_1',
          toolName: 'search_code',
          summary: 'Found 3 matches',
        );

        notifier.addReference(toolRef);
        notifier.addReference(toolRef);
        expect(container.read(composerProvider).references.length, equals(1));

        notifier.removeReference('@tool:call_1');
        expect(container.read(composerProvider).references, isEmpty);
      },
    );
  });

  group('ChatComposer & MessageBubble Trajectory UI Integration', () {
    testWidgets(
      'ChatComposer renders TrajectoryRefChips, previews on tap, and submits @ref prompt',
      (WidgetTester tester) async {
        String? submittedText;
        final container = ProviderContainer();
        addTearDown(container.dispose);

        container.read(composerProvider.notifier).addReference(
              TrajectoryRef.toolCall(
                toolCallId: 'call_77',
                toolName: 'read_file',
                summary: 'Read file src/main.rs:1-50',
              ),
            );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 120,
                  onSubmit: (text) => submittedText = text,
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Verify chip is rendered in tray
        expect(find.byType(TrajectoryRefChip), findsOneWidget);
        expect(find.text('read_file'), findsOneWidget);

        // Tap chip to open preview dialog
        await tester.tap(find.text('read_file'));
        await tester.pumpAndSettle();

        expect(find.byType(TrajectoryRefPreviewDialog), findsOneWidget);
        expect(
          find.text('Read file src/main.rs:1-50'),
          findsOneWidget,
        );

        // Dismiss dialog
        await tester.tap(find.text(StringConstants.ok));
        await tester.pumpAndSettle();

        // Enter text and submit
        await tester.enterText(
          find.byType(TextField),
          'Please explain this code',
        );
        await tester.pump();

        await tester.tap(find.byIcon(Icons.send));
        await tester.pumpAndSettle();

        expect(
          submittedText,
          equals('@tool:call_77\nPlease explain this code'),
        );
        // Composer tray should be cleared after submit
        expect(container.read(composerProvider).references, isEmpty);
      },
    );

    testWidgets(
      'MessageBubble renders inline TrajectoryRefBadges and wires Reference buttons on ReasoningCard and ToolCard',
      (WidgetTester tester) async {
        final container = ProviderContainer();
        addTearDown(container.dispose);

        final message = ChatMessage(
          id: 'msg_test_1',
          role: MessageRole.assistant,
          content:
              'Based on @turn:1 and @tool:call_5, the vulnerability is confirmed.',
          reasoning: const ReasoningState(
            text: 'Checking pointer arithmetic in packet parser.',
            isCollapsed: false,
            tokenCount: 24,
          ),
          tools: const <ToolExecution>[
            ToolExecution(
              id: 'call_5',
              name: 'check_bounds',
              rawArgs: '{"offset": 128}',
              lifecycle: ToolLifecycleState.done,
            ),
          ],
          createdAt: DateTime(2026, 9, 16),
        );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: MessageBubble(message: message, turnNumber: 2),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Verify inline TrajectoryRefBadges are rendered at the top of the bubble
        expect(find.byType(TrajectoryRefBadge), findsNWidgets(2));
        expect(find.text('Turn #1'), findsOneWidget);
        expect(find.text('Tool · call_5'), findsOneWidget);

        // Tap Reference Thought button on ReasoningCard
        final refThoughtBtn = find.byTooltip(StringConstants.referenceThought);
        expect(refThoughtBtn, findsOneWidget);
        await tester.tap(refThoughtBtn);
        await tester.pump();

        expect(
          container
              .read(composerProvider)
              .references
              .any((r) => r.handle == '@think:msg_test_1'),
          isTrue,
        );

        // Tap Reference Tool button on ToolCard
        final refToolBtn = find.byTooltip(StringConstants.referenceTool);
        expect(refToolBtn, findsOneWidget);
        await tester.tap(refToolBtn);
        await tester.pump();

        expect(
          container
              .read(composerProvider)
              .references
              .any((r) => r.handle == '@tool:call_5'),
          isTrue,
        );

        // Tap assistant bubble prose area (avoiding inline TrajectoryRefBadge InkWell) to reveal MessageActionsBar
        final Finder bubbleToggleFinder =
            find.byKey(const Key('toggle_actions_msg_test_1'));
        await tester.tapAt(
          tester.getTopLeft(bubbleToggleFinder) + const Offset(10, 10),
        );
        await tester.pumpAndSettle();

        final quoteBtn = find.byTooltip(StringConstants.quoteReply);
        expect(quoteBtn, findsOneWidget);
        await tester.tap(quoteBtn);
        await tester.pump();

        expect(
          container
              .read(composerProvider)
              .references
              .any((r) => r.handle == '@turn:2'),
          isTrue,
        );
      },
    );
  });
}
