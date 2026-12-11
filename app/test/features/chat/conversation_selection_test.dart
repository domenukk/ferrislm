import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/code_block_view.dart';
import 'package:ferrislm_app/src/features/chat/presentation/markdown_renderer.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_list_view.dart';
import 'package:ferrislm_app/src/features/reasoning/models/reasoning_state.dart';
import 'package:ferrislm_app/src/features/reasoning/presentation/reasoning_card.dart';

const String _userPrompt = 'Explain Rust ownership in one paragraph.';
const String _assistantReply = '''
Ownership is a **compile-time** discipline.

```rust
fn main() { let s = String::from("hi"); }
```

It removes the need for a garbage collector.''';

final DateTime _fixedTimestamp = DateTime.utc(2026, 9, 16);

ChatMessage _userMessage() => ChatMessage(
      id: 'msg_user_1',
      role: MessageRole.user,
      content: _userPrompt,
      createdAt: _fixedTimestamp,
    );

ChatMessage _assistantMessage() => ChatMessage(
      id: 'msg_assistant_1',
      role: MessageRole.assistant,
      content: _assistantReply,
      createdAt: _fixedTimestamp,
    );

Future<void> _pumpConversation(WidgetTester tester) async {
  final scrollController = ScrollController();
  addTearDown(scrollController.dispose);

  await tester.pumpWidget(
    ProviderScope(
      child: MaterialApp(
        home: Scaffold(
          body: MessageListView(
            messages: <ChatMessage>[_userMessage(), _assistantMessage()],
            scrollController: scrollController,
          ),
        ),
      ),
    ),
  );
  await tester.pumpAndSettle();
}

void main() {
  group('Conversation text selection', () {
    testWidgets('the whole message list lives inside a single SelectionArea', (
      tester,
    ) async {
      await _pumpConversation(tester);

      expect(find.byType(SelectionArea), findsOneWidget);
      // The SelectionArea must wrap the list, not an individual bubble.
      expect(
        find.descendant(
          of: find.byType(SelectionArea),
          matching: find.byType(MessageBubble),
        ),
        findsNWidgets(2),
      );
    });

    testWidgets('no nested SelectableText islands fragment the selection', (
      tester,
    ) async {
      await _pumpConversation(tester);

      expect(find.byType(SelectableText), findsNothing);
    });

    testWidgets(
      'message body, code block and reasoning render selectable text',
      (tester) async {
        await _pumpConversation(tester);

        expect(find.byType(StreamingMarkdownRenderer), findsNWidgets(2));
        expect(find.byType(CodeBlockView), findsOneWidget);
        expect(find.text(_userPrompt), findsOneWidget);
      },
    );

    testWidgets('a reasoning trace is selectable rather than its own island', (
      tester,
    ) async {
      await tester.pumpWidget(
        const ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: SelectionArea(
                child: ReasoningCard(
                  reasoning: ReasoningState(
                    text: 'Weighing two candidate routings.',
                    isGenerating: false,
                    isCollapsed: false,
                  ),
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byType(SelectableText), findsNothing);
    });
    testWidgets('select-all then copy puts the conversation on the clipboard', (
      tester,
    ) async {
      final copied = <String>[];
      tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
        SystemChannels.platform,
        (call) async {
          if (call.method == 'Clipboard.setData') {
            final args = call.arguments as Map<Object?, Object?>;
            copied.add(args['text']! as String);
          }
          return null;
        },
      );
      addTearDown(
        () => tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
          SystemChannels.platform,
          null,
        ),
      );

      await _pumpConversation(tester);

      // Focus the selectable region by tapping the rendered message text.
      await tester.tap(find.text(_userPrompt));
      await tester.pumpAndSettle();

      await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
      await tester.sendKeyEvent(LogicalKeyboardKey.keyA);
      await tester.sendKeyEvent(LogicalKeyboardKey.keyC);
      await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
      await tester.pumpAndSettle();

      expect(
        copied,
        isNotEmpty,
        reason: 'Ctrl+A / Ctrl+C must copy the selected conversation',
      );
      expect(copied.last, contains(_userPrompt));
    });

    testWidgets(
      'vertical scroll drag does not trigger accidental text selection or toggle action bars',
      (tester) async {
        final scrollController = ScrollController();
        addTearDown(scrollController.dispose);

        final messages = List<ChatMessage>.generate(
          16,
          (i) => ChatMessage(
            id: 'msg_$i',
            role: i.isEven ? MessageRole.user : MessageRole.assistant,
            content: 'Message turn #$i with multiline content.\n' * 4,
            createdAt: _fixedTimestamp,
          ),
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  height: 400,
                  child: MessageListView(
                    messages: messages,
                    scrollController: scrollController,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Perform a slow touch-down + vertical scroll drag (simulating reading then scrolling).
        final TestGesture gesture = await tester.startGesture(
          const Offset(200, 300),
        );
        await tester.pump(const Duration(milliseconds: 120));
        await gesture.moveBy(const Offset(0, -12.0));
        await tester.pump(const Duration(milliseconds: 420));
        await gesture.moveBy(const Offset(0, -160.0));
        await gesture.up();
        await tester.pumpAndSettle();

        expect(
          scrollController.offset,
          greaterThan(50.0),
          reason: 'Vertical drag must scroll the message list',
        );
        final SelectableRegionState regionState = tester.state(
          find.byType(SelectableRegion),
        );
        expect(
          regionState.selectionOverlay?.toolbarIsVisible ?? false,
          isFalse,
          reason: 'Scrolling must not pop up the text selection toolbar',
        );
      },
    );
  });
}
