import 'package:ferrislm_app/src/core/markdown/flm_inline_code_span_chip.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_message_bubble.dart';
import 'package:ferrislm_app/src/features/chat/presentation/code_block_view.dart';
import 'package:ferrislm_app/src/features/chat/presentation/markdown_renderer.dart';
import 'package:ferrislm_app/src/features/chat/presentation/typing_caret.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('StreamingMarkdownRenderer and inline markdown span verification', () {
    testWidgets(
        'renders inline code with backticks in headers during streaming',
        (WidgetTester tester) async {
      const String text = '### Step 1: Run `cargo check` now';
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: StreamingMarkdownRenderer(content: text, isStreaming: true),
          ),
        ),
      );
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 50));

      expect(
        find.textContaining('`cargo check`'),
        findsNothing,
        reason: 'Raw backticks should not appear in rendered header',
      );
      expect(find.text('cargo check'), findsOneWidget);
    });

    testWidgets(
        'renders inline code with backticks in blockquotes during streaming',
        (WidgetTester tester) async {
      const String text = '> Note: Run `cargo check` first';
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: StreamingMarkdownRenderer(content: text, isStreaming: true),
          ),
        ),
      );
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 50));

      expect(
        find.textContaining('`cargo check`'),
        findsNothing,
        reason: 'Raw backticks should not appear in rendered blockquote',
      );
      expect(find.text('cargo check'), findsOneWidget);
    });

    testWidgets('renders inline code in ordered lists during streaming',
        (WidgetTester tester) async {
      const String text =
          '1. Run `cargo check` first\n2. Run `cargo test` next';
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: StreamingMarkdownRenderer(content: text, isStreaming: true),
          ),
        ),
      );
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 50));

      expect(
        find.textContaining('`cargo check`'),
        findsNothing,
        reason: 'Raw backticks should not appear in numbered list item',
      );
      expect(find.text('cargo check'), findsOneWidget);
      expect(find.text('cargo test'), findsOneWidget);
    });

    testWidgets('renders single-line fenced code block during streaming',
        (WidgetTester tester) async {
      const String text = '```rust fn main() {}```';
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: StreamingMarkdownRenderer(content: text, isStreaming: true),
          ),
        ),
      );
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 50));

      expect(find.byType(CodeBlockView), findsOneWidget);
    });

    testWidgets('renders double-backtick inline code',
        (WidgetTester tester) async {
      const String text = 'Here is ``some ` code`` inline';
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: StreamingMarkdownRenderer(content: text, isStreaming: true),
          ),
        ),
      );
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 50));

      expect(
        find.textContaining('``some ` code``'),
        findsNothing,
        reason: 'Raw double backticks should not appear in rendered text',
      );
      expect(find.text('some ` code'), findsOneWidget);
    });

    testWidgets(
        'ChatMessageBubble renders markdown code blocks and inline code',
        (WidgetTester tester) async {
      final ChatMessage message = ChatMessage(
        id: 'msg_test_inline_md_1',
        role: MessageRole.assistant,
        content:
            'Here is `inline code` and a block:\n```rust\nfn main() {}\n```',
        createdAt: DateTime.now(),
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ChatMessageBubble(message: message),
          ),
        ),
      );
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 50));

      expect(
        find.textContaining('`inline code`'),
        findsNothing,
        reason: 'Raw backticks should not appear in ChatMessageBubble',
      );
      expect(find.text('inline code'), findsOneWidget);
      expect(find.byType(CodeBlockView), findsOneWidget);
    });

    testWidgets(
        'FlmInlineCodeSpanChip renders without unconstrained flex errors',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Center(
              child: IntrinsicWidth(
                child: Text.rich(
                  TextSpan(
                    children: <InlineSpan>[
                      const TextSpan(text: 'Testing: '),
                      WidgetSpan(
                        child: FlmInlineCodeSpanChip(
                          code: 'src/main.rs',
                          isFileRef: true,
                          codeBg: Colors.grey,
                          codeBorder: Colors.black,
                          codeFg: Colors.white,
                        ),
                      ),
                      const TextSpan(text: ' and '),
                      WidgetSpan(
                        child: FlmInlineCodeSpanChip(
                          code: 'cargo_check',
                          isFileRef: false,
                          codeBg: Colors.grey,
                          codeBorder: Colors.black,
                          codeFg: Colors.white,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 50));

      expect(find.text('main.rs'), findsOneWidget);
      expect(find.text('cargo_check'), findsOneWidget);
    });

    testWidgets(
        'StreamingMarkdownRenderer renders TypingCaret at tail during active streaming',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: StreamingMarkdownRenderer(
              content: 'Generating response with `code`',
              isStreaming: true,
            ),
          ),
        ),
      );
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 50));

      expect(find.byType(TypingCaret), findsOneWidget);

      // Completed state removes TypingCaret
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: StreamingMarkdownRenderer(
              content: 'Generating response with `code`',
              isStreaming: false,
            ),
          ),
        ),
      );
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 50));

      expect(find.byType(TypingCaret), findsNothing);
    });

    testWidgets(
        'StreamingMarkdownRenderer renders TypingCaret when content is empty during streaming',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: StreamingMarkdownRenderer(
              content: '',
              isStreaming: true,
            ),
          ),
        ),
      );
      await tester.pump();

      expect(find.byType(TypingCaret), findsOneWidget);
    });
  });
}
