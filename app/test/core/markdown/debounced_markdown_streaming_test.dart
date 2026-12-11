import 'package:ferrislm_app/src/core/markdown/flm_markdown_view.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('Debounced Markdown Streaming (L152.E.3)', () {
    testWidgets(
        '100 rapid token additions trigger <= 5 AST rebuilds while streaming',
        (WidgetTester tester) async {
      String currentText = 'Initial prefix: ';
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: FlmMarkdownDocumentView(
              markdown: currentText,
              isStreaming: true,
              debounceDuration: const Duration(milliseconds: 16),
            ),
          ),
        ),
      );

      final stateFinder = find.byType(FlmMarkdownDocumentView);
      expect(stateFinder, findsOneWidget);

      FlmMarkdownDocumentViewState state =
          tester.state<FlmMarkdownDocumentViewState>(stateFinder);
      expect(state.parseCount, equals(1));

      // Rapidly simulate 100 token emissions in tight bursts (4 refresh frames)
      for (int i = 0; i < 100; i++) {
        currentText += ' token_$i';
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: FlmMarkdownDocumentView(
                markdown: currentText,
                isStreaming: true,
                debounceDuration: const Duration(milliseconds: 16),
              ),
            ),
          ),
        );
        if (i % 25 == 0) {
          await tester.pump(const Duration(milliseconds: 16));
        } else {
          await tester.pump();
        }
      }

      state = tester.state<FlmMarkdownDocumentViewState>(stateFinder);
      // Verify that 100 rapid token updates triggered <= 5 AST rebuilds
      expect(state.parseCount, lessThanOrEqualTo(5));

      // Settle stream completion by setting isStreaming: false
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: FlmMarkdownDocumentView(
              markdown: currentText,
              isStreaming: false,
              debounceDuration: const Duration(milliseconds: 16),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byType(FlmMarkdownDocumentView), findsOneWidget);
    });

    testWidgets('Gate R: disabling debounce causes parse on every token update',
        (WidgetTester tester) async {
      String currentText = 'Gate R test: ';
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: FlmMarkdownDocumentView(
              markdown: currentText,
              isStreaming: true,
              debounceDuration: Duration.zero,
            ),
          ),
        ),
      );

      final stateFinder = find.byType(FlmMarkdownDocumentView);
      FlmMarkdownDocumentViewState state =
          tester.state<FlmMarkdownDocumentViewState>(stateFinder);
      expect(state.parseCount, equals(1));

      // Append 10 tokens with zero debounce duration
      for (int i = 0; i < 10; i++) {
        currentText += ' item_$i';
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: FlmMarkdownDocumentView(
                markdown: currentText,
                isStreaming: true,
                debounceDuration: Duration.zero,
              ),
            ),
          ),
        );
        await tester.pump();
      }

      state = tester.state<FlmMarkdownDocumentViewState>(stateFinder);
      // Without debounce, each of the 10 updates triggers an immediate re-parse (1 + 10 = 11)
      expect(state.parseCount, equals(11));

      // Now restore debounce duration and verify it restricts parse count
      for (int i = 0; i < 10; i++) {
        currentText += ' debounced_$i';
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: FlmMarkdownDocumentView(
                markdown: currentText,
                isStreaming: true,
                debounceDuration: const Duration(milliseconds: 32),
              ),
            ),
          ),
        );
        await tester.pump(const Duration(milliseconds: 1));
      }

      state = tester.state<FlmMarkdownDocumentViewState>(stateFinder);
      // With debounce restored, the 10 additions do not cause 10 additional parses
      expect(state.parseCount, lessThan(20));
    });
  });
}
