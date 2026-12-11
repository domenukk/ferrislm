import 'package:ferrislm_app/src/core/markdown/flm_markdown_view.dart';
import 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

const String _kMarkdown = '**Bold** reply with `code`';

Widget _host(Widget child) => MaterialApp(home: Scaffold(body: child));

void main() {
  group('FlmMarkdownDocumentView degrades when Rust parser is unavailable', () {
    setUp(() {
      RustMarkdownBridge.clearCaches();
      RustMarkdownBridge.debugSimulateParserUnavailable = true;
    });

    tearDown(() {
      RustMarkdownBridge.debugSimulateParserUnavailable = false;
      RustMarkdownBridge.clearCaches();
    });

    testWidgets('renders raw text as selectable plain text without throwing',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        _host(const FlmMarkdownDocumentView(markdown: _kMarkdown)),
      );

      expect(tester.takeException(), isNull);
      expect(find.widgetWithText(SelectableText, _kMarkdown), findsOneWidget);
    });

    testWidgets('streaming updates keep rendering without throwing',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        _host(
          const FlmMarkdownDocumentView(
            markdown: '**Bo',
            isStreaming: true,
            debounceDuration: Duration.zero,
          ),
        ),
      );
      await tester.pumpWidget(
        _host(
          const FlmMarkdownDocumentView(
            markdown: _kMarkdown,
            isStreaming: true,
            debounceDuration: Duration.zero,
          ),
        ),
      );

      expect(tester.takeException(), isNull);
      expect(find.widgetWithText(SelectableText, _kMarkdown), findsOneWidget);
    });
  });
}
