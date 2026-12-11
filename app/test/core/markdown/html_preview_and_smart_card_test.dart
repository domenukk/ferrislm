import 'package:ferrislm_app/src/core/markdown/flm_code_block_header.dart';
import 'package:ferrislm_app/src/core/markdown/html_fence_preview_modal.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_message_bubble.dart';
import 'package:ferrislm_app/src/features/chat/presentation/grounded_smart_card.dart';
import 'package:ferrislm_app/src/features/chat/presentation/inference_waiting_indicator.dart';
import 'package:ferrislm_app/src/features/reasoning/models/reasoning_state.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('HtmlFencePreviewHelper', () {
    test('accepts complete HTML, HTM, SVG, and matching filenames', () {
      expect(
        HtmlFencePreviewHelper.isPreviewableHtml(
          language: 'html',
          code: '<!DOCTYPE html><html><body><h1>Hi</h1></body></html>',
        ),
        isTrue,
      );
      expect(
        HtmlFencePreviewHelper.isPreviewableHtml(
          language: 'index.htm',
          code: '<div><p>Snippet</p></div>',
        ),
        isTrue,
      );
      expect(
        HtmlFencePreviewHelper.isPreviewableHtml(
          language: 'svg',
          code: '<svg viewBox="0 0 10 10"><circle cx="5" cy="5" r="4"/></svg>',
        ),
        isTrue,
      );
      expect(
        HtmlFencePreviewHelper.isPreviewableHtml(
          language: 'diagram.svg',
          code: '<svg width="16" height="16"/>',
        ),
        isTrue,
      );
      expect(
        HtmlFencePreviewHelper.prepareSandboxedHtml('<svg><rect/></svg>'),
        contains('<!DOCTYPE html>'),
      );
    });

    test('rejects partial, empty, comment-only, and non-HTML snippets', () {
      expect(
          HtmlFencePreviewHelper.isPreviewableHtml(
              language: 'html', code: '   '),
          isFalse);
      expect(
          HtmlFencePreviewHelper.isPreviewableHtml(
              language: 'html', code: '<div>'),
          isFalse);
      expect(
        HtmlFencePreviewHelper.isPreviewableHtml(
            language: 'html', code: '<!-- stub -->'),
        isFalse,
      );
      expect(
        HtmlFencePreviewHelper.isPreviewableHtml(
            language: 'svg', code: '<svg><circle r="4"/>'),
        isFalse,
      );
      expect(
        HtmlFencePreviewHelper.isPreviewableHtml(
            language: 'rust', code: '<div>Hello</div>'),
        isFalse,
      );
    });
  });

  group('FlmCodeBlockHeader & HtmlFencePreviewModal', () {
    testWidgets('renders borderless icon-only preview button iff callback set',
        (
      WidgetTester tester,
    ) async {
      bool previewTapped = false;
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: FlmCodeBlockHeader(
              lineCount: 4,
              filenameOrLang: 'html',
              code: '<div>Hello</div>',
              embeddedInWorkbench: false,
              canRun: false,
              canSaveToWorkspace: false,
              wrapEnabled: true,
              onRun: null,
              onSaveToWorkspace: null,
              onExpand: null,
              onToggleWordWrap: null,
              onPreviewHtml: () => previewTapped = true,
            ),
          ),
        ),
      );

      final Finder btn = find.byKey(const Key('code_preview_html_button'));
      expect(btn, findsOneWidget);
      expect(
        find.descendant(
            of: btn, matching: find.byIcon(Icons.visibility_outlined)),
        findsOneWidget,
      );
      expect(
          find.descendant(of: btn, matching: find.byType(Text)), findsNothing);
      expect(find.byTooltip('Preview HTML'), findsOneWidget);
      await tester.tap(btn);
      expect(previewTapped, isTrue);

      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: FlmCodeBlockHeader(
              lineCount: 4,
              filenameOrLang: 'rust',
              code: 'fn main() {}',
              embeddedInWorkbench: false,
              canRun: false,
              canSaveToWorkspace: false,
              wrapEnabled: true,
              onRun: null,
              onSaveToWorkspace: null,
              onExpand: null,
              onToggleWordWrap: null,
            ),
          ),
        ),
      );
      expect(btn, findsNothing);
    });

    testWidgets('modal displays honest unavailability notice on non-Web host', (
      WidgetTester tester,
    ) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Builder(
            builder: (BuildContext context) => Scaffold(
              body: TextButton(
                onPressed: () => showHtmlFencePreviewModal(
                  context,
                  html: '<html><body><p>Preview</p></body></html>',
                  title: 'demo.html',
                ),
                child: const Text('Open'),
              ),
            ),
          ),
        ),
      );

      await tester.tap(find.text('Open'));
      await tester.pumpAndSettle();
      expect(find.text('demo.html'), findsOneWidget);
      expect(find.byKey(const Key('html_fence_preview_unavailable_notice')),
          findsOneWidget);

      await tester
          .tap(find.byKey(const Key('html_fence_preview_close_button')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('html_fence_preview_modal')), findsNothing);
    });
  });

  group('GroundedSmartCardValidator & GroundedSmartCardView', () {
    const String sampleCardJson = '''
{
  "kind": "price",
  "title": "Cloud Storage Plan",
  "subtitle": "Annual billing",
  "metrics": [
    {"label": "Monthly Price", "value": "\$12.99", "unit": "USD"},
    {"label": "Quota", "value": "1,240", "unit": "GB"},
    {"label": "Discount", "value": "4.5%"}
  ],
  "actions": [{"label": "Pricing", "url": "https://example.com/pricing"}]
}
''';

    test('verifies grounded numbers with comma/whitespace normalization', () {
      const String source =
          'Plan costs 12.99 per month with 1240 GB storage and 4.5 % off.';
      final SmartCardParseResult res =
          GroundedSmartCardValidator.parseAndValidate(
        sampleCardJson,
        groundingSourceText: source,
      );
      expect(res, isA<SmartCardValid>());
      final SmartCardValid valid = res as SmartCardValid;
      expect(valid.data.kind, SmartCardKind.price);
      expect(valid.groundingStatus, SmartCardGroundingStatus.verified);
      expect(valid.data.metrics.length, 3);
    });

    test('rejects hallucinated or partial-digit numbers loudly', () {
      const String source =
          'Plan costs 112.99 per month with 1,240 GB storage and 9.5% off.';
      final SmartCardParseResult res =
          GroundedSmartCardValidator.parseAndValidate(
        sampleCardJson,
        groundingSourceText: source,
      );
      expect(res, isA<SmartCardUnverifiedNumbers>());
      final SmartCardUnverifiedNumbers bad = res as SmartCardUnverifiedNumbers;
      expect(
          bad.unverifiedTokens, containsAll(const <String>['12.99', '4.5%']));
      expect(bad.unverifiedTokens, isNot(contains('1,240')));
    });

    test('returns InvalidJson for malformed JSON or unknown kind', () {
      expect(GroundedSmartCardValidator.parseAndValidate('{bad json'),
          isA<SmartCardInvalidJson>());
      expect(
        GroundedSmartCardValidator.parseAndValidate(
            '{"kind":"unknown_kind","title":"Test"}'),
        isA<SmartCardInvalidJson>(),
      );
    });

    test('marks card Unverified when groundingSourceText is absent', () {
      final SmartCardParseResult res =
          GroundedSmartCardValidator.parseAndValidate(sampleCardJson);
      expect(res, isA<SmartCardValid>());
      expect((res as SmartCardValid).groundingStatus,
          SmartCardGroundingStatus.unverified);
    });

    testWidgets(
        'hides unverified numbers and shows honest status per grounding state',
        (
      WidgetTester tester,
    ) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: GroundedSmartCardView(
              rawJson: sampleCardJson,
              groundingSourceText: 'Only 1,240 GB was reported in source.',
            ),
          ),
        ),
      );
      expect(find.byKey(GroundedSmartCardView.cardKey), findsNothing);
      expect(find.byKey(GroundedSmartCardView.unverifiedNumbersNoticeKey),
          findsOneWidget);
      expect(find.text('Unverified source numbers'), findsOneWidget);

      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: GroundedSmartCardView(
              rawJson: sampleCardJson,
              groundingSourceText:
                  'Price 12.99, quota 1,240 GB, discount 4.5%.',
            ),
          ),
        ),
      );
      expect(find.byKey(GroundedSmartCardView.cardKey), findsOneWidget);
      expect(find.text('Verified'), findsOneWidget);

      await tester.pumpWidget(
        const MaterialApp(
            home:
                Scaffold(body: GroundedSmartCardView(rawJson: sampleCardJson))),
      );
      expect(find.byKey(GroundedSmartCardView.cardKey), findsOneWidget);
      expect(find.text('Unverified'), findsOneWidget);
      expect(find.text('Verified'), findsNothing);
    });
  });

  group('Fixed-height live thinking previews', () {
    testWidgets(
        'InferenceWaitingIndicator keeps preview height fixed across 1 and 2 lines',
        (
      WidgetTester tester,
    ) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: SizedBox(
              width: 240.0,
              child: InferenceWaitingIndicator(
                isReasoning: true,
                initiallyExpanded: true,
                reasoningPreview: 'Short thought.',
              ),
            ),
          ),
        ),
      );
      final Finder previewFinder =
          find.byKey(const Key('inference_waiting_reasoning_preview'));
      final double singleLineHeight = tester.getSize(previewFinder).height;

      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: SizedBox(
              width: 240.0,
              child: InferenceWaitingIndicator(
                isReasoning: true,
                initiallyExpanded: true,
                reasoningPreview:
                    'Evaluating a much longer streaming reasoning snippet that '
                    'wraps onto two or more lines inside the waiting preview.',
              ),
            ),
          ),
        ),
      );
      final double multiLineHeight = tester.getSize(previewFinder).height;
      expect(singleLineHeight, equals(30.0));
      expect(multiLineHeight, equals(30.0));
    });

    testWidgets(
        'ChatMessageBubble keeps thinking header row fixed at 20dp and collapsed',
        (
      WidgetTester tester,
    ) async {
      final ChatMessage msgShort = ChatMessage(
        id: 'think_fixed',
        role: MessageRole.assistant,
        content: 'Answer',
        createdAt: DateTime.utc(2026, 12, 9),
        reasoning:
            const ReasoningState(text: '**Short**\nBody', isGenerating: true),
      );
      final ChatMessage msgLong = ChatMessage(
        id: 'think_fixed',
        role: MessageRole.assistant,
        content: 'Answer',
        createdAt: DateTime.utc(2026, 12, 9),
        reasoning: const ReasoningState(
          text:
              '**Very long streaming reasoning topic title with details**\nBody',
          isGenerating: true,
        ),
      );

      await tester.pumpWidget(
        MaterialApp(home: Scaffold(body: ChatMessageBubble(message: msgShort))),
      );
      final Finder rowFinder =
          find.byKey(const Key('chat_message_thinking_header_row_think_fixed'));
      expect(tester.getSize(rowFinder).height, equals(20.0));
      expect(find.text('**Short**\nBody'), findsNothing);

      await tester.pumpWidget(
        MaterialApp(home: Scaffold(body: ChatMessageBubble(message: msgLong))),
      );
      expect(tester.getSize(rowFinder).height, equals(20.0));
    });
  });

  test(
    'collectSmartCardToolGroundingSource matches case-insensitive, spaced, and tilde card fences',
    () {
      const List<String?> previews = <String?>[' Price is 42.50 '];
      for (final String fence in const <String>[
        '```card\n{}\n```',
        '```CARD\n{}\n```',
        '``` \tCard\n{}\n```',
        '~~~card\n{}\n~~~',
        '````CARD\n{}\n````',
      ]) {
        expect(
          collectSmartCardToolGroundingSource(fence, previews),
          equals('Price is 42.50'),
          reason: 'expected grounding source for fence: $fence',
        );
      }
      expect(
        collectSmartCardToolGroundingSource('```json\n{"a":1}\n```', previews),
        isNull,
      );
    },
  );
}
