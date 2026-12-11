import 'package:ferrislm_app/src/core/markdown/flm_markdown_ast.dart';
import 'package:ferrislm_app/src/core/markdown/flm_markdown_view.dart';
import 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge.dart';
import 'package:ferrislm_app/src/core/math/flm_math_view.dart';
import 'package:ferrislm_app/src/core/math/latex_parser.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('LatexParser termination & AST structure', () {
    test(
      r'terminates cleanly on streaming partial \begin{pmatrix} 1 & 2 \end{',
      () {
        final MathNode node = LatexParser.parse(
          r'\begin{pmatrix} 1 & 2 \end{',
        );
        expect(node, isA<MatrixMathNode>());
        final MatrixMathNode matrix = node as MatrixMathNode;
        expect(matrix.leftDelimiter, equals('('));
        expect(matrix.rightDelimiter, equals(')'));
        expect(matrix.rows, hasLength(1));
        expect(matrix.rows.first, hasLength(2));
      },
    );

    test(
      r'terminates cleanly on stray } and mismatched \end{matrix} inside \begin{pmatrix}',
      () {
        final MathNode strayBrace = LatexParser.parse(
          r'\begin{pmatrix} 1 } & 2 \end{pmatrix}',
        );
        expect(strayBrace, isA<MatrixMathNode>());
        final MatrixMathNode matrix1 = strayBrace as MatrixMathNode;
        expect(matrix1.rows, hasLength(1));
        expect(matrix1.rows.first, hasLength(2));

        final MathNode mismatchedEnd = LatexParser.parse(
          r'\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{matrix}',
        );
        expect(mismatchedEnd, isA<MatrixMathNode>());
        final MatrixMathNode matrix2 = mismatchedEnd as MatrixMathNode;
        expect(matrix2.leftDelimiter, equals('('));
        expect(matrix2.rows, hasLength(2));
      },
    );

    test('parses fractions and radicals with optional root index', () {
      final MathNode frac = LatexParser.parse(r'\frac{x + 1}{y - 1}');
      expect(frac, isA<FractionMathNode>());

      final MathNode cubeRoot = LatexParser.parse(r'\sqrt[3]{x^2 + 1}');
      expect(cubeRoot, isA<SqrtMathNode>());
      final SqrtMathNode sqrtNode = cubeRoot as SqrtMathNode;
      expect(sqrtNode.index, isNotNull);
    });
  });

  group('Markdown inline math, display math promotion, and GitHub alerts', () {
    test(r'does not misparse currency "$5 to $10" as inline math', () {
      const String currencyText = 'Costs \$5 to \$10 per month.';
      final List<FlmMdInline> rustInlines =
          RustMarkdownBridge.expandInlineMath(currencyText);
      expect(rustInlines.whereType<FlmMdMathInline>(), isEmpty);

      final List<FlmMdInline> jsonInlines = FlmMdInline.listFromJson(<Object?>[
        <String, dynamic>{'Text': currencyText},
      ]);
      expect(jsonInlines.whereType<FlmMdMathInline>(), isEmpty);

      const String validMath = r'Let $x = 5$ and $y = 10$.';
      final List<FlmMdInline> parsedMath =
          RustMarkdownBridge.expandInlineMath(validMath);
      final List<FlmMdMathInline> mathInlines =
          parsedMath.whereType<FlmMdMathInline>().toList();
      expect(mathInlines, hasLength(2));
      expect(mathInlines[0].latex, equals('x = 5'));
      expect(mathInlines[1].latex, equals('y = 10'));
    });

    test('promotes display math in Paragraph JSON payload to FlmMdMathBlock',
        () {
      final FlmMdBlock block = FlmMdBlock.fromJson(<String, dynamic>{
        'Paragraph': <String, dynamic>{
          'inlines': <Object?>[
            <String, dynamic>{'Text': r'$$\sum_{k=1}^{n} k$$'},
          ],
        },
      });
      expect(block, isA<FlmMdMathBlock>());
      expect((block as FlmMdMathBlock).latex, equals(r'\sum_{k=1}^{n} k'));
    });

    test('parses ordered list custom startNumber in Rust parser', () {
      final FlmMdDocument doc = RustMarkdownBridge.parseMarkdown(
        '3. Third item\n4. Fourth item',
      );
      final List<FlmMdListBlock> lists =
          doc.blocks.whereType<FlmMdListBlock>().toList();
      expect(lists, hasLength(1));
      expect(lists.first.ordered, isTrue);
      expect(lists.first.startNumber, equals(3));
    });

    testWidgets(
      'renders GitHub [!TIP] blockquote with styled Tip header and strips raw [!TIP] token',
      (WidgetTester tester) async {
        const String md =
            '> [!TIP]\n> Use incremental compilation for faster iteration.\n\n'
            r'$$\frac{a}{b}$$';

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: FlmMarkdownDocumentView(
                markdown: md,
                scrollable: false,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('Tip'), findsOneWidget);
        expect(find.textContaining('[!TIP]'), findsNothing);
        expect(
          find.textContaining(
            'Use incremental compilation for faster iteration.',
          ),
          findsOneWidget,
        );
        expect(find.byType(FlmDisplayMathView), findsOneWidget);
      },
    );

    testWidgets(
      'FlmDisplayMathView toggles between rendered formula and Rust syntax-highlighted LaTeX source',
      (WidgetTester tester) async {
        const String formula = r'\frac{\sin(x)}{42} % comment';
        final List<FlmHighlightedLine> highlighted =
            RustMarkdownBridge.highlightFile('latex', formula);
        expect(highlighted, hasLength(1));
        expect(
          highlighted.single.spans.any(
            (FlmHighlightSpan s) =>
                s.kind == FlmTokenKind.keyword && s.text == r'\frac',
          ),
          isTrue,
        );
        expect(
          highlighted.single.spans.any(
            (FlmHighlightSpan s) =>
                s.kind == FlmTokenKind.function_ && s.text == r'\sin',
          ),
          isTrue,
        );

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: FlmDisplayMathView(latex: formula),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(MathNodeWidget), findsWidgets);
        expect(find.text('Source'), findsOneWidget);

        await tester.tap(find.text('Source'));
        await tester.pumpAndSettle();

        expect(find.byType(FlmHighlightedCodeView), findsOneWidget);
        expect(find.text('Rendered'), findsOneWidget);
      },
    );
  });
}
