import 'package:ferrislm_app/src/core/markdown/code_word_wrap_helper.dart';
import 'package:ferrislm_app/src/core/markdown/flm_ascii_art_helper.dart';
import 'package:ferrislm_app/src/core/markdown/flm_markdown_ast.dart';
import 'package:ferrislm_app/src/core/markdown/flm_markdown_view.dart';
import 'package:ferrislm_app/src/core/markdown/flm_table_view.dart';
import 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge.dart';
import 'package:ferrislm_app/src/core/math/flm_math_view.dart';
import 'package:ferrislm_app/src/core/math/latex_parser.dart';
import 'package:ferrislm_app/src/features/chat/presentation/markdown_renderer.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('Markdown Tables natively and correctly', () {
    test('parses GFM table with and without leading pipes into FlmMdTableBlock',
        () {
      const withPipes =
          '| Item | Price | Status |\n| :--- | :---: | ---: |\n| Apple | \$1.50 | In Stock |\n| Orange | \$2.00 | Out of Stock |\n';
      final doc1 = RustMarkdownBridge.parseMarkdown(withPipes);
      final tables1 = doc1.blocks.whereType<FlmMdTableBlock>().toList();
      expect(tables1, isNotEmpty);
      expect(tables1.first.header, hasLength(3));
      expect(tables1.first.rows, hasLength(2));
      expect(tables1.first.alignments[0], equals(TextAlign.left));
      expect(tables1.first.alignments[1], equals(TextAlign.center));
      expect(tables1.first.alignments[2], equals(TextAlign.right));

      const withoutLeadingPipes =
          'Item | Qty\n--- | ---\nBanana | 5\nMango | 12\n';
      final doc2 = RustMarkdownBridge.parseMarkdown(withoutLeadingPipes);
      final tables2 = doc2.blocks.whereType<FlmMdTableBlock>().toList();
      expect(tables2, isNotEmpty);
      expect(tables2.first.header, hasLength(2));
      expect(tables2.first.rows, hasLength(2));
    });

    testWidgets(
        'renders FlmMarkdownTableView with horizontal scroll and Copy Table button',
        (tester) async {
      await tester.binding.setSurfaceSize(const Size(800, 600));
      addTearDown(() => tester.binding.setSurfaceSize(null));

      const markdown =
          '| Architecture | Parameters | Context | Quantization |\n| :--- | :--- | :--- | :--- |\n| Edge0-8B | 8.2B | 128k | 4-bit affine |\n| Edge0-35B | 35.1B | 256k | 4-bit + FP8 |\n';

      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: FlmMarkdownDocumentView(
              markdown: markdown,
              scrollable: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byType(FlmMarkdownTableView), findsOneWidget);
      expect(find.text('Copy Table'), findsOneWidget);
      expect(find.text('Edge0-8B'), findsOneWidget);
      expect(find.text('Edge0-35B'), findsOneWidget);
      expect(find.byType(SingleChildScrollView), findsWidgets);
    });

    testWidgets(
        'StreamingMarkdownRenderer renders tables during streaming and completed states',
        (tester) async {
      const tableContent =
          '| Model | Accuracy |\n| --- | --- |\n| Base | 84.5% |\n| Fine-tuned | 92.1% |\n';

      // Streaming state
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: StreamingMarkdownRenderer(
              content: tableContent,
              isStreaming: true,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byType(FlmMarkdownTableView), findsOneWidget);
      expect(find.text('Accuracy'), findsOneWidget);
      expect(find.text('92.1%'), findsOneWidget);

      // Completed state
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: StreamingMarkdownRenderer(
              content: tableContent,
              isStreaming: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byType(FlmMarkdownTableView), findsOneWidget);
      expect(find.text('Copy Table'), findsOneWidget);
    });
  });

  group('ASCII Art and Monospaced Diagrams', () {
    test('FlmAsciiArtHelper detects diagram languages and box drawing patterns',
        () {
      expect(FlmAsciiArtHelper.isAsciiArtLanguage('ascii'), isTrue);
      expect(FlmAsciiArtHelper.isAsciiArtLanguage('art'), isTrue);
      expect(FlmAsciiArtHelper.isAsciiArtLanguage('text'), isTrue);
      expect(FlmAsciiArtHelper.isAsciiArtLanguage('diagram'), isTrue);
      expect(FlmAsciiArtHelper.isAsciiArtLanguage('dart'), isFalse);

      const unicodeBox =
          '┌───────┐   ┌───────┐\n│ User  ├──►│ Model │\n└───────┘   └───────┘';
      expect(FlmAsciiArtHelper.containsAsciiArt(unicodeBox), isTrue);

      const asciiBox =
          '+-------+   +-------+\n| Input |-->| Output|\n+-------+   +-------+';
      expect(FlmAsciiArtHelper.containsAsciiArt(asciiBox), isTrue);

      const plainProse =
          'This is a normal paragraph discussing model training parameters.';
      expect(FlmAsciiArtHelper.containsAsciiArt(plainProse), isFalse);
      expect(FlmAsciiArtHelper.isUnfencedAsciiArtBlock(plainProse), isFalse);
    });

    test('parses unfenced ASCII art block into monospaced ascii code block',
        () {
      const mixedText = 'Here is the pipeline architecture:\n\n'
          '+-----------+     +-----------+\n'
          '| Tokenizer | --> | Embedding |\n'
          '+-----------+     +-----------+\n\n'
          'And then inference begins.';

      final doc = RustMarkdownBridge.parseMarkdown(mixedText);
      final codeBlocks = doc.blocks.whereType<FlmMdCodeBlock>().toList();
      expect(codeBlocks, isNotEmpty);
      expect(codeBlocks.first.language, equals('ascii'));
      expect(codeBlocks.first.plainCode, contains('Tokenizer'));
    });

    testWidgets(
        'FlmHighlightedCodeView defaults word wrap to OFF for ASCII art to preserve diagram layout',
        (tester) async {
      const asciiDiagram = '┌──────────┐     ┌──────────┐\n'
          '│ Frontend │ ──► │  Engine  │\n'
          '└──────────┘     └──────────┘';

      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: FlmHighlightedCodeView(
              filenameOrLang: 'ascii',
              code: asciiDiagram,
              showHeader: true,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Wrap'), findsOneWidget);
      expect(find.byType(FlmUnwrappedCodeBody), findsOneWidget);
    });
  });

  group('LaTeX Expressions natively and correctly', () {
    test(
        'LatexParser parses fractions, square roots, Greek letters, scripts, and matrices',
        () {
      final fracNode = LatexParser.parse(r'\frac{a + b}{c - d}');
      expect(fracNode, isA<FractionMathNode>());

      final sqrtNode = LatexParser.parse(r'\sqrt{x^2 + y^2}');
      expect(sqrtNode, isA<SqrtMathNode>());

      final scriptNode = LatexParser.parse(r'x_i^2');
      expect(scriptNode, isA<ScriptMathNode>());

      final greekNode = LatexParser.parse(r'\alpha + \beta = \gamma');
      expect(greekNode, isA<RowMathNode>());

      final matrixNode =
          LatexParser.parse(r'\begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}');
      expect(matrixNode, isA<MatrixMathNode>());
      final matrix = matrixNode as MatrixMathNode;
      expect(matrix.leftDelimiter, equals('('));
      expect(matrix.rightDelimiter, equals(')'));
      expect(matrix.rows, hasLength(2));
    });

    test(
        r'parses inline math ($...$, \(...\)) and display math ($$...$$, \[...\])',
        () {
      const markdown =
          'The mass-energy relation is \$E = mc^2\$ and Euler is \\(e^{i\\pi} + 1 = 0\\).\n\n'
          r'$$\int_{0}^{\infty} e^{-x^2} dx = \frac{\sqrt{\pi}}{2}$$'
          '\n\nAnd Gauss formula:\n\n'
          r'\[\sum_{i=1}^{n} i = \frac{n(n+1)}{2}\]';

      final doc = RustMarkdownBridge.parseMarkdown(markdown);
      final mathBlocks = doc.blocks.whereType<FlmMdMathBlock>().toList();
      expect(mathBlocks, hasLength(2));
      expect(mathBlocks[0].latex, contains(r'\int_{0}^{\infty}'));
      expect(mathBlocks[1].latex, contains(r'\sum_{i=1}^{n}'));

      final p = doc.blocks.whereType<FlmMdParagraphBlock>().first;
      final inlineMath = p.inlines.whereType<FlmMdMathInline>().toList();
      expect(inlineMath, hasLength(2));
      expect(inlineMath[0].latex, equals('E = mc^2'));
      expect(inlineMath[1].latex, equals(r'e^{i\pi} + 1 = 0'));
    });

    testWidgets('renders inline and display math widgets', (tester) async {
      await tester.binding.setSurfaceSize(const Size(800, 600));
      addTearDown(() => tester.binding.setSurfaceSize(null));

      const markdown =
          'Calculate \$\\alpha + \\beta\$:\n\n\$\$\\frac{x}{y} + \\sqrt{z}\$\$';

      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: FlmMarkdownDocumentView(
              markdown: markdown,
              scrollable: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byType(FlmInlineMathView), findsOneWidget);
      expect(find.byType(FlmDisplayMathView), findsOneWidget);
      expect(find.text('Copy LaTeX'), findsOneWidget);
      expect(find.text('α'), findsOneWidget);
      expect(find.text('β'), findsOneWidget);
      expect(find.text('√'), findsOneWidget);
    });

    testWidgets('renders fenced ```latex and ```math code blocks as formulas',
        (tester) async {
      const codeMath = '```latex\nE = mc^2\n```\n';

      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: FlmMarkdownDocumentView(
              markdown: codeMath,
              scrollable: false,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byType(FlmDisplayMathView), findsOneWidget);
      expect(find.text('Copy LaTeX'), findsOneWidget);
      expect(find.text('E'), findsOneWidget);
    });
  });
}
