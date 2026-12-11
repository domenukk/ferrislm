import 'package:ferrislm_app/src/core/math/flm_math_view.dart';
import 'package:ferrislm_app/src/core/math/latex_parser.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('LaTeX AST & Parser Unit Tests', () {
    test('parses basic variables and numbers into TextMathNode', () {
      final node = LatexParser.parse('x + 42');
      expect(node, isA<RowMathNode>());
      final row = node as RowMathNode;
      expect(row.children.isNotEmpty, isTrue);
      final textNodes = row.children.whereType<TextMathNode>().toList();
      expect(textNodes.any((t) => t.text.contains('x')), isTrue);
      expect(textNodes.any((t) => t.text.contains('42')), isTrue);
    });

    test('parses fractions into FractionMathNode', () {
      final node = LatexParser.parse(r'\frac{a}{b}');
      expect(node, isA<FractionMathNode>());
      final frac = node as FractionMathNode;
      expect(frac.numerator, isNotNull);
      expect(frac.denominator, isNotNull);
    });

    test('parses square root and n-th roots into SqrtMathNode', () {
      final nodeSqrt = LatexParser.parse(r'\sqrt{x}');
      expect(nodeSqrt, isA<SqrtMathNode>());
      final sqrtNode = nodeSqrt as SqrtMathNode;
      expect(sqrtNode.index, isNull);
      expect(sqrtNode.radicand, isNotNull);

      final nodeNth = LatexParser.parse(r'\sqrt[3]{y}');
      expect(nodeNth, isA<SqrtMathNode>());
      final nthNode = nodeNth as SqrtMathNode;
      expect(nthNode.index, isNotNull);
    });

    test('parses subscripts and superscripts into ScriptMathNode', () {
      final node = LatexParser.parse(r'x_i^2');
      expect(node, isA<ScriptMathNode>());
      final scriptNode = node as ScriptMathNode;
      expect(scriptNode.subscript, isNotNull);
      expect(scriptNode.superscript, isNotNull);
    });

    test('parses matrices with delimiters into MatrixMathNode', () {
      final node =
          LatexParser.parse(r'\begin{pmatrix} a & b \\ c & d \end{pmatrix}');
      expect(node, isA<MatrixMathNode>());
      final matrixNode = node as MatrixMathNode;
      expect(matrixNode.rows.length, 2);
      expect(matrixNode.rows[0].length, 2);
      expect(matrixNode.rows[1].length, 2);
      expect(matrixNode.leftDelimiter, '(');
      expect(matrixNode.rightDelimiter, ')');
    });

    test('parses piecewise cases environment into MatrixMathNode', () {
      final node = LatexParser.parse(
          r'\begin{cases} 1 & x > 0 \\ 0 & \text{otherwise} \end{cases}');
      expect(node, isA<MatrixMathNode>());
      final casesNode = node as MatrixMathNode;
      expect(casesNode.rows.length, 2);
      expect(casesNode.leftDelimiter, '{');
    });

    test('parses Greek symbols and relations into RowMathNode', () {
      final node = LatexParser.parse(r'\alpha + \beta = \gamma');
      expect(node, isA<RowMathNode>());
      final row = node as RowMathNode;
      final symbols = row.children.whereType<SymbolMathNode>().toList();
      expect(symbols.any((s) => s.latex == 'alpha'), isTrue);
      expect(symbols.any((s) => s.latex == 'beta'), isTrue);
      expect(symbols.any((s) => s.latex == 'gamma'), isTrue);
    });
  });

  group('LaTeX Math Views Widget Tests', () {
    testWidgets('FlmInlineMathView renders compact inline math',
        (tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: Center(
              child: FlmInlineMathView(latex: r'\alpha + \beta = \gamma'),
            ),
          ),
        ),
      );

      expect(find.byType(FlmInlineMathView), findsOneWidget);
      expect(find.byType(MathNodeWidget), findsWidgets);
      expect(find.text('α'), findsOneWidget);
      expect(find.text('β'), findsOneWidget);
      expect(find.text('γ'), findsOneWidget);
    });

    testWidgets('FlmDisplayMathView renders formula block with copy action',
        (tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: Center(
              child: FlmDisplayMathView(
                latex:
                    r'\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V',
                showHeader: true,
              ),
            ),
          ),
        ),
      );

      expect(find.byType(FlmDisplayMathView), findsOneWidget);
      expect(find.text('Copy LaTeX'), findsOneWidget);
      expect(find.byIcon(Icons.copy_rounded), findsOneWidget);
    });
  });
}
