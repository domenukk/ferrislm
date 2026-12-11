// verification-level: V5
import 'dart:convert';

import 'package:ferrislm_app/src/core/markdown/flm_markdown_ast.dart';
import 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge.dart'
    hide RustMarkdownFrbBindings, createDefaultRustMarkdownFrbBindings;
import 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge_io.dart';
import 'package:ferrislm_app/src/core/math/latex_ast.dart';
import 'package:ferrislm_app/src/core/services/flm_native_library_io.dart';
import 'package:ferrislm_app/src/rust/frb_generated.dart';
import 'package:flutter_test/flutter_test.dart';

const String _richMathSample =
    r'Inline energy $x^2$ and ratio $\frac{a}{b}$ while $5 to $10 stays text.'
    '\n\n'
    r'$$\frac{Q K^T}{\sqrt{d_k}}$$'
    '\n\n'
    r'\[\sum_{i=1}^{N} y_i\]';

const String _nestedTildeFenceSample =
    '~~~markdown\n```rust\nfn nested_example() {}\n~~~\n';

const String _unclosedTildePythonSample =
    '~~~python\ndef compute(x: int) -> int:\n    return x + 1';

const String _unclosedDisplayDollarSample = r'$$\frac{\alpha + 1}{\beta}';
const String _unclosedDisplayBracketSample = r'\[\sqrt{z^2 + 1}';

void main() {
  setUp(() {
    RustMarkdownBridge.clearCaches();
    RustMarkdownFrbBindings.active = createDefaultRustMarkdownFrbBindings();
  });

  tearDown(() {
    RustMarkdownFrbBindings.active = null;
    RustMarkdownBridge.clearCaches();
  });

  group('L177.C.1 — Native C-FFI Zero-Roundtrip LaTeX & Streaming Markdown',
      () {
    test(
      'createDefaultRustMarkdownFrbBindings and parseMarkdownAstJson preserve MdInline::Math and MdBlock::Math with pre-parsed MathNode ASTs',
      () {
        final String? rawJson = parseMarkdownAstJson(_richMathSample);
        expect(rawJson, isNotNull);
        final Map<String, dynamic> decoded =
            jsonDecode(rawJson!) as Map<String, dynamic>;
        final List<dynamic> rawBlocks = decoded['blocks'] as List<dynamic>;
        expect(rawBlocks, hasLength(3));

        final Map<String, dynamic> firstBlock =
            rawBlocks[0] as Map<String, dynamic>;
        expect(firstBlock.containsKey('Paragraph'), isTrue);
        final List<dynamic> rawInlines = (firstBlock['Paragraph']
            as Map<String, dynamic>)['inlines'] as List<dynamic>;
        final List<Map<String, dynamic>> rawMathInlines = rawInlines
            .whereType<Map<String, dynamic>>()
            .where((Map<String, dynamic> m) => m.containsKey('Math'))
            .toList();
        expect(rawMathInlines, hasLength(2));
        expect(
          (rawMathInlines[0]['Math'] as Map<String, dynamic>)['ast'],
          isA<Map<String, dynamic>>(),
        );

        final Map<String, dynamic> secondBlock =
            rawBlocks[1] as Map<String, dynamic>;
        expect(secondBlock.containsKey('Math'), isTrue);
        expect(secondBlock.containsKey('CodeBlock'), isFalse);

        final FlmMdDocument doc = RustMarkdownBridge.parse(_richMathSample);
        expect(doc.blocks, hasLength(3));

        final FlmMdParagraphBlock para = doc.blocks[0] as FlmMdParagraphBlock;
        final List<FlmMdMathInline> mathInlines =
            para.inlines.whereType<FlmMdMathInline>().toList();
        expect(mathInlines, hasLength(2));
        expect(para.inlines.whereType<FlmMdCodeInline>(), isEmpty);
        expect(mathInlines[0].latex, equals('x^2'));
        expect(mathInlines[0].ast, isA<ScriptMathNode>());
        expect(mathInlines[1].latex, equals(r'\frac{a}{b}'));
        expect(mathInlines[1].ast, isA<FractionMathNode>());

        final FlmMdMathBlock displayDollar = doc.blocks[1] as FlmMdMathBlock;
        expect(displayDollar.latex, equals(r'\frac{Q K^T}{\sqrt{d_k}}'));
        expect(displayDollar.ast, isA<FractionMathNode>());

        final FlmMdMathBlock displayBracket = doc.blocks[2] as FlmMdMathBlock;
        expect(displayBracket.latex, equals(r'\sum_{i=1}^{N} y_i'));
        expect(displayBracket.ast, isNotNull);
      },
    );

    test(
      'parseMarkdownStreaming preserves tilde fences, nested backticks inside tilde fences, and unclosed display math',
      () {
        final FlmMdDocument tildeDoc = RustMarkdownBridge.parseStreaming(
          _unclosedTildePythonSample,
        );
        expect(tildeDoc.blocks, hasLength(1));
        final FlmMdCodeBlock pyBlock = tildeDoc.blocks.single as FlmMdCodeBlock;
        expect(pyBlock.language, equals('python'));
        expect(pyBlock.plainCode, contains('return x + 1'));

        final FlmMdDocument nestedDoc = RustMarkdownBridge.parseStreaming(
          _nestedTildeFenceSample,
        );
        expect(nestedDoc.blocks, hasLength(1));
        final FlmMdCodeBlock mdBlock =
            nestedDoc.blocks.single as FlmMdCodeBlock;
        expect(mdBlock.language, equals('markdown'));
        expect(mdBlock.plainCode, contains('```rust'));
        expect(mdBlock.plainCode, isNot(endsWith('```')));

        final FlmMdDocument dollarStream = RustMarkdownBridge.parseStreaming(
          _unclosedDisplayDollarSample,
        );
        expect(dollarStream.blocks, hasLength(1));
        final FlmMdMathBlock dollarMath =
            dollarStream.blocks.single as FlmMdMathBlock;
        expect(dollarMath.ast, isA<FractionMathNode>());

        final FlmMdDocument bracketStream = RustMarkdownBridge.parseStreaming(
          _unclosedDisplayBracketSample,
        );
        expect(bracketStream.blocks, hasLength(1));
        final FlmMdMathBlock bracketMath =
            bracketStream.blocks.single as FlmMdMathBlock;
        expect(bracketMath.ast, isA<SqrtMathNode>());
      },
    );

    test(
      'streaming 40 paragraphs incrementally matches full parseMarkdown and highlights source files via C-FFI',
      () {
        final StringBuffer buf = StringBuffer();
        FlmMdDocument? streamedDoc;
        for (int idx = 0; idx < 40; idx++) {
          final String chunk = switch (idx % 3) {
            0 => 'Paragraph $idx with inline \$x^2 + $idx\$ equation.\n\n',
            1 => '\$\$\n\\int_0^1 x^{$idx}\\,dx\n\$\$\n\n',
            _ => '```rust\npub fn step_$idx() -> usize { $idx }\n```\n\n',
          };
          buf.write(chunk);
          streamedDoc = RustMarkdownBridge.parseStreaming(buf.toString());
          expect(streamedDoc.blocks, isNotEmpty);
        }
        final String completed = buf.toString();
        final String? finalStreamJson =
            parseMarkdownStreamingAstJson(completed);
        final String? fullJson = parseMarkdownAstJson(completed);
        expect(finalStreamJson, equals(fullJson));

        final List<FlmHighlightedLine> highlighted =
            RustMarkdownBridge.highlightFile(
          'engine.rs',
          'pub fn forward(x: f32) -> f32 { x }\n',
        );
        expect(highlighted, isNotEmpty);
        final Set<FlmTokenKind> kinds = highlighted
            .expand(
              (FlmHighlightedLine l) =>
                  l.spans.map((FlmHighlightSpan s) => s.kind),
            )
            .toSet();
        expect(kinds, contains(FlmTokenKind.keyword));
        expect(kinds, contains(FlmTokenKind.function_));
      },
    );

    test(
      'preserves MdInline::Math and MdBlock::Math even after RustLib.init with real ExternalLibrary',
      () async {
        if (!RustLib.instance.initialized) {
          await RustLib.init(
            externalLibrary: FlmNativeLibrary.instance.externalLibrary,
          );
        }
        RustMarkdownBridge.clearCaches();
        RustMarkdownFrbBindings.active = createDefaultRustMarkdownFrbBindings();

        final String rawJson =
            RustMarkdownFrbBindings.active!.renderMarkdown(_richMathSample);
        final Map<String, dynamic> decoded =
            jsonDecode(rawJson) as Map<String, dynamic>;
        final List<dynamic> rawBlocks = decoded['blocks'] as List<dynamic>;
        expect(
          (rawBlocks[1] as Map<String, dynamic>).containsKey('Math'),
          isTrue,
        );

        final FlmMdDocument doc = RustMarkdownBridge.parse(_richMathSample);
        final FlmMdParagraphBlock para = doc.blocks[0] as FlmMdParagraphBlock;
        final List<FlmMdMathInline> mathInlines =
            para.inlines.whereType<FlmMdMathInline>().toList();
        expect(mathInlines, hasLength(2));
        expect(mathInlines[0].ast, isA<ScriptMathNode>());
        expect(doc.blocks[1], isA<FlmMdMathBlock>());
      },
    );
  });
}
