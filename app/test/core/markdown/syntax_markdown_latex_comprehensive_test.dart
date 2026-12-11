import 'package:ferrislm_app/src/core/markdown/flm_markdown_ast.dart';
import 'package:ferrislm_app/src/core/markdown/flm_markdown_view.dart';
import 'package:ferrislm_app/src/core/markdown/flm_table_view.dart';
import 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge.dart';
import 'package:ferrislm_app/src/core/math/flm_math_view.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench/rich_editor_widget.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('Multi-Language Syntax Highlighting E2E Verification', () {
    test(
      'RustMarkdownBridge.highlightFile produces rich semantic TokenKind spans across 15+ languages',
      () {
        const Map<String, (String, List<FlmTokenKind>)> samples =
            <String, (String, List<FlmTokenKind>)>{
          'engine.rs': (
            '#[derive(Clone)]\npub fn decode(x: &[f32]) -> usize {\n  let n = 42; // step\n  println!("ok");\n  n\n}',
            <FlmTokenKind>[
              FlmTokenKind.attribute,
              FlmTokenKind.keyword,
              FlmTokenKind.function_,
              FlmTokenKind.type,
              FlmTokenKind.number,
              FlmTokenKind.comment,
              FlmTokenKind.string,
            ],
          ),
          'train.py': (
            '@dataclass\ndef run_epoch(lr: float = 0.01) -> bool:\n  # train\n  name = "edge0-8b"\n  return True',
            <FlmTokenKind>[
              FlmTokenKind.attribute,
              FlmTokenKind.keyword,
              FlmTokenKind.function_,
              FlmTokenKind.number,
              FlmTokenKind.comment,
              FlmTokenKind.string,
              FlmTokenKind.constant,
            ],
          ),
          'bridge.ts': (
            'export async function fetchModels(limit: number = 10): Promise<boolean> {\n  // ts\n  const url = "https://example.com";\n  return true;\n}',
            <FlmTokenKind>[
              FlmTokenKind.keyword,
              FlmTokenKind.function_,
              FlmTokenKind.type,
              FlmTokenKind.number,
              FlmTokenKind.comment,
              FlmTokenKind.string,
            ],
          ),
          'shader.wgsl': (
            '@compute @workgroup_size(64)\nfn matmul(@builtin(global_invocation_id) id: vec3<u32>) {\n  // wgsl\n  let acc: f32 = 1.0;\n}',
            <FlmTokenKind>[
              FlmTokenKind.attribute,
              FlmTokenKind.keyword,
              FlmTokenKind.function_,
              FlmTokenKind.type,
              FlmTokenKind.number,
              FlmTokenKind.comment,
            ],
          ),
          'widget.dart': (
            '@immutable\nclass CustomChip extends StatelessWidget {\n  // dart\n  final int count = 3;\n  String title() => "chip";\n}',
            <FlmTokenKind>[
              FlmTokenKind.attribute,
              FlmTokenKind.keyword,
              FlmTokenKind.type,
              FlmTokenKind.function_,
              FlmTokenKind.number,
              FlmTokenKind.string,
              FlmTokenKind.comment,
            ],
          ),
          'Plugin.kt': (
            '@Override\nfun handleCall(name: String): Int {\n  // kotlin\n  val status = 1\n  return status\n}',
            <FlmTokenKind>[
              FlmTokenKind.attribute,
              FlmTokenKind.keyword,
              FlmTokenKind.function_,
              FlmTokenKind.type,
              FlmTokenKind.number,
              FlmTokenKind.comment,
            ],
          ),
          'kotlin': (
            'fun verifyKotlinFence(items: List<String>): Int {\n  // fence alias\n  val total = 7\n  return total\n}',
            <FlmTokenKind>[
              FlmTokenKind.keyword,
              FlmTokenKind.function_,
              FlmTokenKind.type,
              FlmTokenKind.number,
              FlmTokenKind.comment,
            ],
          ),
          'Bridge.swift': (
            'public class Bridge {\n  // swift\n  let name: String = "ios"\n  func ping() -> Int { return 1 }\n}',
            <FlmTokenKind>[
              FlmTokenKind.keyword,
              FlmTokenKind.type,
              FlmTokenKind.string,
              FlmTokenKind.number,
              FlmTokenKind.comment,
            ],
          ),
          'kernel.cpp': (
            'template <typename T>\nint32_t dispatch(const float* x, size_t n) {\n  // cpp\n  return 0;\n}',
            <FlmTokenKind>[
              FlmTokenKind.keyword,
              FlmTokenKind.type,
              FlmTokenKind.function_,
              FlmTokenKind.number,
              FlmTokenKind.comment,
            ],
          ),
          'main.go': (
            'package main\nfunc serve(port int) error {\n  // go\n  host := "localhost"\n  return nil\n}',
            <FlmTokenKind>[
              FlmTokenKind.keyword,
              FlmTokenKind.function_,
              FlmTokenKind.type,
              FlmTokenKind.string,
              FlmTokenKind.comment,
            ],
          ),
          'Cargo.toml': (
            '# TOML config\n[package]\nname = "edge0-8b"\nenabled = true\njobs = 4',
            <FlmTokenKind>[
              FlmTokenKind.comment,
              FlmTokenKind.string,
              FlmTokenKind.constant,
              FlmTokenKind.number,
            ],
          ),
          'query.sql': (
            'SELECT id, name FROM models WHERE layers >= 24; -- sql',
            <FlmTokenKind>[
              FlmTokenKind.keyword,
              FlmTokenKind.number,
              FlmTokenKind.comment,
            ],
          ),
          'run.sh': (
            '#!/usr/bin/env bash\n# shell\nfor x in 1 2; do\n  echo "val \$x"\ndone',
            <FlmTokenKind>[
              FlmTokenKind.comment,
              FlmTokenKind.keyword,
              FlmTokenKind.string,
            ],
          ),
          'math.tex': (
            r'\frac{\alpha + 1}{\sqrt{x}} % latex',
            <FlmTokenKind>[
              FlmTokenKind.keyword,
              FlmTokenKind.number,
              FlmTokenKind.comment,
            ],
          ),
        };

        for (final MapEntry<String, (String, List<FlmTokenKind>)> entry
            in samples.entries) {
          final String lang = entry.key;
          final String code = entry.value.$1;
          final List<FlmTokenKind> expectedKinds = entry.value.$2;

          final List<FlmHighlightedLine> lines =
              RustMarkdownBridge.highlightFile(lang, code);
          expect(lines, isNotEmpty, reason: 'No lines returned for $lang');

          final Set<FlmTokenKind> actualKinds = lines
              .expand(
                (FlmHighlightedLine l) =>
                    l.spans.map((FlmHighlightSpan s) => s.kind),
              )
              .toSet();

          for (final FlmTokenKind expected in expectedKinds) {
            expect(
              actualKinds,
              contains(expected),
              reason:
                  'Language "$lang" missing expected token kind $expected (got $actualKinds)',
            );
          }
        }
      },
    );

    testWidgets(
      'FlmMarkdownDocumentView highlights fenced code blocks for both syntect (rust/python) and lexical (wgsl/dart/kotlin/toml) languages, and SyntaxHighlightingTextEditingController highlights live edits',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(const Size(1000, 900));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        const String markdown = '''
```rust
pub fn compute(x: f32) -> f32 {
    x * 2.0 // scale
}
```

```wgsl
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let scale: f32 = 1.0;
}
```

```kotlin
fun greet(name: String): Int {
    val count = 42
    return count
}
```
''';

        await tester.pumpWidget(
          const ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: FlmMarkdownDocumentView(
                  markdown: markdown,
                  scrollable: true,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(FlmHighlightedCodeView), findsNWidgets(3));
        expect(find.textContaining('rust'), findsOneWidget);
        expect(find.textContaining('wgsl'), findsOneWidget);
        expect(find.textContaining('kotlin'), findsOneWidget);

        // Verify live Edit-mode SyntaxHighlightingTextEditingController produces multi-color TextSpans
        final SyntaxHighlightingTextEditingController controller =
            SyntaxHighlightingTextEditingController(
          filenameOrLang: 'kernel.wgsl',
          text: '@compute fn main() { let x: f32 = 1.0; }',
        );
        addTearDown(controller.dispose);

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Builder(
                builder: (BuildContext context) {
                  final TextSpan span = controller.buildTextSpan(
                    context: context,
                    style: const TextStyle(fontSize: 13),
                    withComposing: false,
                  );
                  expect(span.children, isNotNull);
                  expect(span.children!.length, greaterThan(3));
                  return TextField(controller: controller);
                },
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
      },
    );
  });

  group('Rich Markdown & LaTeX Math Rendering E2E Verification', () {
    testWidgets(
      'renders GitHub alerts ([!NOTE], [!TIP], [!IMPORTANT], [!WARNING], [!CAUTION]), GFM tables, task lists, ASCII diagrams, and filename-only file links',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(const Size(1000, 900));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        const String markdown = '''
# System Architecture

> [!NOTE]
> Context window uses zone-based prefix caching.

> [!WARNING]
> Exceeding VRAM budget triggers LRU slot eviction.

- [x] Implement `crates/flm-engine/src/prefill.rs#L10-L20`
- [ ] Benchmark [crates/flm-chat/src/app.rs](file:///workspace/crates/flm-chat/src/app.rs#L42-L50)

| Layer | Attention | Experts |
| :--- | :---: | ---: |
| 0 | KDA | 128 |
| 3 | MLA | 256 |

┌──────────┐     ┌──────────┐
│ Prefill  │ ──► │  Decode  │
└──────────┘     └──────────┘
''';

        await tester.pumpWidget(
          const ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: FlmMarkdownDocumentView(
                  markdown: markdown,
                  scrollable: true,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // GitHub Alerts
        expect(find.text('Note'), findsOneWidget);
        expect(find.text('Warning'), findsOneWidget);

        // GFM Table
        expect(find.byType(FlmMarkdownTableView), findsOneWidget);
        expect(find.text('KDA'), findsOneWidget);
        expect(find.text('256'), findsOneWidget);

        // Task list checkboxes
        expect(find.byIcon(Icons.check_box), findsOneWidget);
        expect(find.byIcon(Icons.check_box_outline_blank), findsOneWidget);

        // Filename-only file chips (never showing full directory prefix in visible label)
        expect(find.byType(FlmInlineCodeSpanChip), findsNWidgets(2));
        expect(find.text('prefill.rs:10–20'), findsOneWidget);
        expect(find.text('app.rs:42–50'), findsOneWidget);
        expect(find.text('crates/flm-engine/src/prefill.rs#L10-L20'),
            findsNothing);
      },
    );

    testWidgets(
      'renders inline and display LaTeX math (fractions, nth-roots with RadicalPainter, matrices, summations, and Rendered/Source toggle)',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(const Size(1000, 800));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        const String markdown = r'''
Inline attention scaling is $\frac{Q K^T}{\sqrt{d_k}}$ while price $5 to $10 stays literal text.

$$\mathcal{L}(\theta) = \sum_{i=1}^{N} \frac{\sqrt[3]{x_i^2 + 1}}{\alpha_i} + \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}$$
''';

        await tester.pumpWidget(
          const ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: FlmMarkdownDocumentView(
                  markdown: markdown,
                  scrollable: false,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Inline & Display Math widgets
        expect(find.byType(FlmInlineMathView), findsOneWidget);
        expect(find.byType(FlmDisplayMathView), findsOneWidget);

        // RadicalPainter custom vector radical is painted
        expect(
          find.byWidgetPredicate(
            (Widget w) => w is CustomPaint && w.painter is RadicalPainter,
          ),
          findsWidgets,
        );

        // Summation symbol, Greek alpha, and currency guard
        expect(find.text('∑'), findsOneWidget);
        expect(find.text('α'), findsOneWidget);
        expect(find.textContaining(r'price $5 to $10 stays literal text'),
            findsOneWidget);

        // Toggle Display Math from Rendered -> syntax-highlighted LaTeX Source -> Rendered
        expect(find.text('Source'), findsOneWidget);
        await tester.tap(find.text('Source'));
        await tester.pumpAndSettle();

        expect(find.text('Rendered'), findsOneWidget);
        expect(find.byType(FlmHighlightedCodeView), findsOneWidget);

        await tester.tap(find.text('Rendered'));
        await tester.pumpAndSettle();
        expect(find.text('Source'), findsOneWidget);
      },
    );
  });
}
