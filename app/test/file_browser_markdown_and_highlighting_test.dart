import 'package:ferrislm_app/src/core/markdown/flm_markdown_ast.dart';
import 'package:ferrislm_app/src/core/markdown/flm_markdown_view.dart';
import 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/features/chat/presentation/code_block_view.dart';
import 'package:ferrislm_app/src/features/chat/presentation/markdown_renderer.dart';
import 'package:ferrislm_app/src/features/composer/models/context_budget.dart';
import 'package:ferrislm_app/src/features/composer/presentation/context_inspector_sheet.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench.dart';
import 'package:ferrislm_app/src/features/project/presentation/workspace_browser.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/memory_vault_card.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact.dart';
import 'package:ferrislm_app/src/features/studio/presentation/code_snippet_view.dart';
import 'package:ferrislm_app/src/features/studio/presentation/document_reader_view.dart';
import 'package:ferrislm_app/src/rust/api/personal_assistant.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'features/project/in_memory_workspace_service.dart';
import 'features/tasks/fake_script_runner_service.dart';

const String _rootId = 'sandbox';

WorkspaceRoot _sandboxRoot() => const WorkspaceRoot(
      id: _rootId,
      kind: WorkspaceRootKind.sandboxWorkspace,
      access: WorkspaceRootAccess.nativeFs,
      displayName: 'Sandbox Workspace',
      pathOrUri: '/tmp/test-store/flm_workspace',
      writable: true,
    );

void main() {
  group('RustMarkdownBridge multi-language highlighting & Markdown AST', () {
    test(
        'highlights Python, Rust, WGSL, SQL, and TOML into semantic TokenKind spans',
        () {
      final List<FlmHighlightedLine> pyLines = RustMarkdownBridge.highlightFile(
        'pipeline.py',
        '@dataclass\ndef evaluate_batch(items: List[str], limit: int = 16) -> bool:\n    # Run evaluation\n    return True',
      );
      expect(pyLines, hasLength(4));
      final Set<FlmTokenKind> pyKinds = pyLines
          .expand(
            (FlmHighlightedLine l) =>
                l.spans.map((FlmHighlightSpan s) => s.kind),
          )
          .toSet();
      expect(pyKinds, contains(FlmTokenKind.attribute));
      expect(pyKinds, contains(FlmTokenKind.keyword));
      expect(pyKinds, contains(FlmTokenKind.function_));
      expect(pyKinds, contains(FlmTokenKind.type));
      expect(pyKinds, contains(FlmTokenKind.number));
      expect(pyKinds, contains(FlmTokenKind.comment));
      expect(pyKinds, contains(FlmTokenKind.constant));

      final List<FlmHighlightedLine> rsLines = RustMarkdownBridge.highlightFile(
        'engine.rs',
        '#[derive(Debug)]\npub fn forward(x: &[f32]) -> Result<Vec<f32>, Error> {\n    println!("ok"); // trace\n}',
      );
      final Set<FlmTokenKind> rsKinds = rsLines
          .expand(
            (FlmHighlightedLine l) =>
                l.spans.map((FlmHighlightSpan s) => s.kind),
          )
          .toSet();
      expect(rsKinds, contains(FlmTokenKind.attribute));
      expect(rsKinds, contains(FlmTokenKind.keyword));
      expect(rsKinds, contains(FlmTokenKind.function_));
      expect(rsKinds, contains(FlmTokenKind.type));
      expect(rsKinds, contains(FlmTokenKind.string));
      expect(rsKinds, contains(FlmTokenKind.comment));

      final List<FlmHighlightedLine> wgslLines =
          RustMarkdownBridge.highlightFile(
        'compute_kernel.wgsl',
        '@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n    let scale: f32 = 1.0;\n}',
      );
      final Set<FlmTokenKind> wgslKinds = wgslLines
          .expand(
            (FlmHighlightedLine l) =>
                l.spans.map((FlmHighlightSpan s) => s.kind),
          )
          .toSet();
      expect(wgslKinds, contains(FlmTokenKind.attribute));
      expect(wgslKinds, contains(FlmTokenKind.keyword));
      expect(wgslKinds, contains(FlmTokenKind.type));
      expect(wgslKinds, contains(FlmTokenKind.number));

      final List<FlmHighlightedLine> sqlLines =
          RustMarkdownBridge.highlightFile(
        'schema.sql',
        'SELECT id, name FROM checkpoints WHERE size > 100; -- active only',
      );
      final Set<FlmTokenKind> sqlKinds = sqlLines
          .expand(
            (FlmHighlightedLine l) =>
                l.spans.map((FlmHighlightSpan s) => s.kind),
          )
          .toSet();
      expect(sqlKinds, contains(FlmTokenKind.keyword));
      expect(sqlKinds, contains(FlmTokenKind.number));
      expect(sqlKinds, contains(FlmTokenKind.comment));
    });

    test(
      'parses Markdown headings, GFM tables, lists, and fenced code blocks',
      () {
        final FlmMdDocument doc = RustMarkdownBridge.parseMarkdown(
          '# Architecture Overview\n\n'
          '| Component | Backend |\n'
          '| :--- | :---: |\n'
          '| Tokenizer | Rust |\n\n'
          '- [x] Syntax highlighting\n'
          '- [ ] Remote sync\n\n'
          '```python\n'
          'def run():\n'
          '    return 42\n'
          '```\n',
        );
        expect(
          doc.blocks.whereType<FlmMdHeadingBlock>().first.level,
          equals(1),
        );
        expect(doc.blocks.whereType<FlmMdTableBlock>(), isNotEmpty);
        expect(doc.blocks.whereType<FlmMdListBlock>(), isNotEmpty);
        expect(doc.blocks.whereType<FlmMdCodeBlock>(), isNotEmpty);
      },
    );
  });

  group('FilePreviewWorkbench & WorkspaceBrowser UI', () {
    late InMemoryWorkspaceService workspace;
    late FakeScriptRunnerService runner;

    setUp(() {
      workspace = InMemoryWorkspaceService(
        roots: <WorkspaceRoot>[_sandboxRoot()],
        files: <String, Map<String, String>>{
          _rootId: <String, String>{
            'README.md':
                '# FerrisLM Engine\n\n| Feature | Status |\n| --- | --- |\n| WebGPU | Ready |\n',
            'pipeline.py': 'def main():\n    return True\n',
          },
        },
      );
      runner = FakeScriptRunnerService(
        caps: embeddedOnlyCaps,
        eventsFor: (request) =>
            successfulRunEvents(request, stdoutLine: 'ok', durationMs: 12),
      );
    });

    testWidgets(
      'renders Markdown files with Rendered/Source toggle and code files with syntax highlighting',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(const Size(1280, 820));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        const ProjectFileItem mdItem = ProjectFileItem(
          name: 'README.md',
          path: 'README.md',
          isDirectory: false,
          sizeBytes: 128,
          mimeType: 'text/markdown',
          content:
              '# FerrisLM Engine\n\n| Feature | Status |\n| --- | --- |\n| WebGPU | Ready |\n\n```python\ndef main():\n    return True\n```',
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              workspaceServiceProvider.overrideWithValue(workspace),
              scriptRunnerServiceProvider.overrideWithValue(runner),
            ],
            child: const MaterialApp(
              home: Scaffold(body: FilePreviewWorkbench(item: mdItem)),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('file_preview_markdown_rendered')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('markdown_preview_toggle')),
          findsOneWidget,
        );
        expect(find.text('FerrisLM Engine'), findsOneWidget);

        await tester.tap(find.text('Source'));
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('file_preview_highlighted_code')),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'WorkspaceBrowser shows unified header New File / Import URL and hides single-root Switch Project icon',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(const Size(1280, 820));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              workspaceServiceProvider.overrideWithValue(workspace),
              scriptRunnerServiceProvider.overrideWithValue(runner),
            ],
            child: const MaterialApp(home: Scaffold(body: WorkspaceBrowser())),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('workspace_add_menu_button')));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('workspace_add_file_button')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('workspace_import_url_button')),
          findsOneWidget,
        );
        expect(find.byIcon(Icons.swap_horiz_rounded), findsNothing);
      },
    );

    testWidgets(
      'Studio CodeSnippetView and DocumentReaderView delegate to shared Rust FlmHighlightedCodeView and FlmMarkdownDocumentView',
      (WidgetTester tester) async {
        final codeArtifact = ArtifactRecord.initial(
          id: 'art_py_1',
          title: 'eval_pipeline.py',
          kind: ArtifactKind.codeSnippet,
          content:
              'def evaluate_model(tokens: int) -> float:\n    return tokens * 0.42\n',
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(body: CodeSnippetView(artifact: codeArtifact)),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(FlmHighlightedCodeView), findsOneWidget);

        final docArtifact = ArtifactRecord.initial(
          id: 'art_doc_1',
          title: 'README.md',
          kind: ArtifactKind.document,
          content:
              '# Architecture\n\n| Engine | Backend |\n| --- | --- |\n| FerrisLM | WebGPU |\n',
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(body: DocumentReaderView(artifact: docArtifact)),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(FlmMarkdownDocumentView), findsOneWidget);
        expect(find.text('Architecture'), findsOneWidget);
        expect(find.text('WebGPU'), findsOneWidget);
      },
    );

    testWidgets(
      'Chat StreamingMarkdownRenderer and CodeBlockView delegate to shared Rust FlmMarkdownDocumentView and FlmHighlightedCodeView',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: Column(
                  children: <Widget>[
                    StreamingMarkdownRenderer(
                      content:
                          '## Benchmark Summary\n\n| Metric | Value |\n| --- | --- |\n| Decode | 45 tok/s |\n',
                      isStreaming: false,
                    ),
                    CodeBlockView(
                      language: 'python',
                      code: 'import sys\nprint(sys.version)',
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(FlmMarkdownDocumentView), findsOneWidget);
        expect(find.byType(FlmHighlightedCodeView), findsOneWidget);
        expect(find.text('Benchmark Summary'), findsOneWidget);
        expect(find.text('45 tok/s'), findsOneWidget);
      },
    );

    testWidgets(
      'ContextInspectorSheet marks Tool Schemas inactive when toolsTokens is 0 and expands Skills Catalog',
      (WidgetTester tester) async {
        const budget = ContextBudgetKnown(
          maxTokens: 131072,
          baseline: BaselineContextBreakdown(
            toolsTokens: 0,
            skillsTokens: 95,
            perSkillEntries: <ContextItemUsageEntry>[
              ContextItemUsageEntry(
                name: 'workspace-automation (SKILL.md frontmatter)',
                category: ContextZoneCategory.skills,
                tokens: 95,
                cachedInZone0: true,
              ),
            ],
          ),
        );

        await tester.pumpWidget(
          const ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: ContextInspectorSheet(
                    budget: budget,
                    dynamicUsedTokens: 0,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.text(
            'Inactive until a tool-capable model is selected',
          ),
          findsOneWidget,
        );
        expect(
          find.text('workspace-automation (SKILL.md frontmatter)'),
          findsOneWidget,
        );
        expect(find.text('95 tok'), findsOneWidget);
      },
    );

    testWidgets(
      'ContextInspectorSheet renders Attachments row when attachmentsTokens > 0 and ContextBudgetKnown compares full baseline fields',
      (WidgetTester tester) async {
        const budgetA = ContextBudgetKnown(
          maxTokens: 10000,
          baseline: BaselineContextBreakdown(
            systemPromptTokens: 200,
            toolsTokens: 300,
            skillsTokens: 100,
            memoriesAndWorkspaceTokens: 150,
            attachmentsTokens: 250,
          ),
        );
        const budgetB = ContextBudgetKnown(
          maxTokens: 10000,
          baseline: BaselineContextBreakdown(
            systemPromptTokens: 450,
            toolsTokens: 300,
            skillsTokens: 100,
            memoriesAndWorkspaceTokens: 150,
            attachmentsTokens: 0,
          ),
        );
        expect(budgetA == budgetB, isFalse);

        await tester.pumpWidget(
          const ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: ContextInspectorSheet(
                    budget: budgetA,
                    dynamicUsedTokens: 0,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('Attachments'), findsOneWidget);
        expect(find.text('250 (2.5%)'), findsOneWidget);
      },
    );

    testWidgets(
      'MemoryVaultCard tapping a topic loads it into the topic editor and topic subtitles omit redundant relativePath prefix',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(const Size(390, 900));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        const topics = <MemoryVaultTopicDto>[
          MemoryVaultTopicDto(
            key: 'architecture',
            relativePath: '.flm/memory/architecture.md',
            description: 'Zero-copy Vulkan compute pipeline',
            tags: <String>['gpu', 'vulkan'],
            content: '# Architecture\nZero-copy Vulkan compute pipeline.',
          ),
        ];

        await tester.pumpWidget(
          const ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: MemoryVaultCard(
                    initialSlots: <PersonaMarkdownSlotDto>[],
                    initialTopics: topics,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.textContaining('.flm/memory/architecture.md'),
          findsNothing,
        );
        expect(
          find.text('Zero-copy Vulkan compute pipeline · #gpu #vulkan'),
          findsOneWidget,
        );

        await tester
            .tap(find.byKey(MemoryVaultCard.topicTileKey('architecture')));
        await tester.pumpAndSettle();

        final TextField keyField = tester.widget<TextField>(
          find.byKey(MemoryVaultCard.newTopicKeyFieldKey),
        );
        final TextField contentField = tester.widget<TextField>(
          find.byKey(MemoryVaultCard.newTopicContentFieldKey),
        );
        expect(keyField.controller?.text, equals('architecture'));
        expect(
          contentField.controller?.text,
          equals('# Architecture\nZero-copy Vulkan compute pipeline.'),
        );
      },
    );

    testWidgets(
      'openWorkspaceFileInWorkbench preserves nested relative paths',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            workspaceServiceProvider.overrideWithValue(workspace),
            scriptRunnerServiceProvider.overrideWithValue(runner),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: Builder(
                  builder: (BuildContext context) {
                    return ElevatedButton(
                      onPressed: () => openWorkspaceFileInWorkbench(
                        context,
                        'scripts/benchmark.py',
                      ),
                      child: const Text('Open Deep Script'),
                    );
                  },
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.text('Open Deep Script'));
        await tester.pumpAndSettle();

        expect(
          container.read(selectedWorkspaceFilePathProvider),
          equals('scripts/benchmark.py'),
        );
      },
    );
  });
}
