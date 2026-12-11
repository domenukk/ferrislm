import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact.dart';
import 'package:ferrislm_app/src/features/studio/models/mermaid_diagram_parser.dart';
import 'package:ferrislm_app/src/features/studio/models/studio_tab.dart';
import 'package:ferrislm_app/src/features/studio/models/table_data_model.dart';
import 'package:ferrislm_app/src/features/studio/presentation/studio_workbench.dart';
import 'package:ferrislm_app/src/features/studio/presentation/study_deck_view.dart';
import 'package:ferrislm_app/src/features/studio/providers/studio_provider.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/features/tool/presentation/interactive_file_diff_modal.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  setUp(ModalGate.resetForTesting);

  group('StudioWorkbench & StudioHeader responsive audit', () {
    testWidgets(
      'StudioWorkbench renders on 390x844 phone without RenderFlex overflow and StudioHeader tabs do not truncate Activity',
      (WidgetTester tester) async {
        const Size phoneSize = Size(390, 844);
        await tester.binding.setSurfaceSize(phoneSize);
        tester.view.physicalSize = phoneSize;
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() async {
          await tester.binding.setSurfaceSize(null);
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
        );
        addTearDown(container.dispose);

        final StudioNotifier notifier = container.read(studioProvider.notifier);
        final ArtifactRecord v1 = ArtifactRecord.initial(
          id: 'art_phone_bench',
          title: 'benchmark_results.csv',
          kind: ArtifactKind.dataSheet,
          content: 'Model,Decode tok/s\nQwen3.5-0.8B,118.4\n',
        );
        notifier.openArtifact(v1, snapPoint: 0.9, tab: StudioTab.preview);
        notifier.patchArtifact(
          newContent:
              'Model,Decode tok/s\nQwen3.5-0.8B,118.4\nQwen2.5-0.5B,52.8\n',
          summary: 'v2 row',
        );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: Scaffold(
                body: StudioWorkbench(onClose: () {}),
              ),
            ),
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 250));

        expect(tester.takeException(), isNull);
        expect(find.text('Activity'), findsOneWidget);
        expect(find.textContaining('Activity / Co'), findsNothing);

        // Verify StudioNotifier.scrubVersion adjusts compareOldVersion so v1 <-> v1 never occurs.
        notifier.toggleCompareDiff(enabled: true, oldVersion: 1);
        notifier.scrubVersion('art_phone_bench', 1);
        expect(container.read(studioProvider).compareOldVersion, equals(2));
      },
    );
  });

  group('StudyDeckView & StudyDeckQuizCanvas audit', () {
    testWidgets(
      'completing a quiz and switching back to Flashcards mode does not throw RangeError, and toggling modes cannot score-farm > 100%',
      (WidgetTester tester) async {
        final ArtifactRecord deckArtifact = ArtifactRecord.initial(
          id: 'deck_audit',
          title: 'Systems Study Deck',
          kind: ArtifactKind.studyDeck,
          content:
              '[{"front":"Q1: What is PagedAttention?","back":"Block KV allocation","options":["Block KV allocation","Dense copy"],"correct_index":0},'
              '{"front":"Q2: What is RoPE?","back":"Rotary Position Embedding","options":["Absolute Sinusoidal","Rotary Position Embedding"],"correct_index":1}]',
        );

        await tester.pumpWidget(
          MaterialApp(
            debugShowCheckedModeBanner: false,
            theme: AppTheme.dark(),
            home: Scaffold(
              body: StudyDeckView(artifact: deckArtifact),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Switch to Quiz mode
        await tester.tap(find.byIcon(Icons.quiz_outlined));
        await tester.pumpAndSettle();

        // Answer Q1 correctly
        await tester.tap(find.text('Block KV allocation'));
        await tester.pumpAndSettle();
        expect(find.text('Score: 1 / 1'), findsOneWidget);

        // Toggle to Flashcards and back to Quiz on Q1 and try answering Q1 again
        await tester.tap(find.byIcon(Icons.style_outlined));
        await tester.pumpAndSettle();
        await tester.tap(find.byIcon(Icons.quiz_outlined));
        await tester.pumpAndSettle();

        await tester.tap(find.text('Block KV allocation'));
        await tester.pumpAndSettle();
        // Score must remain 1 / 1 (cannot farm > 100% on the same card)
        expect(find.text('Score: 1 / 1'), findsOneWidget);

        // Advance to Q2
        await tester.tap(find.text(StudyDeckConstants.nextQuestionLabel));
        await tester.pumpAndSettle();

        // Answer Q2 correctly
        await tester.tap(find.text('Rotary Position Embedding'));
        await tester.pumpAndSettle();
        expect(find.text('Score: 2 / 2'), findsOneWidget);

        // View Results (advances _currentIndex to _cards.length)
        await tester.tap(find.text(StudyDeckConstants.viewResultsLabel));
        await tester.pumpAndSettle();
        expect(find.byType(StudyDeckScoreSummary), findsOneWidget);
        expect(find.text('You scored 2 out of 2 (100%)'), findsOneWidget);

        // Switch back to Flashcards mode after finishing the quiz — must NOT throw RangeError!
        await tester.tap(find.byIcon(Icons.style_outlined));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(find.byType(StudyDeckFlashcardCanvas), findsOneWidget);
      },
    );
  });

  group('TableDataModel & MermaidDiagramParser audit', () {
    test(
        'TableDataModel.fromCsv(model.toCsv()) round-trips cells containing commas and quotes',
        () {
      const TableDataModel original = TableDataModel(
        columns: <String>['Model, Variant', 'Notes "Quoted"', 'Ratio'],
        rows: <List<String>>[
          <String>['Qwen2.5, 0.5B', 'Fast "int4" kernel', '1,2'],
          <String>['Qwen3.5; 0.8B', 'Baseline | CPU', '\$1,250.50'],
        ],
      );

      final String csv = original.toCsv();
      final TableDataModel roundTripped = TableDataModel.fromCsv(csv);

      expect(roundTripped.columns, equals(original.columns));
      expect(roundTripped.rows, equals(original.rows));

      // Verify "1,2" is preserved as a string in JSON export rather than parsed as 12.0,
      // while "$1,250.50" is parsed as 1250.5.
      final String jsonStr = roundTripped.toJsonString();
      expect(jsonStr, contains('"1,2"'));
      expect(jsonStr, contains('1250.5'));
    });

    test(
      'MermaidDiagramParser.parse ignores ```mermaid fences / subgraph / end and preserves rich node labels defined after an edge',
      () {
        const String rawMermaid = '''
```mermaid
flowchart LR
  subgraph Engine
    direction TB
    A --> B
    A["Token Embedding<br/>fp16"]
    B["GQA Attention"]
    style A fill:#f9f,stroke:#333
  end
```
''';

        const MermaidDiagramParser parser = MermaidDiagramParser();
        final MermaidParsedGraph graph = parser.parse(rawMermaid);

        expect(graph.diagramType, equals('Flowchart'));
        expect(graph.nodes.length, equals(2));
        expect(
          graph.nodes[0],
          equals(
            const MermaidNode(
              id: 'A',
              label: 'Token Embedding',
              sublabel: 'fp16',
            ),
          ),
        );
        expect(
          graph.nodes[1],
          equals(
            const MermaidNode(
              id: 'B',
              label: 'GQA Attention',
            ),
          ),
        );
        expect(graph.edges.length, equals(1));
        expect(graph.edges.first.fromId, equals('A'));
        expect(graph.edges.first.toId, equals('B'));
      },
    );
  });

  group('Tool modals route through ModalGate.show', () {
    testWidgets(
        'InteractiveFileDiffModal.showForTool increments ModalGate.activeModalCount',
        (
      WidgetTester tester,
    ) async {
      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: Builder(
                builder: (BuildContext context) => ElevatedButton(
                  onPressed: () {
                    InteractiveFileDiffModal.showForTool(
                      context,
                      tool: const ToolExecution(
                        id: 'tool_modal_gate',
                        name: 'view_file',
                        rawArgs: '{"path": "src/lib.rs"}',
                        lifecycle: ToolLifecycleState.done,
                      ),
                    );
                  },
                  child: const Text('Open Diff Modal'),
                ),
              ),
            ),
          ),
        ),
      );

      await tester.tap(find.text('Open Diff Modal'));
      await tester.pumpAndSettle();

      expect(ModalGate.activeModalCount, equals(1));
    });
  });
}
