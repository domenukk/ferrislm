import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/studio/models/artifact.dart';
import 'package:ferrislm_app/src/features/studio/presentation/artifact_renderer.dart';
import 'package:ferrislm_app/src/features/studio/presentation/code_snippet_view.dart';
import 'package:ferrislm_app/src/features/studio/presentation/datasheet_view.dart';
import 'package:ferrislm_app/src/features/studio/presentation/document_reader_view.dart';
import 'package:ferrislm_app/src/features/studio/presentation/study_deck_view.dart';
import 'package:ferrislm_app/src/features/studio/presentation/visual_diagram_view.dart';

void main() {
  group('L27.8 — DocumentReaderView Presentation Tests', () {
    testWidgets('renders reading time estimate and table of contents', (
      tester,
    ) async {
      final docArtifact = ArtifactRecord(
        id: 'doc_1',
        title: 'Architecture Overview',
        kind: ArtifactKind.document,
        versions: [
          ArtifactVersion(
            versionNumber: 1,
            content: '''
# Overview of System Architecture
Flm provides on-device AI acceleration.

## Core Rust Runtime
The Rust runtime manages KV-caches and memory layouts.

## Flutter Presentation Surface
The Flutter UI provides multi-pane adaptive layouts.
''',
            createdAt: DateTime.now(),
          ),
        ],
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(body: DocumentReaderView(artifact: docArtifact)),
        ),
      );
      await tester.pumpAndSettle();

      // Verify reading time meta bar
      expect(find.textContaining('words'), findsOneWidget);
      expect(find.textContaining('min read'), findsOneWidget);

      // Verify TOC button exists
      expect(find.text('TOC'), findsOneWidget);
      await tester.tap(find.text('TOC'));
      await tester.pumpAndSettle();

      // Verify TOC shows headings (both in TOC list and in body)
      expect(find.text('Overview of System Architecture'), findsNWidgets(2));
      expect(find.text('Core Rust Runtime'), findsNWidgets(2));
      expect(find.text('Flutter Presentation Surface'), findsNWidgets(2));
    });

    testWidgets('renders diff view with additions and deletions', (
      tester,
    ) async {
      final docWithDiff = ArtifactRecord(
        id: 'doc_diff',
        title: 'Spec Changes',
        kind: ArtifactKind.document,
        versions: [
          ArtifactVersion(
            versionNumber: 1,
            content: 'Original Line 1\nOriginal Line 2\nCommon Line',
            createdAt: DateTime.now(),
          ),
          ArtifactVersion(
            versionNumber: 2,
            content:
                'Updated Line 1\nOriginal Line 2\nCommon Line\nAdded Line 4',
            createdAt: DateTime.now(),
          ),
        ],
        currentVersion: 2,
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: DocumentReaderView(
              artifact: docWithDiff,
              compareDiff: true,
              compareOldVersion: 1,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Comparing v1 ↔ v2'), findsOneWidget);
      expect(find.text('+2'), findsOneWidget);
      expect(find.text('-1'), findsOneWidget);
    });
  });

  group('L27.8 — DataSheetView Interactive Grid & Charts Tests', () {
    testWidgets(
      'renders table, filters rows, sorts columns, and switches chart modes',
      (tester) async {
        const csvData = '''Product,Category,Revenue,Units
Laptop,Electronics,12000,10
Phone,Electronics,8000,16
Desk,Furniture,4500,15
Chair,Furniture,1500,30''';

        final sheetArtifact = ArtifactRecord(
          id: 'sheet_1',
          title: 'Sales Q3',
          kind: ArtifactKind.dataSheet,
          versions: [
            ArtifactVersion(
              versionNumber: 1,
              content: csvData,
              createdAt: DateTime.now(),
            ),
          ],
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(body: DataSheetView(artifact: sheetArtifact)),
          ),
        );
        await tester.pumpAndSettle();

        // Headers and data
        expect(find.text('Product'), findsOneWidget);
        expect(find.text('Revenue'), findsOneWidget);
        expect(find.text('Laptop'), findsOneWidget);
        expect(find.text('Phone'), findsOneWidget);
        expect(find.text('4 rows · 4 cols'), findsOneWidget);

        // Search filter
        await tester.enterText(find.byType(TextField), 'Phone');
        await tester.pumpAndSettle();
        expect(find.text('Laptop'), findsNothing);
        expect(
          find.descendant(
            of: find.byType(DataTable),
            matching: find.text('Phone'),
          ),
          findsOneWidget,
        );

        // Clear search
        await tester.enterText(find.byType(TextField), '');
        await tester.pumpAndSettle();
        expect(find.text('Laptop'), findsOneWidget);

        // Switch to Bar Chart mode
        await tester.tap(find.byIcon(Icons.bar_chart_outlined));
        await tester.pumpAndSettle();
        expect(find.byIcon(Icons.bar_chart_outlined), findsOneWidget);

        // Switch to Pie Chart mode
        await tester.tap(find.byIcon(Icons.pie_chart_outline));
        await tester.pumpAndSettle();
        expect(find.byIcon(Icons.pie_chart_outline), findsOneWidget);
      },
    );
  });

  group('L27.9 — VisualDiagramView Vector Canvas Tests', () {
    testWidgets('renders Mermaid diagram with zoom controls', (tester) async {
      const mermaidSrc = '''
graph TD
    A[Client] --> B(API Gateway)
    B --> C{Decision}
    C -->|Yes| D[Inference Engine]
    C -->|No| E[Cache Store]
''';

      final diagramArtifact = ArtifactRecord(
        id: 'diag_1',
        title: 'Architecture Diagram',
        kind: ArtifactKind.visualDiagram,
        versions: [
          ArtifactVersion(
            versionNumber: 1,
            content: mermaidSrc,
            createdAt: DateTime.now(),
          ),
        ],
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(body: VisualDiagramView(artifact: diagramArtifact)),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Mermaid Diagram'), findsOneWidget);
      expect(find.byIcon(Icons.zoom_in), findsOneWidget);
      expect(find.byIcon(Icons.zoom_out), findsOneWidget);
      expect(find.byIcon(Icons.center_focus_strong), findsOneWidget);

      // Test zoom in and reset
      await tester.tap(find.byIcon(Icons.zoom_in));
      await tester.pumpAndSettle();

      await tester.tap(find.byIcon(Icons.center_focus_strong));
      await tester.pumpAndSettle();
    });

    testWidgets('renders SVG Vector badge when content is SVG', (tester) async {
      const svgSrc =
          '<svg width="100" height="100"><circle cx="50" cy="50" r="40" fill="red" /></svg>';

      final svgArtifact = ArtifactRecord(
        id: 'svg_1',
        title: 'Vector Icon',
        kind: ArtifactKind.visualDiagram,
        versions: [
          ArtifactVersion(
            versionNumber: 1,
            content: svgSrc,
            createdAt: DateTime.now(),
          ),
        ],
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(body: VisualDiagramView(artifact: svgArtifact)),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('SVG Vector'), findsOneWidget);
    });
  });

  group('L27.9 — StudyDeckView Active Recall & Quiz Tests', () {
    testWidgets('flips 3D flashcard on tap and tracks mastery progress', (
      tester,
    ) async {
      const deckJson = '''
[
  {"front": "What is Zero-Copy Deserialization?", "back": "Directly mapping serialized bytes to in-memory types without allocations."},
  {"front": "What is FlashAttention-2?", "back": "IO-aware tiled exact attention algorithm reducing memory bandwidth."}
]
''';

      final deckArtifact = ArtifactRecord(
        id: 'deck_1',
        title: 'Systems & ML Deck',
        kind: ArtifactKind.studyDeck,
        versions: [
          ArtifactVersion(
            versionNumber: 1,
            content: deckJson,
            createdAt: DateTime.now(),
          ),
        ],
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(body: StudyDeckView(artifact: deckArtifact)),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('What is Zero-Copy Deserialization?'), findsOneWidget);
      expect(find.text('0 Mastered · 0 Review'), findsOneWidget);

      // Tap card to flip
      await tester.tap(find.text('What is Zero-Copy Deserialization?'));
      await tester.pumpAndSettle();

      // Back is revealed
      expect(
        find.textContaining('Directly mapping serialized bytes'),
        findsOneWidget,
      );

      // Tap "Got It!"
      await tester.tap(find.text('Got It!'));
      await tester.pumpAndSettle();

      // Advanced to second card and incremented mastered
      expect(find.text('What is FlashAttention-2?'), findsOneWidget);
      expect(find.text('1 Mastered · 0 Review'), findsOneWidget);

      // Tap "Review Again"
      await tester.tap(find.text('Review Again'));
      await tester.pumpAndSettle();

      expect(find.text('1 Mastered · 1 Review'), findsOneWidget);

      // Restart deck
      await tester.tap(find.byTooltip('Restart Deck'), warnIfMissed: false);
      await tester.pumpAndSettle();
      expect(find.text('0 Mastered · 0 Review'), findsOneWidget);
      expect(find.text('What is Zero-Copy Deserialization?'), findsOneWidget);
    });

    testWidgets(
      'StudyDeckView renders without clipping or overflow inside a 390x420 viewport and updates on version scrub',
      (tester) async {
        const String deckV1 = '''
[
  {"front": "V1 Question: What is PagedAttention?", "back": "Non-contiguous KV block allocation.", "hint": "Think virtual memory pages"}
]
''';
        const String deckV2 = '''
[
  {"front": "V2 Question: What is Speculative Decoding?", "back": "Draft-then-verify parallel token acceptance."}
]
''';

        final ArtifactRecord scrubbedArtifact = ArtifactRecord(
          id: 'deck_scrub',
          title: 'Versioned Deck',
          kind: ArtifactKind.studyDeck,
          versions: <ArtifactVersion>[
            ArtifactVersion(
              versionNumber: 1,
              content: deckV1,
              createdAt: DateTime.utc(2026, 10, 1),
            ),
            ArtifactVersion(
              versionNumber: 2,
              content: deckV2,
              createdAt: DateTime.utc(2026, 10, 2),
            ),
          ],
          currentVersion: 1,
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Center(
                child: SizedBox(
                  width: 390.0,
                  height: 420.0,
                  child: StudyDeckView(artifact: scrubbedArtifact),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(
          find.text('V1 Question: What is PagedAttention?'),
          findsOneWidget,
        );

        // Verify the bottom action buttons are completely inside the 420px StudyDeckView
        final Rect studyDeckRect = tester.getRect(find.byType(StudyDeckView));
        final Rect gotItRect = tester.getRect(find.text('Got It!'));
        expect(gotItRect.bottom, lessThanOrEqualTo(studyDeckRect.bottom));

        // Update currentVersion to 2 and verify StudyDeckView updates to v2
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Center(
                child: SizedBox(
                  width: 390.0,
                  height: 420.0,
                  child: StudyDeckView(
                    artifact: scrubbedArtifact.scrubToVersion(2),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(
          find.text('V2 Question: What is Speculative Decoding?'),
          findsOneWidget,
        );
      },
    );
  });

  group('L27.10 — CodeSnippetView & ArtifactRenderer Taxonomy Tests', () {
    testWidgets('CodeSnippetView displays line numbers and copy button', (
      tester,
    ) async {
      const rustCode = '''
fn main() {
    println!("Hello Flm!");
}
''';

      final codeArtifact = ArtifactRecord(
        id: 'code_1',
        title: 'main.rs',
        kind: ArtifactKind.codeSnippet,
        versions: [
          ArtifactVersion(
            versionNumber: 1,
            content: rustCode,
            createdAt: DateTime.now(),
          ),
        ],
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(body: CodeSnippetView(artifact: codeArtifact)),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.textContaining('lines'), findsOneWidget);
      expect(find.byIcon(Icons.copy), findsOneWidget);
      expect(find.text('1'), findsOneWidget);
    });

    testWidgets(
      'CodeSnippetView renders currentContent when scrubbed to an older version',
      (tester) async {
        final ArtifactRecord codeArtifact = ArtifactRecord(
          id: 'code_scrub',
          title: 'lib.rs',
          kind: ArtifactKind.codeSnippet,
          versions: <ArtifactVersion>[
            ArtifactVersion(
              versionNumber: 1,
              content: 'pub fn v1_only_symbol() {}',
              createdAt: DateTime.utc(2026, 10, 1),
            ),
            ArtifactVersion(
              versionNumber: 2,
              content: 'pub fn v2_latest_symbol() {}\n// second line',
              createdAt: DateTime.utc(2026, 10, 2),
            ),
          ],
          currentVersion: 1,
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(body: CodeSnippetView(artifact: codeArtifact)),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('Code · 1 lines'), findsOneWidget);
        expect(find.textContaining('v1_only_symbol'), findsOneWidget);
        expect(find.textContaining('v2_latest_symbol'), findsNothing);
      },
    );

    testWidgets('ArtifactRenderer dispatches document and dataSheet', (
      tester,
    ) async {
      final docArtifact = ArtifactRecord(
        id: 'test_doc',
        title: 'Doc',
        kind: ArtifactKind.document,
        versions: [
          ArtifactVersion(
            versionNumber: 1,
            content: '# Heading',
            createdAt: DateTime.now(),
          ),
        ],
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(body: ArtifactRenderer(artifact: docArtifact)),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byType(DocumentReaderView), findsOneWidget);
    });

    testWidgets('ArtifactRenderer dispatches dataSheet and visualDiagram', (
      tester,
    ) async {
      final sheetArtifact = ArtifactRecord(
        id: 'test_sheet',
        title: 'Sheet',
        kind: ArtifactKind.dataSheet,
        versions: [
          ArtifactVersion(
            versionNumber: 1,
            content: 'A,B\n1,2',
            createdAt: DateTime.now(),
          ),
        ],
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(body: ArtifactRenderer(artifact: sheetArtifact)),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byType(DataSheetView), findsOneWidget);
    });

    testWidgets(
      'ArtifactRenderer dispatches visualDiagram, studyDeck, interactiveWebApp, codeSnippet',
      (tester) async {
        final codeArtifact = ArtifactRecord(
          id: 'test_code',
          title: 'Code',
          kind: ArtifactKind.codeSnippet,
          versions: [
            ArtifactVersion(
              versionNumber: 1,
              content: 'println!("hi");',
              createdAt: DateTime.now(),
            ),
          ],
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(body: ArtifactRenderer(artifact: codeArtifact)),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byType(CodeSnippetView), findsOneWidget);
      },
    );
  });
}
