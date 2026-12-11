import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/studio/models/artifact.dart';
import 'package:ferrislm_app/src/features/studio/models/flashcard_item.dart';
import 'package:ferrislm_app/src/features/studio/models/table_data_model.dart';

void main() {
  group('L27.7 — ArtifactKind Enum Taxonomy & Properties', () {
    test('all 6 artifact kinds have expected metadata and colors', () {
      expect(ArtifactKind.values.length, equals(6));

      expect(ArtifactKind.document.fileExtension, equals('.md'));
      expect(ArtifactKind.document.mimeType, equals('text/markdown'));
      expect(ArtifactKind.document.displayName, equals('Document'));
      expect(ArtifactKind.document.badgeColor, equals(const Color(0xFF2E7D32)));

      expect(ArtifactKind.dataSheet.fileExtension, equals('.csv'));
      expect(ArtifactKind.dataSheet.mimeType, equals('text/csv'));
      expect(ArtifactKind.dataSheet.displayName, equals('Data Sheet'));
      expect(
        ArtifactKind.dataSheet.badgeColor,
        equals(const Color(0xFF1565C0)),
      );

      expect(ArtifactKind.visualDiagram.fileExtension, equals('.svg'));
      expect(ArtifactKind.visualDiagram.mimeType, equals('image/svg+xml'));
      expect(ArtifactKind.visualDiagram.displayName, equals('Visual Diagram'));
      expect(
        ArtifactKind.visualDiagram.badgeColor,
        equals(const Color(0xFF6A1B9A)),
      );

      expect(ArtifactKind.studyDeck.fileExtension, equals('.json'));
      expect(ArtifactKind.studyDeck.mimeType, equals('application/json'));
      expect(ArtifactKind.studyDeck.displayName, equals('Study Deck'));
      expect(
        ArtifactKind.studyDeck.badgeColor,
        equals(const Color(0xFFE65100)),
      );

      expect(ArtifactKind.interactiveWebApp.fileExtension, equals('.html'));
      expect(ArtifactKind.interactiveWebApp.mimeType, equals('text/html'));
      expect(ArtifactKind.interactiveWebApp.displayName, equals('Web App'));
      expect(
        ArtifactKind.interactiveWebApp.badgeColor,
        equals(const Color(0xFFC2185B)),
      );

      expect(ArtifactKind.codeSnippet.displayName, equals('Code Snippet'));
      expect(
        ArtifactKind.codeSnippet.badgeColor,
        equals(const Color(0xFF37474F)),
      );
    });

    test('parses from MIME types and extensions accurately', () {
      expect(
        ArtifactKind.fromMimeOrExtension('text/markdown'),
        equals(ArtifactKind.document),
      );
      expect(
        ArtifactKind.fromMimeOrExtension('.md'),
        equals(ArtifactKind.document),
      );
      expect(
        ArtifactKind.fromMimeOrExtension('text/csv'),
        equals(ArtifactKind.dataSheet),
      );
      expect(
        ArtifactKind.fromMimeOrExtension('.csv'),
        equals(ArtifactKind.dataSheet),
      );
      expect(
        ArtifactKind.fromMimeOrExtension('.mermaid'),
        equals(ArtifactKind.visualDiagram),
      );
      expect(
        ArtifactKind.fromMimeOrExtension('.svg'),
        equals(ArtifactKind.visualDiagram),
      );
      expect(
        ArtifactKind.fromMimeOrExtension('application/json'),
        equals(ArtifactKind.studyDeck),
      );
      expect(
        ArtifactKind.fromMimeOrExtension('text/html'),
        equals(ArtifactKind.interactiveWebApp),
      );
      expect(
        ArtifactKind.fromMimeOrExtension('rust'),
        equals(ArtifactKind.codeSnippet),
      );
      expect(
        ArtifactKind.fromMimeOrExtension('unknown/mime'),
        equals(ArtifactKind.codeSnippet),
      );
    });
  });

  group('L27.7 — ArtifactRecord Version Scrubbing & History', () {
    test(
      'tracks version history and allows scrubbing to historical versions',
      () {
        final now = DateTime.now();
        final v1 = ArtifactVersion(
          versionNumber: 1,
          content: '# Title\nInitial paragraph.',
          createdAt: now,
          author: 'assistant',
          summary: 'Created initial draft',
        );

        final record = ArtifactRecord(
          identifier: 'doc_1',
          title: 'Project Architecture',
          kind: ArtifactKind.document,
          versions: [v1],
          activeVersionNumber: 1,
        );

        expect(record.versionCount, equals(1));
        expect(record.latestVersionNumber, equals(1));
        expect(record.content, equals('# Title\nInitial paragraph.'));

        final v2 = ArtifactVersion(
          versionNumber: 2,
          content: '# Title\nUpdated paragraph.\n- Item 1',
          createdAt: now.add(const Duration(seconds: 10)),
          author: 'assistant',
          summary: 'Added list item',
        );

        final updatedRecord = record.withNewVersion(v2);
        expect(updatedRecord.versionCount, equals(2));
        expect(updatedRecord.latestVersionNumber, equals(2));
        expect(
          updatedRecord.content,
          equals('# Title\nUpdated paragraph.\n- Item 1'),
        );

        // Scrub back to v1
        final scrubbed = updatedRecord.scrubTo(1);
        expect(scrubbed.activeVersionNumber, equals(1));
        expect(scrubbed.content, equals('# Title\nInitial paragraph.'));

        // Scrub forward to v2
        final scrubbedV2 = scrubbed.scrubTo(2);
        expect(scrubbedV2.activeVersionNumber, equals(2));
        expect(
          scrubbedV2.content,
          equals('# Title\nUpdated paragraph.\n- Item 1'),
        );
      },
    );

    test('computes line diff between two versions', () {
      final now = DateTime.now();
      final record = ArtifactRecord(
        identifier: 'doc_diff',
        title: 'Diff Spec',
        kind: ArtifactKind.document,
        versions: [
          ArtifactVersion(
            versionNumber: 1,
            content: 'Line A\nLine B\nLine C',
            createdAt: now,
          ),
          ArtifactVersion(
            versionNumber: 2,
            content: 'Line A\nLine B modified\nLine C\nLine D',
            createdAt: now.add(const Duration(seconds: 5)),
          ),
        ],
      );

      final diff = record.computeDiffBetween(1, 2);
      expect(diff.hasChanges, isTrue);
      expect(diff.additionsCount, greaterThan(0));
      expect(diff.deletionsCount, greaterThan(0));
    });
  });

  group('L27.7 — ArtifactDiff LCS Line Diff Engine', () {
    test('identical text produces no changes', () {
      final diff = ArtifactDiff.compute('Line 1\nLine 2', 'Line 1\nLine 2');
      expect(diff.hasChanges, isFalse);
      expect(diff.additionsCount, equals(0));
      expect(diff.deletionsCount, equals(0));
      expect(diff.lines.length, equals(2));
      expect(diff.lines.every((l) => l.kind == DiffKind.unchanged), isTrue);
    });

    test('detects added and deleted lines accurately', () {
      final diff = ArtifactDiff.compute(
        'Alpha\nBeta\nGamma',
        'Alpha\nBeta 2\nGamma\nDelta',
      );
      expect(diff.hasChanges, isTrue);
      expect(diff.additionsCount, equals(2));
      expect(diff.deletionsCount, equals(1));

      final addedLines =
          diff.lines.where((l) => l.kind == DiffKind.addition).toList();
      expect(addedLines.length, equals(2));
      expect(addedLines[0].text, equals('Beta 2'));
      expect(addedLines[1].text, equals('Delta'));

      final deletedLines =
          diff.lines.where((l) => l.kind == DiffKind.deletion).toList();
      expect(deletedLines.length, equals(1));
      expect(deletedLines[0].text, equals('Beta'));
    });
  });

  group('L27.7 — XML Envelope Parsing', () {
    test('parses closed single and multiple artifact envelopes', () {
      const payload = '''
Here is the plan for our module:
<flm:artifact identifier="sys_plan" title="System Plan" type="document">
# System Plan
1. Core engine
2. UI surfaces
</flm:artifact>

And here is the initial dataset:
<flm:artifact identifier="perf_csv" title="Performance Data" type="dataSheet">
metric,value
p50,1.2
p99,4.5
</flm:artifact>
Done!''';

      final artifacts = ArtifactRecord.parseEnvelopes(payload);
      expect(artifacts.length, equals(2));

      expect(artifacts[0].identifier, equals('sys_plan'));
      expect(artifacts[0].title, equals('System Plan'));
      expect(artifacts[0].kind, equals(ArtifactKind.document));
      expect(artifacts[0].content, contains('# System Plan'));

      expect(artifacts[1].identifier, equals('perf_csv'));
      expect(artifacts[1].title, equals('Performance Data'));
      expect(artifacts[1].kind, equals(ArtifactKind.dataSheet));
      expect(artifacts[1].content, contains('metric,value'));
    });

    test('gracefully parses unclosed streaming envelope', () {
      const streamingPayload = '''
Generating code now:
<flm:artifact identifier="calc_py" title="Calculator" type="codeSnippet">
def add(a, b):
    return a + b
''';

      final artifacts = ArtifactRecord.parseEnvelopes(streamingPayload);
      expect(artifacts.length, equals(1));
      expect(artifacts[0].identifier, equals('calc_py'));
      expect(artifacts[0].title, equals('Calculator'));
      expect(artifacts[0].kind, equals(ArtifactKind.codeSnippet));
      expect(artifacts[0].content, contains('def add(a, b):'));
    });
  });

  group('L27.9 — FlashcardItem Active Recall Parsing', () {
    test('parses JSON format flashcards list', () {
      const jsonStr = '''
[
  {"front": "What is LCS?", "back": "Longest Common Subsequence", "category": "Algorithms"},
  {"front": "What is SIMD?", "back": "Single Instruction Multiple Data"}
]
''';
      final cards = FlashcardItem.parseDeck(jsonStr);
      expect(cards.length, equals(2));
      expect(cards[0].front, equals('What is LCS?'));
      expect(cards[0].back, equals('Longest Common Subsequence'));
      expect(cards[0].category, equals('Algorithms'));
      expect(cards[1].front, equals('What is SIMD?'));
      expect(cards[1].back, equals('Single Instruction Multiple Data'));
    });

    test('parses markdown format flashcards fallback', () {
      const mdStr = '''
Q: What is Rust's primary promise?
A: Memory safety without garbage collection.
---
Q: What is Flutter's UI model?
A: Reactive widget tree with Skia/Impeller renderer.
''';
      final cards = FlashcardItem.parseDeck(mdStr);
      expect(cards.length, equals(2));
      expect(cards[0].front, contains("What is Rust's primary promise?"));
      expect(cards[0].back, contains('Memory safety'));
      expect(cards[1].front, contains("Flutter's UI model"));
      expect(cards[1].back, contains('Reactive widget tree'));
    });
  });

  group('L27.8 — TableDataModel Parsing, Sorting & Export', () {
    test('parses CSV data and performs sorting and searching', () {
      const csv = '''Name,Age,Score
Alice,30,95.5
Bob,25,88.0
Charlie,35,92.3''';

      final model = TableDataModel.fromCsv(csv);
      expect(model.headers, equals(['Name', 'Age', 'Score']));
      expect(model.rows.length, equals(3));

      // Search
      final searchFiltered = model.filter('Bob');
      expect(searchFiltered.rows.length, equals(1));
      expect(searchFiltered.rows[0][0], equals('Bob'));

      // Sort numeric column descending
      final sortedAgeDesc = model.sortByColumn(1, ascending: false);
      expect(sortedAgeDesc.rows[0][0], equals('Charlie'));
      expect(sortedAgeDesc.rows[2][0], equals('Bob'));

      // Export to CSV
      final exportedCsv = model.toCsv();
      expect(exportedCsv, contains('Alice,30,95.5'));

      // Export to JSON
      final exportedJson = model.toJsonString();
      expect(exportedJson, contains('"Name": "Alice"'));
    });

    test('parses JSON tabular data', () {
      const jsonStr = '''
[
  {"Item": "CPU", "Count": 4},
  {"Item": "GPU", "Count": 1}
]''';
      final model = TableDataModel.fromJsonString(jsonStr);
      expect(model.headers, equals(['Item', 'Count']));
      expect(model.rows.length, equals(2));
      expect(model.rows[0], equals(['CPU', '4']));
      expect(model.rows[1], equals(['GPU', '1']));
    });
  });
}
