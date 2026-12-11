import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_visualization.dart';
import 'package:ferrislm_app/src/features/tool/presentation/interactive_file_diff_modal.dart';

void main() {
  group('L70.C.3 InteractiveFileDiffModal Tests', () {
    testWidgets(
      'Renders empty state without synthesized SlotPool fallback diff',
      (tester) async {
        const ToolExecution toolWithoutDiff = ToolExecution(
          id: 'tool_1',
          name: 'shell_exec',
          rawArgs: '{"command": "ls -la"}',
          lifecycle: ToolLifecycleState.done,
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: Builder(
                  builder: (ctx) => ElevatedButton(
                    key: const Key('open_modal_btn'),
                    onPressed: () => InteractiveFileDiffModal.showForTool(
                      ctx,
                      tool: toolWithoutDiff,
                    ),
                    child: const Text('Open'),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('open_modal_btn')));
        await tester.pumpAndSettle();

        // Empty state key is shown
        expect(
          find.byKey(InteractiveFileDiffModal.emptyStateKey),
          findsOneWidget,
        );

        // Verify no hardcoded SlotPool fallback diff exists in the tree!
        expect(find.textContaining('SlotPool'), findsNothing);
        expect(find.textContaining('MemoryLimiter'), findsNothing);
      },
    );

    testWidgets('Renders real diff lines with addition and deletion gutters', (
      tester,
    ) async {
      const String testPath = 'src/models/transformer.rs';
      final diffVis = FileDiffVisualization(
        path: testPath,
        beforeContent: 'fn compute() {\n    let a = 1;\n}',
        afterContent: 'fn compute() {\n    let a = 2;\n    let b = 3;\n}',
        unifiedDiff:
            '@@ -2,2 +2,3 @@\n-    let a = 1;\n+    let a = 2;\n+    let b = 3;',
        linesAdded: 2,
        linesRemoved: 1,
        canRevert: true,
        hunks: <DiffHunk>[
          DiffHunk(
            header: '@@ -2,2 +2,3 @@',
            lines: <DiffHunkLine>[
              DiffHunkLine(
                kind: DiffLineKind.removed,
                lineNumberBefore: 2,
                lineNumberAfter: null,
                text: '    let a = 1;',
              ),
              DiffHunkLine(
                kind: DiffLineKind.added,
                lineNumberBefore: null,
                lineNumberAfter: 2,
                text: '    let a = 2;',
              ),
              DiffHunkLine(
                kind: DiffLineKind.added,
                lineNumberBefore: null,
                lineNumberAfter: 3,
                text: '    let b = 3;',
              ),
            ],
          ),
        ],
      );

      final inspection = FileInspection.fromFileDiff(diffVis);

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: InteractiveFileDiffModal(inspection: inspection),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text(testPath), findsOneWidget);
      expect(find.text('+2'), findsOneWidget);
      expect(find.text('-1'), findsOneWidget);
      expect(
        find.byWidgetPredicate(
          (w) => w is RichText && w.text.toPlainText().contains('let a = 1;'),
        ),
        findsOneWidget,
      );
      expect(
        find.byWidgetPredicate(
          (w) => w is RichText && w.text.toPlainText().contains('let a = 2;'),
        ),
        findsOneWidget,
      );
      expect(
        find.byWidgetPredicate(
          (w) => w is RichText && w.text.toPlainText().contains('let b = 3;'),
        ),
        findsOneWidget,
      );
      expect(find.text('+'), findsNWidgets(2));
      expect(find.text('-'), findsOneWidget);
    });

    testWidgets(
      'Tapping Revert File invokes onRevert callback with file path',
      (tester) async {
        const String targetPath = 'crates/flm-common/src/policy.rs';
        final diffVis = FileDiffVisualization(
          path: targetPath,
          beforeContent: 'original',
          afterContent: 'modified',
          unifiedDiff: '@@ -1 +1 @@\n-original\n+modified',
          linesAdded: 1,
          linesRemoved: 1,
          canRevert: true,
          hunks: <DiffHunk>[
            DiffHunk(
              header: '@@ -1 +1 @@',
              lines: <DiffHunkLine>[
                DiffHunkLine(
                  kind: DiffLineKind.removed,
                  lineNumberBefore: 1,
                  lineNumberAfter: null,
                  text: 'original',
                ),
                DiffHunkLine(
                  kind: DiffLineKind.added,
                  lineNumberBefore: null,
                  lineNumberAfter: 1,
                  text: 'modified',
                ),
              ],
            ),
          ],
        );

        final inspection = FileInspection.fromFileDiff(diffVis);
        String? revertedPath;

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: InteractiveFileDiffModal(
                  inspection: inspection,
                  onRevert: (path) async {
                    revertedPath = path;
                  },
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final revertFinder = find.byKey(
          InteractiveFileDiffModal.revertButtonKey,
        );
        expect(revertFinder, findsOneWidget);

        await tester.tap(revertFinder);
        await tester.pumpAndSettle();

        expect(revertedPath, equals(targetPath));
        expect(find.text('Reverted policy.rs'), findsOneWidget);
      },
    );

    testWidgets('Revert button is absent when onRevert callback is null', (
      tester,
    ) async {
      const String targetPath = 'crates/flm-common/src/types.rs';
      const diffVis = FileDiffVisualization(
        path: targetPath,
        beforeContent: 'old',
        afterContent: 'new',
        unifiedDiff: '@@ -1 +1 @@\n-old\n+new',
        linesAdded: 1,
        linesRemoved: 1,
        canRevert: true,
        hunks: <DiffHunk>[],
      );

      final inspection = FileInspection.fromFileDiff(diffVis);

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: InteractiveFileDiffModal(
                inspection: inspection,
                onRevert: null,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(
        find.byKey(InteractiveFileDiffModal.revertButtonKey),
        findsNothing,
      );
    });

    testWidgets(
      'Revert button is absent when inspection.canRevert is false even if onRevert is provided',
      (tester) async {
        const String targetPath = 'crates/flm-common/src/readonly.rs';
        const diffVis = FileDiffVisualization(
          path: targetPath,
          beforeContent: 'old',
          afterContent: 'new',
          unifiedDiff: '@@ -1 +1 @@\n-old\n+new',
          linesAdded: 1,
          linesRemoved: 1,
          canRevert: false,
          hunks: <DiffHunk>[],
        );

        final inspection = FileInspection.fromFileDiff(diffVis);
        bool revertCalled = false;

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: InteractiveFileDiffModal(
                  inspection: inspection,
                  onRevert: (_) {
                    revertCalled = true;
                  },
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(InteractiveFileDiffModal.revertButtonKey),
          findsNothing,
        );
        expect(revertCalled, isFalse);
      },
    );
  });
}
