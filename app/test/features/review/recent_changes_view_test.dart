import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/features/review/recent_changes_view.dart';
import 'package:ferrislm_app/src/features/review/review_models.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('RecentChangesView widget tests', () {
    late List<FileChangeSet> sampleChanges;

    setUp(() {
      sampleChanges = <FileChangeSet>[
        FileChangeSet(
          turnId: '1',
          authorRunText: 'file_edit',
          timestamp: DateTime(2026, 9, 22, 10, 15, 30),
          isApproved: true,
          filePath: 'crates/flm-common/src/model.rs',
          comments: const <ReviewCommentModel>[],
          hunks: const <DiffHunk>[
            DiffHunk(
              header: '@@ -10,3 +10,5 @@',
              lines: <DiffLine>[
                RemovedDiffLine(oldLineNumber: 10, text: 'old_fn()'),
                AddedDiffLine(newLineNumber: 10, text: 'new_fn_1()'),
                AddedDiffLine(newLineNumber: 11, text: 'new_fn_2()'),
              ],
            ),
          ],
        ),
        FileChangeSet(
          turnId: '2',
          authorRunText: 'code_patch',
          timestamp: DateTime(2026, 9, 22, 10, 20, 0),
          isApproved: false,
          filePath: 'app/lib/main.dart',
          comments: const <ReviewCommentModel>[],
          hunks: const <DiffHunk>[
            DiffHunk(
              header: '@@ -1,2 +1,3 @@',
              lines: <DiffLine>[
                ContextDiffLine(
                  oldLineNumber: 1,
                  newLineNumber: 1,
                  text: 'void main() {',
                ),
                AddedDiffLine(newLineNumber: 2, text: '  runApp();'),
              ],
            ),
          ],
        ),
      ];
    });

    Widget createWidget({
      List<FileChangeSet>? changes,
      ValueChanged<FileChangeSet>? onReviewDiff,
      ValueChanged<FileChangeSet>? onRevertTurn,
    }) {
      return MaterialApp(
        home: Scaffold(
          body: SizedBox(
            width: 800.0,
            height: 700.0,
            child: RecentChangesView(
              changes: changes ?? sampleChanges,
              onReviewDiff: onReviewDiff,
              onRevertTurn: onRevertTurn,
            ),
          ),
        ),
      );
    }

    testWidgets('renders empty message when no changes exist', (tester) async {
      await tester.pumpWidget(createWidget(changes: const <FileChangeSet>[]));

      expect(find.text(StringConstants.noRecentChanges), findsOneWidget);
    });

    testWidgets(
      'renders file cards with clean badges, diff stats, and formatted timestamps',
      (tester) async {
        await tester.pumpWidget(createWidget());

        expect(find.text('crates/flm-common/src/model.rs'), findsOneWidget);
        expect(find.text('app/lib/main.dart'), findsOneWidget);

        expect(find.text('file_edit'), findsOneWidget);
        expect(find.text('code_patch'), findsOneWidget);

        expect(find.text(StringConstants.diffApproved), findsOneWidget);
        expect(find.text(StringConstants.diffPending), findsOneWidget);

        // Diff stats: +2 -1 and +1 -0
        expect(find.text('+2 -1'), findsOneWidget);
        expect(find.text('+1 -0'), findsOneWidget);

        // Formatted timestamp checks: YYYY-MM-DD HH:mm:ss format
        expect(find.textContaining('Turn #1 · 2026-09-22'), findsOneWidget);
        expect(find.textContaining('Turn #2 · 2026-09-22'), findsOneWidget);

        // Buttons render clean labels without brackets
        expect(find.text(StringConstants.reviewDiff), findsNWidgets(2));
        expect(
          find.text(StringConstants.revertTurn),
          findsNothing,
        ); // callback null
      },
    );

    testWidgets('search bar filters changes by file path and author', (
      tester,
    ) async {
      await tester.pumpWidget(createWidget());

      final searchField = find.byKey(const Key('recent_changes_search_field'));
      expect(searchField, findsOneWidget);

      await tester.enterText(searchField, 'main.dart');
      await tester.pumpAndSettle();

      expect(find.text('app/lib/main.dart'), findsOneWidget);
      expect(find.text('crates/flm-common/src/model.rs'), findsNothing);

      await tester.enterText(searchField, 'xyz_unknown');
      await tester.pumpAndSettle();

      expect(find.text(StringConstants.searchNoMatchingItems), findsOneWidget);
    });

    testWidgets('invokes onReviewDiff and onRevertTurn callbacks', (
      tester,
    ) async {
      FileChangeSet? reviewedChange;
      FileChangeSet? revertedChange;

      await tester.pumpWidget(
        createWidget(
          onReviewDiff: (c) => reviewedChange = c,
          onRevertTurn: (c) => revertedChange = c,
        ),
      );

      final reviewButtons = find.text(StringConstants.reviewDiff);
      expect(reviewButtons, findsNWidgets(2));
      await tester.tap(reviewButtons.first);
      await tester.pumpAndSettle();

      expect(reviewedChange, isNotNull);
      expect(reviewedChange!.filePath, 'crates/flm-common/src/model.rs');

      final revertButtons = find.text(StringConstants.revertTurn);
      expect(revertButtons, findsNWidgets(2));
      await tester.tap(revertButtons.last);
      await tester.pumpAndSettle();

      expect(revertedChange, isNotNull);
      expect(revertedChange!.filePath, 'app/lib/main.dart');
    });
  });
}
