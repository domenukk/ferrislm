import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/features/review/review_models.dart';
import 'package:ferrislm_app/src/features/review/diff_view.dart';
import 'package:ferrislm_app/src/features/review/review_comment_sheet.dart';

void main() {
  testWidgets('DiffView renders unified items and line buttons', (
    WidgetTester tester,
  ) async {
    final changeSet = FileChangeSet(
      turnId: '1',
      authorRunText: 'author',
      timestamp: DateTime.now(),
      isApproved: false,
      filePath: 'test.dart',
      hunks: [
        DiffHunk(
          header: '@@ -1,1 +1,2 @@',
          lines: [
            const ContextDiffLine(
              oldLineNumber: 1,
              newLineNumber: 1,
              text: 'context line',
            ),
            const AddedDiffLine(newLineNumber: 2, text: 'added line'),
            const RemovedDiffLine(oldLineNumber: 2, text: 'removed line'),
          ],
        ),
      ],
      comments: [
        const ReviewCommentModel(
          id: 'c1',
          lineNumber: 2,
          text: 'test',
          isObsolete: true,
        ),
      ],
    );

    int revertCount = 0;
    int commentCount = 0;

    // View is unified on narrow width by default
    tester.view.physicalSize = const Size(800, 600);
    tester.view.devicePixelRatio = 1.0;

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: DiffView(
            changeSet: changeSet,
            onRevertHunk: (_) => revertCount++,
            onAddComment: (_, __) => commentCount++,
          ),
        ),
      ),
    );

    expect(find.text('@@ -1,1 +1,2 @@'), findsOneWidget);
    expect(find.text('context line'), findsOneWidget);
    expect(find.text('added line'), findsOneWidget);
    expect(find.text('removed line'), findsOneWidget);
    expect(find.textContaining('Anchor Obsolete'), findsWidgets);

    await tester.tap(find.text('Revert Hunk'));
    await tester.pump();
    expect(revertCount, 1);

    await tester.tap(find.byTooltip(StringConstants.addComment).first);
    await tester.pumpAndSettle();
    await tester.enterText(
      find.byKey(const Key('diff_comment_input_field')),
      'New inline comment',
    );
    await tester.tap(find.byKey(const Key('diff_comment_submit_button')));
    await tester.pumpAndSettle();
    expect(commentCount, 1);

    // reset physical size
    tester.view.resetPhysicalSize();
    tester.view.resetDevicePixelRatio();
  });

  testWidgets('ReviewSubmissionBar handles submit', (
    WidgetTester tester,
  ) async {
    ReviewVerdict? submittedVerdict;
    String? submittedSummary;

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: ReviewSubmissionBar(
            onSubmit: (v, s) async {
              submittedVerdict = v;
              submittedSummary = s;
            },
          ),
        ),
      ),
    );

    await tester.enterText(find.byType(TextField), 'Looks good');
    await tester.tap(find.text(StringConstants.submitReview));
    await tester.pump();

    expect(
      submittedVerdict,
      ReviewVerdict.commentOnly,
    ); // default is commentOnly
    expect(submittedSummary, 'Looks good');
  });
}
