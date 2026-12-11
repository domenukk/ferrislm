import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/features/review/diff_view.dart';
import 'package:ferrislm_app/src/features/review/review_models.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('DiffView widget tests', () {
    late FileChangeSet testChangeSet;

    setUp(() {
      testChangeSet = FileChangeSet(
        turnId: '1',
        authorRunText: 'file_edit',
        timestamp: DateTime(2026, 9, 22, 10, 30, 0),
        isApproved: false,
        filePath: 'src/transformer.rs',
        comments: const <ReviewCommentModel>[
          ReviewCommentModel(
            id: 'c1',
            lineNumber: 2,
            text: 'Existing review feedback',
            isObsolete: false,
          ),
        ],
        hunks: const <DiffHunk>[
          DiffHunk(
            header: '@@ -1,3 +1,4 @@',
            lines: <DiffLine>[
              ContextDiffLine(
                oldLineNumber: 1,
                newLineNumber: 1,
                text: 'fn calculate() {',
              ),
              RemovedDiffLine(oldLineNumber: 2, text: '    let a = 1;'),
              AddedDiffLine(newLineNumber: 2, text: '    let a = 2;'),
              AddedDiffLine(newLineNumber: 3, text: '    let b = 3;'),
            ],
          ),
        ],
      );
    });

    Widget createWidget({
      FileChangeSet? changeSet,
      ValueChanged<DiffHunk>? onRevertHunk,
      void Function(DiffLine, String)? onAddComment,
      double width = 800.0,
    }) {
      return MaterialApp(
        home: Scaffold(
          body: SizedBox(
            width: width,
            height: 700.0,
            child: DiffView(
              changeSet: changeSet ?? testChangeSet,
              onRevertHunk: onRevertHunk,
              onAddComment: onAddComment,
            ),
          ),
        ),
      );
    }

    testWidgets('renders hunk header and unified diff lines', (tester) async {
      await tester.pumpWidget(createWidget());

      expect(find.text('@@ -1,3 +1,4 @@'), findsOneWidget);
      expect(find.text('fn calculate() {'), findsOneWidget);
      expect(find.text('    let a = 1;'), findsOneWidget);
      expect(find.text('    let a = 2;'), findsOneWidget);
      expect(find.text('    let b = 3;'), findsOneWidget);
      expect(find.text('Existing review feedback'), findsOneWidget);
      // Read-only DiffView (onAddComment == null) hides inert comment icons
      expect(find.byTooltip(StringConstants.addComment), findsNothing);
      expect(find.byKey(const Key('add_comment_old_line_2')), findsNothing);
      expect(find.byKey(const Key('add_comment_line_2')), findsNothing);

      // Supplying onAddComment exposes line-comment actions on all 4 diff lines
      await tester.pumpWidget(createWidget(onAddComment: (_, __) {}));
      expect(find.byTooltip(StringConstants.addComment), findsNWidgets(4));
      expect(find.byKey(const Key('add_comment_old_line_2')), findsOneWidget);
      expect(find.byKey(const Key('add_comment_line_2')), findsOneWidget);
    });

    testWidgets('search bar filters diff lines in hunks', (tester) async {
      await tester.pumpWidget(createWidget());

      final searchField = find.byKey(const Key('diff_view_search_field'));
      expect(searchField, findsOneWidget);

      await tester.enterText(searchField, 'let b');
      await tester.pumpAndSettle();

      expect(find.text('    let b = 3;'), findsOneWidget);
      expect(find.text('fn calculate() {'), findsNothing);

      await tester.enterText(searchField, 'nonexistent_symbol_query');
      await tester.pumpAndSettle();

      expect(find.text(StringConstants.searchNoMatchingItems), findsOneWidget);
    });

    testWidgets(
      'prompts user with dialog and calls onAddComment with real input',
      (tester) async {
        DiffLine? commentedLine;
        String? commentResult;

        await tester.pumpWidget(
          createWidget(
            onAddComment: (line, text) {
              commentedLine = line;
              commentResult = text;
            },
          ),
        );

        final addCommentBtn = find.byKey(const Key('add_comment_line_2')).first;
        await tester.tap(addCommentBtn);
        await tester.pumpAndSettle();

        expect(find.text('Add Comment on Line 2'), findsOneWidget);
        expect(
          find.byKey(const Key('diff_comment_input_field')),
          findsOneWidget,
        );

        await tester.enterText(
          find.byKey(const Key('diff_comment_input_field')),
          'Check division by zero here',
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('diff_comment_submit_button')));
        await tester.pumpAndSettle();

        expect(commentedLine, isNotNull);
        expect(commentResult, 'Check division by zero here');
        expect(commentResult, isNot('Test comment'));
      },
    );

    testWidgets('invokes onRevertHunk when revert hunk button is clicked', (
      tester,
    ) async {
      DiffHunk? revertedHunk;

      await tester.pumpWidget(
        createWidget(
          onRevertHunk: (hunk) {
            revertedHunk = hunk;
          },
        ),
      );

      final revertButton = find.text(StringConstants.revertHunk);
      expect(revertButton, findsOneWidget);

      await tester.tap(revertButton);
      await tester.pumpAndSettle();

      expect(revertedHunk, isNotNull);
      expect(revertedHunk!.header, '@@ -1,3 +1,4 @@');
    });

    testWidgets('renders split mode on wide viewports (>= 1024)', (
      tester,
    ) async {
      tester.view.physicalSize = const Size(1280, 800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      await tester.pumpWidget(createWidget(width: 1280.0));

      expect(find.text('@@ -1,3 +1,4 @@'), findsOneWidget);
      expect(find.text('fn calculate() {'), findsNWidgets(2)); // left and right
      expect(find.text('    let a = 1;'), findsOneWidget); // left only
      expect(find.text('    let a = 2;'), findsOneWidget); // right only
    });
  });
}
