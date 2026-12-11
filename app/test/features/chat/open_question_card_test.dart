import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:ferrislm_app/src/features/chat/widgets/open_question_card.dart';

void main() {
  testWidgets(
    'OpenQuestionCard renders single-choice options, write-in text, and triggers instant resolution callback (L72.E.6)',
    (WidgetTester tester) async {
      String? resolvedQid;
      List<String>? resolvedSelected;
      String? resolvedWriteIn;
      bool? resolvedSkipped;

      const OpenQuestionViewModel question = OpenQuestionViewModel(
        questionId: 'qst_018f3a9b4c2d7e10',
        question: 'Which quantization format should be used for export?',
        options: <String>[
          'Q4_K_M (Recommended)',
          'IQ4_XS (Compact)',
          'Q8_0 (Lossless router)',
        ],
        allowMultiple: false,
        contextWhy:
            'Target SSD budget requires choosing a quantization profile.',
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: OpenQuestionCard(
              question: question,
              onResolved: (
                String qid,
                List<String> selected,
                String? writeIn,
                bool skipped,
              ) {
                resolvedQid = qid;
                resolvedSelected = selected;
                resolvedWriteIn = writeIn;
                resolvedSkipped = skipped;
              },
            ),
          ),
        ),
      );

      expect(
        find.text('Which quantization format should be used for export?'),
        findsOneWidget,
      );
      expect(
        find.text(
          'Target SSD budget requires choosing a quantization profile.',
        ),
        findsOneWidget,
      );

      await tester.tap(
        find.byKey(
          const Key(
            'open_question_option_qst_018f3a9b4c2d7e10_Q4_K_M (Recommended)',
          ),
        ),
      );
      await tester.pump();

      await tester.enterText(
        find.byKey(const Key('open_question_write_in_qst_018f3a9b4c2d7e10')),
        'Keep router gates in Q8_0',
      );
      await tester.pump();

      await tester.tap(
        find.byKey(const Key('open_question_submit_qst_018f3a9b4c2d7e10')),
      );
      await tester.pump();

      expect(resolvedQid, equals('qst_018f3a9b4c2d7e10'));
      expect(resolvedSelected, equals(<String>['Q4_K_M (Recommended)']));
      expect(resolvedWriteIn, equals('Keep router gates in Q8_0'));
      expect(resolvedSkipped, isFalse);
    },
  );

  testWidgets(
    'OpenQuestionCard supports multi-select options and Skip button (L72.E.6)',
    (WidgetTester tester) async {
      List<String>? resolvedSelected;
      bool? resolvedSkipped;

      const OpenQuestionViewModel multiQuestion = OpenQuestionViewModel(
        questionId: 'qst_multi0002',
        question: 'Select target platforms to bundle:',
        options: <String>['Android', 'iOS', 'Linux'],
        allowMultiple: true,
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: OpenQuestionCard(
              question: multiQuestion,
              onResolved: (
                String qid,
                List<String> selected,
                String? writeIn,
                bool skipped,
              ) {
                resolvedSelected = selected;
                resolvedSkipped = skipped;
              },
            ),
          ),
        ),
      );

      await tester.tap(
        find.byKey(const Key('open_question_option_qst_multi0002_Android')),
      );
      await tester.tap(
        find.byKey(const Key('open_question_option_qst_multi0002_Linux')),
      );
      await tester.pump();

      await tester.tap(
        find.byKey(const Key('open_question_submit_qst_multi0002')),
      );
      await tester.pump();

      expect(resolvedSelected, equals(<String>['Android', 'Linux']));
      expect(resolvedSkipped, isFalse);

      await tester.tap(
        find.byKey(const Key('open_question_skip_qst_multi0002')),
      );
      await tester.pump();

      expect(resolvedSelected, isEmpty);
      expect(resolvedSkipped, isTrue);
    },
  );
}
