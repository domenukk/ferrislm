import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:ferrislm_app/src/features/composer/chat_composer.dart';

void main() {
  group('PromptHistoryController unit tests (L42.3)', () {
    test(
      'preserves draft when navigating up and restores verbatim on down',
      () {
        final controller = PromptHistoryController();
        controller.recordSubmission('first submitted prompt');
        controller.recordSubmission('second submitted prompt');

        expect(controller.entries, <String>[
          'first submitted prompt',
          'second submitted prompt',
        ]);
        expect(controller.cursor, 2);

        // User starts typing a draft
        const draft = 'refactor the KDA kernel to use shared memory';
        controller.onUserEdit(draft);

        // Press Up -> recalls second prompt, saving draft
        final recalled1 = controller.navigateUp(draft, isAtFirstLine: true);
        expect(recalled1, 'second submitted prompt');
        expect(controller.cursor, 1);
        expect(controller.savedDraft, draft);

        // Press Up again -> recalls first prompt, keeping original draft
        final recalled2 = controller.navigateUp(
          recalled1!,
          isAtFirstLine: true,
        );
        expect(recalled2, 'first submitted prompt');
        expect(controller.cursor, 0);
        expect(controller.savedDraft, draft);

        // Press Up at top -> returns null
        expect(controller.navigateUp(recalled2!, isAtFirstLine: true), isNull);
        expect(controller.cursor, 0);

        // Press Down -> moves to second prompt
        final down1 = controller.navigateDown(recalled2, isAtLastLine: true);
        expect(down1, 'second submitted prompt');
        expect(controller.cursor, 1);

        // Press Down again -> restores savedDraft verbatim!
        final down2 = controller.navigateDown(down1!, isAtLastLine: true);
        expect(down2, draft);
        expect(controller.cursor, 2);
      },
    );

    test(
        'ignores navigateUp when not on first line and navigateDown when not on last line',
        () {
      final controller = PromptHistoryController(
        initialEntries: <String>['previous prompt'],
      );
      expect(
        controller.navigateUp('line 1\nline 2', isAtFirstLine: false),
        isNull,
      );
      expect(controller.cursor, 1);

      final recalled = controller.navigateUp(
        'line 1\nline 2',
        isAtFirstLine: true,
      );
      expect(recalled, 'previous prompt');
      expect(controller.cursor, 0);

      expect(
        controller.navigateDown('previous prompt', isAtLastLine: false),
        isNull,
      );
      expect(controller.cursor, 0);
    });

    test('deduplicates consecutive identical submissions', () {
      final controller = PromptHistoryController();
      controller.recordSubmission('cargo test');
      controller.recordSubmission('cargo test');
      controller.recordSubmission('cargo clippy');

      expect(controller.entries, <String>['cargo test', 'cargo clippy']);
    });
  });

  group('ChatComposer widget draft-preservation tests (L42.3)', () {
    testWidgets(
      'pressing ArrowUp recalls history and ArrowDown restores unsubmitted draft verbatim',
      (WidgetTester tester) async {
        final submittedPrompts = <String>[];
        final historyController = PromptHistoryController();

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 0,
                  promptHistoryController: historyController,
                  onSubmit: submittedPrompts.add,
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final textFieldFinder = find.byType(TextField);
        expect(textFieldFinder, findsOneWidget);

        // 1. Enter first prompt and submit
        await tester.enterText(textFieldFinder, 'Submitted Prompt Alpha');
        await tester.pump();
        await tester.sendKeyEvent(LogicalKeyboardKey.enter);
        await tester.pumpAndSettle();

        expect(submittedPrompts, <String>['Submitted Prompt Alpha']);
        expect(historyController.entries, <String>['Submitted Prompt Alpha']);

        // 2. Type an unsubmitted draft in the composer
        const unsubmittedDraft = 'Draft in progress: do not lose me!';
        await tester.enterText(textFieldFinder, unsubmittedDraft);
        await tester.pump();

        TextField textField = tester.widget<TextField>(textFieldFinder);
        expect(textField.controller?.text, unsubmittedDraft);

        // 3. Press ArrowUp while on first line -> recalls 'Submitted Prompt Alpha'
        await tester.sendKeyEvent(LogicalKeyboardKey.arrowUp);
        await tester.pump();

        textField = tester.widget<TextField>(textFieldFinder);
        expect(textField.controller?.text, 'Submitted Prompt Alpha');

        // 4. Press ArrowDown while on last line -> restores exact unsubmitted draft verbatim!
        await tester.sendKeyEvent(LogicalKeyboardKey.arrowDown);
        await tester.pump();

        textField = tester.widget<TextField>(textFieldFinder);
        expect(textField.controller?.text, unsubmittedDraft);
      },
    );
  });
}
