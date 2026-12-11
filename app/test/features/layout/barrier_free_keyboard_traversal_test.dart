import 'package:ferrislm_app/src/features/composer/models/context_budget.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/presentation/context_budget_bar.dart';
import 'package:ferrislm_app/src/features/composer/presentation/context_inspector_sheet.dart';
import 'package:ferrislm_app/src/features/layout/presentation/resize_handle.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  testWidgets(
    'ResizeHandle is keyboard-focusable and supports ArrowLeft/ArrowRight resizing + Enter/Space reset',
    (WidgetTester tester) async {
      double accumulatedDelta = 0.0;
      int resizeEndCount = 0;
      int resetCount = 0;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Row(
              children: <Widget>[
                ResizeHandle(
                  key: const Key('test_resize_handle'),
                  semanticLabel: 'Resize Conversation History',
                  onResize: (delta) => accumulatedDelta += delta,
                  onResizeEnd: () => resizeEndCount++,
                  onReset: () => resetCount++,
                ),
              ],
            ),
          ),
        ),
      );

      // Tab onto the ResizeHandle
      await tester.sendKeyEvent(LogicalKeyboardKey.tab);
      await tester.pump();

      await tester.sendKeyEvent(LogicalKeyboardKey.arrowRight);
      await tester.pump();
      expect(accumulatedDelta, 16.0);
      expect(resizeEndCount, 1);

      await tester.sendKeyEvent(LogicalKeyboardKey.arrowLeft);
      await tester.pump();
      expect(accumulatedDelta, 0.0);
      expect(resizeEndCount, 2);

      await tester.sendKeyEvent(LogicalKeyboardKey.enter);
      await tester.pump();
      expect(resetCount, 1);
    },
  );

  testWidgets(
    'ContextBudgetBar is keyboard-focusable and scrolls backlog with ArrowUp/ArrowDown + opens inspector on Enter',
    (WidgetTester tester) async {
      int upCount = 0;
      int downCount = 0;
      const budget = ContextBudgetKnown(
        maxTokens: 8192,
        baseline: BaselineContextBreakdown(
          systemPromptTokens: 200,
          toolsTokens: 300,
          skillsTokens: 50,
          memoriesAndWorkspaceTokens: 50,
        ),
      );

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: ContextBudgetBar(
                usedTokens: 1024,
                budget: budget,
                backlogCount: 3,
                onScrollBacklogUp: () => upCount++,
                onScrollBacklogDown: () => downCount++,
              ),
            ),
          ),
        ),
      );

      await tester.sendKeyEvent(LogicalKeyboardKey.tab);
      await tester.pump();

      await tester.sendKeyEvent(LogicalKeyboardKey.arrowUp);
      await tester.pump();
      expect(upCount, 1);

      await tester.sendKeyEvent(LogicalKeyboardKey.arrowDown);
      await tester.pump();
      expect(downCount, 1);

      await tester.sendKeyEvent(LogicalKeyboardKey.enter);
      await tester.pumpAndSettle();
      // ContextInspectorSheet should now be open
      expect(find.byType(ContextInspectorSheet), findsOneWidget);
    },
  );

  testWidgets(
    'ChatComposer multiline TextField moves focus on Tab instead of trapping focus or inserting tab char',
    (WidgetTester tester) async {
      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: ChatComposer(
                isStreaming: false,
                totalContextTokens: 128,
                onSubmit: (_) {},
                onStop: () {},
              ),
            ),
          ),
        ),
      );

      final textFieldFinder = find.byType(TextField);
      expect(textFieldFinder, findsOneWidget);

      await tester.tap(textFieldFinder);
      await tester.pump();
      await tester.enterText(textFieldFinder, 'hello barrier-free world');
      await tester.pump();

      final TextField tfBefore = tester.widget<TextField>(textFieldFinder);
      expect(tfBefore.focusNode?.hasFocus, isTrue);

      // Pressing Tab inside the multiline composer must advance focus out of the TextField
      // and must NOT insert a literal '\t' into the draft.
      await tester.sendKeyEvent(LogicalKeyboardKey.tab);
      await tester.pump();

      final TextField tfAfter = tester.widget<TextField>(textFieldFinder);
      expect(tfAfter.controller?.text, 'hello barrier-free world');
      expect(tfAfter.controller?.text.contains('\t'), isFalse);
      expect(tfAfter.focusNode?.hasFocus, isFalse);
    },
  );
}
