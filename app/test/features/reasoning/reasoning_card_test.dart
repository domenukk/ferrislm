import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/features/model/presentation/widgets/onboarding_svg_icons.dart';
import 'package:ferrislm_app/src/features/reasoning/models/reasoning_state.dart';
import 'package:ferrislm_app/src/features/reasoning/presentation/reasoning_card.dart';

void main() {
  group('L18.11 Reasoning Card Presentation Tests', () {
    testWidgets('renders nothing if reasoning text is empty', (tester) async {
      const reasoning = ReasoningState();

      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(body: ReasoningCard(reasoning: reasoning)),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byType(Card), findsNothing);
    });

    testWidgets('is expanded by default and shows the full trace', (
      tester,
    ) async {
      const reasoning = ReasoningState(
        text: 'Step 1: Parse AST\nStep 2: Optimize graph',
        tokenCount: 9,
        elapsedDuration: Duration(milliseconds: 1200),
      );
      expect(reasoning.isCollapsed, isFalse);

      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(body: ReasoningCard(reasoning: reasoning)),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.textContaining('Step 2: Optimize graph'), findsOneWidget);
      expect(
        find.text(
          '${StringConstants.thinkingTitle} · 1.2s · 9 ${StringConstants.thinkingTokens}',
        ),
        findsOneWidget,
      );
      expect(
          find.bySemanticsLabel(StringConstants.hideReasoning), findsOneWidget);
    });

    testWidgets(
        'trace restored from history shows title and word count, not a zero timer',
        (tester) async {
      const reasoning = ReasoningState(text: 'one two three four');
      expect(reasoning.hasLiveMetrics, isFalse);

      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(body: ReasoningCard(reasoning: reasoning)),
        ),
      );
      await tester.pumpAndSettle();

      expect(
        find.text(
          '${StringConstants.thinkingTitle} · 4 ${StringConstants.thinkingWords}',
        ),
        findsOneWidget,
      );
      expect(find.text('0ms'), findsNothing);
    });

    testWidgets('a folded card shows token count and timer but not the text', (
      tester,
    ) async {
      const reasoning = ReasoningState(
        text:
            'Step 1: Parse AST\nStep 2: Optimize graph\nStep 3: Emit bytecode',
        tokenCount: 42,
        elapsedDuration: Duration(milliseconds: 2400),
        isGenerating: false,
        isCollapsed: true,
      );

      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(body: ReasoningCard(reasoning: reasoning)),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byType(OnboardingSvgIcon), findsNothing);
      expect(
        find.text(
          '${StringConstants.thinkingTitle} · 2.4s · 42 ${StringConstants.thinkingTokens}',
        ),
        findsOneWidget,
      );
      expect(
        find.text(
          'Step 1: Parse AST\nStep 2: Optimize graph\nStep 3: Emit bytecode',
        ),
        findsNothing,
      );
    });

    testWidgets('tapping toggles expansion to show full reasoning text', (
      tester,
    ) async {
      var toggled = false;
      const reasoning = ReasoningState(
        text: 'Detailed chain-of-thought explanation...',
        tokenCount: 15,
        elapsedDuration: Duration(milliseconds: 900),
        isCollapsed: true,
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ReasoningCard(
              reasoning: reasoning,
              onToggle: () => toggled = true,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byType(ReasoningCard));
      await tester.pumpAndSettle();

      expect(toggled, isTrue);
      expect(
        find.text('Detailed chain-of-thought explanation...'),
        findsOneWidget,
      );
    });

    testWidgets('shows progress indicator while isGenerating is true', (
      tester,
    ) async {
      const reasoning = ReasoningState(
        text: 'Generating active thoughts...',
        tokenCount: 8,
        elapsedDuration: Duration(milliseconds: 500),
        isGenerating: true,
        isCollapsed: true,
      );

      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(body: ReasoningCard(reasoning: reasoning)),
        ),
      );
      await tester.pump();

      expect(find.byType(CircularProgressIndicator), findsOneWidget);
    });

    testWidgets(
      'strips paired bold ** cleanly in collapsed thought preview',
      (tester) async {
        const reasoning = ReasoningState(
          text: 'Step 1\n* **Analyzing** the `AST` node',
          tokenCount: 12,
          elapsedDuration: Duration(milliseconds: 600),
          isGenerating: true,
          isCollapsed: true,
        );

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(body: ReasoningCard(reasoning: reasoning)),
          ),
        );
        await tester.pump();

        expect(find.text('Analyzing the AST node'), findsOneWidget);
        expect(find.textContaining('**'), findsNothing);
      },
    );

    test('ReasoningState supports value equality and hashCode', () {
      final ts = DateTime.utc(2026, 10, 16, 12, 0);
      final stateA = ReasoningState(
        text: 'Thinking...',
        tokenCount: 10,
        elapsedDuration: const Duration(seconds: 1),
        isGenerating: true,
        isCollapsed: false,
        timestamp: ts,
      );
      final stateB = ReasoningState(
        text: 'Thinking...',
        tokenCount: 10,
        elapsedDuration: const Duration(seconds: 1),
        isGenerating: true,
        isCollapsed: false,
        timestamp: ts,
      );
      final stateC = stateA.copyWith(tokenCount: 11);

      expect(stateA, equals(stateB));
      expect(stateA.hashCode, equals(stateB.hashCode));
      expect(stateA, isNot(equals(stateC)));
    });
  });
}
