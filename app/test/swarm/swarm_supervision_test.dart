import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/chat/presentation/widgets/swarm_activity_pill.dart';
import 'package:ferrislm_app/src/features/chat/providers/runs_provider.dart';
import 'package:ferrislm_app/src/features/swarm/swarm_models.dart';
import 'package:ferrislm_app/src/features/swarm/run_tree_sheet.dart';
import 'package:ferrislm_app/src/features/swarm/budget_grant_dialog.dart';
import 'package:ferrislm_app/src/features/swarm/child_focus_view.dart';
import 'package:ferrislm_app/src/features/swarm/collapsible_swarm_transcript_card.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

void main() {
  group('SwarmActivityPill', () {
    testWidgets('Renders properly when active', (tester) async {
      final container = ProviderContainer();
      addTearDown(container.dispose);
      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(
            home: Scaffold(
              body: SwarmActivityPill(
                summaryOverride: SwarmActivitySummary(
                  activeRuns: 3,
                  queuedRuns: 0,
                  aggregateTokPerSec: 24.8,
                  displayLabel: '3 active · 24.8 tok/s',
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pump();

      expect(find.textContaining('3 active'), findsOneWidget);
      expect(find.textContaining('24.8 tok/s'), findsOneWidget);

      await tester.tap(find.byType(SwarmActivityPill));
      expect(container.read(runsProvider).isSwarmCardExpanded, isTrue);
    });

    testWidgets('Renders idle summary when 0 active', (tester) async {
      await tester.pumpWidget(
        const ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: SwarmActivityPill(
                summaryOverride: SwarmActivitySummary(
                  activeRuns: 0,
                  queuedRuns: 0,
                  aggregateTokPerSec: 0,
                  displayLabel: '0 active',
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pump();

      expect(find.text('0 active'), findsOneWidget);
    });
  });

  group('RunTreeSheet', () {
    testWidgets('Renders nested run tree', (tester) async {
      final rootNode = RunNodeModel(
        runId: 'r1',
        role: 'Supervisor',
        state: RunStateKind.running,
        priority: RunPriorityKind.interactive,
        tokensUsed: 100,
        tokenBudget: 1000,
        toolCallsUsed: 1,
        toolCallBudget: 10,
        wallClockMs: 500,
        latestActivitySnippet: 'Thinking',
        children: [
          RunNodeModel(
            runId: 'r2',
            parentRunId: 'r1',
            role: 'Searcher',
            state: RunStateKind.completed,
            priority: RunPriorityKind.background,
            tokensUsed: 50,
            tokenBudget: 500,
            toolCallsUsed: 2,
            toolCallBudget: 5,
            wallClockMs: 100,
            latestActivitySnippet: 'Done',
          ),
        ],
      );

      bool paused = false;
      bool focused = false;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: RunTreeSheet(
              rootRun: rootNode,
              onPause: (id) {
                if (id == 'r1') paused = true;
              },
              onCancel: (_) {},
              onSteer: (_) {},
              onFocus: (id) {
                if (id == 'r2') focused = true;
              },
            ),
          ),
        ),
      );

      expect(find.text('Supervisor'), findsOneWidget);
      expect(find.text('Interactive'), findsOneWidget);
      expect(find.text('Searcher'), findsOneWidget);
      expect(find.text('Completed'), findsOneWidget);
      expect(find.text('Thinking'), findsOneWidget);
      expect(find.text('Done'), findsOneWidget);

      await tester.tap(find.text('Pause').first);
      await tester.pumpAndSettle();
      expect(paused, isTrue);

      // Completed child node (r2) hides active control buttons (Pause/Cancel/Steer).
      final pauseButtons = tester
          .widgetList<ButtonStyleButton>(
            find.ancestor(
              of: find.text('Pause'),
              matching: find.byWidgetPredicate((w) => w is ButtonStyleButton),
            ),
          )
          .toList();
      expect(pauseButtons, hasLength(1));
      expect(pauseButtons.single.onPressed, isNotNull);

      await tester.tap(find.text('Focus').last);
      await tester.pumpAndSettle();
      expect(focused, isTrue);
    });
  });

  group('BudgetGrantDialog & Banner', () {
    testWidgets('BudgetGrantDialog actions fire correctly', (tester) async {
      BudgetAction? result;

      await tester.pumpWidget(
        MaterialApp(
          home: Builder(
            builder: (context) {
              return ElevatedButton(
                onPressed: () async {
                  result = await showDialog<BudgetAction>(
                    context: context,
                    builder: (_) => const BudgetGrantDialog(
                      role: 'Agent-X',
                      partialOutput: 'partial_result',
                    ),
                  );
                },
                child: const Text('Open'),
              );
            },
          ),
        ),
      );

      await tester.tap(find.text('Open'));
      await tester.pumpAndSettle();

      expect(find.text('Budget Exhausted: Agent-X'), findsOneWidget);
      expect(find.text('partial_result'), findsOneWidget);

      await tester.tap(find.text('Grant +5,000 Tokens & Resume'));
      await tester.pumpAndSettle();

      expect(result, BudgetAction.grantTokens);
    });

    testWidgets('Banner resolves', (tester) async {
      bool resolved = false;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: BudgetExhaustedBanner(onResolve: () => resolved = true),
          ),
        ),
      );

      await tester.tap(find.text('Resolve'));
      expect(resolved, isTrue);
    });
  });

  group('ChildFocusView', () {
    testWidgets('Submits steer instruction and triggers take over', (
      tester,
    ) async {
      String? instruction;
      bool takenOver = false;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Material(
              child: ChildFocusView(
                childRunId: 'r-child-1',
                liveTranscript: const ['line1', 'line2'],
                onSteer: (s) => instruction = s,
                onTakeOver: () => takenOver = true,
              ),
            ),
          ),
        ),
      );

      expect(find.text('Focus: r-child-1'), findsOneWidget);
      expect(find.text('line1'), findsOneWidget);

      await tester.enterText(find.byType(TextField), 'turn left');
      await tester.tap(find.byIcon(Icons.send));
      await tester.pumpAndSettle();

      expect(instruction, 'turn left');

      await tester.tap(find.text('Take Over Run'));
      expect(takenOver, isTrue);
    });
  });

  group('CollapsibleSwarmTranscriptCard', () {
    testWidgets('Renders card details', (tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: CollapsibleSwarmTranscriptCard(
              role: 'Summarizer',
              summary: 'A short test summary.',
              artifactRefs: ['file.txt'],
              totalCostTokens: 1234,
              tokensPerSecond: 12.3,
            ),
          ),
        ),
      );

      expect(find.text('Subagent: Summarizer (Summary)'), findsOneWidget);
      expect(find.text('1234 tokens · 12.3 tok/s'), findsOneWidget);

      await tester.tap(find.text('Subagent: Summarizer (Summary)'));
      await tester.pumpAndSettle();

      expect(find.text('A short test summary.'), findsOneWidget);
      expect(find.text('file.txt'), findsOneWidget);
    });
  });
}
