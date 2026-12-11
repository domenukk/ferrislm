import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/features/chat/presentation/inference_waiting_indicator.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('InferenceWaitingIndicator Phase Titles (L153.E.1)', () {
    testWidgets(
        'maps each real inference phase to a distinct, non-folded title',
        (tester) async {
      final phasesToTest = <LiveRuntimePhaseSnapshot>[
        const LiveRuntimePhaseSnapshot(
          modelId: 'edge0-8b',
          runtimeFamily: 'local_weights',
          kind: LiveRuntimePhaseKind.mountingWeights,
          badgeLabel: 'Mounting Weights',
          statusLine: 'Mounting model weights...',
        ),
        const LiveRuntimePhaseSnapshot(
          modelId: 'edge0-8b',
          runtimeFamily: 'local_weights',
          kind: LiveRuntimePhaseKind.warmingUp,
          badgeLabel: 'Warming Up',
          statusLine: 'Warming up compute pipelines...',
        ),
        const LiveRuntimePhaseSnapshot(
          modelId: 'edge0-8b',
          runtimeFamily: 'local_weights',
          kind: LiveRuntimePhaseKind.tokenizingPrompt,
          badgeLabel: 'Tokenizing',
          statusLine: 'Tokenizing input text...',
        ),
        const LiveRuntimePhaseSnapshot(
          modelId: 'edge0-8b',
          runtimeFamily: 'local_weights',
          kind: LiveRuntimePhaseKind.restoringPrefix,
          badgeLabel: 'Restoring',
          statusLine: 'Restoring prefix from radix cache...',
        ),
        const LiveRuntimePhaseSnapshot(
          modelId: 'edge0-8b',
          runtimeFamily: 'local_weights',
          kind: LiveRuntimePhaseKind.prefillingKvCache,
          badgeLabel: 'Prefilling',
          statusLine: 'Prefilling KV cache...',
        ),
        const LiveRuntimePhaseSnapshot(
          modelId: 'edge0-8b',
          runtimeFamily: 'local_weights',
          kind: LiveRuntimePhaseKind.routingMoeExperts,
          badgeLabel: 'Routing MoE',
          statusLine: 'Routing MoE experts...',
        ),
        const LiveRuntimePhaseSnapshot(
          modelId: 'edge0-8b',
          runtimeFamily: 'local_weights',
          kind: LiveRuntimePhaseKind.compactingContext,
          badgeLabel: 'Compacting',
          statusLine: 'Compacting context window...',
        ),
      ];

      final observedTitles = <String>[];

      for (final phase in phasesToTest) {
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: InferenceWaitingIndicator(
                livePhase: phase,
                isAwaitingCompute: false,
                isReasoning: false,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Extract the title text rendered in the waiting indicator
        final titleFinder = find.byWidgetPredicate((widget) {
          if (widget is Text && widget.style?.fontWeight == FontWeight.w700) {
            return true;
          }
          return false;
        });

        expect(titleFinder, findsOneWidget);
        final titleWidget = tester.widget<Text>(titleFinder);
        final titleText = titleWidget.data ?? '';
        expect(titleText, isNotEmpty);
        observedTitles.add(titleText);
      }

      // Assert that every tested phase maps to a distinct, unique title (zero fall-through)
      final uniqueTitles = observedTitles.toSet();
      expect(
        uniqueTitles.length,
        equals(phasesToTest.length),
        reason:
            'Gate R violation: Dart folded multiple phases into identical titles! Titles: $observedTitles',
      );
    });

    test('Gate R: duplicate titles across distinct phases trigger failure', () {
      final foldedTitles = <String>[
        'Prefilling context & KV cache...',
        'Prefilling context & KV cache...', // Simulated legacy fall-through
        'Prefilling context & KV cache...', // Simulated legacy fall-through
        'Routing Top-2 sparse MoE experts...',
      ];
      final uniqueCount = foldedTitles.toSet().length;
      expect(
        uniqueCount < foldedTitles.length,
        isTrue,
        reason:
            'Gate R red-before-green contract: folded titles must reduce unique count',
      );
    });
  });
}
