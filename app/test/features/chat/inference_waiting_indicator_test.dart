import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/widgets/animated_ferris_mascot.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/inference_waiting_indicator.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/reasoning/models/reasoning_state.dart';
import 'package:ferrislm_app/src/features/reasoning/presentation/reasoning_card.dart';

void main() {
  group('InferenceWaitingIndicator & Live Turn Animations Tests', () {
    testWidgets(
      'InferenceWaitingIndicator renders compact single-row prefill stage without duplicate icons or equalizer clutter',
      (tester) async {
        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: InferenceWaitingIndicator(
                isReasoning: false,
                reasoningTokenCount: 0,
              ),
            ),
          ),
        );

        // Redundant duplicate pill ('Reading prompt' beside 'Reading prompt…') is collapsed to the dot + status text.
        expect(find.text('Reading prompt'), findsNothing);
        expect(
          find.byKey(const Key('inference_waiting_breathing_dot')),
          findsOneWidget,
        );
        expect(find.text('Reading prompt…'), findsOneWidget);
        expect(find.text('0.0s'), findsOneWidget);
        expect(find.byIcon(Icons.memory_rounded), findsNothing);
      },
    );

    testWidgets(
      'maps preAgentTriage to neutral Router stage (never OS NPU) and removes hardcoded MoE/KV jargon',
      (tester) async {
        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: InferenceWaitingIndicator(
                livePhase: LiveRuntimePhaseSnapshot(
                  modelId: 'local/fast-router',
                  runtimeFamily: 'local_weights',
                  kind: LiveRuntimePhaseKind.preAgentTriage,
                  badgeLabel: '',
                  statusLine: '',
                ),
              ),
            ),
          ),
        );

        expect(find.text('Router'), findsOneWidget);
        expect(find.text('Routing request…'), findsOneWidget);
        expect(find.text('OS NPU'), findsNothing);
        expect(find.textContaining('OS system NPU'), findsNothing);
        expect(
            InferenceWaitStage.moeRouting.badgeLabel, isNot(contains('Top-2')));
        expect(
          InferenceWaitStage.synthesizing.title,
          isNot(contains('MoE experts')),
        );
        expect(
          InferenceWaitStage.mountingWeights.title,
          equals('Loading model…'),
        );
        expect(
          InferenceWaitStage.restoringPrefix.title,
          equals('Reusing prompt context…'),
        );
        expect(
          InferenceWaitStage.prefillingKvCache.badgeLabel,
          equals('Reading prompt'),
        );
      },
    );

    testWidgets(
      'InferenceWaitingIndicator renders Thinking badge and token count during active reasoning',
      (tester) async {
        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: InferenceWaitingIndicator(
                isReasoning: true,
                reasoningTokenCount: 42,
              ),
            ),
          ),
        );

        expect(find.text('Thinking'), findsNothing);
        expect(find.text('Thinking…'), findsOneWidget);
        expect(
          find.text('42 thinking tokens evaluated · routing active experts'),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'MessageBubble renders AnimatedFerrisMascot avatar and InferenceWaitingIndicator when streaming empty content',
      (tester) async {
        final streamingMsg = ChatMessage(
          id: 'msg_1',
          role: MessageRole.assistant,
          content: '',
          isStreaming: true,
          createdAt: DateTime.now(),
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: MessageBubble(
                  message: streamingMsg,
                  isLatestAssistant: true,
                ),
              ),
            ),
          ),
        );

        expect(find.byType(AnimatedFerrisMascot), findsOneWidget);
        expect(find.byType(InferenceWaitingIndicator), findsOneWidget);
      },
    );

    testWidgets(
      'ReasoningCard displays live single-line thought preview when collapsed and generating',
      (tester) async {
        const reasoning = ReasoningState(
          text:
              'Step 1: Analyze MoE router dispatch.\nStep 2: Select Top-2 experts for layer 7.',
          isGenerating: true,
          isCollapsed: true,
          tokenCount: 18,
          elapsedDuration: Duration(seconds: 2),
        );

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(body: ReasoningCard(reasoning: reasoning)),
          ),
        );

        expect(
          find.text('Step 2: Select Top-2 experts for layer 7.'),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'does not fake stage transitions on elapsed time and transitions strictly on real state changes',
      (tester) async {
        AnimatedFerrisMascot.debugForceAnimationInTests = true;
        addTearDown(() {
          AnimatedFerrisMascot.debugForceAnimationInTests = false;
        });

        await tester.pumpWidget(
          const MaterialApp(home: Scaffold(body: InferenceWaitingIndicator())),
        );

        expect(
          find.text(InferenceWaitStage.prefill.title),
          findsOneWidget,
        );
        expect(find.text('0.0s'), findsOneWidget);

        // Elapsed time advances the live timer without faking a stage transition to Decoding
        await tester.pump(const Duration(milliseconds: 3000));
        expect(
          find.text(InferenceWaitStage.prefill.title),
          findsOneWidget,
        );
        expect(
          find.text(InferenceWaitStage.synthesizing.title),
          findsNothing,
        );
        expect(find.text('3.0s'), findsOneWidget);

        // Real state transition to active tool execution updates stage immediately
        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: InferenceWaitingIndicator(activeToolName: 'read_file'),
            ),
          ),
        );
        await tester.pump();
        expect(
          find.text(InferenceWaitStage.executingTool.badgeLabel),
          findsOneWidget,
        );
        expect(find.text('Executing tool: read_file...'), findsOneWidget);
      },
    );

    testWidgets(
      'MessageBubble renders inline Calling tool indicator while buffering tool_call after prose',
      (tester) async {
        final msg = ChatMessage(
          id: 'm_tool_buf',
          role: MessageRole.assistant,
          content: 'Sure, let me write that file now.',
          isStreaming: true,
          createdAt: DateTime.fromMillisecondsSinceEpoch(1000),
          livePhase: const LiveRuntimePhaseSnapshot(
            modelId: 'cloud:openai/gpt-4.1',
            runtimeFamily: 'cloud_api',
            kind: LiveRuntimePhaseKind.executingTool,
            badgeLabel: 'Tool: file_write',
            statusLine: 'Calling file_write...',
          ),
        );
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: MessageBubble(message: msg),
                ),
              ),
            ),
          ),
        );
        await tester.pump();
        expect(find.byKey(const Key('calling_tool_indicator_m_tool_buf')),
            findsOneWidget);
        expect(find.text('Calling file_write...'), findsOneWidget);
      },
    );
  });
}
