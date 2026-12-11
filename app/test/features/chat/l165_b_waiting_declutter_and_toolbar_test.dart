import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_model_binding.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/presentation/inference_waiting_indicator.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_list_view.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/swarm_activity_pill.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/chat/providers/runs_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/context_budget.dart';
import 'package:ferrislm_app/src/features/composer/models/thinking_mode.dart';
import 'package:ferrislm_app/src/features/composer/presentation/context_budget_bar.dart';
import 'package:ferrislm_app/src/features/composer/presentation/widgets/composer_toolbar.dart';
import 'package:ferrislm_app/src/features/composer/presentation/widgets/model_picker_pill.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

class _TestModelManagerNotifier extends ModelManagerNotifier {
  final ModelManagerState _initial;

  _TestModelManagerNotifier(super.service, this._initial) {
    state = _initial;
  }
}

class _TestChatNotifier extends ChatNotifier {
  _TestChatNotifier(super.service, ChatState initial) {
    state = initial;
  }
}

void main() {
  group(
      'Track L165.B — Sleek Waiting UI, On-Selection Metadata & Mobile Toolbar',
      () {
    testWidgets(
      'L165.B.1: InferenceWaitingIndicator unifies live stage transitions and toggles expandable detail on tap',
      (WidgetTester tester) async {
        // 1. Mounting weights stage
        const mountingSnap = LiveRuntimePhaseSnapshot(
          modelId: 'Qwen3.5-0.8B-MLX-4bit',
          runtimeFamily: 'local_weights',
          kind: LiveRuntimePhaseKind.mountingWeights,
          badgeLabel: 'Mounting',
          statusLine: 'Mounting weights (12/24 tensors)...',
        );

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: InferenceWaitingIndicator(
                livePhase: mountingSnap,
                reasoningPreview:
                    'Evaluating prompt constraints and tool schema.',
                activeSwarmCount: 2,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
            find.byKey(const Key('inference_waiting_badge')), findsOneWidget);
        expect(
          find.byKey(const Key('inference_waiting_breathing_dot')),
          findsOneWidget,
        );
        expect(find.text('Mounting'), findsOneWidget);
        expect(
          find.text('Mounting weights (12/24 tensors)...'),
          findsOneWidget,
        );
        // Collapsed by default: expanded detail container is hidden
        expect(
          find.byKey(const Key('inference_waiting_expanded_detail')),
          findsNothing,
        );

        // 2. Tap to expand behind-the-scenes detail
        await tester.tap(
          find.byKey(const Key('inference_waiting_indicator_tap_target')),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('inference_waiting_expanded_detail')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('inference_waiting_stage_subtitle')),
          findsOneWidget,
        );
        expect(
          find.text(InferenceWaitStage.mountingWeights.subtitle),
          findsOneWidget,
        );
        expect(
          find.text('Qwen3.5-0.8B-MLX-4bit · local_weights'),
          findsOneWidget,
        );
        expect(
          find.text('Evaluating prompt constraints and tool schema.'),
          findsOneWidget,
        );
        expect(find.text('2 active subagent runs'), findsOneWidget);

        // 3. Transition through Warming Up -> Prefill -> Tool -> Subagent Swarm
        const warmingSnap = LiveRuntimePhaseSnapshot(
          modelId: 'Qwen3.5-0.8B-MLX-4bit',
          runtimeFamily: 'local_weights',
          kind: LiveRuntimePhaseKind.warmingUp,
          badgeLabel: 'Warming Up',
          statusLine: 'Compiling Metal compute pipelines...',
        );
        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: InferenceWaitingIndicator(livePhase: warmingSnap),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.text('Warming Up'), findsOneWidget);
        expect(
          find.text('Compiling Metal compute pipelines...'),
          findsOneWidget,
        );
        expect(
          find.text(InferenceWaitStage.warmingUp.subtitle),
          findsOneWidget,
        );

        const swarmSnap = LiveRuntimePhaseSnapshot(
          modelId: 'Qwen3.5-0.8B-MLX-4bit',
          runtimeFamily: 'local_weights',
          kind: LiveRuntimePhaseKind.awaitingSubagent,
          badgeLabel: 'Swarm Active',
          statusLine: 'Awaiting 2 parallel subagents...',
        );
        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: InferenceWaitingIndicator(livePhase: swarmSnap),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.text('Swarm Active'), findsOneWidget);
        expect(find.text('Awaiting 2 parallel subagents...'), findsOneWidget);
        expect(
          find.text(InferenceWaitStage.swarmActive.subtitle),
          findsOneWidget,
        );

        // 4. Tap again to collapse detail drawer
        await tester.tap(
          find.byKey(const Key('inference_waiting_indicator_tap_target')),
        );
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('inference_waiting_expanded_detail')),
          findsNothing,
        );
      },
    );

    testWidgets(
      'L165.B.1: SwarmActivityPill renders organic status dot when swarm is active',
      (WidgetTester tester) async {
        const summary = SwarmActivitySummary(
          activeRuns: 2,
          queuedRuns: 0,
          aggregateTokPerSec: 36.4,
          meanTtftMs: 85.0,
          displayLabel: '2 agents · 36.4 tok/s',
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
              runsProvider.overrideWith(
                (ref) => RunsNotifier(
                  MockBackendService(),
                  const RunsState(summary: summary),
                ),
              ),
            ],
            child: const MaterialApp(
              home: Scaffold(body: Center(child: SwarmActivityPill())),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('swarm_activity_status_dot')),
          findsOneWidget,
        );
        expect(find.text('2 agents · 36.4 tok/s'), findsOneWidget);
      },
    );

    testWidgets(
      'L165.B.2: Assistant MessageBubble hides header and footer clutter by default and reveals model badge, expand toggle, and MessageTurnMetadataDialog on tap',
      (WidgetTester tester) async {
        final assistantMsg = ChatMessage(
          id: 'asst_l165_b2',
          role: MessageRole.assistant,
          content: 'Here is the direct, front-and-center assistant answer.',
          isStreaming: false,
          createdAt: DateTime.utc(2026, 10, 16, 10, 0),
          modelBinding: const MessageModelBinding(
            modelId: 'Qwen3.5-0.8B-MLX-4bit',
            backend: 'local_metal',
            reason: 'Auto · Fast',
            resolvedAtMs: 1760608800000,
          ),
          stats: const MessageStats(
            promptTokens: 28,
            completionTokens: 44,
            totalDuration: Duration(milliseconds: 420),
            tokensPerSecond: 64.2,
            modelId: 'Qwen3.5-0.8B-MLX-4bit',
          ),
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: MessageBubble(
                    message: assistantMsg,
                    turnNumber: 2,
                    isLatestAssistant: true,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Assistant response text is front-and-center while header & footer clutter are hidden by default
        expect(
          find.text('Here is the direct, front-and-center assistant answer.'),
          findsOneWidget,
        );
        expect(find.byKey(const Key('message_model_badge')), findsNothing);
        expect(
          find.byKey(const Key('bubble_fullscreen_btn_asst_l165_b2')),
          findsNothing,
        );
        expect(
          find.byKey(const Key('message_stats_pill_asst_l165_b2')),
          findsNothing,
        );

        // 2. Tapping the assistant message reveals header (model badge + expand + info) and footer actions
        final bubbleToggle = find.byKey(
          const Key('toggle_actions_asst_l165_b2'),
        );
        expect(bubbleToggle, findsOneWidget);
        final Offset topLeft = tester.getTopLeft(bubbleToggle);
        await tester.tapAt(topLeft + const Offset(20.0, 12.0));
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('message_model_badge')), findsOneWidget);
        expect(find.text('Qwen3.5-0.8B-MLX-4bit'), findsOneWidget);
        expect(find.text('· Auto · Fast'), findsOneWidget);
        expect(
          find.byKey(const Key('bubble_fullscreen_btn_asst_l165_b2')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('message_stats_pill_asst_l165_b2')),
          findsOneWidget,
        );

        // 3. Tapping the model badge / info button opens MessageTurnMetadataDialog with model provenance & stats
        await tester.tap(
          find.byKey(const Key('bubble_turn_metadata_btn_asst_l165_b2')),
        );
        await tester.pumpAndSettle();

        final Finder metadataDialog = find.byKey(
          const Key('message_timestamp_dialog_asst_l165_b2'),
        );
        expect(metadataDialog, findsOneWidget);
        expect(
          find.byKey(const Key('turn_metadata_model_badge_asst_l165_b2')),
          findsNothing,
        );
        expect(
          find.descendant(
            of: metadataDialog,
            matching: find.text('Qwen3.5-0.8B-MLX-4bit'),
          ),
          findsOneWidget,
        );
        expect(
          find.descendant(
            of: metadataDialog,
            matching: find.text('Auto · Fast'),
          ),
          findsOneWidget,
        );
        expect(
          find.descendant(
            of: metadataDialog,
            matching: find.text('64.2 tok/s'),
          ),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'L165.B.3: MessageListView omits sticky top prompt banner and ComposerToolbar stays on a single horizontal row on mobile 360dp width',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(360, 780);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final scrollController = ScrollController();
        addTearDown(scrollController.dispose);

        final messages = <ChatMessage>[
          for (int i = 0; i < 12; i++)
            ChatMessage(
              id: 'm_$i',
              role: i.isEven ? MessageRole.user : MessageRole.assistant,
              content: i.isEven
                  ? 'test prompt #$i'
                  : 'Detailed assistant response paragraph #$i\n\nLine 2\nLine 3\nLine 4',
              createdAt: DateTime.utc(2026, 10, 16, 10, i),
            ),
        ];

        const testModel = ModelItem(
          id: 'Qwen3.5-0.8B-MLX-4bit',
          name: 'Qwen3.5-0.8B-MLX-4bit',
          description: 'Compact 135M Instruct model',
          sizeBytes: 135000000,
          capabilities: ModelModalityCapabilities(
            supportsVision: false,
            supportsAudio: false,
            supportsThinking: false,
            supportsTools: true,
          ),
          status: ModelStatus.ready,
        );

        final modelState = ModelManagerState(
          models: const <ModelItem>[testModel],
          activeModelId: testModel.id,
          hasVulkan12: true,
          executionPath: ExecutionPath.gpuVulkan,
          catalogueState: ModelCatalogueLoadState.loaded,
        );

        const budget = ContextBudgetKnown(
          maxTokens: 8192,
          baseline: BaselineContextBreakdown.zero,
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
              modelManagerProvider.overrideWith(
                (ref) => _TestModelManagerNotifier(
                  MockBackendService(),
                  modelState,
                ),
              ),
              chatProvider.overrideWith(
                (ref) => _TestChatNotifier(
                  MockBackendService(),
                  ChatState(conversationId: 'conv_360', messages: messages),
                ),
              ),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: Column(
                  children: <Widget>[
                    Expanded(
                      child: MessageListView(
                        messages: messages,
                        scrollController: scrollController,
                      ),
                    ),
                    Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 8.0),
                      child: ComposerToolbar(
                        usedTokens: 492, // ~6% of 8192
                        budget: budget,
                        backlogCount: 1,
                        onOpenPromptHistory: () {},
                        modelPill: const ModelPickerPill(),
                        thinkingPill: ComposerThinkingModePill(
                          mode: ThinkingMode.auto,
                          onSelected: (_) {},
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Scroll list so earlier prompts scroll out of view; verify no sticky top prompt banner appears
        scrollController.jumpTo(180.0);
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('pinned_last_user_prompt_banner')),
          findsNothing,
        );

        // Verify ModelPickerPill, ComposerThinkingModePill, and ContextBudgetBar share a single horizontal row on 360dp width
        final Offset modelCenter = tester.getCenter(
          find.byType(ModelPickerPill),
        );
        final Offset thinkingCenter = tester.getCenter(
          find.byType(ComposerThinkingModePill),
        );
        final Offset budgetCenter = tester.getCenter(
          find.byType(ContextBudgetBar),
        );

        expect((modelCenter.dy - thinkingCenter.dy).abs(), lessThan(4.0));
        expect((modelCenter.dy - budgetCenter.dy).abs(), lessThan(4.0));
        expect(budgetCenter.dx, greaterThan(modelCenter.dx));
      },
    );
  });
}
