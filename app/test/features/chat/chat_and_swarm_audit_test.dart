import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/edit_branch_dialog.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/message_turn_metadata_dialog.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/swarm_card.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_state_reducer.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_turn_helpers.dart';
import 'package:ferrislm_app/src/features/chat/providers/runs_provider.dart';
import 'package:ferrislm_app/src/features/chat/providers/turn_queue_provider.dart';
import 'package:ferrislm_app/src/features/chat/widgets/open_question_card.dart';
import 'package:ferrislm_app/src/features/chat/widgets/voice_recording_pill.dart';
import 'package:ferrislm_app/src/features/reasoning/models/reasoning_state.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_approval_request.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

void main() {
  setUp(ModalGate.resetForTesting);

  group('SwarmCard 390x844 Phone Layout & 3 Active Runs', () {
    testWidgets(
      'renders 3 active runs on 390x844 phone without clipping run_child_03 or truncating run_child_02',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final runs = <RunSnapshot>[
          RunSnapshot(
            id: const RunId(field0: 'run_root_01'),
            spec: const RunSpec(
              conversation: ConversationId(field0: 'conv_1'),
              branch: BranchId(field0: 'b_0'),
              model: ModelRef(backend: 'local', model: 'edge0-8b'),
              priority: RunPriority.interactive,
              mode: SessionExecutionMode.standard,
            ),
            status: const RunStatus.running(),
            createdAt: BigInt.from(1000),
            updatedAt: BigInt.from(1001),
            promptTokens: 120,
            completionTokens: 280,
            tokPerSec: 64.2,
          ),
          RunSnapshot(
            id: const RunId(field0: 'run_child_02'),
            spec: const RunSpec(
              conversation: ConversationId(field0: 'conv_1'),
              branch: BranchId(field0: 'b_0'),
              model: ModelRef(backend: 'local', model: 'edge0-8b'),
              priority: RunPriority.background,
              mode: SessionExecutionMode.standard,
              parent: RunId(field0: 'run_root_01'),
            ),
            status: const RunStatus.running(),
            createdAt: BigInt.from(1000),
            updatedAt: BigInt.from(1001),
            promptTokens: 80,
            completionTokens: 140,
            tokPerSec: 52.0,
          ),
          RunSnapshot(
            id: const RunId(field0: 'run_child_03'),
            spec: const RunSpec(
              conversation: ConversationId(field0: 'conv_1'),
              branch: BranchId(field0: 'b_0'),
              model: ModelRef(backend: 'local', model: 'edge0-8b'),
              priority: RunPriority.background,
              mode: SessionExecutionMode.standard,
              parent: RunId(field0: 'run_root_01'),
            ),
            status: const RunStatus.queued(position: 1),
            createdAt: BigInt.from(1000),
            updatedAt: BigInt.from(1001),
            promptTokens: 40,
            completionTokens: 0,
          ),
        ];

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
              runsProvider.overrideWith(
                (ref) => RunsNotifier(
                  MockBackendService(),
                  RunsState(isSwarmCardExpanded: true, runs: runs),
                ),
              ),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: Align(
                  alignment: Alignment.topCenter,
                  child: SwarmCard(),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(find.text('run_root_01'), findsOneWidget);
        expect(find.text('run_child_02'), findsOneWidget);
        expect(find.text('run_child_03'), findsOneWidget);

        final RenderObject child02Render =
            tester.renderObject(find.text('run_child_02'));
        expect(child02Render.debugNeedsLayout, isFalse);
        final Text child02Widget =
            tester.widget<Text>(find.text('run_child_02'));
        expect(child02Widget.data, equals('run_child_02'));

        // Verify the 3rd run card is completely visible inside SwarmCard without vertical clipping.
        final Rect cardRect = tester.getRect(find.byType(SwarmCard));
        final Rect run3Rect = tester.getRect(find.text('run_child_03'));
        expect(run3Rect.bottom, lessThanOrEqualTo(cardRect.bottom));
      },
    );

    testWidgets(
      'MessageTurnMetadataDialog and VoiceRecordingPill fit cleanly on 390px phone without overflow',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final msg = ChatMessage(
          id: 'msg_meta_phone',
          role: MessageRole.assistant,
          content: 'Phone layout verification content',
          createdAt: DateTime.fromMillisecondsSinceEpoch(1700000000000),
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Builder(
                builder: (BuildContext context) => Scaffold(
                  body: Column(
                    children: <Widget>[
                      const VoiceRecordingPill(
                        elapsed: Duration(seconds: 42),
                        onStopAndAttachWav: null,
                        onCancel: null,
                      ),
                      ElevatedButton(
                        onPressed: () => MessageTurnMetadataDialog.show(
                          context,
                          message: msg,
                        ),
                        child: const Text('Open Metadata'),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        await tester.tap(find.text('Open Metadata'));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(ModalGate.activeModalCount, equals(1));
        expect(find.byType(MessageTurnMetadataDialog), findsOneWidget);
      },
    );

    testWidgets(
      'EditBranchDialog routes through ModalGate.show',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          MaterialApp(
            home: Builder(
              builder: (BuildContext context) => Scaffold(
                body: ElevatedButton(
                  onPressed: () => EditBranchDialog.show(
                    context,
                    initialText: 'Original text',
                    onConfirm: (_) {},
                  ),
                  child: const Text('Open Edit Branch'),
                ),
              ),
            ),
          ),
        );
        await tester.tap(find.text('Open Edit Branch'));
        await tester.pumpAndSettle();
        expect(ModalGate.activeModalCount, equals(1));
        expect(find.byType(EditBranchDialog), findsOneWidget);
      },
    );
  });

  group('ChatTurnHelpers.appendStreamingDelta <think> parser', () {
    test(
      'preserves visible prefix before <think>, handles targetConvId == null, and supports multi-tag chunks',
      () {
        ChatState state = ChatState(
          messages: <ChatMessage>[
            ChatMessage(
              id: 'm_1',
              role: MessageRole.assistant,
              content: '',
              isStreaming: true,
              createdAt: DateTime.fromMillisecondsSinceEpoch(1000),
            ),
          ],
        );
        final Map<String, bool> insideThinkTags = <String, bool>{};
        final List<String> ttsChunks = <String>[];

        void runDelta(String delta) {
          ChatTurnHelpers.appendStreamingDelta(
            msgId: 'm_1',
            deltaText: delta,
            convId: null,
            activeConversationId: null,
            turnUsedMic: false,
            insideThinkTags: insideThinkTags,
            onAppendReasoning: (String msgId, String reasoningText,
                {String? convId}) {
              state =
                  state.appendReasoning(msgId, reasoningText, Duration.zero);
            },
            applyStateUpdate:
                (String? targetConvId, ChatState Function(ChatState) fn) {
              state = fn(state);
            },
            onEnqueueTts: (String msgId, String chunk,
                {required bool inputWasStt}) {
              ttsChunks.add(chunk);
            },
          );
        }

        // 1. Chunk with visible text before <think> and targetConvId == null
        runDelta('Visible prefix <think>Step 1 thought');
        expect(state.messages.single.content, equals('Visible prefix '));
        expect(state.messages.single.reasoning.text, equals('Step 1 thought'));
        expect(insideThinkTags['__default__'], isTrue);

        // 2. Continuation inside <think> when targetConvId == null, then closing </think> and trailing text
        runDelta(' and step 2</think>Final answer');
        expect(
          state.messages.single.reasoning.text,
          equals('Step 1 thought and step 2'),
        );
        expect(
          state.messages.single.content,
          equals('Visible prefix Final answer'),
        );
        expect(insideThinkTags['__default__'], isFalse);

        // 3. Multiple transitions in a single chunk; reasoning resumed after visible
        // text opens a new paragraph, matching how reloaded history renders it.
        runDelta(' part 2<think> hidden 2</think> part 3');
        expect(
          state.messages.single.reasoning.text,
          equals('Step 1 thought and step 2\n\nhidden 2'),
        );
        expect(
          state.messages.single.content,
          equals('Visible prefix Final answer part 2 part 3'),
        );
        expect(
          ttsChunks.join(),
          equals('Visible prefix Final answer part 2 part 3'),
        );
      },
    );
  });

  group('ChatStateReducer.prepareStreamRestart & switchBranch', () {
    test(
      'prepareStreamRestart clears previous content, reasoning, and failure before regeneration',
      () {
        final initial = ChatState(
          conversationId: 'conv_regen',
          messages: <ChatMessage>[
            ChatMessage(
              id: 'msg_assistant',
              role: MessageRole.assistant,
              content: 'Old response that should be cleared',
              reasoning: const ReasoningTrace(
                text: 'Old reasoning trace',
                tokenCount: 12,
              ),
              executionStatus: TurnExecutionStatus.failed,
              failureReason: 'Old failure reason',
              isStreaming: false,
              siblingBranches: const <String>['main', 'branch_2'],
              activeBranchIndex: 0,
              createdAt: DateTime.fromMillisecondsSinceEpoch(2000),
            ),
          ],
          errorMessage: 'Previous conversation error',
        );

        final restarted = initial.prepareStreamRestart('msg_assistant');
        expect(restarted.isStreaming, isTrue);
        expect(restarted.errorMessage, isNull);
        final msg = restarted.messages.single;
        expect(msg.isStreaming, isTrue);
        expect(msg.content, isEmpty);
        expect(msg.reasoning.text, isEmpty);
        expect(msg.failureReason, isNull);
        expect(msg.executionStatus, isNull);

        // Guard negative branchIndex in switchBranch
        final unchangedNeg = restarted.switchBranch('msg_assistant', -1);
        expect(unchangedNeg.messages.single.activeBranchIndex, equals(0));
        final switchedValid = restarted.switchBranch('msg_assistant', 1);
        expect(switchedValid.messages.single.activeBranchIndex, equals(1));
      },
    );
  });

  group('ChatDecisionQueueStateOps & TurnQueueNotifier resume on approval', () {
    test(
      'removeApprovalDecision clears pendingApproval even when a question remains in effectiveDecisionQueue',
      () {
        const approval = ToolApprovalRequest(
          id: 'apr_1',
          toolName: 'bash',
          formattedArgs: '{"cmd":"cargo test"}',
          provenanceTurnId: 'turn_1',
        );
        const question = OpenQuestionViewModel(
          questionId: 'q_1',
          question: 'Which target should we test?',
          options: <String>['lib', 'bin'],
        );

        // Construct via explicit pendingApproval / pendingQuestion fields to exercise effectiveDecisionQueue
        final state = const ChatState(
          conversationId: 'conv_q',
          pendingApproval: approval,
          pendingQuestion: question,
        );
        expect(state.pendingApproval?.id, equals('apr_1'));
        expect(state.pendingQuestion?.questionId, equals('q_1'));
        expect(state.effectiveDecisionQueue, hasLength(2));

        final afterApprovalRemoved = state.removeApprovalDecision('apr_1');
        expect(afterApprovalRemoved.pendingApproval, isNull);
        expect(afterApprovalRemoved.pendingQuestion?.questionId, equals('q_1'));
        expect(afterApprovalRemoved.effectiveDecisionQueue, hasLength(1));
      },
    );

    test(
      'respondToApproval and ApprovalWithdrawn resume TurnQueueNotifier for the conversation',
      () async {
        final backend = MockBackendService();
        final convId = await backend.createConversation('default');
        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
        );
        addTearDown(container.dispose);

        final notifier = container.read(chatProvider.notifier);
        await notifier.loadConversation(convId);

        final queueNotifier = container.read(turnQueueProvider.notifier);
        queueNotifier.onApprovalRequested(targetConvId: convId);
        expect(queueNotifier.queueStateFor(convId).isPaused, isTrue);

        // Emit ApprovalWithdrawn via ChatTurnHelpers and verify queue resumes
        final ref = container.read(Provider<Ref>((ref) => ref));
        ChatTurnHelpers.handleIncomingEvent(
          msgId: 'msg_1',
          event: const ApprovalWithdrawn(approvalId: 'apr_withdrawn'),
          convId: convId,
          activeConversationId: convId,
          ref: ref,
          completedUsages: <String, TurnCompleted>{},
          applyStateUpdate: (_, __) {},
          onAppendStreamingDelta: (_, __, {convId}) {},
          onAppendReasoningDelta: (_, __, {convId}) {},
          onAppendToolCall: (_, __, {convId}) {},
          onStreamDone: (_, {convId}) {},
          onStreamError: (_, {convId}) {},
        );
        expect(queueNotifier.queueStateFor(convId).isPaused, isFalse);

        // Pause again for approval, then call respondToApproval
        queueNotifier.onApprovalRequested(targetConvId: convId);
        expect(queueNotifier.queueStateFor(convId).isPaused, isTrue);

        ChatState currentState = ChatState(
          conversationId: convId,
          pendingApproval: const ToolApprovalRequest(
            id: 'apr_live',
            toolName: 'bash',
            formattedArgs: '{}',
            provenanceTurnId: 'turn_1',
          ),
        );
        await ChatDecisionActionExecutors.respondToApproval(
          backend: backend,
          readState: () => currentState,
          applyStateUpdate: (_, fn) {
            currentState = fn(currentState);
          },
          decision: ApprovalDecision.allowOnce,
          approvalId: 'apr_live',
          targetConvId: convId,
          ref: ref,
        );
        expect(currentState.pendingApproval, isNull);
        expect(queueNotifier.queueStateFor(convId).isPaused, isFalse);
      },
    );
  });
}
