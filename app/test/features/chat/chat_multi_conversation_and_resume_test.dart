import 'dart:async';

import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/models/ferris_mood.dart';
import 'package:ferrislm_app/src/core/providers/ferris_mood_provider.dart';
import 'package:ferrislm_app/src/core/services/backend_service.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_conversation_store.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_protocol.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_turn_helpers.dart';
import 'package:ferrislm_app/src/features/chat/providers/turn_queue_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

/// Controllable test backend that exposes per-conversation stream controllers
/// and records turn control calls (`stop`, `pauseTurn`, `resumeTurn`, `setForeground`).
class _MultiConvControlledBackend extends MockBackendService
    implements TurnPauseCapableBackendService {
  final Map<String, StreamController<TurnEvent>> streamControllers =
      <String, StreamController<TurnEvent>>{};
  final List<String> stoppedTargets = <String>[];
  final List<String> pausedTargets = <String>[];
  final List<String> resumedTargets = <String>[];
  final List<String> foregroundConversations = <String>[];
  final List<(String convId, String text)> sentPrompts =
      <(String convId, String text)>[];
  final Set<String> pausedSet = <String>{};

  _MultiConvControlledBackend()
      : super(
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
        );

  StreamController<TurnEvent> controllerFor(String convId) {
    return streamControllers.putIfAbsent(
      convId,
      () => StreamController<TurnEvent>.broadcast(),
    );
  }

  @override
  Stream<TurnEvent> send(String convId, UserInput input) {
    sentPrompts.add((convId, input.text));
    return controllerFor(convId).stream;
  }

  @override
  Stream<TurnEvent> regenerate(String convId, String msgId) {
    sentPrompts.add((convId, '<regenerate:$msgId>'));
    return controllerFor(convId).stream;
  }

  @override
  Future<void> stop(String turnId) async {
    stoppedTargets.add(turnId);
    pausedSet.remove(turnId);
  }

  @override
  Future<void> pauseTurn(String turnId) async {
    pausedTargets.add(turnId);
    pausedSet.add(turnId);
  }

  @override
  Future<void> resumeTurn(String turnId) async {
    resumedTargets.add(turnId);
    pausedSet.remove(turnId);
  }

  @override
  bool isTurnPaused(String turnId) => pausedSet.contains(turnId);

  @override
  Future<void> setForeground(String? convId) async {
    if (convId != null) {
      foregroundConversations.add(convId);
    }
  }
}

void main() {
  group('Multi-Conversation Turn Controls & Pause/Resume (Bugs 2A-2G)', () {
    test(
      'Bug 2A & 2G: loadConversation calls setForeground and pre-TurnStarted stop/pause/resume updates reactive ChatState.isTurnPaused',
      () async {
        final backend = _MultiConvControlledBackend();
        final convA = await backend.createConversation('default');
        final convB = await backend.createConversation('default');
        final notifier = ChatNotifier(backend);
        addTearDown(notifier.dispose);

        await notifier.loadConversation(convA);
        expect(backend.foregroundConversations, contains(convA));

        await notifier.sendMessage(
          'Warmup prompt in convA',
          const <AttachmentItem>[],
        );
        expect(notifier.state.isStreaming, isTrue);
        expect(notifier.state.isTurnPaused, isFalse);
        final syntheticTurnId = notifier.state.activeTurnId;
        expect(syntheticTurnId, isNotNull);

        // Pause before TurnStarted arrives
        await notifier.pauseActiveTurn();
        expect(notifier.state.isTurnPaused, isTrue);
        expect(notifier.isActiveTurnPaused(), isTrue);
        expect(backend.pausedTargets, contains(syntheticTurnId));

        // Resume before TurnStarted arrives
        await notifier.resumeActiveTurn();
        expect(notifier.state.isTurnPaused, isFalse);
        expect(notifier.isActiveTurnPaused(), isFalse);
        expect(backend.resumedTargets, contains(syntheticTurnId));

        // Pause again, then stopTurn before TurnStarted arrives
        await notifier.pauseActiveTurn();
        expect(notifier.state.isTurnPaused, isTrue);
        await notifier.stopTurn();
        expect(notifier.state.isStreaming, isFalse);
        expect(notifier.state.isTurnPaused, isFalse);
        // Before TurnStarted provides a backend turn ID, stopTurn routes via convId.
        expect(backend.stoppedTargets, contains(convA));

        // Switch to convB and verify setForeground(convB) is invoked
        await notifier.loadConversation(convB);
        expect(backend.foregroundConversations.last, equals(convB));
      },
    );

    test(
      'Bug 2B: TurnQueueNotifier isolates per-conversation queue state and pause state',
      () async {
        final backend = _MultiConvControlledBackend();
        final convA = await backend.createConversation('default');
        final convB = await backend.createConversation('default');
        final container = ProviderContainer();
        addTearDown(container.dispose);

        final queueNotifier = TurnQueueNotifier(
          backend,
          container.read(Provider<Ref>((ref) => ref)),
        );
        await queueNotifier.loadQueue(convA);
        await queueNotifier.enqueuePrompt('Conv A queued step 1');
        expect(queueNotifier.queueStateFor(convA).items.length, equals(1));

        await queueNotifier.loadQueue(convB);
        await queueNotifier.enqueuePrompt('Conv B queued step 1');
        expect(queueNotifier.queueStateFor(convB).items.length, equals(1));
        expect(queueNotifier.queueStateFor(convA).items.length, equals(1));

        // Approval requested in background convA must only pause convA's queue, not convB's
        queueNotifier.onApprovalRequested(targetConvId: convA);
        expect(queueNotifier.queueStateFor(convA).isPaused, isTrue);
        expect(queueNotifier.queueStateFor(convB).isPaused, isFalse);

        // Dequeue from convA returns null while paused, whereas convB dequeues normally
        expect(
          await queueNotifier.dequeueNextActiveItem(targetConvId: convA),
          isNull,
        );
        final dequeuedB =
            await queueNotifier.dequeueNextActiveItem(targetConvId: convB);
        expect(dequeuedB?.promptText, equals('Conv B queued step 1'));
        expect(queueNotifier.queueStateFor(convB).items, isEmpty);

        // Resume convA and dequeue its item
        await queueNotifier.resumeQueueFor(convA);
        expect(queueNotifier.queueStateFor(convA).isPaused, isFalse);
        final dequeuedA =
            await queueNotifier.dequeueNextActiveItem(targetConvId: convA);
        expect(dequeuedA?.promptText, equals('Conv A queued step 1'));
      },
    );

    test(
      'Bugs 2C, 2D, 2E, 2F: background turn events and approval/continuation target background conversation without corrupting foreground state',
      () async {
        final backend = _MultiConvControlledBackend();
        final convA = await backend.createConversation('default');
        final convB = await backend.createConversation('default');

        final notifier = ChatNotifier(backend);
        addTearDown(notifier.dispose);

        // Start streaming in convA
        await notifier.loadConversation(convA);
        await notifier.sendMessage('Hello Conv A', const <AttachmentItem>[]);
        expect(notifier.state.conversationId, equals(convA));
        expect(notifier.state.isStreaming, isTrue);

        // Switch foreground to convB while convA is still streaming in background
        await notifier.loadConversation(convB);
        expect(notifier.state.conversationId, equals(convB));
        expect(notifier.state.isStreaming, isFalse);

        // Emit TurnStarted, TextDelta, and ToolApprovalRequested on background convA
        backend.controllerFor(convA).add(
              const TurnStarted(
                turnId: 'turn_real_a',
                messageId: 'msg_real_a',
              ),
            );
        backend.controllerFor(convA).add(
              const TextDelta('Partial background reply'),
            );
        backend.controllerFor(convA).add(
              const ToolApprovalRequested(
                approvalId: 'apr_bg_1',
                toolName: 'bash',
                formattedArguments: '{"cmd":"ls"}',
              ),
            );
        await Future<void>.delayed(Duration.zero);

        // Foreground convB must remain untouched!
        expect(notifier.state.conversationId, equals(convB));
        expect(notifier.state.messages, isEmpty);
        expect(notifier.state.pendingApproval, isNull);

        // Respond to approval scoped to background convA while convB is in foreground
        await notifier.respondToApproval(
          ApprovalDecision.allowOnce,
          approvalId: 'apr_bg_1',
          targetConvId: convA,
        );

        // Switch back to convA and verify partial reply was accumulated and approval was cleared
        await notifier.loadConversation(convA);
        expect(notifier.state.conversationId, equals(convA));
        expect(notifier.state.isStreaming, isTrue);
        expect(notifier.state.pendingApproval, isNull);
        expect(
          notifier.state.messages.last.content,
          equals('Partial background reply'),
        );
      },
    );

    test(
      'Bug 2F: ChatTurnHelpers guards ferrisMoodProvider for background conversation events',
      () {
        final container = ProviderContainer();
        addTearDown(container.dispose);
        final ref = container.read(Provider<Ref>((ref) => ref));

        expect(
            container.read(ferrisMoodProvider).mood, equals(FerrisMood.idle));

        // Background event (convId: 'conv_bg' != activeConversationId: 'conv_fg') must not change mood
        ChatTurnHelpers.handleIncomingEvent(
          msgId: 'msg_bg',
          event: const TurnStarted(turnId: 't_bg', messageId: 'm_bg'),
          convId: 'conv_bg',
          activeConversationId: 'conv_fg',
          ref: ref,
          completedUsages: <String, TurnCompleted>{},
          applyStateUpdate: (_, __) {},
          onAppendStreamingDelta: (_, __, {convId}) {},
          onAppendReasoningDelta: (_, __, {convId}) {},
          onAppendToolCall: (_, __, {convId}) {},
          onStreamDone: (_, {convId}) {},
          onStreamError: (_, {convId}) {},
        );
        expect(
            container.read(ferrisMoodProvider).mood, equals(FerrisMood.idle));

        // Foreground event (convId: 'conv_fg' == activeConversationId: 'conv_fg') updates mood to thinking
        ChatTurnHelpers.handleIncomingEvent(
          msgId: 'msg_fg',
          event: const TurnStarted(turnId: 't_fg', messageId: 'm_fg'),
          convId: 'conv_fg',
          activeConversationId: 'conv_fg',
          ref: ref,
          completedUsages: <String, TurnCompleted>{},
          applyStateUpdate: (_, __) {},
          onAppendStreamingDelta: (_, __, {convId}) {},
          onAppendReasoningDelta: (_, __, {convId}) {},
          onAppendToolCall: (_, __, {convId}) {},
          onStreamDone: (_, {convId}) {},
          onStreamError: (_, {convId}) {},
        );
        expect(
          container.read(ferrisMoodProvider).mood,
          equals(FerrisMood.thinking),
        );
      },
    );
  });

  group('App Quit / Restart Hydration & continueTurn() (Bugs 4A-4C)', () {
    test(
      'Bugs 4B & 4C: canContinueMessages detects both interrupted assistant tail and unanswered user tail',
      () {
        final unansweredUserTail = <ChatMessage>[
          ChatMessage(
            id: 'u_1',
            role: MessageRole.user,
            content: 'Explain Rust lifetimes',
            createdAt: DateTime.fromMillisecondsSinceEpoch(1000),
          ),
        ];
        expect(
          ChatSessionLifecycleHelpers.canContinueMessages(unansweredUserTail),
          isTrue,
        );

        final interruptedAssistantTail = <ChatMessage>[
          unansweredUserTail.first,
          ChatMessage(
            id: 'a_1',
            role: MessageRole.assistant,
            content: 'Lifetimes in Rust ensure that references ',
            executionStatus: TurnExecutionStatus.interrupted,
            createdAt: DateTime.fromMillisecondsSinceEpoch(2000),
          ),
        ];
        expect(
          ChatSessionLifecycleHelpers.canContinueMessages(
            interruptedAssistantTail,
          ),
          isTrue,
        );

        final completedAssistantTail = <ChatMessage>[
          unansweredUserTail.first,
          ChatMessage(
            id: 'a_2',
            role: MessageRole.assistant,
            content: 'Complete answer.',
            executionStatus: TurnExecutionStatus.completed,
            createdAt: DateTime.fromMillisecondsSinceEpoch(2000),
          ),
        ];
        expect(
          ChatSessionLifecycleHelpers.canContinueMessages(
            completedAssistantTail,
          ),
          isFalse,
        );
      },
    );

    test(
      'Bug 4C: continueTurn on unanswered user message re-dispatches original user prompt without duplicate or synthetic user bubbles',
      () async {
        final backend = _MultiConvControlledBackend();
        final convId = await backend.createConversation('default');
        backend.seedTrajectory(
          convId,
          <TrajectoryMessage>[
            TrajectoryMessage(
              id: const MessageId(field0: 'u_unanswered'),
              role: Role.user,
              content: const <ContentPart>[
                ContentPart.text('Unanswered prompt before app quit'),
              ],
              attachments: const <AttachmentRef>[],
              createdAtSecs: BigInt.from(1700000000),
              executionStatus: TurnExecutionStatus.completed,
              siblingBranches: const <BranchId>[],
              activeSiblingIndex: BigInt.zero,
              effectiveTokens: 8,
            ),
          ],
        );

        final notifier = ChatNotifier(backend);
        addTearDown(notifier.dispose);
        await notifier.loadConversation(convId);

        expect(notifier.state.canContinue, isTrue);
        expect(notifier.state.messages.length, equals(1));
        expect(notifier.state.messages.first.role, equals(MessageRole.user));

        await notifier.continueTurn();

        // Must have re-sent the original prompt with 1 user message + 1 streaming assistant message
        expect(
          backend.sentPrompts.last,
          equals((convId, 'Unanswered prompt before app quit')),
        );
        final userMessages = notifier.state.messages
            .where((m) => m.role == MessageRole.user)
            .toList();
        expect(userMessages.length, equals(1));
        expect(
          userMessages.single.content,
          equals('Unanswered prompt before app quit'),
        );
        expect(
            notifier.state.messages.last.role, equals(MessageRole.assistant));
        expect(notifier.state.isStreaming, isTrue);
      },
    );

    test(
      'Bug 4B: continueTurn on partial interrupted assistant message streams into existing assistant bubble without adding fake user bubble',
      () async {
        final backend = _MultiConvControlledBackend();
        final convId = await backend.createConversation('default');
        backend.seedTrajectory(
          convId,
          <TrajectoryMessage>[
            TrajectoryMessage(
              id: const MessageId(field0: 'u_1'),
              role: Role.user,
              content: const <ContentPart>[
                ContentPart.text('Write a two-part sentence'),
              ],
              attachments: const <AttachmentRef>[],
              createdAtSecs: BigInt.from(1700000000),
              executionStatus: TurnExecutionStatus.completed,
              siblingBranches: const <BranchId>[],
              activeSiblingIndex: BigInt.zero,
              effectiveTokens: 6,
            ),
            TrajectoryMessage(
              id: const MessageId(field0: 'a_partial'),
              role: Role.assistant,
              content: const <ContentPart>[
                ContentPart.text('First half of sentence, '),
              ],
              attachments: const <AttachmentRef>[],
              createdAtSecs: BigInt.from(1700000005),
              executionStatus: TurnExecutionStatus.interrupted,
              siblingBranches: const <BranchId>[],
              activeSiblingIndex: BigInt.zero,
              effectiveTokens: 5,
            ),
          ],
        );

        final notifier = ChatNotifier(backend);
        addTearDown(notifier.dispose);
        await notifier.loadConversation(convId);

        expect(notifier.state.canContinue, isTrue);
        expect(notifier.state.messages.length, equals(2));

        await notifier.continueTurn();

        // No synthetic user bubble was added; messages count is still 2
        expect(notifier.state.messages.length, equals(2));
        expect(notifier.state.isStreaming, isTrue);

        backend.controllerFor(convId).add(
              const TextDelta('and second half completed!'),
            );
        await Future<void>.delayed(Duration.zero);

        expect(
          notifier.state.messages.last.content,
          equals('First half of sentence, and second half completed!'),
        );
      },
    );

    test(
      'WebGpuWorkerConversationStore upsertStreamingAssistantPartial persists in-flight partial and marks interrupted on reload',
      () async {
        final storage = <String, Object?>{};
        final store = WebGpuWorkerConversationStore(storage);
        final convId = await store.create('default');
        store.recordUserTurn(
          convId: convId,
          userMsgId: 'msg_user_1',
          promptText: 'Stream a poem',
          targetModel: 'gemma-4-e2b',
          attachments: const <AttachmentRef>[],
        );
        final decoder = WebGpuGenerationStreamDecoder(requestId: 1);
        decoder.assistantReply.write('Partial poem line 1...');
        decoder.reasoningReply.write('Thinking about rhyme');
        store.upsertStreamingAssistantPartial(
          convId: convId,
          messageId: 'msg_stream_1',
          targetModel: 'gemma-4-e2b',
          decoder: decoder,
        );

        final page = await store.loadMessagesPage(convId, limit: 50);
        expect(page.messages.length, equals(2));
        expect(
          page.messages.last.executionStatus,
          equals(TurnExecutionStatus.streaming),
        );

        // Verify a fresh WebGpuWorkerConversationStore instance hydrates conversations and trajectories from storage
        final hydratedStore = WebGpuWorkerConversationStore(storage);
        final hydratedPage =
            await hydratedStore.loadMessagesPage(convId, limit: 50);
        expect(hydratedPage.messages.length, equals(2));

        // TrajectoryMapper maps persisted TurnExecutionStatus.streaming -> interrupted
        final mockBackend = _MultiConvControlledBackend();
        final mockConvId = await mockBackend.createConversation('default');
        mockBackend.seedTrajectory(mockConvId, hydratedPage.messages);
        final mapped = await ChatProviderHelpers.resolveLoadedConversationState(
          backend: mockBackend,
          convId: mockConvId,
          activePageSize: 50,
          cachedState: null,
        );
        expect(mapped.messages.length, equals(2));
        expect(
          mapped.messages.last.content,
          equals('Partial poem line 1...'),
        );
        expect(
          mapped.messages.last.executionStatus,
          equals(TurnExecutionStatus.interrupted),
        );
        expect(mapped.canContinue, isTrue);
      },
    );
  });
}
