import 'dart:async';

import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/turn_control_and_handoff_ffi_bridge.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/chat/providers/turn_queue_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

import '../../helpers/mock_backend_service.dart';

class _ReadyModelManagerNotifier extends ModelManagerNotifier {
  _ReadyModelManagerNotifier(super.backend) {
    state = const ModelManagerState(
      models: <ModelItem>[
        ModelItem(
          id: 'qwen-test',
          name: 'Qwen Test',
          description: 'Test model',
          sizeBytes: 1024,
          capabilities: ModelModalityCapabilities(
            supportsVision: false,
            supportsAudio: false,
            supportsThinking: true,
            supportsTools: true,
          ),
          status: ModelStatus.ready,
          installState: ModelInstallState.ready,
        ),
      ],
      activeModelId: 'qwen-test',
    );
  }

  @override
  Future<void> refreshCatalogue() async {}
}

class _ControlledStreamingBackend extends MockBackendService {
  final List<StreamController<TurnEvent>> turnControllers =
      <StreamController<TurnEvent>>[];
  final List<String> stoppedTargets = <String>[];
  final List<(String convId, String text)> sentPrompts =
      <(String convId, String text)>[];

  _ControlledStreamingBackend()
      : super(
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
        );

  @override
  Stream<TurnEvent> send(String convId, UserInput input) {
    sentPrompts.add((convId, input.text));
    final controller = StreamController<TurnEvent>();
    turnControllers.add(controller);
    return controller.stream;
  }

  @override
  Future<void> stop(String turnId) async {
    stoppedTargets.add(turnId);
  }
}

void main() {
  group('L171.D.1: Send while streaming queues without cancelling active turn',
      () {
    test(
      'sendMessage while streaming enqueues into turnQueueProvider without calling stop and drains on completion',
      () async {
        final backend = _ControlledStreamingBackend();
        final convId = await backend.createConversation('default');
        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            modelManagerProvider.overrideWith(
              (ref) => _ReadyModelManagerNotifier(backend),
            ),
          ],
        );
        addTearDown(container.dispose);

        final chatNotifier = container.read(chatProvider.notifier);
        await chatNotifier.loadConversation(convId);

        // Start Turn 1
        await chatNotifier.sendMessage(
          'First prompt',
          const <AttachmentItem>[],
        );
        expect(container.read(chatProvider).isStreaming, isTrue);
        expect(backend.sentPrompts.length, equals(1));
        expect(backend.sentPrompts.first.$2, equals('First prompt'));

        // Emit partial tokens on Turn 1
        backend.turnControllers[0].add(
          const TurnStarted(turnId: 'turn_1', messageId: 'asst_1'),
        );
        backend.turnControllers[0].add(const TextDelta('First turn partial '));
        await Future<void>.delayed(Duration.zero);

        // Send a second message while Turn 1 is still streaming!
        await chatNotifier.sendMessage(
          'Queued follow-up prompt',
          const <AttachmentItem>[],
        );

        // Turn 1 MUST NOT have been stopped!
        expect(backend.stoppedTargets, isEmpty);
        expect(container.read(chatProvider).isStreaming, isTrue);
        expect(backend.sentPrompts.length, equals(1));

        // Follow-up prompt must be in turnQueueProvider
        final queueState =
            container.read(turnQueueProvider.notifier).queueStateFor(convId);
        expect(queueState.items.length, equals(1));
        expect(
          queueState.items.first.promptText,
          equals('Queued follow-up prompt'),
        );

        // Emit remaining tokens and complete Turn 1
        backend.turnControllers[0].add(const TextDelta('completed.'));
        backend.turnControllers[0].add(
          const TurnCompleted(
            promptTokens: 10,
            completionTokens: 5,
            tokensPerSecond: 25.0,
            ttftMs: 12.0,
          ),
        );
        await backend.turnControllers[0].close();
        await Future<void>.delayed(const Duration(milliseconds: 20));

        // Queued prompt must now have been dequeued and dispatched as Turn 2!
        expect(
          container
              .read(turnQueueProvider.notifier)
              .queueStateFor(convId)
              .items,
          isEmpty,
        );
        expect(backend.sentPrompts.length, equals(2));
        expect(backend.sentPrompts[1].$2, equals('Queued follow-up prompt'));

        // Emit Turn 2 response and complete Turn 2
        backend.turnControllers[1].add(
          const TurnStarted(turnId: 'turn_2', messageId: 'asst_2'),
        );
        backend.turnControllers[1].add(const TextDelta('Second turn reply.'));
        backend.turnControllers[1].add(
          const TurnCompleted(
            promptTokens: 20,
            completionTokens: 6,
            tokensPerSecond: 30.0,
            ttftMs: 10.0,
          ),
        );
        await backend.turnControllers[1].close();
        await Future<void>.delayed(const Duration(milliseconds: 20));

        final finalState = container.read(chatProvider);
        expect(finalState.isStreaming, isFalse);
        final assistantMessages = finalState.messages
            .where((m) => m.role == MessageRole.assistant)
            .toList();
        expect(assistantMessages.length, equals(2));
        expect(
          assistantMessages[0].content,
          equals('First turn partial completed.'),
        );
        expect(assistantMessages[1].content, equals('Second turn reply.'));
      },
    );

    test(
      'explicit stopTurn preserves accumulated partial assistant text with stoppedByUser status',
      () async {
        final backend = _ControlledStreamingBackend();
        final convId = await backend.createConversation('default');
        final notifier = ChatNotifier(backend);
        addTearDown(notifier.dispose);

        await notifier.loadConversation(convId);
        await notifier.sendMessage('Stop me midway', const <AttachmentItem>[]);
        backend.turnControllers[0].add(
          const TurnStarted(turnId: 'turn_stop_1', messageId: 'asst_stop_1'),
        );
        backend.turnControllers[0].add(
          const TextDelta('Preserved partial output before stop'),
        );
        await Future<void>.delayed(Duration.zero);

        await notifier.stopTurn();
        expect(notifier.state.isStreaming, isFalse);
        expect(notifier.state.canContinue, isTrue);
        expect(backend.stoppedTargets, contains('turn_stop_1'));
        final lastMsg = notifier.state.messages.last;
        expect(lastMsg.role, equals(MessageRole.assistant));
        expect(
          lastMsg.content,
          equals('Preserved partial output before stop'),
        );
        expect(
          lastMsg.executionStatus,
          equals(TurnExecutionStatus.stoppedByUser),
        );
      },
    );

    test(
      'loadConversation synchronizes crash-resumed turn snapshot from TurnControlAndHandoffFfiBridge',
      () async {
        final backend = _ControlledStreamingBackend();
        final convId = await backend.createConversation('default');
        addTearDown(() {
          TurnControlAndHandoffFfiBridge.instance.bindRustFfi();
        });
        TurnControlAndHandoffFfiBridge.instance.bindRustFfi(
          TurnControlAndHandoffBindings(
            pauseTurn: (String _) async {},
            getResumedTurnSnapshot: (String c) async {
              if (c == convId) {
                return <String, dynamic>{
                  'conversation_id': convId,
                  'turn_id': 'turn_resumed_99',
                  'completed': false,
                  'event_count': 3,
                  'accumulated_content': 'Resumed stream partial text',
                  'accumulated_reasoning': '',
                };
              }
              return null;
            },
            inspectPausedTool: (String _) async => null,
            stepTurn: (String turn, String? mutatedArgsJson) async {},
            rejectPausedTool: (String turn, String? reason) async {},
            steerTurn: (String conv, String text, dynamic mode) async {},
            cancelToolCall: (String conv, String callId) async {},
            steerRun: (String run, String note) async {},
            grantRunBudget: (String run, BigInt additionalTokens) async {},
            setConversationPinned: (String id, bool pinned) async {},
            exportConversationHandoff: (String id) async => '{}',
            importConversationHandoff: (String capsuleJson) async => convId,
            handleComposerKeyEvent:
                (String keystrokeStr, String? activeTaint) async => '{}',
            dispatchKeyAction: (String actionId) async => '{}',
          ),
        );

        final notifier = ChatNotifier(backend);
        addTearDown(notifier.dispose);

        await notifier.loadConversation(convId);
        expect(notifier.state.isStreaming, isTrue);
        expect(notifier.state.activeTurnId, equals('turn_resumed_99'));
      },
    );
  });
}
