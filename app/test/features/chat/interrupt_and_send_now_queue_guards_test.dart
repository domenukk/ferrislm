import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/composer_and_card_action_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_conversation_store.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/chat/providers/turn_queue_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/composer/presentation/queue_bottom_sheet.dart';
import 'package:ferrislm_app/src/features/composer/presentation/queue_pill_bar.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

import '../../helpers/mock_backend_service.dart';

const String _kGuardTestModelId = 'mlx-community/Qwen3.5-0.8B-MLX-4bit';

class _ReadyGuardModelManager extends ModelManagerNotifier {
  _ReadyGuardModelManager(super.backend) {
    state = const ModelManagerState(
      models: <ModelItem>[
        ModelItem(
          id: _kGuardTestModelId,
          name: 'Test Ready Model',
          description: 'Ready model for interruptAndSendNow queue guard tests',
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
      activeModelId: _kGuardTestModelId,
    );
  }

  @override
  Future<void> refreshCatalogue() async {}
}

class _ControlledTurnBackend extends MockBackendService {
  final List<StreamController<TurnEvent>> controllers =
      <StreamController<TurnEvent>>[];
  final List<String> stoppedTargets = <String>[];
  final List<({String convId, String text, List<AttachmentRef> attachments})>
      sentTurns =
      <({String convId, String text, List<AttachmentRef> attachments})>[];
  Future<void> Function(String target)? onStop;
  bool throwOnNextSend = false;

  _ControlledTurnBackend({this.onStop})
      : super(
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
        );

  @override
  Stream<TurnEvent> send(String convId, UserInput input) {
    if (throwOnNextSend) {
      throwOnNextSend = false;
      throw StateError('Simulated dispatch failure');
    }
    sentTurns.add(
      (convId: convId, text: input.text, attachments: input.attachments),
    );
    final StreamController<TurnEvent> ctrl = StreamController<TurnEvent>();
    controllers.add(ctrl);
    return ctrl.stream;
  }

  @override
  Future<void> stop(String turnId) async {
    stoppedTargets.add(turnId);
    if (onStop != null) {
      await onStop!(turnId);
    }
  }
}

void main() {
  group('TurnQueueNotifier.interruptAndSendNow race & UI guards', () {
    test(
      'preserves remaining queued items, guards double-tap, ignores unknown queueId, and recovers from pausedOnError',
      () async {
        final _ControlledTurnBackend backend = _ControlledTurnBackend();
        final String conv = await backend.createConversation('default');
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            modelManagerProvider.overrideWith(
              (Ref ref) => _ReadyGuardModelManager(backend),
            ),
          ],
        );
        addTearDown(() async {
          for (final StreamController<TurnEvent> c in backend.controllers) {
            if (!c.isClosed) await c.close();
          }
          container.dispose();
        });

        final ChatNotifier chat = container.read(chatProvider.notifier);
        final TurnQueueNotifier queue =
            container.read(turnQueueProvider.notifier);
        await chat.loadConversation(conv);

        await chat.sendMessage('Turn 1', const <AttachmentItem>[]);
        backend.controllers[0].add(
          const TurnStarted(turnId: 'backend_turn_1', messageId: 'asst_1'),
        );
        backend.controllers[0].add(const TextDelta('Turn 1 partial'));
        await Future<void>.delayed(Duration.zero);

        await queue.enqueuePrompt('Queued 1');
        await queue.enqueuePrompt('Queued 2');
        await queue.enqueuePrompt('Queued 3');
        queue.onTurnFailed(targetConvId: conv);
        expect(
            container.read(turnQueueProvider).state, QueueState.pausedOnError);

        final List<QueuedMessageItem> initialItems =
            container.read(turnQueueProvider).items;
        // Unknown queueId must be a strict no-op (never hijack Queued 1).
        await queue.interruptAndSendNow('non_existent_id');
        expect(container.read(turnQueueProvider).items, hasLength(3));
        expect(backend.sentTurns, hasLength(1));

        // Concurrent double-tap on Queued 1 must only interrupt & send Queued 1 once.
        await Future.wait<void>(<Future<void>>[
          queue.interruptAndSendNow(initialItems[0].queueId),
          queue.interruptAndSendNow(initialItems[0].queueId),
        ]);
        await Future<void>.delayed(const Duration(milliseconds: 10));

        expect(backend.stoppedTargets, <String>['backend_turn_1']);
        expect(
          backend.sentTurns.map((t) => t.text).toList(),
          <String>['Turn 1', 'Queued 1'],
        );
        expect(
          container
              .read(turnQueueProvider)
              .items
              .map((QueuedMessageItem i) => i.promptText)
              .toList(),
          <String>['Queued 2', 'Queued 3'],
        );
        expect(container.read(turnQueueProvider).state, QueueState.active);

        // Delayed TurnFailed from Turn 1 must NOT fail Turn 2.
        backend.controllers[0].add(const TurnFailed('late cancel error'));
        await backend.controllers[0].close();
        await Future<void>.delayed(Duration.zero);
        expect(container.read(chatProvider).isStreaming, isTrue);
        expect(container.read(chatProvider).errorMessage, isNull);

        // Completing Turn 2 auto-drains Queued 2.
        backend.controllers[1].add(
          const TurnStarted(turnId: 'backend_turn_2', messageId: 'asst_2'),
        );
        backend.controllers[1].add(const TextDelta('Answer 1'));
        backend.controllers[1].add(
          const TurnCompleted(
            promptTokens: 5,
            completionTokens: 2,
            tokensPerSecond: 20,
            ttftMs: 5,
          ),
        );
        await backend.controllers[1].close();
        await Future<void>.delayed(const Duration(milliseconds: 20));

        expect(
          backend.sentTurns.map((t) => t.text).toList(),
          <String>['Turn 1', 'Queued 1', 'Queued 2'],
        );
        expect(
          container
              .read(turnQueueProvider)
              .items
              .map((QueuedMessageItem i) => i.promptText)
              .toList(),
          <String>['Queued 3'],
        );
      },
    );

    test(
      'interruptAndSendNow on idle conversation does not call global stopActiveTurn across unrelated conversations',
      () async {
        final _ControlledTurnBackend backend = _ControlledTurnBackend();
        final String convA = await backend.createConversation('default');
        final String convB = await backend.createConversation('default');
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            modelManagerProvider.overrideWith(
              (Ref ref) => _ReadyGuardModelManager(backend),
            ),
          ],
        );
        addTearDown(() async {
          for (final StreamController<TurnEvent> c in backend.controllers) {
            if (!c.isClosed) await c.close();
          }
          container.dispose();
        });

        final ChatNotifier chat = container.read(chatProvider.notifier);
        final TurnQueueNotifier queue =
            container.read(turnQueueProvider.notifier);

        // Background convB is streaming.
        await chat.loadConversation(convB);
        await chat.sendMessage('Background work', const <AttachmentItem>[]);
        backend.controllers[0].add(
          const TurnStarted(turnId: 'bg_turn', messageId: 'bg_msg'),
        );
        await Future<void>.delayed(Duration.zero);

        // Switch to idle convA which has a queued item.
        await chat.loadConversation(convA);
        await queue.loadQueue(convA);
        await queue.enqueuePrompt('Idle conv prompt', targetConvId: convA);
        final String qId = queue.queueStateFor(convA).items.single.queueId;

        await queue.interruptAndSendNow(qId);
        await Future<void>.delayed(const Duration(milliseconds: 10));

        expect(
          backend.stoppedTargets,
          isEmpty,
          reason: 'Idle conversation must not call global stopActiveTurn()',
        );
        expect(backend.sentTurns.last.convId, convA);
        expect(backend.sentTurns.last.text, 'Idle conv prompt');
      },
    );

    test(
      'pre-TurnStarted stopTurn passes convId instead of synthetic Dart placeholder turnId',
      () async {
        final _ControlledTurnBackend backend = _ControlledTurnBackend();
        final String conv = await backend.createConversation('default');
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            modelManagerProvider.overrideWith(
              (Ref ref) => _ReadyGuardModelManager(backend),
            ),
          ],
        );
        addTearDown(() async {
          for (final StreamController<TurnEvent> c in backend.controllers) {
            if (!c.isClosed) await c.close();
          }
          container.dispose();
        });

        final ChatNotifier chat = container.read(chatProvider.notifier);
        final TurnQueueNotifier queue =
            container.read(turnQueueProvider.notifier);
        await chat.loadConversation(conv);

        await chat.sendMessage('Pending Turn 1', const <AttachmentItem>[]);
        await queue.enqueuePrompt('Fast Turn 2');
        final String qId =
            container.read(turnQueueProvider).items.single.queueId;

        await queue.interruptAndSendNow(qId);
        expect(
          backend.stoppedTargets,
          <String>[conv],
          reason:
              'Before TurnStarted supplies a backend turnId, stop() must target convId rather than Dart synthetic turn_<micros>_<seq>',
        );
      },
    );

    test(
      'natural Turn 1 completion during interruptAndSendNow does not auto-drain and kill Queued 2',
      () async {
        final Completer<void> stopCompleter = Completer<void>();
        late final _ControlledTurnBackend backend;
        backend = _ControlledTurnBackend(
          onStop: (String _) => stopCompleter.future,
        );
        final String conv = await backend.createConversation('default');
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            modelManagerProvider.overrideWith(
              (Ref ref) => _ReadyGuardModelManager(backend),
            ),
          ],
        );
        addTearDown(() async {
          if (!stopCompleter.isCompleted) stopCompleter.complete();
          for (final StreamController<TurnEvent> c in backend.controllers) {
            if (!c.isClosed) await c.close();
          }
          container.dispose();
        });

        final ChatNotifier chat = container.read(chatProvider.notifier);
        final TurnQueueNotifier queue =
            container.read(turnQueueProvider.notifier);
        await chat.loadConversation(conv);

        await chat.sendMessage('Turn 1', const <AttachmentItem>[]);
        backend.controllers[0].add(
          const TurnStarted(turnId: 't1', messageId: 'm1'),
        );
        await Future<void>.delayed(Duration.zero);

        await queue.enqueuePrompt('Queued 1');
        await queue.enqueuePrompt('Queued 2');
        final String q1Id =
            container.read(turnQueueProvider).items.first.queueId;

        final Future<void> interruptFuture = queue.interruptAndSendNow(q1Id);
        await Future<void>.delayed(Duration.zero);
        final QueuedMessageItem? stolen =
            await queue.dequeueNextActiveItem(targetConvId: conv);
        expect(stolen, isNull);

        stopCompleter.complete();
        await interruptFuture;

        expect(
          backend.sentTurns.map((t) => t.text).toList(),
          <String>['Turn 1', 'Queued 1'],
        );
        expect(
          container
              .read(turnQueueProvider)
              .items
              .map((QueuedMessageItem i) => i.promptText)
              .toList(),
          <String>['Queued 2'],
        );
      },
    );

    test(
      'preserves queued attachments when fast-tracking via interruptAndSendNow',
      () async {
        final _ControlledTurnBackend backend = _ControlledTurnBackend();
        final String conv = await backend.createConversation('default');
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            modelManagerProvider.overrideWith(
              (Ref ref) => _ReadyGuardModelManager(backend),
            ),
          ],
        );
        addTearDown(() async {
          for (final StreamController<TurnEvent> c in backend.controllers) {
            if (!c.isClosed) await c.close();
          }
          container.dispose();
        });

        final ChatNotifier chat = container.read(chatProvider.notifier);
        final TurnQueueNotifier queue =
            container.read(turnQueueProvider.notifier);
        await chat.loadConversation(conv);

        await chat.sendMessage('Turn 1', const <AttachmentItem>[]);
        backend.controllers[0].add(
          const TurnStarted(turnId: 't_att_1', messageId: 'm_att_1'),
        );
        await Future<void>.delayed(Duration.zero);

        const AttachmentItem attachment = AttachmentItem(
          id: 'att_spec_1',
          name: 'spec.txt',
          mimeType: 'text/plain',
          sizeBytes: 42,
          contentHash: 'sha256_spec_1',
        );
        await queue.enqueuePrompt(
          'Inspect attached file',
          attachmentIds: <String>[attachment.id],
          attachments: <AttachmentItem>[attachment],
        );
        final String qId =
            container.read(turnQueueProvider).items.single.queueId;

        await queue.interruptAndSendNow(qId);

        expect(backend.sentTurns, hasLength(2));
        expect(backend.sentTurns.last.text, 'Inspect attached file');
        expect(backend.sentTurns.last.attachments, hasLength(1));
        expect(backend.sentTurns.last.attachments.single.name, 'spec.txt');
      },
    );

    test(
      'restores queued item at front when send throws synchronously during interruptAndSendNow',
      () async {
        final _ControlledTurnBackend backend = _ControlledTurnBackend();
        final String conv = await backend.createConversation('default');
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            modelManagerProvider.overrideWith(
              (Ref ref) => _ReadyGuardModelManager(backend),
            ),
          ],
        );
        addTearDown(() async {
          for (final StreamController<TurnEvent> c in backend.controllers) {
            if (!c.isClosed) await c.close();
          }
          container.dispose();
        });

        final ChatNotifier chat = container.read(chatProvider.notifier);
        final TurnQueueNotifier queue =
            container.read(turnQueueProvider.notifier);
        await chat.loadConversation(conv);

        await chat.sendMessage('Turn 1', const <AttachmentItem>[]);
        backend.controllers[0].add(
          const TurnStarted(turnId: 't_err_1', messageId: 'm_err_1'),
        );
        await Future<void>.delayed(Duration.zero);

        await queue.enqueuePrompt('Must not be lost');
        await queue.enqueuePrompt('Second queued');
        final String firstId =
            container.read(turnQueueProvider).items.first.queueId;

        backend.throwOnNextSend = true;
        await expectLater(
          queue.interruptAndSendNow(firstId),
          throwsA(isA<StateError>()),
        );
        expect(
          container
              .read(turnQueueProvider)
              .items
              .map((QueuedMessageItem i) => i.promptText)
              .toList(),
          <String>['Must not be lost', 'Second queued'],
        );
      },
    );

    testWidgets(
      'QueueBottomSheet and QueuePillBar fast-track buttons interrupt and send cleanly without ref-after-dispose error',
      (WidgetTester tester) async {
        final _ControlledTurnBackend backend = _ControlledTurnBackend();
        final String conv = await backend.createConversation('default');
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            modelManagerProvider.overrideWith(
              (Ref ref) => _ReadyGuardModelManager(backend),
            ),
          ],
        );
        addTearDown(() async {
          for (final StreamController<TurnEvent> c in backend.controllers) {
            if (!c.isClosed) await c.close();
          }
          container.dispose();
        });

        final ChatNotifier chat = container.read(chatProvider.notifier);
        final TurnQueueNotifier queue =
            container.read(turnQueueProvider.notifier);
        await chat.loadConversation(conv);
        await chat.sendMessage('Streaming 1', const <AttachmentItem>[]);
        backend.controllers[0].add(
          const TurnStarted(turnId: 'bt1', messageId: 'bm1'),
        );
        await queue.enqueuePrompt('Sheet fast-track item');
        final String qId =
            container.read(turnQueueProvider).items.single.queueId;

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: QueuePillBar()),
            ),
          ),
        );
        await tester.pump();

        await tester.tap(
          find.byKey(
            const Key(
              ComposerAndCardActionConstants.queuePillExpandSheetButtonKey,
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byType(QueueBottomSheet), findsOneWidget);

        await tester.tap(
          find.byKey(
            Key(
              '${ComposerAndCardActionConstants.queueItemFastTrackButtonKeyPrefix}$qId',
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(backend.stoppedTargets, <String>['bt1']);
        expect(
          backend.sentTurns.map((t) => t.text).toList(),
          <String>['Streaming 1', 'Sheet fast-track item'],
        );
        expect(container.read(turnQueueProvider).items, isEmpty);
      },
    );

    test(
      'WebGpuWorkerConversationStore uses >=60s cold-start RPC timeout and handles background write timeout without uncaught zone error',
      () async {
        expect(
          WebGpuWorkerConversationStore.defaultRpcTimeout,
          greaterThanOrEqualTo(const Duration(seconds: 60)),
        );
        final List<String> warnings = <String>[];
        final List<Object> uncaughtErrors = <Object>[];
        final InMemoryWorkerRpcTransport silentTransport =
            InMemoryWorkerRpcTransport();
        final WebGpuWorkerConversationStore store =
            WebGpuWorkerConversationStore(
          <String, Object?>{},
          workerTransport: silentTransport,
          rpcTimeout: const Duration(milliseconds: 25),
          onMigrationWarning: warnings.add,
        );
        addTearDown(() {
          store.dispose();
          silentTransport.dispose();
        });

        await runZonedGuarded<Future<void>>(
          () async {
            store.recordUserTurn(
              convId: 'conv_timeout_guard',
              promptText: 'Cold-start prompt',
              userMsgId: 'msg_u1',
              targetModel: _kGuardTestModelId,
            );
            await store.flushPendingWrites();
          },
          (Object err, StackTrace _) => uncaughtErrors.add(err),
        );

        expect(uncaughtErrors, isEmpty);
        expect(store.lastPersistError, isA<TimeoutException>());
        expect(
          warnings.any((String w) => w.contains('OpfsChatStore write failed')),
          isTrue,
        );
      },
    );

    test(
      'WebGpuWorkerConversationStore skips queued background write if disposed mid-hydration',
      () async {
        final Completer<void> hydrateGate = Completer<void>();
        final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
          onRequest: (Map<String, dynamic> req, emit) async {
            if (req['type'] != 'chat_store_load') return;
            await hydrateGate.future;
            emit(<String, dynamic>{
              'type': 'chat_store_snapshot_ready',
              'request_id': req['request_id'],
              'snapshot': <String, Object?>{
                'schema_version': 1,
                'conversations': <String, Object?>{},
              },
            });
          },
        );
        final WebGpuWorkerConversationStore store =
            WebGpuWorkerConversationStore(
          <String, Object?>{},
          workerTransport: transport,
          rpcTimeout: const Duration(seconds: 2),
        );
        addTearDown(transport.dispose);
        store.recordUserTurn(
          convId: 'conv_disposed_mid_hydrate',
          promptText: 'Should not upsert after dispose',
          userMsgId: 'msg_disp_1',
          targetModel: _kGuardTestModelId,
        );
        await Future<void>.delayed(Duration.zero);
        store.dispose();
        hydrateGate.complete();
        await store.flushPendingWrites();
        expect(
          transport.sentRequests.where(
              (Map<String, dynamic> r) => r['type'] == 'chat_store_upsert'),
          isEmpty,
        );
      },
    );
  });
}
