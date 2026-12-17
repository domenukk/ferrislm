import 'dart:async';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _ReadyModelManagerNotifier extends ModelManagerNotifier {
  _ReadyModelManagerNotifier(super.backend, ModelItem readyModel) {
    state = state.copyWith(
      models: <ModelItem>[readyModel],
      activeModelId: readyModel.id,
    );
  }

  @override
  Future<void> refreshCatalogue() async {}
}

void main() {
  const String kConvAlpha = 'conv-web-alpha';
  const String kWakeupQueueId = 'wakeup_amsg_42';
  const String kWakeupPrompt =
      '<peer_agent_message id="amsg_42" sender_model="web-qwen-local">'
      'Scheduled Web follow-up for ALPHA'
      '</peer_agent_message>';

  group('WebGpuWorkerBackendService cross-trajectory wakeup pump', () {
    test(
        'mirrors trajectory_wakeup_enqueued once, emits stream, and dequeues OPFS on consume',
        () async {
      final List<Map<String, dynamic>> sentRequests = <Map<String, dynamic>>[];
      final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
        onRequest: (Map<String, dynamic> req,
            void Function(Map<String, dynamic> response) emit) {
          sentRequests.add(req);
          if (req['type'] == 'chat_store_load') {
            emit(<String, dynamic>{
              'type': 'chat_store_snapshot_ready',
              'request_id': req['request_id'],
              'snapshot': <String, dynamic>{
                'schema_version': 1,
                'session': <String, dynamic>{},
                'conversations': <String, dynamic>{},
              },
            });
          } else if (req['type'] ==
              WebTrajectoryWakeupWireKey.dequeueTurnOp.wireName) {
            emit(<String, dynamic>{
              'type': 'chat_store_queued_turn_ready',
              'request_id': req['request_id'],
              'conversation_id': req['conversation_id'],
              'queued_turn': null,
            });
          }
        },
      );

      final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
        transport: transport,
        enableOpfsChatStore: true,
        storage: <String, Object?>{},
      );
      addTearDown(service.dispose);

      final List<WebTrajectoryWakeupTurn> received =
          <WebTrajectoryWakeupTurn>[];
      final StreamSubscription<WebTrajectoryWakeupTurn> sub =
          service.trajectoryWakeups.listen(received.add);
      addTearDown(sub.cancel);

      final Map<String, dynamic> wakeupPayload = <String, dynamic>{
        WebTrajectoryWakeupWireKey.typeField.wireName:
            WebTrajectoryWakeupWireKey.eventType.wireName,
        WebTrajectoryWakeupWireKey.isLeader.wireName: true,
        WebTrajectoryWakeupWireKey.enqueuedTurns.wireName:
            <Map<String, Object?>>[
          <String, Object?>{
            WebTrajectoryWakeupWireKey.queueId.wireName: kWakeupQueueId,
            WebTrajectoryWakeupWireKey.conversationId.wireName: kConvAlpha,
            WebTrajectoryWakeupWireKey.promptText.wireName: kWakeupPrompt,
            WebTrajectoryWakeupWireKey.queuedAtMs.wireName: 1720000001000,
          },
        ],
      };

      // Emit the wakeup event twice to verify queue deduplication by queueId.
      transport.emitResponse(wakeupPayload);
      transport.emitResponse(wakeupPayload);
      await Future<void>.delayed(Duration.zero);

      expect(received, hasLength(2));
      expect(received.first.conversationId, kConvAlpha);
      expect(received.first.queueId, kWakeupQueueId);
      expect(received.first.promptText, kWakeupPrompt);
      expect(received.first.isLeader, isTrue);

      final TurnQueueController queue = await service.getQueue(kConvAlpha);
      expect(queue.items, hasLength(1));
      expect(queue.items.first.queueId, kWakeupQueueId);
      expect(queue.items.first.promptText, kWakeupPrompt);

      final QueuedMessageItem? removed =
          await service.removeQueuedMessage(kConvAlpha, kWakeupQueueId);
      await Future<void>.delayed(Duration.zero);

      expect(removed, isNotNull);
      expect(removed!.queueId, kWakeupQueueId);
      expect(
        sentRequests.any(
          (Map<String, dynamic> req) =>
              req['type'] ==
                  WebTrajectoryWakeupWireKey.dequeueTurnOp.wireName &&
              req['conversation_id'] == kConvAlpha,
        ),
        isTrue,
        reason:
            'consuming a tracked OPFS wakeup turn must fire chat_store_dequeue_turn',
      );
    });

    test('preserves isLeader=false on follower tab broadcasts', () async {
      final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
        onRequest:
            (Map<String, dynamic> _, void Function(Map<String, dynamic>) __) {},
      );
      final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
        transport: transport,
        enableOpfsChatStore: false,
        storage: <String, Object?>{},
      );
      addTearDown(service.dispose);

      final Completer<WebTrajectoryWakeupTurn> firstEvent =
          Completer<WebTrajectoryWakeupTurn>();
      final StreamSubscription<WebTrajectoryWakeupTurn> sub =
          service.trajectoryWakeups.listen((WebTrajectoryWakeupTurn ev) {
        if (!firstEvent.isCompleted) firstEvent.complete(ev);
      });
      addTearDown(sub.cancel);

      transport.emitResponse(<String, dynamic>{
        WebTrajectoryWakeupWireKey.typeField.wireName:
            WebTrajectoryWakeupWireKey.eventType.wireName,
        WebTrajectoryWakeupWireKey.isLeader.wireName: false,
        WebTrajectoryWakeupWireKey.enqueuedTurns.wireName:
            <Map<String, Object?>>[
          <String, Object?>{
            WebTrajectoryWakeupWireKey.queueId.wireName: kWakeupQueueId,
            WebTrajectoryWakeupWireKey.conversationId.wireName: kConvAlpha,
            WebTrajectoryWakeupWireKey.promptText.wireName: kWakeupPrompt,
            WebTrajectoryWakeupWireKey.queuedAtMs.wireName: 1720000002000,
          },
        ],
      });

      final WebTrajectoryWakeupTurn turn = await firstEvent.future;
      expect(turn.isLeader, isFalse);
      expect(turn.conversationId, kConvAlpha);
    });

    test(
        'ChatNotifier auto-dispatches leader wakeup turn to background conversation without stealing focus',
        () async {
      const String kConvBeta = 'conv-web-beta';
      const String kModelId = 'Qwen/Qwen3.5-0.8B';
      const String kContinuationReply = 'WEB_CONTINUATION_ACK_ALPHA';

      final List<Map<String, dynamic>> sentRequests = <Map<String, dynamic>>[];
      final Completer<void> continuationFinished = Completer<void>();
      final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
        onRequest: (Map<String, dynamic> req,
            void Function(Map<String, dynamic> response) emit) {
          sentRequests.add(req);
          final Object? reqType = req['type'];
          final Object? reqId = req['request_id'];
          if (reqType == 'chat_store_load') {
            emit(<String, dynamic>{
              'type': 'chat_store_snapshot_ready',
              'request_id': reqId,
              'snapshot': <String, dynamic>{
                'schema_version': 1,
                'session': <String, dynamic>{},
                'conversations': <String, dynamic>{},
              },
            });
          } else if (reqType == 'chat_store_upsert' ||
              reqType == 'chat_store_put_session') {
            emit(<String, dynamic>{
              'type': 'chat_store_ack',
              'request_id': reqId,
            });
          } else if (reqType ==
              WebTrajectoryWakeupWireKey.dequeueTurnOp.wireName) {
            emit(<String, dynamic>{
              'type': 'chat_store_queued_turn_ready',
              'request_id': reqId,
              'conversation_id': req['conversation_id'],
              'queued_turn': null,
            });
          } else if (reqType == 'initialize') {
            emit(<String, dynamic>{
              'type': 'init_result',
              'request_id': reqId,
              'success': true,
              'model_name': kModelId,
            });
          } else if (reqType == 'generate') {
            emit(<String, dynamic>{
              'type': 'token_chunk',
              'request_id': reqId,
              'text': kContinuationReply,
              'is_reasoning': false,
            });
            emit(<String, dynamic>{
              'type': 'finish',
              'request_id': reqId,
              'reason': 'stop',
            });
            if (!continuationFinished.isCompleted) {
              continuationFinished.complete();
            }
          }
        },
      );

      final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
        transport: transport,
        enableOpfsChatStore: true,
        defaultModelId: kModelId,
        storage: <String, Object?>{},
      );
      final String alphaId = await service.createConversation('default');
      final String betaId = await service.createConversation('default');

      const ModelItem readyModel = ModelItem(
        id: kModelId,
        name: 'Qwen3.5-0.8B',
        description: 'Local test model',
        sizeBytes: 512 * 1024 * 1024,
        capabilities: ModelModalityCapabilities(
          supportsTools: true,
          supportsThinking: false,
          supportsVision: false,
          supportsAudio: false,
        ),
        architecture: 'qwen3_5',
        quantizationLabel: '4bit',
        contextLengthTokens: 4096,
        status: ModelStatus.ready,
      );

      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          backendServiceProvider.overrideWithValue(service),
          webGpuWorkerBackendServiceProvider.overrideWithValue(service),
          modelManagerProvider.overrideWith(
            (Ref _) => _ReadyModelManagerNotifier(service, readyModel),
          ),
        ],
      );
      addTearDown(() {
        container.dispose();
        service.dispose();
      });

      final ChatNotifier chatNotifier = container.read(chatProvider.notifier);
      await chatNotifier.loadConversation(betaId);
      expect(container.read(chatProvider).conversationId, betaId);
      expect(kConvBeta.isNotEmpty, isTrue);

      transport.emitResponse(<String, dynamic>{
        WebTrajectoryWakeupWireKey.typeField.wireName:
            WebTrajectoryWakeupWireKey.eventType.wireName,
        WebTrajectoryWakeupWireKey.isLeader.wireName: true,
        WebTrajectoryWakeupWireKey.enqueuedTurns.wireName:
            <Map<String, Object?>>[
          <String, Object?>{
            WebTrajectoryWakeupWireKey.queueId.wireName: kWakeupQueueId,
            WebTrajectoryWakeupWireKey.conversationId.wireName: alphaId,
            WebTrajectoryWakeupWireKey.promptText.wireName: kWakeupPrompt,
            WebTrajectoryWakeupWireKey.queuedAtMs.wireName: 1720000003000,
          },
        ],
      });

      await continuationFinished.future.timeout(const Duration(seconds: 5));
      await Future<void>.delayed(const Duration(milliseconds: 50));

      // Focus must remain on Beta while Alpha ran autonomously in the background.
      expect(container.read(chatProvider).conversationId, betaId);
      expect(
        sentRequests.any(
          (Map<String, dynamic> req) =>
              req['type'] ==
                  WebTrajectoryWakeupWireKey.dequeueTurnOp.wireName &&
              req['conversation_id'] == alphaId,
        ),
        isTrue,
      );
      final List<Map<String, String>> alphaHistory =
          service.history[alphaId] ?? const <Map<String, String>>[];
      expect(
        alphaHistory.any(
          (Map<String, String> m) => (m['content'] ?? '')
              .contains('Scheduled Web follow-up for ALPHA'),
        ),
        isTrue,
      );
      expect(
        alphaHistory.any(
          (Map<String, String> m) =>
              (m['content'] ?? '').contains(kContinuationReply),
        ),
        isTrue,
      );
    });

    test(
        'reloading OPFS conversation shard hydrates persisted queued_turns and dequeues on consume',
        () async {
      final List<Map<String, dynamic>> sentRequests = <Map<String, dynamic>>[];
      final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
        onRequest: (Map<String, dynamic> req,
            void Function(Map<String, dynamic> response) emit) {
          sentRequests.add(req);
          final Object? reqType = req['type'];
          final Object? reqId = req['request_id'];
          if (reqType == 'chat_store_load') {
            emit(<String, dynamic>{
              'type': 'chat_store_snapshot_ready',
              'request_id': reqId,
              'snapshot': <String, Object?>{
                'schema_version': 1,
                'session': <String, Object?>{},
                'conversations': <String, Object?>{
                  kConvAlpha: <String, Object?>{
                    'id': kConvAlpha,
                    'title': 'Reloaded Alpha',
                    'created_at_ms': 1720000000000,
                    'updated_at_ms': 1720000001000,
                    'nodes': <Map<String, Object?>>[
                      <String, Object?>{
                        'id': 'u1',
                        'role': 'user',
                        'content': 'Original prompt',
                        'created_at_ms': 1720000000000,
                      },
                    ],
                    'queued_turns': <Map<String, Object?>>[
                      <String, Object?>{
                        'id': kWakeupQueueId,
                        'conversation_id': kConvAlpha,
                        'text': kWakeupPrompt,
                        'queued_at_ms': 1720000004000,
                        'is_steering': false,
                      },
                    ],
                  },
                },
              },
            });
          } else if (reqType == 'chat_store_list') {
            emit(<String, dynamic>{
              'type': 'chat_store_conversations_list',
              'request_id': reqId,
              'session': <String, dynamic>{},
              'conversations': <Map<String, Object?>>[
                <String, Object?>{
                  'id': kConvAlpha,
                  'title': 'Reloaded Alpha',
                  'created_at_ms': 1720000000000,
                  'updated_at_ms': 1720000001000,
                  'message_count': 1,
                },
              ],
            });
          } else if (reqType == 'chat_store_get') {
            emit(<String, dynamic>{
              'type': 'chat_store_conversation_ready',
              'request_id': reqId,
              'conversation': <String, Object?>{
                'id': kConvAlpha,
                'title': 'Reloaded Alpha',
                'created_at_ms': 1720000000000,
                'updated_at_ms': 1720000001000,
                'nodes': <Map<String, Object?>>[
                  <String, Object?>{
                    'id': 'u1',
                    'role': 'user',
                    'content': 'Original prompt',
                    'created_at_ms': 1720000000000,
                  },
                ],
                'queued_turns': <Map<String, Object?>>[
                  <String, Object?>{
                    'id': kWakeupQueueId,
                    'conversation_id': kConvAlpha,
                    'text': kWakeupPrompt,
                    'queued_at_ms': 1720000004000,
                    'is_steering': false,
                  },
                ],
              },
            });
          } else if (reqType ==
              WebTrajectoryWakeupWireKey.dequeueTurnOp.wireName) {
            emit(<String, dynamic>{
              'type': 'chat_store_queued_turn_ready',
              'request_id': reqId,
              'conversation_id': req['conversation_id'],
              'queued_turn': null,
            });
          }
        },
      );

      final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
        transport: transport,
        enableOpfsChatStore: true,
        storage: <String, Object?>{},
      );
      addTearDown(service.dispose);

      await service.getConversation(kConvAlpha);
      final TurnQueueController queue = await service.getQueue(kConvAlpha);
      expect(queue.items, hasLength(1));
      expect(queue.items.first.queueId, kWakeupQueueId);
      expect(queue.items.first.promptText, kWakeupPrompt);

      await service.removeQueuedMessage(kConvAlpha, kWakeupQueueId);
      await Future<void>.delayed(Duration.zero);
      expect(
        sentRequests.any(
          (Map<String, dynamic> req) =>
              req['type'] ==
                  WebTrajectoryWakeupWireKey.dequeueTurnOp.wireName &&
              req['conversation_id'] == kConvAlpha,
        ),
        isTrue,
      );
    });
  });
}
