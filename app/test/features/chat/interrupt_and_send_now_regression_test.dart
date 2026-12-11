import 'dart:async';
import 'dart:convert';

import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/network/http_transport.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/chat/providers/turn_queue_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

import '../../helpers/mock_backend_service.dart';

const String kTestModelId = 'mlx-community/Qwen3.5-0.8B-MLX-4bit';
const String kTestRemoteUrl = 'http://serve.test:8080';
const String kTestRemoteToken = 'test-token';
const String kTestCloudModelId = 'cloud:openai/gpt-test';

class _ReadyModelManager extends ModelManagerNotifier {
  _ReadyModelManager(super.backend, {String modelId = kTestModelId}) {
    state = ModelManagerState(
      models: <ModelItem>[
        ModelItem(
          id: modelId,
          name: 'Test Ready Model',
          description: 'Ready model for interruptAndSendNow tests',
          sizeBytes: 1024,
          capabilities: const ModelModalityCapabilities(
            supportsVision: false,
            supportsAudio: false,
            supportsThinking: true,
            supportsTools: true,
          ),
          status: ModelStatus.ready,
          installState: ModelInstallState.ready,
        ),
      ],
      activeModelId: modelId,
    );
  }

  @override
  Future<void> refreshCatalogue() async {}
}

class _DelayedStopDelegateBackend extends MockBackendService {
  final List<String> stoppedTurns = <String>[];

  _DelayedStopDelegateBackend()
      : super(
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
        );

  @override
  Future<void> stop(String turn) async {
    stoppedTurns.add(turn);
    // Simulate yielding across an async network call (e.g. control POST).
    await Future<void>.delayed(const Duration(milliseconds: 10));
  }
}

class _ScriptedSseTransport implements HttpTransport {
  final List<StreamController<String>> sseControllers =
      <StreamController<String>>[];
  final List<String> sseBodies = <String>[];
  final List<Uri> postUris = <Uri>[];

  @override
  Future<HttpResponseData> get(Uri uri, {Map<String, String>? headers}) async =>
      const HttpResponseData(statusCode: 404, body: '{"error":"not found"}');

  @override
  Future<HttpResponseData> post(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async {
    postUris.add(uri);
    await Future<void>.delayed(const Duration(milliseconds: 5));
    return const HttpResponseData(statusCode: 200, body: '{"status":"ok"}');
  }

  @override
  Future<HttpResponseData> put(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async =>
      const HttpResponseData(statusCode: 200, body: '{}');

  @override
  Stream<String> streamSse(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) {
    sseBodies.add(body ?? '');
    final StreamController<String> ctrl = StreamController<String>();
    sseControllers.add(ctrl);
    return ctrl.stream;
  }
}

String _sseDeltaLine(String content) => 'data: ${jsonEncode(<String, Object?>{
          'choices': <Map<String, Object?>>[
            <String, Object?>{
              'delta': <String, Object?>{'content': content},
            },
          ],
        })}';

void main() {
  group('WebGpuWorkerBackendService interruptAndSendNow', () {
    test(
      'sends worker abort for local WebGPU turn even when cloudTurnDelegate is attached and does not hit delegate stop',
      () async {
        final List<int> generateReqIds = <int>[];
        late final InMemoryWorkerRpcTransport transport;
        transport = InMemoryWorkerRpcTransport(
          onRequest: (Map<String, dynamic> req, emit) {
            final String type = req['type'] as String? ?? '';
            if (type == 'initialize') {
              emit(<String, dynamic>{'type': 'init_result', 'success': true});
            } else if (type == 'generate') {
              final int reqId = (req['request_id'] as num).toInt();
              generateReqIds.add(reqId);
              if (generateReqIds.length == 1) {
                scheduleMicrotask(() {
                  emit(<String, dynamic>{
                    'type': 'token_chunk',
                    'request_id': reqId,
                    'text': 'Partial essay opening',
                    'is_reasoning': false,
                  });
                });
              } else {
                scheduleMicrotask(() {
                  emit(<String, dynamic>{
                    'type': 'token_chunk',
                    'request_id': reqId,
                    'text': '4',
                    'is_reasoning': false,
                  });
                  emit(<String, dynamic>{
                    'type': 'finish',
                    'request_id': reqId,
                    'reason': 'stop',
                  });
                });
              }
            } else if (type == 'abort') {
              final int reqId = (req['request_id'] as num).toInt();
              scheduleMicrotask(() {
                emit(<String, dynamic>{
                  'type': 'finish',
                  'request_id': reqId,
                  'reason': 'abort',
                });
              });
            }
          },
        );
        final _DelayedStopDelegateBackend cloudDelegate =
            _DelayedStopDelegateBackend();
        final WebGpuWorkerBackendService backend = WebGpuWorkerBackendService(
          transport: transport,
          storage: <String, Object?>{},
          defaultModelId: kTestModelId,
          enableOpfsChatStore: false,
        )..cloudTurnDelegate = cloudDelegate;
        addTearDown(() {
          backend.dispose();
          transport.dispose();
        });

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            modelManagerProvider.overrideWith(
              (Ref ref) => _ReadyModelManager(backend),
            ),
          ],
        );
        addTearDown(container.dispose);

        final ChatNotifier chat = container.read(chatProvider.notifier);
        final TurnQueueNotifier queue =
            container.read(turnQueueProvider.notifier);

        await chat.sendMessage(
          'Write a long essay',
          const <AttachmentItem>[],
        );
        await Future<void>.delayed(const Duration(milliseconds: 20));
        expect(container.read(chatProvider).isStreaming, isTrue);
        expect(generateReqIds, hasLength(1));
        final int turn1ReqId = generateReqIds.first;

        await queue.enqueuePrompt('What is 2 + 2?');
        final String queueId =
            container.read(turnQueueProvider).items.single.queueId;

        await queue.interruptAndSendNow(queueId);
        await Future<void>.delayed(const Duration(milliseconds: 40));

        expect(
          cloudDelegate.stoppedTurns,
          isEmpty,
          reason: 'Local WebGPU stop must not dispatch remote cancel POST',
        );
        final int abortIdx = transport.sentRequests.indexWhere(
          (Map<String, dynamic> r) =>
              r['type'] == 'abort' && r['request_id'] == turn1ReqId,
        );
        final int gen2Idx = transport.sentRequests.indexWhere(
          (Map<String, dynamic> r) =>
              r['type'] == 'generate' && r['request_id'] == generateReqIds.last,
        );
        expect(
          abortIdx,
          greaterThanOrEqualTo(0),
          reason: 'Worker must receive abort for Turn 1 ($turn1ReqId)',
        );
        expect(generateReqIds, hasLength(2));
        expect(
          abortIdx,
          lessThan(gen2Idx),
          reason: 'Turn 1 abort must be sent before Turn 2 generate',
        );

        final ChatState finalChat = container.read(chatProvider);
        expect(finalChat.isStreaming, isFalse);
        expect(finalChat.errorMessage, isNull);
        expect(container.read(turnQueueProvider).items, isEmpty);
        final List<ChatMessage> assistants = finalChat.messages
            .where((ChatMessage m) => m.role == MessageRole.assistant)
            .toList();
        expect(assistants, hasLength(2));
        expect(
            assistants[0].executionStatus, TurnExecutionStatus.stoppedByUser);
        expect(assistants[1].executionStatus, TurnExecutionStatus.completed);
        expect(assistants[1].content, '4');

        // Turn 1's partial reply must be persisted as stoppedByUser and included in history.
        final String convId = finalChat.conversationId!;
        final List<TrajectoryMessage> traj =
            backend.trajectoryByConversation[convId]!;
        final TrajectoryMessage stoppedNode =
            traj.firstWhere((TrajectoryMessage n) => n.role == Role.assistant);
        expect(stoppedNode.executionStatus, TurnExecutionStatus.stoppedByUser);
        final Map<String, dynamic> gen2Req = transport.sentRequests[gen2Idx];
        final List<dynamic> gen2Messages = gen2Req['messages'] as List<dynamic>;
        expect(
          gen2Messages.any(
            (dynamic m) =>
                m is Map &&
                m['role'] == 'Assistant' &&
                jsonEncode(m['content']).contains('Partial essay opening'),
          ),
          isTrue,
          reason: 'Turn 2 worker history should preserve Turn 1 partial output',
        );
      },
    );

    test(
      'interrupts local WebGPU turn before TurnStarted arrives and before activeTurnId updates',
      () async {
        final Completer<void> initGate = Completer<void>();
        final List<int> genReqIds = <int>[];
        late final InMemoryWorkerRpcTransport transport;
        transport = InMemoryWorkerRpcTransport(
          onRequest: (Map<String, dynamic> req, emit) async {
            final String type = req['type'] as String? ?? '';
            if (type == 'initialize') {
              await initGate.future;
              emit(<String, dynamic>{'type': 'init_result', 'success': true});
            } else if (type == 'generate') {
              final int reqId = (req['request_id'] as num).toInt();
              genReqIds.add(reqId);
              scheduleMicrotask(() {
                emit(<String, dynamic>{
                  'type': 'token_chunk',
                  'request_id': reqId,
                  'text': 'Second wins',
                  'is_reasoning': false,
                });
                emit(<String, dynamic>{
                  'type': 'finish',
                  'request_id': reqId,
                  'reason': 'stop',
                });
              });
            }
          },
        );
        final WebGpuWorkerBackendService backend = WebGpuWorkerBackendService(
          transport: transport,
          storage: <String, Object?>{},
          defaultModelId: kTestModelId,
          enableOpfsChatStore: false,
        )..cloudTurnDelegate = _DelayedStopDelegateBackend();
        addTearDown(() {
          if (!initGate.isCompleted) initGate.complete();
          backend.dispose();
          transport.dispose();
        });

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            modelManagerProvider.overrideWith(
              (Ref ref) => _ReadyModelManager(backend),
            ),
          ],
        );
        addTearDown(container.dispose);

        final ChatNotifier chat = container.read(chatProvider.notifier);
        final TurnQueueNotifier queue =
            container.read(turnQueueProvider.notifier);

        await chat
            .sendMessage('Turn 1 blocked in init', const <AttachmentItem>[]);
        await queue.enqueuePrompt('Turn 2 urgent');
        final String queueId =
            container.read(turnQueueProvider).items.single.queueId;

        final Future<void> interruptFuture = queue.interruptAndSendNow(queueId);
        initGate.complete();
        await interruptFuture;
        await Future<void>.delayed(const Duration(milliseconds: 40));

        expect(
          transport.sentRequests
              .any((Map<String, dynamic> r) => r['type'] == 'abort'),
          isTrue,
        );
        final ChatState state = container.read(chatProvider);
        expect(state.isStreaming, isFalse);
        expect(state.errorMessage, isNull);
        expect(
            state.messages.last.executionStatus, TurnExecutionStatus.completed);
        expect(state.messages.last.content, 'Second wins');
      },
    );

    test(
      'WebGpuWorkerBackendService.interruptAndSendNow fails cleanly when queueId is missing',
      () async {
        final InMemoryWorkerRpcTransport transport =
            InMemoryWorkerRpcTransport();
        final WebGpuWorkerBackendService backend = WebGpuWorkerBackendService(
          transport: transport,
          storage: <String, Object?>{},
          defaultModelId: kTestModelId,
          enableOpfsChatStore: false,
        );
        addTearDown(() {
          backend.dispose();
          transport.dispose();
        });
        final String conv = await backend.createConversation('default');
        final List<TurnEvent> events =
            await backend.interruptAndSendNow(conv, 'missing_q').toList();

        expect(events, hasLength(1));
        expect(
          events.single,
          isA<TurnFailed>().having(
            (TurnFailed e) => e.message,
            'message',
            TurnFailureMessages.queuedMessageMissing,
          ),
        );
        expect(
          transport.sentRequests
              .where((Map<String, dynamic> r) => r['type'] == 'generate'),
          isEmpty,
        );
      },
    );
  });

  group('RemoteBackendService interruptAndSendNow', () {
    test(
      'stop(conv) or stopActiveTurn() immediately before send(conv) does not poison Turn 2 into empty failure',
      () async {
        final _ScriptedSseTransport http = _ScriptedSseTransport();
        final RemoteBackendService remote = RemoteBackendService(
          baseUrl: kTestRemoteUrl,
          bearerToken: kTestRemoteToken,
          transport: http,
          defaultModel: 'remote-model',
        );
        final String conv = await remote.createConversation('default');

        // Start Turn 1 (holds SSE open with zero tokens emitted yet).
        final List<TurnEvent> turn1Events = <TurnEvent>[];
        final StreamSubscription<TurnEvent> sub1 = remote
            .send(
              conv,
              const UserInput(
                text: 'First prompt',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                inputProvenance: InputProvenance.typed,
              ),
            )
            .listen(turn1Events.add);
        await Future<void>.delayed(const Duration(milliseconds: 10));

        // Stop by conversation ID (same as stopActiveTurn() or pre-TurnStarted stop)
        // and immediately start Turn 2 without waiting for Turn 1 teardown.
        await remote.stop(conv);
        unawaited(sub1.cancel());

        final Future<List<TurnEvent>> turn2Future = remote
            .send(
              conv,
              const UserInput(
                text: 'Second prompt',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                inputProvenance: InputProvenance.typed,
              ),
            )
            .toList();
        await Future<void>.delayed(const Duration(milliseconds: 15));

        expect(
          http.sseControllers,
          hasLength(2),
          reason:
              'Turn 2 must open its own SSE request instead of exiting immediately on stale _stoppedTurns[conv]',
        );
        http.sseControllers[1].add(_sseDeltaLine('Hello from turn 2'));
        http.sseControllers[1].add('data: [DONE]');
        await http.sseControllers[1].close();
        if (!http.sseControllers[0].isClosed) {
          await http.sseControllers[0].close();
        }

        final List<TurnEvent> turn2Events = await turn2Future;
        expect(turn2Events.whereType<TurnFailed>(), isEmpty);
        expect(
          turn2Events
              .whereType<TextDelta>()
              .map((TextDelta d) => d.text)
              .join(),
          'Hello from turn 2',
        );
        expect(turn2Events.whereType<TurnCompleted>(), hasLength(1));

        // Verify Turn 1's rollback did NOT wipe Turn 2 from conversation trajectory.
        final TrajectoryPage page =
            await remote.loadMessagesPage(conv, limit: 10);
        expect(
          page.messages.any(
            (TrajectoryMessage m) =>
                m.role == Role.user &&
                m.content.any(
                  (ContentPart p) =>
                      p is ContentPart_Text && p.field0 == 'Second prompt',
                ),
          ),
          isTrue,
        );
      },
    );

    test(
      'synchronous OpenAI-dialect stop(conv) immediately before send(conv) clears stale _stoppedTurns[conv]',
      () async {
        final _ScriptedSseTransport http = _ScriptedSseTransport();
        final RemoteBackendService remote = RemoteBackendService(
          baseUrl: 'https://api.openai.com/v1',
          bearerToken: kTestRemoteToken,
          providerWire: 'openai',
          transport: http,
          defaultModel: 'gpt-test',
        );
        final String conv = await remote.createConversation('default');
        final StreamSubscription<TurnEvent> sub1 = remote
            .send(
              conv,
              const UserInput(
                text: 'First OpenAI prompt',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                inputProvenance: InputProvenance.typed,
              ),
            )
            .listen((_) {});
        await Future<void>.delayed(Duration.zero);

        // OpenAI dialect stop(conv) completes synchronously before Turn 1's finally runs.
        await remote.stop(conv);
        unawaited(sub1.cancel());

        final Future<List<TurnEvent>> turn2Future = remote
            .send(
              conv,
              const UserInput(
                text: 'Second OpenAI prompt',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                inputProvenance: InputProvenance.typed,
              ),
            )
            .toList();
        await Future<void>.delayed(const Duration(milliseconds: 10));

        expect(http.sseControllers, hasLength(2));
        http.sseControllers[1].add(_sseDeltaLine('OpenAI turn 2 ok'));
        http.sseControllers[1].add('data: [DONE]');
        await http.sseControllers[1].close();
        if (!http.sseControllers[0].isClosed) {
          await http.sseControllers[0].close();
        }

        final List<TurnEvent> turn2Events = await turn2Future;
        expect(turn2Events.whereType<TurnFailed>(), isEmpty);
        expect(
          turn2Events
              .whereType<TextDelta>()
              .map((TextDelta d) => d.text)
              .join(),
          'OpenAI turn 2 ok',
        );
        expect(turn2Events.whereType<TurnCompleted>(), hasLength(1));
      },
    );

    test(
      'WebGpuWorkerCloudDelegateCoordinator Turn 1 zero-token stop does not truncate Turn 2 user node',
      () async {
        final _ScriptedSseTransport http = _ScriptedSseTransport();
        final RemoteBackendService remote = RemoteBackendService(
          baseUrl: kTestRemoteUrl,
          bearerToken: kTestRemoteToken,
          transport: http,
          defaultModel: 'remote-model',
          cloudModelCredentialResolver: (String _) async => (
            endpointUrl: 'https://api.openai.com/v1',
            apiKey: 'sk-test',
            providerWire: 'openai',
          ),
        );
        final InMemoryWorkerRpcTransport workerTransport =
            InMemoryWorkerRpcTransport();
        final WebGpuWorkerBackendService backend = WebGpuWorkerBackendService(
          transport: workerTransport,
          storage: <String, Object?>{},
          defaultModelId: kTestCloudModelId,
          enableOpfsChatStore: false,
        )..cloudTurnDelegate = remote;
        addTearDown(() {
          backend.dispose();
          workerTransport.dispose();
        });

        final String conv = await backend.createConversation('default');
        final StreamSubscription<TurnEvent> sub1 = backend
            .send(
              conv,
              const UserInput(
                text: 'Cloud turn 1',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                modelOverride: kTestCloudModelId,
                inputProvenance: InputProvenance.typed,
              ),
            )
            .listen((_) {});
        await Future<void>.delayed(const Duration(milliseconds: 10));

        await backend.stop(conv);
        unawaited(sub1.cancel());

        final Future<List<TurnEvent>> turn2Future = backend
            .send(
              conv,
              const UserInput(
                text: 'Cloud turn 2',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                modelOverride: kTestCloudModelId,
                inputProvenance: InputProvenance.typed,
              ),
            )
            .toList();
        await Future<void>.delayed(const Duration(milliseconds: 15));
        expect(http.sseControllers, hasLength(2));
        http.sseControllers[1].add(_sseDeltaLine('Cloud reply 2'));
        http.sseControllers[1].add('data: [DONE]');
        await http.sseControllers[1].close();
        if (!http.sseControllers[0].isClosed) {
          await http.sseControllers[0].close();
        }

        final List<TurnEvent> turn2Events = await turn2Future;
        expect(
          turn2Events
              .whereType<TextDelta>()
              .map((TextDelta d) => d.text)
              .join(),
          'Cloud reply 2',
        );
        final List<TrajectoryMessage> traj =
            backend.trajectoryByConversation[conv] ??
                const <TrajectoryMessage>[];
        expect(
          traj.any(
            (TrajectoryMessage n) =>
                n.role == Role.user &&
                n.content.any(
                  (ContentPart p) =>
                      p is ContentPart_Text && p.field0 == 'Cloud turn 2',
                ),
          ),
          isTrue,
        );
      },
    );
  });
}
