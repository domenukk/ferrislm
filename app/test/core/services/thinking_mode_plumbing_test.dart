import 'dart:async';
import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/network/http_transport.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_backend_service.dart';
import 'package:ferrislm_app/src/features/composer/models/thinking_mode.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

const String _kTestModelId = 'org/qwen3-reasoning';
const String _kTestPrompt = 'Solve x^2 - 5x + 6 = 0';
const String _kTestFlmServeUrl = 'http://flm-serve.local:8080';
const String _kTestOpenAiModel = 'custom-openai-model';
const String _kTestDefaultPreset = 'default';
const int _kTestReasoningBudget = 2048;

final class _CapturingHttpTransport implements HttpTransport {
  final List<Map<String, dynamic>> ssePayloads = <Map<String, dynamic>>[];

  @override
  Future<HttpResponseData> get(Uri uri, {Map<String, String>? headers}) async =>
      const HttpResponseData(statusCode: 200, body: '[]');

  @override
  Future<HttpResponseData> post(Uri uri,
          {Map<String, String>? headers, String? body}) async =>
      const HttpResponseData(statusCode: 200, body: '{}');

  @override
  Future<HttpResponseData> put(Uri uri,
          {Map<String, String>? headers, String? body}) async =>
      const HttpResponseData(statusCode: 200, body: '{}');

  @override
  Stream<String> streamSse(Uri uri,
      {Map<String, String>? headers, String? body}) {
    if (body != null) {
      ssePayloads.add(jsonDecode(body) as Map<String, dynamic>);
    }
    return Stream<String>.fromIterable(const <String>[
      'data: {"choices":[{"delta":{"content":"x=2 or x=3"},"finish_reason":"stop"}]}',
      'data: [DONE]',
    ]);
  }
}

InMemoryWorkerRpcTransport _createMockWorkerTransport() =>
    InMemoryWorkerRpcTransport(
      onRequest:
          (Map<String, dynamic> req, void Function(Map<String, dynamic>) emit) {
        final WorkerRequestMessage parsed = WorkerRequestMessage.fromJson(req);
        if (parsed is WorkerRequestInitialize) {
          emit(const WorkerResponseMessage.initResult(success: true).toJson());
        } else if (parsed case WorkerRequestGenerate(:final int requestId)) {
          scheduleMicrotask(() {
            emit(WorkerResponseMessage.tokenChunk(
                    requestId: requestId, text: 'Answer', isReasoning: false)
                .toJson());
            emit(WorkerResponseMessage.finish(
                    requestId: requestId, reason: 'stop')
                .toJson());
          });
        }
      },
    );

UserInput _makeUserInput(ThinkingMode mode) => UserInput(
      text: _kTestPrompt,
      attachments: const <AttachmentRef>[],
      lineComments: const <LineCommentAnchor>[],
      enableThinking: mode.enableThinking,
      inputProvenance: InputProvenance.typed,
    );

void main() {
  group('WebGpuWorkerProtocol.buildGeneratePayload thinking plumbing', () {
    final List<WorkerChatMessage> sampleMessages = <WorkerChatMessage>[
      WorkerChatMessage.text(
          id: 'm1', role: WorkerChatRole.user, text: _kTestPrompt),
    ];

    test('emits enable_thinking true/false, omits when null, forwards budget',
        () {
      final Map<String, dynamic> onPayload =
          WebGpuWorkerProtocol.buildGeneratePayload(
        requestId: 1,
        messages: sampleMessages,
        enableThinking: true,
        reasoningBudget: _kTestReasoningBudget,
      );
      expect(onPayload[WebGpuWorkerProtocol.kWorkerEnableThinkingKey], isTrue);
      expect(onPayload[WebGpuWorkerProtocol.kWorkerReasoningBudgetKey],
          equals(_kTestReasoningBudget));
      final WorkerRequestGenerate decodedOn =
          WorkerRequestMessage.fromJson(onPayload) as WorkerRequestGenerate;
      expect(decodedOn.enableThinking, isTrue);
      expect(decodedOn.reasoningBudget, equals(_kTestReasoningBudget));

      final Map<String, dynamic> offPayload =
          WebGpuWorkerProtocol.buildGeneratePayload(
        requestId: 2,
        messages: sampleMessages,
        enableThinking: false,
      );
      expect(
          offPayload[WebGpuWorkerProtocol.kWorkerEnableThinkingKey], isFalse);
      expect(
          offPayload
              .containsKey(WebGpuWorkerProtocol.kWorkerReasoningBudgetKey),
          isFalse);
      final WorkerRequestGenerate decodedOff =
          WorkerRequestMessage.fromJson(offPayload) as WorkerRequestGenerate;
      expect(decodedOff.enableThinking, isFalse);
      expect(decodedOff.reasoningBudget, isNull);

      final Map<String, dynamic> autoPayload =
          WebGpuWorkerProtocol.buildGeneratePayload(
              requestId: 3, messages: sampleMessages);
      expect(
          autoPayload
              .containsKey(WebGpuWorkerProtocol.kWorkerEnableThinkingKey),
          isFalse);
      expect(
          autoPayload
              .containsKey(WebGpuWorkerProtocol.kWorkerReasoningBudgetKey),
          isFalse);
    });
  });

  group('WebGpuWorkerBackendService.sendMessage thinking plumbing', () {
    test('forwards ThinkingMode.on, compact, off, auto, and deep preset',
        () async {
      final InMemoryWorkerRpcTransport transport = _createMockWorkerTransport();
      final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
        transport: transport,
        storage: <String, Object?>{},
        defaultModelId: _kTestModelId,
        enableOpfsChatStore: false,
      );
      addTearDown(service.dispose);

      final String defaultConv =
          await service.createConversation(_kTestDefaultPreset);
      await service
          .sendMessage(defaultConv, input: _makeUserInput(ThinkingMode.on))
          .toList();
      await service
          .sendMessage(defaultConv, input: _makeUserInput(ThinkingMode.compact))
          .toList();
      await service
          .sendMessage(defaultConv, input: _makeUserInput(ThinkingMode.off))
          .toList();
      await service
          .sendMessage(
            defaultConv,
            input: _makeUserInput(ThinkingMode.auto),
            reasoningBudget: _kTestReasoningBudget,
          )
          .toList();

      final String deepConv = await service.createConversation(
          WebGpuWorkerBackendService.kDeepReasoningPresetId);
      await service
          .sendMessage(deepConv, input: _makeUserInput(ThinkingMode.auto))
          .toList();
      await service
          .sendMessage(deepConv, input: _makeUserInput(ThinkingMode.off))
          .toList();

      final List<Map<String, dynamic>> generateReqs = transport.sentRequests
          .where((Map<String, dynamic> r) =>
              r[kWorkerProtocolTypeKey] ==
              WorkerRequestWireType.generate.wireName)
          .toList();
      expect(generateReqs, hasLength(6));
      expect(generateReqs[0][WebGpuWorkerProtocol.kWorkerEnableThinkingKey],
          isTrue);
      expect(generateReqs[1][WebGpuWorkerProtocol.kWorkerEnableThinkingKey],
          isTrue);
      expect(generateReqs[2][WebGpuWorkerProtocol.kWorkerEnableThinkingKey],
          isFalse);
      expect(
          generateReqs[3]
              .containsKey(WebGpuWorkerProtocol.kWorkerEnableThinkingKey),
          isFalse);
      expect(generateReqs[3][WebGpuWorkerProtocol.kWorkerReasoningBudgetKey],
          equals(_kTestReasoningBudget));
      // Deep Reasoning preset defaults Auto -> true; explicit off overrides it.
      expect(generateReqs[4][WebGpuWorkerProtocol.kWorkerEnableThinkingKey],
          isTrue);
      expect(generateReqs[5][WebGpuWorkerProtocol.kWorkerEnableThinkingKey],
          isFalse);
    });
  });

  group('Remote / flm-serve client thinking plumbing', () {
    const List<RemoteHistoryMessage> sampleHistory = <RemoteHistoryMessage>[
      RemoteHistoryMessage(role: RemoteHistoryRole.user, content: _kTestPrompt),
    ];

    test('RemoteProviderWireCodec.buildOpenAiPayload honors enableThinking',
        () {
      final Map<String, Object?> flmOff =
          RemoteProviderWireCodec.buildOpenAiPayload(
        dialect: RemoteProviderDialect.flmServe,
        history: sampleHistory,
        enableThinking: false,
      );
      expect(flmOff[RemoteWireKeys.enableThinking], isFalse);

      final Map<String, Object?> flmOn =
          RemoteProviderWireCodec.buildOpenAiPayload(
        dialect: RemoteProviderDialect.flmServe,
        history: sampleHistory,
        enableThinking: true,
      );
      expect(flmOn[RemoteWireKeys.enableThinking], isTrue);

      final Map<String, Object?> flmNull =
          RemoteProviderWireCodec.buildOpenAiPayload(
        dialect: RemoteProviderDialect.flmServe,
        history: sampleHistory,
      );
      expect(flmNull[RemoteWireKeys.enableThinking], isTrue);

      final Map<String, Object?> openAiCloud =
          RemoteProviderWireCodec.buildOpenAiPayload(
        dialect: RemoteProviderDialect.openAiCloud,
        history: sampleHistory,
        modelOverride: _kTestOpenAiModel,
        enableThinking: false,
      );
      expect(openAiCloud.containsKey(RemoteWireKeys.enableThinking), isFalse);

      final Map<String, dynamic> legacyOff =
          RemoteBackendProtocol.buildChatCompletionsPayload(
              history: sampleHistory, enableThinking: false);
      expect(legacyOff[RemoteWireKeys.enableThinking], isFalse);
    });

    test('RemoteBackendService.send forwards ThinkingMode to flm-serve',
        () async {
      final _CapturingHttpTransport transport = _CapturingHttpTransport();
      final RemoteBackendService service = RemoteBackendService(
        baseUrl: _kTestFlmServeUrl,
        transport: transport,
      );
      final String convId =
          await service.createConversation(_kTestDefaultPreset);

      await service.send(convId, _makeUserInput(ThinkingMode.off)).toList();
      await service.send(convId, _makeUserInput(ThinkingMode.on)).toList();
      await service.send(convId, _makeUserInput(ThinkingMode.auto)).toList();

      expect(transport.ssePayloads, hasLength(3));
      expect(transport.ssePayloads[0][RemoteWireKeys.enableThinking], isFalse);
      expect(transport.ssePayloads[1][RemoteWireKeys.enableThinking], isTrue);
      expect(transport.ssePayloads[2][RemoteWireKeys.enableThinking], isTrue);
    });
  });
}
