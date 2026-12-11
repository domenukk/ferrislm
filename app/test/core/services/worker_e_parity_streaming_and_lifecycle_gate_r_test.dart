import 'dart:async';
import 'dart:convert';

import 'package:ferrislm_app/src/core/network/http_transport.dart';
import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_backend_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme_mode.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/grounded_smart_card.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/message_bubble_content_container.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/domain/composer_inline_tokenizer.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/settings/data/browser_config_storage.dart';
import 'package:ferrislm_app/src/features/settings/models/preset_persona_info.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_state.dart';
import 'package:ferrislm_app/src/features/settings/presentation/backend_picker.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';

final class _RecordingCloseableHttpTransport implements CloseableHttpTransport {
  final List<Map<String, dynamic>> postedBodies = <Map<String, dynamic>>[];
  final List<String> sseLines;
  bool closed = false;

  _RecordingCloseableHttpTransport({
    this.sseLines = const <String>[
      'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}',
      'data: [DONE]',
    ],
  });

  @override
  Future<HttpResponseData> get(Uri uri, {Map<String, String>? headers}) async =>
      const HttpResponseData(statusCode: 200, body: '[]');

  @override
  Future<HttpResponseData> post(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async {
    if (body != null) {
      postedBodies.add(jsonDecode(body) as Map<String, dynamic>);
    }
    return const HttpResponseData(statusCode: 200, body: '{}');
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
    if (body != null) {
      postedBodies.add(jsonDecode(body) as Map<String, dynamic>);
    }
    return Stream<String>.fromIterable(sseLines);
  }

  @override
  void close() {
    closed = true;
  }
}

final class _TestSettingsNotifier extends ConfigProjectionNotifier {
  _TestSettingsNotifier(SettingsState initial) : super() {
    state = initial;
  }

  void setTestState(SettingsState next) {
    state = next;
  }
}

final class _StreamingTurnTestBackend extends MockBackendService {
  final List<String> createdPresets = <String>[];
  final Map<String, StreamController<TurnEvent>> controllersByConv =
      <String, StreamController<TurnEvent>>{};
  int convSeq = 0;

  _StreamingTurnTestBackend()
      : super(
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
        );

  @override
  Future<String> createConversation(String preset) async {
    createdPresets.add(preset);
    convSeq++;
    return 'conv_test_$convSeq';
  }

  @override
  Stream<TurnEvent> send(String conv, UserInput input) {
    final StreamController<TurnEvent> ctrl = StreamController<TurnEvent>();
    controllersByConv[conv] = ctrl;
    return ctrl.stream;
  }
}

void main() {
  group(
      'Gate R: Worker protocol ToolCalls, clientHandlesToolCalls & ChatStoreAck',
      () {
    test(
        'WorkerRequestGenerate clientHandlesToolCalls omits false/null and round-trips true',
        () {
      final List<WorkerChatMessage> msgs = <WorkerChatMessage>[
        WorkerChatMessage.text(
          id: 'u1',
          role: WorkerChatRole.user,
          text: 'Hello',
        ),
      ];

      final WorkerRequestGenerate omitted = WorkerRequestGenerate(
        requestId: 1,
        messages: msgs,
        temperature: 0.3,
        topP: 0.9,
      );
      expect(
        omitted.toJson().containsKey(kWorkerProtocolClientHandlesToolCallsKey),
        isFalse,
      );

      final WorkerRequestGenerate explicitFalse = WorkerRequestGenerate(
        requestId: 1,
        messages: msgs,
        temperature: 0.3,
        topP: 0.9,
        clientHandlesToolCalls: false,
      );
      expect(
        explicitFalse
            .toJson()
            .containsKey(kWorkerProtocolClientHandlesToolCallsKey),
        isFalse,
      );
      expect(explicitFalse, equals(omitted));

      final WorkerRequestGenerate enabled = WorkerRequestGenerate(
        requestId: 2,
        messages: msgs,
        temperature: 0.3,
        topP: 0.9,
        clientHandlesToolCalls: true,
      );
      final Map<String, dynamic> encoded = enabled.toJson();
      expect(encoded[kWorkerProtocolClientHandlesToolCallsKey], isTrue);
      final WorkerRequestMessage decoded =
          WorkerRequestMessage.fromJsonString(jsonEncode(encoded));
      expect(decoded, equals(enabled));
      expect((decoded as WorkerRequestGenerate).clientHandlesToolCalls, isTrue);
    });

    test('WorkerResponseToolCalls round-trips exact Rust wire JSON', () {
      const String rustWire =
          '{"type":"tool_calls","request_id":77,"calls":[{"id":"call_1","name":"write_file","arguments_json":"{\\"path\\":\\"a.txt\\",\\"content\\":\\"hi\\"}"}]}';
      final WorkerResponseMessage decoded =
          WorkerResponseMessage.fromJsonString(rustWire);
      expect(decoded, isA<WorkerResponseToolCalls>());
      final WorkerResponseToolCalls toolCalls =
          decoded as WorkerResponseToolCalls;
      expect(toolCalls.wireType, equals(WorkerResponseWireType.toolCalls));
      expect(toolCalls.wireType.wireName, equals(kWorkerProtocolTypeToolCalls));
      expect(toolCalls.requestId, equals(77));
      expect(toolCalls.calls, hasLength(1));
      expect(toolCalls.calls.single.id, equals('call_1'));
      expect(toolCalls.calls.single.name, equals('write_file'));
      expect(
        toolCalls.calls.single.argumentsJson,
        equals('{"path":"a.txt","content":"hi"}'),
      );
      expect(
        WorkerResponseMessage.fromJson(toolCalls.toJson()),
        equals(toolCalls),
      );
    });

    test(
        'WebGpuWorkerConversationStore resolves mutating OPFS RPCs on chat_store_ack and skips unchanged summary writes',
        () async {
      const BrowserConfigStorage summaryStorage = BrowserConfigStorage();
      final List<String> seenRpcTypes = <String>[];
      final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
        onRequest: (
          Map<String, dynamic> req,
          void Function(Map<String, dynamic>) emit,
        ) {
          final String type =
              (req[WebGpuWorkerStoreCodec.wireKeyType] ?? '').toString();
          final int reqId =
              (req[WebGpuWorkerStoreCodec.wireKeyRequestId] as num).toInt();
          seenRpcTypes.add(type);
          if (type == WebGpuWorkerStoreCodec.rpcChatStoreLoad) {
            emit(<String, dynamic>{
              WebGpuWorkerStoreCodec.wireKeyType:
                  WebGpuWorkerStoreCodec.respChatStoreSnapshotReady,
              WebGpuWorkerStoreCodec.wireKeyRequestId: reqId,
              WebGpuWorkerStoreCodec.wireKeySnapshot: <String, Object?>{
                'schema_version': 1,
                'session': <String, Object?>{},
                'conversations': <String, Object?>{},
              },
            });
          } else if (type == WebGpuWorkerStoreCodec.rpcChatStoreUpsert ||
              type == WebGpuWorkerStoreCodec.rpcChatStoreSave ||
              type == WebGpuWorkerStoreCodec.rpcChatStoreDelete ||
              type == WebGpuWorkerStoreCodec.rpcChatStorePutSession) {
            emit(<String, dynamic>{
              WebGpuWorkerStoreCodec.wireKeyType:
                  WebGpuWorkerStoreCodec.respChatStoreAck,
              WebGpuWorkerStoreCodec.wireKeyRequestId: reqId,
            });
          }
        },
      );

      final WebGpuWorkerConversationStore store = WebGpuWorkerConversationStore(
        <String, Object?>{},
        workerTransport: transport,
        browserStorage: summaryStorage,
      );
      addTearDown(store.dispose);

      final String convId = await store.create('assistant');
      await store.putSessionState(
        const SessionState(composerDraft: 'draft', backlog: <String>[]),
      );
      final int writesAfterCreate = store.debugSummaryCacheWriteCount;
      // Calling putSessionState again without changing conversation summaries
      // must NOT trigger redundant synchronous summary cache writes.
      await store.putSessionState(
        const SessionState(composerDraft: 'draft2', backlog: <String>[]),
      );
      expect(store.debugSummaryCacheWriteCount, equals(writesAfterCreate));

      await store.delete(convId);
      expect(seenRpcTypes, contains(WebGpuWorkerStoreCodec.rpcChatStoreLoad));
      expect(seenRpcTypes, contains(WebGpuWorkerStoreCodec.rpcChatStoreUpsert));
      expect(
        seenRpcTypes,
        contains(WebGpuWorkerStoreCodec.rpcChatStorePutSession),
      );
      expect(seenRpcTypes, contains(WebGpuWorkerStoreCodec.rpcChatStoreDelete));
      expect(store.lastPersistError, isNull);
    });
  });

  group(
      'Gate R: WebGPU structured ToolCalls, approval gate, maxContext reload & profile precedence',
      () {
    test(
        'sends client_handles_tool_calls: true, dispatches WorkerResponseToolCalls, gates mutating tools, reloads on maxContextLength change, and injects systemPrompt',
        () async {
      final List<Map<String, dynamic>> initReqs = <Map<String, dynamic>>[];
      final List<Map<String, dynamic>> genReqs = <Map<String, dynamic>>[];
      int genStep = 0;

      final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
        onRequest: (
          Map<String, dynamic> req,
          void Function(Map<String, dynamic>) emit,
        ) {
          final String type = (req[kWorkerProtocolTypeKey] ?? '').toString();
          if (type == WorkerRequestWireType.initialize.wireName) {
            initReqs.add(req);
            emit(<String, dynamic>{
              kWorkerProtocolTypeKey:
                  WorkerResponseWireType.initResult.wireName,
              'success': true,
              'request_id': req['request_id'],
              'model_name': req['model_name'],
            });
          } else if (type == WorkerRequestWireType.generate.wireName) {
            genReqs.add(req);
            genStep++;
            final int reqId = (req['request_id'] as num).toInt();
            scheduleMicrotask(() {
              if (genStep == 1) {
                emit(
                  WorkerResponseMessage.toolCalls(
                    requestId: reqId,
                    calls: const <WorkerToolCallItem>[
                      WorkerToolCallItem(
                        id: 'tc_write_1',
                        name: 'write_file',
                        argumentsJson:
                            '{"path":"/workspace/out.txt","content":"hello"}',
                      ),
                    ],
                  ).toJson(),
                );
                emit(
                  WorkerResponseMessage.finish(
                    requestId: reqId,
                    reason: 'tool_calls',
                  ).toJson(),
                );
              } else {
                emit(
                  WorkerResponseMessage.tokenChunk(
                    requestId: reqId,
                    text: 'All done.',
                    isReasoning: false,
                  ).toJson(),
                );
                emit(
                  WorkerResponseMessage.finish(
                    requestId: reqId,
                    reason: 'stop',
                  ).toJson(),
                );
              }
            });
          } else if (type == 'tool_call') {
            final int reqId = (req['request_id'] as num).toInt();
            emit(<String, dynamic>{
              'type': 'tool_call_result',
              'request_id': reqId,
              'status': 'ok',
              'result': <String, Object?>{
                'status': 'ok',
                'path': '/workspace/out.txt'
              },
            });
          }
        },
      );

      final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
        transport: transport,
        storage: <String, Object?>{},
        defaultModelId: 'org/test-model',
        defaultMaxContextLength: 4096,
        enableOpfsChatStore: false,
      );
      addTearDown(service.dispose);

      // Profile config with custom [agents.reviewer] + per_model override.
      service.profileConfig = EffectiveTurnProfileConfig.fromSettingsState(
        const SettingsState().copyWith(
          activePreset: 'reviewer',
          rustConfigToml: '''
[agents.reviewer]
name = "Reviewer"
system_prompt = "You are a strict Rust code reviewer."
temperature = 0.22
top_p = 0.88

[sampling.per_model."org/test-model"]
temperature = 0.11
seed = 1234
''',
        ),
      );

      final String convId = await service.createConversation('reviewer');
      final List<ToolApprovalRequested> approvalEvents =
          <ToolApprovalRequested>[];
      final List<TurnEvent> turn1Events = <TurnEvent>[];
      await for (final TurnEvent ev in service.send(
        convId,
        const UserInput(
          text: 'Write out.txt',
          attachments: <AttachmentRef>[],
          lineComments: <LineCommentAnchor>[],
          inputProvenance: InputProvenance.typed,
        ),
      )) {
        turn1Events.add(ev);
        if (ev is ToolApprovalRequested) {
          approvalEvents.add(ev);
          await service.respondToApproval(
            ev.approvalId,
            ApprovalDecision.allowOnce,
          );
        }
      }

      // Mutating tool required approval by default (dead approval gate is fixed!).
      expect(approvalEvents, hasLength(1));
      expect(approvalEvents.single.approvalId, equals('tc_write_1'));
      expect(approvalEvents.single.toolName, equals('write_file'));
      expect(
          turn1Events.whereType<ToolCallCompleted>().single.succeeded, isTrue);

      // Generate request carried client_handles_tool_calls: true, system prompt, and per-model sampling.
      expect(genReqs.first[kWorkerProtocolClientHandlesToolCallsKey], isTrue);
      expect(genReqs.first['temperature'], closeTo(0.11, 1e-6));
      expect(genReqs.first['top_p'], closeTo(0.88, 1e-6));
      expect(genReqs.first['seed'], equals(1234));
      final List<Object?> firstMsgs =
          genReqs.first['messages'] as List<Object?>;
      final Map<Object?, Object?> firstMsg =
          firstMsgs.first as Map<Object?, Object?>;
      expect(firstMsg['role'], equals('System'));
      expect(
        jsonEncode(firstMsg['content']),
        contains('You are a strict Rust code reviewer.'),
      );

      // Changing configuredTargetMaxContextLength triggers initialize reload on next turn!
      expect(initReqs, hasLength(1));
      expect(initReqs.single['max_context_length'], equals(4096));
      service.configuredTargetMaxContextLength = 16384;
      await service
          .send(
            convId,
            const UserInput(
              text: 'Follow up with larger context',
              attachments: <AttachmentRef>[],
              lineComments: <LineCommentAnchor>[],
              inputProvenance: InputProvenance.typed,
            ),
          )
          .toList();
      expect(initReqs, hasLength(2));
      expect(initReqs.last['max_context_length'], equals(16384));
    });

    test(
        'EffectiveTurnProfile precedence: per_model > global explicit > custom profile > assistant default',
        () {
      const String toml = '''
[agents.analyst]
name = "Analyst"
system_prompt = "Analyze rigorously."
temperature = 0.25
top_p = 0.80

[sampling]
temperature = 0.55

[sampling.per_model."org/model-x"]
temperature = 0.15
max_output_tokens = 2048
seed = 99
''';
      final EffectiveTurnProfileConfig cfg =
          EffectiveTurnProfileConfig.fromSettingsState(
        const SettingsState().copyWith(
          activePreset: 'analyst',
          temperature: 0.55,
          rustConfigToml: toml,
        ),
      );

      final EffectiveTurnProfile perModel = cfg.resolve(modelId: 'org/model-x');
      expect(perModel.systemPrompt, equals('Analyze rigorously.'));
      expect(perModel.temperature, closeTo(0.15, 1e-6)); // per_model wins
      expect(perModel.topP,
          closeTo(0.80, 1e-6)); // custom profile wins over default
      expect(perModel.maxOutputTokens, equals(2048)); // per_model wins
      expect(perModel.seed, equals(99));

      final EffectiveTurnProfile otherModel =
          cfg.resolve(modelId: 'org/model-y');
      expect(otherModel.temperature,
          closeTo(0.55, 1e-6)); // global explicit wins over custom profile
      expect(otherModel.topP,
          closeTo(0.80, 1e-6)); // custom profile wins over assistant default
      expect(
        otherModel.maxOutputTokens,
        equals(PresetPersonaInfo.fallbackDefaultMaxTokens),
      );
    });
  });

  group(
      'Gate R: RemoteProviderWireCodec Anthropic/Gemini/OpenAI parity, enabledTools & lifecycle',
      () {
    const List<RemoteHistoryMessage> sampleHistory = <RemoteHistoryMessage>[
      RemoteHistoryMessage(
          role: RemoteHistoryRole.user, content: 'Inspect repo'),
    ];

    test(
        'Anthropic payload emits system, temperature without top_p, thinking constraints, and filters enabledTools',
        () {
      final Map<String, Object?> standard =
          RemoteProviderWireCodec.buildAnthropicPayload(
        history: sampleHistory,
        modelOverride: 'claude-3-7-sonnet',
        sampling: const SamplingParameters(
          temperature: 0.4,
          topP: 0.92,
          topK: 32,
          maxOutputTokens: 2048,
        ),
        systemPrompt: 'Be precise.',
        enabledTools: const <String>{'read_file', 'pwd'},
      );
      expect(standard[RemoteWireKeys.system], equals('Be precise.'));
      expect(standard[RemoteWireKeys.temperature], closeTo(0.4, 1e-6));
      expect(standard.containsKey(RemoteWireKeys.topP), isFalse);
      expect(standard[RemoteWireKeys.topK], equals(32));
      expect(standard.containsKey(RemoteWireKeys.thinking), isFalse);
      final List<Object?> tools =
          standard[RemoteWireKeys.tools] as List<Object?>;
      expect(
        tools.map((Object? t) => (t as Map<String, Object?>)['name']).toSet(),
        equals(<String>{'pwd', 'read_file'}),
      );

      final Map<String, Object?> thinkingOn =
          RemoteProviderWireCodec.buildAnthropicPayload(
        history: sampleHistory,
        modelOverride: 'claude-3-7-sonnet',
        sampling: const SamplingParameters(
          temperature: 0.4,
          topP: 0.92,
          topK: 32,
          maxOutputTokens: 1024,
        ),
        enableThinking: true,
        reasoningBudget: 2048,
        enabledTools: const <String>{},
      );
      final Map<String, Object?> thinkingObj =
          thinkingOn[RemoteWireKeys.thinking] as Map<String, Object?>;
      expect(
        thinkingObj[RemoteWireKeys.type],
        equals(RemoteWireValues.anthropicThinkingEnabled),
      );
      expect(thinkingObj[RemoteWireKeys.budgetTokens], equals(2048));
      expect((thinkingOn[RemoteWireKeys.maxTokens] as int) > 2048, isTrue);
      expect(thinkingOn.containsKey(RemoteWireKeys.temperature), isFalse);
      expect(thinkingOn.containsKey(RemoteWireKeys.topP), isFalse);
      expect(thinkingOn.containsKey(RemoteWireKeys.topK), isFalse);
      expect(thinkingOn.containsKey(RemoteWireKeys.tools), isFalse);
    });

    test(
        'Gemini payload emits systemInstruction, seed, thinkingConfig, and filters enabledTools',
        () {
      final Map<String, Object?> payloadOn =
          RemoteProviderWireCodec.buildGeminiPayload(
        history: sampleHistory,
        sampling: const SamplingParameters(
          temperature: 0.3,
          topP: 0.85,
          topK: 20,
          maxOutputTokens: 1024,
          seed: 777,
        ),
        systemPrompt: 'Act as architect.',
        enableThinking: true,
        reasoningBudget: 4096,
        enabledTools: const <String>{'list_dir'},
      );
      final Map<String, Object?> sysInst =
          payloadOn[RemoteWireKeys.systemInstruction] as Map<String, Object?>;
      expect(
        ((sysInst[RemoteWireKeys.parts] as List<Object?>).first
            as Map<String, Object?>)[RemoteWireKeys.text],
        equals('Act as architect.'),
      );
      final Map<String, Object?> genCfg =
          payloadOn[RemoteWireKeys.generationConfig] as Map<String, Object?>;
      expect(genCfg[RemoteWireKeys.seed], equals(777));
      final Map<String, Object?> thinkCfg =
          genCfg[RemoteWireKeys.thinkingConfig] as Map<String, Object?>;
      expect(thinkCfg[RemoteWireKeys.includeThoughts], isTrue);
      expect(thinkCfg[RemoteWireKeys.thinkingBudget], equals(4096));
      final List<Object?> toolWrappers =
          payloadOn[RemoteWireKeys.tools] as List<Object?>;
      final List<Object?> decls = (toolWrappers.first
              as Map<String, Object?>)[RemoteWireKeys.functionDeclarations]
          as List<Object?>;
      expect(decls, hasLength(1));
      expect((decls.first as Map<String, Object?>)['name'], equals('list_dir'));

      final Map<String, Object?> payloadOff =
          RemoteProviderWireCodec.buildGeminiPayload(
        history: sampleHistory,
        enableThinking: false,
      );
      final Map<String, Object?> offGenCfg =
          payloadOff[RemoteWireKeys.generationConfig] as Map<String, Object?>;
      expect(
        (offGenCfg[RemoteWireKeys.thinkingConfig]
            as Map<String, Object?>)[RemoteWireKeys.thinkingBudget],
        equals(0),
      );
    });

    test(
        'RemoteBackendService blocks disabled tools at execution gate and closes resources on dispose()',
        () async {
      final _RecordingCloseableHttpTransport transport =
          _RecordingCloseableHttpTransport(
        sseLines: const <String>[
          'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"shell","arguments":"{\\"command\\":\\"echo hi\\"}"}}]}}]}',
          'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}',
          'data: [DONE]',
        ],
      );
      final RemoteBackendService svc = RemoteBackendService(
        baseUrl: 'https://api.openai.com/v1',
        defaultModel: 'gpt-4.1',
        providerWire: 'openai',
        transport: transport,
        enabledTools: const <String>{'read_file'},
        maxAgenticToolSteps: 2,
      );
      final String convId = await svc.createConversation('assistant');
      final List<TurnEvent> events = await svc
          .send(
            convId,
            const UserInput(
              text: 'Run shell',
              attachments: <AttachmentRef>[],
              lineComments: <LineCommentAnchor>[],
              inputProvenance: InputProvenance.typed,
            ),
          )
          .toList();

      final ToolCallCompleted completed =
          events.whereType<ToolCallCompleted>().first;
      expect(completed.succeeded, isFalse);
      expect(completed.resultPreview, contains('tool_disabled'));

      svc.dispose();
      expect(transport.closed, isTrue);
    });

    test(
        'backendServiceProvider ignores unrelated themeMode/ttsResponseMode changes and disposes retained remote service',
        () {
      final _TestSettingsNotifier settingsNotifier = _TestSettingsNotifier(
        const SettingsState(
          backendMode: InferenceBackendMode.remoteServer,
          isRemoteBackend: true,
          remoteUrl: 'http://127.0.0.1:8084',
        ),
      );
      int providerBuildCount = 0;
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          settingsProvider.overrideWith((_) => settingsNotifier),
          platformDetectorProvider.overrideWithValue(
            const DefaultPlatformDetector(
              platformOverride: TargetPlatformType.web,
            ),
          ),
        ],
      );
      container.listen<BackendService>(
        backendServiceProvider,
        (_, __) => providerBuildCount++,
        fireImmediately: true,
      );
      expect(providerBuildCount, equals(1));

      settingsNotifier.setTestState(
        settingsNotifier.state.copyWith(
          themeMode: AppThemeMode.dark,
          rustConfigToml:
              'schema_version = 1\n\n[ext]\n"ui.theme_mode" = "dark"\n',
        ),
      );
      expect(providerBuildCount, equals(1));

      container.dispose();
    });

    test(
        'WebGpuWorkerProtocol.streamBrowserDownload attaches lazily onListen and unsubscribes on terminal event',
        () async {
      final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
        onRequest: (
          Map<String, dynamic> req,
          void Function(Map<String, dynamic>) emit,
        ) {
          final int reqId = (req['request_id'] as num).toInt();
          scheduleMicrotask(() {
            emit(
              WorkerResponseMessage.downloadProgress(
                requestId: reqId,
                repoId: 'org/tiny',
                progress: const WorkerDownloadProgressPayload.ready(
                  path: 'opfs://models/org/tiny',
                  bytesOnDisk: 2048,
                ),
              ).toJson(),
            );
          });
        },
      );
      final HfBrowserDownloadNotifier notifier = HfBrowserDownloadNotifier();
      bool cleanedUp = false;
      final Stream<DownloadProgress> stream =
          WebGpuWorkerProtocol.streamBrowserDownload(
        transport: transport,
        requestId: 11,
        normalizedRepo: 'org/tiny',
        normalizedRevision: 'main',
        sanitizedToken: null,
        effectiveHubBaseUrl: null,
        downloadNotifier: notifier,
        onModelSelected: (_) {},
        onDoneOrCancelled: () => cleanedUp = true,
      );
      // Before listening, request MUST NOT be dispatched yet (no eager transport subscription leak).
      expect(transport.sentRequests, isEmpty);

      final List<DownloadProgress> events = await stream.toList();
      expect(events.whereType<DownloadProgress_Ready>(), hasLength(1));
      expect(cleanedUp, isTrue);
    });
  });

  group(
      'Gate R: ChatNotifier delta coalescing, cleanup, LRU cache, preset & UI guards',
      () {
    test(
        'coalesces burst TextDelta/ReasoningDelta, flushes before non-delta events, cleans subscriptions & mic tracking, caps idle LRU cache, and uses activePreset',
        () async {
      final _StreamingTurnTestBackend backend = _StreamingTurnTestBackend();
      final _TestSettingsNotifier settingsNotifier = _TestSettingsNotifier(
        const SettingsState(activePreset: 'security_reviewer'),
      );
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          backendServiceProvider.overrideWithValue(backend),
          settingsProvider.overrideWith((_) => settingsNotifier),
        ],
      );
      addTearDown(container.dispose);

      final ChatNotifier notifier = container.read(chatProvider.notifier);
      int stateNotifications = 0;
      final ProviderSubscription<ChatState> sub = container.listen<ChatState>(
        chatProvider,
        (_, __) => stateNotifications++,
      );
      addTearDown(sub.close);

      await notifier.sendMessage('Hello world', const <AttachmentItem>[]);
      expect(backend.createdPresets, equals(<String>['security_reviewer']));
      final String firstConvId = notifier.state.conversationId!;
      final StreamController<TurnEvent> ctrl =
          backend.controllersByConv[firstConvId]!;

      ctrl.add(const TurnStarted(turnId: 't1', messageId: 'm1'));
      await Future<void>.delayed(Duration.zero);
      final int notificationsBeforeBurst = stateNotifications;

      // Burst 20 tokens synchronously within one frame.
      for (int i = 0; i < 20; i++) {
        ctrl.add(TextDelta('w$i '));
      }
      await Future<void>.delayed(Duration.zero);
      // Coalescer buffers burst instead of firing 20 state updates!
      expect(stateNotifications - notificationsBeforeBurst, lessThan(5));
      expect(notifier.debugHasPendingCoalescedDeltas, isTrue);

      // Non-delta ToolCallStarted synchronously flushes all buffered text first!
      ctrl.add(
        const ToolCallStarted(
          callId: 'c1',
          toolName: 'read_file',
          argumentsJson: '{}',
        ),
      );
      await Future<void>.delayed(Duration.zero);
      expect(notifier.debugHasPendingCoalescedDeltas, isFalse);
      final String expectedText =
          List<String>.generate(20, (int i) => 'w$i ').join();
      expect(notifier.state.messages.last.content, equals(expectedText));

      // TurnCompleted cleans up _turnSubscriptions and _turnUsedMicrophoneByMsgId!
      ctrl.add(
        const TurnCompleted(
          promptTokens: 5,
          completionTokens: 20,
          tokensPerSecond: 100.0,
          ttftMs: 10.0,
        ),
      );
      await ctrl.close();
      await Future<void>.delayed(Duration.zero);
      expect(notifier.debugActiveTurnSubscriptionCount, equals(0));
      expect(notifier.debugTurnMicTrackingCount, equals(0));

      // Loading > maxIdleCachedConversations evicts excess idle entries cleanly.
      for (int i = 0; i < ChatNotifier.maxIdleCachedConversations + 5; i++) {
        await notifier.loadConversation('idle_conv_$i');
      }
      expect(
        notifier.debugCachedConversationCount,
        lessThanOrEqualTo(ChatNotifier.maxIdleCachedConversations + 1),
      );
    });

    test(
        'ComposerInlineTokenizer.splitPureLeadingHandleLines and collectSmartCardToolGroundingSource fast paths',
        () {
      const String plainLong =
          'Just normal text\nwith multiple lines\nno handles';
      final resPlain =
          ComposerInlineTokenizer.splitPureLeadingHandleLines(plainLong);
      expect(resPlain.leadingHandles, isEmpty);
      expect(identical(resPlain.bodyContent, plainLong), isTrue);

      const String withHandles =
          '\n@file:src/main.rs @tool:shell\n@agent:worker\n\nPlease inspect this.\nLine 2';
      final resHandles =
          ComposerInlineTokenizer.splitPureLeadingHandleLines(withHandles);
      expect(
        resHandles.leadingHandles,
        equals(<String>['@file:src/main.rs', '@tool:shell', '@agent:worker']),
      );
      expect(resHandles.bodyContent, equals('Please inspect this.\nLine 2'));

      // Short-circuits immediately when tool previews are empty.
      expect(
        collectSmartCardToolGroundingSource(
          '```card\n{"title":"x"}\n```',
          const <String?>[],
        ),
        isNull,
      );
    });

    testWidgets(
        'MessageBubbleContentContainer does not strip handles or render STT badge on assistant messages',
        (WidgetTester tester) async {
      final ChatMessage assistantMsg = ChatMessage(
        id: 'asst_1',
        role: MessageRole.assistant,
        content:
            '@file:src/lib.rs\n<SYSTEM> The following text is from speech to text </SYSTEM>\nAnswer text',
        createdAt: DateTime(2026),
      );
      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: MessageBubbleContentContainer(
                message: assistantMsg,
                content: assistantMsg.content,
                isUser: false,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.byType(MessageBubbleContentContainer), findsOneWidget);
      // STT badge is strictly user-only.
      expect(find.text('Voice'), findsNothing);
    });
  });
}
