import 'dart:async';
import 'dart:convert';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_state.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';

final class _DisposeTestBackend extends MockBackendService {
  final Map<String, StreamController<TurnEvent>> controllersByConv =
      <String, StreamController<TurnEvent>>{};
  int _seq = 0;

  _DisposeTestBackend()
      : super(
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
        );

  @override
  Future<String> createConversation(String preset) async {
    _seq++;
    return 'conv_dispose_$_seq';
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
    'Gate R: Adversarial regressions (Anthropic/Gemini/ToolFilter/WebGPU/Protocol/Dispose)',
    () {
      const List<RemoteHistoryMessage> userOnlyHistory = <RemoteHistoryMessage>[
        RemoteHistoryMessage(
          role: RemoteHistoryRole.user,
          content: 'Inspect repo',
        ),
      ];

      test(
        'Anthropic multi-step tool_use disables thinking and non-thinking Claude 4.x omits top_p',
        () {
          const List<RemoteHistoryMessage> multiStepHistory =
              <RemoteHistoryMessage>[
            RemoteHistoryMessage(
              role: RemoteHistoryRole.user,
              content: 'Check files',
            ),
            RemoteHistoryMessage(
              role: RemoteHistoryRole.assistant,
              content: 'Listing directory.',
              toolCalls: <RemoteRecordedToolCall>[
                RemoteRecordedToolCall(
                  id: 'toolu_1',
                  name: 'list_dir',
                  argumentsJson: '{"path":"."}',
                ),
              ],
            ),
            RemoteHistoryMessage(
              role: RemoteHistoryRole.tool,
              content: '{"entries":["Cargo.toml"]}',
              toolCallId: 'toolu_1',
              toolName: 'list_dir',
            ),
          ];
          final Map<String, Object?> step2 =
              RemoteProviderWireCodec.buildAnthropicPayload(
            history: multiStepHistory,
            modelOverride: 'claude-sonnet-4-20250514',
            sampling: const SamplingParameters(
              temperature: 0.35,
              topP: 0.9,
              maxOutputTokens: 2048,
            ),
            enableThinking: true,
            reasoningBudget: 2048,
          );
          expect(step2.containsKey(RemoteWireKeys.thinking), isFalse);
          expect(step2[RemoteWireKeys.temperature], closeTo(0.35, 1e-6));
          expect(step2.containsKey(RemoteWireKeys.topP), isFalse);
        },
      );

      test(
        'Gemini thinkingConfig gates non-thinking and mandatory-thinking model families',
        () {
          final Map<String, Object?> flash20On =
              RemoteProviderWireCodec.buildGeminiPayload(
            history: userOnlyHistory,
            modelOverride: 'cloud:google/gemini-2.0-flash',
            enableThinking: true,
            reasoningBudget: 2048,
          );
          final Map<String, Object?> flash20GenCfg =
              flash20On[RemoteWireKeys.generationConfig]
                  as Map<String, Object?>;
          expect(
            flash20GenCfg.containsKey(RemoteWireKeys.thinkingConfig),
            isFalse,
          );

          final Map<String, Object?> pro15Off =
              RemoteProviderWireCodec.buildGeminiPayload(
            history: userOnlyHistory,
            modelOverride: 'gemini-1.5-pro',
            enableThinking: false,
          );
          expect(
            (pro15Off[RemoteWireKeys.generationConfig] as Map<String, Object?>)
                .containsKey(RemoteWireKeys.thinkingConfig),
            isFalse,
          );

          final Map<String, Object?> pro25Off =
              RemoteProviderWireCodec.buildGeminiPayload(
            history: userOnlyHistory,
            modelOverride: 'cloud:google/gemini-2.5-pro',
            enableThinking: false,
          );
          expect(
            (pro25Off[RemoteWireKeys.generationConfig] as Map<String, Object?>)
                .containsKey(RemoteWireKeys.thinkingConfig),
            isFalse,
          );

          final Map<String, Object?> gemini3Off =
              RemoteProviderWireCodec.buildGeminiPayload(
            history: userOnlyHistory,
            modelOverride: 'gemini-3-flash-preview',
            enableThinking: false,
          );
          expect(
            (gemini3Off[RemoteWireKeys.generationConfig]
                    as Map<String, Object?>)
                .containsKey(RemoteWireKeys.thinkingConfig),
            isFalse,
          );

          final Map<String, Object?> flash25On =
              RemoteProviderWireCodec.buildGeminiPayload(
            history: userOnlyHistory,
            modelOverride: 'models/gemini-2.5-flash',
            enableThinking: true,
            reasoningBudget: 3072,
          );
          final Map<String, Object?> flash25ThinkOn =
              (flash25On[RemoteWireKeys.generationConfig]
                      as Map<String, Object?>)[RemoteWireKeys.thinkingConfig]
                  as Map<String, Object?>;
          expect(flash25ThinkOn[RemoteWireKeys.includeThoughts], isTrue);
          expect(flash25ThinkOn[RemoteWireKeys.thinkingBudget], equals(3072));

          final Map<String, Object?> flash25Off =
              RemoteProviderWireCodec.buildGeminiPayload(
            history: userOnlyHistory,
            modelOverride: 'gemini-2.5-flash',
            enableThinking: false,
          );
          final Map<String, Object?> flash25ThinkOff =
              (flash25Off[RemoteWireKeys.generationConfig]
                      as Map<String, Object?>)[RemoteWireKeys.thinkingConfig]
                  as Map<String, Object?>;
          expect(flash25ThinkOff[RemoteWireKeys.includeThoughts], isFalse);
          expect(flash25ThinkOff[RemoteWireKeys.thinkingBudget], equals(0));
        },
      );

      test(
        'EffectiveToolFilter keeps run_script allowed on unrelated disables and enforces alias parity',
        () {
          final Set<String>? calcDisabled = EffectiveToolFilter.fromConfigMap(
            const <String, bool>{'calculator': false},
          );
          expect(calcDisabled, isNotNull);
          expect(
            EffectiveToolFilter.isToolAllowed('calculator', calcDisabled),
            isFalse,
          );
          expect(
            EffectiveToolFilter.isToolAllowed('run_script', calcDisabled),
            isTrue,
          );
          expect(
            EffectiveToolFilter.isToolAllowed('python', calcDisabled),
            isTrue,
          );

          final Set<String>? pythonDisabled = EffectiveToolFilter.fromConfigMap(
            const <String, bool>{'python': false},
          );
          expect(
            EffectiveToolFilter.isToolAllowed('run_script', pythonDisabled),
            isFalse,
          );
          expect(
            EffectiveToolFilter.isToolAllowed('python', pythonDisabled),
            isFalse,
          );

          final Set<String>? searchDisabled = EffectiveToolFilter.fromConfigMap(
            const <String, bool>{'search_files': false},
          );
          expect(
            EffectiveToolFilter.isToolAllowed('grep', searchDisabled),
            isFalse,
          );
          expect(
            EffectiveToolFilter.isToolAllowed('search_files', searchDisabled),
            isFalse,
          );

          final Set<String>? findDisabled = EffectiveToolFilter.fromConfigMap(
            const <String, bool>{'find_files': false},
          );
          expect(
            EffectiveToolFilter.isToolAllowed('glob', findDisabled),
            isFalse,
          );
          expect(
            EffectiveToolFilter.isToolAllowed('find_files', findDisabled),
            isFalse,
          );

          final Set<String>? readWriteDisabled =
              EffectiveToolFilter.fromConfigMap(
            const <String, bool>{'file_read': false, 'file_write': false},
          );
          expect(
            EffectiveToolFilter.isToolAllowed('read_file', readWriteDisabled),
            isFalse,
          );
          expect(
            EffectiveToolFilter.isToolAllowed('write_file', readWriteDisabled),
            isFalse,
          );
        },
      );

      test(
        'EffectiveTurnProfileConfig.fromSettingsState preserves modified sampling with non-empty TOML lacking [sampling]',
        () {
          final EffectiveTurnProfileConfig cfg =
              EffectiveTurnProfileConfig.fromSettingsState(
            const SettingsState().copyWith(
              temperature: 0.72,
              topP: 0.81,
              maxOutputTokens: 3072,
              rustConfigToml: '[tools]\ncalculator = false\n',
            ),
          );
          expect(cfg.hasExplicitGlobalTemperature, isTrue);
          expect(cfg.hasExplicitGlobalTopP, isTrue);
          expect(cfg.hasExplicitGlobalMaxOutputTokens, isTrue);
          final EffectiveTurnProfile resolved = cfg.resolve();
          expect(resolved.temperature, closeTo(0.72, 1e-6));
          expect(resolved.topP, closeTo(0.81, 1e-6));
          expect(resolved.maxOutputTokens, equals(3072));
        },
      );

      test(
        'WebGPU multi-tool WorkerResponseToolCalls records <tool_call> blocks in history and survives reload',
        () async {
          final List<Map<String, dynamic>> genReqs = <Map<String, dynamic>>[];
          int step = 0;
          final InMemoryWorkerRpcTransport transport =
              InMemoryWorkerRpcTransport(
            onRequest: (
              Map<String, dynamic> req,
              void Function(Map<String, dynamic>) emit,
            ) {
              final String type =
                  (req[kWorkerProtocolTypeKey] ?? '').toString();
              if (type == WorkerRequestWireType.initialize.wireName) {
                emit(<String, dynamic>{
                  kWorkerProtocolTypeKey:
                      WorkerResponseWireType.initResult.wireName,
                  'success': true,
                  'request_id': req['request_id'],
                  'model_name': req['model_name'],
                });
              } else if (type == WorkerRequestWireType.generate.wireName) {
                genReqs.add(req);
                step++;
                final int reqId = (req['request_id'] as num).toInt();
                scheduleMicrotask(() {
                  if (step == 1) {
                    emit(
                      WorkerResponseMessage.toolCalls(
                        requestId: reqId,
                        calls: const <WorkerToolCallItem>[
                          WorkerToolCallItem(
                            id: 'tc_1',
                            name: 'read_file',
                            argumentsJson: '{"path":"a.txt"}',
                          ),
                          WorkerToolCallItem(
                            id: 'tc_2',
                            name: 'read_file',
                            argumentsJson: '{"path":"b.txt"}',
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
                        text: 'Combined files.',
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
                  'result': <String, Object?>{'status': 'ok', 'content': 'ok'},
                });
              }
            },
          );

          final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
            transport: transport,
            storage: <String, Object?>{},
            defaultModelId: 'org/test-model',
            enableOpfsChatStore: false,
          );
          addTearDown(service.dispose);
          final String convId = await service.createConversation('assistant');
          await service
              .send(
                convId,
                const UserInput(
                  text: 'Read a.txt and b.txt',
                  attachments: <AttachmentRef>[],
                  lineComments: <LineCommentAnchor>[],
                  inputProvenance: InputProvenance.typed,
                ),
              )
              .toList();

          expect(genReqs, hasLength(2));
          final List<Object?> step2Msgs =
              genReqs[1]['messages'] as List<Object?>;
          final Map<Object?, Object?> asstMsg = step2Msgs
              .cast<Map<Object?, Object?>>()
              .firstWhere(
                  (Map<Object?, Object?> m) => m['role'] == 'Assistant');
          final String asstContentJson = jsonEncode(asstMsg['content']);
          expect(asstContentJson, contains('<tool_call>'));
          expect(asstContentJson, contains('a.txt'));
          expect(asstContentJson, contains('b.txt'));

          final TrajectoryMessage reloadNode = TrajectoryMessage(
            id: const MessageId(field0: 'asst_reload'),
            role: Role.assistant,
            content: const <ContentPart>[
              ContentPart.text(
                '<tool_call>{"name": "read_file", "arguments": {"path": "a.txt"}}</tool_call>',
              ),
              ContentPart.toolCall(
                id: ToolCallId(field0: 'tc_1'),
                name: 'read_file',
                arguments: '{"path":"a.txt"}',
              ),
              ContentPart.toolCall(
                id: ToolCallId(field0: 'tc_2'),
                name: 'read_file',
                arguments: '{"path":"b.txt"}',
              ),
              ContentPart.toolCall(
                id: ToolCallId(field0: 'tc_3'),
                name: 'list_dir',
                arguments: '{"path":"."}',
              ),
            ],
            attachments: const <AttachmentRef>[],
            siblingBranches: const <BranchId>[],
            activeSiblingIndex: BigInt.zero,
            effectiveTokens: 0,
          );
          final String extracted =
              WebGpuWorkerStoreCodec.extractHistoryTextFromNode(reloadNode);
          expect(
            RegExp(r'<tool_call>').allMatches(extracted).length,
            equals(3),
          );
          expect(extracted, contains('a.txt'));
          expect(extracted, contains('b.txt'));
          expect(extracted, contains('list_dir'));
        },
      );

      test(
        'WorkerRequestGenerate round-trips top_k, seed, and session_id while omitting nulls',
        () {
          final List<WorkerChatMessage> msgs = <WorkerChatMessage>[
            WorkerChatMessage.text(
              id: 'u1',
              role: WorkerChatRole.user,
              text: 'Hello',
            ),
          ];
          final WorkerRequestGenerate minimal = WorkerRequestGenerate(
            requestId: 10,
            messages: msgs,
            temperature: 0.5,
            topP: 0.9,
          );
          final Map<String, dynamic> minJson = minimal.toJson();
          expect(minJson.containsKey(kWorkerProtocolTopKKey), isFalse);
          expect(minJson.containsKey(kWorkerProtocolSeedKey), isFalse);
          expect(minJson.containsKey(kWorkerProtocolSessionIdKey), isFalse);

          final WorkerRequestGenerate full = WorkerRequestGenerate(
            requestId: 11,
            messages: msgs,
            temperature: 0.5,
            topP: 0.9,
            topK: 40,
            maxTokens: 512,
            seed: 4242,
            sessionId: 'conv_abc#main',
            enableThinking: true,
            reasoningBudget: 1024,
            clientHandlesToolCalls: true,
          );
          final Map<String, dynamic> fullJson = full.toJson();
          expect(fullJson[kWorkerProtocolTopKKey], equals(40));
          expect(fullJson[kWorkerProtocolSeedKey], equals(4242));
          expect(
            fullJson[kWorkerProtocolSessionIdKey],
            equals('conv_abc#main'),
          );

          final WorkerRequestGenerate roundTripped =
              WorkerRequestMessage.fromJsonString(jsonEncode(fullJson))
                  as WorkerRequestGenerate;
          expect(roundTripped, equals(full));
          expect(roundTripped.hashCode, equals(full.hashCode));
          expect(roundTripped.topK, equals(40));
          expect(roundTripped.seed, equals(4242));
          expect(roundTripped.sessionId, equals('conv_abc#main'));
        },
      );

      test(
        'ChatNotifier.dispose discards pending coalesced deltas without mutating state',
        () async {
          final _DisposeTestBackend backend = _DisposeTestBackend();
          final ProviderContainer container = ProviderContainer(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(backend),
            ],
          );
          final ChatNotifier notifier = container.read(chatProvider.notifier);
          int postDisposeNotifications = 0;
          bool disposing = false;
          container.listen<ChatState>(chatProvider, (_, __) {
            if (disposing) postDisposeNotifications++;
          });

          await notifier.sendMessage('Test dispose', const <AttachmentItem>[]);
          final String convId = notifier.state.conversationId!;
          final StreamController<TurnEvent> ctrl =
              backend.controllersByConv[convId]!;
          ctrl.add(const TurnStarted(turnId: 't_disp', messageId: 'm_disp'));
          ctrl.add(const TextDelta('first '));
          ctrl.add(const TextDelta('buffered '));
          await Future<void>.delayed(Duration.zero);
          expect(notifier.debugHasPendingCoalescedDeltas, isTrue);

          disposing = true;
          expect(container.dispose, returnsNormally);
          expect(postDisposeNotifications, equals(0));
          await ctrl.close();
        },
      );
    },
  );
}
