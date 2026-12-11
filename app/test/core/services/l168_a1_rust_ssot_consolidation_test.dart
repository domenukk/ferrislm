import 'dart:convert';
import 'dart:io';

import 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge.dart';
import 'package:ferrislm_app/src/core/network/http_transport.dart';
import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_io.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_conversation_store.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_slash_executor.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/chat_workbench_shortcuts.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_routing_override_provider.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_token_counter.dart';
import 'package:ferrislm_app/src/features/model/models/model_fitness_dto.dart';
import 'package:ferrislm_app/src/features/project/domain/webpage_markdown_extractor.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_state.dart';
import 'package:ferrislm_app/src/features/settings/providers/toml_config_mutator.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart' show HubSearchRequestDto;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';

final class _FailingSlashBackend extends MockBackendService {
  _FailingSlashBackend()
      : super(
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
        );

  @override
  Future<SlashCommandOutcome> executeSlashCommand(
    String convId,
    String cmd,
  ) async {
    throw RemoteBackendHttpException(
      uri: Uri.parse('https://api.openai.com/v1/flm/slash'),
      statusCode: 404,
      body: '{"error":"Not Found"}',
    );
  }
}

final class _FailingHttpTransport implements HttpTransport {
  @override
  Future<HttpResponseData> get(
    Uri uri, {
    Map<String, String>? headers,
  }) async {
    return const HttpResponseData(
      statusCode: 503,
      body: '{"error":"upstream hub unavailable"}',
    );
  }

  @override
  Future<HttpResponseData> post(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) =>
      get(uri, headers: headers);

  @override
  Future<HttpResponseData> put(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) =>
      get(uri, headers: headers);

  @override
  Stream<String> streamSse(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) =>
      const Stream<String>.empty();
}

final class _SlashErrorEnvelopeTransport implements HttpTransport {
  final String responseBody;

  const _SlashErrorEnvelopeTransport(this.responseBody);

  @override
  Future<HttpResponseData> get(
    Uri uri, {
    Map<String, String>? headers,
  }) async =>
      HttpResponseData(statusCode: 200, body: responseBody);

  @override
  Future<HttpResponseData> post(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async =>
      HttpResponseData(statusCode: 200, body: responseBody);

  @override
  Future<HttpResponseData> put(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async =>
      HttpResponseData(statusCode: 200, body: responseBody);

  @override
  Stream<String> streamSse(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) =>
      const Stream<String>.empty();
}

void main() {
  tearDown(() {
    DynamicLibraryChatRuntimeService.instance.resetForTesting();
    RustMarkdownBridge.debugOverrideTerminalDispatchJson = null;
    debugOverrideCatalogueRpcJson = null;
    debugOverrideModelFitnessEvaluator = null;
    debugOverridePreAgentScheduleHook = null;
    debugOverrideParseTurnRoutingDirective = null;
    ComposerTokenCounter.ffiCountTokensOverride = null;
    BackendServiceSlashAndRuntimeCatalog.ffiSlashCommandEvaluatorOverride =
        null;
    ClientAgenticRunHelper.ffiToolCallParserOverride = null;
  });

  group('L168.A.1 — Eliminate Dart-Side Reimplementations of Rust Logic', () {
    test(
      '1. Zero rust_markdown_fallback_*.dart files exist and extractReaderModeMarkdown routes through Rust flm-markdown',
      () {
        final Directory markdownDir = Directory('lib/src/core/markdown');
        expect(markdownDir.existsSync(), isTrue);
        final List<String> fallbackFiles = markdownDir
            .listSync()
            .whereType<File>()
            .map((File f) => f.uri.pathSegments.last)
            .where((String name) => name.startsWith('rust_markdown_fallback_'))
            .toList();
        expect(fallbackFiles, isEmpty);

        final WebpageMarkdownDocument doc = extractReaderModeMarkdown(
          url: 'https://docs.rs/tokio',
          rawBody: '<html><head><title>Tokio Runtime</title></head>'
              '<body><script>window.evil()</script>'
              '<article><h1>Tokio Runtime</h1><p>Async Rust I/O.</p></article>'
              '</body></html>',
        );
        expect(doc.title, equals('Tokio Runtime'));
        expect(doc.fileName, equals('docs_rs_tokio_runtime.md'));
        expect(doc.markdown, contains('# Tokio Runtime'));
        expect(doc.markdown, contains('Async Rust I/O.'));
        expect(doc.markdown, isNot(contains('window.evil')));
      },
    );

    test(
      '2. evaluateModelFitness and recommendModelsForRamBytes route through Rust FFI and ModelFitnessDto.fromRustJson',
      () {
        final String rawJson = evaluateModelFitnessJson(
          modelId: 'qwen3.5-4b',
          weightBytes: 2650000000,
          numHiddenLayers: 36,
          availableRamBytes: 8 * 1024 * 1024 * 1024,
        );
        final ModelFitnessDto dto = ModelFitnessDto.fromRustJson(rawJson);
        expect(dto.modelId, equals('qwen3.5-4b'));
        expect(dto.verdict, equals(ModelFitVerdict.fit));
        expect(dto.badgeLabel, equals(fitBadgeComfortable));
        expect(dto.shortfallBytes, equals(0));

        // Verify debugOverrideCatalogueRpcJson intercepts evaluateModelFitness & recommendModelsForRamBytes
        final List<String> ops = <String>[];
        debugOverrideCatalogueRpcJson = (Map<String, Object?> req) {
          final String op = (req['op'] ?? '').toString();
          ops.add(op);
          if (op == 'evaluate_model_fitness') {
            return jsonEncode(<String, Object?>{
              'model_id': req['model_id'],
              'verdict': 'tight',
              'badge_label': fitBadgeTight,
              'planned_context_len': 2048,
              'planned_prefill_chunk': 512,
              'resident_weight_bytes': 3100000000,
              'kv_cache_bytes': 134217728,
              'total_planned_bytes': 3300000000,
              'available_budget_bytes': 4000000000,
              'shortfall_bytes': 0,
              'recommendation_rank': 0,
            });
          }
          return jsonEncode(<String, Object?>{
            'models': <Map<String, Object?>>[
              <String, Object?>{
                'model_id': 'edge0-8b',
                'verdict': 'fit',
                'badge_label': fitBadgeComfortable,
                'planned_context_len': 8192,
                'planned_prefill_chunk': 2048,
                'resident_weight_bytes': 4500000000,
                'kv_cache_bytes': 268435456,
                'total_planned_bytes': 4900000000,
                'available_budget_bytes': 12000000000,
                'shortfall_bytes': 0,
                'recommendation_rank': 0,
              },
            ],
          });
        };

        final ModelFitnessDto customDto = evaluateModelFitness(
          modelId: 'edge0-35b',
          weightBytes: 19250000000,
          availableRamBytes: 8 * 1024 * 1024 * 1024,
        );
        expect(customDto.verdict, equals(ModelFitVerdict.tight));
        expect(customDto.plannedContextLen, equals(2048));

        final List<ModelFitnessDto> ranked = recommendModelsForRamBytes(
          candidates: const <ModelFitnessCandidateDto>[
            ModelFitnessCandidateDto(
              modelId: 'edge0-8b',
              weightBytes: 4500000000,
            ),
          ],
          availableRamBytes: 16 * 1024 * 1024 * 1024,
        );
        expect(ranked, hasLength(1));
        expect(ranked.single.modelId, equals('edge0-8b'));
        expect(
          ops,
          equals(<String>[
            'evaluate_model_fitness',
            'recommend_models_for_ram_bytes',
          ]),
        );

        final String source = File(
          'lib/src/features/model/models/model_fitness_dto.dart',
        ).readAsStringSync();
        expect(source.contains('_fitFootprintToBudget'), isFalse);
        expect(source.contains('_evalPlannedCacheFootprint'), isFalse);
        expect(source.contains('_inferFitnessArchetype'), isFalse);
      },
    );

    test(
      '3. ComposerRoutingOverrideNotifier.scheduleTurnWithPreAgent and resolveTurnBinding route through Rust FFI pre-agent hook',
      () async {
        final ComposerRoutingOverrideNotifier notifier =
            ComposerRoutingOverrideNotifier();

        final TurnScheduleTraceProvenance fastTrace =
            await notifier.scheduleTurnWithPreAgent(userRequest: 'Hello there');
        expect(fastTrace.answeredDirectlyByPreAgent, isTrue);
        expect(fastTrace.finalTier, equals('tiny'));

        notifier.setPolicy(
          ComposerRoutingPolicy.forceCloudWithPreAgent,
        );
        final ({String modelId, String reason}) cloudBinding =
            notifier.resolveTurnBinding(
          prompt:
              'Design a multi-stage distributed consensus protocol with formal liveness invariants and raft log compaction.',
          hasAttachments: true,
          explicitOverride: null,
          defaultModelId: 'edge0-8b',
          tierRoster: const <String, String?>{
            'tiny': 'qwen3.5-0.8b',
            'small_cloud': 'cloud:google/gemini-2.5-flash',
          },
        );
        expect(
          cloudBinding.modelId,
          equals('cloud:google/gemini-2.5-flash'),
        );
        expect(cloudBinding.reason, equals('Auto · Cloud'));

        final String routingSource = File(
          'lib/src/features/composer/providers/composer_routing_override_provider.dart',
        ).readAsStringSync();
        expect(routingSource.contains('RegExp'), isFalse);
      },
    );

    test(
      '4. ComposerTokenCounter.countTokensBpe routes through Rust FFI tokenizer with zero (length / 4).ceil() heuristic',
      () {
        expect(ComposerTokenCounter.countTokensBpe(''), equals(0));
        expect(
          ComposerTokenCounter.countTokensBpe(
            'fn main() { println!("hello_world"); }',
          ),
          equals(11),
        );

        final String tokenCounterSource = File(
          'lib/src/features/composer/providers/composer_token_counter.dart',
        ).readAsStringSync();
        expect(tokenCounterSource.contains('RegExp'), isFalse);
        expect(tokenCounterSource.contains('_subwordChunkByteStride'), isFalse);
      },
    );

    test(
      '5. SettingsState.fromDto and TomlConfigMutator use ConfigOverviewDto projection and zero-RegExp section mutation',
      () {
        final base = TomlConfigMutator.defaultDto();
        final String mutatedToml = TomlConfigMutator.upsertSectionKey(
          base.tomlText,
          'memory',
          'max_rss_gib',
          '24',
        );
        final updatedDto = TomlConfigMutator.copyDto(
          base,
          tomlText: mutatedToml,
          allowedModels: const <String>['edge0-8b', 'qwen3.5-4b'],
          ttsResponseMode: 'always_enabled',
        );
        final SettingsState state = SettingsState.fromDto(updatedDto);
        expect(state.maxRssGib, equals(24));
        expect(state.allowedModels, equals(<String>['edge0-8b', 'qwen3.5-4b']));
        expect(
          updatedDto.tomlText,
          contains('allowed_models = ["edge0-8b", "qwen3.5-4b"]'),
        );
        expect(
          updatedDto.tomlText,
          contains('tts_response_mode = "always_enabled"'),
        );

        final String stateSource = File(
          'lib/src/features/settings/models/settings_state.dart',
        ).readAsStringSync();
        final String mutatorSource = File(
          'lib/src/features/settings/data/toml_config_mutator.dart',
        ).readAsStringSync();
        expect(stateSource.contains('_projectToml'), isFalse);
        expect(stateSource.contains('_TomlProjection'), isFalse);
        expect(mutatorSource.contains('RegExp'), isFalse);
        expect(mutatorSource.contains('privacy.redact_secrets'), isFalse);
        expect(mutatorSource.contains('resources.max_rss_gib'), isFalse);
        expect(mutatorSource.contains('foreground_first'), isFalse);
        final Set<String> defaultToolNames =
            TomlConfigMutator.defaultBuiltinTools.map((e) => e.name).toSet();
        for (final String legacySynonym in const <String>[
          'glob',
          'grep',
          'http_fetch',
          'read_file',
          'write_file',
          'fs_read',
          'fs_write',
        ]) {
          expect(
            defaultToolNames.contains(legacySynonym),
            isFalse,
            reason:
                'Legacy synonym tool "$legacySynonym" must not be in defaultBuiltinTools',
          );
        }
      },
    );

    test(
      '6. executeSlashCommand and extractToolCallsOutcome route through FFI / backend hooks without RegExp',
      () async {
        final MockBackendService mockBackend = MockBackendService.instant();
        final SlashCommandOutcome clearOutcome =
            await mockBackend.executeSlashCommand('conv-1', '/clear');
        expect(clearOutcome, isA<SlashOutcomeClear>());

        bool customParserInvoked = false;
        ClientAgenticRunHelper.ffiToolCallParserOverride = (String text) {
          customParserInvoked = true;
          return const ClientToolCallParseOutcome(
            calls: <ClientParsedToolCall>[
              ClientParsedToolCall(
                name: 'read_file',
                argumentsJson: '{"path":"Cargo.toml"}',
                arguments: <String, Object?>{'path': 'Cargo.toml'},
              ),
            ],
            malformedBlocks: <String>[],
          );
        };
        final ClientToolCallParseOutcome overridden =
            ClientAgenticRunHelper.extractToolCallsOutcome(
          '<tool_call>{"name":"read_file","arguments":{"path":"Cargo.toml"}}</tool_call>',
        );
        expect(customParserInvoked, isTrue);
        expect(overridden.calls.single.name, equals('read_file'));

        final String slashSource = File(
          'lib/src/core/services/slash_command_evaluator.dart',
        ).readAsStringSync();
        final String helperSource = File(
          'lib/src/core/services/client_agentic_run_helper.dart',
        ).readAsStringSync();
        expect(slashSource.contains('MockBackendService'), isFalse);
        expect(slashSource.contains('evaluateLocalSlashCommand'), isFalse);
        expect(slashSource.contains('RegExp'), isFalse);
        expect(helperSource.contains('RegExp'), isFalse);
      },
    );

    test(
      '7. Zero mock_backend_* or mock_inference_script.dart files remain in app/lib/src/core/services/',
      () {
        final Directory servicesDir = Directory('lib/src/core/services');
        final List<String> remainingMocks = servicesDir
            .listSync()
            .whereType<File>()
            .map((File f) => f.uri.pathSegments.last)
            .where((String name) => name.startsWith('mock_'))
            .toList();
        expect(remainingMocks, isEmpty);

        expect(
          File('test/helpers/mock_backend_service.dart').existsSync(),
          isTrue,
        );
        expect(
          File('test/helpers/mock_backend_fixtures.dart').existsSync(),
          isTrue,
        );
        expect(
          File('test/helpers/mock_inference_script.dart').existsSync(),
          isTrue,
        );
      },
    );

    test(
      '8. Gate R (Finding 3): inline slash turn catches backend errors into ChatState.errorMessage, RemoteBackendService rethrows hub search failures, and WebGpuWorkerSlashExecutor propagates /fork errors & rejects fake /btw stubs',
      () async {
        final _FailingSlashBackend failingBackend = _FailingSlashBackend();
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(failingBackend),
          ],
        );
        addTearDown(container.dispose);

        await container
            .read(chatProvider.notifier)
            .sendMessage('/nonexistent_slash', const []);
        final String? slashErr = container.read(chatProvider).errorMessage;
        expect(
          slashErr,
          isNotNull,
          reason:
              'Inline slash error must be captured into ChatState.errorMessage without crashing uncaught',
        );
        expect(slashErr, contains('404'));

        final RemoteBackendService remote = RemoteBackendService(
          baseUrl: 'https://hub-proxy.example.com',
          transport: _FailingHttpTransport(),
        );
        await expectLater(
          () => remote.searchHubModelsOnBackend(
            const HubSearchRequestDto(
              query: 'ferrislm',
              limit: 5,
            ),
          ),
          throwsA(isA<RemoteBackendHttpException>()),
          reason:
              'RemoteBackendService must surface HTTP failures from Hub search instead of silently returning []',
        );

        final WebGpuWorkerConversationStore convStore =
            WebGpuWorkerConversationStore(<String, Object?>{});
        final String convId = await convStore.create('default');
        BackendServiceSlashAndRuntimeCatalog.ffiSlashCommandEvaluatorOverride =
            (String cid, String cmd) async {
          if (cmd.startsWith('/fork')) {
            return SlashCommandOutcome.forked(
              newConversationId: 'stale_uncreated_id',
              sourceConversationId: cid,
              reusedPrefixTokens: 0,
            );
          }
          return const SlashCommandOutcome.btwAnswered(
            question: 'What is 2+2?',
            answer: '',
            reusedPrefixTokens: 0,
            reprefilledHistoryTokens: 0,
          );
        };

        await expectLater(
          () => WebGpuWorkerSlashExecutor.execute(
            convId: convId,
            cmd: '/fork',
            convStore: convStore,
            onSelectModel: (_) {},
            setBranch: (_, __) async {},
            forkConversation: ({required String id, String? title}) async {
              throw StateError('OPFS quota exceeded during fork');
            },
          ),
          throwsStateError,
          reason:
              'WebGpuWorkerSlashExecutor must propagate fork errors instead of returning stale fork outcomes',
        );

        await expectLater(
          () => WebGpuWorkerSlashExecutor.execute(
            convId: convId,
            cmd: '/btw What is 2+2?',
            convStore: convStore,
            onSelectModel: (_) {},
            setBranch: (_, __) async {},
            forkConversation: ({required String id, String? title}) async => id,
          ),
          throwsUnsupportedError,
          reason:
              'WebGpuWorkerSlashExecutor must fail loudly for uninitialized /btw instead of fabricating an answer',
        );

        addTearDown(() {
          RustMarkdownBridge.debugOverrideTerminalDispatchJson = null;
        });
        RustMarkdownBridge.debugOverrideTerminalDispatchJson = (_) =>
            jsonEncode(
              const <String, Object?>{
                'type': 'terminal_rpc_error',
                'status': 'error',
                'error': 'unrecognized or malformed web terminal RPC request',
              },
            );
        expect(
          RustMarkdownBridge.tryDispatchTerminalRpc(<String, Object?>{
            'type': 'parse_turn_routing_directive',
            'cloud_policy': 'disable_cloud',
          }),
          isNull,
          reason:
              'RustMarkdownBridge.tryDispatchTerminalRpc must reject terminal_rpc_error payloads instead of returning a map that wipes disable_cloud',
        );
      },
    );

    test(
      '9. Gate R (Round-2 Area 3a & 3c): ComposerRoutingOverrideNotifier deterministic fallback preserves disable_cloud & pinModelId without FFI/WASM, and RemoteBackendService rejects HTTP-200 slash error envelopes',
      () async {
        ComposerTokenCounter.ffiCountTokensOverride =
            (String text) => text.trim().isEmpty ? 0 : 128;
        DynamicLibraryChatRuntimeService.instance
            .debugSimulateNoNativeLibraryForTesting();
        RustMarkdownBridge.debugOverrideTerminalDispatchJson = null;

        final ComposerRoutingOverrideNotifier notifier =
            ComposerRoutingOverrideNotifier();
        notifier.setPolicy(ComposerRoutingPolicy.disableCloud);

        final ({String modelId, String reason}) localBinding =
            notifier.resolveTurnBinding(
          prompt:
              'Explain multi-stage MoE routing invariants without using any cloud backend.',
          hasAttachments: false,
          explicitOverride: null,
          defaultModelId: 'edge0-8b',
          tierRoster: const <String, String?>{
            'tiny': 'qwen3.5-0.8b',
            'large': 'edge0-35b',
            'small_cloud': 'cloud:google/gemini-2.5-flash',
          },
        );
        expect(localBinding.modelId, equals('edge0-35b'));
        expect(localBinding.reason, equals('Auto · Local Deep'));

        final TurnScheduleTraceProvenance localTrace =
            await notifier.scheduleTurnWithPreAgent(
          userRequest: 'Analyze local memory residency',
          estimatedPromptTokens: 96,
        );
        expect(localTrace.finalTier, equals('large'));

        notifier.setPolicy(
          ComposerRoutingPolicy.pin,
          pinnedModelId: 'cloud:openai/gpt-4.1',
        );
        final ({String modelId, String reason}) pinnedBinding =
            notifier.resolveTurnBinding(
          prompt: 'Short prompt',
          hasAttachments: false,
          explicitOverride: null,
          defaultModelId: 'edge0-8b',
        );
        expect(pinnedBinding.modelId, equals('cloud:openai/gpt-4.1'));
        expect(pinnedBinding.reason, equals('Pinned'));

        final RemoteBackendService statusErrRemote = RemoteBackendService(
          baseUrl: 'https://remote-serve.example.com',
          transport: const _SlashErrorEnvelopeTransport(
            '{"status":"error","error":"slash command failed on backend"}',
          ),
        );
        await expectLater(
          () => statusErrRemote.executeSlashCommand('conv-1', '/undo'),
          throwsA(isA<RemoteBackendPayloadException>()),
          reason:
              'HTTP 200 with {"status":"error"} must throw RemoteBackendPayloadException instead of blank SlashOutcomeMessage',
        );

        final RemoteBackendService rpcErrRemote = RemoteBackendService(
          baseUrl: 'https://remote-serve.example.com',
          transport: const _SlashErrorEnvelopeTransport(
            '{"type":"terminal_rpc_error","error":"unrecognized slash RPC"}',
          ),
        );
        await expectLater(
          () => rpcErrRemote.executeSlashCommand('conv-1', '/rewind 1'),
          throwsA(isA<RemoteBackendPayloadException>()),
          reason:
              'HTTP 200 with {"type":"terminal_rpc_error"} must throw RemoteBackendPayloadException',
        );
      },
    );

    testWidgets(
      '10. Gate R (Round-2 Area 3b): UI slash shortcut callers (triggerUndoTurn, triggerRedoTurn) catch backend errors into ChatState.errorMessage without uncaught crash',
      (WidgetTester tester) async {
        final _FailingSlashBackend failingBackend = _FailingSlashBackend();
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(failingBackend),
          ],
        );
        addTearDown(container.dispose);

        late WidgetRef capturedRef;
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Consumer(
                builder: (BuildContext context, WidgetRef ref, _) {
                  capturedRef = ref;
                  return const SizedBox.shrink();
                },
              ),
            ),
          ),
        );

        await ChatWorkbenchKeyHandler.triggerUndoTurn(capturedRef, 'conv-err');
        expect(tester.takeException(), isNull);
        expect(container.read(chatProvider).errorMessage, contains('404'));

        container.read(chatProvider.notifier).clearError(convId: 'conv-err');
        await ChatWorkbenchKeyHandler.triggerRedoTurn(capturedRef, 'conv-err');
        expect(tester.takeException(), isNull);
        expect(container.read(chatProvider).errorMessage, contains('404'));
      },
    );

    test(
      '11. Gate R (Round-2 Dart & Worker Wiring): FrbBackendService.init avoids duplicate DesktopLifecycleManager, evaluateSlashCommandViaFfi surfaces {ok:false,error:...} on parse errors & /btw, and /plan forwards to Web Worker',
      () async {
        // 1. Deliverable 1: FrbBackendService.init delegates desktop lifecycle exclusively to main.dart configureDesktopLifecycle.
        final String frbSource = File(
          'lib/src/core/services/frb_backend_service.dart',
        ).readAsStringSync();
        expect(frbSource.contains('DesktopLifecycleManager'), isFalse);
        expect(frbSource.contains('desktop_lifecycle.dart'), isFalse);

        // 2. Deliverable 3a: WASM `slash_command` returning `{"ok":false,"error":"..."}` (without `status: "error"`)
        //    on both parse errors and `/btw` surfaces `workerResp['error']` loudly instead of misreporting
        //    "Rust slash command runtime is not initialized".
        DynamicLibraryChatRuntimeService.instance
            .debugSimulateNoNativeLibraryForTesting();
        RustMarkdownBridge.debugOverrideTerminalDispatchJson = (String reqRaw) {
          final Map<String, dynamic> req =
              jsonDecode(reqRaw) as Map<String, dynamic>;
          if (req['type'] != 'slash_command') {
            return null;
          }
          final String command = (req['command'] as String? ?? '').trim();
          if (command.startsWith('/btw')) {
            return jsonEncode(const <String, Object?>{
              'ok': false,
              'error':
                  '`/btw` side-question execution requires an active model inference backend (question: What is WebGPU?)',
            });
          }
          if (command == '/plan' || command == '/plan on') {
            return jsonEncode(const <String, Object?>{
              'kind': 'plan_mode_changed',
              'enabled': true,
              'approved': false,
            });
          }
          if (command == '/plan off') {
            return jsonEncode(const <String, Object?>{
              'kind': 'plan_mode_changed',
              'enabled': false,
              'approved': false,
            });
          }
          return jsonEncode(<String, Object?>{
            'ok': false,
            'error': 'unknown slash command `$command`',
          });
        };

        await expectLater(
          () => BackendServiceSlashAndRuntimeCatalog.evaluateSlashCommandViaFfi(
            'conv-web-1',
            '/unknown_slash',
          ),
          throwsA(
            isA<StateError>().having(
              (StateError e) => e.message,
              'message',
              allOf(
                contains('unknown slash command `/unknown_slash`'),
                isNot(
                    contains('Rust slash command runtime is not initialized')),
              ),
            ),
          ),
        );

        await expectLater(
          () => BackendServiceSlashAndRuntimeCatalog.evaluateSlashCommandViaFfi(
            'conv-web-1',
            '/btw What is WebGPU?',
          ),
          throwsA(
            isA<StateError>().having(
              (StateError e) => e.message,
              'message',
              allOf(
                contains(
                    '`/btw` side-question execution requires an active model inference backend'),
                isNot(
                    contains('Rust slash command runtime is not initialized')),
              ),
            ),
          ),
        );

        // 3. Deliverable 3b: Toggling `/plan` forwards `slash_command` to the Dedicated Web Worker
        //    and worker SSOT overlay replies do not poison BrowserModelVerdict.
        final InMemoryWorkerRpcTransport workerTransport =
            InMemoryWorkerRpcTransport(
          onRequest: (
            Map<String, dynamic> req,
            void Function(Map<String, dynamic>) emit,
          ) {
            if (req['type'] == 'slash_command') {
              final String cmd = (req['command'] as String? ?? '').trim();
              emit(<String, dynamic>{
                'kind': 'plan_mode_changed',
                'enabled': cmd == '/plan on',
                'approved': false,
              });
            }
          },
        );
        final WebGpuWorkerBackendService webService =
            WebGpuWorkerBackendService(
          transport: workerTransport,
          defaultModelId: 'edge0-8b',
        );
        addTearDown(webService.dispose);

        final SlashCommandOutcome planOnOutcome =
            await webService.executeSlashCommand('conv-plan-1', '/plan');
        expect(
          planOnOutcome,
          isA<SlashOutcomePlanModeChanged>()
              .having((SlashOutcomePlanModeChanged o) => o.enabled, 'enabled',
                  isTrue)
              .having((SlashOutcomePlanModeChanged o) => o.approved, 'approved',
                  isFalse),
        );
        final SlashCommandOutcome planOffOutcome =
            await webService.executeSlashCommand('conv-plan-1', '/plan off');
        expect(
          planOffOutcome,
          isA<SlashOutcomePlanModeChanged>().having(
              (SlashOutcomePlanModeChanged o) => o.enabled, 'enabled', isFalse),
        );

        final List<Map<String, dynamic>> forwardedSlashReqs = workerTransport
            .sentRequests
            .where((Map<String, dynamic> r) => r['type'] == 'slash_command')
            .toList();
        expect(forwardedSlashReqs, hasLength(2));
        expect(forwardedSlashReqs[0]['conv_id'], equals('conv-plan-1'));
        expect(forwardedSlashReqs[0]['command'], equals('/plan on'));
        expect(forwardedSlashReqs[1]['conv_id'], equals('conv-plan-1'));
        expect(forwardedSlashReqs[1]['command'], equals('/plan off'));
        expect(
          webService.evaluateModelVerdict().status,
          isNot(equals(BrowserModelVerdictStatus.workerUnavailable)),
        );
      },
    );
  });
}
