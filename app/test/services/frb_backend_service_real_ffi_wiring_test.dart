import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/frb_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_control_and_handoff_ffi_bridge.dart';
import 'package:ferrislm_app/src/features/benchmark/models/model_benchmark_report.dart';
import 'package:ferrislm_app/src/rust/api/benchmark.dart' as frb_benchmark;
import 'package:ferrislm_app/src/rust/api/catalogue.dart' as frb_catalogue;
import 'package:ferrislm_app/src/rust/api/dto.dart' hide SlashCommandOutcome;
import 'package:ferrislm_app/src/rust/api/embedded_server.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:ferrislm_app/src/rust/api/personal_assistant.dart';
import 'package:ferrislm_app/src/rust/api/storage.dart';
import 'package:ferrislm_app/src/rust/api/training.dart';
import 'package:ferrislm_app/src/rust/frb_generated.dart';
import 'package:flutter_test/flutter_test.dart';

class _RecordingRustLibApi implements RustLibApi {
  int sendCallCount = 0;
  int cancelBenchmarkCallCount = 0;
  final List<String> dispatchedActionIds = <String>[];

  @override
  Stream<String> crateApiChatSend({
    required String conv,
    required UserInput input,
  }) {
    sendCallCount += 1;
    return const Stream<String>.empty();
  }

  @override
  Future<String> crateApiChatExecuteSlashCommandJson({
    required String convId,
    required String cmd,
  }) async {
    return jsonEncode(<String, Object?>{
      'kind': 'model_switched',
      'model_id': 'qwen3-8b-from-ffi ($convId:$cmd)',
    });
  }

  @override
  Stream<frb_benchmark.ModelBenchmarkEvent>
      crateApiBenchmarkRunModelBenchmarkStream({
    required frb_benchmark.ModelBenchmarkConfig config,
  }) async* {
    final ModelBenchmarkConfig domainCfg = config is DartModelBenchmarkConfig
        ? config.toDomain()
        : const ModelBenchmarkConfig(
            modelId: 'qwen3-4b',
            presetName: 'Quick 16-Token Probe',
            promptTokens: 32,
            decodeTokens: 16,
          );
    yield const DartModelBenchmarkEvent(
      ModelBenchmarkWarmupEvent(
        ModelBenchmarkPhaseProgress(
          phase: 'warmup',
          completedTokens: 4,
          totalTokens: 4,
          elapsedMs: 2.75,
          statusMessage: 'FFI warmup finished',
        ),
      ),
    );
    yield const DartModelBenchmarkEvent(
      ModelBenchmarkPrefillEvent(
        ModelBenchmarkPhaseProgress(
          phase: 'prefill',
          completedTokens: 32,
          totalTokens: 32,
          elapsedMs: 11.4,
          statusMessage: 'FFI prefill finished',
        ),
      ),
    );
    yield const DartModelBenchmarkEvent(
      ModelBenchmarkDecodeTokenEvent(
        index: 1,
        total: 16,
        tokenText: 'Rust',
        instantaneousTokPerS: 112.4,
        rssBytes: 419430400,
        vramBytes: 268435456,
      ),
    );
    yield DartModelBenchmarkEvent(
      ModelBenchmarkCompletedEvent(
        ModelBenchmarkReport(
          modelId: domainCfg.modelId,
          presetName: domainCfg.presetName,
          promptTokens: 32,
          decodeTokens: 1,
          warmupTokens: 4,
          prefillTokPerS: 2807.0,
          decodeTokPerS: 112.4,
          ttftMs: 11.4,
          itlP10Ms: 8.2,
          itlP50Ms: 8.9,
          itlP90Ms: 9.6,
          itlMpr: 1.08,
          gpuSaturationPct: 89.2,
          peakRssBytes: 419430400,
          peakVramBytes: 268435456,
          phaseBreakdown: const <PhaseBreakdownEntry>[],
          residencyReceipt: const ResidencyAndMemoryReceipt(
            residencyClass: 'Class D',
            streamMode: 'ZeroIo',
            expertHitRatePct: 100.0,
            slotPoolAdmittedSlots: 0,
            slotPoolCapacitySlots: 0,
            peakRssBytes: 419430400,
            rssBudgetBytes: 2147483648,
            peakVramBytes: 268435456,
            vramBudgetBytes: 1073741824,
          ),
          generatedPreview: 'Rust',
          markdownReceipt: '### FFI Benchmark Receipt',
          jsonReceipt: '{"source":"flm_ffi_benchmark"}',
        ),
      ),
    );
  }

  @override
  Future<bool> crateApiBenchmarkCancelModelBenchmark() async {
    cancelBenchmarkCallCount += 1;
    return true;
  }

  @override
  Future<List<HubModelSummaryDto>> crateApiModelHubSearchHubModels({
    required HubSearchRequestDto req,
  }) async {
    return <HubModelSummaryDto>[
      HubModelSummaryDto(
        repoId: 'Qwen/Qwen3-4B-MLX-4bit',
        author: 'Qwen',
        modelName: 'Qwen3-4B-MLX-4bit',
        downloads: BigInt.from(482910),
        likes: BigInt.from(1342),
        trendingScore: 91.7,
        parameterCount: 4020000000,
        formattedParams: '4.0B',
        estimatedDiskBytes: BigInt.from(2415919104),
        quantizationHint: '4-bit',
        pipelineTag: 'text-generation',
        tags: const <String>['safetensors', 'qwen3'],
        lastModified: '2026-09-20T12:00:00Z',
        isPinnedOfficial: true,
        compatibilityKind: FlmCompatibilityKindDto.supportedQuantized,
        compatibilityDetail: 'Ready (4-bit SafeTensors)',
        fitness: frb_catalogue.ModelFitnessDto(
          modelId: 'Qwen/Qwen3-4B-MLX-4bit',
          verdict: frb_catalogue.ModelFitVerdict.fit,
          badgeLabel: 'Fits comfortably',
          plannedContextLen: BigInt.from(8192),
          plannedPrefillChunk: BigInt.from(512),
          residentWeightBytes: BigInt.from(2415919104),
          kvCacheBytes: BigInt.from(268435456),
          totalPlannedBytes: BigInt.from(2684354560),
          availableBudgetBytes: BigInt.from(8589934592),
          shortfallBytes: BigInt.zero,
          recommendationRank: 0,
        ),
      ),
    ];
  }

  @override
  Future<String> crateApiKeybindingsDispatchKeyAction({
    required String actionId,
  }) async {
    dispatchedActionIds.add(actionId);
    return '{}';
  }

  void reset() {
    sendCallCount = 0;
    cancelBenchmarkCallCount = 0;
    dispatchedActionIds.clear();
  }

  @override
  dynamic noSuchMethod(Invocation invocation) => null;
}

void main() {
  final _RecordingRustLibApi mockApi = _RecordingRustLibApi();

  void ensureMockInitialized() {
    if (!RustLib.instance.initialized) {
      RustLib.initMock(api: mockApi);
    }
    mockApi.reset();
  }

  tearDown(() {
    FrbBackendFfiBindings.active = null;
    TrainingStudioFfiBindings.active = null;
    AdaptersFfiBindings.active = null;
    StorageAnalyzerFfiBindings.active = null;
    EmbeddedServerFfiBindings.active = null;
    PersonalAssistantFfiBindings.active = null;
    TurnControlAndHandoffFfiBridge.instance.bindRustFfi();
  });

  group('L139.A.1 — FrbBackendService Real FFI Wiring & Zero Fabrication', () {
    test(
      'frb_backend_service.dart and rust/api/*.dart contain zero pure-Dart fallback simulators',
      () {
        final String frbSrc = File(
          'lib/src/core/services/frb_backend_service.dart',
        ).readAsStringSync();
        expect(frbSrc.contains('_runDartFallbackBenchmark'), isFalse);
        expect(frbSrc.contains('88.5'), isFalse);
        expect(frbSrc.contains(' tok_\$i'), isFalse);
        expect(frbSrc.contains('512 * 1024 * 1024'), isFalse);
        expect(frbSrc.contains('384 * 1024 * 1024'), isFalse);
        expect(frbSrc.contains('downloads: 100000'), isFalse);
        expect(frbSrc.contains('likes: 250'), isFalse);
        expect(frbSrc.contains('trendingScore: 50.0'), isFalse);

        final String trainingSrc = File(
          'lib/src/rust/api/training.dart',
        ).readAsStringSync();
        expect(
            trainingSrc.contains('_evaluateRustStudioPlanContract'), isFalse);

        final String storageSrc = File(
          'lib/src/rust/api/storage.dart',
        ).readAsStringSync();
        expect(storageSrc.contains('_scanNativeWorkspaceRoots'), isFalse);

        final String embeddedSrc = File(
          'lib/src/rust/api/embedded_server.dart',
        ).readAsStringSync();
        expect(embeddedSrc.contains('_pairedMeshNodesStore'), isFalse);

        final String diagSrc = File(
          'lib/src/rust/api/diagnostics.dart',
        ).readAsStringSync();
        expect(diagSrc.contains('_deterministicCountTokens'), isFalse);

        final String paSrc = File(
          'lib/src/rust/api/personal_assistant.dart',
        ).readAsStringSync();
        expect(paSrc.contains('_personaStore'), isFalse);
        expect(paSrc.contains('_topicStore'), isFalse);
        expect(paSrc.contains('_heartbeatStore'), isFalse);
        expect(paSrc.contains('_skillsStore'), isFalse);
        expect(paSrc.contains('_webSandboxStore'), isFalse);
        expect(paSrc.contains('_channelsStore'), isFalse);

        final String sessionSrc = File(
          'lib/src/rust/api/session.dart',
        ).readAsStringSync();
        expect(sessionSrc.contains('_inMemoryConversationAdapters'), isFalse);

        for (final String relPath in <String>[
          'lib/src/rust/api/training.dart',
          'lib/src/rust/api/embedded_server.dart',
          'lib/src/rust/api/system.dart',
          'lib/src/rust/api/session.dart',
          'lib/src/rust/api/model.dart',
          'lib/src/rust/api/config.dart',
          'lib/src/rust/api/storage.dart',
          'lib/src/rust/api/state_bundle.dart',
          'lib/src/rust/api/workspace_inspect.dart',
          'lib/src/rust/api/catalogue.dart',
          'lib/src/rust/api/conversation.dart',
          'lib/src/rust/api/device_bridge.dart',
          'lib/src/rust/api/diagnostics.dart',
          'lib/src/rust/api/personal_assistant.dart',
          'lib/src/core/services/frb_chat_bridge.dart',
          'lib/src/core/services/frb_benchmark_bridge.dart',
          'lib/src/core/services/frb_catalogue_bridge.dart',
          'lib/src/core/services/turn_control_and_handoff_ffi_bridge.dart',
        ]) {
          final String src = File(relPath).readAsStringSync();
          for (final String tunnel in <String>[
            '__slash__:',
            '__benchmark_run__:',
            '__catalogue_search__:',
            '__catalogue__:',
            '__conversation_rpc__:',
            '__turn_control__:',
            '__diagnostics__:',
            '__device_bridge__:',
            '__personal_assistant__:',
            '__workspace_inspect__:',
            '__state_bundle__:',
            '__storage__:',
            '__training__:',
            '__embedded_server__:',
          ]) {
            expect(
              src.contains(tunnel),
              isFalse,
              reason: '$relPath must not use string-multiplexed tunnel $tunnel',
            );
          }
        }
      },
    );

    test(
      'FrbBackendService.initializeDefaultFrbBindings wires all FFI binding tables and TurnControlAndHandoffFfiBridge.instance',
      () {
        FrbBackendService.initializeDefaultFrbBindings();
        expect(FrbBackendFfiBindings.active, isNotNull);
        expect(TrainingStudioFfiBindings.active, isNotNull);
        expect(AdaptersFfiBindings.active, isNotNull);
        expect(StorageAnalyzerFfiBindings.active, isNotNull);
        expect(EmbeddedServerFfiBindings.active, isNotNull);
        expect(PersonalAssistantFfiBindings.active, isNotNull);
        expect(TurnControlAndHandoffFfiBridge.instance, isNotNull);
      },
    );

    test(
      'FrbBackendService fails loudly with StateError when RustLib is uninitialized and no FFI bindings are provided',
      () async {
        expect(RustLib.instance.initialized, isFalse);
        const FrbBackendService service = FrbBackendService();
        await expectLater(
          () => service.executeSlashCommandOnBackend('conv-1', '/status'),
          throwsA(isA<StateError>()),
        );
        await expectLater(
          () => service
              .runModelBenchmark(
                const ModelBenchmarkConfig(
                  modelId: 'qwen3-4b',
                  presetName: 'Quick',
                  promptTokens: 16,
                  decodeTokens: 8,
                ),
              )
              .toList(),
          throwsA(isA<StateError>()),
        );
        await expectLater(
          () => service.searchHubModelsOnBackend(
            const HubSearchRequestDto(query: 'qwen3', limit: 5),
          ),
          throwsA(isA<StateError>()),
        );
      },
    );

    test(
      '_FrbChatBridge.executeSlashCommand invokes executeSlashCommandJson and parses SlashCommandOutcome without calling frb_chat_ffi.send',
      () async {
        ensureMockInitialized();
        FrbBackendService.initializeDefaultFrbBindings();

        const FrbBackendService service = FrbBackendService();
        final SlashCommandOutcome outcome =
            await service.executeSlashCommandOnBackend(
          'conv-slash-1',
          '/model qwen3-8b',
        );

        expect(mockApi.sendCallCount, equals(0));
        expect(outcome, isA<SlashOutcomeModelSwitched>());
        expect(
          (outcome as SlashOutcomeModelSwitched).modelId,
          equals('qwen3-8b-from-ffi (conv-slash-1:/model qwen3-8b)'),
        );
      },
    );

    test(
      '_FrbBenchmarkBridge.runModelBenchmarkStream & cancelModelBenchmark delegate to FFI bindings with real metrics',
      () async {
        ensureMockInitialized();
        FrbBackendService.initializeDefaultFrbBindings();

        const FrbBackendService service = FrbBackendService();
        const ModelBenchmarkConfig cfg = ModelBenchmarkConfig(
          modelId: 'qwen3-4b-instruct',
          presetName: 'Quick 16-Token Probe',
          promptTokens: 32,
          decodeTokens: 16,
          warmupTokens: 4,
        );

        final List<ModelBenchmarkEvent> events =
            await service.runModelBenchmark(cfg).toList();
        expect(events.length, equals(4));
        expect(events[0], isA<ModelBenchmarkWarmupEvent>());
        expect(events[1], isA<ModelBenchmarkPrefillEvent>());
        expect(events[2], isA<ModelBenchmarkDecodeTokenEvent>());
        expect(events[3], isA<ModelBenchmarkCompletedEvent>());

        final ModelBenchmarkDecodeTokenEvent tokEv =
            events[2] as ModelBenchmarkDecodeTokenEvent;
        expect(tokEv.tokenText, equals('Rust'));
        expect(tokEv.instantaneousTokPerS, closeTo(112.4, 1e-6));
        expect(tokEv.rssBytes, equals(419430400));

        final ModelBenchmarkCompletedEvent doneEv =
            events[3] as ModelBenchmarkCompletedEvent;
        expect(doneEv.report.modelId, equals('qwen3-4b-instruct'));
        expect(doneEv.report.decodeTokPerS, closeTo(112.4, 1e-6));
        expect(doneEv.report.gpuSaturationPct, closeTo(89.2, 1e-6));

        final bool cancelled = await service.cancelModelBenchmark();
        expect(cancelled, isTrue);
        expect(mockApi.cancelBenchmarkCallCount, equals(1));
        expect(mockApi.dispatchedActionIds, isEmpty);
      },
    );

    test(
      '_FrbCatalogueBridge.searchHuggingfaceHub and inspectHuggingfaceRepoCompatibility return real FFI DTOs without fabricated counts',
      () async {
        ensureMockInitialized();
        FrbBackendService.initializeDefaultFrbBindings();

        const FrbBackendService service = FrbBackendService();
        final List<HubModelSummaryDto> models =
            await service.searchHubModelsOnBackend(
          const HubSearchRequestDto(query: 'qwen3', limit: 10),
        );

        expect(models, hasLength(1));
        expect(models.first.repoId, equals('Qwen/Qwen3-4B-MLX-4bit'));
        expect(models.first.downloads, equals(BigInt.from(482910)));
        expect(models.first.likes, equals(BigInt.from(1342)));
        expect(models.first.trendingScore, closeTo(91.7, 1e-6));
        expect(
          models.first.compatibilityKind,
          equals(FlmCompatibilityKindDto.supportedQuantized),
        );

        final FlmCompatibilityKindDto compat =
            await service.inspectHuggingfaceRepoCompatibility(
          'Qwen/Qwen3-4B-MLX-4bit',
        );
        expect(compat, equals(FlmCompatibilityKindDto.supportedQuantized));
      },
    );
  });
}
