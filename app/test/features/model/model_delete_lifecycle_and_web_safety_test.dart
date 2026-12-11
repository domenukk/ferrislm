import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:ferrislm_app/src/core/platform/android_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/services/slash_command_evaluator.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/presentation/empty_chat_onboarding_coordinator.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/chat/providers/turn_queue_provider.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_routing_override_provider.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/presentation/cloud_tier_controls.dart';
import 'package:ferrislm_app/src/features/model/providers/host_disk_probe_io.dart'
    as disk_probe_io;
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/settings/data/autoresume_policy.dart';
import 'package:ferrislm_app/src/features/settings/data/browser_config_storage.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_state.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart' hide SlashCommandOutcome;
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';
import '../../support/opfs_worker_simulator.dart';

const int _kGib = 1024 * 1024 * 1024;
const String _kQwen08Alias = 'qwen3.5-0.8b';
const String _kQwen08Repo = 'mlx-community/Qwen3.5-0.8B-MLX-4bit';
const String _kQwen08Folder = 'mlx-community__Qwen3.5-0.8B-MLX-4bit';
const String _kCloudGeminiId = 'cloud:google/gemini-2.5-pro';
const UnifiedTierCatalogueState _kEmptyTierState = UnifiedTierCatalogueState(
  activeTierRoster: <ModelTierSlotOption, String?>{},
  cloudCatalogueModels: <String, String>{},
  subagentTierMatrix: <String, ModelTierSlotOption>{},
);

ModelFitnessDto _stubFitnessEvaluator({
  required String modelId,
  required int weightBytes,
  int? numHiddenLayers,
  required int availableRamBytes,
}) =>
    ModelFitnessDto(
      modelId: modelId,
      verdict: ModelFitVerdict.fit,
      badgeLabel: 'Fits comfortably',
      plannedContextLen: 4096,
      plannedPrefillChunk: 512,
      residentWeightBytes: weightBytes,
      kvCacheBytes: 0,
      totalPlannedBytes: weightBytes,
      availableBudgetBytes: availableRamBytes,
      shortfallBytes: 0,
      recommendationRank: 0,
    );

final class _RecordingWorkManagerBridge extends AndroidWorkManagerBridge {
  final List<String> cancelledIds = <String>[];

  @override
  Future<AndroidWorkManagerOutcome> cancelModelDownload(String modelId) async {
    cancelledIds.add(modelId);
    return const AndroidWorkManagerAccepted();
  }
}

final class _GateableDeleteBackend extends MockBackendService {
  final List<String> deleteCalls = <String>[];
  Completer<void>? deleteGate;
  Object? deleteError;

  _GateableDeleteBackend({required super.catalogue});

  @override
  Future<void> deleteModel(String id) async {
    deleteCalls.add(id);
    final Completer<void>? gate = deleteGate;
    if (gate != null) {
      await gate.future;
    }
    final Object? err = deleteError;
    if (err != null) {
      throw err;
    }
    await super.deleteModel(id);
  }
}

void main() {
  group('Track 4: Model identity matching & WebGPU protocol normalization', () {
    test(
      'matchesModelKey resolves aliases, owner__repo, opfs://, and rejects cross-owner/path collisions',
      () {
        expect(
          ModelManagerNotifier.matchesModelKey(_kQwen08Alias, _kQwen08Repo),
          isTrue,
        );
        expect(
          ModelManagerNotifier.matchesModelKey(_kQwen08Repo, _kQwen08Alias),
          isTrue,
        );
        expect(
          ModelManagerNotifier.matchesModelKey(_kQwen08Folder, _kQwen08Repo),
          isTrue,
        );
        expect(
          ModelManagerNotifier.matchesModelKey(
            'opfs://models/$_kQwen08Repo',
            _kQwen08Alias,
          ),
          isTrue,
        );
        expect(
          ModelManagerNotifier.matchesModelKey(
            'Edge0__Edge0-8B-A1B-preview',
            'Edge0-8B-A1B-preview',
          ),
          isTrue,
        );
        expect(
          ModelManagerNotifier.matchesModelKey(
            'ownerA/Qwen3-4B',
            'ownerB/Qwen3-4B',
          ),
          isFalse,
          reason: 'Distinct repo owners must never match by final segment',
        );
        expect(
          ModelManagerNotifier.matchesModelKey(
            '/dirA/model.gguf',
            '/dirB/model.gguf',
          ),
          isFalse,
          reason: 'Distinct filesystem paths must never match by basename',
        );
      },
    );

    test(
      'WebGpuWorkerProtocol.resolveHubRepo normalizes owner__repo and opfs://models/',
      () {
        expect(
          WebGpuWorkerProtocol.resolveHubRepo(_kQwen08Folder),
          equals(_kQwen08Repo),
        );
        expect(
          WebGpuWorkerProtocol.resolveHubRepo('opfs://models/$_kQwen08Repo'),
          equals(_kQwen08Repo),
        );
        expect(
          WebGpuWorkerProtocol.resolveHubRepo('opfs://models/$_kQwen08Folder'),
          equals(_kQwen08Repo),
        );
        expect(
          WebGpuWorkerProtocol.resolveHubRepo('org__custom-model'),
          equals('org/custom-model'),
        );
        expect(
          WebGpuWorkerProtocol.resolveHubRepo('org__custom-model__Q4_K_M'),
          equals('org/custom-model:Q4_K_M'),
        );
        expect(
          ModelManagerNotifier.matchesModelKey(
            'org__custom-model__Q4_K_M',
            'org/custom-model:Q4_K_M',
          ),
          isTrue,
        );
        expect(
          ModelManagerNotifier.matchesModelKey(
            'org__custom-model__Q4_K_M',
            'org/custom-model',
          ),
          isFalse,
        );
      },
    );
  });

  group(
      'Track 4: WebGpuWorkerBackendService delete, duplicate download & /model',
      () {
    test(
      'deleteModel awaits model_deleted, clears selected/initialized/OPFS state, and skips cloud:* RPC',
      () async {
        final Completer<void> workerDeleteAckGate = Completer<void>();
        int? deleteReqId;
        String? deleteRepo;
        void Function(Map<String, dynamic>)? deleteEmit;

        final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
          onRequest: (
            Map<String, dynamic> req,
            void Function(Map<String, dynamic>) emit,
          ) async {
            final WorkerRequestMessage parsed =
                WorkerRequestMessage.fromJson(req);
            if (parsed is WorkerRequestInitialize) {
              emit(
                const WorkerResponseMessage.initResult(success: true).toJson(),
              );
            } else if (parsed
                case WorkerRequestDeleteOpfsModel(
                  :final int requestId,
                  :final String repoId,
                )) {
              deleteReqId = requestId;
              deleteRepo = repoId;
              deleteEmit = emit;
              unawaited(
                workerDeleteAckGate.future.then((_) {
                  emit(
                    WorkerResponseMessage.modelDeleted(
                      requestId: requestId,
                      repoId: repoId,
                    ).toJson(),
                  );
                }),
              );
            }
          },
        );
        final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
          transport: transport,
          storage: <String, Object?>{},
          enableOpfsChatStore: false,
        );
        addTearDown(() {
          service.dispose();
          transport.dispose();
        });

        // Cloud config delete must NEVER emit delete_opfs_model RPC.
        await service.deleteModel(_kCloudGeminiId);
        expect(
          transport.sentRequests.where(
            (Map<String, dynamic> r) => r['type'] == 'delete_opfs_model',
          ),
          isEmpty,
        );

        service.selectVerifiedModel(_kQwen08Alias, sizeBytes: 625229487);
        await service.loadModel(_kQwen08Alias);
        expect(service.selectedModelId, equals(_kQwen08Repo));
        expect(service.initializedModelId, equals(_kQwen08Repo));
        expect(service.downloadNotifier.currentState.isVerifiedInOpfs, isTrue);

        bool deleteResolved = false;
        final Future<void> deleteFuture =
            service.deleteModel(_kQwen08Alias).then((_) {
          deleteResolved = true;
        });
        await Future<void>.delayed(Duration.zero);

        expect(deleteResolved, isFalse,
            reason: 'deleteModel must await model_deleted confirmation');
        expect(deleteReqId, isNotNull);
        expect(deleteRepo, equals(_kQwen08Repo));
        expect(deleteEmit, isNotNull);

        workerDeleteAckGate.complete();
        await deleteFuture;

        expect(deleteResolved, isTrue);
        expect(service.selectedModelId, isNull);
        expect(service.initializedModelId, isNull);
        expect(service.downloadNotifier.currentState.isVerifiedInOpfs, isFalse);
      },
    );

    test(
      'deleteModel throws WebGpuWorkerException on worker error without clearing state',
      () async {
        final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
          onRequest: (
            Map<String, dynamic> req,
            void Function(Map<String, dynamic>) emit,
          ) {
            final WorkerRequestMessage parsed =
                WorkerRequestMessage.fromJson(req);
            if (parsed
                case WorkerRequestDeleteOpfsModel(:final int requestId)) {
              emit(
                WorkerResponseMessage.error(
                  requestId: requestId,
                  error: 'OPFS handle locked',
                ).toJson(),
              );
            }
          },
        );
        final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
          transport: transport,
          storage: <String, Object?>{},
          enableOpfsChatStore: false,
        );
        addTearDown(() {
          service.dispose();
          transport.dispose();
        });

        service.selectVerifiedModel(_kQwen08Repo, sizeBytes: 625229487);
        await expectLater(
          service.deleteModel(_kQwen08Repo),
          throwsA(
            isA<WebGpuWorkerException>().having(
              (WebGpuWorkerException e) => e.error,
              'error',
              contains('OPFS handle locked'),
            ),
          ),
        );
        expect(service.selectedModelId, equals(_kQwen08Repo));
        expect(service.downloadNotifier.currentState.isVerifiedInOpfs, isTrue);
      },
    );

    test(
      'loadModel and deleteModel throw WebGpuWorkerException if worker stream closes before ack',
      () async {
        late InMemoryWorkerRpcTransport loadTransport;
        loadTransport = InMemoryWorkerRpcTransport(
          onRequest: (Map<String, dynamic> req, _) async {
            if (WorkerRequestMessage.fromJson(req) is WorkerRequestInitialize) {
              unawaited(Future<void>.microtask(loadTransport.dispose));
            }
          },
        );
        final WebGpuWorkerBackendService loadSvc = WebGpuWorkerBackendService(
          transport: loadTransport,
          storage: <String, Object?>{},
          enableOpfsChatStore: false,
        );
        addTearDown(() {
          loadSvc.dispose();
          loadTransport.dispose();
        });
        await expectLater(
          loadSvc.loadModel(_kQwen08Alias),
          throwsA(isA<WebGpuWorkerException>()),
        );
        expect(loadSvc.initializedModelId, isNull);

        late InMemoryWorkerRpcTransport delTransport;
        delTransport = InMemoryWorkerRpcTransport(
          onRequest: (
            Map<String, dynamic> req,
            void Function(Map<String, dynamic>) emit,
          ) async {
            final WorkerRequestMessage parsed =
                WorkerRequestMessage.fromJson(req);
            if (parsed is WorkerRequestInitialize) {
              emit(
                const WorkerResponseMessage.initResult(success: true).toJson(),
              );
            } else if (parsed is WorkerRequestDeleteOpfsModel) {
              unawaited(Future<void>.microtask(delTransport.dispose));
            }
          },
        );
        final WebGpuWorkerBackendService delSvc = WebGpuWorkerBackendService(
          transport: delTransport,
          storage: <String, Object?>{},
          enableOpfsChatStore: false,
        );
        addTearDown(() {
          delSvc.dispose();
          delTransport.dispose();
        });
        delSvc.selectVerifiedModel(_kQwen08Alias, sizeBytes: 1024);
        await delSvc.loadModel(_kQwen08Alias);
        await expectLater(
          delSvc.deleteModel(_kQwen08Alias),
          throwsA(isA<WebGpuWorkerException>()),
        );
        expect(delSvc.selectedModelId, equals(_kQwen08Repo));
        expect(delSvc.initializedModelId, equals(_kQwen08Repo));
      },
    );

    test(
      'listModels returning empty OPFS clears stale isVerifiedInOpfs and /model rejects uncached OPFS repos',
      () async {
        final OpfsWorkerSimulator simulator = OpfsWorkerSimulator(
          cached: <String>[_kQwen08Repo],
        );
        addTearDown(simulator.dispose);
        final InMemoryWorkerRpcTransport transport = simulator.buildTransport();
        final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
          transport: transport,
          storage: <String, Object?>{},
          enableOpfsChatStore: false,
        );
        addTearDown(() {
          service.dispose();
          transport.dispose();
        });

        await service.listModels();
        expect(service.downloadNotifier.currentState.isVerifiedInOpfs, isTrue);

        // /model rejects an uncached local repo without mutating _selectedModelId.
        final String convId = await service.createConversation('default');
        final SlashCommandOutcome rejected = await service
            .executeSlashCommandOnBackend(convId, '/model uncached/ghost-7b');
        expect(rejected, isA<SlashOutcomeMessage>());
        expect(
          (rejected as SlashOutcomeMessage).text,
          contains('not downloaded'),
        );
        expect(service.selectedModelId, equals(_kQwen08Repo));

        // /model accepts cloud:* (case-insensitive), auto, and os/* selectors without OPFS cache.
        for (final String selector in const <String>[
          'auto',
          'os/web-prompt-api',
          'CLOUD:gemini-2.5-flash',
        ]) {
          final SlashCommandOutcome switched = await service
              .executeSlashCommandOnBackend(convId, '/model $selector');
          expect(switched, isA<SlashOutcomeModelSwitched>(), reason: selector);
          expect(service.selectedModelId, equals(selector));
        }
        final SlashCommandOutcome cloudSwitched = await service
            .executeSlashCommandOnBackend(convId, '/model $_kCloudGeminiId');
        expect(cloudSwitched, isA<SlashOutcomeModelSwitched>());
        expect(service.selectedModelId, equals(_kCloudGeminiId));

        // Delete the only cached OPFS model and refresh listModels -> clears stale isVerifiedInOpfs.
        await service.deleteModel(_kQwen08Repo);
        await service.listModels();
        expect(service.downloadNotifier.currentState.isVerifiedInOpfs, isFalse);
      },
    );

    test(
      'WebGpuGlobalEventDispatcher clears prior workerFailure on successful initResult and refuses duplicate concurrent download',
      () async {
        final List<int> downloadRequests = <int>[];
        final OpfsWorkerSimulator simulator = OpfsWorkerSimulator(
          onDownload: (
            int requestId,
            String repoId,
            void Function(Map<String, dynamic>) emit,
          ) async {
            downloadRequests.add(requestId);
          },
        );
        addTearDown(simulator.dispose);
        final InMemoryWorkerRpcTransport transport = simulator.buildTransport();
        final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
          transport: transport,
          storage: <String, Object?>{},
          enableOpfsChatStore: false,
        );
        addTearDown(() {
          service.dispose();
          transport.dispose();
        });

        // Simulate an init failure followed by a successful initResult -> verdict recovers.
        transport.emitResponse(
          const WorkerResponseMessage.initResult(
            success: false,
            error: 'Temporary OOM',
          ).toJson(),
        );
        await Future<void>.delayed(Duration.zero);
        expect(
          service.evaluateModelVerdict().status,
          equals(BrowserModelVerdictStatus.workerUnavailable),
        );

        transport.emitResponse(
          const WorkerResponseMessage.initResult(success: true).toJson(),
        );
        await Future<void>.delayed(Duration.zero);
        expect(service.evaluateModelVerdict().isRunnable, isTrue);

        // Start a download and immediately start a duplicate concurrent download for the same repo.
        final StreamSubscription<DownloadProgress> firstSub =
            service.streamBrowserModelDownload(repoId: _kQwen08Repo).listen(
                  (_) {},
                );
        await Future<void>.delayed(Duration.zero);
        expect(downloadRequests, hasLength(1));

        final List<DownloadProgress> dupEvents = await service
            .streamBrowserModelDownload(repoId: _kQwen08Repo)
            .toList();
        expect(downloadRequests, hasLength(1),
            reason: 'Duplicate concurrent download must not send second RPC');
        expect(dupEvents.single, isA<DownloadProgress_Failed>());
        expect(service.downloadNotifier.currentState.isDownloading, isTrue);

        await firstSub.cancel();
      },
    );

    test(
      'loadModel awaits correlated init_result, ignores mismatched request_id, and throws/clears state on failure',
      () async {
        final Completer<void> initGate = Completer<void>();
        int? firstInitReqId;
        int? failInitReqId;

        final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
          onRequest: (
            Map<String, dynamic> req,
            void Function(Map<String, dynamic>) emit,
          ) {
            if (req[kWorkerProtocolTypeKey] !=
                WorkerRequestWireType.initialize.wireName) {
              return;
            }
            final int reqId = (req['request_id'] as num).toInt();
            final String modelName = req['model_name'] as String;
            if (modelName == _kQwen08Repo) {
              firstInitReqId = reqId;
              unawaited(
                initGate.future.then((_) {
                  emit(<String, dynamic>{
                    kWorkerProtocolTypeKey:
                        WorkerResponseWireType.initResult.wireName,
                    'request_id': reqId,
                    'model_name': modelName,
                    'success': true,
                    'error': null,
                  });
                }),
              );
            } else {
              failInitReqId = reqId;
              scheduleMicrotask(() {
                emit(<String, dynamic>{
                  kWorkerProtocolTypeKey:
                      WorkerResponseWireType.initResult.wireName,
                  'request_id': reqId,
                  'model_name': modelName,
                  'success': false,
                  'error': 'LOAD_FAILED: WebGPU out of memory',
                });
              });
            }
          },
        );
        final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
          transport: transport,
          storage: <String, Object?>{},
          enableOpfsChatStore: false,
        );
        addTearDown(() {
          if (!initGate.isCompleted) initGate.complete();
          service.dispose();
          transport.dispose();
        });

        bool loadCompleted = false;
        final Future<void> loadFuture = service.loadModel(_kQwen08Alias).then(
          (_) {
            loadCompleted = true;
          },
        );
        await Future<void>.delayed(Duration.zero);

        expect(firstInitReqId, isNotNull);
        expect(
          loadCompleted,
          isFalse,
          reason:
              'loadModel must await correlated init_result before returning',
        );
        expect(
          service.initializedModelId,
          isNull,
          reason: 'initializedModelId must not be set before init_result',
        );

        // Emit an unrelated init_result for a different request_id and a cross-tab broadcast for Model B.
        transport.emitResponse(<String, dynamic>{
          kWorkerProtocolTypeKey: WorkerResponseWireType.initResult.wireName,
          'request_id': firstInitReqId! + 99,
          'model_name': 'mlx-community/Qwen3.5-4B-MLX-4bit',
          'success': true,
          'error': null,
        });
        transport.emitResponse(<String, dynamic>{
          kWorkerProtocolTypeKey: WorkerResponseWireType.initResult.wireName,
          'model_name': 'mlx-community/Qwen3.5-4B-MLX-4bit',
          'success': true,
          'error': null,
        });
        await Future<void>.delayed(Duration.zero);
        expect(
          loadCompleted,
          isFalse,
          reason:
              'Mismatched request_id or other-model broadcast must not settle loadModel',
        );

        initGate.complete();
        await loadFuture;
        expect(loadCompleted, isTrue);
        expect(service.initializedModelId, equals(_kQwen08Repo));

        // Failure init_result must throw WebGpuWorkerException and clear initializedModelId.
        await expectLater(
          service.loadModel('org/oom-model'),
          throwsA(
            isA<WebGpuWorkerException>()
                .having((WebGpuWorkerException e) => e.requestId, 'requestId',
                    equals(failInitReqId))
                .having((WebGpuWorkerException e) => e.error, 'error',
                    contains('WebGPU out of memory')),
          ),
        );
        expect(service.initializedModelId, isNull);
      },
    );

    test(
      'multi-tab init_result carrying a different model_name invalidates stale initializedModelId so next sendMessage re-initializes',
      () async {
        const String otherModel = 'mlx-community/Qwen3.5-4B-MLX-4bit';
        final List<String> initializedModels = <String>[];

        final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
          onRequest: (
            Map<String, dynamic> req,
            void Function(Map<String, dynamic>) emit,
          ) {
            final Object? type = req[kWorkerProtocolTypeKey];
            if (type == WorkerRequestWireType.initialize.wireName) {
              final int reqId = (req['request_id'] as num).toInt();
              final String modelName = req['model_name'] as String;
              initializedModels.add(modelName);
              scheduleMicrotask(() {
                emit(<String, dynamic>{
                  kWorkerProtocolTypeKey:
                      WorkerResponseWireType.initResult.wireName,
                  'request_id': reqId,
                  'model_name': modelName,
                  'success': true,
                  'error': null,
                });
              });
            } else if (type == WorkerRequestWireType.generate.wireName) {
              final int reqId = (req['request_id'] as num).toInt();
              scheduleMicrotask(() {
                emit(
                  WorkerResponseMessage.tokenChunk(
                    requestId: reqId,
                    text: 'ok',
                    isReasoning: false,
                  ).toJson(),
                );
                emit(
                  WorkerResponseMessage.finish(
                    requestId: reqId,
                    reason: 'stop',
                  ).toJson(),
                );
              });
            }
          },
        );
        final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
          transport: transport,
          storage: <String, Object?>{},
          enableOpfsChatStore: false,
        );
        addTearDown(() {
          service.dispose();
          transport.dispose();
        });

        await service.loadModel(_kQwen08Repo);
        expect(service.initializedModelId, equals(_kQwen08Repo));
        expect(initializedModels, equals(<String>[_kQwen08Repo]));

        // Simulate Tab 2 loading Model B on the shared leader worker.
        transport.emitResponse(<String, dynamic>{
          kWorkerProtocolTypeKey: WorkerResponseWireType.initResult.wireName,
          'model_name': otherModel,
          'success': true,
          'error': null,
        });
        await Future<void>.delayed(Duration.zero);
        expect(service.initializedModelId, equals(otherModel));

        // Tab 1 sending a turn for Model A must detect the stale state and re-initialize Model A.
        final List<TurnEvent> events = await service
            .sendMessage('hello after tab 2 switch', modelId: _kQwen08Repo)
            .toList();
        expect(events.whereType<TurnCompleted>(), hasLength(1));
        expect(
          initializedModels,
          equals(<String>[_kQwen08Repo, _kQwen08Repo]),
          reason:
              'Tab 1 must re-run initialize for Model A after Tab 2 switched models',
        );
        expect(service.initializedModelId, equals(_kQwen08Repo));

        // Legacy unsolicited init_result without model_name must invalidate initializedModelId.
        transport.emitResponse(
          const WorkerResponseMessage.initResult(success: true).toJson(),
        );
        await Future<void>.delayed(Duration.zero);
        expect(service.initializedModelId, isNull);
      },
    );
  });

  group(
      'Track 4: ModelManagerNotifier delete serialization, WorkManager & zero-model guard',
      () {
    test(
      'concurrent double deleteModel sends only one backend delete and cancels Android WorkManager post-restart',
      () async {
        final _GateableDeleteBackend backend = _GateableDeleteBackend(
          catalogue: <ModelCatalogueEntry>[
            MockBackendFixtures.installedEntry(
              id: _kQwen08Repo,
              supportsVision: false,
              supportsAudio: false,
            ),
          ],
        );
        final _RecordingWorkManagerBridge wmBridge =
            _RecordingWorkManagerBridge();
        final ModelManagerNotifier notifier = ModelManagerNotifier(
          backend,
          fitnessEvaluator: _stubFitnessEvaluator,
          androidWorkManagerBridge: wmBridge,
          isAndroidPlatform: () => true,
        );
        addTearDown(notifier.dispose);
        await notifier.refreshCatalogue();

        backend.deleteGate = Completer<void>();
        final Future<void> firstDelete = notifier.deleteModel(_kQwen08Alias);
        final Future<void> secondDelete = notifier.deleteModel(_kQwen08Repo);
        await Future<void>.delayed(Duration.zero);

        expect(backend.deleteCalls, hasLength(1));
        expect(wmBridge.cancelledIds, equals(<String>[_kQwen08Alias]));

        backend.deleteGate!.complete();
        await Future.wait<void>(<Future<void>>[firstDelete, secondDelete]);

        expect(backend.deleteCalls, hasLength(1));
        expect(notifier.state.hasReadyModel, isFalse);
        expect(notifier.state.activeModelId, isNull);
      },
    );

    test(
      'deleting the last cloud:* model makes hasReadyInferenceModel return false even with stale composer override',
      () async {
        final _GateableDeleteBackend backend = _GateableDeleteBackend(
          catalogue: <ModelCatalogueEntry>[
            MockBackendFixtures.installedEntry(
              id: _kCloudGeminiId,
              supportsVision: true,
              supportsAudio: false,
            ),
          ],
        );
        final ModelManagerNotifier notifier = ModelManagerNotifier(
          backend,
          fitnessEvaluator: _stubFitnessEvaluator,
        );
        addTearDown(notifier.dispose);
        await notifier.refreshCatalogue();

        await notifier.deleteModel(_kCloudGeminiId);
        expect(backend.deleteCalls, isEmpty,
            reason: 'cloud:* delete must not invoke local backend deleteModel');
        expect(
          hasReadyInferenceModel(
            modelState: notifier.state,
            settings: const SettingsState(),
            tierState: _kEmptyTierState,
            composer: const ComposerState(
              selectedModelOverride: _kCloudGeminiId,
            ),
            routingState: const ComposerRoutingOverrideState(),
          ),
          isFalse,
        );
      },
    );

    test(
      'ModelStorageFit excludes unverified failed models without localPath and parseDfPkOutput handles wrapped LVM lines',
      () {
        const ModelItem unverifiedFailed = ModelItem(
          id: 'failed-no-disk',
          name: 'Unverified Failed 8B',
          description: 'Never wrote bytes',
          sizeBytes: 5 * _kGib,
          status: ModelStatus.failed,
          installState: ModelInstallState.failed,
          localPath: null,
          capabilities: ModelModalityCapabilities(
            supportsVision: false,
            supportsAudio: false,
            supportsThinking: false,
            supportsTools: false,
          ),
        );
        const ModelItem failedWithDisk = ModelItem(
          id: 'failed-with-disk',
          name: 'Partial On-Disk 2B',
          description: 'Partial shard on disk',
          sizeBytes: 2 * _kGib,
          status: ModelStatus.failed,
          installState: ModelInstallState.failed,
          localPath: '/tmp/models/failed-with-disk',
          capabilities: ModelModalityCapabilities(
            supportsVision: false,
            supportsAudio: false,
            supportsThinking: false,
            supportsTools: false,
          ),
        );
        final List<ModelItem> candidates =
            ModelStorageFit.collectPruneCandidates(
          <ModelItem>[unverifiedFailed, failedWithDisk],
        );
        expect(candidates.map((ModelItem m) => m.id).toList(),
            equals(<String>['failed-with-disk']));

        const String wrappedLvmDf = '''
Filesystem                         1024-blocks      Used Available Capacity Mounted on
/dev/mapper/ubuntu--vg-ubuntu--lv
                                      100000000  40000000  55000000      43% /
''';
        final ({int totalBytes, int availableBytes})? parsedWrapped =
            disk_probe_io.parseDfPkOutput(wrappedLvmDf);
        expect(parsedWrapped, isNotNull);
        expect(parsedWrapped!.totalBytes, equals(100000000 * 1024));
        expect(parsedWrapped.availableBytes, equals(55000000 * 1024));

        const String singleLinePk = '''
Filesystem 1024-blocks Used Available Capacity Mounted on
/dev/nvme0n1p2 200000000 50000000 140000000 27% /
''';
        final ({int totalBytes, int availableBytes})? parsedSingle =
            ModelManagerNotifier.parseDfPkOutput(singleLinePk);
        expect(parsedSingle, isNotNull);
        expect(parsedSingle!.totalBytes, equals(200000000 * 1024));
        expect(parsedSingle.availableBytes, equals(140000000 * 1024));
      },
    );
  });

  group('Track 4: TurnQueue drain/pause, session restore & Web script runner',
      () {
    test(
      'resumeQueue drains queued turn when idle and interruptAndSendNow surfaces pauseReason when no model is ready',
      () async {
        final MockBackendService emptyBackend = MockBackendService(
          catalogue: const <ModelCatalogueEntry>[],
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
        );
        final ProviderContainer emptyContainer = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(emptyBackend),
          ],
        );
        addTearDown(emptyContainer.dispose);
        final TurnQueueNotifier emptyQueue =
            emptyContainer.read(turnQueueProvider.notifier);
        await emptyQueue.enqueuePrompt('Blocked without model');
        final String blockedId =
            emptyContainer.read(turnQueueProvider).items.single.queueId;
        await emptyQueue.interruptAndSendNow(blockedId);
        expect(emptyContainer.read(turnQueueProvider).isPaused, isTrue);
        expect(
          emptyContainer.read(turnQueueProvider).pauseReason,
          equals(kZeroModelGuardPrompt),
        );
        expect(emptyContainer.read(turnQueueProvider).items, hasLength(1));

        // With a ready model, resumeQueue automatically drains when idle.
        final MockBackendService readyBackend = MockBackendService.instant();
        final String readyConvId =
            await readyBackend.createConversation('default');
        final ProviderContainer readyContainer = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(readyBackend),
          ],
        );
        addTearDown(readyContainer.dispose);
        await readyContainer
            .read(modelManagerProvider.notifier)
            .refreshCatalogue();
        await readyContainer
            .read(chatProvider.notifier)
            .loadConversation(readyConvId);
        final TurnQueueNotifier readyQueue =
            readyContainer.read(turnQueueProvider.notifier);
        await readyQueue.loadQueue(readyConvId);
        await readyQueue.enqueuePrompt('Drain after resume');
        await readyQueue.pauseQueue(onError: true, reason: 'Paused by test');
        expect(readyContainer.read(turnQueueProvider).isPaused, isTrue);
        await readyQueue.resumeQueue();
        await Future<void>.delayed(const Duration(milliseconds: 30));
        expect(readyContainer.read(turnQueueProvider).isPaused, isFalse);
        expect(readyContainer.read(turnQueueProvider).pauseReason, isNull);
        expect(readyContainer.read(turnQueueProvider).items, isEmpty);
        expect(readyContainer.read(chatProvider).messages, isNotEmpty);
      },
    );

    test(
      'restoreLastSession clears stale deleted modelOverride and routingOverride.pinnedModelId once catalogue is loaded',
      () async {
        final MockBackendService backend = MockBackendService(
          catalogue: <ModelCatalogueEntry>[
            MockBackendFixtures.installedEntry(
              id: 'surviving-model',
              supportsVision: false,
              supportsAudio: false,
            ),
          ],
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
        );
        await backend.putSessionState(
          SessionState(
            composerDraft: 'keep me',
            backlog: const <String>[],
            modelOverride: 'deleted-ghost-model',
            workbenchLayout: jsonEncode(<String, Object?>{
              'routingOverride': const ComposerRoutingOverrideState(
                policy: ComposerRoutingPolicy.pin,
                pinnedModelId: 'deleted-ghost-model',
              ).toJson(),
            }),
          ),
        );
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
        );
        addTearDown(container.dispose);

        await container.read(modelManagerProvider.notifier).refreshCatalogue();
        await container
            .read(chatProvider.notifier)
            .restoreLastSession(AutoresumePolicy.restoreView);
        await Future<void>.delayed(const Duration(milliseconds: 20));

        expect(container.read(composerProvider).selectedModelOverride, isNull);
        expect(
          container.read(composerRoutingOverrideProvider).pinnedModelId,
          isNull,
        );
        expect(
          container.read(composerRoutingOverrideProvider).policy,
          equals(ComposerRoutingPolicy.auto),
        );
      },
    );

    test(
      'WebGpuWorkerScriptRunnerService fails loudly on missing script, persists lastRun across reload, and handles mid-run delete',
      () async {
        const BrowserConfigStorage storage = BrowserConfigStorage();
        storage.delete(kWebScheduledTasksStorageKey);
        addTearDown(() => storage.delete(kWebScheduledTasksStorageKey));

        int runScriptCalls = 0;
        final Completer<void> midRunGate = Completer<void>();
        final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
          onRequest: (
            Map<String, dynamic> req,
            void Function(Map<String, dynamic>) emit,
          ) async {
            if (req['type'] == 'tool_call') {
              runScriptCalls += 1;
              final int reqId = (req['request_id'] as num).toInt();
              await midRunGate.future;
              emit(<String, dynamic>{
                'type': 'tool_call_result',
                'request_id': reqId,
                'tool_name': 'run_script',
                'status': 'ok',
                'result': <String, dynamic>{
                  'status': 'ok',
                  'exit_code': 0,
                  'stdout': 'ok',
                  'stderr': '',
                },
              });
            }
          },
        );
        final WebGpuWorkerBackendService backend = WebGpuWorkerBackendService(
          transport: transport,
          storage: <String, Object?>{},
          enableOpfsChatStore: false,
        );
        addTearDown(() {
          backend.dispose();
          transport.dispose();
        });

        final WebGpuWorkerScriptRunnerService runner =
            WebGpuWorkerScriptRunnerService(backend: backend, storage: storage);
        final ScheduledScriptTask missingTask = await runner.scheduleScriptTask(
          ScheduleScriptRequest(
            label: 'Missing Script',
            script: const RunScriptRequest(
              rootId: 'opfs://workspace',
              relPath: 'scripts/does_not_exist.py',
              runner: ScriptRunner.embeddedPython,
              args: <String>[],
            ),
            spec: ScheduleSpec.delaySeconds(seconds: BigInt.from(60)),
          ),
        );
        final ScriptRunSummary missingSummary =
            await runner.runScheduledTaskNow(missingTask.taskId);
        expect(runScriptCalls, equals(0),
            reason: 'Must never execute req.relPath filename string as Python');
        expect(missingSummary.outcome, isA<ScriptRunOutcome_Failed>());
        expect(
          missingSummary.stderrTail,
          contains('Script file not found: scripts/does_not_exist.py'),
        );

        // Reload runner from localStorage and verify lastRun survived!
        final WebGpuWorkerScriptRunnerService reloaded =
            WebGpuWorkerScriptRunnerService(backend: backend, storage: storage);
        final List<ScheduledScriptTask> restoredTasks =
            await reloaded.listScheduledTasks();
        expect(restoredTasks.single.lastRun, isNotNull);
        expect(
          restoredTasks.single.lastRun!.outcome,
          isA<ScriptRunOutcome_Failed>(),
        );
        expect(
          restoredTasks.single.lastRun!.stderrTail,
          contains('Script file not found: scripts/does_not_exist.py'),
        );

        // Mid-run task removal must not throw RangeError or clobber a sibling task.
        await backend.workspaceWriteFile('scripts/live.py', 'print("hi")');
        final ScheduledScriptTask liveTask = await reloaded.scheduleScriptTask(
          ScheduleScriptRequest(
            label: 'Live Script',
            script: const RunScriptRequest(
              rootId: 'opfs://workspace',
              relPath: 'scripts/live.py',
              runner: ScriptRunner.embeddedPython,
              args: <String>[],
            ),
            spec: ScheduleSpec.delaySeconds(seconds: BigInt.from(60)),
          ),
        );
        final Future<ScriptRunSummary> inFlightRun =
            reloaded.runScheduledTaskNow(liveTask.taskId);
        await Future<void>.delayed(Duration.zero);
        await reloaded.removeScheduledTask(liveTask.taskId);
        midRunGate.complete();
        final ScriptRunSummary deletedRunSummary = await inFlightRun;
        expect(deletedRunSummary.stdoutTail, equals('ok'));
        expect(
          (await reloaded.listScheduledTasks()).map((t) => t.taskId).toList(),
          equals(<String>[missingTask.taskId]),
        );
      },
    );

    test(
      'FerrislmDownloadWorker enforces truncated-length check and throttled progress interval constant',
      () {
        final String ktSource = File(
          'android/app/src/main/kotlin/com/ferrislm/app/bridge/FerrislmDownloadWorker.kt',
        ).readAsStringSync();
        expect(ktSource, contains('PROGRESS_EMIT_INTERVAL_MS = 250L'));
        expect(ktSource, contains('SystemClock.elapsedRealtime()'));
        expect(
          ktSource,
          contains('totalExpected > 0L && bytesWritten != totalExpected'),
        );
      },
    );
  });
}
