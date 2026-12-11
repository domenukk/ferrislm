import 'dart:async';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_turn_dispatch_coordinator.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'helpers/mock_backend_service.dart';

final Provider<Ref> _testRefProvider = Provider<Ref>((Ref ref) => ref);

class _ControllableModelBackend extends MockBackendService {
  List<ModelCatalogueEntry> currentEntries;
  Completer<void>? listModelsGate;
  int listModelsCallCount = 0;
  int downloadModelCallCount = 0;
  final Map<String, StreamController<DownloadProgress>> downloadControllers =
      <String, StreamController<DownloadProgress>>{};

  _ControllableModelBackend({
    required this.currentEntries,
  }) : super(
          catalogue: currentEntries,
          downloadStepDelay: Duration.zero,
        );

  @override
  Future<List<ModelCatalogueEntry>> listModels() async {
    listModelsCallCount += 1;
    final Completer<void>? gate = listModelsGate;
    if (gate != null && !gate.isCompleted) {
      await gate.future;
    }
    return List<ModelCatalogueEntry>.unmodifiable(currentEntries);
  }

  @override
  Stream<DownloadProgress> downloadModel(String id) {
    downloadModelCallCount += 1;
    final StreamController<DownloadProgress>? controller =
        downloadControllers[id];
    if (controller != null) {
      return controller.stream;
    }
    return super.downloadModel(id);
  }
}

ModelCatalogueEntry _buildCatalogueEntry({
  required String id,
  String? hubRepo,
  required ModelInstallState installState,
  int diskBytes = 550000000,
}) =>
    ModelCatalogueEntry(
      id: id,
      hubRepo: hubRepo,
      installState: installState,
      statusMessage: null,
      localPath: installState == ModelInstallState.ready ? 'models/$id' : null,
      diskUsageBytes: BigInt.from(diskBytes),
      appRamOverheadBytes: BigInt.zero,
      architecture: 'qwen3',
      numHiddenLayers: BigInt.from(28),
      quantization: null,
      supportsVision: false,
      supportsAudio: false,
      supportsThinking: true,
      supportsTools: true,
    );

void main() {
  group(
      'ModelManagerNotifier Post-Download Readiness & Refresh Deduplication (L171.B.1)',
      () {
    test(
      'downloading first model on clean install transitions hasReadyModel to true across owner/name and owner__name',
      () async {
        const String hfRepoId = 'mlx-community/Qwen3.5-0.8B-MLX-4bit';
        const String folderId = 'mlx-community__Qwen3.5-0.8B-MLX-4bit';

        final StreamController<DownloadProgress> downloadStream =
            StreamController<DownloadProgress>();
        addTearDown(downloadStream.close);

        final _ControllableModelBackend backend = _ControllableModelBackend(
          currentEntries: <ModelCatalogueEntry>[
            _buildCatalogueEntry(
              id: folderId,
              hubRepo: null,
              installState: ModelInstallState.notInstalled,
            ),
          ],
        );
        backend.downloadControllers[hfRepoId] = downloadStream;

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
        );
        addTearDown(container.dispose);

        final Ref ref = container.read(_testRefProvider);
        final ModelManagerNotifier notifier =
            container.read(modelManagerProvider.notifier);
        await notifier.refreshCatalogue();

        expect(container.read(modelManagerProvider).hasReadyModel, isFalse);
        expect(ChatTurnDispatchCoordinator.hasReadyModel(ref: ref), isFalse);

        // Initiate download using Hugging Face owner/name while backend uses owner__name.
        notifier.downloadModel(hfRepoId);
        // Duplicate download request with sanitized folder ID must be ignored while in-flight.
        notifier.downloadModel(folderId);
        expect(backend.downloadModelCallCount, equals(1));

        downloadStream.add(
          DownloadProgress.downloading(
            doneBytes: BigInt.from(250000000),
            totalBytes: BigInt.from(550000000),
            bytesPerS: 50000000.0,
            etaSecs: BigInt.from(6),
          ),
        );
        await Future<void>.delayed(Duration.zero);
        expect(
          container.read(modelManagerProvider).models.single.status,
          equals(ModelStatus.downloading),
        );

        // Complete download: even if disk scan in listModels() temporarily reports notInstalled,
        // mountedModelId reconciliation must keep the model ready immediately.
        downloadStream.add(
          DownloadProgress.ready(
            path: 'models/$folderId',
            bytesOnDisk: BigInt.from(550000000),
          ),
        );
        await Future<void>.delayed(Duration.zero);
        await notifier.refreshCatalogue();

        final ModelManagerState postState =
            container.read(modelManagerProvider);
        expect(postState.hasReadyModel, isTrue);
        expect(postState.hasActiveModel, isTrue);
        expect(postState.activeModelId, equals(folderId));
        expect(postState.models.length, equals(1));
        expect(postState.models.single.status, equals(ModelStatus.ready));
        expect(
          await ChatTurnDispatchCoordinator.ensureReadyModel(ref: ref),
          isTrue,
        );
      },
    );

    test(
      'concurrent refreshCatalogue calls share single-flight future and run follow-up pass when queued mid-flight',
      () async {
        const String modelId = 'mlx-community__Qwen3.5-0.8B-MLX-4bit';
        final Completer<void> firstScanGate = Completer<void>();

        final _ControllableModelBackend backend = _ControllableModelBackend(
          currentEntries: <ModelCatalogueEntry>[
            _buildCatalogueEntry(
              id: modelId,
              hubRepo: 'mlx-community/Qwen3.5-0.8B-MLX-4bit',
              installState: ModelInstallState.notInstalled,
            ),
          ],
        );

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
        );
        addTearDown(container.dispose);

        final Ref ref = container.read(_testRefProvider);
        final ModelManagerNotifier notifier =
            container.read(modelManagerProvider.notifier);
        await notifier.refreshCatalogue();
        expect(container.read(modelManagerProvider).hasReadyModel, isFalse);

        // Gate the next catalogue scan so it stays in-flight while the model transitions to ready.
        backend.listModelsGate = firstScanGate;
        final Future<void> inFlightRefresh = notifier.refreshCatalogue();

        // While the first scan is suspended, update backend catalogue to ready and call ensureReadyModel.
        backend.currentEntries = <ModelCatalogueEntry>[
          _buildCatalogueEntry(
            id: modelId,
            hubRepo: 'mlx-community/Qwen3.5-0.8B-MLX-4bit',
            installState: ModelInstallState.ready,
          ),
        ];
        final Future<bool> ensureFuture =
            ChatTurnDispatchCoordinator.ensureReadyModel(ref: ref);

        // Release the gate; the queued follow-up pass must complete before ensureReadyModel resolves.
        firstScanGate.complete();
        await inFlightRefresh;
        final bool isReady = await ensureFuture;

        expect(isReady, isTrue);
        expect(container.read(modelManagerProvider).hasReadyModel, isTrue);
        expect(
          container.read(modelManagerProvider).activeModelId,
          equals(modelId),
        );
      },
    );

    test(
      'matchesModelId normalizes owner/name, owner__name, and short folder names',
      () {
        const ModelItem itemWithFolderId = ModelItem(
          id: 'Edge0__Edge0-8B-A1B-preview',
          name: 'Edge0 8B',
          description: 'Edge0 8B',
          sizeBytes: 4500000000,
          status: ModelStatus.ready,
          installState: ModelInstallState.ready,
          capabilities: ModelModalityCapabilities(
            supportsVision: true,
            supportsAudio: true,
            supportsThinking: true,
            supportsTools: true,
          ),
        );

        expect(
          ModelManagerNotifier.matchesModelId(
            itemWithFolderId,
            'Edge0/Edge0-8B-A1B-preview',
          ),
          isTrue,
        );
        expect(
          ModelManagerNotifier.matchesModelId(
            itemWithFolderId,
            'Edge0__Edge0-8B-A1B-preview',
          ),
          isTrue,
        );
        expect(
          ModelManagerNotifier.matchesModelId(
            itemWithFolderId,
            'Edge0-8B-A1B-preview',
          ),
          isTrue,
        );
      },
    );
  });
}
