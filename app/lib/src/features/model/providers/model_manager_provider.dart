import 'dart:async';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/markdown/rust_markdown_bridge.dart';
import '../../../core/platform/android_service.dart';
import '../../../core/services/backend_service.dart';
import '../../../core/services/backend_service_provider.dart';
import '../../../core/services/host_device_bridge.dart'
    show
        FlutterHostDeviceBridge,
        HostBridgeResult,
        HostBridgeValue,
        HostDeviceStatus;
import '../../../core/startup/store_dir.dart';
import '../../../core/platform/platform_detector.dart';
import '../../../core/utils/platform_utils.dart';
import '../../../rust/api/dto.dart';
import '../../../rust/api/mirror/models.dart';
import '../../../rust/api/model.dart' as frb_model;
import '../../../rust/frb_generated.dart' show isRealRustLibBridgeReady;
import '../models/model_item.dart';
import '../../chat/presentation/empty_chat_onboarding_coordinator.dart'
    show hasReadyInferenceModel, kZeroModelGuardPrompt;
import '../../chat/providers/turn_queue_provider.dart' show turnQueueProvider;
import '../../composer/providers/composer_provider.dart' show composerProvider;
import '../../composer/providers/composer_routing_override_provider.dart'
    show composerRoutingOverrideProvider;
import '../../settings/providers/settings_provider.dart' show settingsProvider;
import '../presentation/cloud_tier_controls.dart'
    show unifiedTierCatalogueProvider;
import 'host_disk_probe.dart';
import 'model_manager_state.dart';
import 'opfs_quota_probe.dart';

export '../models/model_fitness_dto.dart';
export 'model_manager_state.dart';

part 'model_delete_and_identity_helpers.dart';
part 'model_download_pipeline.dart';
part 'model_storage_and_capabilities.dart';

/// Readiness convenience extension on [ModelManagerState] (`L171.B.1`).
extension ModelManagerStateReadinessExt on ModelManagerState {
  /// Returns `true` when at least one local weights model in [models] is ready or [hasActiveModel] is `true`.
  bool get hasReadyModel =>
      hasActiveModel ||
      models.any((ModelItem m) => m.isLocalWeightsModel && m.isReady);

  /// Alias for [models] used by catalogue readiness callers.
  List<ModelItem> get availableModels => models;
}

/// Notifier managing model download pipelines, verification, repack tracking, hardware fitness, and disk budgeting.
class ModelManagerNotifier extends StateNotifier<ModelManagerState> {
  static const MethodChannel _serviceChannel =
      MethodChannel('com.ferrislm.app/service');

  static const String storageCapacityUnavailableError =
      'Device storage capacity unavailable';

  @visibleForTesting
  static OpfsQuotaProbe? testOpfsQuotaProbe;

  @visibleForTesting
  static bool debugEnableHostMeteredCheckInTests = false;

  final BackendService _backend;
  final ModelFitnessEvaluator _fitnessEvaluator;
  final AndroidWorkManagerBridge _androidWorkManagerBridge;
  final bool Function() _isAndroidPlatform;
  final ({String downloadUrl, String destinationPath})? Function(
    String modelId,
  )? _backgroundDownloadSpecResolver;
  final void Function(String reason)? _onModelUnavailable;
  final Set<String> _enqueuedWorkManagerDownloads = <String>{};
  final Set<String> _deletingModels = <String>{};
  final Set<String> _registeredLocalPaths = <String>{};
  final Map<String, StreamSubscription<DownloadProgress>> _activeDownloads =
      <String, StreamSubscription<DownloadProgress>>{};
  final Map<String, int> _downloadEpochs = <String, int>{};
  int _downloadActionSerial = 0;
  StreamSubscription<DownloadProgress>? _mountSubscription;

  /// Pending result of the most recent mount started by [ensureModelMounted].
  Completer<bool>? _pendingMount;
  String? _mountedModelId;
  Future<void>? _refreshCatalogueFuture;
  bool _refreshCatalogueQueued = false;

  ModelManagerNotifier(
    this._backend, {
    ModelFitnessEvaluator fitnessEvaluator = evaluateModelFitness,
    int initialRamBudgetBytes = defaultFitnessRamBudgetBytes,
    AndroidWorkManagerBridge androidWorkManagerBridge =
        const AndroidWorkManagerBridge(),
    bool Function()? isAndroidPlatform,
    ({String downloadUrl, String destinationPath})? Function(String modelId)?
        backgroundDownloadSpecResolver,
    void Function(String reason)? onModelUnavailable,
  })  : _fitnessEvaluator = fitnessEvaluator,
        _androidWorkManagerBridge = androidWorkManagerBridge,
        _isAndroidPlatform = isAndroidPlatform ??
            (() => !kIsWeb && defaultTargetPlatform == TargetPlatform.android),
        _backgroundDownloadSpecResolver = backgroundDownloadSpecResolver,
        _onModelUnavailable = onModelUnavailable,
        super(
          ModelManagerState(evaluatedRamBudgetBytes: initialRamBudgetBytes),
        ) {
    checkCapabilities();
    refreshCatalogue();
  }

  /// Returns `true` when at least one model in [state] is ready for inference (`L171.B.1`).
  bool get hasReadyModel => state.hasReadyModel;

  /// Currently mounted model identifier on the backend, if any (`L171.B.1`).
  String? get mountedModelId => _mountedModelId;

  /// Matches [item] against [id] across Hugging Face `owner/name`, folder `owner__name`, and short aliases (`L171.B.1`).
  static bool matchesModelId(ModelItem item, String id) =>
      _ModelDeleteAndIdentityExt._matchesModelId(item, id);

  /// Matches two model identifier strings across aliases, `owner/name`, `owner__name`, and `opfs://models/...` (`L171.B.1`).
  static bool matchesModelKey(String a, String b) =>
      _ModelDeleteAndIdentityExt._matchesModelKey(a, b);

  /// Parses POSIX `df -Pk` output (exposed for Gate R unit tests).
  @visibleForTesting
  static ({int totalBytes, int availableBytes})? parseDfPkOutput(
    String stdout,
  ) =>
      _ModelDeleteAndIdentityExt._parseDfPkOutput(stdout);

  /// Returns current model manager state without triggering protected member warnings in extensions.
  ModelManagerState get _currentState => state;

  /// Updates model manager state from internal extension routines.
  void _updateState(ModelManagerState nextState) {
    state = nextState;
  }

  /// Maps a backend catalogue entry to a UI [ModelItem] descriptor.
  static ModelItem modelItemFromCatalogueEntry(ModelCatalogueEntry entry) =>
      parseModelItemFromCatalogueEntry(entry);

  Map<String, ModelFitnessDto> _computeFitnessMap(
    List<ModelItem> items,
    int ramBudgetBytes,
  ) {
    try {
      final List<ModelFitnessDto> ranked = recommendModelsForRamBytes(
        candidates: <ModelFitnessCandidateDto>[
          for (final ModelItem item in items)
            ModelFitnessCandidateDto(
              modelId: item.id,
              weightBytes: (item.residentMinBytes != null &&
                      item.residentMinBytes! > 0 &&
                      (item.sizeBytes <= 0 ||
                          item.residentMinBytes! < item.sizeBytes))
                  ? item.residentMinBytes!
                  : item.sizeBytes,
              numHiddenLayers: item.numHiddenLayers,
            ),
        ],
        availableRamBytes: ramBudgetBytes,
        evaluator: _fitnessEvaluator,
      );
      return <String, ModelFitnessDto>{
        for (final ModelFitnessDto dto in ranked) dto.modelId: dto,
      };
    } on StateError catch (err) {
      debugPrint(
        '[ModelManagerNotifier] Deferred synchronous catalogue fitness evaluation: $err',
      );
      return const <String, ModelFitnessDto>{};
    }
  }

  /// Updates the active device RAM budget in bytes and recomputes [ModelManagerState.modelFitnessById] (`L150.D.2`).
  void updateDeviceRamBudgetBytes(int availableRamBytes) {
    final int resolved = availableRamBytes > 0
        ? availableRamBytes
        : defaultFitnessRamBudgetBytes;
    state = state.copyWith(
      evaluatedRamBudgetBytes: resolved,
      modelFitnessById: _computeFitnessMap(state.models, resolved),
    );
  }

  @override
  void dispose() {
    _completePendingMount(false);
    for (final sub in _activeDownloads.values) {
      sub.cancel();
    }
    _activeDownloads.clear();
    _mountSubscription?.cancel();
    _mountSubscription = null;
    // Release any turn awaiting [ensureModelMounted]; the mount can no longer
    // be observed, and leaving the completer open would keep its timeout timer
    // alive for minutes after the provider scope is gone.
    _completePendingMount(false);
    super.dispose();
  }

  /// Fetches the backend model catalogue and reconciles the active selection against it.
  ///
  /// Concurrent calls share the active [_refreshCatalogueFuture] and queue a follow-up
  /// pass so callers awaiting [refreshCatalogue] never return early with stale models (`L171.B.1`).
  Future<void> refreshCatalogue() {
    final Future<void>? inFlight = _refreshCatalogueFuture;
    if (inFlight != null) {
      _refreshCatalogueQueued = true;
      return inFlight;
    }
    final Future<void> future = _runRefreshCatalogueLoop();
    _refreshCatalogueFuture = future;
    return future;
  }

  Future<void> _runRefreshCatalogueLoop() async {
    try {
      do {
        _refreshCatalogueQueued = false;
        await _performRefreshCataloguePass();
      } while (_refreshCatalogueQueued && mounted);
    } finally {
      _refreshCatalogueFuture = null;
      _refreshCatalogueQueued = false;
    }
  }

  Future<void> _performRefreshCataloguePass() async {
    final List<ModelCatalogueEntry> entries;
    try {
      entries = await _backend.listModels();
    } catch (err, stackTrace) {
      debugPrint(
        '[ModelManagerNotifier] refreshCatalogue listModels failed: $err\n$stackTrace',
      );
      if (!mounted) return;
      state = state.copyWith(
        catalogueState: ModelCatalogueLoadState.failed,
        catalogueError: err.toString(),
      );
      return;
    }
    if (!mounted) return;

    final String? mountedId = _mountedModelId;
    final List<ModelItem> inFlightItems = <ModelItem>[
      for (final ModelItem m in state.models)
        if (!_isModelDeleting(m.id, hubRepo: m.hubRepo) &&
            ((m.isDownloading &&
                    (_activeDownloads.keys.any(
                          (String k) =>
                              _ModelDeleteAndIdentityExt._matchesModelId(m, k),
                        ) ||
                        m.progress != null)) ||
                m.isRepacking))
          m,
    ];
    final List<ModelItem> items = <ModelItem>[];
    for (final ModelCatalogueEntry entry in entries) {
      final ModelItem parsed = parseModelItemFromCatalogueEntry(entry);
      if (parsed.isReady &&
          _isModelDeleting(parsed.id, hubRepo: parsed.hubRepo)) {
        continue;
      }
      final ModelItem? inFlightMatch = inFlightItems
          .where(
            (ModelItem m) =>
                _ModelDeleteAndIdentityExt._matchesModelId(parsed, m.id) ||
                _ModelDeleteAndIdentityExt._matchesModelId(m, parsed.id),
          )
          .firstOrNull;
      if (inFlightMatch != null) {
        items.add(inFlightMatch);
        continue;
      }
      final bool hasActiveSub = _activeDownloads.keys.any(
        (String k) => _ModelDeleteAndIdentityExt._matchesModelId(parsed, k),
      );
      ModelItem reconciled = reconcileStaleDownloadState(
        parsed,
        hasActiveDownload: hasActiveSub,
      );
      if (!reconciled.isReady &&
          mountedId != null &&
          !_isModelDeleting(mountedId) &&
          _ModelDeleteAndIdentityExt._matchesModelId(reconciled, mountedId)) {
        final ModelItem? prevReady = state.models
            .where(
              (ModelItem m) =>
                  m.isReady &&
                  (_ModelDeleteAndIdentityExt._matchesModelId(m, mountedId) ||
                      _ModelDeleteAndIdentityExt._matchesModelId(
                        reconciled,
                        m.id,
                      )),
            )
            .firstOrNull;
        reconciled = reconciled.copyWith(
          status: ModelStatus.ready,
          installState: ModelInstallState.ready,
          sizeBytes: reconciled.sizeBytes > 0
              ? reconciled.sizeBytes
              : (prevReady?.sizeBytes ?? 0),
          clearProgress: true,
        );
      }
      items.add(reconciled);
    }

    for (final ModelItem m in state.models) {
      final bool matchedInCatalog = items.any(
        (ModelItem catalogItem) =>
            _ModelDeleteAndIdentityExt._matchesModelId(catalogItem, m.id) ||
            _ModelDeleteAndIdentityExt._matchesModelId(m, catalogItem.id),
      );
      if (matchedInCatalog || _isModelDeleting(m.id, hubRepo: m.hubRepo)) {
        continue;
      }
      if (m.isDownloading ||
          m.isRepacking ||
          (m.isReady && _isRegisteredLocalModel(m))) {
        items.add(m);
      }
    }

    if (mountedId != null &&
        !_isModelDeleting(mountedId) &&
        !items.any(
          (ModelItem m) =>
              _ModelDeleteAndIdentityExt._matchesModelId(m, mountedId),
        )) {
      final ModelItem? prevMounted = state.models
          .where(
            (ModelItem m) =>
                m.isReady &&
                _ModelDeleteAndIdentityExt._matchesModelId(m, mountedId),
          )
          .firstOrNull;
      items.add(
        _ModelDeleteAndIdentityExt._synthesizeReadyModelItem(
          mountedId,
          sizeBytes: prevMounted?.sizeBytes ?? 0,
        ),
      );
    }

    if (kIsWeb &&
        identical(_fitnessEvaluator, evaluateModelFitness) &&
        !isCatalogueFitnessBridgeReady) {
      await RustMarkdownBridge.ensureWebBridgeLoaded();
    }
    final Map<String, ModelFitnessDto> fitnessMap = _computeFitnessMap(
      items,
      state.evaluatedRamBudgetBytes,
    );
    final List<ModelItem> readyItems =
        items.where((ModelItem m) => m.isReady).toList(growable: false);
    final List<ModelItem> readyLocalItems = readyItems
        .where((ModelItem m) => m.isLocalWeightsModel)
        .toList(growable: false);
    String? nextActiveId = state.activeModelId;
    if (nextActiveId != null) {
      final ModelItem? matchedActive = readyItems
          .where(
            (ModelItem m) =>
                _ModelDeleteAndIdentityExt._matchesModelId(m, nextActiveId!),
          )
          .firstOrNull;
      nextActiveId = matchedActive?.id;
    }
    if (nextActiveId == null && mountedId != null) {
      final ModelItem? matchedMounted = readyItems
          .where(
            (ModelItem m) =>
                _ModelDeleteAndIdentityExt._matchesModelId(m, mountedId),
          )
          .firstOrNull;
      nextActiveId = matchedMounted?.id;
    }
    if (nextActiveId == null && readyLocalItems.isNotEmpty) {
      try {
        final List<ModelFitnessDto> rankedReady = recommendModelsForRamBytes(
          candidates: <ModelFitnessCandidateDto>[
            for (final ModelItem m in readyLocalItems)
              ModelFitnessCandidateDto(
                modelId: m.id,
                weightBytes: m.sizeBytes,
                numHiddenLayers: m.numHiddenLayers,
              ),
          ],
          availableRamBytes: state.evaluatedRamBudgetBytes,
          evaluator: _fitnessEvaluator,
        );
        nextActiveId = rankedReady.isNotEmpty
            ? rankedReady.first.modelId
            : readyLocalItems.first.id;
      } on StateError catch (err) {
        debugPrint(
          '[ModelManagerNotifier] Using first ready local model while fitness bridge initializes: $err',
        );
        nextActiveId = readyLocalItems.first.id;
      }
    }
    final int usedBytes = items
        .where((ModelItem m) => m.isReady)
        .fold<int>(0, (int acc, ModelItem m) => acc + m.sizeBytes);

    state = state.copyWith(
      models: items,
      activeModelId: nextActiveId,
      clearActiveModel: nextActiveId == null,
      catalogueState: ModelCatalogueLoadState.loaded,
      clearCatalogueError: true,
      usedDiskBytes: usedBytes,
      modelFitnessById: fitnessMap,
    );
    if (nextActiveId == null) {
      _mountedModelId = null;
    } else if (_mountedModelId != null &&
        _ModelDeleteAndIdentityExt._matchesModelKey(
          _mountedModelId!,
          nextActiveId,
        )) {
      _mountedModelId = nextActiveId;
    } else if (!PlatformUtils.isTestEnvironment &&
        _mountedModelId != nextActiveId) {
      selectActiveModel(nextActiveId);
    }
    if (PlatformUtils.isTestEnvironment || testOpfsQuotaProbe != null) {
      await refreshStorageStats();
    } else if (state.totalBudgetBytes == 0) {
      unawaited(refreshStorageStats());
    }
  }

  /// Queries runtime device capabilities; failures are surfaced as [ModelManagerState.capabilityError].
  Future<void> checkCapabilities() => _checkCapabilitiesImpl();

  /// Queries real device filesystem capacity for the disk budget gauge.
  Future<void> refreshStorageStats() {
    if (!kIsWeb &&
        ModelManagerNotifier.testOpfsQuotaProbe == null &&
        !PlatformUtils.isTestEnvironment &&
        (Platform.isLinux || Platform.isMacOS)) {
      return _refreshPosixStorageStatsImpl();
    }
    return _refreshStorageStatsImpl();
  }

  /// Selects the active model checkpoint used for inference and modality gating.
  void selectActiveModel(String modelId) => _selectActiveModelImpl(modelId);

  /// Latest human-readable model catalogue / import error message, if any.
  String? get lastErrorMessage => state.errorMessage;

  /// Registers and selects a local model directory or checkpoint file (`.gguf` or `.safetensors`
  /// with sibling `config.json`) from host storage without routing filesystem paths through Hub
  /// `downloadModel()` (`L181.D`).
  Future<bool> registerLocalDiskModel(String localPath) =>
      _registerLocalDiskModelImpl(localPath);

  /// Selects [modelId] and waits until the backend has it loaded.
  ///
  /// Returns `true` once the model is mounted (immediately if it already is),
  /// or `false` if it is not installed, fails to load, or [timeout] elapses.
  /// Used by `Auto` routing so a turn routed to a different on-device model
  /// actually runs on that model instead of the one already loaded.
  Future<bool> ensureModelMounted(
    String modelId, {
    Duration timeout = const Duration(minutes: 3),
  }) async {
    final Completer<bool>? previous = _pendingMount;
    if (previous != null && !previous.isCompleted) previous.complete(false);
    final Completer<bool> completer = Completer<bool>();
    _pendingMount = completer;
    _selectActiveModelImpl(modelId);
    if (completer.isCompleted) {
      if (identical(_pendingMount, completer)) _pendingMount = null;
      return completer.future;
    }
    final Timer mountTimer = Timer(timeout, () {
      if (!completer.isCompleted) completer.complete(false);
    });
    try {
      return await completer.future;
    } finally {
      mountTimer.cancel();
      if (identical(_pendingMount, completer)) _pendingMount = null;
    }
  }

  void _completePendingMount(bool mountedOk) {
    final Completer<bool>? pending = _pendingMount;
    if (pending != null && !pending.isCompleted) pending.complete(mountedOk);
  }

  /// Registers and activates an existing local model file or checkpoint directory (`L181.D`).
  String registerLocalCheckpointPath(String checkpointPath) =>
      _registerLocalCheckpointPathImpl(checkpointPath);

  /// Initiates download, SHA-256 verification, and repacking for a model checkpoint.
  void downloadModel(String modelId, {bool allowMetered = false}) =>
      _downloadModelImpl(modelId, allowMetered: allowMetered);

  /// Confirms and begins a pending metered cellular download.
  void confirmMeteredDownload(String modelId) {
    state = state.copyWith(clearPendingMeteredDownload: true, clearError: true);
    _startDownloadStreamUnchecked(modelId.trim(), allowMetered: true);
  }

  /// Enqueues an explicit resumable background shard download via [AndroidWorkManagerBridge].
  Future<AndroidWorkManagerOutcome> enqueueBackgroundModelDownload({
    required String modelId,
    required String downloadUrl,
    required String destinationPath,
    bool allowMetered = false,
  }) async {
    final String trimmedId = modelId.trim();
    final AndroidWorkManagerOutcome outcome =
        await _androidWorkManagerBridge.enqueueModelDownload(
      modelId: trimmedId,
      downloadUrl: downloadUrl.trim(),
      destinationPath: destinationPath.trim(),
      allowMetered: allowMetered,
    );
    if (outcome is AndroidWorkManagerAccepted && trimmedId.isNotEmpty) {
      _enqueuedWorkManagerDownloads.add(trimmedId);
    }
    return outcome;
  }

  /// Dismisses a pending metered cellular download confirmation prompt.
  void dismissMeteredDownloadPrompt() {
    state = state.copyWith(clearPendingMeteredDownload: true, clearError: true);
  }

  /// Pauses an active download, keeping partial downloaded files on disk for later resumption.
  Future<void> pauseDownload(String modelId) => _pauseDownloadImpl(modelId);

  /// Cancels an active or paused download, discarding partial files and resetting state.
  Future<void> cancelDownload(String modelId) => _cancelDownloadImpl(modelId);

  /// Deletes an installed model checkpoint and frees disk space.
  Future<void> deleteModel(String modelId) => _deleteModelImpl(modelId);

  void clearError() => state = state.copyWith(clearError: true);

  /// Records a model selection/mount dispatch error and clears [ModelManagerState.activeModelId] if it matches [failedModelId].
  void recordSelectionError(String error, {String? failedModelId}) {
    final String? normalizedFailed = failedModelId?.trim();
    if (normalizedFailed != null &&
        _mountedModelId != null &&
        _ModelDeleteAndIdentityExt._matchesModelKey(
          _mountedModelId!,
          normalizedFailed,
        )) {
      _mountedModelId = null;
    }
    state = state.copyWith(
      errorMessage: error,
      clearActiveModel: normalizedFailed != null &&
          state.activeModelId != null &&
          _ModelDeleteAndIdentityExt._matchesModelKey(
            state.activeModelId!,
            normalizedFailed,
          ),
    );
  }
}

/// Global provider for Model Manager.
final modelManagerProvider =
    StateNotifierProvider<ModelManagerNotifier, ModelManagerState>((ref) {
  final backend = ref.watch(backendServiceProvider);
  final fitnessEvaluator = ref.watch(modelFitnessEvaluatorProvider);
  final wmBridge = ref.watch(androidWorkManagerBridgeProvider);
  final detector = ref.watch(platformDetectorProvider);
  late final ModelManagerNotifier notifier;
  notifier = ModelManagerNotifier(
    backend,
    fitnessEvaluator: fitnessEvaluator,
    androidWorkManagerBridge: wmBridge,
    isAndroidPlatform: () =>
        detector.currentPlatform == TargetPlatformType.android,
    onModelUnavailable: (String reason) {
      if (!notifier.mounted || !ref.exists(turnQueueProvider)) return;
      try {
        final bool hasReady = hasReadyInferenceModel(
          modelState: notifier._currentState,
          settings: ref.read(settingsProvider),
          tierState: ref.read(unifiedTierCatalogueProvider),
          composer: ref.read(composerProvider),
          routingState: ref.read(composerRoutingOverrideProvider),
        );
        if (!hasReady) {
          unawaited(
            ref
                .read(turnQueueProvider.notifier)
                .pauseAllQueuesForModelUnavailable(reason: reason),
          );
        }
      } on StateError catch (err, st) {
        debugPrint(
          '[modelManagerProvider] Skipped queue pause on disposed container: $err\n$st',
        );
      }
    },
  );
  if (backend is WebGpuWorkerBackendService) {
    ref.listen<BrowserModelVerdictStatus>(
      hfBrowserDownloadProvider.select(
        (HfBrowserDownloadState s) => s.verdict.status,
      ),
      (BrowserModelVerdictStatus? _, BrowserModelVerdictStatus next) {
        if (notifier.mounted &&
            notifier._currentState.catalogueState ==
                ModelCatalogueLoadState.failed &&
            next != BrowserModelVerdictStatus.probePending &&
            next != BrowserModelVerdictStatus.workerUnavailable) {
          unawaited(notifier.refreshCatalogue());
        }
      },
    );
    ref.listen<HfBrowserDownloadStatus>(
      hfBrowserDownloadProvider.select((HfBrowserDownloadState s) => s.status),
      (HfBrowserDownloadStatus? _, HfBrowserDownloadStatus next) {
        if (notifier.mounted &&
            next == HfBrowserDownloadStatus.verifiedInOpfs &&
            notifier._currentState.catalogueState ==
                ModelCatalogueLoadState.failed) {
          unawaited(notifier.refreshCatalogue());
        }
      },
    );
  }
  return notifier;
});
