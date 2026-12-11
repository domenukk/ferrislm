import '../../../core/services/known_hub_aliases_generated.dart';
import '../../../core/utils/platform_utils.dart';
import '../../../rust/api/dto.dart';
import '../../../rust/api/mirror/models.dart';
import '../models/model_fitness_dto.dart';
import '../models/model_item.dart';
import '../models/model_storage_fit.dart';

export '../models/model_fitness_dto.dart';
export '../models/model_storage_fit.dart';

/// Lifecycle of the backend model catalogue fetch.
enum ModelCatalogueLoadState { loading, loaded, failed }

/// State of the Model Manager catalogue, downloads, active model, hardware fitness, and disk budget.
class ModelManagerState {
  static const String noActiveModelId = '';
  static const String noActiveModelName = 'No model installed';

  final List<ModelItem> models;
  final String? activeModelId;
  final bool hasVulkan12;
  final ExecutionPath? executionPath;
  final String? capabilityError;
  final ModelCatalogueLoadState catalogueState;
  final String? catalogueError;
  final int usedDiskBytes;

  /// Free bytes on the volume holding model weights (`0` when unknown).
  final int availableDiskBytes;
  final int totalBudgetBytes;
  final String? storageStatsError;
  final String? errorMessage;
  final String? pendingMeteredDownloadModelId;
  final Map<String, ModelFitnessDto> modelFitnessById;
  final int evaluatedRamBudgetBytes;

  const ModelManagerState({
    this.models = const <ModelItem>[],
    this.activeModelId,
    this.hasVulkan12 = false,
    this.executionPath,
    this.capabilityError,
    this.catalogueState = ModelCatalogueLoadState.loading,
    this.catalogueError,
    this.usedDiskBytes = 0,
    this.availableDiskBytes = 0,
    this.totalBudgetBytes = 0,
    this.storageStatsError,
    this.errorMessage,
    this.pendingMeteredDownloadModelId,
    this.modelFitnessById = const <String, ModelFitnessDto>{},
    this.evaluatedRamBudgetBytes = defaultFitnessRamBudgetBytes,
  });

  /// Free disk/quota bytes when known, or `null` if storage capacity has not been probed yet.
  int? get effectiveFreeDiskBytes {
    if (availableDiskBytes > 0) return availableDiskBytes;
    if (totalBudgetBytes > 0) {
      return totalBudgetBytes > usedDiskBytes
          ? totalBudgetBytes - usedDiskBytes
          : 0;
    }
    return null;
  }

  /// Evaluates pre-download storage eligibility and largest-first prune candidates for [modelBytes].
  ModelStorageFit storageFitForBytes(int modelBytes) =>
      ModelStorageFit.evaluate(
        modelBytes: modelBytes,
        freeDiskBytes: effectiveFreeDiskBytes,
        totalBudgetBytes: totalBudgetBytes,
        installedModels: models,
        activeModelId: activeModelId,
      );

  /// Returns the [ModelFitnessDto] for [item], evaluating via [evaluator] when needed (`L150.D.2`).
  ModelFitnessDto fitnessForModel(
    ModelItem item, {
    int? availableRamBytes,
    ModelFitnessEvaluator evaluator = evaluateModelFitness,
  }) {
    final int targetRam = availableRamBytes ?? evaluatedRamBudgetBytes;
    if (targetRam == evaluatedRamBudgetBytes &&
        identical(evaluator, evaluateModelFitness)) {
      final ModelFitnessDto? cached = modelFitnessById[item.id];
      if (cached != null) return cached;
    }
    final int effectiveWeightBytes = (item.residentMinBytes != null &&
            item.residentMinBytes! > 0 &&
            (item.sizeBytes <= 0 || item.residentMinBytes! < item.sizeBytes))
        ? item.residentMinBytes!
        : item.sizeBytes;
    return evaluator(
      modelId: item.id,
      weightBytes: effectiveWeightBytes,
      numHiddenLayers: item.numHiddenLayers,
      availableRamBytes: targetRam,
    );
  }

  /// Selected ready model, or the highest-ranked ready local weights catalogue entry by hardware fitness when no explicit ready selection exists.
  ModelItem? get activeModelOrNull {
    for (final ModelItem m in models) {
      if (m.id == activeModelId && m.isReady) return m;
    }
    final List<ModelItem> readyModels = models
        .where((ModelItem m) => m.isReady && m.isLocalWeightsModel)
        .toList(growable: false);
    if (readyModels.isNotEmpty) {
      final List<ModelFitnessDto> ranked = recommendModelsForRamBytes(
        candidates: <ModelFitnessCandidateDto>[
          for (final ModelItem m in readyModels)
            ModelFitnessCandidateDto(
              modelId: m.id,
              weightBytes: m.sizeBytes,
              numHiddenLayers: m.numHiddenLayers,
            ),
        ],
        availableRamBytes: evaluatedRamBudgetBytes,
      );
      if (ranked.isNotEmpty) {
        final String bestId = ranked.first.modelId;
        for (final ModelItem m in readyModels) {
          if (m.id == bestId) return m;
        }
      }
      return readyModels.first;
    }
    return null;
  }

  bool get hasActiveModel => activeModelOrNull != null;

  ModelItem get activeModel =>
      activeModelOrNull ??
      const ModelItem(
        id: noActiveModelId,
        name: noActiveModelName,
        description: noActiveModelName,
        sizeBytes: 0,
        status: ModelStatus.failed,
        capabilities: ModelModalityCapabilities(
          supportsVision: false,
          supportsAudio: false,
          supportsThinking: false,
          supportsTools: false,
        ),
      );

  ModelManagerState copyWith({
    List<ModelItem>? models,
    String? activeModelId,
    bool clearActiveModel = false,
    bool? hasVulkan12,
    ExecutionPath? executionPath,
    String? capabilityError,
    bool clearCapabilityError = false,
    ModelCatalogueLoadState? catalogueState,
    String? catalogueError,
    bool clearCatalogueError = false,
    int? usedDiskBytes,
    int? availableDiskBytes,
    int? totalBudgetBytes,
    String? storageStatsError,
    bool clearStorageStatsError = false,
    String? errorMessage,
    bool clearError = false,
    String? pendingMeteredDownloadModelId,
    bool clearPendingMeteredDownload = false,
    Map<String, ModelFitnessDto>? modelFitnessById,
    int? evaluatedRamBudgetBytes,
  }) =>
      ModelManagerState(
        models: models ?? this.models,
        activeModelId:
            clearActiveModel ? null : (activeModelId ?? this.activeModelId),
        hasVulkan12: hasVulkan12 ?? this.hasVulkan12,
        executionPath: executionPath ?? this.executionPath,
        capabilityError: clearCapabilityError
            ? null
            : (capabilityError ?? this.capabilityError),
        catalogueState: catalogueState ?? this.catalogueState,
        catalogueError: clearCatalogueError
            ? null
            : (catalogueError ?? this.catalogueError),
        usedDiskBytes: usedDiskBytes ?? this.usedDiskBytes,
        availableDiskBytes: availableDiskBytes ?? this.availableDiskBytes,
        totalBudgetBytes: totalBudgetBytes ?? this.totalBudgetBytes,
        storageStatsError: clearStorageStatsError
            ? null
            : (storageStatsError ?? this.storageStatsError),
        errorMessage: clearError ? null : (errorMessage ?? this.errorMessage),
        pendingMeteredDownloadModelId: clearPendingMeteredDownload
            ? null
            : (pendingMeteredDownloadModelId ??
                this.pendingMeteredDownloadModelId),
        modelFitnessById: modelFitnessById ?? this.modelFitnessById,
        evaluatedRamBudgetBytes:
            evaluatedRamBudgetBytes ?? this.evaluatedRamBudgetBytes,
      );
}

/// Helpers for mapping backend catalogue entries to UI [ModelItem] descriptors (`L150.D.2`).
ModelItem parseModelItemFromCatalogueEntry(ModelCatalogueEntry entry) {
  final ModelRuntimeFamilyKind family = ModelRuntimeFamilyKind.fromSlugOrId(
    slug: entry.runtimeFamily,
    modelId: entry.id,
  );
  final String resolvedName =
      entry.displayName.trim().isNotEmpty ? entry.displayName : entry.id;
  final String resolvedProvider = entry.providerLabel.trim().isNotEmpty
      ? entry.providerLabel
      : family.shortBadgeLabel;
  final int rawDiskBytes = entry.diskUsageBytes.toInt();
  final int resolvedSizeBytes = rawDiskBytes > 0
      ? rawDiskBytes
      : (family == ModelRuntimeFamilyKind.localWeights
          ? (KnownHubAliases.tryResolve(entry.id)?.weightBytes ??
              (entry.hubRepo != null
                  ? KnownHubAliases.tryResolve(entry.hubRepo!)?.weightBytes ?? 0
                  : 0))
          : 0);
  final int rawAppRamBytes = entry.appRamOverheadBytes.toInt();
  final int? probedResidentMinBytes =
      family == ModelRuntimeFamilyKind.localWeights &&
              rawAppRamBytes > 0 &&
              (resolvedSizeBytes <= 0 || rawAppRamBytes < resolvedSizeBytes)
          ? rawAppRamBytes
          : null;
  final bool isPinnedOfficial = KnownHubAliases.tryResolve(entry.id) != null ||
      (entry.hubRepo != null &&
          KnownHubAliases.tryResolve(entry.hubRepo!) != null);
  return ModelItem(
    id: entry.id,
    name: resolvedName,
    description: describeCatalogueEntry(entry, family),
    sizeBytes: resolvedSizeBytes,
    status: statusFromInstallState(entry.installState),
    installState: entry.installState,
    capabilities: ModelModalityCapabilities(
      supportsVision: entry.supportsVision,
      supportsAudio: entry.supportsAudio,
      supportsThinking: entry.supportsThinking,
      supportsTools: entry.supportsTools,
    ),
    runtimeFamily: family,
    providerLabel: resolvedProvider,
    sizeTag: entry.sizeTag,
    architecture: entry.architecture,
    numHiddenLayers: entry.numHiddenLayers?.toInt(),
    quantizationLabel: switch (entry.quantization) {
      final ModelQuantization q => describeQuantization(q),
      null => null,
    },
    hubRepo: entry.hubRepo,
    localPath: entry.localPath,
    residentMinBytes: probedResidentMinBytes,
    isPinnedOfficial: isPinnedOfficial,
  );
}

ModelItem modelItemFromCatalogueEntry(ModelCatalogueEntry entry) =>
    parseModelItemFromCatalogueEntry(entry);

ModelStatus statusFromInstallState(ModelInstallState installState) =>
    switch (installState) {
      ModelInstallState.ready => ModelStatus.ready,
      ModelInstallState.downloading => ModelStatus.downloading,
      ModelInstallState.repacking => ModelStatus.repacking,
      ModelInstallState.notInstalled ||
      ModelInstallState.failed =>
        ModelStatus.failed,
    };

String describeCatalogueEntry(
  ModelCatalogueEntry entry,
  ModelRuntimeFamilyKind family,
) {
  if (family == ModelRuntimeFamilyKind.osSystem) {
    return switch (entry.id) {
      'os/apple-foundation-models' ||
      'os/apple-foundation-models-macos' =>
        'Apple Intelligence · On-device NPU',
      'os/android-gemini-nano' => 'Google AICore · On-device NPU',
      _ => entry.providerLabel.trim().isNotEmpty
          ? '${entry.providerLabel} · On-device NPU'
          : 'On-device NPU',
    };
  }
  final List<String> parts = <String>[
    if (family != ModelRuntimeFamilyKind.localWeights &&
        entry.providerLabel.trim().isNotEmpty)
      entry.providerLabel,
    if (entry.sizeTag.trim().isNotEmpty &&
        family != ModelRuntimeFamilyKind.localWeights)
      entry.sizeTag,
    if (entry.hubRepo case final String repo) repo,
    if (entry.architecture case final String arch
        when arch != 'os_system' && arch != 'cloud_api')
      arch,
    if (entry.numHiddenLayers case final BigInt layers) '$layers layers',
    if (entry.quantization case final ModelQuantization quant)
      describeQuantization(quant),
    if (entry.installState == ModelInstallState.notInstalled &&
        family == ModelRuntimeFamilyKind.localWeights)
      'not installed',
    if (entry.statusMessage case final String message) message,
  ];
  return parts.join(' · ');
}

String describeQuantization(ModelQuantization quant) => switch (quant) {
      ModelQuantization_Affine4Bit(:final groupSize) =>
        'Affine 4-bit (group $groupSize)',
      ModelQuantization_Affine8Bit(:final groupSize) =>
        'Affine 8-bit (group $groupSize)',
      ModelQuantization_Plain(:final dtype) => 'Plain ${dtype.name}',
      ModelQuantization_Gptq4(:final groupSize, :final actOrder) =>
        'GPTQ 4-bit (group $groupSize${actOrder ? ', act-order' : ''})',
      ModelQuantization_Awq4(:final groupSize) =>
        'AWQ 4-bit (group $groupSize)',
      ModelQuantization_Mxfp4() => 'MXFP4',
      ModelQuantization_Fp8E4m3(:final blockSize) =>
        'FP8 E4M3 (block $blockSize)',
    };

ModelItem reconcileStaleDownloadState(
  ModelItem item, {
  required bool hasActiveDownload,
}) {
  if (!PlatformUtils.isTestEnvironment &&
      !hasActiveDownload &&
      item.status == ModelStatus.downloading) {
    return item.copyWith(
      status: ModelStatus.downloading,
      installState: ModelInstallState.notInstalled,
      clearProgress: false,
    );
  }
  return item;
}
