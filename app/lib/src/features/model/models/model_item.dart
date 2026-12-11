import '../../../core/services/known_hub_aliases_generated.dart';
import '../../../rust/api/dto.dart';
import '../../../rust/api/mirror/models.dart';

/// First-class execution runtime family in the unified 3-way model catalogue.
enum ModelRuntimeFamilyKind {
  /// OS-managed on-device NPU/ANE foundation model (`os/apple-foundation-models`, `os/android-gemini-nano`).
  osSystem(
    slug: 'os_system',
    shortBadgeLabel: 'Built-in',
    zeroAppRamOverhead: true,
    requiresDownload: false,
    requiresNetwork: false,
  ),

  /// Self-hosted local model weights executed via `flm-engine` (Vulkan / Metal / WebGPU / CPU).
  localWeights(
    slug: 'local_weights',
    shortBadgeLabel: 'Local',
    zeroAppRamOverhead: false,
    requiresDownload: true,
    requiresNetwork: false,
  ),

  /// Remote cloud API endpoint (`openai/*`, `anthropic/*`, `google/*`, `openrouter/*`).
  cloudApi(
    slug: 'cloud_api',
    shortBadgeLabel: 'Cloud',
    zeroAppRamOverhead: true,
    requiresDownload: false,
    requiresNetwork: true,
  );

  const ModelRuntimeFamilyKind({
    required this.slug,
    required this.shortBadgeLabel,
    required this.zeroAppRamOverhead,
    required this.requiresDownload,
    required this.requiresNetwork,
  });

  final String slug;
  final String shortBadgeLabel;
  final bool zeroAppRamOverhead;
  final bool requiresDownload;
  final bool requiresNetwork;

  /// Resolves the strongly-typed runtime family from a catalogue slug or model ID prefix.
  static ModelRuntimeFamilyKind fromSlugOrId({
    required String slug,
    required String modelId,
  }) {
    final String normalizedSlug = slug.trim().toLowerCase();
    final String normalizedId = modelId.trim().toLowerCase();
    if (normalizedSlug == osSystem.slug || normalizedId.startsWith('os/')) {
      return ModelRuntimeFamilyKind.osSystem;
    }
    if (normalizedSlug == cloudApi.slug || normalizedId.startsWith('cloud:')) {
      return ModelRuntimeFamilyKind.cloudApi;
    }
    return ModelRuntimeFamilyKind.localWeights;
  }
}

/// Modality and capability flags reported by the backend catalogue for one model.
class ModelModalityCapabilities {
  final bool supportsVision;
  final bool supportsAudio;
  final bool supportsThinking;
  final bool supportsTools;

  const ModelModalityCapabilities({
    required this.supportsVision,
    required this.supportsAudio,
    required this.supportsThinking,
    required this.supportsTools,
  });

  bool get isMultimodal => supportsVision || supportsAudio;
}

/// Represents a model checkpoint or runtime endpoint in the unified model manager catalogue.
class ModelItem {
  final String id;
  final String name;
  final String description;
  final int sizeBytes;
  final ModelStatus status;
  final ModelInstallState installState;
  final DownloadProgress? progress;
  final ModelModalityCapabilities capabilities;
  final ModelRuntimeFamilyKind runtimeFamily;
  final String providerLabel;
  final String sizeTag;

  /// Architecture reported by the backend catalogue (`ModelCatalogueEntry.architecture`),
  /// `null` when the catalogue does not know it.
  final String? architecture;

  /// Number of transformer hidden layers reported by `ModelSpec` / `config.json`.
  final int? numHiddenLayers;

  /// Short quantization label reported by `ModelSpec` / `config.json`.
  final String? quantizationLabel;

  /// Canonical Hugging Face repository (`owner/repo`) when this item maps to a known hub repo.
  final String? hubRepo;

  /// Probed local filesystem path of this checkpoint, when installed on disk.
  final String? localPath;

  /// Probed minimum resident RAM footprint in bytes (e.g. Strata spine + active slots),
  /// when reported by the backend catalogue (`null` when unreported).
  final int? residentMinBytes;

  /// Probed native context window length in tokens (`null` when unreported).
  final int? contextLengthTokens;

  /// Whether this entry corresponds to a curated pinned official preset.
  final bool isPinnedOfficial;

  const ModelItem({
    required this.id,
    required this.name,
    required this.description,
    required this.sizeBytes,
    required this.capabilities,
    this.status = ModelStatus.failed,
    ModelInstallState? installState,
    this.progress,
    this.runtimeFamily = ModelRuntimeFamilyKind.localWeights,
    this.providerLabel = 'flm-engine',
    this.sizeTag = '',
    this.architecture,
    this.numHiddenLayers,
    this.quantizationLabel,
    this.hubRepo,
    this.localPath,
    this.residentMinBytes,
    this.contextLengthTokens,
    this.isPinnedOfficial = false,
  }) : installState = installState ??
            (status == ModelStatus.ready
                ? ModelInstallState.ready
                : (status == ModelStatus.downloading
                    ? ModelInstallState.downloading
                    : (status == ModelStatus.repacking
                        ? ModelInstallState.repacking
                        : ModelInstallState.notInstalled)));

  ModelRuntimeFamilyKind get effectiveRuntimeFamily =>
      runtimeFamily != ModelRuntimeFamilyKind.localWeights
          ? runtimeFamily
          : ModelRuntimeFamilyKind.fromSlugOrId(slug: '', modelId: id);

  bool get isMultimodal => capabilities.isMultimodal;
  bool get supportsVision => capabilities.supportsVision;
  bool get supportsAudio => capabilities.supportsAudio;
  bool get isOsSystemModel =>
      effectiveRuntimeFamily == ModelRuntimeFamilyKind.osSystem;
  bool get isCloudApiModel =>
      effectiveRuntimeFamily == ModelRuntimeFamilyKind.cloudApi;
  bool get isLocalWeightsModel =>
      effectiveRuntimeFamily == ModelRuntimeFamilyKind.localWeights;

  bool get isReady =>
      status == ModelStatus.ready && installState == ModelInstallState.ready;
  bool get isDownloading =>
      status == ModelStatus.downloading &&
      installState == ModelInstallState.downloading;
  bool get isDownloadPaused =>
      !isReady &&
      installState == ModelInstallState.notInstalled &&
      progress is DownloadProgress_Downloading;
  bool get isRepacking => status == ModelStatus.repacking;
  bool get isFailed => status == ModelStatus.failed;
  bool get isInstalled => installState == ModelInstallState.ready;
  bool get isNotInstalled => installState == ModelInstallState.notInstalled;

  /// Whether this entry maps to a valid downloadable Hub repository or known short alias.
  bool get isDownloadable {
    if (!effectiveRuntimeFamily.requiresDownload) {
      return false;
    }
    final String normalizedId = id.trim().toLowerCase();
    if (normalizedId.isEmpty || normalizedId.startsWith('os/')) {
      return false;
    }
    final String? repo = hubRepo?.trim();
    if (repo != null && repo.isNotEmpty) {
      return true;
    }
    return normalizedId.contains('/') ||
        normalizedId == 'edge0-32b' ||
        KnownHubAliases.tryResolve(normalizedId) != null;
  }

  ModelItem copyWith({
    String? id,
    String? name,
    String? description,
    int? sizeBytes,
    ModelStatus? status,
    ModelInstallState? installState,
    DownloadProgress? progress,
    ModelModalityCapabilities? capabilities,
    ModelRuntimeFamilyKind? runtimeFamily,
    String? providerLabel,
    String? sizeTag,
    String? architecture,
    int? numHiddenLayers,
    String? quantizationLabel,
    String? hubRepo,
    String? localPath,
    int? residentMinBytes,
    int? contextLengthTokens,
    bool? isPinnedOfficial,
    bool clearProgress = false,
  }) {
    return ModelItem(
      id: id ?? this.id,
      name: name ?? this.name,
      description: description ?? this.description,
      sizeBytes: sizeBytes ?? this.sizeBytes,
      status: status ?? this.status,
      installState: installState ?? this.installState,
      progress: clearProgress ? null : (progress ?? this.progress),
      capabilities: capabilities ?? this.capabilities,
      runtimeFamily: runtimeFamily ?? this.runtimeFamily,
      providerLabel: providerLabel ?? this.providerLabel,
      sizeTag: sizeTag ?? this.sizeTag,
      architecture: architecture ?? this.architecture,
      numHiddenLayers: numHiddenLayers ?? this.numHiddenLayers,
      quantizationLabel: quantizationLabel ?? this.quantizationLabel,
      hubRepo: hubRepo ?? this.hubRepo,
      localPath: localPath ?? this.localPath,
      residentMinBytes: residentMinBytes ?? this.residentMinBytes,
      contextLengthTokens: contextLengthTokens ?? this.contextLengthTokens,
      isPinnedOfficial: isPinnedOfficial ?? this.isPinnedOfficial,
    );
  }
}
