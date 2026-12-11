import 'dart:async';

import 'package:flutter/foundation.dart' show debugPrint;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/services/webgpu_worker_backend_service.dart';

export '../../../core/services/webgpu_worker_providers.dart'
    show hfBrowserDownloadProvider;

/// Lifecycle phase of a browser HuggingFace-to-local-browser-cache model download.
enum HfBrowserDownloadStatus {
  idle(wireName: 'idle', displayLabel: 'Ready to Download'),
  downloading(
    wireName: 'downloading',
    displayLabel: 'Streaming to Browser Cache...',
  ),
  verifiedInOpfs(
    wireName: 'verified_in_opfs',
    displayLabel: 'Cached in Browser Storage (Ready for WebGPU)',
  ),
  failed(wireName: 'failed', displayLabel: 'Browser Download Failed');

  const HfBrowserDownloadStatus({
    required this.wireName,
    required this.displayLabel,
  });

  final String wireName;
  final String displayLabel;
}

/// Sort order options for HuggingFace Hub Explorer (`L115.A.2`, `L198.F`).
enum HfHubSortOption {
  optimal(wireKey: 'optimal', label: 'Optimal'),
  trending(wireKey: 'trending', label: 'Trending'),
  novelty(wireKey: 'novelty', label: 'Latest'),
  downloads(wireKey: 'downloads', label: 'Downloads'),
  stars(wireKey: 'stars', label: 'Likes'),
  smallest(wireKey: 'smallest', label: 'Smallest'),
  largest(wireKey: 'largest', label: 'Largest');

  const HfHubSortOption({required this.wireKey, required this.label});

  final String wireKey;
  final String label;
}

/// Modality filter options for HuggingFace Hub Explorer (`L115.A.2`).
enum HfHubModalityOption {
  all(wireKey: 'all', label: 'All'),
  multimodal(wireKey: 'multimodal', label: 'Multimodal'),
  vision(wireKey: 'vision', label: 'Vision'),
  audio(wireKey: 'audio', label: 'Audio'),
  video(wireKey: 'video', label: 'Video'),
  reasoning(wireKey: 'reasoning', label: 'Reasoning'),
  tools(wireKey: 'tools', label: 'Tools');

  const HfHubModalityOption({required this.wireKey, required this.label});

  final String wireKey;
  final String label;
}

/// Size bucket options for HuggingFace Hub Explorer (`L115.A.2`).
enum HfHubSizeOption {
  all(wireKey: 'all', label: 'All'),
  sub1b(wireKey: '<1b', label: '<1B'),
  b1To3(wireKey: '1b-3b', label: '1–3B'),
  b4(wireKey: '4b', label: '4B'),
  b8(wireKey: '8b', label: '7–10B'),
  b14To32(wireKey: '10b-20b', label: '10–20B'),
  moe35b(wireKey: '20b+', label: '20B+');

  const HfHubSizeOption({required this.wireKey, required this.label});

  final String wireKey;
  final String label;
}

/// Enriched HuggingFace Hub model card item for UI discovery (`L115.A.2`).
class HfHubModelEntry {
  final String repoId;
  final String modelName;
  final String formattedParams;
  final String? activeParams;
  final String? architecture;
  final String? quantization;
  final int diskBytes;
  final String? contextLengthLabel;
  final String? license;
  final String? summary;
  final int likes;
  final int downloads;
  final double trendingScore;
  final double? optimalScore;
  final String releaseAgeLabel;
  final int releaseAgeDays;
  final bool supportsVision;
  final bool supportsAudio;
  final bool supportsVideo;
  final bool supportsThinking;
  final bool supportsTools;
  final String deviceFitBadge;

  const HfHubModelEntry({
    required this.repoId,
    required this.modelName,
    required this.formattedParams,
    this.activeParams,
    this.architecture,
    this.quantization,
    this.diskBytes = 0,
    this.contextLengthLabel,
    this.license,
    this.summary,
    required this.likes,
    required this.downloads,
    required this.trendingScore,
    this.optimalScore,
    required this.releaseAgeLabel,
    required this.releaseAgeDays,
    this.supportsVision = false,
    this.supportsAudio = false,
    this.supportsVideo = false,
    this.supportsThinking = true,
    this.supportsTools = true,
    required this.deviceFitBadge,
  });

  String get author {
    final int slash = repoId.indexOf('/');
    return slash > 0 ? repoId.substring(0, slash) : '';
  }

  String get paramsWithActive =>
      activeParams != null && activeParams!.isNotEmpty
          ? '$formattedParams ($activeParams active)'
          : formattedParams;

  bool get isMultimodal => supportsVision || supportsAudio || supportsVideo;

  bool matchesQuery(String normalizedQuery) {
    if (normalizedQuery.isEmpty) return true;
    return repoId.toLowerCase().contains(normalizedQuery) ||
        modelName.toLowerCase().contains(normalizedQuery) ||
        (architecture?.toLowerCase().contains(normalizedQuery) ?? false) ||
        (quantization?.toLowerCase().contains(normalizedQuery) ?? false) ||
        (license?.toLowerCase().contains(normalizedQuery) ?? false) ||
        (summary?.toLowerCase().contains(normalizedQuery) ?? false);
  }

  bool matchesModality(HfHubModalityOption filter) {
    switch (filter) {
      case HfHubModalityOption.all:
        return true;
      case HfHubModalityOption.multimodal:
        return isMultimodal;
      case HfHubModalityOption.vision:
        return supportsVision;
      case HfHubModalityOption.audio:
        return supportsAudio;
      case HfHubModalityOption.video:
        return supportsVideo;
      case HfHubModalityOption.reasoning:
        return supportsThinking;
      case HfHubModalityOption.tools:
        return supportsTools;
    }
  }

  bool matchesSize(HfHubSizeOption option) {
    if (option == HfHubSizeOption.all) {
      return true;
    }
    final String cleaned =
        formattedParams.toUpperCase().replaceAll('B', '').trim();
    final double? paramsB = double.tryParse(cleaned);
    if (paramsB == null) {
      return true;
    }
    return switch (option) {
      HfHubSizeOption.all => true,
      HfHubSizeOption.sub1b => paramsB < 1.2,
      HfHubSizeOption.b1To3 => paramsB >= 1.2 && paramsB <= 3.5,
      HfHubSizeOption.b4 => paramsB > 3.5 && paramsB <= 5.5,
      HfHubSizeOption.b8 => paramsB > 5.5 && paramsB <= 10.5,
      HfHubSizeOption.b14To32 => paramsB > 10.5 && paramsB <= 22.0,
      HfHubSizeOption.moe35b => paramsB > 22.0,
    };
  }
}

const List<HfHubModelEntry> defaultHubExplorerCatalog = <HfHubModelEntry>[
  HfHubModelEntry(
    repoId: 'Qwen/Qwen3-VL-4B-Instruct',
    modelName: 'Qwen3-VL-4B-Instruct',
    formattedParams: '4.0B',
    architecture: 'Qwen3-VL',
    quantization: '4-bit',
    diskBytes: 2830000000,
    contextLengthLabel: '128K ctx',
    license: 'Apache-2.0',
    summary:
        'Vision-language instruct model for image and multi-frame video understanding, document OCR, reasoning, and tool calling.',
    likes: 920,
    downloads: 190000,
    trendingScore: 92.0,
    releaseAgeLabel: '3d ago',
    releaseAgeDays: 3,
    supportsVision: true,
    supportsAudio: false,
    supportsVideo: true,
    deviceFitBadge: '2.8 GB · 4-bit',
  ),
  HfHubModelEntry(
    repoId: 'mlx-community/Qwen3.5-4B-MLX-4bit',
    modelName: 'Qwen3.5-4B',
    formattedParams: '4.0B',
    architecture: 'Qwen3.5',
    quantization: '4-bit',
    diskBytes: 3034300695,
    contextLengthLabel: '128K ctx',
    license: 'Apache-2.0',
    summary:
        'Fast everyday 4B instruct model with reasoning and tool calling, sized comfortably for in-browser WebGPU.',
    likes: 1180,
    downloads: 310000,
    trendingScore: 91.0,
    releaseAgeLabel: '3d ago',
    releaseAgeDays: 3,
    supportsVision: false,
    supportsAudio: false,
    supportsVideo: false,
    supportsThinking: true,
    supportsTools: true,
    deviceFitBadge: '2.8 GB · 4-bit',
  ),
  HfHubModelEntry(
    repoId: 'Qwen/Qwen2.5-Omni-7B',
    modelName: 'Qwen2.5-Omni-7B',
    formattedParams: '7.0B',
    architecture: 'Qwen2.5-Omni',
    quantization: '4-bit',
    diskBytes: 4650000000,
    contextLengthLabel: '32K ctx',
    license: 'Apache-2.0',
    summary:
        'End-to-end multimodal model accepting text, images, audio, and video inputs with streaming text and speech generation.',
    likes: 1150,
    downloads: 230000,
    trendingScore: 89.0,
    releaseAgeLabel: '2d ago',
    releaseAgeDays: 2,
    supportsVision: true,
    supportsAudio: true,
    supportsVideo: true,
    deviceFitBadge: '4.7 GB · 4-bit',
  ),
  HfHubModelEntry(
    repoId: 'Edge0/Edge0-35B-A3B-preview',
    modelName: 'Edge0-35B-A3B-preview',
    formattedParams: '35.0B',
    activeParams: '3.0B',
    architecture: 'Qwen3.5 MoE (256E, top-8)',
    quantization: '4-bit',
    diskBytes: 19510000000,
    contextLengthLabel: '256K ctx',
    license: 'Apache-2.0',
    summary:
        'Sparse mixture-of-experts model with 35B total and 3B active parameters per token across hybrid linear-attention and GQA layers.',
    likes: 1120,
    downloads: 290000,
    trendingScore: 82.0,
    releaseAgeLabel: '5d ago',
    releaseAgeDays: 5,
    supportsVision: true,
    supportsAudio: true,
    supportsVideo: true,
    deviceFitBadge: '19.5 GB · MoE',
  ),
  HfHubModelEntry(
    repoId: 'google/gemma-4-e4b-it',
    modelName: 'gemma-4-e4b-it',
    formattedParams: '4.2B',
    architecture: 'Gemma 4 (PLE + Shared KV)',
    quantization: '4-bit',
    diskBytes: 4180000000,
    contextLengthLabel: '128K ctx',
    license: 'Apache-2.0',
    summary:
        'Instruction-tuned multimodal Gemma 4 model with per-layer input embeddings, vision and Conformer audio encoders, and 140+ languages.',
    likes: 740,
    downloads: 280000,
    trendingScore: 76.0,
    releaseAgeLabel: '7d ago',
    releaseAgeDays: 7,
    supportsVision: true,
    supportsAudio: true,
    supportsVideo: true,
    deviceFitBadge: '4.2 GB · 4-bit',
  ),
  HfHubModelEntry(
    repoId: 'openai/whisper-large-v3-turbo',
    modelName: 'whisper-large-v3-turbo',
    formattedParams: '0.8B',
    architecture: 'Whisper (4-layer decoder)',
    quantization: 'FP16',
    diskBytes: 1620000000,
    contextLengthLabel: '128 mel · 99 langs',
    license: 'MIT',
    summary:
        'Pruned Whisper Large-v3 automatic speech recognition and translation model trained on 5M hours of multilingual audio.',
    likes: 1420,
    downloads: 910000,
    trendingScore: 65.0,
    releaseAgeLabel: '60d ago',
    releaseAgeDays: 60,
    supportsVision: false,
    supportsAudio: true,
    supportsVideo: false,
    deviceFitBadge: '1.6 GB · FP16',
  ),
];

/// Per-model download progress snapshot isolated by canonical `repoId` (`L181.D`).
final class HfRepoDownloadEntry {
  final String repoId;
  final String revision;
  final HfBrowserDownloadStatus status;
  final int doneBytes;
  final int totalBytes;
  final double bytesPerSec;
  final int? etaSecs;
  final String? currentFile;
  final String? errorMessage;

  const HfRepoDownloadEntry({
    required this.repoId,
    this.revision = 'main',
    this.status = HfBrowserDownloadStatus.idle,
    this.doneBytes = 0,
    this.totalBytes = 0,
    this.bytesPerSec = 0.0,
    this.etaSecs,
    this.currentFile,
    this.errorMessage,
  });

  bool get isDownloading => status == HfBrowserDownloadStatus.downloading;
  bool get isVerified => status == HfBrowserDownloadStatus.verifiedInOpfs;
  bool get isFailed => status == HfBrowserDownloadStatus.failed;
  bool get isPaused =>
      status == HfBrowserDownloadStatus.idle &&
      doneBytes > 0 &&
      totalBytes > doneBytes;

  double get progressFraction {
    if (status == HfBrowserDownloadStatus.verifiedInOpfs) {
      return 1.0;
    }
    if (totalBytes <= 0) {
      return 0.0;
    }
    return (doneBytes / totalBytes).clamp(0.0, 1.0);
  }
}

/// Immutable state snapshot for the browser HuggingFace model acquisition pipeline.
class HfBrowserDownloadState {
  static const String noRepoSelected = '';

  final HfBrowserDownloadStatus status;
  final String repoId;
  final String revision;
  final int doneBytes;
  final int totalBytes;
  final double bytesPerSec;
  final int? etaSecs;
  final String? currentFile;
  final String? errorMessage;
  final BrowserModelVerdict verdict;
  final bool allowBestEffortStorage;
  final HfHubSortOption sortOption;
  final HfHubModalityOption modalityOption;
  final HfHubSizeOption sizeOption;
  final String searchQuery;
  final List<HfHubModelEntry> catalog;
  final bool isLoadingCatalog;
  final bool isLiveCatalog;
  final Map<String, HfRepoDownloadEntry> downloadsByRepoId;

  const HfBrowserDownloadState({
    this.status = HfBrowserDownloadStatus.idle,
    this.repoId = noRepoSelected,
    this.revision = 'main',
    this.doneBytes = 0,
    this.totalBytes = 0,
    this.bytesPerSec = 0.0,
    this.etaSecs,
    this.currentFile,
    this.errorMessage,
    this.verdict = const BrowserModelVerdict.runnable(),
    this.allowBestEffortStorage = true,
    this.sortOption = HfHubSortOption.trending,
    this.modalityOption = HfHubModalityOption.all,
    this.sizeOption = HfHubSizeOption.all,
    this.searchQuery = '',
    this.catalog = defaultHubExplorerCatalog,
    this.isLoadingCatalog = false,
    this.isLiveCatalog = false,
    this.downloadsByRepoId = const <String, HfRepoDownloadEntry>{},
  });

  const HfBrowserDownloadState.idle({
    this.repoId = noRepoSelected,
    this.revision = 'main',
    this.verdict = const BrowserModelVerdict.runnable(),
    this.allowBestEffortStorage = true,
    this.sortOption = HfHubSortOption.trending,
    this.modalityOption = HfHubModalityOption.all,
    this.sizeOption = HfHubSizeOption.all,
    this.searchQuery = '',
    this.catalog = defaultHubExplorerCatalog,
    this.isLoadingCatalog = false,
    this.isLiveCatalog = false,
    this.downloadsByRepoId = const <String, HfRepoDownloadEntry>{},
  })  : status = HfBrowserDownloadStatus.idle,
        doneBytes = 0,
        totalBytes = 0,
        bytesPerSec = 0.0,
        etaSecs = null,
        currentFile = null,
        errorMessage = null;

  const HfBrowserDownloadState.downloading({
    required this.repoId,
    this.revision = 'main',
    required this.doneBytes,
    required this.totalBytes,
    required this.bytesPerSec,
    this.etaSecs,
    this.currentFile,
    this.verdict = const BrowserModelVerdict.runnable(),
    this.allowBestEffortStorage = true,
    this.sortOption = HfHubSortOption.trending,
    this.modalityOption = HfHubModalityOption.all,
    this.sizeOption = HfHubSizeOption.all,
    this.searchQuery = '',
    this.catalog = defaultHubExplorerCatalog,
    this.isLoadingCatalog = false,
    this.isLiveCatalog = false,
    this.downloadsByRepoId = const <String, HfRepoDownloadEntry>{},
  })  : status = HfBrowserDownloadStatus.downloading,
        errorMessage = null;

  const HfBrowserDownloadState.verifiedInOpfs({
    required this.repoId,
    this.revision = 'main',
    required this.doneBytes,
    required this.totalBytes,
    this.bytesPerSec = 0.0,
    this.verdict = const BrowserModelVerdict.runnable(),
    this.allowBestEffortStorage = true,
    this.sortOption = HfHubSortOption.trending,
    this.modalityOption = HfHubModalityOption.all,
    this.sizeOption = HfHubSizeOption.all,
    this.searchQuery = '',
    this.catalog = defaultHubExplorerCatalog,
    this.isLoadingCatalog = false,
    this.isLiveCatalog = false,
    this.downloadsByRepoId = const <String, HfRepoDownloadEntry>{},
  })  : status = HfBrowserDownloadStatus.verifiedInOpfs,
        etaSecs = 0,
        currentFile = null,
        errorMessage = null;

  const HfBrowserDownloadState.failed({
    required this.repoId,
    this.revision = 'main',
    required String this.errorMessage,
    this.verdict = const BrowserModelVerdict.runnable(),
    this.allowBestEffortStorage = true,
    this.sortOption = HfHubSortOption.trending,
    this.modalityOption = HfHubModalityOption.all,
    this.sizeOption = HfHubSizeOption.all,
    this.searchQuery = '',
    this.catalog = defaultHubExplorerCatalog,
    this.isLoadingCatalog = false,
    this.isLiveCatalog = false,
    this.downloadsByRepoId = const <String, HfRepoDownloadEntry>{},
  })  : status = HfBrowserDownloadStatus.failed,
        doneBytes = 0,
        totalBytes = 0,
        bytesPerSec = 0.0,
        etaSecs = null,
        currentFile = null;

  static String normalizeModelKey(String modelOrRepoId) {
    final String trimmed = modelOrRepoId.trim();
    if (trimmed.isEmpty) return '';
    return WebGpuWorkerProtocol.resolveHubRepo(trimmed).toLowerCase();
  }

  /// Looks up the isolated [HfRepoDownloadEntry] for [modelOrRepoId], never bleeding another model's state (`L181.D`).
  HfRepoDownloadEntry? entryForModel(String modelOrRepoId) {
    final String key = normalizeModelKey(modelOrRepoId);
    if (key.isEmpty) return null;
    final HfRepoDownloadEntry? mapped = downloadsByRepoId[key];
    if (mapped != null) {
      return mapped;
    }
    if (repoId.isNotEmpty && normalizeModelKey(repoId) == key) {
      return HfRepoDownloadEntry(
        repoId: repoId,
        revision: revision,
        status: status,
        doneBytes: doneBytes,
        totalBytes: totalBytes,
        bytesPerSec: bytesPerSec,
        etaSecs: etaSecs,
        currentFile: currentFile,
        errorMessage: errorMessage,
      );
    }
    return null;
  }

  bool isModelDownloading(String modelOrRepoId) =>
      entryForModel(modelOrRepoId)?.isDownloading ?? false;

  bool isModelPaused(String modelOrRepoId) =>
      entryForModel(modelOrRepoId)?.isPaused ?? false;

  bool isModelVerified(String modelOrRepoId) =>
      entryForModel(modelOrRepoId)?.isVerified ?? false;

  double progressForModel(String modelOrRepoId) =>
      entryForModel(modelOrRepoId)?.progressFraction ?? 0.0;

  bool get hasRepoSelected => repoId.trim().isNotEmpty;
  bool get isIdle => status == HfBrowserDownloadStatus.idle;
  bool get isDownloading => status == HfBrowserDownloadStatus.downloading;
  bool get isVerifiedInOpfs => status == HfBrowserDownloadStatus.verifiedInOpfs;
  bool get isFailed => status == HfBrowserDownloadStatus.failed;

  bool get isEffectivelyRunnable =>
      verdict.isRunnable ||
      (allowBestEffortStorage &&
          verdict.status == BrowserModelVerdictStatus.persistenceRefused);

  /// Whether a browser WebGPU/storage capability verdict banner should be shown.
  bool get shouldShowVerdictBanner =>
      verdict.showsDiagnostic &&
      !(allowBestEffortStorage &&
          verdict.status == BrowserModelVerdictStatus.persistenceRefused);

  List<HfHubModelEntry> get filteredModels {
    final String q = searchQuery.trim().toLowerCase();
    final List<HfHubModelEntry> list = catalog.where((HfHubModelEntry item) {
      if (!item.matchesModality(modalityOption)) {
        return false;
      }
      if (!item.matchesSize(sizeOption)) {
        return false;
      }
      if (!item.matchesQuery(q)) {
        return false;
      }
      return true;
    }).toList();

    if (isLiveCatalog) {
      return list;
    }
    list.sort((HfHubModelEntry a, HfHubModelEntry b) {
      return switch (sortOption) {
        // Consume Rust-computed optimalScore directly without re-scoring in Dart.
        HfHubSortOption.optimal =>
          (a.optimalScore != null && b.optimalScore != null)
              ? b.optimalScore!.compareTo(a.optimalScore!)
              : 0,
        HfHubSortOption.trending => b.trendingScore.compareTo(a.trendingScore),
        HfHubSortOption.stars => b.likes.compareTo(a.likes),
        HfHubSortOption.novelty => a.releaseAgeDays.compareTo(b.releaseAgeDays),
        HfHubSortOption.downloads => b.downloads.compareTo(a.downloads),
        HfHubSortOption.smallest => a.diskBytes.compareTo(b.diskBytes),
        HfHubSortOption.largest => b.diskBytes.compareTo(a.diskBytes),
      };
    });
    return list;
  }

  double get progressFraction {
    if (status == HfBrowserDownloadStatus.verifiedInOpfs) {
      return 1.0;
    }
    if (totalBytes <= 0) {
      return 0.0;
    }
    return (doneBytes / totalBytes).clamp(0.0, 1.0);
  }

  double get percentage => progressFraction * 100.0;
  double get megabytesPerSec => bytesPerSec / (1024.0 * 1024.0);

  HfBrowserDownloadState copyWith({
    HfBrowserDownloadStatus? status,
    String? repoId,
    String? revision,
    int? doneBytes,
    int? totalBytes,
    double? bytesPerSec,
    int? etaSecs,
    bool clearEta = false,
    String? currentFile,
    String? errorMessage,
    bool clearError = false,
    BrowserModelVerdict? verdict,
    bool? allowBestEffortStorage,
    HfHubSortOption? sortOption,
    HfHubModalityOption? modalityOption,
    HfHubSizeOption? sizeOption,
    String? searchQuery,
    List<HfHubModelEntry>? catalog,
    bool? isLoadingCatalog,
    bool? isLiveCatalog,
    Map<String, HfRepoDownloadEntry>? downloadsByRepoId,
  }) {
    return HfBrowserDownloadState(
      status: status ?? this.status,
      repoId: repoId ?? this.repoId,
      revision: revision ?? this.revision,
      doneBytes: doneBytes ?? this.doneBytes,
      totalBytes: totalBytes ?? this.totalBytes,
      bytesPerSec: bytesPerSec ?? this.bytesPerSec,
      etaSecs: clearEta ? null : (etaSecs ?? this.etaSecs),
      currentFile: currentFile ?? this.currentFile,
      errorMessage: clearError ? null : (errorMessage ?? this.errorMessage),
      verdict: verdict ?? this.verdict,
      allowBestEffortStorage:
          allowBestEffortStorage ?? this.allowBestEffortStorage,
      sortOption: sortOption ?? this.sortOption,
      modalityOption: modalityOption ?? this.modalityOption,
      sizeOption: sizeOption ?? this.sizeOption,
      searchQuery: searchQuery ?? this.searchQuery,
      catalog: catalog ?? this.catalog,
      isLoadingCatalog: isLoadingCatalog ?? this.isLoadingCatalog,
      isLiveCatalog: isLiveCatalog ?? this.isLiveCatalog,
      downloadsByRepoId: downloadsByRepoId ?? this.downloadsByRepoId,
    );
  }
}

/// StateNotifier tracking HuggingFace Hub -> Browser OPFS download progress, sorting, modality filtering, and [BrowserModelVerdict] gating.
class HfBrowserDownloadNotifier extends StateNotifier<HfBrowserDownloadState> {
  static const Duration _catalogSearchDebounce = Duration(milliseconds: 240);

  WebGpuWorkerBackendService? _backend;
  Timer? _catalogDebounceTimer;
  int _catalogFetchGeneration = 0;

  HfBrowserDownloadNotifier([HfBrowserDownloadState? initialState])
      : super(initialState ?? const HfBrowserDownloadState.idle());

  @override
  void dispose() {
    _catalogDebounceTimer?.cancel();
    super.dispose();
  }

  HfBrowserDownloadState get currentState => state;

  void bindBackend(WebGpuWorkerBackendService backend) {
    _backend = backend;
  }

  void refreshVerdict() {
    final WebGpuWorkerBackendService? service = _backend;
    if (service != null) {
      state = state.copyWith(verdict: service.evaluateModelVerdict());
    }
  }

  void updateVerdict(BrowserModelVerdict verdict) {
    state = state.copyWith(verdict: verdict);
  }

  void setAllowBestEffortStorage(bool allow) {
    state = state.copyWith(allowBestEffortStorage: allow, clearError: allow);
  }

  void setSortOption(HfHubSortOption sort) {
    if (state.sortOption == sort) return;
    state = state.copyWith(sortOption: sort);
    _scheduleLiveCatalogRefresh();
  }

  void setModalityOption(HfHubModalityOption modality) {
    if (state.modalityOption == modality) return;
    state = state.copyWith(modalityOption: modality);
    _scheduleLiveCatalogRefresh();
  }

  void setSizeOption(HfHubSizeOption size) {
    if (state.sizeOption == size) return;
    state = state.copyWith(sizeOption: size);
    _scheduleLiveCatalogRefresh();
  }

  void setSearchQuery(String query) {
    if (state.searchQuery == query) return;
    state = state.copyWith(searchQuery: query);
    _scheduleLiveCatalogRefresh(debounced: true);
  }

  void _scheduleLiveCatalogRefresh({bool debounced = false}) {
    final WebGpuWorkerBackendService? service = _backend;
    if (service == null || !service.supportsLiveHubDiscovery) {
      return;
    }
    _catalogDebounceTimer?.cancel();
    if (debounced) {
      _catalogDebounceTimer = Timer(
        _catalogSearchDebounce,
        () => unawaited(refreshLiveCatalog()),
      );
    } else {
      unawaited(refreshLiveCatalog());
    }
  }

  /// Queries live Hugging Face Hub models via the Rust WebGPU worker (`flm-get`),
  /// preserving the curated fallback catalog only when offline or running in unit tests.
  Future<void> refreshLiveCatalog({String? hfToken}) async {
    final WebGpuWorkerBackendService? service = _backend;
    if (service == null || !service.supportsLiveHubDiscovery || !mounted) {
      return;
    }
    final int generation = ++_catalogFetchGeneration;
    final HfHubSortOption sort = state.sortOption;
    final HfHubModalityOption modality = state.modalityOption;
    final HfHubSizeOption size = state.sizeOption;
    final String query = state.searchQuery;
    state = state.copyWith(isLoadingCatalog: true);
    try {
      final List<HfHubModelEntry> liveItems =
          await service.searchBrowserHubEntries(
        query: query,
        size: size,
        modality: modality,
        sort: sort,
        hfToken: hfToken,
      );
      if (!mounted || generation != _catalogFetchGeneration) {
        return;
      }
      state = state.copyWith(
        catalog: liveItems,
        isLoadingCatalog: false,
        isLiveCatalog: true,
      );
    } on Object catch (error) {
      debugPrint(
        '[HfBrowserDownloadNotifier] Live Hub catalog fetch skipped (using fallback): $error',
      );
      if (!mounted || generation != _catalogFetchGeneration) {
        return;
      }
      state = state.copyWith(isLoadingCatalog: false);
    }
  }

  void setRepoId(String repoId) {
    final String trimmed = repoId.trim();
    if (trimmed.isEmpty) {
      return;
    }
    final BrowserModelVerdict nextVerdict =
        _backend?.evaluateModelVerdict() ?? state.verdict;
    final HfRepoDownloadEntry? existing = state.entryForModel(trimmed);
    state = state.copyWith(
      repoId: trimmed,
      status: existing?.status ?? HfBrowserDownloadStatus.idle,
      doneBytes: existing?.doneBytes ?? 0,
      totalBytes: existing?.totalBytes ?? 0,
      bytesPerSec: existing?.bytesPerSec ?? 0.0,
      etaSecs: existing?.etaSecs,
      clearEta: existing?.etaSecs == null,
      currentFile: existing?.currentFile,
      errorMessage: existing?.errorMessage,
      clearError: existing?.errorMessage == null,
      verdict: nextVerdict,
    );
  }

  void selectPreset(KnownHubAlias alias) => setRepoId(alias.repo);

  Map<String, HfRepoDownloadEntry> _upsertRepoEntry(HfRepoDownloadEntry entry) {
    final String key = HfBrowserDownloadState.normalizeModelKey(entry.repoId);
    if (key.isEmpty) {
      return state.downloadsByRepoId;
    }
    return <String, HfRepoDownloadEntry>{
      ...state.downloadsByRepoId,
      key: entry,
    };
  }

  void setDownloading({
    required String repoId,
    String revision = 'main',
    required int doneBytes,
    required int totalBytes,
    required double bytesPerSec,
    int? etaSecs,
    String? currentFile,
  }) {
    final HfRepoDownloadEntry entry = HfRepoDownloadEntry(
      repoId: repoId,
      revision: revision,
      status: HfBrowserDownloadStatus.downloading,
      doneBytes: doneBytes,
      totalBytes: totalBytes,
      bytesPerSec: bytesPerSec,
      etaSecs: etaSecs,
      currentFile: currentFile,
    );
    state = state.copyWith(
      status: HfBrowserDownloadStatus.downloading,
      repoId: repoId,
      revision: revision,
      doneBytes: doneBytes,
      totalBytes: totalBytes,
      bytesPerSec: bytesPerSec,
      etaSecs: etaSecs,
      currentFile: currentFile,
      clearError: true,
      downloadsByRepoId: _upsertRepoEntry(entry),
    );
  }

  void setVerifiedInOpfs({
    required String repoId,
    String revision = 'main',
    required int doneBytes,
    required int totalBytes,
    double bytesPerSec = 0.0,
  }) {
    final HfRepoDownloadEntry entry = HfRepoDownloadEntry(
      repoId: repoId,
      revision: revision,
      status: HfBrowserDownloadStatus.verifiedInOpfs,
      doneBytes: doneBytes,
      totalBytes: totalBytes,
      bytesPerSec: bytesPerSec,
      etaSecs: 0,
    );
    state = state.copyWith(
      status: HfBrowserDownloadStatus.verifiedInOpfs,
      repoId: repoId,
      revision: revision,
      doneBytes: doneBytes,
      totalBytes: totalBytes,
      bytesPerSec: bytesPerSec,
      etaSecs: 0,
      clearError: true,
      downloadsByRepoId: _upsertRepoEntry(entry),
    );
  }

  void setFailed({
    required String repoId,
    String revision = 'main',
    required String errorMessage,
  }) {
    final bool sameRepo =
        repoId.trim().isNotEmpty && repoId.trim() == state.repoId.trim();
    final HfRepoDownloadEntry entry = HfRepoDownloadEntry(
      repoId: repoId,
      revision: revision,
      status: HfBrowserDownloadStatus.failed,
      errorMessage: errorMessage,
    );
    state = state.copyWith(
      status: HfBrowserDownloadStatus.failed,
      repoId: repoId,
      revision: revision,
      errorMessage: errorMessage,
      doneBytes: sameRepo ? state.doneBytes : 0,
      totalBytes: sameRepo ? state.totalBytes : 0,
      bytesPerSec: 0.0,
      clearEta: true,
      downloadsByRepoId: _upsertRepoEntry(entry),
    );
  }

  /// Clears any cached status entry for an evicted, deleted, or poisoned OPFS repository.
  void clearPoisonedRepo(String repoId) {
    final String trimmed = repoId.trim();
    if (trimmed.isEmpty) return;
    final String normalizedKey =
        HfBrowserDownloadState.normalizeModelKey(trimmed);
    final Map<String, HfRepoDownloadEntry> nextMap =
        Map<String, HfRepoDownloadEntry>.of(state.downloadsByRepoId)
          ..remove(trimmed)
          ..remove(normalizedKey);
    final bool isFocused = state.repoId.trim() == trimmed ||
        HfBrowserDownloadState.normalizeModelKey(state.repoId) == normalizedKey;
    if (isFocused) {
      state = state.copyWith(
        repoId: '',
        status: HfBrowserDownloadStatus.idle,
        doneBytes: 0,
        totalBytes: 0,
        bytesPerSec: 0.0,
        clearEta: true,
        clearError: true,
        downloadsByRepoId:
            Map<String, HfRepoDownloadEntry>.unmodifiable(nextMap),
      );
    } else if (nextMap.length != state.downloadsByRepoId.length) {
      state = state.copyWith(
        downloadsByRepoId:
            Map<String, HfRepoDownloadEntry>.unmodifiable(nextMap),
      );
    }
  }

  static const String noRepoSelectedError =
      'No HuggingFace repository selected: pick a known alias or enter owner/repo.';

  static const String noBackendBoundError =
      'Browser download backend is not bound; the WebGPU worker service was not initialised.';

  Future<void> startDownload({
    String? repoId,
    String revision = 'main',
    String? hfToken,
  }) async {
    final String targetRepo = (repoId ?? state.repoId).trim();
    if (targetRepo.isEmpty) {
      setFailed(
        repoId: HfBrowserDownloadState.noRepoSelected,
        revision: revision,
        errorMessage: noRepoSelectedError,
      );
      return;
    }

    final WebGpuWorkerBackendService? service = _backend;
    final BrowserModelVerdict latestVerdict =
        service?.evaluateModelVerdict() ?? state.verdict;
    final bool runnable = latestVerdict.isRunnable ||
        (state.allowBestEffortStorage &&
            latestVerdict.status ==
                BrowserModelVerdictStatus.persistenceRefused);
    if (!runnable) {
      state = state.copyWith(
        repoId: targetRepo,
        verdict: latestVerdict,
        status: HfBrowserDownloadStatus.failed,
        errorMessage: latestVerdict.reason,
      );
      return;
    }
    if (service == null) {
      setFailed(
        repoId: targetRepo,
        revision: revision,
        errorMessage: noBackendBoundError,
      );
      return;
    }

    try {
      await service
          .streamBrowserModelDownload(
            repoId: targetRepo,
            revision: revision,
            hfToken: hfToken,
          )
          .drain<void>();
    } on WebGpuWorkerException catch (error) {
      setFailed(
        repoId: targetRepo,
        revision: revision,
        errorMessage: error.toString(),
      );
    }
  }

  /// Pauses a specific model download (`[repoId]` or focused `state.repoId`), preserving its partial bytes without mutating other models (`L181.D`).
  Future<void> pauseDownload([String? repoId]) async {
    final WebGpuWorkerBackendService? service = _backend;
    final String rawTarget = (repoId ?? state.repoId).trim();
    if (rawTarget.isEmpty) {
      return;
    }
    final String resolvedRepo =
        KnownHubAliases.tryResolve(rawTarget)?.repo ?? rawTarget;
    final String targetKey =
        HfBrowserDownloadState.normalizeModelKey(resolvedRepo);
    if (service != null) {
      await service.cancelDownload(resolvedRepo);
    }
    final HfRepoDownloadEntry? currentEntry = state.entryForModel(resolvedRepo);
    final Map<String, HfRepoDownloadEntry> nextMap =
        Map<String, HfRepoDownloadEntry>.from(state.downloadsByRepoId);
    if (currentEntry != null) {
      nextMap[targetKey] = HfRepoDownloadEntry(
        repoId: currentEntry.repoId,
        revision: currentEntry.revision,
        status: HfBrowserDownloadStatus.idle,
        doneBytes: currentEntry.doneBytes,
        totalBytes: currentEntry.totalBytes,
        bytesPerSec: 0.0,
      );
    }
    final bool isFocused =
        HfBrowserDownloadState.normalizeModelKey(state.repoId) == targetKey;
    state = state.copyWith(
      status: isFocused && state.isDownloading
          ? HfBrowserDownloadStatus.idle
          : null,
      bytesPerSec: isFocused ? 0.0 : null,
      clearEta: isFocused,
      clearError: isFocused,
      downloadsByRepoId: nextMap,
    );
  }

  /// Cancels a specific model download (`[repoId]` or focused `state.repoId`) and deletes ONLY that model's partial files (`L181.D`).
  Future<void> cancelDownload([String? repoId]) async {
    final WebGpuWorkerBackendService? service = _backend;
    final String rawTarget = (repoId ?? state.repoId).trim();
    if (rawTarget.isEmpty) {
      return;
    }
    final String resolvedRepo =
        KnownHubAliases.tryResolve(rawTarget)?.repo ?? rawTarget;
    final String targetKey =
        HfBrowserDownloadState.normalizeModelKey(resolvedRepo);
    if (service != null) {
      await service.cancelDownload(resolvedRepo);
      await service.deleteModel(resolvedRepo);
    }
    final Map<String, HfRepoDownloadEntry> nextMap =
        Map<String, HfRepoDownloadEntry>.from(state.downloadsByRepoId)
          ..remove(targetKey);
    final bool isFocused =
        HfBrowserDownloadState.normalizeModelKey(state.repoId) == targetKey;
    state = state.copyWith(
      status: isFocused ? HfBrowserDownloadStatus.idle : null,
      doneBytes: isFocused ? 0 : null,
      totalBytes: isFocused ? 0 : null,
      bytesPerSec: isFocused ? 0.0 : null,
      clearEta: isFocused,
      clearError: isFocused,
      downloadsByRepoId: nextMap,
    );
  }

  /// Marks [repoId] (or all active downloads when `'*'`) as no longer actively streaming.
  void markDownloadStopped(String repoId) {
    final String trimmed = repoId.trim();
    if (trimmed.isEmpty || trimmed == '*') {
      final Map<String, HfRepoDownloadEntry> nextMap =
          <String, HfRepoDownloadEntry>{};
      for (final MapEntry<String, HfRepoDownloadEntry> entry
          in state.downloadsByRepoId.entries) {
        final HfRepoDownloadEntry value = entry.value;
        nextMap[entry.key] = value.isDownloading
            ? HfRepoDownloadEntry(
                repoId: value.repoId,
                revision: value.revision,
                status: HfBrowserDownloadStatus.idle,
                doneBytes: value.doneBytes,
                totalBytes: value.totalBytes,
                bytesPerSec: 0.0,
              )
            : value;
      }
      state = state.copyWith(
        status: state.isDownloading ? HfBrowserDownloadStatus.idle : null,
        bytesPerSec: 0.0,
        clearEta: true,
        downloadsByRepoId: nextMap,
      );
      return;
    }
    final String resolvedRepo =
        KnownHubAliases.tryResolve(trimmed)?.repo ?? trimmed;
    final String targetKey =
        HfBrowserDownloadState.normalizeModelKey(resolvedRepo);
    final HfRepoDownloadEntry? currentEntry = state.entryForModel(resolvedRepo);
    final Map<String, HfRepoDownloadEntry> nextMap =
        Map<String, HfRepoDownloadEntry>.from(state.downloadsByRepoId);
    if (currentEntry != null && currentEntry.isDownloading) {
      nextMap[targetKey] = HfRepoDownloadEntry(
        repoId: currentEntry.repoId,
        revision: currentEntry.revision,
        status: HfBrowserDownloadStatus.idle,
        doneBytes: currentEntry.doneBytes,
        totalBytes: currentEntry.totalBytes,
        bytesPerSec: 0.0,
      );
    }
    final bool isFocused =
        HfBrowserDownloadState.normalizeModelKey(state.repoId) == targetKey;
    state = state.copyWith(
      status: isFocused && state.isDownloading
          ? HfBrowserDownloadStatus.idle
          : null,
      bytesPerSec: isFocused ? 0.0 : null,
      clearEta: isFocused,
      downloadsByRepoId: nextMap,
    );
  }

  /// Zeroes cached byte counters for [repoId] after an explicit cancel/delete
  /// (never mutating an already-restarted active download).
  void clearStoppedProgress(String repoId) {
    final String trimmed = repoId.trim();
    if (trimmed.isEmpty) return;
    final String resolvedRepo =
        KnownHubAliases.tryResolve(trimmed)?.repo ?? trimmed;
    final String targetKey =
        HfBrowserDownloadState.normalizeModelKey(resolvedRepo);
    final HfRepoDownloadEntry? entry = state.downloadsByRepoId[targetKey];
    if (entry != null && entry.isDownloading) {
      return;
    }
    final Map<String, HfRepoDownloadEntry> nextMap =
        Map<String, HfRepoDownloadEntry>.from(state.downloadsByRepoId)
          ..remove(targetKey);
    final bool isFocused =
        HfBrowserDownloadState.normalizeModelKey(state.repoId) == targetKey;
    if (isFocused && state.isDownloading) {
      return;
    }
    state = state.copyWith(
      status: isFocused ? HfBrowserDownloadStatus.idle : null,
      doneBytes: isFocused ? 0 : null,
      totalBytes: isFocused ? 0 : null,
      bytesPerSec: isFocused ? 0.0 : null,
      clearEta: isFocused,
      clearError: isFocused,
      downloadsByRepoId: nextMap,
    );
  }

  /// Clears stale `verifiedInOpfs` status when the worker reports zero cached OPFS models.
  void clearVerifiedInOpfsState() {
    if (state.isDownloading) return;
    final Map<String, HfRepoDownloadEntry> nextMap =
        <String, HfRepoDownloadEntry>{
      for (final MapEntry<String, HfRepoDownloadEntry> entry
          in state.downloadsByRepoId.entries)
        if (!entry.value.isVerified) entry.key: entry.value,
    };
    final bool clearFocused = state.isVerifiedInOpfs;
    if (!clearFocused && nextMap.length == state.downloadsByRepoId.length) {
      return;
    }
    state = state.copyWith(
      status: clearFocused ? HfBrowserDownloadStatus.idle : null,
      doneBytes: clearFocused ? 0 : null,
      totalBytes: clearFocused ? 0 : null,
      bytesPerSec: clearFocused ? 0.0 : null,
      clearEta: clearFocused,
      clearError: clearFocused,
      downloadsByRepoId: Map<String, HfRepoDownloadEntry>.unmodifiable(nextMap),
    );
  }

  /// Resumes a paused browser OPFS download from the last flushed OPFS `.part` byte offset.
  Future<void> resumeDownload({String? hfToken}) => startDownload(
        repoId: state.repoId,
        revision: state.revision,
        hfToken: hfToken,
      );
}
