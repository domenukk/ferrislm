export 'cloud_tier_controls.dart';
export 'hf_browser_download_card.dart'
    show BrowserVerdictBanner, HfBrowserDownloadCard;
export 'model_training_studio_sheet.dart';
export 'widgets/categorized_model_list_header.dart';
export 'widgets/model_catalogue_status_views.dart';
export 'widgets/model_manager_app_bar.dart';
export 'widgets/model_manager_tab_bar.dart';

import 'dart:async';

import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/router/app_router.dart';
import '../../../core/services/backend_service_provider.dart';
import '../../../core/widgets/ui_search_bar.dart';
import '../../../rust/api/dto.dart';
import '../../../rust/api/mirror/models.dart';
import '../../benchmark/presentation/model_benchmark_sheet.dart';
import '../../chat/presentation/empty_chat_onboarding_coordinator.dart'
    show showOnboardingWizardDialog;
import '../../models/providers/model_provider.dart';
import '../../settings/presentation/adapters_screen.dart';
import '../models/model_item.dart';
import 'capability_check_banner.dart';
import 'cloud_tier_controls.dart';
import 'disk_budget_widget.dart';
import 'download_progress_card.dart';
import 'hf_browser_download_card.dart';
import 'hf_mirror_settings_dialog.dart';
import 'hub_explorer_panel.dart';
import 'model_card.dart';
import 'model_training_studio_sheet.dart';
import 'onboarding_wizard_modal.dart';
import 'widgets/categorized_model_list_header.dart';
import 'widgets/free_space_sheet.dart';
import 'widgets/metered_cellular_download_listener.dart';
import 'widgets/model_catalogue_status_views.dart';
import 'widgets/model_manager_app_bar.dart';
import 'widgets/model_manager_tab_bar.dart';

part 'model_card_item.dart';

/// Screen interface for browsing, downloading, verifying, and repacking model checkpoints.
class ModelManagerScreen extends ConsumerStatefulWidget {
  /// Shown when the backend catalogue loaded but contains no entries.
  static const String noModelsInCatalogue =
      'No models installed or available for download from this backend.';

  /// Prefix for the catalogue fetch failure message.
  static const String modelCatalogueLoadFailed =
      'Could not load the model catalogue: ';

  /// Label of the catalogue retry action.
  static const String retryButton = 'Retry';

  const ModelManagerScreen({super.key});

  @override
  ConsumerState<ModelManagerScreen> createState() => _ModelManagerScreenState();
}

final class _CachedModelCardEntry {
  final ModelItem model;
  final BrowserModelVerdict verdict;
  final bool allowBestEffortStorage;
  final bool isActiveModel;
  final Brightness brightness;
  final Widget subtree;

  const _CachedModelCardEntry({
    required this.model,
    required this.verdict,
    required this.allowBestEffortStorage,
    required this.isActiveModel,
    required this.brightness,
    required this.subtree,
  });

  bool matches({
    required ModelItem nextModel,
    required BrowserModelVerdict nextVerdict,
    required bool nextAllowBestEffortStorage,
    required bool nextIsActiveModel,
    required Brightness nextBrightness,
  }) =>
      identical(model, nextModel) &&
      verdict == nextVerdict &&
      allowBestEffortStorage == nextAllowBestEffortStorage &&
      isActiveModel == nextIsActiveModel &&
      brightness == nextBrightness;
}

class _ModelManagerScreenState extends ConsumerState<ModelManagerScreen> {
  static const int _kFallbackUnrankedSize = 1 << 60;
  static const int _kMaxCachedModelCards = 128;
  static const double _kModelListCacheExtent = 720.0;
  static const int _kMinVisibleStorageGaugeBytes = 1024 * 1024;

  String _searchQuery = '';
  bool _showHubExplorer = false;
  final Map<String, _CachedModelCardEntry> _cachedModelCards =
      <String, _CachedModelCardEntry>{};
  int? _cachedDownloadableSignature;
  Map<String, ModelFitnessDto>? _cachedFitnessById;
  List<ModelItem> _cachedSortedDownloadable = const <ModelItem>[];
  int? _cachedReadyDiskSignature;
  int _cachedReadyDiskBytes = 0;

  @override
  void initState() {
    super.initState();
    _showHubExplorer = ref.read(routerProvider).initialModelsHubTab;
  }

  @override
  void dispose() {
    _cachedModelCards.clear();
    super.dispose();
  }

  Widget _buildMemoizedModelCard(
    BuildContext context,
    ThemeData theme,
    ModelItem model,
    ModelManagerNotifier notifier, {
    required BrowserModelVerdict verdict,
    required bool allowBestEffortStorage,
    required bool isActiveModel,
  }) {
    final String modelId = model.id;
    final Brightness brightness = theme.brightness;
    final _CachedModelCardEntry? cached = _cachedModelCards.remove(modelId);
    if (cached != null &&
        cached.matches(
          nextModel: model,
          nextVerdict: verdict,
          nextAllowBestEffortStorage: allowBestEffortStorage,
          nextIsActiveModel: isActiveModel,
          nextBrightness: brightness,
        )) {
      _cachedModelCards[modelId] = cached;
      return cached.subtree;
    }
    final Widget subtree = RepaintBoundary(
      key: ValueKey<String>('model_card_boundary_$modelId'),
      child: _buildModelCard(
        context,
        theme,
        model,
        notifier,
        verdict: verdict,
        allowBestEffortStorage: allowBestEffortStorage,
        isActiveModel: isActiveModel,
      ),
    );
    while (_cachedModelCards.length >= _kMaxCachedModelCards) {
      _cachedModelCards.remove(_cachedModelCards.keys.first);
    }
    _cachedModelCards[modelId] = _CachedModelCardEntry(
      model: model,
      verdict: verdict,
      allowBestEffortStorage: allowBestEffortStorage,
      isActiveModel: isActiveModel,
      brightness: brightness,
      subtree: subtree,
    );
    return subtree;
  }

  List<ModelItem> _resolveSortedDownloadableModels(
    ModelManagerState state,
    Iterable<ModelItem> candidates,
  ) {
    final List<ModelItem> list = candidates.toList(growable: false);
    if (list.isEmpty) {
      return const <ModelItem>[];
    }
    int signature = list.length;
    for (final ModelItem item in list) {
      signature = Object.hash(signature, item.id, item.sizeBytes, item.status);
    }
    if (_cachedDownloadableSignature == signature &&
        identical(_cachedFitnessById, state.modelFitnessById) &&
        _cachedSortedDownloadable.length == list.length) {
      final Map<String, ModelItem> latestById = <String, ModelItem>{
        for (final ModelItem item in list) item.id: item,
      };
      bool allPresent = true;
      for (final ModelItem prev in _cachedSortedDownloadable) {
        if (!latestById.containsKey(prev.id)) {
          allPresent = false;
          break;
        }
      }
      if (allPresent) {
        final bool allIdentical = _cachedSortedDownloadable.every(
          (ModelItem prev) => identical(prev, latestById[prev.id]),
        );
        if (allIdentical) {
          return _cachedSortedDownloadable;
        }
        final List<ModelItem> refreshed = <ModelItem>[
          for (final ModelItem prev in _cachedSortedDownloadable)
            latestById[prev.id]!,
        ];
        _cachedSortedDownloadable = refreshed;
        return refreshed;
      }
    }
    final List<ModelItem> sorted = List<ModelItem>.of(list)
      ..sort((ModelItem a, ModelItem b) {
        final int rankA = state.modelFitnessById[a.id]?.recommendationRank ??
            (a.sizeBytes > 0 ? a.sizeBytes : _kFallbackUnrankedSize);
        final int rankB = state.modelFitnessById[b.id]?.recommendationRank ??
            (b.sizeBytes > 0 ? b.sizeBytes : _kFallbackUnrankedSize);
        final int cmp = rankA.compareTo(rankB);
        return cmp != 0 ? cmp : a.id.compareTo(b.id);
      });
    _cachedDownloadableSignature = signature;
    _cachedFitnessById = state.modelFitnessById;
    _cachedSortedDownloadable = sorted;
    return sorted;
  }

  int _resolveUsedDiskBytes(ModelManagerState state) {
    if (state.usedDiskBytes > 0) {
      return state.usedDiskBytes;
    }
    int sig = 0;
    for (final ModelItem m in state.models) {
      if (m.isReady && !m.id.startsWith('cloud:')) {
        sig = Object.hash(sig, m.id, m.sizeBytes);
      }
    }
    if (_cachedReadyDiskSignature == sig) {
      return _cachedReadyDiskBytes;
    }
    int sum = 0;
    for (final ModelItem m in state.models) {
      if (m.isReady && !m.id.startsWith('cloud:')) {
        sum += m.sizeBytes;
      }
    }
    _cachedReadyDiskSignature = sig;
    _cachedReadyDiskBytes = sum;
    return sum;
  }

  bool _matchesSearch(ModelItem model, String query) {
    final normalized = query.trim().toLowerCase();
    if (normalized.isEmpty) return true;
    return model.name.toLowerCase().contains(normalized) ||
        model.id.toLowerCase().contains(normalized) ||
        (model.hubRepo ?? '').toLowerCase().contains(normalized) ||
        (model.architecture ?? '').toLowerCase().contains(normalized) ||
        model.description.toLowerCase().contains(normalized) ||
        model.status.name.toLowerCase().contains(normalized);
  }

  void _showHfMirrorDialog(BuildContext context) {
    HfMirrorSettingsDialog.show(context);
  }

  void _showImportModal(BuildContext context) {
    unawaited(
      showOnboardingWizardDialog(
        context,
        ref,
        title: 'Add or Import Model',
        submitLabel: 'Import & Activate',
        completeOnboardingOnFinish: false,
        onCompletedToast: (OnboardingPathway pathway, String trimmed) {
          if (context.mounted) {
            NotificationCoordinator.notifyFromSnackBar(
              context,
              SnackBar(
                content: Text('Configured ${pathway.label}: $trimmed'),
              ),
            );
          }
        },
      ),
    );
  }

  void _showAddRemoteModelModal(BuildContext context) {
    AddCloudModelDialog.show(context);
  }

  List<ModelItem> _resolveVisibleModels(
    ModelManagerState state,
    UnifiedTierCatalogueState tierState,
    TargetPlatform platform,
  ) {
    return <ModelItem>[
      for (final m in state.models)
        if ((!m.id.startsWith('os/') ||
                (tierState.osSystemModelsEnabled[m.id] ?? true)) &&
            isOsModelAvailableOnPlatform(m.id, platform))
          tierState.cloudCatalogueModels.containsKey(m.id)
              ? m.copyWith(name: tierState.cloudCatalogueModels[m.id])
              : m,
      if (state.models.isNotEmpty)
        for (final entry in tierState.cloudCatalogueModels.entries)
          if (!state.models.any((m) => m.id == entry.key))
            ModelItem(
              id: entry.key,
              name: entry.value,
              description: 'Remote API Endpoint (${entry.key})',
              sizeBytes: 0,
              status: ModelStatus.ready,
              runtimeFamily: ModelRuntimeFamilyKind.cloudApi,
              providerLabel: 'Cloud API',
              sizeTag: tierState.tierTagFor(entry.key, isCloud: true).shortTag,
              capabilities: const ModelModalityCapabilities(
                supportsVision: true,
                supportsAudio: false,
                supportsTools: true,
                supportsThinking: true,
              ),
            ),
    ];
  }

  List<ModelItem> _filterModels(List<ModelItem> visibleModels) {
    return visibleModels
        .where((ModelItem m) => _matchesSearch(m, _searchQuery))
        .toList(growable: false);
  }

  List<Widget> _buildCatalogueHeaderControls(
    BuildContext context,
    ModelManagerState state,
    ModelManagerNotifier notifier,
    List<ModelItem> visibleModels,
    List<ModelItem> filteredModels, {
    required bool isWebGpuBackend,
    required BrowserModelVerdict browserVerdict,
    required bool hasActiveTierAssignment,
    required bool showSearchBar,
    required HfBrowserDownloadState? webDownloadState,
  }) {
    final Set<String> filteredIds = <String>{
      for (final ModelItem fm in filteredModels) fm.id,
    };
    final String activeWebDownloadRepoLower =
        webDownloadState?.repoId.trim().toLowerCase() ?? '';
    final bool hasVisibleDownloadingWebCard =
        activeWebDownloadRepoLower.isNotEmpty &&
            filteredModels.any(
              (ModelItem m) =>
                  (m.isDownloading ||
                      (m.progress is DownloadProgress_Downloading &&
                          !m.isReady)) &&
                  (m.id.toLowerCase() == activeWebDownloadRepoLower ||
                      (m.hubRepo?.toLowerCase() == activeWebDownloadRepoLower)),
            );
    return <Widget>[
      if (showSearchBar) ...<Widget>[
        UiSearchBar(
          searchFieldKey: const Key('model_manager_search_field'),
          clearButtonKey: const Key('model_manager_search_clear_button'),
          hintText:
              MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint
                  ? 'Search models by name, family, or quant...'
                  : StringConstants.searchModelsPlaceholder,
          query: _searchQuery,
          onQueryChanged: (q) {
            setState(() => _searchQuery = q);
            if (isWebGpuBackend) {
              ref.read(hfBrowserDownloadProvider.notifier).setSearchQuery(q);
            }
          },
          matchCount: filteredModels.length,
          totalCount: visibleModels.length,
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
      ],
      if (state.errorMessage != null) ...<Widget>[
        ModelManagerErrorBanner(
          errorMessage: HfBrowserDownloadCard.sanitizeBrowserStorageLabel(
            state.errorMessage!,
          ),
        ),
        if (ModelStorageFit.isQuotaErrorMessage(state.errorMessage) &&
            ModelStorageFit.collectPruneCandidates(state.models)
                .isNotEmpty) ...<Widget>[
          const SizedBox(height: 4.0),
          Align(
            alignment: Alignment.centerRight,
            child: TextButton(
              key: const Key('model_manager_error_free_space_button'),
              onPressed: () => unawaited(FreeSpaceSheet.show(context)),
              child: const Text('Free space'),
            ),
          ),
        ],
        const SizedBox(height: LayoutConstants.spacingSmall),
      ],
      if (isWebGpuBackend &&
          webDownloadState != null &&
          webDownloadState.shouldShowVerdictBanner) ...<Widget>[
        BrowserVerdictBanner(
          state: webDownloadState,
          onAllowBestEffortStorage: () => ref
              .read(hfBrowserDownloadProvider.notifier)
              .setAllowBestEffortStorage(true),
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
      ] else if (!(isWebGpuBackend && browserVerdict.showsDiagnostic) &&
          state.capabilityError != null) ...<Widget>[
        CapabilityCheckBanner(
          executionPath: state.executionPath,
          capabilityError: state.capabilityError,
          onRetry: notifier.checkCapabilities,
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
      ],
      if (_resolveUsedDiskBytes(state) >= _kMinVisibleStorageGaugeBytes ||
          state.storageStatsError != null ||
          state.models.any(
              (ModelItem m) => m.isReady && m.isLocalWeightsModel)) ...<Widget>[
        DiskBudgetWidget(
          usedBytes: _resolveUsedDiskBytes(state),
          totalBudgetBytes: state.totalBudgetBytes,
          freeBytes: state.availableDiskBytes,
          storageStatsError: state.storageStatsError,
          onManageStorage:
              ModelStorageFit.collectPruneCandidates(state.models).isNotEmpty
                  ? () => unawaited(FreeSpaceSheet.show(context))
                  : null,
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
      ],
      if (isWebGpuBackend &&
          webDownloadState != null &&
          webDownloadState.isDownloading &&
          !hasVisibleDownloadingWebCard) ...<Widget>[
        Padding(
          padding: const EdgeInsets.only(bottom: LayoutConstants.spacingSmall),
          child: DownloadProgressCard(
            key: const Key('ongoing_web_hf_download_banner'),
            title: 'Downloading: ${webDownloadState.repoId}',
            progress: DownloadProgress_Downloading(
              doneBytes: BigInt.from(webDownloadState.doneBytes),
              totalBytes: BigInt.from(
                webDownloadState.totalBytes > 0
                    ? webDownloadState.totalBytes
                    : 1,
              ),
              bytesPerS: webDownloadState.bytesPerSec,
            ),
            onCancel: () =>
                ref.read(hfBrowserDownloadProvider.notifier).cancelDownload(),
          ),
        ),
      ],
      if (hasActiveTierAssignment) ...<Widget>[
        const ActiveTierAssignmentBar(),
        const SizedBox(height: LayoutConstants.spacingSmall),
      ],
      for (final dlModel in state.models.where(
        (m) =>
            (m.isDownloading ||
                (m.progress is DownloadProgress_Downloading && !m.isReady)) &&
            !filteredIds.contains(m.id),
      ))
        Padding(
          padding: const EdgeInsets.only(bottom: LayoutConstants.spacingSmall),
          child: RepaintBoundary(
            child: DownloadProgressCard(
              key: Key('ongoing_download_banner_${dlModel.id}'),
              title: dlModel.isDownloading
                  ? 'Downloading: ${dlModel.name}'
                  : 'Download Paused: ${dlModel.name}',
              progress: dlModel.progress is DownloadProgress_Downloading
                  ? dlModel.progress! as DownloadProgress_Downloading
                  : DownloadProgress_Downloading(
                      doneBytes: BigInt.from(dlModel.sizeBytes),
                      totalBytes: BigInt.from(dlModel.sizeBytes),
                      bytesPerS: 0.0,
                    ),
              onPause: dlModel.isDownloading
                  ? () => notifier.pauseDownload(dlModel.id)
                  : null,
              onResume: !dlModel.isDownloading
                  ? () => notifier.downloadModel(dlModel.id)
                  : null,
              onCancel: () => notifier.cancelDownload(dlModel.id),
            ),
          ),
        ),
    ];
  }

  PreferredSizeWidget _buildAppBar(
    BuildContext context, {
    required String? benchmarkableModelId,
  }) {
    return ModelManagerAppBar(
      onBack: () {
        if (!ref.read(routerProvider.notifier).pop()) {
          ref.read(routerProvider.notifier).openSettings();
        }
      },
      onAddRemoteModel: () => _showAddRemoteModelModal(context),
      onOpenAdapters: () {
        final String? activeConvId =
            ref.read(routerProvider).selectedConversationId;
        Navigator.of(context).push(
          MaterialPageRoute<void>(
            builder: (_) => activeConvId != null && activeConvId.isNotEmpty
                ? AdaptersScreen(conversationId: activeConvId)
                : const AdaptersScreen(),
          ),
        );
      },
      onOpenBenchmark: benchmarkableModelId != null
          ? () => showModelBenchmarkSheet(
                context,
                modelId: benchmarkableModelId,
              )
          : null,
      onOpenTrainingStudio: () => showModelTrainingStudioSheet(
        context,
        initialTab: TrainingStudioWorkflowTab.teacherStudentDistil,
      ),
      onShowHfMirror: () => _showHfMirrorDialog(context),
      onImportModel: () => _showImportModal(context),
    );
  }

  @override
  Widget build(BuildContext context) {
    ref.listen<bool>(
      routerProvider.select((RouterState r) => r.initialModelsHubTab),
      (bool? previous, bool next) {
        if (mounted && _showHubExplorer != next) {
          setState(() => _showHubExplorer = next);
        }
      },
    );
    if (_showHubExplorer) {
      final String? benchmarkableModelId = ref.watch(
        modelManagerProvider.select(
          (ModelManagerState s) =>
              s.activeModel.isReady && s.activeModel.isLocalWeightsModel
                  ? s.activeModel.id
                  : null,
        ),
      );
      return Scaffold(
        appBar: _buildAppBar(
          context,
          benchmarkableModelId: benchmarkableModelId,
        ),
        body: MeteredCellularDownloadListener(
          child: Padding(
            padding: const EdgeInsets.fromLTRB(
              LayoutConstants.spacingMedium,
              LayoutConstants.spacingMedium,
              LayoutConstants.spacingMedium,
              0.0,
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: <Widget>[
                ModelManagerTabBar(
                  showHubExplorer: true,
                  onTabSelected: (bool showHub) {
                    setState(() => _showHubExplorer = showHub);
                  },
                ),
                const SizedBox(height: LayoutConstants.spacingTiny),
                const Expanded(
                  child: HubExplorerPanel(
                    key: Key('model_manager_hub_explorer_panel'),
                  ),
                ),
              ],
            ),
          ),
        ),
      );
    }

    final ModelManagerState state = ref.watch(modelManagerProvider);
    final ModelManagerNotifier notifier =
        ref.read(modelManagerProvider.notifier);
    final UnifiedTierCatalogueState tierState =
        ref.watch(unifiedTierCatalogueProvider);
    final ThemeData theme = Theme.of(context);
    final backend = ref.watch(backendServiceProvider);
    final bool isWebGpuBackend = backend is WebGpuWorkerBackendService;
    final HfBrowserDownloadState? webDownloadState =
        isWebGpuBackend ? ref.watch(hfBrowserDownloadProvider) : null;
    final BrowserModelVerdict browserVerdict =
        webDownloadState?.verdict ?? const BrowserModelVerdict.runnable();
    final bool allowBestEffortStorage =
        webDownloadState?.allowBestEffortStorage ?? false;
    final List<ModelItem> visibleModels = _resolveVisibleModels(
      state,
      tierState,
      theme.platform,
    );
    final List<ModelItem> filteredModels = _filterModels(visibleModels);
    final bool hasAnyInstalledOrActive = visibleModels.any(
      (ModelItem m) =>
          m.isReady ||
          m.isInstalled ||
          m.isDownloading ||
          m.isRepacking ||
          m.isCloudApiModel ||
          m.isOsSystemModel,
    );
    final bool showSearchBar = !isWebGpuBackend
        ? visibleModels.isNotEmpty
        : (hasAnyInstalledOrActive || _searchQuery.trim().isNotEmpty);
    final bool hasActiveTierAssignment = tierState.activeTierRoster.values.any(
      (String? id) => id != null && id.trim().isNotEmpty,
    );
    final String? benchmarkableModelId =
        state.activeModel.isReady && state.activeModel.isLocalWeightsModel
            ? state.activeModel.id
            : null;

    return Scaffold(
      appBar: _buildAppBar(context, benchmarkableModelId: benchmarkableModelId),
      body: MeteredCellularDownloadListener(
        child: CustomScrollView(
          cacheExtent: _kModelListCacheExtent,
          slivers: <Widget>[
            SliverPadding(
              padding: const EdgeInsets.fromLTRB(
                LayoutConstants.spacingMedium,
                LayoutConstants.spacingMedium,
                LayoutConstants.spacingMedium,
                0.0,
              ),
              sliver: SliverToBoxAdapter(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: <Widget>[
                    ModelManagerTabBar(
                      showHubExplorer: false,
                      onTabSelected: (bool showHub) {
                        setState(() => _showHubExplorer = showHub);
                      },
                    ),
                    const SizedBox(height: LayoutConstants.spacingTiny),
                    ..._buildCatalogueHeaderControls(
                      context,
                      state,
                      notifier,
                      visibleModels,
                      filteredModels,
                      isWebGpuBackend: isWebGpuBackend,
                      browserVerdict: browserVerdict,
                      hasActiveTierAssignment: hasActiveTierAssignment,
                      showSearchBar: showSearchBar,
                      webDownloadState: webDownloadState,
                    ),
                  ],
                ),
              ),
            ),
            ..._buildCatalogueBodySlivers(
              context,
              theme,
              state,
              visibleModels,
              filteredModels,
              notifier,
              verdict: browserVerdict,
              allowBestEffortStorage: allowBestEffortStorage,
              activeModelId: state.activeModel.id,
              isWebGpuBackend: isWebGpuBackend,
            ),
            const SliverToBoxAdapter(
              child: SizedBox(height: LayoutConstants.spacingMedium),
            ),
          ],
        ),
      ),
    );
  }

  List<Widget> _buildCatalogueBodySlivers(
    BuildContext context,
    ThemeData theme,
    ModelManagerState state,
    List<ModelItem> visibleModels,
    List<ModelItem> filteredModels,
    ModelManagerNotifier notifier, {
    required BrowserModelVerdict verdict,
    required bool allowBestEffortStorage,
    required String activeModelId,
    required bool isWebGpuBackend,
  }) {
    const EdgeInsets horizontalPad = EdgeInsets.symmetric(
      horizontal: LayoutConstants.spacingMedium,
    );
    if (state.catalogueState == ModelCatalogueLoadState.loading &&
        state.models.isEmpty) {
      return const <Widget>[
        SliverPadding(
          padding: horizontalPad,
          sliver: SliverToBoxAdapter(
            child: Padding(
              key: Key('model_catalogue_loading'),
              padding: EdgeInsets.all(LayoutConstants.spacingLarge),
              child: Center(child: CircularProgressIndicator()),
            ),
          ),
        ),
      ];
    }
    if (state.catalogueState == ModelCatalogueLoadState.failed &&
        visibleModels.isEmpty) {
      return <Widget>[
        SliverPadding(
          padding: horizontalPad,
          sliver: SliverToBoxAdapter(
            child: ModelCatalogueErrorCard(
              error: state.catalogueError,
              onRetry: notifier.refreshCatalogue,
            ),
          ),
        ),
      ];
    }
    if (visibleModels.isEmpty) {
      return <Widget>[
        SliverPadding(
          padding: horizontalPad,
          sliver: SliverToBoxAdapter(
            child: _MyModelsEmptyStateCard(
              onBrowseHuggingFace: () =>
                  setState(() => _showHubExplorer = true),
            ),
          ),
        ),
      ];
    }
    if (filteredModels.isEmpty) {
      return const <Widget>[
        SliverPadding(
          padding: horizontalPad,
          sliver: SliverToBoxAdapter(child: ModelCatalogueSearchEmptyCard()),
        ),
      ];
    }

    final bool hasSearchQuery = _searchQuery.trim().isNotEmpty;
    final List<ModelItem> installedOrActive = filteredModels
        .where(
          (ModelItem m) =>
              m.isReady ||
              m.isInstalled ||
              m.isDownloading ||
              m.isRepacking ||
              m.isCloudApiModel ||
              m.isOsSystemModel ||
              (!m.isDownloadable && (m.sizeBytes > 0 || hasSearchQuery)),
        )
        .toList(growable: false);
    final List<ModelItem> exampleDownloadable = isWebGpuBackend
        ? const <ModelItem>[]
        : _resolveSortedDownloadableModels(
            state,
            filteredModels.where(
              (ModelItem m) =>
                  !m.isReady &&
                  !m.isInstalled &&
                  !m.isDownloading &&
                  !m.isRepacking &&
                  !m.isCloudApiModel &&
                  !m.isOsSystemModel &&
                  m.isDownloadable,
            ),
          );

    if (installedOrActive.isEmpty && exampleDownloadable.isEmpty) {
      return <Widget>[
        SliverPadding(
          padding: horizontalPad,
          sliver: SliverToBoxAdapter(
            child: hasSearchQuery
                ? const ModelCatalogueSearchEmptyCard()
                : _MyModelsEmptyStateCard(
                    onBrowseHuggingFace: () =>
                        setState(() => _showHubExplorer = true),
                  ),
          ),
        ),
      ];
    }

    return <Widget>[
      if (installedOrActive.isEmpty && !hasSearchQuery)
        SliverPadding(
          padding: const EdgeInsets.fromLTRB(
            LayoutConstants.spacingMedium,
            0.0,
            LayoutConstants.spacingMedium,
            LayoutConstants.spacingSmall,
          ),
          sliver: SliverToBoxAdapter(
            child: _MyModelsEmptyStateCard(
              onBrowseHuggingFace: () =>
                  setState(() => _showHubExplorer = true),
            ),
          ),
        ),
      if (installedOrActive.isNotEmpty)
        SliverPadding(
          padding: horizontalPad,
          sliver: SliverList.builder(
            itemCount: installedOrActive.length,
            addAutomaticKeepAlives: false,
            addRepaintBoundaries: false,
            itemBuilder: (BuildContext itemContext, int index) {
              final ModelItem model = installedOrActive[index];
              return _buildMemoizedModelCard(
                itemContext,
                theme,
                model,
                notifier,
                verdict: verdict,
                allowBestEffortStorage: allowBestEffortStorage,
                isActiveModel: model.id == activeModelId,
              );
            },
          ),
        ),
      if (exampleDownloadable.isNotEmpty) ...<Widget>[
        SliverPadding(
          padding: horizontalPad,
          sliver: SliverToBoxAdapter(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: <Widget>[
                if (installedOrActive.isNotEmpty)
                  const SizedBox(height: LayoutConstants.spacingSmall),
                CategorizedModelListHeader(
                  showBrowseAction: true,
                  onBrowseHub: () {
                    setState(() => _showHubExplorer = true);
                  },
                ),
              ],
            ),
          ),
        ),
        SliverPadding(
          padding: horizontalPad,
          sliver: SliverList.builder(
            itemCount: exampleDownloadable.length,
            addAutomaticKeepAlives: false,
            addRepaintBoundaries: false,
            itemBuilder: (BuildContext itemContext, int index) {
              final ModelItem model = exampleDownloadable[index];
              return _buildMemoizedModelCard(
                itemContext,
                theme,
                model,
                notifier,
                verdict: verdict,
                allowBestEffortStorage: allowBestEffortStorage,
                isActiveModel: model.id == activeModelId,
              );
            },
          ),
        ),
      ],
    ];
  }
}

class _MyModelsEmptyStateCard extends StatelessWidget {
  const _MyModelsEmptyStateCard({required this.onBrowseHuggingFace});

  static const Key cardKey = Key('model_manager_empty_installed_card');
  static const Key browseCtaKey = Key('model_manager_empty_browse_hf_button');
  static const String _title = 'No models downloaded yet';
  static const String _subtitle =
      'Browse Hugging Face to download a local model, or connect a cloud endpoint from the + menu.';
  static const String _browseCtaLabel = 'Browse Hugging Face';
  static const double _iconSize = 28.0;

  final VoidCallback onBrowseHuggingFace;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Container(
      key: cardKey,
      padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusLarge),
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.modelsCube,
            fallbackIcon: Icons.view_in_ar_rounded,
            size: _iconSize,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          Text(
            _title,
            textAlign: TextAlign.center,
            style: theme.textTheme.titleSmall?.copyWith(
              fontWeight: FontWeight.w600,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingTiny),
          Text(
            _subtitle,
            textAlign: TextAlign.center,
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingMedium),
          FilledButton.tonalIcon(
            key: browseCtaKey,
            icon: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.huggingFaceHub,
              fallbackIcon: Icons.travel_explore_rounded,
              size: LayoutConstants.iconSizeSmall,
              color: theme.colorScheme.onSecondaryContainer,
            ),
            label: const Text(_browseCtaLabel),
            onPressed: onBrowseHuggingFace,
          ),
        ],
      ),
    );
  }
}

/// Consolidated Models Screen presenting the local model catalogue and
/// Hugging Face Hub browser.
class ModelsScreen extends ModelManagerScreen {
  const ModelsScreen({super.key});
}
