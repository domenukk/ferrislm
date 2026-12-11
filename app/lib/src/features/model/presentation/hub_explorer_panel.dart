import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/router/app_router.dart';
import '../../../core/services/backend_service.dart';
import '../../../core/services/backend_service_provider.dart';
import '../../../rust/api/dto.dart';
import '../models/model_item.dart';
import '../providers/hf_browser_download_notifier.dart'
    show HfRepoDownloadEntry;
import '../providers/model_manager_provider.dart' hide ModelFitVerdict;
import 'hf_browser_download_card.dart' show BrowserVerdictBanner;
import 'widgets/free_space_sheet.dart';
import 'widgets/hub_direct_repo_card.dart';
import 'widgets/hub_explorer_filter_bar.dart';
import 'widgets/hub_explorer_status_views.dart';
import 'widgets/hub_model_card.dart';

export 'model_info_sheet.dart';
export 'widgets/hub_direct_repo_card.dart';
export 'widgets/hub_explorer_filter_bar.dart';
export 'widgets/hub_explorer_status_views.dart';
export 'widgets/hub_model_card.dart';

/// Non-hardcoded Hugging Face Hub model discovery panel with size-bucket chips (`L98.D.1`, `L165.F.1`).
class HubExplorerPanel extends ConsumerStatefulWidget {
  const HubExplorerPanel({
    this.initialBucket = ModelSizeBucketDto.all,
    this.initialSort = HubSortOrderDto.optimal,
    this.onModelSelected,
    this.selectedRepoId,
    this.compact = false,
    super.key,
  });

  /// Default parameter-count bucket (`All` sizes by default).
  final ModelSizeBucketDto initialBucket;

  /// Default sort order (`Optimal` by default).
  final HubSortOrderDto initialSort;

  /// When provided (e.g. inside `OnboardingWizardModal`), clicking the action button
  /// selects the repository and notifies the parent instead of starting a background download immediately.
  final ValueChanged<HubModelSummaryDto>? onModelSelected;

  /// Currently selected repository ID when used as a picker in `OnboardingWizardModal`.
  final String? selectedRepoId;

  /// Uses compact single-row filter bars inside modal dialogs so models appear above the fold.
  final bool compact;

  static const int _kMillionThreshold = 1000000;
  static const int _kThousandThreshold = 1000;

  /// Formats a numeric count into a compact string (`1.2K`, `3.4M`).
  static String formatCompactCount(dynamic value) {
    final int count = value is BigInt ? value.toInt() : (value as num).toInt();
    if (count >= _kMillionThreshold) {
      return '${(count / _kMillionThreshold).toStringAsFixed(1)}M';
    }
    if (count >= _kThousandThreshold) {
      return '${(count / _kThousandThreshold).toStringAsFixed(1)}K';
    }
    return count.toString();
  }

  @override
  ConsumerState<HubExplorerPanel> createState() => _HubExplorerPanelState();
}

ModelItem? _findMatchingLocalModel(List<ModelItem> models, String repoIdLower) {
  for (final ModelItem m in models) {
    if (m.id.toLowerCase() == repoIdLower) {
      return m;
    }
    final String? hubRepo = m.hubRepo;
    if (hubRepo != null && hubRepo.toLowerCase() == repoIdLower) {
      return m;
    }
  }
  return null;
}

class _HubModelCardSlot extends ConsumerWidget {
  final HubModelSummaryDto item;
  final String repoIdLower;
  final ValueChanged<HubModelSummaryDto>? onModelSelected;
  final bool isSelectedInPicker;
  final bool isDownloadAllowed;
  final HfRepoDownloadEntry? browserDownloadEntry;

  const _HubModelCardSlot({
    required this.item,
    required this.repoIdLower,
    required this.onModelSelected,
    required this.isSelectedInPicker,
    required this.isDownloadAllowed,
    this.browserDownloadEntry,
  });

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ModelManagerState modelState = ref.watch(modelManagerProvider);
    final ModelItem? localItem =
        _findMatchingLocalModel(modelState.models, repoIdLower);
    final bool isPickerMode = onModelSelected != null;
    final bool isDownloading = (localItem != null &&
            (localItem.isDownloading || localItem.isRepacking)) ||
        (browserDownloadEntry?.isDownloading ?? false);
    final bool isReady = (localItem != null && localItem.isReady) ||
        (browserDownloadEntry?.isVerified ?? false);
    final int diskBytes = item.estimatedDiskBytes?.toInt() ?? 0;
    final ModelStorageFit storageFit = modelState.storageFitForBytes(diskBytes);

    void triggerDownloadOrSelect() {
      final ValueChanged<HubModelSummaryDto>? pickerCallback = onModelSelected;
      if (pickerCallback != null) {
        pickerCallback(item);
      } else if (isDownloadAllowed && !isReady && !isDownloading) {
        ref.read(modelManagerProvider.notifier).downloadModel(item.repoId);
      }
    }

    void cancelDownload() {
      unawaited(
        ref.read(modelManagerProvider.notifier).cancelDownload(item.repoId),
      );
    }

    final VoidCallback? effectiveAction =
        (!isPickerMode && !isDownloadAllowed) ? null : triggerDownloadOrSelect;

    void openFreeSpace() {
      unawaited(
        FreeSpaceSheet.showForFit(
          context,
          modelName: item.modelName,
          fit: storageFit,
          onSpaceFreedAndDownload: triggerDownloadOrSelect,
        ),
      );
    }

    final VoidCallback? effectiveFreeSpace =
        (isDownloadAllowed && storageFit.canFreeEnoughSpace)
            ? openFreeSpace
            : null;

    return RepaintBoundary(
      key: ValueKey<String>('hub_model_boundary_${item.repoId}'),
      child: HubModelCard(
        key: Key('hub_model_card_${item.repoId}'),
        item: item,
        localItem: localItem,
        browserDownloadEntry: browserDownloadEntry,
        isPickerMode: isPickerMode,
        isSelectedInPicker: isSelectedInPicker,
        isDownloadAllowed: isDownloadAllowed,
        storageFit: storageFit,
        onFreeSpacePressed: effectiveFreeSpace,
        onActionPressed: effectiveAction,
        onCancelDownload: cancelDownload,
        onInfoPressed: () => ModelInfoSheet.showForHubModel(
          context,
          item: item,
          localItem: localItem,
          browserDownloadEntry: browserDownloadEntry,
          isPickerMode: isPickerMode,
          isSelectedInPicker: isSelectedInPicker,
          storageFit: storageFit,
          onFreeSpace: effectiveFreeSpace,
          onActionPressed:
              item.compatibilityKind == FlmCompatibilityKindDto.unsupported
                  ? null
                  : effectiveAction,
        ),
      ),
    );
  }
}

class _HubExplorerPanelState extends ConsumerState<HubExplorerPanel> {
  static const Duration _kSearchDebounceDuration = Duration(milliseconds: 250);
  static const int _kDefaultSearchLimit = 24;
  static const double _kCompactViewportHeightThreshold = 760.0;
  static const double _kCompactHeaderSpacing = 5.0;
  static const double _kExpandedHeaderSpacing = 16.0;
  static const double _kHubListCacheExtent = 720.0;

  final TextEditingController _searchController = TextEditingController();
  late ModelSizeBucketDto _selectedBucket;
  late HubSortOrderDto _selectedSort;
  HubTaskModalityFilter _selectedTaskFilter = HubTaskModalityFilter.all;
  bool _compatibleOnly = true;
  List<ModelSizeBucketDescriptorDto> _buckets =
      const <ModelSizeBucketDescriptorDto>[];
  List<HubModelSummaryDto> _models = const <HubModelSummaryDto>[];
  List<String> _modelRepoIdsLower = const <String>[];
  bool _isLoading = false;
  String? _errorMessage;
  int _requestGeneration = 0;
  Timer? _searchDebounceTimer;

  @override
  void initState() {
    super.initState();
    _selectedBucket = widget.initialBucket;
    _selectedSort = widget.initialSort;
    _isLoading = true;
    unawaited(_initializePanel());
  }

  @override
  void didUpdateWidget(covariant HubExplorerPanel oldWidget) {
    super.didUpdateWidget(oldWidget);
    bool shouldSearch = false;
    if (oldWidget.initialBucket != widget.initialBucket &&
        _selectedBucket != widget.initialBucket) {
      _selectedBucket = widget.initialBucket;
      shouldSearch = true;
    }
    if (oldWidget.initialSort != widget.initialSort &&
        _selectedSort != widget.initialSort) {
      _selectedSort = widget.initialSort;
      shouldSearch = true;
    }
    if (shouldSearch) {
      unawaited(_runSearch());
    }
  }

  @override
  void dispose() {
    _searchDebounceTimer?.cancel();
    _searchController.dispose();
    super.dispose();
  }

  void _onSearchQueryChanged(String _) {
    setState(() {});
    _searchDebounceTimer?.cancel();
    _searchDebounceTimer = Timer(
      _kSearchDebounceDuration,
      () {
        if (mounted) {
          unawaited(_runSearch());
        }
      },
    );
  }

  Future<void> _initializePanel() async {
    final BackendService backend = ref.read(backendServiceProvider);
    List<ModelSizeBucketDescriptorDto> loadedBuckets;
    try {
      loadedBuckets = await backend.listModelSizeBuckets();
    } catch (err, stackTrace) {
      debugPrint(
        '[HubExplorerPanel] listModelSizeBuckets fallback: $err\n$stackTrace',
      );
      loadedBuckets = ModelSizeBucketDescriptorDto.canonicalList;
    }
    if (!mounted) return;
    setState(() {
      _buckets = loadedBuckets;
    });
    await _runSearch();
  }

  Future<void> _runSearch() async {
    _searchDebounceTimer?.cancel();
    final int generation = ++_requestGeneration;
    setState(() {
      _isLoading = true;
      _errorMessage = null;
    });
    final BackendService backend = ref.read(backendServiceProvider);
    final String trimmedQuery = _searchController.text.trim();
    final HubSearchRequestDto request = HubSearchRequestDto(
      query: trimmedQuery.isEmpty ? null : trimmedQuery,
      sizeBucket: HubDirectRepoDownloadCard.looksLikeRepoId(trimmedQuery)
          ? ModelSizeBucketDto.all
          : _selectedBucket,
      sort: _selectedSort,
      limit: _kDefaultSearchLimit,
      compatibleOnly: _compatibleOnly,
      includePinned: true,
    );
    try {
      final List<HubModelSummaryDto> results =
          await backend.searchHubModels(request);
      if (!mounted || generation != _requestGeneration) return;
      setState(() {
        _models = results;
        _modelRepoIdsLower = results
            .map((HubModelSummaryDto m) => m.repoId.toLowerCase())
            .toList(growable: false);
        _errorMessage = null;
        _isLoading = false;
      });
    } catch (err, stackTrace) {
      debugPrint(
        '[HubExplorerPanel] searchHubModels failed: $err\n$stackTrace',
      );
      if (!mounted || generation != _requestGeneration) return;
      setState(() {
        _models = const <HubModelSummaryDto>[];
        _modelRepoIdsLower = const <String>[];
        _errorMessage = err.toString();
        _isLoading = false;
      });
    }
  }

  Widget _buildDirectRepoCard(
    String trimmedQuery,
    ModelManagerState modelState,
    ModelManagerNotifier managerNotifier, {
    required bool isDownloadAllowed,
    required HfBrowserDownloadState? webDownloadState,
  }) {
    final bool isPickerMode = widget.onModelSelected != null;
    final ModelItem? localItem = _findMatchingLocalModel(
      modelState.models,
      trimmedQuery.toLowerCase(),
    );
    final HfRepoDownloadEntry? browserEntry =
        webDownloadState?.entryForModel(trimmedQuery);
    final bool isDownloading = (localItem != null &&
            (localItem.isDownloading || localItem.isRepacking)) ||
        (browserEntry?.isDownloading ?? false);
    final bool isReady = (localItem != null && localItem.isReady) ||
        (browserEntry?.isVerified ?? false);
    return HubDirectRepoDownloadCard(
      repoId: trimmedQuery,
      localItem: localItem,
      browserDownloadEntry: browserEntry,
      isPickerMode: isPickerMode,
      isDownloadAllowed: isDownloadAllowed,
      onCancelDownload: () {
        unawaited(managerNotifier.cancelDownload(trimmedQuery));
      },
      onDownload: (!isPickerMode && !isDownloadAllowed)
          ? null
          : () {
              if (widget.onModelSelected != null) {
                widget.onModelSelected!(
                  HubModelSummaryDto(
                    repoId: trimmedQuery,
                    modelName: trimmedQuery.split('/').last,
                    author: trimmedQuery.split('/').first,
                    downloads: 0,
                    likes: 0,
                    trendingScore: 0.0,
                    formattedParams: 'Custom',
                    compatibilityKind: FlmCompatibilityKindDto.supported,
                    compatibilityDetail: 'Hugging Face Repository',
                    isPinnedOfficial: false,
                    tags: const <String>[],
                  ),
                );
              } else if (!isReady && !isDownloading) {
                managerNotifier.downloadModel(trimmedQuery);
              }
            },
    );
  }

  List<({HubModelSummaryDto item, String repoIdLower})> _resolveFilteredModels(
    ModelManagerState modelState,
  ) {
    final List<({HubModelSummaryDto item, String repoIdLower})> filtered =
        <({HubModelSummaryDto item, String repoIdLower})>[];
    final List<({HubModelSummaryDto item, String repoIdLower})> oversized =
        <({HubModelSummaryDto item, String repoIdLower})>[];
    final bool prioritizeFitting = _selectedSort == HubSortOrderDto.optimal;
    for (int i = 0; i < _models.length; i++) {
      final HubModelSummaryDto item = _models[i];
      if (_selectedTaskFilter.matches(item)) {
        final String repoLower = i < _modelRepoIdsLower.length
            ? _modelRepoIdsLower[i]
            : item.repoId.toLowerCase();
        final ({HubModelSummaryDto item, String repoIdLower}) entry =
            (item: item, repoIdLower: repoLower);
        if (prioritizeFitting) {
          final int diskBytes = item.estimatedDiskBytes?.toInt() ?? 0;
          final bool isTooLarge =
              modelState.storageFitForBytes(diskBytes).isInsufficient;
          if (isTooLarge) {
            oversized.add(entry);
            continue;
          }
        }
        filtered.add(entry);
      }
    }
    if (oversized.isNotEmpty) {
      filtered.addAll(oversized);
    }
    return filtered;
  }

  Widget? _buildStatusFallbackView(
    ThemeData theme, {
    required bool showDirectRepoCard,
    required bool hasFilteredModels,
  }) {
    if (_isLoading && _models.isEmpty) {
      return HubExplorerStatusViews.buildLoadingView();
    }
    if (_errorMessage != null) {
      return HubExplorerStatusViews.buildErrorView(
        theme,
        errorMessage: _errorMessage!,
        onRetry: _runSearch,
      );
    }
    if (!hasFilteredModels && !showDirectRepoCard) {
      return HubExplorerStatusViews.buildEmptyView(
        theme,
        activeTaskFilter: _selectedTaskFilter,
        unfilteredCount: _models.length,
        onResetTaskFilter: _selectedTaskFilter != HubTaskModalityFilter.all
            ? () => setState(() {
                  _selectedTaskFilter = HubTaskModalityFilter.all;
                })
            : null,
      );
    }
    return null;
  }

  Widget _buildHubCardSlot(
    ({HubModelSummaryDto item, String repoIdLower}) entry,
    String? selectedRepoLower, {
    required bool isDownloadAllowed,
    required HfBrowserDownloadState? webDownloadState,
  }) {
    return _HubModelCardSlot(
      item: entry.item,
      repoIdLower: entry.repoIdLower,
      onModelSelected: widget.onModelSelected,
      isSelectedInPicker:
          selectedRepoLower != null && selectedRepoLower == entry.repoIdLower,
      isDownloadAllowed: isDownloadAllowed,
      browserDownloadEntry: webDownloadState?.entryForModel(entry.item.repoId),
    );
  }

  Widget _buildHeaderSection({
    required bool effectiveCompact,
    required bool showDirectRepoCard,
    required String trimmedQuery,
    required ModelManagerState modelState,
    required ModelManagerNotifier managerNotifier,
    required HfBrowserDownloadState? webDownloadState,
    required bool isDownloadAllowed,
  }) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        HubExplorerFilterBar(
          compact: effectiveCompact,
          searchController: _searchController,
          selectedBucket: _selectedBucket,
          selectedSort: _selectedSort,
          selectedTaskFilter: _selectedTaskFilter,
          compatibleOnly: _compatibleOnly,
          buckets: _buckets,
          onSearchChanged: _onSearchQueryChanged,
          onSearchSubmitted: (_) => unawaited(_runSearch()),
          onClearSearch: () {
            _searchController.clear();
            unawaited(_runSearch());
          },
          onBucketSelected: (ModelSizeBucketDto bucket) {
            if (_selectedBucket == bucket) return;
            setState(() => _selectedBucket = bucket);
            unawaited(_runSearch());
          },
          onSortSelected: (HubSortOrderDto sort) {
            if (_selectedSort == sort) return;
            setState(() => _selectedSort = sort);
            unawaited(_runSearch());
          },
          onTaskFilterSelected: (HubTaskModalityFilter filter) {
            if (_selectedTaskFilter == filter) return;
            setState(() => _selectedTaskFilter = filter);
          },
          onCompatibleOnlyChanged: (bool value) {
            setState(() => _compatibleOnly = value);
            unawaited(_runSearch());
          },
        ),
        if (webDownloadState != null &&
            webDownloadState.shouldShowVerdictBanner) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingSmall),
          BrowserVerdictBanner(
            state: webDownloadState,
            onAllowBestEffortStorage: () => ref
                .read(hfBrowserDownloadProvider.notifier)
                .setAllowBestEffortStorage(true),
          ),
        ],
        SizedBox(
          height: effectiveCompact
              ? _kCompactHeaderSpacing
              : _kExpandedHeaderSpacing,
        ),
        if (showDirectRepoCard)
          _buildDirectRepoCard(
            trimmedQuery,
            modelState,
            managerNotifier,
            isDownloadAllowed: isDownloadAllowed,
            webDownloadState: webDownloadState,
          ),
        if (_isLoading && _models.isNotEmpty)
          HubExplorerStatusViews.buildSearchingProgress(),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    ref.listen<BackendService>(
      backendServiceProvider,
      (BackendService? previous, BackendService next) {
        if (previous != null && !identical(previous, next)) {
          unawaited(_runSearch());
        }
      },
    );
    ref.listen<int>(
      hubCredentialsVersionProvider,
      (int? previous, int next) {
        if (previous != null && previous != next) {
          unawaited(_runSearch());
        }
      },
    );
    final ThemeData theme = Theme.of(context);
    final BackendService backend = ref.watch(backendServiceProvider);
    final bool isWebGpuBackend = backend is WebGpuWorkerBackendService;
    final HfBrowserDownloadState? webDownloadState =
        isWebGpuBackend ? ref.watch(hfBrowserDownloadProvider) : null;
    final bool isDownloadAllowed =
        !isWebGpuBackend || (webDownloadState?.isEffectivelyRunnable ?? true);
    final ModelManagerNotifier managerNotifier =
        ref.read(modelManagerProvider.notifier);
    final String trimmedQuery = _searchController.text.trim();
    final String trimmedQueryLower = trimmedQuery.toLowerCase();
    final bool showDirectRepoCard =
        HubDirectRepoDownloadCard.looksLikeRepoId(trimmedQuery) &&
            !_modelRepoIdsLower.contains(trimmedQueryLower);
    final bool effectiveCompact = widget.compact ||
        widget.onModelSelected != null ||
        MediaQuery.sizeOf(context).height < _kCompactViewportHeightThreshold;
    final ModelManagerState modelState = ref.watch(modelManagerProvider);
    final List<({HubModelSummaryDto item, String repoIdLower})> filteredModels =
        _resolveFilteredModels(modelState);
    final Widget? statusView = _buildStatusFallbackView(
      theme,
      showDirectRepoCard: showDirectRepoCard,
      hasFilteredModels: filteredModels.isNotEmpty,
    );
    final String? selectedRepoLower = widget.selectedRepoId?.toLowerCase();
    final Widget headerSection = _buildHeaderSection(
      effectiveCompact: effectiveCompact,
      showDirectRepoCard: showDirectRepoCard,
      trimmedQuery: trimmedQuery,
      modelState: modelState,
      managerNotifier: managerNotifier,
      webDownloadState: webDownloadState,
      isDownloadAllowed: isDownloadAllowed,
    );

    return AppBackHandler(
      enabled: trimmedQuery.isNotEmpty,
      onBack: () {
        if (_searchController.text.isNotEmpty) {
          _searchController.clear();
          unawaited(_runSearch());
          return true;
        }
        return false;
      },
      child: Material(
        color: theme.colorScheme.surface,
        child: LayoutBuilder(
          builder: (BuildContext context, BoxConstraints constraints) {
            if (constraints.hasBoundedHeight) {
              return CustomScrollView(
                cacheExtent: _kHubListCacheExtent,
                slivers: <Widget>[
                  SliverToBoxAdapter(child: headerSection),
                  if (statusView != null)
                    SliverToBoxAdapter(child: statusView)
                  else if (filteredModels.isNotEmpty)
                    SliverList.builder(
                      itemCount: filteredModels.length,
                      addAutomaticKeepAlives: false,
                      addRepaintBoundaries: false,
                      itemBuilder: (BuildContext _, int index) =>
                          _buildHubCardSlot(
                        filteredModels[index],
                        selectedRepoLower,
                        isDownloadAllowed: isDownloadAllowed,
                        webDownloadState: webDownloadState,
                      ),
                    ),
                  const SliverToBoxAdapter(
                    child: SizedBox(height: LayoutConstants.spacingMedium),
                  ),
                ],
              );
            }
            return Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                headerSection,
                if (statusView != null)
                  statusView
                else if (filteredModels.isNotEmpty)
                  ListView.builder(
                    shrinkWrap: true,
                    physics: const NeverScrollableScrollPhysics(),
                    padding: EdgeInsets.zero,
                    itemCount: filteredModels.length,
                    addAutomaticKeepAlives: false,
                    addRepaintBoundaries: false,
                    itemBuilder: (BuildContext _, int index) =>
                        _buildHubCardSlot(
                      filteredModels[index],
                      selectedRepoLower,
                      isDownloadAllowed: isDownloadAllowed,
                      webDownloadState: webDownloadState,
                    ),
                  ),
              ],
            );
          },
        ),
      ),
    );
  }
}
