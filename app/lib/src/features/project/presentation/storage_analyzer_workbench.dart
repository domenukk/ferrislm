import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/storage_analyzer_workbench_constants.dart';
import '../../../core/utils/formatting_utils.dart';
import '../../../rust/api/dto.dart';
import '../../../rust/api/mirror/models.dart';
import '../../../rust/api/storage.dart';
import '../../conversation/models/conversation_item.dart';
import '../../conversation/providers/conversation_list_provider.dart';
import '../../model/models/model_item.dart';
import '../../model/presentation/widgets/model_delete_confirmation.dart';
import '../../model/providers/hf_browser_download_notifier.dart';
import '../../model/providers/model_manager_provider.dart';
import '../models/storage_analyzer_models.dart';
import '../providers/project_provider.dart';
import 'storage_analyzer_data_source.dart';
import 'storage_analyzer_filter_bar.dart';
import 'storage_analyzer_item_card.dart';
import 'storage_analyzer_status_banner.dart';
import 'storage_analyzer_summary_card.dart';

export '../../../core/constants/storage_analyzer_workbench_constants.dart';
export '../models/storage_analyzer_models.dart';
export 'storage_analyzer_data_source.dart';
export 'storage_analyzer_filter_bar.dart';
export 'storage_analyzer_item_card.dart';
export 'storage_analyzer_status_banner.dart';
export 'storage_analyzer_summary_card.dart';

/// Interactive Storage & Space Analyzer reusing the File Manager layout patterns (`L139.A.4`).
class StorageAnalyzerWorkbench extends ConsumerStatefulWidget {
  final VoidCallback? onBackToFiles;

  const StorageAnalyzerWorkbench({
    super.key,
    this.onBackToFiles,
  });

  @override
  ConsumerState<StorageAnalyzerWorkbench> createState() =>
      _StorageAnalyzerWorkbenchState();
}

class _StorageAnalyzerWorkbenchState
    extends ConsumerState<StorageAnalyzerWorkbench> {
  static const StorageSpaceDataAggregator _aggregator =
      StorageSpaceDataAggregator();
  static const String _partSuffix = '(.part)';
  static const String _cloudIdPrefix = 'cloud:';

  StorageAnalyzerCategory _selectedCategory = StorageAnalyzerCategory.all;
  StorageAnalyzerQuickFilter _quickFilter = StorageAnalyzerQuickFilter.all;
  StorageAnalyzerSortField _sortField = StorageAnalyzerSortField.sizeDesc;
  String _searchQuery = '';
  final Set<String> _selectedIds = <String>{};
  final Set<String> _cleanedIds = <String>{};
  final Set<String> _compressedIds = <String>{};
  StorageBreakdownReportDto? _ffiReport;
  String? _statusBannerMessage;

  @override
  void initState() {
    super.initState();
    _refreshStorageScan();
  }

  Future<void> _refreshStorageScan() async {
    if (!StorageAnalyzerFfiBindings.isActiveOrRustInitialized) return;
    try {
      final StorageBreakdownReportDto report = await scanStorage();
      if (!mounted) return;
      if (report.items.isNotEmpty || _ffiReport != null) {
        setState(() => _ffiReport = report);
      }
    } catch (err, st) {
      debugPrint('[StorageAnalyzerWorkbench] scanStorage failed: $err\n$st');
      if (mounted) {
        setState(() {
          _statusBannerMessage =
              StorageAnalyzerWorkbenchConstants.scanStorageFailedStatus(
            err.toString(),
          );
        });
      }
    }
  }

  List<StorageSpaceItem> _buildLiveStorageItems() {
    final projectState = ref.watch(projectProvider);
    final ModelManagerState modelState = ref.watch(modelManagerProvider);
    final HfBrowserDownloadState browserDownloadState =
        ref.watch(hfBrowserDownloadProvider);
    final List<ConversationItem> conversations = ref.watch(
      conversationListProvider.select((s) => s.conversations),
    );
    return _aggregator.buildLiveItems(
      ffiReport: _ffiReport,
      modelState: modelState,
      projectState: projectState,
      cleanedIds: _cleanedIds,
      compressedIds: _compressedIds,
      browserDownloadState: browserDownloadState,
      conversations: conversations,
    );
  }

  bool _isPartItem(StorageSpaceItem item) =>
      item.title.endsWith(_partSuffix) || item.subtitle.contains(_partSuffix);

  ModelItem? _resolveModelTargetForItem(StorageSpaceItem item) {
    final String? modelId = item.modelId?.trim();
    if (modelId == null || modelId.isEmpty) return null;
    final ModelManagerState modelState = ref.read(modelManagerProvider);
    for (final ModelItem candidate in modelState.models) {
      if (ModelManagerNotifier.matchesModelId(candidate, modelId)) {
        return candidate;
      }
    }
    final bool isPart = _isPartItem(item);
    final String cleanName = item.title.replaceAll(_partSuffix, '').trim();
    return ModelItem(
      id: modelId,
      name: cleanName.isNotEmpty ? cleanName : modelId,
      description: item.subtitle,
      sizeBytes: item.sizeBytes,
      status: isPart ? ModelStatus.downloading : ModelStatus.ready,
      installState:
          isPart ? ModelInstallState.notInstalled : ModelInstallState.ready,
      capabilities: const ModelModalityCapabilities(
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsTools: false,
      ),
    );
  }

  Future<String?> _purgeModelOrPartIfPresent(StorageSpaceItem item) async {
    final String? modelId = item.modelId?.trim();
    if (modelId == null || modelId.isEmpty) return null;
    final bool isPart = _isPartItem(item);
    final ModelManagerNotifier modelNotifier =
        ref.read(modelManagerProvider.notifier);
    final HfBrowserDownloadState hfState = ref.read(hfBrowserDownloadProvider);
    final bool matchesBrowserPart =
        hfState.repoId.trim().toLowerCase() == modelId.toLowerCase();

    if (matchesBrowserPart) {
      try {
        await ref.read(hfBrowserDownloadProvider.notifier).cancelDownload();
      } on Object catch (err, st) {
        debugPrint(
          '[StorageAnalyzerWorkbench] hfBrowserDownload.cancelDownload failed: $err\n$st',
        );
      }
      if (!mounted) return null;
    }

    if (modelId.startsWith(_cloudIdPrefix)) {
      return null;
    }

    final bool trackedInModelManager = ref
        .read(modelManagerProvider)
        .models
        .any((ModelItem m) => ModelManagerNotifier.matchesModelId(m, modelId));

    if (isPart) {
      try {
        await modelNotifier.cancelDownload(modelId);
      } on Object catch (err, st) {
        debugPrint(
          '[StorageAnalyzerWorkbench] cancelDownload($modelId) failed: $err\n$st',
        );
      }
      if (!mounted) return null;
      if (!trackedInModelManager && matchesBrowserPart) {
        return null;
      }
    }

    modelNotifier.clearError();
    try {
      await modelNotifier.deleteModel(modelId);
    } on Object catch (err, st) {
      debugPrint(
        '[StorageAnalyzerWorkbench] deleteModel($modelId) failed: $err\n$st',
      );
      return err.toString();
    }
    if (!mounted) return null;

    final String? providerError = modelNotifier.lastErrorMessage ??
        ref.read(modelManagerProvider).errorMessage;
    if (providerError != null && providerError.trim().isNotEmpty) {
      debugPrint(
        '[StorageAnalyzerWorkbench] deleteModel($modelId) reported error: $providerError',
      );
      return providerError;
    }
    return null;
  }

  List<StorageSpaceItem> _applyFiltersAndSort(List<StorageSpaceItem> allItems) {
    return _aggregator.applyFiltersAndSort(
      allItems,
      selectedCategory: _selectedCategory,
      quickFilter: _quickFilter,
      sortField: _sortField,
      searchQuery: _searchQuery,
    );
  }

  Future<void> _runSmartClean(List<StorageSpaceItem> allItems) async {
    int reclaimed = 0;
    int count = 0;
    final List<StorageSpaceItem> orphanedModelItems = <StorageSpaceItem>[];
    setState(() {
      for (final StorageSpaceItem item in allItems) {
        if (item.isOrphaned ||
            item.category == StorageAnalyzerCategory.jjRepository ||
            (item.ageDays >= StorageAnalyzerConstants.defaultOldAgeDays &&
                item.category != StorageAnalyzerCategory.modelCache)) {
          if (item.canCompress && !item.isOrphaned) {
            _compressedIds.add(item.id);
            reclaimed += item.reclaimableBytes;
            count++;
          } else if (item.canDelete) {
            _cleanedIds.add(item.id);
            _selectedIds.remove(item.id);
            reclaimed += item.sizeBytes;
            count++;
            if (item.modelId != null && item.modelId!.trim().isNotEmpty) {
              orphanedModelItems.add(item);
            }
          }
        }
      }
      _statusBannerMessage = StorageAnalyzerWorkbenchConstants.smartCleanStatus(
        count,
        FormattingUtils.formatBytes(reclaimed),
      );
    });
    for (final StorageSpaceItem item in orphanedModelItems) {
      final String? purgeErr = await _purgeModelOrPartIfPresent(item);
      if (!mounted) return;
      if (purgeErr != null) {
        setState(() {
          _cleanedIds.remove(item.id);
        });
      }
    }
    try {
      final StorageCleanupReceiptDto orphanReceipt =
          await pruneOrphanedStorage();
      final StorageCleanupReceiptDto prefixReceipt =
          await pruneColdPrefixCaches();
      final StorageCleanupReceiptDto jjReceipt = await compactJujutsuStores();
      await _refreshStorageScan();
      if (!mounted) return;
      final int ffiReclaimed = orphanReceipt.reclaimedBytes +
          prefixReceipt.reclaimedBytes +
          jjReceipt.reclaimedBytes;
      if (ffiReclaimed > 0) {
        setState(() {
          _statusBannerMessage =
              StorageAnalyzerWorkbenchConstants.smartCleanStatus(
            count,
            FormattingUtils.formatBytes(ffiReclaimed),
          );
        });
      }
    } catch (err, st) {
      debugPrint(
          '[StorageAnalyzerWorkbench] _runSmartClean FFI failed: $err\n$st');
      if (mounted) {
        setState(() {
          _statusBannerMessage =
              StorageAnalyzerWorkbenchConstants.smartCleanWarningStatus(
            err.toString(),
          );
        });
      }
    }
  }

  Future<void> _gcAllJjRepositories(List<StorageSpaceItem> allItems) async {
    int reclaimedBytes = 0;
    int repoCount = 0;
    setState(() {
      for (final StorageSpaceItem item in allItems) {
        if (item.category == StorageAnalyzerCategory.jjRepository &&
            item.reclaimableBytes > 0) {
          if (item.isOrphaned && item.canDelete) {
            _cleanedIds.add(item.id);
            _selectedIds.remove(item.id);
            reclaimedBytes += item.sizeBytes;
          } else {
            _compressedIds.add(item.id);
            reclaimedBytes += item.reclaimableBytes;
          }
          repoCount++;
        }
      }
      _statusBannerMessage = StorageAnalyzerWorkbenchConstants.gcJjStatus(
        repoCount,
        FormattingUtils.formatBytes(reclaimedBytes),
      );
    });
    try {
      final StorageCleanupReceiptDto receipt = await compactJujutsuStores();
      await _refreshStorageScan();
      if (mounted && receipt.reclaimedBytes > 0) {
        setState(() {
          _statusBannerMessage = StorageAnalyzerWorkbenchConstants.gcJjStatus(
            receipt.compactedJjRepos,
            FormattingUtils.formatBytes(receipt.reclaimedBytes),
          );
        });
      }
    } catch (err, st) {
      debugPrint(
        '[StorageAnalyzerWorkbench] compactJujutsuStores failed: $err\n$st',
      );
      if (mounted) {
        setState(() {
          _statusBannerMessage =
              StorageAnalyzerWorkbenchConstants.gcJjFailedStatus(
            err.toString(),
          );
        });
      }
    }
  }

  Future<void> _compressAllTrajectoriesAndDbs(
    List<StorageSpaceItem> allItems,
  ) async {
    int savedBytes = 0;
    int compressedCount = 0;
    final List<StorageCleanupActionDto> actions = <StorageCleanupActionDto>[];
    setState(() {
      for (final StorageSpaceItem item in allItems) {
        if (item.canCompress && item.reclaimableBytes > 0) {
          _compressedIds.add(item.id);
          actions.add(
            StorageCleanupActionDto.compressTrajectory(conversationId: item.id),
          );
          savedBytes += item.reclaimableBytes;
          compressedCount++;
        }
      }
      _statusBannerMessage =
          StorageAnalyzerWorkbenchConstants.compressAllStatus(
        compressedCount,
        FormattingUtils.formatBytes(savedBytes),
      );
    });
    try {
      await cleanStorageItems(actions: actions);
      await _refreshStorageScan();
    } catch (err, st) {
      debugPrint(
        '[StorageAnalyzerWorkbench] compressAll failed: $err\n$st',
      );
      if (mounted) {
        setState(() {
          _statusBannerMessage =
              StorageAnalyzerWorkbenchConstants.compressAllFailedStatus(
            err.toString(),
          );
        });
      }
    }
  }

  Future<void> _deleteSelected(List<StorageSpaceItem> allItems) async {
    final List<StorageSpaceItem> selectedItems = allItems
        .where((StorageSpaceItem item) => _selectedIds.contains(item.id))
        .toList(growable: false);
    if (selectedItems.isEmpty) return;

    final List<StorageSpaceItem> deletableModelItems = <StorageSpaceItem>[];
    final List<StorageSpaceItem> deletableNonModelItems = <StorageSpaceItem>[];
    final List<StorageSpaceItem> compressibleItems = <StorageSpaceItem>[];
    for (final StorageSpaceItem item in selectedItems) {
      if (item.canDelete) {
        final String? modelId = item.modelId?.trim();
        if (modelId != null && modelId.isNotEmpty) {
          deletableModelItems.add(item);
        } else {
          deletableNonModelItems.add(item);
        }
      } else if (item.canCompress) {
        compressibleItems.add(item);
      }
    }

    final Map<String, ModelItem> resolvedTargetByItemId = <String, ModelItem>{};
    final List<ModelItem> modelTargets = <ModelItem>[];
    for (final StorageSpaceItem item in deletableModelItems) {
      final ModelItem? target = _resolveModelTargetForItem(item);
      if (target != null) {
        resolvedTargetByItemId[item.id] = target;
        modelTargets.add(target);
      }
    }

    if (modelTargets.isNotEmpty) {
      final ModelDeleteImpact impact =
          computeModelDeleteImpact(ref, modelTargets);
      final bool confirmed = await showModelDeleteConfirmationDialog(
        context,
        impact: impact,
      );
      if (!confirmed || !mounted) return;
      if (impact.hasRunningAgentOrStream) {
        await stopActiveGenerationForModelDeletion(ref);
        if (!mounted) return;
      }
    }

    int deletedBytes = 0;
    int deletedCount = 0;
    final List<ModelItem> deletedModelTargets = <ModelItem>[];
    final List<String> modelErrors = <String>[];
    final Set<String> succeededModelItemIds = <String>{};

    for (final StorageSpaceItem item in deletableModelItems) {
      final String? err = await _purgeModelOrPartIfPresent(item);
      if (!mounted) return;
      if (err != null) {
        modelErrors.add('${item.title}: $err');
        continue;
      }
      succeededModelItemIds.add(item.id);
      deletedBytes += item.sizeBytes;
      deletedCount++;
      final ModelItem? target = resolvedTargetByItemId[item.id];
      if (target != null) {
        deletedModelTargets.add(target);
      }
    }

    if (deletedModelTargets.isNotEmpty) {
      await clearDeletedModelSelections(ref, deletedModelTargets);
      if (!mounted) return;
    }

    final List<StorageCleanupActionDto> actions = <StorageCleanupActionDto>[];
    setState(() {
      for (final String itemId in succeededModelItemIds) {
        _cleanedIds.add(itemId);
        _selectedIds.remove(itemId);
      }
      for (final StorageSpaceItem item in deletableNonModelItems) {
        _cleanedIds.add(item.id);
        _selectedIds.remove(item.id);
        deletedBytes += item.sizeBytes;
        deletedCount++;
        actions.add(StorageCleanupActionDto.deleteOrphanedBlob(path: item.id));
      }
      for (final StorageSpaceItem item in compressibleItems) {
        _compressedIds.add(item.id);
        _selectedIds.remove(item.id);
        deletedBytes += item.reclaimableBytes;
        deletedCount++;
        actions.add(
          StorageCleanupActionDto.compressTrajectory(
            conversationId: item.id,
          ),
        );
      }
      _statusBannerMessage = modelErrors.isNotEmpty
          ? StorageAnalyzerWorkbenchConstants.deleteSelectedFailedStatus(
              modelErrors.join('; '),
            )
          : StorageAnalyzerWorkbenchConstants.deleteSelectedStatus(
              deletedCount,
              FormattingUtils.formatBytes(deletedBytes),
            );
    });
    try {
      if (actions.isNotEmpty) {
        await cleanStorageItems(actions: actions);
      }
      await _refreshStorageScan();
    } catch (err, st) {
      debugPrint(
        '[StorageAnalyzerWorkbench] deleteSelected failed: $err\n$st',
      );
      if (mounted) {
        setState(() {
          _statusBannerMessage =
              StorageAnalyzerWorkbenchConstants.deleteSelectedFailedStatus(
            err.toString(),
          );
        });
      }
    }
  }

  Future<void> _deleteSingleItem(StorageSpaceItem item) async {
    final String? modelId = item.modelId?.trim();
    if (modelId != null && modelId.isNotEmpty) {
      final ModelItem? target = _resolveModelTargetForItem(item);
      if (target != null) {
        final ModelDeleteImpact impact =
            computeModelDeleteImpact(ref, <ModelItem>[target]);
        final bool confirmed = await showModelDeleteConfirmationDialog(
          context,
          impact: impact,
        );
        if (!confirmed || !mounted) return;
        if (impact.hasRunningAgentOrStream) {
          await stopActiveGenerationForModelDeletion(ref);
          if (!mounted) return;
        }
      }
      final String? err = await _purgeModelOrPartIfPresent(item);
      if (!mounted) return;
      if (err != null) {
        setState(() {
          _statusBannerMessage =
              StorageAnalyzerWorkbenchConstants.deleteItemFailedStatus(
            item.title,
            err,
          );
        });
        return;
      }
      if (target != null) {
        await clearDeletedModelSelections(ref, <ModelItem>[target]);
        if (!mounted) return;
      }
      setState(() {
        _cleanedIds.add(item.id);
        _selectedIds.remove(item.id);
        _statusBannerMessage =
            StorageAnalyzerWorkbenchConstants.deleteItemStatus(
          item.title,
          FormattingUtils.formatBytes(item.sizeBytes),
        );
      });
      await _refreshStorageScan();
      return;
    }

    setState(() {
      _cleanedIds.add(item.id);
      _selectedIds.remove(item.id);
      _statusBannerMessage = StorageAnalyzerWorkbenchConstants.deleteItemStatus(
        item.title,
        FormattingUtils.formatBytes(item.sizeBytes),
      );
    });
    try {
      await cleanStorageItems(
        actions: <StorageCleanupActionDto>[
          StorageCleanupActionDto.deleteOrphanedBlob(path: item.id),
        ],
      );
      await _refreshStorageScan();
    } catch (err, st) {
      debugPrint(
        '[StorageAnalyzerWorkbench] item delete failed: $err\n$st',
      );
      if (mounted) {
        setState(() {
          _cleanedIds.remove(item.id);
          _statusBannerMessage =
              StorageAnalyzerWorkbenchConstants.deleteItemFailedStatus(
            item.title,
            err.toString(),
          );
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final List<StorageSpaceItem> allItems = _buildLiveStorageItems();
    final List<StorageSpaceItem> visibleItems = _applyFiltersAndSort(allItems);
    final StorageSpaceMetrics metrics = StorageSpaceMetrics.fromItems(allItems);

    return Material(
      key: const Key(StorageAnalyzerWorkbenchConstants.workbenchKey),
      color: theme.colorScheme.surface,
      child: LayoutBuilder(
        builder: (BuildContext context, BoxConstraints constraints) {
          final List<Widget> headerWidgets = _buildHeaderWidgets(
            allItems: allItems,
            visibleItems: visibleItems,
            metrics: metrics,
          );

          if (constraints.maxHeight <
              StorageAnalyzerWorkbenchConstants.lowHeightThreshold) {
            return ListView(
              key: const Key(StorageAnalyzerWorkbenchConstants.itemListKey),
              padding: const EdgeInsets.only(
                bottom: LayoutConstants.spacingSmall,
              ),
              children: <Widget>[
                ...headerWidgets,
                if (visibleItems.isEmpty)
                  Padding(
                    padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
                    child: Center(
                      child: Text(
                        StorageAnalyzerWorkbenchConstants.emptyFilterMessage,
                        style: theme.textTheme.bodyMedium?.copyWith(
                          color: theme.colorScheme.onSurfaceVariant,
                        ),
                      ),
                    ),
                  )
                else
                  for (final StorageSpaceItem item in visibleItems)
                    Padding(
                      padding: const EdgeInsets.symmetric(
                        horizontal: LayoutConstants.spacingMedium,
                        vertical: 3.0,
                      ),
                      child: _buildStorageItemCard(item),
                    ),
              ],
            );
          }

          return Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              ...headerWidgets,
              Expanded(
                child: visibleItems.isEmpty
                    ? Center(
                        child: Text(
                          StorageAnalyzerWorkbenchConstants.emptyFilterMessage,
                          style: theme.textTheme.bodyMedium?.copyWith(
                            color: theme.colorScheme.onSurfaceVariant,
                          ),
                        ),
                      )
                    : ListView.separated(
                        key: const Key(
                          StorageAnalyzerWorkbenchConstants.itemListKey,
                        ),
                        cacheExtent:
                            StorageAnalyzerWorkbenchConstants.listCacheExtent,
                        padding: const EdgeInsets.symmetric(
                          horizontal: LayoutConstants.spacingMedium,
                          vertical: LayoutConstants.spacingSmall,
                        ),
                        itemCount: visibleItems.length,
                        separatorBuilder: (_, __) =>
                            const SizedBox(height: 6.0),
                        itemBuilder: (BuildContext context, int index) {
                          return _buildStorageItemCard(visibleItems[index]);
                        },
                      ),
              ),
            ],
          );
        },
      ),
    );
  }

  List<Widget> _buildHeaderWidgets({
    required List<StorageSpaceItem> allItems,
    required List<StorageSpaceItem> visibleItems,
    required StorageSpaceMetrics metrics,
  }) {
    return <Widget>[
      StorageAnalyzerSummaryCard(
        totalBytes: metrics.totalBytes,
        totalReclaimableBytes: metrics.totalReclaimableBytes,
        olderThan30dBytes: metrics.olderThan30dBytes,
        bytesByCategory: metrics.bytesByCategory,
        selectedCategory: _selectedCategory,
        onSelectCategory: (StorageAnalyzerCategory cat) {
          setState(() => _selectedCategory = cat);
        },
        onSmartClean: () => _runSmartClean(allItems),
        onGcJjRepos: () => _gcAllJjRepositories(allItems),
        onCompressFlmz: () => _compressAllTrajectoriesAndDbs(allItems),
        onDeleteSelected: () => _deleteSelected(allItems),
        selectedCount: _selectedIds.length,
      ),
      if (_statusBannerMessage != null)
        StorageAnalyzerStatusBanner(
          message: _statusBannerMessage!,
          onClose: () => setState(() => _statusBannerMessage = null),
        ),
      StorageAnalyzerFilterBar(
        searchQuery: _searchQuery,
        onQueryChanged: (String q) => setState(() => _searchQuery = q),
        matchCount: visibleItems.length,
        totalCount: allItems.length,
        sortField: _sortField,
        onSortFieldChanged: (StorageAnalyzerSortField next) {
          setState(() => _sortField = next);
        },
        quickFilter: _quickFilter,
        onQuickFilterChanged: (StorageAnalyzerQuickFilter preset) {
          setState(() => _quickFilter = preset);
        },
      ),
      const Divider(height: 1.0),
    ];
  }

  Widget _buildStorageItemCard(StorageSpaceItem item) {
    return StorageSpaceItemCard(
      item: item,
      isSelected: _selectedIds.contains(item.id),
      onToggleSelect: (bool selected) {
        setState(() {
          if (selected) {
            _selectedIds.add(item.id);
          } else {
            _selectedIds.remove(item.id);
          }
        });
      },
      onCompress: () {
        setState(() {
          _compressedIds.add(item.id);
          _statusBannerMessage =
              StorageAnalyzerWorkbenchConstants.compressItemStatus(
            item.title,
            FormattingUtils.formatBytes(item.reclaimableBytes),
          );
        });
        unawaited(
          cleanStorageItems(
            actions: <StorageCleanupActionDto>[
              StorageCleanupActionDto.compressTrajectory(
                conversationId: item.id,
              ),
            ],
          ).then<void>(
            (_) {},
            onError: (Object err, StackTrace st) {
              debugPrint(
                '[StorageAnalyzerWorkbench] item compress failed: $err\n$st',
              );
              if (mounted) {
                setState(() {
                  _compressedIds.remove(item.id);
                  _statusBannerMessage = StorageAnalyzerWorkbenchConstants
                      .compressItemFailedStatus(
                    item.title,
                    err.toString(),
                  );
                });
              }
            },
          ),
        );
      },
      onDelete: () => unawaited(_deleteSingleItem(item)),
    );
  }
}
