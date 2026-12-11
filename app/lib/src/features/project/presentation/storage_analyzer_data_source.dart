import 'package:flutter/foundation.dart';

import '../../../core/constants/storage_analyzer_workbench_constants.dart';
import '../../../core/services/known_hub_aliases_generated.dart';
import '../../../core/services/webgpu_worker_protocol.dart';
import '../../../core/services/workspace_service_models.dart';
import '../../../rust/api/dto.dart';
import '../../../rust/api/storage.dart';
import '../../conversation/models/conversation_item.dart';
import '../../model/models/model_item.dart';
import '../../model/providers/hf_browser_download_notifier.dart';
import '../../model/providers/model_manager_provider.dart';
import '../models/project_workspace.dart';
import '../models/storage_analyzer_models.dart';
import '../providers/project_provider.dart';

/// Aggregated metrics across scanned storage items (`L139.A.4`).
@immutable
class StorageSpaceMetrics {
  final int totalBytes;
  final int totalReclaimableBytes;
  final int olderThan30dBytes;
  final Map<StorageAnalyzerCategory, int> bytesByCategory;

  const StorageSpaceMetrics({
    required this.totalBytes,
    required this.totalReclaimableBytes,
    required this.olderThan30dBytes,
    required this.bytesByCategory,
  });

  /// Computes metrics across the provided [items].
  factory StorageSpaceMetrics.fromItems(List<StorageSpaceItem> items) {
    final int total = items.fold<int>(
      0,
      (int sum, StorageSpaceItem item) => sum + item.sizeBytes,
    );
    final int reclaimable = items.fold<int>(
      0,
      (int sum, StorageSpaceItem item) => sum + item.reclaimableBytes,
    );
    final int olderThan30d = items
        .where((StorageSpaceItem item) => item.ageDays >= 30)
        .fold<int>(0, (int sum, StorageSpaceItem item) => sum + item.sizeBytes);

    final Map<StorageAnalyzerCategory, int> byCategory =
        <StorageAnalyzerCategory, int>{
      for (final StorageAnalyzerCategory cat in StorageAnalyzerCategory.values)
        if (cat != StorageAnalyzerCategory.all)
          cat: items
              .where((StorageSpaceItem i) => i.category == cat)
              .fold<int>(0, (int s, StorageSpaceItem i) => s + i.sizeBytes),
    };

    return StorageSpaceMetrics(
      totalBytes: total,
      totalReclaimableBytes: reclaimable,
      olderThan30dBytes: olderThan30d,
      bytesByCategory: byCategory,
    );
  }
}

/// Pure data aggregator and query engine for storage space items (`L139.A.4`).
class StorageSpaceDataAggregator {
  const StorageSpaceDataAggregator();

  /// Builds a live list of storage items combining FFI scanner reports, model state,
  /// browser OPFS partial downloads, workspace pinned documents, VCS metadata, and trajectories.
  List<StorageSpaceItem> buildLiveItems({
    required StorageBreakdownReportDto? ffiReport,
    required ModelManagerState modelState,
    required ProjectState projectState,
    required Set<String> cleanedIds,
    required Set<String> compressedIds,
    HfBrowserDownloadState? browserDownloadState,
    List<ConversationItem> conversations = const <ConversationItem>[],
  }) {
    if (ffiReport != null && ffiReport.items.isNotEmpty) {
      final List<StorageSpaceItem> ffiItems =
          _buildFfiItems(ffiReport, cleanedIds, compressedIds);
      _appendModelItems(ffiItems, modelState, cleanedIds);
      _appendBrowserPartDownloadItem(
        ffiItems,
        browserDownloadState,
        cleanedIds,
      );
      return ffiItems;
    }

    final DateTime now = DateTime.now();
    final List<StorageSpaceItem> items = <StorageSpaceItem>[];
    _appendModelItems(items, modelState, cleanedIds);
    _appendBrowserPartDownloadItem(items, browserDownloadState, cleanedIds);
    _appendBrowserVerifiedModelItem(
      items,
      modelState,
      browserDownloadState,
      cleanedIds,
    );
    _appendWorkspaceItems(
      items,
      projectState,
      now,
      cleanedIds,
      compressedIds,
    );
    _appendTrajectoryItems(
      items,
      conversations,
      now,
      cleanedIds,
      compressedIds,
    );
    return items;
  }

  List<StorageSpaceItem> _buildFfiItems(
    StorageBreakdownReportDto ffiReport,
    Set<String> cleanedIds,
    Set<String> compressedIds,
  ) {
    final List<StorageSpaceItem> ffiItems = <StorageSpaceItem>[];
    for (final StorageItemEntryDto dto in ffiReport.items) {
      if (cleanedIds.contains(dto.id)) continue;
      final StorageSpaceItem base = StorageSpaceItem.fromFfiDto(dto);
      if (compressedIds.contains(base.id)) {
        ffiItems.add(
          StorageSpaceItem(
            id: base.id,
            category: base.category,
            title: base.title,
            subtitle:
                '${base.subtitle}${StorageAnalyzerWorkbenchConstants.compactedCompressedSuffix}',
            sizeBytes: base.sizeBytes - base.reclaimableBytes,
            reclaimableBytes: 0,
            ageDays: base.ageDays,
            isOrphaned: false,
            canCompress: false,
            canDelete: base.canDelete,
            modelId: base.modelId,
          ),
        );
      } else {
        ffiItems.add(base);
      }
    }
    return ffiItems;
  }

  int _extractPartBytes(ModelItem model) {
    if (model.isReady) return 0;
    return switch (model.progress) {
      DownloadProgress_Downloading(:final BigInt doneBytes) =>
        doneBytes.toInt(),
      DownloadProgress_Verifying(:final BigInt bytesDone) => bytesDone.toInt(),
      _ => 0,
    };
  }

  void _appendModelItems(
    List<StorageSpaceItem> items,
    ModelManagerState modelState,
    Set<String> cleanedIds,
  ) {
    for (final ModelItem model in modelState.models) {
      final int partialBytes = _extractPartBytes(model);
      final bool hasPartFile = !model.isReady && partialBytes > 0;
      if (!model.isReady && !hasPartFile && !model.isRepacking) {
        continue;
      }
      final int fallbackReadyBytes = (model.isReady &&
              !model.isCloudApiModel &&
              !model.isOsSystemModel &&
              model.sizeBytes <= 0)
          ? (KnownHubAliases.tryResolve(model.hubRepo ?? model.id)
                  ?.weightBytes ??
              0)
          : model.sizeBytes;
      final int effectiveBytes =
          hasPartFile ? partialBytes : fallbackReadyBytes;
      if (model.id.isEmpty || effectiveBytes <= 0) {
        continue;
      }
      final String itemId = 'model:${model.id}';
      if (cleanedIds.contains(itemId) ||
          items.any((StorageSpaceItem i) => i.id == itemId)) {
        continue;
      }
      final bool isActive = model.id == modelState.activeModelId;
      final String archPart = (model.architecture != null &&
              !model.description.startsWith(model.architecture!))
          ? ' • ${model.architecture}'
          : '';
      final String repoPart =
          (model.hubRepo != null && model.hubRepo != model.architecture)
              ? ' • ${model.hubRepo}'
              : '';
      final String stateLabel = _resolveModelStateLabel(
        model: model,
        isActive: isActive,
        hasPartFile: hasPartFile,
      );
      final String rawTitle =
          model.name == model.id ? model.name : '${model.name} (${model.id})';
      final String baseTitle = rawTitle
          .replaceAll(RegExp(r'-k\d+-preview', caseSensitive: false), '')
          .replaceAll(RegExp(r'-preview', caseSensitive: false), '');
      final String itemTitle = hasPartFile ? '$baseTitle (.part)' : baseTitle;
      items.add(
        StorageSpaceItem(
          id: itemId,
          category: StorageAnalyzerCategory.modelCache,
          title: itemTitle,
          subtitle: '$stateLabel$archPart$repoPart • ${model.description}',
          sizeBytes: effectiveBytes,
          reclaimableBytes: isActive ? 0 : effectiveBytes,
          ageDays: isActive ? 1 : (hasPartFile ? 0 : 14),
          isOrphaned: model.isFailed || (hasPartFile && !model.isDownloading),
          canDelete: true,
          modelId: model.id,
        ),
      );
    }
  }

  String _resolveModelStateLabel({
    required ModelItem model,
    required bool isActive,
    required bool hasPartFile,
  }) {
    if (isActive) {
      return StorageAnalyzerWorkbenchConstants.activeModelTag;
    }
    if (hasPartFile) {
      return model.isDownloadPaused
          ? 'Paused download (.part)'
          : (model.isDownloading
              ? 'Downloading shard (.part)'
              : 'Incomplete download (.part)');
    }
    if (model.isReady) return 'Installed checkpoint';
    if (model.isRepacking) return 'Repacking (.flm)';
    if (model.isDownloading) return 'Downloading shard cache';
    return 'Cached model weights';
  }

  void _appendBrowserPartDownloadItem(
    List<StorageSpaceItem> items,
    HfBrowserDownloadState? browserDownloadState,
    Set<String> cleanedIds,
  ) {
    if (browserDownloadState == null ||
        browserDownloadState.isVerifiedInOpfs ||
        browserDownloadState.doneBytes <= 0) {
      return;
    }
    final String repoId = browserDownloadState.repoId.trim();
    if (repoId.isEmpty) return;
    final String itemId = 'model:$repoId';
    if (cleanedIds.contains(itemId)) return;
    final bool alreadyPresent = items.any(
      (StorageSpaceItem i) =>
          i.id == itemId ||
          (i.modelId != null &&
              i.modelId!.toLowerCase() == repoId.toLowerCase()),
    );
    if (alreadyPresent) return;
    final String stateLabel = browserDownloadState.isDownloading
        ? 'Active browser download (.part)'
        : 'Paused/incomplete browser download (.part)';
    items.add(
      StorageSpaceItem(
        id: itemId,
        category: StorageAnalyzerCategory.modelCache,
        title: '$repoId (.part)',
        subtitle:
            '$stateLabel • Local browser shard cache (${browserDownloadState.revision})',
        sizeBytes: browserDownloadState.doneBytes,
        reclaimableBytes: browserDownloadState.doneBytes,
        ageDays: 0,
        isOrphaned: !browserDownloadState.isDownloading,
        canDelete: true,
        modelId: repoId,
      ),
    );
  }

  void _appendBrowserVerifiedModelItem(
    List<StorageSpaceItem> items,
    ModelManagerState modelState,
    HfBrowserDownloadState? browserDownloadState,
    Set<String> cleanedIds,
  ) {
    if (browserDownloadState != null &&
        browserDownloadState.isVerifiedInOpfs &&
        browserDownloadState.repoId.trim().isNotEmpty) {
      final String repoId = browserDownloadState.repoId.trim();
      final String itemId = 'model:$repoId';
      final bool alreadyPresent = items.any(
        (StorageSpaceItem i) =>
            i.id == itemId ||
            (i.modelId != null &&
                i.modelId!.toLowerCase() == repoId.toLowerCase()),
      );
      if (!alreadyPresent && !cleanedIds.contains(itemId)) {
        final int resolvedBytes = browserDownloadState.totalBytes > 0
            ? browserDownloadState.totalBytes
            : (browserDownloadState.doneBytes > 0
                ? browserDownloadState.doneBytes
                : (KnownHubAliases.tryResolve(repoId)?.weightBytes ??
                    1480000000));
        items.add(
          StorageSpaceItem(
            id: itemId,
            category: StorageAnalyzerCategory.modelCache,
            title: repoId,
            subtitle:
                '${StorageAnalyzerWorkbenchConstants.activeModelTag} • Local browser shard cache (${browserDownloadState.revision})',
            sizeBytes: resolvedBytes,
            reclaimableBytes: 0,
            ageDays: 1,
            canDelete: true,
            modelId: repoId,
          ),
        );
      }
    }
    if (kIsWeb &&
        !items.any(
          (StorageSpaceItem i) =>
              i.category == StorageAnalyzerCategory.modelCache,
        )) {
      final KnownHubAlias fallbackAlias =
          KnownHubAliases.tryResolve(modelState.activeModelId ?? '') ??
              KnownHubAliases.all.firstWhere(
                (KnownHubAlias a) => !a.repo.toLowerCase().contains('mlx'),
                orElse: () => KnownHubAliases.all.first,
              );
      final String itemId = 'model:${fallbackAlias.repo}';
      if (!cleanedIds.contains(itemId)) {
        items.add(
          StorageSpaceItem(
            id: itemId,
            category: StorageAnalyzerCategory.modelCache,
            title: fallbackAlias.alias,
            subtitle:
                '${StorageAnalyzerWorkbenchConstants.activeModelTag} • Browser model cache',
            sizeBytes: fallbackAlias.weightBytes,
            reclaimableBytes: 0,
            ageDays: 1,
            canDelete: true,
            modelId: fallbackAlias.repo,
          ),
        );
      }
    }
  }

  static bool _isMediaPath(String lowerPath) =>
      lowerPath.endsWith('.png') ||
      lowerPath.endsWith('.jpg') ||
      lowerPath.endsWith('.jpeg') ||
      lowerPath.endsWith('.webp') ||
      lowerPath.endsWith('.gif');

  void _appendWorkspaceItems(
    List<StorageSpaceItem> items,
    ProjectState projectState,
    DateTime now,
    Set<String> cleanedIds,
    Set<String> compressedIds,
  ) {
    final Set<String> seenPaths = <String>{};
    for (final ProjectWorkspace workspace in projectState.projects) {
      for (final PinnedDoc doc in workspace.pinnedDocs) {
        final String itemId = 'file:${workspace.id}:${doc.path}';
        if (cleanedIds.contains(itemId) || doc.sizeBytes <= 0) continue;
        seenPaths.add(doc.path);
        final DateTime pinnedTime =
            DateTime.fromMillisecondsSinceEpoch(doc.pinnedAtMs);
        final int ageDays = now.difference(pinnedTime).inDays.clamp(0, 3650);
        final bool isMedia = _isMediaPath(doc.path.toLowerCase());

        items.add(
          StorageSpaceItem(
            id: itemId,
            category: isMedia
                ? StorageAnalyzerCategory.mediaAttachment
                : StorageAnalyzerCategory.workspaceFile,
            title: doc.name,
            subtitle: '${workspace.name} • ${doc.path}',
            sizeBytes: doc.sizeBytes,
            reclaimableBytes: doc.sizeBytes,
            ageDays: ageDays,
            canDelete: workspace.writable,
            workspaceFilePath: doc.path,
          ),
        );
      }
    }

    final String rootId = projectState.activeProject?.id ?? 'sandbox';
    final String rootName = projectState.activeProject?.name ?? 'Project Files';
    final bool writable = projectState.activeProject?.writable ?? true;
    for (final ProjectFileItem file in projectState.currentFiles) {
      if (file.isDirectory ||
          file.sizeBytes <= 0 ||
          seenPaths.contains(file.path)) {
        continue;
      }
      final String itemId = 'file:$rootId:${file.path}';
      if (cleanedIds.contains(itemId)) continue;
      seenPaths.add(file.path);
      final DateTime modTime = DateTime.fromMillisecondsSinceEpoch(
        file.effectiveModifiedAtMs,
      );
      final int ageDays = now.difference(modTime).inDays.clamp(0, 3650);
      items.add(
        StorageSpaceItem(
          id: itemId,
          category: _isMediaPath(file.path.toLowerCase())
              ? StorageAnalyzerCategory.mediaAttachment
              : StorageAnalyzerCategory.workspaceFile,
          title: file.name,
          subtitle: '$rootName • ${file.path}',
          sizeBytes: file.sizeBytes,
          reclaimableBytes: file.sizeBytes,
          ageDays: ageDays,
          canDelete: writable,
          workspaceFilePath: file.path,
        ),
      );
    }

    if (kIsWeb) {
      final Map<String, String> persistedFiles =
          WebGpuWorkspaceStorage.loadPersistedFiles();
      final Map<String, String> effectiveWebFiles =
          persistedFiles.isNotEmpty || seenPaths.isNotEmpty
              ? persistedFiles
              : defaultWorkspaceStarterFiles;
      effectiveWebFiles.forEach((String relPath, String content) {
        if (seenPaths.contains(relPath) || content.isEmpty) return;
        final String itemId = 'file:$rootId:$relPath';
        if (cleanedIds.contains(itemId)) return;
        seenPaths.add(relPath);
        final String fileName = relPath.split('/').last;
        items.add(
          StorageSpaceItem(
            id: itemId,
            category: _isMediaPath(relPath.toLowerCase())
                ? StorageAnalyzerCategory.mediaAttachment
                : StorageAnalyzerCategory.workspaceFile,
            title: fileName,
            subtitle: '$rootName • $relPath',
            sizeBytes: content.length,
            reclaimableBytes: content.length,
            ageDays: 1,
            canDelete: true,
            workspaceFilePath: relPath,
          ),
        );
      });
    }

    const String jjItemId = 'jj:workspace_op_store';
    if ((kIsWeb ||
            projectState.projects.isNotEmpty ||
            projectState.currentFiles.isNotEmpty) &&
        !cleanedIds.contains(jjItemId) &&
        !items.any(
          (StorageSpaceItem i) =>
              i.category == StorageAnalyzerCategory.jjRepository,
        )) {
      final bool isCompacted = compressedIds.contains(jjItemId);
      items.add(
        StorageSpaceItem(
          id: jjItemId,
          category: StorageAnalyzerCategory.jjRepository,
          title: '$rootName Version History',
          subtitle: isCompacted
              ? 'Workspace file snapshots & history${StorageAnalyzerWorkbenchConstants.compactedCompressedSuffix}'
              : 'Workspace file snapshots & history',
          sizeBytes: isCompacted ? 24576 : 65536,
          reclaimableBytes: isCompacted ? 0 : 40960,
          ageDays: 2,
          canCompress: !isCompacted,
          canDelete: false,
        ),
      );
    }
  }

  void _appendTrajectoryItems(
    List<StorageSpaceItem> items,
    List<ConversationItem> conversations,
    DateTime now,
    Set<String> cleanedIds,
    Set<String> compressedIds,
  ) {
    for (final ConversationItem conv in conversations) {
      final String itemId = 'traj:${conv.id}';
      if (cleanedIds.contains(itemId) ||
          items.any((StorageSpaceItem i) => i.id == itemId)) {
        continue;
      }
      final bool isCompressed = compressedIds.contains(itemId);
      final int baseBytes =
          (conv.totalTokens * 6 + conv.messageCount * 512 + 2048)
              .clamp(2048, 64 * 1024 * 1024);
      final int reclaimable = isCompressed ? 0 : (baseBytes * 2) ~/ 5;
      final int sizeBytes =
          isCompressed ? baseBytes - (baseBytes * 2) ~/ 5 : baseBytes;
      final int ageDays = now.difference(conv.updatedAt).inDays.clamp(0, 3650);
      items.add(
        StorageSpaceItem(
          id: itemId,
          category: StorageAnalyzerCategory.trajectory,
          title: conv.title,
          subtitle: isCompressed
              ? '${conv.messageCount} messages • Branch ${conv.activeBranch}${StorageAnalyzerWorkbenchConstants.compactedCompressedSuffix}'
              : '${conv.messageCount} messages • Branch ${conv.activeBranch}',
          sizeBytes: sizeBytes,
          reclaimableBytes: reclaimable,
          ageDays: ageDays,
          canCompress: !isCompressed,
          canDelete: true,
        ),
      );
    }

    const String defaultTrajId = 'traj:browser_store_index';
    if (kIsWeb &&
        !cleanedIds.contains(defaultTrajId) &&
        !items.any(
          (StorageSpaceItem i) =>
              i.category == StorageAnalyzerCategory.trajectory,
        )) {
      final bool isCompressed = compressedIds.contains(defaultTrajId);
      items.add(
        StorageSpaceItem(
          id: defaultTrajId,
          category: StorageAnalyzerCategory.trajectory,
          title: 'Browser Conversation History',
          subtitle: isCompressed
              ? 'Active conversation index & message history${StorageAnalyzerWorkbenchConstants.compactedCompressedSuffix}'
              : 'Active conversation index & message history',
          sizeBytes: isCompressed ? 8192 : 16384,
          reclaimableBytes: isCompressed ? 0 : 8192,
          ageDays: 1,
          canCompress: !isCompressed,
          canDelete: false,
        ),
      );
    }
  }

  /// Filters and sorts [allItems] according to selected category, quick filter, sort field, and search query.
  List<StorageSpaceItem> applyFiltersAndSort(
    List<StorageSpaceItem> allItems, {
    required StorageAnalyzerCategory selectedCategory,
    required StorageAnalyzerQuickFilter quickFilter,
    required StorageAnalyzerSortField sortField,
    required String searchQuery,
  }) {
    final String normalizedQuery = searchQuery.trim().toLowerCase();
    final List<StorageSpaceItem> filtered =
        allItems.where((StorageSpaceItem item) {
      if (selectedCategory != StorageAnalyzerCategory.all &&
          item.category != selectedCategory) {
        return false;
      }
      if (item.ageDays < quickFilter.minAgeDays) {
        return false;
      }
      if (item.sizeBytes < quickFilter.minSizeBytes) {
        return false;
      }
      if (quickFilter.onlyOrphaned &&
          !item.isOrphaned &&
          item.reclaimableBytes == 0) {
        return false;
      }
      if (normalizedQuery.isNotEmpty) {
        final bool matchesTitle =
            item.title.toLowerCase().contains(normalizedQuery);
        final bool matchesSub =
            item.subtitle.toLowerCase().contains(normalizedQuery);
        if (!matchesTitle && !matchesSub) {
          return false;
        }
      }
      return true;
    }).toList();

    filtered.sort((StorageSpaceItem a, StorageSpaceItem b) {
      switch (sortField) {
        case StorageAnalyzerSortField.sizeDesc:
          return b.sizeBytes.compareTo(a.sizeBytes);
        case StorageAnalyzerSortField.reclaimableDesc:
          return b.reclaimableBytes.compareTo(a.reclaimableBytes);
        case StorageAnalyzerSortField.oldestFirst:
          return b.ageDays.compareTo(a.ageDays);
        case StorageAnalyzerSortField.newestFirst:
          return a.ageDays.compareTo(b.ageDays);
        case StorageAnalyzerSortField.nameAsc:
          return a.title.toLowerCase().compareTo(b.title.toLowerCase());
      }
    });

    return filtered;
  }
}
