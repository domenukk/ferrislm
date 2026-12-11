import '../../../core/services/workspace_service.dart';
import '../data/workspace_mappers.dart';
import '../models/project_workspace.dart';

/// Pure coordinator responsible for workspace directory indexing, entry-to-cache
/// merging, and loaded file item / content collection.
class ProjectDirectoryIndexCoordinator {
  const ProjectDirectoryIndexCoordinator._();

  /// Blends a freshly listed [entry] with an optional [cached] item, preserving
  /// user/AI revision history, creation timestamps, and text content when size is unchanged.
  static ProjectFileItem mergeEntryWithCache(
    WorkspaceEntry entry,
    ProjectFileItem? cached,
    Set<String> pinnedPaths,
  ) {
    var item = fileItemFromEntry(entry, pinnedPaths: pinnedPaths);
    if (cached != null) {
      item = item.copyWith(
        createdAtMs: () => cached.createdAtMs ?? item.effectiveCreatedAtMs,
        isModifiedByAi: cached.isModifiedByAi || item.isModifiedByAi,
        history: cached.history.isNotEmpty ? cached.history : item.history,
      );
    }
    if (cached != null &&
        cached.sizeBytes == item.sizeBytes &&
        cached.modifiedAtMs == item.modifiedAtMs) {
      item = item.copyWith(
        content: () => cached.content,
        contentTruncated: cached.contentTruncated,
        isBinary: cached.isBinary,
        mimeType: cached.mimeType,
      );
    }
    return item;
  }

  /// Collects all non-directory [ProjectFileItem]s across both [loadedContent] and [currentFiles],
  /// filtering [loadedContent] by [activeRootId] when provided and deduplicating by path.
  static List<ProjectFileItem> collectAllLoadedItems(
    Map<String, ProjectFileItem> loadedContent,
    List<ProjectFileItem> currentFiles, {
    String? activeRootId,
  }) {
    final Map<String, ProjectFileItem> byPath = <String, ProjectFileItem>{};
    final String? prefix = activeRootId != null ? '$activeRootId:' : null;
    for (final MapEntry<String, ProjectFileItem> entry
        in loadedContent.entries) {
      if (prefix != null && !entry.key.startsWith(prefix)) {
        continue;
      }
      final ProjectFileItem item = entry.value;
      if (!item.isDirectory) {
        byPath[item.path] = item;
      }
    }
    for (final ProjectFileItem item in currentFiles) {
      if (!item.isDirectory) {
        byPath[item.path] = item;
      }
    }
    return byPath.values.toList(growable: false);
  }
}
