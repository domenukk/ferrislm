import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/workspace_browser_constants.dart';
import '../models/project_workspace.dart';
import '../models/workspace_browser_models.dart';
import '../providers/project_provider.dart';
import 'workspace_browser_status_views.dart';
import 'workspace_file_list_widgets.dart';

/// Separated list view rendering the files, folders, and parent navigation tile for [WorkspaceBrowser].
class WorkspaceDirectoryListView extends StatelessWidget {
  const WorkspaceDirectoryListView({
    super.key,
    required this.projectState,
    required this.files,
    required this.selectedFilePath,
    required this.isMobile,
    required this.searchQuery,
    this.isFiltered = false,
    required this.onRetryRoots,
    required this.onNavigateToDirectory,
    required this.onSelectFile,
    required this.onOpenHistory,
    required this.onRunScript,
    required this.onMenuAction,
    this.onImportFile,
  });

  final ProjectState projectState;
  final List<ProjectFileItem> files;
  final String? selectedFilePath;
  final bool isMobile;
  final String searchQuery;
  final bool isFiltered;
  final VoidCallback onRetryRoots;
  final ValueChanged<String> onNavigateToDirectory;
  final ValueChanged<ProjectFileItem> onSelectFile;
  final ValueChanged<ProjectFileItem> onOpenHistory;
  final ValueChanged<ProjectFileItem> onRunScript;
  final void Function(WorkspaceFileMenuAction action, ProjectFileItem item)
      onMenuAction;
  final VoidCallback? onImportFile;

  String _parentDirectoryOf(String currentPath) {
    final segments = currentPath.split('/').where((s) => s.isNotEmpty).toList();
    if (segments.length <= 1) return '/';
    return '/${segments.take(segments.length - 1).join('/')}';
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    if (projectState.phase
        case WorkspaceUnavailablePhase(
          reason: final reason,
        )) {
      return WorkspaceUnavailableBanner(reason: reason);
    }

    if (projectState.phase
        case WorkspaceFailed(operation: final _, message: final _)
        when projectState.filesInCurrentDirectory.isEmpty) {
      return WorkspaceErrorBanner(
        error: projectState.phase as WorkspaceFailed,
        onRetry: onRetryRoots,
      );
    }

    final currentPath = projectState.currentDirectoryPath;
    final hasParentDir = searchQuery.trim().isEmpty &&
        currentPath.split('/').where((s) => s.isNotEmpty).isNotEmpty;

    if (files.isEmpty && !hasParentDir) {
      final bool hasActiveFilter = isFiltered || searchQuery.trim().isNotEmpty;
      final bool showImportCta = !hasActiveFilter && onImportFile != null;
      return WorkspaceEmptyFolderView(
        message: hasActiveFilter
            ? WorkspaceBrowserConstants.emptyFolderTitle
            : WorkspaceBrowserConstants.emptyUnfilteredFolderTitle,
        onImportFile: showImportCta ? onImportFile : null,
        dropHint:
            showImportCta ? WorkspaceBrowserConstants.dropFilesHint : null,
      );
    }

    final itemCount = files.length + (hasParentDir ? 1 : 0);

    return Material(
      type: MaterialType.transparency,
      child: ListView.separated(
        itemCount: itemCount,
        separatorBuilder: (context, index) => Divider(
          height: 1.0,
          indent: LayoutConstants.spacingMedium,
          endIndent: LayoutConstants.spacingMedium,
          color: theme.colorScheme.outlineVariant
              .withValues(alpha: WorkspaceBrowserConstants.listDividerAlpha),
        ),
        itemBuilder: (context, index) {
          if (hasParentDir && index == 0) {
            return ListTile(
              key: WorkspaceBrowserConstants.parentDirTileKey,
              dense: !isMobile,
              leading: Icon(
                Icons.subdirectory_arrow_left_rounded,
                size: LayoutConstants.iconSizeMedium,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              title: Text(
                StringConstants.mobileParentDirectoryLabel,
                style: theme.textTheme.bodyMedium?.copyWith(
                  fontWeight: FontWeight.w600,
                ),
              ),
              subtitle: Text(
                StringConstants.mobileParentDirectorySubtitle,
                style: theme.textTheme.bodySmall?.copyWith(fontSize: 11.0),
              ),
              onTap: () =>
                  onNavigateToDirectory(_parentDirectoryOf(currentPath)),
            );
          }
          final item = files[hasParentDir ? index - 1 : index];
          return WorkspaceFileItemTile(
            item: item,
            isSelected: item.path == selectedFilePath,
            isMobile: isMobile,
            onTap: () => onSelectFile(item),
            onOpenHistory: () => onOpenHistory(item),
            onRunScript: () => onRunScript(item),
            onMenuAction: (action) => onMenuAction(action, item),
          );
        },
      ),
    );
  }
}
