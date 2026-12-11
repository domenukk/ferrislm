import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/workspace_browser_constants.dart';
import '../../../core/widgets/ui_search_bar.dart';
import '../models/project_workspace.dart';
import '../models/workspace_browser_models.dart';
import '../providers/project_provider.dart';
import 'workspace_add_menu.dart';
import 'workspace_browser_breadcrumbs.dart';
import 'workspace_browser_header.dart';
import 'workspace_file_list_widgets.dart';

/// Sidebar control bar for [WorkspaceBrowser] containing the header,
/// search field, breadcrumb directory path, and category/sort filter bar.
class WorkspaceSidebarControls extends StatelessWidget {
  const WorkspaceSidebarControls({
    super.key,
    required this.projectState,
    required this.filteredFiles,
    this.totalCount,
    required this.searchQuery,
    required this.onQueryChanged,
    required this.selectedCategory,
    required this.onCategoryChanged,
    required this.sortField,
    required this.sortAscending,
    required this.onSortFieldSelected,
    required this.onToggleSortDirection,
    required this.onNavigateToDirectory,
    required this.isMobile,
    required this.showTerminalDrawer,
    this.embeddedInInspector = false,
    required this.diffCount,
    required this.onOpenDiffs,
    required this.onOpenCheckpoints,
    required this.onOpenTasks,
    required this.onOpenArtifactsGallery,
    required this.onToggleTerminal,
    required this.onShowWorkspacesModal,
    required this.onAddAction,
  });

  final ProjectState projectState;
  final List<ProjectFileItem> filteredFiles;
  final int? totalCount;
  final String searchQuery;
  final ValueChanged<String> onQueryChanged;
  final WorkspaceFileCategory selectedCategory;
  final ValueChanged<WorkspaceFileCategory> onCategoryChanged;
  final WorkspaceFileSortField sortField;
  final bool sortAscending;
  final ValueChanged<WorkspaceFileSortField> onSortFieldSelected;
  final VoidCallback onToggleSortDirection;
  final ValueChanged<String> onNavigateToDirectory;
  final bool isMobile;
  final bool showTerminalDrawer;
  final bool embeddedInInspector;
  final int diffCount;
  final VoidCallback? onOpenDiffs;
  final VoidCallback? onOpenCheckpoints;
  final VoidCallback? onOpenTasks;
  final VoidCallback? onOpenArtifactsGallery;
  final VoidCallback onToggleTerminal;
  final VoidCallback onShowWorkspacesModal;
  final ValueChanged<WorkspaceAddAction> onAddAction;

  @override
  Widget build(BuildContext context) {
    final currentPath = projectState.currentDirectoryPath;
    final parts = currentPath.split('/').where((s) => s.isNotEmpty).toList();

    final sortAndFilterBar = WorkspaceSortAndFilterBar(
      selectedCategory: selectedCategory,
      onCategoryChanged: onCategoryChanged,
      sortField: sortField,
      sortAscending: sortAscending,
      onSortFieldSelected: onSortFieldSelected,
      onToggleSortDirection: onToggleSortDirection,
    );

    final int effectiveTotal =
        totalCount ?? projectState.filesInCurrentDirectory.length;
    final bool showFilterControls = effectiveTotal > 0 ||
        filteredFiles.isNotEmpty ||
        searchQuery.trim().isNotEmpty ||
        selectedCategory != WorkspaceFileCategory.all;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        WorkspaceBrowserHeader(
          projectState: projectState,
          isMobile: isMobile,
          showTerminalDrawer: showTerminalDrawer,
          embeddedInInspector: embeddedInInspector,
          diffCount: diffCount,
          onOpenDiffs: onOpenDiffs,
          onOpenCheckpoints: onOpenCheckpoints,
          onOpenTasks: onOpenTasks,
          onOpenArtifactsGallery: onOpenArtifactsGallery,
          onToggleTerminal: onToggleTerminal,
          onShowWorkspacesModal: onShowWorkspacesModal,
          onAddAction: onAddAction,
        ),
        Padding(
          padding: const EdgeInsets.fromLTRB(
            LayoutConstants.spacingSmall,
            0.0,
            LayoutConstants.spacingSmall,
            4.0,
          ),
          child: UiSearchBar(
            searchFieldKey: WorkspaceBrowserConstants.searchFieldKey,
            clearButtonKey: WorkspaceBrowserConstants.searchClearKey,
            hintText: StringConstants.searchWorkspaceFilesPlaceholder,
            query: searchQuery,
            matchCount: filteredFiles.length,
            totalCount: effectiveTotal,
            onQueryChanged: onQueryChanged,
          ),
        ),
        if (parts.isNotEmpty || showFilterControls)
          Padding(
            padding: const EdgeInsets.fromLTRB(
              LayoutConstants.spacingSmall,
              0.0,
              LayoutConstants.spacingSmall,
              4.0,
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                if (parts.isNotEmpty)
                  WorkspaceBrowserBreadcrumbBar(
                    currentPath: currentPath,
                    onNavigateToDirectory: onNavigateToDirectory,
                  ),
                if (parts.isNotEmpty && showFilterControls)
                  const SizedBox(height: 2.0),
                if (showFilterControls) sortAndFilterBar,
              ],
            ),
          ),
        const SizedBox(height: 2.0),
      ],
    );
  }
}
