import 'package:flutter/material.dart';

import '../models/project_workspace.dart';
import '../presentation/file_preview_workbench.dart';

/// Strongly-typed context menu actions for a [ProjectFileItem] in [WorkspaceBrowser].
enum WorkspaceFileMenuAction {
  addToChat('add_to_chat'),
  historyInfo('history_info'),
  runScript('run_script'),
  automateWithAgent('automate_with_agent'),
  forwardEditor('forward_editor'),
  openStudio('open_studio'),
  togglePin('toggle_pin'),
  delete('delete');

  final String wireName;
  const WorkspaceFileMenuAction(this.wireName);
}

/// Filter categories for the Sandboxed Workspace File Browser.
enum WorkspaceFileCategory {
  all(label: 'All', icon: Icons.folder_open_rounded),
  scripts(label: 'Scripts', icon: Icons.terminal_rounded),
  data(label: 'Data', icon: Icons.table_chart_outlined),
  docs(label: 'Docs', icon: Icons.article_outlined),
  memory(label: 'Memory', icon: Icons.psychology_outlined);

  final String label;
  final IconData icon;
  const WorkspaceFileCategory({required this.label, required this.icon});

  bool matches(ProjectFileItem item) {
    if (this == WorkspaceFileCategory.all) return true;
    if (item.isDirectory) return false;
    final lower = item.name.toLowerCase();
    final lowerPath = item.path.toLowerCase();
    return switch (this) {
      WorkspaceFileCategory.all => true,
      WorkspaceFileCategory.scripts =>
        FilePreviewWorkbench.isRunnableScript(lower) || lower.endsWith('.wgsl'),
      WorkspaceFileCategory.data =>
        lower.endsWith('.csv') || lower.endsWith('.json'),
      WorkspaceFileCategory.docs => lower.endsWith('.md') ||
          lower.endsWith('.svg') ||
          lower.endsWith('.png'),
      WorkspaceFileCategory.memory => lower == 'memory.md' ||
          lower == 'user.md' ||
          lower == 'soul.md' ||
          lowerPath.startsWith('.flm/memory/') ||
          lowerPath.contains('/.flm/memory/') ||
          lowerPath.startsWith('memory/'),
    };
  }
}

/// Sort fields supported by the Sandboxed Workspace File Manager.
enum WorkspaceFileSortField {
  lastModified(
    label: 'Last Edit',
    shortLabel: 'Edited',
    icon: Icons.edit_calendar_rounded,
    defaultAscending: false,
  ),
  name(
    label: 'Name',
    shortLabel: 'Name',
    icon: Icons.sort_by_alpha_rounded,
    defaultAscending: true,
  ),
  size(
    label: 'File Size',
    shortLabel: 'Size',
    icon: Icons.data_usage_rounded,
    defaultAscending: false,
  ),
  createdTime(
    label: 'Created Time',
    shortLabel: 'Created',
    icon: Icons.schedule_rounded,
    defaultAscending: false,
  ),
  history(
    label: 'Revisions',
    shortLabel: 'History',
    icon: Icons.history_rounded,
    defaultAscending: false,
  );

  final String label;
  final String shortLabel;
  final IconData icon;
  final bool defaultAscending;

  const WorkspaceFileSortField({
    required this.label,
    required this.shortLabel,
    required this.icon,
    required this.defaultAscending,
  });

  /// Compares two [ProjectFileItem]s keeping directories grouped first, then ordering by [this].
  int compare(
    ProjectFileItem a,
    ProjectFileItem b, {
    required bool ascending,
  }) {
    if (a.isDirectory != b.isDirectory) {
      return a.isDirectory ? -1 : 1;
    }
    final int rawCmp = switch (this) {
      WorkspaceFileSortField.name =>
        a.name.toLowerCase().compareTo(b.name.toLowerCase()),
      WorkspaceFileSortField.lastModified =>
        a.effectiveModifiedAtMs.compareTo(b.effectiveModifiedAtMs),
      WorkspaceFileSortField.createdTime =>
        a.effectiveCreatedAtMs.compareTo(b.effectiveCreatedAtMs),
      WorkspaceFileSortField.size => a.sizeBytes.compareTo(b.sizeBytes),
      WorkspaceFileSortField.history =>
        a.revisionCount.compareTo(b.revisionCount),
    };
    final int directional = ascending ? rawCmp : -rawCmp;
    if (directional != 0) return directional;
    return a.name.toLowerCase().compareTo(b.name.toLowerCase());
  }

  /// Returns a sorted copy of [items] according to [this] and [ascending].
  List<ProjectFileItem> sortList(
    Iterable<ProjectFileItem> items, {
    required bool ascending,
  }) {
    final list = List<ProjectFileItem>.from(items);
    list.sort((a, b) => compare(a, b, ascending: ascending));
    return list;
  }
}

/// Query key carrying the workspace-relative file path in a web deep link.
const String kWorkspaceFileQueryKey = 'file';

/// Value of a web query flag (`?run=1`, `?edit=1`, `?forward=1`, `?history=1`) that selects a preview mode.
const String kWorkspaceModeFlagEnabled = '1';

/// Typed web deep link into the workspace browser: a file plus an optional preview mode.
class WorkspaceDeepLink {
  final String filePath;
  final FilePreviewMode? mode;

  const WorkspaceDeepLink({required this.filePath, this.mode});

  /// Parses `?file=<path>` and the first enabled mode flag; returns null without a file.
  static WorkspaceDeepLink? fromQuery(Map<String, String> query) {
    final filePath = query[kWorkspaceFileQueryKey]?.trim();
    if (filePath == null || filePath.isEmpty) return null;
    FilePreviewMode? mode;
    for (final candidate in FilePreviewMode.values) {
      if (query[candidate.wireName] == kWorkspaceModeFlagEnabled) {
        mode = candidate;
        break;
      }
    }
    return WorkspaceDeepLink(filePath: filePath, mode: mode);
  }
}
