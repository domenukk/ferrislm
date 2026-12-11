import 'package:flutter/material.dart';

/// Centralized layout metrics, keys, and string constants for [WorkspaceBrowser],
/// breadcrumb navigation bar, root selectors, and phase status banners.
abstract final class WorkspaceBrowserConstants {
  // --- Widget Keys ---
  static const Key browserKey = Key('workspace_browser_view');
  static const Key rootSelectorKey = Key('workspace_root_selector_button');
  static const Key toggleTerminalKey = Key('workspace_toggle_terminal_button');
  static const Key diffsSelectorKey = Key('files_workspace_subtab_selector');
  static const Key checkpointsKey = Key('files_open_checkpoints_button');
  static const Key tasksKey = Key('files_open_tasks_button');
  static const Key galleryKey = Key('files_open_artifacts_gallery_button');
  static const Key studioKey = Key('files_open_fullscreen_studio_button');
  static const Key searchFieldKey = Key('workspace_files_search_field');
  static const Key searchClearKey = Key('workspace_files_search_clear_button');
  static const Key breadcrumbBarKey = Key('workspace_browser_breadcrumb_bar');
  static const Key breadcrumbRootKey = Key('workspace_breadcrumb_root');
  static const Key previewEmptyKey = Key('workspace_preview_empty');
  static const Key terminalMaximizeKey =
      Key('workspace_terminal_maximize_button');
  static const Key unavailableBannerKey = Key('workspace_unavailable_banner');
  static const Key errorBannerKey = Key('workspace_error_banner');
  static const Key emptyFolderKey = Key('workspace_empty_folder_banner');
  static const Key emptyFolderImportButtonKey =
      Key('workspace_empty_folder_import_button');
  static const Key emptyImportFileButtonKey =
      Key('workspace_browser_empty_import_file_pill');
  static const Key dropOverlayKey = Key('workspace_browser_drop_overlay');
  static const Key parentDirTileKey = Key('workspace_parent_dir_tile');
  static const Key retryButtonKey = Key('workspace_error_retry_button');

  static Key breadcrumbSegmentKey(int index) =>
      Key('workspace_breadcrumb_segment_$index');

  // --- Semantic Strings & Formatted Labels ---
  static const String rootBreadcrumbLabel = 'root';
  static const String breadcrumbSeparator = ' / ';
  static const String selectFilePrompt = 'Select a file to view or run';
  static const String importFileLabel = 'Import file';
  static const String dropFilesHint = 'or drop files here';
  static const String dropOverlayMessage = 'Drop files to add to workspace';
  static const String readOnlyImportBlockedMessage =
      'This workspace is read-only. Switch to a writable workspace to import files.';
  static const String importFilesDialogTitle = 'Import files to workspace';
  static const String defaultImportedFileName = 'imported_file.txt';
  static const String terminalSplitLabel = 'Split';
  static const String terminalMaximizeLabel = 'Maximize';
  static const String unavailableTitle = 'Workspace Unavailable';
  static const String emptyFolderTitle = 'No matching files in this folder';
  static const String emptyUnfilteredFolderTitle = 'Empty folder';
  static const String defaultProjectTitle = 'Project Files';
  static const String retryButtonLabel = 'Retry';
  static const String terminalTooltip = 'Toggle Workspace Shell';
  static const String closeTerminalTooltip = 'Close Shell';
  static const String galleryTooltip = 'Open Project Artifacts Gallery';
  static const String studioTooltip = 'Open Full-Screen Studio Workbench';

  static String sortMenuTooltip(String fieldLabel) => 'Sort by $fieldLabel';

  static String importFilesFailed(Object error) =>
      'Failed to import files: $error';

  static String importedFileSummary(String fileName) => 'Imported $fileName';

  static String importedFilesNotice(int count, String firstFileName) =>
      count == 1
          ? 'Imported $firstFileName into workspace'
          : 'Imported $count files into workspace';

  static String errorTitle(String wireName) => 'Workspace Error ($wireName)';

  static String diffsTooltip(int count) => 'Agent Diffs ($count)';

  static String terminalCwdHeader(String cwdSuffix) => '/workspace$cwdSuffix';

  static String cannotOpenInStudio(String name, String reason) =>
      'Cannot open $name in Studio: $reason';

  static String invalidUrlMessage(String url) => 'Invalid URL: "$url"';

  static String fetchHttpError(String url, int statusCode) =>
      'Failed to fetch $url (HTTP $statusCode)';

  static String fetchGenericError(String url, Object error) =>
      'Failed to fetch $url: $error';

  // --- Dimensions & Metrics ---
  static const double desktopSidebarWidth = 320.0;
  static const double compactSplitSidebarWidth = 260.0;
  static const double minSidebarWidth = 200.0;
  static const double maxSidebarWidth = 480.0;
  static const double defaultTerminalHeight = 320.0;
  static const double minTerminalHeight = 160.0;
  static const double maxTerminalHeight = 900.0;
  static const double terminalSplitterHeight = 26.0;
  static const double breadcrumbFontSize = 11.0;
  static const double rootIconSize = 15.0;
  static const double headerActionIconSize = 14.0;
  static const double emptyIconSize = 48.0;
  static const double errorIconSize = 44.0;
  static const double listDividerAlpha = 0.25;
  static const double headerBorderRadius = 6.0;
  static const double filterBarRowHeight = 28.0;
  static const double filterTabHorizontalPadding = 6.0;
  static const double filterTabVerticalPadding = 3.5;
  static const double filterTabGap = 2.0;
  static const double filterTabSelectedAlpha = 0.14;
  static const double sortLabelMinWidth = 290.0;
  static const double sortMenuButtonHeight = 24.0;
  static const double sortMenuIconSize = 13.0;
  static const double sortMenuChevronSize = 11.0;
  static const double sortMenuItemHeight = 34.0;
  static const double sortMenuItemFontSize = 12.0;
  static const double sortMenuItemIconSize = 14.0;
  static const double sortDirectionButtonExtent = 24.0;
}
