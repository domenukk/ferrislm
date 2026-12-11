import 'package:flutter/foundation.dart';

/// Centralized semantic constants, widget keys, layout metrics, and display strings
/// for Workspace Browser dialogs, Add-to-Workspace actions, and the Workspaces & Storage selector.
@immutable
abstract final class WorkspaceDialogsConstants {
  // Widget Keys - Dialogs
  static const String deleteDirectoryDialogKey =
      'workspace_delete_directory_dialog';
  static const String deleteDirectoryCancelButtonKey =
      'workspace_delete_directory_cancel_button';
  static const String deleteDirectoryConfirmButtonKey =
      'workspace_delete_directory_confirm_button';

  static const String addFileDialogKey = 'workspace_add_file_dialog';
  static const String addFileNameFieldKey = 'workspace_add_file_name_field';
  static const String addFileCancelButtonKey =
      'workspace_add_file_cancel_button';
  static const String addFileCreateButtonKey =
      'workspace_add_file_create_button';

  static const String fetchWgetDialogKey = 'workspace_fetch_wget_dialog';
  static const String fetchWgetUrlFieldKey = 'workspace_fetch_wget_url_field';
  static const String fetchWgetCancelButtonKey =
      'workspace_fetch_wget_cancel_button';
  static const String fetchWgetConfirmButtonKey =
      'workspace_fetch_wget_confirm_button';

  static const String createDirectoryDialogKey =
      'workspace_create_directory_dialog';
  static const String createDirectoryNameFieldKey =
      'workspace_create_directory_name_field';
  static const String createDirectoryCancelButtonKey =
      'workspace_create_directory_cancel_button';
  static const String createDirectoryConfirmButtonKey =
      'workspace_create_directory_confirm_button';

  static const String createWorkspaceDialogKey =
      'workspace_create_workspace_dialog';
  static const String createWorkspaceNameFieldKey =
      'workspace_create_workspace_name_field';
  static const String createWorkspaceCancelButtonKey =
      'workspace_create_workspace_cancel_button';
  static const String createWorkspaceConfirmButtonKey =
      'workspace_create_workspace_confirm_button';

  static const String unmountRootDialogKey = 'workspace_unmount_root_dialog';
  static const String unmountRootCancelButtonKey =
      'workspace_unmount_root_cancel_button';
  static const String unmountRootConfirmButtonKey =
      'workspace_unmount_root_confirm_button';

  // Widget Keys - Workspaces Selector
  static const String workspacesSelectorKey = 'workspace_selector_content';
  static const String workspacesSelectorCloseButtonKey =
      'workspace_selector_close_button';
  static const String workspacesSelectorOpenFolderButtonKey =
      'workspace_selector_open_folder_button';
  static const String workspacesSelectorNewWorkspaceButtonKey =
      'workspace_selector_new_workspace_button';
  static const String workspacesSelectorCloneRepoButtonKey =
      'workspace_selector_clone_repo_button';
  static const String workspacesSelectorExportImportButtonKey =
      'workspace_selector_export_import_button';
  static String workspaceTileKey(String id) => 'workspace_tile_$id';
  static String workspaceActiveBadgeKey(String id) =>
      'workspace_active_badge_$id';
  static String workspaceUnmountButtonKey(String id) =>
      'workspace_unmount_button_$id';

  // Widget Keys - Add Menu
  static const String addMenuButtonKey = 'workspace_add_menu_button';
  static const String addFileMenuActionKey = 'workspace_add_file_button';
  static const String newFolderMenuActionKey = 'workspace_new_folder_button';
  static const String importFilesMenuActionKey =
      'workspace_import_files_button';
  static const String importUrlMenuActionKey = 'workspace_import_url_button';
  static const String mountFolderMenuActionKey =
      'workspace_mount_folder_button';
  static const String cloneRepoMenuActionKey = 'workspace_ssh_clone_button';
  static const String exportImportMenuActionKey =
      'workspace_export_import_button';

  // Semantic Labels & Tooltips
  static const String addMenuTooltip = 'Add to workspace';
  static const String importFilesLabel = 'Import files…';
  static const String openDeviceFolderLabel = 'Open Device Folder…';
  static const String cloneRepoSshLabel = 'Clone Repo / SSH Keys…';
  static const String exportImportWorkspaceLabel = 'Export / Import Workspace…';
  static const String newWorkspaceLabel = 'New Workspace';
  static const String newWorkspaceNameLabel = 'Workspace name';
  static const String newWorkspaceNamePlaceholder = 'e.g. research-notes';
  static const String cloneRepoShortLabel = 'Clone Repo';
  static const String exportImportShortLabel = 'Export / Import (.flmstate)';

  /// Formatted confirmation message for unmounting a project workspace root.
  static String confirmUnmountMessage(String projectName) =>
      'Remove "$projectName" from workspaces? The files on disk will not be deleted.';

  // Layout Metrics
  static const double dialogMaxWidth = 480.0;
  static const double dialogMaxHeight = 560.0;
  static const double inputDialogWidth = 400.0;
  static const double wgetDialogWidth = 420.0;
  static const double subtitleFontSize = 11.0;
  static const double activeBadgeFontSize = 10.0;
  static const double pathSubtitleFontSize = 10.5;
  static const double closeIconSize = 18.0;
  static const double unmountIconSize = 16.0;
  static const double openFolderIconSize = 18.0;
  static const double addMenuIconSize = 16.0;
  static const double addMenuItemIconSize = 16.0;
  static const double addMenuItemGap = 10.0;
  static const double openFolderButtonVerticalPadding = 12.0;
  static const double activeBadgePaddingHorizontal = 6.0;
  static const double activeBadgePaddingVertical = 2.0;
  static const double activeBadgeBorderRadius = 4.0;
  static const double activeBadgeMarginLeft = 6.0;
  static const double activeBadgeBackgroundAlpha = 0.15;
  static const double tileVerticalPadding = 2.0;
}
