import 'package:flutter/foundation.dart';

/// Centralized semantic constants, widget keys, layout metrics, and display strings
/// for [WorkspaceSortAndFilterBar] and [WorkspaceFileItemTile].
@immutable
abstract final class WorkspaceFileListConstants {
  // Widget Keys
  static const String sortFieldSelectorKey = 'workspace_sort_field_selector';
  static const String sortDirectionButtonKey =
      'workspace_sort_direction_button';
  static String categoryFilterChipKey(String name) =>
      'workspace_category_chip_$name';
  static String sortFieldChipKey(String name) => 'workspace_sort_chip_$name';
  static String fileEntryKey(String path) => 'workspace_file_entry_$path';
  static String fileHistoryBadgeKey(String path) => 'file_history_badge_$path';
  static String runScriptButtonKey(String path) =>
      'workspace_run_script_button_$path';
  static String fileMenuButtonKey(String path) =>
      'workspace_file_menu_button_$path';
  static String menuItemKey(String action) => 'workspace_menu_item_$action';
  static const String menuItemAddToChatKey = 'workspace_menu_item_add_to_chat';
  static const String menuItemHistoryInfoKey =
      'workspace_menu_item_history_info';
  static const String menuItemRunScriptKey = 'workspace_menu_item_run_script';
  static const String menuItemAutomateWithAgentKey =
      'workspace_menu_item_automate_with_agent';
  static const String menuItemForwardEditorKey =
      'workspace_menu_item_forward_editor';
  static const String menuItemOpenStudioKey = 'workspace_menu_item_open_studio';
  static const String menuItemTogglePinKey = 'workspace_menu_item_toggle_pin';
  static const String menuItemDeleteKey = 'workspace_menu_item_delete';

  // Menu Action Identifiers
  static const String actionAddToChat = 'add_to_chat';
  static const String actionHistoryInfo = 'history_info';
  static const String actionRunScript = 'run_script';
  static const String actionForwardEditor = 'forward_editor';
  static const String actionOpenStudio = 'open_studio';
  static const String actionTogglePin = 'toggle_pin';
  static const String actionDelete = 'delete';

  // Semantic Labels & Messages
  static const String sortAscendingLabel = 'Ascending';
  static const String sortDescendingLabel = 'Descending';
  static const String sortAscendingTooltip = 'Sort ascending';
  static const String sortDescendingTooltip = 'Sort descending';
  static const String addToChatLabel = 'Add to chat';
  static const String historyInfoLabel = 'File Info & History';
  static const String runScriptInSandboxLabel = 'Run script';
  static const String automateWithAgentLabel = 'Automate with agent';
  static const String forwardToEditorLabel = 'Open in external editor';
  static const String pinToContextLabel = 'Pin to Context';
  static const String unpinLabel = 'Unpin';
  static const String aiBadgeLabel = 'AI';
  static const String directoryTypeLabel = 'Directory';
  static String runScriptTooltip(String name) => 'Run Script ($name)';
  static String directorySubtitle(String createdTime) => createdTime;
  static String fileRevisionBadgeText(int version, [int? count]) => 'v$version';
  static String linesCountText(int count) => '${count}L';

  // Color Values
  static const int scriptColorValue = 0xFF38BDF8;
  static const int docColorValue = 0xFFA78BFA;
  static const int dataColorValue = 0xFFFBBF24;
  static const int runnableIconColorValue = 0xFF34D399;
  static const int pinnedBadgeColorValue = 0xFF38BDF8;
  static const int deleteActionColorValue = 0xFFEF4444;

  // Layout Metrics
  static const double sortDirectionIconSize = 11.0;
  static const double sortDirectionFontSize = 9.5;
  static const double sortChipFontSize = 10.0;
  static const double categoryChipFontSize = 10.5;
  static const double leadingIconSize = 18.0;
  static const double fileTitleFontSize = 13.0;
  static const double revisionBadgeFontSize = 9.5;
  static const double fileSubtitleFontSize = 10.5;
  static const double fileDetailFontSize = 9.8;
  static const double actionIconSize = 16.0;
  static const double menuHistoryIconSize = 15.0;
  static const double buttonTouchMinSize = 36.0;
  static const double horizontalTitleGap = 8.0;
  static const double minLeadingWidth = 18.0;
  static const double badgeBorderRadius = 4.0;
  static const double chipBorderRadius = 5.0;
  static const double contentPaddingHorizontal = 10.0;
  static const double mobileVerticalPadding = 2.5;
  static const double desktopVerticalPadding = 1.0;
  static const double badgePaddingHorizontal = 4.5;
  static const double badgePaddingVertical = 1.0;
  static const double sortDirectionPaddingHorizontal = 5.0;
  static const double sortDirectionPaddingVertical = 2.0;
  static const double sortChipPaddingHorizontal = 5.5;
  static const double sortChipPaddingVertical = 2.0;
  static const double subtleAlpha = 0.35;
  static const double borderAlpha = 0.4;
  static const double selectedAlpha = 0.6;
  static const double selectedBorderAlpha = 0.55;
  static const double detailAlpha = 0.85;
}
