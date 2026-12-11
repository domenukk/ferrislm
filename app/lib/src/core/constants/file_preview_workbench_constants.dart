import 'package:flutter/material.dart';

/// Centralized keys, labels, formatters, and metrics for [FilePreviewWorkbench]
/// and [WorkbenchToolbar].
abstract final class FilePreviewWorkbenchConstants {
  // --- Widget Keys ---
  static const Key backButtonKey = Key('mobile_file_preview_back_button');
  static const Key modeSelectorKey = Key('file_preview_mode_selector');
  static const Key markdownToggleKey = Key('markdown_preview_toggle');
  static const Key toggleRenderedKey = Key('file_preview_toggle_rendered');
  static const Key toggleSourceKey = Key('file_preview_toggle_source');
  static const Key runScriptButtonKey = Key('file_run_script_button');
  static const Key livePreviewButtonKey = Key('file_live_preview_button');
  static const Key addToChatButtonKey = Key('file_add_to_chat_button');
  static const Key toggleTerminalButtonKey =
      Key('file_preview_toggle_terminal_button');
  static const Key moreActionsButtonKey = Key('file_more_actions_button');
  static const Key addLineCommentActionKey =
      Key('file_preview_add_line_comment_button');
  static const Key scheduleScriptActionKey = Key('file_schedule_script_button');
  static const Key openStudioActionKey = Key('file_open_studio_button');
  static const Key forwardEditorActionKey = Key('file_forward_editor_button');
  static const Key inlineImageScrollKey =
      Key('file_preview_inline_image_scroll');
  static const Key htmlWebViewKey = Key('file_preview_html_webview');
  static const Key markdownRenderedKey = Key('file_preview_markdown_rendered');
  static const Key previewUnavailableKey = Key('file_preview_unavailable');
  static const Key loadPreviewButtonKey = Key('file_load_preview_button');
  static const Key highlightedCodeKey = Key('file_preview_highlighted_code');
  static const Key truncatedNoticeKey = Key('file_preview_truncated_notice');
  static const Key notRunnableNoticeKey = Key('script_not_runnable_notice');
  static const Key noRootNoticeKey = Key('script_no_root_notice');
  static const Key runnerCapsErrorKey = Key('script_runner_caps_error');
  static const Key runnerUnavailableNoticeKey =
      Key('script_runner_unavailable_notice');
  static const Key runnerPickerKey = Key('script_runner_picker');
  static const Key runnerUnavailableHintKey =
      Key('script_runner_unavailable_hint');
  static const Key consoleIdleKey = Key('script_console_idle');
  static const Key consoleRunButtonKey = Key('script_console_run_button');

  static Key modeTabKey(String wireName) =>
      Key('file_preview_mode_tab_$wireName');

  // --- Semantic Strings & Labels ---
  static const String runButtonLabel = 'Run';
  static const String livePreviewTooltip = 'Live Preview in Studio';
  static const String addToChatLabel = 'Add to chat';
  static const String moreActionsTooltip = 'More actions';
  static const String backToFilesLabel = 'Files';
  static const String sourceToggleLabel = 'Source';
  static const String renderedToggleLabel = 'Rendered';
  static const String webViewToggleLabel = 'WebView';
  static const String commentOnLineLabel = 'Comment on a line…';
  static const String scheduleScriptLabel = 'Automate with agent';
  static const String openStudioLabel = 'Open in Studio';
  static const String forwardEditorLabel = 'Open with…';
  static const String loadPreviewButtonLabel = 'Load preview';
  static const String runScriptButtonLabel = 'Run Script';
  static const String runnerLabel = 'Runner';
  static const String viewTasksActionLabel = 'View tasks';
  static const String defaultNoPreviewText = 'No preview available.';
  static const String truncatedNoticeText =
      'Preview truncated at the read cap; open the file in an editor to see the rest.';
  static const String noActiveRootNotice =
      'No workspace root is active; scripts run relative to a root.';

  // --- Formatted Strings ---
  static String readyToRunMessage(String path, String runnerLabel) =>
      'Ready to run $path with $runnerLabel.';

  static String scheduledSuccessMessage(String label, String taskId) =>
      'Scheduled "$label" ($taskId)';

  static String schedulingFailedMessage(Object error) =>
      'Scheduling failed: $error';

  static String saveFailedMessage(String message) => 'Save failed: $message';

  static String runnerCapsErrorMessage(Object error) =>
      'Could not detect script runners: $error';

  // --- Colors ---
  static const Color runAccentColor = Color(0xFF34D399);
  static const Color runTintColor = Color(0x2410B981);
  static const Color runBorderColor = Color(0x5510B981);
  static const Color scriptIconColor = Color(0xFF38BDF8);
  static const Color docIconColor = Color(0xFFA78BFA);

  // --- Dimensions & Metrics ---
  static const double singleRowToolbarMinWidth = 420.0;
  static const double expandedRunButtonMinWidth = 560.0;
  static const double workbenchHorizontalPadding = 12.0;
  static const double workbenchCompactHorizontalPadding = 6.0;
  static const double workbenchTopPadding = 4.0;
  static const double workbenchBottomPadding = 4.0;
  static const double toolbarHorizontalPadding = 6.0;
  static const double toolbarVerticalPadding = 3.0;
  static const double toolbarRowGap = 3.0;
  static const double toolbarContentGap = 4.0;
  static const double toolbarActionGap = 2.0;
  static const double toolbarSectionGap = 6.0;
  static const double buttonHeight = 28.0;
  static const double compactButtonExtent = 28.0;
  static const double labelFontSize = 11.5;
  static const double identityIconSize = 14.5;
  static const double identityFontSize = 12.5;
  static const double actionIconSize = 15.0;
  static const double runIconSize = 14.0;
  static const double runFontSize = 12.0;
  static const double runHorizontalPadding = 9.0;
  static const double moreIconSize = 17.0;
  static const double moreMenuIconSize = 16.0;
  static const double moreMenuFontSize = 13.0;
  static const double modeTabHorizontalPadding = 7.0;
  static const double modeTabCompactHorizontalPadding = 6.0;
  static const double modeTabVerticalPadding = 4.0;
  static const double modeTabGap = 2.0;
  static const double modeTabSelectedAlpha = 0.14;
  static const double runTonalAlpha = 0.14;
  static const double nameMaxWidth = 180.0;
  static const double compactNameMaxWidth = 104.0;
  static const double webViewHeight = 520.0;
  static const double moreMenuItemHeight = 38.0;
  static const double lineNumberGutterWidth = 28.0;
  static const double toolbarBorderAlpha = 0.4;
  static const double markdownSurfaceAlpha = 0.24;
  static const double consoleNoticeAlpha = 0.35;
}
