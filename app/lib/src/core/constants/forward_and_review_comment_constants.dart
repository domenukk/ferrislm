import 'package:flutter/foundation.dart';

/// Centralized semantic constants, widget keys, layout metrics, and display strings
/// for [ForwardToEditorPanel] and [FileLineCommentSheet].
@immutable
abstract final class ForwardAndReviewCommentConstants {
  // Widget Keys - ForwardToEditorPanel
  static const String forwardPanelKey = 'forward_to_editor_panel';
  static const String forwardShareContentProviderButtonKey =
      'forward_share_content_provider_button';
  static const String forwardCopyFileSourceButtonKey =
      'forward_copy_file_source_button';
  static const String forwardResultNoticeKey = 'forward_result_notice';
  static const String forwardUnavailableNoticeKey =
      'forward_unavailable_notice';
  static String forwardOpenTargetButtonKey(String name) => 'forward_open_$name';
  static String forwardCopyTargetButtonKey(String name) => 'forward_copy_$name';

  // Widget Keys - FileLineCommentSheet
  static const String commentSheetKey = 'file_line_comment_sheet';
  static const String commentCloseButtonKey = 'file_line_comment_close_button';
  static const String commentPrevLineButtonKey =
      'line_comment_prev_line_button';
  static const String commentNextLineButtonKey =
      'line_comment_next_line_button';
  static const String commentInputFieldKey = 'file_line_comment_input';
  static const String commentCancelButtonKey =
      'file_line_comment_cancel_button';
  static const String commentAddToChatButtonKey =
      'file_line_comment_add_to_chat_button';

  // Semantic Labels & Messages - ForwardToEditorPanel
  static String desktopPanelTitle(String name) =>
      'Open "$name" in External Editor or Share';
  static String desktopPanelSubtitle(String path) =>
      'Saved at $path — ready to open in your editor.';
  static String mobileShareTitle(String name) => 'Share & Export "$name"';
  static const String desktopShareTitle = 'Share & Export';
  static String mobilePathLabel(String path) => 'Workspace file: $path';
  static String desktopPathLabel(String path) => 'Host file: $path';
  static const String mobileShareButtonLabel = 'Share / Open in App';
  static const String desktopShareButtonLabel = 'Share with System App';
  static const String copyFileContentButtonLabel = 'Copy File Content';
  static const String openButtonLabel = 'Open';
  static String openInTargetTooltip(String name) => 'Open in $name';
  static const String copyUriTooltip = 'Copy URI';
  static String copiedFileContentSnackBar(String name, int bytes) =>
      'Copied "$name" ($bytes bytes) to clipboard.';
  static String openedShareSheetSnackBar(Uri uri) => 'Opened share sheet';

  // Semantic Labels & Messages - FileLineCommentSheet
  static String commentHeaderTitle(String name) => 'Comment: $name';
  static const String lineNumberLabel = 'Line Number:';
  static String lineIndicatorText(int current, int total) =>
      'L$current / $total';
  static const String previousLineTooltip = 'Previous line';
  static const String nextLineTooltip = 'Next line';
  static const String blankLinePlaceholder = '(blank line)';
  static const String commentInputHint =
      'Ask the agent about this line or give review feedback...';
  static const String cancelButtonLabel = 'Cancel';
  static const String addToChatButtonLabel = 'Add to Chat';
  static String commentAddedSnackBar(String name, int line) =>
      'Added comment on $name:$line to chat';

  // Color Values (semantic accent colors)
  static const int vscodeColorValue = 0xFF38BDF8;
  static const int cursorColorValue = 0xFFA78BFA;
  static const int zedColorValue = 0xFFFBBF24;
  static const int systemDefaultColorValue = 0xFF34D399;
  static const int shareIconColorValue = 0xFF38BDF8;

  // Layout Metrics
  static const double headerIconSize = 18.0;
  static const double actionIconSize = 15.0;
  static const double targetIconSize = 14.0;
  static const double copyIconSize = 16.0;
  static const double lineNavIconSize = 16.0;
  static const double dragHandleWidth = 36.0;
  static const double dragHandleHeight = 4.0;
  static const double dragHandleRadius = 2.0;
  static const double dragHandleMarginBottom = 8.0;
  static const double sheetPaddingHorizontal = 16.0;
  static const double sheetPaddingTop = 10.0;
  static const double sheetPaddingBottom = 16.0;
  static const double headerTitleFontSize = 14.5;
  static const double lineBadgeFontSize = 11.5;
  static const double monospaceCodeFontSize = 11.5;
  static const double inputHintFontSize = 12.5;
  static const double pathFontSize = 11.0;
  static const double buttonGap = 8.0;
  static const double sectionSpacing = 8.0;
  static const double lineNavBadgeRadius = 6.0;
  static const double codeSnippetRadius = 6.0;
  static const double outlineAlpha = 0.0;
  static const double backgroundAlpha = 0.42;
  static const double inputFillAlpha = 0.45;
  static const String selectFileViewOrRunPrompt =
      'Select a file to view or run';
}
