import 'package:flutter/foundation.dart';

/// Centralized widget keys, semantic labels, layout metrics, and formatters for the
/// Shortcuts Help, Long Paste Prompt, and Share Intake platform sheets suite.
@immutable
abstract final class ShortcutsHelpConstants {
  // Shortcuts Help Dialog Keys
  static const String shortcutsHelpDialogKey = 'shortcuts_help_dialog';
  static const String shortcutsHelpCloseButtonKey =
      'shortcuts_help_close_button';
  static const String shortcutsHelpScrollbarKey = 'shortcuts_help_scrollbar';
  static String sectionCategoryKey(String category) =>
      'shortcuts_category_$category';
  static String shortcutRowKey(String action) => 'shortcut_row_$action';

  // Long Paste Prompt Dialog Keys
  static const String longPasteDialogKey = 'long_paste_prompt_dialog';
  static const String longPasteCancelButtonKey = 'long_paste_cancel_button';
  static const String longPasteInlineButtonKey = 'long_paste_inline_button';
  static const String longPasteAttachFileButtonKey =
      'long_paste_attach_file_button';

  // Share Intake Sheet Keys
  static const String shareIntakeSheetKey = 'share_intake_sheet';
  static const String shareIntakeCloseButtonKey = 'share_intake_close_button';
  static const String shareIntakeDragHandleKey = 'share_intake_drag_handle';
  static const String shareIntakePayloadPreviewKey =
      'share_intake_payload_preview';
  static String shareActionTileKey(String action) =>
      'share_action_tile_$action';

  // Labels & Formatters
  static const String closeButtonLabel = 'Close';
  static String longPasteDescription(int charCount) =>
      'You are pasting a large block of text ($charCount characters). '
      'Would you like to attach it as a file or paste it inline?';

  // Layout Metrics
  static const double dialogMaxWidth = 460.0;
  static const double dialogPhoneMaxHeightFraction = 0.60;
  static const double dialogDesktopMaxHeightFraction = 0.70;
  static const double sectionSpacing = 6.0;
  static const double keyBadgeVerticalPadding = 2.0;
  static const double sheetDragHandleWidth = 36.0;
  static const double sheetDragHandleHeight = 4.0;
  static const double sheetDragHandleRadius = 2.0;
  static const double sheetDragHandleMarginBottom = 8.0;
  static const double sheetCloseIconSize = 18.0;
  static const double buttonIconSize = 16.0;
}
