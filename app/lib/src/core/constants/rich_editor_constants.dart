import 'package:flutter/material.dart';

import 'theme_constants.dart';

/// Centralized widget keys, labels, formatters, colors, and metrics for
/// [FlmRichCodeEditor] and code editor toolbars.
abstract final class RichEditorConstants {
  // --- Widget Keys ---
  static const Key editorKey = Key('flm_rich_code_editor');
  static const Key editorFieldKey = Key('file_inline_editor_field');
  static const Key toolbarKey = Key('editor_quick_action_toolbar');
  static const Key dirtyStatusBadgeKey = Key('editor_dirty_status_badge');
  static const Key insertTabButtonKey = Key('editor_insert_tab_button');
  static const Key outdentButtonKey = Key('editor_outdent_button');
  static const Key toggleCommentButtonKey = Key('editor_toggle_comment_button');
  static const Key formatButtonKey = Key('editor_format_button');
  static const Key completionTriggerButtonKey =
      Key('editor_completion_trigger_button');
  static const Key undoButtonKey = Key('editor_undo_button');
  static const Key redoButtonKey = Key('editor_redo_button');
  static const Key findReplaceToggleKey = Key('editor_find_replace_toggle');
  static const Key moreToolsMenuKey = Key('editor_more_tools_menu');
  static const Key wordWrapToggleKey = Key('editor_word_wrap_toggle');
  static const Key findReplaceBarKey = Key('editor_find_replace_bar');
  static const Key findInputKey = Key('editor_find_input');
  static const Key replaceInputKey = Key('editor_replace_input');
  static const Key findPrevButtonKey = Key('editor_find_prev_button');
  static const Key findNextButtonKey = Key('editor_find_next_button');
  static const Key findMatchCountKey = Key('editor_find_match_count');
  static const Key replaceAllButtonKey = Key('editor_replace_all_button');
  static const Key lineNumberGutterKey = Key('editor_line_number_gutter');
  static const Key horizontalScrollViewKey =
      Key('editor_horizontal_scroll_view');
  static const Key cursorPositionLabelKey = Key('editor_cursor_position_label');
  static const Key languageProfileBadgeKey =
      Key('editor_language_profile_badge');
  static const Key revertButtonKey = Key('editor_revert_button');
  static const Key saveAndRunButtonKey = Key('editor_save_and_run_button');
  static const Key saveButtonKey = Key('file_inline_editor_save_button');
  static const Key vimModeBadgeKey = Key('flm_editor_vim_mode_badge');
  static const Key completionPopupKey = Key('editor_completion_popup');
  static const Key touchBarKey = Key('editor_touch_accessory_bar');
  static const Key touchBarGhostPillKey = Key('editor_touch_bar_ghost_pill');

  static Key completionRowKey(int index) => Key('editor_completion_row_$index');

  static Key touchBarActionKey(String id) => Key('editor_touch_key_$id');

  // --- Semantic Strings & Labels ---
  static const String findHint = 'Find…';
  static const String replaceHint = 'Replace with…';
  static const String replaceAllLabel = 'Replace All';
  static const String revertLabel = 'Revert';
  static const String saveAndRunLabel = 'Save & Run';
  static const String saveLabel = 'Save';
  static const String indentTooltip = 'Indent (Tab)';
  static const String outdentTooltip = 'Outdent (Shift+Tab)';
  static const String formatTooltip = 'Format document (Shift+Alt+F)';
  static const String completionTooltip = 'Code completions (Ctrl+Space)';
  static const String undoTooltip = 'Undo (Ctrl+Z)';
  static const String redoTooltip = 'Redo (Ctrl+Shift+Z)';
  static const String findReplaceTooltip = 'Find & replace (Ctrl+F)';
  static const String moreToolsTooltip = 'Editor tools';
  static const String undoMenuLabel = 'Undo';
  static const String undoShortcutBadge = '⌃Z';
  static const String redoMenuLabel = 'Redo';
  static const String redoShortcutBadge = '⌃⇧Z';
  static const String findReplaceMenuLabel = 'Find & replace';
  static const String findReplaceShortcutBadge = '⌃F';
  static const String formatMenuLabel = 'Format code';
  static const String formatShortcutBadge = '⇧⌥F';
  static const String completionMenuLabel = 'Code hints';
  static const String completionShortcutBadge = '⌃Space';
  static const String toggleCommentShortcutBadge = '⌃/';
  static const String indentMenuLabel = 'Indent';
  static const String indentShortcutBadge = 'Tab';
  static const String outdentMenuLabel = 'Outdent';
  static const String outdentShortcutBadge = '⇧Tab';
  static const String wordWrapMenuLabel = 'Word wrap';
  static const String wordWrapOnBadge = 'On';
  static const String wordWrapOffBadge = 'Off';
  static const String findPrevTooltip = 'Previous match';
  static const String findNextTooltip = 'Next match';
  static const String wordWrapOnTooltip = 'Word wrap: on';
  static const String wordWrapOffTooltip = 'Word wrap: off';
  static const String formattedDocumentMessage = 'Formatted document';
  static const String alreadyFormattedMessage = 'Already formatted';
  static const String symbolInFileDetail = 'Symbol in file';
  static const String completionAcceptCue = '→';
  static const String touchGhostPrefix = '⇥';
  static const String touchTabLabel = 'Tab';
  static const String touchMoveLeftTooltip = 'Move cursor left';
  static const String touchMoveRightTooltip = 'Move cursor right';
  static const String jsonFormatErrorPrefix = 'Invalid JSON: ';
  static const String compactStatusSeparator = ' · ';
  static const String dirtyDotPrefix = '● ';

  // --- Formatted Strings ---
  static String toggleCommentTooltip(String prefix) =>
      'Toggle $prefix comment (Ctrl+/)';

  static String toggleCommentMenuLabel(String prefix) =>
      'Toggle $prefix comment';

  static String matchCountLabel(int count, {int? activeOneBased}) {
    if (activeOneBased != null && count > 0) {
      return '$activeOneBased/$count matches';
    }
    return '$count matches';
  }

  static String savedLabel(int version) => 'Saved (v$version)';

  static String unsavedLabel(String delta) => 'Unsaved ($delta)';

  static String compactSavedLabel(int version) => 'v$version';

  static String compactUnsavedLabel(String delta) => '$dirtyDotPrefix$delta';

  static String statsLabel(int lines, int bytes) => '${lines}L · $bytes B';

  static String profileBadgeLabel(String badge, int spaces) =>
      '$badge · ${spaces}sp';

  static String vimBadgeLabel(String mode, String leader) =>
      '$mode · Leader $leader';

  // --- Colors ---
  static const Color savedColor = Color(0xFF34D399);
  static const Color lightSavedColor = Color(0xFF047857);
  static const Color unsavedColor = ThemeConstants.rustAccentGlow;
  static const Color darkCanvasBg = Color(0xFF140806);
  static const Color lightCanvasBg = Color(0xFFF8FAFC);
  static const Color darkToolbarBg = Color(0xFF1B0B08);
  static const Color lightToolbarBg = Color(0xFFF1F3F7);
  static const Color darkBorderColor = Color(0xFF4A2018);
  static const Color lightBorderColor = Color(0xFFD6DAE1);
  static const Color darkCursorColor = Color(0xFFFF9D76);
  static const Color darkEditorText = Color(0xFFF3E7E3);
  static const Color lightEditorText = Color(0xFF1E293B);
  static const Color darkGutterActiveText = Color(0xFFFF9D76);
  static const Color darkGutterInactiveText = Color(0xFF8C6D64);
  static const Color lightGutterInactiveText = Color(0xFF64748B);
  static const Color darkFindMatchBg = Color(0x52F59E0B);
  static const Color lightFindMatchBg = Color(0x4DF59E0B);
  static const Color darkActiveFindMatchBg = Color(0x94F59E0B);
  static const Color lightActiveFindMatchBg = Color(0x88F59E0B);
  static const Color completionKeywordAccent = Color(0xFFF26333);
  static const Color completionSnippetAccent = Color(0xFF10B981);
  static const Color completionSymbolAccent = Color(0xFF38BDF8);
  static const Color completionBuiltinAccent = Color(0xFFF59E0B);
  static const Color completionTagAccent = Color(0xFFA78BFA);
  static const Color completionMarkdownAccent = Color(0xFFEC4899);

  // --- Highlight Alphas ---
  static const double darkBracketMatchAlpha = 0.28;
  static const double lightBracketMatchAlpha = 0.18;
  static const double completionKindFillAlpha = 0.14;
  static const double completionSelectedRowAlpha = 0.14;
  static const double touchGhostPillAlpha = 0.18;
  static const double touchKeyFillAlpha = 0.65;
  static const double disabledToolIconAlpha = 0.34;
  static const double disabledFooterButtonAlpha = 0.38;
  static const double menuShortcutBadgeAlpha = 0.78;

  // --- Dimensions & Metrics ---
  static const double editorFontSize = 12.5;
  static const double editorLineHeight = 1.48;
  static const double statusFontSize = 10.5;
  static const double gutterFontSize = 11.5;
  static const double gutterLineHeight = 18.5;
  static const double findInputWidth = 125.0;
  static const double findInputHeight = 32.0;
  static const double horizontalCodeWidth = 1200.0;
  static const double editorToolbarHeight = 38.0;
  static const double compactEditorToolbarBreakpoint = 580.0;
  static const double toolbarMinStatusWidth = 52.0;
  static const double toolbarHorizontalPadding = 12.0;
  static const double footerBarHeight = 36.0;
  static const double footerButtonHeight = 34.0;
  static const double footerCompactButtonExtent = 34.0;
  static const double footerActionIconSize = 16.0;
  static const double footerButtonFontSize = 12.0;
  static const double footerSaveCompactHorizontalPadding = 10.0;
  static const double footerSaveWideHorizontalPadding = 12.0;
  static const double footerTonalAlpha = 0.14;
  static const double footerTopGap = 2.0;
  static const double toolButtonSize = 34.0;
  static const double toolButtonMaxSize = 34.0;
  static const double toolButtonIconSize = 16.0;
  static const double toolButtonGap = 2.0;
  static const double touchToolButtonWidth = 40.0;
  static const double touchCompactToolButtonWidth = 38.0;
  static const double touchCompactToolWidthBreakpoint = 370.0;
  static const double touchToolButtonHeight = 38.0;
  static const double touchToolButtonIconSize = 17.0;
  static const double touchToolButtonGap = 2.0;
  static const double touchCompactToolButtonGap = 1.0;
  static const double moreToolsMenuItemHeight = 44.0;
  static const double moreToolsMenuIconSize = 16.0;
  static const double moreToolsMenuCheckIconSize = 15.0;
  static const double moreToolsMenuLabelFontSize = 13.5;
  static const double moreToolsMenuBadgeFontSize = 11.5;
  static const double moreToolsMenuMinWidth = 224.0;
  static const double moreToolsMenuElevation = 4.0;
  static const double narrowFooterBreakpoint = 480.0;
  static const double findReplaceBorderAlpha = 0.45;
  static const double gutterBasePadding = 14.0;
  static const double gutterCharWidth = 8.5;
  static const double touchBarHeight = 36.0;
  static const double touchKeyHeight = 30.0;
  static const double touchKeyMinWidth = 34.0;
  static const double touchKeyHorizontalPadding = 8.0;
  static const double touchBarSpacing = 4.0;
  static const double touchKeyFontSize = 12.0;
  static const double touchKeyIconSize = 14.0;
  static const double completionRowHeight = 34.0;
  static const double completionKindIconSize = 14.0;
  static const double completionPopupMaxWidth = 400.0;
  static const double completionPopupWideBreakpoint = 520.0;
  static const double completionSwipeMinDx = 32.0;
  static const double completionSwipeMinVelocity = 280.0;
  static const double completionSwipeMaxVisualOffset = 24.0;
  static const double imeHeightThresholdTwoRows = 180.0;
  static const double imeHeightThresholdThreeRows = 260.0;
  static const double imeHeightThresholdFourRows = 360.0;
  static const double minEditorCanvasHeightWithPopup = 76.0;
  static const double editorCanvasHorizontalPadding = 10.0;
  static const double editorCanvasVerticalPadding = 8.0;
  static const double editorCursorWidth = 2.0;

  // --- Completion & Formatter Limits ---
  static const int completionMinRows = 1;
  static const int completionMaxRows = 4;
  static const int completionAutoTriggerMinChars = 2;
  static const int completionMinSymbolLength = 3;
  static const int completionMaxItems = 24;
  static const int formatterCollapseBlankThreshold = 3;
  static const int formatterMaxIndentDepth = 64;
  static const int markdownHardBreakSpaces = 2;
  static const String jsonIndentUnit = '  ';
}
