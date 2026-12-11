import 'package:flutter/material.dart';

import 'theme_constants.dart';

/// Centralized widget keys, labels, formatters, colors, and layout metrics for
/// [FileHistoryAndInfoPanel] and [FileRevisionDiffSheet].
abstract final class FileHistoryAndDiffConstants {
  // --- Widget Keys ---
  static const Key historyPanelKey = Key('file_history_and_info_panel');
  static const Key metadataSummaryCardKey = Key('file_metadata_summary_card');
  static const Key revisionHistoryListKey = Key('file_revision_history_list');
  static const Key diffSheetKey = Key('file_revision_diff_sheet');
  static const Key diffCloseButtonKey = Key('file_revision_diff_close_button');
  static const Key diffListKey = Key('file_revision_diff_list');
  static const Key diffLineCommentInputKey = Key('diff_line_comment_input');
  static const Key diffCommentAddToChatButtonKey =
      Key('diff_comment_add_to_chat_button');

  static Key revisionCardKey(int version) =>
      Key('file_revision_card_v$version');
  static Key revisionJjLineageKey(int version) =>
      Key('file_revision_jj_lineage_v$version');
  static Key revisionDiffButtonKey(int version) =>
      Key('file_revision_diff_button_v$version');
  static Key restoreRevisionButtonKey(int version) =>
      Key('restore_revision_button_v$version');
  static Key diffLineRowKey(int index) => Key('diff_line_row_$index');
  static Key diffLineCommentButtonKey(int index) =>
      Key('diff_line_comment_button_$index');

  // --- Semantic Labels & Messages ---
  static const String aiModifiedLabel = 'AI Modified';
  static const String fileSizeLabel = 'File Size';
  static const String lastEditLabel = 'Last Edit';
  static const String createdTimeLabel = 'Created Time';
  static const String revisionsAndHashLabel = 'Revisions & Hash';
  static const String relativeAgeJustNow = 'just now';
  static const String relativeAgeAgoSuffix = 'ago';

  // --- Formatted Strings ---
  static String revisionHistoryTitle(int count) => 'Revision History ($count)';
  static String latestBadgeLabel(int version) => 'Latest: v$version';
  static String currentBadgeLabel(int version) => 'v$version · CURRENT';
  static String versionBadgeLabel(int version) => 'v$version';
  static String fileInfoCompactTitle(String name) => 'File Info ($name)';
  static String fileInfoFullTitle(String name) =>
      'File Info & Provenance ($name)';
  static const String diffButtonLabel = 'Diff';
  static const String restoreButtonLabel = 'Restore';
  static String jjLineageText(String change, String commit, String op) =>
      'jj change:$change · commit:$commit · op:$op';
  static String revisionsCountLabel(int count, int version) =>
      '$count ${count == 1 ? "revision" : "revisions"} (v$version)';
  static String diffSheetSubtitle(
    int version,
    String author,
    int latestVersion,
    int additions,
    int deletions,
  ) =>
      'v$version ($author) vs Current v$latestVersion · +$additions/-$deletions';
  static String revisionSizeSummary(
    String size,
    int added,
    int removed,
  ) =>
      '$size · +$added/-$removed';

  // --- Colors ---
  static const Color aiAuthorColor = ThemeConstants.rustAccentGlow;
  static const Color pythonAuthorColor = Color(0xFF38BDF8);
  static const Color userAuthorColor = Color(0xFF34D399);
  static const Color additionPrefixColor = Color(0xFF22C55E);
  static const Color deletionPrefixColor = Color(0xFFEF4444);
  static const Color darkAdditionBg = Color(0xFF133820);
  static const Color lightAdditionBg = Color(0xFFDCFCE7);
  static const Color darkDeletionBg = Color(0xFF3F1515);
  static const Color lightDeletionBg = Color(0xFFFEE2E2);

  // --- Layout Metrics ---
  static const int bytesPerKilobyte = 1024;
  static const double compactHeaderBreakpoint = 240.0;
  static const double gridFourColumnBreakpoint = 680.0;
  static const double statTileGap = 8.0;
  static const double statTileRunSpacing = 6.0;
  static const double diffSheetHeightFraction = 0.82;
  static const double dragHandleWidth = 36.0;
  static const double dragHandleHeight = 4.0;
  static const double dragHandleRadius = 2.0;
  static const double headerIconSize = 18.0;
  static const double actionIconSize = 13.0;
  static const double metaStatIconSize = 12.0;
  static const double closeIconSize = 18.0;
  static const double statLabelFontSize = 10.0;
  static const double statValueFontSize = 11.0;
  static const double statSubValueFontSize = 9.8;
  static const double jjLineageFontSize = 9.8;
  static const double badgeFontSize = 10.0;
  static const double buttonFontSize = 10.5;
  static const double diffLineCodeFontSize = 11.5;
  static const double lineNumberFontSize = 10.5;
  static const double lineNumberWidth = 28.0;
  static const double signPrefixWidth = 14.0;
  static const double cardSummaryAlpha = 0.32;
  static const double cardBorderAlpha = 0.5;
  static const double tileBorderAlpha = 0.35;
  static const double tileBgAlpha = 0.8;
  static const double dragHandleAlpha = 0.4;
  static const double diffAdditionAlphaDark = 0.55;
  static const double diffAdditionAlphaLight = 0.7;
  static const double diffDeletionAlphaDark = 0.55;
  static const double diffDeletionAlphaLight = 0.7;
}
