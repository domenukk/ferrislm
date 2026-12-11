import 'package:flutter/material.dart';

/// Centralized widget keys, semantic labels, and layout metrics for the Code
/// Review & Diff feature (`DiffView`, `DiffHunkCard`, `DiffFileHeaderBar`,
/// `RecentChangesView`, `ReviewSubmissionBar`, and `showDiffAddCommentDialog`).
abstract final class ReviewConstants {
  // --- Widget Keys ---
  static const Key diffSearchFieldKey = Key('diff_view_search_field');
  static const Key diffSearchClearButtonKey =
      Key('diff_view_search_clear_button');
  static const Key diffFileHeaderKey = Key('diff_view_file_header');
  static const Key diffCommentInputFieldKey = Key('diff_comment_input_field');
  static const Key diffCommentSubmitButtonKey =
      Key('diff_comment_submit_button');
  static const Key recentChangesSearchFieldKey =
      Key('recent_changes_search_field');
  static const Key recentChangesSearchClearButtonKey =
      Key('recent_changes_search_clear_button');
  static const Key reviewSummaryInputFieldKey =
      Key('review_summary_input_field');
  static const Key reviewVerdictDropdownKey = Key('review_verdict_dropdown');
  static const Key reviewSubmitButtonKey = Key('review_submit_button');

  static Key addCommentLineKey(int? lineNumber) =>
      Key('add_comment_line_$lineNumber');

  // --- Compact Search Placeholders ---
  static const String compactRecentChangesSearchHint =
      'Filter recent changes...';
  static const String compactDiffSearchHint = 'Filter diff lines...';

  // --- Layout Breakpoints & Metrics ---
  static const double splitViewBreakpoint = 1024.0;
  static const double compactHeaderAuthorBreakpoint = 380.0;
  static const double compactLineNumberWidth = 22.0;
  static const double commentButtonIconSize = 14.0;
  static const double commentButtonLabelFontSize = 11.0;
  static const double commentButtonLabelGap = 3.0;
  static const double hunkHeaderFillAlpha = 0.45;
  static const double emptySplitLineFillAlpha = 0.2;
  static const double dialogSnippetFillAlpha = 0.35;
  static const double dialogTitleFontSize = 16.0;
  static const int dialogCommentMaxLines = 3;
  static const int dialogSnippetMaxLines = 2;
  static const int hunkHeaderMaxLines = 2;
  static const double obsoleteBannerFillAlpha = 0.6;
  static const double obsoleteBannerBorderAlpha = 0.35;
  static const double obsoleteBannerIconSize = 13.0;
  static const double obsoleteBannerFontSize = 10.5;
  static const double inlineCommentIconSize = 14.0;
  static const double inlineCommentFontSize = 11.0;
  static const double fileHeaderBorderAlpha = 0.4;
  static const double submissionBarBorderAlpha = 0.45;
  static const double diffStatPillBgAlphaDark = 0.3;
  static const double diffStatPillVerticalPadding = 2.0;
  static const double badgeLerpWhiteFactor = 0.45;
  static const double badgeLerpBlackFactor = 0.3;
  static const double badgeBgAlphaDark = 0.22;
  static const double badgeBgAlphaLight = 0.12;
  static const double badgeBorderAlpha = 0.35;
}
