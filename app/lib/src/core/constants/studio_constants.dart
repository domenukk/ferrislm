import 'package:flutter/foundation.dart';

import 'string_constants.dart';

/// Centralized UI keys, semantic labels, formatters, and layout metrics for the Studio suite.
@immutable
abstract final class StudioConstants {
  // --- Widget Keys ---
  static const String floatingPillKey = 'floating_studio_pill';
  static const String floatingPillActionKey = 'floating_studio_pill_action';
  static const String floatingPillErrorBadgeKey =
      'floating_studio_pill_error_badge';
  static const String adaptiveSheetKey = 'adaptive_studio_sheet';
  static const String adaptiveSheetDragHandleKey =
      'adaptive_studio_sheet_drag_handle';
  static const String exitFullScreenPillKey = 'studio_exit_fullscreen_pill';
  static const String studioHeaderSearchToggleKey =
      'studio_workbench_search_toggle';
  static const String studioHeaderSearchFieldKey =
      'studio_workbench_search_field';
  static const String studioHeaderSearchClearKey =
      'studio_workbench_search_clear_button';
  static const String studioReferenceButtonKey = 'studio_reference_button';
  static const String studioFullScreenButtonKey = 'studio_fullscreen_button';
  static const String studioCloseButtonKey = 'studio_close_button';
  static const String studioDiffToggleKey = 'studio_diff_toggle';
  static const String studioBackButtonKey = 'studio_back_button';
  static const String studioArtifactSearchFieldKey =
      'studio_artifacts_search_field';
  static const String studioArtifactSearchClearKey =
      'studio_artifacts_search_clear_button';
  static const String studioNewNoteButtonKey =
      'studio_screen_new_markdown_button';
  static const String studioNewScriptButtonKey =
      'studio_screen_new_python_script_button';
  static const String studioEmptyStateKey = 'studio_empty_state_view';
  static const String studioActivityRefreshSnapshotButtonKey =
      'studio_activity_refresh_snapshot_button';
  static const String studioActivityWorkspaceCwdLabelKey =
      'studio_activity_workspace_cwd_label';
  static const String defaultWorkspaceCwd = '/workspace';
  static const String defaultTerminalSessionId = 'studio_default';
  static const String refreshWorkspaceSnapshotTooltip =
      'Refresh Workspace Snapshot';

  /// Key generator for studio sidebar artifact tiles.
  static String studioArtifactTileKey(String id) => 'studio_artifact_tile_$id';

  /// Key generator for studio artifact action chips.
  static String studioArtifactActionChipKey(String id) =>
      'studio_artifact_chip_$id';

  /// Key generator for studio tab segment buttons.
  static String studioTabSegmentKey(String tabName) =>
      'studio_tab_segment_$tabName';

  /// Key generator for studio version scrubber pills.
  static String studioVersionPillKey(int version) =>
      'studio_version_pill_$version';

  /// Key generator for artifact mini cards.
  static String artifactMiniCardKey(String id) => 'artifact_mini_card_$id';

  /// Key generator for artifact mini card open action buttons.
  static String artifactMiniCardOpenButtonKey(String id) =>
      'artifact_mini_card_open_$id';

  // --- Semantic Labels & Descriptions ---
  static const String pillOpenLabel = 'Open';
  static const String pillActiveLabel = 'Active';
  static const String newNoteLabel = 'New Note';
  static const String newScriptLabel = 'New Script';
  static const String defaultStarterScriptPrefix = 'workspace_script';
  static const String defaultStarterScriptFilename = 'workspace_script.py';
  static const String executionPathUnknownText = 'not probed yet';
  static const String exitFullScreen = 'Exit Full Screen';
  static const String cycleHeightLabel = 'Cycle Studio Sheet Height';
  static const String studioEmptyTitle = StringConstants.studioEmptyTitle;
  static const String studioEmptySubtitle =
      'Select or create an artifact above to inspect rendered previews, source code, and live activity.';
  static const String compactArtifactSearchPlaceholder = 'Filter artifacts...';

  // --- Formatters ---
  static String wordsAndReadTime(int words, int minutes) =>
      '$words words · $minutes min read';
  static String linesSummary(int lines) => '$lines lines';
  static String flashcardsSummary(int count) => '$count flashcards';
  static String rowsSummary(int rows) => '$rows rows';
  static const String vectorSummary = 'Flowchart / SVG';
  static const String webAppSummary = 'Web App';
  static String versionPill(int v) => 'v$v';
  static String versionPillLatest(int v, String suffix) => 'v$v $suffix';
  static String diffActive(int v1, int v2) => 'Diff (v$v1 ↔ v$v2)';

  // --- Layout Metrics ---
  static const double sheetMinChildSize = 0.45;
  static const double sheetExpandedChildSize = 0.92;
  static const double sheetMaxChildSize = 1.0;
  static const List<double> sheetSnapSizes = <double>[0.45, 0.92, 1.0];
  static const double floatingPillMaxWidth = 420.0;
  static const double floatingPillElevation = 4.0;
  static const double floatingPillLightElevation = 1.5;
  static const double floatingPillDarkElevation = 2.0;
  static const double floatingPillShadowAlpha = 0.08;
  static const double floatingPillBorderAlpha = 0.12;
  static const double floatingPillBorderWidth = 1.0;
  static const double floatingPillBadgeHorizontalPad = 6.0;
  static const double floatingPillErrorVerticalPad = 2.0;
  static const double floatingPillActionVerticalPad = 1.0;
  static const double floatingPillActionBgAlpha = 0.14;
  static const double floatingPillErrorIconSize = 11.5;
  static const double floatingPillActionIconSize = 12.0;
  static const double floatingPillBadgeFontSize = 10.0;
  static const double floatingPillErrorGap = 3.0;
  static const double floatingPillActionGap = 2.0;
  static const double diffLineNumberColumnWidth = 36.0;
  static const double diffPrefixColumnWidth = 16.0;
  static const double diffLineNumberFontSize = 11.0;
  static const double diffCodeFontSize = 13.0;
  static const double diffLineVerticalPad = 2.0;
  static const double diffCodeLineHeight = 1.4;
  static const double mutedScrollbarThumbAlpha = 0.32;
  static const double mutedScrollbarThickness = 5.0;
  static const double hairlineThickness = 1.0;
  static const int darkBadgeGreenValue = 0xFF4ADE80;
  static const int darkBadgeBlueValue = 0xFF60A5FA;
  static const int darkBadgePurpleValue = 0xFFD8B4FE;
  static const int darkBadgeOrangeValue = 0xFFFDBA74;
  static const int darkBadgePinkValue = 0xFFF9A8D4;
  static const int darkBadgeGrayValue = 0xFFD1D5DB;
  static const double miniCardMaxWidth = 420.0;
  static const double sidebarWidth = 270.0;
  static const double compactHeaderHeight = 44.0;
  static const double actionButtonSize = 28.0;
  static const double actionIconSize = 16.0;
  static const double dragHandleWidth = 36.0;
  static const double dragHandleHeight = 4.0;
  static const double sheetSnapPeekThreshold = 0.70;
  static const double sheetSnapExpandedThreshold = 0.98;
  static const double compactSearchBreakpoint = 420.0;
}
