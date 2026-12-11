import 'package:flutter/foundation.dart';

/// Centralized semantic constants, widget keys, layout metrics, and display strings
/// for [ProjectArtifactsGallery] and [ExecutionConsole].
@immutable
abstract final class ArtifactsAndConsoleConstants {
  // Widget Keys - ProjectArtifactsGallery
  static const String artifactsGalleryKey = 'project_artifacts_gallery';
  static const String artifactsSearchFieldKey =
      'project_artifacts_search_field';
  static const String artifactsSearchClearButtonKey =
      'project_artifacts_search_clear_button';
  static const String artifactsEmptyStateKey = 'artifacts_empty_state';
  static String artifactsFilterChipKey(String filterName) =>
      'artifacts_filter_$filterName';
  static String artifactCardKey(String id) => 'artifact_card_$id';
  static String artifactInsertRefButtonKey(String id) =>
      'artifact_insert_ref_$id';

  // Widget Keys - ExecutionConsole
  static const String consolePanelKey = 'script_execution_console_panel';
  static const String consoleCommandLineKey = 'console_command_line';
  static const String consoleStatusBadgeKey = 'console_status_badge';
  static const String consoleStatusIconKey = 'console_status_icon';
  static const String consoleAttachToChatButtonKey =
      'console_attach_to_chat_button';
  static const String consoleRerunButtonKey = 'console_rerun_button';
  static const String consoleStopButtonKey = 'console_stop_button';
  static const String consoleTerminalNoticeKey = 'console_terminal_notice';
  static const String consoleWaitingOutputKey = 'console_waiting_output';

  // Semantic Labels & Messages - ProjectArtifactsGallery
  static const String emptyCategoryMessage = 'No artifacts in this category';
  static String artifactMetaText(String kind, int version, int tokens) =>
      '$kind · v$version · $tokens tokens';
  static String insertedReferenceSnackBar(String title) =>
      'Inserted reference to "$title" into composer';

  // Semantic Labels & Messages - ExecutionConsole
  static const String attachFullButtonLabel = 'Attach Script + Output to Chat';
  static const String attachCompactButtonLabel = 'Attach to Chat';
  static const String attachTooltip = 'Attach Script + Output to Chat';
  static const String rerunButtonLabel = 'Re-run';
  static const String stopButtonLabel = 'Stop';
  static const String waitingForOutput = 'Waiting for output…';
  static const String statusRunning = 'RUNNING';
  static const String statusDenied = 'DENIED';
  static const String statusUnavailable = 'UNAVAILABLE';
  static const String statusStreamError = 'STREAM ERROR';
  static const String statusTerminated = 'TERMINATED';
  static String statusExit(int code, BigInt durationMs) =>
      'EXIT $code · $durationMs ms';
  static String deniedByPolicyNotice(String reason) =>
      'Denied by policy: $reason';
  static String runnerUnavailableNotice(String runner, String reason) =>
      '$runner is unavailable: $reason';
  static String runFailedNotice(String message) => 'Run failed: $message';
  static const String streamEndedEarlyNotice =
      'The runner closed the stream without reporting an exit status.';
  static const String commandLinePrefix = '\$ ';

  // Color Values (Authentic Dark Terminal / Console Palette)
  static const int panelBackgroundValue = 0xFF0D1117;
  static const int panelBorderColorValue = 0xFF21262D;
  static const int dividerColorValue = 0xFF161B22;
  static const int commandColorValue = 0xFF58A6FF;
  static const int successBadgeValue = 0xFF238636;
  static const int failureBadgeValue = 0xFFDA3633;
  static const int neutralBadgeValue = 0xFF30363D;
  static const int successIconColorValue = 0xFF3FB950;
  static const int failureIconColorValue = 0xFFF85149;
  static const int warningIconColorValue = 0xFFD29922;
  static const int stdoutColorValue = 0xFFE6EDF3;
  static const int stderrColorValue = 0xFFF85149;
  static const int returnValueColorValue = 0xFF3FB950;

  // Layout Metrics - ProjectArtifactsGallery
  static const double gridMaxCrossAxisExtent = 320.0;
  static const double gridMainAxisExtent = 208.0;
  static const double desktopThumbnailHeight = 72.0;
  static const double mobileThumbnailWidth = 72.0;
  static const double emptyIconSize = 48.0;
  static const double mobileKindIconSize = 26.0;
  static const double desktopKindIconSize = 32.0;
  static const double actionIconSize = 14.0;
  static const double mobileButtonMinHeight = 26.0;
  static const double desktopButtonMinHeight = 28.0;
  static const double metaFontSize = 11.0;
  static const double actionFontSize = 11.0;
  static const double thumbnailBgAlpha = 0.5;
  static const double thumbnailIconAlpha = 0.8;
  static const double previewSnippetAlpha = 0.8;

  // Layout Metrics - ExecutionConsole
  static const double consoleActionIconSize = 15.0;
  static const double consoleStatusIconSize = 16.0;
  static const double consoleProgressSpinnerSize = 16.0;
  static const double consoleProgressStrokeWidth = 2.0;
  static const double monoFontSize = 12.0;
  static const double badgeFontSize = 11.0;
  static const double lineHeight = 1.45;
  static const double compactBreakpoint = 420.0;
  static const double statusBadgePaddingHorizontal = 8.0;
  static const double statusBadgePaddingVertical = 2.0;
  static const double statusBadgeAlpha = 0.65;
  static const double dividerHeight = 18.0;
}
