import 'package:flutter/foundation.dart';

/// Centralized widget keys, display strings, formatters, and layout metrics
/// for the compact right-hand chat activity drawer ([ActivityDrawerView]).
@immutable
abstract final class ActivityDrawerConstants {
  // --- Widget Keys ---
  static const String viewKey = 'activity_drawer_view';
  static const String emptyStateKey = 'activity_drawer_empty_state';
  static const String closeButtonKey = 'activity_drawer_close_button';
  static const String overflowMenuKey = 'activity_drawer_overflow_menu';
  static const String openFullViewButtonKey =
      'activity_drawer_open_full_view_button';
  static const String parkedRowKey = 'activity_drawer_parked_row';

  /// Key generator for section headers (`runs`, `tasks`, `subagents`, ...).
  static String sectionKey(String sectionId) =>
      'activity_drawer_section_$sectionId';

  /// Key generator for agent run rows.
  static String runRowKey(String runId) => 'activity_drawer_run_row_$runId';

  /// Key generator for agent run stop buttons.
  static String cancelRunKey(String runId) =>
      'activity_drawer_cancel_run_$runId';

  // --- Section Identifiers ---
  static const String runsSectionId = 'runs';
  static const String parkedSectionId = 'parked';
  static const String tasksSectionId = 'tasks';
  static const String subagentsSectionId = 'subagents';
  static const String timersSectionId = 'timers';
  static const String goalsSectionId = 'goals';

  // --- Labels ---
  static const String title = 'Activity';
  static const String emptyTitle = 'Nothing running';
  static const String emptyHint = 'Agent runs, tasks and timers appear here';
  static const String runsSectionLabel = 'Agent runs';
  static const String parkedSectionLabel = 'Waiting';
  static const String tasksSectionLabel = 'Tasks';
  static const String subagentsSectionLabel = 'Subagents';
  static const String timersSectionLabel = 'Timers';
  static const String goalsSectionLabel = 'Goals';
  static const String parkedTitle = 'Waiting';
  static const String subagentRunTitle = 'Subagent';
  static const String pausedLabel = 'Paused';
  static const String dueLabel = 'due now';
  static const String nextFirePrefix = 'next in ';

  // --- Tooltips & Menu Items ---
  static const String closeTooltip = 'Close';
  static const String moreActionsTooltip = 'More actions';
  static const String openFullViewTooltip = 'Search & run commands';
  static const String stopRunTooltip = 'Stop run';
  static const String unparkTooltip = 'Resume turn';
  static const String stopAllTasksLabel = 'Stop all tasks';
  static const String stopAllSubagentsLabel = 'Stop all subagents';
  static const String clearAllTimersLabel = 'Clear all timers';

  // --- Formatters ---
  static const String separator = ' · ';

  /// Joins non-empty subtitle fragments with a middle-dot separator.
  static String joinParts(Iterable<String?> parts) => parts
      .whereType<String>()
      .map((String p) => p.trim())
      .where((String p) => p.isNotEmpty)
      .join(separator);

  /// `"Step 2/8"`.
  static String stepLabel(int completed, int max) => 'Step $completed/$max';

  /// `"Iteration 2/8"`.
  static String iterationLabel(int iteration, int max) =>
      'Iteration $iteration/$max';

  /// `"142 tok"`.
  static String tokensLabel(int tokens) => '$tokens tok';

  /// `"Waiting for any of 2"`.
  static String parkedSubtitle(String policyLabel, int handleCount) =>
      'Waiting for $policyLabel of $handleCount';

  static const int _secondsPerMinute = 60;
  static const int _secondsPerHour = 3600;
  static const int _secondsPerDay = 86400;

  /// Compact relative fire time: `"due now"`, `"next in 45s"`, `"next in 12m"`,
  /// `"next in 3h"`, `"next in 2d"`.
  static String nextFireLabel(Duration untilFire) {
    final int secs = untilFire.inSeconds;
    if (secs <= 0) return dueLabel;
    final String amount = switch (secs) {
      < _secondsPerMinute => '${secs}s',
      < _secondsPerHour => '${secs ~/ _secondsPerMinute}m',
      < _secondsPerDay => '${secs ~/ _secondsPerHour}h',
      _ => '${secs ~/ _secondsPerDay}d',
    };
    return '$nextFirePrefix$amount';
  }

  // --- Layout Metrics ---
  static const double drawerMaxWidth = 304.0;
  static const double drawerMaxScreenFraction = 0.86;
  static const double rowLeadingSize = 28.0;
  static const double rowLeadingIconSize = 15.0;
  static const double rowActionSize = 36.0;
  static const double rowActionIconSize = 18.0;
  static const double rowLeadingTintAlpha = 0.14;
  static const double rowFillAlpha = 0.45;
  static const double sectionLabelLetterSpacing = 0.8;
  static const double emptyIconCircleSize = 56.0;
  static const double emptyIconSize = 26.0;
  static const double emptyIconTintAlpha = 0.12;
  static const double emptyHintAlpha = 0.8;
}
