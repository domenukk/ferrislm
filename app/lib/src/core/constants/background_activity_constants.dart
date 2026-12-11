import 'package:flutter/material.dart';

import 'string_constants.dart';
import 'tool_action_constants.dart';

/// Centralized UI keys, semantic labels, formatters, and layout metrics
/// for the Background Activity & Multi-Agent Swarm Supervisor Panel.
@immutable
abstract final class BackgroundActivityConstants {
  // --- Widget Keys ---
  static const String drawerKey = 'background_activity_drawer';
  static const String quickLaunchBarKey =
      'background_activity_quick_launch_bar';
  static const String taskInputFieldKey = 'background_panel_task_input';
  static const String runTaskButtonKey = 'background_panel_run_task_button';
  static const String searchFieldKey = 'background_activity_search_field';
  static const String searchClearButtonKey =
      'background_activity_search_clear_button';
  static const String cancelAllTasksButtonKey = 'cancel_all_tasks_button';
  static const String cancelAllSubagentsButtonKey =
      'cancel_all_subagents_button';
  static const String unregisterAllTimersButtonKey =
      'unregister_all_timers_button';
  static const String parkedTurnCardKey = 'parked_turn_card';
  static const String cancelParkedButtonKey = 'cancel_handle_parked';

  /// Key generator for background task rows.
  static String taskRowKey(String taskId) => 'task_row_$taskId';

  /// Key generator for item cancel / stop / unregister buttons.
  static String cancelHandleKey(String handleId) => 'cancel_handle_$handleId';

  /// Key generator for subagent rows.
  static String subagentRowKey(String runId) => 'subagent_row_$runId';

  /// Key generator for scheduled timer rows.
  static String timerRowKey(String timerId) => 'timer_row_$timerId';

  /// Key generator for scheduled timer schedule spec pill.
  static String timerSpecKey(String timerId) => 'timer_spec_$timerId';

  /// Key generator for timer pause/resume toggle buttons.
  static String toggleTimerKey(String timerId) =>
      'toggle_timer_enabled_$timerId';

  /// Key generator for goal rows.
  static String goalRowKey(String goalId) => 'goal_row_$goalId';

  // --- Semantic Labels & Descriptions ---
  static const String panelTitle = 'Background Activity';
  static const String runBackgroundTaskTitle = 'Run Background Task';
  static const String filterActivityTitle = 'Filter Activity & Telemetry';
  static const String runningTasksHeader = 'Running Tasks';
  static const String activeSubagentsHeader = 'Active Subagents';
  static const String scheduledTimersHeader = 'Scheduled Timers';
  static const String activeGoalsHeader = 'Active Goals';
  static const String stopAllLabel = 'Stop All';
  static const String pauseAllLabel = 'Pause All';
  static const String runLabel = 'Run';
  static const String unparkLabel = 'Resume';
  static const String waitingTurnTitle = 'Waiting';
  static const String scheduledBadgeLabel = 'Scheduled';
  static const String pausedBadgeLabel = 'Paused';

  static const String noTasksEmptyLabel =
      'No background tasks running — launch a script above or via agent tools.';
  static const String noSubagentsEmptyLabel =
      'No active subagent swarms — subagents appear here during parallel turns.';
  static const String noTimersEmptyLabel = 'No scheduled timers active.';
  static const String noGoalsEmptyLabel =
      'No persistent /goal loops active — use /goal in chat for autonomous loops.';

  static const String cancelTaskTooltip = 'Cancel task';
  static const String stopSubagentTooltip = 'Stop subagent';
  static const String pauseTimerTooltip = 'Pause timer';
  static const String resumeTimerTooltip = 'Resume timer';
  static const String unregisterTimerTooltip = 'Unregister timer';

  static const String quickTaskInputHint =
      'Command or script to run in background';
  static const String searchPlaceholder =
      StringConstants.searchBackgroundActivityPlaceholder;
  static const String searchCompactPlaceholder =
      ComposerAndCardActionConstants.searchActivityCompactPlaceholder;
  static const String searchUltraCompactPlaceholder = 'Filter activity...';

  // --- Colors ---
  static const Color timerScheduledColor = Color(0xFF10B981);

  // --- Layout Metrics & Breakpoints ---
  static const double drawerWidth = 400.0;
  static const double wideLayoutBreakpoint = 700.0;
  static const double compactSearchBreakpoint = 520.0;
  static const double ultraCompactSearchBreakpoint = 360.0;
  static const double sectionCardRadius = 10.0;
  static const double rowCardRadius = 8.0;
  static const double actionTouchTargetSize = 36.0;
  static const double iconSizeSmall = 16.0;
  static const double iconSizeAction = 17.0;
  static const double badgeFontSize = 10.0;
}
