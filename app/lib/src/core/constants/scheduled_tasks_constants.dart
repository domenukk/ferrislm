import 'package:flutter/foundation.dart';

/// Centralized semantic constants, widget keys, layout metrics, and display strings
/// for the Agents & Scheduled Tasks screen, task tiles, auto-triage router, and wakeup status line.
@immutable
abstract final class ScheduledTasksConstants {
  // Screen & Layout Keys
  static const String tasksScreenKey = 'scheduled_tasks_screen';
  static const String tasksBackButtonKey = 'tasks_back_button';
  static const String subtabKeyPrefix = 'agents_subtab_';
  static String subtabKey(String name) => '$subtabKeyPrefix$name';
  static const String tasksAddButtonKey = 'scheduled_tasks_add_button';
  static const String tasksOverviewCardKey = 'agents_and_tasks_overview_card';
  static const String tasksErrorKey = 'scheduled_tasks_error';
  static const String tasksListKey = 'scheduled_tasks_list';
  static const String tasksSearchFieldKey = 'scheduled_tasks_search_field';
  static const String tasksSearchClearButtonKey =
      'scheduled_tasks_search_clear_button';
  static const String tasksEmptyKey = 'scheduled_tasks_empty';
  static const String tasksEmptyAddButtonKey =
      'scheduled_tasks_empty_add_button';
  static const String tasksManualAddButtonKey =
      'scheduled_tasks_manual_add_button';
  static const String wakeupStatusLineKey = 'scheduled_wakeup_status_line';
  static const String wakeupStatusTextKey = 'scheduled_wakeup_status_text';

  // Tile & Action Keys
  static String taskTileKey(String taskId) => 'scheduled_task_$taskId';
  static String taskStateKey(String taskId) => 'scheduled_task_state_$taskId';
  static String taskLogsToggleKey(String taskId) =>
      'scheduled_task_logs_toggle_$taskId';
  static String taskLastRunKey(String taskId) =>
      'scheduled_task_last_run_$taskId';
  static String taskLogPanelKey(String taskId) =>
      'scheduled_task_log_panel_$taskId';
  static String taskRunNowKey(String taskId) =>
      'scheduled_task_run_now_$taskId';
  static String taskCancelKey(String taskId) => 'scheduled_task_cancel_$taskId';
  static String taskRemoveKey(String taskId) => 'scheduled_task_remove_$taskId';
  static const String openLiveActivityButtonKey =
      'agents_open_live_activity_button';
  static const String autoTriageCardKey = 'auto_triage_router_pipeline_card';
  static String autoTriageStepKey(String slug) => 'auto_triage_step_$slug';
  static String autoTriageTierPickerKey(String slug) =>
      'auto_triage_tier_picker_$slug';
  static const String cloudEscalationSwitchKey =
      'auto_triage_cloud_escalation_switch';
  static const String quickBgTaskCardKey =
      'quick_background_task_launcher_card';
  static const String bgCommandInputKey = 'background_task_command_input';
  static const String bgRunNowButtonKey = 'background_task_run_now_button';
  static String localBgTaskRowKey(String id) => 'local_bg_task_row_$id';

  // Labels & Messages
  static const String newTask = 'Ask agent';
  static const String manualScheduleAction = 'Manual schedule';
  static const String emptyAutomationsTitle = 'No automations yet';
  static const String emptyAutomationsSubtitle =
      'Describe what to run and when — the agent writes the script and sets up the schedule.';
  static const String createWithAgentAction = 'Create with agent';
  static const String terminalTabLabel = 'Terminal';
  static const String run = 'Run';
  static const String runScript = 'Run Script';
  static const String disableSchedule = 'Pause';
  static const String scheduleDisabled = 'Paused';
  static const String taskFinishedOneShot = 'Finished (one-shot)';
  static const String taskNextRunPrefix = 'Next run: ';
  static const String hideLogs = 'Hide Logs';
  static const String viewLogs = 'View Logs';
  static const String notYetRun = 'Not yet run';
  static const String backTooltip = 'Back';
  static const String defaultBgScript = 'scripts/verify_pipeline.py';
  static const String scriptCommandPlaceholder =
      'Script path or command to run...';
  static const String compactSearchTasksPlaceholder =
      'Filter scheduled tasks...';
  static const String localOnlyRouting =
      'Local-only routing (Cloud fallback off)';
  static const String autoTriageRouterTitle = 'Smart Model Router';
  static const String activeAgentsIdleSubtitle =
      'No active agent runs. Model tier routing is configured in Settings.';
  static const String appleIntelligenceLabel = 'Apple Intelligence';
  static const String geminiNanoLabel = 'Gemini Nano';
  static const String cloudTierLabel = 'Cloud';
  static String cloudFallbackEnabled(String model) =>
      'Cloud fallback enabled ($model)';
  static String activeAgentsTitle(String summary) => 'Active Agents ($summary)';
  static String countedNoun(int count, String singular, String plural) =>
      '$count ${count == 1 ? singular : plural}';
  static String activeRunsSummary({
    required int leadRunsCount,
    required int totalSubagents,
  }) =>
      '${countedNoun(leadRunsCount, 'lead run', 'lead runs')} · '
      '${countedNoun(totalSubagents, 'subagent', 'subagents')} active';
  static String scheduleFailedNotice(Object error) =>
      'Could not schedule task: $error';
  static String cancelFailedNotice(Object error) =>
      'Could not cancel activity: $error';
  static String updateTimerFailedNotice(Object error) =>
      'Could not update scheduled task: $error';
  static String logsSummary(int count, bool showLogs) =>
      'Ran $count× · ${showLogs ? hideLogs : viewLogs}';

  // Colors
  static const int statusArmedColorValue = 0xFF10B981;

  // Layout Metrics & Breakpoints
  static const double mobileWidthBreakpoint = 500.0;
  static const double compactSearchBreakpoint = 440.0;
  static const double compactPaneBreakpoint = 760.0;
  static const double compactButtonBreakpoint = 520.0;
  static const double appBarHeight = 48.0;
  static const double compactTabBarHeight = 38.0;
  static const double listCacheExtent = 1500.0;
  static const double appBarBackIconSize = 20.0;
  static const double emptyStateIconSize = 32.0;
  static const double statusIconSize = 18.0;
  static const double badgeIconSize = 13.0;
  static const double actionIconSize = 16.0;
  static const double subtabIconSize = 14.0;
  static const double subtabSelectedFillAlpha = 0.14;
  static const double scriptHintAlpha = 0.55;
  static const double scriptHintFontSize = 12.0;
  static const double tierPickerMaxWidth = 260.0;
  static const double maxSchedulerCardWidth = 460.0;
  static const double subtabFontSize = 11.0;
  static const double badgeFontSize = 11.5;
  static const double monospaceLogFontSize = 11.0;
}
