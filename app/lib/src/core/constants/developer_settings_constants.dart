import 'package:flutter/foundation.dart';

/// Centralized semantic constants, keys, and display strings for [DeveloperSettingsPage].
@immutable
abstract final class DeveloperSettingsConstants {
  // Static Keys
  static const String demoModeSwitchKey = 'settings_demo_mode_switch';
  static const String developerOptionsEntryKey =
      'settings_developer_options_entry';
  static const String openTurnNerdStatsButtonKey =
      'developer_open_turn_nerd_stats_button';
  static const String openNotificationHistoryButtonKey =
      'developer_open_notification_history_button';
  static const String quickActionsCardKey =
      'settings_developer_quick_actions_card';
  static const String exportImportStateButtonKey =
      'developer_export_import_state_button';
  static const String openStorageAnalyzerButtonKey =
      'developer_open_storage_analyzer_button';
  static const String openOnboardingButtonKey =
      'developer_open_onboarding_button';
  static const String connectionSnippetsCardKey =
      'settings_developer_connection_snippets_card';
  static const String rustConfigOverviewPendingKey =
      'rust_config_overview_pending';

  // Config Keys
  static const String defaultApiKeyExtKey = 'server.default_api_key_name';

  // Headings, Titles and Labels
  static const String turnNerdStatsTitle = 'Turn Profiler & Expert Heatmap';
  static const String turnNerdStatsSubtitleEmpty =
      'Inspect per-turn speed, first-token latency, and expert routing (no turns recorded yet)';
  static String notificationHistoryTitle(int count) =>
      count > 0 ? 'Activity & Alerts ($count)' : 'Activity & Alerts';
  static const String notificationHistorySubtitle =
      'View recent notifications, alerts, and recovery notices';
  static const String exportImportStateTitle = 'Export / Import App State';
  static const String exportImportStateSubtitle =
      'Back up or restore conversations, settings, MCP servers, and workspaces';
  static const String storageAnalyzerTitle = 'Storage & Space Analyzer';
  static const String storageAnalyzerSubtitle =
      'Inspect disk usage across models, version history, conversations, and caches';
  static const String onboardingWizardTitle = 'Run Setup Wizard';
  static const String onboardingWizardSubtitle =
      'Configure models, hardware defaults, and permissions';
  static const String defaultEndpointUrl = 'http://127.0.0.1:8080';

  // Layout Dimensions & Fractions
  static const double notificationHistorySheetHeightFraction = 0.75;
}
