import 'package:flutter/foundation.dart';

import '../utils/formatting_utils.dart';

/// Centralized widget keys, display strings, and layout metrics for [StateExportImportModal].
@immutable
abstract final class StateExportImportConstants {
  // Widget Keys
  static const String closeModalButtonKey = 'btn_close_state_modal';
  static const String exportTabKey = 'tab_export_state';
  static const String importTabKey = 'tab_import_state';
  static const String recoverTabKey = 'tab_recover_state';
  static const String chipWindowAllKey = 'chip_window_all';
  static const String chipWindow1dKey = 'chip_window_1d';
  static const String chipWindow7dKey = 'chip_window_7d';
  static const String chipWindow30dKey = 'chip_window_30d';
  static const String chipWindow0dKey = 'chip_window_0d';
  static const String chipWindowCustomKey = 'chip_window_custom';
  static const String customDaysInputKey = 'input_custom_days';
  static const String includeAttachmentsSwitchKey =
      'switch_include_attachments';
  static const String includeWorkspaceSwitchKey = 'switch_include_workspace';
  static const String includeSecretsSwitchKey = 'switch_include_secrets';
  static const String exportSuccessBannerKey = 'export_success_banner';
  static const String exportErrorBannerKey = 'export_error_banner';
  static const String exportButtonKey = 'btn_export_flmstate';
  static const String importPolicyMergeRadioKey = 'radio_import_policy_merge';
  static const String importPolicyReplaceRadioKey =
      'radio_import_policy_replace';
  static const String importSelectedFileBannerKey =
      'import_selected_file_banner';
  static const String clearImportFileButtonKey = 'btn_clear_import_file';
  static const String pickArchiveFileButtonKey =
      'state_import_pick_file_button';
  static const String importSummaryCardKey = 'import_summary_card';
  static const String importErrorBannerKey = 'import_error_banner';
  static const String importButtonKey = 'btn_import_flmstate';
  static const String recoverExtraFileInputKey = 'input_recover_extra_file';
  static const String recoverSummaryCardKey = 'recover_summary_card';
  static const String recoverErrorBannerKey = 'recover_error_banner';
  static const String recoverButtonKey = 'btn_recover_storage';

  // Titles & Labels
  static const String modalTitle = 'Export / Import App State';
  static const String exportTabLabel = 'Export State';
  static const String exportTabCompactLabel = 'Export';
  static const String importTabLabel = 'Import State';
  static const String importTabCompactLabel = 'Import';
  static const String recoverTabLabel = 'Recover & Repair';
  static const String recoverTabCompactLabel = 'Recover';

  static const String trajectoryWindowTitle = 'History Window';
  static const String trajectoryWindowSubtitle =
      'Conversation history to include in the archive.';
  static const String chipAllLabel = 'All';
  static const String chip1dLabel = 'Last 1 day';
  static const String chip7dLabel = '7 days';
  static const String chip30dLabel = '30 days';
  static const String chip0dLabel = '0 days (settings & tasks only)';
  static const String chip0dCompactLabel = '0 days (settings only)';
  static const String chipCustomLabel = 'Custom days';
  static const String customDaysPrefix = 'Days: ';
  static const String defaultArchiveFileName = 'ferrislm-backup.flmstate';
  static const String saveArchiveDialogTitle = 'Save .flmstate Archive';
  static const String includedComponentsTitle = 'Included Components';
  static const String includeAttachmentsTitle = 'Include media attachments';
  static const String includeAttachmentsSubtitle =
      'Images, audio, and uploaded files';
  static const String includeWorkspaceTitle = 'Include workspace files';
  static const String includeWorkspaceSubtitle =
      'Workspace files and project assets';
  static const String includeSecretsTitle = 'Include secrets & API keys';
  static const String includeSecretsSubtitle =
      'Removed by default for safe sharing';
  static const String exportingLabel = 'Exporting...';
  static const String exportButtonLabel = 'Export State (.flmstate)';

  static const String importPolicyTitle = 'Import Conflict Policy';
  static const String importPolicySubtitle =
      'How imported conversations, permissions, and tasks merge with local data.';
  static const String mergeKeepNewerTitle = 'Merge & Keep Newer';
  static const String mergeKeepNewerSubtitle =
      'Retains local data while merging newer entries from the archive.';
  static const String replaceAllTitle = 'Replace All Existing State';
  static const String replaceAllSubtitle =
      'Replaces all local conversations, permissions, and timers.';
  static const String clearLabel = 'Clear';
  static const String pickArchiveDialogTitle = 'Select .flmstate Archive';
  static const String pickArchiveButtonLabel = 'Select .flmstate Archive…';
  static const String importSucceededTitle = 'Import Succeeded';
  static const String selectValidFileError =
      'Please select a valid .flmstate file to import.';
  static const String importingLabel = 'Importing...';
  static const String importButtonLabel = 'Import State (.flmstate)';

  static const String recoverTitle = 'Storage & Config Recovery';
  static const String recoverSubtitle =
      'Scans local storage and backups to recover conversations, '
      'checkpoints, and settings.';
  static const String recoverExtraFileLabel =
      'Optional external file (.flmstate)';
  static const String recoverExtraFileHint =
      '/path/to/damaged.flmstate or agent.toml';
  static const String recoverCompleteTitle = 'Storage Recovery Complete';
  static const String recoveringLabel = 'Scanning & Recovering...';
  static const String recoverButtonLabel = 'Scan & Recover Corrupted State';
  static const String recoverButtonCompactLabel = 'Scan & Recover State';
  static const String draftTextRecoveredLabel =
      'Composer draft text restored: Yes';
  static const String ledgerRecoveredLabel =
      'Token accounting ledger restored: Yes';

  static String exportSuccessText(int bytesCount) =>
      'Exported ${FormattingUtils.formatBytes(bytesCount)} successfully (.flmstate)';
  static String exportErrorText(Object error) => 'Export failed: $error';
  static String importErrorText(Object error) => 'Import failed: $error';
  static String selectedStateBundleText(int bytesCount) =>
      'Selected state bundle (${FormattingUtils.formatBytes(bytesCount)})';
  static String conversationsImportedText(int count) =>
      'Conversations imported: $count';
  static String timersRearmedText(int count) =>
      'Scheduled timers rearmed: $count';
  static String scriptsRestoredText(int count) =>
      'Scheduled scripts restored: $count';
  static String permissionGrantsLoadedText(int count) =>
      'Permission grants loaded: $count';
  static String checkpointsResumedText(int count) =>
      'Generation checkpoints resumed: $count';
  static String workspaceFilesRestoredText(int count) =>
      'Workspace files restored: $count';
  static String recoverErrorText(Object error) => 'Recovery failed: $error';
  static String conversationsRecoveredText(int count) =>
      'Conversations recovered: $count';
  static String messagesRecoveredText(int count) =>
      'Messages recovered: $count';
  static String eventsRecoveredText(int count) => 'Events recovered: $count';
  static String checkpointsRecoveredText(int count) =>
      'Checkpoints recovered: $count';
  static String configKeysSalvagedText(int count) =>
      'Config keys restored: $count';
  static String inspectedFilesText(int count) => 'Files inspected: $count';

  // Default Values & Layout Metrics
  static const int tabCount = 3;
  static const int defaultCustomDays = 14;
  static const int preset1Day = 1;
  static const int preset7Days = 7;
  static const int preset30Days = 30;
  static const int presetSettingsOnlyDays = 0;

  static const double dialogMaxWidth = 600.0;
  static const double dialogMaxHeight = 720.0;
  static const double compactChipBreakpoint = 380.0;
  static const double headerIconSize = 26.0;
  static const double titleFontSizeCompact = 17.0;
  static const double titleFontSizeRegular = 20.0;
  static const double sectionTitleFontSize = 16.0;
  static const double subtitleFontSize = 13.0;
  static const double customDaysFieldWidth = 88.0;
  static const double progressIndicatorSize = 16.0;
  static const double progressStrokeWidth = 2.0;
  static const double bannerFillAlpha = 0.14;
  static const double selectedFileFillAlpha = 0.10;
  static const double selectedFileBorderAlpha = 0.45;
  static const double attachIconSize = 18.0;
}
