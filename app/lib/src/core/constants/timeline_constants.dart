import 'package:flutter/foundation.dart';

/// Centralized semantic constants, widget keys, layout metrics, and display strings
/// for the Conversation Timeline, Branch Graph, Checkpoint Rewind, and History screen suite.
@immutable
abstract final class TimelineConstants {
  // Screen & Sheet Keys
  static const String historyScreenKey = 'history_and_timeline_screen';
  static const String historyBackButtonKey = 'history_back_button';
  static const String checkpointsBackToFilesButtonKey =
      'checkpoints_back_to_files_button';
  static const String historyOpenTimelineSheetButtonKey =
      'history_open_timeline_sheet_button';
  static const String historyOpenActiveChatButtonKey =
      'history_open_active_chat_button';
  static const String historySubtabSelectorKey = 'history_subtab_selector';
  static const String subtabKeyPrefix = 'history_subtab_';
  static String subtabKey(String tabName) => '$subtabKeyPrefix$tabName';

  static const String historyThreadsCardKey = 'history_saved_threads_card';
  static const String historyNewChatButtonKey = 'history_new_chat_button';
  static const String timelineOverviewCardKey = 'timeline_overview_card';
  static const String timelineSheetKey = 'timeline_sheet';
  static const String timelineCompareButtonKey =
      'timeline_compare_branches_button';
  static const String timelineCompareSummaryKey =
      'timeline_compare_summary_banner';
  static const String timelineAnonymousWarningKey =
      'timeline_anonymous_mode_warning';

  // Branch Graph & Checkpoint Keys
  static const String checkpointsSearchFieldKey =
      'timeline_checkpoints_search_field';
  static const String checkpointsSearchClearButtonKey =
      'timeline_checkpoints_search_clear_button';
  static const String checkpointsSearchEmptyKey =
      'timeline_checkpoints_search_empty';
  static String nodeTileKey(String turnId) => 'timeline_node_$turnId';
  static String nodeOpenButtonKey(String turnId) =>
      'timeline_node_open_$turnId';
  static String nodeTokenBadgeKey(String turnId) =>
      'timeline_node_token_badge_$turnId';
  static String nodeFilesBadgeKey(String turnId) =>
      'timeline_node_files_badge_$turnId';
  static String nodeBranchesBadgeKey(String turnId) =>
      'timeline_node_branches_badge_$turnId';

  // Rewind Dialog Keys
  static const String rewindDialogKey = 'rewind_confirm_dialog';
  static String rewindModeRadioKey(String modeName) =>
      'rewind_mode_radio_$modeName';
  static const String rewindCopyLinkButtonKey = 'rewind_copy_link_button';
  static const String rewindCancelButtonKey = 'rewind_cancel_button';
  static const String rewindConfirmButtonKey = 'rewind_confirm_button';
  static String rewindFileChangeRowKey(int index) =>
      'rewind_file_change_row_$index';
  static String rewindSideEffectRowKey(int index) =>
      'rewind_side_effect_row_$index';

  // Labels & Formats
  static const String historyScreenTitle = 'History';
  static const String backTooltip = 'Back';
  static const String backToFilesTooltip = 'Back to Project Files';
  static const String quickTimelineTooltip = 'Quick Checkpoint & Rewind Sheet';
  static const String threadsHeader = 'Saved Conversation Threads';
  static const String threadsHeaderCompact = 'Saved Threads';
  static const String threadsSubtitle =
      'Search, switch, pin, rename, export, or manage your conversation sessions.';
  static const String turnSnapshotsHeader = 'Turn Snapshots';
  static const String turnSnapshotsEmptySubtitle =
      'Every assistant turn automatically records a workspace snapshot so you can rewind or fork branches without losing files.';
  static const String turnSnapshotsSubtitle =
      'Tap any turn checkpoint below to inspect or rewind the conversation and workspace to that snapshot.';
  static const String rootCheckpointPrompt =
      'Workspace Initialized (Root Checkpoint)';
  static const String rootTurnId = 'turn_1';
  static const String mainBranchId = 'main';
  static const String zeroTokensBadge = '0 tok';
  static const String defaultConversationId = 'active_conversation';
  static const String defaultPresetId = 'default';
  static const String searchCheckpointsUltraCompactPlaceholder =
      'Filter checkpoints...';
  static const String roleUserLabel = 'User';
  static const String roleAssistantLabel = 'Assistant';
  static const String roleSystemLabel = 'System';
  static const String roleToolLabel = 'Tool';
  static const String rewindSlashCommand = '/rewind';
  static const String rewindSlashModeConversation = 'conversation';
  static const String rewindSlashModeBoth = 'both';
  static const String rewindSlashModeCode = 'code';

  static int computeRewindStepsBack({
    required String turnId,
    required int totalTurns,
  }) {
    if (totalTurns <= 1) {
      return 1;
    }
    final String digits = turnId.replaceAll(RegExp(r'[^0-9]'), '');
    final int targetTurnIndex = int.tryParse(digits) ?? 1;
    return (totalTurns - targetTurnIndex).clamp(1, totalTurns);
  }

  static String formatRewindSlashCommand({
    required int stepsBack,
    required String slashToken,
  }) =>
      '$rewindSlashCommand $stepsBack $slashToken';

  static String threadsCountTitle(int count, bool isCompact) =>
      isCompact ? '$threadsHeaderCompact ($count)' : '$threadsHeader ($count)';
  static String checkpointsCountTitle(int count) =>
      '$turnSnapshotsHeader ($count checkpoint${count == 1 ? '' : 's'})';
  static String openedCheckpointSnackBar(String turnId) =>
      'Opened active chat at checkpoint $turnId';
  static String formatTurnIdBadge(String turnId, String turnPrefix) {
    if (!turnId.startsWith('turn_')) {
      return turnId;
    }
    final String suffix = turnId.substring(5).replaceAll('_alt', ' (fork)');
    return '$turnPrefix$suffix';
  }

  static String formatCompareBanner({
    required String baseTurnId,
    required String baseBranchId,
    required String baseTokenCost,
    required String comparedTurnId,
    required String comparedBranchId,
    required String comparedTokenCost,
    required int comparedFilesCount,
  }) =>
      'Comparing $baseTurnId ($baseBranchId, $baseTokenCost) vs. $comparedTurnId ($comparedBranchId, $comparedTokenCost, $comparedFilesCount files)';

  // Layout Metrics
  static const double searchBarCompactBreakpoint = 460.0;
  static const double searchBarUltraCompactBreakpoint = 240.0;
  static const double dialogMaxWidth = 480.0;
  static const double contentMaxWidth = 720.0;
  static const double sheetHeightFraction = 0.72;
  static const double nodeCardFontSize = 12.5;
  static const double badgeIconSize = 11.0;
  static const double badgeSpacing = 3.5;
  static const double nodeLeftIndent = 24.0;
  static const double compactForkIndent = 10.0;
  static const double activeNodeBorderWidth = 1.5;
  static const double inactiveNodeBorderWidth = 1.0;
}
