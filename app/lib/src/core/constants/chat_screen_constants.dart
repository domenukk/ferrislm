import '../utils/formatting_utils.dart';
import 'layout_constants.dart';

/// Centralized keys, labels, typography, and layout metrics for [ChatScreen]
/// and mounted chat flow components.
abstract final class ChatScreenConstants {
  // Widget Keys
  static const String chatBackButtonKey = 'chat_back_button';
  static const String chatConversationMenuKey = 'chat_conversation_menu';
  static const String chatTtsPlayerBarKey = 'chat_tts_player_bar';
  static const String chatInlineSearchFieldKey = 'chat_inline_search_field';
  static const String chatInlineSearchClearButtonKey =
      'chat_inline_search_clear_button';
  static const String chatInlineSearchToggleButtonKey =
      'chat_inline_search_toggle_button';
  static const String chatBackgroundTasksButtonCompactKey =
      'chat_background_tasks_button_compact';
  static const String chatBackgroundTasksButtonKey =
      'chat_background_tasks_button';
  static const String chatAppbarDiffReviewButtonKey =
      'chat_appbar_diff_review_button';
  static const String chatAppbarTimelineRewindButtonKey =
      'chat_appbar_timeline_rewind_button';
  static const String chatShareTrajectoryButtonKey =
      'chat_share_trajectory_button';
  static const String chatAppbarTuneAssistantButtonKey =
      'chat_appbar_tune_assistant_button';
  static const String chatAppbarOpenSettingsButtonKey =
      'chat_appbar_open_settings_button';
  static const String chatGlobalSearchButtonKey = 'chat_global_search_button';
  static const String appbarNewChatButtonKey = 'appbar_new_chat_button';
  static const String chatTurnChangesSummaryBarKey =
      'chat_turn_changes_summary_bar';
  static const String workbenchUndoTurnButtonKey = 'workbench_undo_turn_button';
  static const String workbenchRedoTurnButtonKey = 'workbench_redo_turn_button';
  static const String workbenchToggleDiffDrawerButtonKey =
      'workbench_toggle_diff_drawer_button';
  static const String chatSubagentTreeButtonKey = 'chat_subagent_tree_button';
  static const String workbenchToggleTodoDockButtonKey =
      'workbench_toggle_todo_dock_button';
  static const String chatSessionDiffReviewDrawerKey =
      'chat_session_diff_review_drawer';
  static const String chatMountedSubagentWorkbenchKey =
      'chat_mounted_subagent_workbench';
  static const String chatMountedTimelineScreenKey =
      'chat_mounted_timeline_screen';
  static const String chatMountedTodoDockKey = 'chat_mounted_todo_dock';

  // Menu & Button Labels
  static const String menuShareTrajectory = 'Share chat';
  static const String menuBackgroundTasks = 'Background Tasks';
  static const String menuFindInChat = 'Find in Chat';
  static const String menuRename = 'Rename';
  static const String menuExport = 'Export';
  static const String menuDelete = 'Delete';
  static const String continueLabel = 'Continue';
  static const String newChatLabel = 'New';
  static const String newChatTooltip = 'New chat';
  static const String copySearchLinkAction = 'Copy Search Link';
  static const String quoteSelectionAction = 'Quote';
  static const String transferChatLabel = 'Transfer Chat';
  static const String importChatLabel = 'Import Chat';
  static String copiedSearchLinkNotice(String query) =>
      'Copied search link for $query';
  static String countedNoun(int count, String singular, String plural) =>
      '$count ${count == 1 ? singular : plural}';
  static const String personaLabel = 'Persona';
  static const String undoLabel = 'Undo';
  static const String redoLabel = 'Redo';
  static const String diffReviewLabel = 'Diff Review';
  static const String todosLabel = 'Todos';

  // Semantic Tooltips & Strings
  static const String backTooltip = 'Back';
  static const String diffReviewDrawerTooltip = 'Session Diff Review';
  static const String timelineRewindTooltip = 'Timeline & Rewind (Esc Esc)';
  static const String composerSemanticsLabel = 'Message Composer';
  static const String personaTooltip = 'Persona & Sampling Settings';
  static const String openStudioTooltipPrefix = 'Open Studio (';
  static const String noChildRunsSnippet = 'No child subagent runs in flight';
  static const String activeChildTranscriptSnippet =
      'Active child subagent step transcript';
  static const String emptyTodosNotice = 'Todos (0/0) · No active tasks';
  static const String selectFilePrompt =
      'Select a modified file to inspect unified diff';

  // Formatters
  static String messagesSubtitle(
    int messagesCount,
    int totalTokens, {
    required bool isNarrow,
  }) {
    final String formattedTokens =
        FormattingUtils.formatCompactNumber(totalTokens);
    if (isNarrow) {
      final String msgWord = messagesCount == 1 ? 'msg' : 'msgs';
      return totalTokens > 0
          ? '$messagesCount $msgWord · $formattedTokens tok'
          : '$messagesCount $msgWord';
    }
    final String messageWord = messagesCount == 1 ? 'message' : 'messages';
    final String tokenWord = totalTokens == 1 ? 'token' : 'tokens';
    return totalTokens > 0
        ? '$messagesCount $messageWord · $formattedTokens $tokenWord'
        : '$messagesCount $messageWord';
  }

  static String modifiedFilesLabel(
    int fileCount,
    int added,
    int removed, {
    String undoRedo = '',
  }) {
    final String fileWord = fileCount == 1 ? 'file' : 'files';
    return 'Modified $fileCount $fileWord (+$added -$removed)$undoRedo';
  }

  static const String subagentsBaseLabel = 'Subagents';
  static const List<String> backgroundToolTokens = <String>[
    'background',
    'subagent',
    'schedule',
  ];
  static const List<String> goalInactiveMarkers = <String>[
    'goal stopped',
    'goal cleared',
    'goal completed',
  ];
  static const List<String> goalActiveMarkers = <String>[
    'goal active',
    'goal configured',
  ];

  static String subagentsLabel(int count) =>
      count == 0 ? subagentsBaseLabel : '$subagentsBaseLabel ($count)';

  static String todosProgressLabel(int completed, int total) {
    if (total == 0) return todosLabel;
    return '$todosLabel ($completed/$total)';
  }

  // Layout Metrics
  static const double appBarTitleSpacingPhone = 4.0;
  static const double pillBorderRadius = LayoutConstants.radiusPill;
  static const double appBarMinTouchWidth = 34.0;
  static const double indicatorDotSizeCompact = 8.0;
  static const double indicatorDotSizeStandard = 6.0;
  static const double diffDrawerHeight = 280.0;
  static const double subagentWorkbenchHeight = 300.0;
  static const double timelineScreenHeight = 320.0;
  static const double narrowPaneBreakpoint = 560.0;
  static const double wideToolbarBreakpoint = 860.0;
  static const double compactIconOnlyBreakpoint = 380.0;
  static const double swarmPillMinPaneWidth = 700.0;

  // Colors and Opacities
  static const double surfaceContainerAlpha = 0.45;
  static const double outlineBorderAlpha = 0.35;
  static const double seedTintAlpha = 0.11;
  static const double seedBorderAlpha = 0.30;
  static const double inferenceIndicatorBgAlpha = 0.14;
  static const double inferenceIndicatorBorderAlpha = 0.42;
}
