/// Extracted domain string and widget-key constants re-exported by `tool_action_constants.dart`.
abstract final class ComposerAndCardActionConstants {
  // Composer Action Deck & Overlay Popups
  static const String composerActionDeckKey = 'composer_action_deck';
  static const String composerActionDeckHeaderKey =
      'composer_action_deck_header';
  static const String composerActionDeckPrevButtonKey =
      'composer_action_deck_prev_button';
  static const String composerActionDeckPagerLabelKey =
      'composer_action_deck_pager_label';
  static const String composerActionDeckNextButtonKey =
      'composer_action_deck_next_button';
  static const String composerActionDeckApproveAllSimilarKey =
      'composer_action_deck_approve_all_similar';
  static const String composerInlineShellPillKey = 'composer_inline_shell_pill';
  static const String composerInlineShellPillTapKey =
      'composer_inline_shell_pill_tap';
  static const String composerAgentProfilePillKey =
      'composer_agent_profile_pill';
  static const String composerAgentProfilePillTapKey =
      'composer_agent_profile_pill_tap';
  static const String composerAgentProfileLabelKey =
      'composer_agent_profile_label';
  static const String composerAtMentionPopupKey = 'composer_at_mention_popup';
  static const String composerSttNoticeBannerKey = 'stt_system_notice_banner';
  static const String composerErrorBannerKey = 'composer_error_banner';
  static const String previousPendingDecisionTooltip =
      'Previous pending decision';
  static const String nextPendingDecisionTooltip = 'Next pending decision';
  static const String pendingDecisionsSuffix = 'Pending Decisions';
  static const String pendingCompactSuffix = 'Pending';
  static const String approveAllSimilarPrefix = 'Approve All Similar (';
  static const String approveAllSimilarCompactPrefix = 'All (';
  static const String closeParen = ')';

  // Open Question Card
  static const String openQuestionCardKeyPrefix = 'open_question_card_';
  static const String openQuestionStepTabPrefix = 'question_step_tab_';
  static const String openQuestionOptionPrefix = 'open_question_option_';
  static const String openQuestionWriteInPrefix = 'open_question_write_in_';
  static const String openQuestionPrevStepPrefix = 'open_question_prev_step_';
  static const String openQuestionNextStepPrefix = 'open_question_next_step_';
  static const String openQuestionSkipPrefix = 'open_question_skip_';
  static const String openQuestionSubmitPrefix = 'open_question_submit_';
  static const String recommendedBadge = '(Recommended)';
  static const String writeInLabelText = 'Additional details (optional)';
  static const String backAction = 'Back';
  static const String nextStepAction = 'Next Step';

  // Terminal Execution Card
  static const String terminalExecutionCardKeyPrefix =
      'inline_terminal_execution_card_';
  static const String terminalStopButtonKeyPrefix = 'inline_terminal_stop_b_';
  static const String terminalOpenButtonKeyPrefix = 'inline_terminal_open_b_';
  static const String terminalTailPreviewKeyPrefix =
      'inline_terminal_tail_preview_';
  static const String terminalStopAction = 'Stop';
  static const String terminalOpenPrefix = 'Open in Terminal ';
  static const String terminalOpenCompactPrefix = 'Terminal ';
  static const String exitZeroStatus = 'exit 0';
  static const String failedStatus = 'failed';

  // Swarm Card
  static const String agentSwarmTitle = 'Agent Swarm';
  static const String swarmCompactTitle = 'Swarm';
  static const String activeRunsSuffix = ' active';
  static const String tasksCompactAction = 'Tasks';
  static const String noActiveRunsInSupervisor = 'No active agent runs';
  static const String priorityInteractive = 'Interactive';
  static const String priorityBackground = 'Background';
  static const String priorityBulk = 'Bulk';
  static const String statusQueuedPrefix = 'Queued #';
  static const String statusRunning = 'Running';
  static const String statusYielded = 'Yielded';
  static const String statusCompleted = 'Completed';
  static const String statusStopped = 'Stopped';
  static const String statusFailed = 'Failed';

  // Background Activity Panel
  static const String searchActivityCompactPlaceholder = 'Search activity...';
  static const String runningTasksTitlePrefix = 'Running Tasks (';
  static const String activeSubagentsTitlePrefix = 'Active Subagents (';
  static const String scheduledTimersTitlePrefix = 'Scheduled Timers (';
  static const String activeGoalsTitlePrefix = 'Active Goals (';
  static const String stopAllAction = 'Stop All';
  static const String pauseAllAction = 'Pause All';
  static const String runBackgroundTaskHeader = 'Run Background Task';
  static const String runAction = 'Run';

  // Workspace Browser Dialogs & Sheets
  static const String deleteDirectoryTitle = 'Delete Directory';
  static const String deleteDirectoryConfirmPrefix = 'Delete directory "';
  static const String deleteDirectoryConfirmSuffix =
      '" and all files inside it?';
  static const String fileNameLabel = 'File Name';
  static const String urlLabel = 'URL';
  static const String fetchWebpageDesc =
      'Downloads clean reader-mode Markdown and saves it into this project workspace with citation pill.';
  static const String activeBadge = 'Active';

  // Files & Scripts Navigation
  static const String workspaceAndScriptsTab = 'Workspace & Scripts';
  static const String agentDiffsAndReviewTab = 'Agent Diffs & Review';
  static const String artifactsTabCompact = 'Artifacts';
  static const String backToProjectFilesTooltip = 'Back to Project Files';
  static const String backToChangeListAction = 'Back to Change List';
  static const String backToChangesCompact = 'Changes';

  // File Revision Diff Sheet
  static const String diffPrefix = 'Diff';
  static const String commentOnLinePrefix = 'Comment on Line ';
  static const String blankLinePlaceholder = '(blank line)';
  static const String diffReviewCommentHint =
      'Enter review feedback or instruction...';
  static const String addToChatAction = 'Add to Chat';
  static const String noTextualDiffs =
      'No textual differences between this revision and current file.';
  static const String addLineCommentTooltip = 'Add line comment to chat';
  static const String addedDiffCommentToastPrefix = 'Added diff comment on ';
  static const String addedDiffCommentToastSuffix = ' to chat';

  // Composer Toolbar & Model Picker Pill
  static const String composerPromptHistoryPillKey =
      'composer_prompt_history_pill';
  static const String composerPromptPrevButtonKey =
      'composer_prompt_prev_button';
  static const String composerPromptHistoryButtonKey =
      'composer_prompt_history_button';
  static const String composerPromptNextButtonKey =
      'composer_prompt_next_button';
  static const String composerTtsSpeakingStopKey = 'composer_tts_speaking_stop';
  static const String composerThinkingModePillKey =
      'composer_thinking_mode_pill_container';
  static const String composerModelPickerPillKey = 'composer_model_picker_pill';
  static const String composerModelSelectorPillKey =
      'composer_model_selector_pill';
  static const String composerModelManagerEntryKey =
      'composer_model_manager_entry';
  static const String composerAutoOptionKey = 'composer_auto_option';
  static const String composerModelOptionPrefix = 'composer_model_option_';
  static const String previousPromptTooltip =
      'Previous prompt (swipe down on input)';
  static const String browsePromptHistoryTooltip =
      'Browse old prompts (History)';
  static const String nextPromptTooltip = 'Next prompt';
  static const String stopReadingAloudTooltip = 'Stop reading aloud';
  static const String speakingLabel = 'Speaking';
  static const String promptsPrefix = 'Prompts (';
  static const String promptsLabel = 'Prompts';
  static const String thinkingModeSemanticsPrefix = 'Thinking mode: ';
  static const String modelPickerTooltip = 'Choose model';
  static const String autoModelLabel = 'Auto';
  static const String autoModelDescription = 'Best model for each prompt';
  static const String onDeviceModelsSection = 'On this device';
  static const String cloudModelsSection = 'Cloud';
  static const String noDownloadedModels = 'No models downloaded yet';
  static const String manageModelsLabel = 'Manage models';
  static const String manageModelsDescription =
      'Download, assign tiers, add cloud endpoints';
  static const String tierSuffix = ' tier';

  // Composer Submit & Session Mode Controls
  static const String composerSendMultimodalButtonKey =
      'composer_send_multimodal_button';
  static const String composerQueueNextButtonKey = 'composer_queue_next_button';
  static const String composerStopButtonKey = 'composer_stop_button';
  static const String composerSessionModePillKey = 'composer_session_mode_pill';

  // Queue Pill Bar & Queue Bottom Sheet
  static const String queuePillFastTrackButtonKey =
      'queue_pill_fast_track_button';
  static const String queuePillPauseResumeButtonKey =
      'queue_pill_pause_resume_button';
  static const String queuePillExpandSheetButtonKey =
      'queue_pill_expand_sheet_button';
  static const String queueSheetCloseButtonKey = 'queue_sheet_close_button';
  static const String queueSheetClearButtonKey = 'queue_sheet_clear_button';
  static const String queueSheetAddStepButtonKey =
      'queue_sheet_add_step_button';
  static const String queueSheetPauseResumeButtonKey =
      'queue_sheet_pause_resume_button';
  static const String queueItemFastTrackButtonKeyPrefix =
      'queue_item_fast_track_';
  static const String queueItemEditButtonKeyPrefix = 'queue_item_edit_';
  static const String queueItemDeleteButtonKeyPrefix = 'queue_item_delete_';

  // Tool Approval Cards (CommandApprovalCard, ConfigApprovalCard, ComposerActionDeck)
  static const String commandApprovalCardKey = 'command_approval_card';
  static const String commandApprovalPayloadKey =
      'command_approval_payload_container';
  static const String commandApprovalAllowOnceKey =
      'command_approval_allow_once_btn';
  static const String commandApprovalAllowSessionKey =
      'command_approval_allow_session_btn';
  static const String commandApprovalDenyKey = 'command_approval_deny_btn';
  static const String commandApprovalCwdKey = 'command_approval_cwd_text';

  static const String configApprovalCardKey = 'config_approval_card';
  static const String configProvenanceBadgeKey = 'config_provenance_badge';
  static const String configBeforeValueKey = 'config_before_value_box';
  static const String configAfterValueKey = 'config_after_value_box';
  static const String configReasonSectionKey = 'config_reason_section';

  // ToolCard, ToolResultView & ApprovalBar
  static const String toolCardKeyPrefix = 'tool_card_';
  static const String toolCardHeaderPrefix = 'tool_card_header_';
  static const String toolCardLiveTailPrefix = 'tool_card_live_tail_';
  static const String toolCardTimestampPrefix = 'tool_card_timestamp_';
  static const String toolCardRingBufferPrefix = 'tool_card_ring_buffer_';
  static const String toolCardStopButtonPrefix = 'stop_tool_call_';
  static const String toolCardRevertButtonPrefix = 'revert_tool_file_';
  static const String toolCardRevertActionLabel = 'Revert';
  static const String toolCardCompactFilePillPrefix = 'compact_file_pill_';
  static const String toolCardExpandRawPrefix = 'expand_raw_tool_';
  static const String toolCardArgsSectionPrefix = 'tool_args_section_';
  static const String toolCardArgsCopyButtonPrefix = 'tool_args_copy_button_';
  static const String toolCardToggleArgsPrefix = 'tool_card_toggle_args_';
  static const String toolCardEmptyOutputPrefix = 'tool_card_empty_output_';
  static const String toolCardPendingAsyncBadgePrefix =
      'tool_card_pending_async_badge_';
  static const String toolResultViewKey = 'tool_result_view';
  static const String toolResultCopyButtonKey = 'tool_result_copy_button';
  static const String toolResultExpandButtonKey = 'tool_result_expand_button';
  static const String approvalBarKey = 'approval_bar';
  static const String approvalBarPayloadKey = 'approval_payload_preview';
  static const String approvalBarAllowOnceKey = 'approval_bar_allow_once';
  static const String approvalBarAllowSessionKey = 'approval_bar_allow_session';
  static const String approvalBarApproveAllSimilarKey =
      'approve_all_similar_button';
  static const String approvalBarToggleGranularScopesKey =
      'toggle_granular_scopes_button';
  static const String approvalBarGranularDrawerKey =
      'inline_granular_scopes_drawer';
  static const String approvalBarDenyKey = 'approval_bar_deny';
  static const String linesSuffix = ' lines)';

  // ModelCard, DownloadProgressCard & RepackProgressCard
  static const String downloadPauseButtonKey = 'download_pause_button';
  static const String downloadResumeButtonKey = 'download_resume_button';
  static const String downloadCancelButtonKey = 'download_cancel_button';
  static const String downloadProgressCardKey = 'download_progress_card';
  static const String repackProgressCardKey = 'repack_progress_card';
  static const String modelCardKeyPrefix = 'model_card_';
  static const String modelBenchmarkActionKeyPrefix = 'model_action_benchmark_';
  static const String modelDeleteActionKeyPrefix = 'model_action_delete_';
  static const String modelDownloadActionKeyPrefix = 'model_action_download_';
  static const String browserVerdictBannerKeyPrefix = 'browser_verdict_banner_';
  static const String modelCardErrorKeyPrefix = 'model_card_error_';
  static const String downloadFailedPrefix = 'Download failed: ';
}
