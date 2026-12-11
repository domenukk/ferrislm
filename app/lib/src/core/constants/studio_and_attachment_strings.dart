/// Extracted domain string and widget-key constants re-exported by `string_constants.dart`.
abstract final class StudioAndAttachmentStrings {
  // Studio Views & Visualizers
  static const String copyCode = 'Copy Code';
  static const String copyHtmlBundle = 'Copy HTML Bundle';
  static const String copyMarkdown = 'Copy Markdown';
  static const String copyMarkdownTable = 'Copy Markdown Table';
  static const String copyAsCsv = 'Copy as CSV';
  static const String copyAsJson = 'Copy as JSON';
  static const String exportData = 'Export Data';
  static const String exportDocument = 'Export Document';
  static const String exportAsHtml = 'Export as HTML';
  static const String printPdfView = 'Print / PDF View';
  static const String tableGrid = 'Table Grid';
  static const String barChart = 'Bar Chart';
  static const String lineChart = 'Line Chart';
  static const String pieChart = 'Pie Chart';
  static const String cardsView = 'Cards';
  static const String quizView = 'Quiz';
  static const String restartDeck = 'Restart Deck';
  static const String nextCard = 'Next Card';
  static const String previousCard = 'Previous Card';
  static const String noFlashcardsFound =
      'No flashcards found in this study deck.';
  static const String zoomIn = 'Zoom In';
  static const String zoomOut = 'Zoom Out';
  static const String resetZoom = 'Reset Zoom (1:1)';
  static const String filterTableRows = 'Filter table rows...';
  static const String readyForPrint = 'Ready for print/PDF export';
  static const String closeStudio = 'Close Studio';
  static const String codeCopied = 'Code copied to clipboard';
  static const String htmlBundleCopied = 'HTML bundle copied to clipboard';
  static const String markdownCopied = 'Markdown copied to clipboard';
  static const String copiedLink = 'Copied link to clipboard';
  static const String copyDeepLink = 'Copy Link';

  // Swarm & Supervision
  static const String swarmSupervision = 'Swarm Supervision';
  static const String budgetExhausted =
      'A sub-agent has exhausted its budget and is suspended.';
  static const String grantTokensAndResume = 'Grant +5,000 Tokens & Resume';
  static const String terminateAndKeep = 'Terminate & Keep Partial Result';
  static const String takeOverRun = 'Take Over Run';
  static const String bundledScripts = 'Bundled Scripts:';
  static const String requestedTools = 'Requested Tools:';
  static const String artifactsProduced = 'Artifacts Produced:';
  static const String steer = 'Steer';

  // Command Palette & Skills
  static const String skillConsentGate = 'Skill Consent';
  static const String grantConsent = 'Grant Consent';
  static const String setupGoal = 'Autonomous Goal';
  static const String startGoal = 'Start Goal';
  static const String goalBudgetTokensLabel = 'Budget Tokens';
  static const String goalBudgetTokensDefault = '8000';
  static const String goalBudgetTokensHint = 'Token budget (e.g. 8000)';
  static const String goalMaxMinutesLabel = 'Time Limit (Minutes)';
  static const String goalMaxMinutesDefault = '30';
  static const String goalMaxMinutesHint = 'Execution time limit in minutes';
  static const String goalStopConditionsLabel = 'Stop Conditions';
  static const String goalStopConditionsHint = 'e.g. all tests pass';
  static const String fieldRequired = 'Required';
  static const String mustBeNumber = 'Must be a number';
  static const String typeSlashCommand = 'Type a slash command...';
  static const String skillConsentPreamblePrefix = 'The skill "';
  static const String skillConsentPreambleSuffix =
      '" contains bundled scripts and requests tool permissions.';
  static const String skillConsentWarning =
      'Explicit consent is required before running any skill containing bundled scripts or tool permissions.';
  static const String anonymousModeExclusions =
      'Anonymous Mode Exclusions: /schedule and persistent skills disabled.';
  static const String desktopCommandPaletteHint =
      'Type a command, slash action (/review, /diff), or workbench panel...';
  static const String desktopCommandPaletteHintCompact =
      'Search commands or panels...';
  static const String desktopCommandNoMatches = 'No matching commands found';
  static const String desktopCommandFooterShortcuts =
      '↑↓ Navigate  •  Enter Execute  •  Esc Close';

  // Turn Timestamps & Timeline
  static const String turnTimestampsTitle = 'Turn Timestamps & Timeline';
  static const String turnPrefix = 'Turn ';
  static const String timestampLabelPrefix = 'Timestamp: ';
  static const String durationLabelPrefix = 'Duration: ';
  static const String metadataBulletSeparator = ' • ';
  static const String localTimeLabelPrefix = 'Local Time: ';
  static const String utcTimeLabelPrefix = 'UTC Time:   ';
  static const String reasoningTimestampLabelPrefix = 'Reasoning Timestamp: ';
  static const String toolInvocationsHeader = 'Tool Invocations:';

  // Share & Background Activity Actions
  static const String shareMessage = 'Share message';
  static const String shareTrajectory = 'Share chat';
  static const String expandMessage = 'Expand';
  static const String assistantResponseTitle = 'Assistant Response';
  static const String messageViewTitle = 'Message View';
  static const String renderedViewTooltip = 'Rendered View';
  static const String rawMarkdownTooltip = 'Raw Markdown';
  static const String wordsLabel = 'words';
  static const String charsLabel = 'chars';
  static const String sharedMessageConfirmation =
      'Message copied & ready to share';
  static const String sharedTrajectoryConfirmation =
      'Chat copied & ready to share';
  static const String viewBackgroundTasks = 'Background Activity';
  static const String backgroundTasksSheetTitle = 'Background Activity';
  static const String taskIdPrefix = 'task_';
  static const String subagentIdPrefix = 'sub_';
  static const String timerIdPrefix = 'tmr_';
  static const String trajectoryShareUserHeading = '### User';
  static const String trajectoryShareAssistantHeading = '### Assistant';
  static const String trajectoryShareThinkingHeading = '> **Thinking:** ';
  static const String trajectoryShareToolHeading = '- **Tool';
  static const String serviceChannelName = 'com.ferrislm.app/service';
  static const String serviceShareTextMethod = 'shareText';
  static const String serviceShareTextArgText = 'text';
  static const String serviceShareTextArgTitle = 'title';
  static const String chatmlAssistantStartNl = '<|im_start|>assistant\n';
  static const String chatmlAssistantStart = '<|im_start|>assistant';
  static const String chatmlImEnd = '<|im_end|>';
  static const String bailingAssistantStartNl = '<role>ASSISTANT</role>\n';
  static const String bailingRoleBlockEnd = '<|role_end|>';
  static const String thinkEndTag = '</think>';
  static const String showComposerToolsTooltip =
      'Show attachment, voice & slash tools';
  static const String hideComposerToolsTooltip =
      'Hide attachment, voice & slash tools';
  static const String composerUnfoldActionsButtonKey =
      'composer_unfold_actions_button';
  static const String composerFoldActionsButtonKey =
      'composer_fold_actions_button';

  // Slash Commands & Multimodal Attachment Constants
  static const String categoryAll = 'All';
  static const String slashCommandsCountSuffix = 'commands';
  static const String slashCommandsSheetSubtitleSuffix =
      'commands available · Tap to insert';
  static const String attachFileToConversationTitle = 'Attach';
  static const String browseFilesTitle = 'Browse Files';
  static const String browseFilesSubtitle = 'Code, documents, or PDFs';
  static const String pasteClipboardImageTitle = 'Paste Image';
  static const String pasteClipboardImageSubtitle = 'From clipboard';
  static const String addPhotoImageTitle = 'Add Image';
  static const String addPhotoImageSubtitle = 'PNG, JPEG, or WebP';
  static const String takePhotoCameraTitle = 'Take Photo';
  static const String takePhotoCameraSubtitle = '';
  static const String addVideoClipTitle = 'Add Video';
  static const String addVideoClipSubtitle = 'MP4, WebM, or MOV';
  static const String recordVideoCameraTitle = 'Record Video';
  static const String recordVideoCameraSubtitle = '';
  static const String addVoiceAudioTitle = 'Add Audio';
  static const String addVoiceAudioSttTitle = 'Transcribe Audio File';
  static const String addVoiceAudioSubtitle = 'WAV or MP3';
  static const String addVoiceAudioSttSubtitle = 'WAV or MP3';
  static const String recordVoiceSttTitle = 'Voice Dictation';
  static const String recordVoiceSttSubtitle = '';
  static const String addTextNoteSubtitle = 'Markdown or plain text';
  static const String promptHistoryTitle = 'Prompt History';
  static const String searchPastPromptsPlaceholder = 'Search past prompts...';
  static const String contextInspectorTitle = 'Context Window Inspector';
  static const String filenameLabel = 'Filename';
  static const String contentLabel = 'Content';

  // Scheduled Tasks & Script Dialog Constants
  static const String scheduleScriptAction = 'Schedule a Script';
  static const String scheduleSubmitAction = 'Schedule';
  static const String scheduleModeDelayLabel = 'Run once after a delay';
  static const String scheduleModeDelayShortLabel = 'One-shot Delay';
  static const String scheduleModeDelayCompactLabel = 'Delay';
  static const String scheduleModeCronLabel = 'Repeat on a cron schedule';
  static const String scheduleModeCronShortLabel = 'Cron Schedule';
  static const String scheduleModeCronCompactLabel = 'Cron';
  static const String noScheduledScriptsTitle = 'No scheduled scripts';
  static const String noScheduledScriptsSubtitle =
      'Schedule a workspace script here or choose "Schedule…" in the File Browser to arm a timer or cron job.';
  static const String schedulerUnavailableTitle = 'Scheduler unavailable';
  static const String taskRunNowAction = 'Run now';
  static const String taskRemoveAction = 'Remove';
  static const String activityLabel = 'Activity';
  static const String desktopCommandFooterNavigate = '↑↓ Navigate';
  static const String desktopCommandFooterExecute = 'Enter Execute';
  static const String desktopCommandFooterWorkbenchTabs = 'Workbench Tabs';
  static const String desktopCommandFooterToggleSidebars = 'Toggle Sidebars';

  // Attachment Preview Dialog Constants
  static const String attachmentAudioClipTitle = 'Audio Clip';
  static const String attachmentImageTitle = 'Image Attachment';
  static const String attachmentVideoClipTitle = 'Video Clip';
  static const String attachmentCodeTitle = 'Code Attachment';
  static const String attachmentNoPreviewAvailable = 'No preview available';
  static const String readyForAnalysis = 'Ready for analysis';
  static const String readyForAnalysisTokensPrefix = 'Ready for analysis (~';
  static const String readyForAnalysisTokensSuffix = ' tokens)';
  static const String shareAction = 'Share';
  static const String attachmentMetadataSectionTitle = 'Attachment Details';
  static const String attachmentContentHashLabel = 'SHA-256';
  static const String attachmentContentPreviewLabel = 'Content Preview';
  static const String steerInstructionLabel = 'Steer Instruction';
  static const String removeFromQueueTooltip = 'Remove from queue';

  // Conversation Details Dialog Constants
  static const String trajectoryDetailsTitle = 'Chat Details';
  static const String tokensSpentTitle = 'Tokens Spent';
  static const String inferenceAndLatencyTitle = 'Inference & Latency';
  static const String readStateTrackingTitle = 'Read State & Tracking';
  static const String subagentsSectionTitle = 'Subagents';
  static const String noSubagentsRecorded =
      'No child subagents recorded for this chat.';
  static const String lastReadMessageLabel = 'Last Read Message';
  static const String unreadTurnsLabel = 'Unread Turns';
  static const String noneRecordedLabel = 'None recorded';
  static const String toolInvocationsLabel = 'Tool Invocations';

  // Export Dialog Constants
  static const String exportMarkdownSubtitle =
      'Readable document (not re-importable)';
  static const String exportTrajectorySubtitle =
      'Lossless & re-importable: branches, tool calls, reasoning';
  static const String exportFailed = 'Export failed';
  static const String exportUnsupportedOnBackend =
      'Export requires the native Rust backend (lossless .flm.jsonl)';
  static const String openInStudioAction = 'Open in Studio';
  static const String openInStudioCompact = 'Studio';
  static const String copyAction = 'Copy';
  static const String copyExportAction = 'Copy Export';
  static const String copiedFeedback = 'Copied!';
  static const String exportNowAction = 'Export Now';
  static const String exportAction = 'Export';

  // Startup Loading Screen Constants
  static const String startupInitializingRuntime =
      'Initializing Rust inference runtime…';
  static const String startupOpeningWorkspace =
      'Opening local store & workspace…';
  static const String startupReady = 'Ready';
  static const String startupFailedTitle = 'Startup initialization issue';
  static const String startupContinueAction = 'Continue to Workspace';
  static const String startupRetryAction = 'Retry Startup';
  static const String startupPhaseInitializingWire = 'initializing_runtime';
  static const String startupPhaseOpeningWorkspaceWire = 'opening_workspace';
  static const String startupPhaseReadyWire = 'ready';
  static const String startupPhaseFailedWire = 'failed';
}
