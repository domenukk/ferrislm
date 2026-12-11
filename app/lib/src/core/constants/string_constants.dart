import '../../features/composer/models/slash_command_descriptors_generated.dart';
export 'studio_and_attachment_strings.dart';

/// Comprehensive UI string constants avoiding inline magic string literals across the app.
abstract final class StringConstants {
  // App Titles & Meta
  static const String appTitle = 'ferrisLM';
  static const String appTagline = 'Private on-device AI assistant';

  // Navigation & Rail
  static const String navChats = 'Conversations';
  static const String navChatsCompact = 'Chats';
  static const String navFiles = 'Files';
  static const String navSettings = 'Settings';
  static const String navModels = 'Models';
  static const String newChat = 'New Chat';
  static const String historyAndTimelineTitle = 'History & Checkpoints';
  static const String studioHubTitle = 'Studio & Artifacts';
  static const String openFullScreen = 'Open full screen';
  static const String studioEmptyTitle = 'No artifacts yet';
  static const String studioEmptyBody =
      'Notes, Python and Rust scripts, SVG diagrams and study decks '
      'live here. Create one from the buttons above, or open a '
      'workspace file in Studio.';
  static const String searchConversationsHint = 'Search conversations...';
  static const String pinConversation = 'Pin';
  static const String unpinConversation = 'Unpin';
  static const String renameConversation = 'Rename';
  static const String delete = 'Delete';
  static const String deleteConversation = 'Delete';
  static const String bulkDelete = 'Clear All';
  static const String noConversations = 'No conversations yet';
  static const String noConversationsSubtitle =
      'Start a new chat to begin prompting';
  static const String exportConversation = 'Export Conversation';
  static const String conversationActions = 'Conversation actions';
  static const String exportTrajectory = 'Trajectory (.flm.jsonl)';
  static const String exportMarkdown = 'Export as Markdown';
  static const String copiedToClipboard = 'Copied to clipboard';

  // Context Window Settings
  static const String contextWindowSectionTitle = 'Default Context Window';
  static const String contextWindowDesc =
      'Maximum token window for local conversations (up to 128K).';

  // Execution Path Banner
  static const String bannerCpuReferenceTitle = 'Running on CPU';
  static const String bannerCpuReference =
      'Performance is limited — no Vulkan GPU path was detected.';
  static const String bannerMockTitle = 'Mock backend active';
  static const String bannerMock =
      'Responses are simulated for testing and interface preview.';
  static const String probeFailedWorkerTitle = 'WebGPU engine unavailable';
  static const String probeFailedWorkerSummary =
      'The engine worker could not complete the capability probe; reload once the web build is redeployed.';
  static const String probeFailedTransportTitle =
      'Engine worker failed to start';
  static const String probeFailedTransportSummarySuffix =
      'failed before the engine could answer.';
  static const String probeFailedTimeoutTitle = 'Engine probe timed out';
  static const String probeFailedTimeoutSummary =
      'The backend did not answer within the probe timeout.';
  static const String probeFailedGenericTitle =
      'Engine capability probe failed';
  static const String probeFailedGenericSummary =
      'The backend did not report its execution path.';
  static const String bannerShowDetails = 'Details';
  static const String bannerHideDetails = 'Hide details';
  static const String bannerRetry = 'Retry';
  static const String bannerDismiss = 'Dismiss';

  // Chat & Stream Actions
  static const String send = 'Send';
  static const String stop = 'Stop';
  static const String continueGenerating = 'Continue';
  static const String inferenceStageThinking = 'Thinking';
  static const String inferenceStageGenerating = 'Generating';
  static const String regenerate = 'Regenerate';
  static const String copyMessage = 'Copy text';
  static const String editAndBranch = 'Edit & branch';
  static const String quoteReply = 'Reference turn (@turn)';
  static const String referenceThought = 'Reference thought trace (@think)';
  static const String referenceTool = 'Reference tool execution (@tool)';
  static const String referenceArtifact = 'Reference artifact (@artifact)';
  static const String deleteBranch = 'Delete branch';
  static const String statsPopoverTitle = 'Turn Statistics';
  static const String jumpToLatest = 'Jump to latest';

  // Stats Labels
  static const String statThroughput = 'Throughput';
  static const String statTtft = 'Time to First Token';
  static const String statDuration = 'Duration';
  static const String statPromptTokens = 'Prompt Tokens';
  static const String statCompletionTokens = 'Completion Tokens';
  static const String statTotalTokens = 'Total Tokens';
  static const String statModelCheckpoint = 'Model Checkpoint';
  static const String statWeightsFormat = 'Weights Quantization';
  static const String statPeakRss = 'RAM Peak';
  static const String statPeakVram = 'VRAM Peak';
  static const String statExpertsLoadedFromDisk =
      'MoE Experts Loaded from Disk';
  static const String statDiskStreamedVolume = 'Disk Streamed Volume';
  static const String statExpertHeatmapTitle = 'Active MoE Experts Heatmap';
  static const String statLayerTimingsTitle =
      'Per-Layer Execution Latency Breakdown (μs)';

  /// Placeholder for a scalar metric the backend did not report.
  static const String metricNotReported = 'Not reported';

  /// Placeholder for an unmeasured token/latency metric (Golden Rule #2 & #14).
  static const String statUnmeasured = 'Unmeasured';

  /// Placeholder for a whole telemetry section the backend did not report.
  static const String metricNotReportedByBackend =
      'Not reported by this backend';

  // Reasoning Card
  static const String thinkingTitle = 'Thoughts';
  static const String thinkingTokens = 'tok';
  static const String thinkingWords = 'words';
  static const String showReasoning = 'Show thinking';
  static const String hideReasoning = 'Hide thinking';
  static const String thoughtPromptPrefix = '› ';

  // Tool Card & Approval
  static const String toolCalling = 'Calling tool:';
  static const String toolInput = 'Input';
  static const String toolNoArguments = 'No arguments';
  static const String toolShowInput = 'Show input';
  static const String toolHideInput = 'Hide input';
  static const String toolWaitingForOutput = 'Waiting for output…';
  static const String toolQueuedForExecution = 'Queued — waiting to run';
  static const String toolEmptyOutput = 'Completed with no output';
  static const String toolFailedNoDetails = 'Failed with no error details';
  static const String toolExternalSourceBadge = 'External';
  static const String toolNoSearchResults = 'No results found';
  static const String toolResult = 'Result:';
  static const String toolStatusQueued = 'Queued';
  static const String toolStatusRunning = 'Executing...';
  static const String toolStatusPendingAsync = 'Running in background';
  static const String toolStatusDone = 'Completed';
  static const String toolStatusFailed = 'Failed';
  static const String approvalTitle = 'Tool Approval Required';
  static const String approvalTitleCompact = 'Tool Approval';
  static const String allowOnce = 'Allow Once';
  static const String allowConversation = 'Allow for this chat';
  static const String deny = 'Deny';
  static const String provenanceLabel = 'Requested by turn:';
  static const String configDiffBefore = 'Before';
  static const String configDiffAfter = 'After';
  static const String configDiffReason = 'Reason:';
  static const String configDiffProvenance = 'Provenance:';

  // Composer & Slash Commands
  static const String composerPlaceholder = 'Message ferrisLM...';
  static const String composerPlaceholderMobile = 'Message ferrisLM...';
  static const String slashCommandModel = '/model';
  static const String slashCommandPreset = '/preset';
  static const String slashCommandClear = '/clear';
  static const String slashCommandsTooltip = 'Slash commands (/)';
  static const String slashCommandsQuickAccessTitle = 'Slash Commands';
  static const String searchSlashCommands = 'Search slash commands...';
  static const String noSlashCommandsFound = 'No matching slash commands found';
  static const String attachFile = 'Attach file';
  static const String contextBudgetTooltip = 'Context window budget usage';
  static const String tokensUsedLabel = 'tokens used';

  // Settings
  static const String settingsTitle = 'Settings';
  static const String settingsCategoryAppearance = 'Appearance';
  static const String settingsCategoryAppearanceSubtitle = 'Theme and display';
  static const String settingsCategoryModels = 'Models & Backend';
  static const String settingsCategoryModelsSubtitle =
      'Local & cloud models, memory, and storage';
  static const String settingsCategoryAssistant = 'Assistant';
  static const String settingsCategoryAssistantSubtitle =
      'Presets and spoken responses';
  static const String settingsCategoryTools = 'Tools & Agents';
  static const String settingsCategoryToolsSubtitle =
      'MCP servers, agent tools, permission policy';
  static const String settingsCategorySecurity = 'Security & Privacy';
  static const String settingsCategorySecuritySubtitle =
      'Default session mode, sandbox allowlists, privacy';
  static const String settingsCategoryDeveloper = 'Developer';
  static const String settingsCategoryDeveloperSubtitle =
      'Diagnostics, storage & backups';
  static const String manageModelsTitle = 'Manage Models';
  static const String manageModelsSubtitle =
      'Download, import, and switch models';
  static const String defaultSessionModeTitle = 'Default Session Mode';
  static const String defaultSessionModeSubtitle =
      'Every new conversation starts in this mode; the composer chip can override it per session.';
  static const String voiceResponsesTitle = 'Voice & Spoken Responses';
  static const String allowedModelsTitle =
      'Allowed Models for Chat & Subagents';
  static const String allowedModelsSubtitle =
      'Only enabled models can be selected per message or requested by inter-agent messages.';
  static const String rustConfigOverviewTitle = 'Rust Config Overview';
  static const String rustConfigActiveOverridesTitle = 'Active Overrides';
  static const String rustConfigDefaultsTitle = 'Built-in Defaults';
  static const String rustConfigDefaultLayerName = 'Built-in Default';
  static const String rustConfigDefaultLayerLegacyName = 'Built-in Defaults';
  static const String rustConfigDefaultLayerWire = 'default';
  static const String extTableTitle = 'Extensions';
  static const String extUndeclaredBadge = 'undeclared';
  static const String storePrefix = 'Store: ';
  static const String policyDecisionsSubtitle =
      'Approve, Ask, or Deny per tool class, Auto-Approve mode, and memory limits';
  static const String appearanceSectionTitle = 'Appearance & Theme';
  static const String themeModeSystem = 'System';
  static const String themeModeLight = 'Light';
  static const String themeModeDark = 'Dark';
  static const String themeModeLightsOut = 'Lights Out';
  static const String themeDescriptionSystem =
      'Follows your operating system appearance';
  static const String themeDescriptionLight =
      'Bright surfaces for daylight use';
  static const String themeDescriptionDark = 'Warm dark theme (default)';
  static const String themeDescriptionLightsOut = 'True black for OLED screens';
  static const String backendSectionTitle = 'Inference Backend';
  static const String backendLocalCompact = 'On-Device';
  static const String backendWebGpuCompact = 'WebGPU';
  static const String backendRemoteCompact = 'Remote API / Cloud';
  static const String remoteUrlLabel = 'Remote Server URL';
  static const String tlsRequiredError =
      'TLS (https:// or wss://) is mandatory for non-loopback endpoints.';
  static const String presetSectionTitle = 'Assistant Presets';
  static const String permissionsSectionTitle = 'Tool Permissions';
  static const String storageSectionTitle = 'Disk Storage';
  static const String privacySectionTitle = 'Privacy Statement';
  static const String privacyBody =
      'ferrisLM is offline-first. In Local mode, zero network telemetry or prompt data leaves your machine. '
      'Remote mode connects strictly to your designated server over TLS.';
  static const String storageUsageLabel = 'Local cache:';
  static const String clearCacheButton = 'Clear Model Cache';

  // Model Manager
  static const String modelsTitle = 'Models';
  static const String downloadButton = 'Download';
  static const String resumeButton = 'Resume';
  static const String deleteModelButton = 'Delete';
  static const String repackingProgressLabel = 'Optimizing model weights...';
  static const String repackingProgressLabelCompact = 'Optimizing weights...';
  static const String readyStatus = 'Ready';
  static const String failedStatus = 'Failed';
  static const String diskBudgetLabel = 'Storage';
  static const String storageInModelsSuffix = ' in models';
  static const String storageFreeSuffix = ' free';
  static const String modalityMultimodal = 'Multimodal';
  static const String modalityText = 'Text';
  static const String capabilityCheckPass =
      'Vulkan 1.2+ compute acceleration active.';
  static const String capabilityCheckRemote =
      'Connected to remote inference server.';
  static const String capabilityCheckWebGpu =
      'WebGPU compute acceleration active.';
  static const String capabilityCheckMock =
      'Offline synthetic mock mode active.';
  static const String capabilityCheckWarn =
      'Vulkan 1.1 detected — ferrisLM needs 1.2. Falling back to CPU.';

  // Dialogs & Confirmation
  static const String confirmTitle = 'Confirm Action';
  static const String cancel = 'Cancel';
  static const String confirm = 'Confirm';
  static const String deleteBranchWarning =
      'Are you sure you want to delete this message branch?';
  static const String bulkDeleteWarning =
      'Are you sure you want to clear all conversations?';
  static const String renameTitle = 'Rename Conversation';
  static const String titleInputHint = 'Enter new conversation title';
  static const String editPromptTitle = 'Edit Prompt';
  static const String editPromptHint = 'Enter revised prompt...';

  // Keyboard Shortcuts
  static const String dialogTitleKeyboardShortcuts = 'Keyboard Shortcuts';

  // Studio & WebView Sandbox
  static const String studioTitle = 'Studio';
  static const String studioPreviewTab = 'Preview';
  static const String studioSourceTab = 'Source';
  static const String studioActivityTab = 'Activity / Console';
  static const String studioActivityShort = 'Console';
  static const String studioFilesTab = 'Project Files';
  static const String studioFilesShort = 'Files';
  static const String fixWithAiButtonText = 'Fix Error with AI';
  static const String fixErrorPromptHeader =
      'Fix the following JavaScript runtime error in the interactive web app:';
  static const String noLogsRecorded = 'No console logs recorded';
  static const String clearLogs = 'Clear';
  static const String inspectDom = 'Inspect DOM';
  static const String copyStackTrace = 'Copy Stack Trace';
  static const String exitFullScreen = 'Exit Full Screen';
  static const String compareDiff = 'Compare Diff';
  static const String filterAll = 'All';
  static const String filterErrors = 'Errors';
  static const String filterWarnings = 'Warnings';
  static const String filterLogs = 'Logs';
  static const String fullScreen = 'Full Screen';
  static const String searchWithinArtifactTooltip = 'Search within artifact';
  static const String studioEmptyBannerTitle = 'ferrisLM Studio';
  static const String studioEmptyBannerSubtitle =
      'When the assistant produces rich documents, diagrams, data sheets, flashcards, or code, they will appear here.';
  static const String sandboxedRuntimeBanner =
      'Sandboxed Runtime (Isolated DOM & Assets)';
  static const String flmSandboxScheme = 'flm-sandbox://';
  static const String svgVectorBadge = 'SVG Vector';
  static const String mermaidDiagramBadge = 'Mermaid Diagram';
  static const String diffActivePrefix = 'Diff Active';
  static const String latestVersionSuffix = '• Latest';
  static const String defaultActionLabel = 'Action';

  // Queue & Stop Strings
  static const String queueNext = 'Send Next (Queue)';
  static const String queueMessagesQueued = 'queued';
  static const String queuePillNext = 'Next:';
  static const String queueSheetTitle = 'Queue';
  static const String pauseQueue = 'Pause';
  static const String resumeQueue = 'Resume';
  static const String sendNowInterrupt = 'Send Now (Interrupt)';
  static const String clearQueue = 'Clear';
  static const String editQueuedPrompt = 'Edit Queued Message';
  static const String queuePausedForApproval =
      'Queue Paused: Tool Approval Required';
  static const String queuePausedOnError =
      'Queue Paused: Tool Error Encountered';
  static const String stoppedStatusBadge = 'Stopped';
  static const String addStepToQueue = 'Add Step';
  static const String addStep = 'Add Step';
  static const String enterNextPromptOrStep = 'Enter next prompt or step...';
  static const String queuePausedSuffix = '(Paused)';
  static const String queueEmpty = 'Queue is empty';
  static const String queueNextTurnBadge = 'Next Turn';
  static const String queueStepPrefix = 'Step ';
  static const String queueStepOf = ' of ';
  static const String editPromptAction = 'Edit Prompt';
  static const String deleteStepAction = 'Delete Step';
  static const String moreActionsTooltip = 'More actions';

  // Search Modal
  static const String searchModalTitle = 'Search';
  static const String searchModalPlaceholder =
      'Search conversations, Studio artifacts, and workspace files...';
  static const String searchModalCompactPlaceholder =
      'Search chats, artifacts, and files...';
  static const String searchFilterAll = 'All';
  static const String searchFilterChats = 'Chats';
  static const String searchFilterArtifacts = 'Artifacts';
  static const String searchFilterArticles = 'Workspace Files';
  static const String searchFilterFilesCompact = 'Files';
  static const String searchNoResults =
      'No matching messages, artifacts, or workspace files found';
  static const String searchEmptyPrompt =
      'Type a search term to search messages, Studio artifacts, and workspace files';

  // Persona & Sampling Studio
  static const String tuneAssistantTitle = 'Tune Assistant';
  static const String personaSectionTitle = 'Preset Personas';
  static const String samplingSectionTitle = 'Advanced Sampling';
  static const String temperatureLabel = 'Temperature';
  static const String topPLabel = 'Top-P';
  static const String maxTokensLabel = 'Max Output Tokens';
  static const String seedLabel = 'Seed (Reproducibility)';

  // Quick-Entry
  static const String quickEntryPlaceholder = 'Ask anything...';
  static const String quickEntryKeybindingsHint =
      'Esc to close · Enter to send';

  // Common Actions
  static const String add = 'Add';
  static const String create = 'Create';
  static const String save = 'Save';
  static const String ok = 'OK';
  static const String gotIt = 'Got It!';
  static const String gotItShort = 'Got It';
  static const String preview = 'Preview';
  static const String source = 'Source';
  static const String focus = 'Focus';
  static const String summary = 'Summary:';
  static const String pause = 'Pause';
  static const String open = 'Open';
  static const String deselect = 'Deselect';
  static const String resolve = 'Resolve';
  static const String close = 'Close';
  static const String review = 'Review';
  static const String reviewAgain = 'Review Again';
  static const String tryAgain = 'Try Again';
  static const String runOnce = 'Run Once';
  static const String reloadApp = 'Reload App';
  static const String reloadSandbox = 'Reload Sandbox';

  // Workspace & Projects
  static const String addFile = 'New File';
  static const String newFolder = 'New Folder';
  static const String newFolderTooltip = 'Create New Folder';
  static const String folderNameLabel = 'Folder Name';
  static const String folderNamePlaceholder = 'e.g. data, models, or scripts';
  static const String fetchWebpageWget = 'Import URL';
  static const String newSandboxedFile = 'New File';
  static const String notesOrScriptPlaceholder =
      'notes.md, shader.wgsl, or script.py';
  static const String fetchUrlPlaceholder = 'https://example.com/article';
  static const String fetchAndSave = 'Fetch & Save';
  static const String openInStudio = 'Open in Studio';
  static const String insertRef = 'Add to Chat';
  static const String workspaceRoot = 'root';
  static const String openFolderFromDevice =
      'Open Folder from Device or SD Card';
  static const String workspacesAndStorageTitle = 'Workspaces & Storage';
  static const String workspacesAndStorageSubtitle =
      'Switch between the isolated app sandbox and granted device folders';
  static const String appSandboxSubtitle =
      'Isolated app workspace for AI agents & scripts';
  static const String deviceFolderSubtitle = 'Granted device storage folder';
  static const String externalStorageSubtitle =
      'Mounted external storage or SD card';
  static const String unmountFolderTooltip = 'Unmount / remove folder';
  static const String confirmUnmountTitle = 'Unmount Folder';
  static const String confirmUnmountMessage =
      'Remove this folder from workspaces? The files on disk will not be deleted.';
  static const String unmount = 'Unmount';

  // Composer & Notes
  static const String transcribe = 'Transcribe';
  static const String addTextMarkdownNote = 'Add Text / Markdown Note';
  static const String attachTextDocument = 'Attach Text Document';
  static const String attachProjectFile = 'Attach Project File';
  static const String attachDocumentPlaceholder =
      'data.csv, note.md, prompt.txt';
  static const String pasteContentToHash =
      'Paste or type Markdown or text content...';
  static const String attach = 'Attach';
  static const String stopVoiceDictation = 'Stop Voice Dictation';
  static const String voiceInputTooltip = 'Voice Input (Speech-to-Text)';

  // TTS Read-Aloud
  static const String ttsVoiceReadAloudTitle = 'Voice Read-Aloud';
  static const String ttsStopTooltip = 'Stop Read-Aloud';
  static const String ttsPauseTooltip = 'Pause Read-Aloud';
  static const String ttsResumeTooltip = 'Resume Read-Aloud';

  // Thinking Mode Descriptions

  // Review & Diffs
  static const String verdictLabel = 'Verdict:';
  static const String commentOnly = 'Comment Only';
  static const String approve = 'Approve';
  static const String requestChanges = 'Request Changes';
  static const String enterSummaryNote = 'Enter summary note...';
  static const String submitReview = 'Submit Review';
  static const String noRecentChanges = 'No recent changes';

  /// Body of the Diffs tab empty state.
  static const String diffsEmptyBody =
      'Diffs appear here when an agent tool edits a workspace file. '
      'Send /review to ask the agent for a review pass.';

  /// Title of the Timeline tab empty state.
  static const String timelineEmptyTitle = 'No turns yet';

  /// Body of the Timeline tab empty state.
  static const String timelineEmptyBody =
      'Every message you send adds a turn here, so you can jump back to one '
      'or branch off it.';

  /// Title of the Agents tab empty state.
  static const String agentsEmptyTitle = 'No agents running';

  /// Body of the Agents tab empty state.
  static const String agentsEmptyBody =
      'Agent runs appear here while they work, with the tokens and tools '
      'each one has spent.';
  static const String revertTurn = 'Revert Turn';
  static const String reviewDiff = 'Review Diff';
  static const String revertHunk = 'Revert Hunk';
  static const String anchorObsolete =
      'Anchor Obsolete: underlying lines changed';
  static const String addComment = 'Add Comment';
  static const String diffApproved = 'Approved';
  static const String diffPending = 'Pending';

  // Timeline & Rewind
  static const String confirmRewind = 'Confirm Rewind';
  static const String selectRewindMode = 'Select Rewind Mode:';
  static const String restoreFilesAndContinue = 'Restore files and continue';
  static const String restoreFilesOnly = 'Restore files only';
  static const String irreversibleSideEffects =
      'These already ran and cannot be undone:';
  static const String filesToBeRestored = 'Files to be restored:';
  static const String nextBranch = 'Next branch';
  static const String previousBranch = 'Previous branch';
  static const String timelineTitle = 'Timeline';
  static const String continueFromHere = 'Continue from here';
  static const String exitCompare = 'Exit Compare';
  static const String compareBranches = 'A / B Compare';
  static const String compareParallelTurns = 'Compare parallel turns';
  static const String synthesizeBranches = 'Synthesize responses (3-way merge)';
  static const String forkBranch = 'Fork into new conversation';
  static const String compareModeDescription =
      'Compare Mode: Select branches to diff side-by-side (A / B)';
  static const String anonymousModeTimelineWarning =
      'Anonymous Mode: Workspace checkpoints are disabled in Anonymous Mode and file restoration is unavailable.';

  // Interactive File Diff & Inspector
  static const String fileInspectorHint =
      'Tap any line to attach a comment to your next reply';
  static const String fileInspectorHintCompact = 'Tap any line to comment';
  static const String revertFileButton = 'Revert File';
  static const String closeFileDiffModalTooltip = 'Close File & Diff Viewer';
  static const String fileFilterAllLines = 'All (File + Diff)';
  static const String fileFilterDiffOnly = 'Agent Diff Only (+ / -)';
  static const String fileFilterCleanFile = 'Clean File';
  static const String linkToReplyButton = 'Link to Reply';
  static const String commentOnPrefix = 'Comment on';
  static const String linkedToNextReplySuffix = '(linked to next reply)...';

  // MCP
  static const String mcpSettingsTitle = 'MCP Settings';
  static const String hostMcpServer = 'Host MCP Server';
  static const String externalMcpServers = 'External MCP Servers';
  static const String liveTrafficTitle = 'Live JSON-RPC 2.0 Traffic';
  static const String addServer = 'Add Server';
  static const String noExternalMcpServersConfigured =
      'No external MCP servers configured. Connect a Stdio or HTTP SSE Model Context Protocol server to expose external tools and resources.';
  static const String mcpEndpoints = 'Endpoints: Stdio & HTTP SSE (/v1/mcp)';
  static const String taintExternalMcp = 'External MCP';

  // Security & Permissions
  static const String securityPermissionsTitle =
      'Security, Sandbox & Allowlists';
  static const String allowForSession = 'Allow For Session';
  static const String alwaysAllowExact = 'Always Allow Exact Command';
  static const String alwaysAllowPrefix = 'Always Allow Prefix';
  static const String alwaysAllowFile = 'Always Allow This File';
  static const String alwaysAllowFolder = 'Always Allow This Folder';
  static const String neverAllowDenylist = 'Never Allow (Denylist)';
  static const String neverAllowPath = 'Never Allow Path (Denylist)';
  static const String enableYoloMode = 'Enable Auto-Approve Mode?';
  static const String enableShellTool = 'Enable Shell Tool on Desktop';
  static const String addPathAllowlist = 'Add Path to Allowlist';
  static const String addPattern = 'Add Pattern';
  static const String addShellPattern = 'Add Shell Pattern';
  static const String granularScopes = 'Granular Scopes...';
  static const String allowPrivateLan = 'Allow Local Network (LAN) Access';
  static const String savedAgentToml = 'Saved changes to configuration';
  static const String demoModeTitle = 'Offline Demo / Mock Mode';
  static const String demoModeActiveSubtitle =
      'Active — using synthetic mock responses and test scripts.';
  static const String demoModeDisabledSubtitle =
      'Disabled — connected to live inference engine.';
  static const String securitySubtitle =
      'Configure path allowlists, command rules & execution modes';
  static const String developerOptions = 'Developer Options';
  static const String developerOptionsSubtitle =
      'Live inference telemetry, live speed overlay & trace exports';

  // Platform & Share Intake
  static const String incomingShare = 'Incoming Share';
  static const String longTextDetected = 'Long Text Detected';
  static const String createDocumentArtifact = 'Create Document Artifact';
  static const String pasteInlineComposer = 'Paste Inline';
  static const String attachSandboxedFile = 'Attach as File';
  static const String explainFactCheck = 'Explain / Fact-Check';
  static const String summarizeShare = 'Summarize';
  static const String fetchSummarizeReader = 'Fetch & Summarize Page';
  static const String switchToVisionModel = 'Switch to Vision Model';
  static const String askAboutUrl = 'Ask about URL';
  static const String analyzeInNewTurn = 'Analyze in New Turn';
  static const String importToWorkspace = 'Import to Workspace';
  static const String saveToProjectContext = 'Save to Project Context';
  static const String removeImageAttachments = 'Remove Image Attachments';

  /// Follows the model name when the active model cannot read the attached
  /// images. The card's two buttons already state the remedies, so the
  /// sentence states only the fact.
  static const String visionUnsupportedSuffix = ' cannot read images.';
  static const String pasteClipboard = 'Paste Clipboard';

  // Semantics & Layout Labels
  static const String resizeConvHistory = 'Resize conversation history panel';
  static const String resizeModelInspector = 'Resize workbench panel';
  static const String ferrisLogoBanner = 'FerrisLM Logo Banner';
  static const String ferrisMascotIcon = 'FerrisLM Mascot Icon';
  static const String openConvHistory = 'Open Conversation History';
  static const String collapseConvHistory = 'Collapse Conversation History';
  static const String openModelInspector = 'Show workbench';

  // Mode Banners & Explanations
  static const String yoloModeDescription =
      'Auto-Approve mode automatically approves tool executions without interactive confirmation popups.\n\nProtected directories (~/.ssh, ~/.aws, /etc) remain blocked.';
  static const String yoloConfirmationButton = "I know what I'm doing";
  static const String executionModePrefix = 'Execution Mode: ';

  // Thinking Mode Labels

  // Tool & Scope Approval
  static const String denyOnce = 'Deny Once';
  static const String stopPythonScript = 'Stop Python Script';
  static const String backendLocalTooltip =
      'Execute inference locally on this device (Vulkan / WebGPU / CPU)';
  static const String shellPatternHint = 'pytest * or cargo test *';

  // Tuning & Sampling
  static const String randomSeedNone = 'Random (None)';
  static const String randomizeSeedTooltip = 'Randomize Seed';

  // Export & Share
  static const String htmlTemplateCopied = 'HTML template copied to clipboard';
  static const String copiedPrefix = 'Copied ';
  static const String toClipboardSuffix = ' to clipboard.';

  // Swarm, Timeline & Studio Misc
  static const String appTabLabel = 'App';
  static const String destructivePreview = 'Destructive';
  static const String stopRunPrefix = 'Stop Run ';
  static const String focusPrefix = 'Focus: ';
  static const String steerHintText = 'e.g. Try a different approach...';
  static const String budgetExhaustedPrefix = 'Budget Exhausted: ';
  static const String subagentSummaryPrefix = 'Subagent: ';
  static const String subagentSummarySuffix = ' (Summary)';
  static const String subagentRoleSubagent = 'Subagent';
  static const String subagentRoleSupervisor = 'Supervisor';
  static const String connectedClientsPrefix = 'Connected clients: ';

  // Context Compaction & Usability
  static const String compactionModelId =
      GeneratedCompactionModes.kCompactionModelName;
  static const String contextCompactedTitle =
      GeneratedCompactionModes.kContextCompactedTitle;
  static const String cleanContextCompactedTitle = 'Context Compacted';
  static const String tagPreservedBookmarks = '<preserved_bookmarks>';
  static const String tagPreservedUserPrompts = '<preserved_user_prompts>';
  static const String tagContextCompactedPrefix = '[Context Compacted]';
  static const String headerPreviousSummaryPrefix =
      '[Previous conversation summary:';
  static const String compactionTitleFallback = 'Context Compacted';
  static const String tagSummaryPrefix = 'summary_';
  static const String tokenSavingsArrow = ' -> ';
  static const String bookmarksPreservedSuffix = 'Bookmarks Preserved';
  static const String keyPromptsRetainedSuffix = 'Key Prompts Retained';
  static const String summaryPreviewHeader = 'Summary Preview';
  static const String jumpToLastPrompt = 'Last Prompt';
  static const String showFullOutput = 'Show full output';
  static const String showLessOutput = 'Show less';
  static const String showFullValue = 'Show full value';
  static const String linesUnit = 'lines';
  static const String charsUnit = 'chars';
  static const String tapToExpand = 'Tap to expand';
  static const String tapToCollapse = 'Tap to collapse';
  static const String executedStepsPrefix = 'Executed ';
  static const String toolStepSingularUnit = ' tool step';
  static const String toolStepsUnit = ' tool steps';
  static const String failedStatusBadge = 'Failed';
  static const String turnFailedDefaultMessage =
      'Response generation failed or was interrupted before completing.';
  static const String resendPrompt = 'Resend';
  static const String editPrompt = 'Edit';

  // MCP Servers & Agent Self-Configuration
  static const String mcpServersSectionTitle = 'MCP Servers';
  static const String mcpServersSectionSubtitle =
      'Paste standard mcpServers JSON blocks and toggle individual servers.';
  static const String pasteMcpJsonButton = 'Paste mcp.json';
  static const String copyMcpJsonButton = 'Copy JSON';
  static const String mcpJsonCopiedSnackBar = 'mcp.json copied to clipboard';
  static const String mcpJsonDialogTitle = 'Import / Paste mcp.json';
  static const String mcpJsonDialogHint =
      '{\n  "mcpServers": {\n    "filesystem": {\n      "command": "npx",\n      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/workspace"]\n    }\n  }\n}';
  static const String mcpJsonImportButton = 'Import & Hot-Reload';
  static const String cancelButtonText = 'Cancel';
  static const String noMcpServersConfigured = 'No MCP servers configured yet.';
  static const String agentSelfConfigTitle =
      'Allow Agent to Edit Configuration';
  static const String agentSelfConfigSubtitle =
      'Allows the assistant to update non-security settings with automatic validation and rollback.';
  static const String builtInToolsSectionTitle =
      'Built-in Tools & Agent Self-Config';

  // ComposerActionDeck & OpenQuestionCard
  static const String questionSubmitButton = 'Submit';
  static const String questionSkipButton = 'Skip';

  // L46.4: CodeFilePreviewCard, DiffViewerCard & SubagentTreeCard
  static const String openInStudioWorkbench = 'Open in Studio Workbench';
  static const String revertChangeButton = 'Revert Change';
  static const String diffAddedPrefix = '+';
  static const String diffRemovedPrefix = '-';
  static const String diffContextPrefix = ' ';
  static const String subagentTreeTitle = 'Active Subagents';
  static const String subagentStopButton = 'Stop';
  static const String tokensPerSecUnit = 'tok/s';

  // L47.1 & L47.2: OnboardingWizardModal & Live Speed Pill
  static const String onboardingWizardTitle = 'Model Setup';
  static const String onboardingPathwayOfficial = 'Models';
  static const String onboardingPathwayHuggingFace = 'Hugging Face';
  static const String onboardingPathwayLocalDisk = 'Local Disk';
  static const String onboardingPathwayRemoteServer = 'Server';
  static const String onboardingTestConnectionButton = 'Test Connection';
  static const String onboardingStartChattingButton = 'Start Chatting';
  static const String speedPillPrefix = '';
  static const String speedPillTtftPrefix = 'TTFT ';
  static const String speedPillCachePrefix = 'Cache ';
  static const String speedPillSeparator = ' | ';
  static const String speedPillMsUnit = 'ms';
  static const String speedPillPercentUnit = '%';

  // L50.2: CommandApprovalCard
  static const String commandApprovalTitle = 'Shell Command Approval Required';
  static const String allowSessionButton = 'Allow Session';

  // L53.4 & L53.5: StalledRunsBannerCard & WorkspaceExplorerPane
  static const String stalledRunsBannerTitle = 'Interrupted chats';
  static const String resumeAllStalledChats = 'Resume all';

  // L65.2 & L65.6 & L71.D.1: FlutterHostDeviceBridge & NativeActionPreviewCard
  static const String hostDeviceBridgeChannelName =
      'com.ferrislm.app/host_device_bridge';
  static const String methodCalendarListEvents = 'calendar_list_events';
  static const String methodCalendarCreateEvent = 'calendar_create_event';
  static const String methodContactsSearch = 'contacts_search';
  static const String methodDeviceGetLocation = 'device_get_location';
  static const String methodDeviceGetInfo = 'device_get_info';
  static const String methodDeviceGetStatus = 'device_get_status';
  static const String methodMediaOcr = 'media_ocr';
  static const String methodHealthSummary = 'health_summary';
  static const String methodAppOpenIntent = 'app_open_intent';
  static const String methodDeviceCaptureMedia = 'device_capture_media';
  static const String methodDeviceScheduleNotification =
      'device_schedule_notification';
  static const String methodTermuxBridgeStatus = 'termux_bridge_status';
  static const String methodTermuxRunCommand = 'termux_run_command';
  static const String methodMobileEventsPoll = 'mobile_events_poll';
  static const String methodDrainShareSheetIntents =
      'drain_share_sheet_intents';
  static const String nativeActionCalendarTitle = 'Confirm Calendar Event';
  static const String nativeActionIntentTitle = 'Confirm External Action';
  static const String confirmAndCreateButton = 'Confirm & Create';
  static const String openInAppButton = 'Open in App';
  static const String fieldLabelTitle = 'Event Title';
  static const String fieldLabelLocation = 'Location';
  static const String fieldLabelStartTime = 'Start Time';
  static const String fieldLabelEndTime = 'End Time';
  static const String fieldLabelAttendees = 'Attendees';
  static const String fieldLabelRecipient = 'Recipient';
  static const String fieldLabelSubject = 'Subject';
  static const String fieldLabelBody = 'Message Body';

  // Ferris Interactive Avatar Tap Quotes

  // History vs Conversations vs jj Checkpoints Disambiguation & Mobile File Browser UX
  static const String historyTabThreadsLabel = 'Saved Threads';
  static const String historyTabThreadsCompactLabel = 'Threads';
  static const String historyTabThreadsSubtitle =
      'All saved chat threads — search, pin, rename, export, or switch conversations.';
  static const String historyTabCheckpointsLabel = 'Turn Timeline & Snapshots';
  static const String historyTabCheckpointsCompactLabel = 'Checkpoints';
  static const String historyTabCheckpointsSubtitle =
      'Turn-by-turn conversation history & workspace file snapshots inside the active chat. Tap any turn to open it in Chat.';
  static const String historyOpenActiveChatButton = 'Open Active Chat';
  static const String filesTabBrowserCompactLabel = 'Files';
  static const String filesTabDiffsCompactLabel = 'Diffs';
  static const String mobileParentDirectoryLabel = '.. (Parent folder)';
  static const String mobileParentDirectorySubtitle = 'Go up one directory';
  static const String pinnedBadgeLabel = 'Pinned';

  // Universal UI Search Placeholders & Labels
  static const String searchClearTooltip = 'Clear search';
  static const String searchChatInlinePlaceholder =
      'Find in current conversation (messages, thoughts, tool calls)...';
  static const String searchChatInlineTooltip = 'Find in Conversation';
  static const String searchWorkspaceFilesPlaceholder =
      'Search workspace files & scripts...';
  static const String searchRecentChangesPlaceholder =
      'Search file diffs by path, author, or content...';
  static const String searchDiffLinesPlaceholder = 'Filter diff lines...';
  static const String searchStudioArtifactsPlaceholder = 'Search artifacts...';
  static const String searchStudioSourcePlaceholder =
      'Search within artifact source or events...';
  static const String searchModelsPlaceholder =
      'Search models by name, family, quantization, or status...';
  static const String searchScheduledTasksPlaceholder =
      'Search tasks, crons, or scripts...';
  static const String searchTimelineCheckpointsPlaceholder =
      'Search turn checkpoints by prompt, turn ID, or branch...';
  static const String searchTimelineCheckpointsCompactPlaceholder =
      'Search checkpoints by prompt or turn ID...';
  static const String searchSettingsPlaceholder =
      'Search settings, tools, models, or privacy...';
  static const String searchNerdStatsPlaceholder =
      'Filter telemetry metrics & sparklines...';
  static const String searchMcpTrafficPlaceholder =
      'Filter MCP JSON-RPC traffic by server, method, or payload...';
  static const String searchSwarmRunsPlaceholder =
      'Filter swarm agent runs by role, ID, or status...';
  static const String searchBackgroundActivityPlaceholder =
      'Search tasks, subagents, timers, and goals...';
  static const String searchTerminalScrollbackPlaceholder =
      'Filter terminal scrollback output...';
  static const String searchNoMatchingItems =
      'No items match your search query';
}
