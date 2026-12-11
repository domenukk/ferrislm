import 'composer_and_card_action_constants.dart';

export 'engine_settings_constants.dart';
export 'composer_and_card_action_constants.dart';

/// Strongly-typed string and layout constants for tool action cards,
/// decision decks, and trajectory artifacts manifests.
abstract final class ToolActionConstants {
  // All Run Artifacts Sheet
  static const String allRunArtifactsTitle =
      'Executed Scripts & Inspectable Files';
  static const String executedScriptsHeader = 'Executed Scripts & Commands';
  static const String editedFilesHeader = 'Edited Files';
  static const String readExploredFilesHeader = 'Read & Explored Files';
  static const String copyCommandTooltip = 'Copy command';
  static const String commandCopiedToast = 'Command copied to clipboard';
  static const String openAction = 'Open';
  static const String viewAction = 'View';

  // Trajectory Step Group Card
  static const String runArtifactsPrefix = 'Run Artifacts:';
  static const String showFewerToolSteps = 'Show fewer tool steps';
  static const String noiseHidden = 'Noise hidden';
  static const String hideNoise = 'Hide noise';
  static const String showAlerts = 'Show alerts';
  static const String showStepSummary = 'Show step summary';
  static const String minimizeToSingleLine = 'Minimize to single line';

  // Model Manager & Hub Explorer
  static const String backToSettingsTooltip = 'Back to Settings';
  static const String addRemoteModelTooltip =
      'Add Remote Model (Gemini, Claude, OpenAI, Custom)';
  static const String loraAdaptersTooltip = 'LoRA Adapters';
  static const String onDeviceBenchmarkTooltip = 'Speed Benchmark';
  static const String trainingStudioTooltip = 'Fine-Tuning Studio';
  static const String hfMirrorSettingsTooltip = 'Hugging Face Mirror Settings';
  static const String importCustomModelTooltip =
      'Import Custom Model (GGUF / SafeTensors)';
  static const String installedAndPinnedTab = 'Installed & Pinned';
  static const String exploreHubTab = 'Explore Hugging Face Hub';
  static const String searchModelsCompactPlaceholder =
      'Search models by name, family, or quant...';
  static const String exampleModelsHeader = 'Available to download';
  static const String browseHuggingFaceAction = 'Browse Hugging Face';
  static const String setActiveAction = 'Set Active';
  static const String removeEndpointAction = 'Remove Endpoint';
  static const String benchmarkModelAction = 'Benchmark Model';
  static const String benchmarkAction = 'Benchmark';

  // Model Benchmark Studio & Scorecard
  static const String benchmarkStudioTitle = 'Benchmark Studio';
  static const String benchmarkStudioPrefix = 'Model Benchmark Studio — ';
  static const String cancelAction = 'Cancel';
  static const String runBenchmarkAction = 'Run Benchmark';
  static const String workloadPresetTitle = 'Workload Preset';
  static const String promptTokensPrefix = 'Prompt Tokens: ';
  static const String decodeTokensPrefix = 'Decode Tokens: ';
  static const String hostRssPrefix = 'App Memory: ';
  static const String gpuVramPrefix = 'GPU VRAM: ';
  static const String hardwareScorecardPrefix = 'Hardware Scorecard (';
  static const String copyMarkdownReceiptAction = 'Copy Markdown Receipt';
  static const String exportJsonAction = 'Export JSON';
  static const String copiedMarkdownReceiptToast =
      'Copied Markdown benchmark receipt to clipboard';
  static const String copiedJsonReceiptToast =
      'Copied JSON benchmark receipt to clipboard';
  static const String prefillTpsLabel = 'Prefill';
  static const String decodeTpsLabel = 'Decode';
  static const String ttftMsLabel = 'TTFT';
  static const String itlQuantilesLabel = 'ITL p10 / p50 / p90 / MPR';
  static const String gpuSaturationLabel = 'GPU Saturation';
  static const String residencyClassLabel = 'Residency Class';
  static const String streamModeLabel = 'Stream Mode';
  static const String moeCacheHitRateLabel = 'MoE Cache Hit Rate';
  static const String stackedPhaseBreakdownTitle = 'Stacked Phase Breakdown';

  // Onboarding Wizard Modal
  static const String onboardingCloseTooltip = 'Close';
  static const String onboardingPermissionsButton = 'Permissions';
  static const String onboardingApiKeyOptionalLabel = 'API Key (Optional)';
  static const String onboardingClassRResidentLabel = 'Vulkan GPU';
  static const String onboardingClassSStreamingLabel = 'CPU';
  static const String onboardingOfficialModelsShort = 'Models';
  static const String onboardingHuggingFaceShort = 'HF Hub';
  static const String onboardingLocalDiskShort = 'Local';
  static const String onboardingRemoteServerShort = 'Server';

  // Hugging Face Mirror Settings Dialog
  static const String hfMirrorSettingsTitle = 'Hugging Face Mirror Settings';
  static const String hfMirrorCloseTooltip = 'Close';
  static const String hfMirrorUrlLabel = 'Mirror URL';
  static const String hfMirrorUrlHint = 'e.g. https://hf-mirror.com';
  static const String hfMirrorTokenLabel = 'HF API Bearer Token';
  static const String hfMirrorTokenHint = 'hf_xxxxxxxxxxxxxxxxx';
  static const String hfMirrorSaveAndCloseAction = 'Save & Close';

  // Model Context Protocol (MCP) & Traffic Inspector
  static const String filterMcpTrafficPlaceholder =
      'Filter MCP traffic by server or method...';
  static const String noMcpTrafficRecorded = 'No MCP JSON-RPC traffic recorded';
  static const String mcpHealthConnected = 'connected';
  static const String mcpHealthReconnecting = 'reconnecting';
  static const String mcpHealthConnectionRefused = 'connection refused';
  static const String mcpHealthDisabled = 'disabled';
  static const String toolSingular = 'tool';
  static const String toolPlural = 'tools';
  static const String msSuffix = 'ms';
  static const String jsonRpcErrorKey = '"error":';
  static const String methodErrorSnippet = 'error';

  // Timeline, Branch Graph & Rewind Confirmation
  static const String filesCountSuffix = ' files';
  static const String singleFileCountSuffix = ' file';
  static const String branchesCountSuffix = ' branches';
  static const String singleBranchCountSuffix = ' branch';
  static const String turnPrefix = '#';
  static const String branchDeepLinkPrefix = 'ferrislm://branch/';

  // Code Review & Recent Changes
  static const String hunkSingular = 'hunk';
  static const String hunkPlural = 'hunks';
  static const String turnPrefixWithSpace = 'Turn #';
  static const String dotSeparatorWithSpaces = ' · ';
  static const String addCommentOnLinePrefix = 'Add Comment on Line ';
  static const String emptyLinePlaceholder = '(empty line)';
  static const String reviewFeedbackHint =
      'Enter review feedback or instruction...';
  static const String addCommentAction = 'Add';
  static const String diffAddedPrefix = '+';
  static const String diffRemovedPrefix = '-';
  static const String diffContextPrefix = ' ';

  // Trajectory Selection Toolbar & Message Turn Status Footer
  static const String selectionStatsPrefix = 'Selection · ';
  static const String wordSingular = 'word';
  static const String wordPlural = 'words';
  static const String charSingular = 'char';
  static const String charPlural = 'chars';
  static const String quoteTrajectoryAction = 'Quote Trajectory';
  static const String copySelectionAction = 'Copy';
  static const String searchWebAction = 'Search Web';
  static const String selectAllAction = 'Select All';
  static const String webSearchReadyPrefix = 'Web search ready: ';
  static const String selectOrDownloadModel = 'Select or Download Model';

  // Trajectory Link Chip & Web Citation Pill
  static const String trajectoryQuotePrefix = 'Trajectory Quote · ';
  static const String markdownLinkHeader =
      'Markdown Link (round-trip copy & paste):';
  static const String copyTextAction = 'Copy Text';
  static const String copyMarkdownLinkAction = 'Copy Markdown Link';
  static const String cleanReaderModeContent =
      'Clean Reader Mode content extracted from web source.';
  static const String sourceLabel = 'Source';
  static const String defaultWebDomain = 'web';
  static const String emDashSeparator = ' — ';

  // Stalled Runs Banner Card & Swarm Activity Pill
  static const String agentSwarmActivitySemanticsPrefix =
      'Agent Swarm Activity: ';
  static const String resumeAllStalledButtonKey = 'resume_all_stalled_btn';
  static const String swarmActivityPillKey = 'swarm_activity_pill';
  static const String resumeAllStalledTooltip =
      'Resume execution for all stalled runs';
  static const String openParenthesis = ' (';
  static const String closeParenthesis = ')';

  // Code Block View & Edit Branch Dialog
  static const String defaultCodeLanguage = 'code';
  static const String editBranchCancelButtonKey = 'edit_branch_cancel_btn';
  static const String editBranchConfirmButtonKey = 'edit_branch_confirm_btn';

  // Message Model Badge & Collapsed Turn Meta Chip
  static const String autoReasonLabel = 'Auto';
  static const String pinnedReasonLabel = 'Pinned';
  static const String defaultRoutingReason = 'default';
  static const String userPinnedRoutingReason = 'user_pinned';
  static const String runDetailsFallback = 'Run details';
  static const String actionsLabel = 'Actions';
  static const String turnStatisticsLabel = 'Turn Statistics';
  static const String tokenUnit = 'tok';

  // Ferris Avatar & Mascot
  static const String ferrisMascotAvatarLabel = 'Ferris Mascot Avatar';
  static const String ferrisAvatarTapKey = 'ferris_avatar_tap_key';

  // Resource Pill & Wire Resource Link
  static const String copyPathAction = 'Copy Path';
  static const String attachFileToComposerAction = 'Attach @file to Composer';
  static const String openInExternalEditorAction = 'Open in External Editor';
  static const String resourcePillTerminalCondensed = 'terminal';
  static const String resourcePillPythonCondensed = 'python';
  static const String resourcePillMenuPrefix = 'resource_pill_menu_';
  static const String resourcePillPrefix = 'resource_pill_';
  static const String resourcePillBadgePrefix = 'resource_pill_badge_';

  // Markdown Renderer
  static const String streamingMarkdownRendererKey =
      'streaming_markdown_renderer';
  static const String bulletPointPrefix = '• ';

  // Reasoning Card
  static const String reasoningCardTimestampKey = 'reasoning_card_timestamp';
  static const String reasoningCardToggleKey = 'reasoning_card_toggle';
  static const String reasoningCardReferenceKey = 'reasoning_card_ref_btn';

  // Empty Chat View
  static const String emptyChatPermissionsOnboardingButtonKey =
      'empty_chat_permissions_onboarding_button';
  static const String emptyChatOpenModelsButtonKey =
      'empty_chat_open_models_button';
  static const String emptyChatModelSetupCardKey =
      'empty_chat_model_setup_card';
  static const String emptyChatFitnessBadgesKey = 'empty_chat_fitness_badges';
  static const String emptyChatRecommendedFitBadgeKey =
      'empty_chat_recommended_fit_badge';
  static const String emptyChatFitBadgePrefix = 'empty_chat_fit_badge_';
  static const String emptyChatDownloadModelPrefix =
      'empty_chat_download_model_';
  static const String modelSetupPrefix = 'Model Setup (';
  static const String permissionsSandboxPrefix = 'Permissions & Sandbox (';
  static const String permissionsCompactPrefix = 'Permissions (';
  static const String setUpPrefix = 'Set Up ';
  static const String recommendedSuffix = ' (Recommended)';
  static const String downloadingPrefix = 'Downloading ';
  static const String viewInSettingsSuffix = ' · View in Settings';
  static const String allModelsAction = 'All models';
  static const String manageModelsLabel =
      ComposerAndCardActionConstants.manageModelsLabel;

  // CapabilityCheckBanner, DiskBudgetWidget & HfBrowserDownloadCard
  static const String capabilityCheckProbingKey = 'capability_check_probing';
  static const String capabilityCheckErrorKey = 'capability_check_error';
  static const String capabilityCheckRetryKey = 'capability_check_retry';
  static const String probingComputeCapabilities =
      'Checking device compute capabilities…';
  static const String capabilityProbeFailedPrefix = 'Capability probe failed: ';
  static const String retryAction = 'Retry';
  static const String diskBudgetCardKey = 'disk_budget_card';
  static const String diskBudgetStorageStatsErrorKey =
      'disk_budget_storage_stats_error';
  static const String diskBudgetSubtitle =
      'Local model storage quota and usage.';
  static const String diskBudgetLowStorageError =
      'Low storage: < 2 GB available.';
  static const String installedSuffix = ' installed';
  static const String hfBrowserDownloadCardKey = 'hf_browser_download_card';
  static const String hfBrowserSubtitle =
      'Discover and download open-weights models directly.';
  static const String activeDownloadsSubtitle =
      'Streaming models to local storage.';
  static const String hfOpfsVerifiedBadgeKey = 'hf_opfs_verified_badge';
  static const String hfBrowserVerdictBannerKey = 'hf_browser_verdict_banner';
  static const String hfAllowBestEffortOpfsButtonKey =
      'hf_allow_best_effort_opfs_button';
  static const String hfHubSortBarKey = 'hf_hub_sort_bar';
  static const String hfHubModalityBarKey = 'hf_hub_modality_bar';
  static const String hfHubSizeBarKey = 'hf_hub_size_bar';
  static const String hfHubExplorerResultsKey = 'hf_hub_explorer_results';
  static const String hfHubCardPrefix = 'hf_hub_card_';
  static const String hfQuickDownloadPrefix = 'hf_quick_download_';
  static const String hfFitBadgePrefix = 'hf_fit_';
  static const String hfHubSortMenuKey = 'hf_hub_sort_menu';
  static const String hfHubSizeMenuKey = 'hf_hub_size_menu';
  static const String hfCustomRepoToggleKey = 'hf_custom_repo_toggle';
  static const String hfHubCardTapPrefix = 'hf_hub_card_tap_';
  static const String pullModelAction = 'Download';
  static const String cachedLocallyBadge = 'Downloaded';
  static const String bestEffortOpfsEnabled =
      'Best-Effort Browser Cache Enabled';
  static const String useBestEffortOpfsCacheAction =
      'Use Best-Effort Browser Cache';
  static const String hfDownloadToOpfsButtonKey = 'hf_download_to_opfs_button';
  static const String hfOpfsDownloadProgressBarKey =
      'hf_opfs_download_progress_bar';
  static const String hfOpfsDownloadSpeedTextKey =
      'hf_opfs_download_speed_text';
  static const String hfOpfsDownloadEtaTextKey = 'hf_opfs_download_eta_text';
  static const String hfOpfsDownloadErrorTextKey =
      'hf_opfs_download_error_text';
  static const String hfRepoIdInputKey = 'hf_repo_id_input';
  static const String hfTokenInputKey = 'hf_token_input';
  static const String downloadDisabledPrefix = 'Download Disabled (';
  static const String downloadingToOpfsAction = 'Downloading to Browser Cache…';
  static const String downloadToOpfsAction = 'Download to Browser Cache';
  static const String storageGaugeCardKey = 'storage_gauge_card';
  static const String storageGaugeOpenAnalyzerButtonKey =
      'storage_gauge_open_analyzer_button';
  static const String inspectAndCleanSpaceAction = 'Inspect Storage';
  static const String contextWindowSelectorCardKey =
      'context_window_selector_card';
  static const String contextWindowChipPrefix = 'context_window_chip_';
  static const String hfMirrorDialogLoadingKey = 'hf_mirror_dialog_loading';
  static const String hfMirrorUrlFieldKey = 'hf_mirror_url_field';
  static const String hfMirrorTokenFieldKey = 'hf_mirror_token_field';
  static const String hfMirrorSaveButtonKey = 'hf_mirror_save_button';
  static const String themeSelectorCardKey = 'theme_selector_card';
  static const String themeModeChipPrefix = 'theme_mode_chip_';
  static const String privacyStatementDialogKey = 'privacy_statement_dialog';
  static const String privacyStatementOkButtonKey =
      'privacy_statement_ok_button';
  static const String backendPickerCardKey = 'backend_picker_card';

  // Memory Budget Card
  static const String memoryBudgetCardKey = 'settings_hardware_force_cpu_card';
  static const String memoryBudgetSliderKey = 'memory_budget_slider';
  static const String forceCpuSwitchKey = 'settings_force_cpu_switch';
  static const String maxRssDropdownKey = 'settings_resources_max_rss_gib';
  static const String vramHeadroomDropdownKey =
      'settings_resources_vram_headroom_mib';
  static const String classSChunkSizeDropdownKey =
      'settings_resources_class_s_chunk_size';
  static const String memoryHardwareTitle = 'Memory & Hardware';

  // Preset Manager
  static const String presetManagerCardKey = 'preset_manager_card';
  static const String presetChipPrefix = 'preset_chip_';

  // Permission Policy Manager
  static const String permissionPolicyCardKey = 'permission_policy_card';
  static const String permissionSwitchPrefix = 'permission_switch_';

  // Nerd Stats & Trace Export
  static const String traceExportDialogKey = 'trace_export_dialog';
  static const String traceExportCopyButtonKey = 'trace_export_copy_button';
  static const String traceExportCloseButtonKey = 'trace_export_close_button';
  static const String traceExportJsonPreviewKey = 'trace_export_json_preview';
  static const String inferenceSpeedPillKey = 'inference_speed_pill';
  static const String blockedMetricCardKeyPrefix = 'blocked_metric_card_';
  static const String blockedMetricStatusBadgeKeyPrefix =
      'blocked_metric_status_badge_';
  static const String metricTileKeyPrefix = 'metric_tile_';

  // MCP Servers & Agent Tools Config Cards
  static const String mcpServersConfigCardKey = 'mcp_servers_config_card';
  static const String agentToolsConfigCardKey = 'agent_tools_config_card';
  static const String pruneRedundantToolsButtonKey =
      'prune_redundant_agent_tools_button';
  static const String agentLockedKeysBannerKey =
      'agent_locked_keys_security_banner';
  static const String pythonEnableRequestsSwitchKey =
      'python_enable_requests_switch';
  static const String pythonEnableVfsSwitchKey = 'python_enable_vfs_switch';
  static const String allowAgentConfigEditSwitchKey =
      'allow_agent_config_edit_switch';

  // System Diagnostics Card
  static const String systemDiagnosticsCardKey = 'system_diagnostics_card';
  static const String systemDiagnosticsRunCheckButtonKey =
      'system_diagnostics_run_check_button';
  static const String systemDiagnosticsVulkanStatusBadgeKey =
      'system_diagnostics_vulkan_status_badge';
  static const String systemDiagnosticsStorageStatusBadgeKey =
      'system_diagnostics_storage_status_badge';
  static const String systemDiagnosticsVulkanWarningBannerKey =
      'system_diagnostics_vulkan_warning_banner';
  static const String systemDiagnosticsGpuRowKey = 'system_diagnostics_gpu_row';
  static const String systemDiagnosticsCpuRamRowKey =
      'system_diagnostics_cpu_ram_row';
  static const String systemDiagnosticsTierRowKey =
      'system_diagnostics_tier_row';

  // Trajectory Maintenance Card
  static const String trajectoryMaintenanceCardKey =
      'settings_trajectory_maintenance_card';
  static const String compressModeTileKeyPrefix = 'settings_compression_mode_';
  static const String artifactPolicyTileKeyPrefix = 'settings_artifact_policy_';
  static const String compressAgeDropdownKey =
      'settings_compress_after_days_dropdown';
  static const String retentionAgeDropdownKey =
      'settings_retention_days_dropdown';
  static const String preserveBookmarkedSwitchKey =
      'settings_preserve_bookmarked_switch';

  // Storage Retention & Snapshot Cadence Card
  static const String storageRetentionCardKey = 'storage_retention_card';
  static const String storageRetentionEncryptionBadgeKey =
      'storage_retention_encryption_badge';
  static const String storageRetentionDaysSelectorKey =
      'storage_retention_days_selector';
  static const String storageRetention7dKey = 'storage_retention_7d';
  static const String storageRetention30dKey = 'storage_retention_30d';
  static const String storageRetention90dKey = 'storage_retention_90d';
  static const String storageRetentionForeverKey = 'storage_retention_forever';
  static const String storageSnapshotCadenceSelectorKey =
      'storage_snapshot_cadence_selector';
  static const String storageSnapshot5tKey = 'storage_snapshot_5t';
  static const String storageSnapshot10tKey = 'storage_snapshot_10t';
  static const String storageSnapshot20tKey = 'storage_snapshot_20t';
  static const String storageRetentionErrorBannerKey =
      'storage_retention_error_banner';
  static const String storageRetentionProvenancePrefix = 'storage_provenance_';

  // Rust Config Overview Card
  static const String rustConfigOverviewCardKey = 'rust_config_overview_card';
  static const String rustConfigStoreDescriptionKey =
      'rust_config_store_description';
  static const String rustConfigExtTableKey = 'rust_config_ext_table';
  static const String rustConfigExtRowKeyPrefix = 'rust_config_ext_row_';
  static const String rustConfigExtUndeclaredPrefix = 'ext_undeclared_';
  static const String rustConfigTomlPreviewKey = 'rust_config_toml_preview';
  static const String rustConfigProvenancePrefix = 'rust_provenance_';

  // Progressive Disclosure Skills Card
  static const String skillsConfigCardKey = 'settings_skills_config_card';
  static const String skillsListKey = 'settings_skills_list';
  static const String skillTilePrefix = 'settings_skill_tile_';
  static const String skillAuditBadgePrefix = 'settings_skill_audit_badge_';
  static const String skillRemoveButtonPrefix = 'settings_skill_remove_button_';
  static const String skillsInstallUrlFieldKey =
      'settings_skills_install_url_field';
  static const String skillsInstallSlugFieldKey =
      'settings_skills_install_slug_field';
  static const String skillsInstallButtonKey = 'settings_skills_install_button';
  static const String skillsInstallGlobalSwitchKey =
      'settings_skills_install_global_switch';
  static const String skillsStatusTextKey = 'settings_skills_status_text';

  // Web Search & Browser Sandbox Card
  static const String webSandboxConfigCardKey =
      'settings_web_sandbox_config_card';
  static const String webSandboxBackendDropdownKey =
      'settings_web_sandbox_backend_dropdown';
  static const String webSandboxCdpUrlFieldKey =
      'settings_web_sandbox_cdp_url_field';
  static const String webSandboxUserDataDirFieldKey =
      'settings_web_sandbox_user_data_dir_field';
  static const String webSandboxAllowJsEvalSwitchKey =
      'settings_web_sandbox_allow_js_eval_switch';
  static const String webSandboxAllowExternalNavSwitchKey =
      'settings_web_sandbox_allow_external_nav_switch';
  static const String webSandboxSaveButtonKey =
      'settings_web_sandbox_save_button';
  static const String webSandboxStatusTextKey =
      'settings_web_sandbox_status_text';

  // Proactive Two-Stage Heartbeat Card
  static const String heartbeatConfigCardKey = 'settings_heartbeat_config_card';
  static const String heartbeatEnabledSwitchKey =
      'settings_heartbeat_enabled_switch';
  static const String heartbeatIntervalDropdownKey =
      'settings_heartbeat_interval_dropdown';
  static const String heartbeatRunNowButtonKey =
      'settings_heartbeat_run_now_button';
  static const String heartbeatReceiptTextKey =
      'settings_heartbeat_receipt_text';

  // Token Concurrency & Scheduling Ladder Card
  static const String schedulingConfigCardKey =
      'settings_scheduling_config_card';
  static const String schedulingQuantumTokensSliderKey =
      'scheduling_quantum_tokens_slider';
  static const String schedulingInteractiveWeightSliderKey =
      'scheduling_interactive_weight_slider';
  static const String schedulingBackgroundWeightSliderKey =
      'scheduling_background_weight_slider';
  static const String schedulingBulkWeightSliderKey =
      'scheduling_bulk_weight_slider';
  static const String schedulingMaxConcurrentRunsSelectorKey =
      'scheduling_max_concurrent_runs_selector';

  // Messaging Channels & Webhooks Card
  static const String channelsAndWebhooksCardKey =
      'settings_channels_and_webhooks_card';
  static const String webhookTilePrefix = 'settings_webhook_tile_';
  static const String webhookDeletePrefix = 'settings_webhook_delete_';
  static const String webhookNewHookIdFieldKey =
      'settings_webhook_new_hook_id_field';
  static const String webhookNewSecretFieldKey =
      'settings_webhook_new_secret_field';
  static const String webhookNewTargetConvFieldKey =
      'settings_webhook_new_target_conv_field';
  static const String webhookAddButtonKey = 'settings_webhook_add_button';
  static const String channelsWebhooksStatusTextKey =
      'settings_channels_webhooks_status_text';
  static const String channelRowPrefix = 'settings_channel_';
  static const String channelEnabledPrefix = 'settings_channel_enabled_';
  static const String channelTokenPrefix = 'settings_channel_token_';
  static const String channelAllowedUsersPrefix =
      'settings_channel_allowed_users_';
  static const String channelSavePrefix = 'settings_channel_save_';
  static const String channelWarningPrefix =
      'settings_channel_empty_allowlist_warning_';

  // Code Intelligence & Formatters Card
  static const String codeIntelligenceCardKey =
      'code_intelligence_settings_card';
  static const String codeIntelligenceLspEnabledSwitchKey =
      'code_intelligence_lsp_enabled_switch';
  static const String codeIntelligenceFormatOnSaveSwitchKey =
      'code_intelligence_format_on_save_switch';
  static const String codeIntelligenceEmptyLspBannerKey =
      'code_intelligence_empty_lsp_banner';
  static const String codeIntelligenceErrorBannerKey =
      'code_intelligence_error_banner';
  static const String codeIntelligenceLspRowPrefix =
      'code_intelligence_lsp_row_';
  static const String codeIntelligenceLspStatusPrefix =
      'code_intelligence_lsp_status_';
  static const String codeIntelligenceFormatterRowPrefix =
      'code_intelligence_formatter_row_';
  static const String codeIntelligenceFormatterStatusPrefix =
      'code_intelligence_formatter_status_';

  // Markdown Memory Vault & Persona Card
  static const String memoryVaultCardKey = 'settings_memory_vault_card';
  static const String memoryVaultPersonaSegmentedButtonKey =
      'memory_vault_persona_segmented_button';
  static const String memoryVaultPersonaTokenCountKey =
      'memory_vault_persona_token_count';
  static const String memoryVaultPersonaEditorFieldKey =
      'memory_vault_persona_editor_field';
  static const String memoryVaultSavePersonaButtonKey =
      'memory_vault_save_persona_button';
  static const String memoryVaultStatusNoteKey = 'memory_vault_status_note';
  static const String memoryVaultSearchFieldKey = 'memory_vault_search_field';
  static const String memoryVaultSearchHitPrefix = 'memory_vault_search_hit_';
  static const String memoryVaultTopicTilePrefix = 'memory_vault_topic_tile_';
  static const String memoryVaultDeleteTopicPrefix =
      'memory_vault_delete_topic_';
  static const String memoryVaultNewTopicKeyFieldKey =
      'memory_vault_new_topic_key_field';
  static const String memoryVaultNewTopicContentFieldKey =
      'memory_vault_new_topic_content_field';
  static const String memoryVaultAddTopicButtonKey =
      'memory_vault_add_topic_button';
  static const String memoryVaultEmptyTopicsBannerKey =
      'memory_vault_empty_topics_banner';
  static const String memoryVaultEmptySearchBannerKey =
      'memory_vault_empty_search_banner';

  // Notification Preferences Card
  static const String notificationPreferencesCardKey =
      'notification_preferences_card';
  static const String notificationPreferencesResetDefaultsKey =
      'notification_preferences_reset_defaults';
  static const String notificationPreferencesSystemSwitchKey =
      'notification_pref_system_switch';
  static const String notificationPreferencesSoundSwitchKey =
      'notification_pref_sound_switch';
  static const String notificationPreferencesBannerSwitchKey =
      'notification_pref_banner_switch';
  static const String notificationPreferencesErrorBannerKey =
      'notification_preferences_error_banner';

  // Model Hub Mirror & Transfer Parallelism Card
  static const String hubConfigCardKey = 'settings_hub_config_card';
  static const String hubPresetOfficialKey = 'hub_preset_official';
  static const String hubPresetHfMirrorKey = 'hub_preset_hf_mirror';
  static const String hubPresetCustomKey = 'hub_preset_custom';
  static const String hubEndpointFieldKey = 'hub_endpoint_field';
  static const String hubLegacyMirrorUrlFieldKey = 'hf_mirror_url_field';
  static const String hubEndpointErrorTextKey = 'hub_endpoint_error_text';
  static const String hubParallelismSliderKey = 'hub_parallelism_slider';
  static const String hubTokenFieldKey = 'hub_token_field';
  static const String hubLegacyBearerTokenFieldKey = 'hf_bearer_token_field';
  static const String hubTokenObscureButtonKey = 'hub_token_obscure_button';
  static const String hubTokenStatusBadgeKey = 'hub_token_status_badge';

  // Keyboard & Editor Keybindings Card
  static const String keybindingsSettingsCardKey = 'keybindings_settings_card';
  static const String keybindingsResetDefaultsKey =
      'keybindings_reset_defaults';
  static const String keybindingsVimModeSwitchKey =
      'keybindings_vim_mode_switch';
  static const String keybindingsLeaderKeyFieldKey =
      'keybindings_leader_key_field';
  static const String keybindingsShortcutReferenceTableKey =
      'keybindings_shortcut_reference_table';
  static const String keybindingsErrorBannerKey =
      'keybindings_settings_error_banner';
  static const String keybindingsLeaderPresetPrefix =
      'keybindings_leader_preset_';

  // Allowed Models Card
  static const String allowedModelsCardKey = 'settings_allowed_models_card';
  static const String allowedModelsCatalogueLoadingKey =
      'allowed_models_catalogue_loading';
  static const String allowedModelsCatalogueEmptyKey =
      'allowed_models_catalogue_empty';
  static const String allowedModelTogglePrefix = 'allowed_model_toggle_';
  static const String allowedModelsCatalogueErrorKey =
      'allowed_models_catalogue_error';
  static const String allowedModelsCatalogueRetryKey =
      'allowed_models_catalogue_retry';

  // Default Session Mode Card
  static const String defaultSessionModeCardKey =
      'settings_default_session_mode_card';
  static const String defaultSessionModeTilePrefix = 'default_session_mode_';

  // Config Load State Banner
  static const String configLoadLoadingKey = 'settings_config_loading';
  static const String configLoadFailedKey = 'settings_config_load_failed';
  static const String configLoadApplyFailedKey = 'settings_config_apply_failed';
  static const String configLoadRetryButtonKey = 'settings_config_retry_button';

  static const String configLoadLoadingLabel = 'Loading configuration…';
  static const String configLoadFailedTitle = 'Settings are not being saved';
  static const String configLoadApplyFailedTitle = 'Last change was rejected';
  static const String configLoadRetryAction = 'Retry';
  static const String configLoadDismissAction = 'Dismiss';

  // Schedule Script Task Dialog
  static const String scheduleScriptDialogKey = 'schedule_script_dialog';
  static const String scheduleScriptPathFieldKey = 'schedule_script_path_field';
  static const String scheduleScriptPresetPrefix = 'schedule_script_preset_';
  static const String scheduleLabelFieldKey = 'schedule_label_field';
  static const String scheduleModeSelectorKey = 'schedule_mode_selector';
  static const String scheduleDelayFieldKey = 'schedule_delay_field';
  static const String scheduleCronFieldKey = 'schedule_cron_field';
  static const String scheduleSubmitButtonKey = 'schedule_submit_button';

  static const String scheduleScriptTaskTitle = 'Schedule Script Task';
  static const String scheduleScriptPathLabel = 'Script file path';
  static const String scheduleScriptPathHint = 'e.g. analysis_pipeline.py';
  static const String scheduleScriptPathRequired = 'Script path is required';
  static const String scheduleLabelFieldLabel = 'Label';
  static const String scheduleLabelRequired = 'Label is required';
  static const String scheduleDelayFieldLabel = 'Delay (seconds)';
  static const String scheduleCronFieldLabel = 'Cron expression';
  static const String scheduleCronHelperText =
      'minute hour day-of-month month day-of-week';
  static const String scheduleDelayValidationPrefix =
      'Enter a whole number of seconds ≥ ';
  static const String scheduleCronValidationMessage =
      'Cron expressions need exactly 5 fields';

  // Tune Assistant Sheet
  static const String tuneAssistantSheetKey = 'tune_assistant_sheet';
  static const String tuneAssistantPresetOptionPrefix = 'tune_preset_option_';
  static const String tuneAssistantTemperatureSliderKey =
      'tune_temperature_slider';
  static const String tuneAssistantTopPSliderKey = 'tune_top_p_slider';
  static const String tuneAssistantMaxTokensSliderKey =
      'tune_max_tokens_slider';
  static const String tuneAssistantSeedFieldKey = 'tune_seed_field';
  static const String tuneAssistantRandomizeSeedButtonKey =
      'tune_randomize_seed_button';
  static const String tuneAssistantCloseButtonKey =
      'tune_assistant_close_button';

  // SSH Keys & Git Clone Sheet
  static const String sshKeysSettingsSheetKey = 'ssh_keys_settings_sheet';
  static const String sshSheetCloseButtonKey = 'ssh_sheet_close_button';
  static const String sshVaultStatusBannerKey = 'ssh_vault_status_banner';
  static const String sshTransportModeSelectorKey =
      'ssh_transport_mode_selector';
  static const String sshKeyLabelFieldKey = 'ssh_key_label_field';
  static const String sshKeyHostsFieldKey = 'ssh_key_hosts_field';
  static const String sshPickKeyFileButtonKey = 'ssh_pick_key_file_button';
  static const String sshPasteClipboardButtonKey = 'ssh_paste_clipboard_button';
  static const String sshPrivateKeyPemFieldKey = 'ssh_private_key_pem_field';
  static const String sshImportPrivateKeyButtonKey =
      'ssh_import_private_key_button';
  static const String sshGenerateEd25519ButtonKey =
      'ssh_generate_ed25519_button';
  static const String sshCopyPubkeyPrefix = 'copy_pubkey_';
  static const String sshDeleteKeyPrefix = 'delete_ssh_key_';
  static const String sshCloneUrlPreviewFieldKey =
      'ssh_clone_url_preview_field';
  static const String sshExecuteCloneButtonKey = 'ssh_execute_clone_button';
  static const String sshCloneReadinessLabelKey = 'ssh_clone_readiness_label';

  static const String sshSheetTitle = 'SSH Keys & Git Clone';
  static const String sshSheetCloseTooltip = 'Close';
  static const String sshSheetPrivacyNote =
      'Private keys are stored in the write-only vault. The agent cannot read private keys.';
  static const String sshKeyLabelFieldLabel = 'Key Label';
  static const String sshKeyLabelFieldHint = 'GitHub Personal Key';
  static const String sshAllowedHostsFieldLabel = 'Allowed SSH Hosts';
  static const String sshAllowedHostsFieldHint = 'github.com, gitlab.com';
  static const String sshPickKeyFileAction = 'Pick Key File';
  static const String sshPasteFromClipboardAction = 'Paste from Clipboard';
  static const String sshPrivateKeyPemFieldLabel = 'Private Key (PEM)';
  static const String sshPrivateKeyPemFieldHint =
      '-----BEGIN OPENSSH PRIVATE KEY-----';
  static const String sshImportPrivateKeyAction = 'Import Private Key';
  static const String sshGenerateEd25519KeyAction = 'Generate Ed25519 Key';
  static const String sshCopyPublicKeyAction = 'Copy Public Key';
  static const String sshCopyPublicKeyCompactAction = 'Copy';
  static const String sshRemoveKeyTooltip = 'Remove key';
  static const String sshNoKeysSavedNotice =
      'No SSH keys saved yet. Generate an Ed25519 key or import a key above.';
  static const String sshCloneSectionTitle = 'Clone Repository into Workspace';
  static const String sshCloneRemoteUrlFieldLabel =
      'SSH or HTTPS Git Remote URL';
  static const String sshCloneRemoteUrlFieldHint =
      'git@github.com:org/repo.git';
  static const String sshCloneRepositoryAction = 'Clone Repository';
  static const String sshCloneEnterValidUrlHint =
      'Enter a valid SSH URL (git@github.com:org/repo.git) or HTTPS URL (https://github.com/org/repo.git).';

  static String sshSavedKeysHeader(int count) => 'Saved SSH Keys ($count)';
  static String sshSavedKeyRowTitle(String label, String algoLabel) =>
      '$label ($algoLabel)';
  static String sshSavedKeyRowMeta(String fingerprint, List<String> hosts) =>
      '$fingerprint • Hosts: ${hosts.join(", ")}';
  static String sshCloneReadyHttpsText(String repoName, String canonicalUri) =>
      'Ready to clone "$repoName" via Smart-HTTPS PACKv2 ($canonicalUri).';
  static String sshCloneReadySshText(
    String repoName,
    String transportLabel,
    String keyLabel,
    String fingerprint,
  ) =>
      'Ready to clone "$repoName" via $transportLabel using key "$keyLabel" ($fingerprint).';
  static String sshCloneWebSshHintText(String repoName, String host) =>
      'Direct SSH sockets for "$repoName" ($host) require the Desktop or Mobile app. In the browser, use a CORS-enabled HTTPS Git URL or import files directly.';
  static String sshCloneWebSocketBlockedText(String host) =>
      'Direct Git socket connections to $host are blocked by browser sandbox rules. Use the Desktop or Mobile app for SSH/Git cloning, or import workspace files directly.';
  static String sshCloneNoMatchingKeyText(String host) =>
      'No in-app key matches "$host" yet (import or generate a key above).';

  // TTS Response Mode Card
  static const String ttsResponseModeCardKey =
      'settings_tts_response_mode_card';
  static const String ttsModeTilePrefix = 'tts_mode_';

  // Autoresume Policy Card
  static const String autoresumeCardKey = 'settings_autoresume_card';
  static const String autoresumeTilePrefix = 'settings_autoresume_';
  static const String autoresumeTitle = 'Autoresume';
  static const String autoresumeSubtitle =
      'What is restored when the app comes back after a reload, quit or crash. '
      'Applies to the next start and is saved to your configuration.';
  static const String autoresumePendingHint =
      'Waiting for the configuration snapshot…';
}
