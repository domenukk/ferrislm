import 'package:flutter/foundation.dart';

import 'string_constants.dart';

/// Centralized semantic constants, keys, and display strings for Agent settings cards:
/// - [AgentLoopTunablesCard]
/// - [WorkspaceInstructionsAndHooksCard]
@immutable
abstract final class AgentSettingsConstants {
  // AgentLoopTunablesCard Keys
  static const String agentLoopTunablesCardKey = 'agent_loop_tunables_card';
  static const String agentLoopResetDefaultsKey =
      'agent_loop_tunables_reset_defaults';
  static const String agentMaxTurnStepsSliderKey =
      'agent_max_turn_steps_slider';
  static const String agentMaxTurnStepsDecrementKey =
      'agent_max_turn_steps_decrement';
  static const String agentMaxTurnStepsIncrementKey =
      'agent_max_turn_steps_increment';
  static const String agentMaxTurnStepsValueKey = 'agent_max_turn_steps_value';
  static const String agentToolTimeoutSliderKey =
      'agent_tool_timeout_secs_slider';
  static const String agentToolTimeoutDecrementKey =
      'agent_tool_timeout_secs_decrement';
  static const String agentToolTimeoutIncrementKey =
      'agent_tool_timeout_secs_increment';
  static const String agentToolTimeoutValueKey =
      'agent_tool_timeout_secs_value';
  static const String agentAsyncThresholdSliderKey =
      'agent_async_upgrade_threshold_ms_slider';
  static const String agentAsyncThresholdDecrementKey =
      'agent_async_upgrade_threshold_ms_decrement';
  static const String agentAsyncThresholdIncrementKey =
      'agent_async_upgrade_threshold_ms_increment';
  static const String agentAsyncThresholdValueKey =
      'agent_async_upgrade_threshold_ms_value';
  static const String agentLoopTunablesErrorBannerKey =
      'agent_loop_tunables_error_banner';

  // AgentLoopTunablesCard Labels
  static const String agentTunablesCardTitle = 'Agent Loop & Tool Execution';
  static const String agentTunablesCardCompactTitle = 'Agent Loop';
  static const String agentTunablesCardSubtitle =
      'Step limits, command timeouts, and background thresholds.';
  static const String agentTunablesResetLabel = 'Reset Defaults';
  static const String agentTunablesResetCompactLabel = 'Reset';
  static const String maxTurnStepsLabel = 'Max Turn Steps';
  static const String maxTurnStepsCompactLabel = 'Max Turn Steps';
  static const String maxTurnStepsCaption =
      'Maximum reasoning and tool-call steps per turn';
  static const String toolTimeoutLabel = 'Tool Execution Timeout';
  static const String toolTimeoutCompactLabel = 'Tool Timeout';
  static const String toolTimeoutCaption =
      'Maximum duration in seconds for a single tool call';
  static const String asyncThresholdLabel = 'Background Task Threshold';
  static const String asyncThresholdCompactLabel = 'Background Threshold';
  static const String asyncThresholdCaption =
      'Wait time in milliseconds before moving a command to the background';
  static const String tooltipDecreaseSteps = 'Decrease max turn steps';
  static const String tooltipIncreaseSteps = 'Increase max turn steps';
  static const String tooltipDecreaseTimeout = 'Decrease tool timeout';
  static const String tooltipIncreaseTimeout = 'Increase tool timeout';
  static const String tooltipDecreaseAsync = 'Decrease async upgrade threshold';
  static const String tooltipIncreaseAsync = 'Increase async upgrade threshold';

  // WorkspaceInstructionsAndHooksCard Keys
  static const String workspaceInstructionsCardKey =
      'workspace_instructions_and_hooks_card';
  static const String workspaceInstructionsSectionKey =
      'workspace_instructions_section';
  static const String workspaceHooksSectionKey = 'workspace_hooks_section';
  static const String workspaceInstructionsEmptyKey =
      'workspace_instructions_empty_state';
  static const String workspaceHooksEmptyKey = 'workspace_hooks_empty_state';
  static const String workspaceHooksAddButtonKey = 'workspace_hooks_add_button';
  static const String workspaceHooksAddDialogKey = 'workspace_hooks_add_dialog';
  static const String workspaceHooksEventDropdownKey =
      'workspace_hooks_event_dropdown';
  static const String workspaceHooksPolicyDropdownKey =
      'workspace_hooks_policy_dropdown';
  static const String workspaceHooksCommandFieldKey =
      'workspace_hooks_command_field';
  static const String workspaceHooksConfirmButtonKey =
      'workspace_hooks_confirm_button';
  static const String workspaceHooksCancelButtonKey =
      'workspace_hooks_cancel_button';

  static String hookItemKey(int index) => 'workspace_hook_item_$index';
  static String hookRemoveKey(int index) => 'workspace_hook_remove_$index';
  static String instructionItemKey(int index) =>
      'workspace_instruction_item_$index';

  // WorkspaceInstructionsAndHooksCard Labels
  static const String workspaceInstructionsCardTitle =
      'Workspace Instructions & Hooks';
  static const String workspaceInstructionsCardCompactTitle =
      'Instructions & Hooks';
  static const String workspaceInstructionsCardSubtitle =
      'Discovered CLAUDE.md and AGENTS.md files plus event hooks';
  static const String workspaceInstructionsSectionTitle =
      'Workspace Instructions';
  static const String workspaceHooksSectionTitle = 'Lifecycle Hooks';
  static const String workspaceInstructionsEmptyText =
      'No workspace instruction files discovered (CLAUDE.md, AGENTS.md, .cursor/rules/*.mdc).';
  static const String workspaceHooksEmptyText =
      'No lifecycle hooks configured. Add a hook to execute commands on agent events.';
  static const String workspaceHooksAddButtonLabel = 'Add Hook';
  static const String workspaceHooksAddDialogTitle = 'Add Lifecycle Hook';
  static const String workspaceHooksEventLabel = 'Event';
  static const String workspaceHooksPolicyLabel = 'Error Policy';
  static const String workspaceHooksCommandLabel = 'Command';
  static const String workspaceHooksCommandHint =
      'e.g. ./scripts/verify_tool.sh';
  static const String workspaceHooksCommandEmptyError =
      'Hook command cannot be empty';
  static const String workspaceHooksCancelButtonLabel = 'Cancel';
  static const String tooltipRemoveHook = 'Remove hook';

  // PermissionsOnboardingPanel Keys
  static const String onboardingPermissionsCardKey =
      'onboarding_permissions_card';
  static const String onboardingResetStrictButtonKey =
      'onboarding_reset_strict_permissions_button';
  static const String onboardingGrantRecommendedButtonKey =
      'onboarding_grant_recommended_permissions_button';
  static const String onboardingPostureSummaryBannerKey =
      'onboarding_permission_posture_summary_banner';
  static const String onboardingActiveCapabilitiesBadgeKey =
      'onboarding_active_capabilities_count_badge';
  static const String onboardingPostureSelectorKey =
      'onboarding_permission_posture_selector';
  static const String onboardingPermMicrophoneSwitchKey =
      'onboarding_perm_microphone_switch';
  static const String onboardingPermBackgroundSwitchKey =
      'onboarding_perm_background_switch';
  static const String onboardingPermCameraMediaTileKey =
      'onboarding_perm_camera_media_tile';
  static const String onboardingPermCameraMediaButtonKey =
      'onboarding_perm_camera_media_button';
  static const String onboardingPermFilesystemSwitchKey =
      'onboarding_perm_filesystem_switch';
  static const String onboardingAddWorkspaceDirFieldKey =
      'onboarding_add_workspace_dir_field';
  static const String onboardingAddWorkspaceDirButtonKey =
      'onboarding_add_workspace_dir_button';
  static const String onboardingHardDenylistNoticeKey =
      'onboarding_hard_denylist_notice';
  static const String onboardingPermPythonVfsSwitchKey =
      'onboarding_perm_python_vfs_switch';
  static const String onboardingPermPythonRequestsSwitchKey =
      'onboarding_perm_python_requests_switch';
  static const String onboardingPermShellSwitchKey =
      'onboarding_perm_shell_switch';
  static const String onboardingPermInternalShellSwitchKey =
      'onboarding_perm_internal_shell_switch';
  static const String onboardingPermWebSearchSwitchKey =
      'onboarding_perm_web_search_switch';
  static const String onboardingPermNetworkQuarantineSwitchKey =
      'onboarding_perm_network_quarantine_switch';
  static const String onboardingPermAgentConfigEditSwitchKey =
      'onboarding_perm_agent_config_edit_switch';
  static const String permissionsOnboardingSheetKey =
      'permissions_onboarding_sheet';
  static const String permissionsOnboardingCloseButtonKey =
      'permissions_onboarding_close_button';
  static const String permissionsOnboardingCompleteButtonKey =
      'permissions_onboarding_complete_button';

  static String onboardingPostureKey(String name) => 'onboarding_posture_$name';
  static String onboardingQuickDirKey(String dir) =>
      'onboarding_quick_dir_$dir';
  static String onboardingQuickCmdKey(String cmd) =>
      'onboarding_quick_cmd_$cmd';

  // PermissionsOnboardingPanel Labels
  static const String permissionsCardTitle = 'Permissions & Sandbox';
  static const String permissionsCardSubtitle =
      'Choose a preset or customize individual access controls.';
  static const String resetStrictLabel = 'Strict Sandbox';
  static const String grantRecommendedLabel = 'Grant Recommended';
  static const String sectionDeviceTitle = 'Device';
  static const String sectionFilesystemTitle = 'Workspace';
  static const String sectionPythonShellTitle = 'Execution';
  static const String sectionNetworkPolicyTitle = 'Network';
  static const String allowedWorkspaceDirsLabel =
      'Allowed Workspace Directories';
  static const String addWorkspaceDirHint = '/path/to/project/workspace';
  static const String addDirectoryButtonLabel = 'Add Directory';
  static const String addDirectoryCompactLabel = 'Add';
  static const String preGrantMediaButtonLabel = 'Pre-Grant';
  static const String microphoneTitle = 'Microphone & Voice Dictation';
  static const String microphoneSubtitle =
      'Voice dictation and spoken responses.';
  static const String backgroundServiceTitle = 'Background Execution';
  static const String backgroundServiceSubtitle =
      'Keep turns running when switching apps and notify on completion.';
  static const String cameraMediaTitle = 'Camera & Media Library';
  static const String cameraMediaSubtitle =
      'Requested when attaching photos, video, or media files.';
  static const String filesystemReadWriteTitle =
      'Workspace Filesystem Read & Write';
  static const String filesystemReadWriteSubtitle =
      'Read, write, and patch files inside allowed workspace folders.';
  static const String pythonVfsTitle = 'Python Workspace File Access';
  static const String pythonVfsSubtitle =
      'Read and edit workspace files from Python scripts.';
  static const String pythonRequestsTitle = 'Python Outbound HTTP';
  static const String pythonRequestsSubtitle =
      'Outbound HTTP requests from Python scripts.';
  static const String shellExecutionTitle = 'Sandboxed Shell Execution';
  static const String shellExecutionSubtitle =
      'Run approved terminal commands with confirmation.';
  static const String internalShellTitle = 'Built-in Virtual Shell';
  static const String internalShellSubtitle =
      'Run shell pipelines inside the virtual shell instead of host OS processes.';
  static const String webSearchTitle = 'Web Search & Network Access';
  static const String webSearchSubtitle =
      'Search the web and fetch documentation URLs.';
  static const String networkQuarantineTitle = 'Local Network Protection';
  static const String networkQuarantineSubtitle =
      'Block private LAN, loopback, and cloud metadata endpoints.';
  static const String agentConfigEditTitle = 'Configuration Proposals';
  static const String agentConfigEditSubtitle =
      'Propose configuration updates (requires confirmation).';
  static const String permissionsSheetTitle = 'Permissions & Sandbox Setup';
  static const String permissionsSheetTitleCompact = 'Permissions';
  static const String permissionsSheetApplyButtonLabel = 'Apply & Finish';
  static const String permissionsSheetIntroText =
      'Choose what ferrisLM can access on your device and in your workspace.';

  static String activePostureTitle(String badgeLabel) => 'Preset: $badgeLabel';
  static String activeCapabilitiesCountLabel(int active, int total) =>
      '$active/$total capabilities';
  static String alwaysBlockedForSafetyText(Iterable<String> paths) =>
      'Always blocked for safety: ${paths.join(", ")}';

  // PolicySettingsScreen Keys & Labels
  static const String policyOpenSecurityButtonKey =
      'policy_open_security_allowlists_button';
  static const String policySaveConfigButtonKey = 'policy_save_config_button';
  static const String policyResourceLimitsCardKey =
      'policy_resource_limits_card';
  static const String policyMaxMemorySliderKey = 'policy_max_memory_mb_slider';
  static const String policyMaxPythonSuspensionsSliderKey =
      'policy_max_python_suspensions_slider';
  static const String policyMaxTraversalEntriesSliderKey =
      'policy_max_traversal_entries_slider';
  static const String policyClassDefaultsCardKey = 'policy_class_defaults_card';
  static const String policyToolOverridesCardKey = 'policy_tool_overrides_card';

  static String policyClassSegmentKey(String key) =>
      'policy_class_segment_$key';
  static String policyToolSegmentKey(String key) => 'policy_tool_segment_$key';
  static String policyClassOptionKey(String classKey, String option) =>
      'policy_class_${classKey}_opt_$option';
  static String policyToolOptionKey(String toolKey, String option) =>
      'policy_tool_${toolKey}_opt_$option';

  static const String policyScreenTitle = 'Policy Decisions & Limits';
  static const String policyScreenCompactTitle = 'Policy & Limits';
  static const String policySandboxTooltip = 'Sandbox & Allowlists';
  static const String resourceLimitsTitle = 'Memory & Execution Limits';
  static const String resourceLimitsSubtitle =
      'Memory and step limits for Python scripts, shell commands, and file search.';
  static const String classDefaultsTitle = 'Permission Class Defaults';
  static const String classDefaultsSubtitle =
      'Default policies applied before per-tool overrides. Untrusted network inputs require confirmation before file writes or shell commands.';
  static const String toolOverridesTitle = 'Per-Tool Policy Overrides';
  static const String toolOverridesSubtitle =
      'Applies to direct tool calls and tools called from Python scripts.';

  static String policyMaxMemoryLabel(int mb) =>
      'Max Tool & Script RAM Cap: $mb MiB';
  static String policyMaxMemoryBadge(int mb) => '$mb MiB';
  static String policyMaxPythonSuspensionsLabel(int calls) =>
      'Max Python Tool Calls: $calls calls/script';
  static String policyMaxPythonSuspensionsBadge(int calls) => '$calls calls';
  static String policyMaxTraversalEntriesLabel(int entries) =>
      'Max Recursive Find Entries: $entries entries';
  static String policyMaxTraversalEntriesBadge(int entries) => '$entries';

  // SecurityPermissionsScreen Keys & Labels
  static const String securityScreenTitle =
      StringConstants.securityPermissionsTitle;
  static const String securityScreenCompactTitle = 'Security & Allowlists';
  static const String securityOpenPolicyButtonKey =
      'security_open_policy_decisions_button';
  static const String securityOpenPolicyLabel = 'Tool Permissions & Caps';
  static const String securityOpenPolicyCompactLabel = 'Policies';
  static const String securitySaveConfigButtonKey =
      'security_save_config_button';

  static const String filesystemAllowlistCardKey =
      'security_filesystem_allowlist_card';
  static const String filesystemAllowlistTitle = 'Filesystem Path Allowlists';
  static const String filesystemAllowlistSubtitle =
      'Files and directories auto-approved without a prompt:';
  static const String filesystemAllowlistEmpty =
      'No external paths allowlisted yet.';
  static const String addAllowedDirectoryButtonKey =
      'security_add_allowed_directory_button';
  static const String addAllowedFileButtonKey =
      'security_add_allowed_file_button';
  static const String addAllowedDirectoryTooltip = 'Add Allowed Directory';
  static const String addAllowedFileTooltip = StringConstants.addPathAllowlist;

  static const String shellAllowlistCardKey = 'security_shell_allowlist_card';
  static const String shellAllowlistTitle = 'Desktop Shell Command Allowlists';
  static const String addShellPatternButtonKey =
      'security_add_shell_pattern_button';
  static const String shellToggleSwitchKey = 'security_shell_toggle_switch';

  static const String networkSecurityCardKey = 'security_network_policy_card';
  static const String networkSecurityTitle = 'Local Network Policy';
  static const String networkSecuritySubtitle =
      'Allow outbound requests to local LAN addresses (10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16). Loopback and cloud metadata stay blocked.';
  static const String lanAccessSwitchKey = 'security_lan_access_switch';

  static const String hardDenylistCardKey = 'security_hard_denylist_card';
  static const String hardDenylistTitle = 'Protected System Directories';
  static const String hardDenylistSubtitle =
      'These sensitive directories are always blocked:';

  static const String addDirectoryDialogTitle = 'Add Directory Prefix';
  static const String addFileDialogTitle = 'Add File to Allowlist';
  static const String addDirectoryHint = '~/Projects/scratch';
  static const String addFileHint = '~/Documents/report.md';
  static const String addPathFieldKey = 'security_add_path_dialog_field';
  static const String addPathConfirmKey = 'security_add_path_dialog_confirm';
  static const String addPathCancelKey = 'security_add_path_dialog_cancel';
  static const String addShellPatternFieldKey =
      'security_add_shell_pattern_dialog_field';
  static const String addShellPatternConfirmKey =
      'security_add_shell_pattern_dialog_confirm';
  static const String addShellPatternCancelKey =
      'security_add_shell_pattern_dialog_cancel';
  static const String pathRequiredError = 'Path cannot be empty';
  static const String patternRequiredError = 'Pattern cannot be empty';

  static String removeAllowlistFileButtonKey(String path) =>
      'security_remove_file_${path.hashCode}';
  static String removeAllowlistDirectoryButtonKey(String dir) =>
      'security_remove_dir_${dir.hashCode}';
  static String removeShellPatternButtonKey(String pat) =>
      'security_remove_pattern_${pat.hashCode}';
  static String denylistChipKey(String path) =>
      'security_denylist_chip_${path.hashCode}';

  // SettingsScreen & Category Navigation Keys & Labels
  static const String settingsBackButtonKey = 'settings_back_button';
  static const String settingsOpenModelsButtonKey =
      'settings_open_models_button';
  static const String settingsExportImportButtonKey =
      'settings_export_import_button';
  static const String settingsLaunchOnboardingButtonKey =
      'settings_launch_onboarding_button';
  static const String settingsCategoryLeftPaneKey =
      'settings_category_left_pane';
  static const String settingsSearchFieldKey = 'settings_search_field';
  static const String settingsSearchClearButtonKey =
      'settings_search_clear_button';
  static const String settingsSearchEmptyKey = 'settings_search_empty';

  static const String settingsBackTooltip = 'Back';
  static const String settingsScreenCompactTitle = 'Settings';
  static const String settingsExportImportTooltip = 'Export / Import App State';
  static const String settingsSetupButtonLabel = 'Setup';
  static const String settingsLaunchOnboardingTooltip = 'Run setup wizard';
  static const String settingsSearchTwoPaneHint = 'Search...';
  static String matchingSettingsHeader(int count) =>
      'Matching Settings ($count)';

  // ConnectionSnippetView Keys & Labels
  static const String connectionSnippetReadyKey =
      'settings_connection_snippet_ready';
  static const String connectionSnippetNeedsKeyKey =
      'settings_connection_snippet_needs_key';
  static const String connectionSnippetCreateKeyActionKey =
      'settings_create_api_key_action';

  static const String defaultCreateKeyAction = 'Create API Key';
  static const String connectionSnippetCreateKeyLabel = 'Create API Key';
  static const String connectionSnippetNeedsKeyTitle = 'No API Key Configured';
  static const String connectionSnippetNeedsKeySubtitle =
      'Create a named API key before copying client connection snippets.';
  static String connectionSnippetReadyTitle(String keyName) =>
      'Authenticated Endpoint ($keyName)';
  static String connectionSnippetExportCommand(String url) =>
      'export OPENAI_BASE_URL="$url/v1"';
}
