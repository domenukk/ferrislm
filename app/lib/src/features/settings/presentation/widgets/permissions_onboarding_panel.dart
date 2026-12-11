import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/agent_settings_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/services/runtime_permission_service.dart';
import '../../models/builtin_tool_name.dart';
import '../../models/settings_state.dart';
import '../../providers/agent_config_provider.dart';
import '../../providers/settings_provider.dart';
import 'permissions_onboarding_sheet.dart';
import 'permissions_onboarding_types.dart';
import 'permissions_posture_card.dart';
import 'permissions_sandbox_sections.dart';

export 'permissions_onboarding_sheet.dart';
export 'permissions_onboarding_types.dart';
export 'permissions_posture_card.dart';
export 'permissions_sandbox_sections.dart';

/// Comprehensive, modular Permissions & Sandbox Onboarding panel used in
/// [PermissionsOnboardingSheet] and [EmptyChatView].
class PermissionsOnboardingPanel extends ConsumerStatefulWidget {
  const PermissionsOnboardingPanel({
    this.workspaceDirController,
    this.flat = false,
    super.key,
  });

  static const Key cardKey =
      Key(AgentSettingsConstants.onboardingPermissionsCardKey);
  static const Key resetStrictKey =
      Key(AgentSettingsConstants.onboardingResetStrictButtonKey);
  static const Key grantRecommendedKey =
      Key(AgentSettingsConstants.onboardingGrantRecommendedButtonKey);
  static const Key summaryBannerKey = PermissionsPostureCard.summaryBannerKey;
  static const Key capabilitiesCountKey =
      PermissionsPostureCard.capabilitiesCountKey;
  static const Key postureSelectorKey =
      PermissionsPostureCard.postureSelectorKey;
  static const Key micSwitchKey = DeviceCapabilitiesSection.micSwitchKey;
  static const Key backgroundSwitchKey =
      DeviceCapabilitiesSection.backgroundSwitchKey;
  static const Key cameraMediaTileKey =
      DeviceCapabilitiesSection.cameraMediaTileKey;
  static const Key cameraMediaButtonKey =
      DeviceCapabilitiesSection.cameraMediaButtonKey;
  static const Key filesystemSwitchKey =
      FilesystemSandboxSection.filesystemSwitchKey;
  static const Key addWorkspaceDirFieldKey =
      FilesystemSandboxSection.addWorkspaceDirFieldKey;
  static const Key addWorkspaceDirButtonKey =
      FilesystemSandboxSection.addWorkspaceDirButtonKey;
  static const Key hardDenylistNoticeKey =
      FilesystemSandboxSection.hardDenylistNoticeKey;
  static const Key pythonVfsSwitchKey =
      PythonShellSandboxSection.pythonVfsSwitchKey;
  static const Key pythonRequestsSwitchKey =
      PythonShellSandboxSection.pythonRequestsSwitchKey;
  static const Key shellSwitchKey = PythonShellSandboxSection.shellSwitchKey;
  static const Key internalShellSwitchKey =
      PythonShellSandboxSection.internalShellSwitchKey;
  static const Key webSearchSwitchKey = NetworkPolicySection.webSearchSwitchKey;
  static const Key networkQuarantineSwitchKey =
      NetworkPolicySection.networkQuarantineSwitchKey;
  static const Key agentConfigEditSwitchKey =
      NetworkPolicySection.agentConfigEditSwitchKey;

  static Key postureKey(PermissionOnboardingPosture posture) =>
      PermissionsPostureCard.postureKey(posture);
  static Key quickDirKey(String dir) =>
      FilesystemSandboxSection.quickDirKey(dir);
  static Key quickCmdKey(String cmd) =>
      PythonShellSandboxSection.quickCmdKey(cmd);

  final TextEditingController? workspaceDirController;
  final bool flat;

  @override
  ConsumerState<PermissionsOnboardingPanel> createState() =>
      _PermissionsOnboardingPanelState();
}

class _PermissionsOnboardingPanelState
    extends ConsumerState<PermissionsOnboardingPanel> {
  TextEditingController? _ownedWorkspaceController;

  TextEditingController get _effectiveWorkspaceController =>
      widget.workspaceDirController ??
      (_ownedWorkspaceController ??= TextEditingController());

  @override
  void dispose() {
    _ownedWorkspaceController?.dispose();
    super.dispose();
  }

  Future<void> _applyPosture(
    PermissionOnboardingPosture posture,
    SettingsNotifier settingsNotifier,
    AgentConfigNotifier agentNotifier,
  ) async {
    final RuntimePermissionService runtimePermissions =
        ref.read(runtimePermissionServiceProvider);
    switch (posture) {
      case PermissionOnboardingPosture.strictReadOnly:
        agentNotifier.toggleShellEnabled(false);
        agentNotifier.toggleLanAccess(false);
        await settingsNotifier.applyStrictReadOnlyPermissions();
      case PermissionOnboardingPosture.recommendedBalanced:
        agentNotifier.toggleShellEnabled(true);
        agentNotifier.toggleLanAccess(false);
        final Future<void> settingsFuture =
            settingsNotifier.grantRecommendedPermissions();
        await runtimePermissions.ensurePermission(
          RuntimePermissionKind.microphone,
        );
        await runtimePermissions.ensurePermission(
          RuntimePermissionKind.notifications,
        );
        await settingsFuture;
      case PermissionOnboardingPosture.autonomousDeveloper:
        agentNotifier.toggleShellEnabled(true);
        agentNotifier.toggleLanAccess(true);
        final Future<void> settingsFuture =
            settingsNotifier.applyAutonomousDeveloperPermissions();
        await runtimePermissions.ensurePermission(
          RuntimePermissionKind.microphone,
        );
        await runtimePermissions.ensurePermission(
          RuntimePermissionKind.notifications,
        );
        await settingsFuture;
      case PermissionOnboardingPosture.custom:
        break;
    }
  }

  Widget _buildHeaderSection(
    ThemeData theme,
    SettingsNotifier settingsNotifier,
    AgentConfigNotifier agentNotifier,
  ) {
    final Widget subtitle = Text(
      AgentSettingsConstants.permissionsCardSubtitle,
      style: theme.textTheme.bodyMedium?.copyWith(
        color: theme.colorScheme.onSurfaceVariant,
      ),
    );

    final Widget grantButton = OutlinedButton.icon(
      key: PermissionsOnboardingPanel.grantRecommendedKey,
      style: OutlinedButton.styleFrom(
        visualDensity: VisualDensity.compact,
      ),
      icon: const Icon(
        Icons.done_all_rounded,
        size: LayoutConstants.iconSizeSmall,
      ),
      label: const Text(
        AgentSettingsConstants.grantRecommendedLabel,
      ),
      onPressed: () => _applyPosture(
        PermissionOnboardingPosture.recommendedBalanced,
        settingsNotifier,
        agentNotifier,
      ),
    );

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        if (constraints.maxWidth <
            LayoutConstants.permissionsCompactTileBreakpoint) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              subtitle,
              const SizedBox(height: LayoutConstants.spacingSmall),
              grantButton,
            ],
          );
        }
        return Row(
          children: <Widget>[
            Expanded(child: subtitle),
            const SizedBox(width: LayoutConstants.spacingSmall),
            grantButton,
          ],
        );
      },
    );
  }

  Widget _buildDeviceCapabilitiesSection(
    SettingsState settings,
    SettingsNotifier settingsNotifier,
  ) {
    return DeviceCapabilitiesSection(
      microphoneGranted: settings.microphonePermissionGranted,
      backgroundGranted: settings.backgroundServicePermissionGranted,
      onToggleMicrophone: (bool enabled) async {
        if (enabled) {
          final RuntimePermissionOutcome outcome = await ref
              .read(runtimePermissionServiceProvider)
              .ensurePermission(RuntimePermissionKind.microphone);
          await settingsNotifier.setMicrophonePermissionGranted(
            outcome.isGranted,
          );
        } else {
          await settingsNotifier.setMicrophonePermissionGranted(false);
        }
      },
      onToggleBackground: (bool enabled) async {
        if (enabled) {
          final RuntimePermissionOutcome outcome = await ref
              .read(runtimePermissionServiceProvider)
              .ensurePermission(RuntimePermissionKind.notifications);
          await settingsNotifier.setBackgroundServicePermissionGranted(
            outcome.isGranted,
          );
        } else {
          await settingsNotifier.setBackgroundServicePermissionGranted(false);
        }
      },
      onPreGrantCameraMedia: () async {
        final RuntimePermissionService runtimePermissions =
            ref.read(runtimePermissionServiceProvider);
        await runtimePermissions.ensurePermission(
          RuntimePermissionKind.camera,
        );
        await runtimePermissions.ensurePermission(
          RuntimePermissionKind.photoLibrary,
        );
      },
    );
  }

  Widget _buildFilesystemSection(
    bool fsGranted,
    AgentConfigState agentConfig,
    SettingsNotifier settingsNotifier,
    AgentConfigNotifier agentNotifier,
  ) {
    return FilesystemSandboxSection(
      fsGranted: fsGranted,
      workspaceController: _effectiveWorkspaceController,
      allowlistDirectories: agentConfig.config.allowlistDirectories,
      onToggleFs: (bool enabled) {
        settingsNotifier.toggleTool(
          BuiltinToolName.fileRead.wireName,
          enabled,
        );
        settingsNotifier.toggleTool(
          BuiltinToolName.fileWrite.wireName,
          enabled,
        );
        settingsNotifier.toggleTool(
          BuiltinToolName.listDir.wireName,
          enabled,
        );
      },
      onAddDirectory: agentNotifier.addAllowlistDirectory,
      onRemoveDirectory: agentNotifier.removeAllowlistDirectory,
    );
  }

  Widget _buildPythonShellSection(
    bool shellGranted,
    SettingsState settings,
    AgentConfigState agentConfig,
    SettingsNotifier settingsNotifier,
    AgentConfigNotifier agentNotifier,
  ) {
    return PythonShellSandboxSection(
      pythonVfsEnabled: settings.pythonToolsSandbox.pythonEnableVfs,
      pythonRequestsEnabled: settings.pythonToolsSandbox.pythonEnableRequests,
      shellGranted: shellGranted,
      internalShellEnabled: settings.shellUseInternalShell,
      shellCommandPatterns: agentConfig.config.shellCommandPatterns,
      onTogglePythonVfs: settingsNotifier.togglePythonEnableVfs,
      onTogglePythonRequests: settingsNotifier.togglePythonEnableRequests,
      onToggleShell: (bool enabled) {
        settingsNotifier.toggleTool(
          BuiltinToolName.shell.wireName,
          enabled,
        );
        agentNotifier.toggleShellEnabled(enabled);
      },
      onToggleInternalShell: settingsNotifier.setShellUseInternalShell,
      onAddShellPattern: agentNotifier.addShellCommandPattern,
      onRemoveShellPattern: agentNotifier.removeShellCommandPattern,
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final SettingsState settings = ref.watch(settingsProvider);
    final SettingsNotifier settingsNotifier =
        ref.read(settingsProvider.notifier);
    final AgentConfigState agentConfig = ref.watch(agentConfigProvider);
    final AgentConfigNotifier agentNotifier =
        ref.read(agentConfigProvider.notifier);

    final bool fsGranted = settings.isToolEnabled(BuiltinToolName.fileRead) &&
        settings.isToolEnabled(BuiltinToolName.fileWrite);
    final bool webSearchGranted = settings.isToolEnabled(
      BuiltinToolName.webSearch,
    );
    final bool shellGranted = settings.isToolEnabled(BuiltinToolName.shell) &&
        agentConfig.config.shellEnabledOnDesktop;
    final PermissionOnboardingPosture activePosture =
        PermissionOnboardingPosture.resolve(settings, agentConfig.config);
    final int activeCapabilities =
        PermissionOnboardingPosture.countActiveCapabilities(
      settings,
      agentConfig.config,
    );

    final Widget content = Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        _buildHeaderSection(theme, settingsNotifier, agentNotifier),
        const SizedBox(height: LayoutConstants.spacingMedium),
        PermissionsPostureCard(
          activePosture: activePosture,
          activeCapabilities: activeCapabilities,
          onSelectPosture: (PermissionOnboardingPosture preset) =>
              _applyPosture(preset, settingsNotifier, agentNotifier),
        ),
        const SizedBox(height: LayoutConstants.spacingMedium),
        _buildDeviceCapabilitiesSection(settings, settingsNotifier),
        const Divider(height: LayoutConstants.spacingMedium),
        _buildFilesystemSection(
          fsGranted,
          agentConfig,
          settingsNotifier,
          agentNotifier,
        ),
        const Divider(height: LayoutConstants.spacingMedium),
        _buildPythonShellSection(
          shellGranted,
          settings,
          agentConfig,
          settingsNotifier,
          agentNotifier,
        ),
        const Divider(height: LayoutConstants.spacingMedium),
        NetworkPolicySection(
          webSearchGranted: webSearchGranted,
          networkQuarantineEnabled: !agentConfig.config.allowLanAccess,
          allowAgentConfigEdit: settings.allowAgentConfigEdit,
          onToggleWebSearch: (bool enabled) {
            settingsNotifier.toggleTool(
              BuiltinToolName.webSearch.wireName,
              enabled,
            );
          },
          onToggleNetworkQuarantine: (bool quarantined) =>
              agentNotifier.toggleLanAccess(!quarantined),
          onToggleAgentConfigEdit: settingsNotifier.setAllowAgentConfigEdit,
        ),
      ],
    );

    if (widget.flat) {
      return KeyedSubtree(
        key: PermissionsOnboardingPanel.cardKey,
        child: content,
      );
    }

    return Card(
      key: PermissionsOnboardingPanel.cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: content,
      ),
    );
  }
}
