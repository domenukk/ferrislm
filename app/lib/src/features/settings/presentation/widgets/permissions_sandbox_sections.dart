import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';

import '../../../../core/constants/agent_settings_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import 'permissions_onboarding_types.dart';

/// Reusable section header row with monochrome icon and crisp title.
Widget buildPermissionsSectionHeader(
  ThemeData theme, {
  required IconData icon,
  required String title,
}) {
  return Padding(
    padding: const EdgeInsets.only(bottom: LayoutConstants.spacingTiny),
    child: Row(
      children: <Widget>[
        Icon(
          icon,
          size: LayoutConstants.iconSizeSmall,
          color: theme.colorScheme.onSurfaceVariant,
        ),
        const SizedBox(width: LayoutConstants.spacingFine),
        Expanded(
          child: Text(
            title,
            style: theme.textTheme.labelLarge?.copyWith(
              fontWeight: FontWeight.w700,
              color: theme.colorScheme.onSurface,
            ),
          ),
        ),
      ],
    ),
  );
}

/// Device & OS permissions section covering microphone, background service,
/// and pre-granting camera / photo library access.
class DeviceCapabilitiesSection extends StatelessWidget {
  const DeviceCapabilitiesSection({
    required this.microphoneGranted,
    required this.backgroundGranted,
    required this.onToggleMicrophone,
    required this.onToggleBackground,
    required this.onPreGrantCameraMedia,
    super.key,
  });

  static const Key micSwitchKey =
      Key(AgentSettingsConstants.onboardingPermMicrophoneSwitchKey);
  static const Key backgroundSwitchKey =
      Key(AgentSettingsConstants.onboardingPermBackgroundSwitchKey);
  static const Key cameraMediaTileKey =
      Key(AgentSettingsConstants.onboardingPermCameraMediaTileKey);
  static const Key cameraMediaButtonKey =
      Key(AgentSettingsConstants.onboardingPermCameraMediaButtonKey);

  final bool microphoneGranted;
  final bool backgroundGranted;
  final ValueChanged<bool> onToggleMicrophone;
  final ValueChanged<bool> onToggleBackground;
  final VoidCallback onPreGrantCameraMedia;

  Widget _buildCameraMediaEntry(
    ThemeData theme,
    bool isCompact,
    Widget preGrantButton,
  ) {
    if (isCompact) {
      return Padding(
        key: cameraMediaTileKey,
        padding: const EdgeInsets.symmetric(
          vertical: LayoutConstants.spacingTiny,
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              AgentSettingsConstants.cameraMediaTitle,
              style: theme.textTheme.bodyMedium?.copyWith(
                fontWeight: FontWeight.w500,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingMicro),
            Text(
              AgentSettingsConstants.cameraMediaSubtitle,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            preGrantButton,
          ],
        ),
      );
    }
    return ListTile(
      key: cameraMediaTileKey,
      dense: true,
      visualDensity: VisualDensity.compact,
      leading: const Icon(Icons.camera_alt_outlined),
      title: const Text(AgentSettingsConstants.cameraMediaTitle),
      subtitle: const Text(AgentSettingsConstants.cameraMediaSubtitle),
      trailing: preGrantButton,
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    final Widget preGrantButton = OutlinedButton(
      key: cameraMediaButtonKey,
      style: OutlinedButton.styleFrom(
        visualDensity: VisualDensity.compact,
      ),
      onPressed: onPreGrantCameraMedia,
      child: const Text(AgentSettingsConstants.preGrantMediaButtonLabel),
    );

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            LayoutConstants.permissionsCompactTileBreakpoint;
        final EdgeInsetsGeometry? tilePadding =
            isCompact ? EdgeInsets.zero : null;

        return Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            buildPermissionsSectionHeader(
              theme,
              icon: Icons.devices_outlined,
              title: AgentSettingsConstants.sectionDeviceTitle,
            ),
            SwitchListTile(
              key: micSwitchKey,
              dense: true,
              contentPadding: tilePadding,
              visualDensity: VisualDensity.compact,
              secondary: isCompact ? null : const Icon(Icons.mic_outlined),
              title: const Text(AgentSettingsConstants.microphoneTitle),
              subtitle: const Text(AgentSettingsConstants.microphoneSubtitle),
              value: microphoneGranted,
              onChanged: onToggleMicrophone,
            ),
            SwitchListTile(
              key: backgroundSwitchKey,
              dense: true,
              contentPadding: tilePadding,
              visualDensity: VisualDensity.compact,
              secondary: isCompact
                  ? null
                  : const Icon(Icons.notifications_active_outlined),
              title: const Text(AgentSettingsConstants.backgroundServiceTitle),
              subtitle: const Text(
                kIsWeb
                    ? 'Unavailable in browser tabs (requires native app)'
                    : AgentSettingsConstants.backgroundServiceSubtitle,
              ),
              value: kIsWeb ? false : backgroundGranted,
              onChanged: kIsWeb ? null : onToggleBackground,
            ),
            if (!kIsWeb)
              _buildCameraMediaEntry(theme, isCompact, preGrantButton),
          ],
        );
      },
    );
  }
}

/// Workspace filesystem read/write and sandbox directory allowlisting section.
class FilesystemSandboxSection extends StatelessWidget {
  const FilesystemSandboxSection({
    required this.fsGranted,
    required this.workspaceController,
    required this.allowlistDirectories,
    required this.onToggleFs,
    required this.onAddDirectory,
    required this.onRemoveDirectory,
    super.key,
  });

  static const Key filesystemSwitchKey =
      Key(AgentSettingsConstants.onboardingPermFilesystemSwitchKey);
  static const Key addWorkspaceDirFieldKey =
      Key(AgentSettingsConstants.onboardingAddWorkspaceDirFieldKey);
  static const Key addWorkspaceDirButtonKey =
      Key(AgentSettingsConstants.onboardingAddWorkspaceDirButtonKey);
  static const Key hardDenylistNoticeKey =
      Key(AgentSettingsConstants.onboardingHardDenylistNoticeKey);

  static Key quickDirKey(String dir) =>
      Key(AgentSettingsConstants.onboardingQuickDirKey(dir));

  final bool fsGranted;
  final TextEditingController workspaceController;
  final List<String> allowlistDirectories;
  final ValueChanged<bool> onToggleFs;
  final ValueChanged<String> onAddDirectory;
  final ValueChanged<String> onRemoveDirectory;

  Widget _buildAddDirectoryRow(bool isCompactAddDir) {
    return Row(
      children: <Widget>[
        Expanded(
          child: TextField(
            key: addWorkspaceDirFieldKey,
            controller: workspaceController,
            decoration: const InputDecoration(
              hintText: AgentSettingsConstants.addWorkspaceDirHint,
              isDense: true,
            ),
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        OutlinedButton.icon(
          key: addWorkspaceDirButtonKey,
          icon: const Icon(
            Icons.add,
            size: LayoutConstants.iconSizeSmall,
          ),
          label: Text(
            isCompactAddDir
                ? AgentSettingsConstants.addDirectoryCompactLabel
                : AgentSettingsConstants.addDirectoryButtonLabel,
          ),
          onPressed: () {
            final String dir = workspaceController.text.trim();
            if (dir.isNotEmpty) {
              onAddDirectory(dir);
              workspaceController.clear();
            }
          },
        ),
      ],
    );
  }

  Widget _buildDirectoryChips() {
    return Wrap(
      spacing: LayoutConstants.spacingTiny,
      runSpacing: LayoutConstants.spacingTiny,
      children: <Widget>[
        for (final String quickDir
            in PermissionOnboardingPosture.suggestedWorkspaceDirectories)
          if (!allowlistDirectories.contains(quickDir))
            ActionChip(
              key: quickDirKey(quickDir),
              visualDensity: VisualDensity.compact,
              avatar: const Icon(
                Icons.create_new_folder_outlined,
                size: LayoutConstants.iconSizeMiniExtra,
              ),
              label: Text(quickDir),
              onPressed: () => onAddDirectory(quickDir),
            ),
        for (final String dir in allowlistDirectories)
          InputChip(
            visualDensity: VisualDensity.compact,
            label: Text(dir),
            onDeleted: () => onRemoveDirectory(dir),
          ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompactTile = constraints.maxWidth <
            LayoutConstants.permissionsCompactTileBreakpoint;
        final bool isCompactAddDir = constraints.maxWidth <
            LayoutConstants.permissionsAddDirCompactBreakpoint;

        return Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            buildPermissionsSectionHeader(
              theme,
              icon: Icons.folder_open_outlined,
              title: AgentSettingsConstants.sectionFilesystemTitle,
            ),
            SwitchListTile(
              key: filesystemSwitchKey,
              dense: true,
              contentPadding: isCompactTile ? EdgeInsets.zero : null,
              visualDensity: VisualDensity.compact,
              secondary:
                  isCompactTile ? null : const Icon(Icons.folder_open_outlined),
              title:
                  const Text(AgentSettingsConstants.filesystemReadWriteTitle),
              subtitle: const Text(
                AgentSettingsConstants.filesystemReadWriteSubtitle,
              ),
              value: fsGranted,
              onChanged: onToggleFs,
            ),
            if (!kIsWeb) ...<Widget>[
              Padding(
                padding: const EdgeInsets.only(
                  top: LayoutConstants.spacingTiny,
                  bottom: LayoutConstants.spacingTiny,
                ),
                child: Text(
                  AgentSettingsConstants.allowedWorkspaceDirsLabel,
                  style: theme.textTheme.labelLarge?.copyWith(
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
              _buildAddDirectoryRow(isCompactAddDir),
              const SizedBox(height: LayoutConstants.spacingTiny),
              _buildDirectoryChips(),
              const SizedBox(height: LayoutConstants.spacingTiny),
              Text(
                key: hardDenylistNoticeKey,
                AgentSettingsConstants.alwaysBlockedForSafetyText(
                  PermissionOnboardingPosture.hardDenylistPaths,
                ),
                style: theme.textTheme.labelSmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ],
          ],
        );
      },
    );
  }
}

/// Python virtual sandbox, network requests, host shell, and internal shell section.
class PythonShellSandboxSection extends StatelessWidget {
  const PythonShellSandboxSection({
    required this.pythonVfsEnabled,
    required this.pythonRequestsEnabled,
    required this.shellGranted,
    required this.internalShellEnabled,
    required this.shellCommandPatterns,
    required this.onTogglePythonVfs,
    required this.onTogglePythonRequests,
    required this.onToggleShell,
    required this.onToggleInternalShell,
    required this.onAddShellPattern,
    required this.onRemoveShellPattern,
    super.key,
  });

  static const Key pythonVfsSwitchKey =
      Key(AgentSettingsConstants.onboardingPermPythonVfsSwitchKey);
  static const Key pythonRequestsSwitchKey =
      Key(AgentSettingsConstants.onboardingPermPythonRequestsSwitchKey);
  static const Key shellSwitchKey =
      Key(AgentSettingsConstants.onboardingPermShellSwitchKey);
  static const Key internalShellSwitchKey =
      Key(AgentSettingsConstants.onboardingPermInternalShellSwitchKey);

  static Key quickCmdKey(String cmd) =>
      Key(AgentSettingsConstants.onboardingQuickCmdKey(cmd));

  final bool pythonVfsEnabled;
  final bool pythonRequestsEnabled;
  final bool shellGranted;
  final bool internalShellEnabled;
  final List<String> shellCommandPatterns;
  final ValueChanged<bool> onTogglePythonVfs;
  final ValueChanged<bool> onTogglePythonRequests;
  final ValueChanged<bool> onToggleShell;
  final ValueChanged<bool> onToggleInternalShell;
  final ValueChanged<String> onAddShellPattern;
  final ValueChanged<String> onRemoveShellPattern;

  List<Widget> _buildSwitchTiles(
    bool isCompact,
    EdgeInsetsGeometry? tilePadding,
  ) {
    return <Widget>[
      SwitchListTile(
        key: pythonVfsSwitchKey,
        dense: true,
        contentPadding: tilePadding,
        visualDensity: VisualDensity.compact,
        secondary: isCompact ? null : const Icon(Icons.code_rounded),
        title: const Text(AgentSettingsConstants.pythonVfsTitle),
        subtitle: const Text(AgentSettingsConstants.pythonVfsSubtitle),
        value: pythonVfsEnabled,
        onChanged: onTogglePythonVfs,
      ),
      SwitchListTile(
        key: pythonRequestsSwitchKey,
        dense: true,
        contentPadding: tilePadding,
        visualDensity: VisualDensity.compact,
        secondary: isCompact ? null : const Icon(Icons.http_rounded),
        title: const Text(AgentSettingsConstants.pythonRequestsTitle),
        subtitle: const Text(AgentSettingsConstants.pythonRequestsSubtitle),
        value: pythonRequestsEnabled,
        onChanged: onTogglePythonRequests,
      ),
      SwitchListTile(
        key: shellSwitchKey,
        dense: true,
        contentPadding: tilePadding,
        visualDensity: VisualDensity.compact,
        secondary: isCompact ? null : const Icon(Icons.terminal_outlined),
        title: const Text(AgentSettingsConstants.shellExecutionTitle),
        subtitle: const Text(
          kIsWeb
              ? 'Host OS shell unavailable in browser — use Built-in Virtual Shell below'
              : AgentSettingsConstants.shellExecutionSubtitle,
        ),
        value: kIsWeb ? false : shellGranted,
        onChanged: kIsWeb ? null : onToggleShell,
      ),
      SwitchListTile(
        key: internalShellSwitchKey,
        dense: true,
        contentPadding: tilePadding,
        visualDensity: VisualDensity.compact,
        secondary: isCompact ? null : const Icon(Icons.memory_outlined),
        title: const Text(AgentSettingsConstants.internalShellTitle),
        subtitle: const Text(AgentSettingsConstants.internalShellSubtitle),
        value: internalShellEnabled,
        onChanged: onToggleInternalShell,
      ),
    ];
  }

  static bool _isSuggestedPatternCovered(
    String suggested,
    List<String> activePatterns,
  ) {
    final String normalizedSuggested = suggested.trim();
    for (final String existing in activePatterns) {
      final String trimmed = existing.trim();
      if (trimmed == normalizedSuggested) {
        return true;
      }
      if (trimmed.endsWith('*')) {
        final String prefix = trimmed.substring(0, trimmed.length - 1).trim();
        if (prefix.isNotEmpty && normalizedSuggested.startsWith(prefix)) {
          return true;
        }
      }
    }
    return false;
  }

  Widget _buildCommandPatternChips() {
    return Wrap(
      spacing: LayoutConstants.spacingTiny,
      runSpacing: LayoutConstants.spacingTiny,
      children: <Widget>[
        for (final String cmdPattern
            in PermissionOnboardingPosture.suggestedShellPatterns)
          if (!_isSuggestedPatternCovered(cmdPattern, shellCommandPatterns))
            ActionChip(
              key: quickCmdKey(cmdPattern),
              visualDensity: VisualDensity.compact,
              avatar: const Icon(
                Icons.terminal_rounded,
                size: LayoutConstants.iconSizeMiniExtra,
              ),
              label: Text(cmdPattern),
              onPressed: () => onAddShellPattern(cmdPattern),
            ),
        for (final String pattern in shellCommandPatterns)
          InputChip(
            visualDensity: VisualDensity.compact,
            label: Text(
              pattern,
              style: const TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              ),
            ),
            onDeleted: () => onRemoveShellPattern(pattern),
          ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            LayoutConstants.permissionsCompactTileBreakpoint;
        final EdgeInsetsGeometry? tilePadding =
            isCompact ? EdgeInsets.zero : null;

        return Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            buildPermissionsSectionHeader(
              theme,
              icon: Icons.terminal_outlined,
              title: AgentSettingsConstants.sectionPythonShellTitle,
            ),
            ..._buildSwitchTiles(isCompact, tilePadding),
            _buildCommandPatternChips(),
          ],
        );
      },
    );
  }
}

/// Network quarantine, Web search, and Agent self-modification section.
class NetworkPolicySection extends StatelessWidget {
  const NetworkPolicySection({
    required this.webSearchGranted,
    required this.networkQuarantineEnabled,
    required this.allowAgentConfigEdit,
    required this.onToggleWebSearch,
    required this.onToggleNetworkQuarantine,
    required this.onToggleAgentConfigEdit,
    super.key,
  });

  static const Key webSearchSwitchKey =
      Key(AgentSettingsConstants.onboardingPermWebSearchSwitchKey);
  static const Key networkQuarantineSwitchKey =
      Key(AgentSettingsConstants.onboardingPermNetworkQuarantineSwitchKey);
  static const Key agentConfigEditSwitchKey =
      Key(AgentSettingsConstants.onboardingPermAgentConfigEditSwitchKey);

  final bool webSearchGranted;
  final bool networkQuarantineEnabled;
  final bool allowAgentConfigEdit;
  final ValueChanged<bool> onToggleWebSearch;
  final ValueChanged<bool> onToggleNetworkQuarantine;
  final ValueChanged<bool> onToggleAgentConfigEdit;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            LayoutConstants.permissionsCompactTileBreakpoint;
        final EdgeInsetsGeometry? tilePadding =
            isCompact ? EdgeInsets.zero : null;

        return Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            buildPermissionsSectionHeader(
              theme,
              icon: Icons.public_outlined,
              title: AgentSettingsConstants.sectionNetworkPolicyTitle,
            ),
            SwitchListTile(
              key: webSearchSwitchKey,
              dense: true,
              contentPadding: tilePadding,
              visualDensity: VisualDensity.compact,
              secondary: isCompact ? null : const Icon(Icons.public_outlined),
              title: const Text(AgentSettingsConstants.webSearchTitle),
              subtitle: const Text(AgentSettingsConstants.webSearchSubtitle),
              value: webSearchGranted,
              onChanged: onToggleWebSearch,
            ),
            SwitchListTile(
              key: networkQuarantineSwitchKey,
              dense: true,
              contentPadding: tilePadding,
              visualDensity: VisualDensity.compact,
              secondary: isCompact ? null : const Icon(Icons.security_rounded),
              title: const Text(AgentSettingsConstants.networkQuarantineTitle),
              subtitle: const Text(
                AgentSettingsConstants.networkQuarantineSubtitle,
              ),
              value: networkQuarantineEnabled,
              onChanged: onToggleNetworkQuarantine,
            ),
            SwitchListTile(
              key: agentConfigEditSwitchKey,
              dense: true,
              contentPadding: tilePadding,
              visualDensity: VisualDensity.compact,
              secondary: isCompact
                  ? null
                  : const Icon(Icons.settings_suggest_outlined),
              title: const Text(AgentSettingsConstants.agentConfigEditTitle),
              subtitle: const Text(
                AgentSettingsConstants.agentConfigEditSubtitle,
              ),
              value: allowAgentConfigEdit,
              onChanged: onToggleAgentConfigEdit,
            ),
          ],
        );
      },
    );
  }
}
