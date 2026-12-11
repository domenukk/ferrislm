import 'package:flutter/material.dart';

import '../../models/agent_config.dart';
import '../../models/builtin_tool_name.dart';
import '../../models/settings_state.dart';

/// Strongly-typed permission posture preset for onboarding and sandbox setup.
enum PermissionOnboardingPosture {
  strictReadOnly(
    id: 'strict_read_only',
    shortLabel: 'Strict Read-Only',
    badgeLabel: 'Strict Sandbox',
    description:
        'Read-only workspace inspection, Python VFS only, no shell, no network egress.',
    icon: Icons.shield_outlined,
  ),
  recommendedBalanced(
    id: 'recommended_balanced',
    shortLabel: 'Recommended',
    badgeLabel: 'Recommended Balanced',
    description:
        'Voice dictation, background wake-lock, workspace R/W, Python VFS, web search, and internal virtual shell.',
    icon: Icons.verified_user_outlined,
  ),
  autonomousDeveloper(
    id: 'autonomous_developer',
    shortLabel: 'Full Developer',
    badgeLabel: 'Full Developer',
    description:
        'All capabilities enabled including host desktop shell, Python HTTP, and gated config proposals.',
    icon: Icons.terminal_rounded,
  ),
  custom(
    id: 'custom',
    shortLabel: 'Custom',
    badgeLabel: 'Custom',
    description:
        'Custom device, workspace, Python, network, and shell permissions.',
    icon: Icons.tune_rounded,
  );

  const PermissionOnboardingPosture({
    required this.id,
    required this.shortLabel,
    required this.badgeLabel,
    required this.description,
    required this.icon,
  });

  final String id;
  final String shortLabel;
  final String badgeLabel;
  final String description;
  final IconData icon;

  /// Total number of core capability domains tracked in permissions onboarding.
  static const int totalCapabilityDomains = 8;

  /// Preset selectable postures presented in the segmented posture picker.
  static const List<PermissionOnboardingPosture> selectablePresets =
      <PermissionOnboardingPosture>[
    PermissionOnboardingPosture.strictReadOnly,
    PermissionOnboardingPosture.recommendedBalanced,
    PermissionOnboardingPosture.autonomousDeveloper,
  ];

  /// Default suggested workspace sandbox directories for one-click onboarding.
  static const List<String> suggestedWorkspaceDirectories = <String>[
    './workspace',
    '~/projects',
    '/tmp/flm_sandbox',
  ];

  /// Default safe shell command patterns for one-click allowlist onboarding.
  static const List<String> suggestedShellPatterns = <String>[
    'git status',
    'cargo test',
    'pytest',
  ];

  /// Canonical immutable hard-denylisted sensitive paths enforced by Rust PolicyEngine.
  static const List<String> hardDenylistPaths = <String>[
    '~/.ssh',
    '~/.aws',
    '~/.gnupg',
    '/etc/shadow',
  ];

  /// Counts how many of the 8 core capability domains are currently granted.
  static int countActiveCapabilities(
    SettingsState settings,
    AgentConfig agentConfig,
  ) {
    final bool fsReadWrite = settings.isToolEnabled(BuiltinToolName.fileRead) &&
        settings.isToolEnabled(BuiltinToolName.fileWrite);
    final bool webSearch = settings.isToolEnabled(BuiltinToolName.webSearch);
    final bool shellActive = settings.isToolEnabled(BuiltinToolName.shell) &&
        (settings.shellUseInternalShell || agentConfig.shellEnabledOnDesktop);

    final List<bool> domains = <bool>[
      settings.microphonePermissionGranted,
      settings.backgroundServicePermissionGranted,
      fsReadWrite,
      settings.pythonToolsSandbox.pythonEnableVfs,
      settings.pythonToolsSandbox.pythonEnableRequests,
      webSearch,
      shellActive,
      settings.allowAgentConfigEdit,
    ];
    return domains.where((bool active) => active).length;
  }

  /// Resolves the active [PermissionOnboardingPosture] from live configuration state.
  static PermissionOnboardingPosture resolve(
    SettingsState settings,
    AgentConfig agentConfig,
  ) {
    final bool fsReadWrite = settings.isToolEnabled(BuiltinToolName.fileRead) &&
        settings.isToolEnabled(BuiltinToolName.fileWrite);
    final bool webSearch = settings.isToolEnabled(BuiltinToolName.webSearch);
    final bool shellTool = settings.isToolEnabled(BuiltinToolName.shell);
    final bool pyVfs = settings.pythonToolsSandbox.pythonEnableVfs;
    final bool pyHttp = settings.pythonToolsSandbox.pythonEnableRequests;

    if (!settings.microphonePermissionGranted &&
        !settings.backgroundServicePermissionGranted &&
        !fsReadWrite &&
        !webSearch &&
        !shellTool &&
        !pyHttp &&
        !agentConfig.allowLanAccess &&
        !settings.allowAgentConfigEdit) {
      return PermissionOnboardingPosture.strictReadOnly;
    }

    if (settings.microphonePermissionGranted &&
        settings.backgroundServicePermissionGranted &&
        fsReadWrite &&
        pyVfs &&
        pyHttp &&
        webSearch &&
        shellTool &&
        agentConfig.shellEnabledOnDesktop &&
        !settings.shellUseInternalShell &&
        settings.allowAgentConfigEdit) {
      return PermissionOnboardingPosture.autonomousDeveloper;
    }

    if (settings.microphonePermissionGranted &&
        settings.backgroundServicePermissionGranted &&
        fsReadWrite &&
        pyVfs &&
        !pyHttp &&
        webSearch &&
        shellTool &&
        settings.shellUseInternalShell &&
        !agentConfig.allowLanAccess &&
        !settings.allowAgentConfigEdit) {
      return PermissionOnboardingPosture.recommendedBalanced;
    }

    return PermissionOnboardingPosture.custom;
  }
}
