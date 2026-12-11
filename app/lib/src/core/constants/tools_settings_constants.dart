import 'package:flutter/foundation.dart';

/// Strongly-typed default shell execution engine options for [`ToolsSettingsPage`].
enum ShellEngineOption {
  sh('sh', 'Sandboxed Shell'),
  bash('bash', 'Bash'),
  zsh('zsh', 'Zsh'),
  python('python', 'Python Sandbox'),
  termux('termux', 'Termux (Android)');

  const ShellEngineOption(this.wireValue, this.displayLabel);
  final String wireValue;
  final String displayLabel;

  static ShellEngineOption fromWire(String raw) {
    for (final ShellEngineOption option in values) {
      if (option.wireValue == raw) {
        return option;
      }
    }
    return sh;
  }
}

/// Centralized semantic constants, widget keys, and display strings for
/// [ToolsSettingsPage].
@immutable
abstract final class ToolsSettingsConstants {
  // Widget Keys
  static const String mcpDiagnosticsCardKey = 'settings_mcp_diagnostics_card';
  static const String openMcpRegistryButtonKey =
      'settings_open_mcp_registry_button';
  static const String openMcpTrafficInspectorButtonKey =
      'settings_open_mcp_traffic_inspector_button';
  static const String shellExecutionCardKey = 'settings_shell_execution_card';
  static const String shellEnabledOnMobileKey =
      'settings_shell_enabled_on_mobile';
  static const String shellTermuxBridgeKey =
      'settings_shell_termux_bridge_enabled';
  static const String shellTermuxBridgeStatusChipKey =
      'settings_shell_termux_bridge_status_chip';
  static const String shellFullShellKey = 'settings_shell_full_shell';
  static const String shellDefaultEngineKey = 'settings_shell_default_engine';
  static const String policyDecisionsEntryKey =
      'settings_policy_decisions_entry';
  static const String agentToolsPendingKey = 'agent_tools_config_pending';

  // Section & Card Titles / Subtitles
  static String mcpRegistryButtonLabel(int serverCount) =>
      'MCP Permissions & Health ($serverCount)';
  static const String mcpTrafficInspectorButtonLabel = 'MCP Traffic Log';

  static const String shellExecutionCardTitle = 'Shell & Execution Engine';
  static const String shellEnabledOnMobileTitle =
      'Enable Sandboxed Shell on Mobile';
  static const String shellEnabledOnMobileSubtitle =
      'Allow sandboxed shell commands inside mobile project workspaces';
  static const String shellTermuxBridgeTitle = 'Run commands in Termux';
  static const String shellTermuxBridgeSubtitle =
      'Execute commands and installed packages through the Termux app on Android';
  static const String shellTermuxBridgeActiveBadge = 'Termux bridge ready';
  static const String shellFullShellTitle = 'Enable Full Desktop Shell';
  static String shellFullShellSubtitle(int allowlistCount) =>
      'Run desktop shell commands ($allowlistCount allowlisted patterns)';
  static const String shellDefaultEngineTitle = 'Default Execution Engine';
  static const String shellDefaultEngineSubtitle =
      'Shell or script runtime used for command execution';

  // Shell Engines
  static const String defaultShellEngine = 'sh';
  static const String termuxShellEngine = 'termux';
  static const List<String> supportedShellEngines = <String>[
    'sh',
    'bash',
    'zsh',
    'python',
    'termux',
  ];

  // Dimensions & Fractions
  static const double mcpTrafficSheetHeightFraction = 0.78;
}
