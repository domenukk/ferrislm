import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../composer/models/slash_command_descriptors_generated.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../data/python_tools_sandbox_policy.dart';

/// Strongly-typed display metadata for canonical built-in tools.
class BuiltInToolDescriptor {
  final String displayName;
  final String subtitle;
  final IconData icon;
  final bool isRedundantForAgent;

  const BuiltInToolDescriptor({
    this.displayName = '',
    required this.subtitle,
    required this.icon,
    this.isRedundantForAgent = false,
  });

  /// Canonical list of built-in tools that are trivially done in Python/Shell or duplicate aliases.
  static const Set<String> redundantAgentTools = <String>{
    'calculator',
    'clock',
    'fs_copy',
    'fs_delete',
    'fs_move',
    'fs_read',
    'fs_stat',
    'fs_write',
    'glob',
    'grep',
    'http_fetch',
    'random',
    'read_file',
  };

  /// Resolves a complete descriptor for any built-in or bridged tool name.
  static BuiltInToolDescriptor resolve(String toolName) {
    final generated = GeneratedBuiltinTools.tryResolve(toolName);
    final custom = catalog[toolName];
    final bool redundant = redundantAgentTools.contains(toolName) ||
        (generated != null && !generated.isRecommended);
    final String resolvedSubtitle = custom?.subtitle ??
        ((generated != null && generated.description.trim().isNotEmpty)
            ? generated.description
            : 'Bridged or custom tool ($toolName) governed by Agent & Python scope policies');
    final String resolvedDisplay =
        custom != null && custom.displayName.isNotEmpty
            ? custom.displayName
            : ((generated != null && generated.displayName.trim().isNotEmpty)
                ? generated.displayName
                : _humanizeSnakeCase(toolName));
    return BuiltInToolDescriptor(
      displayName: resolvedDisplay,
      subtitle: resolvedSubtitle,
      icon: custom?.icon ?? _iconForToolName(toolName),
      isRedundantForAgent: redundant,
    );
  }

  static String _humanizeSnakeCase(String raw) {
    final List<String> parts = raw
        .split(RegExp(r'[_\-\s]+'))
        .where((String p) => p.isNotEmpty)
        .toList(growable: false);
    if (parts.isEmpty) return raw;
    return parts
        .map(
          (String w) => w.length == 1
              ? w.toUpperCase()
              : '${w[0].toUpperCase()}${w.substring(1)}',
        )
        .join(' ');
  }

  static IconData _iconForToolName(String name) {
    if (name.startsWith('vcs_')) return Icons.commit_outlined;
    if (name.startsWith('terminal_') || name == 'shell') {
      return Icons.code_outlined;
    }
    if (name.startsWith('fs_') ||
        name.startsWith('file_') ||
        name == 'read_file' ||
        name == 'edit_file' ||
        name == 'apply_patch' ||
        name == 'list_dir') {
      return Icons.description_outlined;
    }
    if (name.contains('search') ||
        name == 'grep' ||
        name == 'glob' ||
        name == 'find_files') {
      return Icons.manage_search_outlined;
    }
    if (name.startsWith('http_') ||
        name.startsWith('web_') ||
        name == 'wikipedia') {
      return Icons.language_outlined;
    }
    if (name.startsWith('android_') ||
        name.startsWith('ios_') ||
        name.startsWith('device_') ||
        name == 'battery' ||
        name == 'mobile_events_poll') {
      return Icons.smartphone_outlined;
    }
    return Icons.handyman_outlined;
  }

  static const Map<String, BuiltInToolDescriptor> catalog =
      <String, BuiltInToolDescriptor>{
    'consult_advisor': BuiltInToolDescriptor(
        displayName: 'Consult Advisor',
        subtitle:
            'Consult specialized advisor model for architecture or review',
        icon: Icons.psychology_outlined),
    'edit_file': BuiltInToolDescriptor(
        displayName: 'Edit File',
        subtitle:
            'Apply targeted diffs to files inside the sandboxed workspace',
        icon: Icons.edit_note_outlined),
    'file_read': BuiltInToolDescriptor(
        displayName: 'Read File',
        subtitle: 'Read text and code files from the sandboxed workspace',
        icon: Icons.description_outlined),
    'file_write': BuiltInToolDescriptor(
        displayName: 'Write File',
        subtitle: 'Create or overwrite files inside the sandboxed workspace',
        icon: Icons.save_as_outlined),
    'list_dir': BuiltInToolDescriptor(
        displayName: 'List Directory',
        subtitle: 'List files and directories inside the workspace',
        icon: Icons.folder_open_outlined),
    'manage_tasks': BuiltInToolDescriptor(
        displayName: 'Manage Tasks',
        subtitle: 'Inspect, steer, or cancel background and scheduled tasks',
        icon: Icons.checklist_rtl_outlined),
    'memory_get': BuiltInToolDescriptor(
        displayName: 'Read Memory',
        subtitle: 'Retrieve persistent agent notes and user preferences',
        icon: Icons.bookmark_border_outlined),
    'memory_put': BuiltInToolDescriptor(
        displayName: 'Write Memory',
        subtitle: 'Store durable facts into the local encrypted memory vault',
        icon: Icons.bookmark_add_outlined),
    'python': BuiltInToolDescriptor(
        displayName: 'Python Sandbox',
        subtitle: 'Execute sandboxed Python 3 scripts',
        icon: Icons.terminal_outlined),
    'schedule': BuiltInToolDescriptor(
        displayName: 'Schedule Task',
        subtitle: 'Register recurring cron or one-shot timer automations',
        icon: Icons.schedule_outlined),
    'search_files': BuiltInToolDescriptor(
        displayName: 'Search Files',
        subtitle: 'Fast regex search across workspace source files',
        icon: Icons.manage_search_outlined),
    'shell': BuiltInToolDescriptor(
        displayName: 'Shell',
        subtitle:
            'Run local shell commands (governed by Security & Policy gate)',
        icon: Icons.code_outlined),
    'spawn_subagent': BuiltInToolDescriptor(
        displayName: 'Spawn Subagent',
        subtitle: 'Launch parallel child agents for multi-step research',
        icon: Icons.account_tree_outlined),
    'web_fetch': BuiltInToolDescriptor(
        displayName: 'Web Fetch',
        subtitle: 'Fetch and extract markdown content from public URLs',
        icon: Icons.language_outlined),
    'web_search': BuiltInToolDescriptor(
        displayName: 'Web Search',
        subtitle: 'Query web search engine for external documentation',
        icon: Icons.travel_explore_outlined),
  };
}

/// Centralized constants for [AgentToolsConfigCard].
abstract final class AgentToolsConfigCardConstants {
  static const double compactBreakpoint = 480.0;
  static const double badgeFontSize = 10.0;
  static const double badgeVerticalPadding = 1.0;

  static const String securityGuardrailBannerText =
      'Security Guardrail: Tool permissions, sandbox policies, and MCP servers are locked against self-modification so the assistant can never grant itself extra privileges.';
  static const String pythonCapabilitiesHeading =
      'Python Sandbox Built-in Capabilities';
  static const String pythonRequestsTitle =
      'Virtual requests HTTP library (import requests)';
  static const String pythonRequestsSubtitle =
      'Allow Python scripts to call requests.get/post/put/delete/patch/head via the governed HTTP bridge';
  static const String pythonVfsTitle =
      'Sandboxed Virtual Filesystem (open / os.path)';
  static const String pythonVfsSubtitle =
      'Allow Python scripts to use open(), os.path.*, os.listdir(), and replace_file_content inside the workspace sandbox';
  static const String toolAccessHeading = 'Built-in Tools';
  static const String builtInAgentToolsExpansionTitle = 'Built-in Agent Tools';
  static const String filterBuiltInToolsHint = 'Filter built-in tools…';
  static const String pruneRedundantButtonLabel = 'Disable Redundant Tools';
  static const String trivialInPythonBadgeText = 'Covered by Python/Shell';
}

/// Card widget managing agent self-configuration (`[tools].allow_agent_config_edit`),
/// Python sandbox built-in capabilities (`python_enable_requests`, `python_enable_vfs`),
/// and independent dual-scope (`Agent` vs `Python`) per-tool toggles
/// (`[tools.enabled_tools]` and `[tools.python_enabled_tools]`).
class AgentToolsConfigCard extends StatefulWidget {
  static const int inlineToolCountThreshold = 12;
  static const Key agentToolsExpansionKey =
      Key('agent_per_tool_scope_expansion');
  static const Key agentToolsSearchFieldKey =
      Key('agent_tools_filter_search_field');

  final bool allowAgentConfigEdit;
  final Map<String, bool> enabledTools;
  final PythonToolsSandboxConfig pythonToolsSandbox;
  final ValueChanged<bool> onToggleAllowAgentConfigEdit;
  final void Function(String toolName, bool enabled) onToggleTool;
  final void Function(String toolName, bool enabled)? onTogglePythonTool;
  final ValueChanged<bool>? onTogglePythonEnableRequests;
  final ValueChanged<bool>? onTogglePythonEnableVfs;

  const AgentToolsConfigCard({
    super.key,
    required this.allowAgentConfigEdit,
    required this.enabledTools,
    this.pythonToolsSandbox = const PythonToolsSandboxConfig(),
    required this.onToggleAllowAgentConfigEdit,
    required this.onToggleTool,
    this.onTogglePythonTool,
    this.onTogglePythonEnableRequests,
    this.onTogglePythonEnableVfs,
  });

  @override
  State<AgentToolsConfigCard> createState() => _AgentToolsConfigCardState();
}

class _AgentToolsConfigCardState extends State<AgentToolsConfigCard> {
  String _toolFilterQuery = '';

  bool get allowAgentConfigEdit => widget.allowAgentConfigEdit;
  Map<String, bool> get enabledTools => widget.enabledTools;
  PythonToolsSandboxConfig get pythonToolsSandbox => widget.pythonToolsSandbox;
  ValueChanged<bool> get onToggleAllowAgentConfigEdit =>
      widget.onToggleAllowAgentConfigEdit;
  void Function(String toolName, bool enabled) get onToggleTool =>
      widget.onToggleTool;
  void Function(String toolName, bool enabled)? get onTogglePythonTool =>
      widget.onTogglePythonTool;
  ValueChanged<bool>? get onTogglePythonEnableRequests =>
      widget.onTogglePythonEnableRequests;
  ValueChanged<bool>? get onTogglePythonEnableVfs =>
      widget.onTogglePythonEnableVfs;

  void _pruneRedundantAgentTools() {
    for (final String toolName in BuiltInToolDescriptor.redundantAgentTools) {
      if (enabledTools.containsKey(toolName)) {
        onToggleTool(toolName, false);
      }
    }
  }

  Widget _buildPruneRedundantButton(ThemeData theme) {
    return OutlinedButton.icon(
      key: const Key(
        ToolActionConstants.pruneRedundantToolsButtonKey,
      ),
      icon: OnboardingSvgIcon(
        glyph: OnboardingSvgGlyph.reasoningSpark,
        fallbackIcon: Icons.auto_fix_high_outlined,
        size: LayoutConstants.iconSizeSmall,
        color: theme.colorScheme.onSurfaceVariant,
      ),
      label: const Text(
        AgentToolsConfigCardConstants.pruneRedundantButtonLabel,
      ),
      onPressed: _pruneRedundantAgentTools,
    );
  }

  Widget _buildToolsCountBadge(ThemeData theme, int enabledCount) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingMicro,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.secondaryContainer,
        borderRadius: BorderRadius.circular(
          LayoutConstants.radiusSmall,
        ),
      ),
      child: Text(
        '$enabledCount / ${enabledTools.length} enabled',
        style: theme.textTheme.labelSmall?.copyWith(
          color: theme.colorScheme.onSecondaryContainer,
          fontWeight: FontWeight.w600,
          fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
        ),
      ),
    );
  }

  List<Widget> _buildHeaderSection(
    ThemeData theme, {
    required bool isCompact,
    required int enabledCount,
  }) {
    final Widget headerIcon = OnboardingSvgIcon(
      glyph: OnboardingSvgGlyph.gpuSilicon,
      fallbackIcon: Icons.build_circle_outlined,
      size: LayoutConstants.iconSizeMedium,
      color: theme.colorScheme.onSurfaceVariant,
    );
    if (isCompact && enabledTools.isNotEmpty) {
      return <Widget>[
        Row(
          children: [
            headerIcon,
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(
              child: Text(
                StringConstants.builtInToolsSectionTitle,
                style: theme.textTheme.titleMedium,
              ),
            ),
          ],
        ),
        const SizedBox(height: LayoutConstants.spacingExtraSmall),
        _buildToolsCountBadge(theme, enabledCount),
      ];
    }
    return <Widget>[
      Row(
        children: [
          headerIcon,
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              StringConstants.builtInToolsSectionTitle,
              style: theme.textTheme.titleMedium,
            ),
          ),
          if (enabledTools.isNotEmpty)
            _buildToolsCountBadge(theme, enabledCount),
        ],
      ),
    ];
  }

  List<Widget> _buildCapabilitiesSection(ThemeData theme) {
    return <Widget>[
      SwitchListTile(
        key: const Key(ToolActionConstants.allowAgentConfigEditSwitchKey),
        contentPadding: EdgeInsets.zero,
        title: const Text(StringConstants.agentSelfConfigTitle),
        subtitle: const Text(StringConstants.agentSelfConfigSubtitle),
        value: allowAgentConfigEdit,
        onChanged: onToggleAllowAgentConfigEdit,
      ),
      Container(
        key: const Key(ToolActionConstants.agentLockedKeysBannerKey),
        padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerHighest,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        ),
        child: Row(
          children: [
            OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.shield,
              fallbackIcon: Icons.lock_outline,
              size: LayoutConstants.iconSizeSmall,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(
              child: Text(
                AgentToolsConfigCardConstants.securityGuardrailBannerText,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ),
          ],
        ),
      ),
      const SizedBox(height: LayoutConstants.spacingSmall),
      const Divider(),
      Text(
        AgentToolsConfigCardConstants.pythonCapabilitiesHeading,
        style: theme.textTheme.titleSmall?.copyWith(
          fontWeight: FontWeight.w600,
        ),
      ),
      SwitchListTile(
        key: const Key(ToolActionConstants.pythonEnableRequestsSwitchKey),
        contentPadding: EdgeInsets.zero,
        dense: true,
        secondary: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.globe,
          fallbackIcon: Icons.http_outlined,
          size: LayoutConstants.iconSizeMedium,
          color: theme.colorScheme.onSurfaceVariant,
        ),
        title: const Text(AgentToolsConfigCardConstants.pythonRequestsTitle),
        subtitle:
            const Text(AgentToolsConfigCardConstants.pythonRequestsSubtitle),
        value: pythonToolsSandbox.pythonEnableRequests,
        onChanged: onTogglePythonEnableRequests,
      ),
      SwitchListTile(
        key: const Key(ToolActionConstants.pythonEnableVfsSwitchKey),
        contentPadding: EdgeInsets.zero,
        dense: true,
        secondary: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.localFolder,
          fallbackIcon: Icons.folder_zip_outlined,
          size: LayoutConstants.iconSizeMedium,
          color: theme.colorScheme.onSurfaceVariant,
        ),
        title: const Text(AgentToolsConfigCardConstants.pythonVfsTitle),
        subtitle: const Text(AgentToolsConfigCardConstants.pythonVfsSubtitle),
        value: pythonToolsSandbox.pythonEnableVfs,
        onChanged: onTogglePythonEnableVfs,
      ),
    ];
  }

  Widget _buildToolTitleWrap(
    ThemeData theme,
    String toolKey,
    BuiltInToolDescriptor descriptor,
  ) {
    return Wrap(
      spacing: LayoutConstants.spacingSmall,
      runSpacing: LayoutConstants.spacingMicro,
      crossAxisAlignment: WrapCrossAlignment.center,
      children: [
        Text(
          descriptor.displayName,
          style: theme.textTheme.bodyMedium?.copyWith(
            fontWeight: FontWeight.w600,
          ),
        ),
        if (descriptor.isRedundantForAgent)
          Container(
            key: Key('tool_redundant_badge_$toolKey'),
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingExtraSmall,
              vertical: AgentToolsConfigCardConstants.badgeVerticalPadding,
            ),
            decoration: BoxDecoration(
              color: theme.colorScheme.surfaceContainerHighest,
              borderRadius: BorderRadius.circular(LayoutConstants.radiusTiny),
            ),
            child: Text(
              AgentToolsConfigCardConstants.trivialInPythonBadgeText,
              style: theme.textTheme.labelSmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
                fontSize: AgentToolsConfigCardConstants.badgeFontSize,
              ),
            ),
          ),
      ],
    );
  }

  Widget _buildToolEntry(
    ThemeData theme,
    MapEntry<String, bool> entry,
  ) {
    final descriptor = BuiltInToolDescriptor.resolve(entry.key);
    final String cleanSubtitle = descriptor.subtitle.replaceFirst(
      RegExp(r'\s*\[Redundant for Agent:[^\]]*\]$'),
      '',
    );
    final bool agentEnabled = entry.value;

    return Padding(
      padding: const EdgeInsets.symmetric(
        vertical: LayoutConstants.spacingMicro,
      ),
      child: SwitchListTile(
        key: Key('tool_enable_switch_${entry.key}'),
        contentPadding: EdgeInsets.zero,
        dense: true,
        secondary: Icon(
          descriptor.icon,
          size: LayoutConstants.iconSizeMedium,
          color: theme.colorScheme.onSurfaceVariant,
        ),
        title: _buildToolTitleWrap(theme, entry.key, descriptor),
        subtitle: Text(
          cleanSubtitle,
          key: Key('tool_description_${entry.key}'),
          style: theme.textTheme.bodySmall?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
        value: agentEnabled,
        onChanged: (val) => onToggleTool(entry.key, val),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final int enabledCount =
        enabledTools.values.where((bool enabled) => enabled).length;

    return Card(
      key: const Key(ToolActionConstants.agentToolsConfigCardKey),
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: LayoutBuilder(
          builder: (BuildContext context, BoxConstraints constraints) {
            final bool isCompact = constraints.maxWidth <
                AgentToolsConfigCardConstants.compactBreakpoint;

            return Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                ..._buildHeaderSection(
                  theme,
                  isCompact: isCompact,
                  enabledCount: enabledCount,
                ),
                const SizedBox(height: LayoutConstants.spacingSmall),
                ..._buildCapabilitiesSection(theme),
                if (enabledTools.isNotEmpty) ...[
                  const Divider(),
                  if (enabledTools.length <=
                      AgentToolsConfigCard
                          .inlineToolCountThreshold) ...<Widget>[
                    Wrap(
                      spacing: LayoutConstants.spacingSmall,
                      runSpacing: LayoutConstants.spacingTiny,
                      crossAxisAlignment: WrapCrossAlignment.center,
                      alignment: WrapAlignment.spaceBetween,
                      children: [
                        Text(
                          AgentToolsConfigCardConstants.toolAccessHeading,
                          style: theme.textTheme.titleSmall?.copyWith(
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                        _buildPruneRedundantButton(theme),
                      ],
                    ),
                    const SizedBox(height: LayoutConstants.spacingTiny),
                    ...enabledTools.entries.map(
                      (entry) => _buildToolEntry(theme, entry),
                    ),
                  ] else ...<Widget>[
                    Theme(
                      data: theme.copyWith(dividerColor: Colors.transparent),
                      child: ExpansionTile(
                        key: AgentToolsConfigCard.agentToolsExpansionKey,
                        tilePadding: EdgeInsets.zero,
                        childrenPadding: EdgeInsets.zero,
                        title: Text(
                          AgentToolsConfigCardConstants
                              .builtInAgentToolsExpansionTitle,
                          style: theme.textTheme.titleSmall?.copyWith(
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                        subtitle: Text(
                          '$enabledCount of ${enabledTools.length} tools enabled',
                          style: theme.textTheme.bodySmall?.copyWith(
                            color: theme.colorScheme.onSurfaceVariant,
                            fontFeatures: const <FontFeature>[
                              FontFeature.tabularFigures(),
                            ],
                          ),
                        ),
                        children: <Widget>[
                          Padding(
                            padding: const EdgeInsets.only(
                              bottom: LayoutConstants.spacingSmall,
                            ),
                            child: TextField(
                              key:
                                  AgentToolsConfigCard.agentToolsSearchFieldKey,
                              decoration: const InputDecoration(
                                isDense: true,
                                prefixIcon: Icon(
                                  Icons.search_rounded,
                                  size: LayoutConstants.iconSizeSmall,
                                ),
                                hintText: AgentToolsConfigCardConstants
                                    .filterBuiltInToolsHint,
                              ),
                              onChanged: (String query) {
                                setState(() => _toolFilterQuery = query.trim());
                              },
                            ),
                          ),
                          ...enabledTools.entries
                              .where((MapEntry<String, bool> entry) {
                            if (_toolFilterQuery.isEmpty) {
                              return true;
                            }
                            final String q = _toolFilterQuery.toLowerCase();
                            final BuiltInToolDescriptor desc =
                                BuiltInToolDescriptor.resolve(entry.key);
                            return entry.key.toLowerCase().contains(q) ||
                                desc.displayName.toLowerCase().contains(q) ||
                                desc.subtitle.toLowerCase().contains(q);
                          }).map(
                            (MapEntry<String, bool> entry) =>
                                _buildToolEntry(theme, entry),
                          ),
                        ],
                      ),
                    ),
                    const SizedBox(height: LayoutConstants.spacingTiny),
                    Align(
                      alignment: AlignmentDirectional.centerStart,
                      child: _buildPruneRedundantButton(theme),
                    ),
                  ],
                ],
              ],
            );
          },
        ),
      ),
    );
  }
}
