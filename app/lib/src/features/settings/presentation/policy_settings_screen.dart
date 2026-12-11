import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/agent_settings_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/widgets/flm_setting_slider.dart';
import '../models/agent_config.dart';
import '../providers/agent_config_provider.dart';
import '../providers/settings_provider.dart';
import 'security_permissions_screen.dart';

export '../models/agent_config.dart' show PolicyDecisionOption;
export 'permission_policy_manager.dart' show PermissionPolicyManager;

/// Strongly-typed enhanced enum for `[policy]` permission classes (`pure`, `read_local`, `write_local`, `network`, `dangerous`).
enum PolicyPermissionClass {
  pure(
    wireName: 'pure',
    title: 'Pure Computation',
    subtitle:
        'Deterministic in-memory transforms with zero filesystem or network side effects.',
  ),
  readLocal(
    wireName: 'read_local',
    title: 'Local File Read',
    subtitle: 'Read-only inspection of workspace files and directory listings.',
  ),
  writeLocal(
    wireName: 'write_local',
    title: 'Local File Write',
    subtitle: 'Creating, modifying, or deleting files inside the workspace.',
  ),
  network(
    wireName: 'network',
    title: 'Network & Web',
    subtitle:
        'Outgoing HTTPS requests for web search and documentation fetching.',
  ),
  dangerous(
    wireName: 'dangerous',
    title: 'Shell & Subprocess',
    subtitle: 'Executing local commands or scripts with host side effects.',
  );

  const PolicyPermissionClass({
    required this.wireName,
    required this.title,
    required this.subtitle,
  });

  final String wireName;
  final String title;
  final String subtitle;

  static PolicyPermissionClass? tryFromWireName(String wireName) {
    for (final PolicyPermissionClass item in PolicyPermissionClass.values) {
      if (item.wireName == wireName) {
        return item;
      }
    }
    return null;
  }
}

/// Strongly-typed enhanced enum for `[policy]` per-tool override identifiers.
enum PolicyToolId {
  python(
    wireName: 'python',
    title: 'Embedded Python',
    subtitle: 'Sandboxed Python script execution.',
  ),
  listDir(
    wireName: 'list_dir',
    title: 'Directory Listing',
    subtitle: 'Enumerate files and folders in workspace roots.',
  ),
  readFile(
    wireName: 'read_file',
    title: 'Read File',
    subtitle: 'Read text and source files from the workspace.',
  ),
  fileRead(
    wireName: 'file_read',
    title: 'Read File Contents',
    subtitle: 'Read raw file contents from the workspace.',
  ),
  writeFile(
    wireName: 'write_file',
    title: 'Write File',
    subtitle: 'Create or overwrite files inside the workspace.',
  ),
  fileWrite(
    wireName: 'file_write',
    title: 'Save File Contents',
    subtitle: 'Write text or binary content to a workspace file.',
  ),
  editFile(
    wireName: 'edit_file',
    title: 'Edit File',
    subtitle: 'Apply targeted edits and patches to workspace files.',
  ),
  searchFiles(
    wireName: 'search_files',
    title: 'Workspace File Search',
    subtitle: 'Search file names and contents across workspace roots.',
  ),
  consultAdvisor(
    wireName: 'consult_advisor',
    title: 'Advisor Escalation',
    subtitle: 'Consult a larger frontier model for complex reasoning steps.',
  ),
  manageTasks(
    wireName: 'manage_tasks',
    title: 'Task Board Manager',
    subtitle: 'Create, update, and track structured task items.',
  ),
  memoryGet(
    wireName: 'memory_get',
    title: 'Memory Recall',
    subtitle:
        'Read persistent notes and facts from the assistant memory vault.',
  ),
  memoryPut(
    wireName: 'memory_put',
    title: 'Memory Write',
    subtitle: 'Store or update persistent notes in the assistant memory vault.',
  ),
  schedule(
    wireName: 'schedule',
    title: 'Task Scheduler',
    subtitle: 'Schedule recurring cron jobs or delayed background runs.',
  ),
  spawnSubagent(
    wireName: 'spawn_subagent',
    title: 'Subagent Spawner',
    subtitle: 'Delegate isolated subtasks to concurrent worker subagents.',
  ),
  webFetch(
    wireName: 'web_fetch',
    title: 'Web Fetch',
    subtitle: 'Fetch public web pages and documentation over HTTPS.',
  ),
  webSearch(
    wireName: 'web_search',
    title: 'Web Search',
    subtitle: 'Search the web for external documentation and references.',
  ),
  shell(
    wireName: 'shell',
    title: 'Shell Runner',
    subtitle: 'Execute allowlisted terminal commands on desktop.',
  );

  const PolicyToolId({
    required this.wireName,
    required this.title,
    required this.subtitle,
  });

  final String wireName;
  final String title;
  final String subtitle;

  static PolicyToolId? tryFromWireName(String wireName) {
    for (final PolicyToolId item in PolicyToolId.values) {
      if (item.wireName == wireName) {
        return item;
      }
    }
    return null;
  }
}

/// Centralized numeric and layout constants for [PolicySettingsScreen].
abstract final class PolicySettingsScreenConstants {
  static const double compactTitleFontSize = 15.0;
  static const double selectedSegmentBackgroundAlpha = 0.35;

  static const double minToolMemoryMb = 16.0;
  static const double maxToolMemoryMb = 512.0;
  static const int toolMemoryDivisions = 31;

  static const double minPythonSuspensions = 8.0;
  static const double maxPythonSuspensions = 256.0;
  static const int pythonSuspensionsDivisions = 31;

  static const double minTraversalEntries = 500.0;
  static const double maxTraversalEntries = 25000.0;
  static const int traversalEntriesDivisions = 49;
}

/// Dedicated Policy Decisions & Resource Ceilings Settings Screen (`[policy]` in `agent.toml`).
class PolicySettingsScreen extends ConsumerWidget {
  const PolicySettingsScreen({super.key});

  static const Key openSecurityButtonKey =
      Key(AgentSettingsConstants.policyOpenSecurityButtonKey);
  static const Key saveConfigButtonKey =
      Key(AgentSettingsConstants.policySaveConfigButtonKey);
  static const Key resourceLimitsCardKey =
      Key(AgentSettingsConstants.policyResourceLimitsCardKey);
  static const Key maxMemorySliderKey =
      Key(AgentSettingsConstants.policyMaxMemorySliderKey);
  static const Key maxPythonSuspensionsSliderKey =
      Key(AgentSettingsConstants.policyMaxPythonSuspensionsSliderKey);
  static const Key maxTraversalEntriesSliderKey =
      Key(AgentSettingsConstants.policyMaxTraversalEntriesSliderKey);
  static const Key classDefaultsCardKey =
      Key(AgentSettingsConstants.policyClassDefaultsCardKey);
  static const Key toolOverridesCardKey =
      Key(AgentSettingsConstants.policyToolOverridesCardKey);

  static Key classSegmentKey(String key) =>
      Key(AgentSettingsConstants.policyClassSegmentKey(key));
  static Key toolSegmentKey(String key) =>
      Key(AgentSettingsConstants.policyToolSegmentKey(key));

  static Key classOptionKey(String key, PolicyDecisionOption option) =>
      Key(AgentSettingsConstants.policyClassOptionKey(key, option.name));
  static Key toolOptionKey(String key, PolicyDecisionOption option) =>
      Key(AgentSettingsConstants.policyToolOptionKey(key, option.name));

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final agentState = ref.watch(agentConfigProvider);
    final agentNotifier = ref.read(agentConfigProvider.notifier);
    final config = agentState.config;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints viewportConstraints) {
        final double effectiveWidth = viewportConstraints.maxWidth.isFinite
            ? viewportConstraints.maxWidth
            : MediaQuery.sizeOf(context).width;
        final bool isPhone = effectiveWidth < LayoutConstants.phoneBreakpoint;

        return Scaffold(
          appBar: AppBar(
            title: Text(
              isPhone
                  ? AgentSettingsConstants.policyScreenCompactTitle
                  : AgentSettingsConstants.policyScreenTitle,
              style: isPhone
                  ? const TextStyle(
                      fontSize:
                          PolicySettingsScreenConstants.compactTitleFontSize,
                      fontWeight: FontWeight.w600,
                    )
                  : null,
            ),
            actions: <Widget>[
              TextButton.icon(
                key: PolicySettingsScreen.openSecurityButtonKey,
                style: TextButton.styleFrom(
                  foregroundColor: theme.colorScheme.onSurfaceVariant,
                  visualDensity: VisualDensity.compact,
                ),
                icon: const Icon(
                  Icons.folder_outlined,
                  size: LayoutConstants.iconSizeSmall,
                ),
                label: Text(
                  isPhone
                      ? 'Allowlists'
                      : AgentSettingsConstants.policySandboxTooltip,
                ),
                onPressed: () => Navigator.of(context).pushReplacement(
                  MaterialPageRoute<void>(
                    builder: (_) => const SecurityPermissionsScreen(),
                  ),
                ),
              ),
              if (!agentState.isSaved)
                TextButton.icon(
                  key: PolicySettingsScreen.saveConfigButtonKey,
                  icon: const Icon(
                    Icons.save_outlined,
                    size: LayoutConstants.iconSizeSmall,
                  ),
                  label: const Text(StringConstants.save),
                  onPressed: () {
                    agentNotifier.saveConfig();
                    NotificationCoordinator.notifyFromSnackBar(
                      context,
                      const SnackBar(
                        content: Text(StringConstants.savedAgentToml),
                      ),
                    );
                  },
                ),
            ],
          ),
          body: ListView(
            padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
            children: <Widget>[
              _buildPermissionClassDefaultsCard(theme, config, agentNotifier),
              const SizedBox(height: LayoutConstants.spacingMedium),
              _buildPerToolDecisionsCard(ref, theme, config, agentNotifier),
              const SizedBox(height: LayoutConstants.spacingMedium),
              _buildResourceCeilingCard(theme, config, agentNotifier),
            ],
          ),
        );
      },
    );
  }

  Widget _buildResourceCeilingCard(
    ThemeData theme,
    AgentConfig config,
    AgentConfigNotifier agentNotifier,
  ) {
    return Card(
      key: PolicySettingsScreen.resourceLimitsCardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Row(
              children: <Widget>[
                Icon(
                  Icons.memory_outlined,
                  size: LayoutConstants.iconSizeMedium,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Expanded(
                  child: Text(
                    AgentSettingsConstants.resourceLimitsTitle,
                    style: theme.textTheme.titleMedium?.copyWith(
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              AgentSettingsConstants.resourceLimitsSubtitle,
              style: theme.textTheme.bodySmall,
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            FlmSettingSlider(
              label: 'Max Tool Memory',
              valueLabel: AgentSettingsConstants.policyMaxMemoryBadge(
                config.maxToolMemoryMb,
              ),
              sliderKey: PolicySettingsScreen.maxMemorySliderKey,
              min: PolicySettingsScreenConstants.minToolMemoryMb,
              max: PolicySettingsScreenConstants.maxToolMemoryMb,
              divisions: PolicySettingsScreenConstants.toolMemoryDivisions,
              value: config.maxToolMemoryMb.toDouble().clamp(
                    PolicySettingsScreenConstants.minToolMemoryMb,
                    PolicySettingsScreenConstants.maxToolMemoryMb,
                  ),
              readoutMinWidth: 72.0,
              onChanged: (double val) =>
                  agentNotifier.setMaxToolMemoryMb(val.round()),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            FlmSettingSlider(
              label: 'Max Python Tool Calls',
              valueLabel:
                  AgentSettingsConstants.policyMaxPythonSuspensionsBadge(
                config.maxPythonSuspensions,
              ),
              sliderKey: PolicySettingsScreen.maxPythonSuspensionsSliderKey,
              min: PolicySettingsScreenConstants.minPythonSuspensions,
              max: PolicySettingsScreenConstants.maxPythonSuspensions,
              divisions:
                  PolicySettingsScreenConstants.pythonSuspensionsDivisions,
              value: config.maxPythonSuspensions.toDouble().clamp(
                    PolicySettingsScreenConstants.minPythonSuspensions,
                    PolicySettingsScreenConstants.maxPythonSuspensions,
                  ),
              readoutMinWidth: 72.0,
              onChanged: (double val) =>
                  agentNotifier.setMaxPythonSuspensions(val.round()),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            FlmSettingSlider(
              label: 'Max File Traversal Entries',
              valueLabel: AgentSettingsConstants.policyMaxTraversalEntriesBadge(
                config.maxTraversalEntries,
              ),
              sliderKey: PolicySettingsScreen.maxTraversalEntriesSliderKey,
              min: PolicySettingsScreenConstants.minTraversalEntries,
              max: PolicySettingsScreenConstants.maxTraversalEntries,
              divisions:
                  PolicySettingsScreenConstants.traversalEntriesDivisions,
              value: config.maxTraversalEntries.toDouble().clamp(
                    PolicySettingsScreenConstants.minTraversalEntries,
                    PolicySettingsScreenConstants.maxTraversalEntries,
                  ),
              readoutMinWidth: 72.0,
              onChanged: (double val) =>
                  agentNotifier.setMaxTraversalEntries(val.round()),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildPermissionClassDefaultsCard(
    ThemeData theme,
    AgentConfig config,
    AgentConfigNotifier agentNotifier,
  ) {
    return Card(
      key: PolicySettingsScreen.classDefaultsCardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              AgentSettingsConstants.classDefaultsTitle,
              style: theme.textTheme.titleMedium?.copyWith(
                fontWeight: FontWeight.bold,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              AgentSettingsConstants.classDefaultsSubtitle,
              style: theme.textTheme.bodySmall,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            for (final MapEntry<String, PolicyDecisionOption> entry
                in config.classDecisions.entries)
              Padding(
                padding: const EdgeInsets.symmetric(
                    vertical: LayoutConstants.spacingFine),
                child: LayoutBuilder(
                  builder: (context, constraints) {
                    final bool isCompact = constraints.maxWidth <
                        LayoutConstants.policyClassCompactBreakpoint;
                    final PolicyPermissionClass? knownClass =
                        PolicyPermissionClass.tryFromWireName(entry.key);
                    final textColumn = Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: <Widget>[
                        Text(
                          knownClass?.title ?? entry.key,
                          style: theme.textTheme.bodyMedium?.copyWith(
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                        if (knownClass != null)
                          Text(
                            knownClass.subtitle,
                            style: theme.textTheme.bodySmall?.copyWith(
                              color: theme.colorScheme.onSurfaceVariant,
                            ),
                          ),
                      ],
                    );

                    final segmentedBtn = SegmentedButton<PolicyDecisionOption>(
                      key: PolicySettingsScreen.classSegmentKey(entry.key),
                      showSelectedIcon: !isCompact,
                      style: SegmentedButton.styleFrom(
                        selectedBackgroundColor:
                            theme.colorScheme.primaryContainer.withValues(
                          alpha: PolicySettingsScreenConstants
                              .selectedSegmentBackgroundAlpha,
                        ),
                        visualDensity: VisualDensity.compact,
                        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                      ),
                      segments: <ButtonSegment<PolicyDecisionOption>>[
                        for (final PolicyDecisionOption opt
                            in PolicyDecisionOption.values)
                          ButtonSegment<PolicyDecisionOption>(
                            value: opt,
                            label: KeyedSubtree(
                              key: PolicySettingsScreen.classOptionKey(
                                entry.key,
                                opt,
                              ),
                              child: Text(
                                opt.displayName,
                                maxLines: 1,
                                softWrap: false,
                                style: const TextStyle(
                                  fontSize: LayoutConstants.fontSizeCaption,
                                ),
                              ),
                            ),
                          ),
                      ],
                      selected: <PolicyDecisionOption>{entry.value},
                      onSelectionChanged:
                          (Set<PolicyDecisionOption> selection) {
                        agentNotifier.setClassDecision(
                          entry.key,
                          selection.first,
                        );
                      },
                    );

                    if (isCompact) {
                      return Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: <Widget>[
                          textColumn,
                          const SizedBox(height: LayoutConstants.spacingFine),
                          Align(
                            alignment: Alignment.centerLeft,
                            child: segmentedBtn,
                          ),
                        ],
                      );
                    }

                    return Row(
                      children: <Widget>[
                        Expanded(child: textColumn),
                        const SizedBox(width: LayoutConstants.spacingSmall),
                        segmentedBtn,
                      ],
                    );
                  },
                ),
              ),
          ],
        ),
      ),
    );
  }

  Widget _buildPerToolDecisionsCard(
    WidgetRef ref,
    ThemeData theme,
    AgentConfig config,
    AgentConfigNotifier agentNotifier,
  ) {
    return Card(
      key: PolicySettingsScreen.toolOverridesCardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              AgentSettingsConstants.toolOverridesTitle,
              style: theme.textTheme.titleMedium?.copyWith(
                fontWeight: FontWeight.bold,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              AgentSettingsConstants.toolOverridesSubtitle,
              style: theme.textTheme.bodySmall,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            for (final MapEntry<String, PolicyDecisionOption> entry
                in config.toolOverrides.entries)
              Padding(
                padding: const EdgeInsets.symmetric(
                    vertical: LayoutConstants.spacingFine),
                child: LayoutBuilder(
                  builder: (context, constraints) {
                    final bool isCompact = constraints.maxWidth <
                        LayoutConstants.policyClassCompactBreakpoint;
                    final PolicyToolId? knownTool =
                        PolicyToolId.tryFromWireName(entry.key);
                    final textColumn = Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: <Widget>[
                        Text(
                          knownTool?.title ?? entry.key,
                          style: theme.textTheme.bodyMedium?.copyWith(
                            fontWeight: FontWeight.w600,
                          ),
                        ),
                        if (knownTool != null)
                          Text(
                            knownTool.subtitle,
                            style: theme.textTheme.bodySmall?.copyWith(
                              color: theme.colorScheme.onSurfaceVariant,
                            ),
                          ),
                      ],
                    );

                    final segmentedBtn = SegmentedButton<PolicyDecisionOption>(
                      key: PolicySettingsScreen.toolSegmentKey(entry.key),
                      showSelectedIcon: !isCompact,
                      style: SegmentedButton.styleFrom(
                        selectedBackgroundColor:
                            theme.colorScheme.primaryContainer.withValues(
                          alpha: PolicySettingsScreenConstants
                              .selectedSegmentBackgroundAlpha,
                        ),
                        visualDensity: VisualDensity.compact,
                        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                      ),
                      segments: <ButtonSegment<PolicyDecisionOption>>[
                        for (final PolicyDecisionOption opt
                            in PolicyDecisionOption.values)
                          ButtonSegment<PolicyDecisionOption>(
                            value: opt,
                            label: KeyedSubtree(
                              key: PolicySettingsScreen.toolOptionKey(
                                entry.key,
                                opt,
                              ),
                              child: Text(
                                opt.displayName,
                                maxLines: 1,
                                softWrap: false,
                                style: const TextStyle(
                                  fontSize: LayoutConstants.fontSizeCaption,
                                ),
                              ),
                            ),
                          ),
                      ],
                      selected: <PolicyDecisionOption>{entry.value},
                      onSelectionChanged:
                          (Set<PolicyDecisionOption> selection) {
                        final PolicyDecisionOption chosen = selection.first;
                        agentNotifier.setToolOverride(entry.key, chosen);
                        ref
                            .read(settingsProvider.notifier)
                            .toggleToolPermission(
                              entry.key,
                              chosen != PolicyDecisionOption.deny,
                            );
                      },
                    );

                    if (isCompact) {
                      return Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: <Widget>[
                          textColumn,
                          const SizedBox(height: LayoutConstants.spacingFine),
                          Align(
                            alignment: Alignment.centerLeft,
                            child: segmentedBtn,
                          ),
                        ],
                      );
                    }

                    return Row(
                      children: <Widget>[
                        Expanded(child: textColumn),
                        const SizedBox(width: LayoutConstants.spacingSmall),
                        segmentedBtn,
                      ],
                    );
                  },
                ),
              ),
          ],
        ),
      ),
    );
  }
}
