import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/scheduled_tasks_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/notifications/notification_coordinator.dart';
import '../../../core/router/app_router.dart';
import '../../../core/services/script_runner_service.dart';
import '../../../core/services/workspace_service.dart';
import '../../../rust/api/activity_controls.dart' as activity_api;
import '../../activity/background_activity_panel.dart';
import '../../chat/providers/runs_provider.dart';
import '../../project/domain/script_kind.dart';
import '../../project/presentation/file_preview_workbench.dart';
import '../../project/providers/project_provider.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../terminal/terminal_pane.dart';
import '../domain/automation_agent_handoff.dart';
import '../providers/scheduled_tasks_provider.dart';
import 'active_agents_overview_card.dart';
import 'schedule_script_dialog.dart';
import 'scheduled_task_tile.dart';
import 'scheduled_task_types.dart';
import 'scheduled_wakeup_status_line.dart';
import 'widgets/scheduled_tasks_activity_snapshot.dart';
import 'widgets/scheduled_tasks_list_view.dart';
import 'widgets/scheduled_tasks_status_cards.dart';
import 'widgets/scheduled_tasks_subtabs_bar.dart';

export 'active_agents_overview_card.dart';
export 'scheduled_task_tile.dart';
export 'widgets/scheduled_tasks_activity_snapshot.dart';
export 'widgets/scheduled_tasks_list_view.dart';
export 'widgets/scheduled_tasks_status_cards.dart';
export 'widgets/scheduled_tasks_subtabs_bar.dart';

/// Unified overview screen for active agents, interactive Shell/Python REPL, live activity, and scheduled script tasks.
class ScheduledTasksScreen extends ConsumerStatefulWidget {
  const ScheduledTasksScreen({super.key});

  /// Route title shown in the app bar.
  static const String title = 'Agents & Tasks';

  /// Short label used by navigation rails and entry-point buttons.
  static const String navLabel = 'Agents';

  @override
  ConsumerState<ScheduledTasksScreen> createState() =>
      _ScheduledTasksScreenState();
}

class _ScheduledTasksScreenState extends ConsumerState<ScheduledTasksScreen> {
  String _searchQuery = '';
  AgentsWorkbenchSubTab _selectedSubTab = AgentsWorkbenchSubTab.overview;
  TerminalEngineKind _terminalEngine =
      kIsWeb ? TerminalEngineKind.flmBox : TerminalEngineKind.sandboxedShell;

  void _showTaskErrorNotice(String message) {
    if (!mounted) return;
    NotificationCoordinator.notifyFromSnackBar(
      context,
      SnackBar(content: Text(message)),
    );
  }

  void _openAutomationInAgentChat(BuildContext context) {
    AutomationAgentHandoff.openInChat(
      context: context,
      ref: ref,
    );
  }

  Future<void> _openScheduleDialog(BuildContext context) async {
    final projectState = ref.read(projectProvider);
    final rootId =
        projectState.activeProject?.id ?? defaultSandboxWorkspaceRoot.id;
    final List<String> allFiles = ref
        .read(projectProvider.notifier)
        .allLoadedFileItems
        .where(
          (f) =>
              !f.isDirectory && FilePreviewWorkbench.isRunnableScript(f.name),
        )
        .map((f) => f.path)
        .toList(growable: false);
    final List<String> runnablePaths = allFiles.isNotEmpty
        ? allFiles
        : projectState.currentFiles
            .where(
              (f) =>
                  !f.isDirectory &&
                  FilePreviewWorkbench.isRunnableScript(f.name),
            )
            .map((f) => f.path)
            .toList(growable: false);
    final initialPath = runnablePaths.isNotEmpty
        ? runnablePaths.first
        : ScheduledTasksConstants.defaultBgScript;
    final initialRunner =
        ScriptKind.forFileName(initialPath) == ScriptKind.shell
            ? ScriptRunner.systemShell
            : ScriptRunner.embeddedPython;
    final req = await ScheduleScriptDialog.show(
      context,
      RunScriptRequest(
        rootId: rootId,
        relPath: initialPath,
        runner: initialRunner,
        args: const <String>[],
      ),
      allowEditingScriptPath: true,
      availableScriptPaths: runnablePaths,
      onAskAgent: () => _openAutomationInAgentChat(context),
    );
    if (!mounted || req == null) return;
    try {
      await ref.read(scheduledTasksProvider.notifier).schedule(req);
    } on Object catch (err, st) {
      debugPrint('Failed scheduling script task: $err\n$st');
      _showTaskErrorNotice(ScheduledTasksConstants.scheduleFailedNotice(err));
    }
  }

  static const String _kScheduledScriptIdPrefix = 'sst_';
  static const Set<String> _kInterpreterPrefixes = <String>{
    'python',
    'python3',
    'sh',
    'bash',
  };
  static const Set<String> _kShellPrefixes = <String>{'sh', 'bash'};

  ({String relPath, List<String> args, ScriptRunner runner})
      _parseLaunchCommand(String command) {
    final List<String> parts = command
        .trim()
        .split(RegExp(r'\s+'))
        .where((String s) => s.isNotEmpty)
        .toList(growable: false);
    final bool hasPrefix = parts.length > 1 &&
        _kInterpreterPrefixes.contains(parts.first.toLowerCase());
    final String relPath = hasPrefix
        ? parts[1]
        : (parts.isNotEmpty ? parts.first : command.trim());
    final List<String> args = hasPrefix
        ? parts.sublist(2)
        : (parts.length > 1 ? parts.sublist(1) : const <String>[]);
    final bool isShell = ScriptKind.forFileName(relPath) == ScriptKind.shell ||
        (parts.isNotEmpty &&
            _kShellPrefixes.contains(parts.first.toLowerCase()));
    return (
      relPath: relPath,
      args: args,
      runner: isShell ? ScriptRunner.systemShell : ScriptRunner.embeddedPython,
    );
  }

  Future<void> _cancelActivityHandle(String handleId) async {
    try {
      if (handleId.startsWith(StudioAndAttachmentStrings.taskIdPrefix)) {
        await activity_api.cancelTask(taskId: handleId);
      } else if (handleId
          .startsWith(StudioAndAttachmentStrings.subagentIdPrefix)) {
        await activity_api.cancelSubagent(runId: handleId);
      } else if (handleId.startsWith(_kScheduledScriptIdPrefix)) {
        await ref.read(scheduledTasksProvider.notifier).remove(handleId);
      } else if (handleId
          .startsWith(StudioAndAttachmentStrings.timerIdPrefix)) {
        await activity_api.unregisterScheduledTask(timerId: handleId);
      } else {
        await activity_api.cancelTask(taskId: handleId);
      }
    } on Object catch (err, st) {
      debugPrint('Failed cancelling handle $handleId: $err\n$st');
      _showTaskErrorNotice(ScheduledTasksConstants.cancelFailedNotice(err));
    }
  }

  @override
  Widget build(BuildContext context) {
    final tasks = ref.watch(scheduledTasksProvider);

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints paneConstraints) {
        final bool isMobileWidth = paneConstraints.maxWidth <
            ScheduledTasksConstants.mobileWidthBreakpoint;
        final bool isCompactPane = paneConstraints.maxWidth <
            ScheduledTasksConstants.compactPaneBreakpoint;

        return Scaffold(
          key: const Key(ScheduledTasksConstants.tasksScreenKey),
          appBar: _buildAppBar(
            context: context,
            isMobileWidth: isMobileWidth,
            isCompactPane: isCompactPane,
          ),
          body: switch (_selectedSubTab) {
            AgentsWorkbenchSubTab.terminal => UserTerminalPane(
                sessionId: 'agents_terminal',
                cwd: '/workspace',
                initialEngine: _terminalEngine,
              ),
            AgentsWorkbenchSubTab.activity => BackgroundActivityPanel(
                expandFullWidth: true,
                initialSnapshot:
                    ScheduledTasksActivityBridge.buildLiveActivitySnapshot(
                  runsState: ref.watch(runsProvider),
                  scheduledTasks:
                      tasks.valueOrNull ?? const <ScheduledScriptTask>[],
                ),
                onLaunchTask: (String command) async {
                  final projectState = ref.read(projectProvider);
                  final rootId = projectState.activeProject?.id ??
                      defaultSandboxWorkspaceRoot.id;
                  final (:relPath, :args, :runner) =
                      _parseLaunchCommand(command);
                  int exitCode = -1;
                  String? unavailableReason;
                  await for (final event
                      in ref.read(scriptRunnerServiceProvider).runScript(
                            RunScriptRequest(
                              rootId: rootId,
                              relPath: relPath,
                              runner: runner,
                              args: args,
                            ),
                          )) {
                    if (event is ScriptRunEvent_Exited) {
                      exitCode = event.code;
                    } else if (event is ScriptRunEvent_Unavailable) {
                      unavailableReason = event.reason;
                    } else if (event is ScriptRunEvent_Denied) {
                      unavailableReason = event.reason;
                    }
                  }
                  return ActivityTaskItem(
                    taskId: '',
                    toolName: 'background_shell',
                    stateLabel: unavailableReason != null
                        ? 'Unavailable ($unavailableReason)'
                        : (exitCode == 0
                            ? 'Completed (exit 0)'
                            : 'Failed (exit $exitCode)'),
                    headline: command,
                    scriptDescription: command,
                    cwd: '/workspace',
                  );
                },
                onCancelHandle: (String handleId) async {
                  await _cancelActivityHandle(handleId);
                  ref.read(scheduledTasksProvider.notifier).refresh();
                  ref.read(runsProvider.notifier).refresh();
                },
                onCancelAllTasks: () async {
                  try {
                    await activity_api.cancelAllTasks();
                  } on Object catch (err, st) {
                    debugPrint('Failed cancelling all tasks: $err\n$st');
                    _showTaskErrorNotice(
                      ScheduledTasksConstants.cancelFailedNotice(err),
                    );
                  }
                  ref.read(scheduledTasksProvider.notifier).refresh();
                },
                onCancelAllSubagents: () async {
                  try {
                    await activity_api.cancelAllSubagents();
                  } on Object catch (err, st) {
                    debugPrint('Failed cancelling all subagents: $err\n$st');
                    _showTaskErrorNotice(
                      ScheduledTasksConstants.cancelFailedNotice(err),
                    );
                  }
                  ref.read(runsProvider.notifier).refresh();
                },
                onUnregisterAllTimers: () async {
                  try {
                    await activity_api.unregisterAllScheduledTasks();
                  } on Object catch (err, st) {
                    debugPrint('Failed unregistering all timers: $err\n$st');
                    _showTaskErrorNotice(
                      ScheduledTasksConstants.cancelFailedNotice(err),
                    );
                  }
                  ref.read(scheduledTasksProvider.notifier).refresh();
                },
                onToggleTimerEnabled: (String timerId, bool enabled) async {
                  try {
                    final ScriptRunnerService runnerService =
                        ref.read(scriptRunnerServiceProvider);
                    if (timerId.startsWith(_kScheduledScriptIdPrefix) &&
                        runnerService is! FrbScriptRunnerService) {
                      final notifier =
                          ref.read(scheduledTasksProvider.notifier);
                      if (!enabled) {
                        await notifier.cancel(timerId);
                      } else {
                        final List<ScheduledScriptTask> current =
                            ref.read(scheduledTasksProvider).valueOrNull ??
                                const <ScheduledScriptTask>[];
                        final ScheduledScriptTask? match = current
                            .where((t) => t.taskId == timerId)
                            .firstOrNull;
                        if (match != null) {
                          await notifier.schedule(
                            ScheduleScriptRequest(
                              script: match.script,
                              spec: match.spec,
                              label: match.label,
                            ),
                          );
                          await notifier.remove(timerId);
                        }
                      }
                    } else {
                      await activity_api.setScheduledTaskEnabled(
                        timerId: timerId,
                        enabled: enabled,
                      );
                    }
                  } on Object catch (err, st) {
                    debugPrint('Failed toggling timer $timerId: $err\n$st');
                    _showTaskErrorNotice(
                      ScheduledTasksConstants.updateTimerFailedNotice(err),
                    );
                  }
                  ref.read(scheduledTasksProvider.notifier).refresh();
                },
              ),
            AgentsWorkbenchSubTab.overview => _buildOverviewBody(
                context,
                tasks,
              ),
          },
          bottomNavigationBar: _selectedSubTab == AgentsWorkbenchSubTab.overview
              ? const ScheduledWakeupStatusLine(
                  key: Key(ScheduledTasksConstants.wakeupStatusLineKey),
                )
              : null,
        );
      },
    );
  }

  PreferredSizeWidget _buildAppBar({
    required BuildContext context,
    required bool isMobileWidth,
    required bool isCompactPane,
  }) {
    return AppBar(
      automaticallyImplyLeading: false,
      toolbarHeight: ScheduledTasksConstants.appBarHeight,
      leading: isMobileWidth && ref.watch(routerProvider).history.isNotEmpty
          ? IconButton(
              key: const Key(ScheduledTasksConstants.tasksBackButtonKey),
              tooltip: ScheduledTasksConstants.backTooltip,
              icon: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.arrowBack,
                fallbackIcon: Icons.arrow_back_rounded,
                size: ScheduledTasksConstants.appBarBackIconSize,
                color: Theme.of(context).colorScheme.onSurfaceVariant,
              ),
              onPressed: () => ref.read(routerProvider.notifier).pop(),
            )
          : null,
      title: Row(
        children: <Widget>[
          const Flexible(
            child: Text(
              ScheduledTasksScreen.title,
              overflow: TextOverflow.ellipsis,
            ),
          ),
          if (!isMobileWidth) ...<Widget>[
            const SizedBox(width: 10.0),
            Expanded(
              child: ScheduledTasksSubTabsBar(
                selectedSubTab: _selectedSubTab,
                onTabSelected: (tab) => setState(() => _selectedSubTab = tab),
                useShortLabels: isCompactPane,
              ),
            ),
          ],
        ],
      ),
      bottom: isMobileWidth
          ? PreferredSize(
              preferredSize: const Size.fromHeight(
                ScheduledTasksConstants.compactTabBarHeight,
              ),
              child: Padding(
                padding: const EdgeInsets.symmetric(
                  horizontal: 12.0,
                  vertical: 4.0,
                ),
                child: ScheduledTasksSubTabsBar(
                  selectedSubTab: _selectedSubTab,
                  onTabSelected: (tab) => setState(() => _selectedSubTab = tab),
                  compact: true,
                ),
              ),
            )
          : null,
      actions: <Widget>[
        if (_selectedSubTab == AgentsWorkbenchSubTab.overview)
          Padding(
            padding: const EdgeInsets.only(right: 8.0),
            child: FilledButton.icon(
              key: const Key(ScheduledTasksConstants.tasksAddButtonKey),
              icon: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.reasoningSpark,
                fallbackIcon: Icons.auto_awesome_outlined,
                size: ScheduledTasksConstants.actionIconSize,
                color: Theme.of(context).colorScheme.onPrimary,
                isHighlighted: true,
              ),
              label: const Text(ScheduledTasksConstants.newTask),
              style: FilledButton.styleFrom(
                elevation: 0,
                visualDensity: VisualDensity.compact,
                padding: const EdgeInsets.symmetric(
                  horizontal: 12.0,
                  vertical: 6.0,
                ),
              ),
              onPressed: () => _openAutomationInAgentChat(context),
            ),
          ),
      ],
    );
  }

  Widget _buildOverviewBody(
    BuildContext context,
    AsyncValue<List<ScheduledScriptTask>> tasks,
  ) {
    return tasks.when(
      loading: () => ListView(
        padding: const EdgeInsets.only(bottom: LayoutConstants.spacingLarge),
        children: <Widget>[
          _buildOverviewCardPadding(),
          const Padding(
            padding: EdgeInsets.all(LayoutConstants.spacingLarge),
            child: Center(child: CircularProgressIndicator()),
          ),
        ],
      ),
      error: (error, stackTrace) => ListView(
        padding: const EdgeInsets.only(bottom: LayoutConstants.spacingLarge),
        children: <Widget>[
          _buildOverviewCardPadding(),
          SchedulerUnavailableCard(
            key: const Key(ScheduledTasksConstants.tasksErrorKey),
            message: error.toString(),
          ),
        ],
      ),
      data: (list) => ScheduledTasksListView(
        tasks: list,
        searchQuery: _searchQuery,
        onSearchQueryChanged: (q) => setState(() => _searchQuery = q),
        onScheduleTask: () => _openAutomationInAgentChat(context),
        onManualSchedule: () => _openScheduleDialog(context),
        onOpenActivity: () => setState(
          () => _selectedSubTab = AgentsWorkbenchSubTab.activity,
        ),
        onOpenTerminal: (engine) => setState(() {
          _terminalEngine = engine;
          _selectedSubTab = AgentsWorkbenchSubTab.terminal;
        }),
      ),
    );
  }

  Widget _buildOverviewCardPadding() {
    return Padding(
      padding: const EdgeInsets.fromLTRB(
        LayoutConstants.spacingMedium,
        LayoutConstants.spacingSmall,
        LayoutConstants.spacingMedium,
        0,
      ),
      child: ActiveAgentsOverviewCard(
        key: const Key(ScheduledTasksConstants.tasksOverviewCardKey),
        onOpenActivity: () => setState(
          () => _selectedSubTab = AgentsWorkbenchSubTab.activity,
        ),
        onOpenTerminal: (engine) => setState(() {
          _terminalEngine = engine;
          _selectedSubTab = AgentsWorkbenchSubTab.terminal;
        }),
      ),
    );
  }
}
