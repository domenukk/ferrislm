import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/constants/background_activity_constants.dart';
import '../../core/services/script_runner_service.dart';
import '../../core/services/workspace_service_models.dart';
import '../../core/widgets/ui_search_bar.dart';
import '../project/providers/project_provider.dart';
import 'models/activity_snapshot_model.dart';
import 'widgets/activity_goal_tile.dart';
import 'widgets/activity_parked_turn_card.dart';
import 'widgets/activity_quick_runner_card.dart';
import 'widgets/activity_section_card.dart';
import 'widgets/activity_subagent_tile.dart';
import 'widgets/activity_task_tile.dart';
import 'widgets/activity_timer_tile.dart';

export 'models/activity_snapshot_model.dart';
export 'widgets/activity_goal_tile.dart';
export 'widgets/activity_parked_turn_card.dart';
export 'widgets/activity_quick_runner_card.dart';
export 'widgets/activity_section_card.dart';
export 'widgets/activity_subagent_tile.dart';
export 'widgets/activity_task_tile.dart';
export 'widgets/activity_timer_tile.dart';

/// Drawer / panel widget rendering live background tasks, active subagents, armed timers,
/// persistent goals, and any parked turn from `AgentActivitySnapshot` with one-click
/// cancel/stop/pause/unregister controls (`L72.E.3`, `L73.D.2`, `L73.D.3`).
class BackgroundActivityPanel extends ConsumerStatefulWidget {
  const BackgroundActivityPanel({
    super.key,
    required this.initialSnapshot,
    required this.onCancelHandle,
    this.snapshotStream,
    this.onLaunchTask,
    this.onCancelAllTasks,
    this.onCancelAllSubagents,
    this.onUnregisterAllTimers,
    this.onToggleTimerEnabled,
    this.expandFullWidth = false,
  });

  final ActivitySnapshotModel initialSnapshot;
  final Stream<ActivitySnapshotModel>? snapshotStream;
  final CancelActivityHandleCallback onCancelHandle;
  final Future<ActivityTaskItem?> Function(String command)? onLaunchTask;
  final VoidCallback? onCancelAllTasks;
  final VoidCallback? onCancelAllSubagents;
  final VoidCallback? onUnregisterAllTimers;
  final ToggleTimerEnabledCallback? onToggleTimerEnabled;
  final bool expandFullWidth;

  @override
  ConsumerStatefulElement createElement() =>
      _OptionalScopeConsumerStatefulElement(this);

  @override
  ConsumerState<BackgroundActivityPanel> createState() =>
      _BackgroundActivityPanelState();
}

class _OptionalScopeConsumerStatefulElement extends ConsumerStatefulElement {
  _OptionalScopeConsumerStatefulElement(super.widget);

  @override
  void didChangeDependencies() {
    if (getElementForInheritedWidgetOfExactType<UncontrolledProviderScope>() !=
        null) {
      super.didChangeDependencies();
    }
  }
}

class _BackgroundActivityPanelState
    extends ConsumerState<BackgroundActivityPanel> {
  static const double _inlinePillsCardBreakpoint = 480.0;
  static const Set<String> _interpreterPrefixes = <String>{
    'python',
    'python3',
    'sh',
    'bash',
    'zsh',
  };
  static const Set<String> _shellPrefixes = <String>{'sh', 'bash', 'zsh'};

  String _searchQuery = '';
  final TextEditingController _quickTaskController = TextEditingController();
  final List<ActivityTaskItem> _userLaunchedTasks = <ActivityTaskItem>[];
  final Map<String, StreamSubscription<ScriptRunEvent>>
      _activeScriptSubscriptions =
      <String, StreamSubscription<ScriptRunEvent>>{};

  @override
  void dispose() {
    for (final StreamSubscription<ScriptRunEvent> sub
        in _activeScriptSubscriptions.values) {
      unawaited(sub.cancel());
    }
    _activeScriptSubscriptions.clear();
    _quickTaskController.dispose();
    super.dispose();
  }

  (ScriptRunnerService, String) _resolveRunnerAndRoot() {
    if (context.findAncestorWidgetOfExactType<UncontrolledProviderScope>() !=
        null) {
      try {
        final ScriptRunnerService runner = ref.read(
          scriptRunnerServiceProvider,
        );
        final String rootId = ref.read(projectProvider).activeProject?.id ??
            defaultSandboxWorkspaceRoot.id;
        return (runner, rootId);
      } on StateError catch (err) {
        debugPrint(
          '[BackgroundActivityPanel] ProviderScope fallback used: $err',
        );
      }
    }
    return (SandboxScriptRunnerService(), defaultSandboxWorkspaceRoot.id);
  }

  RunScriptRequest _buildRunScriptRequest(String rootId, String cmd) {
    final List<String> parts = cmd
        .split(RegExp(r'\s+'))
        .where((String s) => s.isNotEmpty)
        .toList(growable: false);
    final bool hasPrefix = parts.length > 1 &&
        _interpreterPrefixes.contains(parts.first.toLowerCase());
    final String relPath =
        hasPrefix ? parts[1] : (parts.isNotEmpty ? parts.first : cmd);
    final List<String> args = hasPrefix
        ? parts.sublist(2)
        : (parts.length > 1 ? parts.sublist(1) : const <String>[]);
    final bool isShell = relPath.toLowerCase().endsWith('.sh') ||
        (parts.isNotEmpty &&
            _shellPrefixes.contains(parts.first.toLowerCase()));
    return RunScriptRequest(
      rootId: rootId,
      relPath: relPath,
      runner: isShell ? ScriptRunner.systemShell : ScriptRunner.embeddedPython,
      args: args,
    );
  }

  Future<ActivityTaskItem> _executeViaScriptRunner(
    String taskId,
    String cmd,
  ) async {
    final (ScriptRunnerService runnerService, String rootId) =
        _resolveRunnerAndRoot();
    final RunScriptRequest request = _buildRunScriptRequest(rootId, cmd);

    int exitCode = 0;
    String? failureDetail;
    String? lastOutputLine;
    await Future<void>.delayed(const Duration(milliseconds: 50));
    if (!mounted) {
      return ActivityTaskItem(
        taskId: taskId,
        toolName: 'background_shell',
        stateLabel: 'cancelled',
        headline: 'Cancelled: $cmd',
        scriptDescription: cmd,
        cwd: '/workspace',
      );
    }

    final Completer<ActivityTaskItem> completer = Completer<ActivityTaskItem>();
    late final StreamSubscription<ScriptRunEvent> sub;
    sub = runnerService.runScript(request).listen(
      (ScriptRunEvent event) {
        switch (event) {
          case ScriptRunEvent_Stdout(:final String line):
          case ScriptRunEvent_Stderr(:final String line):
            if (line.trim().isNotEmpty) {
              lastOutputLine = line.trim();
            }
          case ScriptRunEvent_Denied(:final String reason):
          case ScriptRunEvent_Unavailable(:final String reason):
            exitCode = 1;
            failureDetail = reason;
          case ScriptRunEvent_Exited(:final int code):
            exitCode = code;
          case ScriptRunEvent_Started():
          case ScriptRunEvent_ReturnValue():
            break;
        }
      },
      onError: (Object err, StackTrace st) {
        _activeScriptSubscriptions.remove(taskId);
        if (!completer.isCompleted) {
          completer.completeError(err, st);
        }
      },
      onDone: () {
        _activeScriptSubscriptions.remove(taskId);
        final bool succeeded = exitCode == 0 && failureDetail == null;
        if (!completer.isCompleted) {
          completer.complete(
            ActivityTaskItem(
              taskId: taskId,
              toolName: 'background_shell',
              stateLabel: succeeded ? 'completed' : 'failed',
              headline: succeeded ? 'Completed: $cmd' : 'Failed: $cmd',
              scriptDescription: failureDetail ?? lastOutputLine ?? cmd,
              cwd: '/workspace',
            ),
          );
        }
      },
    );
    _activeScriptSubscriptions[taskId] = sub;
    return completer.future;
  }

  void _launchQuickBackgroundTask() {
    final String cmd = _quickTaskController.text.trim();
    if (cmd.isEmpty) {
      return;
    }
    final String taskId =
        'task_${DateTime.now().millisecondsSinceEpoch.toRadixString(16)}';
    final ActivityTaskItem runningItem = ActivityTaskItem(
      taskId: taskId,
      toolName: 'background_shell',
      stateLabel: 'running',
      headline: 'Running: $cmd',
      scriptDescription: cmd,
      cwd: '/workspace',
    );
    setState(() {
      _userLaunchedTasks.insert(0, runningItem);
    });
    final Future<ActivityTaskItem?> taskFuture = widget.onLaunchTask != null
        ? widget.onLaunchTask!(cmd)
        : _executeViaScriptRunner(taskId, cmd);
    unawaited(
      taskFuture.then((ActivityTaskItem? completedItem) {
        if (!mounted || completedItem == null) {
          return;
        }
        final int idx = _userLaunchedTasks.indexWhere(
          (ActivityTaskItem t) => t.taskId == taskId,
        );
        if (idx >= 0) {
          setState(() {
            _userLaunchedTasks[idx] = ActivityTaskItem(
              taskId: taskId,
              toolName: completedItem.toolName,
              stateLabel: completedItem.stateLabel,
              headline: completedItem.headline,
              scriptDescription: completedItem.scriptDescription,
              cwd: completedItem.cwd,
            );
          });
        }
      }, onError: (Object err, StackTrace st) {
        debugPrint(
            '[BackgroundActivityPanel] task execution failed: $err\n$st');
        if (!mounted) return;
        final int idx = _userLaunchedTasks.indexWhere(
          (ActivityTaskItem t) => t.taskId == taskId,
        );
        if (idx >= 0) {
          setState(() {
            _userLaunchedTasks[idx] = ActivityTaskItem(
              taskId: taskId,
              toolName: 'background_shell',
              stateLabel: 'failed',
              headline: 'Failed: $cmd',
              scriptDescription: '$err',
              cwd: '/workspace',
            );
          });
        }
      }),
    );
  }

  void _cancelOrRemoveLocalTask(String handleId) {
    final StreamSubscription<ScriptRunEvent>? activeSub =
        _activeScriptSubscriptions.remove(handleId);
    if (activeSub != null) {
      unawaited(activeSub.cancel());
    }
    final int idx = _userLaunchedTasks
        .indexWhere((ActivityTaskItem t) => t.taskId == handleId);
    if (idx >= 0) {
      setState(() {
        _userLaunchedTasks.removeAt(idx);
      });
    }
    widget.onCancelHandle(handleId);
  }

  @override
  Widget build(BuildContext context) {
    return _buildSnapshotGate(context);
  }

  Widget _buildSnapshotGate(BuildContext context) {
    if (widget.snapshotStream != null) {
      return StreamBuilder<ActivitySnapshotModel>(
        stream: widget.snapshotStream,
        initialData: widget.initialSnapshot,
        builder: (BuildContext ctx, AsyncSnapshot<ActivitySnapshotModel> snap) {
          return _buildPanelContent(ctx, snap.data ?? widget.initialSnapshot);
        },
      );
    }
    return _buildPanelContent(context, widget.initialSnapshot);
  }

  Widget _buildPanelContent(
    BuildContext context,
    ActivitySnapshotModel snapshot,
  ) {
    final ThemeData theme = Theme.of(context);
    final String normalized = _searchQuery.trim().toLowerCase();
    final List<ActivityTaskItem> combinedTasks = <ActivityTaskItem>[
      ..._userLaunchedTasks,
      ...snapshot.tasks,
    ];
    final List<ActivityTaskItem> filteredTasks =
        _filterTasks(combinedTasks, normalized);
    final List<ActivitySubagentItem> filteredSubagents =
        _filterSubagents(snapshot.subagents, normalized);
    final List<ActivityTimerItem> filteredTimers =
        _filterTimers(snapshot.timers, normalized);
    final List<ActivityGoalItem> filteredGoals =
        _filterGoals(snapshot.goals, normalized);

    final int totalCount = combinedTasks.length +
        snapshot.subagents.length +
        snapshot.timers.length +
        snapshot.goals.length;
    final int matchCount = filteredTasks.length +
        filteredSubagents.length +
        filteredTimers.length +
        filteredGoals.length;

    return Drawer(
      key: const Key(BackgroundActivityConstants.drawerKey),
      width: widget.expandFullWidth
          ? double.infinity
          : BackgroundActivityConstants.drawerWidth,
      elevation: widget.expandFullWidth ? 0 : null,
      shape: widget.expandFullWidth ? const RoundedRectangleBorder() : null,
      child: SafeArea(
        child: LayoutBuilder(
          builder: (BuildContext context, BoxConstraints constraints) =>
              _buildPanelListView(
            theme: theme,
            maxWidth: constraints.maxWidth,
            snapshot: snapshot,
            filteredTasks: filteredTasks,
            filteredSubagents: filteredSubagents,
            filteredTimers: filteredTimers,
            filteredGoals: filteredGoals,
            matchCount: matchCount,
            totalCount: totalCount,
          ),
        ),
      ),
    );
  }

  Widget _buildPanelListView({
    required ThemeData theme,
    required double maxWidth,
    required ActivitySnapshotModel snapshot,
    required List<ActivityTaskItem> filteredTasks,
    required List<ActivitySubagentItem> filteredSubagents,
    required List<ActivityTimerItem> filteredTimers,
    required List<ActivityGoalItem> filteredGoals,
    required int matchCount,
    required int totalCount,
  }) {
    final bool isWide =
        maxWidth >= BackgroundActivityConstants.wideLayoutBreakpoint;
    final double filterCardWidth =
        isWide ? (maxWidth - 32 - 12) / 2 : maxWidth - 32;
    final Widget quickLaunchCard = ActivityQuickRunnerCard(
      controller: _quickTaskController,
      onRun: _launchQuickBackgroundTask,
    );
    final Widget searchFilterCard = _buildSearchFilterCard(
      theme: theme,
      cardWidth: filterCardWidth,
      filteredTasksCount: filteredTasks.length,
      filteredSubagentsCount: filteredSubagents.length,
      filteredTimersCount: filteredTimers.length,
      filteredGoalsCount: filteredGoals.length,
      matchCount: matchCount,
      totalCount: totalCount,
    );

    return ListView(
      padding: const EdgeInsets.all(16),
      children: <Widget>[
        if (!widget.expandFullWidth) ...<Widget>[
          _buildDrawerHeaderRow(theme, totalCount),
          const SizedBox(height: 10),
        ],
        ..._buildTopControls(
          isWide: isWide,
          showFilter: totalCount > 0 || _searchQuery.isNotEmpty,
          quickLaunchCard: quickLaunchCard,
          searchFilterCard: searchFilterCard,
        ),
        const SizedBox(height: 12),
        if (snapshot.parked != null) ...<Widget>[
          ActivityParkedTurnCard(
            parked: snapshot.parked!,
            onCancel: widget.onCancelHandle,
          ),
          const SizedBox(height: 12),
        ],
        ..._buildActivitySectionCards(
          isWide: isWide,
          filteredTasks: filteredTasks,
          filteredSubagents: filteredSubagents,
          filteredTimers: filteredTimers,
          filteredGoals: filteredGoals,
        ),
      ],
    );
  }

  List<Widget> _buildTopControls({
    required bool isWide,
    required bool showFilter,
    required Widget quickLaunchCard,
    required Widget searchFilterCard,
  }) {
    if (!showFilter) {
      return <Widget>[quickLaunchCard];
    }
    if (isWide) {
      return <Widget>[
        Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Expanded(child: quickLaunchCard),
            const SizedBox(width: 12),
            Expanded(child: searchFilterCard),
          ],
        ),
      ];
    }
    return <Widget>[
      quickLaunchCard,
      const SizedBox(height: 8),
      searchFilterCard,
    ];
  }

  List<Widget> _buildActivitySectionCards({
    required bool isWide,
    required List<ActivityTaskItem> filteredTasks,
    required List<ActivitySubagentItem> filteredSubagents,
    required List<ActivityTimerItem> filteredTimers,
    required List<ActivityGoalItem> filteredGoals,
  }) {
    final Widget tasksSectionCard = _buildTasksSectionCard(filteredTasks);
    final Widget subagentsSectionCard =
        _buildSubagentsSectionCard(filteredSubagents);
    final Widget timersSectionCard = _buildTimersSectionCard(filteredTimers);
    final Widget goalsSectionCard = _buildGoalsSectionCard(filteredGoals);

    if (isWide) {
      return <Widget>[
        Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Expanded(child: tasksSectionCard),
            const SizedBox(width: 12),
            Expanded(child: subagentsSectionCard),
          ],
        ),
        const SizedBox(height: 12),
        Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Expanded(child: timersSectionCard),
            const SizedBox(width: 12),
            Expanded(child: goalsSectionCard),
          ],
        ),
      ];
    }
    return <Widget>[
      tasksSectionCard,
      const SizedBox(height: 10),
      subagentsSectionCard,
      const SizedBox(height: 10),
      timersSectionCard,
      const SizedBox(height: 10),
      goalsSectionCard,
    ];
  }

  List<ActivityTaskItem> _filterTasks(
    List<ActivityTaskItem> tasks,
    String normalized,
  ) {
    if (normalized.isEmpty) return tasks;
    return tasks
        .where(
          (ActivityTaskItem t) =>
              t.taskId.toLowerCase().contains(normalized) ||
              t.toolName.toLowerCase().contains(normalized) ||
              t.headline.toLowerCase().contains(normalized) ||
              t.stateLabel.toLowerCase().contains(normalized) ||
              (t.scriptDescription?.toLowerCase().contains(normalized) ??
                  false) ||
              (t.cwd?.toLowerCase().contains(normalized) ?? false) ||
              (t.activeNestedTool?.toLowerCase().contains(normalized) ?? false),
        )
        .toList(growable: false);
  }

  List<ActivitySubagentItem> _filterSubagents(
    List<ActivitySubagentItem> subagents,
    String normalized,
  ) {
    if (normalized.isEmpty) return subagents;
    return subagents
        .where(
          (ActivitySubagentItem s) =>
              s.subagentRunId.toLowerCase().contains(normalized) ||
              s.effectiveHandle.toLowerCase().contains(normalized) ||
              s.role.toLowerCase().contains(normalized) ||
              s.modelId.toLowerCase().contains(normalized) ||
              (s.lastToolCall?.toLowerCase().contains(normalized) ?? false) ||
              s.liveDeltaPreview.toLowerCase().contains(normalized),
        )
        .toList(growable: false);
  }

  List<ActivityTimerItem> _filterTimers(
    List<ActivityTimerItem> timers,
    String normalized,
  ) {
    if (normalized.isEmpty) return timers;
    return timers
        .where(
          (ActivityTimerItem t) =>
              t.timerId.toLowerCase().contains(normalized) ||
              t.prompt.toLowerCase().contains(normalized) ||
              t.description.toLowerCase().contains(normalized) ||
              (t.scheduleSpec?.toLowerCase().contains(normalized) ?? false),
        )
        .toList(growable: false);
  }

  List<ActivityGoalItem> _filterGoals(
    List<ActivityGoalItem> goals,
    String normalized,
  ) {
    if (normalized.isEmpty) return goals;
    return goals
        .where(
          (ActivityGoalItem g) =>
              g.goalId.toLowerCase().contains(normalized) ||
              g.statement.toLowerCase().contains(normalized) ||
              (g.lastVerdict?.toLowerCase().contains(normalized) ?? false) ||
              (ActivityGoalTile.formatVerdict(g.lastVerdict)
                      ?.toLowerCase()
                      .contains(normalized) ??
                  false),
        )
        .toList(growable: false);
  }

  Widget _buildDrawerHeaderRow(ThemeData theme, int totalCount) {
    return Row(
      children: <Widget>[
        Expanded(
          child: Text(
            BackgroundActivityConstants.panelTitle,
            style: theme.textTheme.titleLarge?.copyWith(
              fontWeight: FontWeight.bold,
            ),
          ),
        ),
        Text(
          '$totalCount active',
          style: theme.textTheme.labelMedium?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
      ],
    );
  }

  Widget _buildTasksSectionCard(List<ActivityTaskItem> filteredTasks) {
    return ActivitySectionCard(
      icon: Icons.terminal_rounded,
      title:
          '${BackgroundActivityConstants.runningTasksHeader} (${filteredTasks.length})',
      actionKey: const Key(BackgroundActivityConstants.cancelAllTasksButtonKey),
      actionLabel: BackgroundActivityConstants.stopAllLabel,
      onAction: filteredTasks.isNotEmpty
          ? () {
              for (final StreamSubscription<ScriptRunEvent> sub
                  in _activeScriptSubscriptions.values) {
                unawaited(sub.cancel());
              }
              _activeScriptSubscriptions.clear();
              setState(_userLaunchedTasks.clear);
              widget.onCancelAllTasks?.call();
            }
          : null,
      emptyLabel: BackgroundActivityConstants.noTasksEmptyLabel,
      children: <Widget>[
        for (final ActivityTaskItem task in filteredTasks)
          ActivityTaskTile(
            task: task,
            onCancel: _cancelOrRemoveLocalTask,
          ),
      ],
    );
  }

  Widget _buildSubagentsSectionCard(
    List<ActivitySubagentItem> filteredSubagents,
  ) {
    return ActivitySectionCard(
      icon: Icons.hub_outlined,
      title:
          '${BackgroundActivityConstants.activeSubagentsHeader} (${filteredSubagents.length})',
      actionKey:
          const Key(BackgroundActivityConstants.cancelAllSubagentsButtonKey),
      actionLabel: BackgroundActivityConstants.stopAllLabel,
      onAction:
          filteredSubagents.isNotEmpty ? widget.onCancelAllSubagents : null,
      emptyLabel: BackgroundActivityConstants.noSubagentsEmptyLabel,
      children: <Widget>[
        for (final ActivitySubagentItem sub in filteredSubagents)
          ActivitySubagentTile(
            subagent: sub,
            onCancel: widget.onCancelHandle,
          ),
      ],
    );
  }

  Widget _buildTimersSectionCard(List<ActivityTimerItem> filteredTimers) {
    return ActivitySectionCard(
      icon: Icons.event_repeat_rounded,
      title:
          '${BackgroundActivityConstants.scheduledTimersHeader} (${filteredTimers.length})',
      actionKey:
          const Key(BackgroundActivityConstants.unregisterAllTimersButtonKey),
      actionLabel: BackgroundActivityConstants.pauseAllLabel,
      onAction: filteredTimers.isNotEmpty ? widget.onUnregisterAllTimers : null,
      emptyLabel: BackgroundActivityConstants.noTimersEmptyLabel,
      children: <Widget>[
        for (final ActivityTimerItem timer in filteredTimers)
          ActivityTimerTile(
            timer: timer,
            onUnregister: widget.onCancelHandle,
            onToggleEnabled: widget.onToggleTimerEnabled,
          ),
      ],
    );
  }

  Widget _buildGoalsSectionCard(List<ActivityGoalItem> filteredGoals) {
    return ActivitySectionCard(
      icon: Icons.flag_outlined,
      title:
          '${BackgroundActivityConstants.activeGoalsHeader} (${filteredGoals.length})',
      emptyLabel: BackgroundActivityConstants.noGoalsEmptyLabel,
      children: <Widget>[
        for (final ActivityGoalItem goal in filteredGoals)
          ActivityGoalTile(goal: goal),
      ],
    );
  }

  Widget _buildCountPillsScrollRow({
    required int filteredTasksCount,
    required int filteredSubagentsCount,
    required int filteredTimersCount,
    required int filteredGoalsCount,
  }) {
    return SingleChildScrollView(
      scrollDirection: Axis.horizontal,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          ActivityMetricPill(
            text:
                '$filteredTasksCount ${filteredTasksCount == 1 ? "Task" : "Tasks"}',
          ),
          const SizedBox(width: 6),
          ActivityMetricPill(
            text:
                '$filteredSubagentsCount ${filteredSubagentsCount == 1 ? "Subagent" : "Subagents"}',
          ),
          const SizedBox(width: 6),
          ActivityMetricPill(
            text:
                '$filteredTimersCount ${filteredTimersCount == 1 ? "Timer" : "Timers"}',
          ),
          const SizedBox(width: 6),
          ActivityMetricPill(
            text:
                '$filteredGoalsCount ${filteredGoalsCount == 1 ? "Goal" : "Goals"}',
          ),
        ],
      ),
    );
  }

  Widget _buildSearchFilterCard({
    required ThemeData theme,
    required double cardWidth,
    required int filteredTasksCount,
    required int filteredSubagentsCount,
    required int filteredTimersCount,
    required int filteredGoalsCount,
    required int matchCount,
    required int totalCount,
  }) {
    final String hintText =
        cardWidth < BackgroundActivityConstants.ultraCompactSearchBreakpoint
            ? BackgroundActivityConstants.searchUltraCompactPlaceholder
            : (cardWidth < BackgroundActivityConstants.compactSearchBreakpoint
                ? BackgroundActivityConstants.searchCompactPlaceholder
                : BackgroundActivityConstants.searchPlaceholder);
    final Widget pillsScrollRow = _buildCountPillsScrollRow(
      filteredTasksCount: filteredTasksCount,
      filteredSubagentsCount: filteredSubagentsCount,
      filteredTimersCount: filteredTimersCount,
      filteredGoalsCount: filteredGoalsCount,
    );
    final bool inlineHeaderAndPills = cardWidth >= _inlinePillsCardBreakpoint;

    return Container(
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow,
        borderRadius: BorderRadius.circular(
          BackgroundActivityConstants.sectionCardRadius,
        ),
        border: Border.all(
          color: theme.colorScheme.outlineVariant.withValues(alpha: 0.5),
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          if (inlineHeaderAndPills)
            Row(
              children: <Widget>[
                Icon(
                  Icons.tune_rounded,
                  size: 14,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
                const SizedBox(width: 6),
                Text(
                  BackgroundActivityConstants.filterActivityTitle,
                  style: theme.textTheme.labelMedium?.copyWith(
                    fontWeight: FontWeight.w700,
                  ),
                ),
                const SizedBox(width: 8),
                Expanded(child: pillsScrollRow),
              ],
            )
          else ...<Widget>[
            Row(
              children: <Widget>[
                Icon(
                  Icons.tune_rounded,
                  size: 14,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
                const SizedBox(width: 6),
                Expanded(
                  child: Text(
                    BackgroundActivityConstants.filterActivityTitle,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.labelMedium?.copyWith(
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 6),
            pillsScrollRow,
          ],
          const SizedBox(height: 8),
          UiSearchBar(
            searchFieldKey: const Key(
              BackgroundActivityConstants.searchFieldKey,
            ),
            clearButtonKey: const Key(
              BackgroundActivityConstants.searchClearButtonKey,
            ),
            hintText: hintText,
            query: _searchQuery,
            onQueryChanged: (String q) => setState(() => _searchQuery = q),
            matchCount: matchCount,
            totalCount: totalCount,
            dense: true,
          ),
        ],
      ),
    );
  }
}
