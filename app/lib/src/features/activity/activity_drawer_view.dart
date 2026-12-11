import 'package:flutter/material.dart';

import '../../core/constants/activity_drawer_constants.dart';
import '../../core/constants/background_activity_constants.dart';
import '../../core/constants/layout_constants.dart';
import '../../core/constants/tool_action_constants.dart';
import '../../rust/api/mirror/models.dart';
import '../composer/models/composer_drop_payload.dart';
import 'models/activity_snapshot_model.dart';
import 'widgets/activity_drawer_row.dart';
import 'widgets/activity_goal_tile.dart';
import 'widgets/activity_parked_turn_card.dart';
import 'widgets/activity_subagent_tile.dart';

/// Calm, low-text content of the right-hand chat activity drawer.
///
/// Shows one centred empty state when nothing is running, otherwise only the
/// non-empty sections (agent runs, parked turn, tasks, subagents, timers,
/// goals) as compact rows. Bulk actions live in a single overflow menu that
/// only appears when there is something to act on. Purely presentational:
/// all data and side effects are injected by the caller.
class ActivityDrawerView extends StatelessWidget {
  const ActivityDrawerView({
    super.key,
    required this.snapshot,
    required this.onClose,
    required this.onCancelHandle,
    this.runs = const <RunSnapshot>[],
    this.onCancelRun,
    this.onCancelAllTasks,
    this.onCancelAllSubagents,
    this.onUnregisterAllTimers,
    this.onToggleTimerEnabled,
    this.onOpenFullView,
    this.clock = DateTime.now,
  });

  /// Latest background activity snapshot (tasks, subagents, timers, goals).
  final ActivitySnapshotModel snapshot;

  /// Agent runs to list; see [inFlightRuns].
  final List<RunSnapshot> runs;
  final VoidCallback onClose;
  final CancelActivityHandleCallback onCancelHandle;
  final ValueChanged<String>? onCancelRun;
  final VoidCallback? onCancelAllTasks;
  final VoidCallback? onCancelAllSubagents;
  final VoidCallback? onUnregisterAllTimers;
  final ToggleTimerEnabledCallback? onToggleTimerEnabled;

  /// Opens the full activity panel (search and ad-hoc command runner).
  final VoidCallback? onOpenFullView;

  /// Time source for relative timer labels.
  final DateTime Function() clock;

  /// In-flight runs (queued, running, yielded), optionally scoped to
  /// [conversationId]. Finished runs are history and stay out of the drawer.
  static List<RunSnapshot> inFlightRuns(
    List<RunSnapshot> runs, {
    String? conversationId,
  }) {
    return runs
        .where(
          (RunSnapshot r) =>
              _isInFlight(r.status) &&
              (conversationId == null ||
                  r.spec.conversation.field0 == conversationId),
        )
        .toList(growable: false);
  }

  static bool _isInFlight(RunStatus status) => switch (status) {
        RunStatus_Queued() ||
        RunStatus_Running() ||
        RunStatus_Yielded() =>
          true,
        _ => false,
      };

  bool get _isEmpty =>
      runs.isEmpty &&
      snapshot.parked == null &&
      snapshot.tasks.isEmpty &&
      snapshot.subagents.isEmpty &&
      snapshot.timers.isEmpty &&
      snapshot.goals.isEmpty;

  List<_BulkAction> _bulkActions() => <_BulkAction>[
        if (snapshot.tasks.isNotEmpty && onCancelAllTasks != null)
          _BulkAction(
            key: BackgroundActivityConstants.cancelAllTasksButtonKey,
            label: ActivityDrawerConstants.stopAllTasksLabel,
            icon: Icons.stop_circle_outlined,
            onSelected: onCancelAllTasks!,
          ),
        if (snapshot.subagents.isNotEmpty && onCancelAllSubagents != null)
          _BulkAction(
            key: BackgroundActivityConstants.cancelAllSubagentsButtonKey,
            label: ActivityDrawerConstants.stopAllSubagentsLabel,
            icon: Icons.hub_outlined,
            onSelected: onCancelAllSubagents!,
          ),
        if (snapshot.timers.isNotEmpty && onUnregisterAllTimers != null)
          _BulkAction(
            key: BackgroundActivityConstants.unregisterAllTimersButtonKey,
            label: ActivityDrawerConstants.clearAllTimersLabel,
            icon: Icons.alarm_off_rounded,
            onSelected: onUnregisterAllTimers!,
          ),
      ];

  @override
  Widget build(BuildContext context) {
    return Column(
      key: const Key(ActivityDrawerConstants.viewKey),
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        _Header(
          bulkActions: _bulkActions(),
          onClose: onClose,
          onOpenFullView: onOpenFullView,
        ),
        Divider(
          height: 1.0,
          color: Theme.of(context).colorScheme.outlineVariant.withValues(
                alpha: ActivityDrawerConstants.rowFillAlpha,
              ),
        ),
        Expanded(
          child: _isEmpty ? const _EmptyState() : _buildSections(context),
        ),
      ],
    );
  }

  Widget _buildSections(BuildContext context) {
    final ActivityParkedTurnItem? parked = snapshot.parked;
    return ListView(
      padding: const EdgeInsets.fromLTRB(
        LayoutConstants.spacingMedium,
        LayoutConstants.spacingMedium,
        LayoutConstants.spacingMedium,
        LayoutConstants.spacingLarge,
      ),
      children: <Widget>[
        if (runs.isNotEmpty)
          _Section(
            id: ActivityDrawerConstants.runsSectionId,
            label: ActivityDrawerConstants.runsSectionLabel,
            rows: runs.map(_runRow).toList(growable: false),
          ),
        if (parked != null)
          _Section(
            id: ActivityDrawerConstants.parkedSectionId,
            label: ActivityDrawerConstants.parkedSectionLabel,
            rows: <Widget>[_parkedRow(parked)],
          ),
        if (snapshot.tasks.isNotEmpty)
          _Section(
            id: ActivityDrawerConstants.tasksSectionId,
            label: ActivityDrawerConstants.tasksSectionLabel,
            rows: snapshot.tasks.map(_taskRow).toList(growable: false),
          ),
        if (snapshot.subagents.isNotEmpty)
          _Section(
            id: ActivityDrawerConstants.subagentsSectionId,
            label: ActivityDrawerConstants.subagentsSectionLabel,
            rows: snapshot.subagents
                .map((ActivitySubagentItem s) => _subagentRow(context, s))
                .toList(growable: false),
          ),
        if (snapshot.timers.isNotEmpty)
          _Section(
            id: ActivityDrawerConstants.timersSectionId,
            label: ActivityDrawerConstants.timersSectionLabel,
            rows: snapshot.timers.map(_timerRow).toList(growable: false),
          ),
        if (snapshot.goals.isNotEmpty)
          _Section(
            id: ActivityDrawerConstants.goalsSectionId,
            label: ActivityDrawerConstants.goalsSectionLabel,
            rows: snapshot.goals.map(_goalRow).toList(growable: false),
          ),
      ],
    );
  }

  Widget _runRow(RunSnapshot run) {
    final String runId = run.id.field0;
    final bool isChild = run.spec.parent != null;
    final String model = run.spec.model.model;
    final double? tokPerSec = run.tokPerSec;
    final (String statusLabel, ActivityRowTone tone) = switch (run.status) {
      RunStatus_Queued(:final int position) => (
          '${ComposerAndCardActionConstants.statusQueuedPrefix}$position',
          ActivityRowTone.idle,
        ),
      RunStatus_Yielded() => (
          ComposerAndCardActionConstants.statusYielded,
          ActivityRowTone.idle,
        ),
      _ => (
          ComposerAndCardActionConstants.statusRunning,
          ActivityRowTone.active
        ),
    };
    return ActivityDrawerRow(
      key: Key(ActivityDrawerConstants.runRowKey(runId)),
      icon: isChild
          ? Icons.subdirectory_arrow_right_rounded
          : Icons.auto_awesome_outlined,
      title: isChild
          ? ActivityDrawerConstants.joinParts(
              <String>[ActivityDrawerConstants.subagentRunTitle, model],
            )
          : model,
      subtitle: ActivityDrawerConstants.joinParts(<String?>[
        statusLabel,
        ActivityDrawerConstants.tokensLabel(run.completionTokens),
        if (tokPerSec != null && tokPerSec > 0)
          '${tokPerSec.toStringAsFixed(1)} tok/s',
      ]),
      tone: tone,
      actions: <ActivityDrawerRowAction>[
        if (onCancelRun != null)
          ActivityDrawerRowAction(
            key: Key(ActivityDrawerConstants.cancelRunKey(runId)),
            icon: Icons.stop_circle_outlined,
            tooltip: ActivityDrawerConstants.stopRunTooltip,
            onPressed: () => onCancelRun!(runId),
          ),
      ],
    );
  }

  Widget _parkedRow(ActivityParkedTurnItem parked) {
    return ActivityDrawerRow(
      key: const Key(ActivityDrawerConstants.parkedRowKey),
      icon: Icons.hourglass_top_rounded,
      title: ActivityDrawerConstants.parkedTitle,
      subtitle: ActivityDrawerConstants.parkedSubtitle(
        ActivityParkedTurnCard.formatWakePolicy(parked.wakePolicy),
        parked.pendingHandles.length,
      ),
      tone: ActivityRowTone.idle,
      actions: <ActivityDrawerRowAction>[
        ActivityDrawerRowAction(
          key: const Key(BackgroundActivityConstants.cancelParkedButtonKey),
          icon: Icons.close_rounded,
          tooltip: ActivityDrawerConstants.unparkTooltip,
          onPressed: () =>
              onCancelHandle(ActivityParkedTurnCard.cancelTargetFor(parked)),
        ),
      ],
    );
  }

  Widget _taskRow(ActivityTaskItem task) {
    final bool hasHeadline = task.headline.isNotEmpty;
    final bool isFailed = task.stateLabel.toLowerCase().contains('fail');
    final ActivityRowTone tone = task.isRunning
        ? ActivityRowTone.active
        : (isFailed ? ActivityRowTone.error : ActivityRowTone.success);
    return ActivityDrawerRow(
      key: Key(BackgroundActivityConstants.taskRowKey(task.taskId)),
      icon: switch (tone) {
        ActivityRowTone.active => Icons.terminal_rounded,
        ActivityRowTone.error => Icons.error_outline_rounded,
        _ => Icons.check_rounded,
      },
      title: hasHeadline ? task.headline : task.toolName,
      subtitle: ActivityDrawerConstants.joinParts(<String?>[
        task.stateLabel,
        if (hasHeadline) task.toolName,
        task.activeNestedTool,
      ]),
      tone: tone,
      actions: <ActivityDrawerRowAction>[
        ActivityDrawerRowAction(
          key: Key(BackgroundActivityConstants.cancelHandleKey(task.taskId)),
          icon:
              task.isRunning ? Icons.stop_circle_outlined : Icons.close_rounded,
          tooltip: BackgroundActivityConstants.cancelTaskTooltip,
          onPressed: () => onCancelHandle(task.taskId),
        ),
      ],
    );
  }

  Widget _subagentRow(BuildContext context, ActivitySubagentItem sub) {
    final ThemeData theme = Theme.of(context);
    final String subtitle = ActivityDrawerConstants.joinParts(<String?>[
      sub.modelId,
      ActivityDrawerConstants.stepLabel(sub.stepsCompleted, sub.maxSteps),
      if (sub.tokensGenerated > 0)
        ActivityDrawerConstants.tokensLabel(sub.tokensGenerated),
    ]);
    final Widget rowWidget = GestureDetector(
      behavior: HitTestBehavior.opaque,
      onTap: () => SubagentInspectionDialog.show(
        context,
        subagentId: sub.subagentRunId,
        handle: sub.effectiveHandle,
        role: sub.role,
        modelId: sub.modelId,
        statusLabel: sub.isActive ? 'running' : 'idle',
        stepLogs: <String>[
          ActivityDrawerConstants.stepLabel(sub.stepsCompleted, sub.maxSteps),
          if (sub.tokensGenerated > 0)
            ActivityDrawerConstants.tokensLabel(sub.tokensGenerated),
          if (sub.lastToolCall != null && sub.lastToolCall!.trim().isNotEmpty)
            'Tool: ${sub.lastToolCall!.trim()}',
          if (sub.liveDeltaPreview.trim().isNotEmpty)
            sub.liveDeltaPreview.trim(),
        ],
      ),
      child: ActivityDrawerRow(
        key: Key(BackgroundActivityConstants.subagentRowKey(sub.subagentRunId)),
        icon: Icons.smart_toy_outlined,
        title: sub.role.isNotEmpty ? sub.role : sub.effectiveHandle,
        subtitle: subtitle,
        tone: sub.isActive ? ActivityRowTone.active : ActivityRowTone.idle,
        actions: <ActivityDrawerRowAction>[
          ActivityDrawerRowAction(
            key: Key(
              BackgroundActivityConstants.cancelHandleKey(sub.subagentRunId),
            ),
            icon: Icons.stop_circle_outlined,
            tooltip: BackgroundActivityConstants.stopSubagentTooltip,
            onPressed: () => onCancelHandle(sub.subagentRunId),
          ),
        ],
      ),
    );
    return Draggable<SubagentDropPayload>(
      data: SubagentDropPayload(
        subagentId: sub.subagentRunId,
        handle: sub.effectiveHandle,
        role: sub.role,
        status: sub.isActive ? 'running' : 'idle',
        modelId: sub.modelId,
        snippet: subtitle,
      ),
      feedback: buildSubagentDragFeedbackPill(theme, sub.effectiveHandle),
      childWhenDragging: Opacity(opacity: 0.45, child: rowWidget),
      child: rowWidget,
    );
  }

  Widget _timerRow(ActivityTimerItem timer) {
    final String title = timer.description.isNotEmpty
        ? timer.description
        : (timer.prompt.isNotEmpty ? timer.prompt : timer.timerId);
    final String subtitle = timer.enabled
        ? ActivityDrawerConstants.joinParts(<String?>[
            timer.scheduleSpec,
            if (timer.fireAtUnixMs > 0)
              ActivityDrawerConstants.nextFireLabel(
                DateTime.fromMillisecondsSinceEpoch(timer.fireAtUnixMs)
                    .difference(clock()),
              ),
          ])
        : ActivityDrawerConstants.pausedLabel;
    return ActivityDrawerRow(
      key: Key(BackgroundActivityConstants.timerRowKey(timer.timerId)),
      icon: timer.enabled ? Icons.schedule_rounded : Icons.pause_rounded,
      title: title,
      subtitle: subtitle,
      tone: timer.enabled ? ActivityRowTone.success : ActivityRowTone.idle,
      actions: <ActivityDrawerRowAction>[
        if (onToggleTimerEnabled != null)
          ActivityDrawerRowAction(
            key: Key(BackgroundActivityConstants.toggleTimerKey(timer.timerId)),
            icon: timer.enabled
                ? Icons.pause_circle_outline_rounded
                : Icons.play_circle_outline_rounded,
            tooltip: timer.enabled
                ? BackgroundActivityConstants.pauseTimerTooltip
                : BackgroundActivityConstants.resumeTimerTooltip,
            onPressed: () =>
                onToggleTimerEnabled!(timer.timerId, !timer.enabled),
          ),
        ActivityDrawerRowAction(
          key: Key(BackgroundActivityConstants.cancelHandleKey(timer.timerId)),
          icon: Icons.alarm_off_rounded,
          tooltip: BackgroundActivityConstants.unregisterTimerTooltip,
          onPressed: () => onCancelHandle(timer.timerId),
        ),
      ],
    );
  }

  Widget _goalRow(ActivityGoalItem goal) {
    return ActivityDrawerRow(
      key: Key(BackgroundActivityConstants.goalRowKey(goal.goalId)),
      icon: Icons.flag_outlined,
      title: goal.statement,
      subtitle: ActivityDrawerConstants.joinParts(<String?>[
        ActivityDrawerConstants.iterationLabel(
          goal.iteration,
          goal.maxIterations,
        ),
        ActivityGoalTile.formatVerdict(goal.lastVerdict),
      ]),
    );
  }
}

@immutable
class _BulkAction {
  const _BulkAction({
    required this.key,
    required this.label,
    required this.icon,
    required this.onSelected,
  });

  final String key;
  final String label;
  final IconData icon;
  final VoidCallback onSelected;
}

class _Header extends StatelessWidget {
  const _Header({
    required this.bulkActions,
    required this.onClose,
    required this.onOpenFullView,
  });

  final List<_BulkAction> bulkActions;
  final VoidCallback onClose;
  final VoidCallback? onOpenFullView;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Padding(
      padding: const EdgeInsets.fromLTRB(
        LayoutConstants.spacingLarge,
        LayoutConstants.spacingSmall,
        LayoutConstants.spacingTiny,
        LayoutConstants.spacingSmall,
      ),
      child: Row(
        children: <Widget>[
          Icon(
            Icons.hub_outlined,
            size: LayoutConstants.iconSizeMedium,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              ActivityDrawerConstants.title,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.titleMedium?.copyWith(
                fontWeight: FontWeight.w700,
              ),
            ),
          ),
          if (onOpenFullView != null)
            IconButton(
              key: const Key(ActivityDrawerConstants.openFullViewButtonKey),
              tooltip: ActivityDrawerConstants.openFullViewTooltip,
              visualDensity: VisualDensity.compact,
              icon: const Icon(
                Icons.open_in_full_rounded,
                size: LayoutConstants.iconSizeSmallMedium,
              ),
              onPressed: onOpenFullView,
            ),
          if (bulkActions.isNotEmpty) _BulkActionsMenu(actions: bulkActions),
          IconButton(
            key: const Key(ActivityDrawerConstants.closeButtonKey),
            tooltip: ActivityDrawerConstants.closeTooltip,
            visualDensity: VisualDensity.compact,
            icon: const Icon(
              Icons.close_rounded,
              size: LayoutConstants.iconSizeSmallMedium,
            ),
            onPressed: onClose,
          ),
        ],
      ),
    );
  }
}

class _BulkActionsMenu extends StatelessWidget {
  const _BulkActionsMenu({required this.actions});

  final List<_BulkAction> actions;

  @override
  Widget build(BuildContext context) {
    return PopupMenuButton<_BulkAction>(
      key: const Key(ActivityDrawerConstants.overflowMenuKey),
      tooltip: ActivityDrawerConstants.moreActionsTooltip,
      icon: const Icon(
        Icons.more_vert_rounded,
        size: LayoutConstants.iconSizeSmallMedium,
      ),
      style: IconButton.styleFrom(visualDensity: VisualDensity.compact),
      onSelected: (_BulkAction action) => action.onSelected(),
      itemBuilder: (BuildContext context) => <PopupMenuEntry<_BulkAction>>[
        for (final _BulkAction action in actions)
          PopupMenuItem<_BulkAction>(
            key: Key(action.key),
            value: action,
            child: Row(
              children: <Widget>[
                Icon(action.icon, size: LayoutConstants.iconSizeSmallMedium),
                const SizedBox(width: LayoutConstants.spacingMedium),
                Flexible(
                  child: Text(
                    action.label,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
              ],
            ),
          ),
      ],
    );
  }
}

class _Section extends StatelessWidget {
  const _Section({required this.id, required this.label, required this.rows});

  final String id;
  final String label;
  final List<Widget> rows;

  @override
  Widget build(BuildContext context) {
    return Padding(
      key: Key(ActivityDrawerConstants.sectionKey(id)),
      padding: const EdgeInsets.only(bottom: LayoutConstants.spacingLarge),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          _SectionLabel(label: label, count: rows.length),
          for (final Widget row in rows) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingFine),
            row,
          ],
        ],
      ),
    );
  }
}

class _SectionLabel extends StatelessWidget {
  const _SectionLabel({required this.label, required this.count});

  final String label;
  final int count;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final TextStyle? base = theme.textTheme.labelSmall?.copyWith(
      fontWeight: FontWeight.w700,
      letterSpacing: ActivityDrawerConstants.sectionLabelLetterSpacing,
    );
    return Padding(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingTiny,
      ),
      child: Row(
        children: <Widget>[
          Flexible(
            child: Text(
              label.toUpperCase(),
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: base?.copyWith(color: theme.colorScheme.onSurfaceVariant),
            ),
          ),
          const SizedBox(width: LayoutConstants.spacingFine),
          Text(
            '$count',
            style: base?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
        ],
      ),
    );
  }
}

class _EmptyState extends StatelessWidget {
  const _EmptyState();

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        return SingleChildScrollView(
          child: ConstrainedBox(
            constraints: BoxConstraints(minHeight: constraints.maxHeight),
            child: Center(
              child: Padding(
                key: const Key(ActivityDrawerConstants.emptyStateKey),
                padding: const EdgeInsets.all(LayoutConstants.spacingXLarge),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: <Widget>[
                    Container(
                      width: ActivityDrawerConstants.emptyIconCircleSize,
                      height: ActivityDrawerConstants.emptyIconCircleSize,
                      decoration: BoxDecoration(
                        color: colors.primary.withValues(
                          alpha: ActivityDrawerConstants.emptyIconTintAlpha,
                        ),
                        shape: BoxShape.circle,
                      ),
                      child: Icon(
                        Icons.bedtime_outlined,
                        size: ActivityDrawerConstants.emptyIconSize,
                        color: colors.primary,
                      ),
                    ),
                    const SizedBox(height: LayoutConstants.spacingLarge),
                    Text(
                      ActivityDrawerConstants.emptyTitle,
                      textAlign: TextAlign.center,
                      style: theme.textTheme.titleSmall?.copyWith(
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                    const SizedBox(height: LayoutConstants.spacingTiny),
                    Text(
                      ActivityDrawerConstants.emptyHint,
                      textAlign: TextAlign.center,
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: colors.onSurfaceVariant.withValues(
                          alpha: ActivityDrawerConstants.emptyHintAlpha,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
      },
    );
  }
}
