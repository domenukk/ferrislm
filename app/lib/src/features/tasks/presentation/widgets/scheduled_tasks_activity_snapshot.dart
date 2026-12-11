import '../../../../core/constants/string_constants.dart';
import '../../../activity/background_activity_panel.dart';
import '../../../chat/providers/runs_provider.dart';
import '../../../project/domain/script_kind.dart';
import '../scheduled_task_types.dart';

/// Pure data transformation bridge preparing live activity snapshots
/// for [BackgroundActivityPanel] from active runs and scheduled tasks.
abstract final class ScheduledTasksActivityBridge {
  static const int subagentStepInitial = 0;
  static const int subagentStepCompleted = 1;
  static const int subagentSingleStepMax = 1;

  /// Builds a strongly typed [ActivitySnapshotModel] from live [RunsState] and [scheduledTasks].
  static ActivitySnapshotModel buildLiveActivitySnapshot({
    required RunsState runsState,
    required List<ScheduledScriptTask> scheduledTasks,
  }) {
    final subagents = runsState.runs
        .where(
          (r) =>
              r.spec.parent != null &&
              r.status.map(
                queued: (_) => true,
                running: (_) => true,
                yielded: (_) => true,
                completed: (_) => false,
                stopped: (_) => false,
                failed: (_) => false,
              ),
        )
        .map(
          (r) => ActivitySubagentItem(
            subagentRunId: r.id.field0,
            role: StringConstants.subagentRoleSubagent,
            modelId: r.spec.model.model,
            stepsCompleted: r.status.map(
              queued: (_) => subagentStepInitial,
              running: (_) => subagentStepCompleted,
              yielded: (_) => subagentStepCompleted,
              completed: (_) => subagentStepCompleted,
              stopped: (_) => subagentStepCompleted,
              failed: (_) => subagentStepInitial,
            ),
            maxSteps: subagentSingleStepMax,
            isActive: true,
            tokensGenerated: r.completionTokens,
          ),
        )
        .toList(growable: false);

    final timers = scheduledTasks
        .map(
          (t) => ActivityTimerItem(
            timerId: t.taskId,
            prompt: '${t.script.relPath} · ${describeScheduleSpec(t.spec)}',
            fireAtUnixMs: t.fireAtUnixMs.toInt(),
            isArmed: t.state is ScheduledTaskState_Armed,
            enabled: t.state is ScheduledTaskState_Armed,
            scheduleSpec: describeScheduleSpec(t.spec),
            payloadKind: t.script.runner.label,
            description: t.label,
          ),
        )
        .toList(growable: false);

    return ActivitySnapshotModel(
      tasks: const <ActivityTaskItem>[],
      subagents: subagents,
      timers: timers,
    );
  }

  /// Evaluates whether [task] matches the given search filter [query].
  static bool matchesTask(ScheduledScriptTask task, String query) {
    final normalized = query.trim().toLowerCase();
    if (normalized.isEmpty) return true;
    final stateLabel =
        ScheduledTaskStatePresentation.of(task.state).label.toLowerCase();
    final specText = describeScheduleSpec(task.spec).toLowerCase();
    final outcomeText = task.lastRun != null
        ? describeRunOutcome(task.lastRun!.outcome).toLowerCase()
        : '';
    return task.label.toLowerCase().contains(normalized) ||
        task.script.relPath.toLowerCase().contains(normalized) ||
        task.script.rootId.toLowerCase().contains(normalized) ||
        task.taskId.toString().toLowerCase().contains(normalized) ||
        task.script.runner.label.toLowerCase().contains(normalized) ||
        stateLabel.contains(normalized) ||
        specText.contains(normalized) ||
        outcomeText.contains(normalized);
  }
}
