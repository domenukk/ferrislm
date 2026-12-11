import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/scheduled_tasks_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/services/script_runner_service.dart';
import '../../../rust/api/activity_controls.dart' as activity_api;
import '../providers/scheduled_tasks_provider.dart';
import 'scheduled_task_types.dart';

/// Action button row for a scheduled task (Run Now, Disable/Enable Schedule, Remove).
class ScheduledTaskActionBar extends ConsumerWidget {
  final ScheduledScriptTask task;
  final bool isArmed;
  final Future<void> Function(
    BuildContext context,
    Future<String> Function() action,
  ) onGuardedAction;
  final VoidCallback? onToggleArmed;

  const ScheduledTaskActionBar({
    super.key,
    required this.task,
    required this.isArmed,
    required this.onGuardedAction,
    this.onToggleArmed,
  });

  Future<void> _handleToggleArmed(
    BuildContext context,
    WidgetRef ref,
    ScheduledTasksNotifier notifier,
  ) {
    if (onToggleArmed != null) {
      onToggleArmed!();
      return Future<void>.value();
    }
    return onGuardedAction(context, () async {
      final ScriptRunnerService service = ref.read(scriptRunnerServiceProvider);
      if (isArmed) {
        final cancelled = await notifier.cancel(task.taskId);
        return cancelled
            ? 'Disabled schedule for "${task.label}"'
            : '"${task.label}" schedule is already disabled';
      }
      if (service is FrbScriptRunnerService) {
        await activity_api.setScheduledTaskEnabled(
          timerId: task.taskId,
          enabled: true,
        );
        await notifier.refresh();
        return 'Re-enabled schedule for "${task.label}"';
      }
      // Schedule replacement first so an error never loses the existing task.
      await notifier.schedule(
        ScheduleScriptRequest(
          script: task.script,
          spec: task.spec,
          label: task.label,
        ),
      );
      await notifier.remove(task.taskId);
      return 'Re-enabled schedule for "${task.label}"';
    });
  }

  static const EdgeInsets _kCompactButtonPadding = EdgeInsets.symmetric(
    horizontal: 10.0,
    vertical: 4.0,
  );

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final notifier = ref.read(scheduledTasksProvider.notifier);

    return Wrap(
      spacing: LayoutConstants.spacingSmall,
      runSpacing: 4.0,
      children: <Widget>[
        FilledButton.tonalIcon(
          key: Key(ScheduledTasksConstants.taskRunNowKey(task.taskId)),
          style: FilledButton.styleFrom(
            visualDensity: VisualDensity.compact,
            padding: _kCompactButtonPadding,
            tapTargetSize: MaterialTapTargetSize.shrinkWrap,
          ),
          icon: const Icon(
            Icons.play_arrow_rounded,
            size: ScheduledTasksConstants.actionIconSize,
          ),
          label: const Text(StudioAndAttachmentStrings.taskRunNowAction),
          onPressed: () => onGuardedAction(context, () async {
            final summary = await notifier.runNow(task.taskId);
            return 'Ran "${task.label}": '
                '${describeRunOutcome(summary.outcome)}';
          }),
        ),
        OutlinedButton.icon(
          key: Key(ScheduledTasksConstants.taskCancelKey(task.taskId)),
          style: OutlinedButton.styleFrom(
            visualDensity: VisualDensity.compact,
            padding: _kCompactButtonPadding,
            tapTargetSize: MaterialTapTargetSize.shrinkWrap,
          ),
          icon: Icon(
            isArmed
                ? Icons.event_busy_rounded
                : Icons.play_circle_outline_rounded,
            size: ScheduledTasksConstants.actionIconSize,
          ),
          label: Text(
            isArmed
                ? ScheduledTasksConstants.disableSchedule
                : StringConstants.resumeButton,
          ),
          onPressed: () => _handleToggleArmed(context, ref, notifier),
        ),
        TextButton.icon(
          key: Key(ScheduledTasksConstants.taskRemoveKey(task.taskId)),
          style: TextButton.styleFrom(
            visualDensity: VisualDensity.compact,
            padding: _kCompactButtonPadding,
            tapTargetSize: MaterialTapTargetSize.shrinkWrap,
          ),
          icon: const Icon(
            Icons.delete_outline_rounded,
            size: ScheduledTasksConstants.actionIconSize,
          ),
          label: const Text(StudioAndAttachmentStrings.taskRemoveAction),
          onPressed: () => onGuardedAction(context, () async {
            await notifier.remove(task.taskId);
            return 'Removed "${task.label}"';
          }),
        ),
      ],
    );
  }
}
