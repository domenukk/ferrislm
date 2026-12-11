import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/scheduled_tasks_constants.dart';
import '../../../core/constants/theme_constants.dart';
import 'scheduled_task_types.dart';

/// Expandable execution log box showing terminal icon, outcome, duration, and stdout/stderr tail.
class ScheduledTaskLogPanel extends StatelessWidget {
  final ScheduledScriptTask task;
  final ScriptRunSummary? lastRun;

  const ScheduledTaskLogPanel({
    super.key,
    required this.task,
    this.lastRun,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final run = lastRun;

    final String stdoutText = run?.stdoutTail.trim() ?? '';
    final String stderrText = run?.stderrTail.trim() ?? '';
    final TextStyle? monoStyle = theme.textTheme.bodySmall?.copyWith(
      fontFamily: ThemeConstants.monospaceFontFamily,
      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
      fontSize: ScheduledTasksConstants.monospaceLogFontSize,
      color: colors.onSurfaceVariant,
    );
    final TextStyle? stderrStyle = monoStyle?.copyWith(color: colors.error);

    final Widget contentChild;
    if (run == null) {
      contentChild = Text(
        'No runs recorded yet for ${task.script.relPath}',
        style: monoStyle,
      );
    } else if (stdoutText.isNotEmpty && stderrText.isNotEmpty) {
      contentChild = Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Text('[stdout]\n$stdoutText', style: monoStyle),
          const SizedBox(height: 4.0),
          Text('[stderr]\n$stderrText', style: stderrStyle),
        ],
      );
    } else if (stdoutText.isNotEmpty) {
      contentChild = Text(stdoutText, style: monoStyle);
    } else if (stderrText.isNotEmpty) {
      contentChild = Text(stderrText, style: stderrStyle);
    } else {
      contentChild = Text(
        'Completed (${describeRunOutcome(run.outcome)})',
        style: monoStyle,
      );
    }

    return Container(
      key: Key(ScheduledTasksConstants.taskLogPanelKey(task.taskId)),
      padding: const EdgeInsets.only(
        left: LayoutConstants.spacingSmall,
        top: 2.0,
        bottom: 2.0,
      ),
      decoration: BoxDecoration(
        border: Border(
          left: BorderSide(
            color: colors.outlineVariant.withValues(alpha: 0.7),
            width: 2.0,
          ),
        ),
      ),
      child: contentChild,
    );
  }
}
