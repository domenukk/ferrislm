import 'package:flutter/material.dart';

import '../../../core/constants/background_activity_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/utils/formatting_utils.dart';
import '../models/activity_snapshot_model.dart';

/// Formats the subtitle text for an [ActivityTaskItem] from `scriptDescription`,
/// `cwd`, `ramUsedBytes`, nested tools, and child subagents.
String formatActivityTaskSubtitle(ActivityTaskItem task) {
  final String primaryTitle =
      task.headline.isNotEmpty ? task.headline : task.toolName;
  final List<String> parts = <String>[];

  final String? scriptDesc = task.scriptDescription?.trim();
  if (scriptDesc != null &&
      scriptDesc.isNotEmpty &&
      scriptDesc != primaryTitle) {
    parts.add(scriptDesc);
  } else if (task.headline.isNotEmpty && task.toolName.trim().isNotEmpty) {
    parts.add(task.toolName.trim());
  }

  final String? cwd = task.cwd?.trim();
  if (cwd != null && cwd.isNotEmpty) {
    parts.add(cwd);
  }

  if (task.ramUsedBytes != null && task.ramUsedBytes! > 0) {
    parts.add(FormattingUtils.formatBytes(task.ramUsedBytes!));
  }

  final String? nestedTool = task.activeNestedTool?.trim();
  if (nestedTool != null && nestedTool.isNotEmpty) {
    parts.add('Nested: $nestedTool');
  }

  if (task.childSubagentRuns.isNotEmpty) {
    parts.add('Subagents: ${task.childSubagentRuns.length}');
  }

  if (parts.isEmpty) {
    return task.stateLabel;
  }
  return parts.join(' • ');
}

/// Row tile rendering an active or completed background task item with cancel/stop button.
class ActivityTaskTile extends StatelessWidget {
  final ActivityTaskItem task;
  final ValueChanged<String> onCancel;

  const ActivityTaskTile({
    super.key,
    required this.task,
    required this.onCancel,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String primaryTitle =
        task.headline.isNotEmpty ? task.headline : task.toolName;
    final String subtitleText = formatActivityTaskSubtitle(task);

    return Container(
      key: Key(BackgroundActivityConstants.taskRowKey(task.taskId)),
      margin: const EdgeInsets.only(top: 6),
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
      decoration: BoxDecoration(
        color: theme.colorScheme.surface,
        borderRadius: BorderRadius.circular(
          BackgroundActivityConstants.rowCardRadius,
        ),
        border: Border.all(
          color: theme.colorScheme.outlineVariant.withValues(alpha: 0.35),
        ),
      ),
      child: Row(
        children: <Widget>[
          Icon(
            task.isRunning
                ? Icons.sync_rounded
                : Icons.check_circle_outline_rounded,
            size: BackgroundActivityConstants.iconSizeSmall,
            color: task.isRunning
                ? theme.colorScheme.primary
                : ThemeConstants.rustSuccess,
          ),
          const SizedBox(width: 8),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Text(
                  primaryTitle,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.bodySmall?.copyWith(
                    fontWeight: FontWeight.w700,
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  ),
                ),
                if (subtitleText.isNotEmpty) ...<Widget>[
                  const SizedBox(height: 2),
                  Text(
                    subtitleText,
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.labelSmall?.copyWith(
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                  ),
                ],
              ],
            ),
          ),
          IconButton(
            key: Key(
              BackgroundActivityConstants.cancelHandleKey(task.taskId),
            ),
            tooltip: BackgroundActivityConstants.cancelTaskTooltip,
            style: IconButton.styleFrom(
              minimumSize: const Size(
                BackgroundActivityConstants.actionTouchTargetSize,
                BackgroundActivityConstants.actionTouchTargetSize,
              ),
              tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              padding: const EdgeInsets.all(3.0),
            ),
            icon: const Icon(
              Icons.cancel_outlined,
              size: BackgroundActivityConstants.iconSizeAction,
            ),
            onPressed: () => onCancel(task.taskId),
          ),
        ],
      ),
    );
  }
}
