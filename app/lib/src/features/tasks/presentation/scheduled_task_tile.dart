import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/scheduled_tasks_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/notifications/notification_coordinator.dart';
import '../../../core/utils/formatting_utils.dart';
import '../../model/models/model_item.dart';
import '../../model/presentation/cloud_tier_controls.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../model/providers/model_manager_provider.dart';
import '../../project/domain/script_kind.dart';
import 'scheduled_task_action_bar.dart';
import 'scheduled_task_log_panel.dart';
import 'scheduled_task_types.dart';

export 'scheduled_task_action_bar.dart';
export 'scheduled_task_log_panel.dart';
export 'scheduled_task_types.dart';

/// One scheduled task row with its state, next fire time, last run, expandable logs, and actions.
class ScheduledTaskTile extends ConsumerStatefulWidget {
  static const String noModelHintMessage =
      'No model installed — scheduled runs needing AI will fail';

  static String noModelHintKey(String taskId) =>
      'scheduled_task_no_model_hint_$taskId';

  final ScheduledScriptTask task;
  final bool initiallyExpandedLogs;

  const ScheduledTaskTile({
    super.key,
    required this.task,
    this.initiallyExpandedLogs = false,
  });

  @override
  ConsumerState<ScheduledTaskTile> createState() => _ScheduledTaskTileState();
}

class _ScheduledTaskTileState extends ConsumerState<ScheduledTaskTile> {
  static const double _kWideTaskCardBreakpoint = 560.0;
  static const int _kDurationSecondsThresholdMs = 1000;
  static const String _kCloudIdPrefix = 'cloud:';
  static const String _kOsIdPrefix = 'os/';

  late bool _showLogs = widget.initiallyExpandedLogs;

  bool _shouldShowNoModelHint(ThemeData theme, {required bool isArmed}) {
    if (!isArmed) return false;
    final ModelManagerState modelState = ref.watch(modelManagerProvider);
    final UnifiedTierCatalogueState tierState =
        ref.watch(unifiedTierCatalogueProvider);
    if (modelState.catalogueState != ModelCatalogueLoadState.loaded) {
      return false;
    }
    if (tierState.cloudCatalogueModels.isNotEmpty) {
      return false;
    }
    final bool hasReadyModel = modelState.models.any((ModelItem m) {
      if (m.isCloudApiModel || m.id.startsWith(_kCloudIdPrefix)) {
        return true;
      }
      if (m.isOsSystemModel || m.id.startsWith(_kOsIdPrefix)) {
        return (m.isReady || m.isInstalled) &&
            (tierState.osSystemModelsEnabled[m.id] ?? true) &&
            isOsModelAvailableOnPlatform(m.id, theme.platform);
      }
      return m.isReady || m.isInstalled;
    });
    return !hasReadyModel;
  }

  Future<void> _guarded(
    BuildContext context,
    Future<String> Function() action,
  ) async {
    final messenger = ScaffoldMessenger.of(context);
    String message;
    try {
      message = await action();
    } on Object catch (error, stackTrace) {
      debugPrint(
        '[ScheduledTasksScreen] Task action failed: $error\n$stackTrace',
      );
      message = error.toString();
    }
    NotificationCoordinator.notifyMessenger(
      messenger,
      SnackBar(content: Text(message)),
    );
  }

  @override
  Widget build(BuildContext context) {
    final task = widget.task;
    final theme = Theme.of(context);
    final presentation = ScheduledTaskStatePresentation.of(task.state);
    final isArmed = task.state is ScheduledTaskState_Armed;
    final bool showNoModelHint =
        _shouldShowNoModelHint(theme, isArmed: isArmed);
    final lastRun = task.lastRun;

    final colors = theme.colorScheme;
    final bool hasRun = task.firedCount > 0 || task.lastRun != null;
    final Color statusColor = switch (task.state) {
      ScheduledTaskState_Armed() =>
        const Color(ScheduledTasksConstants.statusArmedColorValue),
      ScheduledTaskState_Fired() => colors.primary,
      ScheduledTaskState_Disarmed() => colors.onSurfaceVariant,
    };

    final Widget scheduleMetaColumn = Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        _buildScheduleAndLogsWrap(
          task: task,
          theme: theme,
          colors: colors,
          hasRun: hasRun,
        ),
        if (lastRun != null) ...<Widget>[
          const SizedBox(height: 2.0),
          _buildLastRunText(
            task: task,
            lastRun: lastRun,
            theme: theme,
            colors: colors,
          ),
        ],
      ],
    );
    final Widget actionBar = ScheduledTaskActionBar(
      task: task,
      isArmed: isArmed,
      onGuardedAction: _guarded,
    );

    return Card(
      key: Key(ScheduledTasksConstants.taskTileKey(task.taskId)),
      margin: EdgeInsets.zero,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: LayoutBuilder(
          builder: (BuildContext context, BoxConstraints constraints) {
            final bool isWideCard =
                constraints.maxWidth >= _kWideTaskCardBreakpoint;
            return Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: <Widget>[
                _buildHeaderRow(
                  task: task,
                  theme: theme,
                  presentation: presentation,
                  statusColor: statusColor,
                ),
                const SizedBox(height: 6.0),
                _buildScriptMetaWrap(
                  task: task,
                  theme: theme,
                  colors: colors,
                ),
                const SizedBox(height: 4.0),
                if (isWideCard)
                  Row(
                    crossAxisAlignment: CrossAxisAlignment.center,
                    children: <Widget>[
                      Expanded(child: scheduleMetaColumn),
                      const SizedBox(width: LayoutConstants.spacingSmall),
                      actionBar,
                    ],
                  )
                else
                  scheduleMetaColumn,
                if (showNoModelHint) ...<Widget>[
                  const SizedBox(height: LayoutConstants.spacingFine),
                  _buildNoModelHintRow(
                    taskId: task.taskId,
                    theme: theme,
                    colors: colors,
                  ),
                ],
                if (_showLogs) ...<Widget>[
                  const SizedBox(height: 6.0),
                  ScheduledTaskLogPanel(
                    task: task,
                    lastRun: lastRun,
                  ),
                ],
                if (!isWideCard) ...<Widget>[
                  const SizedBox(height: LayoutConstants.spacingSmall),
                  actionBar,
                ],
              ],
            );
          },
        ),
      ),
    );
  }

  Widget _buildNoModelHintRow({
    required String taskId,
    required ThemeData theme,
    required ColorScheme colors,
  }) {
    return Row(
      key: Key(ScheduledTaskTile.noModelHintKey(taskId)),
      children: <Widget>[
        Icon(
          Icons.info_outline_rounded,
          size: ScheduledTasksConstants.badgeIconSize,
          color: colors.error,
        ),
        const SizedBox(width: LayoutConstants.spacingTiny),
        Expanded(
          child: Text(
            ScheduledTaskTile.noModelHintMessage,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.bodySmall?.copyWith(
              color: colors.error,
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildLastRunText({
    required ScheduledScriptTask task,
    required ScriptRunSummary lastRun,
    required ThemeData theme,
    required ColorScheme colors,
  }) {
    final String durationText =
        lastRun.durationMs.toInt() >= _kDurationSecondsThresholdMs
            ? FormattingUtils.formatDuration(
                Duration(milliseconds: lastRun.durationMs.toInt()),
              )
            : '${lastRun.durationMs} ms';
    return Text(
      'Last run: ${describeRunOutcome(lastRun.outcome)} in $durationText',
      key: Key(ScheduledTasksConstants.taskLastRunKey(task.taskId)),
      maxLines: 1,
      overflow: TextOverflow.ellipsis,
      style: theme.textTheme.bodySmall?.copyWith(
        color: colors.onSurfaceVariant,
        fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
      ),
    );
  }

  Widget _buildHeaderRow({
    required ScheduledScriptTask task,
    required ThemeData theme,
    required ScheduledTaskStatePresentation presentation,
    required Color statusColor,
  }) {
    return Row(
      children: <Widget>[
        OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.moeRouter,
          fallbackIcon: presentation.icon,
          size: ScheduledTasksConstants.statusIconSize,
          color: theme.colorScheme.onSurfaceVariant,
          isHighlighted: false,
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(
          child: Text(
            task.label,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.titleSmall?.copyWith(
              fontWeight: FontWeight.bold,
            ),
          ),
        ),
        Container(
          key: Key(ScheduledTasksConstants.taskStateKey(task.taskId)),
          padding: const EdgeInsets.symmetric(
            horizontal: 8.0,
            vertical: 3.0,
          ),
          decoration: BoxDecoration(
            color: statusColor.withValues(alpha: 0.14),
            borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          ),
          child: Text(
            presentation.label,
            style: theme.textTheme.labelSmall?.copyWith(
              color: statusColor,
              fontWeight: FontWeight.w700,
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildScriptMetaWrap({
    required ScheduledScriptTask task,
    required ThemeData theme,
    required ColorScheme colors,
  }) {
    return Wrap(
      spacing: 10.0,
      runSpacing: 4.0,
      crossAxisAlignment: WrapCrossAlignment.center,
      children: <Widget>[
        Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(
              Icons.description_outlined,
              size: 13.0,
              color: colors.onSurfaceVariant,
            ),
            const SizedBox(width: 4.0),
            Flexible(
              child: Text(
                task.script.relPath,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.bodySmall?.copyWith(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                ),
              ),
            ),
          ],
        ),
        Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(
              Icons.terminal_rounded,
              size: 13.0,
              color: colors.onSurfaceVariant,
            ),
            const SizedBox(width: 4.0),
            Flexible(
              child: Text(
                task.script.runner.label,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: colors.onSurfaceVariant,
                ),
              ),
            ),
          ],
        ),
        Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(
              Icons.repeat_rounded,
              size: 13.0,
              color: colors.onSurfaceVariant,
            ),
            const SizedBox(width: 4.0),
            Flexible(
              child: Text(
                describeScheduleSpec(task.spec),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.bodySmall?.copyWith(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
          ],
        ),
      ],
    );
  }

  Widget _buildScheduleAndLogsWrap({
    required ScheduledScriptTask task,
    required ThemeData theme,
    required ColorScheme colors,
    required bool hasRun,
  }) {
    return Wrap(
      spacing: 12.0,
      runSpacing: 4.0,
      crossAxisAlignment: WrapCrossAlignment.center,
      children: <Widget>[
        Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(
              switch (task.state) {
                ScheduledTaskState_Armed() => Icons.schedule_rounded,
                ScheduledTaskState_Fired() => Icons.task_alt_rounded,
                ScheduledTaskState_Disarmed() =>
                  Icons.pause_circle_outline_rounded,
              },
              size: 13.0,
              color: colors.onSurfaceVariant,
            ),
            const SizedBox(width: 4.0),
            Flexible(
              child: Text(
                switch (task.state) {
                  ScheduledTaskState_Armed() =>
                    '${ScheduledTasksConstants.taskNextRunPrefix}${formatUnixMs(task.fireAtUnixMs, includeUtcSuffix: true)}',
                  ScheduledTaskState_Fired() =>
                    ScheduledTasksConstants.taskFinishedOneShot,
                  ScheduledTaskState_Disarmed() =>
                    ScheduledTasksConstants.scheduleDisabled,
                },
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: colors.onSurfaceVariant,
                ),
              ),
            ),
          ],
        ),
        InkWell(
          key: Key(ScheduledTasksConstants.taskLogsToggleKey(task.taskId)),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          onTap: hasRun ? () => setState(() => _showLogs = !_showLogs) : null,
          child: Container(
            padding: const EdgeInsets.symmetric(
              horizontal: 7.0,
              vertical: 2.0,
            ),
            decoration: BoxDecoration(
              color: colors.secondaryContainer.withValues(alpha: 0.55),
              borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Icon(
                  Icons.article_outlined,
                  size: 12.5,
                  color: colors.primary,
                ),
                const SizedBox(width: 4.0),
                Flexible(
                  child: Text(
                    hasRun
                        ? ScheduledTasksConstants.logsSummary(
                            task.firedCount,
                            _showLogs,
                          )
                        : ScheduledTasksConstants.notYetRun,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: colors.onSecondaryContainer,
                      fontWeight: FontWeight.w600,
                      fontSize: ScheduledTasksConstants.badgeFontSize,
                    ),
                  ),
                ),
              ],
            ),
          ),
        ),
      ],
    );
  }
}
