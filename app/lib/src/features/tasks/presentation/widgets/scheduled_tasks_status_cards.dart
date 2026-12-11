import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/scheduled_tasks_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';

/// Card displayed when no scheduled tasks or cron automations are registered.
class EmptyTasksCard extends StatelessWidget {
  final VoidCallback? onScheduleTask;
  final VoidCallback? onManualSchedule;

  const EmptyTasksCard({
    super.key,
    this.onScheduleTask,
    this.onManualSchedule,
  });

  static const double _badgeSize = 56.0;
  static const double _badgeRadius = 16.0;
  static const double _maxCopyWidth = 380.0;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;
    return Center(
      child: Padding(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingLarge,
          vertical: LayoutConstants.spacingXLarge,
        ),
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: _maxCopyWidth),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Container(
                width: _badgeSize,
                height: _badgeSize,
                alignment: Alignment.center,
                decoration: BoxDecoration(
                  color: colors.primary.withValues(alpha: 0.12),
                  borderRadius: BorderRadius.circular(_badgeRadius),
                ),
                child: OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.reasoningSpark,
                  fallbackIcon: Icons.auto_awesome_outlined,
                  size: 28.0,
                  color: colors.primary,
                  isHighlighted: true,
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingMedium),
              Text(
                ScheduledTasksConstants.emptyAutomationsTitle,
                style: theme.textTheme.titleMedium?.copyWith(
                  fontWeight: FontWeight.w700,
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingTiny),
              Text(
                ScheduledTasksConstants.emptyAutomationsSubtitle,
                textAlign: TextAlign.center,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: colors.onSurfaceVariant,
                  height: 1.4,
                ),
              ),
              if (onScheduleTask != null) ...<Widget>[
                const SizedBox(height: LayoutConstants.spacingMedium),
                FilledButton.tonalIcon(
                  key: const Key(
                    ScheduledTasksConstants.tasksEmptyAddButtonKey,
                  ),
                  icon: OnboardingSvgIcon(
                    glyph: OnboardingSvgGlyph.reasoningSpark,
                    fallbackIcon: Icons.auto_awesome_outlined,
                    size: ScheduledTasksConstants.actionIconSize,
                    color: colors.onSecondaryContainer,
                  ),
                  label: const Text(
                    ScheduledTasksConstants.createWithAgentAction,
                  ),
                  onPressed: onScheduleTask,
                ),
              ],
              if (onManualSchedule != null) ...<Widget>[
                const SizedBox(height: LayoutConstants.spacingTiny),
                TextButton.icon(
                  key: const Key(
                    ScheduledTasksConstants.tasksManualAddButtonKey,
                  ),
                  style: TextButton.styleFrom(
                    visualDensity: VisualDensity.compact,
                    foregroundColor: colors.onSurfaceVariant,
                  ),
                  icon: OnboardingSvgIcon(
                    glyph: OnboardingSvgGlyph.clockHistory,
                    size: 14.0,
                    color: colors.onSurfaceVariant,
                  ),
                  label: const Text(
                    ScheduledTasksConstants.manualScheduleAction,
                  ),
                  onPressed: onManualSchedule,
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}

/// Card rendered when the Rust scheduler service or FFI bridge is unavailable.
class SchedulerUnavailableCard extends StatelessWidget {
  final String message;

  const SchedulerUnavailableCard({super.key, required this.message});

  String get _friendlyMessage {
    if (message.contains('flutter_rust_bridge has not been initialized')) {
      return 'Background cron task scheduling requires the native Rust runtime bridge (expected when running in browser or standalone UI preview mode).';
    }
    return message;
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
        child: ConstrainedBox(
          constraints: const BoxConstraints(
            maxWidth: ScheduledTasksConstants.maxSchedulerCardWidth,
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.remoteServer,
                fallbackIcon: Icons.schedule_send_outlined,
                size: 40.0,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              const SizedBox(height: LayoutConstants.spacingSmall),
              Text(
                StudioAndAttachmentStrings.schedulerUnavailableTitle,
                style: theme.textTheme.titleMedium,
              ),
              const SizedBox(height: LayoutConstants.spacingTiny),
              Text(
                _friendlyMessage,
                textAlign: TextAlign.center,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
