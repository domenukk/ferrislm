import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/scheduled_tasks_constants.dart';
import '../../../core/platform/scheduled_script_wakeups.dart';
import '../../../core/services/script_runner_service.dart'
    show ScheduledScriptTask, ScheduledTaskState_Armed;
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../providers/scheduled_tasks_provider.dart';
import '../providers/scheduled_wakeups_provider.dart';
import 'scheduled_tasks_screen.dart' show formatUnixMs;

/// Presentation of a [WakeupSupport] variant.
enum WakeupSupportPresentation {
  osSupported(icon: Icons.alarm_on_rounded, isError: false),
  inProcessOnly(icon: Icons.desktop_windows_outlined, isError: false),
  unavailable(icon: Icons.alarm_off_rounded, isError: false),
  syncFailed(icon: Icons.error_outline_rounded, isError: true),
  syncing(icon: Icons.hourglass_empty_rounded, isError: false);

  final IconData icon;
  final bool isError;

  const WakeupSupportPresentation({required this.icon, required this.isError});

  /// Maps a support variant onto its presentation.
  static WakeupSupportPresentation of(WakeupSupport support) =>
      switch (support) {
        WakeupOsSupported() => WakeupSupportPresentation.osSupported,
        WakeupInProcessOnly() => WakeupSupportPresentation.inProcessOnly,
        WakeupUnavailable() => WakeupSupportPresentation.unavailable,
      };
}

/// One-line description of [status] for the tasks screen footer.
String describeWakeupStatus(WakeupStatus status, {bool compact = false}) {
  final next = status.nextDueAtMs;
  final nextText = next == null
      ? 'nothing scheduled'
      : 'next run ${formatUnixMs(next, includeUtcSuffix: true)} '
          '(${status.armedCount} scheduled)';
  if (compact) {
    return switch (status.support) {
      WakeupOsSupported(:final mechanism) => switch (mechanism) {
          WakeupMechanism.androidWorkManager => 'Android Alarm · $nextText',
          WakeupMechanism.iosBackgroundTask => 'iOS Background · $nextText',
          WakeupMechanism.desktopDaemonService => 'Daemon Service · $nextText',
        },
      WakeupInProcessOnly() => 'In-process only · $nextText',
      WakeupUnavailable(:final reason) => 'No wake-ups: ${reason.message}',
    };
  }
  return switch (status.support) {
    WakeupOsSupported(:final mechanism) => '${mechanism.label}: $nextText',
    WakeupInProcessOnly() => '${WakeupInProcessOnly.description} · $nextText',
    WakeupUnavailable(:final reason) => 'No wake-ups: ${reason.message}',
  };
}

/// Text shown while the first synchronisation is in flight.
const String wakeupStatusSyncingText = 'Synchronising OS wake-up…';

/// Footer line reporting what the OS will (or cannot) do for due scripts.
///
/// Reads [wakeupStatusProvider], which is re-synced after every mutation of
/// the task list, so the shown instant always matches the armed OS timer.
class ScheduledWakeupStatusLine extends ConsumerWidget {
  const ScheduledWakeupStatusLine({super.key});

  /// Key of the inner text widget, for tests.
  static const Key textKey = Key(ScheduledTasksConstants.wakeupStatusTextKey);

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final double screenWidth = MediaQuery.sizeOf(context).width;
    final bool isCompact = screenWidth < LayoutConstants.phoneBreakpoint;
    final status = ref.watch(wakeupStatusProvider);
    final tasksAsync = ref.watch(scheduledTasksProvider);
    final List<ScheduledScriptTask> taskList =
        tasksAsync.valueOrNull ?? const <ScheduledScriptTask>[];
    final (WakeupSupportPresentation presentation, String? text) = status.when(
      data: (value) {
        WakeupStatus effective = value;
        if (value.armedCount == 0 && taskList.isNotEmpty) {
          BigInt? earliestDue;
          int armedCount = 0;
          for (final task in taskList) {
            if (task.state is ScheduledTaskState_Armed) {
              armedCount += 1;
              if (earliestDue == null || task.fireAtUnixMs < earliestDue) {
                earliestDue = task.fireAtUnixMs;
              }
            }
          }
          if (armedCount > 0) {
            effective = WakeupStatus(
              support: value.support,
              nextDueAtMs: earliestDue,
              armedCount: armedCount,
            );
          }
        }
        final bool idleNothingScheduled = effective.nextDueAtMs == null &&
            effective.armedCount == 0 &&
            effective.support is! WakeupUnavailable;
        if (idleNothingScheduled) {
          return (WakeupSupportPresentation.of(effective.support), null);
        }
        return (
          WakeupSupportPresentation.of(effective.support),
          describeWakeupStatus(effective, compact: isCompact),
        );
      },
      error: (error, stackTrace) {
        final String errStr = error.toString();
        final bool isFrbUninit = errStr.contains(
          'flutter_rust_bridge has not been initialized',
        );
        if (isFrbUninit && taskList.isEmpty) {
          return (WakeupSupportPresentation.unavailable, null);
        }
        final String cleanErr = isFrbUninit
            ? 'Native OS wake-up bridge inactive (browser / standalone mode)'
            : 'Wake-up sync failed: $errStr';
        return (
          isFrbUninit
              ? WakeupSupportPresentation.unavailable
              : WakeupSupportPresentation.syncFailed,
          cleanErr,
        );
      },
      loading: () => (
        WakeupSupportPresentation.syncing,
        taskList.isEmpty ? null : wakeupStatusSyncingText,
      ),
    );
    if (text == null) {
      return const SizedBox.shrink();
    }
    final theme = Theme.of(context);
    final color = presentation.isError
        ? theme.colorScheme.error
        : theme.colorScheme.onSurfaceVariant;
    return Material(
      color: theme.colorScheme.surfaceContainerLow,
      child: DecoratedBox(
        decoration: BoxDecoration(
          border: Border(
            top: BorderSide(
              color: theme.colorScheme.outlineVariant.withValues(alpha: 0.16),
            ),
          ),
        ),
        child: SafeArea(
          top: false,
          child: Padding(
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingMedium,
              vertical: LayoutConstants.spacingSmall,
            ),
            child: Row(
              crossAxisAlignment: CrossAxisAlignment.center,
              children: <Widget>[
                OnboardingSvgIcon(
                  glyph: presentation.isError
                      ? OnboardingSvgGlyph.cancel
                      : OnboardingSvgGlyph.compass,
                  fallbackIcon: presentation.icon,
                  size: 15.0,
                  color: color,
                  isHighlighted: false,
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Expanded(
                  child: Text(
                    text,
                    key: textKey,
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: color,
                      fontSize: 11.5,
                      fontFeatures: const <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                    ),
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
