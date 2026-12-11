import 'package:flutter/material.dart';

import '../../../core/constants/scheduled_tasks_constants.dart';
import '../../../core/services/script_runner_service.dart';

export '../../../core/services/script_runner_service.dart'
    show
        RunScriptRequest,
        ScheduleScriptRequest,
        ScheduleSpec,
        ScheduleSpec_Cron,
        ScheduleSpec_DelaySeconds,
        ScheduledScriptTask,
        ScheduledTaskState,
        ScheduledTaskState_Armed,
        ScheduledTaskState_Disarmed,
        ScheduledTaskState_Fired,
        ScriptRunOutcome,
        ScriptRunOutcome_Denied,
        ScriptRunOutcome_Exited,
        ScriptRunOutcome_Failed,
        ScriptRunOutcome_Unavailable,
        ScriptRunSummary;

/// Strongly-typed sub-tab for the Agents, Shell/Python REPL & Scheduled Tasks workbench.
enum AgentsWorkbenchSubTab {
  overview(
    label: 'Tasks',
    compactLabel: 'Tasks',
    icon: Icons.smart_toy_outlined,
  ),
  terminal(
    label: ScheduledTasksConstants.terminalTabLabel,
    compactLabel: ScheduledTasksConstants.terminalTabLabel,
    icon: Icons.terminal_rounded,
  ),
  activity(
    label: 'Live Activity',
    compactLabel: 'Activity',
    icon: Icons.pending_actions_rounded,
  );

  final String label;
  final String compactLabel;
  final IconData icon;

  String get shortLabel => compactLabel;

  const AgentsWorkbenchSubTab({
    required this.label,
    required this.compactLabel,
    required this.icon,
  });
}

/// Presentation metadata for each [ScheduledTaskState] variant.
enum ScheduledTaskStatePresentation {
  armed(label: 'Scheduled', icon: Icons.event_repeat_rounded),
  fired(label: 'Completed', icon: Icons.task_alt_rounded),
  disarmed(label: 'Paused', icon: Icons.pause_circle_outline_rounded);

  final String label;
  final IconData icon;

  const ScheduledTaskStatePresentation({
    required this.label,
    required this.icon,
  });

  /// Maps a wire state onto its presentation.
  static ScheduledTaskStatePresentation of(ScheduledTaskState state) =>
      switch (state) {
        ScheduledTaskState_Armed() => ScheduledTaskStatePresentation.armed,
        ScheduledTaskState_Fired() => ScheduledTaskStatePresentation.fired,
        ScheduledTaskState_Disarmed() =>
          ScheduledTaskStatePresentation.disarmed,
      };
}

/// Converts a 5-field cron expression (`min hour dom month dow`) into a concise human-readable phrase.
String formatCronHumanReadable(String expr) {
  final parts = expr.trim().split(RegExp(r'\s+'));
  if (parts.length == 5) {
    final min = parts[0];
    final hour = parts[1];
    final dom = parts[2];
    final month = parts[3];
    final dow = parts[4];
    final bool isWeekdays = dow == '1-5' || dow.toUpperCase() == 'MON-FRI';
    if (dom == '*' && month == '*' && isWeekdays) {
      final parsedMin = int.tryParse(min);
      final parsedHour = int.tryParse(hour);
      if (parsedMin != null &&
          parsedMin >= 0 &&
          parsedMin <= 59 &&
          parsedHour != null &&
          parsedHour >= 0 &&
          parsedHour <= 23) {
        final hh = parsedHour.toString().padLeft(2, '0');
        final mm = parsedMin.toString().padLeft(2, '0');
        return 'Weekdays $hh:$mm UTC';
      }
    }
    if (dom == '*' && month == '*' && dow == '*') {
      if (min == '0' && hour.startsWith('*/')) {
        final step = hour.substring(2);
        final parsedStep = int.tryParse(step);
        if (parsedStep != null && parsedStep > 0) {
          return 'Every ${step}h';
        }
      }
      if (min.startsWith('*/') && hour == '*') {
        final step = min.substring(2);
        final parsedStep = int.tryParse(step);
        if (parsedStep != null && parsedStep > 0) {
          return 'Every ${step}m';
        }
      }
      if (min == '0' && hour == '*') {
        return 'Every hour';
      }
      final parsedMin = int.tryParse(min);
      final parsedHour = int.tryParse(hour);
      if (parsedMin != null &&
          parsedMin >= 0 &&
          parsedMin <= 59 &&
          parsedHour != null &&
          parsedHour >= 0 &&
          parsedHour <= 23) {
        final hh = parsedHour.toString().padLeft(2, '0');
        final mm = parsedMin.toString().padLeft(2, '0');
        return 'Daily $hh:$mm UTC';
      }
    }
  }
  return 'Cron $expr';
}

/// Human readable description of a [ScheduleSpec].
String describeScheduleSpec(ScheduleSpec spec) => switch (spec) {
      ScheduleSpec_DelaySeconds(:final seconds) => 'Once in ${seconds}s',
      ScheduleSpec_Cron(:final expr) => switch (formatCronHumanReadable(expr)) {
          final String human when human.startsWith('Cron ') => human,
          final String human => '$human (cron $expr)',
        },
    };

/// Human readable description of a [ScriptRunOutcome].
String describeRunOutcome(ScriptRunOutcome outcome) => switch (outcome) {
      ScriptRunOutcome_Exited(:final code) => 'exit $code',
      ScriptRunOutcome_Denied(:final reason) => 'denied: $reason',
      ScriptRunOutcome_Unavailable(:final reason) => 'unavailable: $reason',
      ScriptRunOutcome_Failed(:final reason) => 'failed: $reason',
    };

/// Minimum clamp bound for Unix-millisecond timestamps.
const int kMinSafeUnixMs = 0;

/// Maximum clamp bound for Dart [DateTime.fromMillisecondsSinceEpoch] (`8_640_000_000_000_000`).
const int kMaxSafeUnixMs = 8640000000000000;

/// Short month abbreviations for concise timestamp formatting.
const List<String> kShortMonthNames = <String>[
  'Jan',
  'Feb',
  'Mar',
  'Apr',
  'May',
  'Jun',
  'Jul',
  'Aug',
  'Sep',
  'Oct',
  'Nov',
  'Dec',
];

/// Formats a Unix-millisecond timestamp concisely (`Sep 25, 00:53`, or with `' UTC'` / local time).
String formatUnixMs(
  BigInt unixMs, {
  bool includeUtcSuffix = false,
  bool localTime = false,
}) {
  final BigInt minMs = BigInt.from(kMinSafeUnixMs);
  final BigInt maxMs = BigInt.from(kMaxSafeUnixMs);
  final int clampedMs = unixMs < minMs
      ? kMinSafeUnixMs
      : (unixMs > maxMs
          ? kMaxSafeUnixMs
          : unixMs.toInt().clamp(kMinSafeUnixMs, kMaxSafeUnixMs));
  final DateTime utc = DateTime.fromMillisecondsSinceEpoch(
    clampedMs,
    isUtc: true,
  );
  final DateTime dt = localTime ? utc.toLocal() : utc;
  final String monthName = kShortMonthNames[(dt.month - 1).clamp(0, 11)];
  final String hour = dt.hour.toString().padLeft(2, '0');
  final String minute = dt.minute.toString().padLeft(2, '0');
  final String tzSuffix =
      localTime ? ' ${dt.timeZoneName}' : (includeUtcSuffix ? ' UTC' : '');
  return '$monthName ${dt.day}, $hour:$minute$tzSuffix';
}
