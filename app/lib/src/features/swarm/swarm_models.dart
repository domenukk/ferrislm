import 'package:flutter/foundation.dart';

enum RunStateKind {
  idle('Idle', 'Idle'),
  running('Running', 'Running'),
  suspendedBudgetExhausted(
    'Suspended (Budget Exhausted)',
    'Budget Exhausted',
  ),
  waitingForApproval('Waiting for Approval', 'Needs Approval'),
  completed('Completed', 'Completed'),
  cancelled('Cancelled', 'Cancelled'),
  failed('Failed', 'Failed');

  final String label;
  final String compactLabel;
  const RunStateKind(this.label, this.compactLabel);

  bool get isRunning => this == RunStateKind.running;
  bool get isError => this == RunStateKind.failed;
  bool get isWarning =>
      this == RunStateKind.suspendedBudgetExhausted ||
      this == RunStateKind.waitingForApproval;
  bool get isActive =>
      this == RunStateKind.running ||
      this == RunStateKind.waitingForApproval ||
      this == RunStateKind.suspendedBudgetExhausted;
}

enum RunPriorityKind {
  interactive('Interactive'),
  background('Background'),
  bulk('Bulk');

  final String label;
  const RunPriorityKind(this.label);
}

@immutable
class RunNodeModel {
  final String runId;
  final String? parentRunId;
  final String role;
  final RunStateKind state;
  final RunPriorityKind priority;
  final int tokensUsed;
  final int? tokenBudget;
  final int toolCallsUsed;
  final int? toolCallBudget;
  final int wallClockMs;
  final List<RunNodeModel> children;
  final String latestActivitySnippet;

  const RunNodeModel({
    required this.runId,
    this.parentRunId,
    required this.role,
    required this.state,
    required this.priority,
    required this.tokensUsed,
    this.tokenBudget,
    required this.toolCallsUsed,
    this.toolCallBudget,
    required this.wallClockMs,
    this.children = const [],
    required this.latestActivitySnippet,
  });
}
