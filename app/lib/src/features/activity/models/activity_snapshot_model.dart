import 'dart:convert';

import 'package:flutter/foundation.dart';

Map<String, dynamic>? _asStringMap(Object? raw) {
  if (raw is Map<String, dynamic>) {
    return raw;
  }
  if (raw is Map<Object?, Object?>) {
    return raw.map(
      (Object? k, Object? v) => MapEntry<String, dynamic>(k.toString(), v),
    );
  }
  return null;
}

String? _asOptString(Object? raw) => raw?.toString();

/// Summary of a running or terminal background task (`task_<hex>`) from `AgentActivitySnapshot` (`L72.E.3`, `L73.D.2`).
@immutable
class ActivityTaskItem {
  const ActivityTaskItem({
    required this.taskId,
    required this.toolName,
    required this.stateLabel,
    required this.headline,
    this.scriptDescription,
    this.cwd,
    this.activeNestedTool,
    this.ramUsedBytes,
    this.ramBudgetClass,
    this.childSubagentRuns = const <ActivitySubagentItem>[],
  });

  factory ActivityTaskItem.fromJson(Map<Object?, Object?> rawJson) {
    final Map<String, dynamic> json =
        _asStringMap(rawJson) ?? const <String, dynamic>{};
    final List<ActivitySubagentItem> childRuns =
        (json['child_subagent_runs'] as List<dynamic>? ?? <dynamic>[])
            .map(_asStringMap)
            .whereType<Map<String, dynamic>>()
            .map(ActivitySubagentItem.fromJson)
            .toList(growable: false);
    return ActivityTaskItem(
      taskId: (json['task_id'] ?? '').toString(),
      toolName: (json['tool_name'] ?? '').toString(),
      stateLabel: (json['state'] ?? 'running').toString(),
      headline: (json['headline'] ?? '').toString(),
      scriptDescription: _asOptString(json['script_description']),
      cwd: _asOptString(json['cwd']),
      activeNestedTool: _asOptString(json['active_nested_tool']),
      ramUsedBytes: (json['ram_used_bytes'] as num?)?.toInt(),
      ramBudgetClass: _asOptString(json['ram_budget_class']),
      childSubagentRuns: childRuns,
    );
  }

  final String taskId;
  final String toolName;
  final String stateLabel;
  final String headline;
  final String? scriptDescription;
  final String? cwd;
  final String? activeNestedTool;
  final int? ramUsedBytes;
  final String? ramBudgetClass;
  final List<ActivitySubagentItem> childSubagentRuns;

  bool get isRunning => stateLabel.toLowerCase().contains('running');

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ActivityTaskItem &&
          runtimeType == other.runtimeType &&
          taskId == other.taskId &&
          toolName == other.toolName &&
          stateLabel == other.stateLabel &&
          headline == other.headline &&
          scriptDescription == other.scriptDescription &&
          cwd == other.cwd &&
          activeNestedTool == other.activeNestedTool &&
          ramUsedBytes == other.ramUsedBytes &&
          ramBudgetClass == other.ramBudgetClass &&
          listEquals(childSubagentRuns, other.childSubagentRuns);

  @override
  int get hashCode => Object.hash(
        taskId,
        toolName,
        stateLabel,
        headline,
        scriptDescription,
        cwd,
        activeNestedTool,
        ramUsedBytes,
        ramBudgetClass,
        Object.hashAll(childSubagentRuns),
      );
}

/// Summary of an active child subagent run (`sub_<hex>`) from `AgentActivitySnapshot` (`L72.E.3`, `L73.D.2`, `L158.A.2`).
@immutable
class ActivitySubagentItem {
  const ActivitySubagentItem({
    required this.subagentRunId,
    required this.role,
    required this.modelId,
    required this.stepsCompleted,
    required this.maxSteps,
    required this.isActive,
    this.handle,
    this.parentTaskId,
    this.tokensGenerated = 0,
    this.lastToolCall,
    this.liveDeltaPreview = '',
  });

  factory ActivitySubagentItem.fromJson(Map<Object?, Object?> rawJson) {
    final Map<String, dynamic> json =
        _asStringMap(rawJson) ?? const <String, dynamic>{};
    final String rawId =
        (json['subagent_run_id'] ?? json['run_id'] ?? '').toString();
    final int rawSteps =
        ((json['steps_completed'] ?? json['step_index']) as num?)?.toInt() ?? 0;
    final String rawState =
        (json['state'] ?? json['status'] ?? 'running').toString();
    final String? rawHandle =
        _asOptString(json['handle'] ?? json['role_handle']);
    return ActivitySubagentItem(
      subagentRunId: rawId,
      role: (json['role'] ?? '').toString(),
      modelId: (json['model_id'] ?? '').toString(),
      stepsCompleted: rawSteps,
      maxSteps: (json['max_steps'] as num?)?.toInt() ?? 16,
      isActive: (json['is_active'] ?? (rawState == 'running')) == true,
      handle: rawHandle,
      parentTaskId: _asOptString(json['parent_task_id']),
      tokensGenerated: (json['tokens_generated'] as num?)?.toInt() ?? 0,
      lastToolCall: _asOptString(json['last_tool_call']),
      liveDeltaPreview: (json['live_delta_preview'] ?? '').toString(),
    );
  }

  final String subagentRunId;
  final String role;
  final String modelId;
  final int stepsCompleted;
  final int maxSteps;
  final bool isActive;
  final String? handle;
  final String? parentTaskId;
  final int tokensGenerated;
  final String? lastToolCall;
  final String liveDeltaPreview;

  /// Canonical `@<role>` handle for UI display and filtering (`L158.A.2`).
  String get effectiveHandle {
    final String raw = handle?.trim() ?? '';
    if (raw.isNotEmpty) {
      return raw.startsWith('@') ? raw : '@$raw';
    }
    final String slug = role
        .trim()
        .toLowerCase()
        .replaceAll(RegExp(r'[^a-z0-9]+'), '-')
        .replaceAll(RegExp(r'^-+|-+$'), '');
    return slug.isEmpty ? '@worker' : '@$slug';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ActivitySubagentItem &&
          runtimeType == other.runtimeType &&
          subagentRunId == other.subagentRunId &&
          role == other.role &&
          modelId == other.modelId &&
          stepsCompleted == other.stepsCompleted &&
          maxSteps == other.maxSteps &&
          isActive == other.isActive &&
          handle == other.handle &&
          parentTaskId == other.parentTaskId &&
          tokensGenerated == other.tokensGenerated &&
          lastToolCall == other.lastToolCall &&
          liveDeltaPreview == other.liveDeltaPreview;

  @override
  int get hashCode => Object.hash(
        subagentRunId,
        role,
        modelId,
        stepsCompleted,
        maxSteps,
        isActive,
        handle,
        parentTaskId,
        tokensGenerated,
        lastToolCall,
        liveDeltaPreview,
      );
}

/// Summary of an armed or fired timer (`tmr_<hex>`) from `AgentActivitySnapshot` (`L72.E.3`, `L73.D.2`).
@immutable
class ActivityTimerItem {
  const ActivityTimerItem({
    required this.timerId,
    required this.prompt,
    required this.fireAtUnixMs,
    required this.isArmed,
    this.scheduleSpec,
    this.payloadKind = 'Prompt',
    this.description = '',
    this.enabled = true,
    this.osAlarmRegistered = true,
  });

  factory ActivityTimerItem.fromJson(Map<Object?, Object?> rawJson) {
    final Map<String, dynamic> json =
        _asStringMap(rawJson) ?? const <String, dynamic>{};
    final bool isArmed =
        (json['is_armed'] ?? (json['state']?.toString() == 'armed')) == true;
    return ActivityTimerItem(
      timerId: (json['timer_id'] ?? '').toString(),
      prompt: (json['prompt'] ?? '').toString(),
      fireAtUnixMs: (json['fire_at_unix_ms'] as num?)?.toInt() ?? 0,
      isArmed: isArmed,
      scheduleSpec: _asOptString(json['schedule_spec']),
      payloadKind: (json['payload_kind'] ?? 'Prompt').toString(),
      description: (json['description'] ?? json['prompt'] ?? '').toString(),
      enabled: (json['enabled'] ?? isArmed) == true,
      osAlarmRegistered: (json['os_alarm_registered'] ?? isArmed) == true,
    );
  }

  final String timerId;
  final String prompt;
  final int fireAtUnixMs;
  final bool isArmed;
  final String? scheduleSpec;
  final String payloadKind;
  final String description;
  final bool enabled;
  final bool osAlarmRegistered;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ActivityTimerItem &&
          runtimeType == other.runtimeType &&
          timerId == other.timerId &&
          prompt == other.prompt &&
          fireAtUnixMs == other.fireAtUnixMs &&
          isArmed == other.isArmed &&
          scheduleSpec == other.scheduleSpec &&
          payloadKind == other.payloadKind &&
          description == other.description &&
          enabled == other.enabled &&
          osAlarmRegistered == other.osAlarmRegistered;

  @override
  int get hashCode => Object.hash(
        timerId,
        prompt,
        fireAtUnixMs,
        isArmed,
        scheduleSpec,
        payloadKind,
        description,
        enabled,
        osAlarmRegistered,
      );
}

/// Summary of an active goal (`goal_<id>`) from `AgentActivitySnapshot` (`L72.E.3`).
@immutable
class ActivityGoalItem {
  const ActivityGoalItem({
    required this.goalId,
    required this.statement,
    required this.iteration,
    required this.maxIterations,
    this.lastVerdict,
  });

  factory ActivityGoalItem.fromJson(Map<Object?, Object?> rawJson) {
    final Map<String, dynamic> json =
        _asStringMap(rawJson) ?? const <String, dynamic>{};
    return ActivityGoalItem(
      goalId: (json['goal_id'] ?? '').toString(),
      statement: (json['statement'] ?? '').toString(),
      iteration: (json['iteration'] as num?)?.toInt() ?? 0,
      maxIterations: (json['max_iterations'] as num?)?.toInt() ?? 8,
      lastVerdict: _asOptString(json['last_verdict']),
    );
  }

  final String goalId;
  final String statement;
  final int iteration;
  final int maxIterations;
  final String? lastVerdict;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ActivityGoalItem &&
          runtimeType == other.runtimeType &&
          goalId == other.goalId &&
          statement == other.statement &&
          iteration == other.iteration &&
          maxIterations == other.maxIterations &&
          lastVerdict == other.lastVerdict;

  @override
  int get hashCode => Object.hash(
        goalId,
        statement,
        iteration,
        maxIterations,
        lastVerdict,
      );
}

/// Summary of a parked turn (`IdleAwaitingInbox`) from `AgentActivitySnapshot` (`L72.E.3`).
@immutable
class ActivityParkedTurnItem {
  const ActivityParkedTurnItem({
    required this.runId,
    required this.pendingHandles,
    required this.wakePolicy,
    required this.nextCheckInAtMs,
  });

  factory ActivityParkedTurnItem.fromJson(Map<Object?, Object?> rawJson) {
    final Map<String, dynamic> json =
        _asStringMap(rawJson) ?? const <String, dynamic>{};
    final List<String> rawHandles =
        (json['pending_handles'] as List<dynamic>? ?? <dynamic>[])
            .map((dynamic e) => e.toString())
            .toList(growable: false);
    return ActivityParkedTurnItem(
      runId: (json['run_id'] ?? '').toString(),
      pendingHandles: rawHandles,
      wakePolicy: (json['wake_policy'] ?? 'any').toString(),
      nextCheckInAtMs: (json['next_check_in_at_ms'] as num?)?.toInt() ?? 0,
    );
  }

  final String runId;
  final List<String> pendingHandles;
  final String wakePolicy;
  final int nextCheckInAtMs;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ActivityParkedTurnItem &&
          runtimeType == other.runtimeType &&
          runId == other.runId &&
          listEquals(pendingHandles, other.pendingHandles) &&
          wakePolicy == other.wakePolicy &&
          nextCheckInAtMs == other.nextCheckInAtMs;

  @override
  int get hashCode => Object.hash(
        runId,
        Object.hashAll(pendingHandles),
        wakePolicy,
        nextCheckInAtMs,
      );
}

/// Complete strongly-typed Dart projection of `AgentActivitySnapshot` (`L72.E.3`, `L73.D.2`).
@immutable
class ActivitySnapshotModel {
  const ActivitySnapshotModel({
    this.tasks = const <ActivityTaskItem>[],
    this.subagents = const <ActivitySubagentItem>[],
    this.timers = const <ActivityTimerItem>[],
    this.goals = const <ActivityGoalItem>[],
    this.parked,
  });

  factory ActivitySnapshotModel.fromJsonString(String rawJson) {
    final Map<String, dynamic> map =
        _asStringMap(jsonDecode(rawJson)) ?? const <String, dynamic>{};
    return ActivitySnapshotModel.fromJson(map);
  }

  factory ActivitySnapshotModel.fromJson(Map<Object?, Object?> rawJson) {
    final Map<String, dynamic> json =
        _asStringMap(rawJson) ?? const <String, dynamic>{};
    final List<ActivityTaskItem> tasks =
        (json['tasks'] as List<dynamic>? ?? <dynamic>[])
            .map(_asStringMap)
            .whereType<Map<String, dynamic>>()
            .map(ActivityTaskItem.fromJson)
            .toList(growable: false);
    final List<ActivitySubagentItem> subagents =
        (json['subagents'] as List<dynamic>? ?? <dynamic>[])
            .map(_asStringMap)
            .whereType<Map<String, dynamic>>()
            .map(ActivitySubagentItem.fromJson)
            .toList(growable: false);
    final List<ActivityTimerItem> timers =
        (json['timers'] as List<dynamic>? ?? <dynamic>[])
            .map(_asStringMap)
            .whereType<Map<String, dynamic>>()
            .map(ActivityTimerItem.fromJson)
            .toList(growable: false);
    final List<ActivityGoalItem> goals =
        (json['goals'] as List<dynamic>? ?? <dynamic>[])
            .map(_asStringMap)
            .whereType<Map<String, dynamic>>()
            .map(ActivityGoalItem.fromJson)
            .toList(growable: false);
    final Map<String, dynamic>? parkedMap = _asStringMap(json['parked']);
    final ActivityParkedTurnItem? parked =
        parkedMap != null ? ActivityParkedTurnItem.fromJson(parkedMap) : null;
    return ActivitySnapshotModel(
      tasks: tasks,
      subagents: subagents,
      timers: timers,
      goals: goals,
      parked: parked,
    );
  }

  final List<ActivityTaskItem> tasks;
  final List<ActivitySubagentItem> subagents;
  final List<ActivityTimerItem> timers;
  final List<ActivityGoalItem> goals;
  final ActivityParkedTurnItem? parked;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ActivitySnapshotModel &&
          runtimeType == other.runtimeType &&
          listEquals(tasks, other.tasks) &&
          listEquals(subagents, other.subagents) &&
          listEquals(timers, other.timers) &&
          listEquals(goals, other.goals) &&
          parked == other.parked;

  @override
  int get hashCode => Object.hash(
        Object.hashAll(tasks),
        Object.hashAll(subagents),
        Object.hashAll(timers),
        Object.hashAll(goals),
        parked,
      );
}

/// Callback invoked when the user clicks Cancel / Stop / Unregister on any activity handle (`L72.E.3`, `L73.D.3`).
typedef CancelActivityHandleCallback = void Function(String handleId);

/// Callback invoked when the user pauses or resumes a scheduled timer (`L73.D.3`).
typedef ToggleTimerEnabledCallback = void Function(
  String timerId,
  bool enabled,
);
