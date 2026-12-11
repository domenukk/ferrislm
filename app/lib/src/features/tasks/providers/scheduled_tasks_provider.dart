import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/services/script_runner_service.dart';
import 'scheduled_wakeups_provider.dart';

/// Loads and mutates the durable scheduled script task list through
/// [ScriptRunnerService].
///
/// Building the notifier also starts the scheduler ticker so persisted tasks
/// fire even when the screen was never opened before in this session.
class ScheduledTasksNotifier
    extends AutoDisposeAsyncNotifier<List<ScheduledScriptTask>> {
  ScriptRunnerService get _service => ref.read(scriptRunnerServiceProvider);

  @override
  Future<List<ScheduledScriptTask>> build() async {
    final service = ref.watch(scriptRunnerServiceProvider);
    await service.startScheduler();
    return service.listScheduledTasks();
  }

  /// Re-reads the task list from the ledger and re-syncs the OS wake-up.
  Future<void> refresh() async {
    state = const AsyncValue<List<ScheduledScriptTask>>.loading();
    state = await AsyncValue.guard(_service.listScheduledTasks);
    _syncWakeups();
  }

  /// Re-arms (or cancels) the platform wake-up for the earliest armed task.
  ///
  /// The outcome is surfaced through [wakeupStatusProvider]; a failing bridge
  /// must never mask the task list itself, so the result is not awaited here.
  void _syncWakeups() {
    ref.invalidate(wakeupStatusProvider);
    ref.read(wakeupStatusProvider);
  }

  /// Persistently schedules [req] and refreshes the list.
  Future<ScheduledScriptTask> schedule(ScheduleScriptRequest req) async {
    final created = await _service.scheduleScriptTask(req);
    await refresh();
    return created;
  }

  /// Disarms [taskId]; returns false when it was not armed.
  Future<bool> cancel(String taskId) async {
    final cancelled = await _service.cancelScheduledTask(taskId);
    await refresh();
    return cancelled;
  }

  /// Removes [taskId] from the ledger.
  Future<void> remove(String taskId) async {
    await _service.removeScheduledTask(taskId);
    await refresh();
  }

  /// Runs [taskId] immediately and refreshes the list with the recorded outcome.
  Future<ScriptRunSummary> runNow(String taskId) async {
    final summary = await _service.runScheduledTaskNow(taskId);
    await refresh();
    return summary;
  }
}

/// Provider exposing the scheduled script tasks and their mutations.
final scheduledTasksProvider = AsyncNotifierProvider.autoDispose<
    ScheduledTasksNotifier,
    List<ScheduledScriptTask>>(ScheduledTasksNotifier.new);
