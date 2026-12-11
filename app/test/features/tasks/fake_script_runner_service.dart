import 'package:ferrislm_app/src/core/services/script_runner_service.dart';

/// Test double for [ScriptRunnerService] with an in-memory task ledger.
///
/// Records every run request and replays [eventsFor] so widget tests can
/// assert that the UI drives the backend and renders the streamed events.
final class FakeScriptRunnerService implements ScriptRunnerService {
  FakeScriptRunnerService({
    required this.caps,
    required this.eventsFor,
    List<ScheduledScriptTask> initialTasks = const <ScheduledScriptTask>[],
  }) : tasks = List<ScheduledScriptTask>.of(initialTasks);

  /// Capabilities reported to the UI.
  final ScriptRunnerCaps caps;

  /// Produces the event stream for a run request.
  final List<ScriptRunEvent> Function(RunScriptRequest request) eventsFor;

  /// Every request passed to [runScript], in order.
  final List<RunScriptRequest> runRequests = <RunScriptRequest>[];

  /// Current ledger.
  final List<ScheduledScriptTask> tasks;

  /// Number of [startScheduler] calls.
  int schedulerStarts = 0;

  /// Fixed clock used for generated timestamps.
  static final BigInt fixedNowMs = BigInt.from(1700000000000);

  /// Duration reported by [runScheduledTaskNow].
  static final BigInt fixedRunDurationMs = BigInt.from(7);

  /// Exit code reported by [runScheduledTaskNow].
  static const int fixedRunExitCode = 0;

  int _nextTaskIndex = 1;

  @override
  Future<ScriptRunnerCaps> capabilities() async => caps;

  @override
  Stream<ScriptRunEvent> runScript(RunScriptRequest req) {
    runRequests.add(req);
    return Stream<ScriptRunEvent>.fromIterable(eventsFor(req));
  }

  @override
  Future<bool> cancelScriptRun() async => true;

  @override
  Future<void> startScheduler() async {
    schedulerStarts++;
  }

  @override
  Future<List<ScheduledScriptTask>> listScheduledTasks() async =>
      List<ScheduledScriptTask>.unmodifiable(tasks);

  @override
  Future<ScheduledScriptTask> scheduleScriptTask(
    ScheduleScriptRequest req,
  ) async {
    final fireAt = switch (req.spec) {
      ScheduleSpec_DelaySeconds(:final seconds) =>
        fixedNowMs + seconds * BigInt.from(1000),
      ScheduleSpec_Cron() => fixedNowMs,
    };
    final task = ScheduledScriptTask(
      taskId: 'sst_test_${_nextTaskIndex++}',
      label: req.label,
      script: req.script,
      spec: req.spec,
      fireAtUnixMs: fireAt,
      state: const ScheduledTaskState.armed(),
      createdAtMs: fixedNowMs,
      firedCount: 0,
      lastRun: null,
    );
    tasks.add(task);
    return task;
  }

  int _indexOf(String taskId) {
    final index = tasks.indexWhere((task) => task.taskId == taskId);
    if (index < 0) {
      throw StateError('scheduled task not found: $taskId');
    }
    return index;
  }

  ScheduledScriptTask _copy(
    ScheduledScriptTask task, {
    ScheduledTaskState? state,
    int? firedCount,
    ScriptRunSummary? lastRun,
  }) {
    return ScheduledScriptTask(
      taskId: task.taskId,
      label: task.label,
      script: task.script,
      spec: task.spec,
      fireAtUnixMs: task.fireAtUnixMs,
      state: state ?? task.state,
      createdAtMs: task.createdAtMs,
      firedCount: firedCount ?? task.firedCount,
      lastRun: lastRun ?? task.lastRun,
    );
  }

  @override
  Future<bool> cancelScheduledTask(String taskId) async {
    final index = _indexOf(taskId);
    final task = tasks[index];
    if (task.state is! ScheduledTaskState_Armed) return false;
    tasks[index] = _copy(
      task,
      state: const ScheduledTaskState.disarmed(reason: 'cancelled in test'),
    );
    return true;
  }

  @override
  Future<ScheduledScriptTask> removeScheduledTask(String taskId) async {
    return tasks.removeAt(_indexOf(taskId));
  }

  @override
  Future<ScriptRunSummary> runScheduledTaskNow(String taskId) async {
    final index = _indexOf(taskId);
    final task = tasks[index];
    final summary = ScriptRunSummary(
      startedAtMs: fixedNowMs,
      durationMs: fixedRunDurationMs,
      outcome: const ScriptRunOutcome.exited(code: fixedRunExitCode),
      stdoutTail: 'fake run of ${task.script.relPath}',
      stderrTail: '',
    );
    tasks[index] = _copy(
      task,
      firedCount: task.firedCount + 1,
      lastRun: summary,
    );
    return summary;
  }
}

/// Capabilities where only the embedded interpreter is usable.
const ScriptRunnerCaps embeddedOnlyCaps = ScriptRunnerCaps(
  embeddedPython: true,
  embeddedPythonReason: null,
  systemPython: null,
  systemPythonReason: 'python3 not on PATH in test',
  systemShell: false,
  systemShellReason: 'shell disabled in test',
);

/// A one-line stdout run that exits successfully after [durationMs].
List<ScriptRunEvent> successfulRunEvents(
  RunScriptRequest request, {
  required String stdoutLine,
  required int durationMs,
}) {
  return <ScriptRunEvent>[
    ScriptRunEvent.started(
      commandLine: '${request.runner.name} ${request.relPath}',
      runner: request.runner,
      startedAtMs: FakeScriptRunnerService.fixedNowMs,
    ),
    ScriptRunEvent.stdout(line: stdoutLine),
    ScriptRunEvent.exited(code: 0, durationMs: BigInt.from(durationMs)),
  ];
}
