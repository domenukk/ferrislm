import 'dart:async' show Timer, unawaited;
import 'dart:convert' show jsonDecode, jsonEncode;

import 'package:flutter/foundation.dart' show debugPrint, protected;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../features/settings/data/browser_config_storage.dart';
import '../../rust/api/scripts.dart' as frb_scripts;
import '../../rust/frb_generated.dart' show RustLib;
import 'backend_service.dart';
import 'backend_service_provider.dart';
import 'frb_backend_service.dart';
import 'host_device_bridge.dart' show FlutterHostDeviceBridge;
import 'remote_backend_service.dart';
import 'workspace_service.dart';

export '../../rust/api/scripts.dart'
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
        ScriptRunEvent,
        ScriptRunEvent_Denied,
        ScriptRunEvent_Exited,
        ScriptRunEvent_ReturnValue,
        ScriptRunEvent_Started,
        ScriptRunEvent_Stderr,
        ScriptRunEvent_Stdout,
        ScriptRunEvent_Unavailable,
        ScriptRunOutcome,
        ScriptRunOutcome_Denied,
        ScriptRunOutcome_Exited,
        ScriptRunOutcome_Failed,
        ScriptRunOutcome_Unavailable,
        ScriptRunSummary,
        ScriptRunner,
        ScriptRunnerCaps;

part 'script_runner_web_codec.dart';

/// Why the script runner service cannot reach the Rust sandbox for the active backend.
enum ScriptRunnerUnavailableReason {
  /// The remote flm-serve backend publishes no script execution routes.
  remoteBackend(
    message: 'The remote flm-serve backend publishes no script execution or '
        'scheduling routes; scripts only run against the local Rust store.',
  ),

  /// Demo mode runs without the Rust runtime.
  demoMode(
    message: 'Demo mode runs without the Rust runtime, so no script sandbox '
        'or scheduler exists.',
  ),

  /// The browser worker has no script sandbox.
  webBuild(
    message: 'Script execution is not available in the browser build: the '
        'Rust script sandbox is only linked into native builds.',
  ),

  /// Neither dart:io nor a browser runtime is present.
  platformStubOnly(
    message: 'This build target has no Rust runtime; script execution is '
        'not possible.',
  );

  final String message;

  const ScriptRunnerUnavailableReason({required this.message});
}

/// Thrown when a [ScriptRunnerService] operation is invoked on a target where
/// the sandbox is not linked.
class ScriptRunnerUnavailableException implements Exception {
  final ScriptRunnerUnavailableReason reason;

  const ScriptRunnerUnavailableException(this.reason);

  @override
  String toString() => reason.message;
}

/// Contract for executing workspace scripts and managing scheduled script tasks.
abstract class ScriptRunnerService {
  /// Detects which runners are usable right now (never cached).
  Future<frb_scripts.ScriptRunnerCaps> capabilities();

  /// Executes a workspace script, streaming typed events until a terminal event.
  Stream<frb_scripts.ScriptRunEvent> runScript(
    frb_scripts.RunScriptRequest req,
  );

  /// Cancels any currently executing workspace script run.
  Future<bool> cancelScriptRun();

  /// Starts the durable scheduler ticker (idempotent).
  Future<void> startScheduler();

  /// Lists all persisted scheduled script tasks.
  Future<List<frb_scripts.ScheduledScriptTask>> listScheduledTasks();

  /// Persistently schedules a script.
  Future<frb_scripts.ScheduledScriptTask> scheduleScriptTask(
    frb_scripts.ScheduleScriptRequest req,
  );

  /// Disarms an armed task; returns false when it was not armed.
  Future<bool> cancelScheduledTask(String taskId);

  /// Removes a task from the ledger.
  Future<frb_scripts.ScheduledScriptTask> removeScheduledTask(String taskId);

  /// Runs a scheduled task immediately and records the outcome.
  Future<frb_scripts.ScriptRunSummary> runScheduledTaskNow(String taskId);
}

/// [ScriptRunnerService] backed by the native Rust FFI.
class FrbScriptRunnerService implements ScriptRunnerService {
  const FrbScriptRunnerService();

  static Future<void> _syncDeviceBridge({
    required bool refreshDeviceStatus,
    required String phaseLabel,
  }) async {
    if (!RustLib.instance.initialized) {
      return;
    }
    try {
      await const FlutterHostDeviceBridge().drainSideEffectsAndPollEvents(
        refreshDeviceStatus: refreshDeviceStatus,
      );
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[FrbScriptRunnerService] $phaseLabel skipped: $err\n$stackTrace',
      );
    }
  }

  @override
  Future<frb_scripts.ScriptRunnerCaps> capabilities() =>
      frb_scripts.scriptRunnerCapabilities();

  @override
  Stream<frb_scripts.ScriptRunEvent> runScript(
    frb_scripts.RunScriptRequest req,
  ) async* {
    await _syncDeviceBridge(
      refreshDeviceStatus: true,
      phaseLabel: 'pre-run device sync',
    );
    try {
      yield* frb_scripts.runScript(req: req);
    } finally {
      await _syncDeviceBridge(
        refreshDeviceStatus: false,
        phaseLabel: 'post-run side-effect drain',
      );
    }
  }

  @override
  Future<bool> cancelScriptRun() => frb_scripts.cancelScriptRun();

  @override
  Future<void> startScheduler() => frb_scripts.startScriptScheduler();

  @override
  Future<List<frb_scripts.ScheduledScriptTask>> listScheduledTasks() =>
      frb_scripts.listScheduledTasks();

  @override
  Future<frb_scripts.ScheduledScriptTask> scheduleScriptTask(
    frb_scripts.ScheduleScriptRequest req,
  ) =>
      frb_scripts.scheduleScriptTask(req: req);

  @override
  Future<bool> cancelScheduledTask(String taskId) =>
      frb_scripts.cancelScheduledTask(taskId: taskId);

  @override
  Future<frb_scripts.ScheduledScriptTask> removeScheduledTask(String taskId) =>
      frb_scripts.removeScheduledTask(taskId: taskId);

  @override
  Future<frb_scripts.ScriptRunSummary> runScheduledTaskNow(
    String taskId,
  ) async {
    await _syncDeviceBridge(
      refreshDeviceStatus: true,
      phaseLabel: 'pre-run device sync',
    );
    try {
      return await frb_scripts.runScheduledTaskNow(taskId: taskId);
    } finally {
      await _syncDeviceBridge(
        refreshDeviceStatus: false,
        phaseLabel: 'post-run side-effect drain',
      );
    }
  }
}

/// [ScriptRunnerService] for targets without the native sandbox (web).
///
/// Every runner is reported unavailable with a typed reason; mutating calls throw
/// [ScriptRunnerUnavailableException] instead of pretending to succeed.
class UnavailableScriptRunnerService implements ScriptRunnerService {
  final ScriptRunnerUnavailableReason reason;

  const UnavailableScriptRunnerService(this.reason);

  Future<T> _unavailableError<T>() =>
      Future<T>.error(ScriptRunnerUnavailableException(reason));

  @override
  Future<frb_scripts.ScriptRunnerCaps> capabilities() async =>
      frb_scripts.ScriptRunnerCaps(
        embeddedPython: false,
        embeddedPythonReason: reason.message,
        systemPython: null,
        systemPythonReason: reason.message,
        systemShell: false,
        systemShellReason: reason.message,
        showBackgroundAutomationUi: false,
        showRemoteScriptDownloadUi: false,
        showSystemRunnersUi: false,
      );

  @override
  Stream<frb_scripts.ScriptRunEvent> runScript(
    frb_scripts.RunScriptRequest req,
  ) =>
      Stream<frb_scripts.ScriptRunEvent>.value(
        frb_scripts.ScriptRunEvent.unavailable(
          runner: req.runner,
          reason: reason.message,
        ),
      );

  @override
  Future<bool> cancelScriptRun() async => false;

  @override
  Future<void> startScheduler() => _unavailableError<void>();

  @override
  Future<List<frb_scripts.ScheduledScriptTask>> listScheduledTasks() =>
      _unavailableError<List<frb_scripts.ScheduledScriptTask>>();

  @override
  Future<frb_scripts.ScheduledScriptTask> scheduleScriptTask(
    frb_scripts.ScheduleScriptRequest req,
  ) =>
      _unavailableError<frb_scripts.ScheduledScriptTask>();

  @override
  Future<bool> cancelScheduledTask(String taskId) => _unavailableError<bool>();

  @override
  Future<frb_scripts.ScheduledScriptTask> removeScheduledTask(String taskId) =>
      _unavailableError<frb_scripts.ScheduledScriptTask>();

  @override
  Future<frb_scripts.ScriptRunSummary> runScheduledTaskNow(String taskId) =>
      _unavailableError<frb_scripts.ScriptRunSummary>();
}

/// Browser storage key persisting WebGPU scheduled script tasks across reloads.
const String kWebScheduledTasksStorageKey = 'flm_web_scheduled_tasks_v1';

const String _kScriptFileNotFoundPrefix = 'Script file not found: ';

const int _kWebCronMaxSearchMinutes = 527040;
const int _kWebCronMsPerMinute = 60000;
const Duration _kWebSchedulerTickInterval = Duration(seconds: 30);

const Map<String, String> _kWebCronMacroAliases = <String, String>{
  '@yearly': '0 0 1 1 *',
  '@annually': '0 0 1 1 *',
  '@monthly': '0 0 1 * *',
  '@weekly': '0 0 * * 0',
  '@daily': '0 0 * * *',
  '@midnight': '0 0 * * *',
  '@hourly': '0 * * * *',
};

const Map<String, int> _kWebCronMonthNames = <String, int>{
  'jan': 1,
  'feb': 2,
  'mar': 3,
  'apr': 4,
  'may': 5,
  'jun': 6,
  'jul': 7,
  'aug': 8,
  'sep': 9,
  'oct': 10,
  'nov': 11,
  'dec': 12,
};

const Map<String, int> _kWebCronDowNames = <String, int>{
  'sun': 0,
  'mon': 1,
  'tue': 2,
  'wed': 3,
  'thu': 4,
  'fri': 5,
  'sat': 6,
};

int? _parseCronAtom(String atom, Map<String, int> names) {
  final String lower = atom.toLowerCase();
  if (names.containsKey(lower)) return names[lower];
  return int.tryParse(atom);
}

Set<int>? _parseCronFieldSet(
  String field,
  int min,
  int max,
  Map<String, int> names,
) {
  final Set<int> values = <int>{};
  for (final String rawPart in field.split(',')) {
    final String part = rawPart.trim();
    if (part.isEmpty) return null;
    final List<String> slashParts = part.split('/');
    if (slashParts.length > 2) return null;
    final String rangePart = slashParts[0];
    int step = 1;
    if (slashParts.length == 2) {
      final int? parsedStep = int.tryParse(slashParts[1]);
      if (parsedStep == null || parsedStep <= 0) return null;
      step = parsedStep;
    }
    int start;
    int end;
    if (rangePart == '*') {
      start = min;
      end = max;
    } else if (rangePart.contains('-')) {
      final List<String> bounds = rangePart.split('-');
      if (bounds.length != 2) return null;
      final int? a = _parseCronAtom(bounds[0], names);
      final int? b = _parseCronAtom(bounds[1], names);
      if (a == null || b == null || a < min || b > max || a > b) return null;
      start = a;
      end = b;
    } else {
      final int? val = _parseCronAtom(rangePart, names);
      if (val == null || val < min || val > max) return null;
      start = val;
      end = slashParts.length == 2 ? max : val;
    }
    for (int curr = start; curr <= end; curr += step) {
      values.add(curr);
    }
  }
  return values.isEmpty ? null : values;
}

/// Evaluates a 5-field POSIX UTC cron expression (plus `@daily`/`@hourly`/`@weekly` aliases)
/// and returns the next firing timestamp in Unix milliseconds strictly after [afterUnixMs], or `null` if invalid.
int? computeNextCronFireUnixMs(String expr, int afterUnixMs) {
  final String trimmed = expr.trim();
  final String expanded =
      _kWebCronMacroAliases[trimmed.toLowerCase()] ?? trimmed;
  final List<String> fields = expanded.split(RegExp(r'\s+'));
  if (fields.length != 5) return null;

  final Set<int>? minutes = _parseCronFieldSet(fields[0], 0, 59, const {});
  final Set<int>? hours = _parseCronFieldSet(fields[1], 0, 23, const {});
  final Set<int>? doms = _parseCronFieldSet(fields[2], 1, 31, const {});
  final Set<int>? months = _parseCronFieldSet(
    fields[3],
    1,
    12,
    _kWebCronMonthNames,
  );
  final Set<int>? rawDows = _parseCronFieldSet(
    fields[4],
    0,
    7,
    _kWebCronDowNames,
  );
  if (minutes == null ||
      hours == null ||
      doms == null ||
      months == null ||
      rawDows == null) {
    return null;
  }
  final Set<int> dows = <int>{
    for (final int d in rawDows) d == 7 ? 0 : d,
  };
  final bool domRestricted = fields[2] != '*';
  final bool dowRestricted = fields[4] != '*';

  final int startMinEpoch = (afterUnixMs ~/ _kWebCronMsPerMinute) + 1;
  for (int offset = 0; offset < _kWebCronMaxSearchMinutes; offset++) {
    final int candidateMs = (startMinEpoch + offset) * _kWebCronMsPerMinute;
    final DateTime dt = DateTime.fromMillisecondsSinceEpoch(
      candidateMs,
      isUtc: true,
    );
    final int dow = dt.weekday % 7; // Sunday = 0 .. Saturday = 6
    final bool dayMatch = (domRestricted && dowRestricted)
        ? (doms.contains(dt.day) || dows.contains(dow))
        : (doms.contains(dt.day) && dows.contains(dow));
    if (months.contains(dt.month) &&
        dayMatch &&
        hours.contains(dt.hour) &&
        minutes.contains(dt.minute)) {
      return candidateMs;
    }
  }
  return null;
}

/// In-memory sandbox [ScriptRunnerService] used by browser WebGPU and demo backends.
class SandboxScriptRunnerService implements ScriptRunnerService {
  SandboxScriptRunnerService({
    this.workspace,
    List<frb_scripts.ScheduledScriptTask> initialTasks =
        const <frb_scripts.ScheduledScriptTask>[],
  }) : _tasks = List<frb_scripts.ScheduledScriptTask>.of(initialTasks);

  final WorkspaceService? workspace;
  final List<frb_scripts.ScheduledScriptTask> _tasks;
  int _nextId = 1;

  static const int _kMaxScriptReadBytes = 65536;

  /// Minimal print-literal preview retained strictly for markdown code-block preview tests
  /// when no native or worker interpreter is attached.
  static List<String> evaluateInlineSource(
    String source, {
    required String relPath,
    required String runnerName,
  }) {
    if (source.trim().isEmpty) {
      return <String>['[sandbox] Executed $relPath ($runnerName)'];
    }
    final out = <String>[];
    final printPattern = RegExp(
      r'''^\s*(?:e?println!|print|echo)\s*\(?\s*(f)?(['"])(.*?)\2(?:\s*,.*?)?\s*\)?;?\s*$''',
    );
    for (final rawLine in source.split('\n')) {
      final line = rawLine.trim();
      if (line.isEmpty || line.startsWith('#') || line.startsWith('//')) {
        continue;
      }
      final match = printPattern.firstMatch(line);
      if (match != null) {
        out.add(match.group(3)!);
      }
    }
    if (out.isEmpty) {
      out.add(
        '[sandbox] Executed $relPath (${source.split('\n').length} lines, $runnerName)',
      );
    }
    return out;
  }

  @protected
  Future<String?> loadWorkspaceScriptSource(
    frb_scripts.RunScriptRequest req,
  ) async {
    final ws = workspace;
    String? source;
    if (ws != null) {
      try {
        final content = await ws.readFile(
          req.rootId,
          req.relPath,
          maxBytes: _kMaxScriptReadBytes,
        );
        source = content.text;
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[ScriptRunnerService] Failed reading script ${req.relPath} from workspace ${req.rootId}: $err\n$stackTrace',
        );
        source = null;
      }
    }
    return source ?? defaultWorkspaceStarterFiles[req.relPath];
  }

  static const String _kSandboxInterpreterUnavailableReason =
      'No embedded Python or shell runtime is attached in this sandbox mode; '
      'connect a native runtime or WebGPU worker to execute scripts.';

  @override
  Future<frb_scripts.ScriptRunnerCaps> capabilities() async =>
      const frb_scripts.ScriptRunnerCaps(
        embeddedPython: false,
        embeddedPythonReason: _kSandboxInterpreterUnavailableReason,
        systemPython: null,
        systemPythonReason: 'System Python is disabled inside browser sandbox.',
        systemShell: false,
        systemShellReason: 'System shell is disabled inside browser sandbox.',
        showBackgroundAutomationUi: false,
        showRemoteScriptDownloadUi: false,
        showSystemRunnersUi: false,
      );

  @override
  Stream<frb_scripts.ScriptRunEvent> runScript(
    frb_scripts.RunScriptRequest req,
  ) async* {
    final startWallMs = DateTime.now().millisecondsSinceEpoch;
    final nowMs = BigInt.from(startWallMs);
    final String cmdBin =
        req.runner == frb_scripts.ScriptRunner.systemShell ? 'sh' : 'python3';
    yield frb_scripts.ScriptRunEvent.started(
      commandLine: '$cmdBin ${req.relPath}',
      runner: req.runner,
      startedAtMs: nowMs,
    );
    yield frb_scripts.ScriptRunEvent.unavailable(
      runner: req.runner,
      reason: _kSandboxInterpreterUnavailableReason,
    );
  }

  @override
  Future<bool> cancelScriptRun() async => true;

  @override
  Future<void> startScheduler() async {}

  @override
  Future<List<frb_scripts.ScheduledScriptTask>> listScheduledTasks() async =>
      List<frb_scripts.ScheduledScriptTask>.unmodifiable(_tasks);

  @protected
  BigInt computeFireAtMs(frb_scripts.ScheduleSpec spec, int nowWallMs) {
    return switch (spec) {
      frb_scripts.ScheduleSpec_DelaySeconds(:final seconds) =>
        BigInt.from(nowWallMs) + seconds * BigInt.from(1000),
      frb_scripts.ScheduleSpec_Cron(:final expr) => () {
          final int? nextMs = computeNextCronFireUnixMs(expr, nowWallMs);
          if (nextMs == null) {
            throw FormatException(
              'Invalid or unsatisfiable POSIX cron expression: "$expr"',
            );
          }
          return BigInt.from(nextMs);
        }(),
    };
  }

  @override
  Future<frb_scripts.ScheduledScriptTask> scheduleScriptTask(
    frb_scripts.ScheduleScriptRequest req,
  ) async {
    final int nowWallMs = DateTime.now().millisecondsSinceEpoch;
    final BigInt nowMs = BigInt.from(nowWallMs);
    final BigInt fireAtMs = computeFireAtMs(req.spec, nowWallMs);
    final created = frb_scripts.ScheduledScriptTask(
      taskId: 'sst_sandbox_${_nextId++}',
      label: req.label,
      script: req.script,
      spec: req.spec,
      fireAtUnixMs: fireAtMs,
      state: const frb_scripts.ScheduledTaskState.armed(),
      createdAtMs: nowMs,
      firedCount: 0,
      lastRun: null,
    );
    _tasks.add(created);
    return created;
  }

  int _indexOf(String taskId) {
    final idx = _tasks.indexWhere((t) => t.taskId == taskId);
    if (idx < 0) {
      throw StateError('Scheduled task not found: $taskId');
    }
    return idx;
  }

  @protected
  frb_scripts.ScheduledScriptTask copyTask(
    frb_scripts.ScheduledScriptTask current, {
    BigInt? fireAtUnixMs,
    frb_scripts.ScheduledTaskState? state,
    int? firedCount,
    frb_scripts.ScriptRunSummary? lastRun,
  }) =>
      frb_scripts.ScheduledScriptTask(
        taskId: current.taskId,
        label: current.label,
        script: current.script,
        spec: current.spec,
        fireAtUnixMs: fireAtUnixMs ?? current.fireAtUnixMs,
        state: state ?? current.state,
        createdAtMs: current.createdAtMs,
        firedCount: firedCount ?? current.firedCount,
        lastRun: lastRun ?? current.lastRun,
      );

  @override
  Future<bool> cancelScheduledTask(String taskId) async {
    final idx = _indexOf(taskId);
    final current = _tasks[idx];
    if (current.state is! frb_scripts.ScheduledTaskState_Armed) {
      return false;
    }
    _tasks[idx] = copyTask(
      current,
      state: const frb_scripts.ScheduledTaskState.disarmed(
        reason: 'Disarmed by user',
      ),
    );
    return true;
  }

  @override
  Future<frb_scripts.ScheduledScriptTask> removeScheduledTask(
    String taskId,
  ) async {
    return _tasks.removeAt(_indexOf(taskId));
  }

  @override
  Future<frb_scripts.ScriptRunSummary> runScheduledTaskNow(
    String taskId,
  ) async {
    final idx = _indexOf(taskId);
    final current = _tasks[idx];
    final startWallMs = DateTime.now().millisecondsSinceEpoch;
    final nowMs = BigInt.from(startWallMs);
    final summary = frb_scripts.ScriptRunSummary(
      startedAtMs: nowMs,
      durationMs: BigInt.one,
      outcome: const frb_scripts.ScriptRunOutcome.unavailable(
        reason: _kSandboxInterpreterUnavailableReason,
      ),
      stdoutTail: '',
      stderrTail: _kSandboxInterpreterUnavailableReason,
    );
    _tasks[idx] = copyTask(
      current,
      firedCount: current.firedCount + 1,
      lastRun: summary,
    );
    return summary;
  }
}

/// [ScriptRunnerService] backed by the WebGPU Dedicated Web Worker (`backend.runScript`)
/// with browser localStorage task persistence and an active in-tab periodic ticker.
class WebGpuWorkerScriptRunnerService extends SandboxScriptRunnerService {
  WebGpuWorkerScriptRunnerService({
    required this.backend,
    super.workspace,
    super.initialTasks,
    BrowserConfigStorage storage = const BrowserConfigStorage(),
  }) : _storage = storage {
    if (_tasks.isEmpty) {
      _restorePersistedTasks();
    }
  }

  final WebGpuWorkerBackendService backend;
  final BrowserConfigStorage _storage;
  Timer? _schedulerTimer;
  bool _tickInFlight = false;

  @override
  Future<frb_scripts.ScriptRunnerCaps> capabilities() async =>
      const frb_scripts.ScriptRunnerCaps(
        embeddedPython: true,
        embeddedPythonReason: null,
        systemPython: null,
        systemPythonReason: 'System Python is disabled inside browser sandbox.',
        systemShell: false,
        systemShellReason: 'System shell is disabled inside browser sandbox.',
        showBackgroundAutomationUi: true,
        showRemoteScriptDownloadUi: false,
        showSystemRunnersUi: false,
      );

  @override
  Future<void> startScheduler() async {
    if (_schedulerTimer != null) return;
    _schedulerTimer = Timer.periodic(_kWebSchedulerTickInterval, (_) {
      unawaited(tickDueTasks());
    });
    unawaited(tickDueTasks());
  }

  /// Stops the in-tab periodic scheduler timer.
  void dispose() {
    _schedulerTimer?.cancel();
    _schedulerTimer = null;
  }

  /// Evaluates all armed browser-persisted tasks against the current UTC clock and runs due ones.
  Future<List<String>> tickDueTasks() async {
    if (_tickInFlight) return const <String>[];
    _tickInFlight = true;
    final List<String> fired = <String>[];
    try {
      final int nowWallMs = DateTime.now().millisecondsSinceEpoch;
      final List<String> dueIds = <String>[
        for (final frb_scripts.ScheduledScriptTask t in _tasks)
          if (t.state is frb_scripts.ScheduledTaskState_Armed &&
              t.fireAtUnixMs.toInt() <= nowWallMs)
            t.taskId,
      ];
      for (final String taskId in dueIds) {
        final int idx = _tasks.indexWhere((t) => t.taskId == taskId);
        if (idx < 0) continue;
        final frb_scripts.ScheduledScriptTask current = _tasks[idx];
        final int tickNowMs = DateTime.now().millisecondsSinceEpoch;
        final ({
          BigInt nextFireAtMs,
          frb_scripts.ScheduledTaskState nextState
        }) transition = switch (current.spec) {
          frb_scripts.ScheduleSpec_Cron(:final expr) => () {
              final int? nextCronMs =
                  computeNextCronFireUnixMs(expr, tickNowMs);
              if (nextCronMs != null) {
                return (
                  nextFireAtMs: BigInt.from(nextCronMs),
                  nextState: const frb_scripts.ScheduledTaskState.armed(),
                );
              }
              return (
                nextFireAtMs: current.fireAtUnixMs,
                nextState: frb_scripts.ScheduledTaskState.fired(
                  firedAtMs: BigInt.from(tickNowMs),
                ),
              );
            }(),
          frb_scripts.ScheduleSpec_DelaySeconds() => (
              nextFireAtMs: current.fireAtUnixMs,
              nextState: frb_scripts.ScheduledTaskState.fired(
                firedAtMs: BigInt.from(tickNowMs),
              ),
            ),
        };
        _tasks[idx] = copyTask(
          current,
          fireAtUnixMs: transition.nextFireAtMs,
          state: transition.nextState,
        );
        _persistTasks();
        await runScheduledTaskNow(taskId);
        fired.add(taskId);
      }
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[WebGpuWorkerScriptRunnerService] tickDueTasks failed: $err\n$stackTrace',
      );
    } finally {
      _tickInFlight = false;
    }
    return fired;
  }

  @override
  Future<frb_scripts.ScheduledScriptTask> scheduleScriptTask(
    frb_scripts.ScheduleScriptRequest req,
  ) async {
    final frb_scripts.ScheduledScriptTask created =
        await super.scheduleScriptTask(req);
    _persistTasks();
    return created;
  }

  @override
  Future<bool> cancelScheduledTask(String taskId) async {
    final bool cancelled = await super.cancelScheduledTask(taskId);
    if (cancelled) _persistTasks();
    return cancelled;
  }

  @override
  Future<frb_scripts.ScheduledScriptTask> removeScheduledTask(
    String taskId,
  ) async {
    final frb_scripts.ScheduledScriptTask removed =
        await super.removeScheduledTask(taskId);
    _persistTasks();
    return removed;
  }

  void _persistTasks() {
    try {
      final List<Map<String, Object?>> rows = <Map<String, Object?>>[
        for (final frb_scripts.ScheduledScriptTask t in _tasks)
          _WebScheduledTaskCodec.encodeTask(t),
      ];
      _storage.write(
        kWebScheduledTasksStorageKey,
        jsonEncode(<String, Object?>{
          'next_id': _nextId,
          'tasks': rows,
        }),
      );
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[WebGpuWorkerScriptRunnerService] Failed persisting scheduled tasks: $err\n$stackTrace',
      );
    }
  }

  void _restorePersistedTasks() {
    final String? raw = _storage.read(kWebScheduledTasksStorageKey);
    if (raw == null || raw.trim().isEmpty) return;
    try {
      final Object? decoded = jsonDecode(raw);
      if (decoded is! Map<String, dynamic>) return;
      final Object? nextIdVal = decoded['next_id'];
      if (nextIdVal is int && nextIdVal > _nextId) {
        _nextId = nextIdVal;
      }
      final Object? rows = decoded['tasks'];
      if (rows is! List) return;
      for (final Object? row in rows) {
        if (row is Map<String, dynamic>) {
          final frb_scripts.ScheduledScriptTask? task =
              _WebScheduledTaskCodec.decodeTask(row);
          if (task != null) {
            _tasks.add(task);
          }
        }
      }
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[WebGpuWorkerScriptRunnerService] Failed restoring persisted scheduled tasks: $err\n$stackTrace',
      );
    }
  }

  @override
  @protected
  Future<String?> loadWorkspaceScriptSource(
    frb_scripts.RunScriptRequest req,
  ) async {
    final WorkspaceService? ws = workspace;
    if (ws != null) {
      try {
        final WorkspaceFileContent content = await ws.readFile(
          req.rootId,
          req.relPath,
          maxBytes: SandboxScriptRunnerService._kMaxScriptReadBytes,
        );
        final String? wsText = content.text;
        if (wsText != null && wsText.isNotEmpty) {
          return wsText;
        }
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[ScriptRunnerService] Failed reading script ${req.relPath} from workspace ${req.rootId}: $err\n$stackTrace',
        );
      }
    }
    try {
      final String backendText = await backend.workspaceReadFile(req.relPath);
      if (backendText.isNotEmpty) {
        return backendText;
      }
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[ScriptRunnerService] Failed reading script ${req.relPath} from WebGPU workspace: $err\n$stackTrace',
      );
    }
    return defaultWorkspaceStarterFiles[req.relPath];
  }

  @override
  Stream<frb_scripts.ScriptRunEvent> runScript(
    frb_scripts.RunScriptRequest req,
  ) async* {
    final int startWallMs = DateTime.now().millisecondsSinceEpoch;
    final BigInt nowMs = BigInt.from(startWallMs);
    final String cmdBin =
        req.runner == frb_scripts.ScriptRunner.systemShell ? 'sh' : 'python3';
    yield frb_scripts.ScriptRunEvent.started(
      commandLine: '$cmdBin ${req.relPath}',
      runner: req.runner,
      startedAtMs: nowMs,
    );
    try {
      final String? source = await loadWorkspaceScriptSource(req);
      if (source == null) {
        yield frb_scripts.ScriptRunEvent.stderr(
          line: '$_kScriptFileNotFoundPrefix${req.relPath}',
        );
        final int elapsedMs =
            DateTime.now().millisecondsSinceEpoch - startWallMs;
        yield frb_scripts.ScriptRunEvent.exited(
          code: 1,
          durationMs: BigInt.from(elapsedMs > 0 ? elapsedMs : 1),
        );
        return;
      }
      final Map<String, Object?> response = await backend.runScript(
        source,
        args: <String, Object?>{
          'root_id': req.rootId,
          'rel_path': req.relPath,
          'runner': req.runner.name,
          'args': req.args,
        },
      );
      final Object? rawStdout =
          response['stdout'] ?? response['output'] ?? response['result'];
      if (rawStdout is String && rawStdout.isNotEmpty) {
        for (final String line in rawStdout.split('\n')) {
          yield frb_scripts.ScriptRunEvent.stdout(line: line);
        }
      } else if (rawStdout is List) {
        for (final Object? item in rawStdout) {
          yield frb_scripts.ScriptRunEvent.stdout(line: '$item');
        }
      }
      final Object? rawStderr = response['stderr'] ?? response['error'];
      if (rawStderr is String && rawStderr.isNotEmpty) {
        for (final String line in rawStderr.split('\n')) {
          yield frb_scripts.ScriptRunEvent.stderr(line: line);
        }
      }
      final int exitCode = (response['exit_code'] as num?)?.toInt() ??
          ((response['error'] != null) ? 1 : 0);
      final int elapsedMs = DateTime.now().millisecondsSinceEpoch - startWallMs;
      yield frb_scripts.ScriptRunEvent.exited(
        code: exitCode,
        durationMs: BigInt.from(elapsedMs > 0 ? elapsedMs : 1),
      );
    } on Object catch (err) {
      yield frb_scripts.ScriptRunEvent.stderr(line: '$err');
      final int elapsedMs = DateTime.now().millisecondsSinceEpoch - startWallMs;
      yield frb_scripts.ScriptRunEvent.exited(
        code: 1,
        durationMs: BigInt.from(elapsedMs > 0 ? elapsedMs : 1),
      );
    }
  }

  @override
  Future<frb_scripts.ScriptRunSummary> runScheduledTaskNow(
    String taskId,
  ) async {
    final int idx = _indexOf(taskId);
    final frb_scripts.ScheduledScriptTask current = _tasks[idx];
    final int startWallMs = DateTime.now().millisecondsSinceEpoch;
    BigInt startedAtMs = BigInt.from(startWallMs);
    BigInt durationMs = BigInt.one;
    frb_scripts.ScriptRunOutcome outcome =
        const frb_scripts.ScriptRunOutcome.exited(code: 0);
    final List<String> stdoutLines = <String>[];
    final List<String> stderrLines = <String>[];

    await for (final frb_scripts.ScriptRunEvent event
        in runScript(current.script)) {
      switch (event) {
        case frb_scripts.ScriptRunEvent_Started(
            startedAtMs: final BigInt eventStartedAtMs,
          ):
          startedAtMs = eventStartedAtMs;
        case frb_scripts.ScriptRunEvent_Stdout(:final String line):
          stdoutLines.add(line);
        case frb_scripts.ScriptRunEvent_Stderr(:final String line):
          stderrLines.add(line);
        case frb_scripts.ScriptRunEvent_ReturnValue():
          break;
        case frb_scripts.ScriptRunEvent_Exited(
            :final int code,
            durationMs: final BigInt eventDurationMs,
          ):
          durationMs = eventDurationMs;
          final String? missingLine = stderrLines
              .where((String l) => l.startsWith(_kScriptFileNotFoundPrefix))
              .firstOrNull;
          outcome = (code != 0 && missingLine != null)
              ? frb_scripts.ScriptRunOutcome.failed(reason: missingLine)
              : frb_scripts.ScriptRunOutcome.exited(code: code);
        case frb_scripts.ScriptRunEvent_Denied(:final String reason):
          outcome = frb_scripts.ScriptRunOutcome.denied(reason: reason);
        case frb_scripts.ScriptRunEvent_Unavailable(:final String reason):
          outcome = frb_scripts.ScriptRunOutcome.unavailable(reason: reason);
      }
    }

    final frb_scripts.ScriptRunSummary summary = frb_scripts.ScriptRunSummary(
      startedAtMs: startedAtMs,
      durationMs: durationMs,
      outcome: outcome,
      stdoutTail: stdoutLines.join('\n'),
      stderrTail: stderrLines.join('\n'),
    );
    final int latestIdx = _tasks.indexWhere((t) => t.taskId == taskId);
    if (latestIdx >= 0) {
      final frb_scripts.ScheduledScriptTask latest = _tasks[latestIdx];
      _tasks[latestIdx] = copyTask(
        latest,
        firedCount: latest.firedCount + 1,
        lastRun: summary,
      );
      _persistTasks();
    }
    return summary;
  }
}

final SandboxScriptRunnerService _defaultSandboxScriptRunner =
    SandboxScriptRunnerService();

/// Selects the [ScriptRunnerService] that matches the active backend.
ScriptRunnerService resolveScriptRunnerService(
  BackendService backend, {
  WorkspaceService? workspace,
}) {
  return switch (backend) {
    FrbBackendService() => const FrbScriptRunnerService(),
    RemoteBackendService() => const UnavailableScriptRunnerService(
        ScriptRunnerUnavailableReason.remoteBackend,
      ),
    WebGpuWorkerBackendService() => WebGpuWorkerScriptRunnerService(
        backend: backend,
        workspace: workspace,
      ),
    SandboxCapableBackendService() => workspace != null
        ? SandboxScriptRunnerService(workspace: workspace)
        : _defaultSandboxScriptRunner,
    BackendService() => const UnavailableScriptRunnerService(
        ScriptRunnerUnavailableReason.platformStubOnly,
      ),
  };
}

/// Provider exposing the [ScriptRunnerService] matching [backendServiceProvider].
final scriptRunnerServiceProvider = Provider<ScriptRunnerService>((ref) {
  final ScriptRunnerService service = resolveScriptRunnerService(
    ref.watch(backendServiceProvider),
    workspace: ref.watch(workspaceServiceProvider),
  );
  if (service is WebGpuWorkerScriptRunnerService) {
    ref.onDispose(service.dispose);
  }
  return service;
});

/// Runner capabilities detected by the active [ScriptRunnerService].
final scriptRunnerCapsProvider = FutureProvider<frb_scripts.ScriptRunnerCaps>((
  ref,
) {
  return ref.watch(scriptRunnerServiceProvider).capabilities();
});
