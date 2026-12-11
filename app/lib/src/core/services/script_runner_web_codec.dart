part of 'script_runner_service.dart';

const String _kOutcomeKindExited = 'exited';
const String _kOutcomeKindDenied = 'denied';
const String _kOutcomeKindUnavailable = 'unavailable';
const String _kOutcomeKindFailed = 'failed';
const String _kKeyLastRun = 'last_run';
const String _kKeyStartedAtMs = 'started_at_ms';
const String _kKeyDurationMs = 'duration_ms';
const String _kKeyOutcome = 'outcome';
const String _kKeyStdoutTail = 'stdout_tail';
const String _kKeyStderrTail = 'stderr_tail';

/// JSON persistence codec for browser-scheduled [frb_scripts.ScheduledScriptTask]s
/// and their [frb_scripts.ScriptRunSummary] `lastRun` diagnostics.
abstract final class _WebScheduledTaskCodec {
  static Map<String, Object?> encodeLastRun(frb_scripts.ScriptRunSummary r) =>
      <String, Object?>{
        _kKeyStartedAtMs: r.startedAtMs.toInt(),
        _kKeyDurationMs: r.durationMs.toInt(),
        _kKeyOutcome: switch (r.outcome) {
          frb_scripts.ScriptRunOutcome_Exited(:final code) => <String, Object?>{
              'kind': _kOutcomeKindExited,
              'code': code,
            },
          frb_scripts.ScriptRunOutcome_Denied(:final reason) =>
            <String, Object?>{'kind': _kOutcomeKindDenied, 'reason': reason},
          frb_scripts.ScriptRunOutcome_Unavailable(:final reason) =>
            <String, Object?>{
              'kind': _kOutcomeKindUnavailable,
              'reason': reason,
            },
          frb_scripts.ScriptRunOutcome_Failed(:final reason) =>
            <String, Object?>{'kind': _kOutcomeKindFailed, 'reason': reason},
        },
        _kKeyStdoutTail: r.stdoutTail,
        _kKeyStderrTail: r.stderrTail,
      };

  static frb_scripts.ScriptRunSummary? decodeLastRun(Object? raw) {
    if (raw is! Map) return null;
    final Object? rawOutcome = raw[_kKeyOutcome];
    final String? kind =
        rawOutcome is Map ? rawOutcome['kind'] as String? : null;
    final frb_scripts.ScriptRunOutcome outcome = switch (kind) {
      _kOutcomeKindDenied => frb_scripts.ScriptRunOutcome.denied(
          reason: ((rawOutcome as Map)['reason'] as String?) ?? '',
        ),
      _kOutcomeKindUnavailable => frb_scripts.ScriptRunOutcome.unavailable(
          reason: ((rawOutcome as Map)['reason'] as String?) ?? '',
        ),
      _kOutcomeKindFailed => frb_scripts.ScriptRunOutcome.failed(
          reason: ((rawOutcome as Map)['reason'] as String?) ?? '',
        ),
      _ => frb_scripts.ScriptRunOutcome.exited(
          code: (rawOutcome is Map
                  ? (rawOutcome['code'] as num?)?.toInt()
                  : null) ??
              0,
        ),
    };
    return frb_scripts.ScriptRunSummary(
      startedAtMs: BigInt.from((raw[_kKeyStartedAtMs] as num?)?.toInt() ?? 0),
      durationMs: BigInt.from((raw[_kKeyDurationMs] as num?)?.toInt() ?? 0),
      outcome: outcome,
      stdoutTail: (raw[_kKeyStdoutTail] as String?) ?? '',
      stderrTail: (raw[_kKeyStderrTail] as String?) ?? '',
    );
  }

  static Map<String, Object?> encodeTask(frb_scripts.ScheduledScriptTask t) {
    final Map<String, Object?> specMap = switch (t.spec) {
      frb_scripts.ScheduleSpec_DelaySeconds(:final seconds) =>
        <String, Object?>{
          'kind': 'delay',
          'seconds': seconds.toInt(),
        },
      frb_scripts.ScheduleSpec_Cron(:final expr) => <String, Object?>{
          'kind': 'cron',
          'expr': expr,
        },
    };
    final Map<String, Object?> stateMap = switch (t.state) {
      frb_scripts.ScheduledTaskState_Armed() => const <String, Object?>{
          'kind': 'armed',
        },
      frb_scripts.ScheduledTaskState_Fired(:final firedAtMs) =>
        <String, Object?>{
          'kind': 'fired',
          'fired_at_ms': firedAtMs.toInt(),
        },
      frb_scripts.ScheduledTaskState_Disarmed(:final reason) =>
        <String, Object?>{
          'kind': 'disarmed',
          'reason': reason,
        },
    };
    return <String, Object?>{
      'task_id': t.taskId,
      'label': t.label,
      'root_id': t.script.rootId,
      'rel_path': t.script.relPath,
      'runner': t.script.runner.name,
      'args': t.script.args,
      'spec': specMap,
      'fire_at_unix_ms': t.fireAtUnixMs.toInt(),
      'state': stateMap,
      'created_at_ms': t.createdAtMs.toInt(),
      'fired_count': t.firedCount,
      if (t.lastRun != null) _kKeyLastRun: encodeLastRun(t.lastRun!),
    };
  }

  static frb_scripts.ScheduledScriptTask? decodeTask(Map<String, dynamic> m) {
    final String? taskId = m['task_id'] as String?;
    final String? label = m['label'] as String?;
    final String? rootId = m['root_id'] as String?;
    final String? relPath = m['rel_path'] as String?;
    if (taskId == null || label == null || rootId == null || relPath == null) {
      return null;
    }
    final frb_scripts.ScriptRunner runner = switch (m['runner'] as String?) {
      'systemPython' => frb_scripts.ScriptRunner.systemPython,
      'systemShell' => frb_scripts.ScriptRunner.systemShell,
      _ => frb_scripts.ScriptRunner.embeddedPython,
    };
    final List<String> args = (m['args'] is List)
        ? (m['args'] as List).whereType<String>().toList(growable: false)
        : const <String>[];
    final Object? rawSpec = m['spec'];
    final frb_scripts.ScheduleSpec spec = (rawSpec is Map &&
            rawSpec['kind'] == 'cron' &&
            rawSpec['expr'] is String)
        ? frb_scripts.ScheduleSpec.cron(expr: rawSpec['expr'] as String)
        : frb_scripts.ScheduleSpec.delaySeconds(
            seconds: BigInt.from(
              (rawSpec is Map ? (rawSpec['seconds'] as num?)?.toInt() : null) ??
                  300,
            ),
          );
    final Object? rawState = m['state'];
    final frb_scripts.ScheduledTaskState state =
        switch (rawState is Map ? rawState['kind'] as String? : null) {
      'fired' => frb_scripts.ScheduledTaskState.fired(
          firedAtMs: BigInt.from(
            ((rawState as Map)['fired_at_ms'] as num?)?.toInt() ?? 0,
          ),
        ),
      'disarmed' => frb_scripts.ScheduledTaskState.disarmed(
          reason: ((rawState as Map)['reason'] as String?) ?? 'Paused',
        ),
      _ => const frb_scripts.ScheduledTaskState.armed(),
    };
    return frb_scripts.ScheduledScriptTask(
      taskId: taskId,
      label: label,
      script: frb_scripts.RunScriptRequest(
        rootId: rootId,
        relPath: relPath,
        runner: runner,
        args: args,
      ),
      spec: spec,
      fireAtUnixMs: BigInt.from((m['fire_at_unix_ms'] as num?)?.toInt() ?? 0),
      state: state,
      createdAtMs: BigInt.from((m['created_at_ms'] as num?)?.toInt() ?? 0),
      firedCount: (m['fired_count'] as num?)?.toInt() ?? 0,
      lastRun: decodeLastRun(m[_kKeyLastRun]),
    );
  }
}
