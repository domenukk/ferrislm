// L213.C live on-device Android verification for agentic runtime and scheduling features.
//
// Exercises the real Rust FFI (`libflm_ffi.so`), Mali-G710 Vulkan GPU local inference,
// `HostDeviceBridgePlugin`, `MontyRepl`, `flm-box` shell, `ScriptScheduler`, `ScheduleTool`,
// `/schedule` slash command, `ScheduledScriptWakeupPlugin` (`AlarmManager` + `WorkManager`),
// and optional cold headless JNI wake-up staging on a physical Android device.
//
// Run on a physical Android device:
//   cd app && flutter test integration_test/l213c_android_agentic_and_scheduling_e2e_test.dart \
//     -d <serial> --no-pub --no-uninstall --dart-define=FLM_PERF_MODELS=qwen3.5-2b

import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

import 'package:ferrislm_app/src/core/platform/scheduled_script_wakeups.dart';
import 'package:ferrislm_app/src/core/platform/scheduled_script_wakeups_io.dart';
import 'package:ferrislm_app/src/core/services/frb_backend_service.dart';
import 'package:ferrislm_app/src/rust/api/activity_controls.dart'
    as frb_activity;
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;
import 'package:ferrislm_app/src/rust/api/dto.dart' hide SlashCommandOutcome;
import 'package:ferrislm_app/src/rust/api/scripts.dart' as frb_scripts;
import 'package:ferrislm_app/src/rust/api/scripts_wakeups.dart' as frb_wakeups;
import 'package:ferrislm_app/src/rust/api/terminal.dart' as frb_terminal;

import 'harness/device_checks.dart';
import 'harness/device_session.dart';
import 'harness/device_turn_runner.dart';

const String kLogTag = '>>> [L213C-SCHED]';
const String kResultsFileName = 'l213c_agentic_scheduling_results.log';
const String kPreset = 'assistant';
const String kModelFilter = String.fromEnvironment('FLM_PERF_MODELS');
const bool kStageHeadlessWakeup =
    bool.fromEnvironment('FLM_STAGE_HEADLESS_WAKEUP');

const String kMontyEngineKind = 'monty_repl';
const String kFlmBoxEngineKind = 'flm_box';
const String kWorkspaceSubdir = 'flm_workspace';
const String kSandboxRootId = 'sandbox';
const String kScriptsDirName = 'scripts';
const String kSchedProbeRelPath = 'scripts/l213_sched_probe.py';
const String kSchedOutRelPath = 'scripts/l213_sched_out.json';
const String kSchedProbeSentinel = 'L213_SCHED_OK';
const String kLiveWakeupRelPath = 'scripts/l213_live_wakeup.py';
const String kLiveWakeupProofRelPath = 'scripts/l213_live_wakeup_proof.txt';
const String kLiveWakeupSentinel = 'LIVE_WAKEUP_OK';
const String kHeadlessWakeupRelPath = 'scripts/l213_headless_wakeup.py';
const String kHeadlessWakeupProofRelPath =
    'scripts/l213_headless_wakeup_proof.txt';
const String kHeadlessWakeupSentinel = 'HEADLESS_JNI_OK';

const String kScheduleToolName = 'schedule';
const String kTimerIdPrefix = 'tmr_';
const String kSlashTimerIdPrefix = 'tmr_slash_';
const String kCronEveryFiveMinutes = '*/5 * * * *';
const String kSlashScheduleCommand = '/schedule 120s check android inbox';
const String kAgentSchedulePrompt =
    'Use the schedule tool with delay_seconds 180 and prompt '
    '"Check Android build status". Reply briefly with the timer_id.';
const String kOneShotLabel = 'L213 one-shot Android probe';
const String kCronLabel = 'L213 cron Android probe';
const String kLiveWakeupLabel = 'L213 live wakeup probe';
const String kHeadlessWakeupLabel = 'L213 cold headless JNI wakeup probe';
const String kSlashHeadlessCommand = '/schedule 180s headless_slash_probe';
const String kBatteryKey = 'battery_percent';
const String kSentinelKey = 'sentinel';
const String kMontyResultMarker = 'cubes=100';
const String kBridgeOkMarker = 'bridge-ok-l213c';
const String kBoxFileName = 'l213c_box_probe.txt';
const String kBoxPayload = 'flm-box-android-ok';
const String kBoxPyOutput = '42';

const int kOneShotDelaySeconds = 300;
const int kLiveWakeupDelaySeconds = 1;
const int kHeadlessWakeupDelaySeconds = 60;
const Duration kLiveWakeupWait = Duration(milliseconds: 1800);
const Duration kAgentTurnTimeout = Duration(minutes: 6);
const String kLocalContextConfigToml = '[backends.local]\nmax_context = 4096\n';
const String kWriteLocalAskPolicyToml = '[policy]\nwrite_local = "ask_user"\n';
const String kWriteLocalApprovePolicyToml =
    '[policy]\nwrite_local = "approve"\n';
const String kAllowedWorkspaceMarker = 'AllowedWorkspaceRoots';

const String kMontySubstrateCode = '''from __future__ import annotations
import json
import os
from pathlib import Path

def cube_sum(limit: int) -> int:
    return sum(i * i * i for i in range(1, limit + 1))

os.makedirs("l213c_sub", exist_ok=True)
os.chdir("l213c_sub")
Path("note.txt").write_text(f"cubes={cube_sum(4)}")
os.chdir("..")
tools.write_file(path="l213c_bridge.txt", content="$kBridgeOkMarker")
st = device_status()
print(json.dumps({
    "note": Path("l213c_sub/note.txt").read_text(),
    "bridge": tools.read_file(path="l213c_bridge.txt"),
    "battery_percent": st.get("battery_percent"),
}))
''';

const String kSchedProbeScript = '''import json
from pathlib import Path

st = device_status()
payload = {
    "$kSentinelKey": "$kSchedProbeSentinel",
    "$kBatteryKey": st.get("$kBatteryKey"),
}
Path("$kSchedOutRelPath").write_text(json.dumps(payload))
print("$kSchedProbeSentinel")
''';

const String kLiveWakeupScript = '''from pathlib import Path

Path("$kLiveWakeupProofRelPath").write_text("$kLiveWakeupSentinel")
print("$kLiveWakeupSentinel")
''';

const String kHeadlessWakeupScript = '''from pathlib import Path

Path("$kHeadlessWakeupProofRelPath").write_text("$kHeadlessWakeupSentinel")
print("$kHeadlessWakeupSentinel")
''';

String _workspaceFile(String storeDir, String relPath) =>
    '$storeDir${Platform.pathSeparator}$kWorkspaceSubdir${Platform.pathSeparator}$relPath';

void _writeWorkspaceScript(String storeDir, String relPath, String source) {
  final File file = File(_workspaceFile(storeDir, relPath));
  file.parent.createSync(recursive: true);
  file.writeAsStringSync(source);
}

Future<void> _clearAllScheduledTasks(
    PlatformScheduledScriptWakeups wakeups) async {
  final List<frb_scripts.ScheduledScriptTask> existing =
      await frb_scripts.listScheduledTasks();
  for (final frb_scripts.ScheduledScriptTask task in existing) {
    await frb_scripts.removeScheduledTask(taskId: task.taskId);
  }
  await frb_activity.unregisterAllScheduledTasks();
  await wakeups.sync();
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  final DeviceResultsLog log = DeviceResultsLog(kLogTag);
  const FrbBackendService backend = FrbBackendService();
  late PlatformScheduledScriptWakeups wakeups;
  late DeviceSession session;
  late List<ModelCatalogueEntry> readyModels;

  setUpAll(() async {
    expect(Platform.isAndroid, isTrue, reason: 'Android device required');
    stageExternalDeviceModelsIntoStore();
    session = await openDeviceSession(
      backend,
      log: log,
      resultsFileName: kResultsFileName,
      modelFilter: expandPerfModelFilter(kModelFilter),
    );
    readyModels = excludeSyntheticFixturesWhenRealPresent(session.ready);
    await FrbBackendService.syncAndStartDeviceBridge();
    await frb_config.configApply(
      patch: frb_config.patchRawToml(toml: kLocalContextConfigToml),
    );
    await logTelemetryAndConfigureFilteredTiers(
      ready: readyModels,
      rawModelFilter: kModelFilter,
      log: log,
    );
    wakeups = PlatformScheduledScriptWakeups();
    await _clearAllScheduledTasks(wakeups);
  });

  testWidgets(
      '1. Android agentic runtime: MontyRepl, flm-box confinement, HostDeviceBridge telemetry',
      (WidgetTester _) async {
    final String montyId =
        await frb_terminal.terminalOpen(kind: kMontyEngineKind);
    String wsRoot = session.storeDir;
    try {
      final frb_terminal.TerminalExecResultDto pyRes =
          await frb_terminal.terminalExec(
        id: montyId,
        command: kMontySubstrateCode,
      );
      wsRoot = pyRes.cwd;
      log.record(
        'monty_substrate exit=${pyRes.exitCode} stdout="${head(pyRes.stdout)}" stderr="${head(pyRes.stderr)}"',
      );
      expect(pyRes.exitCode, equals(0), reason: pyRes.stderr);
      expect(pyRes.stdout, contains(kMontyResultMarker));
      expect(pyRes.stdout, contains(kBridgeOkMarker));
      final Object? decoded = jsonDecode(pyRes.stdout.trim());
      expect(decoded, isA<Map<String, Object?>>());
      final int? battery =
          ((decoded! as Map<String, Object?>)[kBatteryKey] as num?)?.toInt();
      log.record('host_device_bridge battery_percent=$battery');
      expect(battery, isNotNull);
      expect(battery!, inInclusiveRange(1, 100));

      final frb_terminal.TerminalExecResultDto magicPwd =
          await frb_terminal.terminalExec(id: montyId, command: '%pwd');
      expect(magicPwd.exitCode, equals(0));
      expect(magicPwd.stdout.trim(), isNotEmpty);

      final frb_terminal.TerminalExecResultDto magicTimeit =
          await frb_terminal.terminalExec(
        id: montyId,
        command: '%timeit sum(range(16))',
      );
      expect(magicTimeit.exitCode, equals(0));
      expect(magicTimeit.stdout.toLowerCase(), contains('loop'));

      final frb_terminal.TerminalExecResultDto escapeRes =
          await frb_terminal.terminalExec(
        id: montyId,
        command: 'open("../../l213c_outside.txt", "w").write("nope")',
      );
      expect(
        escapeRes.exitCode != 0 ||
            escapeRes.stderr.isNotEmpty ||
            !File('$wsRoot/../../l213c_outside.txt').existsSync(),
        isTrue,
      );
    } finally {
      await frb_terminal.terminalClose(id: montyId);
    }

    final String boxId =
        await frb_terminal.terminalOpen(kind: kFlmBoxEngineKind);
    try {
      final frb_terminal.TerminalExecResultDto boxRes =
          await frb_terminal.terminalExec(
        id: boxId,
        command:
            'echo $kBoxPayload > $kBoxFileName && cat $kBoxFileName && ls && grep -n android $kBoxFileName && python3 -c "print(6 * 7)"',
      );
      log.record(
        'flm_box_substrate exit=${boxRes.exitCode} stdout="${head(boxRes.stdout)}" stderr="${head(boxRes.stderr)}"',
      );
      expect(boxRes.exitCode, equals(0), reason: boxRes.stderr);
      expect(boxRes.stdout, contains(kBoxPayload));
      expect(boxRes.stdout, contains(kBoxPyOutput));

      bool escapeBlocked = false;
      try {
        final frb_terminal.TerminalExecResultDto boxEscape =
            await frb_terminal.terminalExec(
          id: boxId,
          command: 'echo nope > /tmp/l213c_escape.txt',
        );
        log.record(
          'flm_box_escape exit=${boxEscape.exitCode} stderr="${head(boxEscape.stderr)}"',
        );
        escapeBlocked = boxEscape.exitCode != 0;
      } on Object catch (err) {
        log.record('flm_box_escape blocked_error="$err"');
        expect(err.toString(), contains(kAllowedWorkspaceMarker));
        escapeBlocked = true;
      }
      expect(escapeBlocked, isTrue);
    } finally {
      await frb_terminal.terminalClose(id: boxId);
    }
  });

  testWidgets(
      '2. Android ScriptScheduler CRUD, embedded Monty execution, cron, pause/resume & wakeup plan',
      (WidgetTester _) async {
    final frb_scripts.ScriptRunnerCaps caps =
        await frb_scripts.scriptRunnerCapabilities();
    log.record(
      'script_caps embeddedPython=${caps.embeddedPython} showBgUi=${caps.showBackgroundAutomationUi} systemShell=${caps.systemShell}',
    );
    expect(caps.embeddedPython, isTrue);
    expect(caps.showBackgroundAutomationUi, isTrue);

    await frb_scripts.startScriptScheduler();
    _writeWorkspaceScript(
      session.storeDir,
      kSchedProbeRelPath,
      kSchedProbeScript,
    );

    final frb_scripts.ScheduledScriptTask oneShot =
        await frb_scripts.scheduleScriptTask(
      req: frb_scripts.ScheduleScriptRequest(
        label: kOneShotLabel,
        script: const frb_scripts.RunScriptRequest(
          rootId: kSandboxRootId,
          relPath: kSchedProbeRelPath,
          runner: frb_scripts.ScriptRunner.embeddedPython,
          args: <String>[],
        ),
        spec: frb_scripts.ScheduleSpec.delaySeconds(
          seconds: BigInt.from(kOneShotDelaySeconds),
        ),
      ),
    );
    final frb_scripts.ScheduledScriptTask cronTask =
        await frb_scripts.scheduleScriptTask(
      req: const frb_scripts.ScheduleScriptRequest(
        label: kCronLabel,
        script: frb_scripts.RunScriptRequest(
          rootId: kSandboxRootId,
          relPath: kSchedProbeRelPath,
          runner: frb_scripts.ScriptRunner.embeddedPython,
          args: <String>[],
        ),
        spec: frb_scripts.ScheduleSpec.cron(expr: kCronEveryFiveMinutes),
      ),
    );
    log.record(
      'scheduled oneShot=${oneShot.taskId} cron=${cronTask.taskId}',
    );

    final List<frb_scripts.ScheduledScriptTask> listed =
        await frb_scripts.listScheduledTasks();
    expect(
      listed.any(
          (frb_scripts.ScheduledScriptTask t) => t.taskId == oneShot.taskId),
      isTrue,
    );
    expect(
      listed.any(
          (frb_scripts.ScheduledScriptTask t) => t.taskId == cronTask.taskId),
      isTrue,
    );

    final frb_wakeups.ScheduledScriptWakeupPlan plan =
        await frb_wakeups.scheduledScriptWakeupPlan();
    log.record(
      'wakeup_plan armedCount=${plan.armedCount} nextDueAtMs=${plan.nextDueAtMs} storeDir=${plan.storeDir}',
    );
    expect(plan.armedCount, greaterThanOrEqualTo(2));
    expect(plan.nextDueAtMs, isNotNull);

    await frb_config.configApply(
      patch: frb_config.patchRawToml(toml: kWriteLocalAskPolicyToml),
    );
    final frb_scripts.ScriptRunSummary deniedSummary =
        await frb_scripts.runScheduledTaskNow(taskId: oneShot.taskId);
    log.record('run_now_fail_closed outcome=${deniedSummary.outcome}');
    expect(deniedSummary.outcome, isA<frb_scripts.ScriptRunOutcome_Denied>());

    await frb_config.configApply(
      patch: frb_config.patchRawToml(toml: kWriteLocalApprovePolicyToml),
    );
    final frb_scripts.ScriptRunSummary runSummary =
        await frb_scripts.runScheduledTaskNow(taskId: oneShot.taskId);
    log.record(
      'run_now outcome=${runSummary.outcome} stdout="${head(runSummary.stdoutTail)}" stderr="${head(runSummary.stderrTail)}"',
    );
    expect(
      runSummary.outcome,
      equals(const frb_scripts.ScriptRunOutcome.exited(code: 0)),
    );
    expect(runSummary.stdoutTail, contains(kSchedProbeSentinel));

    final File outFile =
        File(_workspaceFile(session.storeDir, kSchedOutRelPath));
    expect(outFile.existsSync(), isTrue);
    final Map<String, Object?> receipt =
        jsonDecode(outFile.readAsStringSync()) as Map<String, Object?>;
    expect(receipt[kSentinelKey], equals(kSchedProbeSentinel));
    expect((receipt[kBatteryKey] as num?)?.toInt(), inInclusiveRange(1, 100));

    final bool paused = await frb_activity.setScheduledTaskEnabled(
      timerId: cronTask.taskId,
      enabled: false,
    );
    expect(paused, isTrue);
    final List<frb_scripts.ScheduledScriptTask> afterPause =
        await frb_scripts.listScheduledTasks();
    final frb_scripts.ScheduledScriptTask pausedCron = afterPause.firstWhere(
      (frb_scripts.ScheduledScriptTask t) => t.taskId == cronTask.taskId,
    );
    expect(pausedCron.state, isA<frb_scripts.ScheduledTaskState_Disarmed>());

    final bool resumed = await frb_activity.setScheduledTaskEnabled(
      timerId: cronTask.taskId,
      enabled: true,
    );
    expect(resumed, isTrue);
    final List<frb_scripts.ScheduledScriptTask> afterResume =
        await frb_scripts.listScheduledTasks();
    final frb_scripts.ScheduledScriptTask resumedCron = afterResume.firstWhere(
      (frb_scripts.ScheduledScriptTask t) => t.taskId == cronTask.taskId,
    );
    expect(resumedCron.state, isA<frb_scripts.ScheduledTaskState_Armed>());

    final bool cancelled =
        await frb_scripts.cancelScheduledTask(taskId: oneShot.taskId);
    expect(cancelled, isTrue);
    await frb_scripts.removeScheduledTask(taskId: oneShot.taskId);
    await frb_scripts.removeScheduledTask(taskId: cronTask.taskId);

    final frb_wakeups.ScheduledScriptWakeupPlan afterClear =
        await frb_wakeups.scheduledScriptWakeupPlan();
    expect(afterClear.armedCount, equals(0));
    expect(afterClear.nextDueAtMs, isNull);
  });

  testWidgets(
      '3. Live local LLM agentic schedule tool + /schedule slash command + Android OS arm/cancel sync',
      (WidgetTester _) async {
    expect(readyModels, isNotEmpty, reason: 'no ready local model on device');
    final String modelId = readyModels.first.id;
    final String convId = await backend.createConversation(kPreset);

    final DeviceTurnOutcome turn = await runDeviceTurn(
      backend,
      convId,
      kAgentSchedulePrompt,
      modelOverride: modelId,
      timeout: kAgentTurnTimeout,
      log: log,
      label: 'agent_schedule',
    );
    logOutcome(log, 'agent_schedule[$modelId]', turn);
    logToolCalls(log, 'agent_schedule[$modelId]', turn);
    expect(turn.failure, isNull,
        reason: 'agent_schedule failed: ${turn.failure}');
    final bool calledSchedule = turn.succeededToolCalls
        .any((ObservedToolCall c) => c.toolName == kScheduleToolName);
    expect(
      calledSchedule,
      isTrue,
      reason: 'expected successful schedule tool call on $modelId',
    );

    final SlashCommandOutcome slashOutcome =
        await backend.executeSlashCommand(convId, kSlashScheduleCommand);
    log.record('slash_schedule outcome=$slashOutcome');

    final List<frb_scripts.ScheduledScriptTask> tasks =
        await frb_scripts.listScheduledTasks();
    log.record(
      'agent_and_slash_tasks=${tasks.map((frb_scripts.ScheduledScriptTask t) => '${t.taskId}:${t.label}:${t.state}').toList()}',
    );
    expect(
      tasks.any(
        (frb_scripts.ScheduledScriptTask t) =>
            t.taskId.startsWith(kTimerIdPrefix) &&
            !t.taskId.startsWith(kSlashTimerIdPrefix),
      ),
      isTrue,
      reason: 'agent schedule tool timer missing from listScheduledTasks()',
    );
    expect(
      tasks.any(
        (frb_scripts.ScheduledScriptTask t) =>
            t.taskId.startsWith(kSlashTimerIdPrefix),
      ),
      isTrue,
      reason: '/schedule slash timer missing from listScheduledTasks()',
    );

    final WakeupStatus armedStatus = await wakeups.sync();
    log.record(
      'android_os_arm support=${armedStatus.support} armedCount=${armedStatus.armedCount} nextDueAtMs=${armedStatus.nextDueAtMs}',
    );
    expect(
      armedStatus.support,
      equals(const WakeupOsSupported(WakeupMechanism.androidWorkManager)),
    );
    expect(armedStatus.armedCount, greaterThanOrEqualTo(2));
    expect(armedStatus.nextDueAtMs, isNotNull);

    await _clearAllScheduledTasks(wakeups);
    final WakeupStatus clearedStatus = await wakeups.sync();
    expect(clearedStatus.armedCount, equals(0));
    expect(clearedStatus.nextDueAtMs, isNull);
  });

  testWidgets(
      '4. Android live fireDue wakeup execution and optional cold headless JNI wakeup staging',
      (WidgetTester _) async {
    await frb_config.configApply(
      patch: frb_config.patchRawToml(toml: kWriteLocalApprovePolicyToml),
    );
    _writeWorkspaceScript(
      session.storeDir,
      kLiveWakeupRelPath,
      kLiveWakeupScript,
    );
    final File liveProofFile =
        File(_workspaceFile(session.storeDir, kLiveWakeupProofRelPath));
    if (liveProofFile.existsSync()) {
      liveProofFile.deleteSync();
    }

    final frb_scripts.ScheduledScriptTask dueTask =
        await frb_scripts.scheduleScriptTask(
      req: frb_scripts.ScheduleScriptRequest(
        label: kLiveWakeupLabel,
        script: const frb_scripts.RunScriptRequest(
          rootId: kSandboxRootId,
          relPath: kLiveWakeupRelPath,
          runner: frb_scripts.ScriptRunner.embeddedPython,
          args: <String>[],
        ),
        spec: frb_scripts.ScheduleSpec.delaySeconds(
          seconds: BigInt.from(kLiveWakeupDelaySeconds),
        ),
      ),
    );
    final WakeupStatus liveArm = await wakeups.sync();
    expect(liveArm.armedCount, greaterThanOrEqualTo(1));

    await Future<void>.delayed(kLiveWakeupWait);
    final List<String> fired = await frb_wakeups.fireDueScheduledTasks();
    log.record('live_fire_due fired=$fired taskId=${dueTask.taskId}');
    expect(
      liveProofFile.existsSync(),
      isTrue,
      reason: 'live wakeup script must write $kLiveWakeupProofRelPath',
    );
    expect(
        liveProofFile.readAsStringSync().trim(), equals(kLiveWakeupSentinel));

    await _clearAllScheduledTasks(wakeups);

    if (kStageHeadlessWakeup) {
      _writeWorkspaceScript(
        session.storeDir,
        kHeadlessWakeupRelPath,
        kHeadlessWakeupScript,
      );
      final File headlessProofFile =
          File(_workspaceFile(session.storeDir, kHeadlessWakeupProofRelPath));
      if (headlessProofFile.existsSync()) {
        headlessProofFile.deleteSync();
      }
      final frb_scripts.ScheduledScriptTask stagedTask =
          await frb_scripts.scheduleScriptTask(
        req: frb_scripts.ScheduleScriptRequest(
          label: kHeadlessWakeupLabel,
          script: const frb_scripts.RunScriptRequest(
            rootId: kSandboxRootId,
            relPath: kHeadlessWakeupRelPath,
            runner: frb_scripts.ScriptRunner.embeddedPython,
            args: <String>[],
          ),
          spec: frb_scripts.ScheduleSpec.delaySeconds(
            seconds: BigInt.from(kHeadlessWakeupDelaySeconds),
          ),
        ),
      );
      final String slashConv = await backend.createConversation(kPreset);
      await backend.executeSlashCommand(slashConv, kSlashHeadlessCommand);
      final WakeupStatus stagedStatus = await wakeups.sync();
      log.record(
        'staged_headless_wakeup taskId=${stagedTask.taskId} armedCount=${stagedStatus.armedCount} nextDueAtMs=${stagedStatus.nextDueAtMs}',
      );
      expect(stagedStatus.armedCount, greaterThanOrEqualTo(2));
      expect(stagedStatus.nextDueAtMs, isNotNull);
    }
  });
}
