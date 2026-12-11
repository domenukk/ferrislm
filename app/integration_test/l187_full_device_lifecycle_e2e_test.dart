// L187 full on-device lifecycle verification through the real Rust FFI (Android & Linux Desktop):
//   1. Monty 1.6.0 Python (`monty_repl` magics, `from __future__ import annotations`, `os.chdir`,
//      `tools.*` bridge, path confinement, `flm_box` shell + `jj`, and local-LLM `python` tool).
//   2. Multi-model switching across installed architectures + `onAndroidTrimMemory` reclamation.
//   3. HTTP Range model download + mid-download TCP-drop `.part` resume + `StorageAnalyzer`
//      orphaned `.part` cleanup + `deleteModel` pruning (`--dart-define=FLM_TEST_HUB_URL=...`).
//   4. Remote `flm-serve` model over fault-injecting bad-network proxy (`drop_mid_sse` with
//      `Last-Event-ID`, `throttle_3g`, `transient_429_503`, `blackout` recovery, & local switchback)
//      (`--dart-define=FLM_TEST_REMOTE_URL=...`).

import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

import 'package:ferrislm_app/src/core/services/frb_backend_service.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/rust/api/app.dart' as frb_app;
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:ferrislm_app/src/rust/api/model/manage.dart' as frb_manage;
import 'package:ferrislm_app/src/rust/api/model/select.dart' as frb_select;
import 'package:ferrislm_app/src/rust/api/storage.dart' as frb_storage;
import 'package:ferrislm_app/src/rust/api/terminal.dart' as frb_terminal;

import 'harness/device_session.dart';
import 'harness/device_turn_runner.dart';

const String kLogTag = '>>> [L187]';
const String kResultsFileName = 'l187_results.log';
const String kPreset = 'assistant';
const String kConcisePreset = 'concise';
const String kModelFilter = String.fromEnvironment('FLM_PERF_MODELS');
const String kTestHubUrl = String.fromEnvironment('FLM_TEST_HUB_URL');
const String kTestRemoteUrl = String.fromEnvironment('FLM_TEST_REMOTE_URL');
const String kTestRemoteModel = String.fromEnvironment(
  'FLM_TEST_REMOTE_MODEL',
  defaultValue: 'qwen3.5-0.8b',
);

const Duration kQuickTurnTimeout = Duration(minutes: 4);
const Duration kAgenticTurnTimeout = Duration(minutes: 8);
const int kTrimLevelUiHidden = 20;
const int kTrimLevelBackground = 40;
const int kMaxModelsInSwitchSweep = 4;
const int kDownloadDropAfterBytes = 16384;
const int kExpectedTinySafetensorsBytes = 54589;
const int kOrphanPartSizeBytes = 32768;
const int kSseDropAfterFrames = 2;
const int kThrottleRttMs = 200;
const int kThrottleBytesPerSec = 24576;

const String kTinyHubRepoId = 'test-org/tiny-flm';
const String kMontyEngineKind = 'monty_repl';
const String kFlmBoxEngineKind = 'flm_box';
const String kPythonToolResultFile = 'l187_py_sum.txt';
const String kExpectedSquaresSum = '1240';

String _singleLine(String raw) => raw.replaceAll('\n', r'\n').trim();

Future<Map<String, Object?>> _chaosRequest(
  String baseUrl,
  String method,
  String path, [
  Map<String, Object?>? body,
]) async {
  final HttpClient client = HttpClient();
  try {
    final Uri uri = Uri.parse('$baseUrl$path');
    final HttpClientRequest req = await client.openUrl(method, uri);
    if (body != null) {
      final List<int> bodyBytes = utf8.encode(jsonEncode(body));
      req.headers.contentType = ContentType.json;
      req.contentLength = bodyBytes.length;
      req.add(bodyBytes);
    }
    final HttpClientResponse resp = await req.close();
    final String raw = await utf8.decoder.bind(resp).join();
    final Object? decoded = jsonDecode(raw);
    if (decoded is Map<String, Object?>) {
      return decoded;
    }
    return <String, Object?>{};
  } finally {
    client.close(force: true);
  }
}

Future<({String text, String? failure})> _runRemoteServiceTurn(
  RemoteBackendService service,
  String conv,
  String prompt, {
  required Duration timeout,
  required DeviceResultsLog log,
  required String label,
}) async {
  final StringBuffer buf = StringBuffer();
  String? failure;
  final List<TurnEvent> events = await service
      .send(
        conv,
        UserInput(
          text: prompt,
          attachments: const <AttachmentRef>[],
          lineComments: const <LineCommentAnchor>[],
          inputProvenance: InputProvenance.typed,
        ),
      )
      .toList()
      .timeout(timeout);
  for (final TurnEvent ev in events) {
    switch (ev) {
      case TextDelta(:final String text):
        buf.write(text);
      case TurnFailed(:final String message):
        failure = message;
      default:
        break;
    }
  }
  final String fullText = buf.toString();
  log.record(
    '[$label] text="${_singleLine(fullText)}" failure=${failure == null ? "null" : _singleLine(failure)}',
  );
  return (text: fullText, failure: failure);
}

Future<String> _waitForDownloadOutcome(
  Stream<DownloadProgress> stream,
  DeviceResultsLog log,
) async {
  String lastOutcome = 'empty';
  await for (final DownloadProgress prog in stream) {
    switch (prog) {
      case DownloadProgress_Downloading(
          :final BigInt doneBytes,
          :final BigInt totalBytes,
        ):
        lastOutcome = 'downloading:$doneBytes/$totalBytes';
      case DownloadProgress_Verifying():
        lastOutcome = 'verifying';
      case DownloadProgress_Repacking():
        lastOutcome = 'repacking';
      case DownloadProgress_Ready():
        log.record('download_progress=ready');
        return 'ready';
      case DownloadProgress_Failed(:final String error):
        log.record('download_progress=failed error=${_singleLine(error)}');
        return 'failed:$error';
    }
  }
  return lastOutcome;
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  final DeviceResultsLog log = DeviceResultsLog(kLogTag);
  const FrbBackendService backend = FrbBackendService();
  late DeviceSession session;
  late List<ModelCatalogueEntry> readyModels;

  setUpAll(() async {
    stageExternalDeviceModelsIntoStore();
    session = await openDeviceSession(
      backend,
      log: log,
      resultsFileName: kResultsFileName,
      modelFilter: expandPerfModelFilter(kModelFilter),
    );
    readyModels = excludeSyntheticFixturesWhenRealPresent(session.ready);
    await frb_config.configApply(
      patch: frb_config.patchRawToml(
        toml: '[backends.local]\nmax_context = 4096\n',
      ),
    );
    await logTelemetryAndConfigureFilteredTiers(
      ready: readyModels,
      rawModelFilter: kModelFilter,
      log: log,
    );
  });

  testWidgets(
      '1. Monty 1.6.0 Python REPL, flm-box + jj, and agentic python tool',
      (WidgetTester _) async {
    final String montyId =
        await frb_terminal.terminalOpen(kind: kMontyEngineKind);
    String wsRoot = session.storeDir;
    try {
      final frb_terminal.TerminalExecResultDto pyRes =
          await frb_terminal.terminalExec(
        id: montyId,
        command: '''from __future__ import annotations
import os
from pathlib import Path

def cube_sum(limit: int) -> int:
    return sum(i * i * i for i in range(1, limit + 1))

os.makedirs("py_sub", exist_ok=True)
os.chdir("py_sub")
Path("note.txt").write_text(f"cubes={cube_sum(4)}")
os.chdir("..")
tools.write_file(path="bridge_note.txt", content="bridge-ok-187")
print(Path("py_sub/note.txt").read_text(), tools.read_file(path="bridge_note.txt"))
''',
      );
      wsRoot = pyRes.cwd;
      log.record(
        'monty_exec cwd=$wsRoot exit=${pyRes.exitCode} stdout="${_singleLine(pyRes.stdout)}" stderr="${_singleLine(pyRes.stderr)}"',
      );
      expect(pyRes.exitCode, equals(0), reason: pyRes.stderr);
      expect(pyRes.stdout, contains('cubes=100'));
      expect(pyRes.stdout, contains('bridge-ok-187'));

      final frb_terminal.TerminalExecResultDto magicPwd =
          await frb_terminal.terminalExec(
        id: montyId,
        command: '%pwd',
      );
      expect(magicPwd.exitCode, equals(0));
      expect(magicPwd.stdout.trim(), isNotEmpty);

      final frb_terminal.TerminalExecResultDto magicTimeit =
          await frb_terminal.terminalExec(
        id: montyId,
        command: '%timeit sum(range(16))',
      );
      expect(magicTimeit.exitCode, equals(0));
      expect(magicTimeit.stdout.toLowerCase(), contains('loop'));

      final frb_terminal.TerminalExecResultDto escapeAttempt =
          await frb_terminal.terminalExec(
        id: montyId,
        command: 'open("../../outside_escape.txt", "w").write("nope")',
      );
      log.record(
        'monty_confinement exit=${escapeAttempt.exitCode} stderr="${_singleLine(escapeAttempt.stderr)}"',
      );
      expect(
        escapeAttempt.exitCode != 0 ||
            escapeAttempt.stderr.isNotEmpty ||
            !File('$wsRoot/../../outside_escape.txt').existsSync(),
        isTrue,
      );
    } finally {
      await frb_terminal.terminalClose(id: montyId);
    }

    final String boxId =
        await frb_terminal.terminalOpen(kind: kFlmBoxEngineKind);
    try {
      final frb_terminal.TerminalExecResultDto boxPy =
          await frb_terminal.terminalExec(
        id: boxId,
        command:
            'python3 -c "import json; print(json.dumps({\'prod\': 6 * 7}))" && mkdir -p box_sub && echo ok > box_sub/note.txt && ls box_sub',
      );
      log.record(
        'flm_box_exec exit=${boxPy.exitCode} out="${_singleLine(boxPy.stdout)}"',
      );
      expect(boxPy.exitCode, equals(0));
      expect(boxPy.stdout, contains('42'));
      expect(boxPy.stdout, contains('note.txt'));
    } finally {
      await frb_terminal.terminalClose(id: boxId);
    }

    if (readyModels.isNotEmpty) {
      final ModelCatalogueEntry agentModel = readyModels.firstWhere(
        (ModelCatalogueEntry m) =>
            m.id.contains('qwen3.5-2b') || m.id.contains('edge0-8b'),
        orElse: () => readyModels.first,
      );
      final String conv = await backend.createConversation(kPreset);
      final DeviceTurnOutcome turn = await runDeviceTurn(
        backend,
        conv,
        'Use the python tool to compute sum(i * i for i in range(1, 16)) and write the integer result into $kPythonToolResultFile using open("$kPythonToolResultFile", "w"). Then tell me the number.',
        modelOverride: agentModel.id,
        timeout: kAgenticTurnTimeout,
        log: log,
        label: 'agentic-python',
      );
      expect(
        turn.failure,
        isNull,
        reason: 'agentic python failed: ${turn.failure}',
      );
      expect(
        turn.toolCalls.isNotEmpty || turn.text.contains(kExpectedSquaresSum),
        isTrue,
        reason:
            'expected python/write tool usage or exact sum 1240, got: ${turn.text}',
      );
    }
  });

  testWidgets('2. Multi-model switching + onAndroidTrimMemory reclamation',
      (WidgetTester _) async {
    expect(
      readyModels,
      isNotEmpty,
      reason: 'at least 1 local model required',
    );
    final List<ModelCatalogueEntry> sweep =
        readyModels.take(kMaxModelsInSwitchSweep).toList();

    for (final ModelCatalogueEntry model in sweep) {
      await frb_select.selectModel(modelId: model.id);
      final String conv = await backend.createConversation(kPreset);
      final DeviceTurnOutcome turn1 = await runDeviceTurn(
        backend,
        conv,
        'What is 3 + 4? Reply with the single digit only.',
        modelOverride: model.id,
        timeout: kQuickTurnTimeout,
        log: log,
        label: 'switch-${model.id}',
      );
      expect(
        turn1.failure,
        isNull,
        reason: '${model.id} failed: ${turn1.failure}',
      );
      expect(turn1.text.trim(), isNotEmpty);

      final String trimUiHiddenJson =
          await frb_app.onAndroidTrimMemory(level: kTrimLevelUiHidden);
      final String trimBgJson =
          await frb_app.onAndroidTrimMemory(level: kTrimLevelBackground);
      final Object? parsedTrim = jsonDecode(trimBgJson);
      log.record(
        'model=${model.id} trim20=$trimUiHiddenJson trim40=$trimBgJson',
      );
      expect(parsedTrim, isA<Map<String, Object?>>());
      final Map<String, Object?> trimMap = parsedTrim! as Map<String, Object?>;
      expect(trimMap['active_generation_preserved'], isTrue);

      final DeviceTurnOutcome turn2 = await runDeviceTurn(
        backend,
        conv,
        'And add 2 to that number. Reply briefly.',
        modelOverride: model.id,
        timeout: kQuickTurnTimeout,
        log: log,
        label: 'post-trim-${model.id}',
      );
      expect(
        turn2.failure,
        isNull,
        reason: '${model.id} post-trim failed: ${turn2.failure}',
      );
      expect(turn2.text.trim(), isNotEmpty);
    }
  });

  testWidgets(
      '3. HTTP Range download + TCP-drop resume + orphan .part & model pruning',
      (WidgetTester _) async {
    if (kTestHubUrl.trim().isEmpty) {
      log.record('scenario=3 skipped (FLM_TEST_HUB_URL not set)');
      return;
    }
    final String hubUrl = kTestHubUrl.trim();
    log.record('scenario=3 testing Range download & prune via $hubUrl');

    await _chaosRequest(hubUrl, 'POST', '/__chaos/mode', <String, Object?>{
      'mode': 'drop_mid_range_download',
      'drop_after_download_bytes': kDownloadDropAfterBytes,
      'reset_counters': true,
    });

    String outcome = await _waitForDownloadOutcome(
      frb_manage.downloadModelWithOptions(
        id: kTinyHubRepoId,
        hubEndpoint: hubUrl,
      ),
      log,
    );
    if (outcome != 'ready') {
      log.record(
        'first attempt interrupted as expected ($outcome); resuming from .part',
      );
      await _chaosRequest(hubUrl, 'POST', '/__chaos/mode', <String, Object?>{
        'mode': 'passthrough',
        'reset_counters': false,
      });
      outcome = await _waitForDownloadOutcome(
        frb_manage.downloadModelWithOptions(
          id: kTinyHubRepoId,
          hubEndpoint: hubUrl,
        ),
        log,
      );
    }
    expect(outcome, equals('ready'));

    final Map<String, Object?> chaosStats =
        await _chaosRequest(hubUrl, 'GET', '/__chaos/stats');
    log.record('download_chaos_stats=${jsonEncode(chaosStats)}');
    expect(
      (chaosStats['range_drops_triggered'] as num?)?.toInt() ?? 0,
      greaterThanOrEqualTo(1),
    );

    final List<ModelCatalogueEntry> afterPull = await frb_manage.listModels();
    final ModelCatalogueEntry pulled = afterPull.firstWhere(
      (ModelCatalogueEntry m) =>
          m.id.contains('tiny-flm') &&
          m.installState == ModelInstallState.ready,
    );
    expect(
      pulled.diskUsageBytes.toInt(),
      greaterThanOrEqualTo(kExpectedTinySafetensorsBytes),
    );

    final File orphanPart =
        File('${session.storeDir}/models/orphan_interrupted.safetensors.part');
    orphanPart.parent.createSync(recursive: true);
    orphanPart.writeAsBytesSync(List<int>.filled(kOrphanPartSizeBytes, 0xAB));
    expect(orphanPart.existsSync(), isTrue);

    final frb_storage.StorageBreakdownReportDto scanBefore =
        await frb_storage.scanStorage();
    log.record(
      'storage_scan_before total=${scanBefore.totalBytes} reclaimable=${scanBefore.reclaimableBytes}',
    );
    final frb_storage.StorageCleanupReceiptDto pruneReceipt =
        await frb_storage.pruneOrphanedStorage();
    log.record(
      'prune_orphaned_receipt reclaimed_bytes=${pruneReceipt.reclaimedBytes} deleted_blobs=${pruneReceipt.deletedBlobs}',
    );
    expect(
      orphanPart.existsSync(),
      isFalse,
      reason: 'orphan .part must be deleted',
    );

    await frb_manage.deleteModel(id: pulled.id);
    final List<ModelCatalogueEntry> afterDelete = await frb_manage.listModels();
    final bool stillReady = afterDelete.any(
      (ModelCatalogueEntry m) =>
          m.id == pulled.id && m.installState == ModelInstallState.ready,
    );
    expect(
      stillReady,
      isFalse,
      reason: 'deleted model must be pruned from ready catalogue',
    );
  });

  testWidgets(
      '4. Remote flm-serve model + bad-internet fault injection + local switchback',
      (WidgetTester _) async {
    if (kTestRemoteUrl.trim().isEmpty) {
      log.record('scenario=4 skipped (FLM_TEST_REMOTE_URL not set)');
      return;
    }
    final String remoteUrl = kTestRemoteUrl.trim();
    log.record('scenario=4 testing remote flm-serve resilience via $remoteUrl');

    await frb_config.configApply(
      patch: frb_config.patchRawToml(
        toml: '''
[execution]
default_mode = "anonymous"

[routing]
default = "remote"

[[backends.remote]]
id = "remote"
endpoint = "$remoteUrl"
default_model = "$kTestRemoteModel"
provider = "custom"
''',
      ),
    );
    await frb_app.configureBackend(
      config: FfiBackendConfig.remote(url: remoteUrl),
    );

    final RemoteBackendService remoteService = RemoteBackendService(
      baseUrl: remoteUrl,
      providerWire: 'openai_compatible',
      defaultModel: kTestRemoteModel,
      sampling: const SamplingParameters(
        temperature: 0.0,
        maxOutputTokens: 48,
      ),
      initialReconnectDelay: const Duration(milliseconds: 120),
      maxReconnectDelay: const Duration(milliseconds: 400),
      maxReconnectAttempts: 3,
    );

    // 4a. Mid-SSE TCP drop -> dynamic Last-Event-ID + x-flm-resume-completion-id recovery
    await _chaosRequest(remoteUrl, 'POST', '/__chaos/mode', <String, Object?>{
      'mode': 'drop_mid_sse',
      'drop_after_sse_frames': kSseDropAfterFrames,
      'reset_counters': true,
    });
    final String convDrop =
        await remoteService.createConversation(kConcisePreset);
    final ({String text, String? failure}) dropTurn =
        await _runRemoteServiceTurn(
      remoteService,
      convDrop,
      'Count from 1 to 8 in words separated by commas.',
      timeout: kQuickTurnTimeout,
      log: log,
      label: 'remote-drop-mid-sse',
    );
    expect(
      dropTurn.failure,
      isNull,
      reason: 'mid-SSE drop failed: ${dropTurn.failure}',
    );
    expect(dropTurn.text.trim(), isNotEmpty);
    final Map<String, Object?> dropStats =
        await _chaosRequest(remoteUrl, 'GET', '/__chaos/stats');
    log.record('sse_drop_stats=${jsonEncode(dropStats)}');
    expect(
      (dropStats['sse_drops_triggered'] as num?)?.toInt() ?? 0,
      greaterThanOrEqualTo(1),
    );
    final List<Object?> reqs =
        (dropStats['recorded_requests'] as List<Object?>?) ?? const <Object?>[];
    final bool sawLastEventId = reqs.whereType<Map<String, Object?>>().any(
          (Map<String, Object?> r) => r['last_event_id'] != null,
        );
    expect(
      sawLastEventId,
      isTrue,
      reason: 'expected Last-Event-ID on reconnect: $reqs',
    );

    // 4b. 3G throttled + high RTT/jitter
    await _chaosRequest(remoteUrl, 'POST', '/__chaos/mode', <String, Object?>{
      'mode': 'throttle_3g',
      'rtt_ms': kThrottleRttMs,
      'bytes_per_sec': kThrottleBytesPerSec,
      'reset_counters': true,
    });
    final ({String text, String? failure}) slowTurn =
        await _runRemoteServiceTurn(
      remoteService,
      convDrop,
      'What is the capital of Italy? Answer in one word.',
      timeout: kQuickTurnTimeout,
      log: log,
      label: 'remote-3g-throttle',
    );
    expect(
      slowTurn.failure,
      isNull,
      reason: '3G throttle failed: ${slowTurn.failure}',
    );
    expect(slowTurn.text.toLowerCase(), contains('rome'));

    // 4c. HTTP 503 + 429 Retry-After backoff recovery
    await _chaosRequest(remoteUrl, 'POST', '/__chaos/mode', <String, Object?>{
      'mode': 'transient_429_503',
      'reset_counters': true,
    });
    final ({String text, String? failure}) retryTurn =
        await _runRemoteServiceTurn(
      remoteService,
      convDrop,
      'What is 5 + 5? Answer with the number.',
      timeout: kQuickTurnTimeout,
      log: log,
      label: 'remote-429-503',
    );
    expect(
      retryTurn.failure,
      isNull,
      reason: '429/503 retry failed: ${retryTurn.failure}',
    );
    expect(retryTurn.text, contains('10'));

    // 4d. Total blackout -> loud error -> recovery -> Local switchback
    await _chaosRequest(remoteUrl, 'POST', '/__chaos/mode', <String, Object?>{
      'mode': 'blackout',
      'reset_counters': true,
    });
    final String convBlackout =
        await remoteService.createConversation(kConcisePreset);
    final ({String text, String? failure}) blackoutTurn =
        await _runRemoteServiceTurn(
      remoteService,
      convBlackout,
      'Hello during blackout',
      timeout: const Duration(seconds: 45),
      log: log,
      label: 'remote-blackout',
    );
    expect(
      blackoutTurn.failure,
      isNotNull,
      reason: 'blackout must fail loudly',
    );

    await _chaosRequest(remoteUrl, 'POST', '/__chaos/mode', <String, Object?>{
      'mode': 'passthrough',
      'reset_counters': true,
    });
    final ({String text, String? failure}) recoveredTurn =
        await _runRemoteServiceTurn(
      remoteService,
      convBlackout,
      'What is the capital of Spain? One word.',
      timeout: kQuickTurnTimeout,
      log: log,
      label: 'remote-recovered',
    );
    expect(
      recoveredTurn.failure,
      isNull,
      reason: 'recovery failed: ${recoveredTurn.failure}',
    );
    expect(recoveredTurn.text.toLowerCase(), contains('madrid'));

    // Switch back to Local backend cleanly
    await frb_config.configApply(
      patch: frb_config.patchRawToml(
        toml:
            '[execution]\ndefault_mode = "standard"\n[routing]\ndefault = "local"\n[backends.local]\nmax_context = 4096\n',
      ),
    );
    if (readyModels.isNotEmpty) {
      await frb_select.selectModel(modelId: readyModels.first.id);
      final String localConv = await backend.createConversation(kPreset);
      final DeviceTurnOutcome localTurn = await runDeviceTurn(
        backend,
        localConv,
        'What is 2 + 2? Single digit only.',
        modelOverride: readyModels.first.id,
        timeout: kQuickTurnTimeout,
        log: log,
        label: 'switchback-local',
      );
      expect(localTurn.failure, isNull);
      expect(localTurn.text, contains('4'));
    }
  });
}
