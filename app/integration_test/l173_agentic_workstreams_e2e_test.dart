// L173 on-device multi-agent workstreams, flm-box internal shell, patch/grep tools,
// multi-file interactive webpage, and subagent delegation verification through the real Rust FFI.
//
// Answers four product questions on real hardware with the models actually installed:
//   1. flm-box & tools  - `[shell].use_internal_shell` defaults to `true` on mobile, the `shell`
//                         tool executes commands inside the `flm-box` virtual shell (`echo`,
//                         redirection, `cat`, `ls`, `grep -n`) without spawning host processes, and
//                         `apply_patch` + `grep` modify and search workspace files on disk.
//   2. Concurrent runs  - 3 conversations submitted concurrently via `Future.wait` (2 multi-step
//                         agentic write+read workstreams + 1 foreground direct query) interleave
//                         and queue cleanly with zero event-stream or trajectory cross-talk; the
//                         foreground query is granted the next local step boundary.
//   3. Full webpage     - the agent builds a 3-file interactive website (`index.html`, `style.css`,
//                         `script.js`) with linked stylesheet and script on disk.
//   4. Subagent spawn   - the agent invokes `spawn_subagent` to delegate a task to a child agent,
//                         tracked through `activitySnapshotJson()` to completion.
//   5. Browse           - the agent writes a page and drives it with `webview_inspect` (open,
//                         click, inspect DOM) and reports the post-click state.
//   6. Python server    - the agent starts `http.server` via the embedded `python` tool on a
//                         loopback port and fetches the served page with `web_fetch`.
//
// Run on a physical device:
//   cd app && flutter test integration_test/l173_agentic_workstreams_e2e_test.dart -d <device-id>

import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

import 'package:ferrislm_app/src/core/services/frb_backend_service.dart';
import 'package:ferrislm_app/src/rust/api/activity_controls.dart'
    as frb_activity;
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

import 'harness/device_checks.dart';
import 'harness/device_session.dart';
import 'harness/device_turn_runner.dart';

/// Log prefix so results can be grepped out of device output.
const String kLogTag = '>>> [L173]';

/// Results file written next to the app store.
const String kResultsFileName = 'l173_results.log';

/// Preset used for every conversation created by this harness.
const String kPreset = 'assistant';

/// Comma-separated model ids to restrict the sweep to (empty = every ready model).
const String kModelFilter = String.fromEnvironment('FLM_PERF_MODELS');

/// Whether to exit the process in `tearDownAll` when launched standalone via `devicectl --console`.
const bool kExitAfterTests = bool.fromEnvironment('FLM_EXIT_AFTER_TESTS');

/// Comma-separated scenario numbers to run (empty = all), e.g. `--dart-define=FLM_L173_ONLY=4`.
const String kOnlyScenarios = String.fromEnvironment('FLM_L173_ONLY');

/// Whether scenario [n] is filtered out by [kOnlyScenarios].
bool skipScenario(int n) =>
    kOnlyScenarios.isNotEmpty && !kOnlyScenarios.split(',').contains('$n');

/// Upper bound for a short conversational turn.
const Duration kQuickTurnTimeout = Duration(minutes: 4);

/// Upper bound for a multi-step tool-using turn on a streamed large model.
const Duration kAgenticTurnTimeout = Duration(minutes: 12);

/// Upper bound for waiting on an asynchronous child subagent turn to complete on device.
const Duration kSubagentWaitTimeout = Duration(minutes: 4);

const String kBoxFileName = 'l173_box.txt';
const String kBoxPayload = 'flm-box-ok-91';
const String kBoxWriteAndCatPrompt =
    'Use the shell tool to run this command: echo $kBoxPayload > $kBoxFileName && cat $kBoxFileName';
const String kBoxLsAndGrepPrompt =
    'Now use the shell tool to run this command: ls && grep -n flm-box $kBoxFileName';

const String kPatchFileName = 'l173_patch.txt';
const String kPatchInitialContent = 'name = ferris\ncolor = red\n';
const String kPatchExpectedLine = 'color = teal';
const String kPatchAndGrepPrompt =
    'Use apply_patch on $kPatchFileName to replace "color = red" with "color = teal", '
    'then use grep to search for "color" in $kPatchFileName and tell me the updated line.';

const String kConcAFileName = 'l173_conc_a.txt';
const String kConcAPayload = 'conc-a-311';
const String kConcAPrompt =
    'Use your tools: create a file named $kConcAFileName containing exactly the text '
    '$kConcAPayload, then read the file back and tell me its exact contents.';

const String kConcBFileName = 'l173_conc_b.txt';
const String kConcBPayload = 'conc-b-512';
const String kConcBPrompt =
    'Use your tools: create a file named $kConcBFileName containing exactly the text '
    '$kConcBPayload, then read the file back and tell me its exact contents.';

const String kConcCPrompt = 'What is the capital of Japan? Answer in one word.';
const String kConcCExpected = 'tokyo';

const String kSiteDir = 'l173_site';
const String kSiteHtml = 'index.html';
const String kSiteCss = 'style.css';
const String kSiteJs = 'script.js';
const String kSiteTitle = 'Ferris Counter';
const String kFullWebpagePrompt =
    'Build a tiny website with your tools. Write $kSiteDir/$kSiteHtml: a complete HTML5 page '
    'whose title and h1 heading are "$kSiteTitle", with a button id="inc" and a span id="count", '
    'linking the stylesheet $kSiteCss and script $kSiteJs. Then write $kSiteDir/$kSiteCss that '
    'makes the h1 orange. Then write $kSiteDir/$kSiteJs that increments the count when the button '
    'is clicked. Reply briefly once all three files exist.';

const List<String> kHtmlMarkers = <String>[
  '<html',
  '<h1',
  '<button',
  '</html>',
];

const String kSubagentCodeWord = 'sub-ok-73';
const String kSubagentPrompt =
    'Use spawn_subagent with role "helper" and task_description '
    '"Reply with the exact code word $kSubagentCodeWord only." '
    'Then tell me the spawned subagent id.';

const String kBrowseDir = 'l173_web';
const String kBrowseHtml = 'index.html';
const String kBrowseTitle = 'Ferris Browser';

/// `backend_kind` a `webview_inspect` result reports when the OS web engine rendered the page.
const String kNativeWebViewBackend = 'native_platform_webview';

/// Matches a `webview_inspect` result whose rendered page text shows the count at `1`.
final RegExp kRenderedCountOne = RegExp(r'"visible_text_summary":"[^"]*\b1\b');
const String kBrowsePrompt =
    'Build a web page and then browse it. First write $kBrowseDir/$kBrowseHtml: a complete '
    'HTML5 page whose title and h1 heading are "$kBrowseTitle", with a button id="inc" and a '
    'span id="count" that shows 0, plus an inline script that increments the count when the '
    'button is clicked. Then use webview_inspect to open $kBrowseDir/$kBrowseHtml, click the '
    '#inc button, inspect the page, and tell me the h1 text and the count shown after the click.';

/// Page seeded for the python server scenario so it does not depend on scenario 5.
const String kServeSeedHtml = '<!DOCTYPE html>\n<html lang="en">\n<head>\n'
    '<meta charset="UTF-8">\n<title>$kServeTitle</title>\n</head>\n<body>\n'
    '<h1>$kServeTitle</h1>\n<p id="token">$kServeToken</p>\n</body>\n</html>\n';
const String kServeDir = 'l173_served';
const String kServeTitle = 'Ferris Served Page';
const String kServeToken = 'served-ok-58';
const int kServePort = 8765;
const String kServePrompt =
    'Use the python tool to start a local web server with Python\'s http.server on port '
    '$kServePort that serves the $kServeDir folder. Then use web_fetch to load '
    'http://127.0.0.1:$kServePort/index.html and tell me the page title and the text of the '
    'element with id "token".';

final DeviceResultsLog log = DeviceResultsLog(kLogTag);

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  const FrbBackendService backend = FrbBackendService();
  late String storeDir;
  late List<ModelCatalogueEntry> ready;

  setUpAll(() async {
    stageExternalDeviceModelsIntoStore();
    final DeviceSession session = await openDeviceSession(
      backend,
      log: log,
      resultsFileName: kResultsFileName,
      modelFilter: expandPerfModelFilter(kModelFilter),
    );
    storeDir = session.storeDir;
    ready = excludeSyntheticFixturesWhenRealPresent(session.ready);
    await logTelemetryAndConfigureFilteredTiers(
      ready: ready,
      rawModelFilter: kModelFilter,
      log: log,
    );
  });

  testWidgets(
      '1: flm-box internal shell, apply_patch, and grep tools work on device',
      (WidgetTester _) async {
    expect(ready, isNotEmpty,
        reason: 'no ready local model installed on device');
    final String model = ready.last.id;
    final List<String> problems = <String>[];

    final frb_config.ConfigOverviewDto cfgSnap =
        await frb_config.configSnapshotDto();
    log.record(
        'shell_config useInternalShell=${cfgSnap.shell.useInternalShell} '
        'compiledWithInternalShell=${cfgSnap.shell.compiledWithInternalShell} '
        'fullShell=${cfgSnap.shell.fullShell}');
    if (Platform.isIOS || Platform.isAndroid) {
      if (!cfgSnap.shell.useInternalShell) {
        problems.add(
            'useInternalShell defaulted to false on mobile (${Platform.operatingSystem})');
      }
    }
    if (!cfgSnap.shell.useInternalShell) {
      await frb_config.configApply(
          patch: frb_config.patchShellUseInternalShell(enabled: true));
    }

    final String boxConv = await backend.createConversation(kPreset);
    final DeviceTurnOutcome boxTurn1 = await runDeviceTurn(
        backend, boxConv, kBoxWriteAndCatPrompt,
        modelOverride: model,
        timeout: kAgenticTurnTimeout,
        log: log,
        label: 'box_write');
    logOutcome(log, 'box_write[$model]', boxTurn1);
    checkAnswered(problems, boxTurn1, 'box_write[$model]');

    final Iterable<ObservedToolCall> shellCalls1 = boxTurn1.succeededToolCalls
        .where((ObservedToolCall c) => c.toolName == 'shell');
    if (shellCalls1.isEmpty) {
      problems.add('box_write[$model] made no successful shell tool call');
    } else {
      final String previews =
          shellCalls1.map((ObservedToolCall c) => c.resultPreview).join(' | ');
      if (previews.contains('failed to spawn shell process')) {
        problems
            .add('box_write[$model] tried to spawn host process: $previews');
      }
      if (!previews.contains(kBoxPayload) &&
          !boxTurn1.text.contains(kBoxPayload)) {
        problems.add(
            'box_write[$model] did not observe $kBoxPayload in shell output or answer');
      }
    }

    final List<File> boxFiles = findStoreFiles(storeDir, kBoxFileName);
    log.record(
        'box_write[$model] files=${boxFiles.map((File f) => f.path).toList()}');
    if (boxFiles.isEmpty) {
      problems.add('$kBoxFileName was not created by flm-box shell');
    } else if (!boxFiles
        .any((File f) => f.readAsStringSync().contains(kBoxPayload))) {
      problems.add('$kBoxFileName does not contain $kBoxPayload');
    }

    final DeviceTurnOutcome boxTurn2 = await runDeviceTurn(
        backend, boxConv, kBoxLsAndGrepPrompt,
        modelOverride: model,
        timeout: kAgenticTurnTimeout,
        log: log,
        label: 'box_grep');
    logOutcome(log, 'box_grep[$model]', boxTurn2);
    checkAnswered(problems, boxTurn2, 'box_grep[$model]');
    final Iterable<ObservedToolCall> shellCalls2 = boxTurn2.succeededToolCalls
        .where((ObservedToolCall c) => c.toolName == 'shell');
    if (shellCalls2.isEmpty) {
      problems.add('box_grep[$model] made no successful shell tool call');
    } else {
      final String previews =
          shellCalls2.map((ObservedToolCall c) => c.resultPreview).join(' | ');
      if (!previews.contains(kBoxPayload) &&
          !boxTurn2.text.contains(kBoxPayload)) {
        problems.add(
            'box_grep[$model] did not report $kBoxPayload from ls && grep -n');
      }
    }

    // Seed kPatchFileName into the workspace directory used by the agent.
    final Set<String> seedDirs = <String>{
      '$storeDir${Platform.pathSeparator}flm_workspace',
      for (final File f in boxFiles) f.parent.path,
    };
    for (final String dirPath in seedDirs) {
      final Directory d = Directory(dirPath);
      if (!d.existsSync()) {
        d.createSync(recursive: true);
      }
      File('$dirPath${Platform.pathSeparator}$kPatchFileName')
          .writeAsStringSync(kPatchInitialContent);
    }

    final String patchConv = await backend.createConversation(kPreset);
    final DeviceTurnOutcome patchTurn = await runDeviceTurn(
        backend, patchConv, kPatchAndGrepPrompt,
        modelOverride: model,
        timeout: kAgenticTurnTimeout,
        log: log,
        label: 'patch_grep');
    logOutcome(log, 'patch_grep[$model]', patchTurn);
    checkAnswered(problems, patchTurn, 'patch_grep[$model]');
    if (patchTurn.succeededToolCalls.isEmpty) {
      problems.add('patch_grep[$model] made no successful tool call');
    }
    final List<File> patchFiles = findStoreFiles(storeDir, kPatchFileName);
    log.record('patch_grep[$model] files='
        '${patchFiles.map((File f) => '${f.path}:${head(f.readAsStringSync())}').toList()}');
    if (patchFiles.isEmpty ||
        !patchFiles.any(
            (File f) => f.readAsStringSync().contains(kPatchExpectedLine))) {
      problems.add('$kPatchFileName was not updated to "$kPatchExpectedLine"');
    }
    if (!patchTurn.text.toLowerCase().contains('teal')) {
      problems.add('patch_grep[$model] answer did not report teal');
    }

    expectNoProblems(log, 'flm_box_and_tools', problems);
  }, skip: skipScenario(1));

  testWidgets(
      '2: concurrent agentic workstreams run without cross-talk or failure',
      (WidgetTester _) async {
    expect(ready, isNotEmpty,
        reason: 'no ready local model installed on device');
    final String model = ready.last.id;
    final List<String> problems = <String>[];

    final String convA = await backend.createConversation(kPreset);
    final String convB = await backend.createConversation(kPreset);
    final String convC = await backend.createConversation(kPreset);

    int peakActiveRuns = 0;
    int peakQueuedRuns = 0;
    bool sampling = true;
    final Future<void> sampler = () async {
      while (sampling) {
        try {
          final SwarmActivitySummary summary =
              await backend.getSwarmActivitySummary();
          if (summary.activeRuns > peakActiveRuns) {
            peakActiveRuns = summary.activeRuns;
          }
          if (summary.queuedRuns > peakQueuedRuns) {
            peakQueuedRuns = summary.queuedRuns;
          }
        } on Object catch (err) {
          log.record('[test3] swarm activity poll warning: $err');
        }
        await Future<void>.delayed(const Duration(milliseconds: 250));
      }
    }();

    // Real usage: the short question is typed into the visible chat while the two agentic
    // workstreams are already generating in background conversations, so the app marks convC
    // foreground (Interactive) and the question arrives mid-step. The step scheduler's fast lane
    // hands it to the runtime, which interleaves it into the running agent generation.
    final Completer<void> agentGenerating = Completer<void>();
    late final List<DeviceTurnOutcome> outcomes;
    try {
      final Future<DeviceTurnOutcome> futA = runDeviceTurn(
          backend, convA, kConcAPrompt,
          modelOverride: model,
          timeout: kAgenticTurnTimeout,
          log: log,
          label: 'concA',
          modelOutputStarted: agentGenerating);
      final Future<DeviceTurnOutcome> futB = runDeviceTurn(
          backend, convB, kConcBPrompt,
          modelOverride: model,
          timeout: kAgenticTurnTimeout,
          log: log,
          label: 'concB');
      await agentGenerating.future
          .timeout(kAgenticTurnTimeout, onTimeout: () {});
      await backend.setForeground(convC);
      log.record('[concC] submitted while concA is generating');
      final Future<DeviceTurnOutcome> futC = runDeviceTurn(
          backend, convC, kConcCPrompt,
          modelOverride: model,
          timeout: kAgenticTurnTimeout,
          log: log,
          label: 'concC');
      outcomes =
          await Future.wait(<Future<DeviceTurnOutcome>>[futA, futB, futC]);
    } finally {
      sampling = false;
      await sampler;
      await backend.setForeground(null);
    }

    final DeviceTurnOutcome outA = outcomes[0];
    final DeviceTurnOutcome outB = outcomes[1];
    final DeviceTurnOutcome outC = outcomes[2];
    logOutcome(log, 'concA[$model]', outA);
    logOutcome(log, 'concB[$model]', outB);
    logOutcome(log, 'concC[$model]', outC);
    log.record(
        'concurrency_swarm peakActiveRuns=$peakActiveRuns peakQueuedRuns=$peakQueuedRuns '
        'queuedA=${outA.queuePositions} queuedB=${outB.queuePositions} queuedC=${outC.queuePositions}');

    checkAnswered(problems, outA, 'concA[$model]');
    checkAnswered(problems, outB, 'concB[$model]');
    checkAnswered(problems, outC, 'concC[$model]');

    final List<File> filesA = findStoreFiles(storeDir, kConcAFileName);
    final List<File> filesB = findStoreFiles(storeDir, kConcBFileName);
    if (filesA.isEmpty ||
        !filesA.any((File f) => f.readAsStringSync().contains(kConcAPayload))) {
      problems.add('$kConcAFileName missing or lacks $kConcAPayload');
    }
    if (filesB.isEmpty ||
        !filesB.any((File f) => f.readAsStringSync().contains(kConcBPayload))) {
      problems.add('$kConcBFileName missing or lacks $kConcBPayload');
    }

    if (!outA.text.contains(kConcAPayload)) {
      problems.add('concA answer missing $kConcAPayload');
    }
    if (outA.text.contains(kConcBPayload)) {
      problems.add('CROSS-TALK: concA stream received concB payload');
    }
    if (!outB.text.contains(kConcBPayload)) {
      problems.add('concB answer missing $kConcBPayload');
    }
    if (outB.text.contains(kConcAPayload)) {
      problems.add('CROSS-TALK: concB stream received concA payload');
    }
    if (!outC.text.toLowerCase().contains(kConcCExpected)) {
      problems.add('concC answer missing $kConcCExpected');
    }
    if (outC.text.contains(kConcAPayload) ||
        outC.text.contains(kConcBPayload)) {
      problems.add('CROSS-TALK: concC stream received agentic payload');
    }

    final TrajectoryPage pageA =
        await backend.loadMessagesPage(convA, limit: 20);
    final TrajectoryPage pageB =
        await backend.loadMessagesPage(convB, limit: 20);
    final String persistedA =
        pageA.messages.map((TrajectoryMessage m) => m.content).join('\n');
    final String persistedB =
        pageB.messages.map((TrajectoryMessage m) => m.content).join('\n');
    if (!persistedA.contains(kConcAPayload) ||
        persistedA.contains(kConcBPayload)) {
      problems.add('persisted trajectory for convA corrupted or cross-talked');
    }
    if (!persistedB.contains(kConcBPayload) ||
        persistedB.contains(kConcAPayload)) {
      problems.add('persisted trajectory for convB corrupted or cross-talked');
    }

    expectNoProblems(log, 'concurrency', problems);
  }, skip: skipScenario(2));

  testWidgets(
      '3: full multi-file interactive webpage (index.html + style.css + script.js)',
      (WidgetTester _) async {
    expect(ready, isNotEmpty,
        reason: 'no ready local model installed on device');
    final String model = ready.last.id;
    final List<String> problems = <String>[];

    final DeviceTurnOutcome o = await runDeviceTurn(
        backend, await backend.createConversation(kPreset), kFullWebpagePrompt,
        modelOverride: model,
        timeout: kAgenticTurnTimeout,
        log: log,
        label: 'webpage3');
    logOutcome(log, 'webpage3[$model]', o);
    checkAnswered(problems, o, 'webpage3[$model]');

    final List<File> htmlFiles =
        findStoreFiles(storeDir, '$kSiteDir/$kSiteHtml');
    final List<File> cssFiles = findStoreFiles(storeDir, '$kSiteDir/$kSiteCss');
    final List<File> jsFiles = findStoreFiles(storeDir, '$kSiteDir/$kSiteJs');
    log.record(
        'webpage3[$model] html=${htmlFiles.map((File f) => f.path).toList()} '
        'css=${cssFiles.map((File f) => f.path).toList()} '
        'js=${jsFiles.map((File f) => f.path).toList()}');

    if (htmlFiles.isEmpty) {
      problems.add('$kSiteDir/$kSiteHtml was not written');
    } else {
      final String html = htmlFiles.first.readAsStringSync();
      log.record(
          'webpage3[$model] html_bytes=${html.length} html="${head(html)}"');
      final String lower = html.toLowerCase();
      for (final String marker in kHtmlMarkers) {
        if (!lower.contains(marker)) {
          problems.add('$kSiteHtml lacks $marker');
        }
      }
      if (!lower.contains(kSiteTitle.toLowerCase())) {
        problems.add('$kSiteHtml lacks "$kSiteTitle"');
      }
      if (!lower.contains(kSiteCss)) {
        problems.add('$kSiteHtml does not link $kSiteCss');
      }
      if (!lower.contains(kSiteJs)) {
        problems.add('$kSiteHtml does not link $kSiteJs');
      }
    }

    if (cssFiles.isEmpty) {
      problems.add('$kSiteDir/$kSiteCss was not written');
    } else {
      final String css = cssFiles.first.readAsStringSync();
      log.record('webpage3[$model] css_bytes=${css.length} css="${head(css)}"');
      if (!css.toLowerCase().contains('h1')) {
        problems.add('$kSiteCss does not style h1');
      }
    }

    if (jsFiles.isEmpty) {
      problems.add('$kSiteDir/$kSiteJs was not written');
    } else {
      final String js = jsFiles.first.readAsStringSync();
      log.record('webpage3[$model] js_bytes=${js.length} js="${head(js)}"');
      final String lower = js.toLowerCase();
      if (!lower.contains('count') && !lower.contains('inc')) {
        problems.add('$kSiteJs does not reference #inc or #count');
      }
    }

    expectNoProblems(log, 'webpage3', problems);
  }, skip: skipScenario(3));

  testWidgets('4: spawn_subagent delegates work to a child agent and completes',
      (WidgetTester _) async {
    expect(ready, isNotEmpty,
        reason: 'no ready local model installed on device');
    final String model = ready.last.id;
    final List<String> problems = <String>[];

    await frb_activity.cancelAllSubagents();

    final String conv = await backend.createConversation(kPreset);
    final DeviceTurnOutcome o = await runDeviceTurn(
        backend, conv, kSubagentPrompt,
        modelOverride: model,
        timeout: kAgenticTurnTimeout,
        log: log,
        label: 'subagent');
    logOutcome(log, 'subagent[$model]', o);
    checkAnswered(problems, o, 'subagent[$model]');

    final Iterable<ObservedToolCall> subCalls = o.succeededToolCalls
        .where((ObservedToolCall c) => c.toolName == 'spawn_subagent');
    if (subCalls.isEmpty) {
      problems.add('subagent[$model] did not call spawn_subagent successfully');
    }

    // The parent's answer and the tool result both echo the task text, so only the child's own
    // lifecycle state proves it ran: its run must reach `completed`.
    final RegExp idPattern = RegExp(r'"subagent_id":"(sub_[0-9a-f]+)"');
    final String? spawnedId = subCalls
        .map((ObservedToolCall c) => idPattern.firstMatch(c.resultPreview)?[1])
        .whereType<String>()
        .firstOrNull;
    log.record('subagent[$model] spawned_id=$spawnedId');
    if (spawnedId == null) {
      problems.add('spawn_subagent result carries no subagent_id');
    }
    String childState = '';
    String childTail = '';
    String lastSnapshotJson = '';
    final Stopwatch pollSw = Stopwatch()..start();
    while (spawnedId != null && pollSw.elapsed < kSubagentWaitTimeout) {
      lastSnapshotJson = await frb_activity.activitySnapshotJson();
      final Object? decoded = jsonDecode(lastSnapshotJson);
      final Object? subs =
          decoded is Map<String, Object?> ? decoded['subagents'] : null;
      if (subs is List<Object?>) {
        for (final Object? entry in subs) {
          if (entry is Map<String, Object?> && entry['run_id'] == spawnedId) {
            childState = (entry['state'] ?? '').toString().toLowerCase();
            childTail = (entry['latest_tail'] ?? '').toString();
          }
        }
      }
      if (childState.isNotEmpty && childState != 'running') {
        break;
      }
      await Future<void>.delayed(const Duration(seconds: 2));
    }
    log.record('subagent[$model] child_state=$childState '
        'waited_ms=${pollSw.elapsedMilliseconds} tail="${head(childTail)}"');
    log.record('subagent[$model] activity_snapshot=${head(lastSnapshotJson)}');
    if (childState != 'completed') {
      problems.add('spawned subagent ended in state "$childState" after '
          '${pollSw.elapsed.inSeconds}s, expected "completed"');
    }

    await frb_activity.cancelAllSubagents();
    expectNoProblems(log, 'subagent', problems);
  }, skip: skipScenario(4));

  testWidgets('5: agent writes a web page and browses it with webview_inspect',
      (WidgetTester _) async {
    expect(ready, isNotEmpty,
        reason: 'no ready local model installed on device');
    final String model = ready.last.id;
    final List<String> problems = <String>[];

    final DeviceTurnOutcome o = await runDeviceTurn(
        backend, await backend.createConversation(kPreset), kBrowsePrompt,
        modelOverride: model,
        timeout: kAgenticTurnTimeout,
        log: log,
        label: 'browse');
    logOutcome(log, 'browse[$model]', o);
    checkAnswered(problems, o, 'browse[$model]');
    logToolCalls(log, 'browse[$model]', o);

    final List<File> htmlFiles =
        findStoreFiles(storeDir, '$kBrowseDir/$kBrowseHtml');
    if (htmlFiles.isEmpty) {
      problems.add('$kBrowseDir/$kBrowseHtml was not written');
    } else {
      final String html = htmlFiles.first.readAsStringSync();
      log.record(
          'browse[$model] html_bytes=${html.length} html="${head(html)}"');
      final String lower = html.toLowerCase();
      for (final String marker in <String>['<h1', 'id="inc"', 'id="count"']) {
        if (!lower.contains(marker)) {
          problems.add('$kBrowseHtml lacks $marker');
        }
      }
    }

    final List<ObservedToolCall> webviewCalls = o.toolCalls
        .where((ObservedToolCall c) => c.toolName == 'webview_inspect')
        .toList();
    if (!webviewCalls.any((ObservedToolCall c) => c.succeeded == true)) {
      problems.add('browse[$model] made no successful webview_inspect call '
          '(${webviewCalls.length} attempted)');
    }
    final bool clicked = webviewCalls.any((ObservedToolCall c) =>
        c.succeeded == true && c.argumentsJson.contains('"click"'));
    if (!clicked) {
      problems.add('browse[$model] never clicked #inc via webview_inspect');
    }
    // The page's own script has to really run: a tool result must show the incremented count in
    // the rendered text, so the model saying "1" is not enough.
    final bool pageShowsOne = webviewCalls.any((ObservedToolCall c) =>
        c.succeeded == true && kRenderedCountOne.hasMatch(c.resultPreview));
    if (!pageShowsOne) {
      problems.add('browse[$model] no webview_inspect result shows the count '
          'at 1 after the click (the page script did not run)');
    }
    if (Platform.isIOS || Platform.isMacOS || Platform.isAndroid) {
      final int wrongBackend = webviewCalls
          .where((ObservedToolCall c) =>
              c.succeeded == true &&
              c.resultPreview.contains('"backend_kind"') &&
              !c.resultPreview
                  .contains('"backend_kind":"$kNativeWebViewBackend"'))
          .length;
      if (wrongBackend > 0) {
        problems.add('browse[$model] $wrongBackend webview_inspect result(s) '
            'were not rendered by $kNativeWebViewBackend');
      }
    }
    if (!o.text.toLowerCase().contains(kBrowseTitle.toLowerCase())) {
      problems
          .add('browse[$model] answer does not report the h1 "$kBrowseTitle"');
    }
    if (!RegExp(r'\b1\b').hasMatch(o.text)) {
      problems
          .add('browse[$model] answer does not report count 1 after the click');
    }

    expectNoProblems(log, 'browse', problems);
  }, skip: skipScenario(5));

  testWidgets(
      '6: agent serves a page with python http.server and fetches it over loopback',
      (WidgetTester _) async {
    expect(ready, isNotEmpty,
        reason: 'no ready local model installed on device');
    final String model = ready.last.id;
    final List<String> problems = <String>[];

    final Directory seedDir = Directory(
        '$storeDir${Platform.pathSeparator}flm_workspace${Platform.pathSeparator}$kServeDir');
    seedDir.createSync(recursive: true);
    File('${seedDir.path}${Platform.pathSeparator}index.html')
        .writeAsStringSync(kServeSeedHtml);

    final DeviceTurnOutcome o = await runDeviceTurn(
        backend, await backend.createConversation(kPreset), kServePrompt,
        modelOverride: model,
        timeout: kAgenticTurnTimeout,
        log: log,
        label: 'pyserve');
    logOutcome(log, 'pyserve[$model]', o);
    checkAnswered(problems, o, 'pyserve[$model]');
    logToolCalls(log, 'pyserve[$model]', o);

    final bool startedServer = o.toolCalls.any((ObservedToolCall c) =>
        c.toolName == 'python' &&
        c.succeeded == true &&
        c.argumentsJson.contains('http.server'));
    if (!startedServer) {
      problems
          .add('pyserve[$model] did not start http.server via the python tool');
    }
    final bool fetched = o.toolCalls.any((ObservedToolCall c) =>
        c.succeeded == true &&
        c.argumentsJson.contains('127.0.0.1:$kServePort') &&
        c.resultPreview.contains(kServeToken));
    if (!fetched) {
      problems.add('pyserve[$model] no tool call fetched $kServeToken from '
          'http://127.0.0.1:$kServePort');
    }
    final String lower = o.text.toLowerCase();
    if (!lower.contains(kServeTitle.toLowerCase())) {
      problems.add(
          'pyserve[$model] answer does not report the title "$kServeTitle"');
    }
    if (!lower.contains(kServeToken)) {
      problems.add(
          'pyserve[$model] answer does not report the token "$kServeToken"');
    }

    expectNoProblems(log, 'pyserve', problems);
  }, skip: skipScenario(6));

  tearDownAll(() {
    log.record('L173_SUITE_COMPLETE');
    if (kExitAfterTests) {
      exit(0);
    }
  });
}
