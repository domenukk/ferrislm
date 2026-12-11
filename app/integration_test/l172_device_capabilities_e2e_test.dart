// L172 on-device capability verification through the real Rust FFI.
//
// Answers four product questions on real hardware with the models actually installed:
//   1. Auto routing      - a trivial prompt in a new conversation is answered by the smallest ready
//                          model, an agentic prompt escalates to a larger one, a follow-up in that
//                          escalated conversation stays on it, and a trivial prompt in a new
//                          conversation returns to the small model; the reported model is the one
//                          that actually ran.
//   2. Multi-turn memory - facts stated in turn 1 are recalled in turns 2 and 3 of the same
//                          conversation, on every ready model.
//   3. Agentic tools     - a write + read-back tool chain leaves the exact payload on disk and the
//                          answer quotes it.
//   4. Webpage build     - the agent writes a linked `index.html` + `style.css` site into the
//                          workspace.
//
// Models come from the device catalogue at runtime (smallest first); nothing is hardcoded.
// Every scenario runs to completion and collects its problems before asserting, so one failing
// check still leaves the full diagnostic trail in `l172_results.log`.
//
// Run on a physical device:
//   cd app && flutter test integration_test/l172_device_capabilities_e2e_test.dart -d <device-id>

import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

import 'package:ferrislm_app/src/core/services/frb_backend_service.dart';
import 'package:ferrislm_app/src/rust/api/app.dart' as frb_app;
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

import 'harness/device_checks.dart';
import 'harness/device_session.dart';
import 'harness/device_turn_runner.dart';

/// Log prefix so results can be grepped out of device output.
const String kLogTag = '>>> [L172]';

/// Results file written next to the app store.
const String kResultsFileName = 'l172_results.log';

/// Ensures fresh conversations return to the smallest tier even when the escalated model fits in
/// unified / Virtio-GPU Venus memory, while `serves_untriaged_turn_on_active_model` keeps
/// in-conversation follow-ups warm on the escalated model.
const String kSizeRoutingConfigToml =
    '[model_tiers]\nreuse_resident_model = false\n';

/// Durable trajectory database filename under `storeDir`.
const String kTrajectoryDbFileName = 'trajectories.redb';

/// Persistent GPU pipeline cache relative directory under `storeDir`.
const String kGpuPipelineCacheSubpath = '.cache/gpu-compute';

/// Page limit when verifying persisted trajectory messages from `trajectories.redb`.
const int kPersistedTrajectoryPageLimit = 20;

/// Preset used for every conversation created by this harness.
const String kPreset = 'assistant';

/// Selector that lets the tier router pick the model.
const String kAutoSelector = 'auto';

/// Comma-separated model ids to restrict the sweep to (empty = every ready model).
const String kModelFilter = String.fromEnvironment('FLM_PERF_MODELS');

/// Whether to exit the process in `tearDownAll` when launched standalone via `devicectl --console`.
const bool kExitAfterTests = bool.fromEnvironment('FLM_EXIT_AFTER_TESTS');

/// Upper bound for a short conversational turn.
const Duration kQuickTurnTimeout = Duration(minutes: 4);

/// Upper bound for a multi-step tool-using turn on a streamed large model.
const Duration kAgenticTurnTimeout = Duration(minutes: 12);

const String kTrivialPrompt = 'What is the capital of France?';
const String kTrivialExpected = 'paris';

const String kRouteProbeFileName = 'l172_route_probe.txt';
const String kRouteProbePayload = 'route-ok-7';
const String kRoutingAgenticPrompt =
    'Use your tools: create a file named $kRouteProbeFileName containing exactly the text '
    '$kRouteProbePayload, then read the file back and tell me its exact contents.';
const String kRoutingFollowUpPrompt =
    'Thanks. What was the name of the file you just created? Answer with the file name only.';

const String kMemoryIntroPrompt =
    'Please remember two facts about me: my name is Ferris and my favorite color is teal. '
    'Acknowledge in one short sentence.';
const String kMemoryColorPrompt =
    'What is my favorite color? Answer in one word.';
const String kMemoryColorExpected = 'teal';
const String kMemoryNamePrompt = 'And what is my name? Answer in one word.';
const String kMemoryNameExpected = 'ferris';

const String kProbeFileName = 'l172_probe.txt';
const String kProbePayload = 'ferris-ok-42';
const String kAgenticPrompt =
    'Use your tools: create a file named $kProbeFileName containing exactly the text '
    '$kProbePayload, then read the file back and tell me its exact contents.';

const String kSiteDir = 'l172_site';
const String kSiteHtml = 'index.html';
const String kSiteCss = 'style.css';
const String kSiteTitle = 'Ferris Weather';
const String kWebpagePrompt =
    'Build a tiny website with your tools. Write $kSiteDir/$kSiteHtml: a complete HTML5 page '
    'whose title and h1 heading are "$kSiteTitle", with a button, linking the stylesheet '
    '$kSiteCss. Then write $kSiteDir/$kSiteCss that makes the h1 orange. Reply briefly once both '
    'files exist.';

/// Structural markers a complete HTML page must contain (lower-case).
const List<String> kHtmlMarkers = <String>[
  '<html',
  '<h1',
  '<button',
  '</html>'
];

/// Selector the stylesheet must style (lower-case).
const String kCssHeadingSelector = 'h1';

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
    await frb_config.configApply(
      patch: frb_config.patchRawToml(toml: kSizeRoutingConfigToml),
    );
    await logTelemetryAndConfigureFilteredTiers(
      ready: ready,
      rawModelFilter: kModelFilter,
      log: log,
    );
  });

  testWidgets('1: Auto routing picks the model size per turn',
      (WidgetTester _) async {
    expect(ready, isNotEmpty,
        reason: 'no ready local model installed on device');
    final String smallest = ready.first.id;
    final List<String> problems = <String>[];

    final DeviceTurnOutcome trivial = await runDeviceTurn(
        backend, await backend.createConversation(kPreset), kTrivialPrompt,
        modelOverride: kAutoSelector, timeout: kQuickTurnTimeout, log: log);
    logOutcome(log, 'route_trivial', trivial);
    checkAnswered(problems, trivial, 'route_trivial');
    if (!trivial.text.toLowerCase().contains(kTrivialExpected)) {
      problems.add('route_trivial wrong answer');
    }
    if (ready.length < 2) {
      expect(problems, isEmpty, reason: problems.join('\n'));
      markTestSkipped('size routing needs >= 2 ready local models');
      return;
    }
    if (!sameModel(trivial.modelId, smallest)) {
      problems.add('trivial prompt ran on "${trivial.modelId}", '
          'expected the smallest ready model "$smallest"');
    }

    final String agenticConv = await backend.createConversation(kPreset);
    final DeviceTurnOutcome agentic = await runDeviceTurn(
        backend, agenticConv, kRoutingAgenticPrompt,
        modelOverride: kAutoSelector, timeout: kAgenticTurnTimeout, log: log);
    logOutcome(log, 'route_agentic', agentic);
    checkAnswered(problems, agentic, 'route_agentic');
    if (sameModel(agentic.modelId, smallest)) {
      problems.add('agentic prompt stayed on the smallest model "$smallest"');
    }

    // A follow-up in the escalated conversation keeps that model (warm KV prefix, no swap back
    // and forth mid-conversation) and answers from the conversation's own context.
    final DeviceTurnOutcome followUp = await runDeviceTurn(
        backend, agenticConv, kRoutingFollowUpPrompt,
        modelOverride: kAutoSelector, timeout: kAgenticTurnTimeout, log: log);
    logOutcome(log, 'route_follow_up', followUp);
    checkAnswered(problems, followUp, 'route_follow_up');
    if (!sameModel(followUp.modelId, agentic.modelId)) {
      problems.add('follow-up in the escalated conversation ran on '
          '"${followUp.modelId}", expected to stay on "${agentic.modelId}"');
    }
    if (!followUp.text.contains(kRouteProbeFileName)) {
      problems.add('route_follow_up did not recall $kRouteProbeFileName');
    }

    final DeviceTurnOutcome trivialAgain = await runDeviceTurn(
        backend, await backend.createConversation(kPreset), kTrivialPrompt,
        modelOverride: kAutoSelector, timeout: kQuickTurnTimeout, log: log);
    logOutcome(log, 'route_trivial_after_escalation', trivialAgain);
    checkAnswered(problems, trivialAgain, 'route_trivial_after_escalation');
    if (!trivialAgain.text.toLowerCase().contains(kTrivialExpected)) {
      problems.add('route_trivial_after_escalation wrong answer');
    }
    if (!sameModel(trivialAgain.modelId, smallest)) {
      problems.add('trivial prompt after an escalation ran on '
          '"${trivialAgain.modelId}", expected "$smallest"');
    }

    expectNoProblems(log, 'routing', problems);
  });

  testWidgets('2: multi-turn memory on every ready model',
      (WidgetTester _) async {
    expect(ready, isNotEmpty,
        reason: 'no ready local model installed on device');
    final List<String> problems = <String>[];
    for (final ModelCatalogueEntry entry in ready) {
      final String model = entry.id;
      final String conv = await backend.createConversation(kPreset);
      final DeviceTurnOutcome intro = await runDeviceTurn(
          backend, conv, kMemoryIntroPrompt,
          modelOverride: model, timeout: kQuickTurnTimeout, log: log);
      logOutcome(log, 'memory_intro[$model]', intro);
      final DeviceTurnOutcome color = await runDeviceTurn(
          backend, conv, kMemoryColorPrompt,
          modelOverride: model, timeout: kQuickTurnTimeout, log: log);
      logOutcome(log, 'memory_color[$model]', color);
      final DeviceTurnOutcome name = await runDeviceTurn(
          backend, conv, kMemoryNamePrompt,
          modelOverride: model, timeout: kQuickTurnTimeout, log: log);
      logOutcome(log, 'memory_name[$model]', name);

      checkAnswered(problems, intro, 'memory_intro[$model]');
      checkAnswered(problems, color, 'memory_color[$model]');
      checkAnswered(problems, name, 'memory_name[$model]');
      if (!color.text.toLowerCase().contains(kMemoryColorExpected)) {
        problems.add('$model forgot the favorite color');
      }
      if (!name.text.toLowerCase().contains(kMemoryNameExpected)) {
        problems.add('$model forgot the name');
      }
      log.record('memory_summary[$model] '
          'ttft_ms=${intro.completed?.ttftMs.toStringAsFixed(0)}/'
          '${color.completed?.ttftMs.toStringAsFixed(0)}/'
          '${name.completed?.ttftMs.toStringAsFixed(0)} '
          'prompt_tok=${intro.completed?.promptTokens}/'
          '${color.completed?.promptTokens}/${name.completed?.promptTokens}');

      final TrajectoryPage persistedPage = await backend.loadMessagesPage(
        conv,
        limit: kPersistedTrajectoryPageLimit,
      );
      final String persistedText = persistedPage.messages
          .map((TrajectoryMessage m) => m.content)
          .join('\n')
          .toLowerCase();
      if (!persistedText.contains(kMemoryColorExpected) ||
          !persistedText.contains(kMemoryNameExpected)) {
        problems
            .add('$model persisted trajectory missing recalled memory facts');
      }
    }
    await frb_app.flushGpuCaches();
    final File redbFile =
        File('$storeDir${Platform.pathSeparator}$kTrajectoryDbFileName');
    final int redbBytes = redbFile.existsSync() ? redbFile.lengthSync() : 0;
    final Directory gpuCacheDir = Directory('$storeDir${Platform.pathSeparator}'
        '${kGpuPipelineCacheSubpath.replaceAll('/', Platform.pathSeparator)}');
    final int gpuCacheFiles = gpuCacheDir.existsSync()
        ? gpuCacheDir
            .listSync(recursive: true, followLinks: false)
            .whereType<File>()
            .length
        : 0;
    log.record(
        'persistence redb_bytes=$redbBytes gpu_cache_files=$gpuCacheFiles');
    if (redbBytes <= 0) {
      problems.add('$kTrajectoryDbFileName missing or empty in $storeDir');
    }
    expectNoProblems(log, 'memory', problems);
  });

  testWidgets('3: agentic write + read-back leaves the exact payload on disk',
      (WidgetTester _) async {
    expect(ready, isNotEmpty,
        reason: 'no ready local model installed on device');
    final String model = ready.last.id;
    final List<String> problems = <String>[];
    final DeviceTurnOutcome o = await runDeviceTurn(
        backend, await backend.createConversation(kPreset), kAgenticPrompt,
        modelOverride: model, timeout: kAgenticTurnTimeout, log: log);
    logOutcome(log, 'agentic[$model]', o);
    checkAnswered(problems, o, 'agentic[$model]');
    if (o.succeededToolCalls.isEmpty) {
      problems.add('agentic[$model] made no successful tool call');
    }
    final List<File> probes = findStoreFiles(storeDir, kProbeFileName);
    log.record('agentic[$model] probe_files='
        '${probes.map((File f) => f.path).toList()}');
    if (probes.isEmpty) {
      problems.add('$kProbeFileName was not written under the app store');
    } else if (!probes
        .any((File f) => f.readAsStringSync().contains(kProbePayload))) {
      problems.add('$kProbeFileName does not contain $kProbePayload');
    }
    if (!o.text.contains(kProbePayload)) {
      problems.add('agentic[$model] answer does not quote $kProbePayload');
    }
    expectNoProblems(log, 'agentic', problems);
  });

  testWidgets('4: agent builds a linked index.html + style.css site',
      (WidgetTester _) async {
    expect(ready, isNotEmpty,
        reason: 'no ready local model installed on device');
    final String model = ready.last.id;
    final List<String> problems = <String>[];
    final DeviceTurnOutcome o = await runDeviceTurn(
        backend, await backend.createConversation(kPreset), kWebpagePrompt,
        modelOverride: model, timeout: kAgenticTurnTimeout, log: log);
    logOutcome(log, 'webpage[$model]', o);
    checkAnswered(problems, o, 'webpage[$model]');

    final List<File> htmlFiles =
        findStoreFiles(storeDir, '$kSiteDir/$kSiteHtml');
    final List<File> cssFiles = findStoreFiles(storeDir, '$kSiteDir/$kSiteCss');
    log.record(
        'webpage[$model] html=${htmlFiles.map((File f) => f.path).toList()} '
        'css=${cssFiles.map((File f) => f.path).toList()}');
    if (htmlFiles.isEmpty) {
      problems.add('$kSiteDir/$kSiteHtml was not written under the app store');
    } else {
      final String html = htmlFiles.first.readAsStringSync();
      log.record(
          'webpage[$model] html_bytes=${html.length} html="${head(html)}"');
      final String lower = html.toLowerCase();
      for (final String marker in kHtmlMarkers) {
        if (!lower.contains(marker)) {
          problems.add('$kSiteHtml lacks $marker');
        }
      }
      if (!lower.contains(kSiteTitle.toLowerCase())) {
        problems.add('$kSiteHtml lacks the "$kSiteTitle" heading/title');
      }
      if (!lower.contains(kSiteCss)) {
        problems.add('$kSiteHtml does not link $kSiteCss');
      }
    }
    if (cssFiles.isEmpty) {
      problems.add('$kSiteDir/$kSiteCss was not written under the app store');
    } else {
      final String css = cssFiles.first.readAsStringSync();
      log.record('webpage[$model] css_bytes=${css.length} css="${head(css)}"');
      if (!css.toLowerCase().contains(kCssHeadingSelector)) {
        problems.add('$kSiteCss does not style $kCssHeadingSelector');
      }
    }
    expectNoProblems(log, 'webpage', problems);
  });

  tearDownAll(() {
    log.record('L172_SUITE_COMPLETE');
    if (kExitAfterTests) {
      exit(0);
    }
  });
}
