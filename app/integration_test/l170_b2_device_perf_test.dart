// L170.B.2 extended on-device quality + performance sweep through the real Rust FFI.
//
// Complements `l170_b1_device_e2e_test.dart` (short acceptance turns) with workloads that expose
// steady-state behaviour on every ready model:
//   * long decode    - ~100-word answer, measures decode tok/s and degenerate repetition,
//   * follow-up turn - same conversation, measures prefix reuse (TTFT must drop) and coherence,
//   * long prompt    - ~700-token fact sheet + retrieval question, measures prefill tok/s and
//                      long-context attention correctness.
//
// Models are taken from the device catalogue at runtime (smallest first). Restrict the sweep with
// `--dart-define=FLM_PERF_MODELS=<id>,<id>`.
//
// Run on a physical device:
//   cd app && flutter test integration_test/l170_b2_device_perf_test.dart -d <device-id>

import 'dart:async';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/services/flm_native_library_io.dart';
import 'package:ferrislm_app/src/core/services/frb_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/startup/store_dir.dart';
import 'package:ferrislm_app/src/rust/api/app.dart' as frb_app;
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/log.dart' as frb_log;
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:ferrislm_app/src/rust/frb_generated.dart';

/// Log prefix so results can be grepped out of device output.
const String kLogTag = '>>> [L170_B2]';

/// Results file written next to the app store so results survive a lost host VM-service link.
const String kResultsFileName = 'l170_b2_results.log';

/// Preset used for every conversation created by this harness.
const String kPreset = 'assistant';

/// Comma-separated model ids to restrict the sweep to (empty = every ready model).
const String kModelFilter = String.fromEnvironment('FLM_PERF_MODELS');

/// Upper bound for a single turn on device (streamed CPU models decode slowly).
const Duration kTurnTimeout = Duration(minutes: 10);

/// Sliding window for degenerate-repetition detection.
const int kNgramWindow = 4;

/// Maximum times any word 4-gram may repeat in a long answer before it counts as degenerate.
const int kMaxNgramRepeats = 3;

/// Minimum completion tokens a long-decode answer must produce to be a meaningful decode sample.
const int kMinLongDecodeTokens = 40;

/// Number of facts in the long-prompt retrieval sheet (~700 prompt tokens).
const int kFactCount = 48;

/// Fact index the retrieval question asks about (deep inside the sheet).
const int kProbeFact = 31;

const String kLongDecodePrompt =
    'In about 100 words, describe the history of Paris from its Roman origins to today.';
const String kLongDecodeExpected = 'paris';
const String kFollowUpPrompt =
    'Now summarize your previous answer in one short sentence.';

/// Codeword for fact `i`; deterministic and tokenizer-friendly.
String factCode(int i) {
  const List<String> words = <String>[
    'amber', 'birch', 'cobalt', 'delta', 'ember', 'fjord', 'garnet',
    'harbor', //
    'indigo', 'juniper', 'krypton', 'lagoon', 'marble', 'nectar', 'onyx',
    'pepper',
  ];
  return '${words[i % words.length]}-${100 + i * 7}';
}

String buildLongPrompt() {
  final StringBuffer sb = StringBuffer()
    ..writeln('Below is a list of warehouse items and their access codes.');
  for (int i = 1; i <= kFactCount; i++) {
    sb.writeln('Item $i: the access code for item $i is ${factCode(i)}.');
  }
  sb.writeln();
  sb.write('Question: what is the access code for item $kProbeFact?');
  return sb.toString();
}

/// Outcome of one streamed turn.
class TurnOutcome {
  TurnOutcome(this.text, this.completed, this.failure, this.elapsedMs);

  final String text;
  final TurnCompleted? completed;
  final String? failure;
  final int elapsedMs;

  /// Wall-clock decode throughput: completion tokens over the post-TTFT wall time.
  ///
  /// The first turn on a model also pays the model switch (teardown + mount + warm-up), which
  /// `ttftMs` does not include, so compare steady-state speed via
  /// [TurnCompleted.tokensPerSecond] (logged as `engine_tok_s`).
  double get decodeTokPerSec {
    final TurnCompleted? c = completed;
    if (c == null || c.completionTokens <= 1) {
      return 0.0;
    }
    final double decodeMs = elapsedMs - c.ttftMs;
    return decodeMs > 0 ? (c.completionTokens - 1) * 1000.0 / decodeMs : 0.0;
  }

  /// Prompt tokens per second of TTFT (includes mount when the model was not resident).
  double get prefillTokPerSec {
    final TurnCompleted? c = completed;
    if (c == null || c.ttftMs <= 0) {
      return 0.0;
    }
    return c.promptTokens * 1000.0 / c.ttftMs;
  }
}

/// Highest repetition count of any word n-gram in [text].
int maxNgramRepeats(String text, int window) {
  final List<String> words = text
      .toLowerCase()
      .split(RegExp(r'\s+'))
      .where((String w) => w.isNotEmpty)
      .toList();
  if (words.length < window) {
    return 0;
  }
  final Map<String, int> counts = <String, int>{};
  int maxSeen = 0;
  for (int i = 0; i <= words.length - window; i++) {
    final String key = words.sublist(i, i + window).join(' ');
    final int next = (counts[key] ?? 0) + 1;
    counts[key] = next;
    if (next > maxSeen) {
      maxSeen = next;
    }
  }
  return maxSeen;
}

String? resultsFilePath;

void record(String line) {
  debugPrint(line);
  final String? path = resultsFilePath;
  if (path != null) {
    File(path).writeAsStringSync('${DateTime.now().toIso8601String()} $line\n',
        mode: FileMode.append, flush: true);
  }
}

Future<TurnOutcome> runTurn(
  FrbBackendService backend,
  String conv,
  String prompt,
  String model,
) async {
  final Stopwatch sw = Stopwatch()..start();
  final StringBuffer buf = StringBuffer();
  final StringBuffer reasoningBuf = StringBuffer();
  TurnCompleted? completed;
  String? failure;
  final Completer<void> done = Completer<void>();
  String? turnId;
  final StreamSubscription<TurnEvent> sub = backend
      .send(
    conv,
    UserInput(
      text: prompt,
      attachments: const [],
      lineComments: const [],
      modelOverride: model,
      inputProvenance: InputProvenance.typed,
    ),
  )
      .listen(
    (TurnEvent e) {
      if (e is TurnStarted) {
        turnId = e.turnId;
      } else if (e is TextDelta) {
        buf.write(e.text);
      } else if (e is ReasoningDelta) {
        reasoningBuf.write(e.text);
      } else if (e is TurnCompleted) {
        completed = e;
      } else if (e is TurnFailed) {
        failure = e.message;
      } else if (e is ToolApprovalRequested) {
        unawaited(backend
            .respondToApproval(e.approvalId, ApprovalDecision.allowConversation)
            .catchError((Object err) {
          failure ??= 'respondToApproval failed: $err';
        }));
      }
    },
    onError: (Object err) {
      failure ??= err.toString();
      if (!done.isCompleted) done.complete();
    },
    onDone: () {
      if (!done.isCompleted) done.complete();
    },
  );
  await done.future.timeout(kTurnTimeout, onTimeout: () async {
    failure ??= 'timeout after ${kTurnTimeout.inSeconds}s';
    final String? turn = turnId;
    if (turn != null) {
      try {
        await backend.stop(turn);
      } on Object catch (err) {
        record('$kLogTag stop after timeout failed turn=$turn error=$err');
      }
    }
    await sub.cancel();
  });
  sw.stop();
  final String visible = buf.toString().trim();
  final String combined =
      visible.isNotEmpty ? visible : reasoningBuf.toString().trim();
  return TurnOutcome(combined, completed, failure, sw.elapsedMilliseconds);
}

void logOutcome(String label, TurnOutcome o) {
  final TurnCompleted? c = o.completed;
  record(
      '$kLogTag $label elapsed=${o.elapsedMs}ms failure=${o.failure?.replaceAll('\n', r'\n')} '
      'prompt_tok=${c?.promptTokens} completion_tok=${c?.completionTokens} '
      'ttft_ms=${c?.ttftMs.toStringAsFixed(1)} '
      'decode_tok_s=${o.decodeTokPerSec.toStringAsFixed(2)} '
      'engine_tok_s=${c?.tokensPerSecond.toStringAsFixed(2)} '
      'prefill_tok_s=${o.prefillTokPerSec.toStringAsFixed(1)} '
      'rss=${c?.peakRssBytes} vram=${c?.peakVramBytes} '
      'max_ngram=${maxNgramRepeats(o.text, kNgramWindow)}');
  record('$kLogTag $label text="${o.text.replaceAll('\n', ' ')}"');
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  const FrbBackendService backend = FrbBackendService();
  late List<ModelCatalogueEntry> models;

  setUpAll(() async {
    if (!RustLib.instance.initialized) {
      await RustLib.init(externalLibrary: resolveNativeFlmFfiExternalLibrary());
    }
    FrbBackendService.initializeDefaultFrbBindings();
    frb_log.logStream().listen((dynamic r) {
      if (r.level == 'TRACE' || r.level == 'DEBUG') {
        return;
      }
      record('$kLogTag RUST ${r.level} ${r.target}: '
          '${r.message.toString().replaceAll('\n', r'\n')}');
    });
    final String storeDir = preparePersistentStoreDir(
        const DefaultPlatformDetector().currentPlatform);
    resultsFilePath = '$storeDir/$kResultsFileName';
    File(resultsFilePath!).writeAsStringSync('');
    record('$kLogTag storeDir=$storeDir filter="$kModelFilter"');
    await frb_app.initApp(
      cfg: AppConfig(
        storeDir: storeDir,
        maxConversations: BigInt.from(50),
        autoTitle: false,
      ),
    );
    final Set<String> filter = kModelFilter
        .split(',')
        .map((String s) => s.trim())
        .where((String s) => s.isNotEmpty)
        .toSet();
    final List<ModelCatalogueEntry> all = await backend.listModels();
    models = all
        .where((ModelCatalogueEntry m) =>
            m.installState == ModelInstallState.ready &&
            (filter.isEmpty || filter.contains(m.id)))
        .toList()
      ..sort((ModelCatalogueEntry a, ModelCatalogueEntry b) =>
          a.diskUsageBytes.compareTo(b.diskUsageBytes));
    for (final ModelCatalogueEntry m in models) {
      record(
          '$kLogTag model id=${m.id} bytes=${m.diskUsageBytes} arch=${m.architecture}');
    }
  });

  testWidgets(
      'long decode, follow-up reuse, and long-prompt retrieval per model',
      (WidgetTester _) async {
    expect(models, isNotEmpty,
        reason: 'no ready local model matches the filter');
    final String longPrompt = buildLongPrompt();
    final String probeCode = factCode(kProbeFact);
    final List<String> problems = <String>[];
    for (final ModelCatalogueEntry entry in models) {
      final String model = entry.id;

      final String conv = await backend.createConversation(kPreset);
      final TurnOutcome longDecode =
          await runTurn(backend, conv, kLongDecodePrompt, model);
      logOutcome('long_decode[$model]', longDecode);
      final TurnOutcome followUp =
          await runTurn(backend, conv, kFollowUpPrompt, model);
      logOutcome('follow_up[$model]', followUp);

      final String retrievalConv = await backend.createConversation(kPreset);
      final TurnOutcome retrieval =
          await runTurn(backend, retrievalConv, longPrompt, model);
      logOutcome('long_prompt[$model]', retrieval);

      record('$kLogTag summary[$model] '
          'decode_tok_s=${longDecode.decodeTokPerSec.toStringAsFixed(2)} '
          'engine_decode_tok_s=${longDecode.completed?.tokensPerSecond.toStringAsFixed(2)} '
          'cold_ttft_ms=${longDecode.completed?.ttftMs.toStringAsFixed(0)} '
          'follow_up_ttft_ms=${followUp.completed?.ttftMs.toStringAsFixed(0)} '
          'long_prompt_tok=${retrieval.completed?.promptTokens} '
          'long_prefill_tok_s=${retrieval.prefillTokPerSec.toStringAsFixed(1)} '
          'retrieval_ok=${retrieval.text.toLowerCase().contains(probeCode)}');

      void check(bool ok, String what) {
        if (!ok) {
          problems.add('$model: $what');
        }
      }

      for (final MapEntry<String, TurnOutcome> t in <String, TurnOutcome>{
        'long_decode': longDecode,
        'follow_up': followUp,
        'long_prompt': retrieval,
      }.entries) {
        check(t.value.failure == null, '${t.key} failed: ${t.value.failure}');
        check(t.value.completed != null, '${t.key} did not complete');
        check(maxNgramRepeats(t.value.text, kNgramWindow) <= kMaxNgramRepeats,
            '${t.key} degenerate repetition');
      }
      check(longDecode.text.toLowerCase().contains(kLongDecodeExpected),
          'long_decode off-topic');
      check(
          (longDecode.completed?.completionTokens ?? 0) >= kMinLongDecodeTokens,
          'long_decode too short (${longDecode.completed?.completionTokens} tokens)');
      check(followUp.text.isNotEmpty, 'follow_up empty');
      check(retrieval.text.toLowerCase().contains(probeCode),
          'long_prompt retrieval wrong (expected $probeCode)');
    }
    for (final String p in problems) {
      record('$kLogTag PROBLEM $p');
    }
    expect(problems, isEmpty, reason: problems.join('\n'));
  });
}
