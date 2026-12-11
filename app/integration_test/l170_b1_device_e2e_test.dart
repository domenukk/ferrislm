// L170.B.1 on-device end-to-end verification through the real Rust FFI.
//
// Drives the same `FrbBackendService` the app uses, against the app's persistent store and the
// models actually installed on the device. Models are selected from the catalogue at runtime
// (smallest ready model first); nothing is hardcoded to a specific checkpoint.
//
// Run on a physical device:
//   cd app && flutter test integration_test/l170_b1_device_e2e_test.dart -d <device-id>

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
import 'package:ferrislm_app/src/rust/api/catalogue.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/log.dart' as frb_log;
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:ferrislm_app/src/rust/frb_generated.dart';

/// Log prefix so results can be grepped out of device output.
const String kLogTag = '>>> [L170_B1]';

/// Preset used for every conversation created by this harness.
const String kPreset = 'assistant';

/// Selector that lets the tier router pick the model.
const String kAutoSelector = 'auto';

/// Context window used by the acceptance criterion (`< 5%` of `8192`).
const int kContextWindowTokens = 8192;

/// Maximum share of the context window a fresh single-question turn may occupy.
const double kMaxFreshContextShare = 0.05;

/// Sliding window for degenerate-repetition detection.
const int kNgramWindow = 4;

/// Maximum times any word n-gram may repeat before output counts as degenerate.
const int kMaxNgramRepeats = 3;

/// Upper bound for a single turn on device.
const Duration kTurnTimeout = Duration(minutes: 6);

/// Upper bound for an on-device Hub model download via `flm-get`.
const Duration kDownloadTimeout = Duration(minutes: 90);

const String kFactPrompt = 'What is the capital of France?';
const String kFactExpected = 'paris';
const String kAgenticPrompt =
    'Use your tools: create a file named l170_probe.txt containing the word ok, '
    'then read it back and tell me its contents.';

/// Outcome of one streamed turn.
class TurnOutcome {
  TurnOutcome(this.text, this.completed, this.failure, this.elapsedMs);

  final String text;
  final TurnCompleted? completed;
  final String? failure;
  final int elapsedMs;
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

Future<TurnOutcome> runTurn(
  FrbBackendService backend,
  String conv,
  String prompt,
  String? modelOverride,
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
      modelOverride: modelOverride,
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
        // Act as the user tapping "Allow for this conversation" so agentic turns are not
        // parked forever on a permission prompt nobody can answer in a headless run.
        record('$kLogTag approval tool=${e.toolName} id=${e.approvalId}');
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
    // Stop the still-running backend turn so it cannot hold the engine and starve the next test.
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

/// Results file written next to the app store so results survive a lost host VM-service link.
const String kResultsFileName = 'l170_b1_results.log';

/// Absolute results file path, set once the store directory is resolved.
String? resultsFilePath;

void record(String line) {
  debugPrint(line);
  final String? path = resultsFilePath;
  if (path != null) {
    File(path).writeAsStringSync('${DateTime.now().toIso8601String()} $line\n',
        mode: FileMode.append, flush: true);
  }
}

void logOutcome(String label, TurnOutcome o) {
  final TurnCompleted? c = o.completed;
  record(
      '$kLogTag $label elapsed=${o.elapsedMs}ms failure=${o.failure?.replaceAll('\n', r'\n')} '
      'model=${c?.modelId} prompt_tok=${c?.promptTokens} completion_tok=${c?.completionTokens} '
      'tok_s=${c?.tokensPerSecond.toStringAsFixed(2)} ttft_ms=${c?.ttftMs.toStringAsFixed(1)} '
      'tools=${c?.toolCallsCount} rss=${c?.peakRssBytes} vram=${c?.peakVramBytes} '
      'max_ngram=${maxNgramRepeats(o.text, kNgramWindow)}');
  record('$kLogTag $label text="${o.text.replaceAll('\n', ' ')}"');
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  const FrbBackendService backend = FrbBackendService();
  late List<ModelCatalogueEntry> ready;
  final Map<String, double> measuredTokPerSec = <String, double>{};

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
    final Directory storeDirectory = Directory(storeDir);
    if (storeDirectory.existsSync()) {
      for (final FileSystemEntity entity
          in storeDirectory.listSync(followLinks: false)) {
        final Iterable<String> nonEmptySegments =
            entity.uri.pathSegments.where((String s) => s.isNotEmpty);
        if (nonEmptySegments.isEmpty) {
          continue;
        }
        final String name = nonEmptySegments.last;
        if (name == 'models' || name == '.cache') {
          continue;
        }
        try {
          entity.deleteSync(recursive: true);
        } catch (err) {
          debugPrint('$kLogTag cleanup note for $name: $err');
        }
      }
    }
    resultsFilePath = '$storeDir/$kResultsFileName';
    File(resultsFilePath!).writeAsStringSync('');
    record('$kLogTag storeDir=$storeDir');
    await frb_app.initApp(
      cfg: AppConfig(
        storeDir: storeDir,
        maxConversations: BigInt.from(50),
        autoTitle: false,
      ),
    );
    final List<ModelCatalogueEntry> all = await backend.listModels();
    for (final ModelCatalogueEntry m in all) {
      if (m.localPath != null ||
          m.installState != ModelInstallState.notInstalled) {
        record('$kLogTag catalogue id=${m.id} state=${m.installState} '
            'status="${m.statusMessage}" path=${m.localPath} bytes=${m.diskUsageBytes}');
      }
    }
    ready = all
        .where((ModelCatalogueEntry m) =>
            m.installState == ModelInstallState.ready)
        .toList()
      ..sort((ModelCatalogueEntry a, ModelCatalogueEntry b) =>
          a.diskUsageBytes.compareTo(b.diskUsageBytes));
    for (final ModelCatalogueEntry m in ready) {
      record('$kLogTag ready model id=${m.id} bytes=${m.diskUsageBytes} '
          'size=${m.sizeTag} arch=${m.architecture}');
    }
  });

  testWidgets('0: flm-get Hub search and on-device model download in b7To10',
      (WidgetTester _) async {
    final List<HubModelSummaryDto> hubModels =
        await backend.searchHubModelsOnBackend(
      const HubSearchRequestDto(
        sizeBucket: ModelSizeBucketDto.b7To10,
        sort: HubSortOrderDto.trending,
        limit: 20,
        compatibleOnly: true,
        includePinned: true,
      ),
    );
    record('$kLogTag hub_search[b7To10] count=${hubModels.length}');
    expect(hubModels, isNotEmpty,
        reason: 'flm-get Hub search for 7B-10B bucket must return candidates');
    for (final HubModelSummaryDto item in hubModels.take(8)) {
      record('$kLogTag hub_candidate repo=${item.repoId} '
          'params=${item.formattedParams} disk=${item.estimatedDiskBytes} '
          'fit="${item.deviceFitBadge}" compat="${item.compatibilityBadge}" '
          'verdict=${item.fitness.verdict} budget=${item.fitness.availableBudgetBytes}');
      expect(item.fitness.availableBudgetBytes, greaterThan(BigInt.zero),
          reason: 'probed hardware memory budget must be non-zero');
    }

    bool isAlreadyInstalled(HubModelSummaryDto candidate) {
      final String repoLower = candidate.repoId.toLowerCase();
      final String shortLower = repoLower.split('/').last;
      return ready.any((ModelCatalogueEntry r) {
        final String idLower = r.id.toLowerCase();
        final String hubLower = (r.hubRepo ?? '').toLowerCase();
        return idLower == repoLower ||
            idLower == shortLower ||
            hubLower == repoLower ||
            shortLower.contains(idLower);
      });
    }

    final List<ModelCatalogueEntry> currentCatalogue =
        await backend.listModels();
    bool hasResumablePartialOnDisk(HubModelSummaryDto candidate) {
      final String repoLower = candidate.repoId.toLowerCase();
      final String shortLower = repoLower.split('/').last;
      return currentCatalogue.any((ModelCatalogueEntry c) {
        if (c.installState == ModelInstallState.ready || c.localPath == null) {
          return false;
        }
        final String idLower = c.id.toLowerCase();
        final String hubLower = (c.hubRepo ?? '').toLowerCase();
        return idLower == repoLower ||
            idLower == shortLower ||
            hubLower == repoLower;
      });
    }

    final bool anyBandInstalled = hubModels.any(isAlreadyInstalled);
    final List<HubModelSummaryDto> compatibleUninstalled = hubModels
        .where((HubModelSummaryDto m) =>
            !isAlreadyInstalled(m) &&
            m.fitness.verdict != ModelFitVerdict.oom &&
            (hasResumablePartialOnDisk(m) || !anyBandInstalled))
        .toList()
      ..sort((HubModelSummaryDto a, HubModelSummaryDto b) {
        final bool aResumable = hasResumablePartialOnDisk(a);
        final bool bResumable = hasResumablePartialOnDisk(b);
        if (aResumable != bResumable) {
          return aResumable ? -1 : 1;
        }
        return (b.estimatedDiskBytes ?? BigInt.zero)
            .compareTo(a.estimatedDiskBytes ?? BigInt.zero);
      });
    final HubModelSummaryDto? targetCandidate =
        compatibleUninstalled.firstOrNull;
    if (targetCandidate != null) {
      record('$kLogTag downloading repo=${targetCandidate.repoId} '
          'params=${targetCandidate.formattedParams} via flm-get FFI...');
      DownloadProgress_Ready? readyEvent;
      String? downloadError;
      int lastLoggedPct = -1;
      await for (final DownloadProgress ev in backend
          .downloadModel(targetCandidate.repoId)
          .timeout(kDownloadTimeout)) {
        if (ev is DownloadProgress_Downloading) {
          final int total = ev.totalBytes.toInt();
          final int done = ev.doneBytes.toInt();
          final int pct = total > 0 ? ((done * 100) ~/ total) : 0;
          if (lastLoggedPct < 0 ||
              (lastLoggedPct == 0 && done > 0 && pct == 0) ||
              pct >= lastLoggedPct + 1 ||
              pct == 100) {
            lastLoggedPct = (done > 0 && pct == 0) ? 0 : pct;
            final double mbps = ev.bytesPerS / (1024.0 * 1024.0);
            record('$kLogTag flm-get[${targetCandidate.repoId}] '
                '$pct% ($done/$total B) ${mbps.toStringAsFixed(1)} MiB/s');
          }
        } else if (ev is DownloadProgress_Verifying) {
          if (ev.bytesDone == ev.bytesTotal) {
            record('$kLogTag flm-get[${targetCandidate.repoId}] '
                'verified ${ev.bytesTotal} B');
          }
        } else if (ev is DownloadProgress_Ready) {
          readyEvent = ev;
          record('$kLogTag flm-get[${targetCandidate.repoId}] '
              'READY path=${ev.path} bytes=${ev.bytesOnDisk}');
        } else if (ev is DownloadProgress_Failed) {
          downloadError = ev.error;
          record('$kLogTag flm-get[${targetCandidate.repoId}] '
              'FAILED error=${ev.error}');
        }
      }
      expect(downloadError, isNull,
          reason: 'flm-get download failed: $downloadError');
      expect(readyEvent, isNotNull,
          reason: 'flm-get download stream must emit DownloadProgress_Ready');
      expect(readyEvent!.bytesOnDisk, greaterThan(BigInt.zero));

      final List<ModelCatalogueEntry> refreshed = await backend.listModels();
      ready = refreshed
          .where((ModelCatalogueEntry m) =>
              m.installState == ModelInstallState.ready)
          .toList()
        ..sort((ModelCatalogueEntry a, ModelCatalogueEntry b) =>
            a.diskUsageBytes.compareTo(b.diskUsageBytes));
      for (final ModelCatalogueEntry m in ready) {
        record('$kLogTag refreshed ready model id=${m.id} '
            'bytes=${m.diskUsageBytes} size=${m.sizeTag} arch=${m.architecture}');
      }
    } else {
      record('$kLogTag all b7To10 candidates already installed in ready');
    }
  });

  testWidgets(
      '1+2: fresh-context budget and direct coherent answer on all ready models',
      (WidgetTester _) async {
    expect(ready, isNotEmpty,
        reason: 'no ready local model installed on device');
    final Map<String, TurnOutcome> outcomes = <String, TurnOutcome>{};
    for (final ModelCatalogueEntry entry in ready) {
      final String model = entry.id;
      final String conv = await backend.createConversation(kPreset);
      final TurnOutcome o = await runTurn(backend, conv, kFactPrompt, model);
      logOutcome('direct[$model]', o);
      outcomes[model] = o;
      measuredTokPerSec[model] = o.completed?.tokensPerSecond ?? 0.0;
    }
    for (final MapEntry<String, TurnOutcome> item in outcomes.entries) {
      final String model = item.key;
      final TurnOutcome o = item.value;
      expect(o.failure, isNull, reason: 'direct[$model] failed: ${o.failure}');
      expect(o.completed, isNotNull, reason: 'direct[$model] did not complete');
      expect(o.completed!.promptTokens,
          lessThan((kContextWindowTokens * kMaxFreshContextShare).round()),
          reason:
              'fresh conversation context usage on $model must be < 5% of the window');
      expect(o.text.toLowerCase(), contains(kFactExpected),
          reason: 'direct[$model] did not contain expected answer');
      expect(maxNgramRepeats(o.text, kNgramWindow),
          lessThanOrEqualTo(kMaxNgramRepeats),
          reason: 'degenerate repetition in output on $model');
    }
  });

  testWidgets('2b: Auto routing answers coherently', (WidgetTester _) async {
    final String conv = await backend.createConversation(kPreset);
    final TurnOutcome o =
        await runTurn(backend, conv, kFactPrompt, kAutoSelector);
    logOutcome('auto', o);
    expect(o.failure, isNull);
    expect(o.text.toLowerCase(), contains(kFactExpected));
    expect(maxNgramRepeats(o.text, kNgramWindow),
        lessThanOrEqualTo(kMaxNgramRepeats));
  });

  testWidgets('3: Auto escalates to a larger model for an agentic prompt',
      (WidgetTester _) async {
    if (ready.length < 2) {
      debugPrint(
          '$kLogTag SKIPPED escalation: only ${ready.length} ready model(s) on device');
      markTestSkipped('needs >= 2 ready local models');
      return;
    }
    final String conv = await backend.createConversation(kPreset);
    final TurnOutcome o =
        await runTurn(backend, conv, kAgenticPrompt, kAutoSelector);
    logOutcome('auto-escalation', o);
    expect(o.failure, isNull);
    expect(o.completed?.modelId, isNot(ready.first.id),
        reason: 'agentic prompt should escalate beyond the smallest model');
  });

  testWidgets('4a: multi-step agentic tool execution', (WidgetTester _) async {
    final List<ModelCatalogueEntry> candidates = ready.length >= 2
        ? ready.skip(1).toList()
        : <ModelCatalogueEntry>[ready.last];
    candidates.sort((ModelCatalogueEntry a, ModelCatalogueEntry b) {
      final double tokA = measuredTokPerSec[a.id] ?? 0.0;
      final double tokB = measuredTokPerSec[b.id] ?? 0.0;
      if (tokA != tokB) {
        return tokB.compareTo(tokA);
      }
      final bool moeA = (a.architecture ?? '').toLowerCase().contains('moe');
      final bool moeB = (b.architecture ?? '').toLowerCase().contains('moe');
      if (moeA != moeB) {
        return moeA ? -1 : 1;
      }
      return a.diskUsageBytes.compareTo(b.diskUsageBytes);
    });
    final ModelCatalogueEntry agenticTarget = candidates.first;
    final String model = agenticTarget.id;
    final String conv = await backend.createConversation(kPreset);
    final TurnOutcome o = await runTurn(backend, conv, kAgenticPrompt, model);
    logOutcome('agentic[$model]', o);
    expect(o.failure, isNull);
    expect(o.completed, isNotNull);
    expect(o.completed!.toolCallsCount ?? 0, greaterThan(0),
        reason: 'expected at least one tool call');
  });

  testWidgets('4b: concurrent conversations complete without deadlock',
      (WidgetTester _) async {
    final String model = ready.first.id;
    final String warmupConv = await backend.createConversation(kPreset);
    final TurnOutcome warmup =
        await runTurn(backend, warmupConv, kFactPrompt, model);
    logOutcome('concurrent-warmup[$model]', warmup);
    final List<String> convs = await Future.wait(<Future<String>>[
      backend.createConversation(kPreset),
      backend.createConversation(kPreset)
    ]);
    final List<TurnOutcome> outs = await Future.wait(<Future<TurnOutcome>>[
      runTurn(backend, convs[0], kFactPrompt, model),
      runTurn(backend, convs[1], 'Name one planet in our solar system.', model),
    ]);
    logOutcome('concurrent-0', outs[0]);
    logOutcome('concurrent-1', outs[1]);
    for (final TurnOutcome o in outs) {
      expect(o.failure, isNull);
      expect(o.completed, isNotNull);
      expect(maxNgramRepeats(o.text, kNgramWindow),
          lessThanOrEqualTo(kMaxNgramRepeats));
    }
    expect(outs[0].text.toLowerCase(), contains(kFactExpected),
        reason: 'cross-session interference would corrupt the first answer');
  });
}
