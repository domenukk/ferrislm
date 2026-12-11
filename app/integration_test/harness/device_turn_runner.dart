// Shared real-FFI turn driver for on-device integration tests.
//
// Streams one turn through `FrbBackendService.send`, answers tool-permission prompts and agent
// questions the way a user would (so headless runs never park on a modal nobody can tap), and
// captures visible text, reasoning, every tool call with its outcome, and the backend's
// `TurnCompleted` metrics.

import 'dart:async';
import 'dart:collection';
import 'dart:io';

import 'package:flutter/foundation.dart';

import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/services/frb_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/startup/store_dir.dart';
import 'package:ferrislm_app/src/rust/api/catalogue.dart' as frb_catalogue;
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:ferrislm_app/src/rust/api/system.dart' as frb_system;

/// Answer given when the agent asks the user a clarifying question mid-turn.
const String kHeadlessQuestionAnswer =
    'Proceed with your best judgement; no further input is available.';

/// Environment variable overriding or adding a local models search directory.
const String kEnvFlmModelsDir = 'FLM_MODELS_DIR';

/// Models subdirectory name under the persistent store root.
const String kStoreModelsSubdir = 'models';

/// Config marker files identifying a valid model checkpoint directory.
const List<String> kCheckpointMarkerFiles = <String>[
  'config.json',
  'model_spec.json',
];

/// Candidate external model directories inspected on Android / Linux before `initApp`.
const List<String> kExternalDeviceModelRoots = <String>[
  '/data/local/tmp/flm_models',
  '/data/local/tmp/models',
  '/sdcard/flm_models',
  '/storage/emulated/0/flm_models',
];

/// Packaging and quantization suffixes stripped when normalizing short model keys
/// (mirrors `flm_get::normalize_short_model_key`).
const List<String> kModelQuantPackagingSuffixes = <String>[
  '-mlx-4bit',
  '-mlx-8bit',
  '-it-4bit',
  '-it-8bit',
  '-instruct-4bit',
  '-instruct-8bit',
  '-instruct-mlx',
  '-4bit',
  '-8bit',
  '-fp16',
  '-bf16',
  '-mlx',
  '-instruct',
  '-it',
  '-preview',
];

/// Common on-disk checkpoint folder suffixes generated across Apple MLX and quantized exports.
const List<String> kCommonCheckpointFolderSuffixes = <String>[
  '-mlx-4bit',
  '-it-4bit',
  '-4bit',
];

/// Local tier slots cleared before pinning filtered auto-routing candidates.
const List<String> kLocalTierSlotKeys = <String>[
  'tiny',
  'small',
  'medium',
  'large',
  'xlarge',
];

/// Smallest local tier slot key for `auto` routing.
const String kTierSlotTiny = 'tiny';

/// Escalated local workhorse tier slot key for `auto` routing (preserves warm follow-up affinity).
const String kTierSlotMedium = 'medium';

/// Minimum checkpoint size in bytes to exclude synthetic `< 10 MiB` unit-test fixtures (`flm-tiny`)
/// when real local checkpoints are also installed.
const int kMinRealCheckpointBytes = 10 * 1024 * 1024;

/// Append-only results log mirrored to `debugPrint` and to a file next to the app store, so
/// results survive a dropped host VM-service connection.
class DeviceResultsLog {
  DeviceResultsLog(this.tag);

  /// Prefix that makes the lines greppable in device output.
  final String tag;

  String? _filePath;

  /// Starts (truncates) the results file at [path].
  void open(String path) {
    _filePath = path;
    File(path).writeAsStringSync('');
  }

  /// Writes one tagged line.
  void record(String line) {
    final String tagged = '$tag $line';
    debugPrint(tagged);
    final String? path = _filePath;
    if (path != null) {
      File(path).writeAsStringSync(
          '${DateTime.now().toIso8601String()} $tagged\n',
          mode: FileMode.append,
          flush: true);
    }
  }
}

/// One tool invocation observed during a turn.
class ObservedToolCall {
  ObservedToolCall(this.callId, this.toolName, this.argumentsJson);

  final String callId;
  final String toolName;
  final String argumentsJson;

  /// `null` until the matching `ToolCallCompleted` arrives.
  bool? succeeded;

  /// Short output preview reported by the backend.
  String resultPreview = '';
}

/// Outcome of one streamed turn.
class DeviceTurnOutcome {
  DeviceTurnOutcome({
    required this.visibleText,
    required this.reasoningText,
    required this.completed,
    required this.failure,
    required this.elapsedMs,
    required this.toolCalls,
    required this.queuePositions,
    required this.startedAt,
    required this.finishedAt,
  });

  /// Answer text shown in the chat bubble.
  final String visibleText;

  /// Streamed reasoning (`<think>`) text.
  final String reasoningText;

  /// Final metrics, `null` when the turn never completed.
  final TurnCompleted? completed;

  /// Failure or timeout description, `null` on success.
  final String? failure;

  /// Wall time from send to stream end.
  final int elapsedMs;

  /// Tool calls in invocation order.
  final List<ObservedToolCall> toolCalls;

  /// Every `TurnQueued` position the backend reported, in order (empty when never queued).
  final List<int> queuePositions;

  /// Wall time the turn was sent.
  final DateTime startedAt;

  /// Wall time the stream ended or timed out.
  final DateTime finishedAt;

  /// Visible text, or the reasoning when the model produced no visible answer.
  String get text => visibleText.isNotEmpty ? visibleText : reasoningText;

  /// Model the backend reports as having run the turn.
  String get modelId => completed?.modelId ?? '';

  /// Tool calls that completed successfully.
  Iterable<ObservedToolCall> get succeededToolCalls =>
      toolCalls.where((ObservedToolCall c) => c.succeeded ?? false);
}

/// Streams one turn of [prompt] into [conv] and waits for it to finish or [timeout] to elapse.
///
/// A timed-out turn is stopped on the backend so it cannot hold the engine and starve the next
/// turn. A non-empty [label] prefixes this turn's log lines, so turns that stream concurrently
/// stay attributable.
Future<DeviceTurnOutcome> runDeviceTurn(
  FrbBackendService backend,
  String conv,
  String prompt, {
  required String? modelOverride,
  required Duration timeout,
  required DeviceResultsLog log,
  String label = '',
  Completer<void>? modelOutputStarted,
}) async {
  final String tag = label.isEmpty ? '' : '[$label] ';
  void markModelOutput() {
    if (modelOutputStarted != null && !modelOutputStarted.isCompleted) {
      modelOutputStarted.complete();
    }
  }

  final DateTime startedAt = DateTime.now();
  final Stopwatch sw = Stopwatch()..start();
  final StringBuffer visible = StringBuffer();
  final StringBuffer reasoning = StringBuffer();
  final List<ObservedToolCall> calls = <ObservedToolCall>[];
  final Map<String, ObservedToolCall> callsById = <String, ObservedToolCall>{};
  final List<int> queuePositions = <int>[];
  TurnCompleted? completed;
  String? failure;
  String? turnId;
  final Completer<void> done = Completer<void>();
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
      } else if (e is TurnQueued) {
        queuePositions.add(e.position);
        log.record('${tag}queued position=${e.position}');
      } else if (e is TextDelta) {
        markModelOutput();
        visible.write(e.text);
      } else if (e is ReasoningDelta) {
        markModelOutput();
        reasoning.write(e.text);
      } else if (e is ToolCallStarted) {
        markModelOutput();
        // The backend re-announces a call as its arguments stream in, each time carrying only the
        // newest argument fragment; keep one entry per id and accumulate the fragments.
        final ObservedToolCall? previous = callsById[e.callId];
        final ObservedToolCall call = ObservedToolCall(e.callId, e.toolName,
            '${previous?.argumentsJson ?? ''}${e.argumentsJson}');
        if (previous == null) {
          calls.add(call);
        } else {
          calls[calls.indexOf(previous)] = call;
        }
        callsById[e.callId] = call;
        if (e.argumentsJson.isNotEmpty) {
          log.record('${tag}tool_start name=${e.toolName} id=${e.callId} '
              'args=${_oneLine(e.argumentsJson)}');
        }
      } else if (e is ToolCallCompleted) {
        final ObservedToolCall? call = callsById[e.callId];
        if (call != null) {
          call
            ..succeeded = e.succeeded
            ..resultPreview = e.resultPreview;
        }
        log.record('${tag}tool_done id=${e.callId} ok=${e.succeeded} '
            'ms=${e.duration.inMilliseconds} preview=${_oneLine(e.resultPreview)}');
      } else if (e is TurnCompleted) {
        completed = e;
      } else if (e is TurnFailed) {
        failure = e.message;
      } else if (e is ToolApprovalRequested) {
        log.record('${tag}approval tool=${e.toolName} id=${e.approvalId}');
        unawaited(backend
            .respondToApproval(e.approvalId, ApprovalDecision.allowConversation)
            .catchError((Object err) {
          failure ??= 'respondToApproval failed: $err';
        }));
      } else if (e is UserQuestionRequested) {
        log.record(
            '${tag}question id=${e.questionId} text=${_oneLine(e.question)}');
        unawaited(backend
            .respondToQuestion(conv, kHeadlessQuestionAnswer,
                questionId: e.questionId)
            .catchError((Object err) {
          failure ??= 'respondToQuestion failed: $err';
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
  await done.future.timeout(timeout, onTimeout: () async {
    failure ??= 'timeout after ${timeout.inSeconds}s';
    final String? turn = turnId;
    if (turn != null) {
      try {
        await backend.stop(turn);
      } on Object catch (err) {
        log.record('${tag}stop after timeout failed turn=$turn error=$err');
      }
    }
    await sub.cancel();
  });
  sw.stop();
  return DeviceTurnOutcome(
    visibleText: visible.toString().trim(),
    reasoningText: reasoning.toString().trim(),
    completed: completed,
    failure: failure,
    elapsedMs: sw.elapsedMilliseconds,
    toolCalls: calls,
    queuePositions: queuePositions,
    startedAt: startedAt,
    finishedAt: DateTime.now(),
  );
}

/// Highest repetition count of any word n-gram of length [window] in [text].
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

String _oneLine(String s) => s.replaceAll('\n', r'\n');

/// Normalizes a checkpoint identifier or Hub `owner/repo` slug to its canonical base stem.
String normalizeShortModelKey(String raw) {
  String stem = raw.trim().split('/').last.toLowerCase();
  for (final String suffix in kModelQuantPackagingSuffixes) {
    if (stem.endsWith(suffix) && stem.length > suffix.length) {
      stem = stem.substring(0, stem.length - suffix.length);
      break;
    }
  }
  return stem;
}

/// Expands comma-separated `FLM_PERF_MODELS` entries across canonical base stems and common
/// quantized folder suffixes so both `qwen3.5-0.8b,edge0-8b` and `Qwen3.5-0.8B-MLX-4bit,edge0-8b`
/// resolve on Linux, Android, macOS, and iOS without hardcoding platform folder casing.
String expandPerfModelFilter(String rawFilter) {
  final List<String> tokens = rawFilter
      .split(',')
      .map((String s) => s.trim())
      .where((String s) => s.isNotEmpty)
      .toList();
  if (tokens.isEmpty) {
    return '';
  }
  final LinkedHashSet<String> expanded = LinkedHashSet<String>();
  for (final String token in tokens) {
    expanded.add(token);
    final String stem = normalizeShortModelKey(token);
    if (stem.isNotEmpty) {
      expanded.add(stem);
      for (final String suffix in kCommonCheckpointFolderSuffixes) {
        expanded.add('$stem$suffix');
      }
    }
  }
  return expanded.join(',');
}

/// Drops synthetic `< 10 MiB` unit-test fixtures (such as `flm-tiny`) when real checkpoints exist.
List<ModelCatalogueEntry> excludeSyntheticFixturesWhenRealPresent(
  List<ModelCatalogueEntry> ready,
) {
  final BigInt minBytes = BigInt.from(kMinRealCheckpointBytes);
  final List<ModelCatalogueEntry> real = ready
      .where((ModelCatalogueEntry m) => m.diskUsageBytes >= minBytes)
      .toList();
  return real.isNotEmpty ? real : ready;
}

/// Links any readable external checkpoint directories (`/data/local/tmp/flm_models`, `$FLM_MODELS_DIR`,
/// etc.) into `<storeDir>/models/` before `openDeviceSession` initializes the Rust catalogue.
void stageExternalDeviceModelsIntoStore() {
  final String storeDir = preparePersistentStoreDir(
    const DefaultPlatformDetector().currentPlatform,
  );
  final Directory targetModelsDir =
      Directory('$storeDir${Platform.pathSeparator}$kStoreModelsSubdir');
  try {
    targetModelsDir.createSync(recursive: true);
  } on FileSystemException catch (err) {
    debugPrint('[device_turn_runner] createSync($targetModelsDir) note: $err');
    return;
  }

  final List<String> roots = <String>[
    if ((Platform.environment[kEnvFlmModelsDir] ?? '').trim().isNotEmpty)
      Platform.environment[kEnvFlmModelsDir]!.trim(),
    ...kExternalDeviceModelRoots,
  ];
  for (final String rootPath in roots) {
    final Directory srcRoot = Directory(rootPath);
    try {
      if (!srcRoot.existsSync()) {
        continue;
      }
      for (final FileSystemEntity child
          in srcRoot.listSync(followLinks: true)) {
        if (child is! Directory) {
          continue;
        }
        final bool hasConfig = kCheckpointMarkerFiles.any(
          (String marker) =>
              File('${child.path}${Platform.pathSeparator}$marker')
                  .existsSync(),
        );
        if (!hasConfig) {
          continue;
        }
        final String name =
            child.uri.pathSegments.where((String s) => s.isNotEmpty).last;
        final String linkPath =
            '${targetModelsDir.path}${Platform.pathSeparator}$name';
        final FileSystemEntityType existingType =
            FileSystemEntity.typeSync(linkPath, followLinks: false);
        if (existingType != FileSystemEntityType.notFound) {
          final bool existingValid = kCheckpointMarkerFiles.any(
            (String marker) =>
                File('$linkPath${Platform.pathSeparator}$marker').existsSync(),
          );
          if (existingValid) {
            continue;
          }
          if (existingType == FileSystemEntityType.link) {
            Link(linkPath).deleteSync();
          } else if (existingType == FileSystemEntityType.directory &&
              Directory(linkPath).listSync(followLinks: false).isEmpty) {
            Directory(linkPath).deleteSync();
          } else {
            continue;
          }
        }
        Link(linkPath).createSync(child.path);
      }
    } on FileSystemException catch (err) {
      debugPrint(
          '[device_turn_runner] external model scan skipped $rootPath: $err');
    }
  }
}

/// Logs measured host GPU / Vulkan telemetry and scopes active local tier slots to [ready] when a
/// model filter (`FLM_PERF_MODELS`) is active on a multi-model host.
Future<void> logTelemetryAndConfigureFilteredTiers({
  required List<ModelCatalogueEntry> ready,
  required String rawModelFilter,
  required DeviceResultsLog log,
}) async {
  final frb_system.DeviceTelemetrySnapshot telemetry =
      await frb_system.refreshDeviceTelemetry();
  log.record(
    'device_telemetry gpu="${telemetry.gpuOrNpuName}" '
    'vulkan=${telemetry.vulkanAvailable} '
    'status=${telemetry.vulkanSupportStatus.name} '
    'vram_mib=${telemetry.availableVramMib} '
    'total_ram_bytes=${telemetry.totalMemoryBytes} '
    'tier=${telemetry.hardwareTier}',
  );

  if (rawModelFilter.trim().isNotEmpty && ready.length >= 2) {
    for (final String slot in kLocalTierSlotKeys) {
      await frb_catalogue.setActiveTierModel(tier: slot);
    }
    await frb_catalogue.setActiveTierModel(
      tier: kTierSlotTiny,
      modelId: ready.first.id,
    );
    await frb_catalogue.setActiveTierModel(
      tier: kTierSlotMedium,
      modelId: ready.last.id,
    );
    log.record(
      'configured_filtered_tiers $kTierSlotTiny=${ready.first.id} '
      '$kTierSlotMedium=${ready.last.id}',
    );
  }
}
