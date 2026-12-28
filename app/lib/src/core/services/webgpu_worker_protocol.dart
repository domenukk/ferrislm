import 'dart:async';

import 'package:flutter/foundation.dart' show debugPrint;

import '../../features/composer/providers/composer_token_counter.dart';
import '../../features/model/providers/hf_browser_download_notifier.dart';
import '../../features/settings/data/sampling_defaults_config_dto.dart';
import '../../rust/api/dto.dart';
import '../../rust/api/mirror/ids.dart';
import '../../rust/api/mirror/models.dart';
import 'client_agentic_run_helper.dart';
import 'known_hub_aliases_generated.dart';
import 'sampling_parameters.dart';
import 'turn_event.dart';
import 'web_worker_transport.dart';
import 'webgpu_capability_gate.dart';
import 'webgpu_worker_catalogue_mapper.dart';
import 'webgpu_worker_providers.dart';
import 'webgpu_worker_store_codec.dart';
import 'worker_protocol_generated.dart';

export 'client_agentic_run_helper.dart';
export 'sampling_parameters.dart';
export 'webgpu_workspace_storage.dart';

/// WebGPU worker protocol helpers, message payload serialization, RPC event types,
/// and stream chunk decoders (`L151.D.1`, `docs/design/web_engine.md` §13.5).
abstract final class WebGpuWorkerProtocol {
  /// `WorkerResponse::Finish.reason` emitted by `flm-web` once an OPFS download is verified.
  static const String kWorkerFinishReasonDownloadComplete = 'download_complete';

  /// Wire key carrying the per-conversation / per-origin KV-cache session identifier on `WorkerRequest::Generate`.
  static const String kWorkerSessionIdKey = kWorkerProtocolSessionIdKey;

  /// Optional wire key carrying top-k sampling on `WorkerRequest::Generate`.
  static const String kWorkerTopKKey = kWorkerProtocolTopKKey;

  /// Optional wire key carrying deterministic PRNG seed on `WorkerRequest::Generate`.
  static const String kWorkerSeedKey = kWorkerProtocolSeedKey;

  /// Optional wire key toggling `<think>` chain-of-thought on `WorkerRequest::Generate`.
  static const String kWorkerEnableThinkingKey =
      kWorkerProtocolEnableThinkingKey;

  /// Optional wire key capping `<think>` token budget on `WorkerRequest::Generate`.
  static const String kWorkerReasoningBudgetKey =
      kWorkerProtocolReasoningBudgetKey;

  /// Optional wire key requesting structured `WorkerResponse::ToolCalls` for client orchestration.
  static const String kWorkerClientHandlesToolCallsKey =
      kWorkerProtocolClientHandlesToolCallsKey;

  /// OPFS directory prefix under which the worker stores model repositories.
  static const String opfsModelsPrefix = 'opfs://models/';

  /// Error raised when a model-dependent call runs without any selected model.
  static const String noModelSelectedError =
      'No model selected: choose or download a model before starting a turn.';

  /// Maximum time to wait for the worker's `cached_models_list` reply before failing `listModels`.
  /// Matches the 60 s cold-CDN WASM fetch and compile budget used in `app/web/index.html`.
  static const Duration cachedModelsListTimeout = Duration(seconds: 60);

  /// Minimum valid byte size (`1 MiB`) for any non-test production Hub LLM checkpoint in OPFS.
  static const int minValidProductionModelBytes = 1024 * 1024;

  /// Repository prefix reserved for tiny synthetic E2E test fixtures (`test-org/tiny-flm`, etc.).
  static const String syntheticTestOrgPrefix = 'test-org/';
  static const String syntheticFixturePrefix = 'synthetic/';
  static const String fixtureRepoPrefix = 'fixture/';

  /// Returns `true` when [entry] is a non-test production repository in OPFS whose size is
  /// below [minValidProductionModelBytes] (e.g. a 59.9 KB synthetic test fixture).
  static bool isPoisonedTinyProductionOpfsEntry(
    WorkerOpfsCachedModelEntry entry,
  ) {
    final String repo = entry.repoId.trim();
    if (repo.isEmpty ||
        repo.startsWith(syntheticTestOrgPrefix) ||
        repo.startsWith(syntheticFixturePrefix) ||
        repo.startsWith(fixtureRepoPrefix)) {
      return false;
    }
    return entry.totalBytes > 0 &&
        entry.totalBytes < minValidProductionModelBytes;
  }

  static const bool kWorkerProtocolHasReasoningChannel = true;
  static const bool kWorkerProtocolHasToolCalling = true;

  /// Estimates the prompt token count across [messages] when the worker has not yet
  /// emitted an explicit `NerdStats` or `prefilled` token count.
  static int estimatePromptTokens(List<WorkerChatMessage> messages) {
    if (!ComposerTokenCounter.isBridgeReady) {
      return messages.isNotEmpty ? messages.length * 4 : 1;
    }
    int total = 0;
    for (final WorkerChatMessage msg in messages) {
      for (final WorkerContentPart part in msg.content) {
        final String text = switch (part) {
          WorkerContentPartText(:final String text) => text,
          WorkerContentPartReasoning(:final String text) => text,
        };
        total += ComposerTokenCounter.countTokens(text);
      }
      total += 4;
    }
    return total > 0 ? total : 1;
  }

  /// OPFS path of [repoId] as laid out by the worker.
  static String opfsModelPath(String repoId) => '$opfsModelsPrefix$repoId';

  static const String kBrowserRecommended4BRepo =
      'mlx-community/Qwen3.5-4B-MLX-4bit';
  static const String kBrowserRecommended08BRepo =
      'mlx-community/Qwen3.5-0.8B-MLX-4bit';
  static const String sanitizedRepoSeparator = '__';

  /// Maps a short alias, `owner__repo`, or `opfs://models/...` path to its canonical hub repository.
  static String resolveHubRepo(String modelOrRepoId) {
    String cleaned = modelOrRepoId.trim();
    if (cleaned.startsWith(opfsModelsPrefix)) {
      cleaned = cleaned.substring(opfsModelsPrefix.length).trim();
    }
    if (!cleaned.contains('/') && cleaned.contains(sanitizedRepoSeparator)) {
      final List<String> parts = cleaned
          .split(sanitizedRepoSeparator)
          .map((String s) => s.trim())
          .toList(growable: false);
      if (parts.length == 2 && parts[0].isNotEmpty && parts[1].isNotEmpty) {
        cleaned = '${parts[0]}/${parts[1]}';
      } else if (parts.length == 3 && parts.every((String p) => p.isNotEmpty)) {
        cleaned = '${parts[0]}/${parts[1]}:${parts[2]}';
      }
    }
    final String lower = cleaned.toLowerCase();
    if (lower == 'qwen3.5-4b' || lower == 'qwen3-4b') {
      return kBrowserRecommended4BRepo;
    }
    if (lower == 'qwen3.5-0.8b' || lower == 'qwen3-0.6b') {
      return kBrowserRecommended08BRepo;
    }
    return KnownHubAliases.tryResolve(cleaned)?.repo ?? cleaned;
  }

  /// Diagnostic recorded when the worker posts a payload outside the generated
  /// protocol: the deployed `flm_web` binary and this client disagree on the wire.
  static String protocolMismatchError(FormatException err) =>
      'WebGPU worker protocol mismatch (rebuild `app/web/pkg` from `crates/flm-web`): ${err.message}';

  /// Converts conversation history into typed [WorkerChatMessage]s.
  static List<WorkerChatMessage> buildWorkerChatMessages(
    List<Map<String, String>> history,
    int requestId,
  ) =>
      <WorkerChatMessage>[
        for (int i = 0; i < history.length; i++)
          WorkerChatMessage.text(
            id: history[i]['id'] ?? 'msg_${requestId}_$i',
            role: WorkerChatRole.fromWireName(history[i]['role'] ?? 'user'),
            text: history[i]['content'] ?? '',
          ),
      ];

  /// Builds a `WorkerRequest::Initialize` request JSON map.
  static Map<String, dynamic> buildInitializePayload({
    required String modelName,
    required int maxContextLength,
    int? requestId,
  }) {
    final Map<String, dynamic> map = WorkerRequestMessage.initialize(
      modelName: modelName,
      maxContextLength: maxContextLength,
    ).toJson();
    if (requestId != null) map['request_id'] = requestId;
    return map;
  }

  /// Builds a `WorkerRequest::Generate` request JSON map.
  static Map<String, dynamic> buildGeneratePayload({
    required int requestId,
    required List<WorkerChatMessage> messages,
    double? temperature,
    double? topP,
    int? topK,
    int? maxTokens,
    int? seed,
    SamplingParameters? sampling,
    String? sessionId,
    bool? enableThinking,
    int? reasoningBudget,
    bool? clientHandlesToolCalls,
  }) {
    final double effTemperature = temperature ??
        sampling?.temperature ??
        ConfigSamplingSectionDto.defaultTemperature;
    final double effTopP =
        topP ?? sampling?.topP ?? ConfigSamplingSectionDto.defaultTopP;
    final int? effTopK = effTemperature > 0.0 ? (topK ?? sampling?.topK) : null;
    final int effMaxTokens = maxTokens ??
        sampling?.maxOutputTokens ??
        ConfigSamplingSectionDto.defaultOutputCap;
    final int? effSeed = seed ?? sampling?.seed;
    final String? trimmedSessionId = sessionId?.trim();
    final String? effSessionId =
        (trimmedSessionId != null && trimmedSessionId.isNotEmpty)
            ? trimmedSessionId
            : null;
    return WorkerRequestMessage.generate(
      requestId: requestId,
      messages: messages,
      temperature: effTemperature,
      topP: effTopP,
      topK: effTopK,
      maxTokens: effMaxTokens,
      seed: effSeed,
      sessionId: effSessionId,
      enableThinking: enableThinking,
      reasoningBudget: reasoningBudget,
      clientHandlesToolCalls: clientHandlesToolCalls,
    ).toJson();
  }

  /// Builds a `WorkerRequest::Abort` request JSON map.
  static Map<String, dynamic> buildAbortPayload({required int requestId}) =>
      WorkerRequestMessage.abort(requestId: requestId).toJson();

  /// Builds a `WorkerRequest::DownloadHfModel` request JSON map.
  static Map<String, dynamic> buildDownloadHfModelPayload({
    required int requestId,
    required String repoId,
    required String revision,
    String? hfToken,
    String? baseUrl,
  }) =>
      WorkerRequestMessage.downloadHfModel(
        requestId: requestId,
        repoId: repoId,
        revision: revision,
        hfToken: hfToken,
        baseUrl: baseUrl,
      ).toJson();

  /// Builds a `WorkerRequest::ListCachedOpfsModels` request JSON map.
  static Map<String, dynamic> buildListCachedOpfsModelsPayload({
    required int requestId,
  }) =>
      WorkerRequestMessage.listCachedOpfsModels(requestId: requestId).toJson();

  /// Builds a `WorkerRequest::DeleteOpfsModel` request JSON map.
  static Map<String, dynamic> buildDeleteOpfsModelPayload({
    required int requestId,
    required String repoId,
  }) =>
      WorkerRequestMessage.deleteOpfsModel(
        requestId: requestId,
        repoId: repoId,
      ).toJson();

  /// Applies worker download progress payload to [downloadNotifier].
  static void applyWorkerDownloadProgress({
    required HfBrowserDownloadNotifier downloadNotifier,
    required String repoId,
    required WorkerDownloadProgressPayload progress,
  }) {
    switch (progress) {
      case WorkerDownloadProgressDownloading(
          :final int doneBytes,
          :final int totalBytes,
          :final double bytesPerS,
          :final int? etaSecs,
        ):
        downloadNotifier.setDownloading(
          repoId: repoId,
          doneBytes: doneBytes,
          totalBytes: totalBytes,
          bytesPerSec: bytesPerS,
          etaSecs: etaSecs,
        );
      case WorkerDownloadProgressVerifying(
          :final int bytesDone,
          :final int bytesTotal,
        ):
        downloadNotifier.setDownloading(
          repoId: repoId,
          doneBytes: bytesDone,
          totalBytes: bytesTotal,
          bytesPerSec: downloadNotifier.currentState.bytesPerSec,
        );
      case WorkerDownloadProgressReady(
          :final String path,
          :final int bytesOnDisk,
        ):
        if (WebGpuDownloadProgressDecoder.isSiblingFileReadyPath(path)) {
          return;
        }
        downloadNotifier.setVerifiedInOpfs(
          repoId: repoId,
          doneBytes: bytesOnDisk,
          totalBytes: bytesOnDisk,
          bytesPerSec: downloadNotifier.currentState.bytesPerSec,
        );
      case WorkerDownloadProgressFailed(:final String error):
        downloadNotifier.setFailed(repoId: repoId, errorMessage: error);
    }
  }

  /// Parses the response to `list_cached_opfs_models`.
  static List<ModelCatalogueEntry> parseCachedModelsResponse({
    required WorkerResponseMessage response,
    required int requestId,
    required void Function(String modelId) onSelectDefaultModel,
    HfBrowserDownloadNotifier? downloadNotifier,
    void Function(String repoId)? onPoisonedEntryDetected,
  }) {
    return switch (response) {
      WorkerResponseCachedModelsList(
        :final List<WorkerOpfsCachedModelEntry> models,
      ) =>
        () {
          final List<ModelCatalogueEntry> cachedEntries =
              <ModelCatalogueEntry>[];
          for (final WorkerOpfsCachedModelEntry m in models) {
            if (m.repoId.isEmpty) continue;
            if (isPoisonedTinyProductionOpfsEntry(m)) {
              debugPrint(
                '[WebGpuWorkerProtocol] Evicting undersized/poisoned OPFS model ${m.repoId} (${m.totalBytes} bytes < $minValidProductionModelBytes bytes).',
              );
              onPoisonedEntryDetected?.call(m.repoId);
              continue;
            }
            cachedEntries.add(
              WebGpuWorkerCatalogueMapper.opfsEntryToCatalogue(
                m,
                opfsModelPath(m.repoId),
              ),
            );
          }
          if (cachedEntries.isNotEmpty) {
            final ModelCatalogueEntry first = cachedEntries.first;
            final String resolvedRepo = first.hubRepo ?? first.id;
            onSelectDefaultModel(resolvedRepo);
            if (downloadNotifier != null &&
                downloadNotifier.currentState.isIdle) {
              final int bytes = first.diskUsageBytes.toInt();
              downloadNotifier.setVerifiedInOpfs(
                repoId: resolvedRepo,
                doneBytes: bytes,
                totalBytes: bytes,
              );
            }
          } else if (downloadNotifier != null &&
              !downloadNotifier.currentState.isDownloading) {
            downloadNotifier.clearVerifiedInOpfsState();
          }
          return WebGpuWorkerCatalogueMapper.mergeWithKnownAliases(
            cachedEntries,
          );
        }(),
      WorkerResponseError(:final String error) => throw WebGpuWorkerException(
          requestId: requestId,
          error: error,
        ),
      _ => throw WebGpuWorkerException(
          requestId: requestId,
          error: 'unexpected worker reply ${response.wireType.wireName}',
        ),
    };
  }

  /// Lists cached OPFS models via worker RPC.
  static Future<List<ModelCatalogueEntry>> listCachedModels({
    required WebWorkerRpcTransport transport,
    required int requestId,
    required void Function(String modelId) onSelectDefaultModel,
    HfBrowserDownloadNotifier? downloadNotifier,
    int Function()? allocateDeleteRequestId,
    void Function(String repoId)? onPoisonedModelPurged,
  }) async {
    final Future<Map<String, dynamic>> reply = transport.responses
        .where((Map<String, dynamic> msg) {
          final int? msgReqId = (msg['request_id'] as num?)?.toInt();
          final String tag = (msg[kWorkerProtocolTypeKey] as String? ?? '');
          return msgReqId == requestId &&
              (tag == WorkerResponseWireType.cachedModelsList.wireName ||
                  tag == WorkerResponseWireType.error.wireName);
        })
        .first
        .timeout(cachedModelsListTimeout);
    await transport.sendRequestJson(
      buildListCachedOpfsModelsPayload(requestId: requestId),
    );
    final WorkerResponseMessage response = WorkerResponseMessage.fromJson(
      await reply,
    );
    final List<String> poisonedRepos = <String>[];
    final List<ModelCatalogueEntry> parsed = parseCachedModelsResponse(
      response: response,
      requestId: requestId,
      onSelectDefaultModel: onSelectDefaultModel,
      downloadNotifier: downloadNotifier,
      onPoisonedEntryDetected: poisonedRepos.add,
    );
    for (final String poisonedRepo in poisonedRepos) {
      downloadNotifier?.clearPoisonedRepo(poisonedRepo);
      onPoisonedModelPurged?.call(poisonedRepo);
      final int delReqId = allocateDeleteRequestId != null
          ? allocateDeleteRequestId()
          : requestId + 100000;
      unawaited(
        transport.sendRequestJson(
          buildDeleteOpfsModelPayload(
            requestId: delReqId,
            repoId: poisonedRepo,
          ),
        ),
      );
    }
    return parsed;
  }

  /// Streams browser OPFS model download via worker RPC.
  static Stream<DownloadProgress> streamBrowserDownload({
    required WebWorkerRpcTransport transport,
    required int requestId,
    required String normalizedRepo,
    required String normalizedRevision,
    required String? sanitizedToken,
    required String? effectiveHubBaseUrl,
    required HfBrowserDownloadNotifier downloadNotifier,
    required void Function(String modelId) onModelSelected,
    void Function(StreamController<DownloadProgress> controller)?
        onRegisterController,
    void Function()? onDoneOrCancelled,
  }) {
    final HfBrowserDownloadState prev = downloadNotifier.currentState;
    final bool hasResumableProgress = prev.repoId == normalizedRepo &&
        prev.doneBytes > 0 &&
        !prev.isVerifiedInOpfs;
    downloadNotifier.setDownloading(
      repoId: normalizedRepo,
      revision: normalizedRevision,
      doneBytes: hasResumableProgress ? prev.doneBytes : 0,
      totalBytes: hasResumableProgress ? prev.totalBytes : 0,
      bytesPerSec: 0.0,
    );

    StreamSubscription<Map<String, dynamic>>? sub;
    bool cleanedUp = false;
    void cleanupTransportSub() {
      final StreamSubscription<Map<String, dynamic>>? active = sub;
      sub = null;
      if (active != null) {
        unawaited(active.cancel());
      }
      if (!cleanedUp) {
        cleanedUp = true;
        onDoneOrCancelled?.call();
      }
    }

    late final StreamController<DownloadProgress> controller;
    late final WebGpuDownloadProgressDecoder decoder;
    controller = StreamController<DownloadProgress>(
      onListen: () {
        if (controller.isClosed) return;
        sub = transport.responses.listen(decoder.handleMessage);
        unawaited(
          transport
              .sendRequestJson(
            buildDownloadHfModelPayload(
              requestId: requestId,
              repoId: normalizedRepo,
              revision: normalizedRevision,
              hfToken: sanitizedToken,
              baseUrl: effectiveHubBaseUrl,
            ),
          )
              .then<void>(
            (_) {},
            onError: (Object err, StackTrace st) {
              cleanupTransportSub();
              if (!controller.isClosed) {
                controller.addError(err, st);
                unawaited(controller.close());
              }
            },
          ),
        );
      },
      onCancel: cleanupTransportSub,
    );
    decoder = WebGpuDownloadProgressDecoder(
      requestId: requestId,
      normalizedRepo: normalizedRepo,
      normalizedRevision: normalizedRevision,
      downloadNotifier: downloadNotifier,
      controller: controller,
      onModelSelected: onModelSelected,
      onTerminal: cleanupTransportSub,
    );
    onRegisterController?.call(controller);

    return controller.stream;
  }
}

/// Decodes live token chunks, telemetry events, and completion finishes for WebGPU generation streams.
class WebGpuGenerationStreamDecoder {
  static const String defaultQuantizationFormat = '4-bit affine';
  static const int defaultEstimatedPeakRssBytes = 548 * 1024 * 1024;
  static const int defaultEstimatedPeakVramBytes = 512 * 1024 * 1024;

  final int requestId;
  final Stopwatch stopwatch;
  int promptTokens;
  int completionTokens = 0;
  double lastTokPerSec = 0.0;
  double lastTtftMs = 0.0;
  int? peakRssBytes;
  int? peakVramBytes;
  String? weightsFormat;
  final StringBuffer assistantReply = StringBuffer();
  final StringBuffer reasoningReply = StringBuffer();
  final List<WorkerToolCallItem> structuredToolCalls = <WorkerToolCallItem>[];

  /// Records structured tool calls emitted by `WorkerResponse::ToolCalls`.
  void handleToolCalls(WorkerResponseToolCalls message) {
    structuredToolCalls.addAll(message.calls);
  }

  WebGpuGenerationStreamDecoder({
    required this.requestId,
    this.promptTokens = 0,
    this.weightsFormat = defaultQuantizationFormat,
  }) : stopwatch = Stopwatch()..start();

  void _applyMemoryMetrics(Map<String, dynamic> msg) {
    final int? rss = (msg['peak_rss_bytes'] as num?)?.toInt() ??
        (msg['rss_bytes'] as num?)?.toInt();
    if (rss != null && rss > 0) peakRssBytes = rss;
    final int? vram = (msg['peak_vram_bytes'] as num?)?.toInt() ??
        (msg['vram_bytes'] as num?)?.toInt();
    if (vram != null && vram > 0) peakVramBytes = vram;
  }

  /// Inspects raw telemetry or nerd_stats payloads. Returns `true` if handled.
  bool tryHandleRawTelemetry(
    Map<String, dynamic> msg, {
    required void Function(
      int promptTokens,
      int completionTokens,
      double tokPerSec,
      double ttftMs,
      double itlMs,
    ) onEmitLiveStats,
  }) {
    final String rawTag = (msg[kWorkerProtocolTypeKey] as String? ?? '').trim();
    if (rawTag == 'Telemetry' || rawTag == 'telemetry') {
      final int? prefilled = (msg['prefilled'] as num?)?.toInt() ??
          (msg['prompt_tokens'] as num?)?.toInt();
      if (prefilled != null && prefilled > 0) promptTokens = prefilled;
      final double tokPerSec = (msg['tokens_per_second'] as num?)?.toDouble() ??
          (msg['tok_per_s'] as num?)?.toDouble() ??
          0.0;
      final double ttftMs = (msg['ttft_ms'] as num?)?.toDouble() ?? 0.0;
      final double itlMs =
          (msg['inter_token_latency_ms'] as num?)?.toDouble() ??
              (tokPerSec > 0 ? 1000.0 / tokPerSec : 0.0);
      _applyMemoryMetrics(msg);
      lastTokPerSec = tokPerSec;
      lastTtftMs = ttftMs;
      onEmitLiveStats(promptTokens, completionTokens, tokPerSec, ttftMs, itlMs);
      return true;
    }
    if (rawTag == 'NerdStats' || rawTag == 'nerd_stats') {
      final int? reportedPrompt = (msg['prompt_tokens'] as num?)?.toInt() ??
          (msg['prefilled'] as num?)?.toInt();
      if (reportedPrompt != null && reportedPrompt > 0) {
        promptTokens = reportedPrompt;
      }
      completionTokens =
          (msg['completion_tokens'] as num?)?.toInt() ?? completionTokens;
      lastTokPerSec =
          (msg['tokens_per_second'] as num?)?.toDouble() ?? lastTokPerSec;
      lastTtftMs = (msg['ttft_ms'] as num?)?.toDouble() ?? lastTtftMs;
      _applyMemoryMetrics(msg);
      final String? reportedQuant =
          (msg['weights_format'] ?? msg['quantization']) as String?;
      if (reportedQuant != null && reportedQuant.trim().isNotEmpty) {
        weightsFormat = reportedQuant.trim();
      }
      return true;
    }
    return false;
  }

  /// Processes a [WorkerResponseTokenChunk].
  void handleTokenChunk(
    WorkerResponseTokenChunk chunk, {
    required void Function(TurnEvent) onEvent,
    required void Function(
      int promptTokens,
      int completionTokens,
      double tokPerSec,
      double ttftMs,
      double itlMs,
    ) onEmitLiveStats,
  }) {
    completionTokens++;
    final double elapsedMs =
        (stopwatch.elapsedMicroseconds / 1000.0).clamp(0.1, 1e9);
    if (completionTokens == 1 && lastTtftMs <= 0.0) {
      lastTtftMs = elapsedMs;
    }
    final double elapsedSec = (elapsedMs / 1000.0).clamp(0.0001, 1e6);
    lastTokPerSec = completionTokens / elapsedSec;
    final double itlMs = completionTokens > 1
        ? ((elapsedMs - lastTtftMs).clamp(0.1, 1e9) / (completionTokens - 1))
        : lastTtftMs;
    if (chunk.isReasoning) {
      reasoningReply.write(chunk.text);
      onEvent(ReasoningDelta(chunk.text));
    } else {
      assistantReply.write(chunk.text);
      onEvent(TextDelta(chunk.text));
    }
    onEmitLiveStats(
      promptTokens,
      completionTokens,
      lastTokPerSec,
      lastTtftMs,
      itlMs,
    );
  }

  /// Concludes stream and returns [TurnCompleted].
  TurnCompleted handleFinish() {
    stopwatch.stop();
    if (completionTokens > 0 && lastTokPerSec <= 0.0) {
      final double elapsedSec =
          (stopwatch.elapsedMicroseconds / 1000000.0).clamp(0.0001, 1e6);
      lastTokPerSec = completionTokens / elapsedSec;
    }
    return TurnCompleted(
      promptTokens: promptTokens > 0 ? promptTokens : 1,
      completionTokens: completionTokens,
      tokensPerSecond: lastTokPerSec,
      ttftMs: lastTtftMs,
      peakRssBytes: peakRssBytes ?? defaultEstimatedPeakRssBytes,
      peakVramBytes: peakVramBytes ?? defaultEstimatedPeakVramBytes,
      weightsFormat: weightsFormat ?? defaultQuantizationFormat,
    );
  }

  /// Builds [TurnStats] for trajectory persistence.
  ///
  /// Pass `includeToolCalls: false` on intermediate streaming partials to skip
  /// per-token O(T²) tool-call scans; full extraction runs on turn completion.
  TurnStats buildTurnStats({bool includeToolCalls = true}) => TurnStats(
        ttftMs: lastTtftMs,
        decodeTokS: lastTokPerSec,
        totalDurationMs: stopwatch.elapsedMicroseconds / 1000.0,
        toolCallCount: includeToolCalls
            ? (structuredToolCalls.isNotEmpty
                ? structuredToolCalls.length
                : ClientAgenticRunHelper.extractToolCalls(
                    assistantReply.toString(),
                  ).length)
            : 0,
        tokensGenerated: completionTokens,
        promptTokens: promptTokens > 0 ? promptTokens : 1,
      );

  /// Formats assistant reply text plus any structured `WorkerResponse::ToolCalls`
  /// entries into canonical `<tool_call>{...}</tool_call>` prompt history text.
  String buildHistoryContentWithToolCalls() {
    final String replyText = assistantReply.toString();
    if (structuredToolCalls.isEmpty) {
      return replyText;
    }
    return WebGpuToolCallHistoryCodec.appendMissingToolCallBlocks(
      baseText: replyText,
      toolCalls: <SerializedToolCallEntry>[
        for (final WorkerToolCallItem item in structuredToolCalls)
          if (item.name.trim().isNotEmpty)
            SerializedToolCallEntry(
              name: item.name,
              argumentsJson: item.argumentsJson,
            ),
      ],
    );
  }

  /// Appends assistant message to [history] and trajectory [traj].
  void recordAssistantReply({
    required String messageId,
    String? historyMessageId,
    required String targetModel,
    required List<Map<String, String>> history,
    required List<TrajectoryMessage> traj,
  }) {
    final String replyText = assistantReply.toString();
    final String historyContent = buildHistoryContentWithToolCalls();
    history.add(<String, String>{
      'id': historyMessageId ?? messageId,
      'role': 'assistant',
      'content': historyContent,
    });
    final String? reasoning =
        reasoningReply.isEmpty ? null : reasoningReply.toString();
    final List<ContentPart> parts = <ContentPart>[
      if (reasoning != null && reasoning.isNotEmpty)
        ContentPart.reasoning(reasoning),
      ContentPart.text(replyText),
    ];
    final int estTokens = completionTokens > 0
        ? completionTokens
        : (ComposerTokenCounter.isBridgeReady
            ? ComposerTokenCounter.countTokens(replyText).clamp(1, 1000000)
            : 0);
    traj.add(
      TrajectoryMessage(
        id: MessageId(field0: messageId),
        role: Role.assistant,
        content: parts,
        createdAtSecs:
            BigInt.from(DateTime.now().millisecondsSinceEpoch ~/ 1000),
        model: targetModel,
        completionTokenCount: completionTokens,
        stats: buildTurnStats(),
        attachments: const <AttachmentRef>[],
        siblingBranches: const <BranchId>[],
        activeSiblingIndex: BigInt.zero,
        effectiveTokens: estTokens,
      ),
    );
  }
}

/// Decodes download progress messages from the worker and manages the download stream.
class WebGpuDownloadProgressDecoder {
  final int requestId;
  final String normalizedRepo;
  final String normalizedRevision;
  final HfBrowserDownloadNotifier downloadNotifier;
  final StreamController<DownloadProgress> controller;
  final void Function(String modelId)? onModelSelected;
  final void Function()? onTerminal;

  WebGpuDownloadProgressDecoder({
    required this.requestId,
    required this.normalizedRepo,
    required this.normalizedRevision,
    required this.downloadNotifier,
    required this.controller,
    this.onModelSelected,
    this.onTerminal,
  });

  void _closeTerminal() {
    onTerminal?.call();
    if (!controller.isClosed) {
      unawaited(controller.close());
    }
  }

  bool matchesMessage(Map<String, dynamic> msg) {
    final int? msgReqId = (msg['request_id'] as num?)?.toInt();
    final String? msgRepoId = msg['repo_id'] as String?;
    return (msgReqId == null || msgReqId == requestId) &&
        (msgRepoId == null || msgRepoId == normalizedRepo);
  }

  /// Returns `true` when [path] identifies an individual OPFS sibling artefact key
  /// (e.g. `org__repo__chat_template.jinja`) rather than the completed repository URI.
  static bool isSiblingFileReadyPath(String path) =>
      path.isNotEmpty &&
      !path.startsWith(WebGpuWorkerProtocol.opfsModelsPrefix) &&
      path.contains('__');

  void handleMessage(Map<String, dynamic> msg) {
    if (controller.isClosed || !matchesMessage(msg)) return;

    try {
      final WorkerResponseMessage resp = WorkerResponseMessage.fromJson(msg);
      switch (resp) {
        case WorkerResponseDownloadProgress(
            :final WorkerDownloadProgressPayload progress
          ):
          if (progress is WorkerDownloadProgressReady &&
              isSiblingFileReadyPath(progress.path)) {
            return;
          }
          WebGpuWorkerProtocol.applyWorkerDownloadProgress(
            downloadNotifier: downloadNotifier,
            repoId: normalizedRepo,
            progress: progress,
          );
          switch (progress) {
            case WorkerDownloadProgressDownloading(
                :final int doneBytes,
                :final int totalBytes,
                :final double bytesPerS,
                :final int? etaSecs
              ):
              controller.add(
                DownloadProgress.downloading(
                  doneBytes: BigInt.from(doneBytes),
                  totalBytes: BigInt.from(totalBytes),
                  bytesPerS: bytesPerS,
                  etaSecs: etaSecs != null ? BigInt.from(etaSecs) : null,
                ),
              );
            case WorkerDownloadProgressVerifying(
                :final int bytesDone,
                :final int bytesTotal
              ):
              controller.add(
                DownloadProgress.verifying(
                  bytesDone: BigInt.from(bytesDone),
                  bytesTotal: BigInt.from(bytesTotal),
                ),
              );
            case WorkerDownloadProgressReady(
                :final String path,
                :final int bytesOnDisk
              ):
              onModelSelected?.call(normalizedRepo);
              controller.add(
                DownloadProgress.ready(
                  path: path.isNotEmpty
                      ? path
                      : WebGpuWorkerProtocol.opfsModelPath(normalizedRepo),
                  bytesOnDisk: BigInt.from(bytesOnDisk),
                ),
              );
              _closeTerminal();
            case WorkerDownloadProgressFailed(:final String error):
              controller.add(DownloadProgress.failed(error: error));
              _closeTerminal();
          }
        case WorkerResponseError(:final String error):
          downloadNotifier.setFailed(
            repoId: normalizedRepo,
            revision: normalizedRevision,
            errorMessage: error,
          );
          controller.add(DownloadProgress.failed(error: error));
          _closeTerminal();
        case WorkerResponseFinish(:final String reason):
          if (reason ==
              WebGpuWorkerProtocol.kWorkerFinishReasonDownloadComplete) {
            onModelSelected?.call(normalizedRepo);
            final HfBrowserDownloadState last = downloadNotifier.currentState;
            final int bytesOnDisk =
                last.totalBytes > 0 ? last.totalBytes : last.doneBytes;
            downloadNotifier.setVerifiedInOpfs(
              repoId: normalizedRepo,
              revision: normalizedRevision,
              doneBytes: bytesOnDisk,
              totalBytes: bytesOnDisk,
            );
            controller.add(
              DownloadProgress.ready(
                path: WebGpuWorkerProtocol.opfsModelPath(normalizedRepo),
                bytesOnDisk: BigInt.from(bytesOnDisk),
              ),
            );
            _closeTerminal();
          } else if (reason == 'abort') {
            _closeTerminal();
          }
        default:
          break;
      }
    } catch (err, stackTrace) {
      debugPrint(
        'Unrecognized worker response during download: $err\n$stackTrace',
      );
    }
  }
}

/// Dispatches global worker events to the capability gate and download notifier.
class WebGpuGlobalEventDispatcher {
  final WebGpuCapabilityGate capabilityGate;
  final HfBrowserDownloadNotifier downloadNotifier;
  final void Function() onEngineInitFailed;
  final void Function(String? modelName)? onEngineInitialized;
  final void Function(WorkerResponseCachedModelsList response)?
      onCachedModelsList;
  final bool Function(int requestId)? isCancelledDownloadRequest;

  const WebGpuGlobalEventDispatcher({
    required this.capabilityGate,
    required this.downloadNotifier,
    required this.onEngineInitFailed,
    this.onEngineInitialized,
    this.onCachedModelsList,
    this.isCancelledDownloadRequest,
  });

  static const String _overlayKeyKind = 'kind';
  static const String _overlayKeyOk = 'ok';
  static const String _overlayKeyStatus = 'status';

  static const Set<String> _nonProtocolOverlayTags = <String>{
    'Telemetry',
    'telemetry',
    'NerdStats',
    'nerd_stats',
    'turn_pause_state',
    'chat_store_snapshot_ready',
    WebGpuWorkerStoreCodec.respChatStoreAck,
    'tool_call',
    'tool_call_result',
    'run_script',
    'terminal_exec',
    'workspace_roots',
    'workspace_list_dir',
    'workspace_read_file',
    'workspace_write_file',
    'load_messages_page',
    'slash_command',
    'parse_deeplink',
    'parse_turn_routing_directive',
  };

  /// Returns `true` when [msg] is a terminal, VFS, or SSOT RPC overlay payload
  /// rather than a generated [WorkerResponseMessage].
  static bool isOverlayMessage(Map<String, dynamic> msg) {
    final Object? rawType = msg[kWorkerProtocolTypeKey];
    if (rawType is String) {
      return _nonProtocolOverlayTags.contains(rawType.trim());
    }
    return rawType == null &&
        (msg.containsKey(_overlayKeyKind) ||
            msg.containsKey(_overlayKeyOk) ||
            msg.containsKey(_overlayKeyStatus));
  }

  void handleEvent(Map<String, dynamic> msg) {
    if (isOverlayMessage(msg)) {
      return;
    }
    try {
      final WorkerResponseMessage parsed = WorkerResponseMessage.fromJson(msg);
      switch (parsed) {
        case WorkerResponseDownloadProgress(
            :final int requestId,
            :final String repoId,
            :final WorkerDownloadProgressPayload progress,
          ):
          if (isCancelledDownloadRequest?.call(requestId) ?? false) {
            return;
          }
          WebGpuWorkerProtocol.applyWorkerDownloadProgress(
            downloadNotifier: downloadNotifier,
            repoId:
                repoId.isEmpty ? downloadNotifier.currentState.repoId : repoId,
            progress: progress,
          );
        case WorkerResponseProbeResult(
            :final WorkerCapabilityProbeStatus status,
          ):
          capabilityGate.onProbeResult(status);
        case WorkerResponseError(:final int requestId, :final String error)
            when requestId == WebWorkerTransportException.diagnosticRequestId:
          capabilityGate.recordWorkerFailure(error);
        case WorkerResponseInitResult(
            :final bool success,
            :final String? error,
          ):
          if (!success) {
            onEngineInitFailed();
            capabilityGate.recordWorkerFailure(
              error ?? 'WebGPU engine initialization failed',
            );
          } else {
            final String? model = (msg['model_name'] as String?)?.trim();
            onEngineInitialized?.call(model?.isNotEmpty == true ? model : null);
            if (capabilityGate.workerFailure != null) {
              capabilityGate.onProbeResult(
                const WorkerCapabilityProbeStatus.supported(),
              );
            }
          }
        case WorkerResponseCachedModelsList():
          onCachedModelsList?.call(parsed);
        case WorkerResponseModelDeleted():
        case WorkerResponseMarkdownDocument():
        case WorkerResponseHighlightedCode():
        case WorkerResponseTokenChunk():
        case WorkerResponseToolCalls():
        case WorkerResponseFinish():
        case WorkerResponseError():
          break;
      }
    } on FormatException catch (err, stackTrace) {
      debugPrint(
        '[WebGpuWorkerBackendService] Protocol FormatException: $err\n$stackTrace',
      );
      capabilityGate.recordWorkerFailure(
        WebGpuWorkerProtocol.protocolMismatchError(err),
      );
    }
  }
}

/// Manages message turn queues for WebGPU worker backend.
typedef WebGpuQueueManager = ClientTurnQueueManager;
