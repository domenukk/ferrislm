import 'dart:convert';
import 'dart:math' show Random;

import 'package:flutter/foundation.dart' show debugPrint;

import '../../features/chat/data/trajectory_json_codec.dart';
import '../../features/settings/data/sampling_defaults_config_dto.dart';
import '../../rust/api/dto.dart';
import '../../rust/api/mirror/models.dart'
    show AttachmentRef, LineCommentAnchor;
import '../constants/app_constants.dart';
import 'client_agentic_run_helper.dart';
import 'remote_backend_multimodal_protocol.dart';
import 'remote_backend_wire_keys.dart';
import 'sampling_parameters.dart';
import 'turn_event.dart';

export 'client_agentic_run_helper.dart';
export 'remote_backend_multimodal_protocol.dart';
export 'remote_backend_wire_codecs.dart';
export 'sampling_parameters.dart';

/// Wire role of one entry in the remote conversation history.
enum RemoteHistoryRole {
  user(wireName: 'user'),
  assistant(wireName: 'assistant'),
  tool(wireName: 'tool');

  const RemoteHistoryRole({required this.wireName});

  final String wireName;
}

/// Recorded tool invocation stored on an assistant history entry for multi-step replay.
final class RemoteRecordedToolCall {
  final String id;
  final String name;
  final String argumentsJson;

  const RemoteRecordedToolCall({
    required this.id,
    required this.name,
    required this.argumentsJson,
  });
}

/// Incremental tool-call delta emitted by OpenAI `delta.tool_calls`, Anthropic `tool_use`, or Gemini `functionCall`.
final class RemoteStreamedToolCallDelta {
  final int index;
  final String? id;
  final String? name;
  final String? argumentsFragment;

  const RemoteStreamedToolCallDelta({
    required this.index,
    this.id,
    this.name,
    this.argumentsFragment,
  });
}

/// One entry of the conversation history replayed to remote inference providers.
final class RemoteHistoryMessage {
  final String? id;
  final RemoteHistoryRole role;
  final String content;
  final List<AttachmentRef> attachments;
  final List<LineCommentAnchor> lineComments;
  final List<RemoteRecordedToolCall> toolCalls;
  final String? toolCallId;
  final String? toolName;
  final String? modelOverride;
  final bool? enableThinking;

  const RemoteHistoryMessage({
    this.id,
    required this.role,
    required this.content,
    this.attachments = const <AttachmentRef>[],
    this.lineComments = const <LineCommentAnchor>[],
    this.toolCalls = const <RemoteRecordedToolCall>[],
    this.toolCallId,
    this.toolName,
    this.modelOverride,
    this.enableThinking,
  });

  /// OpenAI-compatible plain JSON object for simple text request payloads and exports.
  Map<String, String> toJson() => <String, String>{
        'role': role.wireName,
        'content': content,
      };
}

/// Non-2xx HTTP response from the remote inference endpoint.
class RemoteBackendHttpException implements Exception {
  final Uri uri;
  final int statusCode;
  final String body;

  const RemoteBackendHttpException({
    required this.uri,
    required this.statusCode,
    required this.body,
  });

  @override
  String toString() =>
      'RemoteBackendHttpException($statusCode from $uri): $body';
}

/// Structurally invalid payload returned by the remote inference endpoint.
class RemoteBackendPayloadException implements Exception {
  final Uri uri;
  final String reason;

  const RemoteBackendPayloadException({
    required this.uri,
    required this.reason,
  });

  @override
  String toString() => 'RemoteBackendPayloadException($uri): $reason';
}

/// Decoded `delta` of one streamed chat-completion chunk across OpenAI, Anthropic, and Gemini.
final class RemoteSseDelta {
  final String? reasoning;
  final String? content;
  final int? promptTokens;
  final String? completionId;
  final String? finishReason;
  final String? errorMessage;
  final List<RemoteStreamedToolCallDelta> toolCallDeltas;
  final bool isStreamTerminal;
  final String? audioDataBase64;
  final String? audioTranscript;
  final String? audioId;
  final List<String> imageDataOrUrls;

  /// First image URL or base64 payload in [imageDataOrUrls], or `null` when none arrived.
  String? get imageDataOrUrl =>
      imageDataOrUrls.isNotEmpty ? imageDataOrUrls.first : null;

  const RemoteSseDelta({
    required this.reasoning,
    required this.content,
    this.promptTokens,
    this.completionId,
    this.finishReason,
    this.errorMessage,
    this.toolCallDeltas = const <RemoteStreamedToolCallDelta>[],
    this.isStreamTerminal = false,
    this.audioDataBase64,
    this.audioTranscript,
    this.audioId,
    this.imageDataOrUrls = const <String>[],
  });
}

/// Processes SSE line stream from `/v1/chat/completions`, tracking elapsed TTFT and token rates.
class RemoteSseStreamProcessor {
  final Stopwatch stopwatch;
  final StringBuffer answerBuffer = StringBuffer();
  final List<String> _pendingDataLines = <String>[];
  int promptTokens = 0;
  int tokenCount = 0;
  double ttftMs = 0.0;

  RemoteSseStreamProcessor() : stopwatch = Stopwatch()..start();

  /// Processes one raw SSE line. Returns `false` if `[DONE]` is reached.
  bool processLine(
    String line, {
    required void Function(TurnEvent) onEvent,
    void Function(RemoteStreamedAudioChunk chunk)? onAudioChunk,
  }) {
    final String trimmed = line.trim();
    if (trimmed.isEmpty) {
      _flushPendingDataLines(onEvent: onEvent, onAudioChunk: onAudioChunk);
      return true;
    }
    if (trimmed.startsWith(':')) {
      return true;
    }
    if (RemoteBackendProtocol.isSseDoneLine(trimmed)) {
      _flushPendingDataLines(onEvent: onEvent, onAudioChunk: onAudioChunk);
      return false;
    }
    if (trimmed.startsWith(RemoteBackendProtocol.sseDataBarePrefix)) {
      final String dataPart =
          RemoteBackendProtocol.extractSseDataLine(trimmed).trim();
      if (dataPart.isEmpty) return true;
      _pendingDataLines.add(dataPart);
      final String joined = _pendingDataLines.join('\n');
      if (RemoteBackendProtocol.isCompleteJsonObject(joined)) {
        _pendingDataLines.clear();
        _applyDecodedChunk(
          joined,
          onEvent: onEvent,
          onAudioChunk: onAudioChunk,
        );
      }
    }
    return true;
  }

  void _flushPendingDataLines({
    required void Function(TurnEvent) onEvent,
    void Function(RemoteStreamedAudioChunk chunk)? onAudioChunk,
  }) {
    if (_pendingDataLines.isEmpty) return;
    final String joined = _pendingDataLines.join('\n');
    _pendingDataLines.clear();
    _applyDecodedChunk(joined, onEvent: onEvent, onAudioChunk: onAudioChunk);
  }

  void _applyDecodedChunk(
    String jsonStr, {
    required void Function(TurnEvent) onEvent,
    void Function(RemoteStreamedAudioChunk chunk)? onAudioChunk,
  }) {
    final RemoteSseDelta delta = RemoteBackendProtocol.decodeSseChunk(jsonStr);
    if (delta.errorMessage != null && delta.errorMessage!.isNotEmpty) {
      onEvent(TurnFailed(delta.errorMessage!));
      return;
    }
    if (delta.promptTokens != null) {
      promptTokens = delta.promptTokens!;
    }
    final String? reasoning = delta.reasoning;
    if (reasoning != null && reasoning.isNotEmpty) {
      onEvent(ReasoningDelta(reasoning));
    }
    final String? audioData = delta.audioDataBase64;
    if (audioData != null && audioData.isNotEmpty) {
      onAudioChunk?.call(
        RemoteStreamedAudioChunk(
          audioId: delta.audioId,
          dataBase64: audioData,
          transcript: delta.audioTranscript,
        ),
      );
    }
    final String? content = delta.content;
    final String? fallbackAudioTranscript =
        (content == null || content.isEmpty) ? delta.audioTranscript : null;
    final String? effectiveText = (content != null && content.isNotEmpty)
        ? content
        : fallbackAudioTranscript;
    if (effectiveText != null && effectiveText.isNotEmpty) {
      if (tokenCount == 0) {
        ttftMs = stopwatch.elapsedMilliseconds.toDouble();
      }
      tokenCount++;
      answerBuffer.write(effectiveText);
      onEvent(TextDelta(effectiveText));
    }
    for (final String imageDataOrUrl in delta.imageDataOrUrls) {
      final String markdown =
          RemoteBackendProtocol.formatStreamedImageMarkdown(imageDataOrUrl);
      if (markdown.isEmpty) {
        continue;
      }
      if (tokenCount == 0) {
        ttftMs = stopwatch.elapsedMilliseconds.toDouble();
      }
      tokenCount++;
      answerBuffer.write(markdown);
      onEvent(TextDelta(markdown));
    }
  }

  TurnCompleted buildCompletion() {
    stopwatch.stop();
    final int elapsedMs = stopwatch.elapsedMilliseconds;
    final double tokensPerSec =
        elapsedMs > 0 ? (tokenCount * 1000.0) / elapsedMs : 0.0;
    return TurnCompleted(
      promptTokens: promptTokens,
      completionTokens: tokenCount,
      tokensPerSecond: tokensPerSec,
      ttftMs: ttftMs,
    );
  }

  TurnStatsSampled buildStatsSampled() {
    final int elapsedMs = stopwatch.elapsedMilliseconds;
    final double tokensPerSec =
        elapsedMs > 0 ? (tokenCount * 1000.0) / elapsedMs : 0.0;
    return TurnStatsSampled(
      tokensPerSecond: tokensPerSec,
      ttftMs: ttftMs,
      interTokenLatencyMs: tokenCount > 1 ? elapsedMs / tokenCount : 0.0,
    );
  }
}

typedef RemoteQueueManager = ClientTurnQueueManager;

/// Wire protocol constants, URL/header builders, SSE stream framing, and JSON decoders
/// for [RemoteBackendService].
abstract final class RemoteBackendProtocol {
  static const String conversationsRoutePrefix = '/v1/flm/conversations';
  static const String sessionRoute = '/v1/flm/session';
  static const String modelsRoute = '/v1/models';
  static const String capabilitiesRoute = '/v1/flm/capabilities';
  static const String chatCompletionsRoute = '/v1/chat/completions';
  static const String chatCompletionsControlRoute =
      '/v1/chat/completions/control';
  static const String audioTranscriptionsRoute = '/v1/audio/transcriptions';
  static const String audioSpeechRoute = '/v1/audio/speech';
  static const String imagesGenerationsRoute = '/v1/images/generations';

  static const String headerRequestId = 'x-request-id';
  static const String headerLastEventId = AppConstants.headerLastEventId;
  static const String headerFlmSession = AppConstants.headerFlmSession;
  static const String headerFlmCompletionId =
      AppConstants.headerFlmCompletionId;
  static const String headerResumeCompletionId =
      AppConstants.headerFlmResumeCompletionId;

  static const Duration defaultStreamInactivityTimeout =
      Duration(milliseconds: AppConstants.defaultSseInactivityTimeoutMs);
  static const Duration defaultInitialReconnectDelay =
      Duration(milliseconds: AppConstants.defaultSseInitialReconnectDelayMs);
  static const Duration defaultMaxReconnectDelay =
      Duration(milliseconds: AppConstants.defaultSseMaxReconnectDelayMs);
  static const int defaultMaxReconnectAttempts =
      AppConstants.defaultSseMaxReconnectAttempts;
  static const Duration stopCancelPostTimeout = Duration(seconds: 3);
  static const int fallbackCloudContextWindow = 131072;

  static const String controlActionPause = 'pause';
  static const String controlActionResume = 'resume';
  static const String controlActionCancel = 'cancel';

  static const String slashRoute = '/v1/flm/slash';
  static const String hubSearchRoute = '/v1/flm/hub/search';
  static const String workspaceRootsRoute = '/v1/flm/workspace/roots';
  static const String workspaceListDirRoute = '/v1/flm/workspace/list_dir';
  static const String workspaceReadFileRoute = '/v1/flm/workspace/read_file';
  static const String workspaceWriteFileRoute = '/v1/flm/workspace/write_file';
  static const String scriptsRunRoute = '/v1/flm/scripts/run';

  static const String messagesSegment = 'messages';
  static const String queryBeforeIndex = 'before_index';
  static const String queryLimit = 'limit';
  static const int statusNoContent = 204;
  static const int statusNotFound = 404;
  static const int statusTooManyRequests = 429;
  static const int statusNotImplemented = 501;
  static const int statusBadGateway = 502;
  static const int statusServiceUnavailable = 503;
  static const int statusGatewayTimeout = 504;
  static const int statusAnthropicOverloaded = 529;

  static const String sseDataPrefix = 'data: ';
  static const String sseDataBarePrefix = 'data:';
  static const String sseDoneLine = 'data: [DONE]';
  static const String sseDoneBareLine = 'data:[DONE]';
  static const String sseDonePayload = '[DONE]';
  static const String sseIdPrefix = AppConstants.sseIdPrefix;
  static const String sseEventPrefix = AppConstants.sseEventPrefix;
  static const String sseRetryPrefix = AppConstants.sseRetryPrefix;
  static const String sseEventReplayGap = AppConstants.sseEventReplayGap;

  static const String chunkId = 'id';
  static const String chunkChoices = 'choices';
  static const String chunkDelta = 'delta';
  static const String chunkContent = 'content';
  static const String chunkReasoning = 'reasoning_content';
  static const String chunkFinishReason = 'finish_reason';
  static const String chunkError = 'error';
  static const String chunkToolCalls = 'tool_calls';
  static const String chunkAudio = 'audio';
  static const String chunkAudioId = 'id';
  static const String chunkAudioData = 'data';
  static const String chunkAudioTranscript = 'transcript';
  static const String chunkImage = 'image';
  static const String chunkImages = 'images';
  static const String chunkImageUrl = 'url';
  static const String chunkImageUrlNested = 'image_url';
  static const String chunkImageData = 'data';
  static const String chunkImageB64Json = 'b64_json';
  static const String slashStatusKey = 'status';
  static const String slashStatusErrorValue = 'error';
  static const String slashTypeKey = 'type';
  static const String slashTerminalRpcErrorType = 'terminal_rpc_error';
  static const String slashMessageKey = 'message';
  static const String cloudCataloguePrefix = 'cloud:';
  static const String slashSeparator = '/';

  static final Random _jitterRng = Random();

  static String? normalizeWireModelId(String? rawModelId) {
    final String? trimmed = rawModelId?.trim();
    if (trimmed == null || trimmed.isEmpty) {
      return null;
    }
    if (!trimmed.startsWith(cloudCataloguePrefix)) {
      return trimmed;
    }
    final String afterPrefix = trimmed.substring(cloudCataloguePrefix.length);
    final int slashIdx = afterPrefix.indexOf(slashSeparator);
    final String stripped = slashIdx >= 0
        ? afterPrefix.substring(slashIdx + 1).trim()
        : afterPrefix.trim();
    return stripped.isEmpty ? null : stripped;
  }

  static bool isSseDoneLine(String trimmedLine) {
    if (!trimmedLine.startsWith(sseDataBarePrefix)) return false;
    return trimmedLine.substring(sseDataBarePrefix.length).trim() ==
        sseDonePayload;
  }

  static String extractSseDataLine(String trimmedLine) {
    if (trimmedLine.startsWith(sseDataPrefix)) {
      return trimmedLine.substring(sseDataPrefix.length);
    }
    if (trimmedLine.startsWith(sseDataBarePrefix)) {
      return trimmedLine.substring(sseDataBarePrefix.length);
    }
    return trimmedLine;
  }

  static String normalizeSseDataPayload(String raw) {
    final String trimmed = raw.trim();
    if (!trimmed.startsWith(sseDataBarePrefix) &&
        !trimmed.contains('\n$sseDataBarePrefix')) {
      return trimmed;
    }
    final List<String> dataLines = <String>[];
    for (final String line in const LineSplitter().convert(trimmed)) {
      final String l = line.trim();
      if (l.isEmpty || l.startsWith(':')) continue;
      if (l.startsWith(sseDataBarePrefix)) {
        final String payload = extractSseDataLine(l).trim();
        if (payload.isNotEmpty && payload != sseDonePayload) {
          dataLines.add(payload);
        }
      }
    }
    return dataLines.isEmpty ? trimmed : dataLines.join('\n');
  }

  static bool isCompleteJsonObject(String candidate) {
    final String trimmed = candidate.trim();
    if (!trimmed.startsWith('{') || !trimmed.endsWith('}')) {
      return false;
    }
    try {
      return jsonDecode(trimmed) is Map<String, Object?>;
    } on FormatException {
      return false;
    }
  }

  static String normalizeBaseUrl(String baseUrl) {
    String trimmed = baseUrl.trim();
    while (trimmed.endsWith('/')) {
      trimmed = trimmed.substring(0, trimmed.length - 1);
    }
    return trimmed;
  }

  static Map<String, String> buildHeaders({String bearerToken = ''}) {
    final Map<String, String> headers = <String, String>{
      'Content-Type': 'application/json',
      'Accept': 'application/json, text/event-stream',
    };
    if (bearerToken.trim().isNotEmpty) {
      headers['Authorization'] = 'Bearer ${bearerToken.trim()}';
    }
    return headers;
  }

  static Uri buildMessagesUri(
    String normalizedBaseUrl,
    String conv, {
    Map<String, String>? query,
  }) {
    String cleanBase = normalizeBaseUrl(normalizedBaseUrl);
    final String route = cleanBase.endsWith('/v1')
        ? '/flm/conversations/${Uri.encodeComponent(conv)}/$messagesSegment'
        : '$conversationsRoutePrefix/${Uri.encodeComponent(conv)}/$messagesSegment';
    final Uri base = Uri.parse('$cleanBase$route');
    if (query == null || query.isEmpty) return base;
    return base.replace(queryParameters: query);
  }

  static Uri buildMessagePayloadUri(
    String normalizedBaseUrl,
    String conv,
    String messageId,
  ) =>
      Uri.parse(
        '${buildMessagesUri(normalizedBaseUrl, conv)}/${Uri.encodeComponent(messageId)}',
      );

  static Map<String, dynamic> buildChatCompletionsPayload({
    required List<RemoteHistoryMessage> history,
    String? modelOverride,
    SamplingParameters? sampling,
    bool isFlmServe = true,
    bool? enableThinking,
  }) {
    final String? model = normalizeWireModelId(modelOverride);
    return <String, dynamic>{
      if (model != null && model.isNotEmpty) 'model': model,
      'messages': history
          .map((RemoteHistoryMessage m) => m.toJson())
          .toList(growable: false),
      'stream': true,
      if (isFlmServe) RemoteWireKeys.enableThinking: enableThinking ?? true,
      'temperature':
          sampling?.temperature ?? ConfigSamplingSectionDto.defaultTemperature,
      'top_p': sampling?.topP ?? ConfigSamplingSectionDto.defaultTopP,
      if (sampling?.topK != null) 'top_k': sampling!.topK,
      if (sampling?.maxOutputTokens != null)
        'max_tokens': sampling!.maxOutputTokens,
      if (sampling?.seed != null) 'seed': sampling!.seed,
    };
  }

  static const int maxFlmSessionHeaderLen = 128;

  /// Sanitizes composite client/branch conversation IDs (e.g. `<uuid>:b_1:<hash>`) into
  /// `flm-serve`'s strict `^[A-Za-z0-9_.-]{1,128}$` (no leading `.`) wire grammar.
  static String sanitizeFlmSessionHeaderId(String raw) {
    final String trimmed = raw.trim();
    if (trimmed.isEmpty) return '';
    final StringBuffer sb = StringBuffer();
    for (int i = 0;
        i < trimmed.length && sb.length < maxFlmSessionHeaderLen;
        i++) {
      final int cu = trimmed.codeUnitAt(i);
      final bool isAlphaNum = (cu >= 0x30 && cu <= 0x39) ||
          (cu >= 0x41 && cu <= 0x5A) ||
          (cu >= 0x61 && cu <= 0x7A);
      if (isAlphaNum || cu == 0x5F || cu == 0x2D) {
        sb.writeCharCode(cu);
      } else if (cu == 0x2E && i > 0) {
        sb.writeCharCode(cu);
      } else {
        sb.writeCharCode(0x5F);
      }
    }
    return sb.toString();
  }

  static Map<String, String> buildSseStreamHeaders({
    required Map<String, String> baseHeaders,
    required String turnId,
    required String conversationId,
    String? lastEventId,
    String? completionId,
    bool includeFlmHeaders = true,
  }) {
    if (!includeFlmHeaders) {
      return <String, String>{...baseHeaders};
    }
    final String? cleanEventId = lastEventId?.trim();
    final String? cleanCompletionId = completionId?.trim();
    final String cleanConv = sanitizeFlmSessionHeaderId(conversationId);
    return <String, String>{
      ...baseHeaders,
      headerRequestId: turnId,
      if (cleanConv.isNotEmpty) headerFlmSession: cleanConv,
      if (cleanEventId != null && cleanEventId.isNotEmpty)
        headerLastEventId: cleanEventId,
      if (cleanCompletionId != null && cleanCompletionId.isNotEmpty)
        headerResumeCompletionId: cleanCompletionId,
    };
  }

  static ({String? completionId, int? sequence}) parseSseEventId(
    String rawEventId,
  ) {
    final String trimmed = rawEventId.trim();
    if (trimmed.isEmpty) {
      return (completionId: null, sequence: null);
    }
    final int colonIdx = trimmed.lastIndexOf(':');
    if (colonIdx > 0 && colonIdx + 1 < trimmed.length) {
      final String compId = trimmed.substring(0, colonIdx).trim();
      final int? seq = int.tryParse(trimmed.substring(colonIdx + 1).trim());
      if (compId.isNotEmpty && seq != null) {
        return (completionId: compId, sequence: seq);
      }
    }
    final int? directSeq = int.tryParse(trimmed);
    if (directSeq != null) {
      return (completionId: null, sequence: directSeq);
    }
    return (completionId: trimmed, sequence: null);
  }

  static Duration computeReconnectBackoff({
    required int attempt,
    required Duration initialDelay,
    required Duration maxDelay,
    int? serverRetryMs,
    bool withJitter = false,
  }) {
    final int maxMs = maxDelay.inMilliseconds.clamp(0, 600000);
    int resolvedMs;
    if (serverRetryMs != null && serverRetryMs >= 0) {
      resolvedMs = serverRetryMs.clamp(0, maxMs);
    } else {
      final int baseMs = initialDelay.inMilliseconds.clamp(0, maxMs);
      if (baseMs == 0) {
        return Duration.zero;
      }
      final int shift = (attempt - 1).clamp(0, 10);
      resolvedMs = (baseMs * (1 << shift)).clamp(0, maxMs);
    }
    if (withJitter && resolvedMs > 0) {
      final int jitterSpan = (resolvedMs ~/ 4).clamp(15, 250);
      resolvedMs =
          (resolvedMs + _jitterRng.nextInt(jitterSpan + 1)).clamp(0, maxMs);
    }
    return Duration(milliseconds: resolvedMs);
  }

  static int? parseRetryAfterHeaderMs(String? rawRetryAfter) {
    if (rawRetryAfter == null || rawRetryAfter.trim().isEmpty) {
      return null;
    }
    final int? secs = int.tryParse(rawRetryAfter.trim());
    if (secs != null && secs >= 0) {
      return (secs * 1000).clamp(0, 15000);
    }
    return null;
  }

  static bool isTransientRetryableHttpStatus(int statusCode) =>
      statusCode == statusTooManyRequests ||
      statusCode == statusBadGateway ||
      statusCode == statusServiceUnavailable ||
      statusCode == statusGatewayTimeout ||
      statusCode == statusAnthropicOverloaded;

  /// Decodes one OpenAI-compatible `data:` payload of the completion stream.
  static RemoteSseDelta decodeSseChunk(String jsonStr) {
    final String normalizedJson = normalizeSseDataPayload(jsonStr);
    final Object? parsed = jsonDecode(normalizedJson);
    if (parsed is! Map<String, Object?>) {
      throw FormatException('chunk is not a JSON object', jsonStr);
    }
    final String? errorMessage = _extractErrorMessage(parsed[chunkError]);
    final Object? rawId = parsed[chunkId];
    final String? completionId =
        rawId is String && rawId.trim().isNotEmpty ? rawId.trim() : null;
    final Object? rawUsage = parsed['usage'];
    final int? promptTokens =
        rawUsage is Map ? (rawUsage['prompt_tokens'] as num?)?.toInt() : null;
    final Object? choices = parsed[chunkChoices];
    if (choices == null) {
      return RemoteSseDelta(
        reasoning: null,
        content: null,
        promptTokens: promptTokens,
        completionId: completionId,
        errorMessage: errorMessage,
      );
    }
    if (choices is! List<Object?>) {
      throw FormatException('"$chunkChoices" is not a list', jsonStr);
    }
    if (choices.isEmpty) {
      return RemoteSseDelta(
        reasoning: null,
        content: null,
        promptTokens: promptTokens,
        completionId: completionId,
        errorMessage: errorMessage,
      );
    }
    final Object? firstChoice = choices.first;
    if (firstChoice is! Map<String, Object?>) {
      throw FormatException(
        '"$chunkChoices[0]" is not a JSON object',
        jsonStr,
      );
    }
    final Object? rawFinish = firstChoice[chunkFinishReason];
    final String? finishReason =
        rawFinish is String && rawFinish.trim().isNotEmpty
            ? rawFinish.trim()
            : null;
    final Object? delta = firstChoice[chunkDelta];
    if (delta == null) {
      return RemoteSseDelta(
        reasoning: null,
        content: null,
        promptTokens: promptTokens,
        completionId: completionId,
        finishReason: finishReason,
        errorMessage: errorMessage,
      );
    }
    if (delta is! Map<String, Object?>) {
      throw FormatException('"$chunkDelta" is not a JSON object', jsonStr);
    }
    final List<RemoteStreamedToolCallDelta> toolCallDeltas =
        _extractOpenAiToolCallDeltas(delta[chunkToolCalls]);
    final ({String? id, String? data, String? transcript}) audioDelta =
        RemoteBackendMultimodalProtocol.extractOpenAiAudioDelta(
      delta[chunkAudio],
      jsonStr,
    );
    final List<String> imageDataOrUrls =
        RemoteBackendMultimodalProtocol.extractOpenAiImageDeltas(
      delta[chunkImage],
      delta[chunkImages],
      jsonStr,
    );
    return RemoteSseDelta(
      reasoning: _optionalString(delta, chunkReasoning, jsonStr),
      content: _optionalString(delta, chunkContent, jsonStr),
      promptTokens: promptTokens,
      completionId: completionId,
      finishReason: finishReason,
      errorMessage: errorMessage,
      toolCallDeltas: toolCallDeltas,
      audioId: audioDelta.id,
      audioDataBase64: audioDelta.data,
      audioTranscript: audioDelta.transcript,
      imageDataOrUrls: imageDataOrUrls,
    );
  }

  /// Safely formats a streamed image URL, `data:image/*;base64,...` URI, or raw base64 payload
  /// into an inline Markdown image block (returning `''` if the payload is rejected as unsafe).
  static String formatStreamedImageMarkdown(String imageDataOrUrl) =>
      RemoteBackendMultimodalProtocol.formatStreamedImageMarkdown(
        imageDataOrUrl,
      );

  static List<RemoteStreamedToolCallDelta> _extractOpenAiToolCallDeltas(
    Object? rawToolCalls,
  ) {
    if (rawToolCalls is! List) {
      return const <RemoteStreamedToolCallDelta>[];
    }
    final List<RemoteStreamedToolCallDelta> out =
        <RemoteStreamedToolCallDelta>[];
    for (int i = 0; i < rawToolCalls.length; i++) {
      final Object? item = rawToolCalls[i];
      if (item is! Map) continue;
      final int idx = (item['index'] as num?)?.toInt() ?? i;
      final String? id = item['id'] as String?;
      final Object? fn = item['function'];
      final String? name = fn is Map ? fn['name'] as String? : null;
      final String? args = fn is Map ? fn['arguments'] as String? : null;
      out.add(
        RemoteStreamedToolCallDelta(
          index: idx,
          id: id,
          name: name,
          argumentsFragment: args,
        ),
      );
    }
    return out;
  }

  static String? _extractErrorMessage(Object? rawError) {
    if (rawError == null) return null;
    if (rawError is String) {
      final String trimmed = rawError.trim();
      return trimmed.isEmpty ? 'Remote server error' : trimmed;
    }
    if (rawError is Map) {
      final Object? msg = rawError['message'] ?? rawError['error'];
      if (msg is String && msg.trim().isNotEmpty) {
        return msg.trim();
      }
      return jsonEncode(rawError);
    }
    return rawError.toString();
  }

  static String? _optionalString(
    Map<String, Object?> delta,
    String key,
    String source, {
    String pathPrefix = chunkDelta,
  }) {
    final Object? value = delta[key];
    if (value == null) return null;
    if (value is! String) {
      throw FormatException('"$pathPrefix.$key" is not a string', source);
    }
    return value;
  }

  static Object? decodeJsonBody(Uri uri, String body) {
    try {
      return jsonDecode(body);
    } on FormatException catch (e, stackTrace) {
      debugPrint(
        '[RemoteBackendProtocol] decodeJsonBody failed for $uri: $e\n$stackTrace',
      );
      throw RemoteBackendPayloadException(
        uri: uri,
        reason: 'response body is not valid JSON: ${e.message}',
      );
    }
  }

  static T decodeTyped<T>(
    Uri uri,
    String body,
    T Function(Object? json) decode,
  ) {
    try {
      return decode(decodeJsonBody(uri, body));
    } on TrajectoryJsonFormatException catch (e, stackTrace) {
      debugPrint(
        '[RemoteBackendProtocol] decodeTyped failed for $uri: $e\n$stackTrace',
      );
      throw RemoteBackendPayloadException(uri: uri, reason: e.toString());
    }
  }

  static BackendCaps parseCapabilities(Uri uri, String body) {
    final Object? raw = decodeJsonBody(uri, body);
    if (raw is! Map<String, dynamic>) {
      throw RemoteBackendPayloadException(
        uri: uri,
        reason: 'capabilities response is not a JSON object',
      );
    }
    final bool? reasoning = raw['supports_reasoning'] as bool?;
    final bool? tools = raw['supports_tools'] as bool?;
    final int? maxCtx = raw['max_context_length'] as int?;
    if (reasoning == null || tools == null || maxCtx == null) {
      throw RemoteBackendPayloadException(
        uri: uri,
        reason:
            'capabilities payload missing supports_reasoning, supports_tools, or max_context_length',
      );
    }
    return BackendCaps(
      supportsReasoning: reasoning,
      supportsTools: tools,
      maxContextLength: maxCtx,
      executionPath: ExecutionPath.remote,
    );
  }

  static List<ModelCatalogueEntry> parseModelCatalog(
    Uri uri,
    String body,
    BackendCaps caps,
  ) {
    final Object? decoded = decodeJsonBody(uri, body);
    if (decoded is Map<String, dynamic> && decoded['models'] is List) {
      return <ModelCatalogueEntry>[
        for (final Object? raw in decoded['models'] as List)
          if (raw is Map && raw['name'] is String)
            ModelCatalogueEntry(
              id: (raw['name'] as String).replaceFirst('models/', '').trim(),
              displayName: (raw['displayName'] as String?) ??
                  (raw['name'] as String).replaceFirst('models/', '').trim(),
              runtimeFamily: 'cloud_api',
              providerLabel: 'Cloud API',
              appRamOverheadBytes: BigInt.zero,
              sizeTag: 'Cloud',
              hubRepo: null,
              installState: ModelInstallState.ready,
              statusMessage: null,
              localPath: null,
              diskUsageBytes: BigInt.zero,
              architecture: null,
              numHiddenLayers: null,
              quantization: null,
              supportsVision: true,
              supportsAudio: true,
              supportsThinking: caps.supportsReasoning,
              supportsTools: caps.supportsTools,
            ),
      ];
    }
    if (decoded is! Map<String, dynamic> || decoded['data'] is! List) {
      throw RemoteBackendPayloadException(
        uri: uri,
        reason: 'expected OpenAI-compatible {"object":"list","data":[...]}',
      );
    }
    final List<ModelCatalogueEntry> entries = <ModelCatalogueEntry>[];
    for (final Object? raw in decoded['data'] as List) {
      if (raw is! Map || raw['id'] is! String) {
        throw RemoteBackendPayloadException(
          uri: uri,
          reason: 'model entry without string "id": $raw',
        );
      }
      final RemoteModelCapabilityFlags parsedCaps =
          RemoteBackendMultimodalProtocol.parseModelEntryCapabilities(
        raw,
        caps,
      );
      final String id = (raw['id'] as String).trim();
      entries.add(
        ModelCatalogueEntry(
          id: id,
          displayName: (raw['display_name'] as String?) ??
              (raw['name'] as String?) ??
              id,
          runtimeFamily: 'cloud_api',
          providerLabel: 'Cloud API',
          appRamOverheadBytes: BigInt.zero,
          sizeTag: 'Cloud',
          hubRepo: null,
          installState: ModelInstallState.ready,
          statusMessage: null,
          localPath: null,
          diskUsageBytes: BigInt.zero,
          architecture: null,
          numHiddenLayers: null,
          quantization: null,
          supportsVision: parsedCaps.supportsVision,
          supportsAudio: parsedCaps.supportsAudio,
          supportsThinking: parsedCaps.supportsThinking,
          supportsTools: parsedCaps.supportsTools,
        ),
      );
    }
    return entries;
  }

  static DownloadProgress checkModelAvailability(
    Uri uri,
    String id,
    String body,
    String normalizedBaseUrl,
  ) {
    final Object? decoded;
    try {
      decoded = jsonDecode(body);
    } catch (err, stackTrace) {
      debugPrint(
        '[RemoteBackendProtocol] Failed to decode model catalog from $uri: $err\n$stackTrace',
      );
      return DownloadProgress.failed(
        error: 'Failed to decode model catalog from $uri: $err',
      );
    }

    final String wireId = normalizeWireModelId(id) ?? id.trim();
    bool found = false;
    BigInt modelBytes = BigInt.zero;
    if (decoded is Map<String, dynamic> && decoded['data'] is List) {
      for (final Object? raw in decoded['data'] as List) {
        if (raw is Map && (raw['id'] == id || raw['id'] == wireId)) {
          found = true;
          if (raw['bytes'] is int) {
            modelBytes = BigInt.from(raw['bytes'] as int);
          } else if (raw['size'] is int) {
            modelBytes = BigInt.from(raw['size'] as int);
          }
          break;
        }
      }
    } else if (decoded is Map<String, dynamic> && decoded['models'] is List) {
      for (final Object? raw in decoded['models'] as List) {
        if (raw is Map &&
            (raw['name'] == id ||
                raw['name'] == wireId ||
                raw['name'] == 'models/$wireId')) {
          found = true;
          break;
        }
      }
    } else if (decoded is List) {
      for (final Object? raw in decoded) {
        if ((raw is Map && (raw['id'] == id || raw['id'] == wireId)) ||
            (raw is String && (raw == id || raw == wireId))) {
          found = true;
          break;
        }
      }
    }

    if (!found) {
      return DownloadProgress.failed(
        error: 'Model "$id" not found on remote server at $uri',
      );
    }

    return DownloadProgress.ready(
      path: '$normalizedBaseUrl$modelsRoute/$id',
      bytesOnDisk: modelBytes,
    );
  }

  /// Truncates [history] for a regenerate action, popping the trailing assistant/tool steps
  /// and returning the full [RemoteHistoryMessage] (preserving attachments & lineComments).
  static RemoteHistoryMessage? popForRegenerateMessage(
    List<RemoteHistoryMessage> history,
    String msg,
  ) {
    if (history.isEmpty) return null;
    int targetIdx = -1;
    if (msg.isNotEmpty) {
      targetIdx = history.indexWhere((RemoteHistoryMessage m) => m.id == msg);
      if (targetIdx == -1) {
        final int? parsed = int.tryParse(msg);
        if (parsed != null && parsed >= 0 && parsed < history.length) {
          targetIdx = parsed;
        }
      }
    }

    if (targetIdx != -1) {
      if (history[targetIdx].role != RemoteHistoryRole.user) {
        history.removeRange(targetIdx, history.length);
      } else if (targetIdx + 1 < history.length) {
        history.removeRange(targetIdx + 1, history.length);
      }
    } else {
      while (
          history.isNotEmpty && history.last.role != RemoteHistoryRole.user) {
        history.removeLast();
      }
    }

    while (history.isNotEmpty && history.last.role == RemoteHistoryRole.tool) {
      history.removeLast();
    }
    if (history.isEmpty || history.last.role != RemoteHistoryRole.user) {
      return null;
    }
    return history.removeLast();
  }

  static String? popForRegenerate(
    List<RemoteHistoryMessage> history,
    String msg,
  ) =>
      popForRegenerateMessage(history, msg)?.content;

  /// Truncates [history] starting at [msg] (or the trailing user turn when [msg] is empty)
  /// and returns the removed user message if found so its `attachments`, `lineComments`,
  /// and `modelOverride` are preserved across `editAndBranch`.
  static RemoteHistoryMessage? truncateForEditPreservingContext(
    List<RemoteHistoryMessage> history,
    String msg,
  ) {
    if (history.isEmpty) return null;
    int targetIdx = -1;
    if (msg.isEmpty) {
      targetIdx = history.length - 1;
    } else {
      targetIdx = history.indexWhere((RemoteHistoryMessage m) => m.id == msg);
      if (targetIdx == -1) {
        final int? parsed = int.tryParse(msg);
        if (parsed != null && parsed >= 0 && parsed < history.length) {
          targetIdx = parsed;
        }
      }
    }
    if (targetIdx == -1) return null;
    RemoteHistoryMessage? preservedUser;
    for (int i = targetIdx; i >= 0; i--) {
      if (history[i].role == RemoteHistoryRole.user) {
        preservedUser = history[i];
        if (i < targetIdx) {
          targetIdx = i;
        }
        break;
      }
    }
    history.removeRange(targetIdx, history.length);
    return preservedUser;
  }

  static void truncateForEdit(
    List<RemoteHistoryMessage> history,
    String msg,
  ) {
    truncateForEditPreservingContext(history, msg);
  }
}
