import 'dart:convert';

import 'package:flutter/foundation.dart' show debugPrint;

import '../../features/chat/models/message_stats.dart';
import '../../features/tool/models/config_change_preview.dart';
import 'frb_chat_event_wire.dart';
import 'turn_event.dart';

export 'frb_chat_event_wire.dart';

/// Translates native Rust chat events into the typed [TurnEvent] contract.
///
/// Every native turn stream yields one `WireTurnEvent` JSON string per event, so each stream
/// decodes exactly its own events, however many conversations stream at once.
abstract final class FrbChatEventAdapter {
  /// Decodes a wire JSON string emitted by `WireTurnEvent` into a [TurnEvent].
  static TurnEvent decodeWireJson(String jsonStr) {
    final Map<String, dynamic> map =
        jsonDecode(jsonStr) as Map<String, dynamic>;
    final String rawEventType = _readStringOrEmpty(
      map,
      FrbChatEventWireKeys.eventType,
    );
    final FrbWireEventType? wireEventType =
        FrbWireEventType.tryFromWire(rawEventType);
    if (wireEventType == null) {
      return TurnFailed(
        TurnFailureMessages.malformedStreamChunk(
          FrbChatEventWireDefaults.unrecognizedWireEventTag(rawEventType),
        ),
      );
    }
    return switch (wireEventType) {
      FrbWireEventType.turnStarted => TurnStarted(
          turnId: _readStringOrEmpty(map, FrbChatEventWireKeys.turnId),
          messageId: _readStringOrEmpty(map, FrbChatEventWireKeys.messageId),
        ),
      FrbWireEventType.resumed => TurnResumed(
          turnId: _readStringOrEmpty(map, FrbChatEventWireKeys.turnId),
          messageId: _readStringOrEmpty(map, FrbChatEventWireKeys.messageId),
        ),
      FrbWireEventType.queued => TurnQueued(
          position: _readIntOrZero(map, FrbChatEventWireKeys.position),
        ),
      FrbWireEventType.delta ||
      FrbWireEventType.assistantDelta =>
        TextDelta(_readStringOrEmpty(map, FrbChatEventWireKeys.text)),
      FrbWireEventType.reasoning ||
      FrbWireEventType.thinkingDelta =>
        ReasoningDelta(_readStringOrEmpty(map, FrbChatEventWireKeys.text)),
      FrbWireEventType.turnCommitted => TurnCommitted(
          turnId: _readStringOrEmpty(map, FrbChatEventWireKeys.turnId),
        ),
      FrbWireEventType.toolCall => ToolCallStarted(
          callId: _readStringOrEmpty(map, FrbChatEventWireKeys.callId),
          toolName: _readStringOrEmpty(map, FrbChatEventWireKeys.toolName),
          argumentsJson: _readStringOrEmpty(
            map,
            FrbChatEventWireKeys.argumentsJson,
          ),
        ),
      FrbWireEventType.approvalRequest => _decodeApprovalRequest(map),
      FrbWireEventType.approvalWithdrawn => ApprovalWithdrawn(
          approvalId: _readString(map, FrbChatEventWireKeys.callId) ??
              _readStringOrEmpty(map, FrbChatEventWireKeys.id),
        ),
      FrbWireEventType.userQuestionRequested =>
        _decodeUserQuestionRequested(map),
      FrbWireEventType.userNotice => _decodeUserNotice(map),
      FrbWireEventType.toolResult ||
      FrbWireEventType.pendingAsync =>
        _decodeToolResult(map, wireEventType),
      FrbWireEventType.asyncToolCompleted => _decodeAsyncToolCompleted(map),
      FrbWireEventType.contextCompacted => _decodeContextCompacted(map),
      FrbWireEventType.stats => TurnStatsSampled(
          tokensPerSecond: _readDoubleOrZero(
            map,
            FrbChatEventWireKeys.tokensPerSecond,
          ),
          ttftMs: _readDoubleOrZero(map, FrbChatEventWireKeys.ttftMs),
          interTokenLatencyMs: _readDoubleOrZero(
            map,
            FrbChatEventWireKeys.interTokenLatencyMs,
          ),
        ),
      FrbWireEventType.inferenceTelemetry => InferenceTelemetry(
          tokensPerSecond: _readDoubleOrZero(
            map,
            FrbChatEventWireKeys.tokensPerSecond,
          ),
          ttftMs: _readDoubleOrZero(map, FrbChatEventWireKeys.ttftMs),
          interTokenLatencyMs: _readDoubleOrZero(
            map,
            FrbChatEventWireKeys.interTokenLatencyMs,
          ),
          promptTokens: _readIntOrZero(map, FrbChatEventWireKeys.promptTokens),
        ),
      FrbWireEventType.title => TitleGenerated(
          _readStringOrEmpty(map, FrbChatEventWireKeys.text),
        ),
      FrbWireEventType.done => _decodeTurnDone(map),
      FrbWireEventType.error => TurnFailed(
          _readString(map, FrbChatEventWireKeys.text) ??
              FrbChatEventWireDefaults.unknownError,
        ),
      FrbWireEventType.conflictResolutionRequired => ConflictResolutionRequired(
          summary: _readString(map, FrbChatEventWireKeys.text) ??
              FrbWireEventType.conflictResolutionRequired.wireName,
          conflictedPaths: _readStringList(
            map,
            FrbChatEventWireKeys.conflictedPaths,
          ),
        ),
      FrbWireEventType.eventLoss => EventLoss(
          droppedEvents: _readInt(map, FrbChatEventWireKeys.droppedEvents) ??
              _readIntOrZero(map, FrbChatEventWireKeys.dropped),
          sinceSeq: _readIntOrZero(map, FrbChatEventWireKeys.sinceSeq),
        ),
      FrbWireEventType.toolStream => ToolStreamChunk(
          callId: _readStringOrEmpty(map, FrbChatEventWireKeys.callId),
          seq: _readInt(map, FrbChatEventWireKeys.sinceSeq) ??
              _readIntOrZero(map, FrbChatEventWireKeys.seq),
          text: _readStringOrEmpty(map, FrbChatEventWireKeys.text),
          isStderr: _readBoolOrFalse(map, FrbChatEventWireKeys.isStderr),
        ),
      FrbWireEventType.btwStreamDelta => BtwStreamDelta(
          seq: _readInt(map, FrbChatEventWireKeys.sinceSeq) ??
              _readIntOrZero(map, FrbChatEventWireKeys.seq),
          text: _readStringOrEmpty(map, FrbChatEventWireKeys.text),
        ),
      FrbWireEventType.operationProgress => TurnOperationProgress(
          operation: _readString(map, FrbChatEventWireKeys.toolName) ??
              _readStringOrEmpty(map, FrbChatEventWireKeys.operation),
          done: _readInt(map, FrbChatEventWireKeys.sinceSeq) ??
              _readIntOrZero(map, FrbChatEventWireKeys.done),
          total: _readInt(map, FrbChatEventWireKeys.durationMs) ??
              _readIntOrZero(map, FrbChatEventWireKeys.total),
          succeeded: _readBoolOrTrue(map, FrbChatEventWireKeys.succeeded),
          stage: _readString(map, FrbChatEventWireKeys.text) ??
              _readStringOrEmpty(map, FrbChatEventWireKeys.stage),
        ),
      FrbWireEventType.livePhaseChanged => _decodeLivePhaseChanged(map),
      FrbWireEventType.terminalBlockStarted => TerminalBlockStarted(
          blockId: _readIntOrZero(map, FrbChatEventWireKeys.blockId),
          origin: map[FrbChatEventWireKeys.origin]?.toString() ??
              FrbChatEventWireDefaults.emptyText,
          command: _readStringOrEmpty(map, FrbChatEventWireKeys.command),
          cwd: _readStringOrEmpty(map, FrbChatEventWireKeys.cwd),
        ),
      FrbWireEventType.terminalOutputDelta => TerminalOutputDelta(
          blockId: _readIntOrZero(map, FrbChatEventWireKeys.blockId),
          seq: _readInt(map, FrbChatEventWireKeys.seq) ??
              _readIntOrZero(map, FrbChatEventWireKeys.sinceSeq),
          text: _readStringOrEmpty(map, FrbChatEventWireKeys.text),
          isStderr: _readBoolOrFalse(map, FrbChatEventWireKeys.isStderr),
        ),
      FrbWireEventType.terminalBlockFinished => TerminalBlockFinished(
          blockId: _readIntOrZero(map, FrbChatEventWireKeys.blockId),
          status: map[FrbChatEventWireKeys.status]?.toString() ??
              FrbTerminalBlockWireStatus.succeeded.wireName,
          durationMs: _readInt(map, FrbChatEventWireKeys.durationMs),
        ),
      FrbWireEventType.conversationSummaryUpdated =>
        _decodeConversationSummaryUpdated(map),
      FrbWireEventType.attentionAlert => AttentionAlert(
          preview: _readString(map, FrbChatEventWireKeys.text) ??
              _readStringOrEmpty(map, FrbChatEventWireKeys.summary),
        ),
      FrbWireEventType.ensembleTurnCreated => EnsembleTurnCreated(
          turnId: _readStringOrEmpty(map, FrbChatEventWireKeys.turnId),
          baseMessageId: _readStringOrEmpty(
            map,
            FrbChatEventWireKeys.messageId,
          ),
          branchCount: _readIntOrZero(map, FrbChatEventWireKeys.position),
        ),
      FrbWireEventType.ensembleBranchUpdated => EnsembleBranchUpdated(
          turnId: _readStringOrEmpty(map, FrbChatEventWireKeys.turnId),
          branchId: _readStringOrEmpty(map, FrbChatEventWireKeys.callId),
          tokensPerSecond: _readDoubleOrZero(
            map,
            FrbChatEventWireKeys.tokensPerSecond,
          ),
          summary: _readStringOrEmpty(map, FrbChatEventWireKeys.summary),
        ),
      FrbWireEventType.ensembleTurnResolved => EnsembleTurnResolved(
          turnId: _readStringOrEmpty(map, FrbChatEventWireKeys.turnId),
          resolutionKind: _readStringOrEmpty(map, FrbChatEventWireKeys.text),
        ),
    };
  }

  static ToolApprovalRequested _decodeApprovalRequest(
    Map<String, dynamic> map,
  ) {
    ConfigChangePreview? configPreview;
    final Object? rawPreview = map[FrbChatEventWireKeys.configPreview];
    if (rawPreview is Map<String, dynamic>) {
      configPreview = ConfigChangePreview.fromJson(rawPreview);
    } else if (rawPreview is Map<Object?, Object?>) {
      configPreview = ConfigChangePreview.fromJson(
        Map<String, dynamic>.from(rawPreview),
      );
    }
    return ToolApprovalRequested(
      approvalId: _readStringOrEmpty(map, FrbChatEventWireKeys.callId),
      toolName: _readStringOrEmpty(map, FrbChatEventWireKeys.toolName),
      formattedArguments: _readStringOrEmpty(
        map,
        FrbChatEventWireKeys.argumentsJson,
      ),
      configPreview: configPreview,
      permission: _readString(map, FrbChatEventWireKeys.permission),
    );
  }

  static UserQuestionRequested _decodeUserQuestionRequested(
    Map<String, dynamic> map,
  ) {
    final List<String> options = _readStringList(
      map,
      FrbChatEventWireKeys.options,
    );
    final List<Map<String, dynamic>> parsedQuestions = <Map<String, dynamic>>[];
    final Object? rawQuestions = map[FrbChatEventWireKeys.questions];
    if (rawQuestions is List<Object?>) {
      _collectMapEntries(rawQuestions, parsedQuestions);
    } else {
      final String? argsJson = _readString(
        map,
        FrbChatEventWireKeys.argumentsJson,
      );
      if (argsJson != null &&
          argsJson
              .trim()
              .startsWith(FrbChatEventWireDefaults.jsonArrayPrefix)) {
        try {
          final Object? decodedList = jsonDecode(argsJson);
          if (decodedList is List<Object?>) {
            _collectMapEntries(decodedList, parsedQuestions);
          }
        } on FormatException catch (err, stackTrace) {
          debugPrint(
            FrbChatEventWireDefaults.nonJsonQuestionsLog(err, stackTrace),
          );
        }
      }
    }
    return UserQuestionRequested(
      questionId: _readString(map, FrbChatEventWireKeys.callId) ??
          _readStringOrEmpty(map, FrbChatEventWireKeys.questionId),
      question: _readString(map, FrbChatEventWireKeys.text) ??
          _readStringOrEmpty(map, FrbChatEventWireKeys.question),
      options: options,
      allowMultiple: _readBool(map, FrbChatEventWireKeys.allowMultiple) ??
          _readBoolOrFalse(map, FrbChatEventWireKeys.isMultiSelect),
      contextWhy: _readString(map, FrbChatEventWireKeys.contextWhy),
      allowFreeText: _readBool(map, FrbChatEventWireKeys.allowFreeText),
      timeoutMs: _readInt(map, FrbChatEventWireKeys.timeoutMs),
      questions: parsedQuestions,
    );
  }

  static TurnUserNotice _decodeUserNotice(Map<String, dynamic> map) {
    final Map<String, dynamic> noticeJson = _tryDecodeJsonObject(
          _readString(map, FrbChatEventWireKeys.argumentsJson),
          FrbChatEventWireDefaults.nonJsonUserNoticeLog,
        ) ??
        const <String, dynamic>{};
    return TurnUserNotice(
      noticeId: _readString(noticeJson, FrbChatEventWireKeys.id) ??
          _readString(map, FrbChatEventWireKeys.callId) ??
          FrbChatEventWireDefaults.unknownNoticeId,
      severity: _readString(noticeJson, FrbChatEventWireKeys.severity) ??
          _readString(map, FrbChatEventWireKeys.severity) ??
          FrbNoticeSeverityWire.info.wireName,
      placement: _readString(noticeJson, FrbChatEventWireKeys.placement) ??
          _readString(map, FrbChatEventWireKeys.placement) ??
          FrbNoticePlacementWire.toastPill.wireName,
      title: _readString(noticeJson, FrbChatEventWireKeys.title) ??
          _readStringOrEmpty(map, FrbChatEventWireKeys.text),
      message: _readString(noticeJson, FrbChatEventWireKeys.detail) ??
          _readString(noticeJson, FrbChatEventWireKeys.message) ??
          _readStringOrEmpty(map, FrbChatEventWireKeys.summary),
      dedupKey: _readString(noticeJson, FrbChatEventWireKeys.dedupKey) ??
          _readStringOrEmpty(map, FrbChatEventWireKeys.toolName),
      occurrenceCount:
          _readInt(noticeJson, FrbChatEventWireKeys.occurrenceCount) ??
              _readInt(map, FrbChatEventWireKeys.position) ??
              FrbChatEventWireDefaults.defaultNoticeOccurrenceCount,
      systemPriority: _readString(
        noticeJson,
        FrbChatEventWireKeys.systemPriority,
      ),
      conversationId: _readString(
        noticeJson,
        FrbChatEventWireKeys.conversationId,
      ),
    );
  }

  static ToolCallCompleted _decodeToolResult(
    Map<String, dynamic> map,
    FrbWireEventType wireEventType,
  ) {
    final String previewText = _readStringOrEmpty(
      map,
      FrbChatEventWireKeys.text,
    );
    bool isPendingAsync = wireEventType == FrbWireEventType.pendingAsync ||
        _readBoolOrFalse(map, FrbChatEventWireKeys.pendingAsync);
    String? asyncTaskId = _readString(map, FrbChatEventWireKeys.asyncTaskId) ??
        _readString(map, FrbChatEventWireKeys.taskId);
    if (!isPendingAsync &&
        previewText.startsWith(FrbChatEventWireDefaults.jsonObjectPrefix)) {
      try {
        final Object? decoded = jsonDecode(previewText);
        if (decoded is Map<Object?, Object?> &&
            FrbToolWireOutcome.isPendingAsyncEnvelope(
              status: decoded[FrbChatEventWireKeys.status],
              outcome: decoded[FrbChatEventWireKeys.outcome],
            )) {
          isPendingAsync = true;
          asyncTaskId ??= decoded[FrbChatEventWireKeys.taskId] as String?;
        }
      } on FormatException catch (err, stackTrace) {
        debugPrint(
          FrbChatEventWireDefaults.nonJsonToolPreviewLog(err, stackTrace),
        );
      }
    }
    return ToolCallCompleted(
      callId: _readStringOrEmpty(map, FrbChatEventWireKeys.callId),
      succeeded: isPendingAsync
          ? true
          : _readBoolOrFalse(map, FrbChatEventWireKeys.succeeded),
      resultPreview: previewText,
      duration: Duration(
        milliseconds: _readIntOrZero(map, FrbChatEventWireKeys.durationMs),
      ),
      isPendingAsync: isPendingAsync,
      asyncTaskId: asyncTaskId,
    );
  }

  static AsyncToolCompleted _decodeAsyncToolCompleted(
    Map<String, dynamic> map,
  ) {
    final String taskId = _readString(map, FrbChatEventWireKeys.asyncTaskId) ??
        _readString(map, FrbChatEventWireKeys.taskId) ??
        _readStringOrEmpty(map, FrbChatEventWireKeys.callId);
    final bool succeeded = _readBool(map, FrbChatEventWireKeys.succeeded) ??
        !_readBoolOrFalse(map, FrbChatEventWireKeys.isError);
    return AsyncToolCompleted(
      taskId: taskId,
      callId: _readString(map, FrbChatEventWireKeys.callId),
      toolName: _readStringOrEmpty(map, FrbChatEventWireKeys.toolName),
      succeeded: succeeded,
      outputText: _readString(map, FrbChatEventWireKeys.text) ??
          _readStringOrEmpty(map, FrbChatEventWireKeys.outputText),
    );
  }

  static ContextCompacted _decodeContextCompacted(Map<String, dynamic> map) {
    return ContextCompacted(
      removedMessages: _readIntOrZero(
        map,
        FrbChatEventWireKeys.removedMessages,
      ),
      reclaimedBytes: _readIntOrZero(map, FrbChatEventWireKeys.reclaimedBytes),
      beforeTokens: _readIntOrZero(map, FrbChatEventWireKeys.beforeTokens),
      afterTokens: _readIntOrZero(map, FrbChatEventWireKeys.afterTokens),
      evictedTurns: _readIntOrZero(map, FrbChatEventWireKeys.evictedTurns),
      preservedBookmarksCount: _readIntOrZero(
        map,
        FrbChatEventWireKeys.preservedBookmarksCount,
      ),
      preservedUserPromptsCount: _readIntOrZero(
        map,
        FrbChatEventWireKeys.preservedUserPromptsCount,
      ),
      summaryPreview: _readString(map, FrbChatEventWireKeys.summaryPreview) ??
          _readStringOrEmpty(map, FrbChatEventWireKeys.summary),
    );
  }

  static TurnCompleted _decodeTurnDone(Map<String, dynamic> map) {
    final Object? rawHeatmap =
        map[FrbChatEventWireKeys.expertActivationHeatmap];
    final List<List<int>> heatmap = rawHeatmap is List<Object?>
        ? rawHeatmap
            .whereType<List<Object?>>()
            .map(
              (List<Object?> row) => row
                  .whereType<num>()
                  .map((num n) => n.toInt())
                  .toList(growable: false),
            )
            .toList(growable: false)
        : const <List<int>>[];
    final Object? rawTimings = map[FrbChatEventWireKeys.layerTimings];
    final List<LayerTimingBreakdownModel> timings = rawTimings is List<Object?>
        ? rawTimings
            .whereType<Map<String, dynamic>>()
            .map(
              (Map<String, dynamic> entry) => LayerTimingBreakdownModel(
                layerIdx: _readIntOrZero(entry, FrbChatEventWireKeys.layerIdx),
                attentionUs: _readIntOrZero(
                  entry,
                  FrbChatEventWireKeys.attentionUs,
                ),
                moeRoutingUs: _readIntOrZero(
                  entry,
                  FrbChatEventWireKeys.moeRoutingUs,
                ),
                moeDispatchUs: _readIntOrZero(
                  entry,
                  FrbChatEventWireKeys.moeDispatchUs,
                ),
                repairIoUs: _readIntOrZero(
                  entry,
                  FrbChatEventWireKeys.repairIoUs,
                ),
              ),
            )
            .toList(growable: false)
        : const <LayerTimingBreakdownModel>[];
    return TurnCompleted(
      promptTokens: _readIntOrZero(map, FrbChatEventWireKeys.promptTokens),
      completionTokens: _readIntOrZero(
        map,
        FrbChatEventWireKeys.completionTokens,
      ),
      tokensPerSecond: _readDoubleOrZero(
        map,
        FrbChatEventWireKeys.tokensPerSecond,
      ),
      ttftMs: _readDoubleOrZero(map, FrbChatEventWireKeys.ttftMs),
      peakRssBytes: _readInt(map, FrbChatEventWireKeys.peakRssBytes),
      peakVramBytes: _readInt(map, FrbChatEventWireKeys.peakVramBytes),
      modelId: _readString(map, FrbChatEventWireKeys.modelId),
      toolCallsCount: _readInt(map, FrbChatEventWireKeys.toolCallsCount),
      weightsFormat: _readString(map, FrbChatEventWireKeys.weightsFormat),
      expertsLoadedFromDiskCount: _readInt(
        map,
        FrbChatEventWireKeys.expertsLoadedFromDiskCount,
      ),
      bytesStreamedFromDisk: _readInt(
        map,
        FrbChatEventWireKeys.bytesStreamedFromDisk,
      ),
      expertActivationHeatmap: heatmap,
      layerTimings: timings,
    );
  }

  static ConversationSummaryUpdated _decodeConversationSummaryUpdated(
    Map<String, dynamic> map,
  ) {
    final Map<String, dynamic>? parsedSummary = _tryDecodeJsonObject(
      _readString(map, FrbChatEventWireKeys.argumentsJson),
      FrbChatEventWireDefaults.nonJsonSummaryLog,
    );
    return ConversationSummaryUpdated(
      title: _readString(map, FrbChatEventWireKeys.text) ??
          _readStringOrEmpty(map, FrbChatEventWireKeys.summary),
      summaryPreview: _readString(map, FrbChatEventWireKeys.summaryPreview),
      summaryJson: parsedSummary,
    );
  }

  static TurnLivePhaseChanged _decodeLivePhaseChanged(
    Map<String, dynamic> map,
  ) {
    final LiveRuntimePhaseKind kind = LiveRuntimePhaseKind.fromWire(
      _readString(map, FrbChatEventWireKeys.phaseKind),
    );
    final bool isDegraded = _readBool(
          map,
          FrbChatEventWireKeys.isDegradedOrRetrying,
        ) ??
        kind.isServerRetryOrDegraded;
    final String badge = _readString(map, FrbChatEventWireKeys.badgeLabel) ??
        kind.defaultBadgeLabel;
    final String familyBadge = _readStringOrEmpty(
      map,
      FrbChatEventWireKeys.familyBadgeLabel,
    );
    final String compositeBadge =
        _readString(map, FrbChatEventWireKeys.compositeBadgeLabel) ??
            FrbChatEventWireDefaults.compositeBadge(familyBadge, badge);
    final String statusLine = _readString(map, FrbChatEventWireKeys.text) ??
        _readString(map, FrbChatEventWireKeys.statusLine) ??
        badge;
    return TurnLivePhaseChanged(
      LiveRuntimePhaseSnapshot(
        modelId: _readStringOrEmpty(map, FrbChatEventWireKeys.modelId),
        runtimeFamily: _readString(map, FrbChatEventWireKeys.runtimeFamily) ??
            FrbRuntimeFamilyWire.localWeights.wireName,
        kind: kind,
        badgeLabel: badge,
        familyBadgeLabel: familyBadge,
        compositeBadgeLabel: compositeBadge,
        statusLine: statusLine,
        detail: _readString(map, FrbChatEventWireKeys.summary) ??
            _readString(map, FrbChatEventWireKeys.detail),
        cliLine: _readStringOrEmpty(map, FrbChatEventWireKeys.cliLine),
        isDegradedOrRetrying: isDegraded,
        retryAttempt: _readInt(map, FrbChatEventWireKeys.retryAttempt) ??
            _readInt(map, FrbChatEventWireKeys.attempt),
        maxRetryAttempts:
            _readInt(map, FrbChatEventWireKeys.maxRetryAttempts) ??
                _readInt(map, FrbChatEventWireKeys.maxAttempts),
        nextRetryInMs: _readInt(map, FrbChatEventWireKeys.nextRetryInMs),
      ),
    );
  }

  static Map<String, dynamic>? _tryDecodeJsonObject(
    String? rawJson,
    String Function(FormatException, StackTrace) formatErrorLog,
  ) {
    if (rawJson == null ||
        !rawJson.trim().startsWith(FrbChatEventWireDefaults.jsonObjectPrefix)) {
      return null;
    }
    try {
      final Object? decoded = jsonDecode(rawJson);
      if (decoded is Map<Object?, Object?>) {
        return Map<String, dynamic>.from(decoded);
      }
    } on FormatException catch (err, stackTrace) {
      debugPrint(formatErrorLog(err, stackTrace));
    }
    return null;
  }

  static void _collectMapEntries(
    List<Object?> items,
    List<Map<String, dynamic>> target,
  ) {
    for (final Object? item in items) {
      if (item is Map<Object?, Object?>) {
        target.add(Map<String, dynamic>.from(item));
      }
    }
  }

  static String? _readString(Map<String, dynamic> map, String key) =>
      map[key] as String?;

  static String _readStringOrEmpty(Map<String, dynamic> map, String key) =>
      map[key] as String? ?? FrbChatEventWireDefaults.emptyText;

  static int? _readInt(Map<String, dynamic> map, String key) =>
      (map[key] as num?)?.toInt();

  static int _readIntOrZero(Map<String, dynamic> map, String key) =>
      (map[key] as num?)?.toInt() ?? FrbChatEventWireDefaults.zeroInt;

  static double _readDoubleOrZero(Map<String, dynamic> map, String key) =>
      (map[key] as num?)?.toDouble() ?? FrbChatEventWireDefaults.zeroDouble;

  static bool? _readBool(Map<String, dynamic> map, String key) =>
      map[key] as bool?;

  static bool _readBoolOrFalse(Map<String, dynamic> map, String key) =>
      map[key] as bool? ?? false;

  static bool _readBoolOrTrue(Map<String, dynamic> map, String key) =>
      map[key] as bool? ?? true;

  static List<String> _readStringList(Map<String, dynamic> map, String key) {
    final Object? raw = map[key];
    return raw is List<Object?>
        ? raw.map<String>((Object? e) => e.toString()).toList(growable: false)
        : const <String>[];
  }
}
