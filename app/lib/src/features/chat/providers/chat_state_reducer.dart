import '../../../core/constants/string_constants.dart';
import '../../../core/services/turn_event.dart';
import '../../../rust/api/mirror/errors.dart';
import '../../../rust/api/mirror/models.dart';
import '../../composer/providers/composer_token_counter.dart';
import '../../reasoning/models/reasoning_state.dart';
import '../../tool/models/tool_execution.dart';
import '../../tool/models/tool_lifecycle.dart';
import '../models/chat_message.dart';
import '../models/chat_state.dart';
import '../models/message_model_binding.dart';
import '../models/message_role.dart';
import '../models/message_stats.dart';
import 'chat_decision_queue.dart';

const int _kMaxEstimatedSlashMessageTokens = 1000000;
const String _kUnknownToolName = 'unknown';

final RegExp _kErrorPrefixPattern = RegExp(
  r'^(WebGpuWorkerException\(request \d+\)|Exception):\s*',
);

/// Extension methods for immutable state transformations on [ChatState].
extension ChatStateReducer on ChatState {
  int _findMessageIndex(String msgId) {
    if (messages.isEmpty) return -1;
    if (messages.last.id == msgId) return messages.length - 1;
    return messages.lastIndexWhere((m) => m.id == msgId);
  }

  /// Fast O(1) state update for streaming text, reasoning, and phase deltas that never
  /// alter tools, message failure flags, or settled message stats.
  ChatState _copyWithUnchangedDerivedCounters(
    List<ChatMessage> updated, {
    int? nextTotalTokens,
  }) =>
      copyWith(
        messages: updated,
        totalTokens: nextTotalTokens,
        toolsRevision: toolsRevision,
        failureRevision: failureRevision,
        settledTokens: settledTokens,
        totalToolsCount: totalToolsCount,
        hasFailedMessage: hasFailedMessage,
        hasTerminalIncompleteMessage: hasTerminalIncompleteMessage,
      );

  /// Fast O(1) state update when only tool execution records mutated on an existing message.
  ChatState _copyWithToolMutation(
    List<ChatMessage> updated, {
    int addedTools = 0,
  }) =>
      copyWith(
        messages: updated,
        totalTokens: totalTokens,
        toolsRevision: toolsRevision + 1,
        failureRevision: failureRevision,
        settledTokens: settledTokens,
        totalToolsCount: totalToolsCount + addedTools,
        hasFailedMessage: hasFailedMessage,
        hasTerminalIncompleteMessage: hasTerminalIncompleteMessage,
      );

  /// Updates whether [msgId] is waiting in the compute queue behind another conversation.
  ChatState setAwaitingCompute(String msgId, {required bool isAwaiting}) {
    final int idx = _findMessageIndex(msgId);
    if (idx < 0) return this;
    final target = messages[idx];
    if (target.isAwaitingCompute == isAwaiting) return this;
    final updated = List<ChatMessage>.of(messages);
    updated[idx] = target.copyWith(isAwaitingCompute: isAwaiting);
    return _copyWithUnchangedDerivedCounters(
      updated,
      nextTotalTokens: totalTokens,
    );
  }

  /// Updates the live underlying execution or connection phase on [msgId] (`§12.5`).
  ChatState setLivePhase(String msgId, LiveRuntimePhaseSnapshot snapshot) {
    final int idx = _findMessageIndex(msgId);
    if (idx < 0) return this;
    final target = messages[idx];
    final updated = List<ChatMessage>.of(messages);
    updated[idx] = target.copyWith(
      isAwaitingCompute: false,
      livePhase: snapshot,
    );
    return _copyWithUnchangedDerivedCounters(
      updated,
      nextTotalTokens: totalTokens,
    );
  }

  /// Appends streaming delta text to the message with [msgId].
  ChatState appendDelta(String msgId, String deltaText) {
    final int idx = _findMessageIndex(msgId);
    if (idx < 0) return this;
    final target = messages[idx];
    final bool wasEmptyCompleted = target.isEmptyCompleted;
    final updated = List<ChatMessage>.of(messages);
    final clearDegraded = target.livePhase?.isDegradedOrRetrying == true;
    final stoppedReasoning = target.reasoning.copyWith(isGenerating: false);
    final ChatMessage nextMsg = target.copyWith(
      content: '${target.content}$deltaText',
      isAwaitingCompute: false,
      reasoning: deltaText.trim().isEmpty
          ? stoppedReasoning
          : stoppedReasoning.closeSegment(),
      clearLivePhase: clearDegraded,
    );
    updated[idx] = nextMsg;
    if (wasEmptyCompleted != nextMsg.isEmptyCompleted) {
      return copyWith(
        messages: updated,
        totalTokens: totalTokens + 1,
        toolsRevision: toolsRevision,
        settledTokens: settledTokens,
        totalToolsCount: totalToolsCount,
      );
    }
    return _copyWithUnchangedDerivedCounters(
      updated,
      nextTotalTokens: totalTokens + 1,
    );
  }

  /// Appends a reasoning delta chunk to the message with [msgId].
  ChatState appendReasoning(
    String msgId,
    String reasoningChunk,
    Duration elapsed,
  ) {
    final int idx = _findMessageIndex(msgId);
    if (idx < 0) return this;
    final target = messages[idx];
    final current = target.reasoning;
    final clearDegraded = target.livePhase?.isDegradedOrRetrying == true;
    final updated = List<ChatMessage>.of(messages);
    updated[idx] = target.copyWith(
      isAwaitingCompute: false,
      clearLivePhase: clearDegraded,
      reasoning: current.copyWith(
        text: current.textWithChunk(reasoningChunk),
        tokenCount: current.tokenCount + 1,
        elapsedDuration: elapsed,
        isGenerating: true,
        isCollapsed: current.isCollapsed,
        isSegmentClosed: false,
      ),
    );
    return _copyWithUnchangedDerivedCounters(
      updated,
      nextTotalTokens: totalTokens + 1,
    );
  }

  /// Appends or updates a streaming tool execution call on the message with [msgId].
  ChatState appendTool(String msgId, ToolExecution tool) {
    final int idx = _findMessageIndex(msgId);
    if (idx < 0) return this;
    final target = messages[idx];
    final existingIdx = target.tools.indexWhere((t) => t.id == tool.id);
    final List<ToolExecution> nextTools;
    final int addedCount;
    if (existingIdx >= 0) {
      final existing = target.tools[existingIdx];
      final mergedName = (existing.name == _kUnknownToolName &&
              tool.name != _kUnknownToolName &&
              tool.name.isNotEmpty)
          ? tool.name
          : existing.name;
      final mergedArgs = '${existing.rawArgs}${tool.rawArgs}';
      nextTools = List<ToolExecution>.from(target.tools);
      nextTools[existingIdx] = existing.copyWith(
        name: mergedName,
        rawArgs: mergedArgs,
      );
      addedCount = 0;
    } else {
      nextTools = List<ToolExecution>.from(target.tools)..add(tool);
      addedCount = 1;
    }
    final updated = List<ChatMessage>.of(messages);
    updated[idx] = target.copyWith(
      isAwaitingCompute: false,
      tools: nextTools,
      reasoning: target.reasoning.closeSegment(),
    );
    return _copyWithToolMutation(updated, addedTools: addedCount);
  }

  /// Updates the tool result and marks it as done.
  ChatState updateTool(
    String msgId,
    String toolId,
    String preview,
    Duration duration,
  ) {
    final int idx = _findMessageIndex(msgId);
    if (idx < 0) return this;
    final target = messages[idx];
    final toolIdx = target.tools.indexWhere((t) => t.id == toolId);
    if (toolIdx < 0) return this;
    final nextTools = List<ToolExecution>.from(target.tools);
    nextTools[toolIdx] = nextTools[toolIdx].copyWith(
      lifecycle: ToolLifecycleState.done,
      resultPreview: preview,
      duration: duration,
    );
    final updated = List<ChatMessage>.of(messages);
    updated[idx] = target.copyWith(tools: nextTools);
    return _copyWithToolMutation(updated);
  }

  /// Marks a tool call finished or promoted to `PendingAsync`, recording success or failure (`L81.G`).
  ChatState completeTool(
    String msgId, {
    required String toolId,
    required bool succeeded,
    required String preview,
    required Duration duration,
    bool isPendingAsync = false,
    String? asyncTaskId,
  }) {
    final int idx = _findMessageIndex(msgId);
    if (idx < 0) return this;
    final target = messages[idx];
    final int toolIdx = target.tools.indexWhere((t) => t.id == toolId);
    final List<ToolExecution> nextTools =
        List<ToolExecution>.from(target.tools);
    final ToolLifecycleState nextLifecycle = isPendingAsync
        ? ToolLifecycleState.pendingAsync
        : (succeeded ? ToolLifecycleState.done : ToolLifecycleState.failed);
    if (toolIdx < 0) {
      nextTools.add(
        ToolExecution(
          id: toolId,
          name: _kUnknownToolName,
          rawArgs: '',
          lifecycle: nextLifecycle,
          resultPreview: preview,
          duration: duration,
          isError: isPendingAsync ? false : !succeeded,
          asyncTaskId: asyncTaskId,
        ),
      );
      final List<ChatMessage> updated = List<ChatMessage>.of(messages);
      updated[idx] = target.copyWith(
        tools: nextTools,
        reasoning: target.reasoning.closeSegment(),
      );
      return _copyWithToolMutation(updated, addedTools: 1);
    }
    final existingTool = nextTools[toolIdx];
    nextTools[toolIdx] = existingTool.copyWith(
      lifecycle: nextLifecycle,
      resultPreview: preview,
      duration: duration,
      isError: isPendingAsync ? false : !succeeded,
      asyncTaskId: asyncTaskId ?? existingTool.asyncTaskId,
    );
    final updated = List<ChatMessage>.of(messages);
    updated[idx] = target.copyWith(
      tools: nextTools,
      reasoning: target.reasoning.closeSegment(),
    );
    return _copyWithToolMutation(updated);
  }

  /// Resolves a `PendingAsync` tool card when `AgentInboxMessage::AsyncToolCompleted` arrives,
  /// updating the tool card's lifecycle without marking the active turn failed (`L81.G`).
  ChatState applyAsyncToolCompleted({
    required String taskId,
    String? callId,
    required String toolName,
    required bool succeeded,
    required String outputText,
  }) {
    bool anyMutated = false;
    final updated = messages.map((m) {
      final hasMatch = m.tools.any(
        (t) =>
            t.asyncTaskId == taskId ||
            t.id == taskId ||
            (callId != null && callId.isNotEmpty && t.id == callId),
      );
      if (!hasMatch) return m;
      anyMutated = true;
      final tools = m.tools.map((t) {
        final matches = t.asyncTaskId == taskId ||
            t.id == taskId ||
            (callId != null && callId.isNotEmpty && t.id == callId);
        if (!matches) return t;
        return t.copyWith(
          lifecycle:
              succeeded ? ToolLifecycleState.done : ToolLifecycleState.failed,
          resultPreview: outputText,
          isError: !succeeded,
        );
      }).toList();
      return m.copyWith(tools: tools);
    }).toList();
    if (!anyMutated) return this;
    return _copyWithToolMutation(updated);
  }

  /// Appends a live stdout/stderr stream line to the tool execution [toolId] on [msgId] (`L80.H.1`).
  ChatState appendToolStreamChunk(
    String msgId, {
    required String toolId,
    required String text,
    bool isStderr = false,
  }) {
    final int idx = _findMessageIndex(msgId);
    if (idx < 0) return this;
    final target = messages[idx];
    final line = ToolStreamLine(text: text, isStderr: isStderr);
    final existingIdx = target.tools.indexWhere((t) => t.id == toolId);
    final List<ToolExecution> nextTools;
    final int addedCount;
    if (existingIdx >= 0) {
      final existing = target.tools[existingIdx];
      final nextLines = List<ToolStreamLine>.from(existing.streamLines)
        ..add(line);
      nextTools = List<ToolExecution>.from(target.tools);
      nextTools[existingIdx] = existing.copyWith(streamLines: nextLines);
      addedCount = 0;
    } else {
      nextTools = List<ToolExecution>.from(target.tools)
        ..add(
          ToolExecution(
            id: toolId,
            name: toolId,
            rawArgs: '',
            lifecycle: ToolLifecycleState.running,
            streamLines: <ToolStreamLine>[line],
          ),
        );
      addedCount = 1;
    }
    final updated = List<ChatMessage>.of(messages);
    updated[idx] = target.copyWith(tools: nextTools);
    return _copyWithToolMutation(updated, addedTools: addedCount);
  }

  /// Marks reasoning generation finished when streaming deltas commit (`L80.H.1`).
  ChatState markTurnCommitted(String msgId) {
    final int idx = _findMessageIndex(msgId);
    if (idx < 0) return this;
    final target = messages[idx];
    if (!target.isAwaitingCompute && !target.reasoning.isGenerating) {
      return this;
    }
    final updated = List<ChatMessage>.of(messages);
    updated[idx] = target.copyWith(
      isAwaitingCompute: false,
      reasoning: target.reasoning.copyWith(isGenerating: false),
    );
    return _copyWithUnchangedDerivedCounters(
      updated,
      nextTotalTokens: totalTokens,
    );
  }

  /// Removes the withdrawn [approvalId] from [decisionQueue] (`L80.H.1`, `L107.C.1`).
  ChatState withdrawApproval(String approvalId) {
    if (approvalId.isEmpty) {
      return copyWith(clearApproval: true);
    }
    return removeApprovalDecision(approvalId);
  }

  /// Inserts a system message before [msgId] (or at the tail if [msgId] is not present).
  ChatState insertMessageBefore(String msgId, ChatMessage message) {
    final msgs = List<ChatMessage>.from(messages);
    final targetIdx = msgs.indexWhere((m) => m.id == msgId);
    if (targetIdx >= 0) {
      msgs.insert(targetIdx, message);
    } else {
      msgs.add(message);
    }
    return copyWith(messages: msgs);
  }

  /// Prepares [msgId] for streaming restart by clearing previous content, reasoning, and failure state.
  ChatState prepareStreamRestart(
    String msgId, {
    bool clearExistingOutput = true,
    MessageModelBinding? modelBinding,
  }) {
    final List<ChatMessage> updated = messages.map((ChatMessage m) {
      if (m.id != msgId) return m;
      if (clearExistingOutput && m.role.isAssistant) {
        return m.copyWith(
          content: '',
          reasoning: const ReasoningTrace(text: ''),
          tools: const <ToolExecution>[],
          modelBinding: modelBinding ?? m.modelBinding,
          failureReason: null,
          clearFailure: true,
          clearLivePhase: true,
          isStreaming: true,
        );
      }
      return m.copyWith(
        modelBinding: modelBinding ?? m.modelBinding,
        failureReason: null,
        clearFailure: true,
        isStreaming: true,
      );
    }).toList();
    return copyWith(
      messages: updated,
      isStreaming: true,
      clearError: true,
    );
  }

  /// Switches active sibling branch index for a message.
  ChatState switchBranch(String msgId, int branchIndex) {
    final updated = messages.map((m) {
      if (m.id == msgId &&
          branchIndex >= 0 &&
          branchIndex < m.siblingBranches.length) {
        return m.copyWith(activeBranchIndex: branchIndex);
      }
      return m;
    }).toList();
    return copyWith(messages: updated);
  }

  /// Deletes active branch for a message.
  ChatState deleteBranch(String msgId) {
    final updated = messages.map((m) {
      if (m.id == msgId && m.siblingBranches.length > 1) {
        final branches = List<String>.from(m.siblingBranches)
          ..removeAt(m.activeBranchIndex);
        return m.copyWith(siblingBranches: branches, activeBranchIndex: 0);
      }
      return m;
    }).toList();
    return copyWith(messages: updated);
  }

  /// Finalizes any active streaming assistant messages with backend-reported token metrics (`L174.E.2`).
  ///
  /// When [reportedStats] is `null`, `message.stats` is preserved as-is (`null` if unmeasured)
  /// without fabricating fallback durations, token counts, throughput, or quantization labels.
  ChatState finalizeActiveAssistant({
    required bool canContinue,
    required Duration elapsed,
    MessageStats? reportedStats,
    TurnExecutionStatus executionStatus = TurnExecutionStatus.completed,
    String? failureReason,
  }) {
    final List<ChatMessage> updated = messages.map((ChatMessage m) {
      if (m.isStreaming) {
        final MessageStats? stats = reportedStats != null
            ? reportedStats.copyWith(
                totalDuration: reportedStats.totalDuration > Duration.zero
                    ? reportedStats.totalDuration
                    : (elapsed > Duration.zero ? elapsed : Duration.zero),
                totalTokens: reportedStats.totalTokens > 0
                    ? reportedStats.totalTokens
                    : (reportedStats.promptTokens +
                        reportedStats.completionTokens),
                modelId: reportedStats.modelId ?? m.modelBinding?.modelId,
              )
            : m.stats;

        final bool producedNothing = m.content.trim().isEmpty &&
            m.reasoning.text.trim().isEmpty &&
            m.tools.isEmpty;
        final TurnExecutionStatus effectiveStatus = (producedNothing &&
                executionStatus != TurnExecutionStatus.stoppedByUser)
            ? TurnExecutionStatus.failed
            : executionStatus;
        final String? effectiveFailureReason = failureReason ??
            (effectiveStatus == TurnExecutionStatus.failed
                ? StringConstants.turnFailedDefaultMessage
                : null);

        return m.copyWith(
          isStreaming: false,
          isAwaitingCompute: false,
          executionStatus: effectiveStatus,
          failureReason: effectiveFailureReason,
          stats: stats,
          reasoning: m.reasoning.copyWith(isGenerating: false),
        );
      }
      return m;
    }).toList();

    final int computedTotalTokens =
        reportedStats?.totalTokens != null && reportedStats!.totalTokens > 0
            ? reportedStats.totalTokens
            : totalTokens;

    return copyWith(
      messages: updated,
      isStreaming: false,
      canContinue: canContinue,
      totalTokens: computedTotalTokens,
      clearActiveTurn: true,
    );
  }

  /// Appends a system slash-command feedback message to the transcript.
  ChatState appendSystemSlashMessage(String markdown) {
    final sysMsg = ChatMessage(
      id: 'slash_${DateTime.now().microsecondsSinceEpoch}',
      role: MessageRole.system,
      content: markdown,
      createdAt: DateTime.now(),
    );
    final updatedMessages = <ChatMessage>[...messages, sysMsg];
    final bool bridgeReady = ComposerTokenCounter.isBridgeReady;
    final int addedTokens = bridgeReady
        ? ComposerTokenCounter.countTokens(markdown)
            .clamp(1, _kMaxEstimatedSlashMessageTokens)
        : 0;
    final int syncedTokens = totalTokens > 0
        ? totalTokens + addedTokens
        : updatedMessages.fold<int>(
            0,
            (int sum, ChatMessage msg) =>
                sum +
                ((msg.stats?.totalTokens ?? 0) > 0
                    ? msg.stats!.totalTokens
                    : (bridgeReady
                        ? ComposerTokenCounter.countTokens(msg.content)
                            .clamp(1, _kMaxEstimatedSlashMessageTokens)
                        : 0)),
          );
    return copyWith(
      messages: updatedMessages,
      totalTokens: syncedTokens,
      clearError: true,
    );
  }

  static int _stepBackConversationalTurnsCount(
    List<ChatMessage> msgs,
    int turns,
  ) {
    int idx = msgs.length;
    for (int t = 0; t < turns && idx > 0; t++) {
      while (idx > 0 && msgs[idx - 1].role == MessageRole.system) {
        idx--;
      }
      if (idx <= 0) break;
      final ChatMessage tail = msgs[idx - 1];
      idx--;
      if (tail.role == MessageRole.assistant &&
          idx > 0 &&
          msgs[idx - 1].role == MessageRole.user) {
        idx--;
      }
    }
    return idx.clamp(0, msgs.length);
  }

  /// Truncates the tail of the transcript after `/undo`.
  ChatState applyUndoneMessages(int messageCount) {
    final int keep = messageCount <= 1
        ? _stepBackConversationalTurnsCount(messages, 1)
        : (messages.length - messageCount).clamp(0, messages.length).toInt();
    return copyWith(
      messages: messages.sublist(0, keep),
      clearError: true,
    );
  }

  /// Truncates the tail of the transcript and appends a rewind summary after `/rewind`.
  ChatState applyRewoundMessages(int turns, String mode, String summary) {
    final String normalizedMode = mode.trim().toLowerCase();
    final int keep = normalizedMode == 'code'
        ? messages.length
        : _stepBackConversationalTurnsCount(messages, turns);
    final rewoundMsg = ChatMessage(
      id: 'slash_rewind_${DateTime.now().microsecondsSinceEpoch}',
      role: MessageRole.system,
      content:
          'Rewound $turns ${turns == 1 ? 'turn' : 'turns'} [$mode]: $summary',
      createdAt: DateTime.now(),
    );
    return copyWith(
      messages: <ChatMessage>[...messages.sublist(0, keep), rewoundMsg],
      clearError: true,
    );
  }
}

/// Returns true when [error] represents a user-initiated turn cancellation (`ChatError.cancelled`)
/// rather than a backend or inference failure.
bool isTurnCancellationError(Object error) {
  if (error is ChatError_Cancelled) return true;
  final lower = error.toString().toLowerCase();
  return lower.contains('chaterror.cancelled') ||
      lower.contains('chaterror_cancelled') ||
      lower.contains('turn cancelled') ||
      lower.contains('canceled by user') ||
      lower.contains('cancelled by user');
}

/// Formats a backend or stream [error] into a concise, human-readable message,
/// returning `null` when the error is a normal user-initiated cancellation.
String? formatUserFacingChatError(Object error) {
  if (isTurnCancellationError(error)) return null;
  if (error is ChatError) {
    return switch (error) {
      ChatError_Cancelled() => null,
      ChatError_ModelNotReady(:final model) =>
        'Model "$model" is not ready. Select or load a model to continue.',
      ChatError_AttachmentTooLarge(:final size, :final max) =>
        'Attachment exceeds maximum size ($size / $max bytes).',
      ChatError_AttachmentNotFound(:final hash) =>
        'Attachment "$hash" could not be found.',
      ChatError_UnsupportedModality(
        :final model,
        :final modality,
        :final reason,
      ) =>
        'Model "$model" does not support $modality ($reason).',
      ChatError_ContextFull(:final used, :final budget) =>
        'Context window full ($used / $budget tokens). Run /compact or start a new chat.',
      ChatError_ToolDenied(:final tool) =>
        'Tool "${tool.field0}" execution was denied.',
      ChatError_BackendUnreachable(:final endpoint, :final reason) =>
        'Backend unreachable ($endpoint): $reason',
      ChatError_ConversationNotFound(:final id) =>
        'Conversation "${id.field0}" was not found.',
      ChatError_MessageNotFound(:final id) =>
        'Message "${id.field0}" was not found.',
      ChatError_NodeNotFound(:final id) => 'Node "${id.field0}" was not found.',
      ChatError_BranchNotFound(:final id) =>
        'Branch "${id.field0}" was not found.',
      ChatError_PresetNotFound(:final preset) =>
        'Preset "${preset.field0}" was not found.',
      ChatError_InvalidArgument(:final reason) => reason,
      ChatError_MalformedId(:final details) ||
      ChatError_Store(:final details) ||
      ChatError_Io(:final details) ||
      ChatError_Serialization(:final details) ||
      ChatError_BackendError(:final details) ||
      ChatError_DecryptionFailed(:final details) ||
      ChatError_InvalidKey(:final details) ||
      ChatError_Internal(:final details) ||
      ChatError_Config(:final details) ||
      ChatError_Vcs(:final details) =>
        details,
    };
  }
  final cleaned =
      error.toString().replaceFirst(_kErrorPrefixPattern, '').trim();
  return cleaned.isEmpty ? null : cleaned;
}

/// Converts a completed turn's usage metrics into a [MessageStats] snapshot.
MessageStats? buildReportedMessageStats(TurnCompleted? usage) {
  if (usage == null) return null;
  return MessageStats(
    tokensPerSecond: usage.tokensPerSecond,
    ttftMs: usage.ttftMs,
    promptTokens: usage.promptTokens,
    completionTokens: usage.completionTokens,
    totalTokens: usage.promptTokens + usage.completionTokens,
    modelId: usage.modelId,
    weightsFormat: usage.weightsFormat,
    peakRssBytes: usage.peakRssBytes,
    peakVramBytes: usage.peakVramBytes,
    expertsLoadedFromDiskCount: usage.expertsLoadedFromDiskCount,
    bytesStreamedFromDisk: usage.bytesStreamedFromDisk,
    expertActivationHeatmap: usage.expertActivationHeatmap,
    layerTimings: usage.layerTimings,
  );
}

/// Builds a live [StatsFrame] from sampled turn telemetry metrics.
StatsFrame buildSampledStatsFrame({
  required double tokensPerSecond,
  required double ttftMs,
  required double interTokenLatencyMs,
}) {
  return StatsFrame(
    tokensPerSecond: tokensPerSecond,
    ttftMs: ttftMs,
    interTokenLatencyMs: interTokenLatencyMs,
    interTokenLatencyP50Ms: interTokenLatencyMs,
    interTokenLatencyP95Ms: interTokenLatencyMs,
    prefillTokensPerSecond: 0.0,
    activeSessions: BigInt.from(1),
    queueDepth: BigInt.zero,
    turnTokensIn: 0,
    turnTokensOut: 0,
    turnTokensTotal: 0,
    convTokensIn: 0,
    convTokensOut: 0,
    convTokensTotal: 0,
    lifetimeTokensIn: BigInt.zero,
    lifetimeTokensOut: BigInt.zero,
    lifetimeTokensTotal: BigInt.zero,
    contextUsed: 0,
    contextBudget: 0,
    compactionCount: 0,
    memoryReclaimedBytes: BigInt.zero,
    hostRssBytes: BigInt.zero,
  );
}
