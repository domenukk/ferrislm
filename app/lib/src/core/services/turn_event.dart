import '../../features/chat/models/message_stats.dart';
import '../../features/tool/models/config_change_preview.dart';

/// Typed, backend-agnostic events emitted while an assistant turn executes.
///
/// The UI layer consumes only this contract. Every [BackendService]
/// implementation — native Rust FFI, remote, or mock — is responsible for
/// translating its transport-specific representation into these events, so no
/// widget or provider ever inspects a transport type.
sealed class TurnEvent {
  const TurnEvent();
}

/// The backend accepted the turn and started generating [messageId].
final class TurnStarted extends TurnEvent {
  /// Identifier of the turn, used to cancel it.
  final String turnId;

  /// Identifier of the assistant message being generated.
  final String messageId;

  const TurnStarted({required this.turnId, required this.messageId});
}

/// The turn is waiting for engine capacity at [position] in the queue.
final class TurnQueued extends TurnEvent {
  /// Zero-based position in the admission queue.
  final int position;

  const TurnQueued({required this.position});
}

/// A chunk of visible assistant answer text.
final class TextDelta extends TurnEvent {
  /// Text appended to the assistant message.
  final String text;

  const TextDelta(this.text);
}

/// A chunk of assistant reasoning (chain-of-thought) text.
final class ReasoningDelta extends TurnEvent {
  /// Text appended to the reasoning trace.
  final String text;

  const ReasoningDelta(this.text);
}

/// The assistant invoked a tool.
final class ToolCallStarted extends TurnEvent {
  /// Identifier correlating this call with its [ToolCallCompleted].
  final String callId;

  /// Name of the invoked tool.
  final String toolName;

  /// Raw JSON arguments as produced by the model.
  final String argumentsJson;

  const ToolCallStarted({
    required this.callId,
    required this.toolName,
    required this.argumentsJson,
  });
}

/// A tool invocation requires explicit user authorization before running.
final class ToolApprovalRequested extends TurnEvent {
  /// Identifier used to answer the request.
  final String approvalId;

  /// Name of the tool awaiting authorization.
  final String toolName;

  /// Human-readable rendering of the proposed arguments.
  final String formattedArguments;

  /// Optional configuration change diff preview (`L69.F.2`).
  final ConfigChangePreview? configPreview;

  /// Optional required permission level (`L85.D.1`).
  final String? permission;

  const ToolApprovalRequested({
    required this.approvalId,
    required this.toolName,
    required this.formattedArguments,
    this.configPreview,
    this.permission,
  });
}

/// A tool invocation finished executing or promoted to `PendingAsync` (`L81.G`).
final class ToolCallCompleted extends TurnEvent {
  /// Identifier of the originating [ToolCallStarted].
  final String callId;

  /// Whether the tool reported success.
  final bool succeeded;

  /// Short text preview of the tool output.
  final String resultPreview;

  /// Wall-clock execution time.
  final Duration duration;

  /// Whether the tool call was promoted to background execution (`PendingAsync`, `L81.G`).
  final bool isPendingAsync;

  /// Background `AsyncTaskId` handle when promoted to `PendingAsync` (`L81.G`).
  final String? asyncTaskId;

  const ToolCallCompleted({
    required this.callId,
    required this.succeeded,
    required this.resultPreview,
    required this.duration,
    this.isPendingAsync = false,
    this.asyncTaskId,
  });
}

/// A background `PendingAsync` tool invocation finished and delivered
/// `AgentInboxMessage::AsyncToolCompleted` (`L81.G`).
final class AsyncToolCompleted extends TurnEvent {
  /// Background `AsyncTaskId` handle (`e.g. task_0001`).
  final String taskId;

  /// Originating tool call identifier, if known.
  final String? callId;

  /// Name of the tool that completed in the background.
  final String toolName;

  /// Whether the background task succeeded (`!is_error`).
  final bool succeeded;

  /// Output text or error message returned by the background task.
  final String outputText;

  const AsyncToolCompleted({
    required this.taskId,
    required this.toolName,
    required this.succeeded,
    required this.outputText,
    this.callId,
  });
}

/// Older messages were summarized out of the prompt window.
final class ContextCompacted extends TurnEvent {
  /// Count of messages evicted from the prompt.
  final int removedMessages;

  /// Prompt bytes reclaimed by the compaction.
  final int reclaimedBytes;

  /// Token count before compaction.
  final int beforeTokens;

  /// Token count after compaction.
  final int afterTokens;

  /// Number of evicted turns.
  final int evictedTurns;

  /// Count of bookmarks preserved in the summary node.
  final int preservedBookmarksCount;

  /// Count of key user prompts retained in the summary node.
  final int preservedUserPromptsCount;

  /// Preview of the rolling compaction summary.
  final String summaryPreview;

  const ContextCompacted({
    required this.removedMessages,
    required this.reclaimedBytes,
    this.beforeTokens = 0,
    this.afterTokens = 0,
    this.evictedTurns = 0,
    this.preservedBookmarksCount = 0,
    this.preservedUserPromptsCount = 0,
    this.summaryPreview = '',
  });
}

/// Live inference telemetry sampled during the turn.
final class TurnStatsSampled extends TurnEvent {
  /// Decode throughput at the time of sampling.
  final double tokensPerSecond;

  /// Time to first token for the turn.
  final double ttftMs;

  /// Mean latency between emitted tokens.
  final double interTokenLatencyMs;

  const TurnStatsSampled({
    required this.tokensPerSecond,
    required this.ttftMs,
    required this.interTokenLatencyMs,
  });
}

/// The backend produced or refreshed the conversation title.
final class TitleGenerated extends TurnEvent {
  /// New conversation title.
  final String title;

  const TitleGenerated(this.title);
}

/// The turn finished successfully.
final class TurnCompleted extends TurnEvent {
  /// Tokens consumed by the prompt.
  final int promptTokens;

  /// Tokens produced by the assistant.
  final int completionTokens;

  /// Mean decode throughput across the turn.
  final double tokensPerSecond;

  /// Time to first token for the turn.
  final double ttftMs;

  /// Measured process RSS in bytes at turn completion.
  final int? peakRssBytes;

  /// Measured device VRAM allocation in bytes at turn completion.
  final int? peakVramBytes;

  /// Mounted model identifier reported by the backend.
  final String? modelId;

  /// Number of tool invocations executed during the turn.
  final int? toolCallsCount;

  /// Active model quantization format reported by the backend (`null` when unreported).
  final String? weightsFormat;

  /// Count of MoE experts streamed from NVMe/SSD during the turn (`null` when unreported).
  final int? expertsLoadedFromDiskCount;

  /// Total bytes streamed from disk during the turn (`null` when unreported).
  final int? bytesStreamedFromDisk;

  /// `[layer][expert]` routing-frequency matrix reported by the backend (empty when unreported).
  final List<List<int>> expertActivationHeatmap;

  /// Per-layer execution timing breakdown (empty when unreported).
  final List<LayerTimingBreakdownModel> layerTimings;

  const TurnCompleted({
    required this.promptTokens,
    required this.completionTokens,
    required this.tokensPerSecond,
    required this.ttftMs,
    this.peakRssBytes,
    this.peakVramBytes,
    this.modelId,
    this.toolCallsCount,
    this.weightsFormat,
    this.expertsLoadedFromDiskCount,
    this.bytesStreamedFromDisk,
    this.expertActivationHeatmap = const <List<int>>[],
    this.layerTimings = const <LayerTimingBreakdownModel>[],
  });
}

/// The turn resumed generation after an async wake-up or checkpoint recovery (`L80.H.1`).
final class TurnResumed extends TurnEvent {
  /// Identifier of the resumed turn.
  final String turnId;

  /// Identifier of the assistant message being resumed.
  final String messageId;

  const TurnResumed({required this.turnId, required this.messageId});
}

/// Streaming deltas for [turnId] have been committed to the durable store (`L80.H.1`).
final class TurnCommitted extends TurnEvent {
  /// Identifier of the committed turn.
  final String turnId;

  const TurnCommitted({required this.turnId});
}

/// Incremental stdout/stderr/progress line emitted by a running tool (`L80.H.1`).
final class ToolStreamChunk extends TurnEvent {
  /// Tool call identifier that emitted this chunk.
  final String callId;

  /// Zero-based sequence number of this chunk within [callId].
  final int seq;

  /// Streamed line text.
  final String text;

  /// Whether this chunk originated from stderr rather than stdout.
  final bool isStderr;

  const ToolStreamChunk({
    required this.callId,
    required this.seq,
    required this.text,
    this.isStderr = false,
  });
}

/// A previously requested tool approval [approvalId] was withdrawn (`L80.H.1`).
final class ApprovalWithdrawn extends TurnEvent {
  /// Identifier of the withdrawn approval request.
  final String approvalId;

  const ApprovalWithdrawn({required this.approvalId});
}

/// The agent suspended execution to ask the user an interactive question (`L80.H.1`, `L107.B.1`).
final class UserQuestionRequested extends TurnEvent {
  /// Unique question request identifier.
  final String questionId;

  /// Prompt presented to the user.
  final String question;

  /// Selectable options, if constrained.
  final List<String> options;

  /// Whether multiple options can be selected.
  final bool allowMultiple;

  /// Optional explanation of why the question is being asked.
  final String? contextWhy;

  /// Whether free-text answer input is permitted (`L85.D.1`).
  final bool? allowFreeText;

  /// Optional question timeout in milliseconds (`L85.D.1`).
  final int? timeoutMs;

  /// Optional multi-question batch specifications (`L107.B.1`).
  final List<Map<String, dynamic>> questions;

  const UserQuestionRequested({
    required this.questionId,
    required this.question,
    this.options = const <String>[],
    this.allowMultiple = false,
    this.contextWhy,
    this.allowFreeText,
    this.timeoutMs,
    this.questions = const <Map<String, dynamic>>[],
  });
}

/// Non-blocking user notice emitted by `NotifyUserTool` (`notify_user`) or `NotificationCoordinator` (`L107.A.1`).
final class TurnUserNotice extends TurnEvent {
  final String noticeId;
  final String severity;
  final String placement;
  final String title;
  final String message;
  final String dedupKey;
  final int occurrenceCount;
  final String? systemPriority;
  final String? conversationId;

  const TurnUserNotice({
    required this.noticeId,
    required this.severity,
    required this.placement,
    required this.title,
    required this.message,
    required this.dedupKey,
    this.occurrenceCount = 1,
    this.systemPriority,
    this.conversationId,
  });
}

/// High-frequency 10Hz inference telemetry pill update (`L80.H.1`).
final class InferenceTelemetry extends TurnEvent {
  /// Decode throughput in tokens/sec.
  final double tokensPerSecond;

  /// Time to first token in milliseconds.
  final double ttftMs;

  /// Mean inter-token latency in milliseconds.
  final double interTokenLatencyMs;

  /// Prompt tokens evaluated in the turn.
  final int promptTokens;

  const InferenceTelemetry({
    required this.tokensPerSecond,
    required this.ttftMs,
    required this.interTokenLatencyMs,
    this.promptTokens = 0,
  });
}

/// Subagent worktree merge detected overlapping edits requiring user resolution (`L80.H.1`).
final class ConflictResolutionRequired extends TurnEvent {
  /// Human-readable conflict summary.
  final String summary;

  /// Paths with conflicting edits.
  final List<String> conflictedPaths;

  const ConflictResolutionRequired({
    required this.summary,
    this.conflictedPaths = const <String>[],
  });
}

/// Lossless FFI event sink stall notification (`L80.H.1`).
final class EventLoss extends TurnEvent {
  /// Count of events dropped during the stall window.
  final int droppedEvents;

  /// Sequence number of the first dropped event.
  final int sinceSeq;

  const EventLoss({required this.droppedEvents, required this.sinceSeq});
}

/// Incremental text delta for an ephemeral `/btw` side query (`L80.H.1`).
final class BtwStreamDelta extends TurnEvent {
  /// Monotonic delta sequence number.
  final int seq;

  /// Ephemeral answer text snippet.
  final String text;

  const BtwStreamDelta({required this.seq, required this.text});
}

/// Structured progress update for a long-running operation (`L80.H.7`, `L85.D.1`).
final class TurnOperationProgress extends TurnEvent {
  /// Operation kind (`model_mount`, `download`, `quantize`, `prefill`, `compaction`).
  final String operation;

  /// Completed units (stages, bytes, tensors, or tokens).
  final int done;

  /// Total expected units.
  final int total;

  /// Whether the stage succeeded (`!stage.is_failed`).
  final bool succeeded;

  /// Stage name or failure description.
  final String stage;

  const TurnOperationProgress({
    required this.operation,
    required this.done,
    required this.total,
    required this.succeeded,
    required this.stage,
  });
}

/// Strongly-typed live execution & connection phase discriminator across
/// `OsSystem`, `LocalWeights`, and `CloudApi` (`§12.5`).
enum LiveRuntimePhaseKind {
  mountingWeights(
    wireName: 'mounting_weights',
    defaultBadgeLabel: 'Loading model…',
    isServerRetryOrDegraded: false,
  ),
  warmingUp(
    wireName: 'warming_up',
    defaultBadgeLabel: 'Warming up',
    isServerRetryOrDegraded: false,
  ),
  tokenizingPrompt(
    wireName: 'tokenizing_prompt',
    defaultBadgeLabel: 'Reading prompt',
    isServerRetryOrDegraded: false,
  ),
  restoringPrefix(
    wireName: 'restoring_prefix',
    defaultBadgeLabel: 'Cached',
    isServerRetryOrDegraded: false,
  ),
  prefillingKvCache(
    wireName: 'prefilling_kv_cache',
    defaultBadgeLabel: 'Reading prompt',
    isServerRetryOrDegraded: false,
  ),
  routingMoeExperts(
    wireName: 'routing_moe_experts',
    defaultBadgeLabel: 'Thinking…',
    isServerRetryOrDegraded: false,
  ),
  decodingTokens(
    wireName: 'decoding_tokens',
    defaultBadgeLabel: 'Generating',
    isServerRetryOrDegraded: false,
  ),
  compactingContext(
    wireName: 'compacting_context',
    defaultBadgeLabel: 'Compacting',
    isServerRetryOrDegraded: false,
  ),
  preAgentTriage(
    wireName: 'pre_agent_triage',
    defaultBadgeLabel: 'Routing',
    isServerRetryOrDegraded: false,
  ),
  osNpuInferring(
    wireName: 'os_npu_inferring',
    defaultBadgeLabel: 'Built-in model',
    isServerRetryOrDegraded: false,
  ),
  connectingToServer(
    wireName: 'connecting_to_server',
    defaultBadgeLabel: 'Connecting…',
    isServerRetryOrDegraded: false,
  ),
  serverBackoffRetry(
    wireName: 'server_backoff_retry',
    defaultBadgeLabel: 'Retrying',
    isServerRetryOrDegraded: true,
  ),
  serverRateLimited(
    wireName: 'server_rate_limited',
    defaultBadgeLabel: 'Rate limited',
    isServerRetryOrDegraded: true,
  ),
  serverFailoverToLocal(
    wireName: 'server_failover_to_local',
    defaultBadgeLabel: 'On-device',
    isServerRetryOrDegraded: true,
  ),
  serverUnreachable(
    wireName: 'server_unreachable',
    defaultBadgeLabel: 'Offline',
    isServerRetryOrDegraded: true,
  ),
  executingTool(
    wireName: 'executing_tool',
    defaultBadgeLabel: 'Running tool',
    isServerRetryOrDegraded: false,
  ),
  spawningSubagent(
    wireName: 'spawning_subagent',
    defaultBadgeLabel: 'Starting subagent',
    isServerRetryOrDegraded: false,
  ),
  awaitingSubagent(
    wireName: 'awaiting_subagent',
    defaultBadgeLabel: 'Waiting for subagent',
    isServerRetryOrDegraded: false,
  ),
  completed(
    wireName: 'completed',
    defaultBadgeLabel: 'Done',
    isServerRetryOrDegraded: false,
  );

  final String wireName;
  final String defaultBadgeLabel;
  final bool isServerRetryOrDegraded;

  const LiveRuntimePhaseKind({
    required this.wireName,
    required this.defaultBadgeLabel,
    required this.isServerRetryOrDegraded,
  });

  static LiveRuntimePhaseKind fromWire(String? raw) {
    final normalized = (raw ?? '').trim().toLowerCase();
    for (final candidate in LiveRuntimePhaseKind.values) {
      if (candidate.wireName == normalized) {
        return candidate;
      }
    }
    return LiveRuntimePhaseKind.tokenizingPrompt;
  }
}

/// Unified snapshot of the live underlying execution or connection state (`§12.5`).
///
/// All display strings (`badgeLabel`, `familyBadgeLabel`, `compositeBadgeLabel`,
/// `statusLine`, `detail`, and `cliLine`) are computed in the Rust layer
/// (`flm_chat::turn::LivePhaseSnapshot`).
final class LiveRuntimePhaseSnapshot {
  final String modelId;
  final String runtimeFamily;
  final LiveRuntimePhaseKind kind;
  final String badgeLabel;
  final String familyBadgeLabel;
  final String compositeBadgeLabel;
  final String statusLine;
  final String? detail;
  final String cliLine;
  final bool isDegradedOrRetrying;
  final int? retryAttempt;
  final int? maxRetryAttempts;
  final int? nextRetryInMs;

  const LiveRuntimePhaseSnapshot({
    required this.modelId,
    required this.runtimeFamily,
    required this.kind,
    required this.badgeLabel,
    required this.statusLine,
    this.familyBadgeLabel = '',
    this.compositeBadgeLabel = '',
    this.detail,
    this.cliLine = '',
    this.isDegradedOrRetrying = false,
    this.retryAttempt,
    this.maxRetryAttempts,
    this.nextRetryInMs,
  });

  /// Synthesizes a [LiveRuntimePhaseSnapshot] from a [TurnOperationProgress] event.
  factory LiveRuntimePhaseSnapshot.fromOperationProgress(
    TurnOperationProgress event, {
    String modelId = '',
    String runtimeFamily = 'local_weights',
  }) {
    final op = event.operation.trim().toLowerCase();
    if (op.contains('prefill')) {
      final status = event.total > 0
          ? 'Reading prompt (${event.done}/${event.total} tokens)'
          : 'Reading prompt (${event.done} tokens)';
      return LiveRuntimePhaseSnapshot(
        modelId: modelId,
        runtimeFamily: runtimeFamily,
        kind: LiveRuntimePhaseKind.prefillingKvCache,
        badgeLabel: 'Reading prompt',
        statusLine: status,
      );
    }
    if (op.contains('mount')) {
      final status = event.total > 0
          ? 'Loading model… (${event.done}/${event.total})'
          : 'Loading model…';
      return LiveRuntimePhaseSnapshot(
        modelId: modelId,
        runtimeFamily: runtimeFamily,
        kind: LiveRuntimePhaseKind.mountingWeights,
        badgeLabel: 'Loading',
        statusLine: status,
      );
    }
    if (op.contains('compact')) {
      return LiveRuntimePhaseSnapshot(
        modelId: modelId,
        runtimeFamily: runtimeFamily,
        kind: LiveRuntimePhaseKind.compactingContext,
        badgeLabel: 'Compacting',
        statusLine:
            'Compacting context (${event.done} → ${event.total} tokens)',
      );
    }
    return LiveRuntimePhaseSnapshot(
      modelId: modelId,
      runtimeFamily: runtimeFamily,
      kind: LiveRuntimePhaseKind.tokenizingPrompt,
      badgeLabel: event.stage.isNotEmpty ? event.stage : 'Processing',
      statusLine: event.total > 0
          ? '${event.stage} (${event.done}/${event.total})'
          : event.stage,
    );
  }
}

/// Real-time execution or connection phase transition (`ChatEvent::LivePhaseChanged`).
final class TurnLivePhaseChanged extends TurnEvent {
  final LiveRuntimePhaseSnapshot snapshot;

  const TurnLivePhaseChanged(this.snapshot);
}

/// Live workspace terminal command block started (`ChatEvent::TerminalBlockStarted`).
final class TerminalBlockStarted extends TurnEvent {
  final int blockId;
  final String origin;
  final String command;
  final String cwd;

  const TerminalBlockStarted({
    required this.blockId,
    required this.origin,
    required this.command,
    required this.cwd,
  });
}

/// Live workspace terminal stdout/stderr chunk (`ChatEvent::TerminalOutputDelta`).
final class TerminalOutputDelta extends TurnEvent {
  final int blockId;
  final int seq;
  final String text;
  final bool isStderr;

  const TerminalOutputDelta({
    required this.blockId,
    required this.seq,
    required this.text,
    this.isStderr = false,
  });
}

/// Live workspace terminal command block completed (`ChatEvent::TerminalBlockFinished`).
final class TerminalBlockFinished extends TurnEvent {
  final int blockId;
  final String status;
  final int? durationMs;

  const TerminalBlockFinished({
    required this.blockId,
    required this.status,
    this.durationMs,
  });
}

/// Conversation summary/title metadata updated (`ChatEvent::ConversationSummaryUpdated`).
final class ConversationSummaryUpdated extends TurnEvent {
  final String title;
  final String? summaryPreview;
  final Map<String, dynamic>? summaryJson;

  const ConversationSummaryUpdated({
    required this.title,
    this.summaryPreview,
    this.summaryJson,
  });
}

/// Background attention alert emitted (`ChatEvent::AttentionAlert`).
final class AttentionAlert extends TurnEvent {
  final String preview;

  const AttentionAlert({required this.preview});
}

/// Multi-branch ensemble turn created (`ChatEvent::EnsembleTurnCreated`).
final class EnsembleTurnCreated extends TurnEvent {
  final String turnId;
  final String baseMessageId;
  final int branchCount;

  const EnsembleTurnCreated({
    required this.turnId,
    required this.baseMessageId,
    required this.branchCount,
  });
}

/// Multi-branch ensemble candidate branch updated (`ChatEvent::EnsembleBranchUpdated`).
final class EnsembleBranchUpdated extends TurnEvent {
  final String turnId;
  final String branchId;
  final double tokensPerSecond;
  final String summary;

  const EnsembleBranchUpdated({
    required this.turnId,
    required this.branchId,
    required this.tokensPerSecond,
    this.summary = '',
  });
}

/// Multi-branch ensemble turn resolved (`ChatEvent::EnsembleTurnResolved`).
final class EnsembleTurnResolved extends TurnEvent {
  final String turnId;
  final String resolutionKind;

  const EnsembleTurnResolved({
    required this.turnId,
    required this.resolutionKind,
  });
}

/// The turn aborted before completion.
final class TurnFailed extends TurnEvent {
  /// Human-readable failure description.
  final String message;

  const TurnFailed(this.message);
}

/// Failure descriptions every [BackendService] emits through [TurnFailed]
/// for conditions detected on the Dart side, before any backend is reached.
abstract final class TurnFailureMessages {
  /// `interruptAndSendNow` named a queue item that does not exist.
  static const String queuedMessageMissing =
      'No queued message with that id, so nothing was sent.';

  /// `regenerate` found no user prompt in the conversation to replay.
  static const String regenerateWithoutUserPrompt =
      'No user prompt to regenerate from in this conversation.';

  /// Prefix of the message emitted when a streamed inference chunk cannot be
  /// decoded; the decode detail is appended by [malformedStreamChunk].
  static const String malformedStreamChunkPrefix =
      'Inference stream sent a malformed chunk: ';

  /// Full message for a streamed chunk that failed to decode with [detail].
  static String malformedStreamChunk(String detail) =>
      '$malformedStreamChunkPrefix$detail';
}
