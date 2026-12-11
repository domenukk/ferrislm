part of 'models.dart';

@freezed
sealed class QueueItemKind with _$QueueItemKind {
  const QueueItemKind._();

  /// Standard next turn prompt.
  const factory QueueItemKind.nextTurn() = QueueItemKind_NextTurn;

  /// Multi-step checklist step.
  const factory QueueItemKind.taskStep({
    /// Step index.
    required int stepIndex,

    /// Total steps.
    required int totalSteps,
  }) = QueueItemKind_TaskStep;
}

/// Mirror of [`QueueState`].
enum QueueState {
  /// Actively processing.
  active,

  /// Paused awaiting tool approval.
  pausedForApproval,

  /// Paused due to error.
  pausedOnError,
}

/// Mirror of [`QueuedMessageItem`].
class QueuedMessageItem {
  /// Item identifier.
  final String queueId;

  /// Queue item kind.
  final QueueItemKind kind;

  /// Text prompt.
  final String promptText;

  /// Attached file IDs.
  final List<String> attachmentIds;

  /// Creation timestamp in milliseconds.
  final PlatformInt64 createdAtMs;

  const QueuedMessageItem({
    required this.queueId,
    required this.kind,
    required this.promptText,
    required this.attachmentIds,
    required this.createdAtMs,
  });

  @override
  int get hashCode =>
      queueId.hashCode ^
      kind.hashCode ^
      promptText.hashCode ^
      attachmentIds.hashCode ^
      createdAtMs.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is QueuedMessageItem &&
          runtimeType == other.runtimeType &&
          queueId == other.queueId &&
          kind == other.kind &&
          promptText == other.promptText &&
          attachmentIds == other.attachmentIds &&
          createdAtMs == other.createdAtMs;
}

/// Mirror of [`Role`].
enum Role {
  /// System prompt.
  system,

  /// User input.
  user,

  /// Assistant response.
  assistant,

  /// Tool result.
  tool,
}

/// Mirror of [`RunPriority`].
enum RunPriority {
  /// High-priority foreground interactive user request.
  interactive,

  /// Medium-priority background task or speculative prefetch.
  background,

  /// Low-priority batch processing or auto-titling.
  bulk,
}

/// Mirror of [`RunSnapshot`].
class RunSnapshot {
  /// Unique run identifier.
  final RunId id;

  /// Associated turn identifier if attached to a conversational exchange.
  final TurnId? turnId;

  /// Run specification parameters.
  final RunSpec spec;

  /// Current lifecycle status.
  final RunStatus status;

  /// Creation timestamp (Unix epoch seconds).
  final BigInt createdAt;

  /// Last update timestamp (Unix epoch seconds).
  final BigInt updatedAt;

  /// Prompt tokens processed.
  final int promptTokens;

  /// Generated output tokens.
  final int completionTokens;

  /// Time to first token in milliseconds if recorded.
  final double? ttftMs;

  /// Decode throughput in tokens per second if recorded.
  final double? tokPerSec;

  /// Error diagnostic details if failed.
  final String? error;

  const RunSnapshot({
    required this.id,
    this.turnId,
    required this.spec,
    required this.status,
    required this.createdAt,
    required this.updatedAt,
    required this.promptTokens,
    required this.completionTokens,
    this.ttftMs,
    this.tokPerSec,
    this.error,
  });

  @override
  int get hashCode =>
      id.hashCode ^
      turnId.hashCode ^
      spec.hashCode ^
      status.hashCode ^
      createdAt.hashCode ^
      updatedAt.hashCode ^
      promptTokens.hashCode ^
      completionTokens.hashCode ^
      ttftMs.hashCode ^
      tokPerSec.hashCode ^
      error.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is RunSnapshot &&
          runtimeType == other.runtimeType &&
          id == other.id &&
          turnId == other.turnId &&
          spec == other.spec &&
          status == other.status &&
          createdAt == other.createdAt &&
          updatedAt == other.updatedAt &&
          promptTokens == other.promptTokens &&
          completionTokens == other.completionTokens &&
          ttftMs == other.ttftMs &&
          tokPerSec == other.tokPerSec &&
          error == other.error;
}

/// Mirror of [`RunSpec`].
class RunSpec {
  /// Target conversation identifier.
  final ConversationId conversation;

  /// Target branch identifier.
  final BranchId branch;

  /// Bound backend and model pair.
  final ModelRef model;

  /// Initial scheduling priority class.
  final RunPriority priority;

  /// Session execution mode.
  final SessionExecutionMode mode;

  /// Optional parent run identifier forming the swarm run tree.
  final RunId? parent;

  /// Optional override to enable or disable reasoning/thinking for this specific turn.
  final bool? enableThinkingOverride;

  const RunSpec({
    required this.conversation,
    required this.branch,
    required this.model,
    required this.priority,
    required this.mode,
    this.parent,
    this.enableThinkingOverride,
  });

  @override
  int get hashCode =>
      conversation.hashCode ^
      branch.hashCode ^
      model.hashCode ^
      priority.hashCode ^
      mode.hashCode ^
      parent.hashCode ^
      enableThinkingOverride.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is RunSpec &&
          runtimeType == other.runtimeType &&
          conversation == other.conversation &&
          branch == other.branch &&
          model == other.model &&
          priority == other.priority &&
          mode == other.mode &&
          parent == other.parent &&
          enableThinkingOverride == other.enableThinkingOverride;
}

@freezed
sealed class RunStatus with _$RunStatus {
  const RunStatus._();

  /// Run is admitted but waiting in scheduler admission queue.
  const factory RunStatus.queued({
    /// 0-based position in queue.
    required int position,
  }) = RunStatus_Queued;

  /// Actively executing prefill or decode generation.
  const factory RunStatus.running() = RunStatus_Running;

  /// Suspended during tool execution idle gap.
  const factory RunStatus.yielded({
    /// Optional estimated idle duration in milliseconds.
    BigInt? expectedIdleMs,
  }) = RunStatus_Yielded;

  /// Cleanly finished all generation steps.
  const factory RunStatus.completed() = RunStatus_Completed;

  /// Cancelled cleanly on request with preserved partial transcript.
  const factory RunStatus.stopped() = RunStatus_Stopped;

  /// Terminated abnormally with an error explanation.
  const factory RunStatus.failed({
    /// Error description.
    required String reason,
  }) = RunStatus_Failed;
}

/// Mirror of [`SessionExecutionMode`]; must list every variant of the mirrored enum.
enum SessionExecutionMode {
  /// Full persistence, app-local auto-approval, interactive popups for external files/shell.
  standard,

  /// Zero disk persistence (RAM-only), disk-mutating tools denied.
  anonymous,

  /// Auto-approves operations while enforcing hard denylist guardrails.
  yolo,

  /// Plan mode (read-only exploration).
  planReadOnly,
}

/// Mirror of [`SessionState`].
class SessionState {
  /// Currently focused conversation ID, if any.
  final ConversationId? activeConversationId;

  /// DOM or scroll anchor to restore viewport position.
  final String? scrollAnchor;

  /// Uncommitted draft text in the composer input box.
  final String composerDraft;

  /// Queued prompt backlog messages waiting to be sent.
  final List<String> backlog;

  /// Model identifier override active for this session.
  final String? modelOverride;

  /// Session execution mode override (Standard, Autonomous, YOLO, Anonymous).
  final SessionExecutionMode? sessionModeOverride;

  /// Serialized layout configuration for the workbench / split panes.
  final String? workbenchLayout;

  /// Turn in flight when the session was persisted, if any.
  final InFlightTurnRef? inFlight;

  const SessionState({
    this.activeConversationId,
    this.scrollAnchor,
    required this.composerDraft,
    required this.backlog,
    this.modelOverride,
    this.sessionModeOverride,
    this.workbenchLayout,
    this.inFlight,
  });

  @override
  int get hashCode =>
      activeConversationId.hashCode ^
      scrollAnchor.hashCode ^
      composerDraft.hashCode ^
      backlog.hashCode ^
      modelOverride.hashCode ^
      sessionModeOverride.hashCode ^
      workbenchLayout.hashCode ^
      inFlight.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is SessionState &&
          runtimeType == other.runtimeType &&
          activeConversationId == other.activeConversationId &&
          scrollAnchor == other.scrollAnchor &&
          composerDraft == other.composerDraft &&
          backlog == other.backlog &&
          modelOverride == other.modelOverride &&
          sessionModeOverride == other.sessionModeOverride &&
          workbenchLayout == other.workbenchLayout &&
          inFlight == other.inFlight;
}

/// Mirror of [`StatsFrame`].
class StatsFrame {
  /// Generation throughput in tokens per second.
  final double tokensPerSecond;

  /// Time to first token in milliseconds.
  final double ttftMs;

  /// Inter-token latency in milliseconds.
  final double interTokenLatencyMs;

  /// Median inter-token latency in milliseconds (p50).
  final double interTokenLatencyP50Ms;

  /// 95th-percentile inter-token latency in milliseconds (p95).
  final double interTokenLatencyP95Ms;

  /// Prefill throughput in tokens per second.
  final double prefillTokensPerSecond;

  /// Number of active sessions.
  final BigInt activeSessions;

  /// Queue depth of pending requests.
  final BigInt queueDepth;

  /// Prompt tokens ingested in the most recent turn.
  final int turnTokensIn;

  /// Completion tokens generated in the most recent turn.
  final int turnTokensOut;

  /// Total tokens processed in the most recent turn.
  final int turnTokensTotal;

  /// Cumulative prompt tokens in the current conversation.
  final int convTokensIn;

  /// Cumulative completion tokens in the current conversation.
  final int convTokensOut;

  /// Cumulative total tokens in the current conversation.
  final int convTokensTotal;

  /// Lifetime prompt tokens processed across all conversations.
  final BigInt lifetimeTokensIn;

  /// Lifetime completion tokens processed across all conversations.
  final BigInt lifetimeTokensOut;

  /// Lifetime total tokens processed across all conversations.
  final BigInt lifetimeTokensTotal;

  /// Active context tokens in use.
  final int contextUsed;

  /// Context window limit/budget in tokens.
  final dynamic contextBudget;

  /// Number of context compaction events executed.
  final int compactionCount;

  /// Cumulative memory reclaimed by compactions in bytes.
  final BigInt memoryReclaimedBytes;

  /// Current host process peak RSS in bytes.
  final BigInt hostRssBytes;

  const StatsFrame({
    required this.tokensPerSecond,
    required this.ttftMs,
    required this.interTokenLatencyMs,
    required this.interTokenLatencyP50Ms,
    required this.interTokenLatencyP95Ms,
    required this.prefillTokensPerSecond,
    required this.activeSessions,
    required this.queueDepth,
    required this.turnTokensIn,
    required this.turnTokensOut,
    required this.turnTokensTotal,
    required this.convTokensIn,
    required this.convTokensOut,
    required this.convTokensTotal,
    required this.lifetimeTokensIn,
    required this.lifetimeTokensOut,
    required this.lifetimeTokensTotal,
    required this.contextUsed,
    required this.contextBudget,
    required this.compactionCount,
    required this.memoryReclaimedBytes,
    required this.hostRssBytes,
  });

  @override
  int get hashCode =>
      tokensPerSecond.hashCode ^
      ttftMs.hashCode ^
      interTokenLatencyMs.hashCode ^
      interTokenLatencyP50Ms.hashCode ^
      interTokenLatencyP95Ms.hashCode ^
      prefillTokensPerSecond.hashCode ^
      activeSessions.hashCode ^
      queueDepth.hashCode ^
      turnTokensIn.hashCode ^
      turnTokensOut.hashCode ^
      turnTokensTotal.hashCode ^
      convTokensIn.hashCode ^
      convTokensOut.hashCode ^
      convTokensTotal.hashCode ^
      lifetimeTokensIn.hashCode ^
      lifetimeTokensOut.hashCode ^
      lifetimeTokensTotal.hashCode ^
      contextUsed.hashCode ^
      contextBudget.hashCode ^
      compactionCount.hashCode ^
      memoryReclaimedBytes.hashCode ^
      hostRssBytes.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is StatsFrame &&
          runtimeType == other.runtimeType &&
          tokensPerSecond == other.tokensPerSecond &&
          ttftMs == other.ttftMs &&
          interTokenLatencyMs == other.interTokenLatencyMs &&
          interTokenLatencyP50Ms == other.interTokenLatencyP50Ms &&
          interTokenLatencyP95Ms == other.interTokenLatencyP95Ms &&
          prefillTokensPerSecond == other.prefillTokensPerSecond &&
          activeSessions == other.activeSessions &&
          queueDepth == other.queueDepth &&
          turnTokensIn == other.turnTokensIn &&
          turnTokensOut == other.turnTokensOut &&
          turnTokensTotal == other.turnTokensTotal &&
          convTokensIn == other.convTokensIn &&
          convTokensOut == other.convTokensOut &&
          convTokensTotal == other.convTokensTotal &&
          lifetimeTokensIn == other.lifetimeTokensIn &&
          lifetimeTokensOut == other.lifetimeTokensOut &&
          lifetimeTokensTotal == other.lifetimeTokensTotal &&
          contextUsed == other.contextUsed &&
          contextBudget == other.contextBudget &&
          compactionCount == other.compactionCount &&
          memoryReclaimedBytes == other.memoryReclaimedBytes &&
          hostRssBytes == other.hostRssBytes;
}

/// Mirror of [`SwarmActivitySummary`].
class SwarmActivitySummary {
  /// Number of runs currently in flight (`Running`, `Queued`, or `Yielded`).
  final int activeRuns;

  /// Number of runs waiting in the admission queue (`Queued`).
  final int queuedRuns;

  /// Aggregate decode throughput (`tok/s`) summed across all `Running` agents.
  final double aggregateTokPerSec;

  /// Mean time-to-first-token (`ms`) across active runs that have recorded TTFT.
  final double? meanTtftMs;

  /// Pre-formatted human-readable pill label.
  final String displayLabel;

  const SwarmActivitySummary({
    required this.activeRuns,
    required this.queuedRuns,
    required this.aggregateTokPerSec,
    this.meanTtftMs,
    required this.displayLabel,
  });

  @override
  int get hashCode =>
      activeRuns.hashCode ^
      queuedRuns.hashCode ^
      aggregateTokPerSec.hashCode ^
      meanTtftMs.hashCode ^
      displayLabel.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is SwarmActivitySummary &&
          runtimeType == other.runtimeType &&
          activeRuns == other.activeRuns &&
          queuedRuns == other.queuedRuns &&
          aggregateTokPerSec == other.aggregateTokPerSec &&
          meanTtftMs == other.meanTtftMs &&
          displayLabel == other.displayLabel;
}
