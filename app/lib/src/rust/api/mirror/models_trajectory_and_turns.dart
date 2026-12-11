part of 'models.dart';

/// Mirror of [`TrajectoryMessage`].
class TrajectoryMessage {
  /// Unique message identifier assigned by the Rust store.
  final MessageId id;

  /// Author role.
  final Role role;

  /// Ordered content parts (text, reasoning, tool calls, tool results).
  final List<ContentPart> content;

  /// Creation timestamp (Unix epoch seconds), if recorded.
  final BigInt? createdAtSecs;

  /// Model that produced the message (assistant turns only).
  final String? model;

  /// Completion token count recorded at turn end, if known.
  final int? completionTokenCount;

  /// Turn performance statistics recorded at turn end, if known.
  final TurnStats? stats;

  /// Turn execution status recorded on the tree node.
  final TurnExecutionStatus? executionStatus;

  /// Content-addressed attachments referenced by this message.
  final List<AttachmentRef> attachments;

  /// Branch identifiers of all sibling nodes sharing this node's parent (including itself).
  final List<BranchId> siblingBranches;

  /// Index of this node within `sibling_branches`.
  final BigInt activeSiblingIndex;

  /// Canonical effective token count for this message.
  final int effectiveTokens;

  /// Measured execution durations of the tool calls answered in this message.
  final List<ToolCallTiming> toolTimings;

  const TrajectoryMessage({
    required this.id,
    required this.role,
    required this.content,
    this.createdAtSecs,
    this.model,
    this.completionTokenCount,
    this.stats,
    this.executionStatus,
    required this.attachments,
    required this.siblingBranches,
    required this.activeSiblingIndex,
    required this.effectiveTokens,
    this.toolTimings = const <ToolCallTiming>[],
  });

  @override
  int get hashCode =>
      id.hashCode ^
      role.hashCode ^
      content.hashCode ^
      createdAtSecs.hashCode ^
      model.hashCode ^
      completionTokenCount.hashCode ^
      stats.hashCode ^
      executionStatus.hashCode ^
      attachments.hashCode ^
      siblingBranches.hashCode ^
      activeSiblingIndex.hashCode ^
      effectiveTokens.hashCode ^
      toolTimings.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is TrajectoryMessage &&
          runtimeType == other.runtimeType &&
          id == other.id &&
          role == other.role &&
          content == other.content &&
          createdAtSecs == other.createdAtSecs &&
          model == other.model &&
          completionTokenCount == other.completionTokenCount &&
          stats == other.stats &&
          executionStatus == other.executionStatus &&
          attachments == other.attachments &&
          siblingBranches == other.siblingBranches &&
          activeSiblingIndex == other.activeSiblingIndex &&
          effectiveTokens == other.effectiveTokens &&
          toolTimings == other.toolTimings;
}

/// Mirror of [`ToolCallTiming`].
class ToolCallTiming {
  /// Tool call identifier matching the `ToolCall` / `ToolResult` content parts.
  final ToolCallId id;

  /// Execution duration in milliseconds.
  final BigInt durationMs;

  const ToolCallTiming({
    required this.id,
    required this.durationMs,
  });

  @override
  int get hashCode => id.hashCode ^ durationMs.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ToolCallTiming &&
          runtimeType == other.runtimeType &&
          id == other.id &&
          durationMs == other.durationMs;
}

/// Mirror of [`TrajectoryPage`].
class TrajectoryPage {
  /// Messages in chronological order within `[start_index..end_index)`.
  final List<TrajectoryMessage> messages;

  /// Total number of messages in the active branch trajectory.
  final BigInt totalMessages;

  /// Inclusive start index of `messages` within the full trajectory.
  final BigInt startIndex;

  /// Exclusive end index of `messages` within the full trajectory.
  final BigInt endIndex;

  /// Whether older messages exist before `start_index`.
  final bool hasOlder;

  /// Index of every human prompt in the trajectory for the jump bar.
  final List<HumanPromptAnchor> humanPromptAnchors;

  /// Total context token count across this trajectory page.
  final int totalTokens;

  const TrajectoryPage({
    required this.messages,
    required this.totalMessages,
    required this.startIndex,
    required this.endIndex,
    required this.hasOlder,
    required this.humanPromptAnchors,
    required this.totalTokens,
  });

  @override
  int get hashCode =>
      messages.hashCode ^
      totalMessages.hashCode ^
      startIndex.hashCode ^
      endIndex.hashCode ^
      hasOlder.hashCode ^
      humanPromptAnchors.hashCode ^
      totalTokens.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is TrajectoryPage &&
          runtimeType == other.runtimeType &&
          messages == other.messages &&
          totalMessages == other.totalMessages &&
          startIndex == other.startIndex &&
          endIndex == other.endIndex &&
          hasOlder == other.hasOlder &&
          humanPromptAnchors == other.humanPromptAnchors &&
          totalTokens == other.totalTokens;
}

/// Mirror of [`TurnExecutionStatus`].
enum TurnExecutionStatus {
  /// Actively streaming.
  streaming,

  /// Finished cleanly.
  completed,

  /// Cancelled by user.
  stoppedByUser,

  /// Failed with error.
  failed,

  /// Interrupted by crash or policy degradation.
  interrupted,
}

/// Mirror of [`TurnQueueController`].
class TurnQueueController {
  /// Conversation owning this queue.
  final ConversationId conversationId;

  /// Queued items list.
  final List<QueuedMessageItem> items;

  /// Current queue state.
  final QueueState state;

  const TurnQueueController({
    required this.conversationId,
    required this.items,
    required this.state,
  });

  @override
  int get hashCode => conversationId.hashCode ^ items.hashCode ^ state.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is TurnQueueController &&
          runtimeType == other.runtimeType &&
          conversationId == other.conversationId &&
          items == other.items &&
          state == other.state;
}

/// Mirror of [`TurnStats`].
class TurnStats {
  /// Time to first token in milliseconds.
  final double ttftMs;

  /// Decode throughput in tokens per second.
  final double decodeTokS;

  /// Total turn duration in milliseconds.
  final double totalDurationMs;

  /// Total number of tool calls executed.
  final int toolCallCount;

  /// Number of tokens generated.
  final int tokensGenerated;

  /// Number of prompt tokens.
  final int promptTokens;

  const TurnStats({
    required this.ttftMs,
    required this.decodeTokS,
    required this.totalDurationMs,
    required this.toolCallCount,
    required this.tokensGenerated,
    required this.promptTokens,
  });

  @override
  int get hashCode =>
      ttftMs.hashCode ^
      decodeTokS.hashCode ^
      totalDurationMs.hashCode ^
      toolCallCount.hashCode ^
      tokensGenerated.hashCode ^
      promptTokens.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is TurnStats &&
          runtimeType == other.runtimeType &&
          ttftMs == other.ttftMs &&
          decodeTokS == other.decodeTokS &&
          totalDurationMs == other.totalDurationMs &&
          toolCallCount == other.toolCallCount &&
          tokensGenerated == other.tokensGenerated &&
          promptTokens == other.promptTokens;
}

/// Mirror of [`UserInput`].
class UserInput {
  /// Text prompt from the user.
  final String text;

  /// Attached files.
  final List<AttachmentRef> attachments;

  /// Optional inline line-level code/diff comments.
  final List<LineCommentAnchor> lineComments;

  /// Optional system prompt instructions.
  final bool? enableThinking;

  /// Optional model override for this turn.
  final String? modelOverride;

  /// Provenance of the user input.
  final InputProvenance inputProvenance;

  const UserInput({
    required this.text,
    required this.attachments,
    required this.lineComments,
    this.enableThinking,
    this.modelOverride,
    required this.inputProvenance,
  });

  @override
  int get hashCode =>
      text.hashCode ^
      attachments.hashCode ^
      lineComments.hashCode ^
      enableThinking.hashCode ^
      modelOverride.hashCode ^
      inputProvenance.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is UserInput &&
          runtimeType == other.runtimeType &&
          text == other.text &&
          attachments == other.attachments &&
          lineComments == other.lineComments &&
          enableThinking == other.enableThinking &&
          modelOverride == other.modelOverride &&
          inputProvenance == other.inputProvenance;
}
