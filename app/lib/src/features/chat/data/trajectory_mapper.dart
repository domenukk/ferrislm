import '../../../core/constants/string_constants.dart';
import '../../../rust/api/mirror/models.dart';
import '../../composer/models/attachment_item.dart';
import '../../reasoning/models/reasoning_state.dart';
import '../../studio/models/artifact_record.dart';
import '../../tool/models/tool_execution.dart';
import '../../tool/models/tool_lifecycle.dart';
import '../models/chat_message.dart';
import '../models/message_role.dart';
import '../models/message_stats.dart';
import '../presentation/widgets/compaction_card.dart';

/// Honest prompt token count when neither persisted `TurnStats.promptTokens`
/// nor `TrajectoryMessage.effectiveTokens` recorded a positive prompt count.
const int _unmeasuredPromptTokens = 0;

/// Typed failure raised when a persisted trajectory record cannot be mapped to the UI model.
class TrajectoryMappingError implements Exception {
  /// Identifier of the offending persisted message.
  final String messageId;

  /// Explanation of the invariant that was violated.
  final String reason;

  const TrajectoryMappingError({required this.messageId, required this.reason});

  @override
  String toString() => 'TrajectoryMappingError($messageId): $reason';
}

/// Maps persisted Rust trajectory DTOs ([TrajectoryPage], [TrajectoryMessage]) into
/// the UI [ChatMessage] model without adding any Dart-side state.
abstract final class TrajectoryMapper {
  /// Milliseconds per second used to widen epoch-second timestamps.
  static const int _kMillisPerSecond = 1000;

  /// Display name used when a persisted tool result has no preceding tool call record.
  static const String kOrphanToolResultName = 'tool_result';

  /// Maps every message of [page] in chronological order, omitting any empty interrupted
  /// assistant placeholder nodes left behind when a previous session exited before token 0.
  static List<ChatMessage> toChatMessages(TrajectoryPage page) => page.messages
      .map(toChatMessage)
      .where((m) => !_isEmptyInterruptedAssistantPlaceholder(m))
      .toList(growable: false);

  static bool _isEmptyInterruptedAssistantPlaceholder(ChatMessage m) {
    return !m.isUser &&
        !m.isStreaming &&
        m.content.trim().isEmpty &&
        m.reasoning.isEmpty &&
        m.tools.isEmpty &&
        m.attachments.isEmpty &&
        (m.executionStatus == TurnExecutionStatus.interrupted ||
            m.executionStatus == TurnExecutionStatus.stoppedByUser);
  }

  /// Maps one persisted [TrajectoryMessage] into a [ChatMessage].
  ///
  /// Throws [TrajectoryMappingError] if the record lacks a creation timestamp, since the
  /// UI model requires one and no default is fabricated.
  static ChatMessage toChatMessage(TrajectoryMessage message) {
    final createdAtSecs = message.createdAtSecs;
    if (createdAtSecs == null) {
      throw TrajectoryMappingError(
        messageId: message.id.field0,
        reason: 'persisted message has no created_at timestamp',
      );
    }

    final text = StringBuffer();
    final reasoningSegments = <String>[];
    final toolOrder = <String>[];
    final tools = <String, ToolExecution>{};
    final effectiveStatus =
        message.executionStatus == TurnExecutionStatus.streaming
            ? TurnExecutionStatus.interrupted
            : message.executionStatus;

    final createdAt = DateTime.fromMillisecondsSinceEpoch(
      createdAtSecs.toInt() * _kMillisPerSecond,
    );

    final toolDurations = <String, Duration>{
      for (final timing in message.toolTimings)
        timing.id.field0: Duration(milliseconds: timing.durationMs.toInt()),
    };

    _accumulateContentParts(
      message.content,
      toolDurations: toolDurations,
      effectiveStatus: effectiveStatus,
      createdAt: createdAt,
      text: text,
      reasoningSegments: reasoningSegments,
      toolOrder: toolOrder,
      tools: tools,
    );

    final String rawContent = text.toString();
    final bool isCompaction =
        message.model == StringConstants.compactionModelId;

    final CompactionInfo? parsedCompaction = isCompaction
        ? CompactionInfo(
            beforeTokens: message.stats?.promptTokens.toInt() ?? 0,
            afterTokens: message.stats?.tokensGenerated.toInt() ?? 0,
            summaryPreview: rawContent,
          )
        : null;

    final String reasoningText = ReasoningState.joinSegments(reasoningSegments);
    final role = _toMessageRole(message.role);
    final bool hasZeroTokens = message.completionTokenCount == null ||
        message.completionTokenCount == 0;
    final bool hasNoReasoningOrTools = reasoningText.isEmpty &&
        toolOrder.isEmpty &&
        message.attachments.isEmpty;

    String content = rawContent;
    String? failureReason;
    TurnExecutionStatus? resolvedStatus = effectiveStatus;

    if (role == MessageRole.assistant && !isCompaction) {
      if (effectiveStatus == TurnExecutionStatus.failed &&
          hasZeroTokens &&
          rawContent.trim().isNotEmpty) {
        failureReason = rawContent.trim();
        content = '';
      } else if (rawContent.trim().isEmpty &&
          hasNoReasoningOrTools &&
          (effectiveStatus == TurnExecutionStatus.completed ||
              effectiveStatus == TurnExecutionStatus.failed ||
              effectiveStatus == null)) {
        resolvedStatus = TurnExecutionStatus.failed;
        failureReason = StringConstants.turnFailedDefaultMessage;
      }
    }

    return ChatMessage(
      id: message.id.field0,
      role: role,
      content: content,
      attachments:
          message.attachments.map(_toAttachmentItem).toList(growable: false),
      reasoning: ReasoningState(
        text: reasoningText,
        timestamp: createdAt,
      ),
      tools: toolOrder
          .map((callId) => tools[callId])
          .whereType<ToolExecution>()
          .toList(growable: false),
      artifacts: ArtifactRecord.parseEnvelopes(content),
      stats: _toMessageStats(message),
      isStreaming: false,
      executionStatus: resolvedStatus,
      failureReason: failureReason,
      siblingBranches:
          message.siblingBranches.map((b) => b.field0).toList(growable: false),
      activeBranchIndex: message.activeSiblingIndex.toInt(),
      createdAt: createdAt,
      compactionInfo: parsedCompaction,
    );
  }

  static void _accumulateContentParts(
    List<ContentPart> parts, {
    required Map<String, Duration> toolDurations,
    required TurnExecutionStatus? effectiveStatus,
    required DateTime createdAt,
    required StringBuffer text,
    required List<String> reasoningSegments,
    required List<String> toolOrder,
    required Map<String, ToolExecution> tools,
  }) {
    for (final part in parts) {
      switch (part) {
        case ContentPart_Text(:final field0):
          text.write(field0);
        case ContentPart_Reasoning(:final field0):
          reasoningSegments.add(field0);
        case ContentPart_ToolCall(:final id, :final name, :final arguments):
          final callId = id.field0;
          if (!tools.containsKey(callId)) {
            toolOrder.add(callId);
          }
          final defaultLifecycle = switch (effectiveStatus) {
            TurnExecutionStatus.failed => ToolLifecycleState.failed,
            TurnExecutionStatus.interrupted => ToolLifecycleState.failed,
            TurnExecutionStatus.streaming => ToolLifecycleState.running,
            TurnExecutionStatus.completed => ToolLifecycleState.done,
            _ => ToolLifecycleState.done,
          };
          tools[callId] = ToolExecution(
            id: callId,
            name: name,
            rawArgs: arguments,
            lifecycle: defaultLifecycle,
            timestamp: createdAt,
          );
        case ContentPart_ToolResult(:final id, :final output, :final isError):
          final callId = id.field0;
          final existing = tools[callId];
          if (existing == null) {
            toolOrder.add(callId);
          }
          final base = existing ??
              ToolExecution(
                id: callId,
                name: kOrphanToolResultName,
                rawArgs: '',
                timestamp: createdAt,
              );
          tools[callId] = base.copyWith(
            lifecycle:
                isError ? ToolLifecycleState.failed : ToolLifecycleState.done,
            resultPreview: output,
            isError: isError,
            duration: toolDurations[callId],
            timestamp: base.timestamp ?? createdAt,
          );
      }
    }
  }

  static MessageRole _toMessageRole(Role role) => switch (role) {
        Role.system => MessageRole.system,
        Role.user => MessageRole.user,
        Role.assistant => MessageRole.assistant,
        Role.tool => MessageRole.tool,
      };

  static AttachmentItem _toAttachmentItem(AttachmentRef ref) => AttachmentItem(
        id: ref.hash,
        name: ref.name,
        mimeType: ref.mimeType,
        sizeBytes: ref.sizeBytes.toInt(),
        contentHash: ref.hash,
      );

  static MessageStats? _toMessageStats(TrajectoryMessage message) {
    final stats = message.stats;
    if (stats == null) {
      return null;
    }
    final int resolvedPromptTokens = stats.promptTokens > 0
        ? stats.promptTokens
        : (message.effectiveTokens > stats.tokensGenerated
            ? message.effectiveTokens - stats.tokensGenerated
            : _unmeasuredPromptTokens);
    return MessageStats(
      tokensPerSecond: stats.decodeTokS,
      totalDuration: Duration(milliseconds: stats.totalDurationMs.round()),
      ttftMs: stats.ttftMs,
      promptTokens: resolvedPromptTokens,
      completionTokens: stats.tokensGenerated,
      totalTokens: resolvedPromptTokens + stats.tokensGenerated,
      modelId: message.model,
    );
  }
}
