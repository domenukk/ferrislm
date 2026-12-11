part of 'models.dart';

/// Mirror of [`ApprovalDecision`].
enum ApprovalDecision {
  /// Allow this tool call once.
  allowOnce,

  /// Allow this tool call for the remainder of the conversation.
  allowConversation,

  /// Deny this tool call.
  deny,
}

/// Mirror of [`AttachmentRef`].
class AttachmentRef {
  /// Content hash identifier.
  final String hash;

  /// Original file name.
  final String name;

  /// MIME type.
  final String mimeType;

  /// Size in bytes.
  final BigInt sizeBytes;

  const AttachmentRef({
    required this.hash,
    required this.name,
    required this.mimeType,
    required this.sizeBytes,
  });

  @override
  int get hashCode =>
      hash.hashCode ^ name.hashCode ^ mimeType.hashCode ^ sizeBytes.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AttachmentRef &&
          runtimeType == other.runtimeType &&
          hash == other.hash &&
          name == other.name &&
          mimeType == other.mimeType &&
          sizeBytes == other.sizeBytes;
}

@freezed
sealed class ContentPart with _$ContentPart {
  const ContentPart._();

  /// Standard text part.
  const factory ContentPart.text(String field0) = ContentPart_Text;

  /// Output from a reasoning channel.
  const factory ContentPart.reasoning(String field0) = ContentPart_Reasoning;

  /// Request to call a tool.
  const factory ContentPart.toolCall({
    /// Type-safe tool call ID.
    required ToolCallId id,

    /// Name of the tool.
    required String name,

    /// JSON-encoded arguments for the tool.
    required String arguments,
  }) = ContentPart_ToolCall;

  /// Result of a tool call.
  const factory ContentPart.toolResult({
    /// ID corresponding to the `ToolCall`.
    required ToolCallId id,

    /// String output of the tool.
    required String output,

    /// Whether the tool execution resulted in an error.
    required bool isError,
  }) = ContentPart_ToolResult;
}

/// Mirror of [`ConversationSearchResult`].
class ConversationSearchResult {
  /// Conversation ID.
  final ConversationId conversationId;

  /// Optional message ID.
  final MessageId? messageId;

  /// Conversation title.
  final String conversationTitle;

  /// Author role.
  final Role? role;

  /// Ranking score.
  final double score;

  /// Result snippet text.
  final String snippet;

  /// Matching highlight byte offsets.
  final List<HighlightOffset> highlightOffsets;

  /// Timestamp (UTC seconds).
  final BigInt timestamp;

  const ConversationSearchResult({
    required this.conversationId,
    this.messageId,
    required this.conversationTitle,
    this.role,
    required this.score,
    required this.snippet,
    required this.highlightOffsets,
    required this.timestamp,
  });

  @override
  int get hashCode =>
      conversationId.hashCode ^
      messageId.hashCode ^
      conversationTitle.hashCode ^
      role.hashCode ^
      score.hashCode ^
      snippet.hashCode ^
      highlightOffsets.hashCode ^
      timestamp.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ConversationSearchResult &&
          runtimeType == other.runtimeType &&
          conversationId == other.conversationId &&
          messageId == other.messageId &&
          conversationTitle == other.conversationTitle &&
          role == other.role &&
          score == other.score &&
          snippet == other.snippet &&
          highlightOffsets == other.highlightOffsets &&
          timestamp == other.timestamp;
}

/// Mirror of [`ConversationSummary`].
class ConversationSummary {
  /// Unique conversation ID.
  final ConversationId id;

  /// Conversation title.
  final String title;

  /// Creation timestamp (Unix epoch seconds).
  final BigInt createdAt;

  /// Last update timestamp (Unix epoch seconds).
  final BigInt updatedAt;

  /// Total message count.
  final BigInt messageCount;

  /// Active branch ID.
  final BranchId activeBranch;

  /// Selected preset ID.
  final PresetId preset;

  const ConversationSummary({
    required this.id,
    required this.title,
    required this.createdAt,
    required this.updatedAt,
    required this.messageCount,
    required this.activeBranch,
    required this.preset,
  });

  @override
  int get hashCode =>
      id.hashCode ^
      title.hashCode ^
      createdAt.hashCode ^
      updatedAt.hashCode ^
      messageCount.hashCode ^
      activeBranch.hashCode ^
      preset.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ConversationSummary &&
          runtimeType == other.runtimeType &&
          id == other.id &&
          title == other.title &&
          createdAt == other.createdAt &&
          updatedAt == other.updatedAt &&
          messageCount == other.messageCount &&
          activeBranch == other.activeBranch &&
          preset == other.preset;
}

/// Mirror of [`ExportFormat`].
enum ExportFormat {
  /// Canonical lossless `.flm.jsonl` trajectory.
  jsonl,

  /// Export as Markdown.
  markdown,
}

/// Mirror of [`HighlightOffset`].
class HighlightOffset {
  /// Byte start offset.
  final BigInt start;

  /// Byte end offset.
  final BigInt end;

  const HighlightOffset({required this.start, required this.end});

  @override
  int get hashCode => start.hashCode ^ end.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is HighlightOffset &&
          runtimeType == other.runtimeType &&
          start == other.start &&
          end == other.end;
}

/// Mirror of [`HumanPromptAnchor`].
class HumanPromptAnchor {
  /// Unique identifier of the user prompt message node.
  final MessageId messageId;

  /// 1-indexed human turn number along the active branch (`1, 2, ...`).
  final int turnNumber;

  /// 0-indexed message position in `ConversationTree::active_messages`.
  final BigInt messageIndex;

  /// First line snippet of the prompt.
  final String snippet;

  /// Number of tool execution steps occurring after this prompt before the next human prompt.
  final int followingToolSteps;

  const HumanPromptAnchor({
    required this.messageId,
    required this.turnNumber,
    required this.messageIndex,
    required this.snippet,
    required this.followingToolSteps,
  });

  @override
  int get hashCode =>
      messageId.hashCode ^
      turnNumber.hashCode ^
      messageIndex.hashCode ^
      snippet.hashCode ^
      followingToolSteps.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is HumanPromptAnchor &&
          runtimeType == other.runtimeType &&
          messageId == other.messageId &&
          turnNumber == other.turnNumber &&
          messageIndex == other.messageIndex &&
          snippet == other.snippet &&
          followingToolSteps == other.followingToolSteps;
}

/// Mirror of [`InFlightTurnRef`].
class InFlightTurnRef {
  /// Conversation containing the active turn.
  final ConversationId convId;

  /// Identifier of the turn currently generating or executing.
  final TurnId turnId;

  /// Unix timestamp in seconds when the turn began execution.
  final BigInt startedAtSecs;

  const InFlightTurnRef({
    required this.convId,
    required this.turnId,
    required this.startedAtSecs,
  });

  @override
  int get hashCode =>
      convId.hashCode ^ turnId.hashCode ^ startedAtSecs.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is InFlightTurnRef &&
          runtimeType == other.runtimeType &&
          convId == other.convId &&
          turnId == other.turnId &&
          startedAtSecs == other.startedAtSecs;
}

/// Mirror of [`InputProvenance`].
enum InputProvenance {
  /// Standard keyboard/typed text input.
  typed,

  /// Transcribed from microphone or audio file via Speech-to-Text.
  speechToText,

  /// Sent directly as native audio waveform/tokens to an audio-capable multimodal model.
  nativeMultimodalAudio,
}

/// Mirror of [`LineCommentAnchor`].
class LineCommentAnchor {
  /// Canonical workspace-relative or file path.
  final String filePath;

  /// 1-indexed line number in the file or diff hunk.
  final BigInt lineNumber;

  /// Optional source/diff line snippet at `line_number`.
  final String? lineContent;

  /// User's comment/instruction anchored to `(file_path, line_number)`.
  final String comment;

  const LineCommentAnchor({
    required this.filePath,
    required this.lineNumber,
    this.lineContent,
    required this.comment,
  });

  @override
  int get hashCode =>
      filePath.hashCode ^
      lineNumber.hashCode ^
      lineContent.hashCode ^
      comment.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is LineCommentAnchor &&
          runtimeType == other.runtimeType &&
          filePath == other.filePath &&
          lineNumber == other.lineNumber &&
          lineContent == other.lineContent &&
          comment == other.comment;
}

/// Mirror of [`McpRpcDirection`].
enum McpRpcDirection {
  /// Inbound frame received from an MCP server or client.
  inbound,

  /// Outbound frame sent to an MCP server or client.
  outbound,
}

/// Mirror of [`McpRpcLogEntry`].
class McpRpcLogEntry {
  /// Unix timestamp in milliseconds when the frame was recorded.
  final BigInt timestampMs;

  /// Traffic direction (Inbound or Outbound).
  final McpRpcDirection direction;

  /// Identifier of the MCP server involved.
  final String serverId;

  /// JSON-RPC method name (e.g. `tools/list`, `tools/call`, `initialize`).
  final String method;

  /// Full or summarized JSON payload of the request or response frame.
  final String jsonPayload;

  /// Round-trip or processing latency in milliseconds (0 for outbound requests).
  final BigInt latencyMs;

  const McpRpcLogEntry({
    required this.timestampMs,
    required this.direction,
    required this.serverId,
    required this.method,
    required this.jsonPayload,
    required this.latencyMs,
  });

  @override
  int get hashCode =>
      timestampMs.hashCode ^
      direction.hashCode ^
      serverId.hashCode ^
      method.hashCode ^
      jsonPayload.hashCode ^
      latencyMs.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is McpRpcLogEntry &&
          runtimeType == other.runtimeType &&
          timestampMs == other.timestampMs &&
          direction == other.direction &&
          serverId == other.serverId &&
          method == other.method &&
          jsonPayload == other.jsonPayload &&
          latencyMs == other.latencyMs;
}

/// Mirror of [`ModelRef`].
class ModelRef {
  /// Target backend provider ("local", "ollama", "remote", etc.).
  final String backend;

  /// Model identifier or file path.
  final String model;

  const ModelRef({required this.backend, required this.model});

  @override
  int get hashCode => backend.hashCode ^ model.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ModelRef &&
          runtimeType == other.runtimeType &&
          backend == other.backend &&
          model == other.model;
}

/// Mirror of [`ModelStatus`].
enum ModelStatus {
  /// Ready for inference.
  ready,

  /// Downloading model weights.
  downloading,

  /// Repacking model files.
  repacking,

  /// Failed to download or load.
  failed,
}
