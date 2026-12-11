import '../../../core/services/turn_event.dart';
import '../../../rust/api/mirror/models.dart';
import '../../composer/models/attachment_item.dart';
import '../../reasoning/models/reasoning_state.dart';
import '../../studio/models/artifact_record.dart';
import '../../tool/models/tool_execution.dart';
import '../presentation/widgets/compaction_card.dart';
import '../widgets/resource_pill.dart';
import 'message_model_binding.dart';
import 'message_role.dart';
import 'message_stats.dart';

class _ResolvedCompactionInfo {
  const _ResolvedCompactionInfo(this.value);

  final CompactionInfo? value;
}

final Expando<_ResolvedCompactionInfo> _compactionInfoMemo =
    Expando<_ResolvedCompactionInfo>('ChatMessage.resolvedCompactionInfo');

final Expando<List<ArtifactRecord>> _allArtifactsMemo =
    Expando<List<ArtifactRecord>>('ChatMessage.allArtifacts');

/// Represents a single conversational message node in the active branch.
class ChatMessage {
  final String id;
  final MessageRole role;
  final String content;
  final List<AttachmentItem> attachments;
  final ReasoningState reasoning;
  final List<ToolExecution> tools;
  final List<ArtifactRecord> artifacts;
  final MessageStats? stats;
  final bool isStreaming;
  final bool isAwaitingCompute;
  final TurnExecutionStatus? executionStatus;
  final String? failureReason;
  final List<String> siblingBranches;
  final int activeBranchIndex;
  final DateTime createdAt;
  final CompactionInfo? compactionInfo;
  final MessageModelBinding? modelBinding;
  final List<WireResourceLink> resourceLinks;
  final LiveRuntimePhaseSnapshot? livePhase;

  const ChatMessage({
    required this.id,
    required this.role,
    required this.content,
    this.attachments = const <AttachmentItem>[],
    this.reasoning = const ReasoningState(),
    this.tools = const <ToolExecution>[],
    this.artifacts = const <ArtifactRecord>[],
    this.stats,
    this.isStreaming = false,
    this.isAwaitingCompute = false,
    this.executionStatus,
    this.failureReason,
    this.siblingBranches = const <String>['main'],
    this.activeBranchIndex = 0,
    required this.createdAt,
    this.compactionInfo,
    this.modelBinding,
    this.resourceLinks = const <WireResourceLink>[],
    this.livePhase,
  });

  /// Returns explicit [modelBinding] or synthesizes one when [stats.modelId] is present.
  MessageModelBinding? get effectiveModelBinding =>
      modelBinding ??
      (stats?.modelId != null && stats!.modelId!.isNotEmpty
          ? MessageModelBinding(
              modelId: stats!.modelId!,
              backend: stats?.weightsFormat ?? 'local_mmap',
              reason: 'default',
              resolvedAtMs: createdAt.millisecondsSinceEpoch,
            )
          : null);

  bool get isUser => role == MessageRole.user;

  /// True if the message turn was stopped early by the user or interrupted on session exit.
  bool get isStopped =>
      executionStatus == TurnExecutionStatus.stoppedByUser ||
      executionStatus == TurnExecutionStatus.interrupted;

  /// Whether this turn failed with an error (excluding user-initiated stop).
  bool get isFailed =>
      !isStopped &&
      (executionStatus == TurnExecutionStatus.failed ||
          (failureReason != null && failureReason!.isNotEmpty));

  /// Whether this assistant turn finished without producing any text, reasoning, or tool calls.
  bool get isEmptyCompleted =>
      !isUser &&
      !isStreaming &&
      !isStopped &&
      !isFailed &&
      content.trim().isEmpty &&
      reasoning.text.trim().isEmpty &&
      tools.isEmpty;

  /// Whether this turn failed or finished empty without being stopped by the user.
  bool get isFailedOrEmptyStopped =>
      !isUser && !isStreaming && (isFailed || isEmptyCompleted);

  /// Sibling count string formatted as "‹ 2/3 ›".
  String get branchIndicator =>
      '‹ ${activeBranchIndex + 1}/${siblingBranches.length} ›';

  bool get hasSiblings => siblingBranches.length > 1;

  /// Returns structured compaction info if explicitly attached or detected from content.
  CompactionInfo? get resolvedCompactionInfo {
    if (compactionInfo != null) {
      return compactionInfo;
    }
    final _ResolvedCompactionInfo? cached = _compactionInfoMemo[this];
    if (cached != null) {
      return cached.value;
    }
    final CompactionInfo? parsed =
        CompactionInfo.tryParseFromMessageContent(content);
    _compactionInfoMemo[this] = _ResolvedCompactionInfo(parsed);
    return parsed;
  }

  /// Returns all artifacts attached or parsed from message text envelopes.
  List<ArtifactRecord> get allArtifacts {
    if (artifacts.isNotEmpty) {
      return artifacts;
    }
    if (!content.contains('<flm')) {
      return const <ArtifactRecord>[];
    }
    final List<ArtifactRecord>? cached = _allArtifactsMemo[this];
    if (cached != null) {
      return cached;
    }
    final List<ArtifactRecord> parsed = ArtifactRecord.parseEnvelopes(content);
    _allArtifactsMemo[this] = parsed;
    return parsed;
  }

  ChatMessage copyWith({
    String? id,
    MessageRole? role,
    String? content,
    List<AttachmentItem>? attachments,
    ReasoningState? reasoning,
    List<ToolExecution>? tools,
    List<ArtifactRecord>? artifacts,
    MessageStats? stats,
    bool? isStreaming,
    bool? isAwaitingCompute,
    TurnExecutionStatus? executionStatus,
    String? failureReason,
    List<String>? siblingBranches,
    int? activeBranchIndex,
    DateTime? createdAt,
    CompactionInfo? compactionInfo,
    MessageModelBinding? modelBinding,
    List<WireResourceLink>? resourceLinks,
    LiveRuntimePhaseSnapshot? livePhase,
    bool clearLivePhase = false,
    bool clearFailure = false,
  }) {
    return ChatMessage(
      id: id ?? this.id,
      role: role ?? this.role,
      content: content ?? this.content,
      attachments: attachments ?? this.attachments,
      reasoning: reasoning ?? this.reasoning,
      tools: tools ?? this.tools,
      artifacts: artifacts ?? this.artifacts,
      stats: stats ?? this.stats,
      isStreaming: isStreaming ?? this.isStreaming,
      isAwaitingCompute: isAwaitingCompute ?? this.isAwaitingCompute,
      executionStatus: clearFailure
          ? executionStatus
          : (executionStatus ?? this.executionStatus),
      failureReason:
          clearFailure ? failureReason : (failureReason ?? this.failureReason),
      siblingBranches: siblingBranches ?? this.siblingBranches,
      activeBranchIndex: activeBranchIndex ?? this.activeBranchIndex,
      createdAt: createdAt ?? this.createdAt,
      compactionInfo: compactionInfo ?? this.compactionInfo,
      modelBinding: modelBinding ?? this.modelBinding,
      resourceLinks: resourceLinks ?? this.resourceLinks,
      livePhase: clearLivePhase ? null : (livePhase ?? this.livePhase),
    );
  }
}
