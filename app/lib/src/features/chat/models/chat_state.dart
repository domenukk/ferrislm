import '../../tool/models/tool_approval_request.dart';
import '../providers/chat_decision_queue.dart';
import '../widgets/open_question_card.dart';
import 'chat_message.dart';

/// Comprehensive immutable state of the active chat conversation view (`L95.E.1`, `L107.C.1`).
class ChatState {
  /// Number of messages loaded per page when virtualizing very long trajectories.
  static const int kTrajectoryPageSize = 50;

  final String? conversationId;
  final String conversationTitle;
  final String activeBranch;
  final List<ChatMessage> messages;
  final bool isStreaming;
  final bool isTurnPaused;
  final String? activeTurnId;

  /// Ordered FIFO queue of pending interactive tool approvals and clarification questions (`L107.C.1`).
  ///
  /// Concurrent `ApprovalRequest` and `UserQuestionRequested` events from parallel tools
  /// or subagents queue here without ever overwriting or orphaning earlier pending IDs.
  final List<PendingUserDecision> decisionQueue;

  final ToolApprovalRequest? _explicitPendingApproval;
  final OpenQuestionViewModel? _explicitPendingQuestion;
  final String? errorMessage;
  final bool canContinue;
  final int _explicitTotalTokens;

  /// Monotonic counter incremented strictly when tool executions change.
  final int toolsRevision;

  /// Monotonic counter incremented strictly when message failure/terminal flags change.
  final int failureRevision;

  final int? _settledTokens;
  final int? _totalToolsCount;
  final bool? _hasFailedMessage;
  final bool? _hasTerminalIncompleteMessage;
  final bool hasMoreOlderMessages;
  final bool isLoadingOlderMessages;
  final int oldestLoadedMessageIndex;
  final int totalTrajectoryMessageCount;

  const ChatState({
    this.conversationId,
    this.conversationTitle = 'New Conversation',
    this.activeBranch = 'main',
    this.messages = const <ChatMessage>[],
    this.isStreaming = false,
    this.isTurnPaused = false,
    this.activeTurnId,
    this.decisionQueue = const <PendingUserDecision>[],
    ToolApprovalRequest? pendingApproval,
    OpenQuestionViewModel? pendingQuestion,
    this.errorMessage,
    this.canContinue = false,
    int totalTokens = 0,
    this.toolsRevision = 0,
    this.failureRevision = 0,
    int? settledTokens,
    int? totalToolsCount,
    bool? hasFailedMessage,
    bool? hasTerminalIncompleteMessage,
    this.hasMoreOlderMessages = false,
    this.isLoadingOlderMessages = false,
    this.oldestLoadedMessageIndex = 0,
    this.totalTrajectoryMessageCount = 0,
  })  : _explicitPendingApproval = pendingApproval,
        _explicitPendingQuestion = pendingQuestion,
        _explicitTotalTokens = totalTokens,
        _settledTokens = settledTokens,
        _totalToolsCount = totalToolsCount,
        _hasFailedMessage = hasFailedMessage,
        _hasTerminalIncompleteMessage = hasTerminalIncompleteMessage;

  /// Computes settled context occupancy from completed/measured [messages] (`L170.A.2`).
  static int computeSettledTokens(List<ChatMessage> messages) {
    if (messages.isEmpty) {
      return 0;
    }
    int anchorIdx = -1;
    for (int i = messages.length - 1; i >= 0; i--) {
      final int promptTok = messages[i].stats?.promptTokens ?? 0;
      if (promptTok > 0) {
        anchorIdx = i;
        break;
      }
    }
    if (anchorIdx >= 0) {
      final ChatMessage anchorMsg = messages[anchorIdx];
      int sum = anchorMsg.resolvedCompactionInfo != null
          ? (anchorMsg.stats?.completionTokens ?? 0)
          : (anchorMsg.stats?.totalTokens ?? 0);
      for (int i = anchorIdx + 1; i < messages.length; i++) {
        final int? turnTotal = messages[i].stats?.totalTokens;
        if (turnTotal != null && turnTotal > 0) {
          sum += turnTotal;
        }
      }
      return sum;
    }
    int sum = 0;
    for (final ChatMessage msg in messages) {
      final int? turnTotal = msg.stats?.totalTokens;
      if (turnTotal != null && turnTotal > 0) {
        sum += turnTotal;
      }
    }
    return sum;
  }

  /// Computes total tool executions across [messages].
  static int computeTotalToolsCount(List<ChatMessage> messages) {
    int count = 0;
    for (final ChatMessage msg in messages) {
      count += msg.tools.length;
    }
    return count;
  }

  /// Returns `true` when any message in [messages] failed with a non-empty failure reason.
  static bool computeHasFailedMessage(List<ChatMessage> messages) {
    for (final ChatMessage msg in messages) {
      final String? reason = msg.failureReason;
      if (msg.isFailed && reason != null && reason.trim().isNotEmpty) {
        return true;
      }
    }
    return false;
  }

  /// Returns `true` when any message in [messages] is failed, stopped, or empty-completed.
  static bool computeHasTerminalIncompleteMessage(List<ChatMessage> messages) {
    for (final ChatMessage msg in messages) {
      if (msg.isFailed || msg.isStopped || msg.isEmptyCompleted) {
        return true;
      }
    }
    return false;
  }

  static bool _didToolsMutate(
    List<ChatMessage> previous,
    List<ChatMessage> next,
  ) {
    if (identical(previous, next)) {
      return false;
    }
    if (previous.length == next.length) {
      for (int i = 0; i < previous.length; i++) {
        final ChatMessage a = previous[i];
        final ChatMessage b = next[i];
        if (!identical(a, b) &&
            !identical(a.tools, b.tools) &&
            (a.tools.isNotEmpty || b.tools.isNotEmpty)) {
          return true;
        }
      }
      return false;
    }
    if (next.length == previous.length + 1) {
      bool prefixSameTools = true;
      for (int i = 0; i < previous.length; i++) {
        final ChatMessage a = previous[i];
        final ChatMessage b = next[i];
        if (!identical(a, b) &&
            !identical(a.tools, b.tools) &&
            (a.tools.isNotEmpty || b.tools.isNotEmpty)) {
          prefixSameTools = false;
          break;
        }
      }
      if (prefixSameTools) {
        return next.last.tools.isNotEmpty;
      }
    }
    return computeTotalToolsCount(previous) > 0 ||
        computeTotalToolsCount(next) > 0;
  }

  static bool _sameFailureFlags(ChatMessage a, ChatMessage b) =>
      a.isFailed == b.isFailed &&
      a.isStopped == b.isStopped &&
      a.isEmptyCompleted == b.isEmptyCompleted &&
      a.failureReason == b.failureReason;

  static bool _hasAnyFailureFlag(ChatMessage m) =>
      m.isFailed ||
      m.isStopped ||
      m.isEmptyCompleted ||
      m.failureReason != null;

  static bool _didFailuresMutate(
    List<ChatMessage> previous,
    List<ChatMessage> next,
  ) {
    if (identical(previous, next)) {
      return false;
    }
    if (previous.length == next.length) {
      for (int i = 0; i < previous.length; i++) {
        final ChatMessage a = previous[i];
        final ChatMessage b = next[i];
        if (!identical(a, b) && !_sameFailureFlags(a, b)) {
          return true;
        }
      }
      return false;
    }
    if (next.length == previous.length + 1) {
      bool prefixSame = true;
      for (int i = 0; i < previous.length; i++) {
        final ChatMessage a = previous[i];
        final ChatMessage b = next[i];
        if (!identical(a, b) && !_sameFailureFlags(a, b)) {
          prefixSame = false;
          break;
        }
      }
      if (prefixSame) {
        return _hasAnyFailureFlag(next.last);
      }
    }
    return previous.any(_hasAnyFailureFlag) || next.any(_hasAnyFailureFlag);
  }

  /// Settled context occupancy from message stats, held steady across per-token deltas.
  int get settledTokens => _settledTokens ?? computeSettledTokens(messages);

  /// Cached O(1) total count of tool executions across [messages].
  int get totalToolsCount =>
      _totalToolsCount ?? computeTotalToolsCount(messages);

  /// Cached O(1) flag indicating whether any message failed with a non-empty reason.
  bool get hasFailedMessage =>
      _hasFailedMessage ?? computeHasFailedMessage(messages);

  /// Cached O(1) flag indicating whether any message is failed, stopped, or empty-completed.
  bool get hasTerminalIncompleteMessage =>
      _hasTerminalIncompleteMessage ??
      computeHasTerminalIncompleteMessage(messages);

  /// Active context window occupancy in tokens (`_explicitTotalTokens` when positive, or anchored
  /// on the latest message carrying `promptTokens > 0` plus any subsequent messages (`L170.A.2`)).
  int get totalTokens {
    if (_explicitTotalTokens > 0) {
      return _explicitTotalTokens;
    }
    return settledTokens;
  }

  bool get isEmpty => messages.isEmpty;

  /// Returns the effective ordered list of pending decisions (`decisionQueue` plus any explicit constructor overrides).
  List<PendingUserDecision> get effectiveDecisionQueue {
    if (decisionQueue.isNotEmpty) {
      return decisionQueue;
    }
    final approval = _explicitPendingApproval;
    final question = _explicitPendingQuestion;
    if (approval == null && question == null) {
      return const <PendingUserDecision>[];
    }
    return <PendingUserDecision>[
      if (approval != null) PendingUserDecision.approval(approval),
      if (question != null) PendingUserDecision.question(question),
    ];
  }

  /// Convenience getter returning the first pending `ToolApprovalRequest` in `decisionQueue` (`L107.C.1`).
  ToolApprovalRequest? get pendingApproval {
    for (final d in decisionQueue) {
      if (d is PendingApprovalDecision) {
        return d.request;
      }
    }
    return _explicitPendingApproval;
  }

  /// Convenience getter returning the first pending `OpenQuestionViewModel` in `decisionQueue` (`L107.C.1`).
  OpenQuestionViewModel? get pendingQuestion {
    for (final d in decisionQueue) {
      if (d is PendingQuestionDecision) {
        return d.question;
      }
    }
    return _explicitPendingQuestion;
  }

  ChatState copyWith({
    String? conversationId,
    String? conversationTitle,
    String? activeBranch,
    List<ChatMessage>? messages,
    bool? isStreaming,
    bool? isTurnPaused,
    String? activeTurnId,
    List<PendingUserDecision>? decisionQueue,
    ToolApprovalRequest? pendingApproval,
    OpenQuestionViewModel? pendingQuestion,
    String? errorMessage,
    bool? canContinue,
    int? totalTokens,
    int? toolsRevision,
    int? failureRevision,
    int? settledTokens,
    int? totalToolsCount,
    bool? hasFailedMessage,
    bool? hasTerminalIncompleteMessage,
    bool? hasMoreOlderMessages,
    bool? isLoadingOlderMessages,
    int? oldestLoadedMessageIndex,
    int? totalTrajectoryMessageCount,
    bool clearApproval = false,
    bool clearQuestion = false,
    bool clearError = false,
    bool clearActiveTurn = false,
  }) {
    final List<PendingUserDecision> currentQueue = effectiveDecisionQueue;
    final bool mutatesQueue = decisionQueue != null ||
        clearApproval ||
        clearQuestion ||
        pendingApproval != null ||
        pendingQuestion != null;
    final List<PendingUserDecision> resolvedQueue;
    if (!mutatesQueue) {
      resolvedQueue = decisionQueue == null && this.decisionQueue.isNotEmpty
          ? this.decisionQueue
          : (currentQueue.isEmpty
              ? const <PendingUserDecision>[]
              : List<PendingUserDecision>.unmodifiable(currentQueue));
    } else {
      final nextQueue = List<PendingUserDecision>.from(
        decisionQueue ?? currentQueue,
      );
      if (clearApproval) {
        nextQueue.removeWhere((d) => d is PendingApprovalDecision);
      }
      if (clearQuestion) {
        nextQueue.removeWhere((d) => d is PendingQuestionDecision);
      }
      if (pendingApproval != null) {
        final idx = nextQueue.indexWhere(
          (d) =>
              d is PendingApprovalDecision &&
              d.request.id == pendingApproval.id,
        );
        if (idx >= 0) {
          nextQueue[idx] = PendingUserDecision.approval(pendingApproval);
        } else {
          nextQueue.add(PendingUserDecision.approval(pendingApproval));
        }
      }
      if (pendingQuestion != null) {
        final idx = nextQueue.indexWhere(
          (d) =>
              d is PendingQuestionDecision &&
              d.question.questionId == pendingQuestion.questionId,
        );
        if (idx >= 0) {
          nextQueue[idx] = PendingUserDecision.question(pendingQuestion);
        } else {
          nextQueue.add(PendingUserDecision.question(pendingQuestion));
        }
      }
      resolvedQueue = List<PendingUserDecision>.unmodifiable(nextQueue);
    }

    final List<ChatMessage> nextMessages = messages ?? this.messages;
    final bool messagesChanged =
        messages != null && !identical(messages, this.messages);
    final int nextToolsRevision = toolsRevision ??
        (messagesChanged && _didToolsMutate(this.messages, nextMessages)
            ? this.toolsRevision + 1
            : this.toolsRevision);
    final int nextFailureRevision = failureRevision ??
        (messagesChanged && _didFailuresMutate(this.messages, nextMessages)
            ? this.failureRevision + 1
            : this.failureRevision);
    final int? nextSettledTokens = settledTokens ??
        (messagesChanged ? computeSettledTokens(nextMessages) : _settledTokens);
    final int? nextTotalToolsCount = totalToolsCount ??
        (messagesChanged
            ? computeTotalToolsCount(nextMessages)
            : _totalToolsCount);
    final bool? nextHasFailedMessage = hasFailedMessage ??
        (messagesChanged
            ? computeHasFailedMessage(nextMessages)
            : _hasFailedMessage);
    final bool? nextHasTerminalIncomplete = hasTerminalIncompleteMessage ??
        (messagesChanged
            ? computeHasTerminalIncompleteMessage(nextMessages)
            : _hasTerminalIncompleteMessage);

    return ChatState(
      conversationId: conversationId ?? this.conversationId,
      conversationTitle: conversationTitle ?? this.conversationTitle,
      activeBranch: activeBranch ?? this.activeBranch,
      messages: nextMessages,
      isStreaming: isStreaming ?? this.isStreaming,
      isTurnPaused: (clearActiveTurn || isStreaming == false)
          ? false
          : (isTurnPaused ?? this.isTurnPaused),
      activeTurnId:
          clearActiveTurn ? null : (activeTurnId ?? this.activeTurnId),
      decisionQueue: resolvedQueue,
      pendingApproval: clearApproval
          ? null
          : (pendingApproval ??
              (resolvedQueue.any((d) => d is PendingApprovalDecision)
                  ? null
                  : _explicitPendingApproval)),
      pendingQuestion: clearQuestion
          ? null
          : (pendingQuestion ??
              (resolvedQueue.any((d) => d is PendingQuestionDecision)
                  ? null
                  : _explicitPendingQuestion)),
      errorMessage: clearError ? null : (errorMessage ?? this.errorMessage),
      canContinue: canContinue ?? this.canContinue,
      totalTokens: totalTokens ?? (messages != null ? 0 : _explicitTotalTokens),
      toolsRevision: nextToolsRevision,
      failureRevision: nextFailureRevision,
      settledTokens: nextSettledTokens,
      totalToolsCount: nextTotalToolsCount,
      hasFailedMessage: nextHasFailedMessage,
      hasTerminalIncompleteMessage: nextHasTerminalIncomplete,
      hasMoreOlderMessages: hasMoreOlderMessages ?? this.hasMoreOlderMessages,
      isLoadingOlderMessages:
          isLoadingOlderMessages ?? this.isLoadingOlderMessages,
      oldestLoadedMessageIndex:
          oldestLoadedMessageIndex ?? this.oldestLoadedMessageIndex,
      totalTrajectoryMessageCount:
          totalTrajectoryMessageCount ?? this.totalTrajectoryMessageCount,
    );
  }
}
