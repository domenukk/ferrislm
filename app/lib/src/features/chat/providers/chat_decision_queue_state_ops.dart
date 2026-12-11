import '../../tool/models/tool_approval_request.dart';
import '../../tool/models/tool_lifecycle.dart';
import '../models/chat_decision_models.dart';
import '../models/chat_state.dart';
import '../widgets/open_question_card.dart';

/// Immutable queue operations for `ChatState.decisionQueue` (`L107.B.1`, `L107.C.1`).
extension ChatDecisionQueueStateOps on ChatState {
  /// Enqueues [request] into `decisionQueue` without overwriting any existing pending decisions.
  ChatState enqueueApproval(ToolApprovalRequest request) {
    final nextQueue = List<PendingUserDecision>.from(effectiveDecisionQueue);
    final existingIdx = nextQueue.indexWhere(
      (d) => d is PendingApprovalDecision && d.request.id == request.id,
    );
    if (existingIdx >= 0) {
      nextQueue[existingIdx] = PendingUserDecision.approval(request);
    } else {
      nextQueue.add(PendingUserDecision.approval(request));
    }
    return copyWith(decisionQueue: nextQueue);
  }

  /// Enqueues [question] into `decisionQueue` without overwriting any existing pending decisions.
  ChatState enqueueQuestion(OpenQuestionViewModel question) {
    final nextQueue = List<PendingUserDecision>.from(effectiveDecisionQueue);
    final existingIdx = nextQueue.indexWhere(
      (d) =>
          d is PendingQuestionDecision &&
          d.question.questionId == question.questionId,
    );
    if (existingIdx >= 0) {
      nextQueue[existingIdx] = PendingUserDecision.question(question);
    } else {
      nextQueue.add(PendingUserDecision.question(question));
    }
    return copyWith(decisionQueue: nextQueue);
  }

  /// Removes a resolved approval from `decisionQueue` by [approvalId].
  ChatState removeApprovalDecision(String approvalId) {
    final nextQueue = effectiveDecisionQueue
        .where(
          (d) => !(d is PendingApprovalDecision &&
              (d.request.id == approvalId || approvalId.isEmpty)),
        )
        .toList(growable: false);
    return copyWith(
      decisionQueue: nextQueue,
      clearApproval: !nextQueue.any((d) => d is PendingApprovalDecision),
    );
  }

  /// Returns all queued `ToolApprovalRequest` items matching [toolName].
  List<ToolApprovalRequest> similarApprovalsForTool(String toolName) {
    final normalized = toolName.trim().toLowerCase();
    return effectiveDecisionQueue
        .whereType<PendingApprovalDecision>()
        .map((d) => d.request)
        .where((r) => r.toolName.trim().toLowerCase() == normalized)
        .toList(growable: false);
  }

  /// Removes a resolved question from `decisionQueue` and collapses its `ask_question`
  /// `ToolExecution` card into a permanent read-only `✓ Answered: <summary>` chip (`L107.B.1`).
  ChatState resolveQuestionDecision(
    String questionId,
    UserQuestionAnswerPayload answer,
  ) {
    final summaryChip = answer.formatSummaryChip();
    final nextQueue = effectiveDecisionQueue
        .where(
          (d) => !(d is PendingQuestionDecision &&
              (d.question.questionId == questionId || questionId.isEmpty)),
        )
        .toList(growable: false);
    final updatedMessages = messages.map((m) {
      final hasMatchingTool = m.tools.any(
        (t) =>
            t.id == questionId ||
            (t.name == 'ask_question' &&
                t.lifecycle == ToolLifecycleState.running),
      );
      if (!hasMatchingTool) return m;
      final nextTools = m.tools.map((t) {
        if (t.id == questionId ||
            (t.name == 'ask_question' &&
                t.lifecycle == ToolLifecycleState.running)) {
          return t.copyWith(
            lifecycle: ToolLifecycleState.done,
            resultPreview: summaryChip,
            isError: false,
          );
        }
        return t;
      }).toList(growable: false);
      return m.copyWith(tools: nextTools);
    }).toList(growable: false);

    return copyWith(
      messages: updatedMessages,
      decisionQueue: nextQueue,
      clearQuestion: !nextQueue.any((d) => d is PendingQuestionDecision),
    );
  }
}
