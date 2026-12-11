import 'dart:async';

import 'package:flutter_riverpod/flutter_riverpod.dart' show Ref;

import '../../../core/router/app_router.dart';
import '../../../core/services/backend_service.dart';
import '../../../rust/api/mirror/models.dart';
import '../../composer/providers/composer_provider.dart';
import '../models/chat_decision_models.dart';
import '../models/chat_message.dart';
import '../models/chat_state.dart';
import 'chat_decision_queue_state_ops.dart';
import 'chat_session_restore.dart';
import 'chat_state_reducer.dart';
import 'turn_queue_provider.dart';

/// Action executors for interactive decisions, tool approvals, and slash outcomes (`L107.B.1`, `L107.C.1`).
abstract final class ChatDecisionActionExecutors {
  /// Submits an approval or rejection decision for a pending tool call.
  static Future<void> respondToApproval({
    required BackendService backend,
    required ChatState Function() readState,
    required void Function(String? convId, ChatState Function(ChatState) fn)
        applyStateUpdate,
    required ApprovalDecision decision,
    String? approvalId,
    String? targetConvId,
    ChatState Function(String? convId)? readConversationState,
    Ref? ref,
  }) async {
    final s = readConversationState != null
        ? readConversationState(targetConvId)
        : readState();
    final convId = targetConvId ?? s.conversationId;
    final targetId = approvalId ?? s.pendingApproval?.id;
    if (targetId == null || targetId.isEmpty) return;
    try {
      await backend.respondToApproval(targetId, decision);
      applyStateUpdate(
        convId,
        (curr) => curr.removeApprovalDecision(targetId),
      );
      if (ref != null) {
        unawaited(
          ref.read(turnQueueProvider.notifier).resumeQueueFor(convId),
        );
      }
    } catch (e) {
      applyStateUpdate(
        convId,
        (curr) => curr.copyWith(errorMessage: e.toString()),
      );
    }
  }

  /// Batch-approves all queued tool calls matching [toolName] in one click.
  static Future<void> approveAllSimilar({
    required BackendService backend,
    required ChatState Function() readState,
    required void Function(String? convId, ChatState Function(ChatState) fn)
        applyStateUpdate,
    required String toolName,
    ApprovalDecision decision = ApprovalDecision.allowConversation,
    String? targetConvId,
    ChatState Function(String? convId)? readConversationState,
    Ref? ref,
  }) async {
    final s = readConversationState != null
        ? readConversationState(targetConvId)
        : readState();
    final convId = targetConvId ?? s.conversationId;
    final matching = s.similarApprovalsForTool(toolName);
    for (final req in matching) {
      await respondToApproval(
        backend: backend,
        readState: readState,
        readConversationState: readConversationState,
        applyStateUpdate: applyStateUpdate,
        decision: decision,
        approvalId: req.id,
        targetConvId: convId,
        ref: ref,
      );
    }
  }

  /// Transmits full structured [`UserQuestionAnswerPayload`] back to the model.
  static Future<void> respondToQuestionStructured({
    required BackendService backend,
    required ChatState Function() readState,
    required void Function(String? convId, ChatState Function(ChatState) fn)
        applyStateUpdate,
    required UserQuestionAnswerPayload answer,
    String? targetConvId,
    ChatState Function(String? convId)? readConversationState,
  }) async {
    final s = readConversationState != null
        ? readConversationState(targetConvId)
        : readState();
    final convId = targetConvId ?? s.conversationId;
    final targetQid = answer.questionId.isNotEmpty
        ? answer.questionId
        : (s.pendingQuestion?.questionId ?? '');
    if (targetQid.isEmpty) return;
    final normalized = UserQuestionAnswerPayload(
      questionId: targetQid,
      selectedOptions: answer.selectedOptions,
      writeInText: answer.writeInText,
      skipped: answer.skipped,
      perQuestionAnswers: answer.perQuestionAnswers,
    );
    try {
      if (convId != null) {
        await backend.respondToQuestion(
          convId,
          normalized.toJsonString(),
          questionId: targetQid,
        );
      }
      applyStateUpdate(
        convId,
        (curr) => curr.resolveQuestionDecision(targetQid, normalized),
      );
    } catch (e) {
      applyStateUpdate(
        convId,
        (curr) => curr.copyWith(errorMessage: e.toString()),
      );
    }
  }

  static const String _jsonObjectPrefix = '\x7B';

  /// Submits an answer to a clarification question, supporting both structured payloads and plain text.
  static Future<void> respondToQuestion({
    required BackendService backend,
    required ChatState Function() readState,
    required void Function(String? convId, ChatState Function(ChatState) fn)
        applyStateUpdate,
    required String answer,
    String? questionId,
    UserQuestionAnswerPayload? structuredAnswer,
    String? targetConvId,
    ChatState Function(String? convId)? readConversationState,
  }) async {
    if (structuredAnswer != null) {
      return respondToQuestionStructured(
        backend: backend,
        readState: readState,
        readConversationState: readConversationState,
        applyStateUpdate: applyStateUpdate,
        answer: structuredAnswer,
        targetConvId: targetConvId,
      );
    }
    final s = readConversationState != null
        ? readConversationState(targetConvId)
        : readState();
    final convId = targetConvId ?? s.conversationId;
    final targetQid = questionId ?? s.pendingQuestion?.questionId;
    if (targetQid == null || targetQid.isEmpty) return;
    final trimmed = answer.trim();
    final isSkipped = trimmed.toLowerCase() == 'skip';
    final payload = UserQuestionAnswerPayload(
      questionId: targetQid,
      selectedOptions:
          isSkipped || trimmed.isEmpty ? const <String>[] : <String>[trimmed],
      writeInText: isSkipped || trimmed.isEmpty ? null : trimmed,
      skipped: isSkipped,
    );
    try {
      if (convId != null) {
        await backend.respondToQuestion(
          convId,
          trimmed.startsWith(_jsonObjectPrefix)
              ? trimmed
              : payload.toJsonString(),
          questionId: targetQid,
        );
      }
      applyStateUpdate(
        convId,
        (curr) => curr.resolveQuestionDecision(targetQid, payload),
      );
    } catch (e) {
      applyStateUpdate(
        convId,
        (curr) => curr.copyWith(errorMessage: e.toString()),
      );
    }
  }

  /// Handles outcomes resulting from slash commands (forking, branching, rewinding, undo, thinking mode).
  static Future<void> applySlashOutcome({
    required SlashCommandOutcome outcome,
    required String? targetConvId,
    required Ref? ref,
    required ChatState Function() readState,
    required void Function(ChatState) setStateAndCache,
    required void Function(String? convId, ChatState Function(ChatState) fn)
        applyStateUpdate,
    required void Function(SlashOutcomeSideOpened) onSideOpened,
    required void Function(SlashOutcomeBtwAnswered) onBtwAnswered,
    required Future<void> Function(String convId) loadConversation,
  }) async {
    void appendSlashMsg(String markdown) {
      applyStateUpdate(
        targetConvId,
        (s) => s.appendSystemSlashMessage(markdown),
      );
    }

    switch (outcome) {
      case SlashOutcomeSideOpened():
        onSideOpened(outcome);
        appendSlashMsg(
          'Side chat opened (${outcome.childConversationId}): ${outcome.initialPrompt ?? ''}',
        );
      case SlashOutcomeBtwAnswered():
        onBtwAnswered(outcome);
        appendSlashMsg(outcome.answer);
      case SlashOutcomeForked(:final newConversationId, :final initialPrompt):
        ref?.read(routerProvider.notifier).openConversation(newConversationId);
        final curr = readState();
        final forkedState = curr.copyWith(
          conversationId: newConversationId,
          conversationTitle: initialPrompt ?? curr.conversationTitle,
          clearError: true,
        );
        setStateAndCache(forkedState);
        await loadConversation(newConversationId);
      case SlashOutcomeBranched(:final branchName):
        applyStateUpdate(
          targetConvId,
          (s) => s.copyWith(activeBranch: branchName, clearError: true),
        );
      case SlashOutcomePlanModeChanged(:final enabled):
        ref?.read(composerProvider.notifier).setPlanModeEnabled(enabled);
      case SlashOutcomeThinkingChanged(:final mode):
        ref?.read(composerProvider.notifier).setThinkingMode(
            ChatSessionLifecycleHelpers.parseThinkingMode(mode));
      case SlashOutcomeModelSwitched(:final modelId):
        ref?.read(composerProvider.notifier).setModelOverride(modelId);
      case SlashOutcomeClear():
        if (targetConvId != null && ref != null) {
          await ref
              .read(turnQueueProvider.notifier)
              .clearQueueFor(targetConvId);
        }
        applyStateUpdate(
          targetConvId,
          (s) => s.copyWith(
            messages: const <ChatMessage>[],
            totalTokens: 0,
            clearError: true,
          ),
        );
      case SlashOutcomeUndone(:final messageCount):
        if (targetConvId != null && ref != null) {
          final qNotifier = ref.read(turnQueueProvider.notifier);
          if (qNotifier.queueStateFor(targetConvId).isNotEmpty) {
            qNotifier.onApprovalRequested(targetConvId: targetConvId);
          }
        }
        applyStateUpdate(
          targetConvId,
          (s) => s.applyUndoneMessages(messageCount),
        );
      case SlashOutcomeRewound(:final turns, :final mode, :final summary):
        if (targetConvId != null && ref != null) {
          final qNotifier = ref.read(turnQueueProvider.notifier);
          if (qNotifier.queueStateFor(targetConvId).isNotEmpty) {
            qNotifier.onApprovalRequested(targetConvId: targetConvId);
          }
        }
        applyStateUpdate(
          targetConvId,
          (s) => s.applyRewoundMessages(turns, mode, summary),
        );
      case SlashOutcomeMessage(:final text):
        appendSlashMsg(text);
    }
  }
}
