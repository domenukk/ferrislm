import 'dart:async';

import 'package:flutter_riverpod/flutter_riverpod.dart' show Ref;

import '../../../core/services/backend_service.dart';
import '../../../core/services/turn_event.dart';
import '../../../rust/api/mirror/models.dart';
import '../../composer/models/thinking_mode.dart';
import '../../settings/data/autoresume_policy.dart';
import '../models/chat_decision_models.dart';
import '../models/chat_message.dart';
import '../models/chat_state.dart';
import 'chat_decision_actions.dart';
import 'chat_session_restore.dart';

export '../models/chat_decision_models.dart';
export 'chat_decision_actions.dart';
export 'chat_decision_queue_state_ops.dart';
export 'chat_session_restore.dart';

/// Facade and delegation layer for chat decision helpers and session lifecycle (`L107.B.1`, `L107.C.1`).
abstract final class ChatProviderHelpers {
  /// Converts string thinking mode to strongly typed [`ThinkingMode`].
  static ThinkingMode parseThinkingMode(String mode) =>
      ChatSessionLifecycleHelpers.parseThinkingMode(mode);

  /// Extracts the prompt user message and produces an updated state without the target turn.
  static (ChatMessage promptMsg, ChatState nextState)? extractAndRemoveTurn(
    ChatState state,
    String msgId, {
    bool allowNonPromptFallback = false,
  }) =>
      ChatSessionLifecycleHelpers.extractAndRemoveTurn(
        state,
        msgId,
        allowNonPromptFallback: allowNonPromptFallback,
      );

  /// Persists active conversation metadata into the backend session state.
  static Future<void> persistActiveConversation(
    BackendService backend,
    String? convId,
  ) =>
      ChatSessionLifecycleHelpers.persistActiveConversation(backend, convId);

  /// Restores session state from backend according to the active [`AutoresumePolicy`].
  static Future<void> restoreLastSession({
    required BackendService backend,
    required Ref? ref,
    required AutoresumePolicy policy,
    required ChatState Function() readState,
    required Future<void> Function(String convId) loadConversation,
    required void Function(String convId, ChatState Function(ChatState) fn)
        updateConversationState,
  }) =>
      ChatSessionLifecycleHelpers.restoreLastSession(
        backend: backend,
        ref: ref,
        policy: policy,
        readState: readState,
        loadConversation: loadConversation,
        updateConversationState: updateConversationState,
      );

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
  }) =>
      ChatDecisionActionExecutors.respondToApproval(
        backend: backend,
        readState: readState,
        readConversationState: readConversationState,
        applyStateUpdate: applyStateUpdate,
        decision: decision,
        approvalId: approvalId,
        targetConvId: targetConvId,
        ref: ref,
      );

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
  }) =>
      ChatDecisionActionExecutors.approveAllSimilar(
        backend: backend,
        readState: readState,
        readConversationState: readConversationState,
        applyStateUpdate: applyStateUpdate,
        toolName: toolName,
        decision: decision,
        targetConvId: targetConvId,
        ref: ref,
      );

  /// Transmits full structured [`UserQuestionAnswerPayload`] back to the model.
  static Future<void> respondToQuestionStructured({
    required BackendService backend,
    required ChatState Function() readState,
    required void Function(String? convId, ChatState Function(ChatState) fn)
        applyStateUpdate,
    required UserQuestionAnswerPayload answer,
    String? targetConvId,
    ChatState Function(String? convId)? readConversationState,
  }) =>
      ChatDecisionActionExecutors.respondToQuestionStructured(
        backend: backend,
        readState: readState,
        readConversationState: readConversationState,
        applyStateUpdate: applyStateUpdate,
        answer: answer,
        targetConvId: targetConvId,
      );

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
  }) =>
      ChatDecisionActionExecutors.respondToQuestion(
        backend: backend,
        readState: readState,
        readConversationState: readConversationState,
        applyStateUpdate: applyStateUpdate,
        answer: answer,
        questionId: questionId,
        structuredAnswer: structuredAnswer,
        targetConvId: targetConvId,
      );

  /// Loads trajectory messages page and produces updated [`ChatState`].
  static Future<ChatState> resolveLoadedConversationState({
    required BackendService backend,
    required String convId,
    required int activePageSize,
    required ChatState? cachedState,
  }) =>
      ChatSessionLifecycleHelpers.resolveLoadedConversationState(
        backend: backend,
        convId: convId,
        activePageSize: activePageSize,
        cachedState: cachedState,
      );

  /// Records side effects following turn/stream completion (mood, TTS, stats, telemetry, read receipts).
  static void recordStreamCompletionSideEffects({
    required Ref? ref,
    required String msgId,
    required String? targetConvId,
    required ChatState updatedConvState,
    required TurnCompleted? usage,
    required bool lastTurnUsedSpeechOrVoice,
    required int activePageSize,
    required Future<void> Function(String convId, {int pageSize})
        loadConversation,
    required Future<void> Function() refreshRuntimeCatalog,
    void Function(String convId, ChatState nextState)?
        onBackgroundConversationReloaded,
    BackendService? backend,
    bool isFocused = true,
  }) =>
      ChatSessionLifecycleHelpers.recordStreamCompletionSideEffects(
        ref: ref,
        msgId: msgId,
        targetConvId: targetConvId,
        updatedConvState: updatedConvState,
        usage: usage,
        lastTurnUsedSpeechOrVoice: lastTurnUsedSpeechOrVoice,
        activePageSize: activePageSize,
        loadConversation: loadConversation,
        refreshRuntimeCatalog: refreshRuntimeCatalog,
        onBackgroundConversationReloaded: onBackgroundConversationReloaded,
        backend: backend,
        isFocused: isFocused,
      );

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
  }) =>
      ChatDecisionActionExecutors.applySlashOutcome(
        outcome: outcome,
        targetConvId: targetConvId,
        ref: ref,
        readState: readState,
        setStateAndCache: setStateAndCache,
        applyStateUpdate: applyStateUpdate,
        onSideOpened: onSideOpened,
        onBtwAnswered: onBtwAnswered,
        loadConversation: loadConversation,
      );
}
