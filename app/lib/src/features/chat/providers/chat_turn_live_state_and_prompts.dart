import 'dart:async';
import 'dart:convert';

import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/providers/ferris_mood_provider.dart';
import '../../../core/services/turn_event.dart';
import '../../conversation/models/conversation_item.dart';
import '../../conversation/providers/conversation_list_provider.dart';
import '../../nerd_stats/state/nerd_stats_providers.dart';
import '../../tool/models/tool_approval_request.dart';
import '../../tool/models/tool_execution.dart';
import '../../tool/models/tool_lifecycle.dart';
import '../models/chat_message.dart';
import '../models/chat_state.dart';
import '../models/message_role.dart';
import '../presentation/widgets/compaction_card.dart';
import '../widgets/open_question_card.dart';
import 'chat_decision_queue.dart';
import 'chat_state_reducer.dart';
import 'turn_queue_provider.dart';

/// Live conversation state mappers and interactive prompt / compaction turn event handlers (`L151.D.3`).
abstract final class ChatTurnLiveStateAndPrompts {
  static const Set<String> _subagentToolNames = <String>{
    'spawn_subagent',
    'invoke_subagent',
    'run_workflow',
    'swarm',
    'delegate_to_peer',
  };
  static const String _waitSubagentsToolName = 'wait_subagents';

  /// Maps a started tool name to its corresponding [ConversationLiveStateModel].
  static ConversationLiveStateModel liveStateForToolStart(String toolName) {
    final String trimmed = toolName.trim();
    if (trimmed == _waitSubagentsToolName) {
      return const ConversationWaitingState(
        reason: ConversationOverviewConstants.subtitleWaitingForSubagents,
        subagentsRunning: 1,
      );
    }
    if (_subagentToolNames.contains(trimmed)) {
      return ConversationRunningSubagentsState(
        activeSubagents: 1,
        activeRoleOrTool: trimmed,
      );
    }
    return ConversationRunningToolsState(
      toolName: trimmed.isNotEmpty
          ? trimmed
          : ConversationOverviewConstants.defaultToolLabel,
    );
  }

  /// Maps a [LiveRuntimePhaseSnapshot] to its corresponding [ConversationLiveStateModel].
  static ConversationLiveStateModel liveStateFromSnapshot(
    LiveRuntimePhaseSnapshot snapshot,
  ) {
    return switch (snapshot.kind) {
      LiveRuntimePhaseKind.spawningSubagent =>
        ConversationRunningSubagentsState(
          activeSubagents: 1,
          activeRoleOrTool:
              (snapshot.detail != null && snapshot.detail!.isNotEmpty)
                  ? snapshot.detail
                  : snapshot.badgeLabel,
        ),
      LiveRuntimePhaseKind.awaitingSubagent => ConversationWaitingState(
          reason: snapshot.statusLine.isNotEmpty
              ? snapshot.statusLine
              : ConversationOverviewConstants.subtitleWaitingForSubagents,
          subagentsRunning: 1,
        ),
      LiveRuntimePhaseKind.serverBackoffRetry ||
      LiveRuntimePhaseKind.serverRateLimited ||
      LiveRuntimePhaseKind.serverFailoverToLocal ||
      LiveRuntimePhaseKind.serverUnreachable ||
      LiveRuntimePhaseKind.connectingToServer =>
        ConversationWaitingState(
          reason: snapshot.statusLine.isNotEmpty
              ? snapshot.statusLine
              : snapshot.badgeLabel,
        ),
      LiveRuntimePhaseKind.executingTool => liveStateForToolStart(
          (snapshot.detail != null && snapshot.detail!.isNotEmpty)
              ? snapshot.detail!
              : snapshot.badgeLabel,
        ),
      LiveRuntimePhaseKind.completed => const ConversationIdleState(),
      LiveRuntimePhaseKind.mountingWeights ||
      LiveRuntimePhaseKind.warmingUp ||
      LiveRuntimePhaseKind.tokenizingPrompt ||
      LiveRuntimePhaseKind.restoringPrefix ||
      LiveRuntimePhaseKind.prefillingKvCache ||
      LiveRuntimePhaseKind.routingMoeExperts ||
      LiveRuntimePhaseKind.decodingTokens ||
      LiveRuntimePhaseKind.compactingContext ||
      LiveRuntimePhaseKind.preAgentTriage ||
      LiveRuntimePhaseKind.osNpuInferring =>
        ConversationGeneratingState(
          phase: snapshot.badgeLabel.isNotEmpty
              ? snapshot.badgeLabel
              : snapshot.kind.defaultBadgeLabel,
        ),
    };
  }

  /// Handles tool approval requests, withdrawals, and user question prompts.
  static void handleInteractivePromptEvent({
    required String msgId,
    required TurnEvent event,
    required String? targetConvId,
    required String? activeConversationId,
    required Ref? ref,
    required void Function(
      String? targetConvId,
      ChatState Function(ChatState) fn,
    ) applyStateUpdate,
    required void Function(String msgId, ToolExecution tool, {String? convId})
        onAppendToolCall,
  }) {
    final bool isFocused =
        targetConvId == null || targetConvId == activeConversationId;
    switch (event) {
      case ToolApprovalRequested(
          :final approvalId,
          :final toolName,
          :final formattedArguments,
          :final configPreview
        ):
        if (isFocused) {
          ref?.read(ferrisMoodProvider.notifier).onToolApprovalRequested();
        }
        ref
            ?.read(turnQueueProvider.notifier)
            .onApprovalRequested(targetConvId: targetConvId);
        applyStateUpdate(
          targetConvId,
          (ChatState s) => s.enqueueApproval(
            ToolApprovalRequest(
              id: approvalId,
              toolName: toolName,
              formattedArgs: formattedArguments,
              provenanceTurnId: s.activeTurnId ?? approvalId,
              configPreview: configPreview,
            ),
          ),
        );
        if (targetConvId != null) {
          ref
              ?.read(conversationListProvider.notifier)
              .updateConversationLiveState(
                targetConvId,
                ConversationAwaitingDecisionState(
                  kind: PendingDecisionKindModel.toolApproval,
                  promptPreview:
                      ConversationLiveStateModel.summarizeToolApprovalPreview(
                    toolName,
                    formattedArguments,
                  ),
                ),
                isFocused: isFocused,
              );
        }
      case ApprovalWithdrawn(:final approvalId):
        applyStateUpdate(
          targetConvId,
          (ChatState s) => s.withdrawApproval(approvalId),
        );
        if (ref != null) {
          unawaited(
            ref.read(turnQueueProvider.notifier).resumeQueueFor(targetConvId),
          );
        }
        if (targetConvId != null) {
          ref
              ?.read(conversationListProvider.notifier)
              .updateConversationLiveState(
                targetConvId,
                const ConversationGeneratingState(
                  phase: ConversationOverviewConstants.subtitleRunning,
                ),
                isFocused: isFocused,
              );
        }
      case UserQuestionRequested():
        handleUserQuestionRequested(
          msgId: msgId,
          event: event,
          targetConvId: targetConvId,
          isFocused: isFocused,
          ref: ref,
          applyStateUpdate: applyStateUpdate,
          onAppendToolCall: onAppendToolCall,
        );
      default:
        break;
    }
  }

  /// Enqueues an interactive user question and records its `ask_question` tool execution.
  static void handleUserQuestionRequested({
    required String msgId,
    required UserQuestionRequested event,
    required String? targetConvId,
    required bool isFocused,
    required Ref? ref,
    required void Function(
      String? targetConvId,
      ChatState Function(ChatState) fn,
    ) applyStateUpdate,
    required void Function(String msgId, ToolExecution tool, {String? convId})
        onAppendToolCall,
  }) {
    final String qId =
        event.questionId.isNotEmpty ? event.questionId : 'ask_question';
    final List<QuestionStepSpec> parsedSteps = <QuestionStepSpec>[
      for (var i = 0; i < event.questions.length; i++)
        QuestionStepSpec.fromJson(event.questions[i], index: i),
    ];
    final List<QuestionOptionItem> optionSpecs = event.options
        .map(QuestionOptionItem.fromLabelString)
        .toList(growable: false);
    applyStateUpdate(
      targetConvId,
      (ChatState s) => s.enqueueQuestion(
        OpenQuestionViewModel(
          questionId: qId,
          question: event.question,
          options: event.options,
          allowMultiple: event.allowMultiple,
          contextWhy: event.contextWhy,
          questions: parsedSteps,
          optionSpecs: optionSpecs,
        ),
      ),
    );
    onAppendToolCall(
      msgId,
      ToolExecution(
        id: qId,
        name: 'ask_question',
        rawArgs: jsonEncode(<String, dynamic>{
          'question': event.question,
          'options': event.options,
          if (event.questions.isNotEmpty) 'questions': event.questions,
        }),
        lifecycle: ToolLifecycleState.running,
      ),
      convId: targetConvId,
    );
    if (targetConvId != null) {
      ref?.read(conversationListProvider.notifier).updateConversationLiveState(
            targetConvId,
            ConversationAwaitingDecisionState(
              kind: PendingDecisionKindModel.askQuestion,
              promptPreview: event.question,
            ),
            isFocused: isFocused,
          );
    }
  }

  /// Records a [ContextCompacted] event into telemetry and inserts a compaction card before [msgId].
  static void handleContextCompactedEvent({
    required String msgId,
    required ContextCompacted event,
    required String? targetConvId,
    required Ref? ref,
    required void Function(
      String? targetConvId,
      ChatState Function(ChatState) fn,
    ) applyStateUpdate,
  }) {
    ref?.read(nerdStatsNotifierProvider.notifier).recordCompaction(
          removedMessages: event.removedMessages,
          reclaimedBytes: event.reclaimedBytes,
        );
    applyStateUpdate(
      targetConvId,
      (ChatState s) => s.insertMessageBefore(
        msgId,
        ChatMessage(
          id: 'compaction_${DateTime.now().millisecondsSinceEpoch}',
          role: MessageRole.system,
          content: event.summaryPreview.isNotEmpty
              ? event.summaryPreview
              : '⚡ Context Compacted',
          createdAt: DateTime.now(),
          compactionInfo: CompactionInfo(
            beforeTokens: event.beforeTokens,
            afterTokens: event.afterTokens,
            evictedTurns: event.evictedTurns,
            removedMessages: event.removedMessages,
            preservedBookmarksCount: event.preservedBookmarksCount,
            preservedUserPromptsCount: event.preservedUserPromptsCount,
            summaryPreview: event.summaryPreview,
          ),
        ),
      ),
    );
  }
}
