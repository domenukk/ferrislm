import 'dart:async';

import '../../features/composer/models/line_review_comment.dart';
import '../../rust/api/mirror/ids.dart';
import '../../rust/api/mirror/models.dart';
import 'backend_service.dart';
import 'remote_backend_service.dart';
import 'turn_event.dart';
import 'webgpu_worker_conversation_store.dart';
import 'webgpu_worker_protocol.dart';

/// Coordinates `cloud:<preset>/<model>` turns delegated from [WebGpuWorkerBackendService]
/// to [RemoteBackendService] while maintaining 100% unified conversation history,
/// tool-call trajectory nodes, and failed-turn rollback in [WebGpuWorkerConversationStore].
abstract final class WebGpuWorkerCloudDelegateCoordinator {
  /// Marks an interrupted streaming assistant partial node in [convStore] as
  /// [TurnExecutionStatus.stoppedByUser] and syncs prompt history so subsequent turns
  /// observe the visible partial output without disturbing any newer turn's in-flight marker.
  static void finalizeStoppedAssistantPartial({
    required WebGpuWorkerConversationStore convStore,
    required String convId,
    required String messageId,
  }) {
    final List<MessageNodeDto>? traj =
        convStore.trajectoryByConversation[convId];
    if (traj == null) return;
    final int idx =
        traj.indexWhere((MessageNodeDto m) => m.id.field0 == messageId);
    if (idx < 0 ||
        traj[idx].role != Role.assistant ||
        traj[idx].executionStatus == TurnExecutionStatus.stoppedByUser) {
      return;
    }
    traj[idx] = WebGpuWorkerStoreCodec.copyNode(
      traj[idx],
      executionStatus: TurnExecutionStatus.stoppedByUser,
    );
    convStore.history[convId] = WebGpuWorkerStoreCodec.buildPromptHistory(traj);
    convStore.clearInFlightIfMatching(convId, messageId);
    convStore.persist(changedConversationId: convId);
  }

  /// Executes [WebGpuWorkerBackendService.stop] using a synchronous pre-await snapshot so
  /// unawaited stream cancellation cannot drop local request tracking before worker `abort`,
  /// and remote [cloudTurnDelegate] cancel is invoked only for delegated `cloud:*` turns.
  static Future<void> stopTrackedTurns({
    required String turn,
    required WebGpuWorkerConversationStore convStore,
    required Map<String, int> turnToRequestId,
    required Map<String, int> convToRequestId,
    required Map<String, String> convActiveTurns,
    required Set<String> activeDelegatedCloudTurns,
    required Set<String> abortedTurns,
    required Set<String> pausedTurns,
    required Set<int> abortedRequestIds,
    required Map<int, Completer<void>> pauseGates,
    required Map<String, Completer<ApprovalDecision>> pendingApprovals,
    required int activeRequestId,
    required BackendService? cloudTurnDelegate,
    required int? Function(String turnOrConv) resolveRequestId,
    required Future<void> Function({int? requestId}) abortGeneration,
  }) async {
    final snap = captureStopSnapshot(
      turn: turn,
      turnToRequestId: turnToRequestId,
      convToRequestId: convToRequestId,
      convActiveTurns: convActiveTurns,
      activeDelegatedCloudTurns: activeDelegatedCloudTurns,
      resolveRequestId: resolveRequestId,
    );
    if (turn.isNotEmpty) {
      abortedTurns.add(turn);
      pausedTurns.remove(turn);
    }
    if (snap.activeConvTurn != null) {
      abortedTurns.add(snap.activeConvTurn!);
      pausedTurns.remove(snap.activeConvTurn!);
    }
    for (final int rid in snap.allLocalRequestIds) {
      abortedTurns.add('turn_$rid');
      final Completer<void>? gate = pauseGates.remove(rid);
      if (gate != null && !gate.isCompleted) gate.complete();
      for (final MapEntry<String, int> entry in convToRequestId.entries) {
        if (entry.value == rid) {
          finalizeStoppedAssistantPartial(
            convStore: convStore,
            convId: entry.key,
            messageId: 'msg_$rid',
          );
        }
      }
    }
    final List<String> pendingKeys = turn.isEmpty
        ? pendingApprovals.keys.toList()
        : pendingApprovals.keys
            .where((String k) =>
                k.startsWith('${turn}_') ||
                (snap.activeConvTurn != null &&
                    k.startsWith('${snap.activeConvTurn}_')))
            .toList();
    for (final String key in pendingKeys) {
      final Completer<ApprovalDecision>? pending = pendingApprovals.remove(key);
      if (pending != null && !pending.isCompleted) {
        pending.complete(ApprovalDecision.deny);
      }
    }
    if (cloudTurnDelegate != null && snap.cloudTurnTarget != null) {
      await cloudTurnDelegate.stop(snap.cloudTurnTarget!);
    }
    final Set<int> toAbort = <int>{...snap.allLocalRequestIds};
    if (toAbort.isEmpty && snap.cloudTurnTarget == null) {
      final int? parsed = turn.isNotEmpty ? resolveRequestId(turn) : null;
      if (parsed != null && parsed > 0) {
        toAbort.add(parsed);
      } else if (cloudTurnDelegate == null && activeRequestId > 0) {
        toAbort.add(activeRequestId);
      }
    }
    for (final int rid in toAbort) {
      if (abortedRequestIds.add(rid)) {
        await abortGeneration(requestId: rid);
      }
    }
  }

  /// Resolves the synchronous stop plan for [WebGpuWorkerBackendService.stop] before any `await`
  /// so an unawaited stream cancellation's `finally` cleanup cannot erase the local request ID
  /// before `abort` is dispatched to the Web Worker.
  static ({
    String? activeConvTurn,
    bool hasTrackedLocal,
    int? localRequestId,
    Set<int> allLocalRequestIds,
    String? cloudTurnTarget,
  }) captureStopSnapshot({
    required String turn,
    required Map<String, int> turnToRequestId,
    required Map<String, int> convToRequestId,
    required Map<String, String> convActiveTurns,
    required Set<String> activeDelegatedCloudTurns,
    required int? Function(String turnOrConv) resolveRequestId,
  }) {
    final String? activeConvTurn =
        turn.isNotEmpty ? convActiveTurns[turn] : null;
    final bool hasTrackedLocal = turn.isEmpty
        ? (turnToRequestId.isNotEmpty || convToRequestId.isNotEmpty)
        : (turnToRequestId.containsKey(turn) ||
            convToRequestId.containsKey(turn) ||
            (activeConvTurn != null &&
                turnToRequestId.containsKey(activeConvTurn)));
    final int? localRequestId = hasTrackedLocal && turn.isNotEmpty
        ? (resolveRequestId(turn) ??
            (activeConvTurn != null ? resolveRequestId(activeConvTurn) : null))
        : null;
    final Set<int> allLocalRequestIds = turn.isEmpty
        ? <int>{...turnToRequestId.values, ...convToRequestId.values}
        : <int>{if (localRequestId != null) localRequestId};
    final String resolvedCloud = activeConvTurn ?? turn;
    final String? cloudTurnTarget = turn.isEmpty
        ? (activeDelegatedCloudTurns.isNotEmpty ? '' : null)
        : ((activeDelegatedCloudTurns.contains(turn) ||
                activeDelegatedCloudTurns.contains(resolvedCloud))
            ? resolvedCloud
            : null);
    return (
      activeConvTurn: activeConvTurn,
      hasTrackedLocal: hasTrackedLocal,
      localRequestId: localRequestId,
      allLocalRequestIds: allLocalRequestIds,
      cloudTurnTarget: cloudTurnTarget,
    );
  }

  static void _rollbackUnansweredTurnNodes({
    required WebGpuWorkerConversationStore convStore,
    required String convId,
    required String userMsgId,
    required String assistantMsgId,
  }) {
    final List<MessageNodeDto>? traj =
        convStore.trajectoryByConversation[convId];
    if (traj == null || traj.isEmpty) {
      return;
    }
    final int beforeLen = traj.length;
    traj.removeWhere(
      (MessageNodeDto node) =>
          node.id.field0 == userMsgId || node.id.field0 == assistantMsgId,
    );
    if (traj.length == beforeLen) {
      return;
    }
    convStore.history[convId] = WebGpuWorkerStoreCodec.buildPromptHistory(traj);
    convStore.syncSummaryCount(convId, traj.length);
    convStore.persist(changedConversationId: convId);
  }

  static void _ensureAssistantPlaceholderNode({
    required WebGpuWorkerConversationStore convStore,
    required String convId,
    required String assistantMsgId,
    required String targetCloudModel,
  }) {
    final List<MessageNodeDto> traj = convStore.trajectoryByConversation
        .putIfAbsent(convId, () => <MessageNodeDto>[]);
    final bool exists =
        traj.any((MessageNodeDto m) => m.id.field0 == assistantMsgId);
    if (exists) return;
    final BigInt nowSecs =
        BigInt.from(DateTime.now().millisecondsSinceEpoch ~/ 1000);
    traj.add(
      TrajectoryMessage(
        id: MessageId(field0: assistantMsgId),
        role: Role.assistant,
        content: const <ContentPart>[],
        createdAtSecs: nowSecs,
        model: targetCloudModel,
        completionTokenCount: 0,
        stats: null,
        executionStatus: TurnExecutionStatus.streaming,
        attachments: const <AttachmentRef>[],
        siblingBranches: const <BranchId>[],
        activeSiblingIndex: BigInt.zero,
        effectiveTokens: 0,
      ),
    );
    convStore.syncSummaryCount(convId, traj.length);
    convStore.persist();
  }

  /// Syncs [convStore] history into [remoteDelegate], streams the delegated `cloud:*` turn,
  /// and records user, tool, and assistant trajectory nodes back into [convStore].
  static Stream<TurnEvent> streamDelegatedCloudTurn({
    required BackendService remoteDelegate,
    required WebGpuWorkerConversationStore convStore,
    required String convId,
    required UserInput input,
    required String targetCloudModel,
    required int requestId,
    required void Function(String turnId) onRegisterActiveTurn,
    required void Function(String turnId) onUnregisterActiveTurn,
  }) async* {
    final List<MessageNodeDto> priorNodes = List<MessageNodeDto>.of(
      convStore.trajectoryByConversation[convId] ?? const <MessageNodeDto>[],
    );
    String existingTitle = 'New Chat';
    for (final ConversationSummary summary in convStore.conversations) {
      if (summary.id.field0 == convId) {
        existingTitle = summary.title;
        break;
      }
    }
    if (remoteDelegate is RemoteBackendService) {
      remoteDelegate.syncHistoryFromTrajectoryNodes(
        convId,
        priorNodes,
        title: existingTitle,
      );
    }

    final String userMsgId = (input.clientMessageId != null &&
            input.clientMessageId!.trim().isNotEmpty)
        ? input.clientMessageId!.trim()
        : 'msg_${requestId}_user';
    String assistantMsgId = 'msg_$requestId';
    String trackedTurnId = 'turn_$requestId';

    final String effectivePromptText =
        LineReviewComment.injectWireAnchorsIfMissing(
      input.text,
      input.lineComments,
    );
    final UserInput correlatedInput = UserInput(
      text: effectivePromptText,
      attachments: input.attachments,
      lineComments: input.lineComments,
      enableThinking: input.enableThinking,
      modelOverride: input.modelOverride,
      inputProvenance: input.inputProvenance,
    ).withClientMessageId(userMsgId);
    convStore.recordUserTurn(
      convId: convId,
      promptText: effectivePromptText,
      userMsgId: userMsgId,
      targetModel: targetCloudModel,
      attachments: input.attachments,
    );

    WebGpuGenerationStreamDecoder stepDecoder = WebGpuGenerationStreamDecoder(
      requestId: requestId,
      weightsFormat: null,
    );
    final Map<String, ({String toolName, String argumentsJson})> startedTools =
        <String, ({String toolName, String argumentsJson})>{};
    bool hasAssistantNodeCommitted = false;
    bool hadAnyAssistantOutput = false;
    bool completedSuccessfully = false;
    bool sawTurnFailed = false;
    int stepCounter = 0;

    void flushStepTextBeforeTools() {
      if (stepDecoder.assistantReply.isEmpty &&
          stepDecoder.reasoningReply.isEmpty) {
        _ensureAssistantPlaceholderNode(
          convStore: convStore,
          convId: convId,
          assistantMsgId: assistantMsgId,
          targetCloudModel: targetCloudModel,
        );
        hasAssistantNodeCommitted = true;
        return;
      }
      convStore.recordAssistantReply(
        convId: convId,
        messageId: assistantMsgId,
        targetModel: targetCloudModel,
        decoder: stepDecoder,
        historyMessageId: '${assistantMsgId}_step_${stepCounter++}',
        appendToTrajectoryNode: hasAssistantNodeCommitted,
      );
      hasAssistantNodeCommitted = true;
      stepDecoder = WebGpuGenerationStreamDecoder(
        requestId: requestId,
        promptTokens: stepDecoder.promptTokens,
        weightsFormat: null,
      );
    }

    onRegisterActiveTurn(trackedTurnId);
    try {
      await for (final TurnEvent event
          in remoteDelegate.send(convId, correlatedInput)) {
        switch (event) {
          case TurnStarted(:final String turnId, :final String messageId):
            if (turnId.isNotEmpty && turnId != trackedTurnId) {
              onUnregisterActiveTurn(trackedTurnId);
              trackedTurnId = turnId;
              onRegisterActiveTurn(trackedTurnId);
            }
            if (messageId.isNotEmpty) {
              assistantMsgId = messageId;
            }
          case TitleGenerated(:final String title):
            convStore.rename(convId, title);
          case ReasoningDelta(:final String text):
            if (text.isNotEmpty) {
              hadAnyAssistantOutput = true;
              stepDecoder.reasoningReply.write(text);
              if (!hasAssistantNodeCommitted) {
                convStore.upsertStreamingAssistantPartial(
                  convId: convId,
                  messageId: assistantMsgId,
                  targetModel: targetCloudModel,
                  decoder: stepDecoder,
                );
              }
            }
          case TextDelta(:final String text):
            if (text.isNotEmpty) {
              hadAnyAssistantOutput = true;
              stepDecoder.assistantReply.write(text);
              stepDecoder.completionTokens++;
              if (!hasAssistantNodeCommitted) {
                convStore.upsertStreamingAssistantPartial(
                  convId: convId,
                  messageId: assistantMsgId,
                  targetModel: targetCloudModel,
                  decoder: stepDecoder,
                );
              }
            }
          case ToolCallStarted(
              :final String callId,
              :final String toolName,
              :final String argumentsJson,
            ):
            hadAnyAssistantOutput = true;
            flushStepTextBeforeTools();
            startedTools[callId] = (
              toolName: toolName,
              argumentsJson: argumentsJson,
            );
          case ToolCallCompleted(
              :final String callId,
              :final bool succeeded,
              :final String resultPreview,
              :final Duration duration,
            ):
            hadAnyAssistantOutput = true;
            final ({String toolName, String argumentsJson})? meta =
                startedTools[callId];
            convStore.recordToolTurn(
              convId: convId,
              toolMsgId: '${callId}_result',
              toolOutputText: resultPreview,
              targetModel: targetCloudModel,
              assistantMessageId: assistantMsgId,
              toolCallId: callId,
              toolName: meta?.toolName ?? 'tool',
              argumentsJson: meta?.argumentsJson ?? '{}',
              isError: !succeeded,
              duration: duration,
            );
          case TurnStatsSampled(
              :final double tokensPerSecond,
              :final double ttftMs,
            ):
            stepDecoder.lastTokPerSec = tokensPerSecond;
            stepDecoder.lastTtftMs = ttftMs;
          case TurnCompleted(
              :final int promptTokens,
              :final int completionTokens,
              :final double tokensPerSecond,
              :final double ttftMs,
            ):
            stepDecoder.promptTokens = promptTokens;
            if (completionTokens > stepDecoder.completionTokens) {
              stepDecoder.completionTokens = completionTokens;
            }
            stepDecoder.lastTokPerSec = tokensPerSecond;
            stepDecoder.lastTtftMs = ttftMs;
            convStore.recordAssistantReply(
              convId: convId,
              messageId: assistantMsgId,
              targetModel: targetCloudModel,
              decoder: stepDecoder,
              appendToTrajectoryNode: hasAssistantNodeCommitted,
            );
            completedSuccessfully = true;
          case TurnFailed():
            sawTurnFailed = true;
            if (!hadAnyAssistantOutput) {
              _rollbackUnansweredTurnNodes(
                convStore: convStore,
                convId: convId,
                userMsgId: userMsgId,
                assistantMsgId: assistantMsgId,
              );
            }
          default:
            break;
        }
        yield event;
      }

      if (!completedSuccessfully && !sawTurnFailed) {
        if (hadAnyAssistantOutput) {
          convStore.recordAssistantReply(
            convId: convId,
            messageId: assistantMsgId,
            targetModel: targetCloudModel,
            decoder: stepDecoder,
            appendToTrajectoryNode: hasAssistantNodeCommitted,
          );
        } else {
          _rollbackUnansweredTurnNodes(
            convStore: convStore,
            convId: convId,
            userMsgId: userMsgId,
            assistantMsgId: assistantMsgId,
          );
        }
      }
    } on Object {
      if (!hadAnyAssistantOutput) {
        _rollbackUnansweredTurnNodes(
          convStore: convStore,
          convId: convId,
          userMsgId: userMsgId,
          assistantMsgId: assistantMsgId,
        );
      }
      rethrow;
    } finally {
      onUnregisterActiveTurn(trackedTurnId);
    }
  }
}
