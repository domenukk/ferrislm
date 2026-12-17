import 'dart:async';

import 'package:flutter/foundation.dart' show debugPrint;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/notifications/notification_coordinator.dart';
import '../../../core/providers/ferris_mood_provider.dart';
import '../../../core/services/turn_event.dart';
import '../../../rust/api/mirror/models.dart';
import '../../conversation/models/conversation_item.dart';
import '../../conversation/providers/conversation_list_provider.dart';
import '../../nerd_stats/state/nerd_stats_providers.dart';
import '../../tasks/providers/scheduled_tasks_provider.dart';
import '../../tasks/providers/scheduled_wakeups_provider.dart';
import '../../terminal/terminal_agent_tool_dispatcher.dart';
import '../../tool/models/tool_execution.dart';
import '../../tool/models/tool_lifecycle.dart';
import '../models/chat_message.dart';
import '../models/chat_state.dart';
import '../models/message_model_binding.dart';
import '../models/message_role.dart';
import '../models/message_stats.dart';
import 'chat_state_reducer.dart';
import 'chat_turn_live_state_and_prompts.dart';
import 'turn_queue_provider.dart';

export 'chat_turn_live_state_and_prompts.dart';

/// Helpers for chat turn event dispatching, streaming response assembly, and think-tag parsing (`L151.D.3`).
abstract final class ChatTurnHelpers {
  static const String _defaultThinkTagKey = '__default__';
  static const String _openThinkTag = '<think>';
  static const String _closeThinkTag = '</think>';
  static const Set<String> _schedulingToolNames = <String>{
    'schedule',
    'manage_tasks',
  };

  /// Refreshes the scheduled task list (when mounted) and re-syncs the OS wake-up bridge.
  static void syncScheduledTasksAndWakeups(Ref? ref) {
    if (ref == null) {
      return;
    }
    if (ref.exists(scheduledTasksProvider)) {
      unawaited(ref.read(scheduledTasksProvider.notifier).refresh());
    } else {
      ref.invalidate(wakeupStatusProvider);
      ref.read(wakeupStatusProvider);
    }
  }

  static bool _hasMatchingSchedulingTool(
    ChatState state, {
    required String msgId,
    required String callId,
  }) {
    for (final ChatMessage msg in state.messages) {
      if (msg.id != msgId) continue;
      for (final ToolExecution tool in msg.tools) {
        if (tool.id == callId) {
          return _schedulingToolNames.contains(tool.name.trim().toLowerCase());
        }
      }
    }
    return false;
  }

  static final Expando<Map<String, String>> _holdbackByThinkMap =
      Expando<Map<String, String>>('ChatTurnHelpers.pendingThinkTagBuffers');

  static Map<String, String> _resolveHoldbackMap(
    Map<String, bool> insideThinkTags,
    Map<String, String>? pendingThinkTagBuffers,
  ) {
    if (pendingThinkTagBuffers != null) {
      return pendingThinkTagBuffers;
    }
    return _holdbackByThinkMap[insideThinkTags] ??= <String, String>{};
  }

  /// Resets both `<think>` state and any held partial-tag prefix for [convId].
  static void resetThinkTagState(
    Map<String, bool> insideThinkTags,
    String? convId, {
    Map<String, String>? pendingThinkTagBuffers,
  }) {
    final String stateKey = convId ?? _defaultThinkTagKey;
    insideThinkTags[stateKey] = false;
    _resolveHoldbackMap(insideThinkTags, pendingThinkTagBuffers)
        .remove(stateKey);
  }

  /// Returns the length (`0` .. `targetTag.length - 1`) of the longest trailing
  /// substring of [text] that is a proper non-empty prefix of `<think>` (when
  /// [insideThink] is `false`) or `</think>` (when [insideThink] is `true`).
  static int heldTagPrefixLength(String text, {required bool insideThink}) {
    if (text.isEmpty) return 0;
    final String targetTag = insideThink ? _closeThinkTag : _openThinkTag;
    final int maxPrefixLen = targetTag.length - 1;
    final int candidateMax =
        text.length < maxPrefixLen ? text.length : maxPrefixLen;
    for (int len = candidateMax; len >= 1; len--) {
      final String suffix = text.substring(text.length - len);
      if (targetTag.startsWith(suffix)) {
        return len;
      }
    }
    return 0;
  }

  /// Flushes any trailing partial `<think>` / `</think>` prefix held for [convId]
  /// when a turn finishes or switches into a non-text tool step.
  static void flushPendingThinkTagBuffer({
    required String msgId,
    required String? convId,
    required String? activeConversationId,
    required bool turnUsedMic,
    required Map<String, bool> insideThinkTags,
    Map<String, String>? pendingThinkTagBuffers,
    required void Function(String msgId, String reasoningText, {String? convId})
        onAppendReasoning,
    required void Function(
      String? targetConvId,
      ChatState Function(ChatState) fn,
    ) applyStateUpdate,
    void Function(String msgId, String chunk, {required bool inputWasStt})?
        onEnqueueTts,
  }) {
    final String? targetConvId = convId ?? activeConversationId;
    final String stateKey = targetConvId ?? _defaultThinkTagKey;
    final Map<String, String> holdbackBuffers = _resolveHoldbackMap(
      insideThinkTags,
      pendingThinkTagBuffers,
    );
    final String heldPrefix = holdbackBuffers.remove(stateKey) ?? '';
    if (heldPrefix.isEmpty) return;
    final bool insideThink = insideThinkTags[stateKey] ?? false;
    if (insideThink) {
      onAppendReasoning(msgId, heldPrefix, convId: targetConvId);
    } else {
      applyStateUpdate(
        targetConvId,
        (ChatState s) => s.appendDelta(msgId, heldPrefix),
      );
      onEnqueueTts?.call(msgId, heldPrefix, inputWasStt: turnUsedMic);
    }
  }

  /// Processes a streaming delta text chunk, extracting `<think>` and `</think>` tags
  /// into reasoning or regular content deltas with split-chunk partial-tag holdback.
  static void appendStreamingDelta({
    required String msgId,
    required String deltaText,
    required String? convId,
    required String? activeConversationId,
    required bool turnUsedMic,
    required Map<String, bool> insideThinkTags,
    Map<String, String>? pendingThinkTagBuffers,
    required void Function(String msgId, String reasoningText, {String? convId})
        onAppendReasoning,
    required void Function(
      String? targetConvId,
      ChatState Function(ChatState) fn,
    ) applyStateUpdate,
    required void Function(String msgId, String chunk,
            {required bool inputWasStt})
        onEnqueueTts,
  }) {
    final String? targetConvId = convId ?? activeConversationId;
    final String stateKey = targetConvId ?? _defaultThinkTagKey;
    final Map<String, String> holdbackBuffers = _resolveHoldbackMap(
      insideThinkTags,
      pendingThinkTagBuffers,
    );
    final String previousHeld = holdbackBuffers.remove(stateKey) ?? '';
    String remaining =
        previousHeld.isEmpty ? deltaText : '$previousHeld$deltaText';
    bool insideThink = insideThinkTags[stateKey] ?? false;

    void emitVisible(String text) {
      if (text.isEmpty) return;
      applyStateUpdate(
        targetConvId,
        (ChatState s) => s.appendDelta(msgId, text),
      );
      onEnqueueTts(msgId, text, inputWasStt: turnUsedMic);
    }

    void emitReasoning(String text) {
      if (text.isEmpty) return;
      onAppendReasoning(msgId, text, convId: targetConvId);
    }

    while (remaining.isNotEmpty) {
      if (insideThink) {
        final int closeIdx = remaining.indexOf(_closeThinkTag);
        if (closeIdx < 0) {
          final int holdLen = heldTagPrefixLength(
            remaining,
            insideThink: true,
          );
          if (holdLen > 0) {
            emitReasoning(remaining.substring(0, remaining.length - holdLen));
            holdbackBuffers[stateKey] =
                remaining.substring(remaining.length - holdLen);
          } else {
            emitReasoning(remaining);
          }
          remaining = '';
        } else {
          emitReasoning(remaining.substring(0, closeIdx));
          insideThink = false;
          insideThinkTags[stateKey] = false;
          remaining = remaining.substring(closeIdx + _closeThinkTag.length);
        }
      } else {
        final int openIdx = remaining.indexOf(_openThinkTag);
        if (openIdx < 0) {
          final int holdLen = heldTagPrefixLength(
            remaining,
            insideThink: false,
          );
          if (holdLen > 0) {
            emitVisible(remaining.substring(0, remaining.length - holdLen));
            holdbackBuffers[stateKey] =
                remaining.substring(remaining.length - holdLen);
          } else {
            emitVisible(remaining);
          }
          remaining = '';
        } else {
          emitVisible(remaining.substring(0, openIdx));
          insideThink = true;
          insideThinkTags[stateKey] = true;
          remaining = remaining.substring(openIdx + _openThinkTag.length);
        }
      }
    }
    insideThinkTags[stateKey] = insideThink;
  }

  /// Dispatches a backend [TurnEvent] onto [ChatState] and triggers appropriate Riverpod notifications.
  static void handleIncomingEvent({
    required String msgId,
    required TurnEvent event,
    required String? convId,
    required String? activeConversationId,
    required Ref? ref,
    required Map<String, TurnCompleted> completedUsages,
    Map<String, String>? backendMessageIdsByLocalId,
    required void Function(
      String? targetConvId,
      ChatState Function(ChatState) fn,
    ) applyStateUpdate,
    required void Function(String msgId, String text, {String? convId})
        onAppendStreamingDelta,
    required void Function(String msgId, String text, {String? convId})
        onAppendReasoningDelta,
    required void Function(String msgId, ToolExecution tool, {String? convId})
        onAppendToolCall,
    required void Function(String msgId, {String? convId}) onStreamDone,
    required void Function(Object error, {String? convId}) onStreamError,
    void Function(String msgId, {String? convId})? onFlushPendingThinkTag,
  }) {
    final String? targetConvId = convId ?? activeConversationId;
    final bool isFocused =
        targetConvId == null || targetConvId == activeConversationId;
    switch (event) {
      case TurnStarted() ||
            TurnResumed() ||
            TurnCommitted() ||
            TurnQueued() ||
            TextDelta() ||
            BtwStreamDelta() ||
            ReasoningDelta():
        if (event is TurnCommitted) {
          onFlushPendingThinkTag?.call(msgId, convId: targetConvId);
        }
        _handleStreamDeltaOrLifecycleEvent(
          msgId: msgId,
          event: event,
          targetConvId: targetConvId,
          isFocused: isFocused,
          ref: ref,
          backendMessageIdsByLocalId: backendMessageIdsByLocalId,
          applyStateUpdate: applyStateUpdate,
          onAppendStreamingDelta: onAppendStreamingDelta,
          onAppendReasoningDelta: onAppendReasoningDelta,
        );
      case ToolCallStarted() ||
            ToolStreamChunk() ||
            ToolCallCompleted() ||
            AsyncToolCompleted():
        if (event is ToolCallStarted) {
          onFlushPendingThinkTag?.call(msgId, convId: targetConvId);
        }
        _handleToolExecutionEvent(
          msgId: msgId,
          event: event,
          targetConvId: targetConvId,
          activeConversationId: activeConversationId,
          ref: ref,
          applyStateUpdate: applyStateUpdate,
          onAppendToolCall: onAppendToolCall,
        );
      case ToolApprovalRequested() ||
            ApprovalWithdrawn() ||
            UserQuestionRequested():
        ChatTurnLiveStateAndPrompts.handleInteractivePromptEvent(
          msgId: msgId,
          event: event,
          targetConvId: targetConvId,
          activeConversationId: activeConversationId,
          ref: ref,
          applyStateUpdate: applyStateUpdate,
          onAppendToolCall: onAppendToolCall,
        );
      case TerminalBlockStarted(
          :final blockId,
          :final origin,
          :final command,
          :final cwd,
        ):
        TerminalAgentToolDispatcher.recordTerminalBlockStarted(
          blockId: blockId,
          origin: origin,
          command: command,
          cwd: cwd,
          ref: ref,
        );
      case TerminalOutputDelta(
          :final blockId,
          :final text,
          :final isStderr,
        ):
        TerminalAgentToolDispatcher.recordTerminalOutputDelta(
          blockId: blockId,
          text: text,
          isStderr: isStderr,
          ref: ref,
        );
      case TerminalBlockFinished(
          :final blockId,
          :final status,
          :final durationMs,
        ):
        TerminalAgentToolDispatcher.recordTerminalBlockFinished(
          blockId: blockId,
          status: status,
          durationMs: durationMs,
          ref: ref,
        );
      case TurnUserNotice(
          :final severity,
          :final placement,
          :final title,
          :final message,
          :final dedupKey,
          :final systemPriority,
        ):
        final NoticeSeverity resolvedSeverity =
            switch (severity.trim().toLowerCase()) {
          'error' || 'critical' => NoticeSeverity.error,
          'warning' || 'warn' => NoticeSeverity.warning,
          'success' || 'ok' => NoticeSeverity.success,
          _ => NoticeSeverity.info,
        };
        final NoticePlacement resolvedPlacement =
            switch (placement.trim().toLowerCase()) {
          'system_banner' || 'systembanner' => NoticePlacement.systemBanner,
          'inline_turn' || 'inlineturn' => NoticePlacement.inlineTurn,
          _ => NoticePlacement.toastPill,
        };
        final SystemNoticePriority? resolvedPriority = systemPriority == null
            ? null
            : switch (systemPriority.trim().toLowerCase()) {
                'action_required' ||
                'actionrequiredinotherchat' =>
                  SystemNoticePriority.actionRequiredInOtherChat,
                'storage_or_config_degraded' ||
                'storageorconfigdegraded' =>
                  SystemNoticePriority.storageOrConfigDegraded,
                'hardware_fallback' ||
                'hardwarefallback' =>
                  SystemNoticePriority.hardwareFallback,
                _ => SystemNoticePriority.updateAvailable,
              };
        final NotificationCoordinator coordinator = ref != null
            ? ref.read(notificationCoordinatorProvider.notifier)
            : NotificationCoordinator.shared;
        coordinator.notify(
          title: title.trim().isNotEmpty ? title.trim() : message.trim(),
          detail: message.trim().isNotEmpty && message.trim() != title.trim()
              ? message.trim()
              : null,
          severity: resolvedSeverity,
          placement: resolvedPlacement,
          dedupKey: dedupKey,
          systemPriority: resolvedPriority,
        );
      case AttentionAlert(:final preview):
        final NotificationCoordinator coordinator = ref != null
            ? ref.read(notificationCoordinatorProvider.notifier)
            : NotificationCoordinator.shared;
        coordinator.notify(
          title: preview,
          severity: NoticeSeverity.info,
          placement: NoticePlacement.systemBanner,
          dedupKey: 'action_required:${targetConvId ?? 'background'}',
          systemPriority: SystemNoticePriority.actionRequiredInOtherChat,
        );
      case EnsembleTurnCreated() ||
            EnsembleBranchUpdated() ||
            EnsembleTurnResolved():
        break;
      case ContextCompacted():
        ChatTurnLiveStateAndPrompts.handleContextCompactedEvent(
          msgId: msgId,
          event: event,
          targetConvId: targetConvId,
          ref: ref,
          applyStateUpdate: applyStateUpdate,
        );
      case TurnStatsSampled() ||
            InferenceTelemetry() ||
            ConflictResolutionRequired() ||
            TurnOperationProgress() ||
            TurnLivePhaseChanged() ||
            EventLoss() ||
            TitleGenerated() ||
            ConversationSummaryUpdated():
        _handleTelemetryOrSystemEvent(
          msgId: msgId,
          event: event,
          targetConvId: targetConvId,
          activeConversationId: activeConversationId,
          ref: ref,
          applyStateUpdate: applyStateUpdate,
        );
      case TurnCompleted():
        if (targetConvId != null) completedUsages[targetConvId] = event;
        onStreamDone(msgId, convId: targetConvId);
      case TurnFailed(:final message):
        onStreamError(message, convId: targetConvId);
    }
  }

  static void _handleStreamDeltaOrLifecycleEvent({
    required String msgId,
    required TurnEvent event,
    required String? targetConvId,
    required bool isFocused,
    required Ref? ref,
    required Map<String, String>? backendMessageIdsByLocalId,
    required void Function(
      String? targetConvId,
      ChatState Function(ChatState) fn,
    ) applyStateUpdate,
    required void Function(String msgId, String text, {String? convId})
        onAppendStreamingDelta,
    required void Function(String msgId, String text, {String? convId})
        onAppendReasoningDelta,
  }) {
    switch (event) {
      case TurnStarted(:final turnId, :final messageId) ||
            TurnResumed(:final turnId, :final messageId):
        if (backendMessageIdsByLocalId != null && messageId.isNotEmpty) {
          backendMessageIdsByLocalId[msgId] = messageId;
        }
        applyStateUpdate(
          targetConvId,
          (ChatState s) => s
              .setAwaitingCompute(msgId, isAwaiting: false)
              .copyWith(activeTurnId: turnId),
        );
        if (isFocused) {
          ref?.read(ferrisMoodProvider.notifier).onThinkingStarted();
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
      case TurnCommitted():
        applyStateUpdate(
            targetConvId, (ChatState s) => s.markTurnCommitted(msgId));
      case TurnQueued(:final position):
        applyStateUpdate(
            targetConvId,
            (ChatState s) =>
                s.setAwaitingCompute(msgId, isAwaiting: position > 0));
        if (targetConvId != null) {
          ref
              ?.read(conversationListProvider.notifier)
              .updateConversationLiveState(
                targetConvId,
                position > 0
                    ? ConversationQueuedState(position: position)
                    : const ConversationGeneratingState(
                        phase: ConversationOverviewConstants.subtitleRunning,
                      ),
                isFocused: isFocused,
              );
        }
      case TextDelta(:final text) || BtwStreamDelta(:final text):
        if (isFocused) {
          ref?.read(ferrisMoodProvider.notifier).onStreamingStarted();
        }
        onAppendStreamingDelta(msgId, text, convId: targetConvId);
      case ReasoningDelta(:final text):
        if (isFocused) {
          ref?.read(ferrisMoodProvider.notifier).onThinkingStarted();
        }
        onAppendReasoningDelta(msgId, text, convId: targetConvId);
      default:
        break;
    }
  }

  static void _handleTelemetryOrSystemEvent({
    required String msgId,
    required TurnEvent event,
    required String? targetConvId,
    required String? activeConversationId,
    required Ref? ref,
    required void Function(
      String? targetConvId,
      ChatState Function(ChatState) fn,
    ) applyStateUpdate,
  }) {
    switch (event) {
      case TurnStatsSampled(
              :final tokensPerSecond,
              :final ttftMs,
              :final interTokenLatencyMs,
            ) ||
            InferenceTelemetry(
              :final tokensPerSecond,
              :final ttftMs,
              :final interTokenLatencyMs,
            ):
        if (targetConvId == null || targetConvId == activeConversationId) {
          ref?.read(nerdStatsNotifierProvider.notifier).ingestFrame(
                buildSampledStatsFrame(
                  tokensPerSecond: tokensPerSecond,
                  ttftMs: ttftMs,
                  interTokenLatencyMs: interTokenLatencyMs,
                ),
              );
        }
      case ConflictResolutionRequired(:final summary):
        final ChatMessage conflictMsg = ChatMessage(
          id: 'conflict_${DateTime.now().millisecondsSinceEpoch}',
          role: MessageRole.system,
          content: summary,
          createdAt: DateTime.now(),
        );
        applyStateUpdate(
          targetConvId,
          (ChatState s) =>
              s.copyWith(messages: <ChatMessage>[...s.messages, conflictMsg]),
        );
      case TurnOperationProgress():
        final LiveRuntimePhaseSnapshot synthSnapshot =
            LiveRuntimePhaseSnapshot.fromOperationProgress(event);
        applyStateUpdate(
          targetConvId,
          (ChatState s) => s.setLivePhase(msgId, synthSnapshot),
        );
        if (targetConvId != null) {
          ref
              ?.read(conversationListProvider.notifier)
              .updateConversationLiveState(
                targetConvId,
                ChatTurnLiveStateAndPrompts.liveStateFromSnapshot(
                  synthSnapshot,
                ),
                liveStatusLabel: synthSnapshot.statusLine,
                isFocused: targetConvId == activeConversationId,
              );
        }
      case TurnLivePhaseChanged(:final snapshot):
        applyStateUpdate(
          targetConvId,
          (ChatState s) => s.setLivePhase(msgId, snapshot),
        );
        if (targetConvId != null) {
          ref
              ?.read(conversationListProvider.notifier)
              .updateConversationLiveState(
                targetConvId,
                ChatTurnLiveStateAndPrompts.liveStateFromSnapshot(snapshot),
                liveStatusLabel: snapshot.statusLine,
                isFocused: targetConvId == activeConversationId,
              );
        }
      case EventLoss(:final droppedEvents, :final sinceSeq):
        debugPrint(
          'ChatNotifier: sink stall (dropped=$droppedEvents, since_seq=$sinceSeq)',
        );
      case TitleGenerated() || ConversationSummaryUpdated():
        _handleTitleOrSummaryEvent(
          event: event,
          targetConvId: targetConvId,
          activeConversationId: activeConversationId,
          ref: ref,
          applyStateUpdate: applyStateUpdate,
        );
      default:
        break;
    }
  }

  static void _handleTitleOrSummaryEvent({
    required TurnEvent event,
    required String? targetConvId,
    required String? activeConversationId,
    required Ref? ref,
    required void Function(
      String? targetConvId,
      ChatState Function(ChatState) fn,
    ) applyStateUpdate,
  }) {
    final String? renameId = targetConvId ?? activeConversationId;
    switch (event) {
      case TitleGenerated(:final title):
        final String cleanTitle = title.trim();
        if (cleanTitle.isNotEmpty) {
          applyStateUpdate(
            targetConvId,
            (ChatState s) => s.copyWith(conversationTitle: cleanTitle),
          );
          if (renameId != null) {
            ref
                ?.read(conversationListProvider.notifier)
                .renameConversation(renameId, cleanTitle);
          }
        }
      case ConversationSummaryUpdated(
          :final title,
          :final summaryPreview,
          :final summaryJson,
        ):
        final String cleanTitle = title.trim();
        if (cleanTitle.isNotEmpty) {
          applyStateUpdate(
            targetConvId,
            (ChatState s) => s.copyWith(conversationTitle: cleanTitle),
          );
        }
        if (summaryJson != null) {
          ref
              ?.read(conversationListProvider.notifier)
              .applyConversationSummaryJson(
                summaryJson,
                fallbackId: renameId,
              );
        } else if (renameId != null) {
          if (cleanTitle.isNotEmpty) {
            ref
                ?.read(conversationListProvider.notifier)
                .renameConversation(renameId, cleanTitle);
          }
          if (summaryPreview != null && summaryPreview.trim().isNotEmpty) {
            final ConversationItem? existing = ref
                ?.read(conversationListProvider)
                .conversations
                .where((ConversationItem c) => c.id == renameId)
                .firstOrNull;
            if (existing != null) {
              ref
                  ?.read(conversationListProvider.notifier)
                  .updateConversationLiveState(
                    renameId,
                    existing.liveState,
                    lastMessagePreview: summaryPreview.trim(),
                    isFocused: renameId == activeConversationId,
                  );
            }
          }
        }
      default:
        break;
    }
  }

  static void _handleToolExecutionEvent({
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
      case ToolCallStarted(
          :final callId,
          :final toolName,
          :final argumentsJson,
        ):
        final ToolExecution startedTool = ToolExecution(
          id: callId,
          name: toolName,
          rawArgs: argumentsJson,
          lifecycle: ToolLifecycleState.running,
          timestamp: DateTime.now(),
        );
        onAppendToolCall(
          msgId,
          startedTool,
          convId: targetConvId,
        );
        TerminalAgentToolDispatcher.syncToolExecution(
          startedTool,
          ref: ref,
          convId: targetConvId ?? activeConversationId,
        );
        if (targetConvId != null) {
          ref
              ?.read(conversationListProvider.notifier)
              .updateConversationLiveState(
                targetConvId,
                ChatTurnLiveStateAndPrompts.liveStateForToolStart(toolName),
                isFocused: isFocused,
              );
        }
      case ToolStreamChunk(:final callId, :final text, :final isStderr):
        applyStateUpdate(
          targetConvId,
          (ChatState s) => s.appendToolStreamChunk(
            msgId,
            toolId: callId,
            text: text,
            isStderr: isStderr,
          ),
        );
        TerminalAgentToolDispatcher.appendToolStreamDelta(
          callId: callId,
          text: text,
          isStderr: isStderr,
          ref: ref,
        );
      case ToolCallCompleted(
          :final callId,
          :final succeeded,
          :final resultPreview,
          :final duration,
          :final isPendingAsync,
          :final asyncTaskId,
        ):
        bool shouldSyncScheduledWakeups = false;
        applyStateUpdate(
          targetConvId,
          (ChatState s) {
            if (succeeded &&
                _hasMatchingSchedulingTool(s, msgId: msgId, callId: callId)) {
              shouldSyncScheduledWakeups = true;
            }
            return s.completeTool(
              msgId,
              toolId: callId,
              succeeded: succeeded,
              preview: resultPreview,
              duration: duration,
              isPendingAsync: isPendingAsync,
              asyncTaskId: asyncTaskId,
            );
          },
        );
        if (!isPendingAsync) {
          TerminalAgentToolDispatcher.completeToolExecution(
            callId: callId,
            succeeded: succeeded,
            resultPreview: resultPreview,
            duration: duration,
            ref: ref,
          );
        }
        if (shouldSyncScheduledWakeups) {
          syncScheduledTasksAndWakeups(ref);
        }
      case AsyncToolCompleted(
          :final taskId,
          :final callId,
          :final toolName,
          :final succeeded,
          :final outputText,
        ):
        applyStateUpdate(
          targetConvId,
          (ChatState s) => s.applyAsyncToolCompleted(
            taskId: taskId,
            callId: callId,
            toolName: toolName,
            succeeded: succeeded,
            outputText: outputText,
          ),
        );
      default:
        break;
    }
  }

  /// Finalizes the active assistant message with timing and execution stats,
  /// flushing any trailing partial `<think>` / `</think>` prefix first.
  static void finalizeActiveAssistant({
    required String? targetConvId,
    required bool canContinue,
    TurnExecutionStatus executionStatus = TurnExecutionStatus.completed,
    String? failureReason,
    required Map<String, DateTime> turnStartTimes,
    required MessageStats? Function({String? convId}) reportedStats,
    Map<String, bool>? insideThinkTags,
    Map<String, String>? pendingThinkTagBuffers,
    void Function(String msgId, String chunk)? onFlushVisibleTts,
    required void Function(
      String? targetConvId,
      ChatState Function(ChatState) fn,
    ) applyStateUpdate,
  }) {
    final DateTime? startTime =
        targetConvId != null ? turnStartTimes[targetConvId] : null;
    final Duration elapsed = startTime != null
        ? DateTime.now().difference(startTime)
        : Duration.zero;
    final String stateKey = targetConvId ?? _defaultThinkTagKey;
    final String heldPrefix = insideThinkTags != null
        ? (_resolveHoldbackMap(insideThinkTags, pendingThinkTagBuffers)
                .remove(stateKey) ??
            '')
        : (pendingThinkTagBuffers?.remove(stateKey) ?? '');
    final bool wasInsideThink = insideThinkTags?.remove(stateKey) ?? false;
    String? flushedVisibleMsgId;
    applyStateUpdate(
      targetConvId,
      (ChatState s) {
        ChatState current = s;
        if (heldPrefix.isNotEmpty) {
          final ChatMessage? streamingMsg = current.messages
              .where((ChatMessage m) => m.isStreaming)
              .lastOrNull;
          if (streamingMsg != null) {
            if (wasInsideThink) {
              current =
                  current.appendReasoning(streamingMsg.id, heldPrefix, elapsed);
            } else {
              flushedVisibleMsgId = streamingMsg.id;
              current = current.appendDelta(streamingMsg.id, heldPrefix);
            }
          }
        }
        return current.finalizeActiveAssistant(
          canContinue: canContinue,
          elapsed: elapsed,
          reportedStats: reportedStats(convId: targetConvId),
          executionStatus: executionStatus,
          failureReason: failureReason,
        );
      },
    );
    final String? visibleMsgId = flushedVisibleMsgId;
    if (visibleMsgId != null && heldPrefix.isNotEmpty) {
      onFlushVisibleTts?.call(visibleMsgId, heldPrefix);
    }
  }

  /// Formats and updates chat state on turn stream errors.
  static void handleStreamError({
    required Object error,
    required String? convId,
    required String? activeConversationId,
    required Ref? ref,
    required void Function({
      required bool canContinue,
      TurnExecutionStatus executionStatus,
      String? failureReason,
      String? convId,
    }) onFinalizeActiveAssistant,
    required void Function(
      String? targetConvId,
      ChatState Function(ChatState) fn,
    ) applyStateUpdate,
    void Function(String? targetConvId)? onBeforeFinalizeFailedTurn,
  }) {
    final targetConvId = convId ?? activeConversationId;
    final bool isFocused =
        targetConvId == null || targetConvId == activeConversationId;
    final errStr = formatUserFacingChatError(error);
    if (errStr == null) {
      onFinalizeActiveAssistant(
        canContinue: true,
        executionStatus: TurnExecutionStatus.stoppedByUser,
        convId: targetConvId,
      );
      if (targetConvId != null) {
        ref
            ?.read(conversationListProvider.notifier)
            .updateConversationLiveState(
              targetConvId,
              const ConversationIdleState(),
              isFocused: isFocused,
            );
      }
      applyStateUpdate(targetConvId, (s) => s.copyWith(clearError: true));
      return;
    }
    ref
        ?.read(turnQueueProvider.notifier)
        .onTurnFailed(targetConvId: targetConvId);
    onBeforeFinalizeFailedTurn?.call(targetConvId);
    onFinalizeActiveAssistant(
      canContinue: false,
      executionStatus: TurnExecutionStatus.failed,
      failureReason: errStr,
      convId: targetConvId,
    );
    if (targetConvId != null) {
      ref?.read(conversationListProvider.notifier).updateConversationLiveState(
            targetConvId,
            ConversationFailedState(reason: errStr),
            isFocused: isFocused,
          );
    }
    applyStateUpdate(targetConvId, (s) => s.copyWith(errorMessage: errStr));
  }

  /// Cleans up in-flight state and marks the message as streaming for restart.
  static String? prepareStreamRestart({
    required String msgId,
    required String? convId,
    required Map<String, StreamSubscription<TurnEvent>> turnSubscriptions,
    required Map<String, bool> turnUsedMicrophoneByMsgId,
    required void Function(bool) setLastTurnUsedSpeechOrVoice,
    required Map<String, DateTime> turnStartTimes,
    required Map<String, TurnCompleted> completedUsages,
    required Map<String, bool> insideThinkTags,
    Map<String, String>? pendingThinkTagBuffers,
    required void Function(String convId, ChatState Function(ChatState))
        updateConversationState,
    bool clearExistingOutput = true,
    MessageModelBinding? modelBinding,
  }) {
    if (convId == null) return null;
    unawaited(turnSubscriptions.remove(convId)?.cancel());
    turnUsedMicrophoneByMsgId[msgId] = false;
    setLastTurnUsedSpeechOrVoice(false);
    turnStartTimes[convId] = DateTime.now();
    completedUsages.remove(convId);
    resetThinkTagState(
      insideThinkTags,
      convId,
      pendingThinkTagBuffers: pendingThinkTagBuffers,
    );
    updateConversationState(
      convId,
      (ChatState s) => s.prepareStreamRestart(
        msgId,
        clearExistingOutput: clearExistingOutput,
        modelBinding: modelBinding,
      ),
    );
    return convId;
  }

  /// Finds the branch ID for a given message and index.
  static String? resolveTargetBranchId({
    required ChatState state,
    required String msgId,
    required int branchIndex,
  }) {
    final ChatMessage? targetMsg =
        state.messages.where((ChatMessage m) => m.id == msgId).firstOrNull;
    if (targetMsg != null &&
        branchIndex >= 0 &&
        branchIndex < targetMsg.siblingBranches.length) {
      return targetMsg.siblingBranches[branchIndex];
    }
    return null;
  }
}
