import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/services/backend_service.dart';
import '../../../core/services/backend_service_provider.dart';
import '../../../rust/api/mirror/ids.dart';
import '../../../rust/api/mirror/models.dart';

import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated.dart';

import '../../composer/models/attachment_item.dart';
import '../presentation/empty_chat_onboarding_coordinator.dart'
    show kZeroModelGuardPrompt;
import 'chat_provider.dart';

/// Immutable state representing the per-conversation prompt and task step queue.
class TurnQueueState {
  final ConversationId? conversationId;
  final List<QueuedMessageItem> items;
  final QueueState state;
  final bool isProcessing;
  final String? pauseReason;

  const TurnQueueState({
    this.conversationId,
    this.items = const <QueuedMessageItem>[],
    this.state = QueueState.active,
    this.isProcessing = false,
    this.pauseReason,
  });

  bool get isEmpty => items.isEmpty;
  bool get isNotEmpty => items.isNotEmpty;
  int get count => items.length;
  QueuedMessageItem? get nextItem => items.isNotEmpty ? items.first : null;
  bool get isPaused =>
      state == QueueState.pausedForApproval ||
      state == QueueState.pausedOnError;

  TurnQueueState copyWith({
    ConversationId? conversationId,
    List<QueuedMessageItem>? items,
    QueueState? state,
    bool? isProcessing,
    String? pauseReason,
    bool clearPauseReason = false,
  }) {
    return TurnQueueState(
      conversationId: conversationId ?? this.conversationId,
      items: items ?? this.items,
      state: state ?? this.state,
      isProcessing: isProcessing ?? this.isProcessing,
      pauseReason: clearPauseReason ? null : (pauseReason ?? this.pauseReason),
    );
  }
}

/// State notifier managing the dual-mode queue for active conversations.
class TurnQueueNotifier extends StateNotifier<TurnQueueState> {
  /// Fallback conversation ID used when prompts are queued before the first turn creates a conversation.
  static const String kPendingConversationId = 'default';

  final BackendService _backend;
  final Ref _ref;
  int _nextQueueSeq = 0;
  final Map<String, TurnQueueState> _queuesByConv = <String, TurnQueueState>{};
  final Set<String> _interruptingConvs = <String>{};
  final Map<String, List<AttachmentItem>> _attachmentsByQueueId =
      <String, List<AttachmentItem>>{};

  TurnQueueNotifier(this._backend, this._ref) : super(const TurnQueueState());

  void _saveConvQueueState(String convId, TurnQueueState next,
      {bool forceActive = false}) {
    _queuesByConv[convId] = next;
    final activeConvId =
        _ref.read(chatProvider).conversationId ?? state.conversationId?.field0;
    if (forceActive || activeConvId == null || activeConvId == convId) {
      state = next;
    }
  }

  /// Returns the cached or active [TurnQueueState] for [convId].
  TurnQueueState queueStateFor(String convId) {
    if (state.conversationId?.field0 == convId) {
      return state;
    }
    return _queuesByConv[convId] ??
        TurnQueueState(conversationId: ConversationId(field0: convId));
  }

  /// Loads queue for [convId] from the backend.
  Future<void> loadQueue(String convId, {bool forceActive = true}) async {
    try {
      final controller = await _backend.getQueue(convId);
      final cached = _queuesByConv[convId];
      final next = (cached ?? state).copyWith(
        conversationId: controller.conversationId,
        items: controller.items,
        state: controller.state,
      );
      _saveConvQueueState(convId, next, forceActive: forceActive);
    } catch (err, stackTrace) {
      debugPrint(
        'Failed to load queue for conversation $convId: $err\n$stackTrace',
      );
      final cached = _queuesByConv[convId];
      final next = (cached ?? const TurnQueueState()).copyWith(
        conversationId: ConversationId(field0: convId),
        items: cached?.items ?? const <QueuedMessageItem>[],
        state: cached?.state ?? QueueState.active,
      );
      _saveConvQueueState(convId, next, forceActive: forceActive);
    }
  }

  /// Appends a single follow-up prompt to the queue (Mode A: NextTurn).
  Future<void> enqueuePrompt(
    String promptText, {
    List<String> attachmentIds = const <String>[],
    List<AttachmentItem> attachments = const <AttachmentItem>[],
    QueueItemKind kind = const QueueItemKind.nextTurn(),
    String? targetConvId,
  }) async {
    final convId = (targetConvId != null && targetConvId.trim().isNotEmpty)
        ? ConversationId(field0: targetConvId)
        : _resolveOrCreateConversationId();
    final currentQueue = queueStateFor(convId.field0);
    final nowMs = DateTime.now().millisecondsSinceEpoch;
    final item = QueuedMessageItem(
      queueId: 'q_${nowMs}_${_nextQueueSeq++}',
      kind: kind,
      promptText: promptText,
      attachmentIds: attachmentIds,
      createdAtMs: PlatformInt64Util.from(nowMs),
    );
    if (attachments.isNotEmpty) {
      _attachmentsByQueueId[item.queueId] =
          List<AttachmentItem>.unmodifiable(attachments);
    }

    final updated = List<QueuedMessageItem>.from(currentQueue.items)..add(item);
    final next = currentQueue.copyWith(conversationId: convId, items: updated);
    _saveConvQueueState(
      convId.field0,
      next,
      forceActive: targetConvId == null,
    );
    try {
      await _backend.queueMessage(convId.field0, item);
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[TurnQueueNotifier] queueMessage persistence failed for ${convId.field0}: $err\n$stackTrace',
      );
    }
  }

  /// Appends a multi-step checklist task queue (Mode B: TaskStep).
  Future<void> enqueueTaskSteps(List<String> steps) async {
    if (steps.isEmpty) return;
    final convId = _resolveOrCreateConversationId();

    final total = steps.length;
    final nowMs = DateTime.now().millisecondsSinceEpoch;
    final newItems = <QueuedMessageItem>[];
    for (var i = 0; i < total; i++) {
      final item = QueuedMessageItem(
        queueId: 'q_${nowMs}_${_nextQueueSeq++}_$i',
        kind: QueueItemKind.taskStep(stepIndex: i + 1, totalSteps: total),
        promptText: steps[i],
        attachmentIds: const <String>[],
        createdAtMs: PlatformInt64Util.from(nowMs),
      );
      newItems.add(item);
    }

    final updated = List<QueuedMessageItem>.from(state.items)..addAll(newItems);
    final next = state.copyWith(conversationId: convId, items: updated);
    _saveConvQueueState(convId.field0, next, forceActive: true);
    for (final item in newItems) {
      try {
        await _backend.queueMessage(convId.field0, item);
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[TurnQueueNotifier] enqueueTaskSteps persistence failed for ${convId.field0}: $err\n$stackTrace',
        );
      }
    }
  }

  /// Removes and returns any in-memory [AttachmentItem]s retained for [queueId].
  List<AttachmentItem> takeAttachmentsFor(String queueId) =>
      _attachmentsByQueueId.remove(queueId) ?? const <AttachmentItem>[];

  /// Removes an item from the queue by its ID.
  Future<void> removeItem(
    String queueId, {
    String? targetConvId,
    bool preserveAttachments = false,
  }) async {
    if (!preserveAttachments) {
      _attachmentsByQueueId.remove(queueId);
    }
    final convId = targetConvId != null
        ? ConversationId(field0: targetConvId)
        : (state.conversationId ?? _resolveConversationId());
    final currentQueue = convId != null ? queueStateFor(convId.field0) : state;
    final updated =
        currentQueue.items.where((it) => it.queueId != queueId).toList();
    final next = currentQueue.copyWith(items: updated);
    if (convId != null) {
      _saveConvQueueState(convId.field0, next);
    } else {
      state = next;
    }
    if (convId == null) return;

    try {
      await _backend.removeQueuedMessage(convId.field0, queueId);
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[TurnQueueNotifier] removeQueuedMessage failed for ${convId.field0}: $err\n$stackTrace',
      );
    }
  }

  /// Reorders items in the queue.
  Future<void> reorder(int fromIndex, int toIndex) async {
    if (fromIndex < 0 || fromIndex >= state.items.length) return;
    final convId = state.conversationId ?? _resolveOrCreateConversationId();

    final updated = List<QueuedMessageItem>.from(state.items);
    final item = updated.removeAt(fromIndex);
    final target = toIndex > fromIndex ? toIndex - 1 : toIndex;
    final clamped = target.clamp(0, updated.length);
    updated.insert(clamped, item);
    final next = state.copyWith(conversationId: convId, items: updated);
    _saveConvQueueState(convId.field0, next, forceActive: true);

    try {
      await _backend.reorderQueue(convId.field0, fromIndex, toIndex);
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[TurnQueueNotifier] reorderQueue failed for ${convId.field0}: $err\n$stackTrace',
      );
    }
  }

  /// Edits a queued item in place.
  Future<void> editItem(
    String queueId,
    String newText, [
    List<String>? newAttachments,
  ]) async {
    final convId = state.conversationId ?? _resolveOrCreateConversationId();
    final attachments = newAttachments ?? const <String>[];

    final updated = state.items.map((it) {
      if (it.queueId == queueId) {
        return QueuedMessageItem(
          queueId: it.queueId,
          kind: it.kind,
          promptText: newText,
          attachmentIds: attachments,
          createdAtMs: it.createdAtMs,
        );
      }
      return it;
    }).toList();

    final next = state.copyWith(conversationId: convId, items: updated);
    _saveConvQueueState(convId.field0, next, forceActive: true);
    try {
      await _backend.editQueuedMessage(
        convId.field0,
        queueId,
        newText,
        attachments,
      );
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[TurnQueueNotifier] editQueuedMessage failed for ${convId.field0}: $err\n$stackTrace',
      );
    }
  }

  /// Pauses queue processing (e.g. for approval, error, or model removal).
  Future<void> pauseQueue({bool onError = false, String? reason}) =>
      pauseQueueFor(
        state.conversationId?.field0,
        onError: onError,
        reason: reason,
      );

  /// Pauses queue processing for a specific [targetConvId].
  Future<void> pauseQueueFor(
    String? targetConvId, {
    bool onError = false,
    String? reason,
  }) async {
    final convIdStr = targetConvId ?? state.conversationId?.field0;
    final QueueState pausedState =
        onError ? QueueState.pausedOnError : QueueState.pausedForApproval;
    if (convIdStr != null) {
      try {
        await _backend.pauseQueue(convIdStr, onError: onError);
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[TurnQueueNotifier] pauseQueue failed for $convIdStr: $err\n$stackTrace',
        );
      }
      final current = queueStateFor(convIdStr);
      _saveConvQueueState(
        convIdStr,
        current.copyWith(
          state: pausedState,
          pauseReason: reason,
          clearPauseReason: reason == null,
        ),
      );
      return;
    }
    state = state.copyWith(
      state: pausedState,
      pauseReason: reason,
      clearPauseReason: reason == null,
    );
  }

  /// Pauses every non-empty conversation queue with a user-visible [reason] when
  /// the active or last inference model becomes unavailable (deleted/cancelled/failed).
  Future<void> pauseAllQueuesForModelUnavailable({
    String reason = kZeroModelGuardPrompt,
  }) async {
    final Set<String> convIds = <String>{
      ..._queuesByConv.keys,
      if (state.conversationId != null) state.conversationId!.field0,
    };
    if (convIds.isEmpty) {
      if (state.isNotEmpty) {
        state = state.copyWith(
          state: QueueState.pausedOnError,
          pauseReason: reason,
        );
      }
      return;
    }
    for (final String cid in convIds) {
      final TurnQueueState q = queueStateFor(cid);
      if (q.isNotEmpty) {
        await pauseQueueFor(cid, onError: true, reason: reason);
      }
    }
  }

  /// Resumes queue processing and triggers an immediate drain when idle.
  Future<void> resumeQueue() => resumeQueueFor(state.conversationId?.field0);

  /// Resumes queue processing for a specific [targetConvId] and drains when idle.
  Future<void> resumeQueueFor(
    String? targetConvId, {
    bool triggerDrain = true,
  }) async {
    final convIdStr = targetConvId ?? state.conversationId?.field0;
    final bool hasItems;
    if (convIdStr != null) {
      final current = queueStateFor(convIdStr);
      hasItems = current.isNotEmpty;
      _saveConvQueueState(
        convIdStr,
        current.copyWith(state: QueueState.active, clearPauseReason: true),
      );
      try {
        await _backend.resumeQueue(convIdStr);
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[TurnQueueNotifier] resumeQueue failed for $convIdStr: $err\n$stackTrace',
        );
      }
    } else {
      hasItems = state.isNotEmpty;
      state = state.copyWith(state: QueueState.active, clearPauseReason: true);
    }
    if (triggerDrain && hasItems && mounted) {
      try {
        final ChatNotifier chatNotifier = _ref.read(chatProvider.notifier);
        if (!chatNotifier.isConversationActivelyStreaming(convIdStr)) {
          await chatNotifier.drainQueuedTurnsIfModelReady(
            targetConvId: convIdStr,
          );
        }
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[TurnQueueNotifier] resumeQueue drain failed for $convIdStr: $err\n$stackTrace',
        );
      }
    }
  }

  /// Clears all queued items.
  Future<void> clearQueue() => clearQueueFor(state.conversationId?.field0);

  /// Clears all queued items for a specific [targetConvId].
  Future<void> clearQueueFor(String? targetConvId) async {
    final convIdStr = targetConvId ?? state.conversationId?.field0;
    if (convIdStr != null) {
      await _backend.clearQueue(convIdStr);
      final current = queueStateFor(convIdStr);
      for (final QueuedMessageItem item in current.items) {
        _attachmentsByQueueId.remove(item.queueId);
      }
      _saveConvQueueState(
        convIdStr,
        current.copyWith(
          items: const <QueuedMessageItem>[],
          clearPauseReason: true,
        ),
      );
      return;
    }
    for (final QueuedMessageItem item in state.items) {
      _attachmentsByQueueId.remove(item.queueId);
    }
    state = state.copyWith(
      items: const <QueuedMessageItem>[],
      clearPauseReason: true,
    );
  }

  /// Pops and removes the next active queued item if the queue is not paused or empty.
  Future<QueuedMessageItem?> dequeueNextActiveItem({
    String? targetConvId,
  }) async {
    final convIdStr = targetConvId ?? state.conversationId?.field0;
    final String guardKey = convIdStr ?? kPendingConversationId;
    if (_interruptingConvs.contains(guardKey)) return null;
    final targetQueue = convIdStr != null ? queueStateFor(convIdStr) : state;
    if (targetQueue.items.isEmpty || targetQueue.isPaused) return null;
    final item = targetQueue.items.first;
    await removeItem(
      item.queueId,
      targetConvId: convIdStr,
      preserveAttachments: true,
    );
    return item;
  }

  /// Interrupts the active turn for the target conversation and immediately sends [queueId].
  ///
  /// Serializes per-conversation fast-track calls, suppresses auto-drain while stopping the
  /// active turn so sibling items cannot be stolen, ignores missing/already-drained [queueId]s,
  /// preserves queued attachments, avoids killing unrelated streaming conversations when the
  /// target conversation is idle, and restores [queueId] at the front if dispatch throws.
  Future<void> interruptAndSendNow(
    String queueId, {
    String? targetConvId,
  }) async {
    final String? convId = targetConvId ??
        state.conversationId?.field0 ??
        _ref.read(chatProvider).conversationId;
    final String guardKey = convId ?? kPendingConversationId;
    if (!_interruptingConvs.add(guardKey)) return;
    try {
      final TurnQueueState initialQueue =
          convId != null ? queueStateFor(convId) : state;
      if (!initialQueue.items
          .any((QueuedMessageItem it) => it.queueId == queueId)) {
        return;
      }
      if (!await ChatTurnDispatchCoordinator.ensureReadyModel(ref: _ref)) {
        debugPrint(
          '[TurnQueueNotifier] interruptAndSendNow($queueId) blocked: $kZeroModelGuardPrompt',
        );
        await pauseQueueFor(
          convId,
          onError: true,
          reason: kZeroModelGuardPrompt,
        );
        return;
      }

      final TurnQueueState latestQueue =
          convId != null ? queueStateFor(convId) : state;
      final QueuedMessageItem? item = latestQueue.items
          .where((QueuedMessageItem it) => it.queueId == queueId)
          .firstOrNull;
      if (item == null) return;

      final ChatNotifier chatNotifier = _ref.read(chatProvider.notifier);
      if (chatNotifier.isConversationActivelyStreaming(convId)) {
        await chatNotifier.stopTurn(targetConvId: convId);
      }

      final List<AttachmentItem> queuedAttachments =
          takeAttachmentsFor(item.queueId);
      await removeItem(item.queueId, targetConvId: convId);

      final TurnQueueState postRemoveQueue =
          convId != null ? queueStateFor(convId) : state;
      if (postRemoveQueue.state == QueueState.pausedOnError) {
        await resumeQueueFor(convId, triggerDrain: false);
      }

      try {
        await chatNotifier.sendMessageToConversation(
          item.promptText,
          queuedAttachments,
          targetConvId: convId,
        );
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[TurnQueueNotifier] interruptAndSendNow(${item.queueId}) dispatch failed: $err\n$stackTrace',
        );
        final TurnQueueState current =
            convId != null ? queueStateFor(convId) : state;
        if (queuedAttachments.isNotEmpty) {
          _attachmentsByQueueId[item.queueId] = queuedAttachments;
        }
        final List<QueuedMessageItem> restored = <QueuedMessageItem>[
          item,
          ...current.items
              .where((QueuedMessageItem it) => it.queueId != item.queueId),
        ];
        if (convId != null) {
          _saveConvQueueState(convId, current.copyWith(items: restored));
          try {
            await _backend.queueMessage(convId, item);
          } on Object catch (requeueErr, requeueSt) {
            debugPrint(
              '[TurnQueueNotifier] failed restoring ${item.queueId} to backend queue: $requeueErr\n$requeueSt',
            );
          }
        } else {
          state = current.copyWith(items: restored);
        }
        rethrow;
      }
    } finally {
      _interruptingConvs.remove(guardKey);
    }
  }

  /// Called when a turn encounters an approval request to pause queue.
  void onApprovalRequested({String? targetConvId}) {
    final convIdStr = targetConvId ?? state.conversationId?.field0;
    if (convIdStr != null) {
      final current = queueStateFor(convIdStr);
      _saveConvQueueState(
        convIdStr,
        current.copyWith(state: QueueState.pausedForApproval),
      );
      return;
    }
    state = state.copyWith(state: QueueState.pausedForApproval);
  }

  /// Called when a turn fails to pause queue with error.
  void onTurnFailed({String? targetConvId}) {
    final convIdStr = targetConvId ?? state.conversationId?.field0;
    if (convIdStr != null) {
      final current = queueStateFor(convIdStr);
      _saveConvQueueState(
        convIdStr,
        current.copyWith(state: QueueState.pausedOnError),
      );
      return;
    }
    state = state.copyWith(state: QueueState.pausedOnError);
  }

  ConversationId? _resolveConversationId() {
    if (state.conversationId != null) return state.conversationId;
    final chatState = _ref.read(chatProvider);
    if (chatState.conversationId != null) {
      final cid = ConversationId(field0: chatState.conversationId!);
      state = state.copyWith(conversationId: cid);
      return cid;
    }
    return null;
  }

  ConversationId _resolveOrCreateConversationId() {
    final existing = _resolveConversationId();
    if (existing != null) return existing;
    const fallback = ConversationId(field0: kPendingConversationId);
    state = state.copyWith(conversationId: fallback);
    return fallback;
  }
}

/// Global provider for the conversation turn queue.
final turnQueueProvider =
    StateNotifierProvider<TurnQueueNotifier, TurnQueueState>((ref) {
  final backend = ref.watch(backendServiceProvider);
  return TurnQueueNotifier(backend, ref);
});
