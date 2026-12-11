import 'dart:async';

import '../models/chat_state.dart';

/// Evicts the least-recently-used idle entries from [conversationStates] once
/// idle count exceeds [maxIdleConversations], never evicting [activeConvId] or
/// any conversation that is streaming or holds an active turn subscription.
List<String> pruneIdleConversationCache({
  required Map<String, ChatState> conversationStates,
  required String? activeConvId,
  required Set<String> activeSubscriptionConvIds,
  int maxIdleConversations = 16,
}) {
  if (conversationStates.length <= maxIdleConversations) {
    return const <String>[];
  }
  final List<String> idleKeys = <String>[];
  for (final MapEntry<String, ChatState> entry in conversationStates.entries) {
    final String cid = entry.key;
    if (cid == activeConvId ||
        entry.value.isStreaming ||
        activeSubscriptionConvIds.contains(cid)) {
      continue;
    }
    idleKeys.add(cid);
  }
  final int excess = idleKeys.length - maxIdleConversations;
  if (excess <= 0) {
    return const <String>[];
  }
  final List<String> evicted = idleKeys.sublist(0, excess);
  for (final String cid in evicted) {
    conversationStates.remove(cid);
  }
  return evicted;
}

/// Coalesced text and reasoning delta buffer for one `(convId, msgId)` stream target.
final class _PendingDeltaBucket {
  final String? convId;
  final String msgId;
  final StringBuffer textBuffer = StringBuffer();
  final StringBuffer reasoningBuffer = StringBuffer();

  _PendingDeltaBucket({
    required this.convId,
    required this.msgId,
  });

  bool get isEmpty => textBuffer.isEmpty && reasoningBuffer.isEmpty;
}

/// Leading-edge + 16ms frame-coalescing buffer for high-frequency
/// `TextDelta` / `ReasoningDelta` events.
///
/// The first token in an idle window flushes immediately (zero TTFT latency),
/// arming a 16ms (~60 Hz) frame cooldown timer. Subsequent tokens arriving
/// within that frame coalesce per `(convId, msgId)` into `StringBuffer`s and
/// flush in a single batch when the frame timer fires or synchronously before
/// any non-delta structural event (`ToolCallStarted`, `TurnCommitted`,
/// `TurnCompleted`, `TurnFailed`, `Pause`, `Stop`, `dispose`).
final class ChatDeltaCoalescer {
  /// Default 60 Hz frame coalescing interval (`16 ms`).
  static const Duration defaultFlushInterval = Duration(milliseconds: 16);

  final Duration flushInterval;
  final void Function(String? convId, String msgId, String text) onFlushText;
  final void Function(String? convId, String msgId, String reasoning)
      onFlushReasoning;

  final Map<(String?, String), _PendingDeltaBucket> _buckets =
      <(String?, String), _PendingDeltaBucket>{};
  Timer? _cooldownTimer;

  ChatDeltaCoalescer({
    this.flushInterval = defaultFlushInterval,
    required this.onFlushText,
    required this.onFlushReasoning,
  });

  /// Returns `true` when any buffered text or reasoning delta is waiting to flush.
  bool get hasPending => _buckets.isNotEmpty;

  /// Enqueues visible text [delta] for `(convId, msgId)`.
  ///
  /// Flushes immediately on the leading edge when no frame cooldown is active,
  /// otherwise coalesces into the active frame buffer.
  void enqueueText(String? convId, String msgId, String delta) {
    if (delta.isEmpty) return;
    if (!(_cooldownTimer?.isActive ?? false) && _buckets.isEmpty) {
      _armCooldownTimer();
      onFlushText(convId, msgId, delta);
      return;
    }
    _bucketFor(convId, msgId).textBuffer.write(delta);
    if (!(_cooldownTimer?.isActive ?? false)) {
      _armCooldownTimer();
    }
  }

  /// Enqueues reasoning [delta] for `(convId, msgId)`.
  ///
  /// Flushes immediately on the leading edge when no frame cooldown is active,
  /// otherwise coalesces into the active frame buffer.
  void enqueueReasoning(String? convId, String msgId, String delta) {
    if (delta.isEmpty) return;
    if (!(_cooldownTimer?.isActive ?? false) && _buckets.isEmpty) {
      _armCooldownTimer();
      onFlushReasoning(convId, msgId, delta);
      return;
    }
    _bucketFor(convId, msgId).reasoningBuffer.write(delta);
    if (!(_cooldownTimer?.isActive ?? false)) {
      _armCooldownTimer();
    }
  }

  _PendingDeltaBucket _bucketFor(String? convId, String msgId) =>
      _buckets.putIfAbsent(
        (convId, msgId),
        () => _PendingDeltaBucket(convId: convId, msgId: msgId),
      );

  void _armCooldownTimer() {
    _cooldownTimer?.cancel();
    _cooldownTimer = Timer(flushInterval, _onCooldownElapsed);
  }

  void _onCooldownElapsed() {
    _cooldownTimer = null;
    if (_buckets.isEmpty) return;
    final List<_PendingDeltaBucket> pending = _buckets.values.toList();
    _buckets.clear();
    _armCooldownTimer();
    for (final _PendingDeltaBucket bucket in pending) {
      _drainBucket(bucket);
    }
  }

  /// Synchronously drains all buffered deltas belonging to [convId].
  void flushForConversation(String? convId) {
    if (_buckets.isEmpty) return;
    final List<(String?, String)> matchingKeys = <(String?, String)>[
      for (final (String?, String) key in _buckets.keys)
        if (key.$1 == convId) key,
    ];
    for (final (String?, String) key in matchingKeys) {
      final _PendingDeltaBucket? bucket = _buckets.remove(key);
      if (bucket != null) {
        _drainBucket(bucket);
      }
    }
    if (_buckets.isEmpty) {
      _cancelTimer();
    }
  }

  /// Synchronously drains all buffered deltas across every conversation.
  void flushAll() {
    _cancelTimer();
    if (_buckets.isEmpty) return;
    final List<_PendingDeltaBucket> pending = _buckets.values.toList();
    _buckets.clear();
    for (final _PendingDeltaBucket bucket in pending) {
      _drainBucket(bucket);
    }
  }

  /// Drops buffered deltas for [convId] without invoking flush callbacks (e.g. deleted chat).
  void discardForConversation(String? convId) {
    if (convId == null) {
      _buckets.clear();
      _cancelTimer();
      return;
    }
    _buckets.removeWhere(((String?, String) key, _) => key.$1 == convId);
    if (_buckets.isEmpty) {
      _cancelTimer();
    }
  }

  /// Cancels any active cooldown timer and clears buffered deltas on disposal.
  void dispose() {
    _cancelTimer();
    _buckets.clear();
  }

  void _drainBucket(_PendingDeltaBucket bucket) {
    if (bucket.reasoningBuffer.isNotEmpty) {
      final String reasoning = bucket.reasoningBuffer.toString();
      bucket.reasoningBuffer.clear();
      onFlushReasoning(bucket.convId, bucket.msgId, reasoning);
    }
    if (bucket.textBuffer.isNotEmpty) {
      final String text = bucket.textBuffer.toString();
      bucket.textBuffer.clear();
      onFlushText(bucket.convId, bucket.msgId, text);
    }
  }

  void _cancelTimer() {
    _cooldownTimer?.cancel();
    _cooldownTimer = null;
  }
}
