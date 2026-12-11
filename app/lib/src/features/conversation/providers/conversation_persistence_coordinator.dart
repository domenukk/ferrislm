import 'package:flutter/foundation.dart';

import '../../../core/services/turn_control_and_handoff_ffi_bridge.dart';
import '../../../rust/api/mirror/models.dart';
import '../models/conversation_item.dart';

/// Coordinator managing conversation persistence, FFI handoff synchronization,
/// and optimistic local cache merging across overview refreshes (`L95.E.1`, `L95.C.1`).
abstract final class ConversationPersistenceCoordinator {
  /// Persists pin and archive status changes to the Rust engine via FFI.
  static Future<void> persistPinAndArchive(
    String id, {
    bool? pinned,
    bool? archived,
  }) async {
    try {
      if (pinned != null) {
        await TurnControlAndHandoffFfiBridge.instance.setConversationPinned(
          id,
          pinned: pinned,
        );
      }
      if (archived != null) {
        await TurnControlAndHandoffFfiBridge.instance.setConversationArchived(
          id,
          archived: archived,
        );
      }
    } on Object catch (err) {
      debugPrint(
        '[ConversationPersistenceCoordinator] persistPinAndArchive($id) skipped: $err',
      );
    }
  }

  /// Persists a renamed conversation title to the Rust engine via FFI.
  static Future<void> persistRename(String id, String newTitle) async {
    try {
      await TurnControlAndHandoffFfiBridge.instance.renameConversation(
        id,
        newTitle,
      );
    } on Object catch (err) {
      debugPrint(
        '[ConversationPersistenceCoordinator] persistRename($id) skipped: $err',
      );
    }
  }

  /// Persists a read-marker position at [messageId] to the Rust engine via FFI.
  static Future<void> persistReadAt(String id, {String? messageId}) async {
    try {
      await TurnControlAndHandoffFfiBridge.instance.markConversationReadAt(
        id,
        messageId: messageId,
      );
    } on Object catch (err) {
      debugPrint(
        '[ConversationPersistenceCoordinator] persistReadAt($id) skipped: $err',
      );
    }
  }

  /// Persists unread status to the Rust engine via FFI.
  static Future<void> persistUnread(String id) async {
    try {
      await TurnControlAndHandoffFfiBridge.instance.markConversationUnread(id);
    } on Object catch (err) {
      debugPrint(
        '[ConversationPersistenceCoordinator] persistUnread($id) skipped: $err',
      );
    }
  }

  /// Merges fresh [loaded] conversation items with [existing] items, preserving
  /// user modifications, optimistic pin/archive states, live execution states, and read markers.
  static List<ConversationItem> mergeOverviews({
    required List<ConversationItem> loaded,
    required List<ConversationItem> existing,
  }) {
    final Map<String, ConversationItem> existingById =
        <String, ConversationItem>{
      for (final ConversationItem item in existing) item.id: item,
    };
    final List<ConversationItem> merged = loaded.map((fresh) {
      final bool resolvedIsArchived = fresh.isArchived;
      final bool resolvedIsPinned = fresh.isPinned && !resolvedIsArchived;
      final ConversationItem? prev = existingById[fresh.id];
      if (prev == null) {
        return fresh.isPinned == resolvedIsPinned &&
                fresh.isArchived == resolvedIsArchived
            ? fresh
            : fresh.copyWith(
                isPinned: resolvedIsPinned,
                isArchived: resolvedIsArchived,
              );
      }
      final bool freshIsDefault = fresh.title.isEmpty ||
          fresh.title ==
              ConversationOverviewConstants.defaultConversationTitle ||
          fresh.title.startsWith('Conversation ');
      final String resolvedTitle = (!freshIsDefault &&
              fresh.title != prev.title &&
              prev.title ==
                  ConversationOverviewConstants.defaultConversationTitle)
          ? fresh.title
          : ((prev.title.isNotEmpty &&
                  prev.title !=
                      ConversationOverviewConstants.defaultConversationTitle &&
                  !prev.title.startsWith('Conversation '))
              ? prev.title
              : fresh.title);
      return fresh.copyWith(
        title: resolvedTitle,
        isPinned: resolvedIsPinned,
        isArchived: resolvedIsArchived,
        liveState: fresh.liveState is! ConversationIdleState
            ? fresh.liveState
            : prev.liveState,
        unreadBadge: fresh.unreadBadge != UnreadBadgeKindModel.none
            ? fresh.unreadBadge
            : prev.unreadBadge,
        unreadTurnCount: fresh.unreadTurnCount > 0
            ? fresh.unreadTurnCount
            : prev.unreadTurnCount,
        lastReadAt: fresh.lastReadAt.isAfter(prev.lastReadAt)
            ? fresh.lastReadAt
            : prev.lastReadAt,
        lastReadMessageId: fresh.lastReadMessageId ?? prev.lastReadMessageId,
        lastActivityAt: fresh.lastActivityAt.isAfter(prev.lastActivityAt)
            ? fresh.lastActivityAt
            : prev.lastActivityAt,
        lastMessagePreview: (fresh.lastMessagePreview != null &&
                fresh.lastMessagePreview!.trim().isNotEmpty)
            ? fresh.lastMessagePreview
            : prev.lastMessagePreview,
        lastMessageAgo: (fresh.lastMessageAgo != null &&
                fresh.lastMessageAgo!.trim().isNotEmpty)
            ? fresh.lastMessageAgo
            : prev.lastMessageAgo,
        liveStatusLabel: fresh.liveState is! ConversationIdleState
            ? (fresh.liveStatusLabel ?? prev.liveStatusLabel)
            : null,
      );
    }).toList();

    return merged..sort(ConversationItem.compareOverviewOrder);
  }

  /// Merges paginated [nextSummaries] into [existing] conversations.
  static List<ConversationItem> mergePaginatedSummaries({
    required List<ConversationSummary> nextSummaries,
    required List<ConversationItem> existing,
  }) {
    final Map<String, ConversationItem> mergedById = <String, ConversationItem>{
      for (final ConversationItem item in existing) item.id: item,
    };
    for (final ConversationSummary summary in nextSummaries) {
      final ConversationItem fresh = ConversationItem.fromSummary(summary);
      final ConversationItem? prev = mergedById[fresh.id];
      mergedById[fresh.id] = prev == null
          ? fresh
          : fresh.copyWith(
              title: (prev.title.isNotEmpty &&
                      prev.title !=
                          ConversationOverviewConstants
                              .defaultConversationTitle &&
                      !prev.title.startsWith('Conversation '))
                  ? prev.title
                  : fresh.title,
              isPinned: prev.isPinned,
              isArchived: prev.isArchived,
              liveState: prev.liveState,
              unreadBadge: prev.unreadBadge,
              unreadTurnCount: prev.unreadTurnCount,
              lastReadAt: prev.lastReadAt,
              lastActivityAt: prev.lastActivityAt.isAfter(fresh.lastActivityAt)
                  ? prev.lastActivityAt
                  : fresh.lastActivityAt,
              lastMessagePreview: prev.lastMessagePreview,
            );
    }
    return mergedById.values.toList()
      ..sort(ConversationItem.compareOverviewOrder);
  }
}
