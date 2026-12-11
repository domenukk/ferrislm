import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/app_constants.dart';
import '../../../core/services/backend_service.dart';
import '../../../core/services/backend_service_provider.dart';
import '../../../core/services/turn_control_and_handoff_ffi_bridge.dart';
import '../../../core/services/webgpu_conversation_summary_cache.dart';
import '../../settings/data/browser_config_storage.dart';
import '../../../rust/api/mirror/ids.dart';
import '../../../rust/api/mirror/models.dart';
import '../models/conversation_item.dart';
import 'conversation_list_state.dart';
import 'conversation_persistence_coordinator.dart';

export 'conversation_list_state.dart';
export 'conversation_persistence_coordinator.dart';

/// Notifier managing conversation history loading, live state badges, unread completion tracking,
/// cross-surface handoff URIs (`flm-handoff://v1/...`), search, renaming, pinning, and deletion (`L95.E.1`).
class ConversationListNotifier extends StateNotifier<ConversationListState> {
  final BackendService _backend;
  int _loadGeneration = 0;

  ConversationListNotifier(this._backend) : super(ConversationListState()) {
    loadConversations();
  }

  /// Refreshes conversation list from the local store while preserving live state & pin metadata.
  Future<void> loadConversations() async {
    final int gen = ++_loadGeneration;
    final bool isWebBrowserStore =
        kIsWeb && _backend is WebGpuWorkerBackendService;
    if (isWebBrowserStore && state.conversations.isEmpty) {
      final List<ConversationSummary> instantSummaries =
          WebGpuConversationSummaryCache.read(const BrowserConfigStorage()) ??
              const <ConversationSummary>[];
      state = state.copyWith(
        conversations:
            instantSummaries.map(ConversationItem.fromSummary).toList(),
        isLoading: false,
        clearError: true,
      );
    } else if (!isWebBrowserStore) {
      state = state.copyWith(isLoading: true, clearError: true);
    }
    try {
      final int limit = AppConstants.defaultPageSize;
      List<ConversationItem> loaded;
      if (isWebBrowserStore) {
        final List<ConversationSummary> summaries =
            await _backend.listConversations(
          Page(
            offset: BigInt.zero,
            limit: BigInt.from(limit),
          ),
        );
        loaded = summaries.map(ConversationItem.fromSummary).toList();
      } else {
        try {
          final List<Map<String, dynamic>> rawOverviews =
              await TurnControlAndHandoffFfiBridge.instance
                  .listOverviewConversations(includeArchived: true);
          if (rawOverviews.isNotEmpty) {
            loaded = rawOverviews.map(ConversationItem.fromJson).toList();
          } else {
            final List<ConversationSummary> summaries =
                await _backend.listConversations(
              Page(
                offset: BigInt.zero,
                limit: BigInt.from(limit),
              ),
            );
            loaded = summaries.map(ConversationItem.fromSummary).toList();
          }
        } catch (e) {
          debugPrint(
            'listOverviewConversations failed ($e); falling back to listConversations',
          );
          final List<ConversationSummary> summaries =
              await _backend.listConversations(
            Page(
              offset: BigInt.zero,
              limit: BigInt.from(limit),
            ),
          );
          loaded = summaries.map(ConversationItem.fromSummary).toList();
        }
      }

      if (!mounted || gen != _loadGeneration) {
        return;
      }
      final List<ConversationItem> items =
          ConversationPersistenceCoordinator.mergeOverviews(
        loaded: loaded,
        existing: state.conversations,
      );

      state = state.copyWith(
        conversations: items,
        isLoading: false,
        hasMore: loaded.length >= limit,
      );
    } catch (e, stackTrace) {
      if (!mounted || gen != _loadGeneration) {
        return;
      }
      debugPrint(
        '[ConversationListNotifier] loadConversations failed: $e\n$stackTrace',
      );
      state = state.copyWith(errorMessage: e.toString(), isLoading: false);
    }
  }

  /// Loads the next page of conversations from the Rust backend so users with
  /// hundreds or thousands of chats can scroll seamlessly.
  Future<void> loadMoreConversations() async {
    if (!mounted || state.isLoading || state.isLoadingMore || !state.hasMore) {
      return;
    }
    state = state.copyWith(isLoadingMore: true);
    try {
      final int limit = AppConstants.defaultPageSize;
      final List<ConversationSummary> nextSummaries =
          await _backend.listConversations(
        Page(
          offset: BigInt.from(state.conversations.length),
          limit: BigInt.from(limit),
        ),
      );
      if (!mounted) {
        return;
      }
      if (nextSummaries.isEmpty) {
        state = state.copyWith(isLoadingMore: false, hasMore: false);
        return;
      }
      final List<ConversationItem> mergedList =
          ConversationPersistenceCoordinator.mergePaginatedSummaries(
        nextSummaries: nextSummaries,
        existing: state.conversations,
      );
      state = state.copyWith(
        conversations: mergedList,
        isLoadingMore: false,
        hasMore: nextSummaries.length >= limit,
      );
    } catch (e, stackTrace) {
      if (!mounted) {
        return;
      }
      debugPrint(
        '[ConversationListNotifier] loadMoreConversations failed: $e\n$stackTrace',
      );
      state = state.copyWith(
        errorMessage: e.toString(),
        isLoadingMore: false,
        hasMore: false,
      );
    }
  }

  /// Sets search filter string.
  void setSearchQuery(String query) {
    state = state.copyWith(searchQuery: query);
  }

  /// Creates a new conversation and prepends it to the list.
  Future<String?> createConversation(String preset) async {
    ++_loadGeneration;
    try {
      final String id = await _backend.createConversation(preset);
      await loadConversations();
      if (state.conversations.every((c) => c.id != id)) {
        final DateTime now = DateTime.now();
        final List<ConversationItem> updated = <ConversationItem>[
          ConversationItem(
            id: id,
            title: ConversationOverviewConstants.defaultConversationTitle,
            createdAt: now,
            updatedAt: now,
            lastActivityAt: now,
            messageCount: 0,
            activeBranch: ConversationOverviewConstants.defaultBranchId,
            preset: preset,
          ),
          ...state.conversations,
        ]..sort(ConversationItem.compareOverviewOrder);
        state = state.copyWith(conversations: updated);
      }
      return id;
    } catch (e, stackTrace) {
      debugPrint(
        '[ConversationListNotifier] createConversation($preset) failed: $e\n$stackTrace',
      );
      state = state.copyWith(errorMessage: e.toString());
      return null;
    }
  }

  /// Toggles pinned status for a conversation (unarchiving if pinned) and re-sorts the overview list.
  void togglePin(String id) {
    bool? nextPinState;
    bool? nextArchiveState;
    final List<ConversationItem> updated = state.conversations.map((c) {
      if (c.id == id) {
        final bool nextPin = !c.isPinned;
        nextPinState = nextPin;
        if (nextPin && c.isArchived) {
          nextArchiveState = false;
        }
        return c.copyWith(
          isPinned: nextPin,
          isArchived: nextPin ? false : c.isArchived,
        );
      }
      return c;
    }).toList()
      ..sort(ConversationItem.compareOverviewOrder);
    state = state.copyWith(conversations: updated);
    if (nextPinState != null) {
      unawaited(
        ConversationPersistenceCoordinator.persistPinAndArchive(
          id,
          pinned: nextPinState,
          archived: nextArchiveState,
        ),
      );
    }
  }

  /// Archives or unarchives a conversation (automatically unpinning when archived) and re-sorts the overview list.
  void toggleArchive(String id) {
    bool? nextArchiveState;
    bool? nextPinState;
    final List<ConversationItem> updated = state.conversations.map((c) {
      if (c.id == id) {
        final bool nextArchive = !c.isArchived;
        nextArchiveState = nextArchive;
        if (nextArchive && c.isPinned) {
          nextPinState = false;
        }
        return c.copyWith(
          isArchived: nextArchive,
          isPinned: nextArchive ? false : c.isPinned,
        );
      }
      return c;
    }).toList()
      ..sort(ConversationItem.compareOverviewOrder);
    final bool hasRemainingArchived = updated.any((c) => c.isArchived);
    state = state.copyWith(
      conversations: updated,
      showArchived: state.showArchived && hasRemainingArchived,
    );
    if (nextArchiveState != null) {
      unawaited(
        ConversationPersistenceCoordinator.persistPinAndArchive(
          id,
          pinned: nextPinState,
          archived: nextArchiveState,
        ),
      );
    }
  }

  /// Switches between viewing active conversations (`false`) and archived conversations (`true`).
  void setShowArchived(bool show) {
    state = state.copyWith(showArchived: show);
  }

  /// Updates the live execution or decision state for a conversation and auto-bubbles it to the top (`L95.E.1`, `L95.A.1`).
  void updateConversationLiveState(
    String id,
    ConversationLiveStateModel liveState, {
    String? lastMessagePreview,
    String? liveStatusLabel,
    bool isFocused = false,
  }) {
    final DateTime now = DateTime.now();
    final Set<String> nextDismissed =
        Set<String>.from(state.dismissedAlertConversationIds)..remove(id);
    final String? normalizedPreview =
        (lastMessagePreview != null && lastMessagePreview.trim().isNotEmpty)
            ? lastMessagePreview.trim()
            : null;
    final List<ConversationItem> updated = state.conversations.map((c) {
      if (c.id != id) {
        return c;
      }
      final UnreadBadgeKindModel nextBadge = switch (liveState) {
        ConversationAwaitingDecisionState() =>
          UnreadBadgeKindModel.decisionRequired,
        ConversationFailedState() => isFocused
            ? UnreadBadgeKindModel.none
            : UnreadBadgeKindModel.failedUnread,
        ConversationIdleState() ||
        ConversationQueuedState() ||
        ConversationGeneratingState() ||
        ConversationRunningToolsState() ||
        ConversationRunningSubagentsState() ||
        ConversationWaitingState() =>
          c.unreadBadge == UnreadBadgeKindModel.decisionRequired
              ? UnreadBadgeKindModel.none
              : c.unreadBadge,
      };
      final String? nextStatusLabel =
          liveStatusLabel ?? liveState.statusSubtitle;
      return c.copyWith(
        liveState: liveState,
        liveStatusLabel: nextStatusLabel,
        clearLiveStatusLabel: nextStatusLabel == null,
        lastActivityAt: now,
        updatedAt: now,
        unreadBadge: nextBadge,
        lastMessagePreview: normalizedPreview ?? c.lastMessagePreview,
        lastMessageAgo: ConversationOverviewConstants.relativeTimeJustNow,
      );
    }).toList()
      ..sort(ConversationItem.compareOverviewOrder);
    state = state.copyWith(
      conversations: updated,
      dismissedAlertConversationIds: nextDismissed,
    );
  }

  /// Applies an authoritative `ConversationSummary` JSON payload from Rust (`ChatEvent::ConversationSummaryUpdated`).
  void applyConversationSummaryJson(
    Map<String, dynamic> summaryJson, {
    String? fallbackId,
  }) {
    final Map<String, dynamic> normalized =
        Map<String, dynamic>.of(summaryJson);
    if ((normalized['id'] == null ||
            normalized['id'].toString().trim().isEmpty) &&
        fallbackId != null &&
        fallbackId.isNotEmpty) {
      normalized['id'] = fallbackId;
    }
    final ConversationItem incoming = ConversationItem.fromJson(normalized);
    if (incoming.id.isEmpty) {
      return;
    }
    final bool resolvedIsArchived = incoming.isArchived;
    final bool resolvedIsPinned = incoming.isPinned && !resolvedIsArchived;
    final bool exists = state.conversations.any((c) => c.id == incoming.id);
    final List<ConversationItem> updated;
    if (exists) {
      updated = state.conversations.map((c) {
        if (c.id != incoming.id) {
          return c;
        }
        final bool incomingIsDefaultTitle = incoming.title.isEmpty ||
            incoming.title ==
                ConversationOverviewConstants.defaultConversationTitle ||
            incoming.title.startsWith('Conversation ');
        final String resolvedTitle =
            (!incomingIsDefaultTitle) ? incoming.title : c.title;
        final String? resolvedPreview = (incoming.lastMessagePreview != null &&
                incoming.lastMessagePreview!.trim().isNotEmpty)
            ? incoming.lastMessagePreview
            : c.lastMessagePreview;
        final String? resolvedAgo = (incoming.lastMessageAgo != null &&
                incoming.lastMessageAgo!.trim().isNotEmpty)
            ? incoming.lastMessageAgo
            : c.lastMessageAgo;
        return incoming.copyWith(
          title: resolvedTitle,
          isPinned: resolvedIsPinned,
          isArchived: resolvedIsArchived,
          lastMessagePreview: resolvedPreview,
          lastMessageAgo: resolvedAgo,
        );
      }).toList()
        ..sort(ConversationItem.compareOverviewOrder);
    } else {
      updated = <ConversationItem>[
        incoming.copyWith(
          isPinned: resolvedIsPinned,
          isArchived: resolvedIsArchived,
        ),
        ...state.conversations,
      ]..sort(ConversationItem.compareOverviewOrder);
    }
    state = state.copyWith(conversations: updated);
  }

  /// Records a completed background turn on `id`, incrementing `unreadTurnCount` when unfocused (`L95.C.1`).
  void recordTurnCompleted(
    String id, {
    required bool isFocused,
    String? preview,
    int? promptTokens,
    int? completionTokens,
    int? tokensPerSecond,
    int? ttftMs,
  }) {
    final DateTime now = DateTime.now();
    final Set<String> nextDismissed =
        Set<String>.from(state.dismissedAlertConversationIds);
    if (!isFocused) {
      nextDismissed.remove(id);
    }
    final String? normalizedPreview =
        (preview != null && preview.trim().isNotEmpty) ? preview.trim() : null;
    final List<ConversationItem> updated = state.conversations.map((c) {
      if (c.id != id) {
        return c;
      }
      final int nextUnread = isFocused ? 0 : (c.unreadTurnCount + 1);
      final UnreadBadgeKindModel nextBadge = isFocused
          ? UnreadBadgeKindModel.none
          : UnreadBadgeKindModel.completedUnread;
      return c.copyWith(
        liveState: const ConversationIdleState(),
        liveStatusLabel: null,
        clearLiveStatusLabel: true,
        lastActivityAt: now,
        updatedAt: now,
        unreadTurnCount: nextUnread,
        unreadBadge: nextBadge,
        lastReadAt: isFocused ? now : c.lastReadAt,
        lastMessagePreview: normalizedPreview ?? c.lastMessagePreview,
        lastMessageAgo: ConversationOverviewConstants.relativeTimeJustNow,
        totalPromptTokens: promptTokens != null && promptTokens > 0
            ? c.totalPromptTokens + promptTokens
            : c.totalPromptTokens,
        totalCompletionTokens: completionTokens != null && completionTokens > 0
            ? c.totalCompletionTokens + completionTokens
            : c.totalCompletionTokens,
        tokensPerSecond: tokensPerSecond != null && tokensPerSecond > 0
            ? tokensPerSecond
            : c.tokensPerSecond,
        ttftMs: ttftMs != null && ttftMs > 0 ? ttftMs : c.ttftMs,
      );
    }).toList()
      ..sort(ConversationItem.compareOverviewOrder);
    state = state.copyWith(
      conversations: updated,
      dismissedAlertConversationIds: nextDismissed,
    );
  }

  /// Marks `id` as read at `messageId` and clears unread completion badges (`L95.C.1`).
  Future<void> markConversationReadAt(String id, {String? messageId}) async {
    final DateTime now = DateTime.now();
    final Set<String> nextDismissed =
        Set<String>.from(state.dismissedAlertConversationIds)..add(id);
    final List<ConversationItem> updated = state.conversations.map((c) {
      if (c.id != id) {
        return c;
      }
      final UnreadBadgeKindModel clearedBadge = c.liveState.isAwaitingDecision
          ? UnreadBadgeKindModel.decisionRequired
          : UnreadBadgeKindModel.none;
      return c.copyWith(
        unreadTurnCount: 0,
        unreadBadge: clearedBadge,
        lastReadAt: now,
        lastReadMessageId: messageId ?? c.lastReadMessageId,
      );
    }).toList();
    state = state.copyWith(
      conversations: updated,
      dismissedAlertConversationIds: nextDismissed,
    );
    await ConversationPersistenceCoordinator.persistReadAt(
      id,
      messageId: messageId,
    );
  }

  /// Marks `id` as read and clears unread completion badges (`L95.C.1`).
  void markConversationRead(String id) {
    unawaited(markConversationReadAt(id));
  }

  /// Marks `id` as unread (`unreadTurnCount >= 1`, `CompletedUnread`) and persists via FFI (`L95.C.1`).
  Future<void> markConversationUnread(String id) async {
    final Set<String> nextDismissed =
        Set<String>.from(state.dismissedAlertConversationIds)..remove(id);
    final List<ConversationItem> updated = state.conversations.map((c) {
      if (c.id != id) {
        return c;
      }
      final UnreadBadgeKindModel badge = c.liveState.isAwaitingDecision
          ? UnreadBadgeKindModel.decisionRequired
          : UnreadBadgeKindModel.completedUnread;
      return c.copyWith(
        unreadTurnCount: c.unreadTurnCount > 0 ? c.unreadTurnCount : 1,
        unreadBadge: badge,
      );
    }).toList();
    state = state.copyWith(
      conversations: updated,
      dismissedAlertConversationIds: nextDismissed,
    );
    await ConversationPersistenceCoordinator.persistUnread(id);
  }

  /// Toggles the read/unread status of `id` and persists via FFI (`L95.C.1`).
  void toggleConversationRead(String id) {
    final int idx = state.conversations.indexWhere((c) => c.id == id);
    if (idx < 0) {
      return;
    }
    final ConversationItem target = state.conversations[idx];
    final bool isCurrentlyUnread = target.unreadTurnCount > 0 ||
        target.unreadBadge == UnreadBadgeKindModel.completedUnread ||
        target.unreadBadge == UnreadBadgeKindModel.failedUnread;
    if (isCurrentlyUnread) {
      unawaited(
        markConversationReadAt(id, messageId: target.lastReadMessageId),
      );
    } else {
      unawaited(markConversationUnread(id));
    }
  }

  /// Dismisses the app-wide attention banner for `id`.
  void dismissAttentionBanner(String id) {
    final Set<String> nextDismissed =
        Set<String>.from(state.dismissedAlertConversationIds)..add(id);
    state = state.copyWith(dismissedAlertConversationIds: nextDismissed);
  }

  /// Renames a conversation and persists the new title via BackendService and FFI.
  void renameConversation(String id, String newTitle) {
    final String trimmed = newTitle.trim();
    if (trimmed.isEmpty) {
      return;
    }
    final bool exists = state.conversations.any((c) => c.id == id);
    final List<ConversationItem> updated;
    if (exists) {
      updated = state.conversations.map((c) {
        if (c.id == id) {
          return c.copyWith(title: trimmed);
        }
        return c;
      }).toList();
    } else {
      final DateTime now = DateTime.now();
      updated = <ConversationItem>[
        ConversationItem(
          id: id,
          title: trimmed,
          createdAt: now,
          updatedAt: now,
          lastActivityAt: now,
          messageCount: 0,
          activeBranch: ConversationOverviewConstants.defaultBranchId,
          preset: 'default',
        ),
        ...state.conversations,
      ]..sort(ConversationItem.compareOverviewOrder);
    }
    state = state.copyWith(conversations: updated);
    unawaited(_backend.renameConversation(id, trimmed));
    unawaited(
      ConversationPersistenceCoordinator.persistRename(id, trimmed),
    );
  }

  /// Updates the message count and activity timestamp for a conversation, bubbling it to the top.
  void updateMessageCount(String id, int count) {
    final DateTime now = DateTime.now();
    final List<ConversationItem> updated = state.conversations.map((c) {
      if (c.id == id) {
        return c.copyWith(
          messageCount: count,
          updatedAt: now,
          lastActivityAt: now,
        );
      }
      return c;
    }).toList()
      ..sort(ConversationItem.compareOverviewOrder);
    state = state.copyWith(conversations: updated);
  }

  /// Deletes a conversation by ID.
  Future<void> deleteConversation(String id) async {
    try {
      await _backend.deleteConversation(id);
      final List<ConversationItem> updated =
          state.conversations.where((c) => c.id != id).toList();
      state = state.copyWith(conversations: updated);
    } catch (e, stackTrace) {
      debugPrint(
        '[ConversationListNotifier] deleteConversation($id) failed: $e\n$stackTrace',
      );
      state = state.copyWith(errorMessage: e.toString());
    }
  }

  /// Bulk deletes all conversations.
  Future<void> bulkDelete() async {
    String? lastError;
    await Future.wait(
      state.conversations.map((ConversationItem c) async {
        try {
          await _backend.deleteConversation(c.id);
        } catch (err, stackTrace) {
          debugPrint(
              'Failed to delete conversation ${c.id}: $err\n$stackTrace');
          lastError = 'Failed to delete conversation ${c.id}: $err';
        }
      }),
    );
    state = state.copyWith(
      conversations: <ConversationItem>[],
      errorMessage: lastError,
    );
  }

  /// Exports conversation in chosen format.
  Future<Uint8List?> exportConversation(String id, ExportFormat fmt) async {
    try {
      return await _backend.exportConversation(id, fmt);
    } catch (e, stackTrace) {
      debugPrint(
        '[ConversationListNotifier] exportConversation($id) failed: $e\n$stackTrace',
      );
      state = state.copyWith(errorMessage: e.toString());
      return null;
    }
  }

  /// Injects conversations directly for testing overview, badges, and sorting.
  @visibleForTesting
  void setConversationsForTest(List<ConversationItem> items) {
    state = state.copyWith(conversations: items, isLoading: false);
  }
}

/// Global provider for the conversation history rail.
final conversationListProvider =
    StateNotifierProvider<ConversationListNotifier, ConversationListState>((
  ref,
) {
  final BackendService backend = ref.watch(backendServiceProvider);
  return ConversationListNotifier(backend);
});
