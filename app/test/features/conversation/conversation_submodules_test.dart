import 'package:ferrislm_app/src/features/conversation/models/conversation_item.dart';
import 'package:ferrislm_app/src/features/conversation/providers/conversation_list_state.dart';
import 'package:ferrislm_app/src/features/conversation/providers/conversation_persistence_coordinator.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('ConversationListState', () {
    final now = DateTime.now();
    final itemActive1 = ConversationItem(
      id: 'conv_1',
      title: 'Rust Architecture Discussion',
      createdAt: now.subtract(const Duration(hours: 3)),
      updatedAt: now.subtract(const Duration(minutes: 10)),
      lastActivityAt: now.subtract(const Duration(minutes: 10)),
      messageCount: 5,
      activeBranch: 'main',
      preset: 'default',
      lastMessagePreview: 'We should use traits here.',
    );

    final itemActive2 = ConversationItem(
      id: 'conv_2',
      title: 'Flutter UI Overhaul',
      createdAt: now.subtract(const Duration(hours: 2)),
      updatedAt: now.subtract(const Duration(minutes: 5)),
      lastActivityAt: now.subtract(const Duration(minutes: 5)),
      messageCount: 12,
      activeBranch: 'main',
      preset: 'default',
      isPinned: true,
      lastMessagePreview: 'Screen layouts looking crisp.',
    );

    final itemArchived = ConversationItem(
      id: 'conv_3',
      title: 'Old Deprecated Protocol',
      createdAt: now.subtract(const Duration(days: 10)),
      updatedAt: now.subtract(const Duration(days: 5)),
      lastActivityAt: now.subtract(const Duration(days: 5)),
      messageCount: 20,
      activeBranch: 'main',
      preset: 'default',
      isArchived: true,
      lastMessagePreview: 'Legacy migration complete.',
    );

    test('default state has sensible values', () {
      final state = ConversationListState();
      expect(state.conversations, isEmpty);
      expect(state.searchQuery, isEmpty);
      expect(state.isLoading, isFalse);
      expect(state.isLoadingMore, isFalse);
      expect(state.hasMore, isFalse);
      expect(state.showArchived, isFalse);
      expect(state.errorMessage, isNull);
      expect(state.dismissedAlertConversationIds, isEmpty);
      expect(state.archivedCount, 0);
      expect(state.filteredConversations, isEmpty);
    });

    test('archivedCount counts only archived conversations', () {
      final state = ConversationListState(
        conversations: [itemActive1, itemActive2, itemArchived],
      );
      expect(state.archivedCount, 1);
    });

    test('filteredConversations filters by showArchived and search query', () {
      final stateActive = ConversationListState(
        conversations: [itemActive1, itemActive2, itemArchived],
        showArchived: false,
      );
      expect(stateActive.filteredConversations.length, 2);
      // Pinned item should sort first
      expect(stateActive.filteredConversations.first.id, 'conv_2');

      final stateSearched = stateActive.copyWith(searchQuery: 'Rust');
      expect(stateSearched.filteredConversations.length, 1);
      expect(stateSearched.filteredConversations.first.id, 'conv_1');

      final statePreviewSearch = stateActive.copyWith(searchQuery: 'crisp');
      expect(statePreviewSearch.filteredConversations.length, 1);
      expect(statePreviewSearch.filteredConversations.first.id, 'conv_2');

      final stateArchived = ConversationListState(
        conversations: [itemActive1, itemActive2, itemArchived],
        showArchived: true,
      );
      expect(stateArchived.filteredConversations.length, 1);
      expect(stateArchived.filteredConversations.first.id, 'conv_3');
    });

    test(
        'attentionConversations filters by active conversation and unread/awaiting status',
        () {
      final awaitingItem = itemActive1.copyWith(
        liveState: const ConversationAwaitingDecisionState(
          kind: PendingDecisionKindModel.toolApproval,
        ),
      );
      final unreadItem = itemActive2.copyWith(
        unreadBadge: UnreadBadgeKindModel.completedUnread,
        unreadTurnCount: 2,
      );

      final state = ConversationListState(
        conversations: [awaitingItem, unreadItem],
      );

      // Both require attention when none is active
      final attentionAll = state.attentionConversations(null);
      expect(attentionAll.length, 2);

      // Active conversation excluded from attention bar
      final attentionExcludingActive = state.attentionConversations('conv_1');
      expect(attentionExcludingActive.length, 1);
      expect(attentionExcludingActive.first.id, 'conv_2');

      // Dismissed alert excluded
      final stateDismissed = state.copyWith(
        dismissedAlertConversationIds: {'conv_2'},
      );
      final attentionAfterDismiss = stateDismissed.attentionConversations(null);
      expect(attentionAfterDismiss.length, 1);
      expect(attentionAfterDismiss.first.id, 'conv_1');
    });
  });

  group('ConversationPersistenceCoordinator', () {
    final now = DateTime.now();

    test(
        'mergeOverviews preserves optimistic local states and user customizations',
        () {
      final existingItem = ConversationItem(
        id: 'conv_10',
        title: 'Custom User Given Name',
        createdAt: now.subtract(const Duration(hours: 1)),
        updatedAt: now,
        lastActivityAt: now,
        messageCount: 8,
        activeBranch: 'main',
        preset: 'default',
        isPinned: true,
        unreadTurnCount: 3,
        unreadBadge: UnreadBadgeKindModel.completedUnread,
        liveState: const ConversationRunningToolsState(
          toolName: 'cargo_check',
        ),
      );

      final freshLoadedItem = ConversationItem(
        id: 'conv_10',
        title: ConversationOverviewConstants.defaultConversationTitle,
        createdAt: now.subtract(const Duration(hours: 1)),
        updatedAt: now.subtract(const Duration(minutes: 5)),
        lastActivityAt: now.subtract(const Duration(minutes: 5)),
        messageCount: 8,
        activeBranch: 'main',
        preset: 'default',
        isPinned: true,
        unreadTurnCount: 0,
        unreadBadge: UnreadBadgeKindModel.none,
        liveState: const ConversationIdleState(),
      );

      final merged = ConversationPersistenceCoordinator.mergeOverviews(
        loaded: [freshLoadedItem],
        existing: [existingItem],
      );

      expect(merged.length, 1);
      final result = merged.first;
      expect(result.title, 'Custom User Given Name');
      expect(result.isPinned, isTrue);
      expect(result.unreadTurnCount, 3);
      expect(result.unreadBadge, UnreadBadgeKindModel.completedUnread);
      expect(result.liveState, isA<ConversationRunningToolsState>());
    });

    test(
        'mergePaginatedSummaries merges fresh page summaries while preserving existing pin & badges',
        () {
      final existingItem = ConversationItem(
        id: 'conv_20',
        title: 'Thread 20',
        createdAt: now.subtract(const Duration(hours: 2)),
        updatedAt: now,
        lastActivityAt: now,
        messageCount: 4,
        activeBranch: 'main',
        preset: 'default',
        isPinned: true,
        unreadTurnCount: 1,
        unreadBadge: UnreadBadgeKindModel.completedUnread,
      );

      final nextSummary1 = ConversationSummary(
        id: const ConversationId(field0: 'conv_20'),
        title: 'Thread 20 (From Server)',
        createdAt: BigInt.from(
            now.subtract(const Duration(hours: 2)).millisecondsSinceEpoch ~/
                1000),
        updatedAt: BigInt.from(now.millisecondsSinceEpoch ~/ 1000),
        messageCount: BigInt.from(4),
        activeBranch: const BranchId(field0: 'main'),
        preset: const PresetId(field0: 'default'),
      );

      final nextSummary2 = ConversationSummary(
        id: const ConversationId(field0: 'conv_21'),
        title: 'Thread 21 (Fresh)',
        createdAt: BigInt.from(
            now.subtract(const Duration(hours: 3)).millisecondsSinceEpoch ~/
                1000),
        updatedAt: BigInt.from(
            now.subtract(const Duration(hours: 1)).millisecondsSinceEpoch ~/
                1000),
        messageCount: BigInt.from(2),
        activeBranch: const BranchId(field0: 'main'),
        preset: const PresetId(field0: 'default'),
      );

      final merged = ConversationPersistenceCoordinator.mergePaginatedSummaries(
        nextSummaries: [nextSummary1, nextSummary2],
        existing: [existingItem],
      );

      expect(merged.length, 2);
      final item20 = merged.firstWhere((c) => c.id == 'conv_20');
      expect(item20.isPinned, isTrue);
      expect(item20.unreadTurnCount, 1);
      expect(item20.unreadBadge, UnreadBadgeKindModel.completedUnread);

      final item21 = merged.firstWhere((c) => c.id == 'conv_21');
      expect(item21.title, 'Thread 21 (Fresh)');
      expect(item21.isPinned, isFalse);
    });
  });
}
