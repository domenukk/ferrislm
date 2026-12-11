import '../models/conversation_item.dart';

/// State of the conversation rail list, live overview ordering, and search filtering (`L95.E.1`).
class ConversationListState {
  final List<ConversationItem> conversations;
  final String searchQuery;
  final bool isLoading;
  final bool isLoadingMore;
  final bool hasMore;
  final bool showArchived;
  final String? errorMessage;
  final Set<String> dismissedAlertConversationIds;

  ConversationListState({
    this.conversations = const <ConversationItem>[],
    this.searchQuery = '',
    this.isLoading = false,
    this.isLoadingMore = false,
    this.hasMore = false,
    this.showArchived = false,
    this.errorMessage,
    this.dismissedAlertConversationIds = const <String>{},
  });

  /// Total number of archived conversations, memoized once per [ConversationListState] instance.
  late final int archivedCount =
      conversations.where((c) => c.isArchived).length;

  /// Returns conversations matching `showArchived` and `searchQuery`, sorted by canonical
  /// `ConversationItem.compareOverviewOrder` (`AwaitingDecision` -> `isPinned` -> `isRunning` -> `lastActivityAt` DESC -> `id` ASC).
  /// Memoized once per [ConversationListState] instance.
  late final List<ConversationItem> filteredConversations =
      _computeFilteredConversations();

  List<ConversationItem> _computeFilteredConversations() {
    final String query = searchQuery.trim().toLowerCase();
    final Iterable<ConversationItem> visibilityFiltered =
        conversations.where((c) => c.isArchived == showArchived);
    final List<ConversationItem> list = query.isEmpty
        ? visibilityFiltered.toList()
        : visibilityFiltered
            .where(
              (c) =>
                  c.title.toLowerCase().contains(query) ||
                  (c.lastMessagePreview?.toLowerCase().contains(query) ??
                      false),
            )
            .toList();

    return list..sort(ConversationItem.compareOverviewOrder);
  }

  /// Returns background conversations requiring user attention (`AwaitingDecision` or `CompletedUnread`)
  /// excluding the currently selected `activeConversationId` and explicitly dismissed alerts.
  List<ConversationItem> attentionConversations(String? activeConversationId) {
    return filteredConversations.where((c) {
      if (c.id == activeConversationId) {
        return false;
      }
      if (dismissedAlertConversationIds.contains(c.id)) {
        return false;
      }
      return c.liveState.isAwaitingDecision || c.hasUnreadIndicator;
    }).toList(growable: false);
  }

  ConversationListState copyWith({
    List<ConversationItem>? conversations,
    String? searchQuery,
    bool? isLoading,
    bool? isLoadingMore,
    bool? hasMore,
    bool? showArchived,
    String? errorMessage,
    bool clearError = false,
    Set<String>? dismissedAlertConversationIds,
  }) {
    return ConversationListState(
      conversations: conversations ?? this.conversations,
      searchQuery: searchQuery ?? this.searchQuery,
      isLoading: isLoading ?? this.isLoading,
      isLoadingMore: isLoadingMore ?? this.isLoadingMore,
      hasMore: hasMore ?? this.hasMore,
      showArchived: showArchived ?? this.showArchived,
      errorMessage: clearError ? null : (errorMessage ?? this.errorMessage),
      dismissedAlertConversationIds:
          dismissedAlertConversationIds ?? this.dismissedAlertConversationIds,
    );
  }
}
