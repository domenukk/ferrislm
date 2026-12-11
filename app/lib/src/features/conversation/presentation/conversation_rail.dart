import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/conversation_rail_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/router/app_router.dart';
import '../../chat/models/chat_state.dart';
import '../../chat/providers/chat_provider.dart';
import '../../composer/providers/composer_provider.dart';
import '../../ferris_game/providers/ferris_game_provider.dart';
import '../../layout/providers/desktop_layout_provider.dart';
import '../../settings/providers/settings_provider.dart';
import '../models/conversation_item.dart';
import '../providers/conversation_list_provider.dart';
import 'conversation_list_item.dart';
import 'conversation_search_bar.dart';
import 'export_dialog.dart';
import 'rename_dialog.dart';
import 'widgets/conversation_rail_empty_state.dart';
import 'widgets/conversation_rail_footer.dart';
import 'widgets/conversation_rail_header.dart';

export 'widgets/conversation_rail_empty_state.dart';
export 'widgets/conversation_rail_footer.dart';
export 'widgets/conversation_rail_header.dart';

/// Navigation rail drawer displaying searchable conversation history and management controls.
class ConversationRail extends ConsumerWidget {
  final VoidCallback? onNewChat;
  final double? width;
  final bool showRightBorder;
  final bool showHeaderLogo;
  final bool showCollapseButton;
  final bool isCompact;

  const ConversationRail({
    super.key,
    this.onNewChat,
    this.width = LayoutConstants.railExpandedWidth,
    this.showRightBorder = true,
    this.showHeaderLogo = false,
    this.showCollapseButton = true,
    this.isCompact = false,
  });

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final listState = ref.watch(conversationListProvider);
    final routerState = ref.watch(routerProvider);
    final theme = Theme.of(context);
    final activeConvId = routerState.selectedConversationId;
    final bool effectiveCompact = isCompact;

    final bool hasMultipleOrNonEmpty = listState.conversations.length > 1 ||
        listState.conversations.any((c) => c.messageCount > 0) ||
        listState.archivedCount > 0 ||
        listState.showArchived;

    return ColoredBox(
      key: const Key(ConversationRailConstants.railKey),
      color: theme.colorScheme.surface,
      child: SizedBox(
        width: width,
        child: Column(
          children: <Widget>[
            ConversationRailHeader(
              onNewChat: () => _triggerNewChat(context, ref),
              onCollapse: () =>
                  ref.read(desktopLayoutProvider.notifier).collapseLeft(),
              onOpenChat: () {
                if (ref.read(ferrisGameProvider).isOverlayOpen) {
                  ref
                      .read(ferrisGameProvider.notifier)
                      .pauseAndMinimizeToChat();
                }
                ref.read(routerProvider.notifier).openChat();
              },
              effectiveCompact: effectiveCompact,
              showHeaderLogo: showHeaderLogo,
              showCollapseButton: showCollapseButton,
            ),
            if (listState.conversations.length > 1 ||
                listState.searchQuery.isNotEmpty)
              ConversationSearchBar(
                searchQuery: listState.searchQuery,
                onChanged: (q) => ref
                    .read(conversationListProvider.notifier)
                    .setSearchQuery(q),
                onClear: () => ref
                    .read(conversationListProvider.notifier)
                    .setSearchQuery(''),
              ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Expanded(
              child: listState.isLoading
                  ? const Center(child: CircularProgressIndicator())
                  : _buildList(context, ref, listState, activeConvId),
            ),
            if (hasMultipleOrNonEmpty)
              ConversationRailFooter(
                effectiveCompact: effectiveCompact,
                archivedCount: listState.archivedCount,
                showArchived: listState.showArchived,
                onToggleArchived: (val) => ref
                    .read(conversationListProvider.notifier)
                    .setShowArchived(val),
                onBulkDelete: () => _confirmBulkDelete(context, ref),
              ),
          ],
        ),
      ),
    );
  }

  void _triggerNewChat(BuildContext context, WidgetRef ref) {
    if (ref.read(ferrisGameProvider).isOverlayOpen) {
      ref.read(ferrisGameProvider.notifier).pauseAndMinimizeToChat();
    }
    ref.read(composerProvider.notifier).clear();
    final String preset = ref.read(settingsProvider).activePreset;
    final routerNotifier = ref.read(routerProvider.notifier);
    final chatNotifier = ref.read(chatProvider.notifier);
    final convNotifier = ref.read(conversationListProvider.notifier);
    onNewChat?.call();
    if (Scaffold.maybeOf(context)?.isDrawerOpen ?? false) {
      Navigator.of(context).pop();
    }
    convNotifier.createConversation(preset).then((id) {
      if (id != null) {
        routerNotifier.openConversation(id);
        chatNotifier.loadConversation(id);
      }
    });
  }

  List<ConversationItem> _resolveDisplayConversations(
    ConversationListState listState,
    ({
      String conversationTitle,
      int messageCount,
      DateTime? firstCreatedAt,
      DateTime? lastCreatedAt,
      bool isStreaming,
    }) fallbackChat,
    String? effectiveActiveConvId,
  ) {
    final List<ConversationItem> items = listState.filteredConversations;
    if (items.isNotEmpty ||
        listState.searchQuery.isNotEmpty ||
        listState.showArchived ||
        fallbackChat.messageCount == 0) {
      return items;
    }
    final DateTime now = fallbackChat.lastCreatedAt ?? DateTime.now();
    return <ConversationItem>[
      ConversationItem(
        id: effectiveActiveConvId ?? 'active_conv',
        title: fallbackChat.conversationTitle.isNotEmpty
            ? fallbackChat.conversationTitle
            : StringConstants.newChat,
        createdAt: fallbackChat.firstCreatedAt ?? now,
        updatedAt: now,
        lastActivityAt: now,
        messageCount: fallbackChat.messageCount,
        activeBranch: 'main',
        preset: 'default',
        liveState: fallbackChat.isStreaming
            ? const ConversationGeneratingState()
            : const ConversationIdleState(),
        lastMessagePreview: '',
      ),
    ];
  }

  Widget _buildLoadMoreFooter(WidgetRef ref, {required bool isLoadingMore}) {
    if (!isLoadingMore) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        ref.read(conversationListProvider.notifier).loadMoreConversations();
      });
    }
    return Padding(
      padding: const EdgeInsets.symmetric(
        vertical: LayoutConstants.spacingSmall,
        horizontal: LayoutConstants.spacingMedium,
      ),
      child: Center(
        child: isLoadingMore
            ? const SizedBox(
                width: ConversationRailConstants.loadMoreIndicatorSize,
                height: ConversationRailConstants.loadMoreIndicatorSize,
                child: CircularProgressIndicator(
                  strokeWidth: ConversationRailConstants.loadMoreStrokeWidth,
                ),
              )
            : TextButton.icon(
                onPressed: () => ref
                    .read(conversationListProvider.notifier)
                    .loadMoreConversations(),
                icon: const Icon(
                  Icons.expand_more_rounded,
                  size: LayoutConstants.iconSizeSmall,
                ),
                label: const Text(
                  ConversationOverviewConstants.loadMoreChats,
                ),
              ),
      ),
    );
  }

  Widget _buildConversationTile(
    BuildContext context,
    WidgetRef ref,
    ConversationItem conv, {
    required bool isSelected,
  }) {
    return ConversationListItem(
      conversation: conv,
      isSelected: isSelected,
      isCompact: isCompact,
      onSelect: () {
        if (ref.read(ferrisGameProvider).isOverlayOpen) {
          ref.read(ferrisGameProvider.notifier).pauseAndMinimizeToChat();
        }
        ref.read(routerProvider.notifier).openConversation(conv.id);
        ref.read(chatProvider.notifier).loadConversation(conv.id);
        ref
            .read(conversationListProvider.notifier)
            .markConversationReadAt(conv.id, messageId: conv.lastReadMessageId);
        if (Scaffold.maybeOf(context)?.isDrawerOpen ?? false) {
          Navigator.of(context).pop();
        }
      },
      onTogglePin: () =>
          ref.read(conversationListProvider.notifier).togglePin(conv.id),
      onToggleArchive: () =>
          ref.read(conversationListProvider.notifier).toggleArchive(conv.id),
      onToggleRead: () => ref
          .read(conversationListProvider.notifier)
          .toggleConversationRead(conv.id),
      onRename: () => RenameConversationDialog.show(
        context,
        currentTitle: conv.title,
        onRename: (newTitle) => ref
            .read(chatProvider.notifier)
            .renameActiveConversation(conv.id, newTitle),
      ),
      onExport: () => ExportDialog.show(
        context,
        loadExport: (fmt) => ref
            .read(conversationListProvider.notifier)
            .exportConversation(conv.id, fmt),
      ),
      onDelete: () =>
          ConversationRailFooter.showConfirmDeleteConversationDialog(
        context,
        title: conv.title,
        onConfirm: () {
          ref
              .read(conversationListProvider.notifier)
              .deleteConversation(conv.id);
          ref.read(chatProvider.notifier).resetActiveConversation(conv.id);
        },
      ),
    );
  }

  Widget _buildList(
    BuildContext context,
    WidgetRef ref,
    ConversationListState listState,
    String? activeConvId,
  ) {
    final String? chatConversationId = ref.watch(
      chatProvider.select((ChatState s) => s.conversationId),
    );
    final String? effectiveActiveConvId = activeConvId ?? chatConversationId;
    final List<ConversationItem> items =
        listState.filteredConversations.isNotEmpty
            ? listState.filteredConversations
            : _resolveDisplayConversations(
                listState,
                ref.watch(
                  chatProvider.select(
                    (ChatState s) => (
                      conversationTitle: s.conversationTitle,
                      messageCount: s.messages.length,
                      firstCreatedAt: s.messages.firstOrNull?.createdAt,
                      lastCreatedAt: s.messages.lastOrNull?.createdAt,
                      isStreaming: s.isStreaming,
                    ),
                  ),
                ),
                effectiveActiveConvId,
              );
    if (items.isEmpty) {
      return const ConversationRailEmptyState();
    }

    final bool showLoadMore =
        listState.hasMore && listState.searchQuery.isEmpty;
    return ListView.builder(
      itemCount: items.length + (showLoadMore ? 1 : 0),
      itemBuilder: (context, index) {
        if (index == items.length) {
          return _buildLoadMoreFooter(
            ref,
            isLoadingMore: listState.isLoadingMore,
          );
        }
        final conv = items[index];
        return _buildConversationTile(
          context,
          ref,
          conv,
          isSelected: conv.id == effectiveActiveConvId,
        );
      },
    );
  }

  void _confirmBulkDelete(BuildContext context, WidgetRef ref) {
    ConversationRailFooter.showConfirmBulkDeleteDialog(
      context,
      onConfirm: () {
        ref.read(conversationListProvider.notifier).bulkDelete();
        ref.read(chatProvider.notifier).resetActiveConversation();
      },
    );
  }
}
