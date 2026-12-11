import 'package:flutter/foundation.dart';

/// Centralized semantic constants, widget keys, layout metrics, and display strings
/// for [ConversationRail], [ConversationListItem], and conversation drawer navigation.
@immutable
abstract final class ConversationRailConstants {
  // Widget Keys
  static const String railKey = 'conversation_rail';
  static const String compactHeaderRowKey =
      'conversation_rail_compact_header_row';
  static const String newChatButtonKey = 'conversation_rail_new_chat_button';
  static const String collapseButtonKey = 'conversation_rail_collapse_button';
  static const String bulkDeleteButtonKey =
      'conversation_rail_bulk_delete_button';
  static const String toggleArchivedButtonKey =
      'conversation_rail_toggle_archived_button';
  static const String deleteConfirmDialogKey =
      'conversation_delete_confirm_dialog';
  static const String deleteConfirmButtonKey =
      'conversation_delete_confirm_button';

  // Per-conversation Key Prefixes & Generators
  static const String itemPrefix = 'conversation_list_item_';
  static const String quickRenamePrefix = 'conversation_quick_rename_';
  static const String quickPinPrefix = 'conversation_quick_pin_';
  static const String quickArchivePrefix = 'conversation_quick_archive_';
  static const String contextMenuButtonPrefix =
      'conversation_context_menu_button_';
  static const String menuPinPrefix = 'conversation_menu_pin_';
  static const String menuArchivePrefix = 'conversation_menu_archive_';
  static const String menuToggleReadPrefix = 'conversation_menu_toggle_read_';
  static const String menuRenamePrefix = 'conversation_menu_rename_';
  static const String menuDetailsPrefix = 'conversation_menu_details_';
  static const String menuExportPrefix = 'conversation_menu_export_';
  static const String menuDeletePrefix = 'conversation_menu_delete_';
  static const String liveSpinnerPrefix = 'conversation_live_spinner_';
  static const String liveAnimationKindPrefix = 'conversation_live_anim_';
  static const String liveStatusBadgePrefix = 'conversation_live_status_badge_';
  static const String lastActivityAgoPrefix = 'conversation_last_activity_ago_';
  static const String lastMessagePreviewPrefix =
      'conversation_last_message_preview_';
  static const String decisionIconPrefix = 'conversation_decision_icon_';
  static const String decisionBadgePrefix = 'conversation_decision_badge_';
  static const String unreadBadgePrefix = 'conversation_unread_badge_';
  static const String pinnedIconPrefix = 'conversation_pinned_icon_';
  static const String animKindGenerating = 'generating';
  static const String animKindTools = 'tools';
  static const String animKindSubagents = 'subagents';
  static const String animKindWaiting = 'waiting';
  static const String animKindQueued = 'queued';

  static String itemKey(String id) => '$itemPrefix$id';
  static String quickRenameKey(String id) => '$quickRenamePrefix$id';
  static String quickPinKey(String id) => '$quickPinPrefix$id';
  static String quickArchiveKey(String id) => '$quickArchivePrefix$id';
  static String contextMenuButtonKey(String id) =>
      '$contextMenuButtonPrefix$id';
  static String menuPinKey(String id) => '$menuPinPrefix$id';
  static String menuArchiveKey(String id) => '$menuArchivePrefix$id';
  static String menuToggleReadKey(String id) => '$menuToggleReadPrefix$id';
  static String menuRenameKey(String id) => '$menuRenamePrefix$id';
  static String menuDetailsKey(String id) => '$menuDetailsPrefix$id';
  static String menuExportKey(String id) => '$menuExportPrefix$id';
  static String menuDeleteKey(String id) => '$menuDeletePrefix$id';
  static String liveSpinnerKey(String id) => '$liveSpinnerPrefix$id';
  static String liveAnimationKindKey(String id, String kind) =>
      '$liveAnimationKindPrefix${id}_$kind';
  static String liveStatusBadgeKey(String id) => '$liveStatusBadgePrefix$id';
  static String lastActivityAgoKey(String id) => '$lastActivityAgoPrefix$id';
  static String lastMessagePreviewKey(String id) =>
      '$lastMessagePreviewPrefix$id';
  static String decisionIconKey(String id) => '$decisionIconPrefix$id';
  static String decisionBadgeKey(String id) => '$decisionBadgePrefix$id';
  static String unreadBadgeKey(String id) => '$unreadBadgePrefix$id';
  static String pinnedIconKey(String id) => '$pinnedIconPrefix$id';

  // Labels & Formatters
  static const String chatsHeaderTitle = 'Chats';
  static const String deleteConversationTitle = 'Delete chat?';
  static const String deleteConversationWarning =
      'This chat and its messages will be permanently deleted.';
  static String deleteConversationNamedWarning(String title) {
    final String trimmed = title.trim();
    if (trimmed.isEmpty) {
      return deleteConversationWarning;
    }
    return 'Delete "$trimmed"? This cannot be undone.';
  }

  static const String singleMessageCountLabel = '1 msg';
  static String messagesCountLabel(int count) => '$count msgs';
  static String unreadBadgeText(int count) => '$count';
  static const double unreadDotSize = 6.0;
  static const double liveStatusDotSize = 6.0;
  static const double liveStatusFontSize = 11.0;
  static const double subtitleAgoFontSize = 10.5;
  static const Duration liveAnimationDuration = Duration(milliseconds: 1600);

  // Layout Metrics
  static const double moreOptionsTouchSize = 28.0;
  static const double itemTitleFontSize = 13.0;
  static const double itemTitleLineHeight = 1.25;
  static const double loadMoreIndicatorSize = 18.0;
  static const double loadMoreStrokeWidth = 2.0;
}
