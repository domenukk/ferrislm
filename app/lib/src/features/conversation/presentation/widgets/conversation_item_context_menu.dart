import 'package:flutter/material.dart';

import '../../../../core/constants/conversation_rail_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../models/conversation_item.dart';
import '../conversation_details_dialog.dart';

/// Available actions in the conversation list item context menu.
enum ConversationMenuAction {
  pin,
  archive,
  toggleRead,
  rename,
  details,
  export,
  delete,
}

PopupMenuItem<ConversationMenuAction> _buildConversationMenuItem({
  required Key key,
  required ConversationMenuAction value,
  required OnboardingSvgGlyph svgGlyph,
  required IconData icon,
  required Color iconColor,
  required String label,
  TextStyle? labelStyle,
}) {
  return PopupMenuItem<ConversationMenuAction>(
    key: key,
    value: value,
    child: Row(
      children: <Widget>[
        OnboardingSvgIcon(
          glyph: svgGlyph,
          fallbackIcon: icon,
          size: LayoutConstants.iconSizeSmall,
          color: iconColor,
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(child: Text(label, style: labelStyle)),
      ],
    ),
  );
}

/// Builds the context menu items for a conversation.
List<PopupMenuEntry<ConversationMenuAction>> buildConversationContextMenuItems({
  required ThemeData theme,
  required ConversationItem conversation,
  required bool isUnread,
  required bool hasArchive,
  required bool hasToggleRead,
}) {
  final Color onSurface = theme.colorScheme.onSurface;
  return <PopupMenuEntry<ConversationMenuAction>>[
    _buildConversationMenuItem(
      key: Key(ConversationRailConstants.menuPinKey(conversation.id)),
      value: ConversationMenuAction.pin,
      svgGlyph: OnboardingSvgGlyph.pushPin,
      icon: conversation.isPinned
          ? Icons.push_pin_rounded
          : Icons.push_pin_outlined,
      iconColor: conversation.isPinned ? theme.colorScheme.primary : onSurface,
      label: conversation.isPinned
          ? StringConstants.unpinConversation
          : StringConstants.pinConversation,
    ),
    if (hasArchive)
      _buildConversationMenuItem(
        key: Key(ConversationRailConstants.menuArchiveKey(conversation.id)),
        value: ConversationMenuAction.archive,
        svgGlyph: OnboardingSvgGlyph.archiveBox,
        icon: conversation.isArchived
            ? Icons.unarchive_outlined
            : Icons.archive_outlined,
        iconColor: onSurface,
        label: conversation.isArchived
            ? ConversationOverviewConstants.unarchiveConversation
            : ConversationOverviewConstants.archiveConversation,
      ),
    if (hasToggleRead)
      _buildConversationMenuItem(
        key: Key(ConversationRailConstants.menuToggleReadKey(conversation.id)),
        value: ConversationMenuAction.toggleRead,
        svgGlyph: OnboardingSvgGlyph.readyCheck,
        icon: isUnread
            ? Icons.mark_chat_read_outlined
            : Icons.mark_chat_unread_outlined,
        iconColor: onSurface,
        label: isUnread
            ? ConversationOverviewConstants.markAsRead
            : ConversationOverviewConstants.markAsUnread,
      ),
    const PopupMenuDivider(),
    _buildConversationMenuItem(
      key: Key(ConversationRailConstants.menuRenameKey(conversation.id)),
      value: ConversationMenuAction.rename,
      svgGlyph: OnboardingSvgGlyph.editPen,
      icon: Icons.edit_outlined,
      iconColor: onSurface,
      label: StringConstants.renameConversation,
    ),
    _buildConversationMenuItem(
      key: Key(ConversationRailConstants.menuDetailsKey(conversation.id)),
      value: ConversationMenuAction.details,
      svgGlyph: OnboardingSvgGlyph.memoryChip,
      icon: Icons.analytics_outlined,
      iconColor: onSurface,
      label: ConversationOverviewConstants.detailsAndMetrics,
    ),
    _buildConversationMenuItem(
      key: Key(ConversationRailConstants.menuExportKey(conversation.id)),
      value: ConversationMenuAction.export,
      svgGlyph: OnboardingSvgGlyph.download,
      icon: Icons.ios_share_rounded,
      iconColor: onSurface,
      label: StringConstants.exportConversation,
    ),
    const PopupMenuDivider(),
    _buildConversationMenuItem(
      key: Key(ConversationRailConstants.menuDeleteKey(conversation.id)),
      value: ConversationMenuAction.delete,
      svgGlyph: OnboardingSvgGlyph.clearSweep,
      icon: Icons.delete_outline_rounded,
      iconColor: theme.colorScheme.error,
      label: StringConstants.deleteConversation,
      labelStyle: TextStyle(
        color: theme.colorScheme.error,
        fontWeight: FontWeight.w600,
      ),
    ),
  ];
}

/// Dispatches an action chosen from the context menu.
void handleConversationMenuAction({
  required BuildContext context,
  required ConversationMenuAction action,
  required String conversationId,
  ConversationItem? conversation,
  required VoidCallback onTogglePin,
  VoidCallback? onToggleArchive,
  VoidCallback? onToggleRead,
  required VoidCallback onRename,
  required VoidCallback onExport,
  required VoidCallback onDelete,
}) {
  switch (action) {
    case ConversationMenuAction.pin:
      onTogglePin();
    case ConversationMenuAction.archive:
      onToggleArchive?.call();
    case ConversationMenuAction.toggleRead:
      onToggleRead?.call();
    case ConversationMenuAction.rename:
      onRename();
    case ConversationMenuAction.details:
      ConversationDetailsDialog.show(
        context,
        conversationId,
        fallbackConversation: conversation,
      );
    case ConversationMenuAction.export:
      onExport();
    case ConversationMenuAction.delete:
      onDelete();
  }
}

/// Displays the context menu at a specific screen coordinate (secondary tap or long press).
Future<void> showConversationContextMenuAtPosition({
  required BuildContext context,
  required Offset globalPosition,
  required ConversationItem conversation,
  required bool isUnread,
  required VoidCallback onTogglePin,
  VoidCallback? onToggleArchive,
  VoidCallback? onToggleRead,
  required VoidCallback onRename,
  required VoidCallback onExport,
  required VoidCallback onDelete,
}) async {
  final ThemeData theme = Theme.of(context);
  final RenderBox? overlay =
      Overlay.maybeOf(context)?.context.findRenderObject() as RenderBox?;
  if (overlay == null) {
    return;
  }
  final RelativeRect position = RelativeRect.fromRect(
    Rect.fromLTWH(globalPosition.dx, globalPosition.dy, 0, 0),
    Offset.zero & overlay.size,
  );
  final ConversationMenuAction? selected =
      await showMenu<ConversationMenuAction>(
    context: context,
    position: position,
    shape: RoundedRectangleBorder(
      borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
    ),
    items: buildConversationContextMenuItems(
      theme: theme,
      conversation: conversation,
      isUnread: isUnread,
      hasArchive: onToggleArchive != null,
      hasToggleRead: onToggleRead != null,
    ),
  );
  if (selected != null && context.mounted) {
    handleConversationMenuAction(
      context: context,
      action: selected,
      conversationId: conversation.id,
      conversation: conversation,
      onTogglePin: onTogglePin,
      onToggleArchive: onToggleArchive,
      onToggleRead: onToggleRead,
      onRename: onRename,
      onExport: onExport,
      onDelete: onDelete,
    );
  }
}
