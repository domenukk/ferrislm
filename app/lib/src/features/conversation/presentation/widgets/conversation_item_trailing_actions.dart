import 'package:flutter/material.dart';

import '../../../../core/constants/conversation_rail_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../models/conversation_item.dart';
import 'conversation_item_context_menu.dart';

/// Trailing quick pin/archive action buttons and more options popup menu for [ConversationListItem].
class ConversationItemTrailingActions extends StatelessWidget {
  final ConversationItem conversation;
  final bool isCompact;
  final bool showHoverActions;
  final bool isUnread;
  final VoidCallback onTogglePin;
  final VoidCallback? onToggleArchive;
  final VoidCallback? onToggleRead;
  final VoidCallback onRename;
  final VoidCallback onExport;
  final VoidCallback onDelete;

  const ConversationItemTrailingActions({
    super.key,
    required this.conversation,
    required this.isCompact,
    this.showHoverActions = false,
    required this.isUnread,
    required this.onTogglePin,
    this.onToggleArchive,
    this.onToggleRead,
    required this.onRename,
    required this.onExport,
    required this.onDelete,
  });

  static const double _quickActionBoxSize = 20.0;
  static const double _quickActionIconSize = 13.0;

  List<Widget> _buildQuickActionButtons(
    ThemeData theme, {
    required bool isMobilePhone,
  }) {
    return <Widget>[
      if (!isMobilePhone)
        IconButton(
          key: Key(
            ConversationRailConstants.quickRenameKey(
              conversation.id,
            ),
          ),
          visualDensity: VisualDensity.compact,
          style: IconButton.styleFrom(
            tapTargetSize: MaterialTapTargetSize.shrinkWrap,
          ),
          padding: EdgeInsets.zero,
          constraints: const BoxConstraints(
            minWidth: _quickActionBoxSize,
            minHeight: _quickActionBoxSize,
          ),
          tooltip: StringConstants.renameConversation,
          icon: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.editPen,
            fallbackIcon: Icons.edit_outlined,
            size: _quickActionIconSize,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          onPressed: onRename,
        ),
      IconButton(
        key: Key(
          ConversationRailConstants.quickPinKey(
            conversation.id,
          ),
        ),
        visualDensity: VisualDensity.compact,
        style: IconButton.styleFrom(
          tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        ),
        padding: EdgeInsets.zero,
        constraints: const BoxConstraints(
          minWidth: _quickActionBoxSize,
          minHeight: _quickActionBoxSize,
        ),
        tooltip: conversation.isPinned
            ? StringConstants.unpinConversation
            : StringConstants.pinConversation,
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.pushPin,
          fallbackIcon: conversation.isPinned
              ? Icons.push_pin_rounded
              : Icons.push_pin_outlined,
          size: _quickActionIconSize,
          color: conversation.isPinned
              ? theme.colorScheme.primary
              : theme.colorScheme.onSurfaceVariant,
          isHighlighted: conversation.isPinned,
        ),
        onPressed: onTogglePin,
      ),
      if (!isMobilePhone && onToggleArchive != null)
        IconButton(
          key: Key(
            ConversationRailConstants.quickArchiveKey(
              conversation.id,
            ),
          ),
          visualDensity: VisualDensity.compact,
          style: IconButton.styleFrom(
            tapTargetSize: MaterialTapTargetSize.shrinkWrap,
          ),
          padding: EdgeInsets.zero,
          constraints: const BoxConstraints(
            minWidth: _quickActionBoxSize,
            minHeight: _quickActionBoxSize,
          ),
          tooltip: conversation.isArchived
              ? ConversationOverviewConstants.unarchiveConversation
              : ConversationOverviewConstants.archiveConversation,
          icon: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.archiveBox,
            fallbackIcon: conversation.isArchived
                ? Icons.unarchive_outlined
                : Icons.archive_outlined,
            size: _quickActionIconSize,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          onPressed: onToggleArchive,
        ),
    ];
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isDesktop =
        MediaQuery.sizeOf(context).width >= LayoutConstants.desktopBreakpoint;
    final bool renderQuickActions = isDesktop && !isCompact && showHoverActions;

    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        if (renderQuickActions)
          ..._buildQuickActionButtons(
            theme,
            isMobilePhone: false,
          ),
        PopupMenuButton<ConversationMenuAction>(
          key: Key(
            ConversationRailConstants.contextMenuButtonKey(conversation.id),
          ),
          tooltip: ConversationOverviewConstants.conversationOptionsTooltip,
          padding: EdgeInsets.zero,
          constraints: const BoxConstraints(
            minWidth: ConversationRailConstants.moreOptionsTouchSize,
            minHeight: ConversationRailConstants.moreOptionsTouchSize,
          ),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
          ),
          icon: Icon(
            Icons.more_vert,
            size: LayoutConstants.iconSizeSmall,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          onSelected: (ConversationMenuAction action) =>
              handleConversationMenuAction(
            context: context,
            action: action,
            conversationId: conversation.id,
            conversation: conversation,
            onTogglePin: onTogglePin,
            onToggleArchive: onToggleArchive,
            onToggleRead: onToggleRead,
            onRename: onRename,
            onExport: onExport,
            onDelete: onDelete,
          ),
          itemBuilder: (BuildContext context) =>
              buildConversationContextMenuItems(
            theme: theme,
            conversation: conversation,
            isUnread: isUnread,
            hasArchive: onToggleArchive != null,
            hasToggleRead: onToggleRead != null,
          ),
        ),
      ],
    );
  }
}
