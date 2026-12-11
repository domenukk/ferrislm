import 'package:flutter/material.dart';

import '../../../core/constants/conversation_rail_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../composer/models/line_review_comment.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../models/conversation_item.dart';
import 'widgets/conversation_item_context_menu.dart';
import 'widgets/conversation_item_leading_indicator.dart';
import 'widgets/conversation_item_status_badges.dart';
import 'widgets/conversation_item_trailing_actions.dart';

export 'widgets/conversation_item_context_menu.dart';
export 'widgets/conversation_item_leading_indicator.dart';
export 'widgets/conversation_item_status_badges.dart';
export 'widgets/conversation_item_trailing_actions.dart';

/// List tile representing a conversation in the navigation rail with live spinner,
/// decision badges (`[❓ Question]`, `[🛡 Approval]`), unread turn badge (`● N`),
/// 1-click quick archive/pin actions, and a rich icon-annotated context menu (`L95.E.1`, `L116`).
class ConversationListItem extends StatefulWidget {
  final ConversationItem conversation;
  final bool isSelected;
  final VoidCallback onSelect;
  final VoidCallback onTogglePin;
  final VoidCallback? onToggleArchive;
  final VoidCallback? onToggleRead;
  final VoidCallback onRename;
  final VoidCallback onExport;
  final VoidCallback onDelete;
  final bool? isCompact;

  const ConversationListItem({
    super.key,
    required this.conversation,
    required this.isSelected,
    required this.onSelect,
    required this.onTogglePin,
    this.onToggleArchive,
    this.onToggleRead,
    required this.onRename,
    required this.onExport,
    required this.onDelete,
    this.isCompact,
  });

  @override
  State<ConversationListItem> createState() => _ConversationListItemState();
}

class _ConversationListItemState extends State<ConversationListItem> {
  bool _isHovered = false;

  ConversationItem get conversation => widget.conversation;
  bool get isSelected => widget.isSelected;
  VoidCallback get onSelect => widget.onSelect;
  VoidCallback get onTogglePin => widget.onTogglePin;
  VoidCallback? get onToggleArchive => widget.onToggleArchive;
  VoidCallback? get onToggleRead => widget.onToggleRead;
  VoidCallback get onRename => widget.onRename;
  VoidCallback get onExport => widget.onExport;
  VoidCallback get onDelete => widget.onDelete;
  bool? get isCompact => widget.isCompact;

  bool get _isUnread =>
      conversation.unreadTurnCount > 0 ||
      conversation.unreadBadge == UnreadBadgeKindModel.completedUnread ||
      conversation.unreadBadge == UnreadBadgeKindModel.failedUnread;

  String _resolveLastMessagePreviewText() {
    final String? preview = conversation.lastMessagePreview;
    if (preview != null && preview.trim().isNotEmpty) {
      final String cleaned =
          LineReviewComment.stripPromptEnvelopesForTitle(preview)
              .replaceAll(
                RegExp(
                    r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x9F\uE000-\uF8FF\uFFFD]'),
                '',
              )
              .replaceAll(RegExp(r'(\*\*|__|`)'), '')
              .replaceAll(RegExp(r'^\s*#{1,6}\s+', multiLine: true), '')
              .replaceAll(RegExp(r'\s+'), ' ')
              .trim();
      if (cleaned.isNotEmpty) {
        return cleaned;
      }
      return preview.trim();
    }
    return conversation.messageCount == 1
        ? ConversationRailConstants.singleMessageCountLabel
        : ConversationRailConstants.messagesCountLabel(
            conversation.messageCount,
          );
  }

  Widget _buildSubtitle(ThemeData theme, {required bool hasDecision}) {
    final String? liveSubtitle = conversation.effectiveLiveStatusSubtitle;
    final String previewText = _resolveLastMessagePreviewText();
    final String fullAgoText = conversation.formatRelativeTimeAgo();
    final String compactAgoText = conversation.formatCompactActivityAge();
    final Color agoColor =
        theme.colorScheme.onSurfaceVariant.withValues(alpha: 0.8);
    final bool isFailed = conversation.liveState is ConversationFailedState;

    final Widget lastMessageRow = Row(
      children: <Widget>[
        Expanded(
          child: Text(
            previewText,
            key: Key(
              ConversationRailConstants.lastMessagePreviewKey(conversation.id),
            ),
            maxLines: 1,
            softWrap: false,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.labelSmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
              fontWeight: _isUnread ? FontWeight.w600 : FontWeight.normal,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingTiny),
        Tooltip(
          message: fullAgoText,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.clockHistory,
                size: 10.5,
                color: agoColor,
              ),
              const SizedBox(width: 2.5),
              Text(
                compactAgoText,
                key: Key(
                  ConversationRailConstants.lastActivityAgoKey(conversation.id),
                ),
                maxLines: 1,
                softWrap: false,
                style: theme.textTheme.labelSmall?.copyWith(
                  fontSize: ConversationRailConstants.subtitleAgoFontSize,
                  color: agoColor,
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
            ],
          ),
        ),
      ],
    );

    if (liveSubtitle == null || liveSubtitle.isEmpty) {
      return lastMessageRow;
    }

    final Color liveColor = hasDecision
        ? ThemeConstants.decisionAccentFor(theme.brightness)
        : (isFailed ? theme.colorScheme.error : theme.colorScheme.primary);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Row(
          children: <Widget>[
            Container(
              width: ConversationRailConstants.liveStatusDotSize,
              height: ConversationRailConstants.liveStatusDotSize,
              decoration: BoxDecoration(
                color: liveColor,
                shape: BoxShape.circle,
              ),
            ),
            const SizedBox(width: LayoutConstants.spacingTiny),
            Expanded(
              child: Text(
                liveSubtitle,
                key: Key(
                  ConversationRailConstants.liveStatusBadgeKey(conversation.id),
                ),
                maxLines: 1,
                softWrap: false,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.labelSmall?.copyWith(
                  fontSize: ConversationRailConstants.liveStatusFontSize,
                  color: liveColor,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
          ],
        ),
        lastMessageRow,
      ],
    );
  }

  void _showContextMenu(BuildContext context, Offset globalPosition) {
    showConversationContextMenuAtPosition(
      context: context,
      globalPosition: globalPosition,
      conversation: conversation,
      isUnread: _isUnread,
      onTogglePin: onTogglePin,
      onToggleArchive: onToggleArchive,
      onToggleRead: onToggleRead,
      onRename: onRename,
      onExport: onExport,
      onDelete: onDelete,
    );
  }

  Widget _buildListTile(
    ThemeData theme, {
    required bool hasDecision,
    required bool effectiveIsCompact,
  }) {
    final bool hasLeading =
        ConversationItemLeadingIndicator.hasVisibleIndicator(conversation);
    final bool showInlinePinBadge = conversation.isPinned &&
        conversation.liveState is! ConversationIdleState;
    return ListTile(
      isThreeLine: true,
      dense: true,
      visualDensity: VisualDensity.compact,
      contentPadding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
      ),
      horizontalTitleGap: LayoutConstants.spacingSmall,
      minLeadingWidth: LayoutConstants.iconSizeSmall,
      selected: isSelected,
      leading: hasLeading
          ? ConversationItemLeadingIndicator(conversation: conversation)
          : null,
      title: Row(
        children: <Widget>[
          if (showInlinePinBadge) ...<Widget>[
            OnboardingSvgIcon(
              key: Key(
                ConversationRailConstants.pinnedIconKey(conversation.id),
              ),
              glyph: OnboardingSvgGlyph.pushPin,
              fallbackIcon: Icons.push_pin_rounded,
              size: 11.5,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            const SizedBox(width: LayoutConstants.spacingMicro),
          ],
          Expanded(
            child: Text(
              conversation.title,
              maxLines: 2,
              softWrap: true,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.bodyMedium?.copyWith(
                fontSize: ConversationRailConstants.itemTitleFontSize,
                height: ConversationRailConstants.itemTitleLineHeight,
                fontWeight: (isSelected ||
                        conversation.unreadTurnCount > 0 ||
                        hasDecision ||
                        conversation.isPinned)
                    ? FontWeight.bold
                    : FontWeight.normal,
              ),
            ),
          ),
          ConversationItemStatusBadges(conversation: conversation),
        ],
      ),
      subtitle: _buildSubtitle(theme, hasDecision: hasDecision),
      trailing: ConversationItemTrailingActions(
        conversation: conversation,
        isCompact: effectiveIsCompact,
        showHoverActions: _isHovered,
        isUnread: _isUnread,
        onTogglePin: onTogglePin,
        onToggleArchive: onToggleArchive,
        onToggleRead: onToggleRead,
        onRename: onRename,
        onExport: onExport,
        onDelete: onDelete,
      ),
      onTap: onSelect,
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool hasDecision = conversation.liveState.isAwaitingDecision;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool effectiveIsCompact = isCompact ??
            (constraints.maxWidth < LayoutConstants.bannerStackBreakpoint ||
                MediaQuery.sizeOf(context).width <
                    LayoutConstants.phoneBreakpoint);

        return MouseRegion(
          onEnter: (_) {
            if (!_isHovered) setState(() => _isHovered = true);
          },
          onExit: (_) {
            if (_isHovered) setState(() => _isHovered = false);
          },
          child: GestureDetector(
            onSecondaryTapDown: (TapDownDetails details) =>
                _showContextMenu(context, details.globalPosition),
            onLongPressStart: (LongPressStartDetails details) =>
                _showContextMenu(context, details.globalPosition),
            child: Container(
              key: Key(ConversationRailConstants.itemKey(conversation.id)),
              margin: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingSmall,
                vertical: LayoutConstants.spacingMicro,
              ),
              child: Material(
                color: isSelected
                    ? theme.colorScheme.secondaryContainer
                    : (hasDecision
                        ? ThemeConstants.decisionTileTintFor(theme.brightness)
                        : Colors.transparent),
                borderRadius:
                    BorderRadius.circular(LayoutConstants.radiusMedium),
                clipBehavior: Clip.antiAlias,
                child: _buildListTile(
                  theme,
                  hasDecision: hasDecision,
                  effectiveIsCompact: effectiveIsCompact,
                ),
              ),
            ),
          ),
        );
      },
    );
  }
}
