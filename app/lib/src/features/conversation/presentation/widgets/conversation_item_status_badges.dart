import 'package:flutter/material.dart';

import '../../../../core/constants/conversation_rail_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../models/conversation_item.dart';

/// Status badges for decision requests or unread turns rendered in [ConversationListItem] title row.
class ConversationItemStatusBadges extends StatelessWidget {
  final ConversationItem conversation;

  const ConversationItemStatusBadges({
    super.key,
    required this.conversation,
  });

  Widget _buildDecisionBadge(ThemeData theme, PendingDecisionKindModel kind) {
    return Flexible(
      flex: 2,
      fit: FlexFit.loose,
      child: FittedBox(
        fit: BoxFit.scaleDown,
        child: Container(
          key: Key(ConversationRailConstants.decisionBadgeKey(conversation.id)),
          margin: const EdgeInsets.only(left: LayoutConstants.spacingTiny),
          padding: const EdgeInsets.symmetric(
            horizontal: ConversationOverviewConstants.badgeHorizontalPadding,
            vertical: ConversationOverviewConstants.badgeVerticalPadding,
          ),
          decoration: BoxDecoration(
            color: ThemeConstants.decisionBadgeBgFor(theme.brightness),
            borderRadius: BorderRadius.circular(
              ConversationOverviewConstants.badgeBorderRadius,
            ),
          ),
          child: Text(
            kind.badgeLabel,
            style: theme.textTheme.labelSmall?.copyWith(
              color: ThemeConstants.decisionBadgeFgFor(theme.brightness),
              fontWeight: FontWeight.bold,
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildUnreadBadge(ThemeData theme, int count) {
    return Flexible(
      flex: 1,
      fit: FlexFit.loose,
      child: FittedBox(
        fit: BoxFit.scaleDown,
        child: Container(
          key: Key(ConversationRailConstants.unreadBadgeKey(conversation.id)),
          margin: const EdgeInsets.only(left: LayoutConstants.spacingTiny),
          padding: const EdgeInsets.symmetric(
            horizontal: ConversationOverviewConstants.badgeHorizontalPadding,
            vertical: ConversationOverviewConstants.badgeVerticalPadding,
          ),
          decoration: BoxDecoration(
            color: theme.colorScheme.primaryContainer,
            borderRadius: BorderRadius.circular(
              ConversationOverviewConstants.badgeBorderRadius,
            ),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Container(
                width: ConversationRailConstants.unreadDotSize,
                height: ConversationRailConstants.unreadDotSize,
                decoration: BoxDecoration(
                  color: theme.colorScheme.onPrimaryContainer,
                  shape: BoxShape.circle,
                ),
              ),
              const SizedBox(width: 4),
              Text(
                ConversationRailConstants.unreadBadgeText(count),
                style: theme.textTheme.labelSmall?.copyWith(
                  color: theme.colorScheme.onPrimaryContainer,
                  fontWeight: FontWeight.bold,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final List<Widget> badges = <Widget>[];
    final ConversationLiveStateModel live = conversation.liveState;
    if (live case ConversationAwaitingDecisionState(:final kind)) {
      badges.add(_buildDecisionBadge(theme, kind));
    } else if (conversation.unreadTurnCount > 0 ||
        conversation.unreadBadge == UnreadBadgeKindModel.completedUnread ||
        conversation.unreadBadge == UnreadBadgeKindModel.failedUnread) {
      final int count =
          conversation.unreadTurnCount > 0 ? conversation.unreadTurnCount : 1;
      badges.add(_buildUnreadBadge(theme, count));
    }
    if (badges.isEmpty) {
      return const SizedBox.shrink();
    }
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: badges,
    );
  }
}
