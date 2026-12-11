import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/widgets/flm_nav_icon.dart';

/// Empty state placeholder displayed in the [ConversationRail] when no conversations match
/// the active filter or when the conversation history is completely empty.
class ConversationRailEmptyState extends StatelessWidget {
  const ConversationRailEmptyState({super.key});

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            const FlmNavIcon(
              glyph: FlmNavGlyph.chats,
              fallbackIcon: Icons.chat_bubble_outline,
              isSelected: false,
              size: LayoutConstants.iconSizeLarge,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            Text(
              StringConstants.noConversations,
              textAlign: TextAlign.center,
              style: theme.textTheme.bodyMedium?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
                fontWeight: FontWeight.w500,
              ),
            ),
          ],
        ),
      ),
    );
  }
}
