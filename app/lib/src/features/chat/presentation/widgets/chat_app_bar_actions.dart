import 'package:flutter/material.dart';

import '../../../../core/constants/chat_screen_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../../settings/presentation/tune_assistant_sheet.dart';
import '../../models/chat_state.dart';

/// Per-conversation actions exposed by the AppBar overflow menu.
enum ConversationMenuAction {
  shareTrajectory(
    label: ChatScreenConstants.menuShareTrajectory,
    glyph: OnboardingSvgGlyph.shareNodes,
    icon: Icons.share_outlined,
  ),
  backgroundTasks(
    label: ChatScreenConstants.menuBackgroundTasks,
    glyph: OnboardingSvgGlyph.clockHistory,
    icon: Icons.pending_actions_rounded,
  ),
  findInChat(
    label: ChatScreenConstants.menuFindInChat,
    glyph: OnboardingSvgGlyph.searchLens,
    icon: Icons.find_in_page_outlined,
  ),
  rename(
    label: ChatScreenConstants.menuRename,
    glyph: OnboardingSvgGlyph.editPen,
    icon: Icons.edit_outlined,
  ),
  export(
    label: ChatScreenConstants.menuExport,
    glyph: OnboardingSvgGlyph.externalOpen,
    icon: Icons.ios_share_rounded,
  ),
  exportHandoff(
    label: ChatScreenConstants.transferChatLabel,
    glyph: OnboardingSvgGlyph.transferArrows,
    icon: Icons.upload_file_outlined,
  ),
  importHandoff(
    label: ChatScreenConstants.importChatLabel,
    glyph: OnboardingSvgGlyph.download,
    icon: Icons.download_for_offline_outlined,
  ),
  delete(
    label: ChatScreenConstants.menuDelete,
    glyph: OnboardingSvgGlyph.trashBin,
    icon: Icons.delete_outline_rounded,
  );

  final String label;
  final OnboardingSvgGlyph glyph;
  final IconData icon;
  const ConversationMenuAction({
    required this.label,
    required this.glyph,
    required this.icon,
  });
}

/// Overflow popup menu for conversation-level actions.
class ConversationActionsMenu extends StatelessWidget {
  final String? conversationId;
  final ValueChanged<ConversationMenuAction> onSelected;

  const ConversationActionsMenu({
    super.key,
    required this.conversationId,
    required this.onSelected,
  });

  @override
  Widget build(BuildContext context) {
    if (conversationId == null) {
      return const SizedBox.shrink();
    }
    final Color restingColor = Theme.of(context).colorScheme.onSurfaceVariant;
    return PopupMenuButton<ConversationMenuAction>(
      key: const Key(ChatScreenConstants.chatConversationMenuKey),
      icon: OnboardingSvgIcon(
        glyph: OnboardingSvgGlyph.moreVertical,
        fallbackIcon: Icons.more_vert_rounded,
        size: LayoutConstants.iconSizeMedium,
        color: restingColor,
      ),
      tooltip: StringConstants.conversationActions,
      constraints: const BoxConstraints(
        minWidth: LayoutConstants.minTouchTargetSize,
        minHeight: LayoutConstants.minTouchTargetSize,
      ),
      onSelected: onSelected,
      itemBuilder: (BuildContext itemContext) {
        final Color itemIconColor =
            Theme.of(itemContext).colorScheme.onSurfaceVariant;
        return ConversationMenuAction.values
            .map(
              (ConversationMenuAction action) =>
                  PopupMenuItem<ConversationMenuAction>(
                value: action,
                child: Row(
                  children: <Widget>[
                    OnboardingSvgIcon(
                      glyph: action.glyph,
                      fallbackIcon: action.icon,
                      size: LayoutConstants.iconSizeSmall,
                      color: itemIconColor,
                    ),
                    const SizedBox(width: LayoutConstants.spacingSmall),
                    Text(action.label),
                  ],
                ),
              ),
            )
            .toList();
      },
    );
  }
}

/// Live inference state indicator pill in the AppBar.
class InferenceAppBarPill extends StatelessWidget {
  final ChatState chat;
  final bool compact;

  const InferenceAppBarPill({
    super.key,
    required this.chat,
    this.compact = false,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final isReasoning =
        chat.messages.isNotEmpty && chat.messages.last.reasoning.isGenerating;
    final label = isReasoning
        ? StringConstants.inferenceStageThinking
        : StringConstants.inferenceStageGenerating;

    if (compact) {
      return Tooltip(
        message: label,
        child: Container(
          width: ChatScreenConstants.indicatorDotSizeCompact,
          height: ChatScreenConstants.indicatorDotSizeCompact,
          decoration: const BoxDecoration(
            shape: BoxShape.circle,
            color: ThemeConstants.primarySeedColor,
          ),
        ),
      );
    }

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8.0, vertical: 3.0),
      decoration: BoxDecoration(
        color: ThemeConstants.primarySeedColor
            .withValues(alpha: ChatScreenConstants.inferenceIndicatorBgAlpha),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Container(
            width: ChatScreenConstants.indicatorDotSizeStandard,
            height: ChatScreenConstants.indicatorDotSizeStandard,
            decoration: const BoxDecoration(
              shape: BoxShape.circle,
              color: ThemeConstants.primarySeedColor,
            ),
          ),
          const SizedBox(width: 5.0),
          Flexible(
            child: Text(
              label,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.labelSmall?.copyWith(
                color: ThemeConstants.primarySeedColor,
                fontWeight: FontWeight.w700,
                fontSize: 10.5,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

/// Action button opening the [TuneAssistantSheet] modal.
class TuneAssistantPill extends StatelessWidget {
  static const double _compactHorizontalPad = 6.0;
  static const double _standardHorizontalPad = 8.0;
  static const double _verticalPad = 3.5;

  final bool compact;
  final bool iconOnly;

  const TuneAssistantPill({
    super.key,
    required this.compact,
    this.iconOnly = false,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final Color restingColor = theme.colorScheme.onSurfaceVariant;
    return Semantics(
      button: true,
      label: ChatScreenConstants.personaTooltip,
      excludeSemantics: true,
      onTap: () => TuneAssistantSheet.show(context),
      child: Tooltip(
        message: ChatScreenConstants.personaTooltip,
        child: Material(
          color: Colors.transparent,
          child: InkWell(
            key: const Key(
              ChatScreenConstants.chatAppbarTuneAssistantButtonKey,
            ),
            onTap: () => TuneAssistantSheet.show(context),
            borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
            child: Container(
              width: iconOnly ? LayoutConstants.toolbarPillHeight : null,
              height: iconOnly ? LayoutConstants.toolbarPillHeight : null,
              alignment: iconOnly ? Alignment.center : null,
              padding: iconOnly
                  ? EdgeInsets.zero
                  : EdgeInsets.symmetric(
                      horizontal: compact
                          ? _compactHorizontalPad
                          : _standardHorizontalPad,
                      vertical: _verticalPad,
                    ),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  OnboardingSvgIcon(
                    glyph: OnboardingSvgGlyph.personaTune,
                    fallbackIcon: Icons.tune_rounded,
                    size: LayoutConstants.iconSizeMiniStandard,
                    color: restingColor,
                  ),
                  if (!iconOnly) ...<Widget>[
                    const SizedBox(width: LayoutConstants.spacingTiny),
                    Text(
                      ChatScreenConstants.personaLabel,
                      style: theme.textTheme.labelSmall?.copyWith(
                        fontSize: LayoutConstants.fontSizeCaption,
                        fontWeight: FontWeight.w600,
                        color: restingColor,
                      ),
                    ),
                  ],
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

/// Icon-only AppBar action starting a new conversation with a 48 dp touch target.
class NewChatPill extends StatelessWidget {
  final bool compact;
  final bool iconOnly;
  final VoidCallback onStartNewChat;

  const NewChatPill({
    super.key,
    required this.compact,
    this.iconOnly = true,
    required this.onStartNewChat,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return IconButton(
      key: const Key(ChatScreenConstants.appbarNewChatButtonKey),
      tooltip: ChatScreenConstants.newChatTooltip,
      constraints: const BoxConstraints(
        minWidth: LayoutConstants.minTouchTargetSize,
        minHeight: LayoutConstants.minTouchTargetSize,
      ),
      style: IconButton.styleFrom(
        tapTargetSize: MaterialTapTargetSize.padded,
      ),
      icon: OnboardingSvgIcon(
        glyph: OnboardingSvgGlyph.newChat,
        fallbackIcon: Icons.add,
        size: LayoutConstants.iconSizeMedium,
        color: theme.colorScheme.onSurfaceVariant,
      ),
      onPressed: onStartNewChat,
    );
  }
}
