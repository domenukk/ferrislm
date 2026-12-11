import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/message_bubble_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../model/providers/model_manager_provider.dart';
import '../../models/chat_message.dart';
import '../../models/message_model_binding.dart';
import '../markdown_fullscreen_modal.dart';
import 'message_model_badge.dart';
import 'message_turn_metadata_dialog.dart';

/// Collapsible assistant header bar with model badge, turn metadata trigger, and fullscreen expand trigger (`L102.G.1`, `L165.B.2`).
///
/// Takes zero vertical space when [showMetadata] is `false`; the interactive
/// Ferris companion perches directly on the latest assistant bubble ledge.
class MessageBubbleAssistantHeader extends ConsumerWidget {
  final ChatMessage message;
  final int? turnNumber;
  final bool isLatestAssistant;
  final bool isMobile;
  final String displayContent;
  final bool showMetadata;
  final VoidCallback onToggleActions;

  const MessageBubbleAssistantHeader({
    super.key,
    required this.message,
    this.turnNumber,
    required this.isLatestAssistant,
    required this.isMobile,
    required this.displayContent,
    this.showMetadata = true,
    required this.onToggleActions,
  });

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    return AnimatedSize(
      duration: ThemeConstants.animationFast,
      curve: Curves.easeOutCubic,
      alignment: Alignment.topLeft,
      child: showMetadata
          ? _buildExpandedHeader(context, ref)
          : const SizedBox.shrink(),
    );
  }

  Widget _buildExpandedHeader(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final MessageModelBinding effectiveBinding =
        message.effectiveModelBinding ??
            MessageModelBinding(
              modelId: ref.watch(
                    modelManagerProvider.select(
                      (s) => s.activeModelOrNull?.id,
                    ),
                  ) ??
                  MessageBubbleConstants.defaultModelId,
              backend: MessageBubbleConstants.defaultBackend,
              reason: MessageBubbleConstants.defaultReason,
              resolvedAtMs: message.createdAt.millisecondsSinceEpoch,
            );

    return Padding(
      padding: const EdgeInsets.only(
        bottom: MessageBubbleConstants.assistantHeaderBottomPadding,
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.center,
        children: <Widget>[
          Expanded(
            child: Align(
              alignment: Alignment.centerLeft,
              child: InkWell(
                key: Key('bubble_model_badge_info_${message.id}'),
                borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
                onTap: () => MessageTurnMetadataDialog.show(
                  context,
                  message: message,
                ),
                child: MessageModelBadge(binding: effectiveBinding),
              ),
            ),
          ),
          Tooltip(
            message: 'Turn details',
            child: Semantics(
              button: true,
              label: 'Turn details',
              child: InkWell(
                key: Key('bubble_turn_metadata_btn_${message.id}'),
                borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
                onTap: () => MessageTurnMetadataDialog.show(
                  context,
                  message: message,
                ),
                child: Padding(
                  padding: const EdgeInsets.symmetric(
                    horizontal: LayoutConstants.spacingTiny,
                    vertical: LayoutConstants.spacingMicro,
                  ),
                  child: Icon(
                    Icons.info_outline_rounded,
                    size: LayoutConstants.iconSizeMini,
                    color: theme.colorScheme.onSurfaceVariant.withValues(
                      alpha: MessageBubbleConstants.expandActionAlpha,
                    ),
                  ),
                ),
              ),
            ),
          ),
          if (displayContent.trim().isNotEmpty) ...<Widget>[
            const SizedBox(width: LayoutConstants.spacingTiny),
            _buildExpandFullscreenButton(context, theme),
          ],
        ],
      ),
    );
  }

  Widget _buildExpandFullscreenButton(BuildContext context, ThemeData theme) {
    return Tooltip(
      message: StudioAndAttachmentStrings.expandMessage,
      child: InkWell(
        key: Key(
          MessageBubbleConstants.bubbleFullscreenBtnKey(message.id),
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        onTap: () => MarkdownFullscreenModal.show(
          context,
          markdown: displayContent,
          title: StudioAndAttachmentStrings.assistantResponseTitle,
          turnNumber: turnNumber,
        ),
        child: Padding(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingTiny,
            vertical: LayoutConstants.spacingMicro,
          ),
          child: Icon(
            Icons.fullscreen_rounded,
            size: LayoutConstants.iconSizeMini,
            color: theme.colorScheme.onSurfaceVariant.withValues(
              alpha: MessageBubbleConstants.expandActionAlpha,
            ),
          ),
        ),
      ),
    );
  }
}
