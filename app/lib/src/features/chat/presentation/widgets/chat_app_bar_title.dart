import 'package:flutter/material.dart';

import '../../../../core/constants/chat_screen_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../models/chat_state.dart';
import 'chat_app_bar_actions.dart';

/// Responsive AppBar title component displaying the conversation title and live
/// streaming inference indicator pill without redundant subtitle icon clutter.
class ChatAppBarTitle extends StatelessWidget {
  const ChatAppBarTitle({
    required this.chat,
    required this.isPhone,
    required this.isTabletOrPhone,
    required this.paneWidth,
    this.onTapTitle,
    super.key,
  });

  final ChatState chat;
  final bool isPhone;
  final bool isTabletOrPhone;
  final double paneWidth;
  final VoidCallback? onTapTitle;

  static const String _renameButtonKey = 'chat_app_bar_rename_title_button';
  static const double _titleLetterSpacing = -0.2;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    final Widget titleRow = Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Flexible(
          child: Text(
            chat.conversationTitle,
            style: theme.textTheme.titleMedium?.copyWith(
              fontWeight: isPhone ? FontWeight.bold : FontWeight.w600,
              letterSpacing: _titleLetterSpacing,
            ),
            overflow: TextOverflow.ellipsis,
            maxLines: 1,
          ),
        ),
        if (chat.isStreaming) ...<Widget>[
          const SizedBox(width: LayoutConstants.spacingSmall),
          InferenceAppBarPill(
            chat: chat,
            compact: isTabletOrPhone ||
                paneWidth < ChatScreenConstants.wideToolbarBreakpoint,
          ),
        ],
      ],
    );

    if (onTapTitle == null) {
      return Semantics(header: true, child: titleRow);
    }
    return Semantics(
      button: true,
      header: true,
      label: '${chat.conversationTitle}. Tap to rename conversation',
      child: InkWell(
        key: const Key(_renameButtonKey),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        onTap: onTapTitle,
        child: Padding(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingTiny,
            vertical: LayoutConstants.spacingMicro,
          ),
          child: titleRow,
        ),
      ),
    );
  }
}
