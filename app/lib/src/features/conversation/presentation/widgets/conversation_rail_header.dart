import 'package:flutter/material.dart';

import '../../../../core/constants/conversation_rail_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/widgets/brand_icon.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';

/// Top header for the [ConversationRail], presenting the section title alongside
/// compact top-right compose (`New Chat`) and rail-collapse icon actions.
class ConversationRailHeader extends StatelessWidget {
  final VoidCallback onNewChat;
  final VoidCallback onCollapse;
  final VoidCallback onOpenChat;
  final bool effectiveCompact;
  final bool showHeaderLogo;
  final bool showCollapseButton;

  const ConversationRailHeader({
    super.key,
    required this.onNewChat,
    required this.onCollapse,
    required this.onOpenChat,
    required this.effectiveCompact,
    this.showHeaderLogo = false,
    this.showCollapseButton = true,
  });

  static const double _headerActionIconSize = 18.0;

  /// Keeps at least a 48 dp (`LayoutConstants.minTouchTargetSize`) interactive
  /// hit target across desktop and touch platforms so `VisualDefectChecker` and
  /// thumb ergonomics both pass.
  static double _headerButtonBoxSize(ThemeData _) =>
      LayoutConstants.minTouchTargetSize;

  Widget _buildNewChatIconButton(ThemeData theme) {
    final double box = _headerButtonBoxSize(theme);
    return SizedBox(
      width: box,
      height: box,
      child: IconButton(
        key: const Key(ConversationRailConstants.newChatButtonKey),
        padding: EdgeInsets.zero,
        tooltip: StringConstants.newChat,
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.newChat,
          fallbackIcon: Icons.add_comment_outlined,
          size: _headerActionIconSize,
          color: theme.colorScheme.onSurfaceVariant,
        ),
        onPressed: onNewChat,
      ),
    );
  }

  Widget _buildCollapseIconButton(ThemeData theme) {
    final double box = _headerButtonBoxSize(theme);
    return SizedBox(
      width: box,
      height: box,
      child: IconButton(
        key: const Key(ConversationRailConstants.collapseButtonKey),
        padding: EdgeInsets.zero,
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.sidebarLeft,
          fallbackIcon: Icons.chevron_left_rounded,
          size: _headerActionIconSize,
          color: theme.colorScheme.onSurfaceVariant,
        ),
        tooltip: StringConstants.collapseConvHistory,
        onPressed: onCollapse,
      ),
    );
  }

  Widget _buildCompactHeader(ThemeData theme) {
    return SizedBox(
      height: kToolbarHeight,
      child: Padding(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingSmall,
          vertical: LayoutConstants.spacingTiny,
        ),
        child: Row(
          key: const Key(ConversationRailConstants.compactHeaderRowKey),
          children: <Widget>[
            Expanded(
              child: GestureDetector(
                behavior: HitTestBehavior.opaque,
                onTap: onOpenChat,
                child: Text(
                  ConversationRailConstants.chatsHeaderTitle,
                  style: theme.textTheme.titleSmall?.copyWith(
                    fontWeight: FontWeight.bold,
                    letterSpacing: -0.2,
                  ),
                  overflow: TextOverflow.ellipsis,
                ),
              ),
            ),
            _buildNewChatIconButton(theme),
            if (showCollapseButton) ...<Widget>[
              const SizedBox(width: LayoutConstants.spacingMicro),
              _buildCollapseIconButton(theme),
            ],
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    if (effectiveCompact && !showHeaderLogo) {
      return _buildCompactHeader(theme);
    }

    return SizedBox(
      height: kToolbarHeight,
      child: Padding(
        padding: const EdgeInsets.fromLTRB(
          LayoutConstants.spacingMedium,
          LayoutConstants.spacingTiny,
          LayoutConstants.spacingSmall,
          LayoutConstants.spacingTiny,
        ),
        child: Row(
          children: <Widget>[
            if (showHeaderLogo) ...<Widget>[
              const RepaintBoundary(
                child: BrandIcon(
                  size: LayoutConstants.iconSizeLarge,
                  animateWhenIdle: false,
                ),
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Expanded(
                child: Text(
                  StringConstants.appTitle,
                  style: theme.textTheme.titleMedium?.copyWith(
                    fontWeight: FontWeight.bold,
                    letterSpacing: -0.3,
                  ),
                  overflow: TextOverflow.ellipsis,
                ),
              ),
            ] else
              Expanded(
                child: GestureDetector(
                  behavior: HitTestBehavior.opaque,
                  onTap: onOpenChat,
                  child: Text(
                    ConversationRailConstants.chatsHeaderTitle,
                    style: theme.textTheme.titleMedium?.copyWith(
                      fontWeight: FontWeight.bold,
                      letterSpacing: -0.3,
                    ),
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
              ),
            _buildNewChatIconButton(theme),
            if (showCollapseButton) ...<Widget>[
              const SizedBox(width: LayoutConstants.spacingMicro),
              _buildCollapseIconButton(theme),
            ],
          ],
        ),
      ),
    );
  }
}
