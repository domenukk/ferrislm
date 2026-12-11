import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/notifications/modal_gate.dart';
import '../../../composer/models/trajectory_quote_link.dart';
import '../../../composer/presentation/widgets/attachment_dialog_helpers.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';

/// Renders a `trajectory://` Markdown link as a stylized interactive badge/chip.
///
/// Preserves full copy-and-paste fidelity: clicking the chip opens an inspection
/// dialog where the user can copy either the canonical `[“...”](trajectory://...)`
/// Markdown link or the raw quoted text, and when rendered in the composer tray
/// allows one-click removal via [onDelete].
class TrajectoryLinkChip extends StatelessWidget {
  final TrajectoryQuoteLink link;
  final VoidCallback? onDelete;
  final bool isOnPrimaryBubble;

  static const double _chipHorizontalPadding = LayoutConstants.spacingSmall;
  static const double _chipVerticalPadding = LayoutConstants.badgeActionGap;
  static const double _iconSize = LayoutConstants.iconSizeMini;
  static const double _elementSpacing = LayoutConstants.spacingFine - 1.0;
  static const double _dialogMaxWidth = 460.0;
  static const double _defaultBgAlpha = 0.14;
  static const double _defaultBadgeBgAlpha = 0.18;
  static const double _darkPrimaryBgAlpha = 0.28;
  static const double _darkPrimaryBadgeBgAlpha = 0.16;
  static const double _lightPrimaryBgAlpha = 0.11;
  static const double _lightPrimaryBadgeBgAlpha = 0.14;

  const TrajectoryLinkChip({
    super.key,
    required this.link,
    this.onDelete,
    this.isOnPrimaryBubble = false,
  });

  void _showQuoteDetailsDialog(BuildContext context) {
    final theme = Theme.of(context);
    bool completed = false;
    ModalGate.show<void>(
      context: context,
      builder: (dialogContext) {
        return ModalGateDisposeGuard(
          isCompleted: () => completed,
          child: AlertDialog(
            title: Row(
              children: <Widget>[
                const Icon(
                  Icons.format_quote_rounded,
                  size: LayoutConstants.iconSizeMedium,
                  color: ThemeConstants.primarySeedColor,
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Expanded(
                  child: Text(
                    '${ToolActionConstants.trajectoryQuotePrefix}${link.provenanceLabel}',
                    style: theme.textTheme.titleSmall?.copyWith(
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                ),
              ],
            ),
            content: _buildQuoteDialogContent(theme),
            actions: <Widget>[
              TextButton.icon(
                key: const Key('trajectory_link_copy_text_btn'),
                onPressed: () {
                  Clipboard.setData(ClipboardData(text: link.fullText));
                  Navigator.of(dialogContext).pop();
                },
                icon: const Icon(
                  Icons.notes_rounded,
                  size: LayoutConstants.iconSizeSmall,
                ),
                label: const Text(ToolActionConstants.copyTextAction),
              ),
              FilledButton.tonalIcon(
                key: const Key('trajectory_link_copy_markdown_btn'),
                onPressed: () {
                  Clipboard.setData(ClipboardData(text: link.rawMarkdown));
                  Navigator.of(dialogContext).pop();
                },
                icon: const Icon(
                  Icons.link_rounded,
                  size: LayoutConstants.iconSizeSmall,
                ),
                label: const Text(ToolActionConstants.copyMarkdownLinkAction),
              ),
            ],
          ),
        );
      },
    ).whenComplete(() {
      completed = true;
    });
  }

  Widget _buildQuoteDialogContent(ThemeData theme) {
    return ConstrainedBox(
      constraints: const BoxConstraints(maxWidth: _dialogMaxWidth),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Container(
            width: double.infinity,
            padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
            decoration: BoxDecoration(
              color: theme.colorScheme.surfaceContainerHighest
                  .withValues(alpha: 0.55),
              borderRadius: BorderRadius.circular(
                LayoutConstants.radiusMedium,
              ),
            ),
            child: SelectableText(
              link.fullText,
              style: theme.textTheme.bodyMedium?.copyWith(
                fontStyle: FontStyle.italic,
                height: 1.45,
              ),
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          Text(
            ToolActionConstants.markdownLinkHeader,
            style: theme.textTheme.labelSmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
              fontWeight: FontWeight.w600,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingTiny),
          SelectableText(
            link.rawMarkdown,
            style: theme.textTheme.labelSmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: LayoutConstants.fontSizeMonospaceSmall,
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final bool isDark = theme.brightness == Brightness.dark;
    final (
      Color chipBg,
      Color badgeBg,
      Color accentFg,
      Color labelFg
    ) = isOnPrimaryBubble
        ? (isDark
            ? (
                Colors.black.withValues(alpha: _darkPrimaryBgAlpha),
                Colors.white.withValues(alpha: _darkPrimaryBadgeBgAlpha),
                ThemeConstants.darkOnPrimaryBubble,
                ThemeConstants.darkOnPrimaryBubble,
              )
            : (
                theme.colorScheme.onPrimaryContainer.withValues(
                  alpha: _lightPrimaryBgAlpha,
                ),
                theme.colorScheme.onPrimaryContainer.withValues(
                  alpha: _lightPrimaryBadgeBgAlpha,
                ),
                theme.colorScheme.onPrimaryContainer,
                theme.colorScheme.onPrimaryContainer,
              ))
        : (
            ThemeConstants.primarySeedColor.withValues(alpha: _defaultBgAlpha),
            ThemeConstants.primarySeedColor
                .withValues(alpha: _defaultBadgeBgAlpha),
            isDark
                ? ThemeConstants.rustSecondaryPeach
                : ThemeConstants.primarySeedColor,
            theme.colorScheme.onSurface,
          );
    return Tooltip(
      message: '${link.provenanceLabel}: ${link.fullText}',
      child: Material(
        color: Colors.transparent,
        child: InkWell(
          key: Key('trajectory_link_chip_${link.messageId}'),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          onTap: () => _showQuoteDetailsDialog(context),
          child: Container(
            padding: const EdgeInsets.symmetric(
              horizontal: _chipHorizontalPadding,
              vertical: _chipVerticalPadding,
            ),
            decoration: BoxDecoration(
              color: chipBg,
              borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.linkChain,
                  fallbackIcon: Icons.format_quote_rounded,
                  size: _iconSize,
                  color: accentFg,
                ),
                const SizedBox(width: LayoutConstants.spacingTiny),
                Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: LayoutConstants.spacingFine - 1.0,
                    vertical: 1.0,
                  ),
                  decoration: BoxDecoration(
                    color: badgeBg,
                    borderRadius: BorderRadius.circular(
                      LayoutConstants.radiusSmall,
                    ),
                  ),
                  child: Text(
                    link.provenanceLabel,
                    style: theme.textTheme.labelSmall?.copyWith(
                      fontSize: LayoutConstants.fontSizeMicro,
                      fontWeight: FontWeight.w700,
                      color: accentFg,
                    ),
                  ),
                ),
                const SizedBox(width: _elementSpacing),
                Flexible(
                  child: ConstrainedBox(
                    constraints: const BoxConstraints(maxWidth: 140.0),
                    child: Text(
                      link.displayLabel,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.labelSmall?.copyWith(
                        fontSize: LayoutConstants.fontSizeBadgeAction,
                        fontWeight: FontWeight.w600,
                        color: labelFg,
                      ),
                    ),
                  ),
                ),
                if (onDelete != null) ...<Widget>[
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  Semantics(
                    button: true,
                    label: 'Remove reference',
                    excludeSemantics: true,
                    child: Tooltip(
                      message: 'Remove reference',
                      child: InkWell(
                        key: Key('remove_trajectory_link_${link.messageId}'),
                        borderRadius: BorderRadius.circular(
                          LayoutConstants.radiusPill,
                        ),
                        onTap: onDelete,
                        child: Padding(
                          padding: const EdgeInsets.symmetric(
                            horizontal: 4.0,
                            vertical: 2.0,
                          ),
                          child: Icon(
                            Icons.close_rounded,
                            size: _iconSize,
                            color: isOnPrimaryBubble
                                ? labelFg
                                : theme.colorScheme.onSurfaceVariant,
                          ),
                        ),
                      ),
                    ),
                  ),
                ],
              ],
            ),
          ),
        ),
      ),
    );
  }
}
