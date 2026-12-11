import 'package:flutter/material.dart';

import '../../../core/constants/theme_constants.dart';
import '../../composer/models/attachment_item.dart';
import '../../composer/presentation/attachment_preview_dialog.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../models/wire_attachment.dart';

/// Multimodal chip widget rendering an attached file with compact icon, shrunk ellipsis label,
/// token cost badge (`~256 tok`), and remove button (`L93.C.1`), matching `UnifiedContextPill`.
class AttachmentChip extends StatelessWidget {
  static const double _thumbnailIconSize = 12.0;
  static const double _removeIconSize = 13.0;
  static const double _darkPrimaryBgAlpha = 0.28;
  static const double _darkPrimaryThumbBgAlpha = 0.16;
  static const double _darkPrimaryTokenBgAlpha = 0.14;
  static const double _lightPrimaryBgAlpha = 0.11;
  static const double _lightPrimaryThumbBgAlpha = 0.14;
  static const double _lightPrimaryTokenBgAlpha = 0.12;

  final WireAttachment attachment;
  final bool isOnPrimaryBubble;
  final VoidCallback? onRemove;
  final VoidCallback? onTap;

  const AttachmentChip({
    super.key,
    required this.attachment,
    this.isOnPrimaryBubble = false,
    this.onRemove,
    this.onTap,
  });

  factory AttachmentChip.fromAttachmentItem({
    Key? key,
    required AttachmentItem item,
    bool isOnPrimaryBubble = false,
    VoidCallback? onRemove,
    VoidCallback? onTap,
  }) {
    return AttachmentChip(
      key: key,
      attachment: WireAttachment.fromAttachmentItem(item),
      isOnPrimaryBubble: isOnPrimaryBubble,
      onRemove: onRemove,
      onTap: onTap,
    );
  }

  static OnboardingSvgGlyph _glyphForKind(WireAttachmentKind kind) =>
      switch (kind) {
        WireAttachmentKind.image => OnboardingSvgGlyph.photoFrame,
        WireAttachmentKind.audio => OnboardingSvgGlyph.audioWave,
        WireAttachmentKind.video => OnboardingSvgGlyph.videoSlate,
        WireAttachmentKind.document => OnboardingSvgGlyph.fileNote,
      };

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isDark = theme.brightness == Brightness.dark;
    final (
      Color chipBg,
      Color thumbBg,
      Color thumbFg,
      Color labelFg,
      Color tokenBg,
      Color tokenFg
    ) = isOnPrimaryBubble
        ? (isDark
            ? (
                Colors.black.withValues(alpha: _darkPrimaryBgAlpha),
                Colors.white.withValues(alpha: _darkPrimaryThumbBgAlpha),
                ThemeConstants.darkOnPrimaryBubble,
                ThemeConstants.darkOnPrimaryBubble,
                Colors.white.withValues(alpha: _darkPrimaryTokenBgAlpha),
                ThemeConstants.darkOnPrimaryBubble,
              )
            : (
                theme.colorScheme.onPrimaryContainer.withValues(
                  alpha: _lightPrimaryBgAlpha,
                ),
                theme.colorScheme.onPrimaryContainer.withValues(
                  alpha: _lightPrimaryThumbBgAlpha,
                ),
                theme.colorScheme.onPrimaryContainer,
                theme.colorScheme.onPrimaryContainer,
                theme.colorScheme.onPrimaryContainer.withValues(
                  alpha: _lightPrimaryTokenBgAlpha,
                ),
                theme.colorScheme.onPrimaryContainer,
              ))
        : (
            theme.colorScheme.surfaceContainerHighest,
            theme.colorScheme.primaryContainer,
            theme.colorScheme.onPrimaryContainer,
            theme.colorScheme.onSurface,
            theme.colorScheme.secondaryContainer,
            theme.colorScheme.onSecondaryContainer,
          );
    return Material(
      color: Colors.transparent,
      child: InkWell(
        borderRadius: BorderRadius.circular(999),
        onTap: onTap ??
            () => AttachmentPreviewDialog.show(
                  context,
                  AttachmentItem(
                    id: attachment.hash,
                    name: attachment.name,
                    mimeType: attachment.mimeType,
                    sizeBytes: attachment.sizeBytes,
                    contentHash: attachment.hash,
                  ),
                ),
        child: Container(
          key: Key('attachment_tray_chip_${attachment.name}'),
          padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
          decoration: BoxDecoration(
            color: chipBg,
            borderRadius: BorderRadius.circular(999),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Container(
                key: Key('attachment_thumbnail_${attachment.name}'),
                width: 18,
                height: 18,
                alignment: Alignment.center,
                decoration: BoxDecoration(
                  color: thumbBg,
                  borderRadius: BorderRadius.circular(999),
                ),
                child: OnboardingSvgIcon(
                  glyph: _glyphForKind(attachment.kind),
                  fallbackIcon: attachment.thumbnailIcon,
                  size: _thumbnailIconSize,
                  color: thumbFg,
                ),
              ),
              const SizedBox(width: 5),
              ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 140),
                child: Text(
                  attachment.name,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.labelSmall?.copyWith(
                    fontSize: 11.0,
                    fontWeight: FontWeight.w600,
                    color: labelFg,
                  ),
                ),
              ),
              const SizedBox(width: 5),
              Container(
                key: Key('attachment_token_badge_${attachment.name}'),
                padding: const EdgeInsets.symmetric(horizontal: 5, vertical: 1),
                decoration: BoxDecoration(
                  color: tokenBg,
                  borderRadius: BorderRadius.circular(4),
                ),
                child: Text(
                  attachment.tokenCostBadge,
                  style: theme.textTheme.labelSmall?.copyWith(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontSize: 10.0,
                    fontWeight: FontWeight.w700,
                    color: tokenFg,
                  ),
                ),
              ),
              if (onRemove != null) ...<Widget>[
                const SizedBox(width: 4),
                InkWell(
                  key: Key('attachment_remove_${attachment.name}'),
                  borderRadius: BorderRadius.circular(999),
                  onTap: onRemove,
                  child: Icon(
                    Icons.close_rounded,
                    size: _removeIconSize,
                    color: isOnPrimaryBubble
                        ? labelFg
                        : theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}

typedef AttachmentTrayChip = AttachmentChip;
