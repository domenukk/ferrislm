import 'dart:typed_data';

import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/message_bubble_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/services/attachment_store_service.dart';
import '../../../composer/models/attachment_item.dart';
import '../../../composer/models/line_review_comment.dart';
import '../../../composer/models/slash_command.dart';
import '../../../composer/presentation/attachment_preview_dialog.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../../reasoning/models/reasoning_state.dart';
import '../../models/chat_message.dart';

export '../../../../core/constants/message_bubble_constants.dart';

final RegExp _flmArtifactEnvelopeRegex = RegExp(
  r'<flm-artifact[\s\S]*?</flm-artifact>',
  multiLine: true,
);

final Expando<(String, ReasoningState)> _assistantDisplayAndReasoningMemo =
    Expando<(String, ReasoningState)>(
  'ChatMessage.extractAssistantDisplayAndReasoning',
);

/// Clean raw artifact tags from message content.
String cleanMessageContent(String raw) {
  if (!raw.contains('<flm')) {
    return raw.trim();
  }
  return raw.replaceAll(_flmArtifactEnvelopeRegex, '').trim();
}

/// Strip speech-to-text system envelope and normalize user prompt references.
String stripSttSystemTagForDisplay(String raw) {
  return LineReviewComment.stripPromptBlock(raw)
      .replaceAll(
        RegExp(
          r'<SYSTEM>\s*The following text is from speech to text[\s\S]*?</SYSTEM>\s*',
          caseSensitive: false,
        ),
        '',
      )
      .replaceAllMapped(
        RegExp(r'@turn:(\d+)'),
        (Match m) => '${MessageBubbleConstants.turnPrefix}${m.group(1)}',
      )
      .replaceAllMapped(
        RegExp(r'@tool:([A-Za-z0-9_\-]+)'),
        (Match m) =>
            '${MessageBubbleConstants.toolPrefix}${m.group(1)}${MessageBubbleConstants.backtick}',
      )
      .trim();
}

/// Detects whether raw message content originated from an STT system envelope.
bool hasSttSystemTag(String raw) {
  return raw.toLowerCase().contains(MessageBubbleConstants.sttMarker);
}

/// Extracts any persisted ChatML (`<|im_start|>assistant\n`) or Bailing
/// (`<role>ASSISTANT</role>\n`) header and implicit reasoning into a
/// [ReasoningState] so historical turns render chain-of-thought inside
/// [ReasoningCard] instead of a raw assistant bubble.
(String, ReasoningState) extractAssistantDisplayAndReasoning(
  ChatMessage message,
) {
  final (String, ReasoningState)? cached =
      _assistantDisplayAndReasoningMemo[message];
  if (cached != null) {
    return cached;
  }
  String raw = cleanMessageContent(message.content);
  String extractedReasoning = message.reasoning.text;

  for (final String marker in <String>[
    StudioAndAttachmentStrings.chatmlImEnd,
    StudioAndAttachmentStrings.bailingRoleBlockEnd,
  ]) {
    raw = raw.replaceAll(marker, '');
  }

  for (final String header in <String>[
    StudioAndAttachmentStrings.chatmlAssistantStartNl,
    StudioAndAttachmentStrings.chatmlAssistantStart,
    StudioAndAttachmentStrings.bailingAssistantStartNl,
  ]) {
    if (raw.startsWith(header)) {
      final String afterHeader = raw.substring(header.length).trimLeft();
      final int thinkCloseIdx = afterHeader.indexOf(
        StudioAndAttachmentStrings.thinkEndTag,
      );
      if (thinkCloseIdx >= 0) {
        final String thoughtPart =
            afterHeader.substring(0, thinkCloseIdx).trim();
        if (thoughtPart.isNotEmpty) {
          extractedReasoning = extractedReasoning.isEmpty
              ? thoughtPart
              : '$extractedReasoning\n$thoughtPart';
        }
        raw = afterHeader
            .substring(
                thinkCloseIdx + StudioAndAttachmentStrings.thinkEndTag.length)
            .trim();
      } else {
        if (afterHeader.isNotEmpty) {
          extractedReasoning = extractedReasoning.isEmpty
              ? afterHeader
              : '$extractedReasoning\n$afterHeader';
        }
        raw = '';
      }
      break;
    }
  }

  final ReasoningState resolvedReasoning = extractedReasoning.isNotEmpty
      ? message.reasoning.copyWith(text: extractedReasoning)
      : message.reasoning;
  final (String, ReasoningState) result = (raw.trim(), resolvedReasoning);
  _assistantDisplayAndReasoningMemo[message] = result;
  return result;
}

/// Provenance badge rendered when a user turn originates from speech-to-text.
class SttProvenanceBadge extends StatelessWidget {
  static const double _darkPrimaryBgAlpha = 0.28;
  static const double _lightPrimaryBgAlpha = 0.11;

  final bool isOnPrimaryBubble;

  const SttProvenanceBadge({super.key, this.isOnPrimaryBubble = false});

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final bool isDark = theme.brightness == Brightness.dark;
    final (Color bg, Color fg) = isOnPrimaryBubble
        ? (isDark
            ? (
                Colors.black.withValues(alpha: _darkPrimaryBgAlpha),
                ThemeConstants.darkOnPrimaryBubble,
              )
            : (
                theme.colorScheme.onPrimaryContainer.withValues(
                  alpha: _lightPrimaryBgAlpha,
                ),
                theme.colorScheme.onPrimaryContainer,
              ))
        : (
            ThemeConstants.primarySeedColor.withValues(
              alpha: MessageBubbleConstants.sttBackgroundAlpha,
            ),
            ThemeConstants.primarySeedColor,
          );

    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: MessageBubbleConstants.sttBadgeHorizontalPadding,
        vertical: MessageBubbleConstants.sttBadgeVerticalPadding,
      ),
      decoration: BoxDecoration(
        color: bg,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.microphone,
            fallbackIcon: Icons.mic_rounded,
            size: MessageBubbleConstants.sttIconSize,
            color: fg,
          ),
          const SizedBox(width: LayoutConstants.spacingTiny),
          Text(
            MessageBubbleConstants.sttBadgeLabel,
            style: theme.textTheme.labelSmall?.copyWith(
              fontSize: MessageBubbleConstants.sttBadgeFontSize,
              fontWeight: FontWeight.w600,
              color: fg,
            ),
          ),
        ],
      ),
    );
  }
}

/// Highlighted badge card rendered above user turns executing a slash command.
class MessageSlashCommandBadge extends StatelessWidget {
  static const double _darkPrimaryBgAlpha = 0.28;
  static const double _darkPrimaryCategoryBgAlpha = 0.16;
  static const double _lightPrimaryBgAlpha = 0.11;
  static const double _lightPrimaryCategoryBgAlpha = 0.14;

  final SlashCommand command;
  final String arguments;
  final bool isOnPrimaryBubble;

  const MessageSlashCommandBadge({
    super.key,
    required this.command,
    required this.arguments,
    this.isOnPrimaryBubble = false,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final bool isDark = theme.brightness == Brightness.dark;
    final (
      Color badgeBg,
      Color iconFg,
      Color textFg,
      Color categoryBg,
      Color categoryFg
    ) = isOnPrimaryBubble
        ? (isDark
            ? (
                Colors.black.withValues(alpha: _darkPrimaryBgAlpha),
                ThemeConstants.darkOnPrimaryBubble,
                ThemeConstants.darkOnPrimaryBubble,
                Colors.white.withValues(alpha: _darkPrimaryCategoryBgAlpha),
                ThemeConstants.darkOnPrimaryBubble,
              )
            : (
                theme.colorScheme.onPrimaryContainer.withValues(
                  alpha: _lightPrimaryBgAlpha,
                ),
                theme.colorScheme.onPrimaryContainer,
                theme.colorScheme.onPrimaryContainer,
                theme.colorScheme.onPrimaryContainer.withValues(
                  alpha: _lightPrimaryCategoryBgAlpha,
                ),
                theme.colorScheme.onPrimaryContainer,
              ))
        : (
            theme.colorScheme.surfaceContainerHighest.withValues(
              alpha: MessageBubbleConstants.slashSurfaceAlpha,
            ),
            ThemeConstants.primarySeedColor,
            theme.colorScheme.onSurface,
            ThemeConstants.primarySeedColor.withValues(
              alpha: MessageBubbleConstants.slashCategoryAlpha,
            ),
            ThemeConstants.primarySeedColor,
          );

    return Container(
      key: MessageBubbleConstants.slashCommandBadgeKey,
      padding: const EdgeInsets.symmetric(
        horizontal: MessageBubbleConstants.slashBadgePaddingHorizontal,
        vertical: MessageBubbleConstants.slashBadgePaddingVertical,
      ),
      decoration: BoxDecoration(
        color: badgeBg,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.slashCommand,
            fallbackIcon: command.icon,
            size: MessageBubbleConstants.slashBadgeIconSize,
            color: iconFg,
          ),
          const SizedBox(width: LayoutConstants.spacingExtraSmall),
          Text(
            command.command,
            style: TextStyle(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontWeight: FontWeight.w800,
              fontSize: MessageBubbleConstants.slashBadgeFontSize,
              color: textFg,
            ),
          ),
          if (command.category.isNotEmpty) ...<Widget>[
            const SizedBox(width: LayoutConstants.spacingSmall),
            Container(
              padding: const EdgeInsets.symmetric(
                horizontal:
                    MessageBubbleConstants.slashCategoryPaddingHorizontal,
                vertical: MessageBubbleConstants.slashCategoryPaddingVertical,
              ),
              decoration: BoxDecoration(
                color: categoryBg,
                borderRadius: BorderRadius.circular(
                  LayoutConstants.radiusSmall,
                ),
              ),
              child: Text(
                command.category,
                style: TextStyle(
                  fontSize: MessageBubbleConstants.slashCategoryFontSize,
                  fontWeight: FontWeight.w600,
                  color: categoryFg,
                ),
              ),
            ),
          ],
        ],
      ),
    );
  }
}

/// Interactive card presenting trajectory images, video clips, and audio attachments.
class TrajectoryMediaCard extends StatelessWidget {
  static const int _shortHashPrefixLength = 8;
  static const String _photoBadgePrefix = 'Photo · ';

  final AttachmentItem attachment;

  const TrajectoryMediaCard({
    super.key,
    required this.attachment,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final bytes = AttachmentStoreService.instance.tryGetBytesFor(attachment);
    final attId = attachment.id;

    final Widget cardContent = InkWell(
      key: ValueKey<String>(
        MessageBubbleConstants.trajectoryMediaCardKey(attId),
      ),
      borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      onTap: () => AttachmentPreviewDialog.show(context, attachment),
      child: Container(
        margin: const EdgeInsets.only(bottom: LayoutConstants.spacingSmall),
        padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
        decoration: BoxDecoration(
          color: theme.colorScheme.surface.withValues(
            alpha: MessageBubbleConstants.mediaSurfaceAlpha,
          ),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            ..._buildMediaPreview(theme, bytes, attId),
            const SizedBox(height: LayoutConstants.spacingExtraSmall),
            _buildFooterHashRow(context, theme, attId),
          ],
        ),
      ),
    );

    return Draggable<AttachmentItem>(
      data: attachment,
      feedback: Material(
        color: Colors.transparent,
        child: cardContent,
      ),
      child: cardContent,
    );
  }

  List<Widget> _buildMediaPreview(
    ThemeData theme,
    Uint8List? bytes,
    String attId,
  ) {
    return <Widget>[
      if (attachment.isImage) ...<Widget>[
        if (bytes != null)
          Padding(
            padding: const EdgeInsets.only(bottom: LayoutConstants.spacingTiny),
            child: ClipRRect(
              borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
              child: Image.memory(
                bytes,
                key: ValueKey<String>(
                  MessageBubbleConstants.trajectoryImageKey(attId),
                ),
                width: MessageBubbleConstants.mediaImageWidth,
                height: MessageBubbleConstants.mediaImageHeight,
                fit: BoxFit.cover,
                errorBuilder: (_, __, ___) => Container(
                  width: MessageBubbleConstants.mediaImageWidth,
                  height: MessageBubbleConstants.mediaImageFallbackHeight,
                  color: theme.colorScheme.surfaceContainerHighest,
                  alignment: Alignment.center,
                  child: const Icon(
                    Icons.image_outlined,
                    size: MessageBubbleConstants.mediaFallbackIconSize,
                  ),
                ),
              ),
            ),
          ),
        Container(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingSmall,
            vertical: LayoutConstants.spacingTiny,
          ),
          decoration: BoxDecoration(
            color: ThemeConstants.primarySeedColor.withValues(
              alpha: MessageBubbleConstants.mediaClipAlpha,
            ),
            borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              const Icon(
                Icons.photo_outlined,
                size: MessageBubbleConstants.mediaClipIconSize,
                color: ThemeConstants.primarySeedColor,
              ),
              const SizedBox(width: LayoutConstants.spacingExtraSmall),
              Text(
                '$_photoBadgePrefix${attachment.name}',
                style: theme.textTheme.labelSmall?.copyWith(
                  fontWeight: FontWeight.w600,
                ),
              ),
            ],
          ),
        ),
      ],
      if (attachment.isVideo)
        Container(
          key: ValueKey<String>(
            MessageBubbleConstants.trajectoryVideoKey(attId),
          ),
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingSmall,
            vertical: LayoutConstants.spacingTiny,
          ),
          decoration: BoxDecoration(
            color: ThemeConstants.primarySeedColor.withValues(
              alpha: MessageBubbleConstants.mediaClipAlpha,
            ),
            borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              const Icon(
                Icons.videocam_rounded,
                size: MessageBubbleConstants.mediaClipIconSize,
                color: ThemeConstants.primarySeedColor,
              ),
              const SizedBox(width: LayoutConstants.spacingExtraSmall),
              Text(
                '${MessageBubbleConstants.videoClipPrefix}${attachment.name}',
                style: theme.textTheme.labelSmall?.copyWith(
                  fontWeight: FontWeight.w600,
                ),
              ),
            ],
          ),
        ),
      if (attachment.isAudio)
        Container(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingSmall,
            vertical: LayoutConstants.spacingTiny,
          ),
          decoration: BoxDecoration(
            color: ThemeConstants.primarySeedColor.withValues(
              alpha: MessageBubbleConstants.mediaClipAlpha,
            ),
            borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              const Icon(
                Icons.graphic_eq_rounded,
                size: MessageBubbleConstants.mediaClipIconSize,
                color: ThemeConstants.primarySeedColor,
              ),
              const SizedBox(width: LayoutConstants.spacingExtraSmall),
              Text(
                '${MessageBubbleConstants.audioClipPrefix}${attachment.name}',
                style: theme.textTheme.labelSmall?.copyWith(
                  fontWeight: FontWeight.w600,
                ),
              ),
            ],
          ),
        ),
    ];
  }

  Widget _buildFooterHashRow(
    BuildContext context,
    ThemeData theme,
    String attId,
  ) {
    final String hashLabel = attachment.contentHash.length >=
            _shortHashPrefixLength
        ? '${attachment.name}${MessageBubbleConstants.dbPrefix}${attachment.contentHash.substring(0, _shortHashPrefixLength)}'
        : attachment.name;
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        const Icon(
          Icons.storage_rounded,
          size: MessageBubbleConstants.mediaHashIconSize,
        ),
        const SizedBox(width: LayoutConstants.spacingTiny),
        Flexible(
          child: Text(
            hashLabel,
            style: theme.textTheme.labelSmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: MessageBubbleConstants.mediaHashFontSize,
            ),
            overflow: TextOverflow.ellipsis,
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        IconButton(
          key: ValueKey<String>(
            MessageBubbleConstants.downloadAttachmentKey(attId),
          ),
          icon: const Icon(
            Icons.download_rounded,
            size: MessageBubbleConstants.mediaActionIconSize,
          ),
          tooltip:
              '${MessageBubbleConstants.downloadTooltipPrefix}${attachment.name}',
          visualDensity: VisualDensity.compact,
          constraints: const BoxConstraints.tightFor(
            width: MessageBubbleConstants.mediaActionButtonSize,
            height: MessageBubbleConstants.mediaActionButtonSize,
          ),
          padding: EdgeInsets.zero,
          onPressed: () => AttachmentStoreService.instance
              .downloadAttachment(context, attachment),
        ),
        IconButton(
          key: ValueKey<String>(
            MessageBubbleConstants.shareAttachmentKey(attId),
          ),
          icon: const Icon(
            Icons.share_rounded,
            size: MessageBubbleConstants.mediaActionIconSize,
          ),
          tooltip:
              '${MessageBubbleConstants.shareTooltipPrefix}${attachment.name}',
          visualDensity: VisualDensity.compact,
          constraints: const BoxConstraints.tightFor(
            width: MessageBubbleConstants.mediaActionButtonSize,
            height: MessageBubbleConstants.mediaActionButtonSize,
          ),
          padding: EdgeInsets.zero,
          onPressed: () => AttachmentStoreService.instance
              .shareAttachment(context, attachment),
        ),
      ],
    );
  }
}
