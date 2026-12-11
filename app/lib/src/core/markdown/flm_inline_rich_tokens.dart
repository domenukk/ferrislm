import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../features/chat/widgets/wire_resource_link.dart';
import '../../features/composer/domain/composer_inline_tokenizer.dart';
import '../../features/composer/presentation/trajectory_ref_chip.dart';
import '../../features/model/presentation/widgets/onboarding_svg_icons.dart';
import '../constants/layout_constants.dart';
import '../constants/string_constants.dart';
import '../constants/theme_constants.dart';
import '../notifications/modal_gate.dart';
import '../notifications/notification_coordinator.dart';
import 'flm_inline_code_span_chip.dart';

/// Compact, borderless inline pill rendered for known `/command` tokens inside
/// chat message bubbles with high contrast on both primary user bubbles and
/// assistant surfaces.
@immutable
class FlmInlineSlashCommandPill extends StatelessWidget {
  static const double _horizontalPadding = 6.0;
  static const double _verticalPadding = 1.5;
  static const double _borderRadius = 5.0;
  static const double _iconSize = 11.5;
  static const double _iconGap = 3.5;
  static const double _fontSize = 12.0;
  static const double _darkPrimaryBubbleBgAlpha = 0.30;
  static const double _lightPrimaryBubbleBgAlpha = 0.13;
  static const double _assistantDarkBgAlpha = 0.20;
  static const double _assistantLightBgAlpha = 0.12;

  final String command;
  final bool isOnPrimaryBubble;

  const FlmInlineSlashCommandPill({
    super.key,
    required this.command,
    required this.isOnPrimaryBubble,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isDark = theme.brightness == Brightness.dark;
    final (Color bg, Color fg) = isOnPrimaryBubble
        ? (isDark
            ? (
                Colors.black.withValues(alpha: _darkPrimaryBubbleBgAlpha),
                ThemeConstants.darkOnPrimaryBubble,
              )
            : (
                theme.colorScheme.onPrimaryContainer.withValues(
                  alpha: _lightPrimaryBubbleBgAlpha,
                ),
                theme.colorScheme.onPrimaryContainer,
              ))
        : (
            theme.colorScheme.primary.withValues(
              alpha: isDark ? _assistantDarkBgAlpha : _assistantLightBgAlpha,
            ),
            theme.colorScheme.primary,
          );

    return Container(
      key: Key('inline_slash_command_pill_$command'),
      padding: const EdgeInsets.symmetric(
        horizontal: _horizontalPadding,
        vertical: _verticalPadding,
      ),
      decoration: BoxDecoration(
        color: bg,
        borderRadius: BorderRadius.circular(_borderRadius),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.slashCommand,
            fallbackIcon: Icons.terminal_rounded,
            size: _iconSize,
            color: fg,
          ),
          const SizedBox(width: _iconGap),
          Text(
            command,
            style: TextStyle(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: _fontSize,
              fontWeight: FontWeight.w700,
              letterSpacing: ThemeConstants.inlineCodeLetterSpacing,
              color: fg,
            ),
          ),
        ],
      ),
    );
  }
}

const double _inlineRichChipHorizontalMargin = 1.5;
const double _inlineRichChipVerticalMargin = 0.5;

/// Splits plain Markdown [text] into rich [InlineSpan]s using
/// [ComposerInlineTokenizer] (`includeMarkdownFormatting: false`), upgrading
/// inline `/command` tokens, `@file:...` / bare `@path.ext` file mentions, and
/// typed `@turn:` / `@agent:` / `@tool:` trajectory handles into interactive pills.
///
/// Fast-paths plain strings containing neither `/` nor `@` with a single
/// `[TextSpan(text: text)]` allocation.
List<InlineSpan> buildRichTextInlineSpans({
  required ThemeData theme,
  required String text,
  required bool isOnPrimaryBubble,
  required Color codeBg,
  required Color codeBorder,
  required Color codeFg,
  Set<String>? knownSlashCommandsLower,
}) {
  if (text.isEmpty || (!text.contains('/') && !text.contains('@'))) {
    return <InlineSpan>[TextSpan(text: text)];
  }

  final List<ComposerInlineToken> tokens = ComposerInlineTokenizer.tokenize(
    text,
    knownSlashCommandsLower: knownSlashCommandsLower ??
        ComposerInlineTokenizer.defaultKnownSlashCommandsLower,
    includeMarkdownFormatting: false,
  );

  bool hasRichToken = false;
  for (final ComposerInlineToken token in tokens) {
    if (token.kind == ComposerInlineTokenKind.slashCommand ||
        token.kind == ComposerInlineTokenKind.fileMention ||
        token.kind == ComposerInlineTokenKind.trajectoryRef) {
      hasRichToken = true;
      break;
    }
  }
  if (!hasRichToken) {
    return <InlineSpan>[TextSpan(text: text)];
  }

  final List<InlineSpan> spans = <InlineSpan>[];
  final StringBuffer plainBuffer = StringBuffer();

  void flushPlainBuffer() {
    if (plainBuffer.isNotEmpty) {
      spans.add(TextSpan(text: plainBuffer.toString()));
      plainBuffer.clear();
    }
  }

  for (final ComposerInlineToken token in tokens) {
    switch (token.kind) {
      case ComposerInlineTokenKind.slashCommand:
        flushPlainBuffer();
        spans.add(
          WidgetSpan(
            alignment: PlaceholderAlignment.middle,
            child: Padding(
              padding: const EdgeInsets.symmetric(
                horizontal: _inlineRichChipHorizontalMargin,
                vertical: _inlineRichChipVerticalMargin,
              ),
              child: FlmInlineSlashCommandPill(
                command: token.text,
                isOnPrimaryBubble: isOnPrimaryBubble,
              ),
            ),
          ),
        );
      case ComposerInlineTokenKind.fileMention:
        flushPlainBuffer();
        spans.add(
          WidgetSpan(
            alignment: PlaceholderAlignment.middle,
            child: Padding(
              padding: const EdgeInsets.symmetric(
                horizontal: _inlineRichChipHorizontalMargin,
                vertical: _inlineRichChipVerticalMargin,
              ),
              child: FlmInlineCodeSpanChip(
                code: token.text,
                isFileRef: true,
                codeBg: codeBg,
                codeBorder: codeBorder,
                codeFg: codeFg,
              ),
            ),
          ),
        );
      case ComposerInlineTokenKind.trajectoryRef:
        flushPlainBuffer();
        spans.add(
          WidgetSpan(
            alignment: PlaceholderAlignment.middle,
            child: Padding(
              padding: const EdgeInsets.symmetric(
                horizontal: _inlineRichChipHorizontalMargin,
                vertical: _inlineRichChipVerticalMargin,
              ),
              child: TrajectoryRefBadge(
                handle: token.text,
                isOnPrimaryBubble: isOnPrimaryBubble,
              ),
            ),
          ),
        );
      case ComposerInlineTokenKind.plain:
      case ComposerInlineTokenKind.fencedCode:
      case ComposerInlineTokenKind.inlineCode:
      case ComposerInlineTokenKind.trajectoryQuote:
      case ComposerInlineTokenKind.blockquote:
      case ComposerInlineTokenKind.bold:
      case ComposerInlineTokenKind.italic:
      case ComposerInlineTokenKind.strikethrough:
      case ComposerInlineTokenKind.inlineShell:
        plainBuffer.write(token.text);
    }
  }

  flushPlainBuffer();
  return spans;
}

/// Borderless inline chip for external `http(s)://` links inside Markdown with
/// high contrast on both primary user bubbles and assistant surfaces.
class FlmMarkdownExternalLinkChip extends StatelessWidget {
  static const double _horizontalPad = 6.0;
  static const double _verticalPad = 1.5;
  static const double _borderRadius = 5.0;
  static const double _iconSize = 11.5;
  static const double _iconGap = 3.5;
  static const double _bgAlpha = 0.10;
  static const double _darkPrimaryBgAlpha = 0.28;
  static const double _lightPrimaryBgAlpha = 0.12;
  static const double _fontSize = 12.0;

  final String label;
  final String url;
  final bool isOnPrimaryBubble;

  const FlmMarkdownExternalLinkChip({
    super.key,
    required this.label,
    required this.url,
    this.isOnPrimaryBubble = false,
  });

  String get _domainLabel {
    final Uri? parsed = Uri.tryParse(url);
    if (parsed != null && parsed.host.isNotEmpty) {
      return parsed.host;
    }
    return url;
  }

  void _showLinkPreviewDialog(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    ModalGate.show<void>(
      context: context,
      builder: (BuildContext dialogContext) {
        return AlertDialog(
          title: Row(
            children: <Widget>[
              Icon(Icons.public_rounded, color: theme.colorScheme.primary),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Expanded(
                child: Text(
                  label,
                  style: theme.textTheme.titleMedium?.copyWith(
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ),
            ],
          ),
          content: SelectableText(
            url,
            style: theme.textTheme.bodySmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            ),
          ),
          actions: <Widget>[
            TextButton.icon(
              onPressed: () {
                Clipboard.setData(ClipboardData(text: url));
                Navigator.of(dialogContext).pop();
                if (context.mounted) {
                  NotificationCoordinator.notifyFromSnackBar(
                    context,
                    const SnackBar(
                      content: Text(StudioAndAttachmentStrings.copiedLink),
                    ),
                  );
                }
              },
              icon: const Icon(
                Icons.copy_rounded,
                size: LayoutConstants.iconSizeSmall,
              ),
              label: const Text('Copy URL'),
            ),
            TextButton(
              onPressed: () => Navigator.of(dialogContext).pop(),
              child: const Text('Close'),
            ),
          ],
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isDark = theme.brightness == Brightness.dark;
    final Color primary = theme.colorScheme.primary;
    final (Color chipBg, Color chipFg) = isOnPrimaryBubble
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
        : (primary.withValues(alpha: _bgAlpha), primary);
    final WireResourceLink resourceLink = WireResourceLink(
      kind: ResourceLinkKind.web,
      rawPath: label,
      url: url,
    );

    final Widget pill = ConstrainedBox(
      constraints: const BoxConstraints(maxWidth: 260.0),
      child: Container(
        padding: const EdgeInsets.symmetric(
          horizontal: _horizontalPad,
          vertical: _verticalPad,
        ),
        decoration: BoxDecoration(
          color: chipBg,
          borderRadius: BorderRadius.circular(_borderRadius),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(Icons.open_in_new_rounded, size: _iconSize, color: chipFg),
            const SizedBox(width: _iconGap),
            Flexible(
              child: Text(
                label,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  fontSize: _fontSize,
                  fontWeight: FontWeight.w600,
                  color: chipFg,
                  decoration: TextDecoration.underline,
                  decorationColor: chipFg,
                ),
              ),
            ),
          ],
        ),
      ),
    );

    return Draggable<WireResourceLink>(
      data: resourceLink,
      feedback: Material(
        color: Colors.transparent,
        child: pill,
      ),
      child: Tooltip(
        message: '$_domainLabel — $url',
        child: Material(
          color: Colors.transparent,
          child: InkWell(
            key: Key('markdown_external_link_chip_$url'),
            borderRadius: BorderRadius.circular(_borderRadius),
            onTap: () => _showLinkPreviewDialog(context),
            child: pill,
          ),
        ),
      ),
    );
  }
}
