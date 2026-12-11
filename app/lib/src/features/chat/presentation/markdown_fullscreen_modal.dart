import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/markdown/flm_markdown_view.dart';
import '../../../core/notifications/notification_coordinator.dart';
import '../../../core/widgets/flm_commentable_selection_area.dart';

/// Full-screen modal viewer for reading and inspecting Markdown message content.
class MarkdownFullscreenModal extends StatefulWidget {
  final String title;
  final String markdown;

  const MarkdownFullscreenModal({
    super.key,
    required this.title,
    required this.markdown,
  });

  /// Opens the message content in a dedicated full-screen markdown view modal.
  static Future<void> show(
    BuildContext context, {
    required String markdown,
    String? title,
    int? turnNumber,
  }) {
    final String resolvedTitle = title ??
        (turnNumber != null
            ? '${StudioAndAttachmentStrings.turnPrefix}#$turnNumber'
            : StudioAndAttachmentStrings.messageViewTitle);
    return Navigator.of(context).push<void>(
      MaterialPageRoute<void>(
        fullscreenDialog: true,
        builder: (context) => MarkdownFullscreenModal(
          title: resolvedTitle,
          markdown: markdown,
        ),
      ),
    );
  }

  @override
  State<MarkdownFullscreenModal> createState() =>
      _MarkdownFullscreenModalState();
}

class _MarkdownFullscreenModalState extends State<MarkdownFullscreenModal> {
  bool _showRawMarkdown = false;

  void _copyToClipboard() {
    unawaited(Clipboard.setData(ClipboardData(text: widget.markdown)));
    NotificationCoordinator.notifyFromSnackBar(
      context,
      const SnackBar(
        content: Text(StringConstants.copiedToClipboard),
        duration: ThemeConstants.snackBarDisplayDuration,
      ),
      severity: NoticeSeverity.success,
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    final int wordCount = widget.markdown.trim().isEmpty
        ? 0
        : widget.markdown.trim().split(RegExp(r'\s+')).length;
    final int charCount = widget.markdown.length;

    return Scaffold(
      appBar: AppBar(
        automaticallyImplyLeading: false,
        title: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Text(
              widget.title,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.titleMedium?.copyWith(
                fontWeight: FontWeight.w600,
              ),
            ),
            Text(
              '$wordCount ${StudioAndAttachmentStrings.wordsLabel} · $charCount ${StudioAndAttachmentStrings.charsLabel}',
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.bodySmall?.copyWith(
                color: colors.onSurfaceVariant,
                fontSize: LayoutConstants.fontSizeCaption,
              ),
            ),
          ],
        ),
        actions: <Widget>[
          IconButton(
            icon: Icon(
              _showRawMarkdown ? Icons.visibility_rounded : Icons.code_rounded,
            ),
            tooltip: _showRawMarkdown
                ? StudioAndAttachmentStrings.renderedViewTooltip
                : StudioAndAttachmentStrings.rawMarkdownTooltip,
            onPressed: () =>
                setState(() => _showRawMarkdown = !_showRawMarkdown),
          ),
          IconButton(
            icon: const Icon(Icons.copy_rounded),
            tooltip: StringConstants.copyMessage,
            onPressed: _copyToClipboard,
          ),
          IconButton(
            icon: const Icon(Icons.close_rounded),
            tooltip: StringConstants.close,
            onPressed: () => Navigator.of(context).pop(),
          ),
        ],
      ),
      body: SafeArea(
        child: _showRawMarkdown
            ? FlmCommentableSelectionArea(
                sourceLabel: widget.title,
                fullSourceText: widget.markdown,
                child: SingleChildScrollView(
                  padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
                  child: Text(
                    widget.markdown,
                    style: TextStyle(
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      fontSize: LayoutConstants.fontSizeMonospaceBody,
                      height: LayoutConstants.monospaceLineHeight,
                      color: colors.onSurface,
                    ),
                  ),
                ),
              )
            : FlmMarkdownDocumentView(
                markdown: widget.markdown,
                sourceLabel: widget.title,
                padding: const EdgeInsets.symmetric(
                  horizontal: LayoutConstants.spacingMedium,
                  vertical: LayoutConstants.spacingSmall,
                ),
                scrollable: true,
              ),
      ),
    );
  }
}
