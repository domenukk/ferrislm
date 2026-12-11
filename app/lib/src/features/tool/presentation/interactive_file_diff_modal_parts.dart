part of 'interactive_file_diff_modal.dart';

class _InteractiveDiffHeader extends StatelessWidget {
  final String filePath;
  final String basename;
  final int addedCount;
  final int removedCount;
  final bool isReverting;
  final VoidCallback? onCopy;
  final Future<void> Function()? onRevert;

  const _InteractiveDiffHeader({
    required this.filePath,
    required this.basename,
    required this.addedCount,
    required this.removedCount,
    required this.isReverting,
    this.onCopy,
    required this.onRevert,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final bool isNarrow = MediaQuery.sizeOf(context).width < 600.0;
    final Widget diffBadges = _buildDiffBadges(theme);
    final Widget revertButton = _buildRevertButton();
    final Widget? copyButton = onCopy == null
        ? null
        : IconButton(
            key: const Key('copy_file_diff_modal_button'),
            visualDensity: VisualDensity.compact,
            icon: Icon(
              Icons.copy_outlined,
              size: 18,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            tooltip: StudioAndAttachmentStrings.copyCode,
            onPressed: onCopy,
          );
    final Widget closeButton = IconButton(
      key: const Key('close_file_diff_modal_button'),
      visualDensity: VisualDensity.compact,
      icon: Icon(Icons.close, color: theme.colorScheme.onSurfaceVariant),
      tooltip: StringConstants.closeFileDiffModalTooltip,
      onPressed: () => Navigator.of(context).pop(),
    );

    if (isNarrow) {
      return _buildNarrowHeader(
        theme,
        diffBadges: diffBadges,
        copyButton: copyButton,
        revertButton: revertButton,
        closeButton: closeButton,
      );
    }

    return Row(
      children: <Widget>[
        Icon(Icons.code_rounded, color: theme.colorScheme.onSurfaceVariant),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Text(
                filePath,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.titleMedium?.copyWith(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontWeight: FontWeight.w700,
                ),
              ),
              Text(
                StringConstants.fileInspectorHint,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ],
          ),
        ),
        diffBadges,
        if (copyButton != null) ...<Widget>[
          const SizedBox(width: LayoutConstants.spacingTiny),
          copyButton,
        ],
        if (onRevert != null) ...<Widget>[
          const SizedBox(width: LayoutConstants.spacingSmall),
          revertButton,
        ],
        const SizedBox(width: LayoutConstants.spacingSmall),
        closeButton,
      ],
    );
  }

  Widget _buildDiffBadges(ThemeData theme) {
    final bool isDark = theme.brightness == Brightness.dark;
    final Color addedFg = isDark
        ? ThemeConstants.githubTextGreenDark
        : ThemeConstants.githubTextGreenLight;
    final Color addedBg = isDark
        ? ThemeConstants.githubAlertGreenDark
        : ThemeConstants.githubAlertGreenLight;
    final Color removedFg = isDark
        ? ThemeConstants.githubTextRedDark
        : ThemeConstants.githubTextRedLight;
    final Color removedBg = isDark
        ? ThemeConstants.githubAlertRedDark
        : ThemeConstants.githubAlertRedLight;
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        if (addedCount > 0)
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
            decoration: BoxDecoration(
              color: addedBg,
              borderRadius: BorderRadius.circular(6),
            ),
            child: Text(
              '+$addedCount',
              style: TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontWeight: FontWeight.w700,
                color: addedFg,
                fontFeatures: const <FontFeature>[
                  FontFeature.tabularFigures(),
                ],
              ),
            ),
          ),
        if (removedCount > 0) ...<Widget>[
          const SizedBox(width: 6),
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
            decoration: BoxDecoration(
              color: removedBg,
              borderRadius: BorderRadius.circular(6),
            ),
            child: Text(
              '-$removedCount',
              style: TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontWeight: FontWeight.w700,
                color: removedFg,
                fontFeatures: const <FontFeature>[
                  FontFeature.tabularFigures(),
                ],
              ),
            ),
          ),
        ],
      ],
    );
  }

  Widget _buildRevertButton() {
    if (onRevert == null) {
      return const SizedBox.shrink();
    }
    return OutlinedButton.icon(
      key: InteractiveFileDiffModal.revertButtonKey,
      onPressed: isReverting ? null : () => onRevert!(),
      style: OutlinedButton.styleFrom(
        visualDensity: VisualDensity.compact,
      ),
      icon: isReverting
          ? const SizedBox(
              width: 14,
              height: 14,
              child: CircularProgressIndicator(strokeWidth: 2),
            )
          : const Icon(Icons.undo, size: 14),
      label: const Text(StringConstants.revertFileButton),
    );
  }

  Widget _buildNarrowHeader(
    ThemeData theme, {
    required Widget diffBadges,
    required Widget? copyButton,
    required Widget revertButton,
    required Widget closeButton,
  }) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Row(
          children: <Widget>[
            Icon(Icons.code_rounded, color: theme.colorScheme.onSurfaceVariant),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: <Widget>[
                  if (basename != filePath)
                    Text(
                      basename,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.titleSmall?.copyWith(
                        fontFamily: ThemeConstants.monospaceFontFamily,
                        fontFamilyFallback:
                            ThemeConstants.monospaceFontFallback,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  Text(
                    filePath,
                    overflow: TextOverflow.ellipsis,
                    style: (basename != filePath
                            ? theme.textTheme.labelSmall
                            : theme.textTheme.titleSmall)
                        ?.copyWith(
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      color: basename != filePath
                          ? theme.colorScheme.onSurfaceVariant
                          : null,
                      fontWeight: basename != filePath
                          ? FontWeight.normal
                          : FontWeight.w700,
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(width: LayoutConstants.spacingTiny),
            diffBadges,
            if (copyButton != null) copyButton,
            const SizedBox(width: LayoutConstants.spacingTiny),
            closeButton,
          ],
        ),
        const SizedBox(height: LayoutConstants.spacingTiny),
        Row(
          children: <Widget>[
            Expanded(
              child: Text(
                StringConstants.fileInspectorHintCompact,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ),
            if (onRevert != null) ...<Widget>[
              const SizedBox(width: LayoutConstants.spacingSmall),
              revertButton,
            ],
          ],
        ),
      ],
    );
  }
}

class _InteractiveFilterChipsBar extends StatelessWidget {
  final FileInspectorFilterMode filterMode;
  final ValueChanged<FileInspectorFilterMode> onSelected;

  const _InteractiveFilterChipsBar({
    required this.filterMode,
    required this.onSelected,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final bool isCompactChips = MediaQuery.sizeOf(context).width < 600.0;

    return Wrap(
      spacing: 6,
      runSpacing: 6,
      children: FileInspectorFilterMode.values.map((mode) {
        return ChoiceChip(
          key: Key('file_filter_${mode.name}'),
          visualDensity: VisualDensity.compact,
          materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
          selectedColor:
              theme.colorScheme.primaryContainer.withValues(alpha: 0.35),
          side: BorderSide.none,
          padding: isCompactChips
              ? const EdgeInsets.symmetric(horizontal: 6, vertical: 0)
              : null,
          label: Text(
            isCompactChips ? mode.compactLabel : mode.label,
            style: theme.textTheme.labelSmall,
          ),
          selected: filterMode == mode,
          onSelected: (_) => onSelected(mode),
        );
      }).toList(),
    );
  }
}

class _InteractiveLineRow extends StatelessWidget {
  final InspectedFileLine line;
  final String basename;
  final bool isCommenting;
  final List<LineReviewComment> existingComments;
  final TextEditingController commentController;
  final VoidCallback onLineTap;
  final VoidCallback onSubmitComment;
  final ValueChanged<String> onRemoveComment;

  const _InteractiveLineRow({
    required this.line,
    required this.basename,
    required this.isCommenting,
    required this.existingComments,
    required this.commentController,
    required this.onLineTap,
    required this.onSubmitComment,
    required this.onRemoveComment,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final isCompact = MediaQuery.sizeOf(context).width < 600.0;

    final bool isDark = theme.brightness == Brightness.dark;
    final Color addedFg = isDark
        ? ThemeConstants.githubTextGreenDark
        : ThemeConstants.githubTextGreenLight;
    final Color removedFg = isDark
        ? ThemeConstants.githubTextRedDark
        : ThemeConstants.githubTextRedLight;
    Color? rowBg;
    Color? borderAccent;
    String gutterSymbol = ' ';
    if (line.isAddition) {
      rowBg = isDark
          ? ThemeConstants.githubAlertGreenDark
          : ThemeConstants.githubAlertGreenLight;
      borderAccent = addedFg;
      gutterSymbol = '+';
    } else if (line.isDeletion) {
      rowBg = isDark
          ? ThemeConstants.githubAlertRedDark
          : ThemeConstants.githubAlertRedLight;
      borderAccent = removedFg;
      gutterSymbol = '-';
    }

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        InkWell(
          key: Key('file_line_row_${line.rowId}'),
          onTap: onLineTap,
          child: Container(
            decoration: BoxDecoration(
              color: rowBg,
              border: borderAccent != null
                  ? Border(left: BorderSide(color: borderAccent, width: 3))
                  : null,
            ),
            padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 3),
            child: _buildLineContentRow(
              theme,
              gutterSymbol,
              addedFg: addedFg,
              removedFg: removedFg,
            ),
          ),
        ),
        for (final c in existingComments)
          SelectionContainer.disabled(
            child: _InteractiveAttachedCommentPill(
              comment: c,
              isCompact: isCompact,
              onRemove: () => onRemoveComment(c.id),
            ),
          ),
        if (isCommenting)
          SelectionContainer.disabled(
            child: _InteractiveInlineCommentBox(
              line: line,
              basename: basename,
              isCompact: isCompact,
              commentController: commentController,
              onSubmit: onSubmitComment,
            ),
          ),
      ],
    );
  }

  Widget _buildLineContentRow(
    ThemeData theme,
    String gutterSymbol, {
    required Color addedFg,
    required Color removedFg,
  }) {
    final Color mutedGutter = theme.colorScheme.onSurfaceVariant;
    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        SelectionContainer.disabled(
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              SizedBox(
                width: 38,
                child: Text(
                  '${line.lineNumber}',
                  textAlign: TextAlign.right,
                  style: TextStyle(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontSize: 12,
                    color: mutedGutter,
                    fontFeatures: const <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                  ),
                ),
              ),
              const SizedBox(width: 8),
              SizedBox(
                width: 14,
                child: Text(
                  gutterSymbol,
                  style: TextStyle(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontSize: 12,
                    fontWeight: FontWeight.bold,
                    color: line.isAddition
                        ? addedFg
                        : (line.isDeletion ? removedFg : mutedGutter),
                  ),
                ),
              ),
            ],
          ),
        ),
        Expanded(
          child: Text.rich(
            _buildSyntaxHighlightedSpan(line.text, theme),
          ),
        ),
        const SizedBox(width: 8),
        SelectionContainer.disabled(
          child: Icon(
            existingComments.isNotEmpty
                ? Icons.mode_comment_rounded
                : Icons.add_comment_outlined,
            size: 15,
            color: existingComments.isNotEmpty
                ? theme.colorScheme.primary
                : theme.colorScheme.onSurfaceVariant.withValues(alpha: 0.55),
          ),
        ),
      ],
    );
  }

  static TextSpan _buildSyntaxHighlightedSpan(String code, ThemeData theme) {
    final isDark = theme.brightness == Brightness.dark;
    final trimmed = code.trimLeft();
    if (trimmed.startsWith('//') || trimmed.startsWith('#')) {
      return TextSpan(
        text: code,
        style: TextStyle(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          fontSize: 12.5,
          fontStyle: FontStyle.italic,
          color: isDark ? const Color(0xFF8B949E) : const Color(0xFF57606A),
        ),
      );
    }

    final tokenPattern = RegExp(
      r'(".*?"|\x27.*?\x27|\b(?:pub|fn|struct|enum|impl|let|mut|const|final|return|match|if|else|for|in|while|async|await|use|mod|class|void|int|double|bool|String|Result|Option|Vec|Ok|Err|Some|None)\b|\b\d+(?:\.\d+)?\b)',
    );

    final spans = <TextSpan>[];
    var lastEnd = 0;
    for (final match in tokenPattern.allMatches(code)) {
      if (match.start > lastEnd) {
        spans.add(
          TextSpan(
            text: code.substring(lastEnd, match.start),
            style: TextStyle(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: 12.5,
              color: theme.colorScheme.onSurface,
            ),
          ),
        );
      }
      final token = match.group(0)!;
      Color tokenColor =
          isDark ? const Color(0xFFFF7B72) : const Color(0xFFCF222E);
      if (token.startsWith('"') || token.startsWith("'")) {
        tokenColor = isDark ? const Color(0xFFA5D6FF) : const Color(0xFF0A3069);
      } else if (RegExp(r'^\d').hasMatch(token)) {
        tokenColor = isDark ? const Color(0xFF79C0FF) : const Color(0xFF0550AE);
      } else if (RegExp(r'^[A-Z]').hasMatch(token)) {
        tokenColor = isDark ? const Color(0xFFFFA657) : const Color(0xFF953800);
      }
      spans.add(
        TextSpan(
          text: token,
          style: TextStyle(
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            fontSize: 12.5,
            fontWeight: FontWeight.w600,
            color: tokenColor,
          ),
        ),
      );
      lastEnd = match.end;
    }
    if (lastEnd < code.length) {
      spans.add(
        TextSpan(
          text: code.substring(lastEnd),
          style: TextStyle(
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            fontSize: 12.5,
            color: theme.colorScheme.onSurface,
          ),
        ),
      );
    }
    return TextSpan(children: spans);
  }
}

class _InteractiveAttachedCommentPill extends StatelessWidget {
  final LineReviewComment comment;
  final bool isCompact;
  final VoidCallback onRemove;

  const _InteractiveAttachedCommentPill({
    required this.comment,
    required this.isCompact,
    required this.onRemove,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Container(
      margin: EdgeInsets.only(
        left: isCompact ? 12 : 52,
        right: 12,
        top: 2,
        bottom: 4,
      ),
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
      decoration: BoxDecoration(
        color: theme.colorScheme.primaryContainer.withValues(alpha: 0.45),
        borderRadius: BorderRadius.circular(6),
      ),
      child: Row(
        children: <Widget>[
          Icon(Icons.link_rounded, size: 15, color: theme.colorScheme.primary),
          const SizedBox(width: 6),
          Expanded(
            child: Text(
              '${comment.locationLabel}: ${comment.comment}',
              style: theme.textTheme.bodySmall?.copyWith(
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
          IconButton(
            icon: const Icon(Icons.close, size: 14),
            visualDensity: VisualDensity.compact,
            padding: EdgeInsets.zero,
            constraints: const BoxConstraints(minWidth: 20, minHeight: 20),
            onPressed: onRemove,
          ),
        ],
      ),
    );
  }
}

class _InteractiveInlineCommentBox extends StatelessWidget {
  final InspectedFileLine line;
  final String basename;
  final bool isCompact;
  final TextEditingController commentController;
  final VoidCallback onSubmit;

  const _InteractiveInlineCommentBox({
    required this.line,
    required this.basename,
    required this.isCompact,
    required this.commentController,
    required this.onSubmit,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);

    final Widget commentTextField = TextField(
      key: Key('inline_line_comment_input_${line.rowId}'),
      controller: commentController,
      autofocus: true,
      decoration: InputDecoration(
        isDense: true,
        hintText:
            '${StringConstants.commentOnPrefix} $basename:${line.lineNumber} ${StringConstants.linkedToNextReplySuffix}',
      ),
      onSubmitted: (_) => onSubmit(),
    );

    final Widget submitCommentButton = FilledButton.icon(
      key: Key('submit_line_comment_button_${line.rowId}'),
      icon: const Icon(Icons.add_comment_rounded, size: 16),
      label: const Text(StringConstants.linkToReplyButton),
      onPressed: onSubmit,
    );

    return Container(
      padding: EdgeInsets.fromLTRB(isCompact ? 12 : 52, 8, 12, 8),
      color: theme.colorScheme.surfaceContainerHigh,
      child: isCompact
          ? Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: <Widget>[
                commentTextField,
                const SizedBox(height: 8),
                Align(
                  alignment: Alignment.centerRight,
                  child: submitCommentButton,
                ),
              ],
            )
          : Row(
              children: <Widget>[
                Expanded(child: commentTextField),
                const SizedBox(width: 8),
                submitCommentButton,
              ],
            ),
    );
  }
}
