part of 'code_word_wrap_helper.dart';

/// Hover-activated `+` button inside the code gutter (`code_line_comment_button_$lineNumber`).
/// Invisible until the user hovers over the code line (or if the line already has comments),
/// keeping the code view clean and free of repetitive icon clutter.
class _LineHoverPlusButton extends StatelessWidget {
  final int lineNumber;
  final bool isHoveredOrActive;
  final int commentCount;
  final VoidCallback onTap;

  const _LineHoverPlusButton({
    required this.lineNumber,
    required this.isHoveredOrActive,
    required this.commentCount,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool hasComments = commentCount > 0;
    final bool isTouchPlatform = theme.platform == TargetPlatform.android ||
        theme.platform == TargetPlatform.iOS;
    final bool visible = isHoveredOrActive || hasComments;
    return Opacity(
      opacity: visible ? 1.0 : (isTouchPlatform ? 0.42 : 0.0),
      child: InkWell(
        key: Key('code_line_comment_button_$lineNumber'),
        borderRadius: BorderRadius.circular(4.0),
        onTap: onTap,
        child: Container(
          constraints: const BoxConstraints(minWidth: 16.0, minHeight: 16.0),
          padding: const EdgeInsets.symmetric(horizontal: 3.0, vertical: 1.0),
          decoration: BoxDecoration(
            color: hasComments
                ? ThemeConstants.rustAccentGlow.withValues(alpha: 0.18)
                : theme.colorScheme.primary.withValues(alpha: 0.18),
            borderRadius: BorderRadius.circular(4.0),
            border: Border.all(
              color: hasComments
                  ? ThemeConstants.rustAccentGlow.withValues(alpha: 0.55)
                  : theme.colorScheme.primary.withValues(alpha: 0.45),
              width: 0.7,
            ),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Icon(
                hasComments ? Icons.comment_rounded : Icons.add_rounded,
                size: 11.5,
                color: hasComments
                    ? ThemeConstants.rustAccentGlow
                    : theme.colorScheme.primary,
              ),
              if (hasComments) ...<Widget>[
                const SizedBox(width: 2.0),
                Text(
                  '$commentCount',
                  style: const TextStyle(
                    fontSize: 9.5,
                    fontWeight: FontWeight.w700,
                    color: ThemeConstants.rustAccentGlow,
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

class _InlineLineCommentComposer extends StatelessWidget {
  final int lineNumber;
  final TextEditingController controller;
  final VoidCallback onSubmit;
  final VoidCallback onCancel;
  final VoidCallback? onOpenSheet;

  const _InlineLineCommentComposer({
    required this.lineNumber,
    required this.controller,
    required this.onSubmit,
    required this.onCancel,
    this.onOpenSheet,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Container(
      key: Key('inline_line_comment_editor_$lineNumber'),
      margin: const EdgeInsets.only(left: 36.0, top: 3.0, bottom: 5.0),
      padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 6.0),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHigh,
        borderRadius: BorderRadius.circular(8.0),
        border: Border.all(
          color: theme.colorScheme.primary.withValues(alpha: 0.45),
        ),
      ),
      child: Row(
        children: <Widget>[
          Icon(
            Icons.add_comment_outlined,
            size: 13.0,
            color: theme.colorScheme.primary,
          ),
          const SizedBox(width: 6.0),
          Text(
            'L$lineNumber',
            style: theme.textTheme.labelSmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontWeight: FontWeight.w700,
              color: theme.colorScheme.primary,
            ),
          ),
          const SizedBox(width: 8.0),
          Expanded(
            child: SizedBox(
              height: 28.0,
              child: TextField(
                controller: controller,
                autofocus: true,
                style: theme.textTheme.bodySmall?.copyWith(fontSize: 12.0),
                decoration: InputDecoration(
                  hintText:
                      'Leave a comment on line $lineNumber (Enter to attach to chat)...',
                  isDense: true,
                  contentPadding: const EdgeInsets.symmetric(
                    horizontal: 8.0,
                    vertical: 6.0,
                  ),
                  border: OutlineInputBorder(
                    borderRadius: BorderRadius.circular(6.0),
                  ),
                ),
                onSubmitted: (_) => onSubmit(),
              ),
            ),
          ),
          const SizedBox(width: 6.0),
          TextButton(
            onPressed: onCancel,
            style: TextButton.styleFrom(
              visualDensity: VisualDensity.compact,
              padding: const EdgeInsets.symmetric(horizontal: 8.0),
            ),
            child: const Text('Cancel', style: TextStyle(fontSize: 11.0)),
          ),
          if (onOpenSheet != null)
            IconButton(
              tooltip: 'Open full comment dialog',
              icon: const Icon(Icons.open_in_full_rounded, size: 13.0),
              visualDensity: VisualDensity.compact,
              onPressed: onOpenSheet,
            ),
          FilledButton.tonalIcon(
            onPressed: onSubmit,
            icon: const Icon(Icons.add_rounded, size: 13.0),
            label: const Text('Comment', style: TextStyle(fontSize: 11.0)),
            style: FilledButton.styleFrom(
              visualDensity: VisualDensity.compact,
              padding: const EdgeInsets.symmetric(horizontal: 10.0),
            ),
          ),
        ],
      ),
    );
  }
}

class _InlineLineCommentsThread extends StatelessWidget {
  final int lineNumber;
  final List<String> comments;
  final VoidCallback? onAddMore;

  const _InlineLineCommentsThread({
    required this.lineNumber,
    required this.comments,
    this.onAddMore,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Container(
      key: Key('inline_line_comment_thread_$lineNumber'),
      margin: const EdgeInsets.only(left: 36.0, top: 2.0, bottom: 4.0),
      padding: const EdgeInsets.symmetric(horizontal: 8.0, vertical: 4.0),
      decoration: BoxDecoration(
        color: ThemeConstants.rustAccentGlow.withValues(alpha: 0.08),
        borderRadius: BorderRadius.circular(6.0),
        border: Border.all(
          color: ThemeConstants.rustAccentGlow.withValues(alpha: 0.35),
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          for (int idx = 0; idx < comments.length; idx++)
            Padding(
              padding: const EdgeInsets.symmetric(vertical: 1.5),
              child: Row(
                children: <Widget>[
                  Icon(
                    Icons.chat_bubble_outline_rounded,
                    size: 11.5,
                    color: ThemeConstants.rustAccentGlow,
                  ),
                  const SizedBox(width: 6.0),
                  Expanded(
                    child: Text(
                      'L$lineNumber: ${comments[idx]}',
                      style: theme.textTheme.bodySmall?.copyWith(
                        fontSize: 11.5,
                      ),
                    ),
                  ),
                  if (idx == comments.length - 1 && onAddMore != null)
                    InkWell(
                      key: Key('inline_line_comment_add_more_$lineNumber'),
                      borderRadius: BorderRadius.circular(4.0),
                      onTap: onAddMore,
                      child: Padding(
                        padding: const EdgeInsets.all(2.0),
                        child: Icon(
                          Icons.add_comment_outlined,
                          size: 12.0,
                          color: ThemeConstants.rustAccentGlow,
                        ),
                      ),
                    ),
                ],
              ),
            ),
        ],
      ),
    );
  }
}
