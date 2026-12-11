import 'package:flutter/material.dart';

import '../../core/constants/layout_constants.dart';
import '../../core/constants/review_constants.dart';
import '../../core/constants/string_constants.dart';
import '../../core/constants/theme_constants.dart';
import '../../core/constants/tool_action_constants.dart';
import '../../core/widgets/separated_selection_scope.dart';
import 'diff_view_components.dart';
import 'review_models.dart';

/// Card presenting a single diff hunk in either split side-by-side or unified vertical layout.
class DiffHunkCard extends StatelessWidget {
  final DiffHunk hunk;
  final FileChangeSet changeSet;
  final bool isSplit;
  final bool isCompact;
  final ValueChanged<DiffHunk>? onRevertHunk;
  final void Function(DiffLine line)? onAddComment;

  const DiffHunkCard({
    super.key,
    required this.hunk,
    required this.changeSet,
    required this.isSplit,
    required this.isCompact,
    this.onRevertHunk,
    this.onAddComment,
  });

  @override
  Widget build(BuildContext context) {
    return Card(
      margin: const EdgeInsets.all(LayoutConstants.spacingSmall),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          _buildHunkHeader(context),
          if (isSplit) _buildSplitHunk(context) else _buildUnifiedHunk(context),
        ],
      ),
    );
  }

  Widget _buildHunkHeader(BuildContext context) {
    final theme = Theme.of(context);
    return Container(
      color: theme.colorScheme.surfaceContainerHighest.withValues(
        alpha: ReviewConstants.hunkHeaderFillAlpha,
      ),
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingFine,
      ),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: <Widget>[
          Expanded(
            child: Text(
              hunk.header,
              maxLines: ReviewConstants.hunkHeaderMaxLines,
              style: TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontWeight: FontWeight.bold,
                fontSize: LayoutConstants.fontSizeBodySmall,
                color: theme.colorScheme.primary,
              ),
              overflow: TextOverflow.ellipsis,
            ),
          ),
          if (onRevertHunk != null)
            TextButton.icon(
              icon: const Icon(
                Icons.undo_rounded,
                size: LayoutConstants.iconSizeMini,
              ),
              label: const Text(StringConstants.revertHunk),
              style: TextButton.styleFrom(
                foregroundColor: theme.colorScheme.error,
                padding: const EdgeInsets.symmetric(
                  horizontal: LayoutConstants.spacingSmall,
                  vertical: LayoutConstants.spacingTiny,
                ),
                minimumSize:
                    const Size(0, LayoutConstants.compactButtonRowHeight),
                visualDensity: VisualDensity.compact,
              ),
              onPressed: () => onRevertHunk?.call(hunk),
            ),
        ],
      ),
    );
  }

  Widget _buildUnifiedHunk(BuildContext context) {
    return SeparatedSelectionScope(
      separator: '\n',
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          for (final line in hunk.lines)
            _buildLineContent(
              context,
              line,
              null,
              isSplit: false,
              isLeft: false,
            ),
        ],
      ),
    );
  }

  Widget _buildSplitHunk(BuildContext context) {
    final Color dividerColor = Theme.of(context).colorScheme.outlineVariant;
    return SeparatedSelectionScope(
      separator: '\n',
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          for (final DiffLine line in hunk.lines)
            SeparatedSelectionScope(
              separator: '\t',
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: <Widget>[
                  Expanded(
                    child: (line is RemovedDiffLine || line is ContextDiffLine)
                        ? _buildLineContent(
                            context,
                            line,
                            line.oldLineNumber,
                            isSplit: true,
                            isLeft: true,
                          )
                        : _buildEmptyLine(context),
                  ),
                  Container(
                    width: LayoutConstants.resizeDividerWidth,
                    constraints: const BoxConstraints(
                      minHeight: LayoutConstants.diffMinLineHeight,
                    ),
                    color: dividerColor,
                  ),
                  Expanded(
                    child: (line is AddedDiffLine || line is ContextDiffLine)
                        ? _buildLineContent(
                            context,
                            line,
                            line.newLineNumber,
                            isSplit: true,
                            isLeft: false,
                          )
                        : _buildEmptyLine(context),
                  ),
                ],
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildEmptyLine(BuildContext context) {
    return Container(
      height: LayoutConstants.diffMinLineHeight,
      color: Theme.of(context).colorScheme.surfaceContainerHighest.withValues(
            alpha: ReviewConstants.emptySplitLineFillAlpha,
          ),
    );
  }

  Widget _buildLineContent(
    BuildContext context,
    DiffLine line,
    int? splitLineNumber, {
    required bool isSplit,
    required bool isLeft,
  }) {
    final theme = Theme.of(context);
    final isDark = theme.brightness == Brightness.dark;
    final (:Color bgColor, :String prefix, :Color prefixColor) =
        _resolveLineAppearance(
      line: line,
      theme: theme,
      isDark: isDark,
    );
    final lineComments = _commentsForLine(
      line: line,
      isSplit: isSplit,
      isLeft: isLeft,
    );
    final addComment = onAddComment;
    final bool isOldSide = line is RemovedDiffLine || (isSplit && isLeft);

    return Container(
      color: bgColor,
      constraints: const BoxConstraints(
        minHeight: LayoutConstants.diffMinLineHeight,
      ),
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingMicro,
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Row(
            crossAxisAlignment: CrossAxisAlignment.center,
            children: <Widget>[
              SelectionContainer.disabled(
                child: DiffGutter(
                  line: line,
                  splitLineNumber: splitLineNumber,
                  isSplit: isSplit,
                  isCompact: isCompact,
                  prefix: prefix,
                  prefixColor: prefixColor,
                ),
              ),
              Expanded(
                child: SingleChildScrollView(
                  scrollDirection: Axis.horizontal,
                  child: Text(
                    line.text,
                    style: TextStyle(
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      fontSize: isCompact
                          ? LayoutConstants.fontSizeMonospaceSmall
                          : LayoutConstants.fontSizeMonospaceSmall + 0.5,
                    ),
                  ),
                ),
              ),
              if (addComment != null) ...<Widget>[
                const SizedBox(width: LayoutConstants.spacingFine),
                SelectionContainer.disabled(
                  child: DiffCommentButton(
                    lineNumber: isOldSide
                        ? (line.oldLineNumber ?? line.newLineNumber)
                        : (line.newLineNumber ?? line.oldLineNumber),
                    isCompact: isCompact,
                    isSplit: isSplit,
                    isOldLine: isOldSide,
                    onTap: () => addComment(
                      (isSplit && isLeft && line is ContextDiffLine)
                          ? ContextDiffLine(
                              oldLineNumber: line.oldLineNumber,
                              newLineNumber: null,
                              text: line.text,
                            )
                          : line,
                    ),
                  ),
                ),
              ],
            ],
          ),
          if (lineComments.isNotEmpty)
            SelectionContainer.disabled(
              child: DiffLineCommentsList(comments: lineComments),
            ),
        ],
      ),
    );
  }

  ({Color bgColor, String prefix, Color prefixColor}) _resolveLineAppearance({
    required DiffLine line,
    required ThemeData theme,
    required bool isDark,
  }) {
    if (line is AddedDiffLine) {
      return (
        bgColor: isDark
            ? ThemeConstants.githubAlertGreenDark
            : ThemeConstants.githubAlertGreenLight,
        prefix: ToolActionConstants.diffAddedPrefix,
        prefixColor: isDark
            ? ThemeConstants.githubTextGreenDark
            : ThemeConstants.githubTextGreenLight,
      );
    }
    if (line is RemovedDiffLine) {
      return (
        bgColor: isDark
            ? ThemeConstants.githubAlertRedDark
            : ThemeConstants.githubAlertRedLight,
        prefix: ToolActionConstants.diffRemovedPrefix,
        prefixColor: isDark
            ? ThemeConstants.githubTextRedDark
            : ThemeConstants.githubTextRedLight,
      );
    }
    return (
      bgColor: Colors.transparent,
      prefix: ToolActionConstants.diffContextPrefix,
      prefixColor: theme.colorScheme.onSurfaceVariant,
    );
  }

  List<ReviewCommentModel> _commentsForLine({
    required DiffLine line,
    required bool isSplit,
    required bool isLeft,
  }) {
    return changeSet.comments.where((c) {
      if (c.isDeletion) {
        if (isSplit && !isLeft) {
          return false;
        }
        return line is RemovedDiffLine && line.oldLineNumber == c.lineNumber;
      }
      if (isSplit && isLeft) {
        return false;
      }
      final effectiveNewLine = line.newLineNumber ?? line.oldLineNumber;
      return (line is AddedDiffLine || line is ContextDiffLine) &&
          effectiveNewLine == c.lineNumber;
    }).toList(growable: false);
  }
}
