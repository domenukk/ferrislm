import 'package:flutter/material.dart';

import '../../core/constants/layout_constants.dart';
import '../../core/constants/review_constants.dart';
import '../../core/constants/string_constants.dart';
import '../../core/constants/theme_constants.dart';
import 'review_models.dart';

/// Monospace line number gutter and syntax prefix (`+`, `-`, ` `) indicator.
class DiffGutter extends StatelessWidget {
  final DiffLine line;
  final int? splitLineNumber;
  final bool isSplit;
  final bool isCompact;
  final String prefix;
  final Color prefixColor;

  const DiffGutter({
    super.key,
    required this.line,
    required this.splitLineNumber,
    required this.isSplit,
    this.isCompact = false,
    required this.prefix,
    required this.prefixColor,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final double gutterWidth = isCompact
        ? ReviewConstants.compactLineNumberWidth
        : LayoutConstants.diffLineNumberWidth;
    final lineNumberStyle = TextStyle(
      color: theme.colorScheme.onSurfaceVariant.withValues(alpha: 0.7),
      fontFamily: ThemeConstants.monospaceFontFamily,
      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
      fontSize: LayoutConstants.fontSizeCaption,
    );

    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        if (!isSplit) ...<Widget>[
          SizedBox(
            width: gutterWidth,
            child: Text(
              line.oldLineNumber?.toString() ?? '',
              textAlign: TextAlign.right,
              style: lineNumberStyle,
            ),
          ),
          const SizedBox(width: LayoutConstants.spacingTiny),
          SizedBox(
            width: gutterWidth,
            child: Text(
              line.newLineNumber?.toString() ?? '',
              textAlign: TextAlign.right,
              style: lineNumberStyle,
            ),
          ),
          SizedBox(
            width: isCompact
                ? LayoutConstants.spacingTiny
                : LayoutConstants.spacingSmall,
          ),
        ] else ...<Widget>[
          SizedBox(
            width: gutterWidth,
            child: Text(
              splitLineNumber?.toString() ?? '',
              textAlign: TextAlign.right,
              style: lineNumberStyle,
            ),
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
        ],
        SizedBox(
          width: LayoutConstants.iconSizeSmall,
          child: Text(
            prefix,
            style: TextStyle(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontWeight: FontWeight.bold,
              color: prefixColor,
            ),
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingTiny),
      ],
    );
  }
}

/// Accessible inline action button to add a comment to a specific diff line.
class DiffCommentButton extends StatelessWidget {
  static const String oldCommentLineKeyPrefix = 'add_comment_old_line_';

  final int? lineNumber;
  final bool isCompact;
  final bool isSplit;
  final bool isOldLine;
  final VoidCallback onTap;

  const DiffCommentButton({
    super.key,
    required this.lineNumber,
    required this.isCompact,
    required this.isSplit,
    this.isOldLine = false,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final Key actionKey = isOldLine
        ? Key('$oldCommentLineKeyPrefix$lineNumber')
        : ReviewConstants.addCommentLineKey(lineNumber);
    return Tooltip(
      message: StringConstants.addComment,
      child: Material(
        type: MaterialType.transparency,
        child: InkWell(
          key: actionKey,
          onTap: onTap,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
          child: Container(
            constraints: const BoxConstraints(
              minWidth: LayoutConstants.iconButtonCompactDimension,
              minHeight: LayoutConstants.diffMinLineHeight,
            ),
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingTiny,
            ),
            alignment: Alignment.center,
            child: Icon(
              Icons.add_comment_outlined,
              size: ReviewConstants.commentButtonIconSize,
              color: theme.colorScheme.primary,
            ),
          ),
        ),
      ),
    );
  }
}

/// Renders attached inline review comments beneath a diff line.
class DiffLineCommentsList extends StatelessWidget {
  final List<ReviewCommentModel> comments;

  const DiffLineCommentsList({super.key, required this.comments});

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Padding(
      padding: const EdgeInsets.only(
        left: LayoutConstants.spacingLarge,
        top: LayoutConstants.spacingTiny,
        bottom: LayoutConstants.spacingMicro,
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: comments
            .map((c) => _buildCommentItem(theme: theme, comment: c))
            .toList(growable: false),
      ),
    );
  }

  Widget _buildCommentItem({
    required ThemeData theme,
    required ReviewCommentModel comment,
  }) {
    return Padding(
      padding: const EdgeInsets.only(bottom: LayoutConstants.spacingTiny),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          if (comment.isObsolete) _buildObsoleteBanner(theme),
          Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Icon(
                Icons.comment,
                size: ReviewConstants.inlineCommentIconSize,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              if (comment.text.isNotEmpty) ...<Widget>[
                const SizedBox(width: LayoutConstants.spacingTiny),
                Expanded(
                  child: Text(
                    comment.text,
                    style: TextStyle(
                      fontSize: ReviewConstants.inlineCommentFontSize,
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                  ),
                ),
              ],
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildObsoleteBanner(ThemeData theme) {
    return Container(
      margin: const EdgeInsets.only(bottom: LayoutConstants.spacingMicro),
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingFine,
        vertical: LayoutConstants.spacingMicro,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.errorContainer.withValues(
          alpha: ReviewConstants.obsoleteBannerFillAlpha,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        border: Border.all(
          color: theme.colorScheme.error.withValues(
            alpha: ReviewConstants.obsoleteBannerBorderAlpha,
          ),
        ),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            Icons.warning_amber_rounded,
            size: ReviewConstants.obsoleteBannerIconSize,
            color: theme.colorScheme.error,
          ),
          const SizedBox(width: LayoutConstants.spacingTiny),
          Flexible(
            child: Text(
              StringConstants.anchorObsolete,
              style: TextStyle(
                color: theme.colorScheme.onErrorContainer,
                fontSize: ReviewConstants.obsoleteBannerFontSize,
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

/// Header bar presenting the file path and added/removed line metrics.
class DiffFileHeaderBar extends StatelessWidget {
  static const double authorBadgeMaxWidth = 160.0;

  final FileChangeSet changeSet;

  const DiffFileHeaderBar({super.key, required this.changeSet});

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final isDark = theme.brightness == Brightness.dark;
    final added = changeSet.totalLinesAdded;
    final removed = changeSet.totalLinesRemoved;

    return Container(
      key: ReviewConstants.diffFileHeaderKey,
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingSmall,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow,
        border: Border(
          bottom: BorderSide(
            color: theme.colorScheme.outlineVariant.withValues(
              alpha: ReviewConstants.fileHeaderBorderAlpha,
            ),
          ),
        ),
      ),
      child: LayoutBuilder(
        builder: (context, constraints) {
          final bool showAuthorBadge = changeSet.authorRunText.isNotEmpty &&
              constraints.maxWidth >=
                  ReviewConstants.compactHeaderAuthorBreakpoint;

          return Row(
            children: <Widget>[
              Icon(
                Icons.insert_drive_file_outlined,
                size: LayoutConstants.iconSizeSmall,
                color: theme.colorScheme.primary,
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Expanded(
                child: Text(
                  changeSet.filePath,
                  style: TextStyle(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontSize: LayoutConstants.fontSizeBodySmall,
                    fontWeight: FontWeight.w600,
                    color: theme.colorScheme.onSurface,
                  ),
                  overflow: TextOverflow.ellipsis,
                ),
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              _buildStatPill(
                text: '+$added',
                bgColor: isDark
                    ? ThemeConstants.githubAlertGreenDark.withValues(
                        alpha: ReviewConstants.diffStatPillBgAlphaDark,
                      )
                    : ThemeConstants.githubAlertGreenLight,
                textColor: isDark
                    ? ThemeConstants.githubTextGreenDark
                    : ThemeConstants.githubTextGreenLight,
              ),
              const SizedBox(width: LayoutConstants.spacingTiny),
              _buildStatPill(
                text: '-$removed',
                bgColor: isDark
                    ? ThemeConstants.githubAlertRedDark.withValues(
                        alpha: ReviewConstants.diffStatPillBgAlphaDark,
                      )
                    : ThemeConstants.githubAlertRedLight,
                textColor: isDark
                    ? ThemeConstants.githubTextRedDark
                    : ThemeConstants.githubTextRedLight,
              ),
              if (showAuthorBadge) ...<Widget>[
                const SizedBox(width: LayoutConstants.spacingSmall),
                ConstrainedBox(
                  constraints: const BoxConstraints(
                    maxWidth: DiffFileHeaderBar.authorBadgeMaxWidth,
                  ),
                  child: _buildStatPill(
                    text: changeSet.authorRunText,
                    bgColor: theme.colorScheme.surfaceContainerHighest,
                    textColor: theme.colorScheme.onSurfaceVariant,
                    isBold: false,
                  ),
                ),
              ],
            ],
          );
        },
      ),
    );
  }

  Widget _buildStatPill({
    required String text,
    required Color bgColor,
    required Color textColor,
    bool isBold = true,
  }) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: ReviewConstants.diffStatPillVerticalPadding,
      ),
      decoration: BoxDecoration(
        color: bgColor,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Text(
        text,
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
        style: TextStyle(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          fontSize: LayoutConstants.fontSizeCaption,
          fontWeight: isBold ? FontWeight.bold : FontWeight.normal,
          color: textColor,
        ),
      ),
    );
  }
}
