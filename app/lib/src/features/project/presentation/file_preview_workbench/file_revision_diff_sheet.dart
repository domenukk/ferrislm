import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/file_history_and_diff_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/notifications/notification_coordinator.dart';
import '../../../../core/widgets/flm_commentable_selection_area.dart';
import '../../../../core/widgets/separated_selection_scope.dart';
import '../../../composer/models/line_review_comment.dart';
import '../../../composer/providers/composer_provider.dart';
import '../../../studio/models/artifact_diff.dart';
import '../../models/project_workspace.dart';

/// Modal bottom sheet and dialog displaying a color-coded unified diff between a
/// historical file revision snapshot and the current file content, with line-level
/// commenting directly into the chat composer.
class FileRevisionDiffSheet extends ConsumerStatefulWidget {
  final ProjectFileItem item;
  final FileRevisionEntry revision;

  const FileRevisionDiffSheet({
    super.key,
    required this.item,
    required this.revision,
  });

  /// Opens the revision diff viewer as a modal bottom sheet.
  static Future<void> show(
    BuildContext context, {
    required ProjectFileItem item,
    required FileRevisionEntry revision,
  }) {
    return showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      useSafeArea: true,
      backgroundColor: Colors.transparent,
      builder: (ctx) => FileRevisionDiffSheet(
        item: item,
        revision: revision,
      ),
    );
  }

  @override
  ConsumerState<FileRevisionDiffSheet> createState() =>
      _FileRevisionDiffSheetState();
}

class _FileRevisionDiffSheetState extends ConsumerState<FileRevisionDiffSheet> {
  late final ArtifactDiff _computedDiff;

  @override
  void initState() {
    super.initState();
    final String oldContent = widget.revision.contentSnapshot ?? '';
    final String newContent = widget.item.content ?? '';
    _computedDiff = ArtifactDiff.compute(
      oldContent,
      newContent,
      widget.revision.version,
      widget.item.latestVersion,
    );
  }

  Future<void> _handleCommentOnDiffLine(
    BuildContext context,
    DiffLine line,
    int rowIdx,
  ) async {
    final int? targetLineNumber = line.newLineNumber ?? line.oldLineNumber;
    if (targetLineNumber == null) return;

    final commentText = await showDialog<String>(
      context: context,
      builder: (dialogCtx) => _RevisionDiffLineCommentDialog(
        targetLineNumber: targetLineNumber,
        fileName: widget.item.name,
        lineContent: line.content,
      ),
    );

    if (!mounted) return;
    if (commentText != null && commentText.isNotEmpty) {
      final comment = LineReviewComment(
        id: 'diff_comment_${DateTime.now().microsecondsSinceEpoch}',
        filePath: widget.item.path,
        lineNumber: targetLineNumber,
        lineContent: line.content,
        comment: commentText,
        isDiffAddition: line.isAddition,
        isDiffDeletion: line.isDeletion,
      );
      ref.read(composerProvider.notifier).addLineComment(comment);
      if (context.mounted) {
        NotificationCoordinator.notifyFromSnackBar(
          context,
          SnackBar(
            content: Text(
              '${ComposerAndCardActionConstants.addedDiffCommentToastPrefix}${widget.item.name}:$targetLineNumber${ComposerAndCardActionConstants.addedDiffCommentToastSuffix}',
            ),
            duration: SelectionCommentConstants.commentNoticeDuration,
          ),
        );
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final isDark = theme.brightness == Brightness.dark;

    return Container(
      key: FileHistoryAndDiffConstants.diffSheetKey,
      constraints: BoxConstraints(
        maxHeight: MediaQuery.sizeOf(context).height *
            FileHistoryAndDiffConstants.diffSheetHeightFraction,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surface,
        borderRadius: const BorderRadius.vertical(
          top: Radius.circular(LayoutConstants.radiusLarge),
        ),
        border: Border(
          top: BorderSide(
            color: theme.colorScheme.outlineVariant.withValues(alpha: 0.5),
          ),
        ),
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          _RevisionDiffDragHandle(theme: theme),
          _RevisionDiffHeader(
            itemName: widget.item.name,
            version: widget.revision.version,
            authorLabel: widget.revision.author.label,
            latestVersion: widget.item.latestVersion,
            additionsCount: _computedDiff.additionsCount,
            deletionsCount: _computedDiff.deletionsCount,
          ),
          const Divider(height: 1.0),
          Flexible(
            child: _computedDiff.lines.isEmpty
                ? const Padding(
                    padding: EdgeInsets.all(24.0),
                    child: Text(
                      ComposerAndCardActionConstants.noTextualDiffs,
                      textAlign: TextAlign.center,
                    ),
                  )
                : FlmCommentableSelectionArea(
                    sourceLabel: widget.item.path,
                    fullSourceText: _computedDiff.lines
                        .map((DiffLine l) => l.content)
                        .join('\n'),
                    isWorkspaceFile: true,
                    lineNumberResolver: (String sel) {
                      final String first = sel.trim().split('\n').first.trim();
                      if (first.isNotEmpty) {
                        for (final DiffLine l in _computedDiff.lines) {
                          if (l.content.contains(first)) {
                            return l.newLineNumber ?? l.oldLineNumber ?? 1;
                          }
                        }
                      }
                      return 1;
                    },
                    forceOwnSelectionArea: true,
                    child: SeparatedSelectionScope(
                      separator: '\n',
                      isScrollableListRoot: true,
                      child: ListView.builder(
                        key: FileHistoryAndDiffConstants.diffListKey,
                        shrinkWrap: _computedDiff.lines.length <= 24,
                        padding: const EdgeInsets.symmetric(vertical: 4.0),
                        itemCount: _computedDiff.lines.length,
                        itemBuilder: (context, idx) {
                          final line = _computedDiff.lines[idx];
                          return SeparatedSelectionScope(
                            separator: '\n',
                            child: _RevisionDiffLineRow(
                              theme: theme,
                              isDark: isDark,
                              line: line,
                              rowIdx: idx,
                              onComment: () =>
                                  _handleCommentOnDiffLine(context, line, idx),
                            ),
                          );
                        },
                      ),
                    ),
                  ),
          ),
        ],
      ),
    );
  }
}

class _RevisionDiffDragHandle extends StatelessWidget {
  final ThemeData theme;

  const _RevisionDiffDragHandle({required this.theme});

  @override
  Widget build(BuildContext context) {
    return Center(
      child: Container(
        margin: const EdgeInsets.only(top: 8.0, bottom: 4.0),
        width: FileHistoryAndDiffConstants.dragHandleWidth,
        height: FileHistoryAndDiffConstants.dragHandleHeight,
        decoration: BoxDecoration(
          color: theme.colorScheme.onSurfaceVariant.withValues(
            alpha: FileHistoryAndDiffConstants.dragHandleAlpha,
          ),
          borderRadius: BorderRadius.circular(
            FileHistoryAndDiffConstants.dragHandleRadius,
          ),
        ),
      ),
    );
  }
}

class _RevisionDiffHeader extends StatelessWidget {
  final String itemName;
  final int version;
  final String authorLabel;
  final int latestVersion;
  final int additionsCount;
  final int deletionsCount;

  const _RevisionDiffHeader({
    required this.itemName,
    required this.version,
    required this.authorLabel,
    required this.latestVersion,
    required this.additionsCount,
    required this.deletionsCount,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Padding(
      padding: const EdgeInsets.fromLTRB(16.0, 6.0, 16.0, 8.0),
      child: Row(
        children: <Widget>[
          const Icon(
            Icons.difference_rounded,
            size: FileHistoryAndDiffConstants.headerIconSize,
            color: ThemeConstants.rustAccentGlow,
          ),
          const SizedBox(width: 8.0),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Text(
                  '${ComposerAndCardActionConstants.diffPrefix}: $itemName',
                  style: theme.textTheme.titleMedium?.copyWith(
                    fontWeight: FontWeight.w700,
                  ),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                ),
                Text(
                  FileHistoryAndDiffConstants.diffSheetSubtitle(
                    version,
                    authorLabel,
                    latestVersion,
                    additionsCount,
                    deletionsCount,
                  ),
                  style: theme.textTheme.labelSmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                    fontSize: 11.0,
                  ),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                ),
              ],
            ),
          ),
          const SizedBox(width: 8.0),
          IconButton(
            key: FileHistoryAndDiffConstants.diffCloseButtonKey,
            icon: const Icon(
              Icons.close_rounded,
              size: FileHistoryAndDiffConstants.closeIconSize,
            ),
            visualDensity: VisualDensity.compact,
            onPressed: () => Navigator.of(context).pop(),
          ),
        ],
      ),
    );
  }
}

class _RevisionDiffLineRow extends StatelessWidget {
  final ThemeData theme;
  final bool isDark;
  final DiffLine line;
  final int rowIdx;
  final VoidCallback onComment;

  const _RevisionDiffLineRow({
    required this.theme,
    required this.isDark,
    required this.line,
    required this.rowIdx,
    required this.onComment,
  });

  @override
  Widget build(BuildContext context) {
    final (Color bgColor, Color prefixColor, String prefix) =
        _resolveLineColors();
    final oldNumStr = line.oldLineNumber?.toString() ?? '';
    final newNumStr = line.newLineNumber?.toString() ?? '';

    return Container(
      key: FileHistoryAndDiffConstants.diffLineRowKey(rowIdx),
      decoration: BoxDecoration(color: bgColor),
      padding: const EdgeInsets.symmetric(horizontal: 8.0, vertical: 1.5),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          SelectionContainer.disabled(
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                _buildLineNumberBox(oldNumStr),
                const SizedBox(width: 4.0),
                _buildLineNumberBox(newNumStr),
                const SizedBox(width: 6.0),
                SizedBox(
                  width: FileHistoryAndDiffConstants.signPrefixWidth,
                  child: Text(
                    prefix,
                    textAlign: TextAlign.center,
                    style: TextStyle(
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      fontSize:
                          FileHistoryAndDiffConstants.diffLineCodeFontSize,
                      fontWeight: FontWeight.w700,
                      color: prefixColor,
                    ),
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(width: 4.0),
          Expanded(
            child: Text(
              line.content,
              style: const TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: FileHistoryAndDiffConstants.diffLineCodeFontSize,
                height: 1.35,
              ),
            ),
          ),
          SelectionContainer.disabled(child: _buildCommentButton()),
        ],
      ),
    );
  }

  (Color, Color, String) _resolveLineColors() {
    if (line.isAddition) {
      final Color bgColor = isDark
          ? FileHistoryAndDiffConstants.darkAdditionBg.withValues(
              alpha: FileHistoryAndDiffConstants.diffAdditionAlphaDark,
            )
          : FileHistoryAndDiffConstants.lightAdditionBg.withValues(
              alpha: FileHistoryAndDiffConstants.diffAdditionAlphaLight,
            );
      return (bgColor, FileHistoryAndDiffConstants.additionPrefixColor, '+');
    }
    if (line.isDeletion) {
      final Color bgColor = isDark
          ? FileHistoryAndDiffConstants.darkDeletionBg.withValues(
              alpha: FileHistoryAndDiffConstants.diffDeletionAlphaDark,
            )
          : FileHistoryAndDiffConstants.lightDeletionBg.withValues(
              alpha: FileHistoryAndDiffConstants.diffDeletionAlphaLight,
            );
      return (bgColor, FileHistoryAndDiffConstants.deletionPrefixColor, '-');
    }
    return (Colors.transparent, theme.colorScheme.onSurfaceVariant, ' ');
  }

  Widget _buildLineNumberBox(String numStr) {
    return SizedBox(
      width: FileHistoryAndDiffConstants.lineNumberWidth,
      child: Text(
        numStr,
        textAlign: TextAlign.right,
        style: TextStyle(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          fontSize: FileHistoryAndDiffConstants.lineNumberFontSize,
          color: theme.colorScheme.onSurfaceVariant.withValues(alpha: 0.6),
        ),
      ),
    );
  }

  Widget _buildCommentButton() {
    return Material(
      type: MaterialType.transparency,
      child: InkWell(
        key: FileHistoryAndDiffConstants.diffLineCommentButtonKey(rowIdx),
        borderRadius: BorderRadius.circular(4.0),
        onTap: onComment,
        child: Container(
          constraints: const BoxConstraints(
            minWidth: LayoutConstants.buttonHeightTouch,
            minHeight: LayoutConstants.buttonHeightTouch,
          ),
          alignment: Alignment.center,
          padding: const EdgeInsets.all(LayoutConstants.spacingMicro),
          child: Tooltip(
            message: ComposerAndCardActionConstants.addLineCommentTooltip,
            child: Icon(
              Icons.add_comment_outlined,
              size: 14.0,
              color: theme.colorScheme.onSurfaceVariant.withValues(alpha: 0.75),
            ),
          ),
        ),
      ),
    );
  }
}

class _RevisionDiffLineCommentDialog extends StatefulWidget {
  final int targetLineNumber;
  final String fileName;
  final String lineContent;

  const _RevisionDiffLineCommentDialog({
    required this.targetLineNumber,
    required this.fileName,
    required this.lineContent,
  });

  @override
  State<_RevisionDiffLineCommentDialog> createState() =>
      _RevisionDiffLineCommentDialogState();
}

class _RevisionDiffLineCommentDialogState
    extends State<_RevisionDiffLineCommentDialog> {
  late final TextEditingController _textController;

  @override
  void initState() {
    super.initState();
    _textController = TextEditingController();
  }

  @override
  void dispose() {
    _textController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return AlertDialog(
      title: Row(
        children: <Widget>[
          const Icon(Icons.add_comment_rounded, size: 20.0),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              '${ComposerAndCardActionConstants.commentOnLinePrefix}${widget.targetLineNumber} (${widget.fileName})',
              style: const TextStyle(fontSize: 15.0),
            ),
          ),
        ],
      ),
      content: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          Container(
            padding: const EdgeInsets.all(8.0),
            decoration: BoxDecoration(
              color: theme.colorScheme.surfaceContainerHighest
                  .withValues(alpha: 0.4),
              borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
              border: Border.all(
                color: theme.colorScheme.outlineVariant.withValues(alpha: 0.4),
              ),
            ),
            child: Text(
              widget.lineContent.trim().isNotEmpty
                  ? widget.lineContent
                  : ComposerAndCardActionConstants.blankLinePlaceholder,
              maxLines: 3,
              overflow: TextOverflow.ellipsis,
              style: const TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: 11.5,
              ),
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingMedium),
          TextField(
            key: FileHistoryAndDiffConstants.diffLineCommentInputKey,
            controller: _textController,
            autofocus: true,
            maxLines: 3,
            decoration: const InputDecoration(
              hintText: ComposerAndCardActionConstants.diffReviewCommentHint,
            ),
          ),
        ],
      ),
      actions: <Widget>[
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text(StringConstants.cancel),
        ),
        FilledButton(
          key: FileHistoryAndDiffConstants.diffCommentAddToChatButtonKey,
          onPressed: () =>
              Navigator.of(context).pop(_textController.text.trim()),
          child: const Text(ComposerAndCardActionConstants.addToChatAction),
        ),
      ],
    );
  }
}
