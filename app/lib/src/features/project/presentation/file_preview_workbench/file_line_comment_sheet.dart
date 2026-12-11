import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/forward_and_review_comment_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/notifications/notification_coordinator.dart';
import '../../../composer/models/line_review_comment.dart';
import '../../../composer/providers/composer_provider.dart';
import '../../models/project_workspace.dart';

/// Modal bottom sheet and dialog allowing users to anchor review comments to any
/// line of code in a file, sending structured line context into the chat composer.
class FileLineCommentSheet extends ConsumerStatefulWidget {
  final ProjectFileItem item;
  final int initialLineNumber;

  const FileLineCommentSheet({
    super.key,
    required this.item,
    this.initialLineNumber = 1,
  });

  /// Opens the line comment sheet.
  static Future<void> show(
    BuildContext context, {
    required ProjectFileItem item,
    int initialLineNumber = 1,
  }) {
    return showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      useSafeArea: true,
      backgroundColor: Colors.transparent,
      builder: (ctx) => FileLineCommentSheet(
        item: item,
        initialLineNumber: initialLineNumber,
      ),
    );
  }

  @override
  ConsumerState<FileLineCommentSheet> createState() =>
      _FileLineCommentSheetState();
}

class _FileLineCommentSheetState extends ConsumerState<FileLineCommentSheet> {
  late final TextEditingController _commentController;
  late int _selectedLineNumber;
  late final List<String> _fileLines;

  @override
  void initState() {
    super.initState();
    _commentController = TextEditingController();
    _fileLines = widget.item.content?.split('\n') ?? const <String>[];
    final maxLine = _fileLines.isEmpty ? 1 : _fileLines.length;
    _selectedLineNumber = widget.initialLineNumber.clamp(1, maxLine);
  }

  @override
  void dispose() {
    _commentController.dispose();
    super.dispose();
  }

  String get _currentLineSnippet {
    if (_fileLines.isEmpty) return '';
    final idx = _selectedLineNumber - 1;
    if (idx >= 0 && idx < _fileLines.length) {
      return _fileLines[idx];
    }
    return '';
  }

  void _handleSubmit() {
    final text = _commentController.text.trim();
    if (text.isEmpty) return;

    final comment = LineReviewComment(
      id: 'file_comment_${DateTime.now().microsecondsSinceEpoch}',
      filePath: widget.item.path,
      lineNumber: _selectedLineNumber,
      lineContent: _currentLineSnippet,
      comment: text,
      fullFileSource: widget.item.content,
    );

    ref.read(composerProvider.notifier).addLineComment(comment);
    Navigator.of(context).pop();

    NotificationCoordinator.notifyFromSnackBar(
      context,
      SnackBar(
        content: Text(
          ForwardAndReviewCommentConstants.commentAddedSnackBar(
            widget.item.name,
            _selectedLineNumber,
          ),
        ),
        duration: const Duration(milliseconds: 1800),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final int totalLines = _fileLines.isEmpty ? 1 : _fileLines.length;
    final snippet = _currentLineSnippet;

    return CallbackShortcuts(
      bindings: <ShortcutActivator, VoidCallback>{
        const SingleActivator(LogicalKeyboardKey.enter, control: true):
            _handleSubmit,
        const SingleActivator(LogicalKeyboardKey.enter, meta: true):
            _handleSubmit,
      },
      child: Container(
        key: const Key(ForwardAndReviewCommentConstants.commentSheetKey),
        padding: EdgeInsets.only(
          bottom: MediaQuery.of(context).viewInsets.bottom,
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
        child: Padding(
          padding: const EdgeInsets.fromLTRB(
            ForwardAndReviewCommentConstants.sheetPaddingHorizontal,
            ForwardAndReviewCommentConstants.sheetPaddingTop,
            ForwardAndReviewCommentConstants.sheetPaddingHorizontal,
            ForwardAndReviewCommentConstants.sheetPaddingBottom,
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              const _FileLineCommentDragHandle(),
              _FileLineCommentHeader(itemName: widget.item.name),
              const SizedBox(
                height: ForwardAndReviewCommentConstants.sectionSpacing,
              ),
              _FileLineSelectorRow(
                selectedLineNumber: _selectedLineNumber,
                totalLines: totalLines,
                onPrevLine: _selectedLineNumber > 1
                    ? () => setState(() => _selectedLineNumber -= 1)
                    : null,
                onNextLine: _selectedLineNumber < totalLines
                    ? () => setState(() => _selectedLineNumber += 1)
                    : null,
              ),
              const SizedBox(height: 6.0),
              _FileLineSnippetBox(
                selectedLineNumber: _selectedLineNumber,
                snippet: snippet,
              ),
              const SizedBox(height: 10.0),
              TextField(
                key: const Key(
                  ForwardAndReviewCommentConstants.commentInputFieldKey,
                ),
                controller: _commentController,
                autofocus: true,
                minLines: 2,
                maxLines: 4,
                decoration: InputDecoration(
                  hintText: ForwardAndReviewCommentConstants.commentInputHint,
                  hintStyle: TextStyle(
                    fontSize:
                        ForwardAndReviewCommentConstants.inputHintFontSize,
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                  filled: true,
                  fillColor:
                      theme.colorScheme.surfaceContainerHighest.withValues(
                    alpha: ForwardAndReviewCommentConstants.inputFillAlpha,
                  ),
                ),
              ),
              const SizedBox(height: 12.0),
              _FileLineCommentActions(
                onSubmit: _handleSubmit,
                onCancel: () => Navigator.of(context).pop(),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _FileLineCommentDragHandle extends StatelessWidget {
  const _FileLineCommentDragHandle();

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Center(
      child: Container(
        margin: const EdgeInsets.only(
          bottom: ForwardAndReviewCommentConstants.dragHandleMarginBottom,
        ),
        width: ForwardAndReviewCommentConstants.dragHandleWidth,
        height: ForwardAndReviewCommentConstants.dragHandleHeight,
        decoration: BoxDecoration(
          color: theme.colorScheme.onSurfaceVariant.withValues(alpha: 0.4),
          borderRadius: BorderRadius.circular(
            ForwardAndReviewCommentConstants.dragHandleRadius,
          ),
        ),
      ),
    );
  }
}

class _FileLineCommentHeader extends StatelessWidget {
  final String itemName;

  const _FileLineCommentHeader({required this.itemName});

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Row(
      children: <Widget>[
        Icon(
          Icons.add_comment_rounded,
          size: ForwardAndReviewCommentConstants.headerIconSize,
          color: ThemeConstants.rustAccentGlow,
        ),
        const SizedBox(width: ForwardAndReviewCommentConstants.buttonGap),
        Expanded(
          child: Text(
            ForwardAndReviewCommentConstants.commentHeaderTitle(itemName),
            style: theme.textTheme.titleMedium?.copyWith(
              fontWeight: FontWeight.w700,
              fontSize: ForwardAndReviewCommentConstants.headerTitleFontSize,
            ),
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
          ),
        ),
        IconButton(
          key: const Key(
            ForwardAndReviewCommentConstants.commentCloseButtonKey,
          ),
          icon: const Icon(
            Icons.close_rounded,
            size: ForwardAndReviewCommentConstants.headerIconSize,
          ),
          visualDensity: VisualDensity.compact,
          onPressed: () => Navigator.of(context).pop(),
        ),
      ],
    );
  }
}

class _FileLineSelectorRow extends StatelessWidget {
  final int selectedLineNumber;
  final int totalLines;
  final VoidCallback? onPrevLine;
  final VoidCallback? onNextLine;

  const _FileLineSelectorRow({
    required this.selectedLineNumber,
    required this.totalLines,
    required this.onPrevLine,
    required this.onNextLine,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Row(
      children: <Widget>[
        Text(
          ForwardAndReviewCommentConstants.lineNumberLabel,
          style: theme.textTheme.bodySmall?.copyWith(
            fontWeight: FontWeight.w600,
          ),
        ),
        const SizedBox(width: ForwardAndReviewCommentConstants.buttonGap),
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 8.0, vertical: 2.0),
          decoration: BoxDecoration(
            color: theme.colorScheme.surfaceContainerHighest,
            borderRadius: BorderRadius.circular(
              ForwardAndReviewCommentConstants.lineNavBadgeRadius,
            ),
          ),
          child: Text(
            ForwardAndReviewCommentConstants.lineIndicatorText(
              selectedLineNumber,
              totalLines,
            ),
            style: const TextStyle(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontWeight: FontWeight.w700,
              fontSize: ForwardAndReviewCommentConstants.lineBadgeFontSize,
            ),
          ),
        ),
        const SizedBox(width: ForwardAndReviewCommentConstants.buttonGap),
        IconButton(
          key: const Key(
            ForwardAndReviewCommentConstants.commentPrevLineButtonKey,
          ),
          icon: const Icon(
            Icons.arrow_upward_rounded,
            size: ForwardAndReviewCommentConstants.lineNavIconSize,
          ),
          constraints: const BoxConstraints(minWidth: 36.0, minHeight: 36.0),
          visualDensity: VisualDensity.compact,
          tooltip: ForwardAndReviewCommentConstants.previousLineTooltip,
          onPressed: onPrevLine,
        ),
        IconButton(
          key: const Key(
            ForwardAndReviewCommentConstants.commentNextLineButtonKey,
          ),
          icon: const Icon(
            Icons.arrow_downward_rounded,
            size: ForwardAndReviewCommentConstants.lineNavIconSize,
          ),
          constraints: const BoxConstraints(minWidth: 36.0, minHeight: 36.0),
          visualDensity: VisualDensity.compact,
          tooltip: ForwardAndReviewCommentConstants.nextLineTooltip,
          onPressed: onNextLine,
        ),
      ],
    );
  }
}

class _FileLineSnippetBox extends StatelessWidget {
  final int selectedLineNumber;
  final String snippet;

  const _FileLineSnippetBox({
    required this.selectedLineNumber,
    required this.snippet,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Container(
      padding: const EdgeInsets.all(8.0),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: ForwardAndReviewCommentConstants.backgroundAlpha,
        ),
        borderRadius: BorderRadius.circular(
          ForwardAndReviewCommentConstants.codeSnippetRadius,
        ),
        border: Border.all(
          color: theme.colorScheme.outlineVariant.withValues(alpha: 0.4),
        ),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Text(
            '$selectedLineNumber',
            style: TextStyle(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: ForwardAndReviewCommentConstants.monospaceCodeFontSize,
              color: theme.colorScheme.onSurfaceVariant.withValues(alpha: 0.6),
            ),
          ),
          const SizedBox(width: ForwardAndReviewCommentConstants.buttonGap),
          Expanded(
            child: Text(
              snippet.trim().isNotEmpty
                  ? snippet
                  : ForwardAndReviewCommentConstants.blankLinePlaceholder,
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
              style: const TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize:
                    ForwardAndReviewCommentConstants.monospaceCodeFontSize,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _FileLineCommentActions extends StatelessWidget {
  final VoidCallback onSubmit;
  final VoidCallback onCancel;

  const _FileLineCommentActions({
    required this.onSubmit,
    required this.onCancel,
  });

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisAlignment: MainAxisAlignment.end,
      children: <Widget>[
        TextButton(
          key: const Key(
            ForwardAndReviewCommentConstants.commentCancelButtonKey,
          ),
          onPressed: onCancel,
          child: const Text(
            ForwardAndReviewCommentConstants.cancelButtonLabel,
          ),
        ),
        const SizedBox(width: ForwardAndReviewCommentConstants.buttonGap),
        FilledButton.icon(
          key: const Key(
            ForwardAndReviewCommentConstants.commentAddToChatButtonKey,
          ),
          icon: const Icon(
            Icons.send_and_archive_rounded,
            size: ForwardAndReviewCommentConstants.actionIconSize,
          ),
          label: const Text(
            ForwardAndReviewCommentConstants.addToChatButtonLabel,
          ),
          style: FilledButton.styleFrom(
            backgroundColor: ThemeConstants.primarySeedColor,
            foregroundColor: Colors.white,
          ),
          onPressed: onSubmit,
        ),
      ],
    );
  }
}
