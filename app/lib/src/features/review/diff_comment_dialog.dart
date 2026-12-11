import 'package:flutter/material.dart';

import '../../core/constants/layout_constants.dart';
import '../../core/constants/review_constants.dart';
import '../../core/constants/string_constants.dart';
import '../../core/constants/theme_constants.dart';
import '../../core/constants/tool_action_constants.dart';
import '../../core/notifications/modal_gate.dart';
import 'review_models.dart';

/// Displays an interactive modal dialog allowing the user to attach an inline review comment
/// to a specific added, removed, or context diff line.
Future<String?> showDiffAddCommentDialog({
  required BuildContext context,
  required DiffLine line,
  bool preferOldLine = false,
}) {
  return ModalGate.show<String>(
    context: context,
    builder: (ctx) => _DiffAddCommentDialog(
      line: line,
      preferOldLine: preferOldLine,
    ),
  );
}

class _DiffAddCommentDialog extends StatefulWidget {
  final DiffLine line;
  final bool preferOldLine;

  const _DiffAddCommentDialog({
    required this.line,
    this.preferOldLine = false,
  });

  @override
  State<_DiffAddCommentDialog> createState() => _DiffAddCommentDialogState();
}

class _DiffAddCommentDialogState extends State<_DiffAddCommentDialog> {
  final TextEditingController _controller = TextEditingController();

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final int? lineNumber = widget.preferOldLine
        ? (widget.line.oldLineNumber ?? widget.line.newLineNumber)
        : (widget.line.newLineNumber ?? widget.line.oldLineNumber);
    final String trimmedLine = widget.line.text.trim();

    return AlertDialog(
      scrollable: true,
      title: Row(
        children: <Widget>[
          const Icon(
            Icons.add_comment_outlined,
            size: LayoutConstants.iconSizeMedium,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              lineNumber != null
                  ? '${ToolActionConstants.addCommentOnLinePrefix}$lineNumber'
                  : StringConstants.addComment,
              style: const TextStyle(
                fontSize: ReviewConstants.dialogTitleFontSize,
              ),
            ),
          ),
        ],
      ),
      content: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          Container(
            padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
            decoration: BoxDecoration(
              color: Theme.of(context)
                  .colorScheme
                  .surfaceContainerHighest
                  .withValues(alpha: ReviewConstants.dialogSnippetFillAlpha),
              borderRadius: BorderRadius.circular(
                LayoutConstants.radiusSmall,
              ),
            ),
            child: Text(
              trimmedLine.isNotEmpty
                  ? trimmedLine
                  : ToolActionConstants.emptyLinePlaceholder,
              maxLines: ReviewConstants.dialogSnippetMaxLines,
              overflow: TextOverflow.ellipsis,
              style: const TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: LayoutConstants.fontSizeMonospaceSmall,
              ),
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingMedium),
          TextField(
            key: ReviewConstants.diffCommentInputFieldKey,
            controller: _controller,
            autofocus: true,
            maxLines: ReviewConstants.dialogCommentMaxLines,
            decoration: const InputDecoration(
              hintText: ToolActionConstants.reviewFeedbackHint,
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
          key: ReviewConstants.diffCommentSubmitButtonKey,
          onPressed: () => Navigator.of(context).pop(_controller.text.trim()),
          child: const Text(StringConstants.addComment),
        ),
      ],
    );
  }
}
