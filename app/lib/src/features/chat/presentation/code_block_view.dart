import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/markdown/flm_markdown_ast.dart';
import '../../../core/markdown/flm_markdown_view.dart';
import '../../../core/widgets/flm_commentable_selection_area.dart';
import '../../composer/models/line_review_comment.dart';
import '../../composer/providers/composer_provider.dart';

/// Renders a syntax-highlighted code block with language header, one-click copy,
/// and inline line-level commenting backed by the shared Rust `flm-markdown` highlighter.
class CodeBlockView extends StatelessWidget {
  final String code;
  final String language;
  final List<FlmHighlightedLine>? precomputedLines;
  final String? sourceLabel;

  const CodeBlockView({
    super.key,
    required this.code,
    this.language = '',
    this.precomputedLines,
    this.sourceLabel,
  });

  String get _effectiveLabel {
    final String? explicit = sourceLabel?.trim();
    if (explicit != null && explicit.isNotEmpty) {
      return explicit;
    }
    final String lang = language.trim();
    return lang.isEmpty ? ToolActionConstants.defaultCodeLanguage : lang;
  }

  Widget _buildHighlightedView(
    BuildContext context, {
    required String targetPath,
    required Map<int, List<String>>? lineCommentsByLine,
    required void Function(int lineNumber, String comment)? onLineCommentSubmit,
  }) {
    return Padding(
      padding: const EdgeInsets.symmetric(
        vertical: LayoutConstants.spacingSmall,
      ),
      child: FlmHighlightedCodeView(
        filenameOrLang: language.isEmpty
            ? ToolActionConstants.defaultCodeLanguage
            : language,
        sourceLabel: targetPath,
        code: code,
        precomputedLines: precomputedLines,
        showHeader: true,
        lineCommentsByLine: lineCommentsByLine,
        onLineCommentSubmit: onLineCommentSubmit,
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final String targetPath = _effectiveLabel;
    final ProviderContainer? container =
        FlmCommentableSelectionArea.maybeContainerOf(context);
    if (container == null) {
      return _buildHighlightedView(
        context,
        targetPath: targetPath,
        lineCommentsByLine: null,
        onLineCommentSubmit: null,
      );
    }
    return Consumer(
      builder: (BuildContext consumerContext, WidgetRef ref, Widget? _) {
        final List<LineReviewComment> allComments = ref.watch(
          composerProvider.select((ComposerState state) => state.lineComments),
        );
        final Map<int, List<String>> commentsByLine = <int, List<String>>{};
        for (final LineReviewComment c in allComments) {
          if (LineReviewComment.matchesFilePath(
            c.filePath,
            targetPath,
            targetPath,
          )) {
            commentsByLine
                .putIfAbsent(c.lineNumber, () => <String>[])
                .add(c.comment);
          }
        }
        return _buildHighlightedView(
          consumerContext,
          targetPath: targetPath,
          lineCommentsByLine: commentsByLine.isEmpty ? null : commentsByLine,
          onLineCommentSubmit: (int lineNumber, String commentText) {
            final List<String> rawLines = code.split('\n');
            final String lineSnippet =
                (lineNumber >= 1 && lineNumber <= rawLines.length)
                    ? rawLines[lineNumber - 1]
                    : '';
            FlmCommentableSelectionArea.tryAttachLineComment(
              consumerContext,
              filePath: targetPath,
              lineNumber: lineNumber,
              lineContent: lineSnippet,
              commentText: commentText,
              fullFileSource: code,
            );
          },
        );
      },
    );
  }
}
