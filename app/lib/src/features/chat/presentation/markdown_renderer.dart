import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:ferrislm_app/src/core/markdown/flm_markdown_view.dart';
import 'package:flutter/material.dart';

import 'typing_caret.dart';

/// Incremental streaming Markdown parser and renderer.
///
/// Delegates all Markdown parsing, incremental AST segmentation, GFM tables,
/// math, and syntect token highlighting to the pure-Rust `flm-markdown` engine
/// via [FlmMarkdownDocumentView].
class StreamingMarkdownRenderer extends StatelessWidget {
  final String content;
  final bool isStreaming;
  final bool isOnPrimaryBubble;
  final String? groundingSourceText;

  const StreamingMarkdownRenderer({
    super.key,
    required this.content,
    this.isStreaming = false,
    this.isOnPrimaryBubble = false,
    this.groundingSourceText,
  });

  @override
  Widget build(BuildContext context) {
    if (content.isEmpty) {
      if (isStreaming) return const TypingCaret();
      return const SizedBox.shrink();
    }

    return FlmMarkdownDocumentView(
      key: const Key(ToolActionConstants.streamingMarkdownRendererKey),
      markdown: content,
      padding: EdgeInsets.zero,
      scrollable: false,
      isOnPrimaryBubble: isOnPrimaryBubble,
      isStreaming: isStreaming,
      groundingSourceText: groundingSourceText,
    );
  }
}
