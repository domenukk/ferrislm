part of 'code_word_wrap_helper.dart';

/// Renders unwrapped code lines (`Wrap: OFF`) with a pinned left line-number gutter,
/// horizontal scrolling, and hover-activated `+` line comment triggers.
class FlmUnwrappedCodeBody extends StatefulWidget {
  final bool isDark;
  final List<FlmHighlightedLine> lines;
  final int visibleCount;
  final double gutterWidth;
  final ValueChanged<int>? onLineCommentTap;
  final void Function(int lineNumber, String comment)? onLineCommentSubmit;
  final Map<int, List<String>>? lineCommentsByLine;

  const FlmUnwrappedCodeBody({
    super.key,
    required this.isDark,
    required this.lines,
    required this.visibleCount,
    required this.gutterWidth,
    this.onLineCommentTap,
    this.onLineCommentSubmit,
    this.lineCommentsByLine,
  });

  @override
  State<FlmUnwrappedCodeBody> createState() => _FlmUnwrappedCodeBodyState();
}

class _FlmUnwrappedCodeBodyState extends State<FlmUnwrappedCodeBody> {
  int? _hoveredLine;
  int? _inlineComposerLine;
  final TextEditingController _inlineController = TextEditingController();

  @override
  void dispose() {
    _inlineController.dispose();
    super.dispose();
  }

  void _handlePlusTap(int lineNumber) {
    if (widget.onLineCommentSubmit != null) {
      setState(() {
        if (_inlineComposerLine == lineNumber) {
          _inlineComposerLine = null;
        } else {
          _inlineComposerLine = lineNumber;
          _inlineController.clear();
        }
      });
    } else {
      widget.onLineCommentTap?.call(lineNumber);
    }
  }

  void _submitInline(int lineNumber) {
    final String text = _inlineController.text.trim();
    if (text.isEmpty) return;
    widget.onLineCommentSubmit?.call(lineNumber, text);
    setState(() {
      _inlineComposerLine = null;
      _inlineController.clear();
    });
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool canComment =
        widget.onLineCommentTap != null || widget.onLineCommentSubmit != null;
    final Set<int> splitAfterLines = <int>{
      if (_inlineComposerLine != null &&
          _inlineComposerLine! >= 1 &&
          _inlineComposerLine! <= widget.visibleCount)
        _inlineComposerLine!,
      if (widget.lineCommentsByLine != null)
        for (final MapEntry<int, List<String>> e
            in widget.lineCommentsByLine!.entries)
          if (e.value.isNotEmpty && e.key >= 1 && e.key <= widget.visibleCount)
            e.key,
    };

    if (splitAfterLines.isEmpty) {
      return _buildCodeBand(
        theme: theme,
        canComment: canComment,
        startIdx: 0,
        endIdxExclusive: widget.visibleCount,
        isFirstBand: true,
      );
    }

    final List<int> orderedSplits = splitAfterLines.toList()..sort();
    final List<Widget> children = <Widget>[];
    int bandStart = 0;
    bool isFirst = true;

    for (final int lineNum in orderedSplits) {
      final int endExclusive = lineNum;
      if (endExclusive > bandStart) {
        children.add(
          _buildCodeBand(
            theme: theme,
            canComment: canComment,
            startIdx: bandStart,
            endIdxExclusive: endExclusive,
            isFirstBand: isFirst,
          ),
        );
        isFirst = false;
      }
      if (_inlineComposerLine == lineNum) {
        children.add(
          SelectionContainer.disabled(
            child: _InlineLineCommentComposer(
              lineNumber: lineNum,
              controller: _inlineController,
              onSubmit: () => _submitInline(lineNum),
              onCancel: () => setState(() => _inlineComposerLine = null),
              onOpenSheet: widget.onLineCommentTap != null
                  ? () {
                      setState(() => _inlineComposerLine = null);
                      widget.onLineCommentTap!(lineNum);
                    }
                  : null,
            ),
          ),
        );
      }
      final List<String>? lineComments = widget.lineCommentsByLine?[lineNum];
      if (lineComments != null && lineComments.isNotEmpty) {
        children.add(
          SelectionContainer.disabled(
            child: _InlineLineCommentsThread(
              lineNumber: lineNum,
              comments: lineComments,
              onAddMore: () => _handlePlusTap(lineNum),
            ),
          ),
        );
      }
      bandStart = endExclusive;
    }

    if (bandStart < widget.visibleCount) {
      children.add(
        _buildCodeBand(
          theme: theme,
          canComment: canComment,
          startIdx: bandStart,
          endIdxExclusive: widget.visibleCount,
          isFirstBand: isFirst,
        ),
      );
    }

    return SeparatedSelectionScope(
      separator: '\n',
      skipEmpty: false,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisSize: MainAxisSize.min,
        children: children,
      ),
    );
  }

  Widget _buildCodeBand({
    required ThemeData theme,
    required bool canComment,
    required int startIdx,
    required int endIdxExclusive,
    required bool isFirstBand,
  }) {
    final int count = endIdxExclusive - startIdx;
    return Row(
      key: isFirstBand ? const Key('code_unwrapped_body') : null,
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        SelectionContainer.disabled(
          child: Container(
            width: widget.gutterWidth + (canComment ? 22.0 : 6.0),
            padding: const EdgeInsets.only(right: 6.0),
            decoration: BoxDecoration(
              border: Border(
                right: BorderSide(
                  color:
                      theme.colorScheme.outlineVariant.withValues(alpha: 0.35),
                ),
              ),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.end,
              children: List<Widget>.generate(
                count,
                (int offset) =>
                    _buildGutterRow(theme, startIdx + offset + 1, canComment),
              ),
            ),
          ),
        ),
        const SizedBox(width: 8.0),
        Expanded(
          child: SingleChildScrollView(
            key: isFirstBand ? const Key('code_horizontal_scroll_view') : null,
            scrollDirection: Axis.horizontal,
            child: SeparatedSelectionScope(
              separator: '\n',
              skipEmpty: false,
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: List<Widget>.generate(
                  count,
                  (int offset) => _buildCodeRow(
                    startIdx + offset + 1,
                    widget.lines[startIdx + offset],
                  ),
                ),
              ),
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildGutterRow(ThemeData theme, int lineNum, bool canComment) {
    return MouseRegion(
      onEnter: (_) => setState(() => _hoveredLine = lineNum),
      onExit: (_) {
        if (_hoveredLine == lineNum) {
          setState(() => _hoveredLine = null);
        }
      },
      child: Padding(
        padding: const EdgeInsets.symmetric(vertical: 1.0),
        child: SizedBox(
          height: 18.2,
          child: Row(
            mainAxisAlignment: MainAxisAlignment.end,
            children: <Widget>[
              Text(
                '$lineNum',
                textAlign: TextAlign.right,
                style: theme.textTheme.bodySmall?.copyWith(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  color:
                      theme.colorScheme.onSurfaceVariant.withValues(alpha: 0.6),
                  fontSize: 11.5,
                  height: 1.45,
                ),
              ),
              if (canComment) ...<Widget>[
                const SizedBox(width: 4.0),
                _LineHoverPlusButton(
                  lineNumber: lineNum,
                  isHoveredOrActive:
                      _hoveredLine == lineNum || _inlineComposerLine == lineNum,
                  commentCount:
                      widget.lineCommentsByLine?[lineNum]?.length ?? 0,
                  onTap: () => _handlePlusTap(lineNum),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildCodeRow(int lineNum, FlmHighlightedLine line) {
    return MouseRegion(
      onEnter: (_) => setState(() => _hoveredLine = lineNum),
      onExit: (_) {
        if (_hoveredLine == lineNum) {
          setState(() => _hoveredLine = null);
        }
      },
      child: Padding(
        padding: const EdgeInsets.symmetric(vertical: 1.0),
        child: SizedBox(
          height: 18.2,
          child: Text.rich(
            TextSpan(
              children: line.spans.isEmpty
                  ? const <InlineSpan>[TextSpan(text: '')]
                  : line.spans.map((FlmHighlightSpan span) {
                      final Color color = span.kind.colorForBrightness(
                        isDark: widget.isDark,
                      );
                      return TextSpan(
                        text: span.text,
                        style: TextStyle(
                          fontFamily: ThemeConstants.monospaceFontFamily,
                          fontFamilyFallback:
                              ThemeConstants.monospaceFontFallback,
                          fontSize: 12.5,
                          height: 1.45,
                          color: color,
                          fontStyle: span.kind.fontStyle,
                          fontWeight: span.kind.fontWeight,
                        ),
                      );
                    }).toList(growable: false),
            ),
            softWrap: false,
            overflow: TextOverflow.visible,
          ),
        ),
      ),
    );
  }
}
