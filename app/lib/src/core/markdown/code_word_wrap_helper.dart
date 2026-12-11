import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:ferrislm_app/src/core/markdown/flm_markdown_ast.dart';
import 'package:ferrislm_app/src/core/widgets/separated_selection_scope.dart';
import 'package:flutter/material.dart';

part 'code_word_wrap_models.dart';
part 'code_line_comment_widgets.dart';
part 'code_unwrapped_body.dart';

/// Renders soft-wrapped code rows with `↪` continuation gutter markers, hover-activated `+` line comment triggers, and inline comment threads.
class FlmWrappedCodeBody extends StatefulWidget {
  final bool isDark;
  final List<WrappedVisualCodeRow> wrappedRows;
  final double gutterWidth;
  final ValueChanged<int>? onLineCommentTap;
  final void Function(int lineNumber, String comment)? onLineCommentSubmit;
  final Map<int, List<String>>? lineCommentsByLine;

  const FlmWrappedCodeBody({
    super.key,
    required this.isDark,
    required this.wrappedRows,
    required this.gutterWidth,
    this.onLineCommentTap,
    this.onLineCommentSubmit,
    this.lineCommentsByLine,
  });

  @override
  State<FlmWrappedCodeBody> createState() => _FlmWrappedCodeBodyState();
}

class _FlmWrappedCodeBodyState extends State<FlmWrappedCodeBody> {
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
    final List<List<WrappedVisualCodeRow>> logicalLines =
        <List<WrappedVisualCodeRow>>[];
    for (final WrappedVisualCodeRow vRow in widget.wrappedRows) {
      if (logicalLines.isEmpty ||
          logicalLines.last.first.lineNumber != vRow.lineNumber) {
        logicalLines.add(<WrappedVisualCodeRow>[vRow]);
      } else {
        logicalLines.last.add(vRow);
      }
    }

    return SeparatedSelectionScope(
      separator: '\n',
      skipEmpty: false,
      child: Column(
        key: const Key('code_wrapped_body'),
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          for (final List<WrappedVisualCodeRow> lineGroup
              in logicalLines) ...<Widget>[
            if (lineGroup.length == 1)
              _buildWrappedRowItem(theme, lineGroup.first, canComment)
            else
              SeparatedSelectionScope(
                separator: '',
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    for (final WrappedVisualCodeRow vRow in lineGroup)
                      _buildWrappedRowItem(theme, vRow, canComment),
                  ],
                ),
              ),
            if (_inlineComposerLine == lineGroup.first.lineNumber)
              SelectionContainer.disabled(
                child: _InlineLineCommentComposer(
                  lineNumber: lineGroup.first.lineNumber,
                  controller: _inlineController,
                  onSubmit: () => _submitInline(lineGroup.first.lineNumber),
                  onCancel: () => setState(() => _inlineComposerLine = null),
                  onOpenSheet: widget.onLineCommentTap != null
                      ? () {
                          setState(() => _inlineComposerLine = null);
                          widget.onLineCommentTap!(lineGroup.first.lineNumber);
                        }
                      : null,
                ),
              ),
            if (widget.lineCommentsByLine?[lineGroup.first.lineNumber]
                    ?.isNotEmpty ??
                false)
              SelectionContainer.disabled(
                child: _InlineLineCommentsThread(
                  lineNumber: lineGroup.first.lineNumber,
                  comments:
                      widget.lineCommentsByLine![lineGroup.first.lineNumber]!,
                  onAddMore: () => _handlePlusTap(lineGroup.first.lineNumber),
                ),
              ),
          ],
        ],
      ),
    );
  }

  Widget _buildWrappedRowItem(
    ThemeData theme,
    WrappedVisualCodeRow vRow,
    bool canComment,
  ) {
    return MouseRegion(
      onEnter: (_) => setState(() => _hoveredLine = vRow.lineNumber),
      onExit: (_) {
        if (_hoveredLine == vRow.lineNumber) {
          setState(() => _hoveredLine = null);
        }
      },
      child: Container(
        padding: const EdgeInsets.symmetric(vertical: 1.0),
        decoration: (_hoveredLine == vRow.lineNumber ||
                _inlineComposerLine == vRow.lineNumber)
            ? BoxDecoration(
                color: theme.colorScheme.primary.withValues(alpha: 0.06),
                borderRadius: BorderRadius.circular(4.0),
              )
            : (vRow.isContinuation
                ? BoxDecoration(
                    color: ThemeConstants.rustAccentGlow.withValues(
                      alpha: 0.045,
                    ),
                    borderRadius: BorderRadius.circular(3.0),
                  )
                : null),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.center,
          children: <Widget>[
            SelectionContainer.disabled(
              child: SizedBox(
                width: widget.gutterWidth + (canComment ? 20.0 : 0.0),
                child: Row(
                  mainAxisAlignment: MainAxisAlignment.end,
                  children: <Widget>[
                    Expanded(
                      child: vRow.isContinuation
                          ? Align(
                              alignment: Alignment.centerRight,
                              child: Padding(
                                padding: const EdgeInsets.only(top: 2.0),
                                child: Icon(
                                  Icons.subdirectory_arrow_right_rounded,
                                  key: Key(
                                    'code_wrap_gutter_marker_${vRow.lineNumber}_${vRow.subLineIndex}',
                                  ),
                                  size: 12.5,
                                  color:
                                      ThemeConstants.rustAccentGlow.withValues(
                                    alpha: 0.85,
                                  ),
                                ),
                              ),
                            )
                          : Text(
                              '${vRow.lineNumber}',
                              textAlign: TextAlign.right,
                              style: theme.textTheme.bodySmall?.copyWith(
                                fontFamily: ThemeConstants.monospaceFontFamily,
                                fontFamilyFallback:
                                    ThemeConstants.monospaceFontFallback,
                                color: theme.colorScheme.onSurfaceVariant
                                    .withValues(alpha: 0.6),
                                fontSize: 11.5,
                              ),
                            ),
                    ),
                    if (!vRow.isContinuation && canComment) ...<Widget>[
                      const SizedBox(width: 4.0),
                      _LineHoverPlusButton(
                        lineNumber: vRow.lineNumber,
                        isHoveredOrActive: _hoveredLine == vRow.lineNumber ||
                            _inlineComposerLine == vRow.lineNumber,
                        commentCount: widget
                                .lineCommentsByLine?[vRow.lineNumber]?.length ??
                            0,
                        onTap: () => _handlePlusTap(vRow.lineNumber),
                      ),
                    ],
                  ],
                ),
              ),
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(
              child: Text.rich(_buildWrappedRowTextSpan(vRow)),
            ),
          ],
        ),
      ),
    );
  }

  TextSpan _buildWrappedRowTextSpan(WrappedVisualCodeRow vRow) {
    return TextSpan(
      children: <InlineSpan>[
        if (vRow.continuationIndent.isNotEmpty)
          TextSpan(
            text: vRow.continuationIndent,
            style: const TextStyle(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: 12.5,
              height: 1.45,
            ),
          ),
        if (vRow.spans.isEmpty)
          const TextSpan(text: '')
        else
          for (final FlmHighlightSpan span in vRow.spans)
            TextSpan(
              text: span.text,
              style: TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: 12.5,
                height: 1.45,
                color: span.kind.colorForBrightness(
                  isDark: widget.isDark,
                ),
                fontStyle: span.kind.fontStyle,
                fontWeight: span.kind.fontWeight,
              ),
            ),
        if (vRow.hasContinuationBelow)
          WidgetSpan(
            alignment: PlaceholderAlignment.middle,
            child: Padding(
              padding: const EdgeInsets.only(left: 4.0),
              child: Icon(
                Icons.keyboard_return_rounded,
                size: 11.0,
                color: ThemeConstants.rustAccentGlow.withValues(
                  alpha: 0.65,
                ),
              ),
            ),
          ),
      ],
    );
  }
}
