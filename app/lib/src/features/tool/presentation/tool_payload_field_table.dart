import 'package:flutter/material.dart';

import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../models/tool_payload_preview.dart';

/// Renders a [ToolPayloadPreview] as a flat `label / value` table.
///
/// Tool arguments, tool results, and the approval bar all show the same
/// payload, so they share one renderer: a key humanized in exactly one place
/// cannot drift between the card that previews a call and the bar that
/// authorizes it. Every value is shown in full (and selectable inside the
/// transcript's `SelectionArea`); a long value is folded to its head with a
/// toggle that reveals the rest, never cut off.
class ToolPayloadFieldTable extends StatelessWidget {
  const ToolPayloadFieldTable({required this.preview, super.key});

  final ToolPayloadPreview preview;

  /// Width reserved for a field label on standard viewports so values line up.
  static const double labelColumnWidth = 112.0;

  /// Compact width reserved for a field label on narrow mobile viewports.
  static const double compactLabelColumnWidth = 72.0;

  static const double _compactViewportBreakpoint = 420.0;

  /// Gap between consecutive field rows.
  static const double rowSpacing = 3.0;

  /// Opacity applied to a label so the value reads as the content.
  static const double _labelOpacity = 0.7;

  /// A value containing this is laid out beneath its label, not beside it.
  static const String _lineBreak = '\n';

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final double effectiveLabelWidth =
        MediaQuery.sizeOf(context).width < _compactViewportBreakpoint
            ? compactLabelColumnWidth
            : labelColumnWidth;
    return switch (preview) {
      ToolPayloadRawText(:final String text) => _buildValue(theme, text),
      ToolPayloadFields(:final List<ToolPayloadField> fields) => Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            for (final ToolPayloadField field in fields)
              Padding(
                padding: const EdgeInsets.only(bottom: rowSpacing),
                child: _buildRow(theme, field, effectiveLabelWidth),
              ),
          ],
        ),
    };
  }

  /// A multi-line value (such as a patch) gets the full width under its label;
  /// a short value sits beside it so the rows read as a table.
  Widget _buildRow(
    ThemeData theme,
    ToolPayloadField field,
    double effectiveLabelWidth,
  ) {
    final Widget label = Text(
      field.label,
      style: theme.textTheme.labelSmall?.copyWith(
        color: theme.colorScheme.onSurfaceVariant.withValues(
          alpha: _labelOpacity,
        ),
      ),
    );
    if (field.value.contains(_lineBreak)) {
      return Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          label,
          const SizedBox(height: rowSpacing),
          _buildValue(theme, field.value),
        ],
      );
    }
    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        SizedBox(width: effectiveLabelWidth, child: label),
        Expanded(child: _buildValue(theme, field.value)),
      ],
    );
  }

  Widget _buildValue(ThemeData theme, String value) {
    final TextStyle? style = theme.textTheme.bodySmall?.copyWith(
      fontFamily: ThemeConstants.monospaceFontFamily,
      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
      color: theme.colorScheme.onSurfaceVariant,
    );
    if (!ToolPayloadPreview.isFoldable(value)) {
      return Text(value, style: style);
    }
    return FoldablePayloadValue(value: value, style: style);
  }
}

/// A long payload value shown folded to its head, with a toggle revealing the full text.
class FoldablePayloadValue extends StatefulWidget {
  const FoldablePayloadValue({required this.value, this.style, super.key});

  /// Full value; never truncated, only folded.
  final String value;

  /// Monospace style shared with the surrounding table.
  final TextStyle? style;

  /// Key of the fold toggle button.
  static const Key toggleKey = Key('tool_payload_value_fold_toggle');

  @override
  State<FoldablePayloadValue> createState() => _FoldablePayloadValueState();
}

class _FoldablePayloadValueState extends State<FoldablePayloadValue> {
  bool _expanded = false;

  @override
  Widget build(BuildContext context) {
    final int lineCount = '\n'.allMatches(widget.value).length + 1;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Text(
          _expanded
              ? widget.value
              : ToolPayloadPreview.foldedPreview(widget.value),
          style: widget.style,
        ),
        TextButton(
          key: FoldablePayloadValue.toggleKey,
          style: TextButton.styleFrom(
            padding: EdgeInsets.zero,
            visualDensity: VisualDensity.compact,
            tapTargetSize: MaterialTapTargetSize.shrinkWrap,
          ),
          onPressed: () => setState(() => _expanded = !_expanded),
          child: Text(
            _expanded
                ? StringConstants.showLessOutput
                : '${StringConstants.showFullValue} '
                    '($lineCount ${StringConstants.linesUnit}, '
                    '${widget.value.length} ${StringConstants.charsUnit})',
          ),
        ),
      ],
    );
  }
}
