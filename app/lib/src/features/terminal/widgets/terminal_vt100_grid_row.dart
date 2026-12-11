import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

import '../../../core/constants/terminal_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../models/vt100_models.dart';

/// Measures and caches exact monospace glyph cell metrics via [TextPainter] so cursor placement
/// and pointer-to-cell coordinates never drift across OS fallback fonts or text scale factors.
abstract final class Vt100GlyphMetrics {
  static const double minCellWidth = 4.0;
  static const double lineHeightFactor = 1.34;
  static final Map<int, (double, double)> _cache = <int, (double, double)>{};

  static (double, double) resolve(double scaledFontSize) {
    final int key = (scaledFontSize * 100).round();
    final (double, double)? hit = _cache[key];
    if (hit != null) {
      return hit;
    }
    final TextPainter painter = TextPainter(
      text: TextSpan(
        text: 'MMMMMMMMMM',
        style: TextStyle(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          fontSize: scaledFontSize,
          height: 1.25,
          fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
        ),
      ),
      textDirection: TextDirection.ltr,
      textScaler: TextScaler.noScaling,
      maxLines: 1,
    )..layout();
    final double measuredWidth =
        (painter.width / 10.0).clamp(minCellWidth, scaledFontSize * 2.0);
    final double measuredHeight =
        (scaledFontSize * lineHeightFactor).ceilToDouble();
    painter.dispose();
    final (double, double) metrics = (measuredWidth, measuredHeight);
    if (_cache.length > 32) {
      _cache.clear();
    }
    _cache[key] = metrics;
    return metrics;
  }
}

/// Repaint-isolated single `VT100` row widget caching its built subtree so unchanged rows
/// short-circuit `Element.updateChild` in `O(1)` without rebuilding `RichText` or `RenderParagraph`.
class TerminalVt100RowLine extends StatefulWidget {
  static const Color selectionBg = Color(0x55D96B43);
  static const Color searchMatchBg = Color(0x66E3B341);

  final String sessionId;
  final int rowIndex;
  final List<Vt100Span> spans;
  final double scaledFont;
  final double cellHeight;
  final int? selectionStartCol;
  final int? selectionEndCol;
  final String normalizedSearchQuery;

  const TerminalVt100RowLine({
    super.key,
    required this.sessionId,
    required this.rowIndex,
    required this.spans,
    required this.scaledFont,
    required this.cellHeight,
    this.selectionStartCol,
    this.selectionEndCol,
    this.normalizedSearchQuery = '',
  });

  @override
  State<TerminalVt100RowLine> createState() => _TerminalVt100RowLineState();

  @override
  void debugFillProperties(DiagnosticPropertiesBuilder properties) {
    super.debugFillProperties(properties);
    properties.add(IntProperty('rowIndex', rowIndex));
  }
}

class _TerminalVt100RowLineState extends State<TerminalVt100RowLine> {
  late Widget _cachedSubtree;

  @override
  void initState() {
    super.initState();
    _cachedSubtree = _buildRowWidget();
  }

  @override
  void didUpdateWidget(covariant TerminalVt100RowLine oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.sessionId != widget.sessionId ||
        oldWidget.rowIndex != widget.rowIndex ||
        oldWidget.scaledFont != widget.scaledFont ||
        oldWidget.cellHeight != widget.cellHeight ||
        oldWidget.selectionStartCol != widget.selectionStartCol ||
        oldWidget.selectionEndCol != widget.selectionEndCol ||
        oldWidget.normalizedSearchQuery != widget.normalizedSearchQuery ||
        !listEquals(oldWidget.spans, widget.spans)) {
      _cachedSubtree = _buildRowWidget();
    }
  }

  @override
  Widget build(BuildContext context) => _cachedSubtree;

  Widget _buildRowWidget() {
    return RepaintBoundary(
      child: SizedBox(
        height: widget.cellHeight,
        child: widget.spans.isEmpty
            ? const SizedBox.shrink()
            : RichText(
                key: Key(
                  'terminal_vt100_row_${widget.sessionId}_${widget.rowIndex}',
                ),
                textScaler: TextScaler.noScaling,
                maxLines: 1,
                softWrap: false,
                overflow: TextOverflow.clip,
                text: TextSpan(
                  style: TextStyle(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontSize: widget.scaledFont,
                    height: 1.25,
                    color: TerminalConstants.textPrimary,
                    fontFeatures: const <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                  ),
                  children: _buildStyledSpans(),
                ),
              ),
      ),
    );
  }

  List<InlineSpan> _buildStyledSpans() {
    final bool hasSelection = widget.selectionStartCol != null &&
        widget.selectionEndCol != null &&
        widget.selectionEndCol! > widget.selectionStartCol!;
    final bool hasSearch = widget.normalizedSearchQuery.isNotEmpty;
    if (!hasSelection && !hasSearch) {
      return widget.spans.map(_spanToTextSpan).toList(growable: false);
    }

    final List<int> allRunes = <int>[
      for (final Vt100Span s in widget.spans) ...s.text.runes,
    ];
    final Set<int> searchRuneIndices = <int>{};
    if (hasSearch) {
      final List<int> needleRunes =
          widget.normalizedSearchQuery.runes.toList(growable: false);
      if (needleRunes.isNotEmpty) {
        final List<int> lowerRunes = allRunes
            .map(
              (int r) => String.fromCharCode(r).toLowerCase().runes.first,
            )
            .toList(growable: false);
        for (int i = 0; i <= lowerRunes.length - needleRunes.length; i++) {
          bool matched = true;
          for (int k = 0; k < needleRunes.length; k++) {
            if (lowerRunes[i + k] != needleRunes[k]) {
              matched = false;
              break;
            }
          }
          if (matched) {
            for (int k = 0; k < needleRunes.length; k++) {
              searchRuneIndices.add(i + k);
            }
          }
        }
      }
    }

    final List<InlineSpan> out = <InlineSpan>[];
    int colCursor = 0;
    int runeIndex = 0;
    for (final Vt100Span s in widget.spans) {
      final TextStyle baseStyle = _resolveSpanStyle(s);
      for (final int rune in s.text.runes) {
        final int w = Vt100WireProtocol.runeColumnWidth(rune);
        final int nextCol = colCursor + w;
        final bool inSel = hasSelection &&
            nextCol > widget.selectionStartCol! &&
            colCursor < widget.selectionEndCol!;
        final bool inSearch = searchRuneIndices.contains(runeIndex);
        final Color? highlightBg = inSel
            ? TerminalVt100RowLine.selectionBg
            : (inSearch ? TerminalVt100RowLine.searchMatchBg : null);
        out.add(
          TextSpan(
            text: String.fromCharCode(rune),
            style: highlightBg != null
                ? baseStyle.copyWith(backgroundColor: highlightBg)
                : baseStyle,
          ),
        );
        colCursor = nextCol;
        runeIndex++;
      }
    }
    return out;
  }

  static TextSpan _spanToTextSpan(Vt100Span s) => TextSpan(
        text: s.text,
        style: _resolveSpanStyle(s),
      );

  static TextStyle _resolveSpanStyle(Vt100Span s) {
    Color fg = s.fg.resolve(defaultColor: TerminalConstants.textPrimary);
    Color bg = s.bg.resolve(defaultColor: TerminalConstants.canvasBackground);
    final bool hasExplicitBg = s.bg is! Vt100DefaultColor || s.isInverse;
    if (s.isInverse) {
      final Color tmp = fg;
      fg = bg;
      bg = tmp;
    }
    if (s.isDim) {
      fg = fg.withValues(alpha: 0.65);
    }
    return TextStyle(
      color: fg,
      backgroundColor: hasExplicitBg ? bg : null,
      fontWeight: s.isBold ? FontWeight.w700 : FontWeight.w400,
      fontStyle: s.isItalic ? FontStyle.italic : FontStyle.normal,
      decoration:
          s.isUnderline ? TextDecoration.underline : TextDecoration.none,
    );
  }
}

/// Visual cursor overlay supporting `Block` (`2x` wide over CJK/emoji cells), `Underline`, and `Bar`.
class TerminalVt100CursorOverlay extends StatelessWidget {
  final String sessionId;
  final Vt100CursorShape shape;
  final double cellWidth;
  final double cellHeight;
  final bool isWideCell;
  final bool blinkVisible;

  const TerminalVt100CursorOverlay({
    super.key,
    required this.sessionId,
    required this.shape,
    required this.cellWidth,
    required this.cellHeight,
    this.isWideCell = false,
    this.blinkVisible = true,
  });

  @override
  Widget build(BuildContext context) {
    final double effectiveW = isWideCell ? cellWidth * 2.0 : cellWidth;
    final Widget inner = switch (shape) {
      Vt100CursorShape.block => Container(
          key: Key('terminal_vt100_cursor_$sessionId'),
          width: effectiveW,
          height: cellHeight,
          color: TerminalConstants.shellPrompt.withValues(alpha: 0.55),
        ),
      Vt100CursorShape.underline => SizedBox(
          key: Key('terminal_vt100_cursor_$sessionId'),
          width: effectiveW,
          height: cellHeight,
          child: Align(
            alignment: Alignment.bottomLeft,
            child: SizedBox(
              width: effectiveW,
              height: 2.0,
              child: const ColoredBox(color: TerminalConstants.shellPrompt),
            ),
          ),
        ),
      Vt100CursorShape.bar => SizedBox(
          key: Key('terminal_vt100_cursor_$sessionId'),
          width: 2.0,
          height: cellHeight,
          child: const ColoredBox(color: TerminalConstants.shellPrompt),
        ),
    };
    return Opacity(opacity: blinkVisible ? 1.0 : 0.15, child: inner);
  }
}
