import 'package:flutter/gestures.dart' show VelocityTracker;
import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/rich_editor_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import 'code_editor_completions.dart';
import 'code_language_profile.dart';

/// Insertion mode for a quick symbol chip in [CodeEditorTouchBar].
enum EditorTouchSymbolMode {
  insertPlain,
  wrapOrPair,
  markdownLink,
}

/// Strongly-typed symbol key descriptor for [CodeEditorTouchBar].
@immutable
class EditorTouchSymbol {
  final String id;
  final String label;
  final String open;
  final String close;
  final EditorTouchSymbolMode mode;
  final String tooltip;

  const EditorTouchSymbol({
    required this.id,
    required this.label,
    required this.open,
    this.close = '',
    required this.mode,
    required this.tooltip,
  });
}

/// Applies [symbol] to [value]: wraps active selection for paired delimiters
/// or inserts the pair with the caret placed inside.
TextEditingValue applyEditorTouchSymbol(
  TextEditingValue value,
  EditorTouchSymbol symbol,
) {
  final String text = value.text;
  final int start = value.selection.isValid
      ? value.selection.start.clamp(0, text.length)
      : text.length;
  final int end = value.selection.isValid
      ? value.selection.end.clamp(start, text.length)
      : text.length;
  final String selected = text.substring(start, end);

  return switch (symbol.mode) {
    EditorTouchSymbolMode.insertPlain => TextEditingValue(
        text: text.replaceRange(start, end, symbol.open),
        selection: TextSelection.collapsed(offset: start + symbol.open.length),
      ),
    EditorTouchSymbolMode.wrapOrPair => start == end
        ? TextEditingValue(
            text:
                text.replaceRange(start, end, '${symbol.open}${symbol.close}'),
            selection:
                TextSelection.collapsed(offset: start + symbol.open.length),
          )
        : TextEditingValue(
            text: text.replaceRange(
              start,
              end,
              '${symbol.open}$selected${symbol.close}',
            ),
            selection: TextSelection.collapsed(
              offset: start +
                  symbol.open.length +
                  selected.length +
                  symbol.close.length,
            ),
          ),
    EditorTouchSymbolMode.markdownLink => start == end
        ? TextEditingValue(
            text: text.replaceRange(start, end, '[]()'),
            selection: TextSelection.collapsed(offset: start + 1),
          )
        : TextEditingValue(
            text: text.replaceRange(start, end, '[$selected]()'),
            selection: TextSelection.collapsed(
              offset: start + 1 + selected.length + 2,
            ),
          ),
  };
}

/// Nudges the editor caret by [delta] UTF-16 code units, collapsing any
/// active selection toward the movement edge first.
TextEditingValue nudgeEditorCaret(TextEditingValue value, int delta) {
  final String text = value.text;
  if (!value.selection.isValid) {
    return value.copyWith(selection: const TextSelection.collapsed(offset: 0));
  }
  final int start = value.selection.start.clamp(0, text.length);
  final int end = value.selection.end.clamp(start, text.length);
  if (start != end) {
    return value.copyWith(
      selection: TextSelection.collapsed(offset: delta < 0 ? start : end),
    );
  }
  final int target = (start + delta).clamp(0, text.length);
  return value.copyWith(
    selection: TextSelection.collapsed(offset: target),
  );
}

/// Returns the language-tailored quick symbol chips for [profile].
List<EditorTouchSymbol> editorTouchSymbolsForProfile(
  CodeLanguageProfile profile,
) {
  return switch (profile.touchSymbolGroup) {
    CodeTouchSymbolGroup.python => _pythonSymbols,
    CodeTouchSymbolGroup.html => _htmlSymbols,
    CodeTouchSymbolGroup.markdown => _markdownSymbols,
    CodeTouchSymbolGroup.braceCode => _braceCodeSymbols,
  };
}

const EditorTouchSymbol _pairParens = EditorTouchSymbol(
  id: 'parens',
  label: '()',
  open: '(',
  close: ')',
  mode: EditorTouchSymbolMode.wrapOrPair,
  tooltip: 'Parentheses ()',
);

const EditorTouchSymbol _pairBrackets = EditorTouchSymbol(
  id: 'brackets',
  label: '[]',
  open: '[',
  close: ']',
  mode: EditorTouchSymbolMode.wrapOrPair,
  tooltip: 'Brackets []',
);

const EditorTouchSymbol _pairBraces = EditorTouchSymbol(
  id: 'braces',
  label: '{}',
  open: '{',
  close: '}',
  mode: EditorTouchSymbolMode.wrapOrPair,
  tooltip: 'Braces {}',
);

const EditorTouchSymbol _pairAngles = EditorTouchSymbol(
  id: 'angles',
  label: '<>',
  open: '<',
  close: '>',
  mode: EditorTouchSymbolMode.wrapOrPair,
  tooltip: 'Angle brackets <>',
);

const EditorTouchSymbol _pairDoubleQuotes = EditorTouchSymbol(
  id: 'dquote',
  label: '""',
  open: '"',
  close: '"',
  mode: EditorTouchSymbolMode.wrapOrPair,
  tooltip: 'Double quotes ""',
);

const EditorTouchSymbol _pairSingleQuotes = EditorTouchSymbol(
  id: 'squote',
  label: "''",
  open: "'",
  close: "'",
  mode: EditorTouchSymbolMode.wrapOrPair,
  tooltip: "Single quotes ''",
);

const EditorTouchSymbol _pairBackticks = EditorTouchSymbol(
  id: 'backtick',
  label: '`',
  open: '`',
  close: '`',
  mode: EditorTouchSymbolMode.wrapOrPair,
  tooltip: 'Inline code ``',
);

const EditorTouchSymbol _pairBold = EditorTouchSymbol(
  id: 'bold',
  label: '**',
  open: '**',
  close: '**',
  mode: EditorTouchSymbolMode.wrapOrPair,
  tooltip: 'Bold **text**',
);

const EditorTouchSymbol _markdownLink = EditorTouchSymbol(
  id: 'md_link',
  label: '[]()',
  open: '[',
  close: ']()',
  mode: EditorTouchSymbolMode.markdownLink,
  tooltip: 'Markdown link []()',
);

const EditorTouchSymbol _plainColon = EditorTouchSymbol(
  id: 'colon',
  label: ':',
  open: ':',
  mode: EditorTouchSymbolMode.insertPlain,
  tooltip: 'Colon :',
);

const EditorTouchSymbol _plainSemicolon = EditorTouchSymbol(
  id: 'semicolon',
  label: ';',
  open: ';',
  mode: EditorTouchSymbolMode.insertPlain,
  tooltip: 'Semicolon ;',
);

const EditorTouchSymbol _plainEquals = EditorTouchSymbol(
  id: 'equals',
  label: '=',
  open: '=',
  mode: EditorTouchSymbolMode.insertPlain,
  tooltip: 'Equals =',
);

const EditorTouchSymbol _plainFatArrow = EditorTouchSymbol(
  id: 'fat_arrow',
  label: '=>',
  open: '=>',
  mode: EditorTouchSymbolMode.insertPlain,
  tooltip: 'Arrow =>',
);

const EditorTouchSymbol _plainUnderscore = EditorTouchSymbol(
  id: 'underscore',
  label: '_',
  open: '_',
  mode: EditorTouchSymbolMode.insertPlain,
  tooltip: 'Underscore _',
);

const EditorTouchSymbol _plainHash = EditorTouchSymbol(
  id: 'hash',
  label: '#',
  open: '#',
  mode: EditorTouchSymbolMode.insertPlain,
  tooltip: 'Hash #',
);

const EditorTouchSymbol _plainSlash = EditorTouchSymbol(
  id: 'slash',
  label: '/',
  open: '/',
  mode: EditorTouchSymbolMode.insertPlain,
  tooltip: 'Slash /',
);

const EditorTouchSymbol _plainLineComment = EditorTouchSymbol(
  id: 'line_comment',
  label: '//',
  open: '//',
  mode: EditorTouchSymbolMode.insertPlain,
  tooltip: 'Comment //',
);

const EditorTouchSymbol _plainMdHeading = EditorTouchSymbol(
  id: 'md_heading',
  label: '# ',
  open: '# ',
  mode: EditorTouchSymbolMode.insertPlain,
  tooltip: 'Heading # ',
);

const EditorTouchSymbol _plainMdChecklist = EditorTouchSymbol(
  id: 'md_checklist',
  label: '- [ ] ',
  open: '- [ ] ',
  mode: EditorTouchSymbolMode.insertPlain,
  tooltip: 'Checklist item - [ ] ',
);

const List<EditorTouchSymbol> _pythonSymbols = <EditorTouchSymbol>[
  _pairParens,
  _pairBrackets,
  _pairBraces,
  _plainColon,
  _plainEquals,
  _plainUnderscore,
  _pairDoubleQuotes,
  _pairSingleQuotes,
  _plainHash,
];

const List<EditorTouchSymbol> _htmlSymbols = <EditorTouchSymbol>[
  _pairAngles,
  _pairDoubleQuotes,
  _plainEquals,
  _plainSlash,
  _pairParens,
  _pairBraces,
];

const List<EditorTouchSymbol> _markdownSymbols = <EditorTouchSymbol>[
  _pairBackticks,
  _pairBold,
  _markdownLink,
  _plainMdHeading,
  _plainMdChecklist,
];

const List<EditorTouchSymbol> _braceCodeSymbols = <EditorTouchSymbol>[
  _pairParens,
  _pairBraces,
  _pairBrackets,
  _plainSemicolon,
  _plainColon,
  _plainEquals,
  _plainFatArrow,
  _plainUnderscore,
  _pairDoubleQuotes,
  _pairBackticks,
  _plainLineComment,
];

/// Compact, borderless single-row scrollable touch accessory bar positioned
/// directly below the editor canvas and above the footer status bar.
class CodeEditorTouchBar extends StatelessWidget {
  final CodeLanguageProfile profile;
  final EditorCompletionItem? activeSuggestion;
  final VoidCallback? onAcceptSuggestion;
  final VoidCallback onTab;
  final VoidCallback onMoveLeft;
  final VoidCallback onMoveRight;
  final ValueChanged<EditorTouchSymbol> onInsertSymbol;

  const CodeEditorTouchBar({
    super.key,
    required this.profile,
    this.activeSuggestion,
    this.onAcceptSuggestion,
    required this.onTab,
    required this.onMoveLeft,
    required this.onMoveRight,
    required this.onInsertSymbol,
  });

  @override
  Widget build(BuildContext context) {
    final ColorScheme colors = Theme.of(context).colorScheme;
    final List<EditorTouchSymbol> symbols =
        editorTouchSymbolsForProfile(profile);
    final EditorCompletionItem? suggestion = activeSuggestion;

    return Container(
      key: RichEditorConstants.touchBarKey,
      height: RichEditorConstants.touchBarHeight,
      decoration: BoxDecoration(
        color: colors.surfaceContainerHigh,
        borderRadius: const BorderRadius.vertical(
          bottom: Radius.circular(LayoutConstants.radiusMedium),
        ),
      ),
      child: SingleChildScrollView(
        scrollDirection: Axis.horizontal,
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingFine,
        ),
        child: Row(
          children: <Widget>[
            if (suggestion != null && onAcceptSuggestion != null) ...<Widget>[
              _TouchBarGhostSuggestionPill(
                item: suggestion,
                onAccept: onAcceptSuggestion!,
              ),
              const SizedBox(width: LayoutConstants.spacingFine),
            ],
            _TouchActionChip(
              key: RichEditorConstants.touchBarActionKey('tab'),
              tooltip: RichEditorConstants.indentTooltip,
              onTap: onTab,
              child: const Text(RichEditorConstants.touchTabLabel),
            ),
            const SizedBox(width: RichEditorConstants.touchBarSpacing),
            _TouchActionChip(
              key: RichEditorConstants.touchBarActionKey('left'),
              tooltip: RichEditorConstants.touchMoveLeftTooltip,
              onTap: onMoveLeft,
              child: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.chevronLeft,
                size: RichEditorConstants.touchKeyIconSize,
                color: colors.onSurfaceVariant,
              ),
            ),
            const SizedBox(width: RichEditorConstants.touchBarSpacing),
            _TouchActionChip(
              key: RichEditorConstants.touchBarActionKey('right'),
              tooltip: RichEditorConstants.touchMoveRightTooltip,
              onTap: onMoveRight,
              child: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.chevronRight,
                size: RichEditorConstants.touchKeyIconSize,
                color: colors.onSurfaceVariant,
              ),
            ),
            const SizedBox(width: LayoutConstants.spacingFine),
            for (int i = 0; i < symbols.length; i++) ...<Widget>[
              if (i > 0)
                const SizedBox(width: RichEditorConstants.touchBarSpacing),
              _TouchActionChip(
                key: RichEditorConstants.touchBarActionKey(symbols[i].id),
                tooltip: symbols[i].tooltip,
                onTap: () => onInsertSymbol(symbols[i]),
                child: Text(symbols[i].label),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

class _TouchBarGhostSuggestionPill extends StatefulWidget {
  final EditorCompletionItem item;
  final VoidCallback onAccept;

  const _TouchBarGhostSuggestionPill({
    required this.item,
    required this.onAccept,
  });

  @override
  State<_TouchBarGhostSuggestionPill> createState() =>
      _TouchBarGhostSuggestionPillState();
}

class _TouchBarGhostSuggestionPillState
    extends State<_TouchBarGhostSuggestionPill> {
  // Raw pointer tracking (via `Listener`) instead of a horizontal drag
  // recognizer, so the pill never steals the gesture arena from the
  // surrounding horizontally scrolling touch bar: swiping left still scrolls,
  // and a right swipe accepts only when the bar itself did not scroll.
  int? _activePointer;
  double _downX = 0.0;
  double _dragDx = 0.0;
  double? _downScrollPixels;
  VelocityTracker? _velocityTracker;

  double? _currentScrollPixels() {
    final ScrollPosition? position = Scrollable.maybeOf(context)?.position;
    return (position != null && position.hasPixels) ? position.pixels : null;
  }

  void _handlePointerDown(PointerDownEvent event) {
    if (_activePointer != null) return;
    _activePointer = event.pointer;
    _downX = event.position.dx;
    _downScrollPixels = _currentScrollPixels();
    _velocityTracker = VelocityTracker.withKind(event.kind)
      ..addPosition(event.timeStamp, event.position);
  }

  void _handlePointerMove(PointerMoveEvent event) {
    if (event.pointer != _activePointer) return;
    _velocityTracker?.addPosition(event.timeStamp, event.position);
    final double? startPixels = _downScrollPixels;
    final double? nowPixels = _currentScrollPixels();
    final bool barScrolling = startPixels != null &&
        nowPixels != null &&
        (nowPixels - startPixels).abs() > 0.5;
    final double next = barScrolling ? 0.0 : event.position.dx - _downX;
    if (next != _dragDx) {
      setState(() => _dragDx = next);
    }
  }

  void _handlePointerUp(PointerUpEvent event) {
    if (event.pointer != _activePointer) return;
    _velocityTracker?.addPosition(event.timeStamp, event.position);
    final double velocity =
        _velocityTracker?.getVelocity().pixelsPerSecond.dx ?? 0.0;
    final double dx = event.position.dx - _downX;
    final double? startPixels = _downScrollPixels;
    final double? endPixels = _currentScrollPixels();
    final bool barScrolled = startPixels != null &&
        endPixels != null &&
        (endPixels - startPixels).abs() > 0.5;
    final bool shouldAccept = !barScrolled &&
        dx > 0.0 &&
        (dx >= RichEditorConstants.completionSwipeMinDx ||
            velocity >= RichEditorConstants.completionSwipeMinVelocity);
    _resetTracking();
    if (shouldAccept) {
      widget.onAccept();
    }
  }

  void _handlePointerCancel(PointerCancelEvent event) {
    if (event.pointer != _activePointer) return;
    _resetTracking();
  }

  void _resetTracking() {
    _activePointer = null;
    _downScrollPixels = null;
    _velocityTracker = null;
    if (_dragDx != 0.0) {
      setState(() => _dragDx = 0.0);
    }
  }

  @override
  Widget build(BuildContext context) {
    final ColorScheme colors = Theme.of(context).colorScheme;
    final double visualOffset = _dragDx.clamp(
      0.0,
      RichEditorConstants.completionSwipeMaxVisualOffset,
    );

    return Listener(
      onPointerDown: _handlePointerDown,
      onPointerMove: _handlePointerMove,
      onPointerUp: _handlePointerUp,
      onPointerCancel: _handlePointerCancel,
      child: GestureDetector(
        key: RichEditorConstants.touchBarGhostPillKey,
        behavior: HitTestBehavior.opaque,
        onTap: widget.onAccept,
        child: Transform.translate(
          offset: Offset(visualOffset, 0.0),
          child: Container(
            height: RichEditorConstants.touchKeyHeight,
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingSmall,
            ),
            alignment: Alignment.center,
            decoration: BoxDecoration(
              color: colors.primary.withValues(
                alpha: RichEditorConstants.touchGhostPillAlpha,
              ),
              borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
            ),
            child: Text(
              '${RichEditorConstants.touchGhostPrefix} ${widget.item.label}  ${RichEditorConstants.completionAcceptCue}',
              maxLines: 1,
              style: TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: RichEditorConstants.touchKeyFontSize,
                fontWeight: FontWeight.w700,
                color: colors.primary,
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _TouchActionChip extends StatelessWidget {
  final String tooltip;
  final VoidCallback onTap;
  final Widget child;

  const _TouchActionChip({
    super.key,
    required this.tooltip,
    required this.onTap,
    required this.child,
  });

  @override
  Widget build(BuildContext context) {
    final ColorScheme colors = Theme.of(context).colorScheme;
    return Tooltip(
      message: tooltip,
      child: Material(
        color: colors.surfaceContainerLow.withValues(
          alpha: RichEditorConstants.touchKeyFillAlpha,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        child: InkWell(
          onTap: onTap,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
          child: ConstrainedBox(
            constraints: const BoxConstraints(
              minWidth: RichEditorConstants.touchKeyMinWidth,
              minHeight: RichEditorConstants.touchKeyHeight,
              maxHeight: RichEditorConstants.touchKeyHeight,
            ),
            child: Padding(
              padding: const EdgeInsets.symmetric(
                horizontal: RichEditorConstants.touchKeyHorizontalPadding,
              ),
              child: Center(
                child: DefaultTextStyle(
                  maxLines: 1,
                  style: TextStyle(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontSize: RichEditorConstants.touchKeyFontSize,
                    fontWeight: FontWeight.w600,
                    color: colors.onSurface,
                  ),
                  child: child,
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}
