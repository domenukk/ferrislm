import 'package:flutter/foundation.dart' show setEquals;
import 'package:flutter/material.dart';

import '../../../core/constants/theme_constants.dart';
import '../domain/composer_inline_tokenizer.dart';
import '../models/slash_command.dart';

/// Live syntax-highlighting [TextEditingController] for `ChatComposer`.
///
/// Always emits strict 1:1 UTF-16 [TextSpan] trees (zero [WidgetSpan]s) so
/// native selection, cursor movement, copy/paste, backspace, and IME composing
/// ranges behave identically to a plain [TextField].
class RichComposerTextController extends TextEditingController {
  static const double _slashBgAlphaDark = 0.22;
  static const double _slashBgAlphaLight = 0.14;
  static const double _fileBgAlphaDark = 0.42;
  static const double _fileBgAlphaLight = 0.65;
  static const double _refBgAlphaDark = 0.34;
  static const double _refBgAlphaLight = 0.55;
  static const double _shellBgAlphaDark = 0.22;
  static const double _shellBgAlphaLight = 0.14;
  static const double _quoteBgAlphaDark = 0.18;
  static const double _quoteBgAlphaLight = 0.12;
  static const double _delimiterDimAlpha = 0.50;
  static const int _backtickCodeUnit = 0x60;
  static const int _spaceCodeUnit = 0x20;
  static const int _tabCodeUnit = 0x09;
  static const int _newlineCodeUnit = 0x0A;
  static const int _carriageReturnCodeUnit = 0x0D;
  static const int _minFenceBackticks = 3;
  static const int _doubleDelimiterLen = 2;
  static const int _singleDelimiterLen = 1;

  Set<String> _knownSlashCommandsLower;
  Iterable<SlashCommand>? _lastCatalogRef;
  int _commandsRevision = 0;

  String? _cachedText;
  int _cachedRevision = -1;
  List<ComposerInlineToken> _cachedTokens = const <ComposerInlineToken>[];

  RichComposerTextController({
    super.text,
    Set<String>? knownSlashCommandsLower,
  }) : _knownSlashCommandsLower = knownSlashCommandsLower != null
            ? Set<String>.unmodifiable(knownSlashCommandsLower)
            : ComposerInlineTokenizer.defaultKnownSlashCommandsLower;

  /// Active lowercase slash command set used to style inline `/command` tokens.
  Set<String> get knownSlashCommandsLower => _knownSlashCommandsLower;

  /// Synchronizes [knownSlashCommandsLower] with [commands], skipping work in
  /// O(1) when the exact same catalog instance is passed across rebuilds.
  void updateKnownSlashCommands(
    Iterable<SlashCommand> commands, {
    bool notify = false,
  }) {
    if (identical(commands, _lastCatalogRef)) {
      return;
    }
    _lastCatalogRef = commands;
    final Set<String> next =
        ComposerInlineTokenizer.buildKnownSlashCommandsLower(commands);
    if (setEquals(_knownSlashCommandsLower, next)) {
      return;
    }
    _knownSlashCommandsLower = Set<String>.unmodifiable(next);
    _commandsRevision++;
    if (notify) {
      notifyListeners();
    }
  }

  List<ComposerInlineToken> _tokensFor(String currentText) {
    if (_cachedText == currentText && _cachedRevision == _commandsRevision) {
      return _cachedTokens;
    }
    final List<ComposerInlineToken> parsed = ComposerInlineTokenizer.tokenize(
      currentText,
      knownSlashCommandsLower: _knownSlashCommandsLower,
      includeMarkdownFormatting: true,
    );
    _cachedText = currentText;
    _cachedRevision = _commandsRevision;
    _cachedTokens = parsed;
    return parsed;
  }

  @override
  TextSpan buildTextSpan({
    required BuildContext context,
    TextStyle? style,
    required bool withComposing,
  }) {
    final String currentText = text;
    if (currentText.isEmpty) {
      return TextSpan(style: style, text: currentText);
    }

    final ThemeData theme = Theme.of(context);
    final ColorScheme colorScheme = theme.colorScheme;
    final bool isDark = theme.brightness == Brightness.dark;
    final Color baseFg = style?.color ?? colorScheme.onSurface;
    final Color dimmedDelimiterColor =
        baseFg.withValues(alpha: _delimiterDimAlpha);
    final Color codeBg = isDark
        ? ThemeConstants.darkInlineCodeBg
        : ThemeConstants.lightInlineCodeBg;
    final Color codeFg = isDark
        ? ThemeConstants.darkInlineCodeFg
        : ThemeConstants.lightInlineCodeFg;

    final bool hasValidComposing = withComposing &&
        value.isComposingRangeValid &&
        value.composing.start >= 0 &&
        value.composing.end <= currentText.length &&
        value.composing.start < value.composing.end;
    final int compStart = hasValidComposing ? value.composing.start : -1;
    final int compEnd = hasValidComposing ? value.composing.end : -1;

    final List<ComposerInlineToken> tokens = _tokensFor(currentText);
    final List<InlineSpan> children = <InlineSpan>[];

    void pushSlice(int start, int end, TextStyle? spanStyle) {
      if (end <= start) return;
      if (!hasValidComposing || end <= compStart || start >= compEnd) {
        children.add(
          TextSpan(
            text: currentText.substring(start, end),
            style: spanStyle,
          ),
        );
        return;
      }
      if (start < compStart) {
        children.add(
          TextSpan(
            text: currentText.substring(start, compStart),
            style: spanStyle,
          ),
        );
      }
      final int overlapStart = start > compStart ? start : compStart;
      final int overlapEnd = end < compEnd ? end : compEnd;
      children.add(
        TextSpan(
          text: currentText.substring(overlapStart, overlapEnd),
          style: _withComposingUnderline(spanStyle),
        ),
      );
      if (end > compEnd) {
        children.add(
          TextSpan(
            text: currentText.substring(compEnd, end),
            style: spanStyle,
          ),
        );
      }
    }

    for (final ComposerInlineToken token in tokens) {
      switch (token.kind) {
        case ComposerInlineTokenKind.plain:
          pushSlice(token.start, token.end, null);
        case ComposerInlineTokenKind.slashCommand:
          pushSlice(
            token.start,
            token.end,
            TextStyle(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontWeight: FontWeight.w700,
              color: colorScheme.primary,
              background: Paint()
                ..color = colorScheme.primary.withValues(
                  alpha: isDark ? _slashBgAlphaDark : _slashBgAlphaLight,
                ),
            ),
          );
        case ComposerInlineTokenKind.fileMention:
          pushSlice(
            token.start,
            token.end,
            TextStyle(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontWeight: FontWeight.w600,
              color: isDark
                  ? colorScheme.onSecondaryContainer
                  : colorScheme.onSurface,
              background: Paint()
                ..color = colorScheme.secondaryContainer.withValues(
                  alpha: isDark ? _fileBgAlphaDark : _fileBgAlphaLight,
                ),
            ),
          );
        case ComposerInlineTokenKind.trajectoryRef:
          pushSlice(
            token.start,
            token.end,
            TextStyle(
              fontWeight: FontWeight.w600,
              color: isDark
                  ? colorScheme.onTertiaryContainer
                  : colorScheme.tertiary,
              background: Paint()
                ..color = colorScheme.tertiaryContainer.withValues(
                  alpha: isDark ? _refBgAlphaDark : _refBgAlphaLight,
                ),
            ),
          );
        case ComposerInlineTokenKind.inlineCode:
          _emitInlineCodeSlices(
            token: token,
            codeBg: codeBg,
            codeFg: codeFg,
            pushSlice: pushSlice,
          );
        case ComposerInlineTokenKind.fencedCode:
          _emitFencedCodeSlices(
            token: token,
            codeBg: codeBg,
            codeFg: codeFg,
            pushSlice: pushSlice,
          );
        case ComposerInlineTokenKind.blockquote:
          pushSlice(
            token.start,
            token.end,
            TextStyle(
              fontStyle: FontStyle.italic,
              color: colorScheme.onSurfaceVariant,
            ),
          );
        case ComposerInlineTokenKind.bold:
          _emitDelimitedSlices(
            token: token,
            delimiterLen: _doubleDelimiterLen,
            delimiterStyle: TextStyle(color: dimmedDelimiterColor),
            innerStyle: const TextStyle(fontWeight: FontWeight.w700),
            pushSlice: pushSlice,
          );
        case ComposerInlineTokenKind.strikethrough:
          _emitDelimitedSlices(
            token: token,
            delimiterLen: _doubleDelimiterLen,
            delimiterStyle: TextStyle(color: dimmedDelimiterColor),
            innerStyle: const TextStyle(decoration: TextDecoration.lineThrough),
            pushSlice: pushSlice,
          );
        case ComposerInlineTokenKind.italic:
          _emitDelimitedSlices(
            token: token,
            delimiterLen: _singleDelimiterLen,
            delimiterStyle: TextStyle(color: dimmedDelimiterColor),
            innerStyle: const TextStyle(fontStyle: FontStyle.italic),
            pushSlice: pushSlice,
          );
        case ComposerInlineTokenKind.inlineShell:
          pushSlice(
            token.start,
            token.end,
            TextStyle(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontWeight: FontWeight.w800,
              color: colorScheme.primary,
              background: Paint()
                ..color = colorScheme.primary.withValues(
                  alpha: isDark ? _shellBgAlphaDark : _shellBgAlphaLight,
                ),
            ),
          );
        case ComposerInlineTokenKind.trajectoryQuote:
          pushSlice(
            token.start,
            token.end,
            TextStyle(
              fontStyle: FontStyle.italic,
              color: colorScheme.primary,
              background: Paint()
                ..color = colorScheme.primary.withValues(
                  alpha: isDark ? _quoteBgAlphaDark : _quoteBgAlphaLight,
                ),
            ),
          );
      }
    }

    return TextSpan(style: style, children: children);
  }

  static void _emitDelimitedSlices({
    required ComposerInlineToken token,
    required int delimiterLen,
    required TextStyle delimiterStyle,
    required TextStyle innerStyle,
    required void Function(int start, int end, TextStyle? style) pushSlice,
  }) {
    if (token.length <= delimiterLen * 2) {
      pushSlice(token.start, token.end, innerStyle);
      return;
    }
    pushSlice(token.start, token.start + delimiterLen, delimiterStyle);
    pushSlice(
      token.start + delimiterLen,
      token.end - delimiterLen,
      innerStyle,
    );
    pushSlice(token.end - delimiterLen, token.end, delimiterStyle);
  }

  static void _emitInlineCodeSlices({
    required ComposerInlineToken token,
    required Color codeBg,
    required Color codeFg,
    required void Function(int start, int end, TextStyle? style) pushSlice,
  }) {
    final String raw = token.text;
    int tickLen = 0;
    while (
        tickLen < raw.length && raw.codeUnitAt(tickLen) == _backtickCodeUnit) {
      tickLen++;
    }
    final TextStyle codeStyle = TextStyle(
      fontFamily: ThemeConstants.monospaceFontFamily,
      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
      color: codeFg,
      background: Paint()..color = codeBg,
    );
    if (tickLen == 0 || token.length < tickLen * 2) {
      pushSlice(token.start, token.end, codeStyle);
      return;
    }
    final TextStyle tickStyle = codeStyle.copyWith(
      color: codeFg.withValues(alpha: _delimiterDimAlpha),
    );
    pushSlice(token.start, token.start + tickLen, tickStyle);
    pushSlice(token.start + tickLen, token.end - tickLen, codeStyle);
    pushSlice(token.end - tickLen, token.end, tickStyle);
  }

  static void _emitFencedCodeSlices({
    required ComposerInlineToken token,
    required Color codeBg,
    required Color codeFg,
    required void Function(int start, int end, TextStyle? style) pushSlice,
  }) {
    final String raw = token.text;
    int openTicks = 0;
    while (openTicks < raw.length &&
        raw.codeUnitAt(openTicks) == _backtickCodeUnit) {
      openTicks++;
    }
    final TextStyle codeStyle = TextStyle(
      fontFamily: ThemeConstants.monospaceFontFamily,
      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
      color: codeFg,
      background: Paint()..color = codeBg,
    );
    final TextStyle fenceStyle = codeStyle.copyWith(
      color: codeFg.withValues(alpha: _delimiterDimAlpha),
    );

    if (openTicks < _minFenceBackticks) {
      pushSlice(token.start, token.end, codeStyle);
      return;
    }

    int trailingEnd = raw.length;
    while (trailingEnd > openTicks &&
        (raw.codeUnitAt(trailingEnd - 1) == _spaceCodeUnit ||
            raw.codeUnitAt(trailingEnd - 1) == _tabCodeUnit)) {
      trailingEnd--;
    }
    int closeTickStart = trailingEnd;
    while (closeTickStart > openTicks &&
        raw.codeUnitAt(closeTickStart - 1) == _backtickCodeUnit) {
      closeTickStart--;
    }
    final int closeTickLen = trailingEnd - closeTickStart;
    bool hasClosingFenceLine = false;
    if (closeTickLen >= openTicks) {
      int check = closeTickStart - 1;
      while (check >= openTicks &&
          (raw.codeUnitAt(check) == _spaceCodeUnit ||
              raw.codeUnitAt(check) == _tabCodeUnit)) {
        check--;
      }
      if (check >= openTicks &&
          (raw.codeUnitAt(check) == _newlineCodeUnit ||
              raw.codeUnitAt(check) == _carriageReturnCodeUnit)) {
        hasClosingFenceLine = true;
      }
    }

    pushSlice(token.start, token.start + openTicks, fenceStyle);
    if (hasClosingFenceLine) {
      pushSlice(
        token.start + openTicks,
        token.start + closeTickStart,
        codeStyle,
      );
      pushSlice(token.start + closeTickStart, token.end, fenceStyle);
    } else {
      pushSlice(token.start + openTicks, token.end, codeStyle);
    }
  }

  static TextStyle _withComposingUnderline(TextStyle? base) {
    final TextDecoration? existing = base?.decoration;
    final TextDecoration combined =
        (existing == null || existing == TextDecoration.none)
            ? TextDecoration.underline
            : TextDecoration.combine(<TextDecoration>[
                existing,
                TextDecoration.underline,
              ]);
    return (base ?? const TextStyle()).copyWith(decoration: combined);
  }
}
