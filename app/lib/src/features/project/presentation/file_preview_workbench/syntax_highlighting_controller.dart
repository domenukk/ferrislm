import 'package:flutter/material.dart';

import '../../../../core/constants/rich_editor_constants.dart';
import '../../../../core/markdown/flm_markdown_ast.dart';
import '../../../../core/markdown/rust_markdown_bridge.dart';

class _BaseHighlightSlice {
  final int start;
  final int end;
  final String text;
  final TextStyle style;

  const _BaseHighlightSlice({
    required this.start,
    required this.end,
    required this.text,
    required this.style,
  });
}

typedef _SpanCacheKey = (
  String,
  String,
  bool,
  Color,
  TextStyle?,
  String,
  int,
  int,
  int,
  int,
  int,
  int,
);

/// Live syntax-highlighting [TextEditingController] for the Files `Edit` mode.
/// Tokenizes the buffer via [RustMarkdownBridge.highlightFile] and overlays
/// matching bracket highlights, Find-match tints, and active IME composing
/// underlines while preserving an exact 1:1 UTF-16 code-unit length.
class SyntaxHighlightingTextEditingController extends TextEditingController {
  String filenameOrLang;

  /// Optional search needle highlighted in warm amber inside [buildTextSpan].
  String findQuery;

  /// Optional explicit cursor offset override for matching-bracket highlights.
  /// When `null`, [selection.extentOffset] is used automatically.
  int? cursorOffset;

  _SpanCacheKey? _cachedSpanKey;
  TextSpan? _cachedTextSpan;

  SyntaxHighlightingTextEditingController({
    super.text,
    this.filenameOrLang = '',
    this.findQuery = '',
    this.cursorOffset,
  }) {
    if (!selection.isValid) {
      selection = const TextSelection.collapsed(offset: 0);
    }
  }

  int get effectiveCursorOffset =>
      cursorOffset ?? (selection.isValid ? selection.extentOffset : -1);

  /// Finds the matching `()`, `[]`, or `{}` bracket pair adjacent to [offset].
  /// Returns `(openIndex, closeIndex)` sorted ascending, or `null` when absent.
  static (int, int)? findMatchingBracketPair(String text, int offset) {
    if (text.isEmpty || offset < 0) {
      return null;
    }
    final int? probeIndex = _pickAdjacentBracketIndex(text, offset);
    if (probeIndex == null) {
      return null;
    }
    final int code = text.codeUnitAt(probeIndex);
    final int? closePartner = _closingBracketFor(code);
    if (closePartner != null) {
      int depth = 1;
      for (int i = probeIndex + 1; i < text.length; i++) {
        final int cur = text.codeUnitAt(i);
        if (cur == code) {
          depth++;
        } else if (cur == closePartner) {
          depth--;
          if (depth == 0) {
            return (probeIndex, i);
          }
        }
      }
      return null;
    }
    final int? openPartner = _openingBracketFor(code);
    if (openPartner != null) {
      int depth = 1;
      for (int i = probeIndex - 1; i >= 0; i--) {
        final int cur = text.codeUnitAt(i);
        if (cur == code) {
          depth++;
        } else if (cur == openPartner) {
          depth--;
          if (depth == 0) {
            return (i, probeIndex);
          }
        }
      }
    }
    return null;
  }

  static int? _pickAdjacentBracketIndex(String text, int offset) {
    final int left = offset - 1;
    if (left >= 0 && left < text.length && _isBracket(text.codeUnitAt(left))) {
      return left;
    }
    if (offset >= 0 &&
        offset < text.length &&
        _isBracket(text.codeUnitAt(offset))) {
      return offset;
    }
    return null;
  }

  static bool _isBracket(int code) =>
      _closingBracketFor(code) != null || _openingBracketFor(code) != null;

  static int? _closingBracketFor(int code) => switch (code) {
        0x28 => 0x29, // ( -> )
        0x5B => 0x5D, // [ -> ]
        0x7B => 0x7D, // { -> }
        _ => null,
      };

  static int? _openingBracketFor(int code) => switch (code) {
        0x29 => 0x28, // ) -> (
        0x5D => 0x5B, // ] -> [
        0x7D => 0x7B, // } -> {
        _ => null,
      };

  @override
  TextSpan buildTextSpan({
    required BuildContext context,
    TextStyle? style,
    required bool withComposing,
  }) {
    final ThemeData theme = Theme.of(context);
    final bool isDark = theme.brightness == Brightness.dark;
    final Color primaryColor = theme.colorScheme.primary;
    final String rawText = text;
    if (rawText.isEmpty) {
      return TextSpan(style: style, text: '');
    }

    final (int, int)? bracketPair =
        findMatchingBracketPair(rawText, effectiveCursorOffset);
    final int bracketOpen = bracketPair?.$1 ?? -1;
    final int bracketClose = bracketPair?.$2 ?? -1;

    final int activeSelStart = selection.isValid && !selection.isCollapsed
        ? selection.start.clamp(0, rawText.length)
        : -1;
    final int activeSelEnd = activeSelStart >= 0
        ? selection.end.clamp(activeSelStart, rawText.length)
        : -1;

    final bool hasComposing = withComposing && value.isComposingRangeValid;
    final int compStart =
        hasComposing ? value.composing.start.clamp(0, rawText.length) : -1;
    final int compEnd = hasComposing
        ? value.composing.end.clamp(compStart, rawText.length)
        : -1;

    final _SpanCacheKey cacheKey = (
      rawText,
      filenameOrLang,
      isDark,
      primaryColor,
      style,
      findQuery,
      bracketOpen,
      bracketClose,
      activeSelStart,
      activeSelEnd,
      compStart,
      compEnd,
    );
    if (_cachedSpanKey == cacheKey && _cachedTextSpan != null) {
      return _cachedTextSpan!;
    }

    final List<_BaseHighlightSlice> baseSlices = _buildBaseSlices(
      rawText: rawText,
      isDark: isDark,
      baseStyle: style ?? const TextStyle(),
    );

    final List<(int, int)> findRanges = _collectFindRanges(rawText, findQuery);
    final bool hasOverlays =
        bracketOpen >= 0 || findRanges.isNotEmpty || compStart < compEnd;

    final List<InlineSpan> children;
    if (!hasOverlays) {
      children = baseSlices
          .map(
            (_BaseHighlightSlice slice) => TextSpan(
              text: slice.text,
              style: slice.style,
            ),
          )
          .toList(growable: false);
    } else {
      children = _applyOverlaysToSlices(
        baseSlices: baseSlices,
        findRanges: findRanges,
        bracketOpen: bracketOpen,
        bracketClose: bracketClose,
        activeSelStart: activeSelStart,
        activeSelEnd: activeSelEnd,
        compStart: compStart,
        compEnd: compEnd,
        bracketBg: primaryColor.withValues(
          alpha: isDark
              ? RichEditorConstants.darkBracketMatchAlpha
              : RichEditorConstants.lightBracketMatchAlpha,
        ),
        findBg: isDark
            ? RichEditorConstants.darkFindMatchBg
            : RichEditorConstants.lightFindMatchBg,
        activeFindBg: isDark
            ? RichEditorConstants.darkActiveFindMatchBg
            : RichEditorConstants.lightActiveFindMatchBg,
      );
    }

    final TextSpan built = TextSpan(style: style, children: children);
    _cachedSpanKey = cacheKey;
    _cachedTextSpan = built;
    return built;
  }

  static const int _lfCodeUnit = 0x0A;
  static const int _crCodeUnit = 0x0D;
  static const String _lfTerminator = '\n';
  static const String _crTerminator = '\r';
  static const String _crlfTerminator = '\r\n';

  static String? _lineTerminatorAt(String text, int offset) {
    if (offset >= text.length) {
      return null;
    }
    final int cu = text.codeUnitAt(offset);
    if (cu == _crCodeUnit) {
      if (offset + 1 < text.length &&
          text.codeUnitAt(offset + 1) == _lfCodeUnit) {
        return _crlfTerminator;
      }
      return _crTerminator;
    }
    if (cu == _lfCodeUnit) {
      return _lfTerminator;
    }
    return null;
  }

  static bool _isOnlyLineTerminators(String text, int start) {
    for (int i = start; i < text.length; i++) {
      final int cu = text.codeUnitAt(i);
      if (cu != _lfCodeUnit && cu != _crCodeUnit) {
        return false;
      }
    }
    return true;
  }

  List<_BaseHighlightSlice> _buildBaseSlices({
    required String rawText,
    required bool isDark,
    required TextStyle baseStyle,
  }) {
    final List<FlmHighlightedLine> lines =
        RustMarkdownBridge.highlightFile(filenameOrLang, rawText);
    final List<_BaseHighlightSlice> slices = <_BaseHighlightSlice>[];
    int offset = 0;

    for (int i = 0; i < lines.length; i++) {
      for (final FlmHighlightSpan span in lines[i].spans) {
        if (span.text.isEmpty) {
          continue;
        }
        if (!rawText.startsWith(span.text, offset)) {
          return <_BaseHighlightSlice>[
            _BaseHighlightSlice(
              start: 0,
              end: rawText.length,
              text: rawText,
              style: baseStyle,
            ),
          ];
        }
        final int end = offset + span.text.length;
        slices.add(
          _BaseHighlightSlice(
            start: offset,
            end: end,
            text: span.text,
            style: baseStyle.copyWith(
              color: span.kind.colorForBrightness(isDark: isDark),
              fontStyle: span.kind.fontStyle,
              fontWeight: span.kind.fontWeight,
            ),
          ),
        );
        offset = end;
      }
      final String? terminator = _lineTerminatorAt(rawText, offset);
      if (terminator != null) {
        final int end = offset + terminator.length;
        slices.add(
          _BaseHighlightSlice(
            start: offset,
            end: end,
            text: terminator,
            style: baseStyle,
          ),
        );
        offset = end;
      }
    }

    if (offset < rawText.length && _isOnlyLineTerminators(rawText, offset)) {
      slices.add(
        _BaseHighlightSlice(
          start: offset,
          end: rawText.length,
          text: rawText.substring(offset),
          style: baseStyle,
        ),
      );
      offset = rawText.length;
    }

    if (offset != rawText.length) {
      return <_BaseHighlightSlice>[
        _BaseHighlightSlice(
          start: 0,
          end: rawText.length,
          text: rawText,
          style: baseStyle,
        ),
      ];
    }
    return slices;
  }

  static List<(int, int)> _collectFindRanges(String rawText, String needle) {
    if (needle.isEmpty) {
      return const <(int, int)>[];
    }
    final List<(int, int)> ranges = <(int, int)>[];
    int pos = 0;
    while (pos <= rawText.length - needle.length) {
      final int idx = rawText.indexOf(needle, pos);
      if (idx < 0) {
        break;
      }
      ranges.add((idx, idx + needle.length));
      pos = idx + needle.length;
    }
    return ranges;
  }

  static List<InlineSpan> _applyOverlaysToSlices({
    required List<_BaseHighlightSlice> baseSlices,
    required List<(int, int)> findRanges,
    required int bracketOpen,
    required int bracketClose,
    required int activeSelStart,
    required int activeSelEnd,
    required int compStart,
    required int compEnd,
    required Color bracketBg,
    required Color findBg,
    required Color activeFindBg,
  }) {
    final List<InlineSpan> out = <InlineSpan>[];
    int findIdx = 0;

    for (final _BaseHighlightSlice slice in baseSlices) {
      final int sStart = slice.start;
      final int sEnd = slice.end;
      while (findIdx < findRanges.length && findRanges[findIdx].$2 <= sStart) {
        findIdx++;
      }

      final List<int> cuts = <int>[sStart, sEnd];
      void addCut(int pos) {
        if (pos > sStart && pos < sEnd) {
          cuts.add(pos);
        }
      }

      if (bracketOpen >= 0) {
        addCut(bracketOpen);
        addCut(bracketOpen + 1);
      }
      if (bracketClose >= 0) {
        addCut(bracketClose);
        addCut(bracketClose + 1);
      }
      if (compStart >= 0 && compStart < compEnd) {
        addCut(compStart);
        addCut(compEnd);
      }

      int scan = findIdx;
      while (scan < findRanges.length && findRanges[scan].$1 < sEnd) {
        addCut(findRanges[scan].$1);
        addCut(findRanges[scan].$2);
        scan++;
      }

      cuts.sort();
      int localFindIdx = findIdx;

      for (int c = 0; c < cuts.length - 1; c++) {
        final int segStart = cuts[c];
        final int segEnd = cuts[c + 1];
        if (segStart >= segEnd) {
          continue;
        }
        while (localFindIdx < findRanges.length &&
            findRanges[localFindIdx].$2 <= segStart) {
          localFindIdx++;
        }

        Color? bgColor;
        if (segStart == bracketOpen || segStart == bracketClose) {
          bgColor = bracketBg;
        } else if (localFindIdx < findRanges.length &&
            findRanges[localFindIdx].$1 <= segStart &&
            segEnd <= findRanges[localFindIdx].$2) {
          final (int, int) matchRange = findRanges[localFindIdx];
          final bool isActive =
              matchRange.$1 == activeSelStart && matchRange.$2 == activeSelEnd;
          bgColor = isActive ? activeFindBg : findBg;
        }

        final bool inComposing = compStart >= 0 &&
            compStart < compEnd &&
            segStart >= compStart &&
            segEnd <= compEnd;

        TextStyle segStyle = slice.style;
        if (bgColor != null || inComposing) {
          segStyle = segStyle.copyWith(
            backgroundColor: bgColor ?? segStyle.backgroundColor,
            decoration:
                inComposing ? TextDecoration.underline : segStyle.decoration,
          );
        }

        out.add(
          TextSpan(
            text: slice.text.substring(segStart - sStart, segEnd - sStart),
            style: segStyle,
          ),
        );
      }
    }

    return out;
  }
}
