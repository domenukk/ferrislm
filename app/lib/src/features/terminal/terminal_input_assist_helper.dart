import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../core/constants/terminal_constants.dart';
import 'models/terminal_models.dart';

/// Strongly-typed symbol quick key rendered in the touch accessory toolbar.
@immutable
class TerminalSymbolKey {
  final String id;
  final String label;
  final String openText;
  final String closeText;
  final String tooltip;

  const TerminalSymbolKey({
    required this.id,
    required this.label,
    required this.openText,
    this.closeText = '',
    required this.tooltip,
  });

  /// Whether tapping this symbol wraps the active selection or places the caret between [openText] and [closeText].
  bool get isPair => closeText.isNotEmpty;

  static const List<TerminalSymbolKey> pythonKeys = <TerminalSymbolKey>[
    TerminalSymbolKey(
      id: 'parens',
      label: '()',
      openText: '(',
      closeText: ')',
      tooltip: 'Insert or wrap parentheses ()',
    ),
    TerminalSymbolKey(
      id: 'brackets',
      label: '[]',
      openText: '[',
      closeText: ']',
      tooltip: 'Insert or wrap brackets []',
    ),
    TerminalSymbolKey(
      id: 'braces',
      label: '{}',
      openText: '{',
      closeText: '}',
      tooltip: 'Insert or wrap braces {}',
    ),
    TerminalSymbolKey(
      id: 'colon',
      label: ':',
      openText: ':',
      tooltip: 'Insert colon :',
    ),
    TerminalSymbolKey(
      id: 'equals',
      label: '=',
      openText: '=',
      tooltip: 'Insert equals =',
    ),
    TerminalSymbolKey(
      id: 'underscore',
      label: '_',
      openText: '_',
      tooltip: 'Insert underscore _',
    ),
    TerminalSymbolKey(
      id: 'quotes',
      label: '""',
      openText: '"',
      closeText: '"',
      tooltip: 'Insert or wrap double quotes ""',
    ),
    TerminalSymbolKey(
      id: 'hash',
      label: '#',
      openText: '#',
      tooltip: 'Insert comment #',
    ),
  ];

  static const List<TerminalSymbolKey> shellKeys = <TerminalSymbolKey>[
    TerminalSymbolKey(
      id: 'pipe',
      label: '|',
      openText: '|',
      tooltip: 'Insert pipe |',
    ),
    TerminalSymbolKey(
      id: 'gt',
      label: '>',
      openText: '>',
      tooltip: 'Insert redirect >',
    ),
    TerminalSymbolKey(
      id: 'tilde',
      label: '~',
      openText: '~',
      tooltip: 'Insert home ~',
    ),
    TerminalSymbolKey(
      id: 'slash',
      label: '/',
      openText: '/',
      tooltip: 'Insert slash /',
    ),
    TerminalSymbolKey(
      id: 'dash',
      label: '-',
      openText: '-',
      tooltip: 'Insert dash -',
    ),
    TerminalSymbolKey(
      id: 'quotes',
      label: '""',
      openText: '"',
      closeText: '"',
      tooltip: 'Insert or wrap double quotes ""',
    ),
    TerminalSymbolKey(
      id: 'and',
      label: '&&',
      openText: '&&',
      tooltip: 'Insert logical AND &&',
    ),
  ];

  /// Returns the engine-tailored quick symbol set for [engine].
  static List<TerminalSymbolKey> keysForEngine(TerminalEngineKind engine) =>
      switch (engine) {
        TerminalEngineKind.montyRepl => pythonKeys,
        TerminalEngineKind.sandboxedShell ||
        TerminalEngineKind.ptyHost ||
        TerminalEngineKind.flmBox ||
        TerminalEngineKind.termuxBridge =>
          shellKeys,
      };
}

/// Pure helpers for inline ghost-text suffixes, swipe-right completion gestures,
/// and touch-friendly caret/indent/symbol editing in the terminal input bar.
abstract final class TerminalInputAssistHelper {
  static final RegExp _leadingWhitespaceRegex = RegExp(r'^[ \t]*');
  static const String _newline = '\n';
  static const String _colon = ':';
  static const String _tabChar = '\t';
  static const int _spaceCodeUnit = 0x20;
  static const int _tabCodeUnit = 0x09;

  /// Computes the single-line ghost-text suffix when the caret is collapsed at
  /// `text.length`, there are no newlines, and the selected candidate extends
  /// the token (or full line) ending at the caret.
  ///
  /// Never mutates [text]; returns `null` when no suffix applies.
  static String? computeGhostSuffix(
    String text,
    TextSelection selection,
    TerminalCompletionSnapshot snapshot,
    int selectedIndex,
  ) {
    if (text.isEmpty || text.trim().isEmpty || text.contains(_newline)) {
      return null;
    }
    if (!selection.isValid ||
        !selection.isCollapsed ||
        selection.baseOffset != text.length) {
      return null;
    }
    if (snapshot.candidates.isEmpty) {
      return null;
    }
    final int safeIndex =
        selectedIndex.clamp(0, snapshot.candidates.length - 1);
    final TerminalCompletionCandidate candidate =
        snapshot.candidates[safeIndex];
    final String safeText = TerminalUtf8Bounds.stripLoneSurrogates(text);
    final int totalBytes = TerminalUtf8Bounds.utf8ByteLength(safeText);
    final int startUnit = TerminalUtf8Bounds.utf8ByteToUtf16Offset(
      safeText,
      snapshot.replaceStartByte.clamp(0, totalBytes),
    );
    final int rawEndUnit = TerminalUtf8Bounds.utf8ByteToUtf16Offset(
      safeText,
      snapshot.replaceEndByte.clamp(0, totalBytes),
    );
    final int endUnit = rawEndUnit < startUnit ? startUnit : rawEndUnit;
    if (endUnit != safeText.length) {
      return null;
    }
    final String replacedToken = safeText.substring(startUnit, endUnit);
    final String cleanInsert =
        TerminalUtf8Bounds.stripLoneSurrogates(candidate.insertText);
    if (cleanInsert.isEmpty ||
        cleanInsert.contains(_newline) ||
        cleanInsert.length <= replacedToken.length) {
      return null;
    }
    if (!cleanInsert.startsWith(replacedToken)) {
      return null;
    }
    return cleanInsert.substring(replacedToken.length);
  }

  /// Returns `true` when a horizontal drag delta or fling velocity crosses the
  /// swipe-right-to-accept threshold.
  static bool isSwipeRightAccept({
    required double dragDeltaX,
    double? primaryVelocity,
  }) =>
      dragDeltaX >= TerminalConstants.ghostSwipeMinDistancePx ||
      (primaryVelocity ?? 0.0) >=
          TerminalConstants.ghostSwipeMinVelocityPxPerSec;

  /// Nudges the caret in [controller] by one Unicode scalar left (`delta < 0`)
  /// or right (`delta > 0`), collapsing active selections to the matching edge.
  static void nudgeCaret(TextEditingController controller, int delta) {
    if (delta == 0) {
      return;
    }
    final String text = controller.text;
    final TextSelection sel = controller.selection.isValid
        ? controller.selection
        : TextSelection.collapsed(offset: text.length);
    if (!sel.isCollapsed) {
      final int edge = TerminalUtf8Bounds.clampUtf16Offset(
        text,
        delta < 0 ? sel.start : sel.end,
      );
      controller.selection = TextSelection.collapsed(offset: edge);
      return;
    }
    final int current =
        TerminalUtf8Bounds.clampUtf16Offset(text, sel.baseOffset);
    int next = current;
    if (delta < 0 && current > 0) {
      next = current - 1;
      if (next > 0 &&
          TerminalUtf8Bounds.isLowSurrogate(text.codeUnitAt(next)) &&
          TerminalUtf8Bounds.isHighSurrogate(text.codeUnitAt(next - 1))) {
        next -= 1;
      }
    } else if (delta > 0 && current < text.length) {
      next = current + 1;
      if (next < text.length &&
          TerminalUtf8Bounds.isHighSurrogate(text.codeUnitAt(current)) &&
          TerminalUtf8Bounds.isLowSurrogate(text.codeUnitAt(next))) {
        next += 1;
      }
    }
    controller.selection = TextSelection.collapsed(offset: next);
  }

  /// Inserts a newline preserving the current line's indentation and adding an
  /// extra 4-space indent after a trailing `:` in Python mode.
  static void insertIndentedNewline(
    TextEditingController controller, {
    required bool isPython,
  }) {
    final String text = controller.text;
    final TextSelection sel = controller.selection.isValid
        ? controller.selection
        : TextSelection.collapsed(offset: text.length);
    final int start = TerminalUtf8Bounds.clampUtf16Offset(text, sel.start);
    final int rawEnd = TerminalUtf8Bounds.clampUtf16Offset(text, sel.end);
    final int end = rawEnd < start ? start : rawEnd;
    final int lineStart =
        start > 0 ? text.lastIndexOf(_newline, start - 1) + 1 : 0;
    final String currentLine = text.substring(lineStart, start);
    String indent = _leadingWhitespaceRegex.stringMatch(currentLine) ?? '';
    if (isPython && currentLine.trimRight().endsWith(_colon)) {
      indent = '$indent${TerminalConstants.pythonIndentUnit}';
    }
    final String insert = '$_newline$indent';
    controller.value = TextEditingValue(
      text: text.replaceRange(start, end, insert),
      selection: TextSelection.collapsed(offset: start + insert.length),
    );
  }

  /// Removes up to 4 leading spaces (or 1 leading tab) from the caret's line.
  static void dedentCurrentLine(TextEditingController controller) {
    final String text = controller.text;
    if (text.isEmpty) {
      return;
    }
    final TextSelection sel = controller.selection.isValid
        ? controller.selection
        : TextSelection.collapsed(offset: text.length);
    final int start = TerminalUtf8Bounds.clampUtf16Offset(text, sel.start);
    final int rawEnd = TerminalUtf8Bounds.clampUtf16Offset(text, sel.end);
    final int end = rawEnd < start ? start : rawEnd;
    final int lineStart =
        start > 0 ? text.lastIndexOf(_newline, start - 1) + 1 : 0;
    if (lineStart >= text.length) {
      return;
    }
    int removeCount = 0;
    if (text.codeUnitAt(lineStart) == _tabCodeUnit) {
      removeCount = _tabChar.length;
    } else {
      while (removeCount < TerminalConstants.pythonIndentWidth &&
          lineStart + removeCount < text.length &&
          text.codeUnitAt(lineStart + removeCount) == _spaceCodeUnit) {
        removeCount++;
      }
    }
    if (removeCount == 0) {
      return;
    }
    final String nextText =
        text.replaceRange(lineStart, lineStart + removeCount, '');
    int adjustOffset(int raw) {
      if (raw <= lineStart) {
        return raw;
      }
      final int shifted = raw - removeCount;
      return shifted < lineStart ? lineStart : shifted;
    }

    controller.value = TextEditingValue(
      text: nextText,
      selection: TextSelection(
        baseOffset: adjustOffset(start),
        extentOffset: adjustOffset(end),
      ),
    );
  }

  /// Inserts [symbolKey] into [controller], wrapping any active selection or
  /// placing the collapsed caret strictly inside paired delimiters.
  static void applySymbolKey(
    TextEditingController controller,
    TerminalSymbolKey symbolKey,
  ) {
    final String text = controller.text;
    final TextSelection sel = controller.selection.isValid
        ? controller.selection
        : TextSelection.collapsed(offset: text.length);
    final int start = TerminalUtf8Bounds.clampUtf16Offset(text, sel.start);
    final int rawEnd = TerminalUtf8Bounds.clampUtf16Offset(text, sel.end);
    final int end = rawEnd < start ? start : rawEnd;
    final String selected = text.substring(start, end);
    final String replacement =
        '${symbolKey.openText}$selected${symbolKey.closeText}';
    final int innerStart = start + symbolKey.openText.length;
    final TextSelection nextSelection = symbolKey.isPair && selected.isNotEmpty
        ? TextSelection(
            baseOffset: innerStart,
            extentOffset: innerStart + selected.length,
          )
        : TextSelection.collapsed(offset: innerStart);
    controller.value = TextEditingValue(
      text: text.replaceRange(start, end, replacement),
      selection: nextSelection,
    );
  }
}

enum _SmartLexicalContext {
  code,
  singleQuote,
  doubleQuote,
  tripleSingleQuote,
  tripleDoubleQuote,
  comment,
}

/// Interactive single-character delimiter auto-closer (`()`, `[]`, `{}`, `""`,
/// `''`), closing-delimiter skip-over, and empty-pair Backspace remover.
///
/// Only activates on single-character non-composing edits so multi-character
/// pastes, programmatic text edits, and IME composing sessions pass through
/// untouched.
class TerminalSmartInputFormatter extends TextInputFormatter {
  final bool isPython;

  const TerminalSmartInputFormatter({required this.isPython});

  static const Map<String, String> _openToClose = <String, String>{
    '(': ')',
    '[': ']',
    '{': '}',
    '"': '"',
    "'": "'",
  };

  static const Set<String> _closingDelimiters = <String>{
    ')',
    ']',
    '}',
    '"',
    "'",
  };

  static const Set<String> _bracketAllowedNext = <String>{
    ' ',
    '\t',
    '\n',
    '\r',
    ')',
    ']',
    '}',
    ',',
    ':',
    ';',
  };

  static const Set<String> _pythonStringPrefixes = <String>{
    'f',
    'F',
    'r',
    'R',
    'b',
    'B',
    'u',
    'U',
  };

  @override
  TextEditingValue formatEditUpdate(
    TextEditingValue oldValue,
    TextEditingValue newValue,
  ) {
    if (oldValue.isComposingRangeValid || newValue.isComposingRangeValid) {
      return newValue;
    }
    if (!oldValue.selection.isValid ||
        !newValue.selection.isValid ||
        !oldValue.selection.isCollapsed ||
        !newValue.selection.isCollapsed) {
      return newValue;
    }
    final String oldText = oldValue.text;
    final String newText = newValue.text;
    final int oldCaret = oldValue.selection.baseOffset;
    final int newCaret = newValue.selection.baseOffset;

    if (newText.length == oldText.length + 1 && newCaret == oldCaret + 1) {
      return _handleSingleInsert(oldText, newText, oldCaret, newValue);
    }
    if (oldText.length == newText.length + 1 && newCaret == oldCaret - 1) {
      return _handleSingleBackspace(oldText, newText, newCaret, newValue);
    }
    return newValue;
  }

  TextEditingValue _handleSingleInsert(
    String oldText,
    String newText,
    int insertAt,
    TextEditingValue fallback,
  ) {
    if (insertAt < 0 || insertAt > oldText.length) {
      return fallback;
    }
    final String prefix = oldText.substring(0, insertAt);
    final String suffix = oldText.substring(insertAt);
    if (!newText.startsWith(prefix) || !newText.endsWith(suffix)) {
      return fallback;
    }
    final String inserted = newText[insertAt];
    final String? nextChar = suffix.isNotEmpty ? suffix[0] : null;
    final _SmartLexicalContext ctx = _lexicalContextAt(
      oldText,
      insertAt,
      isPython: isPython,
    );
    if (ctx == _SmartLexicalContext.comment) {
      return fallback;
    }
    final bool escaped = _isPrecededByOddBackslashes(oldText, insertAt);
    if (escaped) {
      return fallback;
    }

    // Skip over matching already-present closing delimiter.
    if (_closingDelimiters.contains(inserted) && nextChar == inserted) {
      final bool isQuote = inserted == '"' || inserted == "'";
      final bool allowSkip = !isQuote ||
          (inserted == '"' &&
              (ctx == _SmartLexicalContext.doubleQuote ||
                  ctx == _SmartLexicalContext.tripleDoubleQuote)) ||
          (inserted == "'" &&
              (ctx == _SmartLexicalContext.singleQuote ||
                  ctx == _SmartLexicalContext.tripleSingleQuote));
      if (allowSkip) {
        return TextEditingValue(
          text: oldText,
          selection: TextSelection.collapsed(offset: insertAt + 1),
        );
      }
    }

    if (ctx != _SmartLexicalContext.code) {
      return fallback;
    }

    final String? closing = _openToClose[inserted];
    if (closing == null) {
      return fallback;
    }

    final bool isQuote = inserted == '"' || inserted == "'";
    if (isQuote) {
      if (!_shouldAutoCloseQuote(oldText, insertAt, inserted, nextChar)) {
        return fallback;
      }
    } else if (nextChar != null && !_bracketAllowedNext.contains(nextChar)) {
      return fallback;
    }

    final String updated = '$prefix$inserted$closing$suffix';
    return TextEditingValue(
      text: updated,
      selection: TextSelection.collapsed(offset: insertAt + 1),
    );
  }

  TextEditingValue _handleSingleBackspace(
    String oldText,
    String newText,
    int deleteAt,
    TextEditingValue fallback,
  ) {
    if (deleteAt < 0 || deleteAt + 1 >= oldText.length) {
      return fallback;
    }
    final String prefix = oldText.substring(0, deleteAt);
    final String suffix = oldText.substring(deleteAt + 1);
    if (newText != '$prefix$suffix') {
      return fallback;
    }
    final String deleted = oldText[deleteAt];
    final String adjacent = oldText[deleteAt + 1];
    if (_openToClose[deleted] != adjacent) {
      return fallback;
    }
    if (_isPrecededByOddBackslashes(oldText, deleteAt)) {
      return fallback;
    }
    return TextEditingValue(
      text: '$prefix${oldText.substring(deleteAt + 2)}',
      selection: TextSelection.collapsed(offset: deleteAt),
    );
  }

  bool _shouldAutoCloseQuote(
    String oldText,
    int insertAt,
    String quote,
    String? nextChar,
  ) {
    if (nextChar != null && _isWordUnit(nextChar.codeUnitAt(0))) {
      return false;
    }
    if (insertAt > 0) {
      final String prev = oldText[insertAt - 1];
      if (prev == quote) {
        return false;
      }
      if (_isWordUnit(prev.codeUnitAt(0))) {
        final bool isPythonPrefix = isPython &&
            _pythonStringPrefixes.contains(prev) &&
            (insertAt == 1 || !_isWordUnit(oldText.codeUnitAt(insertAt - 2)));
        if (!isPythonPrefix) {
          return false;
        }
      }
    }
    return true;
  }

  static bool _isPrecededByOddBackslashes(String text, int offset) {
    int count = 0;
    int i = offset - 1;
    while (i >= 0 && text.codeUnitAt(i) == 0x5C) {
      count++;
      i--;
    }
    return count.isOdd;
  }

  static bool _isWordUnit(int unit) =>
      (unit >= 0x30 && unit <= 0x39) ||
      (unit >= 0x41 && unit <= 0x5A) ||
      (unit >= 0x61 && unit <= 0x7A) ||
      unit == 0x5F;

  static _SmartLexicalContext _lexicalContextAt(
    String text,
    int limit, {
    required bool isPython,
  }) {
    _SmartLexicalContext ctx = _SmartLexicalContext.code;
    int i = 0;
    while (i < limit) {
      final String c = text[i];
      switch (ctx) {
        case _SmartLexicalContext.comment:
          if (c == '\n') {
            ctx = _SmartLexicalContext.code;
          }
          i++;
        case _SmartLexicalContext.singleQuote:
          if (c == '\\') {
            i += 2;
          } else if (c == "'" || (c == '\n' && isPython)) {
            ctx = _SmartLexicalContext.code;
            i++;
          } else {
            i++;
          }
        case _SmartLexicalContext.doubleQuote:
          if (c == '\\') {
            i += 2;
          } else if (c == '"' || (c == '\n' && isPython)) {
            ctx = _SmartLexicalContext.code;
            i++;
          } else {
            i++;
          }
        case _SmartLexicalContext.tripleSingleQuote:
          if (c == '\\') {
            i += 2;
          } else if (i + 2 < limit && text.startsWith("'''", i)) {
            ctx = _SmartLexicalContext.code;
            i += 3;
          } else {
            i++;
          }
        case _SmartLexicalContext.tripleDoubleQuote:
          if (c == '\\') {
            i += 2;
          } else if (i + 2 < limit && text.startsWith('"""', i)) {
            ctx = _SmartLexicalContext.code;
            i += 3;
          } else {
            i++;
          }
        case _SmartLexicalContext.code:
          final bool startsComment = c == '#' &&
              (isPython ||
                  i == 0 ||
                  text[i - 1] == ' ' ||
                  text[i - 1] == '\t' ||
                  text[i - 1] == '\n');
          if (startsComment) {
            ctx = _SmartLexicalContext.comment;
            i++;
          } else if (isPython && i + 2 < limit && text.startsWith('"""', i)) {
            ctx = _SmartLexicalContext.tripleDoubleQuote;
            i += 3;
          } else if (isPython && i + 2 < limit && text.startsWith("'''", i)) {
            ctx = _SmartLexicalContext.tripleSingleQuote;
            i += 3;
          } else if (c == '"') {
            ctx = _SmartLexicalContext.doubleQuote;
            i++;
          } else if (c == "'") {
            ctx = _SmartLexicalContext.singleQuote;
            i++;
          } else {
            i++;
          }
      }
    }
    return ctx;
  }
}
