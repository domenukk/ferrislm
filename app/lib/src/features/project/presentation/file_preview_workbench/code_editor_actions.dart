import 'package:flutter/foundation.dart' show immutable;
import 'package:flutter/services.dart';

import 'code_editor_vim_mode.dart';
import 'code_language_profile.dart';

export 'code_editor_vim_mode.dart';
export 'code_language_profile.dart';

/// 1-based cursor line, column, and selection summary for the code editor status bar.
@immutable
class CodeCursorPosition {
  final int line;
  final int column;
  final int selectedChars;
  final int selectedLines;

  const CodeCursorPosition({
    required this.line,
    required this.column,
    this.selectedChars = 0,
    this.selectedLines = 0,
  });

  String get formattedLabel {
    if (selectedChars > 0) {
      return 'Ln $line, Col $column ($selectedChars sel)';
    }
    return 'Ln $line, Col $column';
  }

  String get compactLabel {
    if (selectedChars > 0) {
      return '$line:$column ($selectedChars)';
    }
    return '$line:$column';
  }
}

/// Pure, deterministic text-editing operations for Python & multi-language code editing.
abstract final class CodeEditorTextActions {
  static const Map<String, String> _autoClosePairs = <String, String>{
    '(': ')',
    '[': ']',
    '{': '}',
    '"': '"',
    "'": "'",
  };

  static const Set<String> _closingBrackets = <String>{')', ']', '}'};

  /// Processes modal Vim keystrokes (`Escape`, `i`, `a`, `v`, `h`, `j`, `k`, `l`, `0`, `$`)
  /// when [vimModeEnabled] is `true`, or returns `handled: false` when [vimModeEnabled] is `false` (`L150.C.2`).
  static VimModalKeyResult handleVimModalKey({
    required KeyEvent event,
    required bool vimModeEnabled,
    required VimEditorMode currentMode,
    required TextEditingValue value,
  }) =>
      CodeEditorVimActions.handleVimModalKey(
        event: event,
        vimModeEnabled: vimModeEnabled,
        currentMode: currentMode,
        value: value,
      );

  /// Computes 1-based [CodeCursorPosition] for [value].
  static CodeCursorPosition computeCursorPosition(TextEditingValue value) {
    final String text = value.text;
    final int offset = value.selection.isValid
        ? value.selection.extentOffset.clamp(0, text.length)
        : 0;
    final String prefix = text.substring(0, offset);
    final List<String> linesBefore = prefix.split('\n');
    final int line = linesBefore.length;
    final int column = linesBefore.last.length + 1;
    if (!value.selection.isValid || value.selection.isCollapsed) {
      return CodeCursorPosition(line: line, column: column);
    }
    final int start = value.selection.start.clamp(0, text.length);
    final int end = value.selection.end.clamp(0, text.length);
    final String selected = text.substring(start, end);
    return CodeCursorPosition(
      line: line,
      column: column,
      selectedChars: end - start,
      selectedLines: selected.split('\n').length,
    );
  }

  /// Inserts a newline at the current selection with language-aware auto-indentation:
  /// - Preserves leading indentation of the current line.
  /// - Increases indent by [CodeLanguageProfile.indentSpaces] after `:` (Python blocks:
  ///   `def`, `class`, `if`, `elif`, `else`, `for`, `while`, `try`, `except`, `finally`,
  ///   `with`, `match`, `case`) or after `{`, `(`, `[`.
  /// - Splits paired brackets `{|}`, `(|)`, `[|]` onto an indented middle line and an aligned closing line.
  /// - Outdents by 1 stop after Python `return`, `pass`, `break`, `continue`, or `raise`.
  static TextEditingValue insertNewlineWithAutoIndent(
    TextEditingValue value,
    CodeLanguageProfile profile,
  ) {
    final String text = value.text;
    final int selStart = value.selection.isValid
        ? value.selection.start.clamp(0, text.length)
        : text.length;
    final int selEnd = value.selection.isValid
        ? value.selection.end.clamp(0, text.length)
        : text.length;

    final int lineStart =
        selStart > 0 ? text.lastIndexOf('\n', selStart - 1) + 1 : 0;
    final String lineBeforeCursor = text.substring(lineStart, selStart);
    final String baseIndent =
        _extractLeadingSpaces(lineBeforeCursor, profile.indentSpaces);
    final String codeBeforeCursor =
        _stripTrailingComment(lineBeforeCursor, profile.lineCommentPrefix)
            .trimRight();

    final bool opensColonBlock =
        profile.supportsColonBlockIndent && codeBeforeCursor.endsWith(':');
    final String? openBracket = _trailingOpenBracket(codeBeforeCursor);
    final bool opensBracketBlock = openBracket != null;
    final bool shouldDedentAfterKeyword = profile.supportsPythonKeywordDedent &&
        !opensColonBlock &&
        !opensBracketBlock &&
        _isPythonDedentStatement(codeBeforeCursor.trim());

    if (opensBracketBlock && selEnd < text.length) {
      final String expectedCloser = _autoClosePairs[openBracket]!;
      final String tailAfterCursor = text.substring(selEnd);
      final String trimmedTail = tailAfterCursor.trimLeft();
      if (trimmedTail.startsWith(expectedCloser)) {
        final int wsBeforeCloser = tailAfterCursor.indexOf(expectedCloser);
        final String innerIndent = '$baseIndent${profile.indentUnit}';
        final String insertion = '\n$innerIndent\n$baseIndent';
        final String nextText =
            text.replaceRange(selStart, selEnd + wsBeforeCloser, insertion);
        return TextEditingValue(
          text: nextText,
          selection: TextSelection.collapsed(
            offset: selStart + 1 + innerIndent.length,
          ),
        );
      }
    }

    final String nextIndent;
    if (opensColonBlock || opensBracketBlock) {
      nextIndent = '$baseIndent${profile.indentUnit}';
    } else if (shouldDedentAfterKeyword &&
        baseIndent.length >= profile.indentSpaces) {
      nextIndent =
          baseIndent.substring(0, baseIndent.length - profile.indentSpaces);
    } else {
      nextIndent = baseIndent;
    }

    final String insertion = '\n$nextIndent';
    final String nextText = text.replaceRange(selStart, selEnd, insertion);
    return TextEditingValue(
      text: nextText,
      selection: TextSelection.collapsed(offset: selStart + insertion.length),
    );
  }

  /// Indents the current cursor position to the next tab stop, or indents all
  /// lines in a multi-line selection by [CodeLanguageProfile.indentSpaces].
  static TextEditingValue indentSelection(
    TextEditingValue value,
    CodeLanguageProfile profile,
  ) {
    final String text = value.text;
    final int start = value.selection.isValid
        ? value.selection.start.clamp(0, text.length)
        : text.length;
    final int end = value.selection.isValid
        ? value.selection.end.clamp(0, text.length)
        : text.length;

    if (start == end) {
      final int lineStart =
          start > 0 ? text.lastIndexOf('\n', start - 1) + 1 : 0;
      final int col = start - lineStart;
      final int spacesToAdd =
          profile.indentSpaces - (col % profile.indentSpaces);
      final String pad = ' ' * spacesToAdd;
      final String nextText = text.replaceRange(start, end, pad);
      return TextEditingValue(
        text: nextText,
        selection: TextSelection.collapsed(offset: start + spacesToAdd),
      );
    }

    final int blockStart =
        start > 0 ? text.lastIndexOf('\n', start - 1) + 1 : 0;
    final int effectiveEnd =
        (end > blockStart && text[end - 1] == '\n') ? end - 1 : end;
    final int lineEndIdx = text.indexOf('\n', effectiveEnd);
    final int blockEnd = lineEndIdx < 0 ? text.length : lineEndIdx;

    final List<String> blockLines =
        text.substring(blockStart, blockEnd).split('\n');
    final String unit = profile.indentUnit;
    final List<String> indentedLines =
        blockLines.map((String l) => '$unit$l').toList(growable: false);
    final String replacement = indentedLines.join('\n');
    final String nextText =
        text.replaceRange(blockStart, blockEnd, replacement);

    final int newStart = start + unit.length;
    final int newEnd = end + (blockLines.length * unit.length);
    return TextEditingValue(
      text: nextText,
      selection: TextSelection(
        baseOffset: newStart.clamp(0, nextText.length),
        extentOffset: newEnd.clamp(0, nextText.length),
      ),
    );
  }

  /// Outdents the current line or all selected lines by up to [CodeLanguageProfile.indentSpaces].
  static TextEditingValue outdentSelection(
    TextEditingValue value,
    CodeLanguageProfile profile,
  ) {
    final String text = value.text;
    final int start = value.selection.isValid
        ? value.selection.start.clamp(0, text.length)
        : text.length;
    final int end = value.selection.isValid
        ? value.selection.end.clamp(0, text.length)
        : text.length;

    final int blockStart =
        start > 0 ? text.lastIndexOf('\n', start - 1) + 1 : 0;
    final int effectiveEnd =
        (end > blockStart && text[end - 1] == '\n') ? end - 1 : end;
    final int lineEndIdx = text.indexOf('\n', effectiveEnd);
    final int blockEnd = lineEndIdx < 0 ? text.length : lineEndIdx;

    final List<String> blockLines =
        text.substring(blockStart, blockEnd).split('\n');
    int firstLineRemoved = 0;
    int totalRemoved = 0;
    final List<String> outdentedLines = <String>[];

    for (int i = 0; i < blockLines.length; i++) {
      final String line = blockLines[i];
      int removeCount = 0;
      if (line.startsWith('\t')) {
        removeCount = 1;
      } else {
        while (removeCount < profile.indentSpaces &&
            removeCount < line.length &&
            line[removeCount] == ' ') {
          removeCount++;
        }
      }
      if (i == 0) {
        firstLineRemoved = removeCount;
      }
      totalRemoved += removeCount;
      outdentedLines.add(line.substring(removeCount));
    }

    if (totalRemoved == 0) {
      return value;
    }

    final String replacement = outdentedLines.join('\n');
    final String nextText =
        text.replaceRange(blockStart, blockEnd, replacement);
    if (start == end) {
      final int newOffset =
          (start - firstLineRemoved).clamp(blockStart, nextText.length);
      return TextEditingValue(
        text: nextText,
        selection: TextSelection.collapsed(offset: newOffset),
      );
    }

    final int newStart =
        (start - firstLineRemoved).clamp(blockStart, nextText.length);
    final int newEnd = (end - totalRemoved).clamp(newStart, nextText.length);
    return TextEditingValue(
      text: nextText,
      selection: TextSelection(baseOffset: newStart, extentOffset: newEnd),
    );
  }

  /// Toggles line comments (`# ` for Python/Shell/TOML/YAML, `// ` for Rust/Dart/JS/TS/WGSL)
  /// across the current line or all selected lines.
  static TextEditingValue toggleLineComment(
    TextEditingValue value,
    CodeLanguageProfile profile,
  ) {
    final String text = value.text;
    final int start = value.selection.isValid
        ? value.selection.start.clamp(0, text.length)
        : text.length;
    final int end = value.selection.isValid
        ? value.selection.end.clamp(0, text.length)
        : text.length;

    final int blockStart =
        start > 0 ? text.lastIndexOf('\n', start - 1) + 1 : 0;
    final int effectiveEnd =
        (end > blockStart && text[end - 1] == '\n') ? end - 1 : end;
    final int lineEndIdx = text.indexOf('\n', effectiveEnd);
    final int blockEnd = lineEndIdx < 0 ? text.length : lineEndIdx;

    final List<String> blockLines =
        text.substring(blockStart, blockEnd).split('\n');
    final String prefix = profile.lineCommentPrefix;
    final String prefixWithSpace = '$prefix ';

    final List<String> nonEmptyLines =
        blockLines.where((String l) => l.trim().isNotEmpty).toList();
    final bool allCommented = nonEmptyLines.isNotEmpty &&
        nonEmptyLines.every((String l) => l.trimLeft().startsWith(prefix));

    int firstLineDelta = 0;
    int totalDelta = 0;
    final List<String> updatedLines = <String>[];

    if (allCommented) {
      for (int i = 0; i < blockLines.length; i++) {
        final String line = blockLines[i];
        final int firstNonWs = line.length - line.trimLeft().length;
        final String rest = line.substring(firstNonWs);
        int removed = 0;
        String nextLine = line;
        if (rest.startsWith(prefixWithSpace)) {
          removed = prefixWithSpace.length;
          nextLine =
              '${line.substring(0, firstNonWs)}${rest.substring(removed)}';
        } else if (rest.startsWith(prefix)) {
          removed = prefix.length;
          nextLine =
              '${line.substring(0, firstNonWs)}${rest.substring(removed)}';
        }
        if (i == 0) firstLineDelta = -removed;
        totalDelta -= removed;
        updatedLines.add(nextLine);
      }
    } else {
      int minIndent = 999999;
      for (final String line in nonEmptyLines) {
        final int indent = line.length - line.trimLeft().length;
        if (indent < minIndent) minIndent = indent;
      }
      if (minIndent == 999999) minIndent = 0;

      for (int i = 0; i < blockLines.length; i++) {
        final String line = blockLines[i];
        if (line.trim().isEmpty && blockLines.length > 1) {
          updatedLines.add(line);
          continue;
        }
        final int insertCol = minIndent.clamp(0, line.length);
        final String nextLine =
            '${line.substring(0, insertCol)}$prefixWithSpace${line.substring(insertCol)}';
        if (i == 0) firstLineDelta = prefixWithSpace.length;
        totalDelta += prefixWithSpace.length;
        updatedLines.add(nextLine);
      }
    }

    final String replacement = updatedLines.join('\n');
    final String nextText =
        text.replaceRange(blockStart, blockEnd, replacement);

    if (start == end) {
      final int nextOffset =
          (start + firstLineDelta).clamp(blockStart, nextText.length);
      return TextEditingValue(
        text: nextText,
        selection: TextSelection.collapsed(offset: nextOffset),
      );
    }

    final int nextStart =
        (start + firstLineDelta).clamp(blockStart, nextText.length);
    final int nextEnd = (end + totalDelta).clamp(nextStart, nextText.length);
    return TextEditingValue(
      text: nextText,
      selection: TextSelection(baseOffset: nextStart, extentOffset: nextEnd),
    );
  }

  /// Duplicates the current line or selected lines below (`Ctrl+D` / `Cmd+D`).
  static TextEditingValue duplicateLineOrSelection(TextEditingValue value) {
    final String text = value.text;
    final int start = value.selection.isValid
        ? value.selection.start.clamp(0, text.length)
        : text.length;
    final int end = value.selection.isValid
        ? value.selection.end.clamp(0, text.length)
        : text.length;

    final int blockStart =
        start > 0 ? text.lastIndexOf('\n', start - 1) + 1 : 0;
    final int effectiveEnd =
        (end > blockStart && text[end - 1] == '\n') ? end - 1 : end;
    final int lineEndIdx = text.indexOf('\n', effectiveEnd);
    final int blockEnd = lineEndIdx < 0 ? text.length : lineEndIdx;
    final String lineOrBlock = text.substring(blockStart, blockEnd);
    final String insertion = '\n$lineOrBlock';
    final String nextText = text.replaceRange(blockEnd, blockEnd, insertion);
    final int shift = insertion.length;
    return TextEditingValue(
      text: nextText,
      selection: TextSelection(
        baseOffset: (start + shift).clamp(0, nextText.length),
        extentOffset: (end + shift).clamp(0, nextText.length),
      ),
    );
  }

  /// Applies smart single-keystroke transformations (auto-indent on `\n`,
  /// auto-closing brackets/quotes, overtype closing delimiter, smart Backspace)
  /// while leaving bulk paste/replacement operations untouched.
  static TextEditingValue applySmartInputUpdate(
    TextEditingValue oldValue,
    TextEditingValue newValue,
    CodeLanguageProfile profile,
  ) {
    if (!oldValue.selection.isValid || !newValue.selection.isValid) {
      return newValue;
    }
    if (!newValue.composing.isCollapsed || !newValue.selection.isCollapsed) {
      return newValue;
    }

    final int oldStart =
        oldValue.selection.start.clamp(0, oldValue.text.length);
    final int oldEnd = oldValue.selection.end.clamp(0, oldValue.text.length);
    final int newCursor =
        newValue.selection.baseOffset.clamp(0, newValue.text.length);
    final int replacedLen = oldEnd - oldStart;
    final int netDiff = newValue.text.length - oldValue.text.length;
    final int insertedLen = netDiff + replacedLen;

    if (insertedLen == 1 &&
        newCursor == oldStart + 1 &&
        newValue.text.startsWith(oldValue.text.substring(0, oldStart)) &&
        newValue.text.endsWith(oldValue.text.substring(oldEnd))) {
      return _applySingleCharInsertion(
        oldValue: oldValue,
        newValue: newValue,
        profile: profile,
        oldStart: oldStart,
        oldEnd: oldEnd,
      );
    }

    if (oldValue.selection.isCollapsed &&
        oldStart > 0 &&
        netDiff == -1 &&
        newCursor == oldStart - 1 &&
        newValue.text.startsWith(oldValue.text.substring(0, oldStart - 1)) &&
        newValue.text.endsWith(oldValue.text.substring(oldStart))) {
      return _applySingleCharBackspace(
        oldValue: oldValue,
        newValue: newValue,
        profile: profile,
        oldStart: oldStart,
      );
    }

    return newValue;
  }

  static TextEditingValue _applySingleCharInsertion({
    required TextEditingValue oldValue,
    required TextEditingValue newValue,
    required CodeLanguageProfile profile,
    required int oldStart,
    required int oldEnd,
  }) {
    final String typedChar = newValue.text[oldStart];
    if (typedChar == '\n') {
      return insertNewlineWithAutoIndent(oldValue, profile);
    }
    if (!oldValue.selection.isCollapsed) {
      return newValue;
    }
    final String nextCharInOld =
        oldEnd < oldValue.text.length ? oldValue.text[oldEnd] : '';
    if ((_closingBrackets.contains(typedChar) ||
            typedChar == '"' ||
            typedChar == "'") &&
        nextCharInOld == typedChar) {
      return TextEditingValue(
        text: oldValue.text,
        selection: TextSelection.collapsed(offset: oldStart + 1),
      );
    }
    final String? closer = _autoClosePairs[typedChar];
    if (closer != null && _canAutoCloseBefore(nextCharInOld)) {
      if ((typedChar == '"' || typedChar == "'") &&
          oldStart > 0 &&
          _isWordOrQuoteChar(oldValue.text[oldStart - 1]) &&
          !_isPythonStringPrefix(oldValue.text, oldStart)) {
        return newValue;
      }
      final String pairedText = oldValue.text.replaceRange(
        oldStart,
        oldEnd,
        '$typedChar$closer',
      );
      return TextEditingValue(
        text: pairedText,
        selection: TextSelection.collapsed(offset: oldStart + 1),
      );
    }
    return newValue;
  }

  static TextEditingValue _applySingleCharBackspace({
    required TextEditingValue oldValue,
    required TextEditingValue newValue,
    required CodeLanguageProfile profile,
    required int oldStart,
  }) {
    final String deletedChar = oldValue.text[oldStart - 1];
    final String charAfterCursor =
        oldStart < oldValue.text.length ? oldValue.text[oldStart] : '';
    if (_autoClosePairs[deletedChar] == charAfterCursor &&
        charAfterCursor.isNotEmpty) {
      final String nextText =
          oldValue.text.replaceRange(oldStart - 1, oldStart + 1, '');
      return TextEditingValue(
        text: nextText,
        selection: TextSelection.collapsed(offset: oldStart - 1),
      );
    }
    if (deletedChar == ' ') {
      final int lineStart =
          oldStart > 1 ? oldValue.text.lastIndexOf('\n', oldStart - 2) + 1 : 0;
      final String beforeCursor = oldValue.text.substring(lineStart, oldStart);
      if (beforeCursor.length > 1 && beforeCursor.trim().isEmpty) {
        final int rem = beforeCursor.length % profile.indentSpaces;
        final int deleteCount = rem == 0 ? profile.indentSpaces : rem;
        final int targetOffset =
            (oldStart - deleteCount).clamp(lineStart, oldStart);
        final String nextText =
            oldValue.text.replaceRange(targetOffset, oldStart, '');
        return TextEditingValue(
          text: nextText,
          selection: TextSelection.collapsed(offset: targetOffset),
        );
      }
    }
    return newValue;
  }

  static String _extractLeadingSpaces(String line, int indentSpaces) {
    final StringBuffer buf = StringBuffer();
    for (int i = 0; i < line.length; i++) {
      final String ch = line[i];
      if (ch == ' ') {
        buf.write(' ');
      } else if (ch == '\t') {
        buf.write(' ' * indentSpaces);
      } else {
        break;
      }
    }
    return buf.toString();
  }

  static String _stripTrailingComment(String line, String commentPrefix) {
    if (commentPrefix.isEmpty) return line;
    bool inSingle = false;
    bool inDouble = false;
    for (int i = 0; i < line.length; i++) {
      final String ch = line[i];
      if (ch == r'\' && i + 1 < line.length) {
        i++;
        continue;
      }
      if (ch == "'" && !inDouble) {
        inSingle = !inSingle;
      } else if (ch == '"' && !inSingle) {
        inDouble = !inDouble;
      } else if (!inSingle && !inDouble && line.startsWith(commentPrefix, i)) {
        return line.substring(0, i);
      }
    }
    return line;
  }

  static String? _trailingOpenBracket(String trimmedCode) {
    if (trimmedCode.isEmpty) return null;
    final String last = trimmedCode[trimmedCode.length - 1];
    if (last == '{' || last == '(' || last == '[') {
      return last;
    }
    return null;
  }

  static bool _isPythonDedentStatement(String trimmedStatement) {
    if (trimmedStatement == 'return' ||
        trimmedStatement.startsWith('return ') ||
        trimmedStatement.startsWith('return(')) {
      return true;
    }
    if (trimmedStatement == 'pass' ||
        trimmedStatement == 'break' ||
        trimmedStatement == 'continue') {
      return true;
    }
    if (trimmedStatement == 'raise' ||
        trimmedStatement.startsWith('raise ') ||
        trimmedStatement.startsWith('raise(')) {
      return true;
    }
    return false;
  }

  static bool _canAutoCloseBefore(String nextChar) {
    if (nextChar.isEmpty) return true;
    return ' \t\n)]},:;'.contains(nextChar);
  }

  static bool _isWordOrQuoteChar(String ch) {
    if (ch.isEmpty) return false;
    final int code = ch.codeUnitAt(0);
    return (code >= 48 && code <= 57) ||
        (code >= 65 && code <= 90) ||
        (code >= 97 && code <= 122) ||
        ch == '_' ||
        ch == '"' ||
        ch == "'";
  }

  static bool _isPythonStringPrefix(String text, int quoteIndex) {
    if (quoteIndex <= 0) return false;
    final String prev = text[quoteIndex - 1].toLowerCase();
    if (!'frbu'.contains(prev)) return false;
    if (quoteIndex == 1) return true;
    return !_isWordOrQuoteChar(text[quoteIndex - 2]);
  }
}

/// [TextInputFormatter] that applies [CodeEditorTextActions.applySmartInputUpdate].
class CodeEditorSmartInputFormatter extends TextInputFormatter {
  final CodeLanguageProfile profile;

  const CodeEditorSmartInputFormatter({required this.profile});

  @override
  TextEditingValue formatEditUpdate(
    TextEditingValue oldValue,
    TextEditingValue newValue,
  ) =>
      CodeEditorTextActions.applySmartInputUpdate(oldValue, newValue, profile);
}
