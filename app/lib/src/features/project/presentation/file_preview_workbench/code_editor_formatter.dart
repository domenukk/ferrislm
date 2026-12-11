import 'dart:convert';

import 'package:flutter/foundation.dart' show immutable;

import '../../../../core/constants/rich_editor_constants.dart';
import 'code_language_profile.dart';

/// Outcome returned by [CodeEditorFormatter.format].
@immutable
class EditorFormatResult {
  final String formatted;
  final bool changed;
  final String? errorMessage;

  const EditorFormatResult({
    required this.formatted,
    required this.changed,
    this.errorMessage,
  });

  bool get hasError => errorMessage != null;
}

class _BraceScanState {
  int depth = 0;
  bool inBlockComment = false;
  bool inBacktickString = false;
}

/// Deterministic, offline document formatter for [FlmRichCodeEditor].
abstract final class CodeEditorFormatter {
  static const JsonEncoder _jsonEncoder =
      JsonEncoder.withIndent(RichEditorConstants.jsonIndentUnit);

  /// Formats [source] according to [profile.formatStrategy].
  ///
  /// For invalid JSON, leaves [source] untouched and populates [errorMessage].
  static EditorFormatResult format(String source, CodeLanguageProfile profile) {
    final String normalized =
        source.replaceAll('\r\n', '\n').replaceAll('\r', '\n');
    return switch (profile.formatStrategy) {
      CodeFormatStrategy.json => _formatJson(source, normalized),
      CodeFormatStrategy.braceDelimited =>
        _formatBraceDelimited(source, normalized, profile),
      CodeFormatStrategy.indentSensitive =>
        _formatIndentSensitive(source, normalized, profile),
      CodeFormatStrategy.markdown => _formatMarkdown(source, normalized),
      CodeFormatStrategy.whitespaceNormalized =>
        _formatWhitespaceOnly(source, normalized),
    };
  }

  static EditorFormatResult _formatJson(String original, String normalized) {
    if (normalized.trim().isEmpty) {
      return EditorFormatResult(
        formatted: '',
        changed: original.isNotEmpty,
      );
    }
    try {
      final Object? decoded = jsonDecode(normalized);
      final String pretty = '${_jsonEncoder.convert(decoded)}\n';
      return EditorFormatResult(
        formatted: pretty,
        changed: pretty != original,
      );
    } on FormatException catch (err) {
      return EditorFormatResult(
        formatted: original,
        changed: false,
        errorMessage:
            '${RichEditorConstants.jsonFormatErrorPrefix}${err.message}',
      );
    }
  }

  static EditorFormatResult _formatBraceDelimited(
    String original,
    String normalized,
    CodeLanguageProfile profile,
  ) {
    final List<String> rawLines = normalized.split('\n');
    final List<String> formattedLines = <String>[];
    final _BraceScanState state = _BraceScanState();
    final String indentUnit = profile.indentUnit;
    final bool isRust = profile == CodeLanguageProfile.rust;

    for (final String rawLine in rawLines) {
      if (state.inBacktickString) {
        formattedLines.add(rawLine);
        _scanBraceLine(rawLine, state, isRust: isRust);
        continue;
      }

      final String expanded = _expandLeadingTabs(rawLine, indentUnit);
      final String rightTrimmed = expanded.trimRight();
      final String trimmed = rightTrimmed.trimLeft();

      if (trimmed.isEmpty) {
        formattedLines.add('');
        continue;
      }

      if (state.inBlockComment) {
        final String indent = indentUnit *
            state.depth.clamp(0, RichEditorConstants.formatterMaxIndentDepth);
        final String aligned =
            trimmed.startsWith('*') ? '$indent $trimmed' : '$indent$trimmed';
        formattedLines.add(aligned);
        _scanBraceLine(trimmed, state, isRust: isRust);
        continue;
      }

      final int leadingClosers = _countLeadingClosingBraces(trimmed);
      final int lineDepth = (state.depth - leadingClosers).clamp(
        0,
        RichEditorConstants.formatterMaxIndentDepth,
      );
      formattedLines.add('${indentUnit * lineDepth}$trimmed');
      _scanBraceLine(trimmed, state, isRust: isRust);
    }

    final String result = _finalizeLines(formattedLines);
    return EditorFormatResult(
      formatted: result,
      changed: result != original,
    );
  }

  static EditorFormatResult _formatIndentSensitive(
    String original,
    String normalized,
    CodeLanguageProfile profile,
  ) {
    final String indentUnit = profile.indentUnit;
    final List<String> lines = normalized
        .split('\n')
        .map((String line) => _expandLeadingTabs(line, indentUnit).trimRight())
        .toList(growable: false);
    final String result = _finalizeLines(lines);
    return EditorFormatResult(
      formatted: result,
      changed: result != original,
    );
  }

  static EditorFormatResult _formatMarkdown(
    String original,
    String normalized,
  ) {
    final String hardBreak = ' ' * RichEditorConstants.markdownHardBreakSpaces;
    final List<String> lines = normalized.split('\n').map((String line) {
      final String stripped = line.trimRight();
      if (stripped.isEmpty) {
        return '';
      }
      final int trailingSpaces = _countTrailingAsciiSpaces(line);
      if (trailingSpaces >= RichEditorConstants.markdownHardBreakSpaces) {
        return '$stripped$hardBreak';
      }
      return stripped;
    }).toList(growable: false);
    final String result = _finalizeLines(lines);
    return EditorFormatResult(
      formatted: result,
      changed: result != original,
    );
  }

  static EditorFormatResult _formatWhitespaceOnly(
    String original,
    String normalized,
  ) {
    final List<String> lines = normalized
        .split('\n')
        .map((String line) => line.trimRight())
        .toList(growable: false);
    final String result = _finalizeLines(lines);
    return EditorFormatResult(
      formatted: result,
      changed: result != original,
    );
  }

  static void _scanBraceLine(
    String line,
    _BraceScanState state, {
    required bool isRust,
  }) {
    bool inSingle = false;
    bool inDouble = false;
    final int len = line.length;
    int i = 0;

    while (i < len) {
      final int ch = line.codeUnitAt(i);
      final int next = i + 1 < len ? line.codeUnitAt(i + 1) : -1;

      if (state.inBlockComment) {
        if (ch == 0x2A && next == 0x2F) {
          state.inBlockComment = false;
          i += 2;
        } else {
          i++;
        }
        continue;
      }

      if (state.inBacktickString) {
        if (ch == 0x5C && i + 1 < len) {
          i += 2;
        } else if (ch == 0x60) {
          state.inBacktickString = false;
          i++;
        } else {
          i++;
        }
        continue;
      }

      if (inSingle) {
        if (ch == 0x5C && i + 1 < len) {
          i += 2;
        } else if (ch == 0x27) {
          inSingle = false;
          i++;
        } else {
          i++;
        }
        continue;
      }

      if (inDouble) {
        if (ch == 0x5C && i + 1 < len) {
          i += 2;
        } else if (ch == 0x22) {
          inDouble = false;
          i++;
        } else {
          i++;
        }
        continue;
      }

      if (ch == 0x2F && next == 0x2F) {
        return;
      }
      if (ch == 0x2F && next == 0x2A) {
        state.inBlockComment = true;
        i += 2;
        continue;
      }
      if (ch == 0x22) {
        inDouble = true;
        i++;
        continue;
      }
      if (ch == 0x60) {
        state.inBacktickString = true;
        i++;
        continue;
      }
      if (ch == 0x27) {
        if (isRust) {
          if (i + 3 < len &&
              line.codeUnitAt(i + 1) == 0x5C &&
              line.codeUnitAt(i + 3) == 0x27) {
            i += 4;
            continue;
          }
          if (i + 2 < len && line.codeUnitAt(i + 2) == 0x27) {
            i += 3;
            continue;
          }
          i++;
          continue;
        }
        inSingle = true;
        i++;
        continue;
      }
      if (ch == 0x7B) {
        state.depth++;
      } else if (ch == 0x7D && state.depth > 0) {
        state.depth--;
      }
      i++;
    }
  }

  static int _countLeadingClosingBraces(String trimmed) {
    int count = 0;
    while (count < trimmed.length && trimmed.codeUnitAt(count) == 0x7D) {
      count++;
    }
    return count;
  }

  static String _expandLeadingTabs(String line, String indentUnit) {
    int i = 0;
    bool sawTab = false;
    while (i < line.length) {
      final int code = line.codeUnitAt(i);
      if (code == 0x09) {
        sawTab = true;
        i++;
      } else if (code == 0x20) {
        i++;
      } else {
        break;
      }
    }
    if (!sawTab) {
      return line;
    }
    final StringBuffer buf = StringBuffer();
    for (int j = 0; j < i; j++) {
      buf.write(line.codeUnitAt(j) == 0x09 ? indentUnit : ' ');
    }
    buf.write(line.substring(i));
    return buf.toString();
  }

  static int _countTrailingAsciiSpaces(String line) {
    int count = 0;
    int i = line.length - 1;
    while (i >= 0 && line.codeUnitAt(i) == 0x20) {
      count++;
      i--;
    }
    return count;
  }

  static String _finalizeLines(List<String> lines) {
    final List<String> collapsed = <String>[];
    int blankRun = 0;

    for (final String line in lines) {
      if (line.isEmpty) {
        blankRun++;
      } else {
        if (blankRun > 0) {
          final int emitCount =
              blankRun >= RichEditorConstants.formatterCollapseBlankThreshold
                  ? 1
                  : blankRun;
          for (int k = 0; k < emitCount; k++) {
            collapsed.add('');
          }
          blankRun = 0;
        }
        collapsed.add(line);
      }
    }

    if (collapsed.isEmpty) {
      return '';
    }
    return '${collapsed.join('\n')}\n';
  }
}
