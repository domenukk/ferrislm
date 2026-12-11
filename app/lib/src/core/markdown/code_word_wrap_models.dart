part of 'code_word_wrap_helper.dart';

/// Represents a single visual row of a syntax-highlighted source line after
/// applying column-aware soft word wrapping.
class WrappedVisualCodeRow {
  /// 1-based line number in the source file.
  final int lineNumber;

  /// 0-based sub-line index within [lineNumber] (`0` = primary row, `> 0` = wrapped continuation row).
  final int subLineIndex;

  /// True when this visual row wraps onto a subsequent continuation row.
  final bool hasContinuationBelow;

  /// Leading indentation spaces prepended to continuation rows (`subLineIndex > 0`).
  final String continuationIndent;

  /// Highlighted token spans belonging to this visual row.
  final List<FlmHighlightSpan> spans;

  const WrappedVisualCodeRow({
    required this.lineNumber,
    required this.subLineIndex,
    required this.hasContinuationBelow,
    required this.continuationIndent,
    required this.spans,
  });

  bool get isContinuation => subLineIndex > 0;
}

/// Splits a list of [FlmHighlightedLine] items into [WrappedVisualCodeRow]
/// entries according to [maxCharsPerLine], preserving syntax highlight spans,
/// word boundaries, and hanging indentation on wrapped continuation rows.
List<WrappedVisualCodeRow> buildWrappedVisualCodeRows({
  required List<FlmHighlightedLine> lines,
  required int visibleCount,
  required int maxCharsPerLine,
}) {
  final int safeMaxChars = maxCharsPerLine.clamp(16, 500);
  final List<WrappedVisualCodeRow> rows = <WrappedVisualCodeRow>[];

  for (int idx = 0; idx < visibleCount && idx < lines.length; idx++) {
    final FlmHighlightedLine line = lines[idx];
    final int lineNumber = idx + 1;
    final String fullText =
        line.spans.map((FlmHighlightSpan s) => s.text).join();

    if (fullText.length <= safeMaxChars) {
      rows.add(
        WrappedVisualCodeRow(
          lineNumber: lineNumber,
          subLineIndex: 0,
          hasContinuationBelow: false,
          continuationIndent: '',
          spans: line.spans,
        ),
      );
      continue;
    }

    int leadingSpaces = 0;
    while (leadingSpaces < fullText.length &&
        fullText.codeUnitAt(leadingSpaces) == 0x20) {
      leadingSpaces++;
    }
    final int hangingIndentSpaces = (leadingSpaces + 2).clamp(2, 10);
    final String continuationIndent = ' ' * hangingIndentSpaces;
    final int continuationBudget =
        (safeMaxChars - hangingIndentSpaces).clamp(12, safeMaxChars);

    final List<List<FlmHighlightSpan>> subLineSpans = _splitSpansByColumnBudget(
      spans: line.spans,
      fullText: fullText,
      firstRowBudget: safeMaxChars,
      continuationRowBudget: continuationBudget,
    );

    for (int subIdx = 0; subIdx < subLineSpans.length; subIdx++) {
      rows.add(
        WrappedVisualCodeRow(
          lineNumber: lineNumber,
          subLineIndex: subIdx,
          hasContinuationBelow: subIdx < subLineSpans.length - 1,
          continuationIndent: subIdx == 0 ? '' : continuationIndent,
          spans: subLineSpans[subIdx],
        ),
      );
    }
  }

  return rows;
}

bool _isCodeWrapDelimiter(int codeUnit) {
  return switch (codeUnit) {
    0x20 || 0x09 => true, // space, tab
    0x2C || 0x3B || 0x3A => true, // , ; :
    0x28 || 0x29 || 0x5B || 0x5D || 0x7B || 0x7D => true, // ( ) [ ] { }
    0x2E => true, // .
    0x3D || 0x26 || 0x7C || 0x3C || 0x3E => true, // = & | < >
    0x2B || 0x2D || 0x2A || 0x2F || 0x3F || 0x21 => true, // + - * / ? !
    _ => false,
  };
}

List<List<FlmHighlightSpan>> _splitSpansByColumnBudget({
  required List<FlmHighlightSpan> spans,
  required String fullText,
  required int firstRowBudget,
  required int continuationRowBudget,
}) {
  final List<(int start, int end)> ranges = <(int, int)>[];
  int cursor = 0;
  final int totalLen = fullText.length;

  while (cursor < totalLen) {
    final int budget = ranges.isEmpty ? firstRowBudget : continuationRowBudget;
    if (cursor + budget >= totalLen) {
      ranges.add((cursor, totalLen));
      break;
    }

    int breakOffset = cursor + budget;
    final int searchDistance = (budget * 0.70).round().clamp(16, 48);
    final int minSearch =
        (breakOffset - searchDistance).clamp(cursor + 2, breakOffset);

    // Pass 1: Whitespace (highest priority natural break)
    int foundBreak = -1;
    for (int i = breakOffset; i >= minSearch; i--) {
      final int prevChar = fullText.codeUnitAt(i - 1);
      if (prevChar == 0x20 || prevChar == 0x09) {
        foundBreak = i;
        break;
      }
    }

    // Pass 2: Code punctuation / delimiters
    if (foundBreak == -1) {
      for (int i = breakOffset; i >= minSearch; i--) {
        final int prevChar = fullText.codeUnitAt(i - 1);
        if (_isCodeWrapDelimiter(prevChar)) {
          foundBreak = i;
          break;
        }
      }
    }

    // Pass 3: Snake case underscore delimiter
    if (foundBreak == -1) {
      for (int i = breakOffset; i >= minSearch; i--) {
        if (fullText.codeUnitAt(i - 1) == 0x5F) {
          foundBreak = i;
          break;
        }
      }
    }

    if (foundBreak != -1) {
      breakOffset = foundBreak;
    }

    ranges.add((cursor, breakOffset));
    cursor = breakOffset;
  }

  final List<List<FlmHighlightSpan>> result = <List<FlmHighlightSpan>>[];
  for (final (int rangeStart, int rangeEnd) in ranges) {
    final List<FlmHighlightSpan> slice = <FlmHighlightSpan>[];
    int spanCursor = 0;
    for (final FlmHighlightSpan span in spans) {
      final int spanLen = span.text.length;
      final int spanStart = spanCursor;
      final int spanEnd = spanCursor + spanLen;
      spanCursor = spanEnd;

      if (spanEnd <= rangeStart || spanStart >= rangeEnd) {
        continue;
      }
      final int localStart = (rangeStart - spanStart).clamp(0, spanLen);
      final int localEnd = (rangeEnd - spanStart).clamp(0, spanLen);
      if (localEnd > localStart) {
        slice.add(
          FlmHighlightSpan(
            text: span.text.substring(localStart, localEnd),
            kind: span.kind,
          ),
        );
      }
    }
    result.add(slice);
  }

  return result;
}
