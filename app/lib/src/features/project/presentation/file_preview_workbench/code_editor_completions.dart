import 'package:flutter/foundation.dart' show immutable, listEquals;
import 'package:flutter/services.dart';

import '../../../../core/constants/rich_editor_constants.dart';
import 'code_language_profile.dart';

part 'code_editor_completion_catalogs.dart';

/// Semantic category for an [EditorCompletionItem].
enum EditorCompletionKind {
  keyword(
    badgeLabel: 'kw',
    sortOrder: 1,
    accentColor: RichEditorConstants.completionKeywordAccent,
  ),
  snippet(
    badgeLabel: 'snip',
    sortOrder: 0,
    accentColor: RichEditorConstants.completionSnippetAccent,
  ),
  symbol(
    badgeLabel: 'sym',
    sortOrder: 2,
    accentColor: RichEditorConstants.completionSymbolAccent,
  ),
  builtin(
    badgeLabel: 'fn',
    sortOrder: 3,
    accentColor: RichEditorConstants.completionBuiltinAccent,
  ),
  tag(
    badgeLabel: 'tag',
    sortOrder: 1,
    accentColor: RichEditorConstants.completionTagAccent,
  ),
  markdown(
    badgeLabel: 'md',
    sortOrder: 1,
    accentColor: RichEditorConstants.completionMarkdownAccent,
  );

  final String badgeLabel;
  final int sortOrder;
  final Color accentColor;

  const EditorCompletionKind({
    required this.badgeLabel,
    required this.sortOrder,
    required this.accentColor,
  });
}

/// Single ranked completion candidate with optional snippet caret stop.
@immutable
class EditorCompletionItem {
  final String label;
  final String insertText;
  final int? cursorBackOffset;
  final EditorCompletionKind kind;
  final String detail;

  const EditorCompletionItem({
    required this.label,
    required this.insertText,
    this.cursorBackOffset,
    required this.kind,
    required this.detail,
  });

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other is EditorCompletionItem &&
            other.label == label &&
            other.insertText == insertText &&
            other.cursorBackOffset == cursorBackOffset &&
            other.kind == kind &&
            other.detail == detail);
  }

  @override
  int get hashCode =>
      Object.hash(label, insertText, cursorBackOffset, kind, detail);
}

/// Immutable snapshot of ranked completion candidates at a cursor token span.
@immutable
class EditorCompletionSnapshot {
  final int replaceStart;
  final int replaceEnd;
  final String prefix;
  final List<EditorCompletionItem> items;

  const EditorCompletionSnapshot({
    required this.replaceStart,
    required this.replaceEnd,
    required this.prefix,
    required this.items,
  });

  bool get isEmpty => items.isEmpty;
  bool get isNotEmpty => items.isNotEmpty;

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other is EditorCompletionSnapshot &&
            other.replaceStart == replaceStart &&
            other.replaceEnd == replaceEnd &&
            other.prefix == prefix &&
            listEquals(other.items, items));
  }

  @override
  int get hashCode =>
      Object.hash(replaceStart, replaceEnd, prefix, Object.hashAll(items));
}

/// Computes ranked completions for [value] and [profile] in a single fast pass.
///
/// Returns `null` when selection is invalid/expanded, when the caret sits
/// inside an identifier during auto-trigger, or when no candidates match.
EditorCompletionSnapshot? computeEditorCompletions({
  required TextEditingValue value,
  required CodeLanguageProfile profile,
  bool forceTrigger = false,
}) =>
    CodeEditorCompletions.compute(
      value: value,
      profile: profile,
      forceTrigger: forceTrigger,
    );

/// Applies [item] over `[snapshot.replaceStart, snapshot.replaceEnd)`,
/// preserving current line indentation on multi-line snippets and placing the
/// caret at the snippet stop (`cursorBackOffset`).
TextEditingValue applyEditorCompletion(
  TextEditingValue value,
  EditorCompletionSnapshot snapshot,
  EditorCompletionItem item,
) =>
    CodeEditorCompletions.apply(value, snapshot, item);

/// Returns the single-line ghost preview suffix when the caret sits at the end
/// of [snapshot] and the first line of [item.insertText] extends `prefix`.
String? computeEditorGhostSuffix(
  TextEditingValue value,
  EditorCompletionSnapshot snapshot,
  EditorCompletionItem item,
) =>
    CodeEditorCompletions.ghostSuffix(value, snapshot, item);

class _RankedCompletion {
  final EditorCompletionItem item;
  final int matchTier;
  final int catalogOrder;

  const _RankedCompletion({
    required this.item,
    required this.matchTier,
    required this.catalogOrder,
  });
}

/// Fast multi-language completion, snippet, and live in-file symbol engine.
abstract final class CodeEditorCompletions {
  static const int _tierExactPrefix = 0;
  static const int _tierFoldedPrefix = 1;
  static const int _tierSubstring = 2;

  static List<EditorCompletionItem> _catalogForProfile(
    CodeLanguageProfile profile,
  ) {
    return switch (profile) {
      CodeLanguageProfile.python => _pythonCatalog,
      CodeLanguageProfile.rust => _rustCatalog,
      CodeLanguageProfile.dart => _dartCatalog,
      CodeLanguageProfile.javascript => _jsTsCatalog,
      CodeLanguageProfile.html => _htmlCatalog,
      CodeLanguageProfile.css => _cssCatalog,
      CodeLanguageProfile.markdown => _markdownCatalog,
      CodeLanguageProfile.shell => _shellCatalog,
      CodeLanguageProfile.tomlYaml => _tomlCatalog,
      CodeLanguageProfile.yaml => _yamlCatalog,
      CodeLanguageProfile.sql => _sqlCatalog,
      CodeLanguageProfile.wgsl => _wgslCatalog,
      CodeLanguageProfile.braceCode => _genericBraceCatalog,
      CodeLanguageProfile.json ||
      CodeLanguageProfile.generic =>
        const <EditorCompletionItem>[],
    };
  }

  static EditorCompletionSnapshot? compute({
    required TextEditingValue value,
    required CodeLanguageProfile profile,
    bool forceTrigger = false,
  }) {
    if (!value.selection.isValid || !value.selection.isCollapsed) {
      return null;
    }
    final String text = value.text;
    final int cursor = value.selection.baseOffset.clamp(0, text.length);

    if (!forceTrigger &&
        cursor < text.length &&
        _isIdentChar(text.codeUnitAt(cursor))) {
      return null;
    }

    final int replaceStart = _findTokenStart(text, cursor, profile);
    final String prefix = text.substring(replaceStart, cursor);

    if (!forceTrigger &&
        prefix.length < RichEditorConstants.completionAutoTriggerMinChars) {
      return null;
    }

    final String lowerPrefix = prefix.toLowerCase();
    final List<EditorCompletionItem> catalog = _catalogForProfile(profile);
    final List<_RankedCompletion> ranked = <_RankedCompletion>[];
    final Set<String> seenLabels = <String>{};

    for (int i = 0; i < catalog.length; i++) {
      final EditorCompletionItem item = catalog[i];
      final int? tier = _matchTier(item.label, prefix, lowerPrefix, profile);
      if (tier != null) {
        ranked.add(
          _RankedCompletion(item: item, matchTier: tier, catalogOrder: i),
        );
        seenLabels.add(item.label);
      }
    }

    final int symbolOrderBase = catalog.length;
    int symbolIndex = 0;
    final int textLen = text.length;
    int i = 0;
    while (i < textLen) {
      final int code = text.codeUnitAt(i);
      if (_isIdentStart(code)) {
        final int tokenStart = i;
        i++;
        while (i < textLen && _isIdentChar(text.codeUnitAt(i))) {
          i++;
        }
        final int tokenEnd = i;
        final int tokenLen = tokenEnd - tokenStart;
        final bool overlapsActiveToken = tokenStart <= cursor &&
            cursor <= tokenEnd &&
            tokenStart == replaceStart;
        if (!overlapsActiveToken &&
            tokenLen >= RichEditorConstants.completionMinSymbolLength) {
          final String symbol = text.substring(tokenStart, tokenEnd);
          if (symbol != prefix && !seenLabels.contains(symbol)) {
            final int? tier = _matchTier(symbol, prefix, lowerPrefix, profile);
            if (tier != null) {
              seenLabels.add(symbol);
              ranked.add(
                _RankedCompletion(
                  item: EditorCompletionItem(
                    label: symbol,
                    insertText: symbol,
                    kind: EditorCompletionKind.symbol,
                    detail: RichEditorConstants.symbolInFileDetail,
                  ),
                  matchTier: tier,
                  catalogOrder: symbolOrderBase + symbolIndex,
                ),
              );
              symbolIndex++;
            }
          }
        }
      } else {
        i++;
      }
    }

    if (ranked.isEmpty) {
      return null;
    }

    ranked.sort((_RankedCompletion a, _RankedCompletion b) {
      final int tierCmp = a.matchTier.compareTo(b.matchTier);
      if (tierCmp != 0) return tierCmp;
      final int kindCmp =
          a.item.kind.sortOrder.compareTo(b.item.kind.sortOrder);
      if (kindCmp != 0) return kindCmp;
      return a.catalogOrder.compareTo(b.catalogOrder);
    });

    final int limit = ranked.length < RichEditorConstants.completionMaxItems
        ? ranked.length
        : RichEditorConstants.completionMaxItems;
    final List<EditorCompletionItem> items =
        List<EditorCompletionItem>.generate(
      limit,
      (int idx) => ranked[idx].item,
      growable: false,
    );

    return EditorCompletionSnapshot(
      replaceStart: replaceStart,
      replaceEnd: cursor,
      prefix: prefix,
      items: items,
    );
  }

  static TextEditingValue apply(
    TextEditingValue value,
    EditorCompletionSnapshot snapshot,
    EditorCompletionItem item,
  ) {
    final String text = value.text;
    final int start = snapshot.replaceStart.clamp(0, text.length);
    final int end = snapshot.replaceEnd.clamp(start, text.length);

    final int lineStart = start > 0 ? text.lastIndexOf('\n', start - 1) + 1 : 0;
    final String linePrefix = text.substring(lineStart, start);
    final String baseIndent = _extractRawLeadingWhitespace(linePrefix);

    final String rawInsert = item.insertText;
    final int backOffset = (item.cursorBackOffset ?? 0).clamp(
      0,
      rawInsert.length,
    );
    final int rawCursorSplit = rawInsert.length - backOffset;
    final String rawBefore = rawInsert.substring(0, rawCursorSplit);
    final String rawAfter = rawInsert.substring(rawCursorSplit);

    final String indentedBefore = baseIndent.isEmpty
        ? rawBefore
        : rawBefore.replaceAll('\n', '\n$baseIndent');
    final String indentedAfter = baseIndent.isEmpty
        ? rawAfter
        : rawAfter.replaceAll('\n', '\n$baseIndent');

    final String fullInsertion = '$indentedBefore$indentedAfter';
    final String nextText = text.replaceRange(start, end, fullInsertion);
    final int nextCursor =
        (start + indentedBefore.length).clamp(0, nextText.length);

    return TextEditingValue(
      text: nextText,
      selection: TextSelection.collapsed(offset: nextCursor),
    );
  }

  static String? ghostSuffix(
    TextEditingValue value,
    EditorCompletionSnapshot snapshot,
    EditorCompletionItem item,
  ) {
    if (!value.selection.isValid || !value.selection.isCollapsed) {
      return null;
    }
    if (value.selection.baseOffset != snapshot.replaceEnd) {
      return null;
    }
    final String prefix = snapshot.prefix;
    if (prefix.isEmpty) {
      return null;
    }
    final int newlineIdx = item.insertText.indexOf('\n');
    final String firstLine = newlineIdx < 0
        ? item.insertText
        : item.insertText.substring(0, newlineIdx);
    if (firstLine.length <= prefix.length) {
      return null;
    }
    if (firstLine.startsWith(prefix) ||
        firstLine.toLowerCase().startsWith(prefix.toLowerCase())) {
      return firstLine.substring(prefix.length);
    }
    return null;
  }

  static int? _matchTier(
    String label,
    String prefix,
    String lowerPrefix,
    CodeLanguageProfile profile,
  ) {
    if (prefix.isEmpty) {
      return _tierExactPrefix;
    }
    if (label.startsWith(prefix)) {
      return _tierExactPrefix;
    }
    final String lowerLabel = label.toLowerCase();
    if (lowerLabel.startsWith(lowerPrefix)) {
      return _tierFoldedPrefix;
    }
    if (profile == CodeLanguageProfile.html && !prefix.startsWith('<')) {
      final String stripped = label.startsWith('<!')
          ? label.substring(2)
          : (label.startsWith('<') ? label.substring(1) : label);
      if (stripped.startsWith(prefix)) {
        return _tierExactPrefix;
      }
      if (stripped.toLowerCase().startsWith(lowerPrefix)) {
        return _tierFoldedPrefix;
      }
    }
    if (profile == CodeLanguageProfile.rust &&
        !prefix.startsWith('#[') &&
        label.startsWith('#[')) {
      final String inner = label.substring(2);
      if (inner.startsWith(prefix)) {
        return _tierExactPrefix;
      }
      if (inner.toLowerCase().startsWith(lowerPrefix)) {
        return _tierFoldedPrefix;
      }
    }
    if (lowerLabel.contains(lowerPrefix)) {
      return _tierSubstring;
    }
    return null;
  }

  static int _findTokenStart(
    String text,
    int cursor,
    CodeLanguageProfile profile,
  ) {
    if (profile == CodeLanguageProfile.markdown) {
      final int lineStart =
          cursor > 0 ? text.lastIndexOf('\n', cursor - 1) + 1 : 0;
      int firstNonSpace = lineStart;
      while (firstNonSpace < cursor &&
          (text.codeUnitAt(firstNonSpace) == 0x20 ||
              text.codeUnitAt(firstNonSpace) == 0x09)) {
        firstNonSpace++;
      }
      final String leadingToken = text.substring(firstNonSpace, cursor);
      if (leadingToken.isNotEmpty && _isMarkdownTriggerPrefix(leadingToken)) {
        return firstNonSpace;
      }
    }

    int start = cursor;
    while (start > 0) {
      final int code = text.codeUnitAt(start - 1);
      if (_isIdentChar(code)) {
        start--;
      } else if (profile == CodeLanguageProfile.css && code == 0x2D) {
        start--;
      } else if (profile == CodeLanguageProfile.rust &&
          (code == 0x3A || code == 0x21)) {
        start--;
      } else if (profile == CodeLanguageProfile.javascript && code == 0x2E) {
        start--;
      } else {
        break;
      }
    }

    if (profile == CodeLanguageProfile.html && start > 0) {
      if (start >= 2 && text.substring(start - 2, start) == '<!') {
        start -= 2;
      } else if (text.codeUnitAt(start - 1) == 0x3C) {
        start -= 1;
      }
    } else if (profile == CodeLanguageProfile.rust &&
        start >= 2 &&
        text.substring(start - 2, start) == '#[') {
      start -= 2;
    } else if ((profile == CodeLanguageProfile.css ||
            profile == CodeLanguageProfile.wgsl) &&
        start > 0 &&
        text.codeUnitAt(start - 1) == 0x40) {
      start -= 1;
    } else if (profile == CodeLanguageProfile.tomlYaml &&
        start > 0 &&
        text.codeUnitAt(start - 1) == 0x5B) {
      start -= 1;
    }

    return start;
  }

  static bool _isMarkdownTriggerPrefix(String token) {
    final int first = token.codeUnitAt(0);
    return first == 0x23 || // '#'
        first == 0x2D || // '-'
        first == 0x60 || // '`'
        first == 0x7C || // '|'
        first == 0x5B; // '['
  }

  static String _extractRawLeadingWhitespace(String line) {
    int i = 0;
    while (i < line.length) {
      final int code = line.codeUnitAt(i);
      if (code == 0x20 || code == 0x09) {
        i++;
      } else {
        break;
      }
    }
    return line.substring(0, i);
  }

  static bool _isIdentStart(int code) {
    return (code >= 0x41 && code <= 0x5A) ||
        (code >= 0x61 && code <= 0x7A) ||
        code == 0x5F;
  }

  static bool _isIdentChar(int code) {
    return _isIdentStart(code) || (code >= 0x30 && code <= 0x39);
  }
}
