import 'dart:convert';

import 'package:flutter/material.dart';

import '../constants/theme_constants.dart';
import '../math/latex_ast.dart';
import 'rust_markdown_bridge.dart';

/// Semantic token classes produced by Rust `flm_markdown::TokenKind`.
enum FlmTokenKind {
  plain('Plain'),
  keyword('Keyword'),
  type('Type'),
  function_('Function'),
  variable('Variable'),
  string('String'),
  number('Number'),
  comment('Comment'),
  operator_('Operator'),
  punctuation('Punctuation'),
  attribute('Attribute'),
  constant('Constant'),
  tag('Tag'),
  property('Property'),
  regex('Regex'),
  escape('Escape'),
  markup('Markup'),
  error('Error');

  final String wireName;
  const FlmTokenKind(this.wireName);

  static FlmTokenKind fromWire(String raw) {
    for (final kind in FlmTokenKind.values) {
      if (kind.wireName == raw) return kind;
    }
    return FlmTokenKind.plain;
  }

  /// Resolves the syntax highlight color for dark and light themes.
  Color colorForBrightness({required bool isDark}) {
    return switch (this) {
      FlmTokenKind.keyword || FlmTokenKind.operator_ => isDark
          ? ThemeConstants.codeKeywordDark
          : ThemeConstants.codeKeywordLight,
      FlmTokenKind.type ||
      FlmTokenKind.constant =>
        isDark ? ThemeConstants.codeTypeDark : ThemeConstants.codeTypeLight,
      FlmTokenKind.function_ ||
      FlmTokenKind.property =>
        isDark ? const Color(0xFF79C0FF) : const Color(0xFF0550AE),
      FlmTokenKind.string ||
      FlmTokenKind.regex ||
      FlmTokenKind.escape =>
        isDark ? ThemeConstants.codeStringDark : ThemeConstants.codeStringLight,
      FlmTokenKind.number =>
        isDark ? const Color(0xFFFFA657) : const Color(0xFF953800),
      FlmTokenKind.comment => isDark
          ? ThemeConstants.codeCommentDark
          : ThemeConstants.codeCommentLight,
      FlmTokenKind.attribute ||
      FlmTokenKind.tag ||
      FlmTokenKind.markup =>
        isDark ? const Color(0xFFD2A8FF) : const Color(0xFF6639BA),
      FlmTokenKind.error =>
        isDark ? const Color(0xFFFF7B72) : const Color(0xFFCF222E),
      FlmTokenKind.plain ||
      FlmTokenKind.variable ||
      FlmTokenKind.punctuation =>
        isDark ? ThemeConstants.codeTextDark : ThemeConstants.codeBgDark,
    };
  }

  FontWeight get fontWeight => switch (this) {
        FlmTokenKind.keyword || FlmTokenKind.function_ => FontWeight.w600,
        _ => FontWeight.w400,
      };

  FontStyle get fontStyle => switch (this) {
        FlmTokenKind.comment => FontStyle.italic,
        _ => FontStyle.normal,
      };
}

/// One token span inside a [`FlmHighlightedLine`].
class FlmHighlightSpan {
  final FlmTokenKind kind;
  final String text;

  const FlmHighlightSpan({required this.kind, required this.text});

  factory FlmHighlightSpan.fromJson(Map<String, dynamic> json) {
    return FlmHighlightSpan(
      kind: FlmTokenKind.fromWire(json['kind'] as String? ?? 'Plain'),
      text: json['text'] as String? ?? '',
    );
  }
}

/// One syntax-highlighted line produced by `flm_markdown::HighlightedLine`.
class FlmHighlightedLine {
  static final Expando<String> _textCache = Expando<String>(
    'FlmHighlightedLine.text',
  );

  final List<FlmHighlightSpan> spans;

  const FlmHighlightedLine({required this.spans});

  String get text {
    if (spans.isEmpty) {
      return '';
    }
    if (spans.length == 1) {
      return spans.first.text;
    }
    return _textCache[this] ??=
        spans.map((FlmHighlightSpan s) => s.text).join();
  }

  factory FlmHighlightedLine.fromJson(Map<String, dynamic> json) {
    final rawSpans = json['spans'] as List<dynamic>? ?? const <dynamic>[];
    return FlmHighlightedLine(
      spans: rawSpans
          .whereType<Map<String, dynamic>>()
          .map(FlmHighlightSpan.fromJson)
          .toList(growable: false),
    );
  }

  static List<FlmHighlightedLine> listFromJsonString(String rawJson) {
    final decoded = jsonDecode(rawJson);
    if (decoded is! List<dynamic>) return const <FlmHighlightedLine>[];
    return decoded
        .whereType<Map<String, dynamic>>()
        .map(FlmHighlightedLine.fromJson)
        .toList(growable: false);
  }
}

/// Reader-mode webpage extraction result from `flm_markdown::ExtractedWebDocument`.
class FlmExtractedWebDocument {
  final String url;
  final String title;
  final String fileName;
  final String markdown;

  const FlmExtractedWebDocument({
    required this.url,
    required this.title,
    required this.fileName,
    required this.markdown,
  });

  factory FlmExtractedWebDocument.fromJson(Map<String, dynamic> json) {
    return FlmExtractedWebDocument(
      url: json['url'] as String? ?? '',
      title: json['title'] as String? ?? 'Webpage',
      fileName: json['file_name'] as String? ?? 'fetched_page.md',
      markdown: json['markdown'] as String? ?? '',
    );
  }
}

/// Parsed Markdown document (`flm_markdown::MdDocument`).
class FlmMdDocument {
  final List<FlmMdBlock> blocks;

  const FlmMdDocument({required this.blocks});

  factory FlmMdDocument.fromJson(
    Map<String, dynamic> json, {
    bool alreadyEnriched = false,
  }) {
    final rawBlocks = json['blocks'] as List<dynamic>? ?? const <dynamic>[];
    return FlmMdDocument(
      blocks: rawBlocks
          .map(
            (Object? raw) =>
                FlmMdBlock.fromJson(raw, alreadyEnriched: alreadyEnriched),
          )
          .toList(growable: false),
    );
  }
}

/// Strongly-typed per-stream incremental Markdown block delta produced by Rust
/// `flm_markdown::StreamingMarkdownDelta`.
class FlmStreamingMarkdownDelta {
  static const String _keyReset = 'reset';
  static const String _keyCommittedTotal = 'committed_total';
  static const String _keyNewCommittedBlocks = 'new_committed_blocks';
  static const String _keyTailBlocks = 'tail_blocks';

  final bool reset;
  final int committedTotal;
  final List<FlmMdBlock> newCommittedBlocks;
  final List<FlmMdBlock> tailBlocks;

  const FlmStreamingMarkdownDelta({
    required this.reset,
    required this.committedTotal,
    required this.newCommittedBlocks,
    required this.tailBlocks,
  });

  bool get isEmpty => committedTotal == 0 && tailBlocks.isEmpty;

  factory FlmStreamingMarkdownDelta.fromJson(
    Map<String, dynamic> json, {
    bool alreadyEnriched = true,
  }) {
    final Object? rawReset = json[_keyReset];
    final Object? rawCommittedTotal = json[_keyCommittedTotal];
    final Object? rawNewCommitted = json[_keyNewCommittedBlocks];
    final Object? rawTail = json[_keyTailBlocks];
    if (rawReset is! bool ||
        rawCommittedTotal is! num ||
        rawNewCommitted is! List<dynamic> ||
        rawTail is! List<dynamic>) {
      throw const FormatException(
        'Invalid StreamingMarkdownDelta JSON payload: missing required fields.',
      );
    }
    final int parsedCommittedTotal = rawCommittedTotal.toInt();
    if (parsedCommittedTotal < 0) {
      throw FormatException(
        'Invalid StreamingMarkdownDelta committed_total: $parsedCommittedTotal',
      );
    }
    return FlmStreamingMarkdownDelta(
      reset: rawReset,
      committedTotal: parsedCommittedTotal,
      newCommittedBlocks: rawNewCommitted
          .map(
            (Object? raw) =>
                FlmMdBlock.fromJson(raw, alreadyEnriched: alreadyEnriched),
          )
          .toList(growable: false),
      tailBlocks: rawTail
          .map(
            (Object? raw) =>
                FlmMdBlock.fromJson(raw, alreadyEnriched: alreadyEnriched),
          )
          .toList(growable: false),
    );
  }
}

/// Block-level AST node from `flm_markdown::MdBlock`.
sealed class FlmMdBlock {
  const FlmMdBlock();

  factory FlmMdBlock.fromJson(Object? raw, {bool alreadyEnriched = false}) {
    if (raw == 'ThematicBreak') {
      return const FlmMdThematicBreakBlock();
    }
    if (raw is! Map<String, dynamic> || raw.isEmpty) {
      return const FlmMdParagraphBlock(inlines: <FlmMdInline>[]);
    }
    final key = raw.keys.first;
    final payload = raw[key];
    return switch (key) {
      'Paragraph' when payload is Map<String, dynamic> =>
        _parseParagraphOrMathBlock(payload, alreadyEnriched: alreadyEnriched),
      'Heading' when payload is Map<String, dynamic> => FlmMdHeadingBlock(
          level: _parseHeadingLevel(payload['level'] as String? ?? 'H1'),
          inlines: FlmMdInline.listFromJson(
            payload['inlines'],
            alreadyEnriched: alreadyEnriched,
          ),
        ),
      'CodeBlock' when payload is Map<String, dynamic> =>
        _parseCodeOrMathBlock(payload),
      'BlockQuote' when payload is Map<String, dynamic> => FlmMdBlockQuoteBlock(
          blocks: (payload['blocks'] as List<dynamic>? ?? const <dynamic>[])
              .map(
                (Object? item) =>
                    FlmMdBlock.fromJson(item, alreadyEnriched: alreadyEnriched),
              )
              .toList(growable: false),
        ),
      'List' when payload is Map<String, dynamic> => FlmMdListBlock.fromPayload(
          payload,
          alreadyEnriched: alreadyEnriched,
        ),
      'Table' when payload is Map<String, dynamic> =>
        FlmMdTableBlock.fromPayload(payload, alreadyEnriched: alreadyEnriched),
      'Math' when payload is Map<String, dynamic> => FlmMdMathBlock(
          latex: payload['latex'] as String? ?? '',
          ast: payload['ast'] is Map<String, dynamic>
              ? MathNode.fromJson(payload['ast'] as Map<String, dynamic>)
              : null,
        ),
      'Html' when payload is Map<String, dynamic> => FlmMdHtmlBlock(
          raw: payload['raw'] as String? ?? '',
        ),
      _ => const FlmMdParagraphBlock(inlines: <FlmMdInline>[]),
    };
  }

  static const String _displayDollarDelim = r'$$';
  static const String _displayBracketOpen = r'\[';
  static const String _displayBracketClose = r'\]';
  static const int _displayMathMinLen = 5;

  static String? _tryExtractStandaloneDisplayMath(String rawText) {
    final String trimmed = rawText.trim();
    if (trimmed.length < _displayMathMinLen) {
      return null;
    }
    if (trimmed.startsWith(_displayDollarDelim) &&
        trimmed.endsWith(_displayDollarDelim)) {
      final String inner = trimmed
          .substring(
            _displayDollarDelim.length,
            trimmed.length - _displayDollarDelim.length,
          )
          .trim();
      return inner.isNotEmpty ? inner : null;
    }
    if (trimmed.startsWith(_displayBracketOpen) &&
        trimmed.endsWith(_displayBracketClose)) {
      final String inner = trimmed
          .substring(
            _displayBracketOpen.length,
            trimmed.length - _displayBracketClose.length,
          )
          .trim();
      return inner.isNotEmpty ? inner : null;
    }
    return null;
  }

  static FlmMdBlock _parseParagraphOrMathBlock(
    Map<String, dynamic> payload, {
    required bool alreadyEnriched,
  }) {
    final inlines = FlmMdInline.listFromJson(
      payload['inlines'],
      alreadyEnriched: alreadyEnriched,
    );
    final nonEmpty = inlines.where((inline) {
      if (inline is FlmMdSoftBreakInline || inline is FlmMdHardBreakInline) {
        return false;
      }
      if (inline is FlmMdTextInline && inline.text.trim().isEmpty) {
        return false;
      }
      return true;
    }).toList(growable: false);
    if (nonEmpty.length == 1) {
      final single = nonEmpty.first;
      if (single is FlmMdMathInline && single.isDisplay) {
        return FlmMdMathBlock(latex: single.latex, ast: single.ast);
      }
      if (single is FlmMdTextInline) {
        final String? standaloneLatex =
            _tryExtractStandaloneDisplayMath(single.text);
        if (standaloneLatex != null) {
          return FlmMdMathBlock(latex: standaloneLatex);
        }
      }
    }
    return FlmMdParagraphBlock(inlines: inlines);
  }

  static FlmMdBlock _parseCodeOrMathBlock(Map<String, dynamic> payload) {
    final lang = _parseCodeLanguage(payload['language']);
    final cleanLang = lang.trim().toLowerCase();
    final lines = (payload['lines'] as List<dynamic>? ?? const <dynamic>[])
        .whereType<Map<String, dynamic>>()
        .map(FlmHighlightedLine.fromJson)
        .toList(growable: false);
    if (cleanLang == 'latex' || cleanLang == 'math' || cleanLang == 'tex') {
      final String rawLatex = lines.map((l) => l.text).join('\n').trim();
      return FlmMdMathBlock(
        latex: rawLatex,
        ast: RustMarkdownBridge.parseLatex(rawLatex),
      );
    }
    return FlmMdCodeBlock(language: lang, lines: lines);
  }

  static int _parseHeadingLevel(String wire) => switch (wire) {
        'H1' => 1,
        'H2' => 2,
        'H3' => 3,
        'H4' => 4,
        'H5' => 5,
        'H6' => 6,
        _ => 1,
      };

  static String _parseCodeLanguage(Object? rawLang) {
    if (rawLang is Map<String, dynamic>) {
      final named = rawLang['Named'];
      if (named is String) return named;
    }
    return '';
  }

  /// Structural equality between two parsed AST blocks used to memoize sealed
  /// prefix block widgets across streaming Markdown updates.
  static bool structurallyEquals(FlmMdBlock a, FlmMdBlock b) {
    if (identical(a, b)) return true;
    return switch ((a, b)) {
      (FlmMdParagraphBlock pa, FlmMdParagraphBlock pb) =>
        FlmMdInline.listStructurallyEquals(pa.inlines, pb.inlines),
      (FlmMdHeadingBlock ha, FlmMdHeadingBlock hb) => ha.level == hb.level &&
          FlmMdInline.listStructurallyEquals(ha.inlines, hb.inlines),
      (FlmMdCodeBlock ca, FlmMdCodeBlock cb) =>
        ca.language == cb.language && _codeLinesEqual(ca.lines, cb.lines),
      (FlmMdMathBlock ma, FlmMdMathBlock mb) => ma.latex == mb.latex,
      (FlmMdBlockQuoteBlock qa, FlmMdBlockQuoteBlock qb) =>
        listStructurallyEquals(qa.blocks, qb.blocks),
      (FlmMdListBlock la, FlmMdListBlock lb) => la.ordered == lb.ordered &&
          la.startNumber == lb.startNumber &&
          _listItemsEqual(la.items, lb.items),
      (FlmMdTableBlock ta, FlmMdTableBlock tb) => _tablesEqual(ta, tb),
      (FlmMdThematicBreakBlock(), FlmMdThematicBreakBlock()) => true,
      (FlmMdHtmlBlock ha, FlmMdHtmlBlock hb) => ha.raw == hb.raw,
      _ => false,
    };
  }

  /// Element-wise structural equality across two [FlmMdBlock] lists.
  static bool listStructurallyEquals(List<FlmMdBlock> a, List<FlmMdBlock> b) {
    if (identical(a, b)) return true;
    if (a.length != b.length) return false;
    for (int i = 0; i < a.length; i++) {
      if (!structurallyEquals(a[i], b[i])) return false;
    }
    return true;
  }

  static bool _listItemsEqual(List<FlmMdListItem> a, List<FlmMdListItem> b) {
    if (a.length != b.length) return false;
    for (int i = 0; i < a.length; i++) {
      if (a[i].taskChecked != b[i].taskChecked ||
          !listStructurallyEquals(a[i].blocks, b[i].blocks)) {
        return false;
      }
    }
    return true;
  }

  static bool _tablesEqual(FlmMdTableBlock a, FlmMdTableBlock b) {
    if (a.alignments.length != b.alignments.length ||
        a.header.length != b.header.length ||
        a.rows.length != b.rows.length) {
      return false;
    }
    for (int i = 0; i < a.alignments.length; i++) {
      if (a.alignments[i] != b.alignments[i]) return false;
    }
    for (int i = 0; i < a.header.length; i++) {
      if (!FlmMdInline.listStructurallyEquals(a.header[i], b.header[i])) {
        return false;
      }
    }
    for (int r = 0; r < a.rows.length; r++) {
      if (a.rows[r].length != b.rows[r].length) return false;
      for (int c = 0; c < a.rows[r].length; c++) {
        if (!FlmMdInline.listStructurallyEquals(a.rows[r][c], b.rows[r][c])) {
          return false;
        }
      }
    }
    return true;
  }

  static bool _codeLinesEqual(
    List<FlmHighlightedLine> a,
    List<FlmHighlightedLine> b,
  ) {
    if (a.length != b.length) return false;
    for (int i = 0; i < a.length; i++) {
      final List<FlmHighlightSpan> sa = a[i].spans;
      final List<FlmHighlightSpan> sb = b[i].spans;
      if (sa.length != sb.length) return false;
      for (int j = 0; j < sa.length; j++) {
        if (sa[j].kind != sb[j].kind || sa[j].text != sb[j].text) {
          return false;
        }
      }
    }
    return true;
  }
}

class FlmMdParagraphBlock extends FlmMdBlock {
  final List<FlmMdInline> inlines;
  const FlmMdParagraphBlock({required this.inlines});
}

class FlmMdHeadingBlock extends FlmMdBlock {
  final int level;
  final List<FlmMdInline> inlines;
  const FlmMdHeadingBlock({required this.level, required this.inlines});
}

class FlmMdCodeBlock extends FlmMdBlock {
  static final Expando<String> _plainCodeCache = Expando<String>(
    'FlmMdCodeBlock.plainCode',
  );

  final String language;
  final List<FlmHighlightedLine> lines;
  const FlmMdCodeBlock({required this.language, required this.lines});

  String get plainCode {
    if (lines.isEmpty) {
      return '';
    }
    if (lines.length == 1) {
      return lines.first.text;
    }
    return _plainCodeCache[this] ??=
        lines.map((FlmHighlightedLine l) => l.text).join('\n');
  }
}

class FlmMdBlockQuoteBlock extends FlmMdBlock {
  final List<FlmMdBlock> blocks;
  const FlmMdBlockQuoteBlock({required this.blocks});
}

class FlmMdListItem {
  final bool? taskChecked;
  final List<FlmMdBlock> blocks;

  const FlmMdListItem({required this.taskChecked, required this.blocks});

  factory FlmMdListItem.fromJson(
    Map<String, dynamic> json, {
    bool alreadyEnriched = false,
  }) {
    final taskRaw = json['task'] as String?;
    final bool? checked = switch (taskRaw) {
      'Done' => true,
      'Todo' => false,
      _ => null,
    };
    final rawBlocks = json['blocks'] as List<dynamic>? ?? const <dynamic>[];
    return FlmMdListItem(
      taskChecked: checked,
      blocks: rawBlocks
          .map(
            (Object? item) =>
                FlmMdBlock.fromJson(item, alreadyEnriched: alreadyEnriched),
          )
          .toList(growable: false),
    );
  }
}

class FlmMdListBlock extends FlmMdBlock {
  final bool ordered;
  final int startNumber;
  final List<FlmMdListItem> items;

  const FlmMdListBlock({
    required this.ordered,
    required this.startNumber,
    required this.items,
  });

  factory FlmMdListBlock.fromPayload(
    Map<String, dynamic> payload, {
    bool alreadyEnriched = false,
  }) {
    final kindRaw = payload['kind'];
    var ordered = false;
    var startNumber = 1;
    if (kindRaw is Map<String, dynamic> && kindRaw.containsKey('Numbered')) {
      ordered = true;
      final numbered = kindRaw['Numbered'];
      if (numbered is Map<String, dynamic>) {
        startNumber = (numbered['start'] as num?)?.toInt() ?? 1;
      }
    }
    final rawItems = payload['items'] as List<dynamic>? ?? const <dynamic>[];
    return FlmMdListBlock(
      ordered: ordered,
      startNumber: startNumber,
      items: rawItems
          .whereType<Map<String, dynamic>>()
          .map(
            (Map<String, dynamic> item) =>
                FlmMdListItem.fromJson(item, alreadyEnriched: alreadyEnriched),
          )
          .toList(growable: false),
    );
  }
}

class FlmMdTableBlock extends FlmMdBlock {
  final List<TextAlign> alignments;
  final List<List<FlmMdInline>> header;
  final List<List<List<FlmMdInline>>> rows;

  const FlmMdTableBlock({
    required this.alignments,
    required this.header,
    required this.rows,
  });

  factory FlmMdTableBlock.fromPayload(
    Map<String, dynamic> payload, {
    bool alreadyEnriched = false,
  }) {
    final rawAligns =
        payload['alignments'] as List<dynamic>? ?? const <dynamic>[];
    final alignments = rawAligns.map((a) {
      return switch (a) {
        'Center' => TextAlign.center,
        'Right' => TextAlign.right,
        _ => TextAlign.left,
      };
    }).toList(growable: false);

    final rawHeader = payload['header'] as List<dynamic>? ?? const <dynamic>[];
    final header = rawHeader
        .map(
          (Object? cell) => FlmMdInline.listFromJson(
            cell,
            alreadyEnriched: alreadyEnriched,
          ),
        )
        .toList(growable: false);

    final rawRows = payload['rows'] as List<dynamic>? ?? const <dynamic>[];
    final rows = rawRows
        .whereType<List<dynamic>>()
        .map(
          (List<dynamic> row) => row
              .map(
                (Object? cell) => FlmMdInline.listFromJson(
                  cell,
                  alreadyEnriched: alreadyEnriched,
                ),
              )
              .toList(growable: false),
        )
        .toList(growable: false);

    return FlmMdTableBlock(alignments: alignments, header: header, rows: rows);
  }
}

class FlmMdThematicBreakBlock extends FlmMdBlock {
  const FlmMdThematicBreakBlock();
}

class FlmMdMathBlock extends FlmMdBlock {
  final String latex;
  final MathNode? ast;
  const FlmMdMathBlock({required this.latex, this.ast});
}

class FlmMdHtmlBlock extends FlmMdBlock {
  final String raw;
  const FlmMdHtmlBlock({required this.raw});
}

/// Inline-level AST node from `flm_markdown::MdInline` / `flm_markdown::EnrichedInline`.
sealed class FlmMdInline {
  const FlmMdInline();

  /// Element-wise structural equality across two [FlmMdInline] lists.
  static bool listStructurallyEquals(List<FlmMdInline> a, List<FlmMdInline> b) {
    if (identical(a, b)) return true;
    if (a.length != b.length) return false;
    for (int i = 0; i < a.length; i++) {
      final bool eq = switch ((a[i], b[i])) {
        (FlmMdTextInline ta, FlmMdTextInline tb) => ta.text == tb.text,
        (FlmMdCodeInline ca, FlmMdCodeInline cb) => ca.code == cb.code,
        (FlmMdStrongInline sa, FlmMdStrongInline sb) =>
          listStructurallyEquals(sa.children, sb.children),
        (FlmMdEmphasisInline ea, FlmMdEmphasisInline eb) =>
          listStructurallyEquals(ea.children, eb.children),
        (FlmMdStrikethroughInline sa, FlmMdStrikethroughInline sb) =>
          listStructurallyEquals(sa.children, sb.children),
        (FlmMdLinkInline la, FlmMdLinkInline lb) => la.url == lb.url &&
            la.title == lb.title &&
            listStructurallyEquals(la.children, lb.children),
        (FlmMdMathInline ma, FlmMdMathInline mb) =>
          ma.latex == mb.latex && ma.isDisplay == mb.isDisplay,
        (FlmMdImageInline ia, FlmMdImageInline ib) =>
          ia.url == ib.url && ia.alt == ib.alt,
        (FlmMdTaskMarkerInline ta, FlmMdTaskMarkerInline tb) =>
          ta.checked == tb.checked,
        (FlmMdSoftBreakInline(), FlmMdSoftBreakInline()) => true,
        (FlmMdHardBreakInline(), FlmMdHardBreakInline()) => true,
        _ => false,
      };
      if (!eq) return false;
    }
    return true;
  }

  static const String _inlineDollarDelim = r'$';
  static const String _inlineParenOpen = r'\(';
  static const String _inlineBracketOpen = r'\[';

  static List<FlmMdInline> listFromJson(
    Object? rawList, {
    bool alreadyEnriched = false,
  }) {
    if (rawList is! List<dynamic>) return const <FlmMdInline>[];
    if (alreadyEnriched) {
      return <FlmMdInline>[
        for (final Object? item in rawList)
          FlmMdInline.fromJson(item, alreadyEnriched: true),
      ];
    }
    final List<FlmMdInline> expanded = <FlmMdInline>[];
    for (final Object? item in rawList) {
      final FlmMdInline parsed = FlmMdInline.fromJson(item);
      if (parsed is FlmMdTextInline &&
          (parsed.text.contains(_inlineDollarDelim) ||
              parsed.text.contains(_inlineParenOpen) ||
              parsed.text.contains(_inlineBracketOpen))) {
        expanded.addAll(RustMarkdownBridge.expandInlineMath(parsed.text));
      } else {
        expanded.add(parsed);
      }
    }
    return expanded;
  }

  factory FlmMdInline.fromJson(Object? raw, {bool alreadyEnriched = false}) {
    if (raw == 'SoftBreak') return const FlmMdSoftBreakInline();
    if (raw == 'HardBreak') return const FlmMdHardBreakInline();
    if (raw is! Map<String, dynamic> || raw.isEmpty) {
      return const FlmMdTextInline('');
    }
    final key = raw.keys.first;
    final val = raw[key];
    return switch (key) {
      'Text' when val is String => FlmMdTextInline(val),
      'Code' when val is String => FlmMdCodeInline(val),
      'Math' when val is String => FlmMdMathInline(val),
      'Math' when val is Map<String, dynamic> => FlmMdMathInline(
          val['latex'] as String? ?? '',
          isDisplay:
              val['display'] as bool? ?? val['isDisplay'] as bool? ?? false,
          ast: val['ast'] is Map<String, dynamic>
              ? MathNode.fromJson(val['ast'] as Map<String, dynamic>)
              : null,
        ),
      'Emphasis' => FlmMdEmphasisInline(
          listFromJson(val, alreadyEnriched: alreadyEnriched),
        ),
      'Strong' => FlmMdStrongInline(
          listFromJson(val, alreadyEnriched: alreadyEnriched),
        ),
      'Strikethrough' => FlmMdStrikethroughInline(
          listFromJson(val, alreadyEnriched: alreadyEnriched),
        ),
      'Link' when val is Map<String, dynamic> => FlmMdLinkInline(
          url: val['url'] as String? ?? '',
          title: val['title'] as String?,
          children: listFromJson(
            val['children'],
            alreadyEnriched: alreadyEnriched,
          ),
        ),
      'ResourceLink' when val is Map<String, dynamic> =>
        _parseResourceLinkInline(val),
      'Image' when val is Map<String, dynamic> => FlmMdImageInline(
          url: val['url'] as String? ?? '',
          alt: val['alt'] as String? ?? '',
        ),
      'TaskMarker' when val is String => FlmMdTaskMarkerInline(
          checked: val == 'Done',
        ),
      _ => const FlmMdTextInline(''),
    };
  }

  static final RegExp _trailingLineNumberPattern = RegExp(r':\d+$');

  static String _buildFileResourceUrl(
    Map<String, dynamic> kindPayload,
    String fallbackLabel,
  ) {
    final String basePath = kindPayload['resolved_path'] as String? ??
        kindPayload['raw_path'] as String? ??
        fallbackLabel;
    final int? line = (kindPayload['line'] as num?)?.toInt();
    final int? endLine = (kindPayload['end_line'] as num?)?.toInt();
    if (line != null &&
        !basePath.contains('#L') &&
        !_trailingLineNumberPattern.hasMatch(basePath)) {
      if (endLine != null && endLine > line) {
        return 'file://$basePath#L$line-$endLine';
      }
      return 'file://$basePath:$line';
    }
    return 'file://$basePath';
  }

  static FlmMdInline _parseResourceLinkInline(Map<String, dynamic> val) {
    final String rawText = val['raw_text'] as String? ?? '';
    final String label = (val['label'] as String?)?.isNotEmpty == true
        ? val['label'] as String
        : rawText;
    String url = '';
    final Object? kind = val['kind'];
    if (kind is Map<String, dynamic> && kind.isNotEmpty) {
      final String kindKey = kind.keys.first;
      final Object? kindPayload = kind[kindKey];
      if (kindPayload is Map<String, dynamic>) {
        url = switch (kindKey) {
          'Web' => kindPayload['url'] as String? ?? '',
          'File' => _buildFileResourceUrl(kindPayload, label),
          'Symbol' => 'symbol://${kindPayload['symbol'] as String? ?? label}',
          'ToolCall' =>
            'tool://${kindPayload['tool_name'] as String? ?? label}',
          _ => '',
        };
      }
    }
    return FlmMdLinkInline(
      url: url,
      title: rawText.isNotEmpty ? rawText : null,
      children: <FlmMdInline>[FlmMdTextInline(label)],
    );
  }
}

class FlmMdMathInline extends FlmMdInline {
  final String latex;
  final bool isDisplay;
  final MathNode? ast;
  const FlmMdMathInline(this.latex, {this.isDisplay = false, this.ast});
}

class FlmMdTextInline extends FlmMdInline {
  final String text;
  const FlmMdTextInline(this.text);
}

class FlmMdCodeInline extends FlmMdInline {
  final String code;
  const FlmMdCodeInline(this.code);
}

class FlmMdEmphasisInline extends FlmMdInline {
  final List<FlmMdInline> children;
  const FlmMdEmphasisInline(this.children);
}

class FlmMdStrongInline extends FlmMdInline {
  final List<FlmMdInline> children;
  const FlmMdStrongInline(this.children);
}

class FlmMdStrikethroughInline extends FlmMdInline {
  final List<FlmMdInline> children;
  const FlmMdStrikethroughInline(this.children);
}

class FlmMdLinkInline extends FlmMdInline {
  final String url;
  final String? title;
  final List<FlmMdInline> children;
  const FlmMdLinkInline({
    required this.url,
    required this.title,
    required this.children,
  });
}

class FlmMdImageInline extends FlmMdInline {
  final String url;
  final String alt;
  const FlmMdImageInline({required this.url, required this.alt});
}

class FlmMdSoftBreakInline extends FlmMdInline {
  const FlmMdSoftBreakInline();
}

class FlmMdHardBreakInline extends FlmMdInline {
  const FlmMdHardBreakInline();
}

class FlmMdTaskMarkerInline extends FlmMdInline {
  final bool checked;
  const FlmMdTaskMarkerInline({required this.checked});
}
