import 'package:flutter/foundation.dart';

import 'tool_visualization_json.dart';

/// Classification of a line inside a unified diff hunk
/// (`DiffLineKind`, visualization.rs, `rename_all = "snake_case"`).
enum DiffLineKind {
  /// Unchanged context line.
  context(wireName: 'context'),

  /// Added line.
  added(wireName: 'added'),

  /// Removed line.
  removed(wireName: 'removed');

  const DiffLineKind({required this.wireName});

  /// Serde `snake_case` variant name.
  final String wireName;

  /// Resolves a serde variant name, throwing
  /// [ToolVisualizationFormatException] for unknown values.
  static DiffLineKind fromWireName(String wireName) {
    for (final DiffLineKind kind in values) {
      if (kind.wireName == wireName) {
        return kind;
      }
    }
    throw ToolVisualizationFormatException(
      "unknown ${ToolVisualizationJson.kindKey} '$wireName' for diff line",
    );
  }
}

/// A single line inside a [DiffHunk] (`DiffHunkLine`, visualization.rs).
///
/// Mirrors the producer invariant of `parse_unified_diff_hunks`:
/// context lines carry both numbers, added lines carry [lineNumberAfter],
/// removed lines carry [lineNumberBefore].
@immutable
class DiffHunkLine {
  /// Creates a typed hunk line; throws [ToolVisualizationFormatException]
  /// when the numbering invariant for [kind] is violated.
  DiffHunkLine({
    required this.kind,
    required this.lineNumberBefore,
    required this.lineNumberAfter,
    required this.text,
  }) : anchorLineNumber = _resolveAnchor(
          kind,
          lineNumberBefore,
          lineNumberAfter,
        );

  /// Decodes a `DiffHunkLine` object.
  factory DiffHunkLine.fromJson(Map<String, Object?> json) {
    final JsonObjectReader reader = JsonObjectReader(json, 'DiffHunkLine');
    return DiffHunkLine(
      kind: DiffLineKind.fromWireName(
        reader.requireString(ToolVisualizationJson.kindKey),
      ),
      lineNumberBefore: reader.optionalInt(
        ToolVisualizationJson.lineNumberBefore,
      ),
      lineNumberAfter: reader.optionalInt(
        ToolVisualizationJson.lineNumberAfter,
      ),
      text: reader.requireString(ToolVisualizationJson.text),
    );
  }

  /// Validates the per-kind numbering invariant and returns the number a
  /// review comment anchors to (post-edit for context/added, pre-edit for
  /// removed).
  static int _resolveAnchor(DiffLineKind kind, int? before, int? after) {
    final int? anchor = switch (kind) {
      DiffLineKind.context => (before != null && after != null) ? after : null,
      DiffLineKind.added => after,
      DiffLineKind.removed => before,
    };
    if (anchor == null) {
      throw ToolVisualizationFormatException(
        'DiffHunkLine: ${kind.wireName} line is missing its required '
        '${ToolVisualizationJson.lineNumberBefore}/'
        '${ToolVisualizationJson.lineNumberAfter}',
      );
    }
    return anchor;
  }

  /// Line change classification.
  final DiffLineKind kind;

  /// 1-indexed line number in the pre-edit snapshot, if present.
  final int? lineNumberBefore;

  /// 1-indexed line number in the post-edit snapshot, if present.
  final int? lineNumberAfter;

  /// Text content without the leading `+`/`-`/space prefix.
  final String text;

  /// Line number a review comment anchors to: the post-edit number for context
  /// and added lines, the pre-edit number for removed lines.
  final int anchorLineNumber;

  /// Encodes this line in the Rust serde shape (inverse of [fromJson]).
  Map<String, Object?> toJson() {
    return <String, Object?>{
      ToolVisualizationJson.kindKey: kind.wireName,
      ToolVisualizationJson.lineNumberBefore: lineNumberBefore,
      ToolVisualizationJson.lineNumberAfter: lineNumberAfter,
      ToolVisualizationJson.text: text,
    };
  }
}

/// A parsed unified diff hunk (`DiffHunk`, visualization.rs).
@immutable
class DiffHunk {
  /// Creates a typed hunk.
  const DiffHunk({required this.header, required this.lines});

  /// Decodes a `DiffHunk` object.
  factory DiffHunk.fromJson(Map<String, Object?> json) {
    final JsonObjectReader reader = JsonObjectReader(json, 'DiffHunk');
    return DiffHunk(
      header: reader.requireString(ToolVisualizationJson.header),
      lines: reader.requireObjectList(
        ToolVisualizationJson.lines,
        DiffHunkLine.fromJson,
      ),
    );
  }

  /// Raw hunk header (`@@ -1,4 +1,5 @@`).
  final String header;

  /// Lines belonging to this hunk.
  final List<DiffHunkLine> lines;
}
