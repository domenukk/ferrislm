import 'dart:convert';

import 'package:flutter/foundation.dart';

import '../../../composer/models/line_review_comment.dart';
import '../../models/tool_execution.dart';
import '../../models/tool_visualization.dart';
import '../tool_visualization_cards.dart';

/// User-facing strings owned by the file inspector modal.
abstract final class FileInspectionStrings {
  static const String noFileDiffForTool =
      'This tool call produced no file diff';
  static const String emptyFile = 'File is empty';
  static const String noSnapshotForComment =
      'No file snapshot is attached to this comment';
  static const String snapshotUnreadablePrefix = 'Unreadable file snapshot: ';
  static const String actionVerbEdited = 'Edited';
  static const String actionVerbRead = 'Read';
  static const String hunkUnitSingular = 'hunk';
  static const String hunkUnitPlural = 'hunks';
  static const String removedRowIdPrefix = 'removed_';
}

/// One selectable row inside the inspector, derived from a typed
/// [DiffHunkLine] (file views are context-only rows).
@immutable
class InspectedFileLine {
  const InspectedFileLine({
    required this.rowId,
    required this.kind,
    required this.lineNumber,
    required this.lineNumberBefore,
    required this.lineNumberAfter,
    required this.text,
  });

  /// Builds a row from a typed hunk [line] using the allocator-provided
  /// unique [rowId].
  factory InspectedFileLine.fromHunkLine(
    DiffHunkLine line, {
    required String rowId,
  }) {
    return InspectedFileLine(
      rowId: rowId,
      kind: line.kind,
      lineNumber: line.anchorLineNumber,
      lineNumberBefore: line.lineNumberBefore,
      lineNumberAfter: line.lineNumberAfter,
      text: line.text,
    );
  }

  /// Unique row identity used for widget keys (`file_line_row_<rowId>`).
  ///
  /// Context and added rows use their post-edit line number, removed rows use
  /// `removed_<pre-edit line number>`, so `file_line_row_3` keeps addressing
  /// "line 3 of the file the user sees".
  final String rowId;

  /// Change classification.
  final DiffLineKind kind;

  /// Line number a review comment anchors to (see [DiffHunkLine.anchorLineNumber]).
  final int lineNumber;

  /// Pre-edit line number, if any.
  final int? lineNumberBefore;

  /// Post-edit line number, if any.
  final int? lineNumberAfter;

  /// Code text without diff prefix.
  final String text;

  bool get isAddition => kind == DiffLineKind.added;

  bool get isDeletion => kind == DiffLineKind.removed;

  /// Text carrying the unified-diff marker (`+`/`-`) for persisted comments;
  /// context rows stay unprefixed.
  String get prefixedText => switch (kind) {
        DiffLineKind.added => '+$text',
        DiffLineKind.removed => '-$text',
        DiffLineKind.context => text,
      };

  /// Converts back to the wire representation (used by snapshot encoding).
  DiffHunkLine toHunkLine() {
    return DiffHunkLine(
      kind: kind,
      lineNumberBefore: lineNumberBefore,
      lineNumberAfter: lineNumberAfter,
      text: text,
    );
  }
}

/// Allocates unique [InspectedFileLine.rowId]s for a list of hunk lines.
final class _RowIdAllocator {
  final Set<String> _taken = <String>{};

  String allocate(DiffHunkLine line) {
    final String base = line.kind == DiffLineKind.removed
        ? '${FileInspectionStrings.removedRowIdPrefix}${line.anchorLineNumber}'
        : '${line.anchorLineNumber}';
    String candidate = base;
    int suffix = 1;
    while (_taken.contains(candidate)) {
      suffix++;
      candidate = '${base}_$suffix';
    }
    _taken.add(candidate);
    return candidate;
  }

  List<InspectedFileLine> allocateAll(Iterable<DiffHunkLine> lines) {
    return lines
        .map(
          (DiffHunkLine line) =>
              InspectedFileLine.fromHunkLine(line, rowId: allocate(line)),
        )
        .toList(growable: false);
  }
}

/// Typed content of the interactive file inspector: either rows to render or
/// an explicit empty-state message. Nothing here is ever synthesized.
@immutable
class FileInspection {
  const FileInspection({
    required this.title,
    required this.lines,
    required this.emptyStateMessage,
    this.canRevert = false,
  });

  /// Rows from a typed `file_diff` payload (all hunks flattened).
  factory FileInspection.fromFileDiff(FileDiffVisualization diff) {
    final List<InspectedFileLine> rows = _RowIdAllocator().allocateAll(
      diff.hunks.expand((DiffHunk hunk) => hunk.lines),
    );
    return FileInspection(
      title: diff.path,
      lines: rows,
      emptyStateMessage: DiffViewerCard.noTextualChangesLabel,
      canRevert: diff.canRevert,
    );
  }

  /// Context-only rows from a typed `file_view` payload, numbered from the
  /// backend-reported start line.
  factory FileInspection.fromFileView(FileViewVisualization view) {
    final List<String> contentLines = view.contentLines;
    final List<DiffHunkLine> hunkLines = <DiffHunkLine>[
      for (int index = 0; index < contentLines.length; index++)
        DiffHunkLine(
          kind: DiffLineKind.context,
          lineNumberBefore: view.startLine + index,
          lineNumberAfter: view.startLine + index,
          text: contentLines[index],
        ),
    ];
    return FileInspection(
      title: view.path,
      lines: _RowIdAllocator().allocateAll(hunkLines),
      emptyStateMessage: FileInspectionStrings.emptyFile,
    );
  }

  /// Content for a tool call: file diff/view rows when the typed
  /// visualization provides them, otherwise an explicit empty state (the tool
  /// name is used as [title]).
  factory FileInspection.fromTool(ToolExecution tool) {
    return switch (tool.visualization) {
      final FileDiffVisualization diff => FileInspection.fromFileDiff(diff),
      final FileViewVisualization view => FileInspection.fromFileView(view),
      final MalformedToolVisualization malformed => FileInspection(
          title: tool.name,
          lines: const <InspectedFileLine>[],
          emptyStateMessage:
              '${ToolVisualizationStrings.malformedVisualizationPrefix}${malformed.reason}',
        ),
      ShellCommandVisualization() ||
      SubagentTreeVisualization() ||
      null =>
        FileInspection(
          title: tool.name,
          lines: const <InspectedFileLine>[],
          emptyStateMessage: FileInspectionStrings.noFileDiffForTool,
        ),
    };
  }

  /// Content for re-opening a persisted [LineReviewComment]:
  /// 1. Decodes a JSON `DiffHunkLine` snapshot written by [encodeSnapshot], or
  /// 2. Converts plain-text file source (`FilePreviewWorkbench`, `CodeBlockView`, Studio)
  ///    into numbered context lines, or
  /// 3. Renders the anchored `lineContent` snippet (e.g. from `DiffView` or a sent
  ///    `MessageBubble` comment pill) when no full-file snapshot is attached, or
  /// 4. Falls back to an explicit empty state when both snapshot and line snippet are empty.
  factory FileInspection.fromComment(LineReviewComment comment) {
    final String? snapshot = comment.fullFileSource;
    if (snapshot != null && snapshot.isNotEmpty) {
      final String trimmedSnapshot = snapshot.trimLeft();
      if (trimmedSnapshot.startsWith('[{')) {
        try {
          final List<InspectedFileLine> decodedLines = decodeSnapshot(snapshot);
          if (decodedLines.isNotEmpty) {
            return FileInspection(
              title: comment.filePath,
              lines: decodedLines,
              emptyStateMessage: FileInspectionStrings.emptyFile,
            );
          }
        } on FormatException catch (error, stackTrace) {
          debugPrint(
            '[FileInspection] FormatException decoding JSON snapshot for ${comment.filePath}: $error\n$stackTrace',
          );
        } on ToolVisualizationFormatException catch (error, stackTrace) {
          debugPrint(
            '[FileInspection] ToolVisualizationFormatException decoding snapshot for ${comment.filePath}: $error\n$stackTrace',
          );
        }
      }
      final List<String> plainLines =
          snapshot.replaceAll('\r\n', '\n').replaceAll('\r', '\n').split('\n');
      final List<DiffHunkLine> hunkLines = <DiffHunkLine>[
        for (int index = 0; index < plainLines.length; index++)
          DiffHunkLine(
            kind: DiffLineKind.context,
            lineNumberBefore: index + 1,
            lineNumberAfter: index + 1,
            text: plainLines[index],
          ),
      ];
      return FileInspection(
        title: comment.filePath,
        lines: _RowIdAllocator().allocateAll(hunkLines),
        emptyStateMessage: FileInspectionStrings.emptyFile,
      );
    }

    final String rawLine =
        comment.lineContent.replaceAll('\r\n', '\n').replaceAll('\r', '\n');
    if (rawLine.trim().isNotEmpty) {
      final DiffLineKind kind = comment.isDiffDeletion
          ? DiffLineKind.removed
          : (comment.isDiffAddition
              ? DiffLineKind.added
              : DiffLineKind.context);
      String cleanText = rawLine;
      if (comment.id.startsWith('parsed_')) {
        if (comment.isDiffAddition &&
            cleanText.startsWith('+') &&
            !cleanText.startsWith('++')) {
          cleanText = cleanText.substring(1);
        } else if (comment.isDiffDeletion &&
            cleanText.startsWith('-') &&
            !cleanText.startsWith('--') &&
            !cleanText.startsWith('->')) {
          cleanText = cleanText.substring(1);
        }
      }
      final List<String> snippetLines = cleanText.split('\n');
      final int startLine = comment.lineNumber < 1 ? 1 : comment.lineNumber;
      final List<DiffHunkLine> hunkLines = <DiffHunkLine>[
        for (int i = 0; i < snippetLines.length; i++)
          DiffHunkLine(
            kind: kind,
            lineNumberBefore:
                kind == DiffLineKind.added ? null : (startLine + i),
            lineNumberAfter:
                kind == DiffLineKind.removed ? null : (startLine + i),
            text: snippetLines[i],
          ),
      ];
      return FileInspection(
        title: comment.filePath,
        lines: _RowIdAllocator().allocateAll(hunkLines),
        emptyStateMessage: FileInspectionStrings.emptyFile,
      );
    }

    return FileInspection(
      title: comment.filePath,
      lines: const <InspectedFileLine>[],
      emptyStateMessage: FileInspectionStrings.noSnapshotForComment,
    );
  }

  /// File path when [lines] is non-empty; tool name for empty states.
  final String title;

  /// Rows to render; empty means [emptyStateMessage] is shown instead.
  final List<InspectedFileLine> lines;

  /// Explanation rendered when [lines] is empty.
  final String emptyStateMessage;

  /// Whether the file diff reports as revertible.
  final bool canRevert;

  bool get isEmpty => lines.isEmpty;

  int get addedCount =>
      lines.where((InspectedFileLine line) => line.isAddition).length;

  int get removedCount =>
      lines.where((InspectedFileLine line) => line.isDeletion).length;

  /// Serializes rows as a JSON array of `DiffHunkLine` objects (the Rust wire
  /// shape) for [LineReviewComment.fullFileSource].
  static String encodeSnapshot(List<InspectedFileLine> lines) {
    return jsonEncode(
      lines
          .map((InspectedFileLine line) => line.toHunkLine().toJson())
          .toList(growable: false),
    );
  }

  /// Inverse of [encodeSnapshot]; throws [FormatException] for non-JSON or
  /// non-array input and [ToolVisualizationFormatException] for malformed
  /// line objects.
  static List<InspectedFileLine> decodeSnapshot(String snapshot) {
    final Object? decoded = jsonDecode(snapshot);
    if (decoded is! List<Object?>) {
      throw FormatException(
        'expected a JSON array of diff lines, got ${decoded.runtimeType}',
      );
    }
    final List<DiffHunkLine> hunkLines = <DiffHunkLine>[];
    for (int index = 0; index < decoded.length; index++) {
      final Object? element = decoded[index];
      if (element is! Map<String, Object?>) {
        throw FormatException(
          'expected object at index $index, got ${element.runtimeType}',
        );
      }
      hunkLines.add(DiffHunkLine.fromJson(element));
    }
    return _RowIdAllocator().allocateAll(hunkLines);
  }
}

/// Compact-pill summary of a file-oriented tool call, derived only from the
/// typed visualization (never from tool names, arguments, or regexes).
@immutable
class FileToolInspectionMetadata {
  const FileToolInspectionMetadata({
    required this.filePath,
    required this.actionVerb,
    required this.isMutation,
    required this.detailSummary,
    required this.addedCount,
    required this.removedCount,
  });

  /// Returns `true` if [toolName] represents a file read, search, or file edit
  /// tool that should be shrunken into a compact tappable pill in the chat
  /// trajectory (a density heuristic only; content always comes from data).
  static bool isFileOrSearchTool(String toolName) {
    final String lower = toolName.toLowerCase();
    return lower.contains('read') ||
        lower.contains('view') ||
        lower.contains('edit') ||
        lower.contains('write') ||
        lower.contains('patch') ||
        lower.contains('file') ||
        lower.contains('fs_') ||
        lower.contains('grep') ||
        lower.contains('search_files') ||
        lower.contains('cat') ||
        lower.contains('list_dir');
  }

  /// Summary for [tool], or `null` when its result carries no file view/diff
  /// visualization (the pill then shows only the tool name).
  static FileToolInspectionMetadata? fromTool(ToolExecution tool) {
    return switch (tool.visualization) {
      final FileDiffVisualization diff => FileToolInspectionMetadata(
          filePath: diff.path,
          actionVerb: FileInspectionStrings.actionVerbEdited,
          isMutation: true,
          detailSummary: _hunkCountLabel(diff.hunks.length),
          addedCount: diff.linesAdded,
          removedCount: diff.linesRemoved,
        ),
      final FileViewVisualization view => FileToolInspectionMetadata(
          filePath: view.path,
          actionVerb: FileInspectionStrings.actionVerbRead,
          isMutation: false,
          detailSummary:
              '${ToolVisualizationStrings.fileViewLinePrefix}${view.startLine}'
              '${ToolVisualizationStrings.fileViewLineRangeSeparator}${view.endLine}',
          addedCount: 0,
          removedCount: 0,
        ),
      ShellCommandVisualization() ||
      SubagentTreeVisualization() ||
      MalformedToolVisualization() ||
      null =>
        null,
    };
  }

  static String _hunkCountLabel(int hunkCount) {
    final String unit = hunkCount == 1
        ? FileInspectionStrings.hunkUnitSingular
        : FileInspectionStrings.hunkUnitPlural;
    return '$hunkCount $unit';
  }

  final String filePath;
  final String actionVerb;
  final bool isMutation;

  /// Hunk count for diffs, line range for views.
  final String detailSummary;
  final int addedCount;
  final int removedCount;

  String get basename {
    final String normalized = filePath.replaceAll('\\', '/');
    final int slashIdx = normalized.lastIndexOf('/');
    return slashIdx >= 0 ? normalized.substring(slashIdx + 1) : normalized;
  }

  /// `<verb> <basename> (<detail>) · <toolName>` pill text.
  String pillLabel(String toolName) =>
      '$actionVerb $basename ($detailSummary) · $toolName';
}
