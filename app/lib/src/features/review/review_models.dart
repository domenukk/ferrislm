import 'package:flutter/foundation.dart';

import '../../core/constants/string_constants.dart';
import '../chat/models/chat_message.dart';
import '../tool/models/tool_execution.dart';
import '../tool/models/tool_visualization.dart' as tool_viz;

enum ReviewVerdict {
  requestChanges(StringConstants.requestChanges),
  approve(StringConstants.approve),
  commentOnly(StringConstants.commentOnly);

  const ReviewVerdict(this.label);

  final String label;
}

sealed class DiffLine {
  final int? oldLineNumber;
  final int? newLineNumber;
  final String text;

  const DiffLine({this.oldLineNumber, this.newLineNumber, required this.text});

  /// Maps a typed tool diff line (Rust `DiffHunkLine`) onto the matching
  /// sealed variant.
  factory DiffLine.fromToolHunkLine(tool_viz.DiffHunkLine line) {
    return switch (line.kind) {
      tool_viz.DiffLineKind.context => ContextDiffLine(
          oldLineNumber: line.lineNumberBefore,
          newLineNumber: line.lineNumberAfter,
          text: line.text,
        ),
      tool_viz.DiffLineKind.added => AddedDiffLine(
          newLineNumber: line.lineNumberAfter,
          text: line.text,
        ),
      tool_viz.DiffLineKind.removed => RemovedDiffLine(
          oldLineNumber: line.lineNumberBefore,
          text: line.text,
        ),
    };
  }
}

class AddedDiffLine extends DiffLine {
  const AddedDiffLine({required super.newLineNumber, required super.text})
      : super(oldLineNumber: null);
}

class RemovedDiffLine extends DiffLine {
  const RemovedDiffLine({required super.oldLineNumber, required super.text})
      : super(newLineNumber: null);
}

class ContextDiffLine extends DiffLine {
  const ContextDiffLine({
    required super.oldLineNumber,
    required super.newLineNumber,
    required super.text,
  });
}

@immutable
class DiffHunk {
  final String header;
  final List<DiffLine> lines;

  const DiffHunk({required this.header, required this.lines});

  /// Converts a typed tool hunk (Rust `DiffHunk`) into the review shape.
  factory DiffHunk.fromToolHunk(tool_viz.DiffHunk hunk) {
    return DiffHunk(
      header: hunk.header,
      lines: hunk.lines.map(DiffLine.fromToolHunkLine).toList(growable: false),
    );
  }
}

@immutable
class ReviewCommentModel {
  final String id;
  final int lineNumber; // relative to new file or hunk
  final String text;
  final bool isObsolete;
  final bool isDeletion;

  const ReviewCommentModel({
    required this.id,
    required this.lineNumber,
    required this.text,
    this.isObsolete = false,
    this.isDeletion = false,
  });
}

@immutable
class FileChangeSet {
  final String turnId;
  final String authorRunText;
  final DateTime timestamp;
  final bool isApproved;
  final String filePath;
  final List<DiffHunk> hunks;
  final List<ReviewCommentModel> comments;

  const FileChangeSet({
    required this.turnId,
    required this.authorRunText,
    required this.timestamp,
    required this.isApproved,
    required this.filePath,
    required this.hunks,
    required this.comments,
  });

  /// Total count of added lines across all hunks.
  int get totalLinesAdded => hunks.fold<int>(
        0,
        (sum, h) => sum + h.lines.whereType<AddedDiffLine>().length,
      );

  /// Total count of removed lines across all hunks.
  int get totalLinesRemoved => hunks.fold<int>(
        0,
        (sum, h) => sum + h.lines.whereType<RemovedDiffLine>().length,
      );

  FileChangeSet copyWith({
    String? turnId,
    String? authorRunText,
    DateTime? timestamp,
    bool? isApproved,
    String? filePath,
    List<DiffHunk>? hunks,
    List<ReviewCommentModel>? comments,
  }) {
    return FileChangeSet(
      turnId: turnId ?? this.turnId,
      authorRunText: authorRunText ?? this.authorRunText,
      timestamp: timestamp ?? this.timestamp,
      isApproved: isApproved ?? this.isApproved,
      filePath: filePath ?? this.filePath,
      hunks: hunks ?? this.hunks,
      comments: comments ?? this.comments,
    );
  }

  /// Builds a change set from the typed `file_diff` visualization a Rust tool
  /// embedded in its result (`crates/flm-agent/src/tools/visualization.rs`).
  ///
  /// No review verdict is persisted for tool-produced diffs yet, so the
  /// change is reported as pending review ([isApproved] is `false`).
  factory FileChangeSet.fromToolFileDiff({
    required tool_viz.FileDiffVisualization diff,
    required String turnId,
    required String authorRunText,
    required DateTime timestamp,
  }) {
    return FileChangeSet(
      turnId: turnId,
      authorRunText: authorRunText,
      timestamp: timestamp,
      isApproved: false,
      filePath: diff.path,
      hunks: diff.hunks.map(DiffHunk.fromToolHunk).toList(growable: false),
      comments: const <ReviewCommentModel>[],
    );
  }

  /// Canonical path key used to merge repeated edits to the same file across turns.
  static String normalizeFilePathKey(String rawPath) {
    String normalized = rawPath.trim().replaceAll(r'\', '/');
    while (normalized.startsWith('./')) {
      normalized = normalized.substring(2);
    }
    while (normalized.startsWith('/')) {
      normalized = normalized.substring(1);
    }
    while (normalized.contains('//')) {
      normalized = normalized.replaceAll('//', '/');
    }
    if (normalized.length > 1 && normalized.endsWith('/')) {
      normalized = normalized.substring(0, normalized.length - 1);
    }
    return normalized;
  }

  /// Merges repeated [FileChangeSet] entries targeting the same normalized file path while
  /// preserving insertion order, accumulated hunks/comments, and latest turn attribution.
  static List<FileChangeSet> mergeByPath(Iterable<FileChangeSet> rawChanges) {
    final Map<String, FileChangeSet> byPath = <String, FileChangeSet>{};
    for (final FileChangeSet cs in rawChanges) {
      final String key = normalizeFilePathKey(cs.filePath);
      final FileChangeSet? existing = byPath[key];
      if (existing == null) {
        byPath[key] = cs;
      } else {
        byPath[key] = FileChangeSet(
          turnId: cs.turnId,
          authorRunText: cs.authorRunText,
          timestamp: cs.timestamp,
          isApproved: existing.isApproved && cs.isApproved,
          filePath: existing.filePath,
          hunks: <DiffHunk>[...existing.hunks, ...cs.hunks],
          comments: <ReviewCommentModel>[...existing.comments, ...cs.comments],
        );
      }
    }
    return byPath.values.toList(growable: false);
  }

  /// Unique [FileChangeSet]s across [messages] whose completed tool calls carry a typed
  /// file diff, merged by normalized file path in first-seen conversation order.
  ///
  /// [turnId] is the 1-based position of the message in the conversation and
  /// [authorRunText] the name of the tool that wrote the file. Returns an
  /// empty list when no tool produced a diff; nothing is synthesized.
  static List<FileChangeSet> fromConversation(List<ChatMessage> messages) {
    final List<FileChangeSet> rawChanges = <FileChangeSet>[];
    for (int index = 0; index < messages.length; index++) {
      final ChatMessage message = messages[index];
      final String turnId = '${index + 1}';
      for (final ToolExecution tool in message.tools) {
        final tool_viz.ToolVisualization? visualization = tool.visualization;
        if (visualization is tool_viz.FileDiffVisualization) {
          rawChanges.add(
            FileChangeSet.fromToolFileDiff(
              diff: visualization,
              turnId: turnId,
              authorRunText: tool.name,
              timestamp: message.createdAt,
            ),
          );
        }
      }
    }
    return mergeByPath(rawChanges);
  }
}
