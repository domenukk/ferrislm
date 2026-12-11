import 'diff_hunk_models.dart';
import 'file_provenance_models.dart';
import 'subagent_tree_models.dart';
import 'tool_visualization_json.dart';

export 'diff_hunk_models.dart';
export 'file_provenance_models.dart';
export 'subagent_tree_models.dart';
export 'tool_visualization_json.dart';

/// Strongly typed visualization emitted by built-in tools inside their JSON
/// result (`ToolVisualizationPayload`, visualization.rs).
sealed class ToolVisualization {
  const ToolVisualization();

  /// Decodes the tagged object stored under
  /// [ToolVisualizationJson.resultKey], dispatching on its `kind`.
  ///
  /// Throws [ToolVisualizationFormatException] when the object does not match
  /// the Rust serde representation.
  factory ToolVisualization.fromJson(Map<String, Object?> json) {
    final JsonObjectReader reader = JsonObjectReader(
      json,
      ToolVisualizationJson.resultKey,
    );
    final String kind = reader.requireString(ToolVisualizationJson.kindKey);
    switch (kind) {
      case ToolVisualizationJson.kindFileView:
        return FileViewVisualization.fromJson(json);
      case ToolVisualizationJson.kindFileDiff:
        return FileDiffVisualization.fromJson(json);
      case ToolVisualizationJson.kindShellCommand:
        return ShellCommandVisualization.fromJson(json);
      case ToolVisualizationJson.kindSubagentTree:
        return SubagentTreeVisualization.fromJson(json);
    }
    throw ToolVisualizationFormatException(
      "unknown ${ToolVisualizationJson.kindKey} '$kind'",
    );
  }
}

/// File preview card payload (`FileViewPayload`, visualization.rs).
final class FileViewVisualization extends ToolVisualization {
  /// Creates a typed file view.
  const FileViewVisualization({
    required this.path,
    required this.content,
    required this.startLine,
    required this.endLine,
    required this.totalLines,
    required this.language,
    required this.truncated,
    this.provenance,
  });

  /// Decodes a `file_view` object.
  factory FileViewVisualization.fromJson(Map<String, Object?> json) {
    final JsonObjectReader reader = JsonObjectReader(
      json,
      ToolVisualizationJson.kindFileView,
    );
    return FileViewVisualization(
      path: reader.requireString(ToolVisualizationJson.path),
      content: reader.requireString(ToolVisualizationJson.content),
      startLine: reader.requireInt(ToolVisualizationJson.startLine),
      endLine: reader.requireInt(ToolVisualizationJson.endLine),
      totalLines: reader.requireInt(ToolVisualizationJson.totalLines),
      language: reader.optionalString(ToolVisualizationJson.language),
      truncated: reader.requireBool(ToolVisualizationJson.truncated),
      provenance: FileAccessProvenance.fromOptionalJson(reader),
    );
  }

  /// Workspace-relative or canonical path of the file.
  final String path;

  /// File text content.
  final String content;

  /// 1-indexed first line shown.
  final int startLine;

  /// 1-indexed last line shown.
  final int endLine;

  /// Total number of lines in the file.
  final int totalLines;

  /// Detected language identifier, if any.
  final String? language;

  /// True if content was truncated due to byte budget limits.
  final bool truncated;

  /// Optional provenance attribution from the workspace `FileAccessLedger`.
  final FileAccessProvenance? provenance;

  /// Content split into display lines (a trailing newline does not add an
  /// empty line, matching Rust's `str::lines`).
  List<String> get contentLines {
    if (content.isEmpty) {
      return const <String>[];
    }
    final List<String> split = content.split('\n');
    if (split.length > 1 && split.last.isEmpty) {
      split.removeLast();
    }
    return split;
  }
}

/// Unified diff viewer payload (`FileDiffPayload`, visualization.rs).
final class FileDiffVisualization extends ToolVisualization {
  /// Creates a typed file diff.
  const FileDiffVisualization({
    required this.path,
    required this.beforeContent,
    required this.afterContent,
    required this.unifiedDiff,
    required this.hunks,
    required this.linesAdded,
    required this.linesRemoved,
    required this.canRevert,
    this.provenance,
  });

  /// Decodes a `file_diff` object.
  factory FileDiffVisualization.fromJson(Map<String, Object?> json) {
    final JsonObjectReader reader = JsonObjectReader(
      json,
      ToolVisualizationJson.kindFileDiff,
    );
    return FileDiffVisualization(
      path: reader.requireString(ToolVisualizationJson.path),
      beforeContent: reader.requireString(ToolVisualizationJson.beforeContent),
      afterContent: reader.requireString(ToolVisualizationJson.afterContent),
      unifiedDiff: reader.requireString(ToolVisualizationJson.unifiedDiff),
      hunks: reader.requireObjectList(
        ToolVisualizationJson.hunks,
        DiffHunk.fromJson,
      ),
      linesAdded: reader.requireInt(ToolVisualizationJson.linesAdded),
      linesRemoved: reader.requireInt(ToolVisualizationJson.linesRemoved),
      canRevert: reader.requireBool(ToolVisualizationJson.canRevert),
      provenance: FileAccessProvenance.fromOptionalJson(reader),
    );
  }

  /// Target file path.
  final String path;

  /// Complete pre-edit file content snapshot.
  final String beforeContent;

  /// Complete post-edit file content snapshot.
  final String afterContent;

  /// Unified diff text.
  final String unifiedDiff;

  /// Structured diff hunks.
  final List<DiffHunk> hunks;

  /// Number of added lines.
  final int linesAdded;

  /// Number of removed lines.
  final int linesRemoved;

  /// Whether the backend reports this change as revertible.
  final bool canRevert;

  /// Optional provenance attribution from the workspace `FileAccessLedger`.
  final FileAccessProvenance? provenance;
}

/// Shell execution payload (`ShellCommandPayload`, visualization.rs).
final class ShellCommandVisualization extends ToolVisualization {
  /// Creates a typed shell command result.
  const ShellCommandVisualization({
    required this.command,
    required this.cwd,
    required this.exitCode,
    required this.stdout,
    required this.stderr,
    required this.durationMs,
    required this.truncated,
  });

  /// Decodes a `shell_command` object.
  factory ShellCommandVisualization.fromJson(Map<String, Object?> json) {
    final JsonObjectReader reader = JsonObjectReader(
      json,
      ToolVisualizationJson.kindShellCommand,
    );
    return ShellCommandVisualization(
      command: reader.requireString(ToolVisualizationJson.command),
      cwd: reader.optionalString(ToolVisualizationJson.cwd),
      exitCode: reader.requireInt(ToolVisualizationJson.exitCode),
      stdout: reader.requireString(ToolVisualizationJson.stdout),
      stderr: reader.requireString(ToolVisualizationJson.stderr),
      durationMs: reader.requireInt(ToolVisualizationJson.durationMs),
      truncated: reader.optionalBool(ToolVisualizationJson.truncated) ?? false,
    );
  }

  /// Executed command line string.
  final String command;

  /// Working directory, if specified.
  final String? cwd;

  /// Process exit code (`0` on success).
  final int exitCode;

  /// Captured standard output.
  final String stdout;

  /// Captured standard error.
  final String stderr;

  /// Execution duration in milliseconds.
  final int durationMs;

  /// Whether output was truncated.
  final bool truncated;

  /// Process exit code `0` means success.
  static const int successExitCode = 0;

  /// Whether the process exited with [successExitCode].
  bool get succeeded => exitCode == successExitCode;
}

/// Subagent hierarchy payload (`SubagentTreePayload`, visualization.rs).
final class SubagentTreeVisualization extends ToolVisualization {
  /// Creates a typed subagent tree.
  const SubagentTreeVisualization({
    required this.parentRunId,
    required this.nodes,
  });

  /// Decodes a `subagent_tree` object.
  factory SubagentTreeVisualization.fromJson(Map<String, Object?> json) {
    final JsonObjectReader reader = JsonObjectReader(
      json,
      ToolVisualizationJson.kindSubagentTree,
    );
    return SubagentTreeVisualization(
      parentRunId: reader.requireString(ToolVisualizationJson.parentRunId),
      nodes: reader.requireObjectList(
        ToolVisualizationJson.nodes,
        SubagentTreeNode.fromJson,
      ),
    );
  }

  /// Parent orchestrator run identifier.
  final String parentRunId;

  /// Child subagent nodes.
  final List<SubagentTreeNode> nodes;
}

/// A visualization object that was present in a tool result but could not be
/// decoded; surfaces the [reason] so the UI can render an explicit error chip
/// instead of silently falling back to plain text.
final class MalformedToolVisualization extends ToolVisualization {
  /// Creates a malformed marker with the decode failure [reason].
  const MalformedToolVisualization({required this.reason});

  /// Human-readable description of the first decode failure.
  final String reason;
}
