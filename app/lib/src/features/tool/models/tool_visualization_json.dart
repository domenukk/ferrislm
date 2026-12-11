/// JSON wire names shared with `crates/flm-agent/src/tools/visualization.rs`.
///
/// The Rust side serializes `ToolVisualizationPayload` as an internally tagged
/// enum (`#[serde(tag = "kind", rename_all = "snake_case")]`), so the
/// variant payload fields sit next to the `kind` discriminator in one object.
abstract final class ToolVisualizationJson {
  /// Key under which built-in tool results embed the payload
  /// (`FileReadResult`/`FileWriteResult` in `fs.rs`, `shell.rs`,
  /// `spawn_subagent.rs`; omitted entirely when the tool has none).
  static const String resultKey = 'visualization';

  /// Discriminator key (`#[serde(tag = "kind")]`).
  static const String kindKey = 'kind';

  /// `ToolVisualizationPayload::FileView` (visualization.rs).
  static const String kindFileView = 'file_view';

  /// `ToolVisualizationPayload::FileDiff` (visualization.rs).
  static const String kindFileDiff = 'file_diff';

  /// `ToolVisualizationPayload::ShellCommand` (visualization.rs).
  static const String kindShellCommand = 'shell_command';

  /// `ToolVisualizationPayload::SubagentTree` (visualization.rs).
  static const String kindSubagentTree = 'subagent_tree';

  /// `FileViewPayload` / `FileDiffPayload` fields.
  static const String path = 'path';
  static const String content = 'content';
  static const String startLine = 'start_line';
  static const String endLine = 'end_line';
  static const String totalLines = 'total_lines';
  static const String language = 'language';
  static const String truncated = 'truncated';
  static const String beforeContent = 'before_content';
  static const String afterContent = 'after_content';
  static const String unifiedDiff = 'unified_diff';
  static const String hunks = 'hunks';
  static const String linesAdded = 'lines_added';
  static const String linesRemoved = 'lines_removed';
  static const String canRevert = 'can_revert';
  static const String actorBadge = 'actor_badge';
  static const String agentId = 'agent_id';
  static const String scriptEntrypoint = 'script_entrypoint';
  static const String sha256 = 'sha256';
  static const String ledgerSeq = 'ledger_seq';

  /// `DiffHunk` / `DiffHunkLine` fields.
  static const String header = 'header';
  static const String lines = 'lines';
  static const String lineNumberBefore = 'line_number_before';
  static const String lineNumberAfter = 'line_number_after';
  static const String text = 'text';

  /// `ShellCommandPayload` fields.
  static const String command = 'command';
  static const String cwd = 'cwd';
  static const String exitCode = 'exit_code';
  static const String stdout = 'stdout';
  static const String stderr = 'stderr';
  static const String durationMs = 'duration_ms';

  /// `SubagentTreePayload` / `SubagentTreeNode` fields.
  static const String parentRunId = 'parent_run_id';
  static const String nodes = 'nodes';
  static const String subagentId = 'subagent_id';
  static const String role = 'role';
  static const String modelTier = 'model_tier';
  static const String status = 'status';
  static const String tokensPerSec = 'tokens_per_sec';
  static const String stepLogs = 'step_logs';
  static const String canStop = 'can_stop';
}

/// Raised by the `fromJson` factories when a present visualization object does
/// not match the Rust serde shape (wrong type, missing field, unknown kind).
class ToolVisualizationFormatException implements Exception {
  /// Creates a format exception with a human-readable [message].
  const ToolVisualizationFormatException(this.message);

  /// Description of the first violation encountered.
  final String message;

  @override
  String toString() => 'ToolVisualizationFormatException: $message';
}

/// Typed accessor over a decoded JSON object that throws
/// [ToolVisualizationFormatException] with the offending key on mismatch.
final class JsonObjectReader {
  const JsonObjectReader(this._json, this._context);

  final Map<String, Object?> _json;
  final String _context;

  Never _fail(String key, String expected, Object? actual) {
    throw ToolVisualizationFormatException(
      "$_context.$key: expected $expected, got ${_describe(actual)}",
    );
  }

  static String _describe(Object? value) {
    if (value == null) {
      return 'null';
    }
    return value.runtimeType.toString();
  }

  String requireString(String key) {
    final Object? value = _json[key];
    if (value is String) {
      return value;
    }
    _fail(key, 'string', value);
  }

  String? optionalString(String key) {
    final Object? value = _json[key];
    if (value == null) {
      return null;
    }
    if (value is String) {
      return value;
    }
    _fail(key, 'string or null', value);
  }

  int requireInt(String key) {
    final Object? value = _json[key];
    if (value is int) {
      return value;
    }
    _fail(key, 'integer', value);
  }

  int? optionalInt(String key) {
    final Object? value = _json[key];
    if (value == null) {
      return null;
    }
    if (value is int) {
      return value;
    }
    _fail(key, 'integer or null', value);
  }

  double requireDouble(String key) {
    final Object? value = _json[key];
    if (value is num) {
      return value.toDouble();
    }
    _fail(key, 'number', value);
  }

  bool requireBool(String key) {
    final Object? value = _json[key];
    if (value is bool) {
      return value;
    }
    _fail(key, 'boolean', value);
  }

  bool? optionalBool(String key) {
    final Object? value = _json[key];
    if (value == null) {
      return null;
    }
    if (value is bool) {
      return value;
    }
    _fail(key, 'boolean or null', value);
  }

  List<String> requireStringList(String key) {
    final Object? value = _json[key];
    if (value is! List<Object?>) {
      _fail(key, 'array of strings', value);
    }
    final List<String> result = <String>[];
    for (int index = 0; index < value.length; index++) {
      final Object? element = value[index];
      if (element is String) {
        result.add(element);
      } else {
        _fail('$key[$index]', 'string', element);
      }
    }
    return result;
  }

  List<T> requireObjectList<T>(
    String key,
    T Function(Map<String, Object?> json) decode,
  ) {
    final Object? value = _json[key];
    if (value is! List<Object?>) {
      _fail(key, 'array of objects', value);
    }
    final List<T> result = <T>[];
    for (int index = 0; index < value.length; index++) {
      final Object? element = value[index];
      if (element is Map<String, Object?>) {
        result.add(decode(element));
      } else {
        _fail('$key[$index]', 'object', element);
      }
    }
    return result;
  }
}
