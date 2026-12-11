import 'dart:convert';

import 'package:flutter/foundation.dart';

import 'tool_visualization.dart';

/// Extracts the typed [ToolVisualization] that built-in Rust tools embed in
/// their JSON result object.
///
/// The Rust side serializes the whole tool result with `serde_json::to_string`
/// (`crates/flm-chat/src/turn_exec.rs`, `execute_and_record_tool`) into the
/// `ToolResult.preview` string that reaches Dart as
/// `ToolExecution.resultPreview`; the same string is persisted as
/// `ContentPart::ToolResult.output`, so history reloads parse identically.
abstract final class ToolVisualizationParser {
  /// Returns the typed visualization carried by [preview].
  ///
  /// * `null` when [preview] is `null`, empty, not JSON, not a JSON object, or
  ///   an object without a [ToolVisualizationJson.resultKey] entry (plain-text
  ///   results, error strings, third-party tool output).
  /// * [MalformedToolVisualization] when the entry is present but does not
  ///   match the Rust serde shape, so callers can show an explicit error.
  ///
  /// Never throws.
  static ToolVisualization? fromResultPreview(String? preview) {
    if (preview == null) {
      return null;
    }
    final String trimmed = preview.trim();
    if (trimmed.isEmpty || !trimmed.startsWith('{') || !trimmed.endsWith('}')) {
      return null;
    }
    final Object? decoded;
    try {
      decoded = jsonDecode(trimmed);
    } on FormatException catch (error, stackTrace) {
      debugPrint(
        '[ToolVisualizationParser] Non-JSON tool preview skipped: $error\n$stackTrace',
      );
      return null;
    }
    if (decoded is! Map<String, Object?>) {
      return null;
    }
    if (!decoded.containsKey(ToolVisualizationJson.resultKey)) {
      return null;
    }
    final Object? payload = decoded[ToolVisualizationJson.resultKey];
    if (payload == null) {
      return null;
    }
    if (payload is! Map<String, Object?>) {
      return MalformedToolVisualization(
        reason:
            '${ToolVisualizationJson.resultKey}: expected object, got ${payload.runtimeType}',
      );
    }
    try {
      return ToolVisualization.fromJson(payload);
    } on ToolVisualizationFormatException catch (error, stackTrace) {
      debugPrint(
        '[ToolVisualizationParser] Malformed tool visualization payload: $error\n$stackTrace',
      );
      return MalformedToolVisualization(reason: error.message);
    }
  }
}
