import 'dart:convert';

import 'package:flutter/foundation.dart' show debugPrint, immutable;

import '../../rust/api/mirror/models.dart';

/// Strongly-typed tool invocation descriptor for `<tool_call>` prompt history serialization.
@immutable
final class SerializedToolCallEntry {
  final String name;
  final String argumentsJson;

  const SerializedToolCallEntry({
    required this.name,
    required this.argumentsJson,
  });
}

/// Canonical `<tool_call>{"name":...,"arguments":...}</tool_call>` history codec
/// shared across live `WorkerResponse::ToolCalls` turns and trajectory reloads.
abstract final class WebGpuToolCallHistoryCodec {
  static const String toolCallOpenTag = '<tool_call>';
  static const String toolCallCloseTag = '</tool_call>';
  static const String newline = '\n';
  static const String _keyName = 'name';
  static const String _keyArguments = 'arguments';
  static const String _keyParameters = 'parameters';
  static const String _sigSeparator = ':';
  static const String _logPrefix = '[WebGpuToolCallHistoryCodec]';

  /// Serializes one tool invocation into a canonical `<tool_call>{...}</tool_call>` block.
  static String formatToolCallBlock({
    required String name,
    required String argumentsJson,
  }) {
    final String cleanName = name.trim();
    final Object? decodedArgs = _decodeArgumentsForEncoding(argumentsJson);
    final String encoded = jsonEncode(<String, Object?>{
      _keyName: cleanName,
      _keyArguments: decodedArgs,
    });
    return '$toolCallOpenTag$encoded$toolCallCloseTag';
  }

  /// Appends canonical `<tool_call>` blocks for any entry in [toolCalls] whose
  /// invocation signature is not already represented in [baseText].
  static String appendMissingToolCallBlocks({
    required String baseText,
    required List<SerializedToolCallEntry> toolCalls,
  }) {
    if (toolCalls.isEmpty) return baseText;
    final Map<String, int> remainingTextCallCounts =
        _countToolCallSignaturesInText(baseText);
    final StringBuffer buf = StringBuffer(baseText);
    bool endsWithNewline = baseText.endsWith(newline);
    for (final SerializedToolCallEntry call in toolCalls) {
      final String cleanName = call.name.trim();
      if (cleanName.isEmpty) continue;
      final String sig = _canonicalCallSignature(cleanName, call.argumentsJson);
      final int existingCount = remainingTextCallCounts[sig] ?? 0;
      if (existingCount > 0) {
        remainingTextCallCounts[sig] = existingCount - 1;
        continue;
      }
      if (buf.isNotEmpty && !endsWithNewline) {
        buf.write(newline);
      }
      final String block = formatToolCallBlock(
        name: cleanName,
        argumentsJson: call.argumentsJson,
      );
      buf.write(block);
      endsWithNewline = false;
    }
    return buf.toString();
  }

  /// Extracts serialized prompt history text for [node], preserving ALL tool calls
  /// across multi-tool / multi-step assistant turns without duplicating calls that
  /// already appear verbatim in `ContentPart_Text` segments.
  static String extractHistoryTextFromNode(TrajectoryMessage node) {
    final StringBuffer textOnlyBuf = StringBuffer();
    for (final ContentPart part in node.content) {
      if (part case ContentPart_Text(:final String field0)) {
        textOnlyBuf.write(field0);
      }
    }
    final Map<String, int> remainingTextCallCounts =
        _countToolCallSignaturesInText(textOnlyBuf.toString());

    final StringBuffer buf = StringBuffer();
    bool endsWithNewline = false;
    bool prevWasSynthesizedToolCall = false;
    void writeSegment(String text) {
      if (text.isEmpty) return;
      buf.write(text);
      endsWithNewline = text.endsWith(newline);
    }

    for (final ContentPart part in node.content) {
      switch (part) {
        case ContentPart_Text(:final String field0):
          if (field0.isNotEmpty &&
              prevWasSynthesizedToolCall &&
              buf.isNotEmpty &&
              !endsWithNewline &&
              !field0.startsWith(newline)) {
            writeSegment(newline);
          }
          writeSegment(field0);
          if (field0.isNotEmpty) {
            prevWasSynthesizedToolCall = false;
          }
        case ContentPart_ToolCall(:final String name, :final String arguments):
          final String cleanName = name.trim();
          if (cleanName.isEmpty) break;
          final String sig = _canonicalCallSignature(cleanName, arguments);
          final int existingCount = remainingTextCallCounts[sig] ?? 0;
          if (existingCount > 0) {
            remainingTextCallCounts[sig] = existingCount - 1;
            break;
          }
          if (buf.isNotEmpty && !endsWithNewline) {
            writeSegment(newline);
          }
          writeSegment(
            formatToolCallBlock(name: cleanName, argumentsJson: arguments),
          );
          prevWasSynthesizedToolCall = true;
        case ContentPart_Reasoning():
        case ContentPart_ToolResult():
          break;
      }
    }
    return buf.toString();
  }

  static Object? _decodeArgumentsForEncoding(String argumentsJson) {
    final String trimmed = argumentsJson.trim();
    if (trimmed.isEmpty) {
      return const <String, Object?>{};
    }
    try {
      return jsonDecode(trimmed);
    } on FormatException catch (err) {
      debugPrint(
        '$_logPrefix Preserving non-JSON tool arguments as string: $err',
      );
      return trimmed;
    }
  }

  static Map<String, int> _countToolCallSignaturesInText(String text) {
    final Map<String, int> counts = <String, int>{};
    if (!text.contains(toolCallOpenTag)) {
      return counts;
    }
    int cursor = 0;
    while (cursor < text.length) {
      final int openIdx = text.indexOf(toolCallOpenTag, cursor);
      if (openIdx < 0) break;
      final int bodyStart = openIdx + toolCallOpenTag.length;
      final int closeIdx = text.indexOf(toolCallCloseTag, bodyStart);
      if (closeIdx < 0) break;
      final String inner = text.substring(bodyStart, closeIdx).trim();
      final String? sig = _trySignatureFromToolCallBody(inner);
      if (sig != null) {
        counts[sig] = (counts[sig] ?? 0) + 1;
      }
      cursor = closeIdx + toolCallCloseTag.length;
    }
    return counts;
  }

  static String? _trySignatureFromToolCallBody(String innerJson) {
    if (innerJson.isEmpty) return null;
    try {
      final Object? decoded = jsonDecode(innerJson);
      if (decoded is! Map) return null;
      final Object? rawName = decoded[_keyName];
      if (rawName is! String || rawName.trim().isEmpty) return null;
      final Object? rawArgs = decoded.containsKey(_keyArguments)
          ? decoded[_keyArguments]
          : decoded[_keyParameters];
      return _signatureFromParts(rawName.trim(), _normalizeArgsValue(rawArgs));
    } on FormatException catch (err) {
      debugPrint(
        '$_logPrefix Skipping non-JSON <tool_call> block during dedup scan: $err',
      );
      return null;
    }
  }

  static Object? _normalizeArgsValue(Object? rawArgs) {
    if (rawArgs == null) {
      return const <String, Object?>{};
    }
    if (rawArgs is String) {
      return _canonicalizeJson(_decodeArgumentsForEncoding(rawArgs));
    }
    return _canonicalizeJson(rawArgs);
  }

  static Object? _canonicalizeJson(Object? value) {
    if (value is Map) {
      final List<String> keys =
          value.keys.map((Object? k) => k.toString()).toList()..sort();
      return <String, Object?>{
        for (final String key in keys) key: _canonicalizeJson(value[key]),
      };
    }
    if (value is List) {
      return <Object?>[
        for (final Object? item in value) _canonicalizeJson(item),
      ];
    }
    return value;
  }

  static String _canonicalCallSignature(String name, String argumentsJson) =>
      _signatureFromParts(
        name.trim(),
        _canonicalizeJson(_decodeArgumentsForEncoding(argumentsJson)),
      );

  static String _signatureFromParts(String cleanName, Object? canonicalArgs) =>
      '${cleanName.toLowerCase()}$_sigSeparator${jsonEncode(canonicalArgs)}';
}
