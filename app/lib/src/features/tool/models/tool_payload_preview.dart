import 'dart:convert';

import 'package:flutter/foundation.dart';

/// Human-readable rendering of a tool call's raw argument payload.
///
/// Tool arguments arrive as a JSON object encoded into a single string, and
/// they stream in character by character, so a partially received payload is
/// normal and must not be treated as an error. Showing the raw string to the
/// user leaks JSON punctuation and escaped newlines into the transcript, so a
/// complete object is projected into labelled fields instead.
///
/// Values are kept in full: the same payload backs the approval bar, where the
/// user must be able to read exactly what they authorize. Long values are only
/// folded visually by the renderer (see [isFoldable] and [foldedPreview]).
@immutable
sealed class ToolPayloadPreview {
  const ToolPayloadPreview();

  /// Longest value shown before the renderer folds it behind a "show all" toggle.
  static const int maxValueLength = 240;

  /// Longest multi-line value (such as a patch) shown before folding.
  static const int maxValueLines = 12;

  /// Marker appended to the folded head of a long value.
  static const String truncationSuffix = '…';

  /// `true` when [value] exceeds [maxValueLength] characters or [maxValueLines] lines.
  static bool isFoldable(String value) =>
      value.length > maxValueLength ||
      '\n'.allMatches(value).length >= maxValueLines;

  /// Head of [value] shown while it is folded, ending in [truncationSuffix].
  static String foldedPreview(String value) {
    final List<String> lines = value.split('\n');
    final String lineCapped = lines.length > maxValueLines
        ? '${lines.take(maxValueLines).join('\n')}\n$truncationSuffix'
        : value;
    if (lineCapped.length <= maxValueLength) {
      return lineCapped;
    }
    return '${lineCapped.substring(0, maxValueLength)}$truncationSuffix';
  }

  /// Separator between words of a snake_case argument key.
  static const String _keyWordSeparator = '_';

  /// Projects [rawArgs] into labelled fields, falling back to the raw text
  /// whenever the payload is not (yet) a complete JSON object.
  factory ToolPayloadPreview.fromRaw(String rawArgs) {
    final String trimmed = rawArgs.trim();
    if (trimmed.isEmpty) {
      return const ToolPayloadRawText('');
    }

    final Object? decoded;
    try {
      decoded = jsonDecode(trimmed);
    } on FormatException {
      return ToolPayloadRawText(trimmed);
    }

    if (decoded is! Map<String, dynamic> || decoded.isEmpty) {
      return ToolPayloadRawText(trimmed);
    }

    return ToolPayloadFields(fieldsFromMap(decoded));
  }

  static int _fieldDisplayPriority(String rawKey) =>
      switch (rawKey.trim().toLowerCase()) {
        'path' || 'file_path' || 'target_file' || 'file' => 0,
        'method' => 1,
        'url' || 'uri' || 'target_uri' => 2,
        'command' || 'cmd' => 3,
        'cwd' || 'working_directory' => 4,
        'action' || 'role' => 5,
        'overwrite' || 'append' => 20,
        'content' ||
        'replacement' ||
        'patch' ||
        'diff' ||
        'code' ||
        'body' =>
          30,
        _ => 10,
      };

  /// Projects an already-decoded JSON object into labelled rows. Shared by the
  /// argument section of a tool card and the result table below it, so both
  /// humanize keys and render values identically, with primary target fields
  /// (`path`, `url`, `command`) ordered ahead of bulk body/content fields.
  static List<ToolPayloadField> fieldsFromMap(Map<String, dynamic> map) {
    final List<MapEntry<String, dynamic>> entries = map.entries.toList()
      ..sort((MapEntry<String, dynamic> a, MapEntry<String, dynamic> b) {
        final int prioCmp = _fieldDisplayPriority(a.key)
            .compareTo(_fieldDisplayPriority(b.key));
        return prioCmp;
      });
    return List<ToolPayloadField>.unmodifiable(
      entries.map(
        (MapEntry<String, dynamic> entry) => ToolPayloadField(
          label: _humanizeKey(entry.key),
          value: _renderValue(entry.value),
        ),
      ),
    );
  }

  /// `start_line` becomes `Start line`.
  static String _humanizeKey(String key) {
    final String spaced = key.replaceAll(_keyWordSeparator, ' ').trim();
    if (spaced.isEmpty) {
      return key;
    }
    return spaced[0].toUpperCase() + spaced.substring(1);
  }

  static String _renderValue(Object? value) => switch (value) {
        null => '',
        final String text => text,
        final num number => number.toString(),
        final bool flag => flag.toString(),
        _ => jsonEncode(value),
      };
}

/// A fully decoded argument object, projected into labelled rows.
@immutable
final class ToolPayloadFields extends ToolPayloadPreview {
  const ToolPayloadFields(this.fields);

  final List<ToolPayloadField> fields;

  @override
  bool operator ==(Object other) =>
      other is ToolPayloadFields && listEquals(other.fields, fields);

  @override
  int get hashCode => Object.hashAll(fields);
}

/// An argument payload that is empty, still streaming, or not a JSON object.
@immutable
final class ToolPayloadRawText extends ToolPayloadPreview {
  const ToolPayloadRawText(this.text);

  final String text;

  @override
  bool operator ==(Object other) =>
      other is ToolPayloadRawText && other.text == text;

  @override
  int get hashCode => text.hashCode;
}

/// A single `label: value` row of a decoded argument object.
@immutable
final class ToolPayloadField {
  const ToolPayloadField({required this.label, required this.value});

  final String label;
  final String value;

  @override
  bool operator ==(Object other) =>
      other is ToolPayloadField && other.label == label && other.value == value;

  @override
  int get hashCode => Object.hash(label, value);
}
