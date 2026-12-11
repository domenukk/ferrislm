// Strict field decoder for host device bridge payloads.

/// Strict field decoder for host device bridge payloads.
///
/// Every accessor throws [FormatException] naming the DTO and the field when a required key
/// is absent or carries a value of the wrong type; the bridge never substitutes a default.
final class HostWireMap {
  const HostWireMap(this._dto, this._map);

  final String _dto;
  final Map<Object?, Object?> _map;

  Never _malformed(String key, Object? value) {
    throw FormatException(
      '$_dto: missing or malformed required field "$key" '
      '(got ${value.runtimeType})',
      value,
    );
  }

  bool requireBool(String key) {
    final Object? value = _map[key];
    if (value is bool) {
      return value;
    }
    _malformed(key, value);
  }

  /// Optional bool: absent or `null` is allowed, any other non-bool is malformed.
  bool? optionalBool(String key) {
    final Object? value = _map[key];
    if (value == null || value is bool) {
      return value as bool?;
    }
    _malformed(key, value);
  }

  int requireInt(String key) {
    final Object? value = _map[key];
    if (value is int) {
      return value;
    }
    _malformed(key, value);
  }

  double requireDouble(String key) {
    final Object? value = _map[key];
    if (value is num) {
      return value.toDouble();
    }
    _malformed(key, value);
  }

  String requireString(String key) {
    final Object? value = _map[key];
    if (value is String && value.isNotEmpty) {
      return value;
    }
    _malformed(key, value);
  }

  /// Optional string: absent or `null` is allowed, any other non-string is malformed.
  String? optionalString(String key) {
    final Object? value = _map[key];
    if (value == null || value is String) {
      return value as String?;
    }
    _malformed(key, value);
  }

  /// Optional int: absent or `null` is allowed, any other non-int is malformed.
  int? optionalInt(String key) {
    final Object? value = _map[key];
    if (value == null || value is int) {
      return value as int?;
    }
    _malformed(key, value);
  }

  /// Optional double: absent or `null` is allowed, any other non-num is malformed.
  double? optionalDouble(String key) {
    final Object? value = _map[key];
    if (value == null) {
      return null;
    }
    if (value is num) {
      return value.toDouble();
    }
    _malformed(key, value);
  }

  /// Optional string list: absent or `null` decodes to an empty list; a list with a
  /// non-string element or a non-list value is malformed.
  List<String> optionalStringList(String key) {
    final Object? value = _map[key];
    if (value == null) {
      return const <String>[];
    }
    if (value is List<Object?>) {
      final List<String> parsed = <String>[];
      for (final Object? element in value) {
        if (element is! String) {
          _malformed(key, element);
        }
        parsed.add(element);
      }
      return List<String>.unmodifiable(parsed);
    }
    _malformed(key, value);
  }
}
