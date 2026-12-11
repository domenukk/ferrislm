/// Shared Single Source of Truth utilities for safely extracting typed values
/// from untrusted or corrupted JSON payloads without throwing [TypeError],
/// [ArgumentError], or [UnsupportedError] (`Infinity or NaN toInt`).
library;

/// Extracts an integer safely from an arbitrary JSON value without throwing [TypeError] or [UnsupportedError].
///
/// Supports optional [min] and/or [max] clamping bounds (either or both may be specified).
int safeJsonInt(
  Object? raw,
  int fallback, {
  int? min,
  int? max,
}) {
  int val = fallback;
  if (raw is int) {
    val = raw;
  } else if (raw is double) {
    if (raw.isFinite) {
      val = raw.round();
    }
  } else if (raw is num) {
    final double d = raw.toDouble();
    if (d.isFinite) {
      val = d.round();
    }
  } else if (raw is String) {
    val = int.tryParse(raw.trim()) ?? fallback;
  }
  if (min != null && max != null && min <= max) {
    return val.clamp(min, max);
  }
  if (min != null && val < min) {
    return min;
  }
  if (max != null && val > max) {
    return max;
  }
  return val;
}

/// Extracts a finite double safely from an arbitrary JSON value without throwing [TypeError] or returning `NaN`.
///
/// Supports optional [min] and/or [max] clamping bounds (either or both may be specified).
double safeJsonDouble(
  Object? raw,
  double fallback, {
  double? min,
  double? max,
}) {
  double val = fallback;
  if (raw is num) {
    final double d = raw.toDouble();
    if (d.isFinite) {
      val = d;
    }
  } else if (raw is String) {
    final double? parsed = double.tryParse(raw.trim());
    if (parsed != null && parsed.isFinite) {
      val = parsed;
    }
  }
  if (!val.isFinite) {
    val = fallback.isFinite ? fallback : (min ?? 0.0);
  }
  if (min != null && max != null && min <= max) {
    return val.clamp(min, max);
  }
  if (min != null && val < min) {
    return min;
  }
  if (max != null && val > max) {
    return max;
  }
  return val;
}

/// Extracts an optional finite double from an arbitrary JSON value, returning `null` if absent or non-finite.
double? safeJsonOptDouble(Object? raw) {
  if (raw is num) {
    final double d = raw.toDouble();
    return d.isFinite ? d : null;
  }
  if (raw is String) {
    final double? parsed = double.tryParse(raw.trim());
    return (parsed != null && parsed.isFinite) ? parsed : null;
  }
  return null;
}

/// Extracts a boolean safely from an arbitrary JSON value without throwing [TypeError].
bool safeJsonBool(Object? raw, bool fallback) {
  if (raw is bool) return raw;
  if (raw is num) return raw != 0;
  if (raw is String) {
    final String lower = raw.trim().toLowerCase();
    if (lower == 'true' || lower == '1') return true;
    if (lower == 'false' || lower == '0') return false;
  }
  return fallback;
}

/// Extracts an optional boolean from an arbitrary JSON value, returning `null` if unrecognizable.
bool? safeJsonOptBool(Object? raw) {
  if (raw is bool) return raw;
  if (raw is String) {
    final String lower = raw.trim().toLowerCase();
    if (lower == 'true' || lower == '1') return true;
    if (lower == 'false' || lower == '0') return false;
  }
  return null;
}

/// Extracts an optional string safely from an arbitrary JSON value without throwing [TypeError].
String? safeJsonString(Object? raw) => raw is String ? raw : null;

/// Recursively sanitizes an arbitrary value so `JsonEncoder` never throws
/// `JsonUnsupportedObjectError` on `double.nan`, `double.infinity`, or `Set` values.
Object? sanitizeJsonEncodableValue(Object? value) {
  if (value == null || value is bool || value is int || value is String) {
    return value;
  }
  if (value is double) {
    return value.isFinite ? value : 0.0;
  }
  if (value is num) {
    final double d = value.toDouble();
    return d.isFinite ? value : 0;
  }
  if (value is Map) {
    return <String, Object?>{
      for (final MapEntry<Object?, Object?> entry in value.entries)
        entry.key.toString(): sanitizeJsonEncodableValue(entry.value),
    };
  }
  if (value is Iterable) {
    return <Object?>[
      for (final Object? item in value) sanitizeJsonEncodableValue(item),
    ];
  }
  return value.toString();
}

/// Recursively sanitizes a JSON map so `JsonEncoder` never throws on `NaN` or `Infinity`.
Map<String, Object?> sanitizeJsonEncodableMap(Map<Object?, Object?> raw) {
  return <String, Object?>{
    for (final MapEntry<Object?, Object?> entry in raw.entries)
      entry.key.toString(): sanitizeJsonEncodableValue(entry.value),
  };
}
