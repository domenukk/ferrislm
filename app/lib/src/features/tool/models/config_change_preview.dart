import 'package:flutter/foundation.dart';

/// Strongly-typed diff preview for agent-proposed configuration modifications (`L69.F.2`).
@immutable
class ConfigChangePreview {
  /// Target dot-separated configuration key.
  final String key;

  /// Value prior to modification.
  final String before;

  /// Proposed value after modification.
  final String after;

  /// Agent-provided rationale for the configuration change.
  final String? reason;

  /// Provenance layer of the configuration key prior to mutation.
  final String provenance;

  const ConfigChangePreview({
    required this.key,
    required this.before,
    required this.after,
    this.reason,
    required this.provenance,
  });

  factory ConfigChangePreview.fromJson(Map<String, dynamic> json) {
    return ConfigChangePreview(
      key: json['key'] as String? ?? '',
      before: json['before']?.toString() ?? '<unset>',
      after: json['after']?.toString() ?? '',
      reason: json['reason'] as String?,
      provenance: json['provenance'] as String? ?? 'default',
    );
  }

  Map<String, dynamic> toJson() {
    return <String, dynamic>{
      'key': key,
      'before': before,
      'after': after,
      if (reason != null) 'reason': reason,
      'provenance': provenance,
    };
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ConfigChangePreview &&
          runtimeType == other.runtimeType &&
          key == other.key &&
          before == other.before &&
          after == other.after &&
          reason == other.reason &&
          provenance == other.provenance;

  @override
  int get hashCode => Object.hash(key, before, after, reason, provenance);

  @override
  String toString() =>
      'ConfigChangePreview(key: $key, before: $before, after: $after, reason: $reason, provenance: $provenance)';
}
