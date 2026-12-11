/// Trajectory compression mode (`[session].compression_mode`).
///
/// Mirrors `flm_config::session::TrajectoryCompressionMode`.
enum TrajectoryCompressionMode {
  off(
    wireName: 'off',
    displayName: 'Uncompressed (Off)',
    description:
        'Keep full uncompressed JSON snapshots and raw delta logs on disk.',
  ),
  compactDeltasAndZlib(
    wireName: 'compact_deltas_and_zlib',
    displayName: 'Lossless Zlib & Delta Compaction',
    description:
        'Compress older conversations, collapse delta logs into snapshots, '
        'and prune intermediate artifact versions (5×–15× smaller).',
  ),
  aggressive(
    wireName: 'aggressive',
    displayName: 'Aggressive Compaction',
    description:
        'Compress older conversations, prune dead-end sibling branches, and '
        'truncate historical >4 KiB tool/reasoning payloads outside the last 6 turns.',
  );

  const TrajectoryCompressionMode({
    required this.wireName,
    required this.displayName,
    required this.description,
  });

  /// Canonical wire spelling shared with `agent.toml` and `flm-config`.
  final String wireName;

  /// Short label for pickers.
  final String displayName;

  /// Explanation shown under the label.
  final String description;

  /// Parses a wire spelling, returning `null` for an unknown value.
  static TrajectoryCompressionMode? tryParseWire(String raw) {
    for (final TrajectoryCompressionMode mode
        in TrajectoryCompressionMode.values) {
      if (mode.wireName == raw) {
        return mode;
      }
    }
    return null;
  }
}

/// Artifact cleanup policy (`[session].artifact_cleanup_policy`).
///
/// Mirrors `flm_config::session::ArtifactCleanupPolicy`.
enum ArtifactCleanupPolicy {
  keepAll(
    wireName: 'keep_all',
    displayName: 'Keep all versions',
    description: 'Retain every artifact and all historical version revisions.',
  ),
  pruneOldVersions(
    wireName: 'prune_old_versions',
    displayName: 'Prune old versions',
    description: 'Retain the active version and latest revisions per artifact, '
        'discarding older intermediate edits.',
  ),
  removeOldArtifacts(
    wireName: 'remove_old_artifacts',
    displayName: 'Remove old artifacts completely',
    description:
        'Completely delete rich artifacts from older conversations to maximize reclaimed disk space.',
  );

  const ArtifactCleanupPolicy({
    required this.wireName,
    required this.displayName,
    required this.description,
  });

  /// Canonical wire spelling shared with `agent.toml` and `flm-config`.
  final String wireName;

  /// Short label for pickers.
  final String displayName;

  /// Explanation shown under the label.
  final String description;

  /// Parses a wire spelling, returning `null` for an unknown value.
  static ArtifactCleanupPolicy? tryParseWire(String raw) {
    for (final ArtifactCleanupPolicy policy in ArtifactCleanupPolicy.values) {
      if (policy.wireName == raw) {
        return policy;
      }
    }
    return null;
  }
}

/// Preset age thresholds for `[session].compress_after_days`.
enum CompressAgeThreshold {
  disabled(days: 0, label: 'Disabled'),
  days7(days: 7, label: 'After 7 days'),
  days14(days: 14, label: 'After 14 days'),
  days30(days: 30, label: 'After 30 days'),
  days90(days: 90, label: 'After 90 days');

  const CompressAgeThreshold({required this.days, required this.label});

  final int days;
  final String label;

  static CompressAgeThreshold fromDays(int days) {
    for (final CompressAgeThreshold threshold in CompressAgeThreshold.values) {
      if (threshold.days == days) {
        return threshold;
      }
    }
    return days <= 0
        ? CompressAgeThreshold.disabled
        : CompressAgeThreshold.days7;
  }
}

/// Preset age thresholds for `[session].retention_days` (complete conversation removal).
enum RetentionAgeThreshold {
  keepIndefinitely(days: 0, label: 'Keep indefinitely'),
  days30(days: 30, label: 'Delete after 30 days'),
  days90(days: 90, label: 'Delete after 90 days'),
  days180(days: 180, label: 'Delete after 180 days'),
  days365(days: 365, label: 'Delete after 365 days');

  const RetentionAgeThreshold({required this.days, required this.label});

  final int days;
  final String label;

  static RetentionAgeThreshold fromDays(int days) {
    for (final RetentionAgeThreshold threshold
        in RetentionAgeThreshold.values) {
      if (threshold.days == days) {
        return threshold;
      }
    }
    return days <= 0
        ? RetentionAgeThreshold.keepIndefinitely
        : RetentionAgeThreshold.days30;
  }
}

/// Strongly-typed `[session]` trajectory compression, artifact cleanup, and retention settings.
class TrajectoryMaintenanceConfig {
  const TrajectoryMaintenanceConfig({
    this.compressionMode = TrajectoryCompressionMode.compactDeltasAndZlib,
    this.compressAfterDays = defaultCompressAfterDays,
    this.retentionDays = defaultRetentionDays,
    this.maxRetainedConversations = defaultMaxRetainedConversations,
    this.artifactCleanupPolicy = ArtifactCleanupPolicy.pruneOldVersions,
    this.artifactRetentionDays = defaultArtifactRetentionDays,
    this.maxArtifactVersions = defaultMaxArtifactVersions,
    this.preserveBookmarkedConversations = true,
    this.pruneUnreferencedAttachments = true,
    this.maintenanceBatchSize = 10,
    this.backgroundPythonHeapLimitMb = 64,
  });

  static const int defaultCompressAfterDays = 7;
  static const int defaultRetentionDays = 0;
  static const int defaultMaxRetainedConversations = 0;
  static const int defaultArtifactRetentionDays = 0;
  static const int defaultMaxArtifactVersions = 3;

  final TrajectoryCompressionMode compressionMode;
  final int compressAfterDays;
  final int retentionDays;
  final int maxRetainedConversations;
  final ArtifactCleanupPolicy artifactCleanupPolicy;
  final int artifactRetentionDays;
  final int maxArtifactVersions;
  final bool preserveBookmarkedConversations;
  final bool pruneUnreferencedAttachments;
  final int maintenanceBatchSize;
  final int backgroundPythonHeapLimitMb;

  TrajectoryMaintenanceConfig copyWith({
    TrajectoryCompressionMode? compressionMode,
    int? compressAfterDays,
    int? retentionDays,
    int? maxRetainedConversations,
    ArtifactCleanupPolicy? artifactCleanupPolicy,
    int? artifactRetentionDays,
    int? maxArtifactVersions,
    bool? preserveBookmarkedConversations,
    bool? pruneUnreferencedAttachments,
  }) {
    return TrajectoryMaintenanceConfig(
      compressionMode: compressionMode ?? this.compressionMode,
      compressAfterDays: compressAfterDays ?? this.compressAfterDays,
      retentionDays: retentionDays ?? this.retentionDays,
      maxRetainedConversations:
          maxRetainedConversations ?? this.maxRetainedConversations,
      artifactCleanupPolicy:
          artifactCleanupPolicy ?? this.artifactCleanupPolicy,
      artifactRetentionDays:
          artifactRetentionDays ?? this.artifactRetentionDays,
      maxArtifactVersions: maxArtifactVersions ?? this.maxArtifactVersions,
      preserveBookmarkedConversations: preserveBookmarkedConversations ??
          this.preserveBookmarkedConversations,
      pruneUnreferencedAttachments:
          pruneUnreferencedAttachments ?? this.pruneUnreferencedAttachments,
    );
  }

  /// Extracts `[session]` maintenance settings from canonical `agent.toml` text.
  static TrajectoryMaintenanceConfig fromTomlText(String tomlText) {
    final Map<String, String> sessionValues = _extractSessionTable(tomlText);
    final TrajectoryCompressionMode compressionMode =
        TrajectoryCompressionMode.tryParseWire(
              sessionValues['compression_mode'] ?? '',
            ) ??
            TrajectoryCompressionMode.compactDeltasAndZlib;
    final ArtifactCleanupPolicy artifactCleanupPolicy =
        ArtifactCleanupPolicy.tryParseWire(
              sessionValues['artifact_cleanup_policy'] ?? '',
            ) ??
            ArtifactCleanupPolicy.pruneOldVersions;

    return TrajectoryMaintenanceConfig(
      compressionMode: compressionMode,
      compressAfterDays:
          int.tryParse(sessionValues['compress_after_days'] ?? '') ??
              defaultCompressAfterDays,
      retentionDays: int.tryParse(sessionValues['retention_days'] ?? '') ??
          defaultRetentionDays,
      maxRetainedConversations:
          int.tryParse(sessionValues['max_retained_conversations'] ?? '') ??
              defaultMaxRetainedConversations,
      artifactCleanupPolicy: artifactCleanupPolicy,
      artifactRetentionDays:
          int.tryParse(sessionValues['artifact_retention_days'] ?? '') ??
              defaultArtifactRetentionDays,
      maxArtifactVersions:
          int.tryParse(sessionValues['max_artifact_versions'] ?? '') ??
              defaultMaxArtifactVersions,
      preserveBookmarkedConversations:
          _parseBool(sessionValues['preserve_bookmarked_conversations']) ??
              true,
      pruneUnreferencedAttachments:
          _parseBool(sessionValues['prune_unreferenced_attachments']) ?? true,
    );
  }

  /// Produces an updated `agent.toml` document string with this `[session]` maintenance config applied.
  String applyToTomlText(String existingToml) {
    final Map<String, String> updates = <String, String>{
      'compression_mode': '"${compressionMode.wireName}"',
      'compress_after_days': '$compressAfterDays',
      'retention_days': '$retentionDays',
      'max_retained_conversations': '$maxRetainedConversations',
      'artifact_cleanup_policy': '"${artifactCleanupPolicy.wireName}"',
      'artifact_retention_days': '$artifactRetentionDays',
      'max_artifact_versions': '$maxArtifactVersions',
      'preserve_bookmarked_conversations': '$preserveBookmarkedConversations',
      'prune_unreferenced_attachments': '$pruneUnreferencedAttachments',
    };

    final List<String> lines = existingToml.split('\n');
    final List<String> out = <String>[];
    final Set<String> writtenKeys = <String>{};
    bool inSessionSection = false;
    bool foundSessionSection = false;

    for (final String line in lines) {
      final String trimmed = line.trim();
      if (trimmed.startsWith('[') && trimmed.endsWith(']')) {
        if (inSessionSection) {
          for (final MapEntry<String, String> entry in updates.entries) {
            if (!writtenKeys.contains(entry.key)) {
              out.add('${entry.key} = ${entry.value}');
              writtenKeys.add(entry.key);
            }
          }
        }
        inSessionSection = trimmed == '[session]';
        if (inSessionSection) {
          foundSessionSection = true;
        }
        out.add(line);
        continue;
      }

      if (inSessionSection && trimmed.isNotEmpty && !trimmed.startsWith('#')) {
        final int eqIdx = trimmed.indexOf('=');
        if (eqIdx > 0) {
          final String key = trimmed.substring(0, eqIdx).trim();
          if (updates.containsKey(key)) {
            out.add('$key = ${updates[key]}');
            writtenKeys.add(key);
            continue;
          }
        }
      }
      out.add(line);
    }

    if (inSessionSection) {
      for (final MapEntry<String, String> entry in updates.entries) {
        if (!writtenKeys.contains(entry.key)) {
          out.add('${entry.key} = ${entry.value}');
          writtenKeys.add(entry.key);
        }
      }
    } else if (!foundSessionSection) {
      if (out.isNotEmpty && out.last.trim().isNotEmpty) {
        out.add('');
      }
      out.add('[session]');
      for (final MapEntry<String, String> entry in updates.entries) {
        out.add('${entry.key} = ${entry.value}');
      }
    }

    return out.join('\n');
  }

  static Map<String, String> _extractSessionTable(String tomlText) {
    final Map<String, String> values = <String, String>{};
    bool inSession = false;
    for (final String rawLine in tomlText.split('\n')) {
      final String trimmed = rawLine.trim();
      if (trimmed.isEmpty || trimmed.startsWith('#')) {
        continue;
      }
      if (trimmed.startsWith('[') && trimmed.endsWith(']')) {
        inSession = trimmed == '[session]';
        continue;
      }
      if (!inSession) {
        continue;
      }
      final int eqIdx = trimmed.indexOf('=');
      if (eqIdx <= 0) {
        continue;
      }
      final String key = trimmed.substring(0, eqIdx).trim();
      String val = trimmed.substring(eqIdx + 1).trim();
      final int commentIdx = val.indexOf(' #');
      if (commentIdx >= 0) {
        val = val.substring(0, commentIdx).trim();
      }
      if (val.length >= 2 && val.startsWith('"') && val.endsWith('"')) {
        val = val.substring(1, val.length - 1);
      }
      values[key] = val;
    }
    return values;
  }

  static bool? _parseBool(String? raw) {
    if (raw == 'true') {
      return true;
    }
    if (raw == 'false') {
      return false;
    }
    return null;
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is TrajectoryMaintenanceConfig &&
          runtimeType == other.runtimeType &&
          compressionMode == other.compressionMode &&
          compressAfterDays == other.compressAfterDays &&
          retentionDays == other.retentionDays &&
          maxRetainedConversations == other.maxRetainedConversations &&
          artifactCleanupPolicy == other.artifactCleanupPolicy &&
          artifactRetentionDays == other.artifactRetentionDays &&
          maxArtifactVersions == other.maxArtifactVersions &&
          preserveBookmarkedConversations ==
              other.preserveBookmarkedConversations &&
          pruneUnreferencedAttachments == other.pruneUnreferencedAttachments;

  @override
  int get hashCode => Object.hash(
        compressionMode,
        compressAfterDays,
        retentionDays,
        maxRetainedConversations,
        artifactCleanupPolicy,
        artifactRetentionDays,
        maxArtifactVersions,
        preserveBookmarkedConversations,
        pruneUnreferencedAttachments,
      );
}
