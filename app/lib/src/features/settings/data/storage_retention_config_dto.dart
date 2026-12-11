import '../../../rust/api/config.dart';
import 'settings_config_gateway.dart';
import 'settings_patch.dart';

/// Typed `[storage]` and `[session]` retention & snapshot cadence configuration DTO (`L150.F.2`).
final class ConfigStorageSectionDto {
  const ConfigStorageSectionDto({
    this.retentionDays,
    this.snapshotIntervalTurns,
    this.isEncrypted = false,
  });

  /// Sentinel retention days value indicating conversations are kept indefinitely (`0`).
  static const int retentionKeepForeverDays = 0;

  /// Preset retention window: 7 days.
  static const int retention7Days = 7;

  /// Preset retention window: 30 days.
  static const int retention30Days = 30;

  /// Preset retention window: 90 days.
  static const int retention90Days = 90;

  /// Canonical retention day options exposed in `StorageRetentionCard`.
  static const List<int> retentionDayPresets = <int>[
    retention7Days,
    retention30Days,
    retention90Days,
    retentionKeepForeverDays,
  ];

  /// Preset snapshot cadence: every 5 turns.
  static const int snapshotEvery5Turns = 5;

  /// Preset snapshot cadence: every 10 turns.
  static const int snapshotEvery10Turns = 10;

  /// Preset snapshot cadence: every 20 turns.
  static const int snapshotEvery20Turns = 20;

  /// Canonical snapshot turn interval options exposed in `StorageRetentionCard`.
  static const List<int> snapshotTurnPresets = <int>[
    snapshotEvery5Turns,
    snapshotEvery10Turns,
    snapshotEvery20Turns,
  ];

  /// Validation error message when `retention_days` is negative.
  static const String negativeRetentionError =
      'retention_days must be >= 0 (0 = keep forever)';

  /// Validation error message when `snapshot_interval_turns` is not strictly positive.
  static const String nonPositiveSnapshotTurnsError =
      'snapshot_interval_turns must be >= 1';

  /// Retention period in days (`null` or `0` = Keep forever, positive = auto-prune after N days).
  final int? retentionDays;

  /// Turn frequency between automatic periodic trajectory snapshots (`5`, `10`, `20`, or `null`).
  final int? snapshotIntervalTurns;

  /// Whether persistent stores are AES-GCM encrypted at rest (`[storage].encrypted`).
  final bool isEncrypted;

  /// Whether conversations are retained indefinitely (`null` or `0` days).
  bool get isKeepForever =>
      retentionDays == null || retentionDays == retentionKeepForeverDays;

  ConfigStorageSectionDto copyWith({
    int? retentionDays,
    bool clearRetentionDays = false,
    int? snapshotIntervalTurns,
    bool clearSnapshotIntervalTurns = false,
    bool? isEncrypted,
  }) {
    return ConfigStorageSectionDto(
      retentionDays:
          clearRetentionDays ? null : (retentionDays ?? this.retentionDays),
      snapshotIntervalTurns: clearSnapshotIntervalTurns
          ? null
          : (snapshotIntervalTurns ?? this.snapshotIntervalTurns),
      isEncrypted: isEncrypted ?? this.isEncrypted,
    );
  }

  /// Validates `[storage]` / `[session]` retention days and snapshot turn cadence bounds.
  ///
  /// Returns a human-readable validation error string when out of bounds, or `null` when valid.
  static String? validate({
    int? retentionDays,
    int? snapshotIntervalTurns,
  }) {
    if (retentionDays != null && retentionDays < retentionKeepForeverDays) {
      return negativeRetentionError;
    }
    if (snapshotIntervalTurns != null && snapshotIntervalTurns <= 0) {
      return nonPositiveSnapshotTurnsError;
    }
    return null;
  }

  /// Parses `[storage]` (`retention_days`, `snapshot_interval_turns`, `encrypted`) from `agent.toml`,
  /// falling back to `[session].retention_days` when `[storage].retention_days` is unset.
  static ConfigStorageSectionDto fromToml(String tomlText) {
    int? storageRetentionDays;
    int? sessionRetentionDays;
    int? snapshotIntervalTurns;
    bool isEncrypted = false;

    String currentSection = '';
    for (final String rawLine in tomlText.split('\n')) {
      final String line = _stripTomlComment(rawLine).trim();
      if (line.isEmpty) {
        continue;
      }
      if (line.startsWith('[') && line.endsWith(']')) {
        currentSection = line.substring(1, line.length - 1).trim();
        continue;
      }
      final int eqIdx = line.indexOf('=');
      if (eqIdx <= 0) {
        continue;
      }
      final String key = line.substring(0, eqIdx).trim();
      final String valStr = line.substring(eqIdx + 1).trim();

      if (currentSection == 'storage') {
        switch (key) {
          case 'retention_days':
            final int? parsed = int.tryParse(valStr);
            if (parsed != null) {
              storageRetentionDays = parsed;
            }
          case 'snapshot_interval_turns':
            final int? parsed = int.tryParse(valStr);
            if (parsed != null) {
              snapshotIntervalTurns = parsed;
            }
          case 'encrypted':
            final bool? parsed = _parseBool(valStr);
            if (parsed != null) {
              isEncrypted = parsed;
            }
        }
      } else if (currentSection == 'session') {
        if (key == 'retention_days') {
          final int? parsed = int.tryParse(valStr);
          if (parsed != null) {
            sessionRetentionDays = parsed;
          }
        }
      }
    }

    return ConfigStorageSectionDto(
      retentionDays: storageRetentionDays ?? sessionRetentionDays,
      snapshotIntervalTurns: snapshotIntervalTurns,
      isEncrypted: isEncrypted,
    );
  }

  /// Applies `retentionDays` and `snapshotIntervalTurns` to `[storage]` and `[session]` in `tomlText`.
  ///
  /// Throws [FormatException] if [validate] rejects the supplied bounds.
  static String applyToToml(
    String tomlText, {
    required int? retentionDays,
    required int? snapshotIntervalTurns,
  }) {
    final String? validationError = validate(
      retentionDays: retentionDays,
      snapshotIntervalTurns: snapshotIntervalTurns,
    );
    if (validationError != null) {
      throw FormatException(validationError);
    }

    String updated = tomlText;
    if (retentionDays != null) {
      updated = _upsertKeyInSection(
        updated,
        'storage',
        'retention_days',
        '$retentionDays',
      );
      updated = _upsertKeyInSection(
        updated,
        'session',
        'retention_days',
        '$retentionDays',
      );
    } else {
      updated = _removeKeyInSection(updated, 'storage', 'retention_days');
      updated = _upsertKeyInSection(
        updated,
        'session',
        'retention_days',
        '$retentionKeepForeverDays',
      );
    }

    if (snapshotIntervalTurns != null) {
      updated = _upsertKeyInSection(
        updated,
        'storage',
        'snapshot_interval_turns',
        '$snapshotIntervalTurns',
      );
    } else {
      updated = _removeKeyInSection(
        updated,
        'storage',
        'snapshot_interval_turns',
      );
    }

    return updated;
  }

  static String _upsertKeyInSection(
    String tomlText,
    String section,
    String key,
    String formattedValue,
  ) {
    final List<String> lines = tomlText.split('\n');
    final List<String> out = <String>[];
    bool inTargetSection = false;
    bool sectionFound = false;
    bool keyUpdated = false;

    for (final String rawLine in lines) {
      final String stripped = _stripTomlComment(rawLine).trim();
      if (stripped.startsWith('[') && stripped.endsWith(']')) {
        final String headerName =
            stripped.substring(1, stripped.length - 1).trim();
        if (inTargetSection && !keyUpdated) {
          out.add('$key = $formattedValue');
          keyUpdated = true;
        }
        inTargetSection = headerName == section;
        if (inTargetSection) {
          sectionFound = true;
        }
        out.add(rawLine);
        continue;
      }

      if (inTargetSection) {
        final int eqIdx = stripped.indexOf('=');
        if (eqIdx > 0 && stripped.substring(0, eqIdx).trim() == key) {
          if (!keyUpdated) {
            out.add('$key = $formattedValue');
            keyUpdated = true;
          }
          continue;
        }
      }
      out.add(rawLine);
    }

    if (inTargetSection && !keyUpdated) {
      while (out.isNotEmpty && out.last.trim().isEmpty) {
        out.removeLast();
      }
      out.add('$key = $formattedValue');
      keyUpdated = true;
    }

    if (!sectionFound) {
      while (out.isNotEmpty && out.last.trim().isEmpty) {
        out.removeLast();
      }
      if (out.isNotEmpty) {
        out.add('');
      }
      out.add('[$section]');
      out.add('$key = $formattedValue');
    }

    return '${out.join('\n').trimRight()}\n';
  }

  static String _removeKeyInSection(
    String tomlText,
    String section,
    String key,
  ) {
    final List<String> lines = tomlText.split('\n');
    final List<String> out = <String>[];
    bool inTargetSection = false;

    for (final String rawLine in lines) {
      final String stripped = _stripTomlComment(rawLine).trim();
      if (stripped.startsWith('[') && stripped.endsWith(']')) {
        final String headerName =
            stripped.substring(1, stripped.length - 1).trim();
        inTargetSection = headerName == section;
        out.add(rawLine);
        continue;
      }
      if (inTargetSection) {
        final int eqIdx = stripped.indexOf('=');
        if (eqIdx > 0 && stripped.substring(0, eqIdx).trim() == key) {
          continue;
        }
      }
      out.add(rawLine);
    }

    return '${out.join('\n').trimRight()}\n';
  }

  static String _stripTomlComment(String line) {
    bool inQuotes = false;
    for (int i = 0; i < line.length; i++) {
      final String ch = line[i];
      if (ch == '"' && (i == 0 || line[i - 1] != r'\')) {
        inQuotes = !inQuotes;
      } else if (ch == '#' && !inQuotes) {
        return line.substring(0, i);
      }
    }
    return line;
  }

  static bool? _parseBool(String raw) {
    final String lower = raw.trim().toLowerCase();
    if (lower == 'true') {
      return true;
    }
    if (lower == 'false') {
      return false;
    }
    return null;
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ConfigStorageSectionDto &&
          runtimeType == other.runtimeType &&
          retentionDays == other.retentionDays &&
          snapshotIntervalTurns == other.snapshotIntervalTurns &&
          isEncrypted == other.isEncrypted;

  @override
  int get hashCode => Object.hash(
        retentionDays,
        snapshotIntervalTurns,
        isEncrypted,
      );
}

/// Extension projecting `[storage]` and `[session]` retention & snapshot cadence on [ConfigOverviewDto] (`L150.F.2`).
extension ConfigOverviewDtoStorageRetentionExtension on ConfigOverviewDto {
  /// Resolved `[storage]` and `[session]` retention and snapshot cadence settings from [tomlText].
  ConfigStorageSectionDto get storageRetention =>
      ConfigStorageSectionDto.fromToml(tomlText);
}

/// Validated patch for `[storage]` and `[session]` retention & snapshot cadence (`L150.F.2`).
///
/// Validates `retentionDays` (`>= 0` or `null`) and `snapshotIntervalTurns` (`>= 1` or `null`)
/// at construction time, throwing [FormatException] when invalid bounds are supplied.
final class StorageRetentionConfigPatch implements SettingsGatewayPatch {
  StorageRetentionConfigPatch({
    required this.retentionDays,
    this.snapshotIntervalTurns,
    String baseToml = defaultBaseToml,
  }) : toml = ConfigStorageSectionDto.applyToToml(
          baseToml,
          retentionDays: retentionDays,
          snapshotIntervalTurns: snapshotIntervalTurns,
        );

  static const String defaultBaseToml = 'schema_version = 1\n';

  final int? retentionDays;
  final int? snapshotIntervalTurns;
  final String toml;

  @override
  void validate() {
    ConfigStorageSectionDto.applyToToml(
      defaultBaseToml,
      retentionDays: retentionDays,
      snapshotIntervalTurns: snapshotIntervalTurns,
    );
  }

  /// Converts this validated patch into a [RawTomlPatch] against [currentToml] (or [toml]).
  RawTomlPatch toRawTomlPatch([String? currentToml]) {
    final String resolvedToml = currentToml == null
        ? toml
        : ConfigStorageSectionDto.applyToToml(
            currentToml,
            retentionDays: retentionDays,
            snapshotIntervalTurns: snapshotIntervalTurns,
          );
    return RawTomlPatch(resolvedToml);
  }
}

/// Extension on [SettingsConfigGateway] to apply a validated [StorageRetentionConfigPatch] (`L150.F.2`).
extension SettingsConfigGatewayStorageRetentionExtension
    on SettingsConfigGateway {
  /// Applies [patch] through the strongly-typed configuration gateway (`L181.D`).
  Future<ConfigOverviewDto> applyStorageRetention(
    StorageRetentionConfigPatch patch,
  ) =>
      applyPatch(patch);
}
