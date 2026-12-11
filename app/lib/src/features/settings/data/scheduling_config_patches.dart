import '../../../rust/api/config.dart' as frb_config;
import 'settings_patch.dart';
import 'toml_config_mutator_helpers.dart';

/// Typed `[scheduling]` token concurrency ladder and deficit round-robin weights DTO (`L150.B.1`).
final class ConfigSchedulingSectionDto {
  const ConfigSchedulingSectionDto({
    this.quantumTokens = defaultQuantumSlice,
    this.interactiveWeight = defaultInteractiveWeight,
    this.backgroundWeight = defaultBackgroundWeight,
    this.bulkWeight = defaultBulkWeight,
    this.maxConcurrentRuns,
  });

  static const int defaultQuantumSlice = 64;
  static const int minQuantumSlice = 16;
  static const int maxQuantumSlice = 256;
  static const int quantumSliceStep = 16;

  static const int defaultInteractiveWeight = 4;
  static const int defaultBackgroundWeight = 2;
  static const int defaultBulkWeight = 1;
  static const int minPriorityWeight = 1;
  static const int maxPriorityWeight = 8;

  static const List<int?> concurrencyRunOptions = <int?>[null, 1, 2, 4, 8];

  final int quantumTokens;
  final int interactiveWeight;
  final int backgroundWeight;
  final int bulkWeight;
  final int? maxConcurrentRuns;

  ConfigSchedulingSectionDto copyWith({
    int? quantumTokens,
    int? interactiveWeight,
    int? backgroundWeight,
    int? bulkWeight,
    int? maxConcurrentRuns,
    bool clearMaxConcurrentRuns = false,
  }) {
    return ConfigSchedulingSectionDto(
      quantumTokens: quantumTokens ?? this.quantumTokens,
      interactiveWeight: interactiveWeight ?? this.interactiveWeight,
      backgroundWeight: backgroundWeight ?? this.backgroundWeight,
      bulkWeight: bulkWeight ?? this.bulkWeight,
      maxConcurrentRuns: clearMaxConcurrentRuns
          ? null
          : (maxConcurrentRuns ?? this.maxConcurrentRuns),
    );
  }

  /// Extracts `[scheduling]` values from canonical `agent.toml` text, falling back to schema defaults.
  static ConfigSchedulingSectionDto fromTomlText(String tomlText) {
    final Map<String, String> section =
        TomlConfigTextHelpers.extractSectionMap(tomlText, 'scheduling');
    if (section.isEmpty) {
      return const ConfigSchedulingSectionDto();
    }
    return ConfigSchedulingSectionDto(
      quantumTokens:
          int.tryParse(section['quantum_tokens'] ?? '') ?? defaultQuantumSlice,
      interactiveWeight: int.tryParse(section['interactive_weight'] ?? '') ??
          defaultInteractiveWeight,
      backgroundWeight: int.tryParse(section['background_weight'] ?? '') ??
          defaultBackgroundWeight,
      bulkWeight:
          int.tryParse(section['bulk_weight'] ?? '') ?? defaultBulkWeight,
      maxConcurrentRuns: int.tryParse(section['max_concurrent_runs'] ?? ''),
    );
  }

  /// Updates or inserts the `[scheduling]` table in `tomlText`.
  String applyToTomlText(String tomlText) {
    String updated = TomlConfigTextHelpers.upsertSectionKey(
      tomlText,
      'scheduling',
      'quantum_tokens',
      '$quantumTokens',
    );
    updated = TomlConfigTextHelpers.upsertSectionKey(
      updated,
      'scheduling',
      'interactive_weight',
      '$interactiveWeight',
    );
    updated = TomlConfigTextHelpers.upsertSectionKey(
      updated,
      'scheduling',
      'background_weight',
      '$backgroundWeight',
    );
    updated = TomlConfigTextHelpers.upsertSectionKey(
      updated,
      'scheduling',
      'bulk_weight',
      '$bulkWeight',
    );
    return TomlConfigTextHelpers.upsertSectionKey(
      updated,
      'scheduling',
      'max_concurrent_runs',
      maxConcurrentRuns != null ? '$maxConcurrentRuns' : null,
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ConfigSchedulingSectionDto &&
          runtimeType == other.runtimeType &&
          quantumTokens == other.quantumTokens &&
          interactiveWeight == other.interactiveWeight &&
          backgroundWeight == other.backgroundWeight &&
          bulkWeight == other.bulkWeight &&
          maxConcurrentRuns == other.maxConcurrentRuns;

  @override
  int get hashCode => Object.hash(
        quantumTokens,
        interactiveWeight,
        backgroundWeight,
        bulkWeight,
        maxConcurrentRuns,
      );
}

/// Extension projecting `[scheduling]` on [frb_config.ConfigOverviewDto] (`L150.B.1`).
extension ConfigOverviewDtoSchedulingExtension on frb_config.ConfigOverviewDto {
  /// Resolved `[scheduling]` concurrency ladder settings.
  ConfigSchedulingSectionDto get scheduling =>
      ConfigSchedulingSectionDto.fromTomlText(tomlText);
}

/// Typed patch updating `[scheduling]` token concurrency ladder and weights (`L150.B.1`).
final class SchedulingLimitsPatch implements SettingsGatewayPatch {
  const SchedulingLimitsPatch({
    required this.quantumTokens,
    required this.interactiveWeight,
    required this.backgroundWeight,
    required this.bulkWeight,
    this.maxConcurrentRuns,
  });

  final int quantumTokens;
  final int interactiveWeight;
  final int backgroundWeight;
  final int bulkWeight;
  final int? maxConcurrentRuns;

  /// Validates that all token counts, priority weights, and concurrency caps are strictly positive.
  @override
  void validate() {
    if (quantumTokens <= 0) {
      throw ArgumentError.value(
        quantumTokens,
        'quantumTokens',
        'scheduling.quantum_tokens must be >= 1',
      );
    }
    if (interactiveWeight <= 0) {
      throw ArgumentError.value(
        interactiveWeight,
        'interactiveWeight',
        'scheduling.interactive_weight must be >= 1',
      );
    }
    if (backgroundWeight <= 0) {
      throw ArgumentError.value(
        backgroundWeight,
        'backgroundWeight',
        'scheduling.background_weight must be >= 1',
      );
    }
    if (bulkWeight <= 0) {
      throw ArgumentError.value(
        bulkWeight,
        'bulkWeight',
        'scheduling.bulk_weight must be >= 1',
      );
    }
    if (maxConcurrentRuns != null && maxConcurrentRuns! <= 0) {
      throw ArgumentError.value(
        maxConcurrentRuns,
        'maxConcurrentRuns',
        'scheduling.max_concurrent_runs must be >= 1 or null',
      );
    }
  }

  ConfigSchedulingSectionDto toDto() => ConfigSchedulingSectionDto(
        quantumTokens: quantumTokens,
        interactiveWeight: interactiveWeight,
        backgroundWeight: backgroundWeight,
        bulkWeight: bulkWeight,
        maxConcurrentRuns: maxConcurrentRuns,
      );

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is SchedulingLimitsPatch &&
          runtimeType == other.runtimeType &&
          quantumTokens == other.quantumTokens &&
          interactiveWeight == other.interactiveWeight &&
          backgroundWeight == other.backgroundWeight &&
          bulkWeight == other.bulkWeight &&
          maxConcurrentRuns == other.maxConcurrentRuns;

  @override
  int get hashCode => Object.hash(
        quantumTokens,
        interactiveWeight,
        backgroundWeight,
        bulkWeight,
        maxConcurrentRuns,
      );
}

/// Strongly-typed scheduling configuration patch factory (`L150.B.1`).
abstract final class SettingsSchedulingPatch {
  static SchedulingLimitsPatch schedulingLimits({
    required int quantumTokens,
    required int interactiveWeight,
    required int backgroundWeight,
    required int bulkWeight,
    int? maxConcurrentRuns,
  }) =>
      SchedulingLimitsPatch(
        quantumTokens: quantumTokens,
        interactiveWeight: interactiveWeight,
        backgroundWeight: backgroundWeight,
        bulkWeight: bulkWeight,
        maxConcurrentRuns: maxConcurrentRuns,
      );

  static SchedulingLimitsPatch fromDto(ConfigSchedulingSectionDto dto) =>
      SchedulingLimitsPatch(
        quantumTokens: dto.quantumTokens,
        interactiveWeight: dto.interactiveWeight,
        backgroundWeight: dto.backgroundWeight,
        bulkWeight: dto.bulkWeight,
        maxConcurrentRuns: dto.maxConcurrentRuns,
      );
}
