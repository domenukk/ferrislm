import '../../../rust/api/config.dart' as frb_config;
import 'settings_patch.dart';
import 'toml_config_mutator_helpers.dart';

/// Canonical MoE execution preset (`[engine.moe]`, `L150.B.2`).
enum EngineMoePreset {
  /// Resident-experts balanced profile (`top_p_experts = null`, `max_cold_experts_per_layer = 256`).
  classR,

  /// Streaming cold-expert pruning profile (`top_p_experts = 0.90`, `max_cold_experts_per_layer = 24`).
  classS,

  /// User-customized `[engine.moe]` parameters.
  custom,
}

/// Typed `[engine.moe]` routing and expert cache tunables DTO (`L150.B.2`).
final class ConfigEngineMoeDto {
  const ConfigEngineMoeDto({
    this.minK = defaultMinK,
    this.maxK = defaultMaxK,
    this.topPExperts,
    this.localityBiasDelta = defaultClassRLocalityBiasDelta,
    this.maxColdExpertsPerLayer = defaultClassRMaxColdExpertsPerLayer,
    this.singletonMissWeightFloor = defaultClassRSingletonMissWeightFloor,
  });

  static const int defaultMinK = 2;
  static const int defaultMaxK = 6;
  static const int minExpertsK = 1;
  static const int maxExpertsK = 64;
  static const int maxStepperExpertsK = 16;

  static const double minTopPExperts = 0.05;
  static const double maxTopPExperts = 1.00;
  static const double defaultClassSTopPExperts = 0.90;

  static const double defaultClassRLocalityBiasDelta = 0.0;
  static const double defaultClassSLocalityBiasDelta = 0.03;

  static const int minColdExpertsPerLayer = 1;
  static const int defaultClassRMaxColdExpertsPerLayer = 256;
  static const int defaultClassSMaxColdExpertsPerLayer = 24;

  static const double defaultClassRSingletonMissWeightFloor = 0.0;
  static const double defaultClassSSingletonMissWeightFloor = 0.04;

  static const double _floatTolerance = 1e-4;

  static const ConfigEngineMoeDto classR = ConfigEngineMoeDto(
    minK: defaultMinK,
    maxK: defaultMaxK,
    topPExperts: null,
    localityBiasDelta: defaultClassRLocalityBiasDelta,
    maxColdExpertsPerLayer: defaultClassRMaxColdExpertsPerLayer,
    singletonMissWeightFloor: defaultClassRSingletonMissWeightFloor,
  );

  static const ConfigEngineMoeDto classS = ConfigEngineMoeDto(
    minK: defaultMinK,
    maxK: defaultMaxK,
    topPExperts: defaultClassSTopPExperts,
    localityBiasDelta: defaultClassSLocalityBiasDelta,
    maxColdExpertsPerLayer: defaultClassSMaxColdExpertsPerLayer,
    singletonMissWeightFloor: defaultClassSSingletonMissWeightFloor,
  );

  final int minK;
  final int maxK;
  final double? topPExperts;
  final double localityBiasDelta;
  final int maxColdExpertsPerLayer;
  final double singletonMissWeightFloor;

  /// Resolves which [EngineMoePreset] this configuration matches.
  EngineMoePreset get preset {
    final bool isClassR = minK == defaultMinK &&
        maxK == defaultMaxK &&
        topPExperts == null &&
        (localityBiasDelta - defaultClassRLocalityBiasDelta).abs() <
            _floatTolerance &&
        maxColdExpertsPerLayer >= defaultClassRMaxColdExpertsPerLayer &&
        (singletonMissWeightFloor - defaultClassRSingletonMissWeightFloor)
                .abs() <
            _floatTolerance;
    if (isClassR) {
      return EngineMoePreset.classR;
    }
    final bool isClassS = minK == defaultMinK &&
        maxK == defaultMaxK &&
        topPExperts != null &&
        (topPExperts! - defaultClassSTopPExperts).abs() < _floatTolerance &&
        (localityBiasDelta - defaultClassSLocalityBiasDelta).abs() <
            _floatTolerance &&
        maxColdExpertsPerLayer == defaultClassSMaxColdExpertsPerLayer &&
        (singletonMissWeightFloor - defaultClassSSingletonMissWeightFloor)
                .abs() <
            _floatTolerance;
    if (isClassS) {
      return EngineMoePreset.classS;
    }
    return EngineMoePreset.custom;
  }

  ConfigEngineMoeDto copyWith({
    int? minK,
    int? maxK,
    double? topPExperts,
    bool clearTopPExperts = false,
    double? localityBiasDelta,
    int? maxColdExpertsPerLayer,
    double? singletonMissWeightFloor,
  }) {
    return ConfigEngineMoeDto(
      minK: minK ?? this.minK,
      maxK: maxK ?? this.maxK,
      topPExperts: clearTopPExperts ? null : (topPExperts ?? this.topPExperts),
      localityBiasDelta: localityBiasDelta ?? this.localityBiasDelta,
      maxColdExpertsPerLayer:
          maxColdExpertsPerLayer ?? this.maxColdExpertsPerLayer,
      singletonMissWeightFloor:
          singletonMissWeightFloor ?? this.singletonMissWeightFloor,
    );
  }

  /// Extracts `[engine.moe]` values from canonical `agent.toml` text, falling back to Class R defaults.
  static ConfigEngineMoeDto fromTomlText(String tomlText) {
    final Map<String, String> section =
        TomlConfigTextHelpers.extractSectionMap(tomlText, 'engine.moe');
    if (section.isEmpty) {
      return classR;
    }
    final int minK = int.tryParse(section['min_k'] ?? '') ?? defaultMinK;
    final int maxK = int.tryParse(section['max_k'] ?? '') ?? defaultMaxK;
    final double? topPExperts = double.tryParse(section['top_p_experts'] ?? '');
    final double localityBiasDelta =
        double.tryParse(section['locality_bias_delta'] ?? '') ??
            defaultClassRLocalityBiasDelta;
    final int maxColdExpertsPerLayer =
        int.tryParse(section['max_cold_experts_per_layer'] ?? '') ??
            defaultClassRMaxColdExpertsPerLayer;
    final double singletonMissWeightFloor =
        double.tryParse(section['singleton_miss_weight_floor'] ?? '') ??
            defaultClassRSingletonMissWeightFloor;
    return ConfigEngineMoeDto(
      minK: minK,
      maxK: maxK,
      topPExperts: topPExperts,
      localityBiasDelta: localityBiasDelta,
      maxColdExpertsPerLayer: maxColdExpertsPerLayer,
      singletonMissWeightFloor: singletonMissWeightFloor,
    );
  }

  /// Updates or inserts the `[engine.moe]` table in `tomlText`.
  String applyToTomlText(String tomlText) {
    String updated = TomlConfigTextHelpers.upsertSectionKey(
        tomlText, 'engine.moe', 'min_k', '$minK');
    updated = TomlConfigTextHelpers.upsertSectionKey(
        updated, 'engine.moe', 'max_k', '$maxK');
    updated = TomlConfigTextHelpers.upsertSectionKey(
      updated,
      'engine.moe',
      'top_p_experts',
      topPExperts != null ? '$topPExperts' : null,
    );
    updated = TomlConfigTextHelpers.upsertSectionKey(
      updated,
      'engine.moe',
      'locality_bias_delta',
      '$localityBiasDelta',
    );
    updated = TomlConfigTextHelpers.upsertSectionKey(
      updated,
      'engine.moe',
      'max_cold_experts_per_layer',
      '$maxColdExpertsPerLayer',
    );
    return TomlConfigTextHelpers.upsertSectionKey(
      updated,
      'engine.moe',
      'singleton_miss_weight_floor',
      '$singletonMissWeightFloor',
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ConfigEngineMoeDto &&
          runtimeType == other.runtimeType &&
          minK == other.minK &&
          maxK == other.maxK &&
          ((topPExperts == null && other.topPExperts == null) ||
              (topPExperts != null &&
                  other.topPExperts != null &&
                  (topPExperts! - other.topPExperts!).abs() <
                      _floatTolerance)) &&
          (localityBiasDelta - other.localityBiasDelta).abs() <
              _floatTolerance &&
          maxColdExpertsPerLayer == other.maxColdExpertsPerLayer &&
          (singletonMissWeightFloor - other.singletonMissWeightFloor).abs() <
              _floatTolerance;

  @override
  int get hashCode => Object.hash(
        minK,
        maxK,
        topPExperts == null ? null : (topPExperts! * 1000).round(),
        (localityBiasDelta * 1000).round(),
        maxColdExpertsPerLayer,
        (singletonMissWeightFloor * 1000).round(),
      );
}

/// Extension projecting `[engine.moe]` on [frb_config.ConfigOverviewDto] (`L150.B.2`).
extension ConfigOverviewDtoEngineMoeExtension on frb_config.ConfigOverviewDto {
  /// Resolved `[engine.moe]` routing and expert cache settings.
  ConfigEngineMoeDto get engineMoe => ConfigEngineMoeDto.fromTomlText(tomlText);
}

/// Typed patch updating `[engine.moe]` routing and expert cache tunables (`L150.B.2`).
final class EngineMoePatch implements SettingsGatewayPatch {
  const EngineMoePatch({
    required this.minK,
    required this.maxK,
    this.topPExperts,
    this.localityBiasDelta = ConfigEngineMoeDto.defaultClassRLocalityBiasDelta,
    this.maxColdExpertsPerLayer =
        ConfigEngineMoeDto.defaultClassRMaxColdExpertsPerLayer,
    this.singletonMissWeightFloor =
        ConfigEngineMoeDto.defaultClassRSingletonMissWeightFloor,
  });

  final int minK;
  final int maxK;
  final double? topPExperts;
  final double localityBiasDelta;
  final int maxColdExpertsPerLayer;
  final double singletonMissWeightFloor;

  /// Validates `[engine.moe]` bounds (`min_k >= 1`, `min_k <= max_k <= 64`, `top_p_experts` in `0.05..1.0`).
  @override
  void validate() {
    if (minK < ConfigEngineMoeDto.minExpertsK ||
        minK > ConfigEngineMoeDto.maxExpertsK) {
      throw ArgumentError.value(
        minK,
        'minK',
        'engine.moe.min_k must be in ${ConfigEngineMoeDto.minExpertsK}..=${ConfigEngineMoeDto.maxExpertsK}',
      );
    }
    if (maxK < minK || maxK > ConfigEngineMoeDto.maxExpertsK) {
      throw ArgumentError.value(
        maxK,
        'maxK',
        'engine.moe.max_k must be >= min_k ($minK) and <= ${ConfigEngineMoeDto.maxExpertsK}',
      );
    }
    if (topPExperts != null &&
        (topPExperts!.isNaN ||
            topPExperts! < ConfigEngineMoeDto.minTopPExperts ||
            topPExperts! > ConfigEngineMoeDto.maxTopPExperts)) {
      throw ArgumentError.value(
        topPExperts,
        'topPExperts',
        'engine.moe.top_p_experts must be in ${ConfigEngineMoeDto.minTopPExperts}..=${ConfigEngineMoeDto.maxTopPExperts}',
      );
    }
    if (localityBiasDelta.isNaN ||
        localityBiasDelta < 0.0 ||
        localityBiasDelta > 1.0) {
      throw ArgumentError.value(
        localityBiasDelta,
        'localityBiasDelta',
        'engine.moe.locality_bias_delta must be in 0.0..=1.0',
      );
    }
    if (singletonMissWeightFloor.isNaN ||
        singletonMissWeightFloor < 0.0 ||
        singletonMissWeightFloor > 1.0) {
      throw ArgumentError.value(
        singletonMissWeightFloor,
        'singletonMissWeightFloor',
        'engine.moe.singleton_miss_weight_floor must be in 0.0..=1.0',
      );
    }
    if (maxColdExpertsPerLayer < ConfigEngineMoeDto.minColdExpertsPerLayer) {
      throw ArgumentError.value(
        maxColdExpertsPerLayer,
        'maxColdExpertsPerLayer',
        'engine.moe.max_cold_experts_per_layer must be >= ${ConfigEngineMoeDto.minColdExpertsPerLayer}',
      );
    }
  }

  ConfigEngineMoeDto toDto() => ConfigEngineMoeDto(
        minK: minK,
        maxK: maxK,
        topPExperts: topPExperts,
        localityBiasDelta: localityBiasDelta,
        maxColdExpertsPerLayer: maxColdExpertsPerLayer,
        singletonMissWeightFloor: singletonMissWeightFloor,
      );

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is EngineMoePatch &&
          runtimeType == other.runtimeType &&
          toDto() == other.toDto();

  @override
  int get hashCode => toDto().hashCode;
}

/// Strongly-typed `[engine.moe]` configuration patch factory (`L150.B.2`).
abstract final class SettingsEngineMoePatch {
  static EngineMoePatch engineMoe({
    required int minK,
    required int maxK,
    double? topPExperts,
    double localityBiasDelta =
        ConfigEngineMoeDto.defaultClassRLocalityBiasDelta,
    int maxColdExpertsPerLayer =
        ConfigEngineMoeDto.defaultClassRMaxColdExpertsPerLayer,
    double singletonMissWeightFloor =
        ConfigEngineMoeDto.defaultClassRSingletonMissWeightFloor,
  }) =>
      EngineMoePatch(
        minK: minK,
        maxK: maxK,
        topPExperts: topPExperts,
        localityBiasDelta: localityBiasDelta,
        maxColdExpertsPerLayer: maxColdExpertsPerLayer,
        singletonMissWeightFloor: singletonMissWeightFloor,
      );

  static EngineMoePatch fromDto(ConfigEngineMoeDto dto) => EngineMoePatch(
        minK: dto.minK,
        maxK: dto.maxK,
        topPExperts: dto.topPExperts,
        localityBiasDelta: dto.localityBiasDelta,
        maxColdExpertsPerLayer: dto.maxColdExpertsPerLayer,
        singletonMissWeightFloor: dto.singletonMissWeightFloor,
      );

  static EngineMoePatch fromPreset(EngineMoePreset preset) => switch (preset) {
        EngineMoePreset.classR => fromDto(ConfigEngineMoeDto.classR),
        EngineMoePreset.classS => fromDto(ConfigEngineMoeDto.classS),
        EngineMoePreset.custom => fromDto(ConfigEngineMoeDto.classR),
      };
}
