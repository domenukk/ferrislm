import '../../features/settings/data/sampling_defaults_config_dto.dart';
import '../../features/settings/models/settings_state.dart';

/// Strongly-typed generation sampling parameters (`L151.C.1`).
final class SamplingParameters {
  final double temperature;
  final double topP;
  final int? topK;
  final int? maxOutputTokens;
  final int? seed;

  const SamplingParameters({
    this.temperature = ConfigSamplingSectionDto.defaultTemperature,
    this.topP = ConfigSamplingSectionDto.defaultTopP,
    this.topK = ConfigSamplingSectionDto.defaultTopK,
    this.maxOutputTokens = ConfigSamplingSectionDto.defaultOutputCap,
    this.seed,
  });

  factory SamplingParameters.fromSettingsState(SettingsState state) {
    final ConfigSamplingSectionDto sampling =
        ConfigSamplingSectionDto.fromToml(state.rustConfigToml);
    return SamplingParameters(
      temperature: state.temperature,
      topP: state.topP,
      topK: sampling.topK,
      maxOutputTokens: state.maxOutputTokens,
      seed: state.seed,
    );
  }

  SamplingParameters copyWith({
    double? temperature,
    double? topP,
    int? topK,
    int? maxOutputTokens,
    int? seed,
  }) {
    return SamplingParameters(
      temperature: temperature ?? this.temperature,
      topP: topP ?? this.topP,
      topK: topK ?? this.topK,
      maxOutputTokens: maxOutputTokens ?? this.maxOutputTokens,
      seed: seed ?? this.seed,
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is SamplingParameters &&
          runtimeType == other.runtimeType &&
          temperature == other.temperature &&
          topP == other.topP &&
          topK == other.topK &&
          maxOutputTokens == other.maxOutputTokens &&
          seed == other.seed;

  @override
  int get hashCode => Object.hash(
        temperature,
        topP,
        topK,
        maxOutputTokens,
        seed,
      );

  @override
  String toString() =>
      'SamplingParameters(temperature: $temperature, topP: $topP, topK: $topK, maxOutputTokens: $maxOutputTokens, seed: $seed)';
}
