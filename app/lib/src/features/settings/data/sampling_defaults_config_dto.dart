import '../../../rust/api/config.dart' as frb_config;
import 'settings_patch.dart';

/// Quick generation preset profiles for `[sampling]` (`L150.F.3`).
enum SamplingPreset {
  /// Deterministic greedy decoding (`temperature = 0.0`).
  coding,

  /// Balanced default assistant generation (`temperature = 0.7`, `top_p = 0.9`, `top_k = 40`).
  balanced,

  /// Higher-variance creative writing (`temperature = 1.1`).
  creative,

  /// User-customized `[sampling]` parameters.
  custom,
}

/// Typed `[sampling]` global generation defaults DTO (`L150.F.3`).
final class ConfigSamplingSectionDto {
  const ConfigSamplingSectionDto({
    this.temperature = defaultTemperature,
    this.topP = defaultTopP,
    this.topK = defaultTopK,
    this.maxTokens = defaultOutputCap,
  });

  static const double defaultTemperature = 0.7;
  static const double minTemperature = 0.0;
  static const double maxTemperature = 2.0;
  static const double temperatureStep = 0.05;
  static const int temperatureDivisions = 40;

  static const double presetCodingTemperature = 0.0;
  static const double presetBalancedTemperature = 0.7;
  static const double presetCreativeTemperature = 1.1;

  static const double defaultTopP = 0.9;
  static const double minTopPExclusive = 0.0;
  static const double minSliderTopP = 0.1;
  static const double maxTopP = 1.0;
  static const double topPStep = 0.05;
  static const int topPDivisions = 18;

  static const int defaultTopK = 40;
  static const int minTopK = 1;
  static const int maxSliderTopK = 100;
  static const int maxSchemaTopK = 1000;
  static const int topKDivisions = 99;

  static const int defaultOutputCap = 4096;
  static const int minOutputCap = 1;
  static const int maxOutputCap = 1048576;

  static const List<int> maxTokensPresets = <int>[
    2048,
    4096,
    8192,
    16384,
  ];

  static const String temperatureBoundsError =
      'sampling.temperature must be between 0.0 and 2.0';
  static const String topPBoundsError = 'sampling.top_p must be in (0.0, 1.0]';
  static const String topKBoundsError = 'sampling.top_k must be >= 1';
  static const String maxTokensBoundsError =
      'sampling.max_output_tokens must be between 1 and 1048576';

  static const double _floatTolerance = 1e-4;

  final double temperature;
  final double topP;
  final int topK;
  final int? maxTokens;

  /// Resolves which [SamplingPreset] matches the current sampling configuration.
  SamplingPreset get preset {
    if ((temperature - presetCodingTemperature).abs() < _floatTolerance) {
      return SamplingPreset.coding;
    }
    if ((temperature - presetBalancedTemperature).abs() < _floatTolerance &&
        (topP - defaultTopP).abs() < _floatTolerance &&
        topK == defaultTopK) {
      return SamplingPreset.balanced;
    }
    if ((temperature - presetCreativeTemperature).abs() < _floatTolerance) {
      return SamplingPreset.creative;
    }
    return SamplingPreset.custom;
  }

  /// Whether all fields match the canonical schema defaults.
  bool get isDefault =>
      (temperature - defaultTemperature).abs() < _floatTolerance &&
      (topP - defaultTopP).abs() < _floatTolerance &&
      topK == defaultTopK &&
      (maxTokens ?? defaultOutputCap) == defaultOutputCap;

  ConfigSamplingSectionDto copyWith({
    double? temperature,
    double? topP,
    int? topK,
    int? maxTokens,
    bool clearMaxTokens = false,
  }) {
    return ConfigSamplingSectionDto(
      temperature: temperature ?? this.temperature,
      topP: topP ?? this.topP,
      topK: topK ?? this.topK,
      maxTokens: clearMaxTokens ? null : (maxTokens ?? this.maxTokens),
    );
  }

  /// Validates `[sampling]` parameter bounds, returning an error message when out of range or `null` when valid.
  static String? validate({
    double? temperature,
    double? topP,
    int? topK,
    int? maxTokens,
  }) {
    if (temperature != null &&
        (!temperature.isFinite ||
            temperature < minTemperature ||
            temperature > maxTemperature)) {
      return temperatureBoundsError;
    }
    if (topP != null &&
        (!topP.isFinite || topP <= minTopPExclusive || topP > maxTopP)) {
      return topPBoundsError;
    }
    if (topK != null && (topK < minTopK || topK > maxSchemaTopK)) {
      return topKBoundsError;
    }
    if (maxTokens != null &&
        (maxTokens < minOutputCap || maxTokens > maxOutputCap)) {
      return maxTokensBoundsError;
    }
    return null;
  }

  /// Extracts `[sampling]` generation defaults from canonical `agent.toml` text.
  static ConfigSamplingSectionDto fromToml(String tomlText) {
    double temperature = defaultTemperature;
    double topP = defaultTopP;
    int topK = defaultTopK;
    int? maxTokens = defaultOutputCap;

    bool foundSamplingTopK = false;
    int? extTopK;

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
      final String rawKey = line.substring(0, eqIdx).trim();
      final String key = _unquoteKey(rawKey);
      final String valStr = line.substring(eqIdx + 1).trim();

      if (currentSection == 'sampling') {
        switch (key) {
          case 'temperature':
            final double? parsed = double.tryParse(valStr);
            if (parsed != null && parsed.isFinite) {
              temperature = parsed;
            }
          case 'top_p':
            final double? parsed = double.tryParse(valStr);
            if (parsed != null && parsed.isFinite) {
              topP = parsed;
            }
          case 'top_k':
            final int? parsed = int.tryParse(valStr);
            if (parsed != null) {
              topK = parsed;
              foundSamplingTopK = true;
            }
          case 'max_output_tokens':
          case 'max_tokens':
            final int? parsed = int.tryParse(valStr);
            if (parsed != null) {
              maxTokens = parsed;
            }
        }
      } else if (currentSection == 'ext') {
        if (key == 'sampling.top_k') {
          final int? parsed = int.tryParse(_unquoteKey(valStr));
          if (parsed != null) {
            extTopK = parsed;
          }
        }
      }
    }

    if (!foundSamplingTopK && extTopK != null) {
      topK = extTopK;
    }

    return ConfigSamplingSectionDto(
      temperature: temperature,
      topP: topP,
      topK: topK,
      maxTokens: maxTokens,
    );
  }

  /// Alias for [fromToml] matching other section DTO helpers.
  static ConfigSamplingSectionDto fromTomlText(String tomlText) =>
      fromToml(tomlText);

  /// Updates or inserts the `[sampling]` generation defaults in `tomlText`.
  String applyToTomlText(String tomlText) {
    final String? validationError = validate(
      temperature: temperature,
      topP: topP,
      topK: topK,
      maxTokens: maxTokens,
    );
    if (validationError != null) {
      throw ArgumentError(validationError);
    }

    final double cleanTemp = double.parse(temperature.toStringAsFixed(4));
    final double cleanTopP = double.parse(topP.toStringAsFixed(4));

    String updated = _upsertKeyInSection(
      tomlText,
      'sampling',
      'temperature',
      _formatTomlFloat(cleanTemp),
    );
    updated = _upsertKeyInSection(
      updated,
      'sampling',
      'top_p',
      _formatTomlFloat(cleanTopP),
    );
    updated = _upsertKeyInSection(
      updated,
      'sampling',
      'top_k',
      '$topK',
    );
    if (maxTokens != null) {
      updated = _upsertKeyInSection(
        updated,
        'sampling',
        'max_output_tokens',
        '$maxTokens',
      );
    }
    return updated;
  }

  static String _formatTomlFloat(double value) {
    final String raw = value.toString();
    if (!raw.contains('.') && !raw.contains('e') && !raw.contains('E')) {
      return '$raw.0';
    }
    return raw;
  }

  static String _unquoteKey(String raw) {
    String value = raw.trim();
    if ((value.startsWith('"') && value.endsWith('"')) ||
        (value.startsWith("'") && value.endsWith("'"))) {
      if (value.length >= 2) {
        value = value.substring(1, value.length - 1);
      }
    }
    return value.trim();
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

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ConfigSamplingSectionDto &&
          runtimeType == other.runtimeType &&
          (temperature - other.temperature).abs() < _floatTolerance &&
          (topP - other.topP).abs() < _floatTolerance &&
          topK == other.topK &&
          maxTokens == other.maxTokens;

  @override
  int get hashCode => Object.hash(
        (temperature * 1000).round(),
        (topP * 1000).round(),
        topK,
        maxTokens,
      );
}

/// Extension projecting `[sampling]` generation defaults on [frb_config.ConfigOverviewDto] (`L150.F.3`).
extension ConfigOverviewDtoSamplingExtension on frb_config.ConfigOverviewDto {
  /// Resolved `[sampling]` generation defaults (`temperature`, `topP`, `topK`, `maxTokens`).
  ConfigSamplingSectionDto get samplingDefaults =>
      ConfigSamplingSectionDto.fromToml(tomlText);
}

/// Typed patch updating `[sampling]` default generation parameters (`L150.F.3`).
final class SamplingDefaultsPatch implements SettingsGatewayPatch {
  const SamplingDefaultsPatch({
    this.temperature,
    this.topP,
    this.topK,
    this.maxTokens,
  });

  static const String defaultBaseToml = 'schema_version = 1\n';

  final double? temperature;
  final double? topP;
  final int? topK;
  final int? maxTokens;

  /// Validates `[sampling]` bounds (`temperature` in `0.0..=2.0`, `top_p` in `(0.0, 1.0]`,
  /// `top_k >= 1`, `max_output_tokens` in `1..=1048576`).
  ///
  /// Throws [ArgumentError] if any supplied parameter is out of bounds.
  @override
  void validate() {
    final String? error = ConfigSamplingSectionDto.validate(
      temperature: temperature,
      topP: topP,
      topK: topK,
      maxTokens: maxTokens,
    );
    if (error != null) {
      if (temperature != null &&
          (!temperature!.isFinite ||
              temperature! < ConfigSamplingSectionDto.minTemperature ||
              temperature! > ConfigSamplingSectionDto.maxTemperature)) {
        throw ArgumentError.value(temperature, 'temperature', error);
      }
      if (topP != null &&
          (!topP!.isFinite ||
              topP! <= ConfigSamplingSectionDto.minTopPExclusive ||
              topP! > ConfigSamplingSectionDto.maxTopP)) {
        throw ArgumentError.value(topP, 'topP', error);
      }
      if (topK != null &&
          (topK! < ConfigSamplingSectionDto.minTopK ||
              topK! > ConfigSamplingSectionDto.maxSchemaTopK)) {
        throw ArgumentError.value(topK, 'topK', error);
      }
      throw ArgumentError.value(maxTokens, 'maxTokens', error);
    }
  }

  /// Resolves this patch against [base] (or schema defaults when [base] is omitted).
  ConfigSamplingSectionDto toDto({ConfigSamplingSectionDto? base}) {
    final ConfigSamplingSectionDto resolvedBase =
        base ?? const ConfigSamplingSectionDto();
    return ConfigSamplingSectionDto(
      temperature: temperature ?? resolvedBase.temperature,
      topP: topP ?? resolvedBase.topP,
      topK: topK ?? resolvedBase.topK,
      maxTokens: maxTokens ?? resolvedBase.maxTokens,
    );
  }

  /// Applies this patch directly to `tomlText` after validating parameter bounds.
  String applyToTomlText(String tomlText) {
    validate();
    final ConfigSamplingSectionDto base =
        ConfigSamplingSectionDto.fromToml(tomlText);
    return toDto(base: base).applyToTomlText(tomlText);
  }

  /// Converts this patch into a [RawTomlPatch] after validating bounds.
  RawTomlPatch toRawTomlPatch([String? currentToml]) {
    return RawTomlPatch(applyToTomlText(currentToml ?? defaultBaseToml));
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is SamplingDefaultsPatch &&
          runtimeType == other.runtimeType &&
          temperature == other.temperature &&
          topP == other.topP &&
          topK == other.topK &&
          maxTokens == other.maxTokens;

  @override
  int get hashCode => Object.hash(temperature, topP, topK, maxTokens);
}

/// Strongly-typed `[sampling]` configuration patch factory (`L150.F.3`).
abstract final class SettingsSamplingDefaultsPatch {
  static SamplingDefaultsPatch samplingDefaults({
    double? temperature,
    double? topP,
    int? topK,
    int? maxTokens,
  }) =>
      SamplingDefaultsPatch(
        temperature: temperature,
        topP: topP,
        topK: topK,
        maxTokens: maxTokens,
      );

  static SamplingDefaultsPatch fromDto(ConfigSamplingSectionDto dto) =>
      SamplingDefaultsPatch(
        temperature: dto.temperature,
        topP: dto.topP,
        topK: dto.topK,
        maxTokens: dto.maxTokens,
      );
}
