import '../../../rust/api/config.dart' as frb_config;
import 'settings_patch.dart';

/// Active speculative decoding drafting method (`L151.B.2`).
enum SpeculativeModeUi {
  disabled('disabled', 'Disabled'),
  ngramStatic('ngram_static', 'N-Gram Cache'),
  draftModel('draft_model', 'Draft Model');

  const SpeculativeModeUi(this.wireName, this.label);

  /// Wire token matching `agent.toml` convention.
  final String wireName;

  /// User-facing display label.
  final String label;

  /// Parses a string into [SpeculativeModeUi], defaulting to [disabled].
  static SpeculativeModeUi fromString(String? value) {
    if (value == null) {
      return SpeculativeModeUi.disabled;
    }
    return switch (value.trim().toLowerCase()) {
      'ngram_static' || 'ngram' => SpeculativeModeUi.ngramStatic,
      'draft_model' || 'draft' => SpeculativeModeUi.draftModel,
      _ => SpeculativeModeUi.disabled,
    };
  }
}

/// Strongly-typed DTO representing the `[speculative]` section in `agent.toml` (`L151.B.2`).
final class ConfigSpeculativeSectionDto {
  const ConfigSpeculativeSectionDto({
    this.mode = defaultMode,
    this.ngramStatic,
    this.draftModel,
    this.draftMax = defaultDraftMax,
    this.draftMin = defaultDraftMin,
    this.draftPMin = defaultDraftPMin,
  });

  /// Factory constructor that validates all parameter bounds before instantiation.
  factory ConfigSpeculativeSectionDto.checked({
    SpeculativeModeUi mode = defaultMode,
    String? ngramStatic,
    String? draftModel,
    int? draftMax = defaultDraftMax,
    int? draftMin = defaultDraftMin,
    double? draftPMin = defaultDraftPMin,
  }) {
    validateBounds(
      draftMax: draftMax,
      draftMin: draftMin,
      draftPMin: draftPMin,
    );
    return ConfigSpeculativeSectionDto(
      mode: mode,
      ngramStatic: ngramStatic,
      draftModel: draftModel,
      draftMax: draftMax,
      draftMin: draftMin,
      draftPMin: draftPMin,
    );
  }

  static const SpeculativeModeUi defaultMode = SpeculativeModeUi.disabled;
  static const int minDraftMax = 1;
  static const int maxDraftMax = 16;
  static const int defaultDraftMax = 5;

  static const int minDraftMin = 1;
  static const int defaultDraftMin = 1;

  static const double minDraftPMin = 0.10;
  static const double maxDraftPMin = 0.95;
  static const double defaultDraftPMin = 0.50;

  /// Selected speculative acceleration strategy.
  final SpeculativeModeUi mode;

  /// Path to a persistent static n-gram corpus cache (`FLMNGRM1`).
  final String? ngramStatic;

  /// Path or model identifier of companion draft model.
  final String? draftModel;

  /// Maximum proposed speculative draft tokens per verification round (`1..=16`).
  final int? draftMax;

  /// Minimum speculative tokens proposed before checking `draft_p_min` (`1..=draft_max`).
  final int? draftMin;

  /// Minimum greedy softmax probability threshold required to continue drafting beyond `draft_min` (`0.10..=0.95`).
  final double? draftPMin;

  /// Validates bounds on this instance.
  void validate() {
    validateBounds(
      draftMax: draftMax,
      draftMin: draftMin,
      draftPMin: draftPMin,
    );
  }

  /// Static bounds validator enforcing `draft_min <= draft_max`, `draft_p_min in 0.0..=1.0`,
  /// and valid integer ranges.
  static void validateBounds({
    int? draftMax,
    int? draftMin,
    double? draftPMin,
  }) {
    if (draftMax != null &&
        (draftMax < minDraftMax || draftMax > maxDraftMax)) {
      throw ArgumentError.value(
        draftMax,
        'draftMax',
        'draft_max must be between $minDraftMax and $maxDraftMax',
      );
    }
    if (draftMin != null && draftMin < minDraftMin) {
      throw ArgumentError.value(
        draftMin,
        'draftMin',
        'draft_min must be >= $minDraftMin',
      );
    }
    if (draftMin != null && draftMax != null && draftMin > draftMax) {
      throw ArgumentError.value(
        draftMin,
        'draftMin',
        'draft_min ($draftMin) cannot be greater than draft_max ($draftMax)',
      );
    }
    if (draftPMin != null &&
        (!draftPMin.isFinite || draftPMin < 0.0 || draftPMin > 1.0)) {
      throw ArgumentError.value(
        draftPMin,
        'draftPMin',
        'draft_p_min must be between 0.0 and 1.0',
      );
    }
  }

  ConfigSpeculativeSectionDto copyWith({
    SpeculativeModeUi? mode,
    String? ngramStatic,
    bool clearNgramStatic = false,
    String? draftModel,
    bool clearDraftModel = false,
    int? draftMax,
    bool clearDraftMax = false,
    int? draftMin,
    bool clearDraftMin = false,
    double? draftPMin,
    bool clearDraftPMin = false,
  }) {
    final String? nextNgram =
        clearNgramStatic ? null : (ngramStatic ?? this.ngramStatic);
    final String? nextDraftModel =
        clearDraftModel ? null : (draftModel ?? this.draftModel);
    final int? nextDraftMax =
        clearDraftMax ? null : (draftMax ?? this.draftMax);
    final int? nextDraftMin =
        clearDraftMin ? null : (draftMin ?? this.draftMin);
    final double? nextDraftPMin =
        clearDraftPMin ? null : (draftPMin ?? this.draftPMin);

    return ConfigSpeculativeSectionDto.checked(
      mode: mode ?? this.mode,
      ngramStatic: nextNgram,
      draftModel: nextDraftModel,
      draftMax: nextDraftMax,
      draftMin: nextDraftMin,
      draftPMin: nextDraftPMin,
    );
  }

  /// Parses the `[speculative]` section from canonical `agent.toml` text.
  static ConfigSpeculativeSectionDto fromToml(String tomlText) {
    String? ngramStatic;
    String? draftModel;
    int? draftMax = defaultDraftMax;
    int? draftMin = defaultDraftMin;
    double? draftPMin = defaultDraftPMin;

    bool inSpeculativeSection = false;
    for (final String rawLine in tomlText.split('\n')) {
      final String line = _stripTomlComment(rawLine).trim();
      if (line.isEmpty) {
        continue;
      }
      if (line.startsWith('[') && line.endsWith(']')) {
        final String sec = line.substring(1, line.length - 1).trim();
        inSpeculativeSection = sec == 'speculative';
        continue;
      }
      if (!inSpeculativeSection) {
        continue;
      }
      final int eqIdx = line.indexOf('=');
      if (eqIdx <= 0) {
        continue;
      }
      final String key = line.substring(0, eqIdx).trim();
      final String valStr = line.substring(eqIdx + 1).trim();

      switch (key) {
        case 'ngram_static':
          ngramStatic = _unquote(valStr);
        case 'draft_model':
          draftModel = _unquote(valStr);
        case 'draft_max':
          final int? parsed = int.tryParse(valStr);
          if (parsed != null &&
              parsed >= minDraftMax &&
              parsed <= maxDraftMax) {
            draftMax = parsed;
          }
        case 'draft_min':
          final int? parsed = int.tryParse(valStr);
          if (parsed != null && parsed >= minDraftMin) {
            draftMin = parsed;
          }
        case 'draft_p_min':
          final double? parsed = double.tryParse(valStr);
          if (parsed != null && parsed >= 0.0 && parsed <= 1.0) {
            draftPMin = parsed;
          }
      }
    }

    // Infer UI mode based on presence of draft_model or ngram_static
    final SpeculativeModeUi mode = draftModel != null
        ? SpeculativeModeUi.draftModel
        : (ngramStatic != null
            ? SpeculativeModeUi.ngramStatic
            : SpeculativeModeUi.disabled);

    return ConfigSpeculativeSectionDto(
      mode: mode,
      ngramStatic: ngramStatic,
      draftModel: draftModel,
      draftMax: draftMax,
      draftMin: draftMin,
      draftPMin: draftPMin,
    );
  }

  /// Updates or removes a key in `[speculative]` while strictly preserving comments and indentation.
  static String updateSpeculativeKeyInToml(
    String tomlText,
    String key,
    String? formattedValue, {
    bool removeIfNull = false,
  }) {
    if (formattedValue == null && !removeIfNull) {
      return tomlText;
    }
    return _upsertSpeculativeSectionKey(tomlText, key, formattedValue);
  }

  /// Applies this configuration into `tomlText` while preserving user comments and structure.
  String applyToTomlText(String tomlText) {
    validate();
    String result = tomlText;

    switch (mode) {
      case SpeculativeModeUi.disabled:
        result = updateSpeculativeKeyInToml(
          result,
          'ngram_static',
          null,
          removeIfNull: true,
        );
        result = updateSpeculativeKeyInToml(
          result,
          'draft_model',
          null,
          removeIfNull: true,
        );
      case SpeculativeModeUi.ngramStatic:
        result = updateSpeculativeKeyInToml(
          result,
          'draft_model',
          null,
          removeIfNull: true,
        );
        final String pathVal = ngramStatic?.trim() ?? '';
        result = updateSpeculativeKeyInToml(
          result,
          'ngram_static',
          '"$pathVal"',
        );
      case SpeculativeModeUi.draftModel:
        result = updateSpeculativeKeyInToml(
          result,
          'ngram_static',
          null,
          removeIfNull: true,
        );
        final String modelVal = draftModel?.trim() ?? '';
        result = updateSpeculativeKeyInToml(
          result,
          'draft_model',
          '"$modelVal"',
        );
    }

    if (draftMax != null) {
      result = updateSpeculativeKeyInToml(
        result,
        'draft_max',
        draftMax.toString(),
      );
    }
    if (draftMin != null) {
      result = updateSpeculativeKeyInToml(
        result,
        'draft_min',
        draftMin.toString(),
      );
    }
    if (draftPMin != null) {
      result = updateSpeculativeKeyInToml(
        result,
        'draft_p_min',
        draftPMin!.toStringAsFixed(2),
      );
    }

    return result;
  }

  static String _upsertSpeculativeSectionKey(
    String tomlText,
    String key,
    String? formattedValue,
  ) {
    final List<String> lines = tomlText.split('\n');
    final List<String> newLines = <String>[];
    bool inTargetSection = false;
    bool sectionFound = false;
    int? sectionHeaderLineIdx;
    bool keyProcessed = false;

    for (int idx = 0; idx < lines.length; idx++) {
      final String rawLine = lines[idx];
      final String uncommented = _stripTomlComment(rawLine).trim();

      if (uncommented.startsWith('[') && uncommented.endsWith(']')) {
        final String secName =
            uncommented.substring(1, uncommented.length - 1).trim();
        if (secName == 'speculative') {
          inTargetSection = true;
          sectionFound = true;
          sectionHeaderLineIdx = idx;
          newLines.add(rawLine);
          continue;
        } else if (inTargetSection) {
          inTargetSection = false;
        }
      }

      if (inTargetSection && !keyProcessed) {
        final String uncommentedField = _stripTomlComment(rawLine);
        final int eqIdx = uncommentedField.indexOf('=');
        if (eqIdx > 0) {
          final String k = uncommentedField.substring(0, eqIdx).trim();
          if (k == key) {
            keyProcessed = true;
            if (formattedValue == null) {
              // Value cleared -> remove line
              continue;
            }
            final int indentLen = rawLine.length - rawLine.trimLeft().length;
            final String indent = rawLine.substring(0, indentLen);
            final int commentIdx = rawLine.indexOf('#');
            final String comment =
                commentIdx >= 0 ? ' ${rawLine.substring(commentIdx)}' : '';
            newLines.add('$indent$key = $formattedValue$comment');
            continue;
          }
        }
      }

      newLines.add(rawLine);
    }

    if (!sectionFound) {
      if (formattedValue == null) {
        return tomlText;
      }
      final String trimmed = tomlText.trimRight();
      if (trimmed.isEmpty) {
        return '[speculative]\n$key = $formattedValue\n';
      }
      return '$trimmed\n\n[speculative]\n$key = $formattedValue\n';
    }

    if (!keyProcessed &&
        formattedValue != null &&
        sectionHeaderLineIdx != null) {
      newLines.insert(sectionHeaderLineIdx + 1, '$key = $formattedValue');
    }

    String result = newLines.join('\n');
    if (tomlText.endsWith('\n') && !result.endsWith('\n')) {
      result = '$result\n';
    }
    return result;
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

  static String _unquote(String val) {
    final String trimmed = val.trim();
    if (trimmed.length >= 2 &&
        ((trimmed.startsWith('"') && trimmed.endsWith('"')) ||
            (trimmed.startsWith("'") && trimmed.endsWith("'")))) {
      return trimmed.substring(1, trimmed.length - 1);
    }
    return trimmed;
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ConfigSpeculativeSectionDto &&
          runtimeType == other.runtimeType &&
          mode == other.mode &&
          ngramStatic == other.ngramStatic &&
          draftModel == other.draftModel &&
          draftMax == other.draftMax &&
          draftMin == other.draftMin &&
          draftPMin == other.draftPMin;

  @override
  int get hashCode => Object.hash(
        mode,
        ngramStatic,
        draftModel,
        draftMax,
        draftMin,
        draftPMin,
      );

  @override
  String toString() => 'ConfigSpeculativeSectionDto(mode: ${mode.wireName}, '
      'ngramStatic: $ngramStatic, draftModel: $draftModel, '
      'draftMax: $draftMax, draftMin: $draftMin, draftPMin: $draftPMin)';
}

/// Extension projecting `[speculative]` settings on [frb_config.ConfigOverviewDto] (`L151.B.2`).
extension ConfigOverviewDtoSpeculativeExtension
    on frb_config.ConfigOverviewDto {
  /// Resolved `[speculative]` configuration from [tomlText].
  ConfigSpeculativeSectionDto get speculativeConfig =>
      ConfigSpeculativeSectionDto.fromToml(tomlText);
}

/// Strongly-typed patch updating `[speculative]` draft model and n-gram cache acceleration (`L151.B.2`).
final class SpeculativeDecodingPatch implements SettingsGatewayPatch {
  SpeculativeDecodingPatch({
    this.mode,
    this.ngramStatic,
    this.clearNgramStatic = false,
    this.draftModel,
    this.clearDraftModel = false,
    this.draftMax,
    this.clearDraftMax = false,
    this.draftMin,
    this.clearDraftMin = false,
    this.draftPMin,
    this.clearDraftPMin = false,
  }) {
    validate();
  }

  /// Construct a patch from an existing [ConfigSpeculativeSectionDto].
  factory SpeculativeDecodingPatch.fromDto(ConfigSpeculativeSectionDto dto) =>
      SpeculativeDecodingPatch(
        mode: dto.mode,
        ngramStatic: dto.ngramStatic,
        clearNgramStatic: dto.ngramStatic == null,
        draftModel: dto.draftModel,
        clearDraftModel: dto.draftModel == null,
        draftMax: dto.draftMax,
        clearDraftMax: dto.draftMax == null,
        draftMin: dto.draftMin,
        clearDraftMin: dto.draftMin == null,
        draftPMin: dto.draftPMin,
        clearDraftPMin: dto.draftPMin == null,
      );

  final SpeculativeModeUi? mode;
  final String? ngramStatic;
  final bool clearNgramStatic;
  final String? draftModel;
  final bool clearDraftModel;
  final int? draftMax;
  final bool clearDraftMax;
  final int? draftMin;
  final bool clearDraftMin;
  final double? draftPMin;
  final bool clearDraftPMin;

  /// Validates patch parameters, rejecting out-of-range bounds with [ArgumentError].
  @override
  void validate() {
    if (mode == null &&
        ngramStatic == null &&
        !clearNgramStatic &&
        draftModel == null &&
        !clearDraftModel &&
        draftMax == null &&
        !clearDraftMax &&
        draftMin == null &&
        !clearDraftMin &&
        draftPMin == null &&
        !clearDraftPMin) {
      throw ArgumentError(
        'SpeculativeDecodingPatch must specify at least one field or clear flag',
      );
    }
    ConfigSpeculativeSectionDto.validateBounds(
      draftMax: draftMax,
      draftMin: draftMin,
      draftPMin: draftPMin,
    );
  }

  /// Resolves this patch against [base] (or defaults when omitted).
  ConfigSpeculativeSectionDto toDto({ConfigSpeculativeSectionDto? base}) {
    final ConfigSpeculativeSectionDto resolvedBase =
        base ?? const ConfigSpeculativeSectionDto();
    final SpeculativeModeUi effectiveMode = mode ?? resolvedBase.mode;
    final String? effectiveNgram =
        clearNgramStatic ? null : (ngramStatic ?? resolvedBase.ngramStatic);
    final String? effectiveDraftModel =
        clearDraftModel ? null : (draftModel ?? resolvedBase.draftModel);
    final int? effectiveDraftMax =
        clearDraftMax ? null : (draftMax ?? resolvedBase.draftMax);
    final int? effectiveDraftMin =
        clearDraftMin ? null : (draftMin ?? resolvedBase.draftMin);
    final double? effectiveDraftPMin =
        clearDraftPMin ? null : (draftPMin ?? resolvedBase.draftPMin);

    return ConfigSpeculativeSectionDto.checked(
      mode: effectiveMode,
      ngramStatic: effectiveNgram,
      draftModel: effectiveDraftModel,
      draftMax: effectiveDraftMax,
      draftMin: effectiveDraftMin,
      draftPMin: effectiveDraftPMin,
    );
  }

  /// Applies this patch directly to `tomlText` while preserving user comments.
  String applyToTomlText(String tomlText) {
    validate();
    final ConfigSpeculativeSectionDto base =
        ConfigSpeculativeSectionDto.fromToml(tomlText);
    final ConfigSpeculativeSectionDto next = toDto(base: base);
    return next.applyToTomlText(tomlText);
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is SpeculativeDecodingPatch &&
          runtimeType == other.runtimeType &&
          mode == other.mode &&
          ngramStatic == other.ngramStatic &&
          clearNgramStatic == other.clearNgramStatic &&
          draftModel == other.draftModel &&
          clearDraftModel == other.clearDraftModel &&
          draftMax == other.draftMax &&
          clearDraftMax == other.clearDraftMax &&
          draftMin == other.draftMin &&
          clearDraftMin == other.clearDraftMin &&
          draftPMin == other.draftPMin &&
          clearDraftPMin == other.clearDraftPMin;

  @override
  int get hashCode => Object.hash(
        mode,
        ngramStatic,
        clearNgramStatic,
        draftModel,
        clearDraftModel,
        draftMax,
        clearDraftMax,
        draftMin,
        clearDraftMin,
        draftPMin,
        clearDraftPMin,
      );

  @override
  String toString() =>
      'SpeculativeDecodingPatch(mode: ${mode?.wireName}, draftMax: $draftMax, '
      'draftMin: $draftMin, draftPMin: $draftPMin, ngramStatic: $ngramStatic, '
      'draftModel: $draftModel)';
}
