import 'package:flutter/foundation.dart';

import '../../../core/constants/models_backend_constants.dart';

/// Structural checkpoint container format derived from file paths, shard listings,
/// quantization descriptors, and repository metadata (zero hardcoded model names).
enum CheckpointFormatKind {
  strataPack(
    slug: 'strata',
    label: 'Streamed Pack',
    shortBadge: 'Streamed',
    defaultQuantizationLabel: 'Streamed MoE',
    defaultCompatibilityLabel: 'Compatible Streamed Pack',
  ),
  gguf(
    slug: 'gguf',
    label: 'GGUF',
    shortBadge: 'GGUF',
    defaultQuantizationLabel: 'GGUF Quantized',
    defaultCompatibilityLabel: 'Compatible GGUF',
  ),
  safeTensors(
    slug: 'safetensors',
    label: 'SafeTensors',
    shortBadge: 'SafeTensors',
    defaultQuantizationLabel: 'BF16 / FP16 SafeTensors',
    defaultCompatibilityLabel: 'Compatible SafeTensors',
  ),
  unknown(
    slug: 'checkpoint',
    label: 'Local Checkpoint',
    shortBadge: 'Checkpoint',
    defaultQuantizationLabel: 'Auto / Native',
    defaultCompatibilityLabel: 'Local Checkpoint',
  );

  const CheckpointFormatKind({
    required this.slug,
    required this.label,
    required this.shortBadge,
    required this.defaultQuantizationLabel,
    required this.defaultCompatibilityLabel,
  });

  final String slug;
  final String label;
  final String shortBadge;
  final String defaultQuantizationLabel;
  final String defaultCompatibilityLabel;

  /// Whether checkpoints of this format stream sparse expert weights from storage
  /// by default rather than loading the entire disk footprint into RAM.
  bool get isStreamedByDefault => this == CheckpointFormatKind.strataPack;

  static const String _kStrataSkeletonFileName = 'model-skeleton.gguf';
  static const String _kStrataNativeExpertsFileName = 'native_experts.txt';
  static const String _kStrataExpertsBinFileName = 'experts.bin';
  static const String _kStrataExpertsStrxFileName = 'experts.strx';
  static const String _kExtensionStrx = '.strx';
  static const String _kExtensionGguf = '.gguf';
  static const String _kExtensionSafetensors = '.safetensors';

  static final RegExp _kStrataMarkerPattern = RegExp(
    r'(?:^|[/\-_\s.(])(strata|strx|streamed[_\s-]*moe)(?=$|[/\-_\s.)])',
    caseSensitive: false,
  );
  static final RegExp _kGgufMarkerPattern = RegExp(
    r'(?:^|[/\-_\s.(])(gguf|i?q[1-8]_[a-z0-9_]+|mxfp4_moe)(?=$|[/\-_\s.)])',
    caseSensitive: false,
  );
  static final RegExp _kSafeTensorsMarkerPattern = RegExp(
    r'(?:^|[/\-_\s.(])(safetensors|mlx|awq|gptq)(?=$|[/\-_\s.)])',
    caseSensitive: false,
  );

  /// Classifies a checkpoint format structurally from shard paths, local paths,
  /// repository tags, compatibility text, and quantization hints.
  static CheckpointFormatKind detect({
    String repoId = '',
    String? localPath,
    String? compatibilityText,
    String? quantHint,
    List<String> tags = const <String>[],
    Iterable<String> filePaths = const <String>[],
  }) {
    bool sawGgufFile = false;
    bool sawSafeTensorsFile = false;
    bool sawSkeletonGguf = false;
    bool sawNativeExperts = false;
    bool sawExpertsBin = false;

    for (final String rawPath in filePaths) {
      final String lowerPath = rawPath.trim().toLowerCase();
      if (lowerPath.isEmpty) continue;
      final String baseName = lowerPath.split(RegExp(r'[/\\]')).last;
      if (baseName.endsWith(_kExtensionStrx) ||
          baseName == _kStrataExpertsStrxFileName) {
        return CheckpointFormatKind.strataPack;
      }
      if (baseName == _kStrataSkeletonFileName) {
        sawSkeletonGguf = true;
      }
      if (baseName == _kStrataNativeExpertsFileName) {
        sawNativeExperts = true;
      }
      if (baseName == _kStrataExpertsBinFileName) {
        sawExpertsBin = true;
      }
      if (baseName.endsWith(_kExtensionGguf)) {
        sawGgufFile = true;
      } else if (baseName.endsWith(_kExtensionSafetensors)) {
        sawSafeTensorsFile = true;
      }
    }

    if (sawSkeletonGguf && (sawNativeExperts || sawExpertsBin)) {
      return CheckpointFormatKind.strataPack;
    }

    final String lowerLocal = (localPath ?? '').trim().toLowerCase();
    if (lowerLocal.endsWith(_kExtensionStrx) ||
        lowerLocal.endsWith(_kStrataExpertsStrxFileName) ||
        lowerLocal.endsWith(_kStrataSkeletonFileName)) {
      return CheckpointFormatKind.strataPack;
    }

    final String combined =
        '$repoId ${localPath ?? ""} ${compatibilityText ?? ""} ${quantHint ?? ""} ${tags.join(" ")}';
    if (_kStrataMarkerPattern.hasMatch(combined)) {
      return CheckpointFormatKind.strataPack;
    }
    if (sawGgufFile ||
        lowerLocal.endsWith(_kExtensionGguf) ||
        _kGgufMarkerPattern.hasMatch(combined)) {
      return CheckpointFormatKind.gguf;
    }
    if (sawSafeTensorsFile ||
        lowerLocal.endsWith(_kExtensionSafetensors) ||
        _kSafeTensorsMarkerPattern.hasMatch(combined)) {
      return CheckpointFormatKind.safeTensors;
    }
    return CheckpointFormatKind.unknown;
  }
}

/// Purely structural parsers for parameter counts, MoE active parameters,
/// quantization tokens, and context lengths (zero hardcoded model allowlists).
@immutable
abstract final class StructuralModelMetadataParser {
  static const double _kParamsPerThousand = 1e3;
  static const double _kParamsPerMillion = 1e6;
  static const double _kParamsHalfBillion = 5e8;
  static const double _kParamsPerBillion = 1e9;
  static const double _kParamsPerTrillion = 1e12;

  static final RegExp _kParamTokenPattern = RegExp(
    r'(?:^|[/\-_\s.(])(?:(\d+)\s*[xX]\s*)?(\d+(?:\.\d+)?)([bBmMtT])(?=$|[/\-_\s.),:])',
  );
  static final RegExp _kEffectiveParamPattern = RegExp(
    r'(?:^|[/\-_\s.(])e(\d+(?:\.\d+)?)([bBmM])(?=$|[/\-_\s.),:])',
    caseSensitive: false,
  );
  static final RegExp _kActiveMoePattern = RegExp(
    r'(?:^|[/\-_\s.(])a(\d+(?:\.\d+)?)([bBmM])(?=$|[/\-_\s.),:])',
    caseSensitive: false,
  );
  static final RegExp _kExplicitMoeMixturePattern = RegExp(
    r'(?:^|[/\-_\s.(])\d+\s*[xX]\s*\d+(?:\.\d+)?[bBmM](?=$|[/\-_\s.),:])',
  );
  static final RegExp _kQuantTokenPattern = RegExp(
    r'(?:^|[/\-_\s.(])(i?q[1-8]_[a-z0-9_]+|mxfp4_moe|mxfp4|fp8_e4m3|fp8|bf16|fp16|f16|f32)(?=$|[/\-_\s.),])',
    caseSensitive: false,
  );

  /// Parses the total parameter scale in billions from [text] (e.g. `"120B"` -> `120.0`,
  /// `"145B-A12B"` -> `145.0`, `"8x7B"` -> `56.0`, `"135M"` -> `0.135`, `"1.2T"` -> `1200.0`).
  static double? extractBillionParameters(String text) {
    final RegExpMatch? direct = _kParamTokenPattern.firstMatch(text);
    if (direct != null) {
      final int multiplier =
          direct.group(1) != null ? (int.tryParse(direct.group(1)!) ?? 1) : 1;
      final double? value = double.tryParse(direct.group(2) ?? '');
      final String unit = (direct.group(3) ?? '').toUpperCase();
      if (value != null && value > 0) {
        final double scaled = value * multiplier;
        return switch (unit) {
          'T' => scaled * _kParamsPerThousand,
          'B' => scaled,
          'M' => scaled / _kParamsPerThousand,
          _ => null,
        };
      }
    }
    final RegExpMatch? effective = _kEffectiveParamPattern.firstMatch(text);
    if (effective != null) {
      final double? value = double.tryParse(effective.group(1) ?? '');
      final String unit = (effective.group(2) ?? '').toUpperCase();
      if (value != null && value > 0) {
        return unit == 'M' ? value / _kParamsPerThousand : value;
      }
    }
    return null;
  }

  /// Formats a numeric parameter count cleanly (`120_000_000_000` -> `"120B"`,
  /// `8_000_000_000` -> `"8.0B"`, `800_000_000` -> `"0.8B"`, `135_000_000` -> `"135M"`).
  static String? formatParameterCount(int? parameterCount) {
    if (parameterCount == null || parameterCount <= 0) return null;
    if (parameterCount >= _kParamsPerTrillion) {
      final double t = parameterCount / _kParamsPerTrillion;
      return '${_trimTrailingDotZero(t.toStringAsFixed(1))}T';
    }
    if (parameterCount >= _kParamsHalfBillion) {
      final double b = parameterCount / _kParamsPerBillion;
      if (b >= 100.0) {
        return '${b.round()}B';
      }
      if (b >= 10.0) {
        return '${_trimTrailingDotZero(b.toStringAsFixed(1))}B';
      }
      return '${b.toStringAsFixed(1)}B';
    }
    if (parameterCount >= _kParamsPerMillion) {
      return '${(parameterCount / _kParamsPerMillion).round()}M';
    }
    return '$parameterCount';
  }

  /// Resolves a concise human-readable parameter count label from an optional
  /// numeric [parameterCount] or structurally from [text] (e.g. `120B`, `145B`, `8x7B`).
  static String? extractParameterCountLabel(
    String text, {
    int? parameterCount,
  }) {
    final String? fromCount = formatParameterCount(parameterCount);
    if (fromCount != null) return fromCount;

    final RegExpMatch? direct = _kParamTokenPattern.firstMatch(text);
    if (direct != null) {
      final String? mult = direct.group(1);
      final String rawVal = direct.group(2) ?? '';
      final String unit = (direct.group(3) ?? '').toUpperCase();
      if (rawVal.isNotEmpty && unit.isNotEmpty) {
        return mult != null ? '${mult}x$rawVal$unit' : '$rawVal$unit';
      }
    }
    final RegExpMatch? effective = _kEffectiveParamPattern.firstMatch(text);
    if (effective != null) {
      final String rawVal = effective.group(1) ?? '';
      final String unit = (effective.group(2) ?? '').toUpperCase();
      if (rawVal.isNotEmpty && unit.isNotEmpty) {
        return 'E$rawVal$unit';
      }
    }
    return null;
  }

  /// Extracts active MoE parameter label (`"A12B"`, `"A42.0B"`, `"A300M"`) from
  /// explicit `active_params:` tags or structural `A<N>B`/`A<N>M` tokens.
  static String? extractActiveMoeParams(String text, List<String> tags) {
    for (final String tag in tags) {
      if (tag.startsWith('active_params:')) {
        final String val = tag.substring('active_params:'.length).trim();
        if (val.isNotEmpty) return val;
      }
    }
    final RegExpMatch? m =
        _kActiveMoePattern.firstMatch('$text ${tags.join(" ")}');
    if (m != null) {
      final String value = m.group(1) ?? '';
      final String unit = (m.group(2) ?? '').toUpperCase();
      if (value.isNotEmpty && unit.isNotEmpty) {
        return 'A$value$unit';
      }
    }
    return null;
  }

  /// Extracts a structured quantization identifier token (`Q4_K_M`, `Q8_0`, `IQ4_XS`,
  /// `MXFP4_MOE`, `MXFP4`, `FP8_E4M3`, `BF16`, `FP16`) from [text], or `null`.
  static String? extractQuantizationToken(String text) {
    final RegExpMatch? match = _kQuantTokenPattern.firstMatch(text);
    final String? raw = match?.group(1)?.trim();
    if (raw == null || raw.isEmpty) return null;
    return raw.toUpperCase();
  }

  /// Extracts an integer tag value matching any prefix in [prefixes] (e.g. `context_len:`).
  static int? extractPrefixedIntTag(
    List<String> tags,
    List<String> prefixes, {
    int minValue = 1,
  }) {
    for (final String rawTag in tags) {
      final String trimmed = rawTag.trim();
      final String lower = trimmed.toLowerCase();
      for (final String prefix in prefixes) {
        if (lower.startsWith(prefix)) {
          final int? parsed = int.tryParse(
            trimmed.substring(prefix.length).trim(),
          );
          if (parsed != null && parsed >= minValue) {
            return parsed;
          }
        }
      }
    }
    return null;
  }

  /// Extracts a structured `context_len:` tag value when valid (`>= 256`).
  static int? extractContextLengthTag(List<String> tags) =>
      extractPrefixedIntTag(
        tags,
        const <String>['context_len:', 'context_length:', 'max_context:'],
        minValue: ModelsBackendConstants.minStructuredContextTokens,
      );

  /// Returns `true` when structural signals indicate a Mixture-of-Experts checkpoint.
  static bool hasMoeStructure({
    required String text,
    List<String> tags = const <String>[],
    String? architecture,
    CheckpointFormatKind format = CheckpointFormatKind.unknown,
  }) {
    if (format == CheckpointFormatKind.strataPack) {
      return true;
    }
    if (extractActiveMoeParams(text, tags) != null) {
      return true;
    }
    if (_kExplicitMoeMixturePattern.hasMatch(text)) {
      return true;
    }
    if (architecture != null && architecture.toLowerCase().contains('moe')) {
      return true;
    }
    for (final String rawTag in tags) {
      final String lower = rawTag.trim().toLowerCase();
      if (lower == 'moe' ||
          lower == 'mixture-of-experts' ||
          lower == 'strata' ||
          lower.contains('_moe') ||
          lower.endsWith('-moe')) {
        return true;
      }
    }
    return RegExp(
      r'(?:^|[/\-_\s.(])(moe|mixture[-_\s]of[-_\s]experts)(?=$|[/\-_\s.),])',
      caseSensitive: false,
    ).hasMatch(text);
  }

  static String _trimTrailingDotZero(String formatted) =>
      formatted.endsWith('.0')
          ? formatted.substring(0, formatted.length - 2)
          : formatted;
}
