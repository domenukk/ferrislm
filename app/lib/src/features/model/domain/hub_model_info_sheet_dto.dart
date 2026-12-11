import '../../../core/widgets/model_fit_face_badge.dart';
import '../../../rust/api/catalogue.dart' show ModelFitVerdict, ModelFitnessDto;
import '../../../rust/api/dto.dart';
import 'checkpoint_format_kind.dart';

/// Descriptor for a single repository shard or metadata file in the Model Info Sheet (`crates/flm-ffi/src/api/model/hub.rs`, `L165.F.1`).
class HubModelShardFileDto {
  final String path;
  final int sizeBytes;
  final String kind;

  const HubModelShardFileDto({
    required this.path,
    required this.sizeBytes,
    required this.kind,
  });

  @override
  int get hashCode => path.hashCode ^ sizeBytes.hashCode ^ kind.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is HubModelShardFileDto &&
          runtimeType == other.runtimeType &&
          path == other.path &&
          sizeBytes == other.sizeBytes &&
          kind == other.kind;
}

/// Detailed model metadata for the interactive Model Info Sheet (`crates/flm-ffi/src/api/model/hub.rs`, `L165.F.1`).
class HubModelInfoSheetDto {
  final String repoId;
  final String modelName;
  final String author;
  final String architectureFamily;
  final int? parameterCount;
  final String formattedParams;
  final String quantizationScheme;
  final int? contextLengthTokens;
  final int estimatedDiskBytes;
  final int estimatedRamBytes;
  final String deviceFitBadge;
  final String compatibilityBadge;
  final CheckpointFormatKind checkpointFormat;
  final int downloads;
  final int likes;
  final double trendingScore;
  final bool isPinnedOfficial;
  final List<String> capabilityBadges;
  final List<HubModelShardFileDto> shardFiles;
  final ModelFitnessDto fitness;

  const HubModelInfoSheetDto({
    required this.repoId,
    required this.modelName,
    required this.author,
    required this.architectureFamily,
    this.parameterCount,
    required this.formattedParams,
    required this.quantizationScheme,
    required this.contextLengthTokens,
    required this.estimatedDiskBytes,
    required this.estimatedRamBytes,
    required this.deviceFitBadge,
    required this.compatibilityBadge,
    this.checkpointFormat = CheckpointFormatKind.unknown,
    required this.downloads,
    required this.likes,
    required this.trendingScore,
    required this.isPinnedOfficial,
    required this.capabilityBadges,
    required this.shardFiles,
    required this.fitness,
  });
}

const String _kSupportedBadgePrefix = 'Supported (';
const String _kDefaultArchitectureFamily = 'transformer';
const String _kQuant4BitLabel = '4-bit Affine (group_size=64)';
const String _kQuant8BitLabel = '8-bit Affine (group_size=64)';
const String _kQuantFp8Label = 'FP8 E4M3';
const int _kFastParamCountUpperBound = 2500000000;
const int _kFastDiskBytesUpperBound = 2000000000;
const int _kDefaultDeviceBudgetMib = 8192;
const int _kBytesPerMib = 1024 * 1024;
const int _kComfortableBudgetNumerator = 3;
const int _kComfortableBudgetDenominator = 5;
const String _kFitBadgeComfortable = 'Fits comfortably';
const String _kFitBadgeTight = 'Tight fit';
const String _kFitBadgeExceedsRam = 'Exceeds RAM';
const int _kMinPlannedContextLen = 256;
const double _kEstimatedRamOverheadFactor = 1.18;

const List<String> _kStructuredArchTagPrefixes = <String>[
  'model_type:',
  'architecture:',
  'arch:',
];

const Set<String> _kVisionPipelineTags = <String>{
  'image-text-to-text',
  'video-text-to-text',
  'visual-question-answering',
  'any-to-any',
};

const Set<String> _kVisionCapabilityTags = <String>{
  'vision',
  'vl',
  'vlm',
  'multimodal',
  'image-text-to-text',
  'video-text-to-text',
  'any-to-any',
};

const Set<String> _kThinkingCapabilityTags = <String>{
  'thinking',
  'reasoning',
  'chain-of-thought',
};

const Set<String> _kToolsCapabilityTags = <String>{
  'tools',
  'tool',
  'tool-use',
  'function-calling',
  'agent',
};

const Set<String> _kCodeCapabilityTags = <String>{
  'code',
  'coding',
  'code-generation',
};

const Set<String> _kMoeCapabilityTags = <String>{
  'moe',
  'mixture-of-experts',
};

const Set<String> _kFastCapabilityTags = <String>{
  'fast',
  'compact',
};

const Set<String> _kAudioPipelineTags = <String>{
  'audio-text-to-text',
  'automatic-speech-recognition',
  'any-to-any',
};

const Set<String> _kAudioCapabilityTags = <String>{
  'audio',
  'speech',
  'omni',
  'any-to-any',
};

String _resolveArchitectureFamily(HubModelSummaryDto summary) {
  final String badge = summary.compatibilityBadge.trim();
  if (badge.startsWith(_kSupportedBadgePrefix) && badge.endsWith(')')) {
    final String inner =
        badge.substring(_kSupportedBadgePrefix.length, badge.length - 1);
    final int comma = inner.indexOf(',');
    final String arch = (comma >= 0 ? inner.substring(0, comma) : inner).trim();
    if (arch.isNotEmpty) {
      return arch;
    }
  }
  for (final String rawTag in summary.tags) {
    final String trimmed = rawTag.trim();
    final String lowerTag = trimmed.toLowerCase();
    for (final String prefix in _kStructuredArchTagPrefixes) {
      if (lowerTag.startsWith(prefix)) {
        final String value = trimmed.substring(prefix.length).trim();
        if (value.isNotEmpty) {
          return value;
        }
      }
    }
  }
  final RegExpMatch? detailMatch = RegExp(
    r'\b(?:model_type|architecture|arch)\s*[:=]\s*([a-zA-Z0-9_.-]+)',
    caseSensitive: false,
  ).firstMatch(summary.compatibilityDetail);
  final String? detailArch = detailMatch?.group(1)?.trim();
  if (detailArch != null && detailArch.isNotEmpty) {
    return detailArch;
  }
  return _kDefaultArchitectureFamily;
}

String _resolveQuantizationScheme(
  HubModelSummaryDto summary,
  CheckpointFormatKind format,
) {
  final String? hint = summary.quantizationHint?.trim();
  if (hint != null && hint.isNotEmpty) {
    final String lowerHint = hint.toLowerCase();
    if (lowerHint == '4-bit' || lowerHint == '4bit') {
      return _kQuant4BitLabel;
    }
    if (lowerHint == '8-bit' || lowerHint == '8bit') {
      return _kQuant8BitLabel;
    }
    return hint;
  }
  final String metadataCorpus =
      '${summary.compatibilityBadge} ${summary.compatibilityDetail} ${summary.tags.join(" ")}';
  final String? explicitToken =
      StructuralModelMetadataParser.extractQuantizationToken(metadataCorpus);
  if (explicitToken != null) {
    return explicitToken == 'FP8' || explicitToken == 'FP8_E4M3'
        ? _kQuantFp8Label
        : explicitToken;
  }
  final String lower = metadataCorpus.toLowerCase();
  if (lower.contains('4-bit') || lower.contains('4bit')) {
    return _kQuant4BitLabel;
  }
  if (lower.contains('8-bit') || lower.contains('8bit')) {
    return _kQuant8BitLabel;
  }
  if (lower.contains('fp8')) return _kQuantFp8Label;
  return format.defaultQuantizationLabel;
}

List<String> _deriveCapabilityBadges(
  HubModelSummaryDto summary,
  int diskBytes,
  String architectureFamily,
) {
  final Set<String> normalizedTags = summary.tags
      .map((String tag) => tag.trim().toLowerCase())
      .where((String tag) => tag.isNotEmpty)
      .toSet();
  final String pipeline = (summary.pipelineTag ?? '').trim().toLowerCase();
  final String lowerArch = architectureFamily.trim().toLowerCase();
  final bool hasActiveParamsTag = normalizedTags.any(
    (String tag) => tag.startsWith('active_params:'),
  );
  bool hasTag(Set<String> candidates) =>
      candidates.any(normalizedTags.contains);

  final List<String> badges = <String>[];
  if (summary.supportsVision ||
      summary.supportsVideo ||
      _kVisionPipelineTags.contains(pipeline) ||
      hasTag(_kVisionCapabilityTags)) {
    badges.add('vision');
  }
  if (summary.supportsThinking || hasTag(_kThinkingCapabilityTags)) {
    badges.add('thinking');
  }
  if (summary.supportsTools || hasTag(_kToolsCapabilityTags)) {
    badges.add('tools');
  }
  if (hasTag(_kCodeCapabilityTags)) {
    badges.add('code');
  }
  if (hasTag(_kMoeCapabilityTags) ||
      hasActiveParamsTag ||
      lowerArch.contains('moe')) {
    badges.add('moe');
  }
  final int? params = summary.parameterCount;
  if ((params != null && params > 0 && params <= _kFastParamCountUpperBound) ||
      (diskBytes > 0 && diskBytes <= _kFastDiskBytesUpperBound) ||
      hasTag(_kFastCapabilityTags)) {
    badges.add('fast');
  }
  if (summary.supportsAudio ||
      _kAudioPipelineTags.contains(pipeline) ||
      hasTag(_kAudioCapabilityTags)) {
    badges.add('audio');
  }
  return badges;
}

/// Computes the rich [HubModelInfoSheetDto] from a [HubModelSummaryDto] (`L165.F.1`).
HubModelInfoSheetDto getHubModelInfoSheet({
  required HubModelSummaryDto summary,
  int deviceBudgetMb = _kDefaultDeviceBudgetMib,
  List<HubModelShardFileDto> repoFiles = const <HubModelShardFileDto>[],
}) {
  final CheckpointFormatKind format = CheckpointFormatKind.detect(
    repoId: summary.repoId,
    compatibilityText:
        '${summary.compatibilityBadge} ${summary.compatibilityDetail}',
    quantHint: summary.quantizationHint,
    tags: summary.tags,
    filePaths: repoFiles.map((HubModelShardFileDto f) => f.path),
  );
  final int weightBytesFromShards = repoFiles
      .where(
        (HubModelShardFileDto f) =>
            f.kind == 'weights' || f.kind == 'vision_projector',
      )
      .fold<int>(0, (int sum, HubModelShardFileDto f) => sum + f.sizeBytes);
  final int diskBytes = summary.estimatedDiskBytes?.toInt() ??
      (weightBytesFromShards > 0
          ? weightBytesFromShards
          : summary.fitness.residentWeightBytes.toInt());
  final int plannedRam = summary.fitness.totalPlannedBytes.toInt();
  final int residentBytes = summary.fitness.residentWeightBytes.toInt();
  final int? taggedResidentBytes =
      StructuralModelMetadataParser.extractPrefixedIntTag(
    summary.tags,
    const <String>['resident_min_bytes:', 'resident_ram_bytes:'],
  );
  final int estimatedRamBytes;
  if (plannedRam > 0) {
    estimatedRamBytes = plannedRam > residentBytes ? plannedRam : residentBytes;
  } else if (residentBytes > 0) {
    estimatedRamBytes = residentBytes;
  } else if (taggedResidentBytes != null && taggedResidentBytes > 0) {
    estimatedRamBytes = taggedResidentBytes;
  } else if (format.isStreamedByDefault) {
    estimatedRamBytes = 0;
  } else if (diskBytes > 0) {
    estimatedRamBytes = (diskBytes * _kEstimatedRamOverheadFactor).round();
  } else {
    estimatedRamBytes = 0;
  }
  final int plannedCtx = summary.fitness.plannedContextLen.toInt();
  final int? contextLengthTokens = plannedCtx >= _kMinPlannedContextLen
      ? plannedCtx
      : StructuralModelMetadataParser.extractContextLengthTag(summary.tags);
  final String architectureFamily = _resolveArchitectureFamily(summary);
  final int effectiveBudgetMb =
      deviceBudgetMb > 0 ? deviceBudgetMb : _kDefaultDeviceBudgetMib;
  final int budgetBytes = effectiveBudgetMb * _kBytesPerMib;
  final int existingBudgetBytes = summary.fitness.availableBudgetBytes.toInt();
  final bool hasAuthoritativeFitness = existingBudgetBytes > 0 &&
      summary.fitness.totalPlannedBytes > BigInt.zero;
  final int activeBudgetBytes =
      hasAuthoritativeFitness ? existingBudgetBytes : budgetBytes;
  final ModelFitVerdict derivedVerdict = hasAuthoritativeFitness
      ? summary.fitness.verdict
      : (estimatedRamBytes <= 0 ||
              estimatedRamBytes * _kComfortableBudgetDenominator <=
                  activeBudgetBytes * _kComfortableBudgetNumerator
          ? ModelFitVerdict.fit
          : (estimatedRamBytes <= activeBudgetBytes
              ? ModelFitVerdict.tight
              : ModelFitVerdict.oom));
  final int shortfallBytes = estimatedRamBytes > activeBudgetBytes
      ? estimatedRamBytes - activeBudgetBytes
      : 0;
  final String derivedBadge = switch (derivedVerdict) {
    ModelFitVerdict.oom => _kFitBadgeExceedsRam,
    ModelFitVerdict.tight => _kFitBadgeTight,
    ModelFitVerdict.fit => _kFitBadgeComfortable,
  };
  final String fitBadge = ModelFitSummaryKind.sanitizeDeviceFitBadge(
    summary.deviceFitBadge.trim().isNotEmpty
        ? summary.deviceFitBadge.trim()
        : (summary.fitness.badgeLabel.trim().isNotEmpty
            ? summary.fitness.badgeLabel.trim()
            : derivedBadge),
  );
  final ModelFitnessDto effectiveFitness = hasAuthoritativeFitness
      ? summary.fitness
      : ModelFitnessDto(
          modelId: summary.fitness.modelId.isNotEmpty
              ? summary.fitness.modelId
              : summary.repoId,
          verdict: derivedVerdict,
          badgeLabel: fitBadge,
          plannedContextLen: BigInt.from(contextLengthTokens ?? 0),
          plannedPrefillChunk: summary.fitness.plannedPrefillChunk,
          residentWeightBytes: BigInt.from(
            residentBytes > 0
                ? residentBytes
                : (taggedResidentBytes ??
                    (format.isStreamedByDefault ? 0 : diskBytes)),
          ),
          kvCacheBytes: summary.fitness.kvCacheBytes,
          totalPlannedBytes: BigInt.from(estimatedRamBytes),
          availableBudgetBytes: BigInt.from(activeBudgetBytes),
          shortfallBytes: BigInt.from(shortfallBytes),
          recommendationRank: summary.fitness.recommendationRank,
        );
  final String compatBadge = summary.compatibilityBadge.trim().isNotEmpty
      ? summary.compatibilityBadge.trim()
      : (summary.compatibilityDetail.trim().isNotEmpty
          ? summary.compatibilityDetail.trim()
          : format.defaultCompatibilityLabel);
  final String rawFormattedParams = summary.formattedParams.trim();
  final String resolvedFormattedParams = rawFormattedParams.isNotEmpty &&
          rawFormattedParams.toLowerCase() != 'unknown'
      ? rawFormattedParams
      : (StructuralModelMetadataParser.extractParameterCountLabel(
            '${summary.repoId} ${summary.modelName}',
            parameterCount: summary.parameterCount,
          ) ??
          'Unknown');

  return HubModelInfoSheetDto(
    repoId: summary.repoId,
    modelName: summary.modelName,
    author: summary.author.trim().isNotEmpty
        ? summary.author.trim()
        : summary.repoId.split('/').first,
    architectureFamily: architectureFamily,
    parameterCount: summary.parameterCount,
    formattedParams: resolvedFormattedParams,
    quantizationScheme: _resolveQuantizationScheme(summary, format),
    contextLengthTokens: contextLengthTokens,
    estimatedDiskBytes: diskBytes,
    estimatedRamBytes: estimatedRamBytes,
    deviceFitBadge: fitBadge,
    compatibilityBadge: compatBadge,
    checkpointFormat: format,
    downloads: summary.downloads.toInt(),
    likes: summary.likes.toInt(),
    trendingScore: summary.trendingScore,
    isPinnedOfficial: summary.isPinnedOfficial,
    capabilityBadges: _deriveCapabilityBadges(
      summary,
      diskBytes,
      architectureFamily,
    ),
    shardFiles: List<HubModelShardFileDto>.unmodifiable(repoFiles),
    fitness: effectiveFitness,
  );
}
