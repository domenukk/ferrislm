import 'package:flutter/foundation.dart';

import '../../../core/services/worker_protocol_generated/verdict.dart';
import '../../../core/widgets/model_fit_face_badge.dart';
import '../../../rust/api/catalogue.dart'
    show ModelFitVerdict, resolveModelContextWindowSync;
import '../../../rust/api/dto.dart';
import '../models/model_fitness_dto.dart' as catalogue_fitness;
import '../models/model_item.dart';
import '../presentation/hub_explorer_panel.dart' show HubModelCapabilityBadge;
import '../providers/hf_browser_download_notifier.dart' show HfHubModelEntry;
import 'checkpoint_format_kind.dart';
import 'hub_model_info_sheet_dto.dart' as frb_model;

export 'checkpoint_format_kind.dart';

/// Descriptor for a single shard or repository metadata file in `ModelInfoSheet` (`L165.F.1`).
@immutable
class ModelShardFileDescriptor {
  final String path;
  final int sizeBytes;
  final String kind;

  const ModelShardFileDescriptor({
    required this.path,
    required this.sizeBytes,
    required this.kind,
  });
}

/// Rich model metadata computed for display inside `ModelInfoSheet` (`L165.F.1`).
@immutable
class ModelDetailedInfoData {
  static const double _kDenseRamOverheadFactor = 1.18;
  static const String _kDefaultArchitectureFamily = 'transformer';
  static const String _kSupportedBadgePrefix = 'Supported (';
  static const String _kQuant4BitLabel = '4-bit Affine (group_size=64)';
  static const String _kQuant8BitLabel = '8-bit Affine (group_size=64)';
  static const String _kQuantFp8Label = 'FP8 E4M3';
  static const List<String> _kStructuredArchTagPrefixes = <String>[
    'model_type:',
    'architecture:',
    'arch:',
  ];
  static const Set<String> _kGenericLocalProviderLabels = <String>{
    'local',
    'flm-engine',
  };

  final String repoId;
  final String modelName;
  final String author;
  final String architectureFamily;
  final String parameterCountLabel;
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
  final int? numHiddenLayers;
  final String? activeParamsLabel;
  final String? tensorDtypesLabel;
  final String? licenseLabel;
  final String? modelTypeTag;
  final String? updatedAgeLabel;
  final List<HubModelCapabilityBadge> capabilityBadges;
  final List<ModelShardFileDescriptor> shardFiles;

  const ModelDetailedInfoData({
    required this.repoId,
    required this.modelName,
    required this.author,
    required this.architectureFamily,
    required this.parameterCountLabel,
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
    this.numHiddenLayers,
    this.activeParamsLabel,
    this.tensorDtypesLabel,
    this.licenseLabel,
    this.modelTypeTag,
    this.updatedAgeLabel,
  });

  /// Sanitizes legacy internal architecture jargon (`Class R`, `Class S`, `SlotPool`)
  /// out of a device-fit badge string.
  static String sanitizeDeviceFitBadge(String raw) =>
      ModelFitSummaryKind.sanitizeDeviceFitBadge(raw);

  /// Extracts active MoE parameter label (e.g. `"A42B"`, `"A12B"`, `"A3B"`, `"A1B"`) from `repoId` or `tags`.
  static String? extractActiveMoeParams(String repoId, List<String> tags) =>
      StructuralModelMetadataParser.extractActiveMoeParams(repoId, tags);

  /// Extracts multi-dtype breakdown (e.g. `"BF16 · F32 · F8_E4M3 · I8"`) from `tags`.
  static String? extractTensorDtypes(List<String> tags) {
    for (final String tag in tags) {
      if (tag.startsWith('safetensors_dtypes:')) {
        final String val = tag.substring('safetensors_dtypes:'.length).trim();
        if (val.isNotEmpty) return val;
      }
    }
    final List<String> inferred = <String>[];
    for (final String raw in tags) {
      final String lower = raw.trim().toLowerCase();
      final String? dt = switch (lower) {
        'bf16' || 'bfloat16' => 'BF16',
        'fp16' || 'f16' || 'float16' => 'F16',
        'f32' || 'fp32' => 'F32',
        'fp8' || 'f8_e4m3' => 'F8_E4M3',
        '8-bit' || '8bit' || 'int8' || 'i8' => 'I8',
        '4-bit' || '4bit' || 'int4' || 'u4' => 'U4',
        _ => null,
      };
      if (dt != null && !inferred.contains(dt)) {
        inferred.add(dt);
      }
    }
    return inferred.isEmpty ? null : inferred.join(' · ');
  }

  /// Extracts SPDX license label (e.g. `"MIT"`, `"Apache-2.0"`) from `tags`.
  static String? extractLicense(List<String> tags) {
    for (final String tag in tags) {
      if (tag.toLowerCase().startsWith('license:')) {
        final String raw = tag.substring('license:'.length).trim();
        if (raw.isNotEmpty) {
          return raw.length <= 4 ? raw.toUpperCase() : raw;
        }
      }
    }
    return null;
  }

  /// Extracts `config.model_type` architecture tag (e.g. `"deepseek_v41"`) from `tags`.
  static String? extractModelTypeTag(List<String> tags) {
    for (final String tag in tags) {
      if (tag.startsWith('model_type:')) {
        final String val = tag.substring('model_type:'.length).trim();
        if (val.isNotEmpty) return val;
      }
    }
    return null;
  }

  /// Formats an ISO-8601 date or `updated:` tag into a relative age label (`"Updated 6d ago"`).
  static String? extractUpdatedAgeLabel(
    String? lastModified,
    String? createdAt,
    List<String> tags,
  ) {
    for (final String tag in tags) {
      if (tag.startsWith('updated:')) {
        final String val = tag.substring('updated:'.length).trim();
        if (val.isNotEmpty) return val;
      }
    }
    final String? rawTs =
        (lastModified != null && lastModified.trim().isNotEmpty)
            ? lastModified.trim()
            : (createdAt != null && createdAt.trim().isNotEmpty
                ? createdAt.trim()
                : null);
    if (rawTs == null) return null;
    final DateTime? parsed = DateTime.tryParse(rawTs);
    if (parsed == null) return null;
    final int days = DateTime.now().toUtc().difference(parsed.toUtc()).inDays;
    if (days <= 0) return 'Updated today';
    if (days < 30) return 'Updated ${days}d ago';
    if (days < 365) return 'Updated ${(days / 30).floor().clamp(1, 11)}mo ago';
    return 'Updated ${(days / 365).floor().clamp(1, 99)}y ago';
  }

  static List<ModelShardFileDescriptor> _buildShards(
    List<frb_model.HubModelShardFileDto> repoFiles,
  ) {
    if (repoFiles.isEmpty) {
      return const <ModelShardFileDescriptor>[];
    }
    return repoFiles
        .map(
          (frb_model.HubModelShardFileDto entry) => ModelShardFileDescriptor(
            path: entry.path,
            sizeBytes: entry.sizeBytes,
            kind: entry.kind,
          ),
        )
        .toList(growable: false);
  }

  static String _resolveArchitecture({
    String? explicitArch,
    String? compatibilityText,
    List<String> tags = const <String>[],
  }) {
    final String trimmedExplicit = (explicitArch ?? '').trim();
    if (trimmedExplicit.isNotEmpty &&
        trimmedExplicit != 'mock' &&
        trimmedExplicit != _kDefaultArchitectureFamily) {
      return trimmedExplicit;
    }
    final String compat = (compatibilityText ?? '').trim();
    if (compat.startsWith(_kSupportedBadgePrefix)) {
      final int closeParen = compat.indexOf(')');
      if (closeParen > _kSupportedBadgePrefix.length) {
        final String inner =
            compat.substring(_kSupportedBadgePrefix.length, closeParen);
        final int comma = inner.indexOf(',');
        final String arch =
            (comma >= 0 ? inner.substring(0, comma) : inner).trim();
        if (arch.isNotEmpty && !arch.contains(' ')) {
          return arch;
        }
      }
    }
    for (final String rawTag in tags) {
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
    ).firstMatch(compat);
    final String? detailArch = detailMatch?.group(1)?.trim();
    if (detailArch != null && detailArch.isNotEmpty) {
      return detailArch;
    }
    return trimmedExplicit.isNotEmpty && trimmedExplicit != 'mock'
        ? trimmedExplicit
        : _kDefaultArchitectureFamily;
  }

  static String _resolveQuantization({
    required CheckpointFormatKind format,
    String? quantHint,
    String? metadataText,
    List<String> tags = const <String>[],
  }) {
    final String trimmedHint = (quantHint ?? '').trim();
    if (trimmedHint.isNotEmpty) {
      final String lowerHint = trimmedHint.toLowerCase();
      if (lowerHint == '4-bit' || lowerHint == '4bit') {
        return _kQuant4BitLabel;
      }
      if (lowerHint == '8-bit' || lowerHint == '8bit') {
        return _kQuant8BitLabel;
      }
      return trimmedHint;
    }
    final String corpus = '${metadataText ?? ""} ${tags.join(" ")}';
    final String? token =
        StructuralModelMetadataParser.extractQuantizationToken(corpus);
    if (token != null) {
      return token == 'FP8' || token == 'FP8_E4M3' ? _kQuantFp8Label : token;
    }
    final String lower = corpus.toLowerCase();
    if (lower.contains('4-bit') || lower.contains('4bit')) {
      return _kQuant4BitLabel;
    }
    if (lower.contains('8-bit') || lower.contains('8bit')) {
      return _kQuant8BitLabel;
    }
    if (lower.contains('fp8')) return _kQuantFp8Label;
    return format.defaultQuantizationLabel;
  }

  static int _resolveEstimatedRamBytes({
    required CheckpointFormatKind format,
    required int diskBytes,
    int? totalPlannedBytes,
    int? residentMinBytes,
    bool isStreamed = false,
  }) {
    if (totalPlannedBytes != null && totalPlannedBytes > 0) {
      if (residentMinBytes != null && residentMinBytes > totalPlannedBytes) {
        return residentMinBytes;
      }
      return totalPlannedBytes;
    }
    if (residentMinBytes != null && residentMinBytes > 0) {
      return residentMinBytes;
    }
    if (format.isStreamedByDefault || isStreamed) {
      return 0;
    }
    if (diskBytes > 0) {
      return (diskBytes * _kDenseRamOverheadFactor).round();
    }
    return 0;
  }

  static List<HubModelCapabilityBadge> _mapCapabilitySlugs(
    List<String> slugs,
    List<HubModelCapabilityBadge> fallbackBadges,
  ) {
    if (slugs.isEmpty) return fallbackBadges;
    final List<HubModelCapabilityBadge> mapped = <HubModelCapabilityBadge>[];
    for (final HubModelCapabilityBadge candidate
        in HubModelCapabilityBadge.values) {
      if (slugs.contains(candidate.slug) ||
          fallbackBadges.contains(candidate)) {
        mapped.add(candidate);
      }
    }
    return mapped;
  }

  /// Builds [ModelDetailedInfoData] for a Hugging Face Hub [HubModelSummaryDto] consuming [`frb_model.HubModelInfoSheetDto`] (`L165.F.1`).
  factory ModelDetailedInfoData.fromHubModel(
    HubModelSummaryDto item, {
    ModelItem? localItem,
    frb_model.HubModelInfoSheetDto? infoSheet,
    List<frb_model.HubModelShardFileDto> repoFiles =
        const <frb_model.HubModelShardFileDto>[],
  }) {
    final frb_model.HubModelInfoSheetDto sheet = infoSheet ??
        frb_model.getHubModelInfoSheet(
          summary: item,
          repoFiles: repoFiles,
        );
    final CheckpointFormatKind format = sheet.checkpointFormat !=
            CheckpointFormatKind.unknown
        ? sheet.checkpointFormat
        : CheckpointFormatKind.detect(
            repoId: item.repoId,
            localPath: localItem?.localPath,
            compatibilityText:
                '${sheet.compatibilityBadge} ${item.compatibilityDetail}',
            quantHint: localItem?.quantizationLabel ?? item.quantizationHint,
            tags: item.tags,
            filePaths: sheet.shardFiles
                .map((frb_model.HubModelShardFileDto f) => f.path),
          );
    final List<HubModelCapabilityBadge> fallbackBadges =
        HubModelCapabilityBadge.resolveForHubModel(item, localItem: localItem);
    final List<HubModelCapabilityBadge> badges =
        _mapCapabilitySlugs(sheet.capabilityBadges, fallbackBadges);
    final int diskBytes = sheet.estimatedDiskBytes > 0
        ? sheet.estimatedDiskBytes
        : (localItem?.sizeBytes ?? 0);
    final int plannedBytes = item.fitness.totalPlannedBytes.toInt();
    final int dtoResidentBytes = item.fitness.residentWeightBytes.toInt();
    final int? probedResidentBytes =
        dtoResidentBytes > 0 ? dtoResidentBytes : localItem?.residentMinBytes;
    final int estRam = sheet.estimatedRamBytes > 0
        ? sheet.estimatedRamBytes
        : _resolveEstimatedRamBytes(
            format: format,
            diskBytes: diskBytes,
            totalPlannedBytes: plannedBytes > 0 ? plannedBytes : null,
            residentMinBytes: probedResidentBytes,
            isStreamed: item.deviceFitBadge.toLowerCase().contains('streamed'),
          );
    final String rawFitBadge = sheet.deviceFitBadge.trim().isNotEmpty
        ? sheet.deviceFitBadge.trim()
        : (item.fitness.verdict == ModelFitVerdict.oom
            ? 'Exceeds RAM'
            : (item.fitness.verdict == ModelFitVerdict.tight
                ? 'Tight fit'
                : 'Fits comfortably'));
    final String fitBadge = sanitizeDeviceFitBadge(rawFitBadge);
    final String compatBadge = sheet.compatibilityBadge.trim().isNotEmpty
        ? sheet.compatibilityBadge.trim()
        : format.defaultCompatibilityLabel;
    final String resolvedParams = sheet.formattedParams.trim().isNotEmpty &&
            sheet.formattedParams.trim().toLowerCase() != 'unknown'
        ? sheet.formattedParams.trim()
        : (localItem?.sizeTag.trim().isNotEmpty == true
            ? localItem!.sizeTag.trim()
            : (StructuralModelMetadataParser.extractParameterCountLabel(
                  '${sheet.repoId} ${sheet.modelName}',
                  parameterCount: item.parameterCount,
                ) ??
                'Unknown'));
    final int? resolvedContext =
        (sheet.contextLengthTokens != null && sheet.contextLengthTokens! > 0)
            ? sheet.contextLengthTokens
            : (localItem?.contextLengthTokens != null &&
                    localItem!.contextLengthTokens! > 0
                ? localItem.contextLengthTokens
                : null);

    return ModelDetailedInfoData(
      repoId: sheet.repoId,
      modelName: sheet.modelName,
      author: sheet.author,
      architectureFamily: _resolveArchitecture(
        explicitArch: localItem?.architecture ?? sheet.architectureFamily,
        compatibilityText: '$compatBadge ${item.compatibilityDetail}',
        tags: item.tags,
      ),
      parameterCountLabel: resolvedParams,
      quantizationScheme: localItem?.quantizationLabel != null
          ? _resolveQuantization(
              format: format,
              quantHint: localItem!.quantizationLabel,
              metadataText: '${item.repoId} ${item.compatibilityDetail}',
              tags: item.tags,
            )
          : sheet.quantizationScheme,
      contextLengthTokens: resolvedContext,
      estimatedDiskBytes: diskBytes,
      estimatedRamBytes: estRam,
      deviceFitBadge: fitBadge,
      compatibilityBadge: compatBadge,
      checkpointFormat: format,
      downloads: sheet.downloads,
      likes: sheet.likes,
      trendingScore: sheet.trendingScore,
      isPinnedOfficial: sheet.isPinnedOfficial,
      numHiddenLayers: localItem?.numHiddenLayers,
      activeParamsLabel: extractActiveMoeParams(item.repoId, item.tags),
      tensorDtypesLabel: extractTensorDtypes(item.tags),
      licenseLabel: extractLicense(item.tags),
      modelTypeTag: extractModelTypeTag(item.tags),
      updatedAgeLabel: extractUpdatedAgeLabel(
        item.lastModified,
        item.createdAt,
        item.tags,
      ),
      capabilityBadges: badges,
      shardFiles: _buildShards(sheet.shardFiles),
    );
  }

  /// Builds [ModelDetailedInfoData] for a Catalogue [ModelItem] (`L165.F.1`).
  factory ModelDetailedInfoData.fromCatalogueModel(
    ModelItem model, {
    BrowserModelVerdict? verdict,
    catalogue_fitness.ModelFitnessDto? fitness,
    List<frb_model.HubModelShardFileDto> repoFiles =
        const <frb_model.HubModelShardFileDto>[],
  }) {
    final List<HubModelCapabilityBadge> badges =
        HubModelCapabilityBadge.resolveForCatalogueModel(model);
    final String repoId =
        (model.hubRepo != null && model.hubRepo!.trim().isNotEmpty)
            ? model.hubRepo!.trim()
            : model.id;
    final CheckpointFormatKind format =
        model.isCloudApiModel || model.isOsSystemModel
            ? CheckpointFormatKind.unknown
            : CheckpointFormatKind.detect(
                repoId: '$repoId ${model.name}',
                localPath: model.localPath ?? model.id,
                compatibilityText: model.description,
                quantHint: model.quantizationLabel,
                filePaths:
                    repoFiles.map((frb_model.HubModelShardFileDto f) => f.path),
              );
    final String author = repoId.contains('/') && !repoId.startsWith('/')
        ? repoId.split('/').first
        : model.providerLabel;
    final int diskBytes = model.sizeBytes;
    final int? fitnessPlanned = fitness != null && fitness.totalPlannedBytes > 0
        ? fitness.totalPlannedBytes
        : null;
    final int? fitnessResident =
        fitness != null && fitness.residentWeightBytes > 0
            ? fitness.residentWeightBytes
            : null;
    final int? probedResidentBytes =
        (model.residentMinBytes != null && model.residentMinBytes! > 0)
            ? model.residentMinBytes
            : fitnessResident;
    final bool isStreamed = format.isStreamedByDefault ||
        (fitness != null &&
            fitness.badgeLabel.toLowerCase().contains('streamed')) ||
        (probedResidentBytes != null &&
            diskBytes > 0 &&
            probedResidentBytes < diskBytes);
    final int estRam = model.isCloudApiModel || model.isOsSystemModel
        ? 0
        : _resolveEstimatedRamBytes(
            format: format,
            diskBytes: diskBytes,
            totalPlannedBytes: isStreamed &&
                    model.residentMinBytes != null &&
                    model.residentMinBytes! > 0 &&
                    fitnessPlanned != null &&
                    fitnessPlanned > diskBytes
                ? model.residentMinBytes
                : fitnessPlanned,
            residentMinBytes: probedResidentBytes,
            isStreamed: isStreamed,
          );
    final String fitBadge = sanitizeDeviceFitBadge(
      model.isCloudApiModel
          ? 'Cloud API (0 B Local RAM)'
          : model.isOsSystemModel
              ? 'Built-in (0 B App RAM)'
              : (verdict != null &&
                      verdict.showsDiagnostic &&
                      verdict.status !=
                          BrowserModelVerdictStatus.probePending &&
                      verdict.status !=
                          BrowserModelVerdictStatus.persistenceRefused
                  ? verdict.status.displayTitle
                  : (fitness != null && fitness.badgeLabel.trim().isNotEmpty
                      ? fitness.badgeLabel.trim()
                      : 'Fits in Device Memory')),
    );
    final int? resolvedContext =
        (model.contextLengthTokens != null && model.contextLengthTokens! > 0)
            ? model.contextLengthTokens
            : ((fitness != null && fitness.plannedContextLen > 0)
                ? fitness.plannedContextLen
                : resolveModelContextWindowSync(model.id));
    final String resolvedParams = model.sizeTag.trim().isNotEmpty
        ? model.sizeTag.trim()
        : (StructuralModelMetadataParser.extractParameterCountLabel(
              '${model.name} $repoId ${model.description}',
            ) ??
            format.label);
    final String trimmedProvider = model.providerLabel.trim();
    final String resolvedCompatBadge =
        (format != CheckpointFormatKind.unknown &&
                _kGenericLocalProviderLabels
                    .contains(trimmedProvider.toLowerCase()))
            ? format.label
            : trimmedProvider;

    return ModelDetailedInfoData(
      repoId: repoId,
      modelName: model.name,
      author: author,
      architectureFamily: _resolveArchitecture(
        explicitArch: model.architecture,
        compatibilityText: model.description,
      ),
      parameterCountLabel: resolvedParams,
      quantizationScheme: _resolveQuantization(
        format: format,
        quantHint: model.quantizationLabel,
        metadataText: '${model.name} $repoId ${model.description}',
      ),
      contextLengthTokens: resolvedContext,
      estimatedDiskBytes: diskBytes,
      estimatedRamBytes: estRam,
      deviceFitBadge: fitBadge,
      compatibilityBadge: resolvedCompatBadge,
      checkpointFormat: format,
      downloads: 0,
      likes: 0,
      trendingScore: 0.0,
      isPinnedOfficial: model.isPinnedOfficial,
      numHiddenLayers: model.numHiddenLayers,
      activeParamsLabel: StructuralModelMetadataParser.extractActiveMoeParams(
        '${model.name} $repoId ${model.description}',
        const <String>[],
      ),
      capabilityBadges: badges,
      shardFiles: model.isCloudApiModel || model.isOsSystemModel
          ? const <ModelShardFileDescriptor>[]
          : _buildShards(repoFiles),
    );
  }

  /// Parses compact context-length labels such as `"128K ctx"` or `"1M ctx"` into token counts.
  static int? parseContextLengthLabel(String? raw) {
    final String cleaned = (raw ?? '').trim().toLowerCase();
    if (cleaned.isEmpty) return null;
    final RegExpMatch? match =
        RegExp(r'(\d+(?:\.\d+)?)\s*([km])?').firstMatch(cleaned);
    if (match == null) return null;
    final double? base = double.tryParse(match.group(1) ?? '');
    if (base == null || base <= 0) return null;
    final String? suffix = match.group(2);
    return switch (suffix) {
      'm' => (base * 1024 * 1024).round(),
      'k' => (base * 1024).round(),
      _ => base.round(),
    };
  }

  /// Builds [ModelDetailedInfoData] for an interactive browser Hugging Face [HfHubModelEntry].
  factory ModelDetailedInfoData.fromBrowserHubEntry(HfHubModelEntry entry) {
    final CheckpointFormatKind format = CheckpointFormatKind.detect(
      repoId: entry.repoId,
      compatibilityText: '${entry.architecture ?? ""} ${entry.deviceFitBadge}',
      quantHint: entry.quantization,
    );
    final List<HubModelCapabilityBadge> badges = <HubModelCapabilityBadge>[
      if (entry.supportsVision || entry.supportsVideo)
        HubModelCapabilityBadge.visionMultimodal,
      if (entry.supportsAudio) HubModelCapabilityBadge.audio,
      if (entry.supportsThinking) HubModelCapabilityBadge.thinkingReasoning,
      if (entry.supportsTools) HubModelCapabilityBadge.toolCalling,
      if (entry.activeParams != null && entry.activeParams!.trim().isNotEmpty ||
          (entry.architecture?.toLowerCase().contains('moe') ?? false))
        HubModelCapabilityBadge.moe,
      if (entry.diskBytes > 0 && entry.diskBytes <= 2000000000)
        HubModelCapabilityBadge.fastCompact,
    ];
    final int? parsedContext =
        parseContextLengthLabel(entry.contextLengthLabel);
    final String compatBadge = entry.architecture?.trim().isNotEmpty == true
        ? entry.architecture!.trim()
        : format.defaultCompatibilityLabel;
    final int estRam = _resolveEstimatedRamBytes(
      format: format,
      diskBytes: entry.diskBytes,
      isStreamed: entry.deviceFitBadge.toLowerCase().contains('moe'),
    );

    return ModelDetailedInfoData(
      repoId: entry.repoId,
      modelName: entry.modelName,
      author: entry.author.isNotEmpty ? entry.author : 'Hugging Face',
      architectureFamily: _resolveArchitecture(
        explicitArch: entry.architecture,
        compatibilityText: entry.deviceFitBadge,
      ),
      parameterCountLabel: entry.formattedParams,
      quantizationScheme: _resolveQuantization(
        format: format,
        quantHint: entry.quantization,
        metadataText: '${entry.repoId} ${entry.deviceFitBadge}',
      ),
      contextLengthTokens: parsedContext,
      estimatedDiskBytes: entry.diskBytes,
      estimatedRamBytes: estRam,
      deviceFitBadge: sanitizeDeviceFitBadge(entry.deviceFitBadge),
      compatibilityBadge: compatBadge,
      checkpointFormat: format,
      downloads: entry.downloads,
      likes: entry.likes,
      trendingScore: entry.trendingScore,
      isPinnedOfficial: false,
      activeParamsLabel: entry.activeParams,
      licenseLabel: entry.license,
      updatedAgeLabel: entry.releaseAgeLabel.isNotEmpty
          ? 'Updated ${entry.releaseAgeLabel}'
          : null,
      capabilityBadges: badges,
      shardFiles: const <ModelShardFileDescriptor>[],
    );
  }
}
