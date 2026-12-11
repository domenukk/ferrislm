import '../../features/model/domain/checkpoint_format_kind.dart';
import '../../rust/api/dto.dart';
import 'webgpu_worker_catalogue_mapper.dart';

/// Resolved compatibility classification and human-readable detail for a Hub entry.
final class _HubCompatibilityResolution {
  final FlmCompatibilityKindDto kind;
  final String detail;

  const _HubCompatibilityResolution({
    required this.kind,
    required this.detail,
  });
}

/// Strongly-typed GGUF sibling file name and byte size pair.
final class _GgufSiblingFile {
  final String name;
  final int size;

  const _GgufSiblingFile({
    required this.name,
    required this.size,
  });
}

/// Strongly-typed parser, compatibility classifier, size estimator, and client-side
/// sorter for Hugging Face `/api/models` and `flm-serve` `/v1/flm/hub/search` payloads.
abstract final class HubSearchJsonParser {
  static const double _kBillionParamDivisor = 1e9;
  static const double _kMillionParamDivisor = 1e6;
  static const double _kPackedParamRatioThreshold = 0.75;
  static const int _kMinLimit = 1;
  static const int _kMaxLimit = 100;
  static const int _kUsedStorageEstimateMultiplier = 2;
  static const int _kQuantBytesDenom = 100;
  static const int _kQuant2BitBytesNum = 31;
  static const int _kQuant3BitBytesNum = 44;
  static const int _kQuant4BitBytesNum = 55;
  static const int _kQuant5BitBytesNum = 69;
  static const int _kQuant6BitBytesNum = 81;
  static const int _kQuant8BitBytesNum = 105;
  static const int _kFp16BytesPerParam = 2;

  static const String _kKeyRepoId = 'repo_id';
  static const String _kKeyId = 'id';
  static const String _kKeyAuthor = 'author';
  static const String _kKeyModelName = 'model_name';
  static const String _kKeyParameterCount = 'parameter_count';
  static const String _kKeySafetensors = 'safetensors';
  static const String _kKeySafetensorsTotal = 'total';
  static const String _kKeySafetensorsParameters = 'parameters';
  static const String _kKeyTags = 'tags';
  static const String _kKeyCompatibility = 'compatibility';
  static const String _kKeyCompatibilityDetail = 'compatibility_detail';
  static const String _kKeyCompatKind = 'kind';
  static const String _kKeyCompatReason = 'reason';
  static const String _kKeyCompatArch = 'arch';
  static const String _kKeyCompatBits = 'bits';
  static const String _kKeyDownloads = 'downloads';
  static const String _kKeyLikes = 'likes';
  static const String _kKeyTrendingScoreSnake = 'trending_score';
  static const String _kKeyTrendingScoreCamel = 'trendingScore';
  static const String _kKeyFormattedParams = 'formatted_params';
  static const String _kKeyEstimatedDiskBytes = 'estimated_disk_bytes';
  static const String _kKeyUsedStorage = 'usedStorage';
  static const String _kKeySiblings = 'siblings';
  static const String _kKeySiblingFilename = 'rfilename';
  static const String _kKeySiblingPath = 'path';
  static const String _kKeySiblingSize = 'size';
  static const String _kKeySiblingLfs = 'lfs';
  static const String _kKeyQuantizationHint = 'quantization_hint';
  static const String _kKeyPipelineTag = 'pipeline_tag';
  static const String _kKeyLibraryName = 'library_name';
  static const String _kKeyLastModifiedSnake = 'last_modified';
  static const String _kKeyLastModifiedCamel = 'lastModified';
  static const String _kKeyCreatedAtSnake = 'created_at';
  static const String _kKeyCreatedAtCamel = 'createdAt';
  static const String _kKeyIsPinnedOfficial = 'is_pinned_official';

  static const String _kCompatKindUnsupported = 'unsupported';
  static const String _kCompatKindSupported = 'supported';
  static const String _kCompatKindSupportedQuantized = 'supported_quantized';
  static const String _kCompatKindInspectRequired = 'inspect_required';

  static const String _kDefaultPipelineTag = 'text-generation';
  static const String _kUnknownParamsLabel = 'Unknown';
  static const String _kSlashSeparator = '/';
  static const String _kDefaultCompatArch = 'SafeTensors';
  static const String _kUnsupportedFallbackDetail = 'Unsupported';
  static const String _kInspectFallbackDetail = 'Inspect checkpoint format';
  static const int _kDefaultQuantBits = 4;

  static const String _kExtSafetensors = '.safetensors';
  static const String _kExtGguf = '.gguf';
  static const String _kExtStrx = '.strx';
  static const String _kFileExpertsBin = 'experts.bin';
  static const String _kFileAdapterConfig = 'adapter_config.json';
  static const String _kMarkerAdapterModel = 'adapter_model';
  static const String _kMarkerMmproj = 'mmproj';
  static const String _kMarkerShardOf = '-of-';
  static const String _kMarkerQ4Km = 'q4_k_m';

  static const Set<String> _kPackedSafetensorsDtypes = <String>{
    'u32',
    'i32',
    'u8',
    'i8',
  };

  static const Set<String> _kUnsupportedPipelineTags = <String>{
    'text-to-image',
    'image-to-image',
    'text-to-video',
    'image-to-video',
    'video-to-video',
    'unconditional-image-generation',
    'image-segmentation',
    'object-detection',
    'depth-estimation',
    'image-classification',
    'zero-shot-image-classification',
    'image-feature-extraction',
    'mask-generation',
    'feature-extraction',
    'sentence-similarity',
    'text-classification',
    'token-classification',
    'fill-mask',
    'question-answering',
    'zero-shot-classification',
    'table-question-answering',
    'translation',
    'summarization',
    'audio-classification',
    'automatic-speech-recognition',
    'text-to-speech',
    'text-to-audio',
    'audio-to-audio',
    'voice-activity-detection',
    'reinforcement-learning',
    'robotics',
    'tabular-classification',
    'tabular-regression',
    'graph-ml',
  };

  static const Set<String> _kUnsupportedTags = <String>{
    'diffusers',
    'peft',
    'lora',
    'qlora',
    'adapter',
    'adapter-transformers',
    'controlnet',
    'textual-inversion',
    'dreambooth',
    'sentence-transformers',
    'timm',
    'spacy',
    'flair',
    'stanza',
    'allennlp',
    'fasttext',
    'keras',
    'sklearn',
    'scikit-learn',
    'tensorrt',
    'coreml',
    'openvino',
  };

  static const List<String> _kUnsupportedTagPrefixes = <String>[
    'diffusers:',
    'peft:',
    'lora:',
    'adapter:',
  ];

  static const List<String> _kQuant4BitMarkers = <String>[
    '4bit',
    '4-bit',
    'q4',
    'iq4',
    'mxfp4',
    'nvfp4',
    'awq',
    'gptq',
    'int4',
  ];

  static const List<String> _kQuant8BitMarkers = <String>[
    '8bit',
    '8-bit',
    'q8',
    'fp8',
    'f8_e4m3',
    'int8',
  ];

  static const List<String> _kQuant2BitMarkers = <String>[
    '2bit',
    '2-bit',
    'q2',
    'iq2',
  ];

  static const List<String> _kQuant3BitMarkers = <String>[
    '3bit',
    '3-bit',
    'q3',
    'iq3',
  ];

  static const List<String> _kQuant5BitMarkers = <String>[
    '5bit',
    '5-bit',
    'q5',
    'iq5',
  ];

  static const List<String> _kQuant6BitMarkers = <String>[
    '6bit',
    '6-bit',
    'q6',
  ];

  static const String _kQuantLabel4Bit = '4-bit';
  static const String _kQuantLabel8Bit = '8-bit';
  static const String _kQuantLabel3Bit = '3-bit';
  static const String _kQuantLabel2Bit = '2-bit';
  static const String _kQuantLabel5Bit = '5-bit';
  static const String _kQuantLabel6Bit = '6-bit';
  static const String _kTagSafetensors = 'safetensors';
  static const String _kTagGguf = 'gguf';
  static const String _kTagMlx = 'mlx';

  /// Parses, filters, enriches, and sorts a JSON array of Hub model summaries from
  /// `/v1/flm/hub/search` or Hugging Face `/api/models?full=true`.
  static List<HubModelSummaryDto> parse(
    List<dynamic> decoded,
    HubSearchRequestDto request,
  ) {
    final List<HubModelSummaryDto> parsed = <HubModelSummaryDto>[];
    for (final Object? entry in decoded) {
      if (entry is! Map<String, dynamic>) continue;
      final String repoId =
          ((entry[_kKeyRepoId] ?? entry[_kKeyId] ?? '') as String? ?? '')
              .trim();
      if (repoId.isEmpty) continue;

      final int slash = repoId.indexOf(_kSlashSeparator);
      final String author = (entry[_kKeyAuthor] as String?) ??
          (slash >= 0 ? repoId.substring(0, slash) : repoId);
      final String modelName = (entry[_kKeyModelName] as String?) ??
          (slash >= 0 ? repoId.substring(slash + 1) : repoId);
      final List<String> tags = (entry[_kKeyTags] is List<Object?>)
          ? (entry[_kKeyTags] as List<Object?>)
              .whereType<String>()
              .toList(growable: false)
          : const <String>[];
      final Object? rawSiblings = entry[_kKeySiblings];
      final List<Map<String, dynamic>> siblings =
          _extractSiblingMaps(rawSiblings);

      final String? explicitQuant = _nonEmptyStr(entry[_kKeyQuantizationHint]);
      final String? quantHint = explicitQuant ??
          _inferQuantizationHint(
            repoId: repoId,
            modelName: modelName,
            tags: tags,
          );
      final int? paramCount = _resolveParamCount(
        entry: entry,
        repoId: repoId,
        modelName: modelName,
        quantHint: quantHint,
      );
      if (!request.sizeBucket.matches(paramCount)) continue;

      final String? rawPipelineTag = _nonEmptyStr(entry[_kKeyPipelineTag]);
      final String? libraryName = _nonEmptyStr(entry[_kKeyLibraryName]);
      final _HubCompatibilityResolution compat = _resolveCompatibility(
        entry: entry,
        repoId: repoId,
        modelName: modelName,
        rawPipelineTag: rawPipelineTag,
        libraryName: libraryName,
        tags: tags,
        siblings: siblings,
        quantHint: quantHint,
      );
      if (request.compatibleOnly &&
          compat.kind == FlmCompatibilityKindDto.unsupported) {
        continue;
      }

      final int? estimatedDiskBytes = _resolveEstimatedDiskBytes(
        entry: entry,
        siblings: siblings,
        paramCount: paramCount,
        quantHint: quantHint,
      );
      final String? lastModified =
          _nonEmptyStr(entry[_kKeyLastModifiedSnake]) ??
              _nonEmptyStr(entry[_kKeyLastModifiedCamel]);
      final String? createdAt = _nonEmptyStr(entry[_kKeyCreatedAtSnake]) ??
          _nonEmptyStr(entry[_kKeyCreatedAtCamel]);

      parsed.add(
        HubModelSummaryDto(
          repoId: repoId,
          author: author,
          modelName: modelName,
          downloads: (entry[_kKeyDownloads] as num?)?.toInt() ?? 0,
          likes: (entry[_kKeyLikes] as num?)?.toInt() ?? 0,
          trendingScore: (entry[_kKeyTrendingScoreSnake] as num?)?.toDouble() ??
              (entry[_kKeyTrendingScoreCamel] as num?)?.toDouble() ??
              0.0,
          optimalScore: WebGpuWorkerCatalogueMapper.extractOptimalScore(entry),
          parameterCount: paramCount,
          formattedParams: _nonEmptyStr(entry[_kKeyFormattedParams]) ??
              _formatParamCountLabel(paramCount),
          estimatedDiskBytes: estimatedDiskBytes,
          createdAt: createdAt,
          quantizationHint: quantHint,
          pipelineTag: rawPipelineTag ?? _kDefaultPipelineTag,
          tags: tags,
          lastModified: lastModified,
          isPinnedOfficial: (entry[_kKeyIsPinnedOfficial] as bool?) ?? false,
          compatibilityKind: compat.kind,
          compatibilityDetail: compat.detail,
        ),
      );
    }

    _sortResults(parsed, request.sort);
    return parsed.take(request.limit.clamp(_kMinLimit, _kMaxLimit)).toList();
  }

  static String? _nonEmptyStr(Object? raw) {
    if (raw is! String) return null;
    final String trimmed = raw.trim();
    return trimmed.isEmpty ? null : trimmed;
  }

  static List<Map<String, dynamic>> _extractSiblingMaps(Object? rawSiblings) {
    if (rawSiblings is! List<Object?>) {
      return const <Map<String, dynamic>>[];
    }
    return <Map<String, dynamic>>[
      for (final Object? item in rawSiblings)
        if (item is Map<String, dynamic>) item,
    ];
  }

  static int? _extractSafetensorsTotal(Object? rawSafetensors) {
    if (rawSafetensors is! Map<String, dynamic>) {
      return null;
    }
    final int? total = (rawSafetensors[_kKeySafetensorsTotal] as num?)?.toInt();
    return (total != null && total > 0) ? total : null;
  }

  static bool _isPackedSafetensors(Object? rawSafetensors) {
    if (rawSafetensors is! Map<String, dynamic>) {
      return false;
    }
    final Object? rawParams = rawSafetensors[_kKeySafetensorsParameters];
    if (rawParams is! Map<String, dynamic>) {
      return false;
    }
    for (final String key in rawParams.keys) {
      if (_kPackedSafetensorsDtypes.contains(key.trim().toLowerCase())) {
        return true;
      }
    }
    return false;
  }

  static int? _resolveParamCount({
    required Map<String, dynamic> entry,
    required String repoId,
    required String modelName,
    required String? quantHint,
  }) {
    final int? explicit = (entry[_kKeyParameterCount] as num?)?.toInt();
    if (explicit != null && explicit > 0) {
      return explicit;
    }
    final Object? rawSafetensors = entry[_kKeySafetensors];
    final int? safetensorsTotal = _extractSafetensorsTotal(rawSafetensors);
    final double? nameBillions =
        StructuralModelMetadataParser.extractBillionParameters(
      '$repoId $modelName',
    );
    final int? nameParams = (nameBillions != null && nameBillions > 0.0)
        ? (nameBillions * _kBillionParamDivisor).round()
        : null;
    if (safetensorsTotal != null) {
      final bool packedOrQuantized =
          _isPackedSafetensors(rawSafetensors) || quantHint != null;
      if (packedOrQuantized &&
          nameParams != null &&
          safetensorsTotal < (nameParams * _kPackedParamRatioThreshold)) {
        return nameParams;
      }
      return safetensorsTotal;
    }
    return nameParams;
  }

  static String? _inferQuantizationHint({
    required String repoId,
    required String modelName,
    required List<String> tags,
  }) {
    final String corpus = '$repoId $modelName ${tags.join(' ')}';
    final String? token =
        StructuralModelMetadataParser.extractQuantizationToken(corpus);
    if (token != null) {
      return token;
    }
    final String lower = corpus.toLowerCase();
    if (_containsAny(lower, _kQuant4BitMarkers)) return _kQuantLabel4Bit;
    if (_containsAny(lower, _kQuant8BitMarkers)) return _kQuantLabel8Bit;
    if (_containsAny(lower, _kQuant3BitMarkers)) return _kQuantLabel3Bit;
    if (_containsAny(lower, _kQuant2BitMarkers)) return _kQuantLabel2Bit;
    if (_containsAny(lower, _kQuant5BitMarkers)) return _kQuantLabel5Bit;
    if (_containsAny(lower, _kQuant6BitMarkers)) return _kQuantLabel6Bit;
    return null;
  }

  static bool _containsAny(String haystack, List<String> needles) {
    for (final String needle in needles) {
      if (haystack.contains(needle)) return true;
    }
    return false;
  }

  static _HubCompatibilityResolution _resolveCompatibility({
    required Map<String, dynamic> entry,
    required String repoId,
    required String modelName,
    required String? rawPipelineTag,
    required String? libraryName,
    required List<String> tags,
    required List<Map<String, dynamic>> siblings,
    required String? quantHint,
  }) {
    final Object? compat = entry[_kKeyCompatibility];
    final String? explicitDetail =
        _nonEmptyStr(entry[_kKeyCompatibilityDetail]);
    if (compat is Map<String, dynamic>) {
      final String kind = (compat[_kKeyCompatKind] as String? ?? '').trim();
      if (kind == _kCompatKindUnsupported) {
        return _HubCompatibilityResolution(
          kind: FlmCompatibilityKindDto.unsupported,
          detail: _nonEmptyStr(compat[_kKeyCompatReason]) ??
              explicitDetail ??
              _kUnsupportedFallbackDetail,
        );
      }
      if (kind == _kCompatKindSupported) {
        final Object? rawArch = compat[_kKeyCompatArch];
        final Object arch = rawArch ?? _kDefaultCompatArch;
        return _HubCompatibilityResolution(
          kind: FlmCompatibilityKindDto.supported,
          detail: explicitDetail ?? 'Compatible ($arch)',
        );
      }
      if (kind == _kCompatKindSupportedQuantized) {
        final Object? rawBits = compat[_kKeyCompatBits];
        final Object? rawArch = compat[_kKeyCompatArch];
        final Object bits = rawBits ?? _kDefaultQuantBits;
        final Object arch = rawArch ?? _kDefaultCompatArch;
        return _HubCompatibilityResolution(
          kind: FlmCompatibilityKindDto.supportedQuantized,
          detail: explicitDetail ?? 'Compatible ($bits-bit $arch)',
        );
      }
      if (kind == _kCompatKindInspectRequired) {
        return _HubCompatibilityResolution(
          kind: FlmCompatibilityKindDto.inspectRequired,
          detail: explicitDetail ?? _kInspectFallbackDetail,
        );
      }
    }

    final String? pipelineLower = rawPipelineTag?.toLowerCase();
    if (pipelineLower != null &&
        _kUnsupportedPipelineTags.contains(pipelineLower)) {
      return _HubCompatibilityResolution(
        kind: FlmCompatibilityKindDto.unsupported,
        detail: 'Unsupported pipeline ($pipelineLower)',
      );
    }

    final String? libraryLower = libraryName?.toLowerCase();
    if (libraryLower != null && _kUnsupportedTags.contains(libraryLower)) {
      return _HubCompatibilityResolution(
        kind: FlmCompatibilityKindDto.unsupported,
        detail: 'Unsupported library ($libraryLower)',
      );
    }

    final Set<String> lowerTags = <String>{
      for (final String tag in tags) tag.trim().toLowerCase(),
    };
    for (final String tag in lowerTags) {
      if (_kUnsupportedTags.contains(tag) ||
          _kUnsupportedPipelineTags.contains(tag) ||
          _kUnsupportedTagPrefixes.any(tag.startsWith)) {
        return _HubCompatibilityResolution(
          kind: FlmCompatibilityKindDto.unsupported,
          detail: 'Unsupported format ($tag)',
        );
      }
    }

    if (_isAdapterOnlySiblings(siblings)) {
      return const _HubCompatibilityResolution(
        kind: FlmCompatibilityKindDto.unsupported,
        detail: 'Unsupported adapter/LoRA checkpoint',
      );
    }

    if (quantHint != null) {
      return _HubCompatibilityResolution(
        kind: FlmCompatibilityKindDto.supportedQuantized,
        detail: explicitDetail ?? 'Compatible ($quantHint)',
      );
    }

    final List<String> siblingNames = <String>[
      for (final Map<String, dynamic> s in siblings)
        (_nonEmptyStr(s[_kKeySiblingFilename]) ??
                _nonEmptyStr(s[_kKeySiblingPath]) ??
                '')
            .trim(),
    ];
    final CheckpointFormatKind format = CheckpointFormatKind.detect(
      repoId: '$repoId $modelName',
      quantHint: quantHint,
      tags: tags,
      filePaths: siblingNames,
    );
    if (format != CheckpointFormatKind.unknown ||
        lowerTags.contains(_kTagSafetensors) ||
        lowerTags.contains(_kTagGguf) ||
        lowerTags.contains(_kTagMlx) ||
        entry[_kKeySafetensors] is Map<String, dynamic>) {
      return _HubCompatibilityResolution(
        kind: FlmCompatibilityKindDto.supported,
        detail: explicitDetail ?? format.defaultCompatibilityLabel,
      );
    }

    return _HubCompatibilityResolution(
      kind: FlmCompatibilityKindDto.inspectRequired,
      detail: explicitDetail ?? _kInspectFallbackDetail,
    );
  }

  static bool _isAdapterOnlySiblings(List<Map<String, dynamic>> siblings) {
    if (siblings.isEmpty) return false;
    bool hasAdapterFile = false;
    bool hasBaseWeightFile = false;
    for (final Map<String, dynamic> sibling in siblings) {
      final String name = (_nonEmptyStr(sibling[_kKeySiblingFilename]) ??
              _nonEmptyStr(sibling[_kKeySiblingPath]) ??
              '')
          .toLowerCase();
      if (name.isEmpty) continue;
      final String baseName = name.split(_kSlashSeparator).last;
      if (baseName == _kFileAdapterConfig ||
          baseName.startsWith(_kMarkerAdapterModel)) {
        hasAdapterFile = true;
      } else if (baseName.endsWith(_kExtSafetensors) ||
          baseName.endsWith(_kExtGguf) ||
          baseName.endsWith(_kExtStrx) ||
          baseName == _kFileExpertsBin) {
        hasBaseWeightFile = true;
      }
    }
    return hasAdapterFile && !hasBaseWeightFile;
  }

  static int? _extractSiblingSizeBytes(Map<String, dynamic> sibling) {
    final Object? rawLfs = sibling[_kKeySiblingLfs];
    if (rawLfs is Map<String, dynamic>) {
      final int? lfsSize = (rawLfs[_kKeySiblingSize] as num?)?.toInt();
      if (lfsSize != null && lfsSize > 0) return lfsSize;
    }
    final int? directSize = (sibling[_kKeySiblingSize] as num?)?.toInt();
    return (directSize != null && directSize > 0) ? directSize : null;
  }

  static int? _estimateDiskBytesFromSiblings(
    List<Map<String, dynamic>> siblings,
  ) {
    if (siblings.isEmpty) return null;
    int primaryWeightBytes = 0;
    final List<_GgufSiblingFile> ggufFiles = <_GgufSiblingFile>[];
    bool hasShardedGguf = false;
    for (final Map<String, dynamic> sibling in siblings) {
      final String rawName = (_nonEmptyStr(sibling[_kKeySiblingFilename]) ??
              _nonEmptyStr(sibling[_kKeySiblingPath]) ??
              '')
          .toLowerCase();
      if (rawName.isEmpty || rawName.contains(_kMarkerMmproj)) continue;
      final int? size = _extractSiblingSizeBytes(sibling);
      if (size == null || size <= 0) continue;
      final String baseName = rawName.split(_kSlashSeparator).last;
      if (baseName.endsWith(_kExtSafetensors) ||
          baseName.endsWith(_kExtStrx) ||
          baseName == _kFileExpertsBin) {
        primaryWeightBytes += size;
      } else if (baseName.endsWith(_kExtGguf)) {
        if (baseName.contains(_kMarkerShardOf)) {
          hasShardedGguf = true;
        }
        ggufFiles.add(_GgufSiblingFile(name: baseName, size: size));
      }
    }
    if (primaryWeightBytes > 0) {
      return primaryWeightBytes;
    }
    if (ggufFiles.isEmpty) {
      return null;
    }
    if (ggufFiles.length == 1 || hasShardedGguf) {
      return ggufFiles.fold<int>(
        0,
        (int sum, _GgufSiblingFile f) => sum + f.size,
      );
    }
    for (final _GgufSiblingFile file in ggufFiles) {
      if (file.name.contains(_kMarkerQ4Km)) {
        return file.size;
      }
    }
    final List<int> sortedSizes =
        ggufFiles.map((_GgufSiblingFile f) => f.size).toList()..sort();
    return sortedSizes[sortedSizes.length ~/ 2];
  }

  static int? _estimateDiskBytesFromParams(int? paramCount, String? quantHint) {
    if (paramCount == null || paramCount <= 0) return null;
    final String lower = (quantHint ?? '').toLowerCase();
    if (_containsAny(lower, _kQuant2BitMarkers)) {
      return (paramCount * _kQuant2BitBytesNum) ~/ _kQuantBytesDenom;
    }
    if (_containsAny(lower, _kQuant3BitMarkers)) {
      return (paramCount * _kQuant3BitBytesNum) ~/ _kQuantBytesDenom;
    }
    if (_containsAny(lower, _kQuant4BitMarkers)) {
      return (paramCount * _kQuant4BitBytesNum) ~/ _kQuantBytesDenom;
    }
    if (_containsAny(lower, _kQuant5BitMarkers)) {
      return (paramCount * _kQuant5BitBytesNum) ~/ _kQuantBytesDenom;
    }
    if (_containsAny(lower, _kQuant6BitMarkers)) {
      return (paramCount * _kQuant6BitBytesNum) ~/ _kQuantBytesDenom;
    }
    if (_containsAny(lower, _kQuant8BitMarkers)) {
      return (paramCount * _kQuant8BitBytesNum) ~/ _kQuantBytesDenom;
    }
    return paramCount * _kFp16BytesPerParam;
  }

  static int? _resolveEstimatedDiskBytes({
    required Map<String, dynamic> entry,
    required List<Map<String, dynamic>> siblings,
    required int? paramCount,
    required String? quantHint,
  }) {
    final int? explicit = (entry[_kKeyEstimatedDiskBytes] as num?)?.toInt();
    if (explicit != null && explicit > 0) {
      return explicit;
    }
    final int? fromSiblings = _estimateDiskBytesFromSiblings(siblings);
    if (fromSiblings != null && fromSiblings > 0) {
      return fromSiblings;
    }
    final int? fromParams = _estimateDiskBytesFromParams(paramCount, quantHint);
    final int? usedStorage = (entry[_kKeyUsedStorage] as num?)?.toInt();
    if (usedStorage != null && usedStorage > 0) {
      if (fromParams != null && fromParams > 0) {
        if (usedStorage <= fromParams * _kUsedStorageEstimateMultiplier) {
          return usedStorage;
        }
        return fromParams;
      }
      return usedStorage;
    }
    return fromParams;
  }

  static String _formatParamCountLabel(int? paramCount) {
    if (paramCount == null || paramCount <= 0) {
      return _kUnknownParamsLabel;
    }
    if (paramCount >= _kBillionParamDivisor) {
      return '${(paramCount / _kBillionParamDivisor).toStringAsFixed(1)}B';
    }
    if (paramCount >= _kMillionParamDivisor) {
      return '${(paramCount / _kMillionParamDivisor).round()}M';
    }
    return '$paramCount';
  }

  static int? _effectiveSizeKey(HubModelSummaryDto item) {
    final int? disk = item.estimatedDiskBytes?.toInt();
    if (disk != null && disk > 0) return disk;
    final int? params = item.parameterCount;
    if (params != null && params > 0) return params;
    return null;
  }

  static int _compareBySize(
    HubModelSummaryDto a,
    HubModelSummaryDto b, {
    required bool ascending,
  }) {
    final int? aSize = _effectiveSizeKey(a);
    final int? bSize = _effectiveSizeKey(b);
    if (aSize == null && bSize == null) {
      return b.downloads.compareTo(a.downloads);
    }
    if (aSize == null) return 1;
    if (bSize == null) return -1;
    final int cmp = ascending ? aSize.compareTo(bSize) : bSize.compareTo(aSize);
    return cmp != 0 ? cmp : b.downloads.compareTo(a.downloads);
  }

  static int _compareIsoTimestampDesc(
    String? aIso,
    String? bIso,
    HubModelSummaryDto a,
    HubModelSummaryDto b,
  ) {
    final DateTime? aTime = aIso != null ? DateTime.tryParse(aIso) : null;
    final DateTime? bTime = bIso != null ? DateTime.tryParse(bIso) : null;
    if (aTime == null && bTime == null) {
      return b.downloads.compareTo(a.downloads);
    }
    if (aTime == null) return 1;
    if (bTime == null) return -1;
    final int cmp = bTime.compareTo(aTime);
    return cmp != 0 ? cmp : b.downloads.compareTo(a.downloads);
  }

  static void _sortResults(
    List<HubModelSummaryDto> parsed,
    HubSortOrderDto sort,
  ) {
    switch (sort) {
      case HubSortOrderDto.sizeAsc:
        parsed.sort(
          (HubModelSummaryDto a, HubModelSummaryDto b) =>
              _compareBySize(a, b, ascending: true),
        );
      case HubSortOrderDto.sizeDesc:
        parsed.sort(
          (HubModelSummaryDto a, HubModelSummaryDto b) =>
              _compareBySize(a, b, ascending: false),
        );
      case HubSortOrderDto.downloads:
        parsed.sort((HubModelSummaryDto a, HubModelSummaryDto b) {
          final int cmp = b.downloads.compareTo(a.downloads);
          return cmp != 0 ? cmp : b.likes.compareTo(a.likes);
        });
      case HubSortOrderDto.likes:
        parsed.sort((HubModelSummaryDto a, HubModelSummaryDto b) {
          final int cmp = b.likes.compareTo(a.likes);
          return cmp != 0 ? cmp : b.downloads.compareTo(a.downloads);
        });
      case HubSortOrderDto.trending:
        parsed.sort((HubModelSummaryDto a, HubModelSummaryDto b) {
          final int cmp = b.trendingScore.compareTo(a.trendingScore);
          return cmp != 0 ? cmp : b.downloads.compareTo(a.downloads);
        });
      case HubSortOrderDto.lastModified:
        parsed.sort(
          (HubModelSummaryDto a, HubModelSummaryDto b) =>
              _compareIsoTimestampDesc(a.lastModified, b.lastModified, a, b),
        );
      case HubSortOrderDto.createdAt:
        parsed.sort(
          (HubModelSummaryDto a, HubModelSummaryDto b) =>
              _compareIsoTimestampDesc(
            a.createdAt ?? a.lastModified,
            b.createdAt ?? b.lastModified,
            a,
            b,
          ),
        );
      case HubSortOrderDto.optimal:
        if (parsed.any((HubModelSummaryDto m) => m.optimalScore != null)) {
          parsed.sort((HubModelSummaryDto a, HubModelSummaryDto b) {
            final double? aScore = a.optimalScore;
            final double? bScore = b.optimalScore;
            if (aScore == null && bScore == null) {
              return b.trendingScore.compareTo(a.trendingScore);
            }
            if (aScore == null) return 1;
            if (bScore == null) return -1;
            final int cmp = bScore.compareTo(aScore);
            return cmp != 0 ? cmp : b.downloads.compareTo(a.downloads);
          });
        }
    }
  }
}
