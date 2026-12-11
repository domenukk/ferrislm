part of 'adapters_and_placement_config_dto.dart';

/// Multi-device partitioning strategy (`--split-mode none|layer|row`, `L140.A.2`, `L151.B.3`).
enum SplitModeUi {
  none('none', 'None'),
  layer('layer', 'Layer'),
  row('row', 'Row');

  const SplitModeUi(this.wireName, this.label);

  final String wireName;
  final String label;

  static SplitModeUi fromString(String? value) {
    if (value == null) return SplitModeUi.none;
    return switch (value.trim().toLowerCase()) {
      'layer' || 'layers' => SplitModeUi.layer,
      'row' || 'rows' => SplitModeUi.row,
      _ => SplitModeUi.none,
    };
  }
}

/// Contiguous layer range `[start, end]` (or half-open `start..end`) in model layer indices (`L148.B.1`, `L151.B.3`).
@immutable
final class LayerRangeDto {
  const LayerRangeDto({required this.start, required this.end});

  factory LayerRangeDto.checked(int start, int end) {
    validateBounds(start, end);
    return LayerRangeDto(start: start, end: end);
  }

  final int start;
  final int end;

  static void validateBounds(int start, int end) {
    if (start < 0) {
      throw ArgumentError.value(
          start, 'start', 'Layer range start ($start) must be non-negative');
    }
    if (start >= end) {
      throw ArgumentError.value(end, 'end',
          'Layer range start ($start) must be strictly less than end ($end)');
    }
  }

  void validate() => validateBounds(start, end);

  int get length => end - start;

  static LayerRangeDto? tryParse(String? raw) {
    if (raw == null) return null;
    final String trimmed = raw.trim();
    if (trimmed.isEmpty) return null;

    if (trimmed.contains('..')) {
      final List<String> parts = trimmed.split('..');
      if (parts.length == 2) {
        final int? s = int.tryParse(parts[0].trim());
        final int? e = int.tryParse(parts[1].trim());
        if (s != null && e != null && s >= 0 && s < e) {
          return LayerRangeDto(start: s, end: e);
        }
      }
      return null;
    }

    final String clean = trimmed.replaceAll('[', '').replaceAll(']', '').trim();
    final List<String> parts = clean.split(',');
    if (parts.length == 2) {
      final int? s = int.tryParse(parts[0].trim());
      final int? e = int.tryParse(parts[1].trim());
      if (s != null && e != null && s >= 0 && s < e) {
        return LayerRangeDto(start: s, end: e);
      }
    }
    return null;
  }

  static LayerRangeDto parse(String raw) {
    final String trimmed = raw.trim();
    if (trimmed.contains('..')) {
      final List<String> parts = trimmed.split('..');
      if (parts.length == 2) {
        final int? s = int.tryParse(parts[0].trim());
        final int? e = int.tryParse(parts[1].trim());
        if (s != null && e != null) {
          validateBounds(s, e);
          return LayerRangeDto(start: s, end: e);
        }
      }
    }

    final String clean = trimmed.replaceAll('[', '').replaceAll(']', '').trim();
    final List<String> parts = clean.split(',');
    if (parts.length == 2) {
      final int? s = int.tryParse(parts[0].trim());
      final int? e = int.tryParse(parts[1].trim());
      if (s != null && e != null) {
        validateBounds(s, e);
        return LayerRangeDto(start: s, end: e);
      }
    }

    throw ArgumentError.value(raw, 'raw',
        'Invalid layer range; expected "start..end" or "[start, end]" with start < end');
  }

  String toDotRange() => '$start..$end';
  String toArrayLiteral() => '[$start, $end]';

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is LayerRangeDto && other.start == start && other.end == end;

  @override
  int get hashCode => Object.hash(start, end);

  @override
  String toString() => '$start..$end';
}

String _escapeTomlString(String value) {
  return value
      .replaceAll('\r', '')
      .replaceAll('\n', '')
      .replaceAll(r'\', r'\\')
      .replaceAll('"', r'\"');
}

/// Control-vector file and linear scale factor for activation steering (`L145.D.1`, `L151.B.3`).
@immutable
final class ControlVectorEntryDto {
  const ControlVectorEntryDto({required this.path, this.scale = defaultScale});

  factory ControlVectorEntryDto.checked(
      {required String path, double scale = defaultScale}) {
    validateBounds(path: path, scale: scale);
    return ControlVectorEntryDto(path: path.trim(), scale: scale);
  }

  static const double defaultScale = 1.0;
  static const double minScale = -2.0;
  static const double maxScale = 2.0;

  final String path;
  final double scale;

  void validate() => validateBounds(path: path, scale: scale);

  static void validateBounds({required String path, required double scale}) {
    if (path.trim().isEmpty) {
      throw ArgumentError.value(
          path, 'path', 'Control vector file path cannot be empty');
    }
    if (!scale.isFinite || scale < minScale || scale > maxScale) {
      throw ArgumentError.value(scale, 'scale',
          'Control vector scale ($scale) must be finite between $minScale and $maxScale');
    }
  }

  ControlVectorEntryDto copyWith({String? path, double? scale}) =>
      ControlVectorEntryDto.checked(
          path: path ?? this.path, scale: scale ?? this.scale);

  String toTomlInline() =>
      '{ path = "${_escapeTomlString(path)}", scale = ${scale.toStringAsFixed(2)} }';

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ControlVectorEntryDto &&
          other.path == path &&
          (other.scale - scale).abs() < 1e-6;

  @override
  int get hashCode => Object.hash(path, (scale * 1e6).round());

  @override
  String toString() => 'ControlVectorEntryDto(path: "$path", scale: $scale)';
}

/// Remote peer serving a contiguous layer range on the head's behalf (`L148.B.1`, `L151.B.3`).
@immutable
final class PlacementRemotePeerDto {
  const PlacementRemotePeerDto(
      {required this.url, required this.layers, this.tokenRef});

  factory PlacementRemotePeerDto.checked(
      {required String url, required LayerRangeDto layers, String? tokenRef}) {
    validateBounds(url: url, layers: layers);
    return PlacementRemotePeerDto(
        url: url.trim(), layers: layers, tokenRef: tokenRef?.trim());
  }

  final String url;
  final LayerRangeDto layers;
  final String? tokenRef;

  void validate() => validateBounds(url: url, layers: layers);

  static void validateBounds(
      {required String url, required LayerRangeDto layers}) {
    final String trimmed = url.trim();
    if (trimmed.isEmpty) {
      throw ArgumentError.value(url, 'url', 'Peer URL cannot be empty');
    }
    if (!trimmed.startsWith('http://') && !trimmed.startsWith('https://')) {
      throw ArgumentError.value(
          url, 'url', 'Peer URL must start with http:// or https://');
    }
    layers.validate();
  }

  String toTomlInline() {
    final String escapedUrl = _escapeTomlString(url);
    final String escapedLayers = _escapeTomlString(layers.toDotRange());
    if (tokenRef != null && tokenRef!.isNotEmpty) {
      return '{ url = "$escapedUrl", layers = "$escapedLayers", token_ref = "${_escapeTomlString(tokenRef!)}" }';
    }
    return '{ url = "$escapedUrl", layers = "$escapedLayers" }';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is PlacementRemotePeerDto &&
          other.url == url &&
          other.layers == layers &&
          other.tokenRef == tokenRef;

  @override
  int get hashCode => Object.hash(url, layers, tokenRef);

  @override
  String toString() => 'PlacementRemotePeerDto(url: "$url", layers: $layers)';
}

/// Cluster routing mode for `[placement].routing_mode` (`L162.D.1`).
enum ClusterRoutingModeUi {
  auto('auto', 'Auto (PAIR + Pipeline)', 'Auto'),
  dataParallelPair(
    'data_parallel_pair',
    'Data-Parallel Request Router (PAIR)',
    'PAIR Router',
  ),
  layerRangePipeline(
    'layer_range_pipeline',
    'Layer-Range Pipeline Sharding',
    'Pipeline',
  );

  const ClusterRoutingModeUi(this.wireName, this.label, this.compactLabel);

  final String wireName;
  final String label;
  final String compactLabel;

  String get displayName => label;

  static ClusterRoutingModeUi fromString(String? value) {
    if (value == null) return ClusterRoutingModeUi.auto;
    return switch (value.trim().toLowerCase()) {
      'data_parallel_pair' ||
      'pair' ||
      'data-parallel' =>
        ClusterRoutingModeUi.dataParallelPair,
      'layer_range_pipeline' ||
      'pipeline' ||
      'layer-range' =>
        ClusterRoutingModeUi.layerRangePipeline,
      _ => ClusterRoutingModeUi.auto,
    };
  }
}

/// Wire activation precision for `[placement].activation_dtype`.
enum WireActivationDTypeUi {
  auto('auto', 'Auto', 'Auto'),
  q8_0('q8_0', '8-bit (Q8)', '8-bit (Q8)'),
  bf16('bf16', 'BF16', 'BF16'),
  f16('f16', 'FP16', 'FP16'),
  f32('f32', 'FP32', 'FP32');

  const WireActivationDTypeUi(this.wireName, this.label, this.compactLabel);

  final String wireName;
  final String label;
  final String compactLabel;

  static WireActivationDTypeUi fromString(String? value) {
    if (value == null) return WireActivationDTypeUi.auto;
    return switch (value.trim().toLowerCase()) {
      'q8_0' || 'q8' || 'int8' => WireActivationDTypeUi.q8_0,
      'bf16' || 'bfloat16' => WireActivationDTypeUi.bf16,
      'f16' || 'fp16' => WireActivationDTypeUi.f16,
      'f32' || 'fp32' => WireActivationDTypeUi.f32,
      _ => WireActivationDTypeUi.auto,
    };
  }
}

/// Multi-device pipeline transport topology for `[placement].topology`.
enum PipelineTopologyUi {
  auto('auto', 'Auto', 'Auto'),
  ring('ring', 'Ring (Peer-to-Peer)', 'Ring'),
  star('star', 'Star (Direct)', 'Star');

  const PipelineTopologyUi(this.wireName, this.label, this.compactLabel);

  final String wireName;
  final String label;
  final String compactLabel;

  static PipelineTopologyUi fromString(String? value) {
    if (value == null) return PipelineTopologyUi.auto;
    return switch (value.trim().toLowerCase()) {
      'ring' || 'daisy' || 'chain' => PipelineTopologyUi.ring,
      'star' || 'direct' || 'hub' => PipelineTopologyUi.star,
      _ => PipelineTopologyUi.auto,
    };
  }
}

/// Unified cluster peer entry in `[placement].peers` (`L162.D.1`).
@immutable
final class ClusterPeerEntryDto {
  const ClusterPeerEntryDto({
    required this.slug,
    required this.url,
    this.tokenRef,
    this.routing = true,
    this.pipeline = true,
    this.mcp = true,
    this.layers,
    this.status = defaultStatus,
    this.hostedModels = const <String>[],
  });

  factory ClusterPeerEntryDto.checked({
    required String slug,
    required String url,
    String? tokenRef,
    bool routing = true,
    bool pipeline = true,
    bool mcp = true,
    LayerRangeDto? layers,
    String status = defaultStatus,
    List<String> hostedModels = const <String>[],
  }) {
    validateBounds(
      slug: slug,
      url: url,
      routing: routing,
      pipeline: pipeline,
      mcp: mcp,
      layers: layers,
    );
    return ClusterPeerEntryDto(
      slug: slug.trim(),
      url: url.trim(),
      tokenRef: tokenRef?.trim(),
      routing: routing,
      pipeline: pipeline,
      mcp: mcp,
      layers: layers,
      status: status.trim().isEmpty ? defaultStatus : status.trim(),
      hostedModels: List<String>.unmodifiable(hostedModels),
    );
  }

  static const String defaultStatus = 'healthy';

  final String slug;
  final String url;
  final String? tokenRef;
  final bool routing;
  final bool pipeline;
  final bool mcp;
  final LayerRangeDto? layers;
  final String status;
  final List<String> hostedModels;

  void validate() => validateBounds(
        slug: slug,
        url: url,
        routing: routing,
        pipeline: pipeline,
        mcp: mcp,
        layers: layers,
      );

  static void validateBounds({
    required String slug,
    required String url,
    required bool routing,
    required bool pipeline,
    required bool mcp,
    LayerRangeDto? layers,
  }) {
    final String trimmedSlug = slug.trim();
    if (trimmedSlug.isEmpty) {
      throw ArgumentError.value(
        slug,
        'slug',
        'Cluster peer slug cannot be empty',
      );
    }
    final String trimmedUrl = url.trim();
    if (trimmedUrl.isEmpty) {
      throw ArgumentError.value(url, 'url', 'Cluster peer URL cannot be empty');
    }
    if (!trimmedUrl.startsWith('http://') &&
        !trimmedUrl.startsWith('https://')) {
      throw ArgumentError.value(
        url,
        'url',
        'Cluster peer URL must start with http:// or https://',
      );
    }
    if (!routing && !pipeline && !mcp) {
      throw ArgumentError(
        'Cluster peer must enable at least one role (routing, pipeline, or mcp)',
      );
    }
    layers?.validate();
  }

  String get rolesCsv {
    final List<String> roles = <String>[];
    if (routing) roles.add('routing');
    if (pipeline) roles.add('pipeline');
    if (mcp) roles.add('mcp');
    return roles.join(',');
  }

  String toTomlInline() {
    final List<String> fields = <String>[
      'slug = "${_escapeTomlString(slug)}"',
      'url = "${_escapeTomlString(url)}"',
      'roles = "${_escapeTomlString(rolesCsv)}"',
    ];
    if (tokenRef != null && tokenRef!.isNotEmpty) {
      fields.add('token_ref = "${_escapeTomlString(tokenRef!)}"');
    }
    if (layers != null) {
      fields.add('layers = "${_escapeTomlString(layers!.toDotRange())}"');
    }
    fields.add('status = "${_escapeTomlString(status)}"');
    if (hostedModels.isNotEmpty) {
      final String modelsLiteral = hostedModels
          .map((String m) => '"${_escapeTomlString(m)}"')
          .join(', ');
      fields.add('hosted_models = [$modelsLiteral]');
    }
    return '{ ${fields.join(', ')} }';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ClusterPeerEntryDto &&
          other.slug == slug &&
          other.url == url &&
          other.tokenRef == tokenRef &&
          other.routing == routing &&
          other.pipeline == pipeline &&
          other.mcp == mcp &&
          other.layers == layers &&
          other.status == status &&
          listEquals(other.hostedModels, hostedModels);

  @override
  int get hashCode => Object.hash(
        slug,
        url,
        tokenRef,
        routing,
        pipeline,
        mcp,
        layers,
        status,
        Object.hashAll(hostedModels),
      );

  @override
  String toString() =>
      'ClusterPeerEntryDto(slug: "$slug", url: "$url", roles: $rolesCsv)';
}

/// Validator and parser for `flm-node://pair?...` cluster pairing URIs (`L162.D.1`).
abstract final class ClusterPairingUriValidator {
  static const String pairingSchemePrefix = 'flm-node://pair?';
  static const String pairingSlashPrefix = 'flm-node://pair/?';

  static ClusterPeerEntryDto? tryParse(String? rawUri) {
    if (rawUri == null) return null;
    try {
      return parse(rawUri);
    } on ArgumentError catch (err) {
      debugPrint('[ClusterPairingUriValidator] invalid URI: $err');
      return null;
    } on FormatException catch (err) {
      debugPrint('[ClusterPairingUriValidator] malformed URI encoding: $err');
      return null;
    }
  }

  static ClusterPeerEntryDto parse(String rawUri) {
    final String query = _extractQuery(rawUri);
    final ({
      String? endpoint,
      String? token,
      String? name,
      String? rolesRaw,
      String? layersRaw,
    }) params = _parseQueryParams(rawUri, query);

    if (params.endpoint == null || params.endpoint!.trim().isEmpty) {
      throw ArgumentError.value(
        rawUri,
        'rawUri',
        'Missing "endpoint" parameter in flm-node://pair URI',
      );
    }
    if (params.token == null || params.token!.trim().isEmpty) {
      throw ArgumentError.value(
        rawUri,
        'rawUri',
        'Missing "token" parameter in flm-node://pair URI',
      );
    }
    if (params.name == null || params.name!.trim().isEmpty) {
      throw ArgumentError.value(
        rawUri,
        'rawUri',
        'Missing "name" parameter in flm-node://pair URI',
      );
    }

    final String baseUrl = _normalizeBaseUrl(params.endpoint!);
    final String slug = params.name!.trim().replaceAll(' ', '-');
    final String? tokenRef = _resolveTokenRef(slug, params.token!);
    final ({bool routing, bool pipeline, bool mcp}) roles =
        _parseRoles(params.rolesRaw);
    final LayerRangeDto? layers =
        (params.layersRaw != null && params.layersRaw!.trim().isNotEmpty)
            ? LayerRangeDto.parse(params.layersRaw!)
            : null;

    return ClusterPeerEntryDto.checked(
      slug: slug,
      url: baseUrl,
      tokenRef: tokenRef,
      routing: roles.routing,
      pipeline: roles.pipeline,
      mcp: roles.mcp,
      layers: layers,
    );
  }

  static String _extractQuery(String rawUri) {
    final String trimmed = rawUri.trim();
    if (trimmed.startsWith(pairingSchemePrefix)) {
      return trimmed.substring(pairingSchemePrefix.length);
    }
    if (trimmed.startsWith(pairingSlashPrefix)) {
      return trimmed.substring(pairingSlashPrefix.length);
    }
    throw ArgumentError.value(
      rawUri,
      'rawUri',
      'Invalid cluster pairing URI: must start with "$pairingSchemePrefix"',
    );
  }

  static ({
    String? endpoint,
    String? token,
    String? name,
    String? rolesRaw,
    String? layersRaw,
  }) _parseQueryParams(String rawUri, String query) {
    String? endpoint;
    String? token;
    String? name;
    String? rolesRaw;
    String? layersRaw;

    for (final String pair in query.split('&')) {
      final String cleanPair = pair.trim();
      if (cleanPair.isEmpty) continue;
      final int eqIdx = cleanPair.indexOf('=');
      if (eqIdx <= 0) {
        throw ArgumentError.value(
          rawUri,
          'rawUri',
          'Malformed query parameter "$cleanPair" in flm-node://pair URI',
        );
      }
      final String key = cleanPair.substring(0, eqIdx).trim().toLowerCase();
      final String val = Uri.decodeComponent(
        cleanPair.substring(eqIdx + 1).trim(),
      );
      switch (key) {
        case 'endpoint' || 'url':
          endpoint = val;
        case 'token':
          token = val;
        case 'name' || 'node' || 'slug':
          name = val;
        case 'roles' || 'role':
          rolesRaw = val;
        case 'layers' || 'layer_range':
          layersRaw = val;
      }
    }

    return (
      endpoint: endpoint,
      token: token,
      name: name,
      rolesRaw: rolesRaw,
      layersRaw: layersRaw,
    );
  }

  static String _normalizeBaseUrl(String endpoint) {
    String baseUrl = endpoint.trim();
    while (baseUrl.endsWith('/')) {
      baseUrl = baseUrl.substring(0, baseUrl.length - 1);
    }
    if (baseUrl.endsWith('/mcp')) {
      baseUrl = baseUrl.substring(0, baseUrl.length - 4);
      while (baseUrl.endsWith('/')) {
        baseUrl = baseUrl.substring(0, baseUrl.length - 1);
      }
    }
    return baseUrl;
  }

  static String? _resolveTokenRef(String slug, String token) {
    final String trimmedToken = token.trim();
    if (trimmedToken.startsWith('env:') ||
        trimmedToken.startsWith('keychain:')) {
      return trimmedToken;
    }
    if (trimmedToken.toLowerCase() == 'none' ||
        trimmedToken.toLowerCase() == 'no-auth') {
      return null;
    }
    final String envKey =
        'FLM_PEER_TOKEN_${slug.toUpperCase().replaceAll('-', '_')}';
    return 'env:$envKey';
  }

  static ({bool routing, bool pipeline, bool mcp}) _parseRoles(
    String? rolesRaw,
  ) {
    if (rolesRaw == null || rolesRaw.trim().isEmpty) {
      return (routing: true, pipeline: true, mcp: true);
    }
    bool routing = false;
    bool pipeline = false;
    bool mcp = false;
    for (final String part in rolesRaw.split(',')) {
      final String roleToken = part.trim().toLowerCase();
      if (roleToken.isEmpty) continue;
      switch (roleToken) {
        case 'routing' || 'request_routing' || 'pair':
          routing = true;
        case 'pipeline' || 'layer_range' || 'layer_range_worker' || 'layers':
          pipeline = true;
        case 'mcp' || 'mcp_tools' || 'tools':
          mcp = true;
        case 'all':
          routing = true;
          pipeline = true;
          mcp = true;
        default:
          throw ArgumentError.value(
            rolesRaw,
            'roles',
            'Unknown cluster peer role "$roleToken"',
          );
      }
    }
    return (routing: routing, pipeline: pipeline, mcp: mcp);
  }
}
