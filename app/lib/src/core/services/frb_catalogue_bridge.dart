import 'dart:async';
import 'dart:convert';

import '../../rust/api/dto.dart';
import '../../rust/api/model.dart' as frb_model;
import '../../rust/frb_generated.dart';
import 'frb_backend_service.dart';
import 'frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'frb_chat_event_ffi_io.dart';
import 'webgpu_worker_catalogue_mapper.dart';

/// Native FFI bridge for Hugging Face Hub catalogue searching, model inspection, and download streaming.
class FrbCatalogueBridge {
  const FrbCatalogueBridge();

  /// Searches Hugging Face Hub via Rust FFI `search_huggingface_hub`
  /// (`crates/flm-ffi/src/api/catalogue.rs:120`) without fabricating download/like/trending counts (`L139.A.1`, `L168.A.2`).
  Future<List<HubModelSummaryDto>> searchHuggingfaceHub(
    HubSearchRequestDto request, {
    FrbBackendFfiBindings? bindings,
  }) async {
    final FrbBackendFfiBindings resolved = bindings ??
        FrbBackendFfiBindings.active ??
        createDefaultFrbBackendFfiBindings();
    if (!(resolved.isInitialized?.call() ?? true)) {
      throw StateError(
        'RustLib FFI is not initialized; cannot search Hugging Face Hub on FrbBackendService.',
      );
    }
    return resolved.searchHuggingfaceHub(request: request);
  }

  /// Inspects repository compatibility via Rust FFI `inspect_huggingface_repo_compatibility`
  /// (`crates/flm-ffi/src/api/model.rs:325`) (`L139.A.1`, `L168.A.2`).
  Future<FlmCompatibilityKindDto> inspectHuggingfaceRepoCompatibility(
    String repoId, {
    String? hubEndpoint,
    String? hubTokenEnv,
    FrbBackendFfiBindings? bindings,
  }) async {
    final FrbBackendFfiBindings resolved = bindings ??
        FrbBackendFfiBindings.active ??
        createDefaultFrbBackendFfiBindings();
    if (!(resolved.isInitialized?.call() ?? true)) {
      throw StateError(
        'RustLib FFI is not initialized; cannot inspect Hugging Face repo compatibility for "$repoId".',
      );
    }
    return resolved.inspectHuggingfaceRepoCompatibility(
      repoId: repoId,
      hubEndpoint: hubEndpoint,
      hubTokenEnv: hubTokenEnv,
    );
  }
}

/// Default implementation of [searchHuggingfaceHub] dispatching through `frb_model.searchHubModels` (`L168.A.2`).
Future<List<HubModelSummaryDto>> defaultSearchHuggingfaceHub({
  required HubSearchRequestDto request,
}) async {
  if (!RustLib.instance.initialized) {
    throw StateError('RustLib is not initialized.');
  }
  return frb_model.searchHubModels(req: request);
}

/// Parses a JSON map into a typed [`HubModelSummaryDto`].
HubModelSummaryDto parseHubModelSummaryFromJson(Map<String, dynamic> entry) {
  final String repoId =
      (entry['repo_id'] ?? entry['id'] ?? '').toString().trim();
  final int slash = repoId.indexOf('/');
  final String author = (entry['author'] as String?) ??
      (slash >= 0 ? repoId.substring(0, slash) : repoId);
  final String modelName = (entry['model_name'] as String?) ??
      (slash >= 0 ? repoId.substring(slash + 1) : repoId);
  final List<String> tags = (entry['tags'] is List)
      ? (entry['tags'] as List<dynamic>).whereType<String>().toList()
      : const <String>[];
  final String rawCompat =
      (entry['compatibility_kind'] ?? entry['compatibility'] ?? '').toString();
  return HubModelSummaryDto(
    repoId: repoId,
    author: author,
    modelName: modelName,
    downloads: (entry['downloads'] as num?)?.toInt() ?? 0,
    likes: (entry['likes'] as num?)?.toInt() ?? 0,
    trendingScore: (entry['trending_score'] as num?)?.toDouble() ??
        (entry['trendingScore'] as num?)?.toDouble() ??
        0.0,
    optimalScore: WebGpuWorkerCatalogueMapper.extractOptimalScore(entry),
    parameterCount: (entry['parameter_count'] as num?)?.toInt(),
    formattedParams: (entry['formatted_params'] as String?) ?? 'Unknown',
    estimatedDiskBytes: (entry['estimated_disk_bytes'] as num?)?.toInt(),
    quantizationHint: entry['quantization_hint'] as String?,
    pipelineTag: entry['pipeline_tag'] as String?,
    tags: tags,
    lastModified: (entry['last_modified'] as String?) ??
        (entry['lastModified'] as String?),
    isPinnedOfficial: (entry['is_pinned_official'] as bool?) ?? false,
    compatibilityKind: parseCompatibilityKind(rawCompat),
    compatibilityDetail: (entry['compatibility_detail'] as String?) ?? '',
  );
}

/// Parses a string into a typed [`FlmCompatibilityKindDto`].
FlmCompatibilityKindDto parseCompatibilityKind(String rawKind) {
  return switch (rawKind.trim()) {
    'Supported' || 'supported' => FlmCompatibilityKindDto.supported,
    'SupportedQuantized' ||
    'supported_quantized' ||
    'supportedQuantized' =>
      FlmCompatibilityKindDto.supportedQuantized,
    'InspectRequired' ||
    'inspect_required' ||
    'inspectRequired' =>
      FlmCompatibilityKindDto.inspectRequired,
    _ => FlmCompatibilityKindDto.unsupported,
  };
}

/// Default implementation of [inspectHuggingfaceRepoCompatibility] dispatching through native catalogue FFI (`L168.A.2`).
Future<FlmCompatibilityKindDto> defaultInspectHuggingfaceRepoCompatibility({
  required String repoId,
  String? hubEndpoint,
  String? hubTokenEnv,
}) async {
  if (!RustLib.instance.initialized) {
    throw StateError('RustLib is not initialized.');
  }
  try {
    final List<HubModelSummaryDto> matches = await frb_model.searchHubModels(
      req: HubSearchRequestDto(
        query: repoId,
        limit: 1,
        compatibleOnly: false,
        includePinned: true,
        hubEndpoint: hubEndpoint,
        hubTokenEnv: hubTokenEnv,
      ),
    );
    if (matches.isNotEmpty) {
      return matches.first.compatibilityKind;
    }
  } on Object {
    // Fall through to native C-FFI catalogue dispatch.
  }
  final String payload = jsonEncode(<String, Object?>{
    'op': 'inspect_repo_compatibility',
    'repo_id': repoId,
  });
  final String rawJson =
      DynamicLibraryChatRuntimeService.instance.dispatchCatalogueRpc(payload);
  if (rawJson.trim().isEmpty) {
    throw StateError(
      'Native FFI inspect_huggingface_repo_compatibility returned empty payload for "$repoId".',
    );
  }
  final Object? decoded = jsonDecode(rawJson);
  final String rawKind = switch (decoded) {
    String s => s,
    Map<String, dynamic> m =>
      (m['compatibility_kind'] ?? m['kind'] ?? '').toString(),
    _ => '',
  };
  return parseCompatibilityKind(rawKind);
}

/// Default implementation of [downloadModelWithOptions] dispatching to native model API.
Stream<DownloadProgress> defaultDownloadModelWithOptions({
  required String id,
  String? hubTokenEnv,
  String? hubEndpoint,
}) {
  return frb_model.downloadModelWithOptions(
    id: id,
    hubTokenEnv: hubTokenEnv,
    hubEndpoint: hubEndpoint,
  );
}

/// Default implementation of [cancelDownload] dispatching to native model API.
Future<bool> defaultCancelDownload({required String id}) =>
    frb_model.cancelDownload(id: id);
