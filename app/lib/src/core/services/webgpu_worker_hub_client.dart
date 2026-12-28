import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart' show debugPrint;

import '../../features/model/providers/hf_browser_download_notifier.dart';
import '../../rust/api/dto.dart';
import '../../rust/api/mirror/ids.dart';
import '../../rust/api/mirror/models.dart';
import '../constants/app_constants.dart';
import '../utils/safe_async_helpers.dart';
import 'web_worker_transport.dart';
import 'webgpu_worker_catalogue_mapper.dart';
import 'webgpu_worker_protocol.dart';
import 'webgpu_worker_providers.dart' show WebGpuWorkerException;
import 'webgpu_worker_store_codec.dart';

/// Strongly-typed wire client for live browser Hugging Face Hub discovery (`search_hub_models`),
/// active/completed worker subagent snapshots (`list_agents`), and ephemeral `/btw` side questions.
abstract final class WebGpuWorkerHubClient {
  static const String rpcSearchHubModels = 'search_hub_models';
  static const Duration hubSearchTimeout = Duration(seconds: 60);
  static const Duration subagentQueryTimeout = Duration(seconds: 15);

  static const String _keyModels = 'models';
  static const String _keyError = 'error';
  static const String _keyQuery = 'query';
  static const String _keyAuthor = 'author';
  static const String _keySizeBucket = 'size_bucket';
  static const String _keyModalityFilter = 'modality_filter';
  static const String _keySort = 'sort';
  static const String _keyLimit = 'limit';
  static const String _keyCompatibleOnly = 'compatible_only';
  static const String _keyIncludePinned = 'include_pinned';
  static const String _keyHfToken = 'hf_token';
  static const String _keyBaseUrl = 'base_url';
  static const String _modalityAll = 'all';
  static const String _kTrailingSlash = '/';
  static const Set<String> _kOfficialHubEndpoints = <String>{
    'https://huggingface.co',
    'https://www.huggingface.co',
  };

  /// Normalizes a Hub base URL override, mapping empty values and explicit
  /// official `https://huggingface.co` / `https://www.huggingface.co` endpoints
  /// (with optional trailing `/`) to `null` so Rust supplemental fan-out runs.
  static String? normalizeHubBaseUrl(String? raw) {
    final String? cleaned = _nonEmptyOrNull(raw);
    if (cleaned == null) {
      return null;
    }
    String stripped = cleaned;
    while (stripped.endsWith(_kTrailingSlash)) {
      stripped = stripped.substring(0, stripped.length - 1);
    }
    if (stripped.isEmpty ||
        _kOfficialHubEndpoints.contains(stripped.toLowerCase())) {
      return null;
    }
    return stripped;
  }

  static const String _tagContextLenPrefix = 'context_len:';
  static const String _tagModelTypePrefix = 'model_type:';
  static const String _tagLicensePrefix = 'license:';
  static const String _tagBaseModelPrefix = 'base_model:';
  static const String _tagShardsPrefix = 'shards:';
  static const String _tagCardSummaryPrefix = 'card_summary:';

  static const String _toolListAgents = 'list_agents';
  static const String _keyAgents = 'agents';
  static const String _keyAgentId = 'agent_id';
  static const String _keyRole = 'role';
  static const String _keyStatus = 'status';
  static const String _keySummary = 'summary';
  static const String _keyLastOutput = 'last_output';
  static const String _keyParentId = 'parent_id';
  static const String _keyElapsedMs = 'elapsed_ms';
  static const String _defaultSubagentRole = 'subagent';
  static const String _btwSessionMarker = ':btw:';
  static const String _btwSystemInstruction =
      'Answer the side question concisely in plain text without calling tools.';

  /// Queries `WorkerHost` `search_hub_models` and decodes strongly-typed [WebHubModelCardWire] entries.
  static Future<List<WebHubModelCardWire>> fetchCards({
    required WebWorkerRpcTransport transport,
    required int requestId,
    String? query,
    String? author,
    required String sizeBucket,
    String modalityFilter = _modalityAll,
    required String sort,
    required int limit,
    required bool compatibleOnly,
    required bool includePinned,
    String? hfToken,
    String? baseUrl,
    Duration timeout = hubSearchTimeout,
  }) async {
    try {
      return await _fetchCardsOnce(
        transport: transport,
        requestId: requestId,
        query: query,
        author: author,
        sizeBucket: sizeBucket,
        modalityFilter: modalityFilter,
        sort: sort,
        limit: limit,
        compatibleOnly: compatibleOnly,
        includePinned: includePinned,
        hfToken: hfToken,
        baseUrl: baseUrl,
        timeout: timeout,
      );
    } on WebGpuWorkerException catch (err) {
      if (sort.trim().toLowerCase() == HubSortOrderDto.optimal.wireKey &&
          err.error.toLowerCase().contains('invalid hub search sort order')) {
        debugPrint(
          '[WebGpuWorkerHubClient] Worker binary does not recognize sort="optimal"; retrying with "trending".',
        );
        return _fetchCardsOnce(
          transport: transport,
          requestId: requestId + 1000000,
          query: query,
          author: author,
          sizeBucket: sizeBucket,
          modalityFilter: modalityFilter,
          sort: HubSortOrderDto.trending.wireKey,
          limit: limit,
          compatibleOnly: compatibleOnly,
          includePinned: includePinned,
          hfToken: hfToken,
          baseUrl: baseUrl,
          timeout: timeout,
        );
      }
      rethrow;
    }
  }

  static Future<List<WebHubModelCardWire>> _fetchCardsOnce({
    required WebWorkerRpcTransport transport,
    required int requestId,
    String? query,
    String? author,
    required String sizeBucket,
    String modalityFilter = _modalityAll,
    required String sort,
    required int limit,
    required bool compatibleOnly,
    required bool includePinned,
    String? hfToken,
    String? baseUrl,
    Duration timeout = hubSearchTimeout,
  }) async {
    final Completer<Map<String, dynamic>> replyCompleter =
        Completer<Map<String, dynamic>>();
    final StreamSubscription<Map<String, dynamic>> replySub =
        transport.responses.listen(
      (Map<String, dynamic> msg) {
        final Object? rawReqId = msg[WebGpuWorkerStoreCodec.wireKeyRequestId];
        if (rawReqId is! num || rawReqId.toInt() != requestId) {
          return;
        }
        final Object? rawType = msg[WebGpuWorkerStoreCodec.wireKeyType];
        if (rawType == WebGpuWorkerStoreCodec.respHubModelsList ||
            rawType == WebGpuWorkerStoreCodec.respError) {
          if (!replyCompleter.isCompleted) {
            replyCompleter.complete(msg);
          }
        }
      },
      onError: (Object err, StackTrace st) {
        if (!replyCompleter.isCompleted) {
          replyCompleter.completeError(err, st);
        }
      },
      onDone: () {
        if (!replyCompleter.isCompleted) {
          replyCompleter.completeError(
            WebGpuWorkerException(
              requestId: requestId,
              error: 'Worker response stream closed before Hub search reply',
            ),
          );
        }
      },
    );

    final String? cleanQuery = _nonEmptyOrNull(query);
    final String? cleanAuthor = _nonEmptyOrNull(author);
    final String? cleanToken = _nonEmptyOrNull(hfToken);
    final String? cleanBaseUrl = normalizeHubBaseUrl(baseUrl);
    final Map<String, dynamic> msg;
    try {
      await transport.sendRequestJson(<String, Object?>{
        WebGpuWorkerStoreCodec.wireKeyType: rpcSearchHubModels,
        WebGpuWorkerStoreCodec.wireKeyRequestId: requestId,
        if (cleanQuery != null) _keyQuery: cleanQuery,
        if (cleanAuthor != null) _keyAuthor: cleanAuthor,
        _keySizeBucket: sizeBucket,
        _keyModalityFilter: modalityFilter,
        _keySort: sort,
        _keyLimit: limit,
        _keyCompatibleOnly: compatibleOnly,
        _keyIncludePinned: includePinned,
        if (cleanToken != null) _keyHfToken: cleanToken,
        if (cleanBaseUrl != null) _keyBaseUrl: cleanBaseUrl,
      });
      msg = await replyCompleter.future.timeout(timeout);
    } finally {
      await cancelSubscriptionSafely(replySub, tag: 'WebGpuWorkerHubClient');
    }
    final Object? rawType = msg[WebGpuWorkerStoreCodec.wireKeyType];
    if (rawType == WebGpuWorkerStoreCodec.respError) {
      final String errMsg = msg[_keyError] is String
          ? msg[_keyError] as String
          : 'Hub search worker RPC failed';
      throw WebGpuWorkerException(requestId: requestId, error: errMsg);
    }
    final Object? rawModels = msg[_keyModels];
    final List<WebHubModelCardWire> cards = <WebHubModelCardWire>[];
    if (rawModels is List<Object?>) {
      for (final Object? entry in rawModels) {
        if (entry is Map<String, dynamic>) {
          final WebHubModelCardWire? card =
              WebHubModelCardWire.tryFromJson(entry);
          if (card != null) {
            cards.add(card);
          }
        }
      }
    }
    return cards;
  }

  /// Executes [HubSearchRequestDto] against the WebGPU Worker and maps cards to [HubModelSummaryDto].
  static Future<List<HubModelSummaryDto>> searchHubModels({
    required WebWorkerRpcTransport transport,
    required int requestId,
    required HubSearchRequestDto request,
    String? fallbackBaseUrl,
    String? hfToken,
    Duration timeout = hubSearchTimeout,
  }) async {
    final String? explicitEndpoint = _nonEmptyOrNull(request.hubEndpoint);
    final String? endpoint = explicitEndpoint != null
        ? normalizeHubBaseUrl(explicitEndpoint)
        : normalizeHubBaseUrl(fallbackBaseUrl);
    final List<WebHubModelCardWire> cards = await fetchCards(
      transport: transport,
      requestId: requestId,
      query: request.query,
      author: request.author,
      sizeBucket: request.sizeBucket.cliKey,
      sort: request.sort.wireKey,
      limit: request.limit,
      compatibleOnly: request.compatibleOnly,
      includePinned: request.includePinned,
      hfToken: hfToken,
      baseUrl: endpoint,
      timeout: timeout,
    );
    return cards
        .map((WebHubModelCardWire c) => c.toSummaryDto())
        .toList(growable: false);
  }

  /// Queries worker `list_agents` and merges live/completed subagents with [localRuns].
  static Future<List<RunSnapshot>> mergeWorkerSubagentRuns({
    required List<RunSnapshot> localRuns,
    required Future<Map<String, Object?>> Function(
      String name,
      Map<String, Object?> args,
    ) executeToolCall,
  }) async {
    Map<String, Object?> response;
    try {
      response = await executeToolCall(
        _toolListAgents,
        const <String, Object?>{'include_completed': true},
      ).timeout(subagentQueryTimeout);
    } on Object catch (error) {
      debugPrint('[WebGpuWorkerHubClient] list_agents poll skipped: $error');
      return localRuns;
    }
    final List<Map<String, dynamic>> rawAgents = _extractAgentsList(response);
    if (rawAgents.isEmpty) {
      return localRuns;
    }
    final Set<String> seenIds = <String>{
      for (final RunSnapshot r in localRuns) r.id.field0,
    };
    final List<RunSnapshot> merged = List<RunSnapshot>.of(localRuns);
    for (final Map<String, dynamic> agent in rawAgents) {
      final RunSnapshot? snap = _agentMapToRunSnapshot(agent);
      if (snap != null && seenIds.add(snap.id.field0)) {
        merged.add(snap);
      }
    }
    return merged;
  }

  /// Runs a non-mutating ephemeral `/btw` side question on an isolated session ID.
  static Future<String> runEphemeralBtw({
    required WebWorkerRpcTransport transport,
    required int requestId,
    required String convId,
    required String question,
    required List<Map<String, String>> priorHistory,
    required SamplingParameters sampling,
  }) async {
    final List<Map<String, String>> messages = <Map<String, String>>[
      ...priorHistory,
      <String, String>{
        'id': 'btw_q_$requestId',
        'role': 'user',
        'content': '$_btwSystemInstruction\n\nQuestion: $question',
      },
    ];
    final StringBuffer answer = StringBuffer();
    final Completer<String> done = Completer<String>();
    late final StreamSubscription<Map<String, dynamic>> sub;
    sub = transport.responses.listen(
      (Map<String, dynamic> msg) {
        final Object? rawReqId = msg[WebGpuWorkerStoreCodec.wireKeyRequestId];
        if (rawReqId is! num || rawReqId.toInt() != requestId) {
          return;
        }
        final Object? type = msg[WebGpuWorkerStoreCodec.wireKeyType];
        if (type == 'token' && msg['text'] is String) {
          answer.write(msg['text'] as String);
        } else if (type == 'finish') {
          if (!done.isCompleted) {
            done.complete(answer.toString().trim());
          }
        } else if (type == WebGpuWorkerStoreCodec.respError) {
          final String err = msg[_keyError] is String
              ? msg[_keyError] as String
              : 'Ephemeral /btw generation failed';
          if (!done.isCompleted) {
            done.completeError(
              WebGpuWorkerException(requestId: requestId, error: err),
            );
          }
        }
      },
      onError: (Object err, StackTrace st) {
        if (!done.isCompleted) {
          done.completeError(err, st);
        }
      },
    );
    try {
      await transport.sendRequestJson(
        WebGpuWorkerProtocol.buildGeneratePayload(
          requestId: requestId,
          messages: WebGpuWorkerProtocol.buildWorkerChatMessages(
            messages,
            requestId,
          ),
          sampling: sampling,
          maxTokens: AppConstants.ephemeralBtwMaxTokens,
          sessionId: '$convId$_btwSessionMarker$requestId',
        ),
      );
      return await done.future;
    } finally {
      await sub.cancel();
    }
  }

  static List<Map<String, dynamic>> _extractAgentsList(
    Map<String, Object?> raw,
  ) {
    Object? candidate = raw[_keyAgents];
    if (candidate == null && raw['result'] is Map<String, dynamic>) {
      candidate = (raw['result'] as Map<String, dynamic>)[_keyAgents];
    }
    if (candidate == null && raw['output'] is String) {
      try {
        final Object? parsed = jsonDecode(raw['output'] as String);
        if (parsed is Map<String, dynamic>) {
          candidate = parsed[_keyAgents];
        } else if (parsed is List<Object?>) {
          candidate = parsed;
        }
      } on FormatException catch (err) {
        debugPrint('[WebGpuWorkerHubClient] non-JSON list_agents output: $err');
      }
    }
    if (candidate is! List<Object?>) {
      return const <Map<String, dynamic>>[];
    }
    return <Map<String, dynamic>>[
      for (final Object? item in candidate)
        if (item is Map<String, dynamic>) item,
    ];
  }

  static RunSnapshot? _agentMapToRunSnapshot(Map<String, dynamic> agent) {
    final String? id = _nonEmptyOrNull(
      (agent[_keyAgentId] ?? agent['subagent_id'] ?? agent['id']) as String?,
    );
    if (id == null) {
      return null;
    }
    final String role =
        _nonEmptyOrNull(agent[_keyRole] as String?) ?? _defaultSubagentRole;
    final String rawStatus =
        ((agent[_keyStatus] ?? agent['state']) as String? ?? '')
            .trim()
            .toLowerCase();
    final String? summary = _nonEmptyOrNull(
      (agent[_keySummary] ?? agent[_keyLastOutput] ?? agent['error'])
          as String?,
    );
    final RunStatus status = switch (rawStatus) {
      'completed' || 'succeeded' || 'done' => const RunStatus.completed(),
      'failed' || 'error' => RunStatus.failed(
          reason: summary ?? 'Subagent failed',
        ),
      'cancelled' ||
      'cancelled_by_user' ||
      'stopped' =>
        const RunStatus.stopped(),
      'paused' || 'yielded' => const RunStatus.yielded(),
      'queued' || 'pending' => const RunStatus.queued(position: 0),
      _ => const RunStatus.running(),
    };
    final String? parentId = _nonEmptyOrNull(agent[_keyParentId] as String?);
    final int elapsedMs =
        agent[_keyElapsedMs] is num ? (agent[_keyElapsedMs] as num).toInt() : 0;
    final int nowSec = DateTime.now().millisecondsSinceEpoch ~/ 1000;
    final int createdSec = elapsedMs > 0
        ? (nowSec - (elapsedMs ~/ 1000)).clamp(0, nowSec)
        : nowSec;
    final int promptTokens = agent['prompt_tokens'] is num
        ? (agent['prompt_tokens'] as num).toInt()
        : 0;
    final int completionTokens = agent['completion_tokens'] is num
        ? (agent['completion_tokens'] as num).toInt()
        : 0;
    return RunSnapshot(
      id: RunId(field0: id),
      spec: RunSpec(
        conversation: ConversationId(field0: parentId ?? id),
        branch: const BranchId(field0: 'main'),
        model: ModelRef(
          backend: 'webgpu',
          model: role,
        ),
        priority: RunPriority.background,
        mode: SessionExecutionMode.standard,
        parent: parentId != null ? RunId(field0: parentId) : null,
      ),
      status: status,
      createdAt: BigInt.from(createdSec),
      updatedAt: BigInt.from(nowSec),
      promptTokens: promptTokens,
      completionTokens: completionTokens,
      error: status is RunStatus_Failed ? summary : null,
    );
  }

  static String? _nonEmptyOrNull(String? value) {
    if (value == null) return null;
    final String trimmed = value.trim();
    return trimmed.isEmpty ? null : trimmed;
  }
}

/// Strongly-typed Dart mirror of `crates/flm-web/src/worker/worker_hub_search.rs::WebHubModelCard`.
final class WebHubModelCardWire {
  final String repoId;
  final String modelName;
  final String author;
  final int? parameterCount;
  final String formattedParams;
  final String formattedParamsWithActive;
  final int? estimatedDiskBytes;
  final String? formattedDiskSize;
  final String? quantization;
  final int? contextLength;
  final String? formattedContextLength;
  final int? shardCount;
  final String? architecture;
  final String? license;
  final String? cardSummary;
  final String? baseModel;
  final int downloads;
  final int likes;
  final double trendingScore;
  final double? optimalScore;
  final String? ageLabel;
  final String? lastModified;
  final String? pipelineTag;
  final bool supportsVision;
  final bool supportsAudio;
  final bool supportsVideo;
  final bool supportsThinking;
  final bool supportsTools;
  final bool isCompatible;
  final String compatibilityLabel;
  final bool isPinned;
  final List<String> tags;

  const WebHubModelCardWire({
    required this.repoId,
    required this.modelName,
    required this.author,
    required this.parameterCount,
    required this.formattedParams,
    required this.formattedParamsWithActive,
    required this.estimatedDiskBytes,
    required this.formattedDiskSize,
    required this.quantization,
    required this.contextLength,
    required this.formattedContextLength,
    required this.shardCount,
    required this.architecture,
    required this.license,
    required this.cardSummary,
    required this.baseModel,
    required this.downloads,
    required this.likes,
    required this.trendingScore,
    this.optimalScore,
    required this.ageLabel,
    required this.lastModified,
    required this.pipelineTag,
    required this.supportsVision,
    required this.supportsAudio,
    required this.supportsVideo,
    required this.supportsThinking,
    required this.supportsTools,
    required this.isCompatible,
    required this.compatibilityLabel,
    required this.isPinned,
    required this.tags,
  });

  static WebHubModelCardWire? tryFromJson(Map<String, dynamic> json) {
    final Object? rawRepo = json['repo_id'];
    if (rawRepo is! String || rawRepo.trim().isEmpty) {
      return null;
    }
    final String repoId = rawRepo.trim();
    final String modelName = json['model_name'] is String &&
            (json['model_name'] as String).trim().isNotEmpty
        ? (json['model_name'] as String).trim()
        : repoId.split('/').last;
    final String author = json['author'] is String
        ? (json['author'] as String).trim()
        : (repoId.contains('/') ? repoId.split('/').first : '');
    final String formattedParams = json['formatted_params'] is String
        ? json['formatted_params'] as String
        : '';
    final String formattedParamsWithActive =
        json['formatted_params_with_active'] is String
            ? json['formatted_params_with_active'] as String
            : formattedParams;
    final List<String> tags = json['tags'] is List<Object?>
        ? (json['tags'] as List<Object?>)
            .whereType<String>()
            .toList(growable: false)
        : const <String>[];
    return WebHubModelCardWire(
      repoId: repoId,
      modelName: modelName,
      author: author,
      parameterCount: (json['parameter_count'] as num?)?.toInt(),
      formattedParams: formattedParams,
      formattedParamsWithActive: formattedParamsWithActive,
      estimatedDiskBytes: (json['estimated_disk_bytes'] as num?)?.toInt(),
      formattedDiskSize: _optStr(json['formatted_disk_size']),
      quantization: _optStr(json['quantization']),
      contextLength: (json['context_length'] as num?)?.toInt(),
      formattedContextLength: _optStr(json['formatted_context_length']),
      shardCount: (json['shard_count'] as num?)?.toInt(),
      architecture: _optStr(json['architecture']),
      license: _optStr(json['license']),
      cardSummary: _optStr(json['card_summary']),
      baseModel: _optStr(json['base_model']),
      downloads: (json['downloads'] as num?)?.toInt() ?? 0,
      likes: (json['likes'] as num?)?.toInt() ?? 0,
      trendingScore: (json['trending_score'] as num?)?.toDouble() ?? 0.0,
      optimalScore: WebGpuWorkerCatalogueMapper.extractOptimalScore(json),
      ageLabel: _optStr(json['age_label']),
      lastModified: _optStr(json['last_modified']),
      pipelineTag: _optStr(json['pipeline_tag']),
      supportsVision: json['supports_vision'] == true,
      supportsAudio: json['supports_audio'] == true,
      supportsVideo: json['supports_video'] == true,
      supportsThinking: json['supports_thinking'] == true,
      supportsTools: json['supports_tools'] == true,
      isCompatible: json['is_compatible'] != false,
      compatibilityLabel: _optStr(json['compatibility_label']) ?? '',
      isPinned: json['is_pinned'] == true,
      tags: tags,
    );
  }

  HubModelSummaryDto toSummaryDto() {
    final List<String> enrichedTags = List<String>.of(tags);
    void ensureTag(String prefix, String? value) {
      if (value == null || value.isEmpty) return;
      if (!enrichedTags.any((String t) => t.startsWith(prefix))) {
        enrichedTags.add('$prefix$value');
      }
    }

    ensureTag(
      WebGpuWorkerHubClient._tagContextLenPrefix,
      contextLength?.toString(),
    );
    ensureTag(WebGpuWorkerHubClient._tagModelTypePrefix, architecture);
    ensureTag(WebGpuWorkerHubClient._tagLicensePrefix, license);
    ensureTag(WebGpuWorkerHubClient._tagBaseModelPrefix, baseModel);
    ensureTag(WebGpuWorkerHubClient._tagShardsPrefix, shardCount?.toString());
    ensureTag(WebGpuWorkerHubClient._tagCardSummaryPrefix, cardSummary);

    final FlmCompatibilityKindDto compat = !isCompatible
        ? FlmCompatibilityKindDto.unsupported
        : (quantization != null
            ? FlmCompatibilityKindDto.supportedQuantized
            : FlmCompatibilityKindDto.supported);

    return HubModelSummaryDto(
      repoId: repoId,
      author: author,
      modelName: modelName,
      downloads: downloads,
      likes: likes,
      trendingScore: trendingScore,
      optimalScore: optimalScore,
      formattedParams: formattedParams,
      estimatedDiskBytes: estimatedDiskBytes,
      supportsVision: supportsVision,
      supportsAudio: supportsAudio,
      supportsVideo: supportsVideo,
      supportsThinking: supportsThinking,
      supportsTools: supportsTools,
      deviceFitBadge: formattedDiskSize ?? '',
      compatibilityBadge: compatibilityLabel,
      isPinnedOfficial: isPinned,
      parameterCount: parameterCount,
      quantizationHint: quantization,
      pipelineTag: pipelineTag,
      tags: enrichedTags,
      lastModified: lastModified,
      compatibilityKind: compat,
    );
  }

  HfHubModelEntry toBrowserEntry() {
    String? activeParams;
    final int parenStart = formattedParamsWithActive.indexOf('(');
    final int activeIdx = formattedParamsWithActive.indexOf(' active)');
    if (parenStart > 0 && activeIdx > parenStart) {
      activeParams =
          formattedParamsWithActive.substring(parenStart + 1, activeIdx).trim();
    }
    final int ageDays = _estimateAgeDays(lastModified);
    final List<String> badgeParts = <String>[
      if (formattedDiskSize != null) formattedDiskSize!,
      if (quantization != null) quantization!,
    ];
    return HfHubModelEntry(
      repoId: repoId,
      modelName: modelName,
      formattedParams: formattedParams,
      activeParams: activeParams,
      architecture: architecture,
      quantization: quantization,
      diskBytes: estimatedDiskBytes ?? 0,
      contextLengthLabel: formattedContextLength,
      license: license,
      summary: cardSummary,
      likes: likes,
      downloads: downloads,
      trendingScore: trendingScore,
      optimalScore: optimalScore,
      releaseAgeLabel: ageLabel ?? '',
      releaseAgeDays: ageDays,
      supportsVision: supportsVision,
      supportsAudio: supportsAudio,
      supportsVideo: supportsVideo,
      supportsThinking: supportsThinking,
      supportsTools: supportsTools,
      deviceFitBadge: badgeParts.join(' · '),
    );
  }

  static int _estimateAgeDays(String? iso) {
    if (iso == null || iso.isEmpty) return 9999;
    final DateTime? parsed = DateTime.tryParse(iso);
    if (parsed == null) return 9999;
    final int diff = DateTime.now().toUtc().difference(parsed.toUtc()).inDays;
    return diff < 0 ? 0 : diff;
  }

  static String? _optStr(Object? raw) {
    if (raw is! String) return null;
    final String trimmed = raw.trim();
    return trimmed.isEmpty ? null : trimmed;
  }
}
