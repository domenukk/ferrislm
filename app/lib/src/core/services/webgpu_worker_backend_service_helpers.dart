part of 'webgpu_worker_backend_service.dart';

const String _kCloudModelPrefix = 'cloud:';
const Duration _kDeleteOpfsModelTimeout =
    WebGpuWorkerProtocol.cachedModelsListTimeout;
const Duration _kInitializeModelTimeout = Duration(seconds: 60);
const String _kDefaultInitFailureError = 'WebGPU engine initialization failed';
const String _kWireRequestIdKey = 'request_id';
const String _kWireModelNameKey = 'model_name';
const String _kWildcardTool = '*';
const String _kHfBaseUrlQueryParam = 'hf_base_url';
const String _kHfBaseUrlOriginAlias = 'origin';

/// Canonical wire keys for browser cross-trajectory wakeup broadcasts and OPFS queue drains.
enum WebTrajectoryWakeupWireKey {
  eventType('trajectory_wakeup_enqueued'),
  typeField('type'),
  enqueuedTurns('enqueued_turns'),
  isLeader('is_leader'),
  queueId('id'),
  conversationId('conversation_id'),
  promptText('text'),
  queuedAtMs('queued_at_ms'),
  dequeueTurnOp('chat_store_dequeue_turn');

  const WebTrajectoryWakeupWireKey(this.wireName);

  final String wireName;
}

/// Strongly-typed wakeup turn enqueued into OPFS by a background scheduled script or subagent.
class WebTrajectoryWakeupTurn {
  final String queueId;
  final String conversationId;
  final String promptText;
  final int queuedAtMs;
  final bool isLeader;

  const WebTrajectoryWakeupTurn({
    required this.queueId,
    required this.conversationId,
    required this.promptText,
    required this.queuedAtMs,
    required this.isLeader,
  });

  static WebTrajectoryWakeupTurn? tryFromWire(
    Object? raw, {
    required bool isLeader,
  }) {
    if (raw is! Map) return null;
    final String queueId =
        (raw[WebTrajectoryWakeupWireKey.queueId.wireName] ?? '')
            .toString()
            .trim();
    final String conversationId =
        (raw[WebTrajectoryWakeupWireKey.conversationId.wireName] ?? '')
            .toString()
            .trim();
    final String promptText =
        (raw[WebTrajectoryWakeupWireKey.promptText.wireName] ?? '').toString();
    if (queueId.isEmpty || conversationId.isEmpty || promptText.isEmpty) {
      return null;
    }
    final Object? rawTs = raw[WebTrajectoryWakeupWireKey.queuedAtMs.wireName];
    final int queuedAtMs = rawTs is int
        ? rawTs
        : (rawTs is num
            ? rawTs.toInt()
            : DateTime.now().millisecondsSinceEpoch);
    return WebTrajectoryWakeupTurn(
      queueId: queueId,
      conversationId: conversationId,
      promptText: promptText,
      queuedAtMs: queuedAtMs,
      isLeader: isLeader,
    );
  }
}

/// Download cancellation/deletion, live Hub discovery, ephemeral `/btw`, and
/// slash-command delegation helpers for [WebGpuWorkerBackendService].
extension _WebGpuWorkerBackendServiceHelpersExt on WebGpuWorkerBackendService {
  static String? _normalizeHubCredentialValue(String? raw) {
    final String? trimmed = raw?.trim();
    return (trimmed == null || trimmed.isEmpty) ? null : trimmed;
  }

  void _attachHubCredentialsHydrationImpl(Future<void> future) {
    late final Future<void> tracked;
    tracked = future.whenComplete(() {
      if (identical(_hubCredentialsHydrationFuture, tracked)) {
        _hubCredentialsHydrationFuture = null;
      }
    });
    _hubCredentialsHydrationFuture = tracked;
  }

  Future<void> _ensureHubCredentialsHydratedImpl() async {
    Future<void>? pending = _hubCredentialsHydrationFuture;
    if (pending == null) {
      final Future<void> Function()? starter = _hubCredentialsHydrationStarter;
      if (starter == null) return;
      _hubCredentialsHydrationStarter = null;
      _attachHubCredentialsHydrationImpl(starter());
      pending = _hubCredentialsHydrationFuture;
      if (pending == null) return;
    }
    try {
      await pending;
    } on Object catch (err, st) {
      debugPrint(
        '[WebGpuWorkerBackendService] Hub credential hydration failed: $err\n$st',
      );
    }
  }

  void _updateHubCredentialsImpl({
    String? endpoint,
    String? hfToken,
    required bool updateEndpoint,
    required bool updateHfToken,
  }) {
    if (updateEndpoint) {
      _hubEndpointRevision++;
      configuredHubEndpoint = _normalizeHubCredentialValue(endpoint);
    }
    if (updateHfToken) {
      _hubTokenRevision++;
      configuredHfToken = _normalizeHubCredentialValue(hfToken);
    }
  }

  String? _resolveEffectiveHfToken(String? explicitToken) =>
      _normalizeHubCredentialValue(explicitToken) ??
      _normalizeHubCredentialValue(configuredHfToken);

  String? _resolveEffectiveHubBaseUrlImpl() {
    final String? explicit = _normalizeHubCredentialValue(hubBaseUrl);
    if (explicit != null) return explicit;
    if (kIsWeb) {
      final String? qp = _normalizeHubCredentialValue(
        Uri.base.queryParameters[_kHfBaseUrlQueryParam],
      );
      if (qp != null) {
        return qp == _kHfBaseUrlOriginAlias ? Uri.base.origin : qp;
      }
    }
    return WebGpuWorkerHubClient.normalizeHubBaseUrl(configuredHubEndpoint);
  }

  static bool _matchesNormalizedRepo(String a, String b) {
    final String normA = WebGpuWorkerBackendService.resolveHubRepo(a).trim();
    final String normB = WebGpuWorkerBackendService.resolveHubRepo(b).trim();
    return normA.isNotEmpty && normA.toLowerCase() == normB.toLowerCase();
  }

  String? _conversationPresetId(String convId) {
    for (final ConversationSummary summary in _convStore.conversations) {
      if (summary.id.field0 == convId) {
        return summary.preset.field0;
      }
    }
    return null;
  }

  bool? _presetDefaultEnableThinking(String convId) {
    final String? preset = _conversationPresetId(convId);
    if (preset == null) return null;
    final String normalizedPreset = preset.trim().toLowerCase().replaceAll(
          WebGpuWorkerBackendService._presetHyphenSeparator,
          WebGpuWorkerBackendService._presetUnderscoreSeparator,
        );
    return WebGpuWorkerBackendService._thinkingEnabledPresetIds
            .contains(normalizedPreset)
        ? true
        : null;
  }

  EffectiveTurnProfile _resolveTurnProfile({
    required String convId,
    required String modelId,
    double? explicitTemperature,
    double? explicitTopP,
    int? explicitMaxTokens,
    bool? explicitEnableThinking,
  }) {
    final String? convPreset = _conversationPresetId(convId);
    final EffectiveTurnProfileConfig? cfg = profileConfig;
    if (cfg != null) {
      final EffectiveTurnProfile resolved = cfg.resolve(
        modelId: modelId,
        presetId: convPreset,
        explicitEnableThinking: explicitEnableThinking,
        explicitTemperature: explicitTemperature,
        explicitTopP: explicitTopP,
        explicitMaxOutputTokens: explicitMaxTokens,
      );
      final String? explicitSys = systemPrompt?.trim();
      if (explicitSys != null &&
          explicitSys.isNotEmpty &&
          resolved.systemPrompt == null) {
        return EffectiveTurnProfile(
          systemPrompt: explicitSys,
          temperature: resolved.temperature,
          topP: resolved.topP,
          topK: resolved.topK,
          maxOutputTokens: resolved.maxOutputTokens,
          seed: resolved.seed,
          enableThinking: resolved.enableThinking,
        );
      }
      return resolved;
    }
    final String? explicitSys = systemPrompt?.trim();
    return EffectiveTurnProfile(
      systemPrompt:
          (explicitSys != null && explicitSys.isNotEmpty) ? explicitSys : null,
      temperature: explicitTemperature ?? sampling.temperature,
      topP: explicitTopP ?? sampling.topP,
      topK: sampling.topK,
      maxOutputTokens: explicitMaxTokens ??
          sampling.maxOutputTokens ??
          ConfigSamplingSectionDto.defaultOutputCap,
      seed: sampling.seed,
      enableThinking:
          explicitEnableThinking ?? _presetDefaultEnableThinking(convId),
    );
  }

  Future<void> _ensureModelAndContextLoaded(String targetModel) async {
    final int targetCtx = _effectiveTargetMaxContextLength;
    final bool needsContextReload = _initializedMaxContextLength != null
        ? _initializedMaxContextLength != targetCtx
        : configuredTargetMaxContextLength != null;
    if (_initializedModelId != targetModel || needsContextReload) {
      await loadModel(targetModel, maxContextLength: targetCtx);
    }
  }

  void _setToolRequiresApprovalImpl(String toolName, bool required) {
    final String norm = toolName.trim().toLowerCase();
    if (norm.isEmpty) return;
    if (required) {
      _toolsExemptFromApproval.remove(norm);
      _toolsRequiringApproval.add(norm);
    } else {
      _toolsRequiringApproval.remove(norm);
      _toolsExemptFromApproval.add(norm);
    }
  }

  bool _requiresToolApproval(String toolName, {required String convId}) {
    if (autoApproveAllTools) {
      return false;
    }
    final String norm = toolName.trim().toLowerCase();
    if (_toolsExemptFromApproval.contains(norm)) {
      return false;
    }
    final bool requiresByPolicy = _toolsRequiringApproval.contains(norm) ||
        _toolsRequiringApproval.contains(_kWildcardTool) ||
        ClientAgenticLoopDetector.isMutatingTool(norm);
    if (!requiresByPolicy) {
      return false;
    }
    final Set<String>? convApproved = _conversationApprovedTools[convId];
    return convApproved == null || !convApproved.contains(norm);
  }

  Future<ApprovalDecision> _awaitToolApproval(
    String approvalId, {
    required String convId,
    required String toolName,
  }) async {
    final ApprovalDecision? alreadyDecided = _approvalDecisions[approvalId];
    final ApprovalDecision decision;
    if (alreadyDecided != null) {
      decision = alreadyDecided;
    } else {
      final Completer<ApprovalDecision> completer = _pendingApprovals
          .putIfAbsent(approvalId, Completer<ApprovalDecision>.new);
      decision = await completer.future;
    }
    if (decision == ApprovalDecision.allowConversation) {
      _conversationApprovedTools
          .putIfAbsent(convId, () => <String>{})
          .add(toolName.trim().toLowerCase());
    }
    return decision;
  }

  void _handleWorkerEngineInitialized(String? modelName) {
    if (_inFlightInitRequestIds.isNotEmpty) {
      return;
    }
    final String? raw = modelName?.trim();
    if (raw == null || raw.isEmpty) {
      _initializedModelId = null;
      _initializedMaxContextLength = null;
      return;
    }
    final String resolved = WebGpuWorkerBackendService.resolveHubRepo(raw);
    if (resolved.isEmpty) {
      _initializedModelId = null;
      _initializedMaxContextLength = null;
      return;
    }
    if (_initializedModelId == null ||
        !_matchesNormalizedRepo(_initializedModelId!, resolved)) {
      _initializedModelId = resolved;
      _initializedMaxContextLength = null;
    }
  }

  Future<void> _loadModelImpl(
    String modelId, {
    int? maxContextLength,
  }) async {
    final String targetModel = requireModelId(modelId);
    final int contextLength =
        maxContextLength ?? _effectiveTargetMaxContextLength;
    final int reqId = ++_requestCounter;
    _selectedModelId = targetModel;
    _inFlightInitRequestIds.add(reqId);

    final Completer<Map<String, dynamic>?> replyCompleter =
        Completer<Map<String, dynamic>?>();
    Object? streamError;
    StackTrace? streamErrorStack;
    final StreamSubscription<Map<String, dynamic>> replySub =
        transport.responses.listen(
      (Map<String, dynamic> msg) {
        final String tag = (msg[kWorkerProtocolTypeKey] as String? ?? '');
        final int? msgReqId = (msg[_kWireRequestIdKey] as num?)?.toInt();
        if (tag == WorkerResponseWireType.initResult.wireName) {
          if (msgReqId != null) {
            if (msgReqId == reqId && !replyCompleter.isCompleted) {
              replyCompleter.complete(msg);
            }
            return;
          }
          final String? replyModel =
              (msg[_kWireModelNameKey] as String?)?.trim();
          final bool modelMatches = replyModel == null ||
              replyModel.isEmpty ||
              _matchesNormalizedRepo(replyModel, targetModel);
          if (modelMatches && !replyCompleter.isCompleted) {
            replyCompleter.complete(msg);
          }
        } else if (tag == WorkerResponseWireType.error.wireName &&
            (msgReqId == reqId ||
                msgReqId == WebWorkerTransportException.diagnosticRequestId)) {
          if (!replyCompleter.isCompleted) {
            replyCompleter.complete(msg);
          }
        }
      },
      onError: (Object err, StackTrace st) {
        streamError = err;
        streamErrorStack = st;
        if (!replyCompleter.isCompleted) {
          replyCompleter.complete(null);
        }
      },
      onDone: () {
        if (!replyCompleter.isCompleted) {
          replyCompleter.complete(null);
        }
      },
    );

    Map<String, dynamic>? rawReply;
    try {
      await transport.sendRequestJson(
        WebGpuWorkerProtocol.buildInitializePayload(
          modelName: targetModel,
          maxContextLength: contextLength,
          requestId: reqId,
        ),
      );
      rawReply = await replyCompleter.future.timeout(_kInitializeModelTimeout);
    } on TimeoutException catch (err, stackTrace) {
      _initializedModelId = null;
      _initializedMaxContextLength = null;
      debugPrint(
        '[WebGpuWorkerBackendService] initialize($targetModel, req=$reqId) timed out: $err\n$stackTrace',
      );
      throw WebGpuWorkerException(
        requestId: reqId,
        error: 'Timed out waiting for worker initialization of "$targetModel".',
      );
    } on Object {
      _initializedModelId = null;
      _initializedMaxContextLength = null;
      rethrow;
    } finally {
      _inFlightInitRequestIds.remove(reqId);
      await replySub.cancel();
    }

    if (streamError != null) {
      _initializedModelId = null;
      _initializedMaxContextLength = null;
      Error.throwWithStackTrace(
        streamError!,
        streamErrorStack ?? StackTrace.current,
      );
    }

    if (rawReply == null) {
      _initializedModelId = null;
      _initializedMaxContextLength = null;
      final String? failure = _capabilityGate.workerFailure;
      throw WebGpuWorkerException(
        requestId: reqId,
        error: failure ??
            'Worker response stream closed before init_result for "$targetModel".',
      );
    }

    final WorkerResponseMessage parsed =
        WorkerResponseMessage.fromJson(rawReply);
    switch (parsed) {
      case WorkerResponseInitResult(:final bool success, :final String? error):
        if (!success) {
          _initializedModelId = null;
          _initializedMaxContextLength = null;
          throw WebGpuWorkerException(
            requestId: reqId,
            error: error ?? _kDefaultInitFailureError,
          );
        }
        _initializedModelId = targetModel;
        _initializedMaxContextLength = contextLength;
      case WorkerResponseError(:final String error):
        _initializedModelId = null;
        _initializedMaxContextLength = null;
        throw WebGpuWorkerException(requestId: reqId, error: error);
      default:
        _initializedModelId = null;
        _initializedMaxContextLength = null;
        throw WebGpuWorkerException(
          requestId: reqId,
          error:
              'Unexpected worker reply to initialize: ${parsed.wireType.wireName}',
        );
    }
  }

  Future<bool> _cancelDownloadImpl(String id) async {
    final String trimmed = id.trim();
    if (trimmed.isEmpty || trimmed == '*') {
      final reqIds = _activeDownloadRequestIds.values.toList();
      final ctrls = _activeDownloadControllers.values.toList();
      _cancelledDownloadRequestIds.addAll(reqIds);
      _activeDownloadRequestIds.clear();
      _activeDownloadControllers.clear();
      for (final ctrl in ctrls) {
        if (!ctrl.isClosed) unawaited(ctrl.close());
      }
      for (final reqId in reqIds) {
        await abortGeneration(requestId: reqId);
      }
      downloadNotifier.markDownloadStopped('*');
      return reqIds.isNotEmpty;
    }
    final String normalizedRepo =
        WebGpuWorkerBackendService.resolveHubRepo(trimmed);
    final int? reqId = _activeDownloadRequestIds.remove(normalizedRepo) ??
        _activeDownloadRequestIds.remove(trimmed);
    if (reqId != null) {
      if (_cancelledDownloadRequestIds.length >= 128) {
        _cancelledDownloadRequestIds.remove(_cancelledDownloadRequestIds.first);
      }
      _cancelledDownloadRequestIds.add(reqId);
    }
    final ctrl = _activeDownloadControllers.remove(normalizedRepo) ??
        _activeDownloadControllers.remove(trimmed);
    if (ctrl != null && !ctrl.isClosed) unawaited(ctrl.close());
    downloadNotifier.markDownloadStopped(normalizedRepo);
    if (reqId == null) return false;
    await abortGeneration(requestId: reqId);
    return true;
  }

  Future<void> _deleteModelImpl(String id) async {
    final String trimmed = id.trim();
    if (trimmed.startsWith(_kCloudModelPrefix)) {
      if (_selectedModelId?.trim() == trimmed) {
        _selectedModelId = null;
      }
      return;
    }
    final String repoId = WebGpuWorkerBackendService.resolveHubRepo(trimmed);
    if (repoId.isEmpty) {
      throw WebGpuWorkerException(
          requestId: _requestCounter,
          error: HfBrowserDownloadNotifier.noRepoSelectedError);
    }
    if (_activeDownloadRequestIds.containsKey(repoId) ||
        _activeDownloadRequestIds.containsKey(trimmed)) {
      await cancelDownload(repoId);
    }
    final bool hasLocalGeneration =
        _turnToRequestId.isNotEmpty || _convToRequestId.isNotEmpty;
    final bool generationUsesTarget = hasLocalGeneration &&
        ((_activeGenerationModelId != null &&
                _matchesNormalizedRepo(_activeGenerationModelId!, repoId)) ||
            (_initializedModelId != null &&
                _matchesNormalizedRepo(_initializedModelId!, repoId)) ||
            (_selectedModelId != null &&
                _matchesNormalizedRepo(_selectedModelId!, repoId)));
    if (generationUsesTarget) {
      final List<String> activeTargets = _turnToRequestId.isNotEmpty
          ? _turnToRequestId.keys.toList(growable: false)
          : _convToRequestId.keys.toList(growable: false);
      for (final String target in activeTargets) {
        await stop(target);
      }
    }

    final int reqId = ++_requestCounter;
    final Completer<Map<String, dynamic>?> replyCompleter =
        Completer<Map<String, dynamic>?>();
    Object? streamError;
    StackTrace? streamErrorStack;
    final StreamSubscription<Map<String, dynamic>> replySub =
        transport.responses.listen(
      (Map<String, dynamic> msg) {
        final int? msgReqId = (msg['request_id'] as num?)?.toInt();
        final String tag = (msg[kWorkerProtocolTypeKey] as String? ?? '');
        if (msgReqId == reqId &&
            (tag == WorkerResponseWireType.modelDeleted.wireName ||
                tag == WorkerResponseWireType.error.wireName)) {
          if (!replyCompleter.isCompleted) {
            replyCompleter.complete(msg);
          }
        }
      },
      onError: (Object err, StackTrace st) {
        streamError = err;
        streamErrorStack = st;
        if (!replyCompleter.isCompleted) {
          replyCompleter.complete(null);
        }
      },
      onDone: () {
        if (!replyCompleter.isCompleted) {
          replyCompleter.complete(null);
        }
      },
    );

    Map<String, dynamic>? rawReply;
    try {
      await transport.sendRequestJson(
          WebGpuWorkerProtocol.buildDeleteOpfsModelPayload(
              requestId: reqId, repoId: repoId));
      rawReply = await replyCompleter.future.timeout(_kDeleteOpfsModelTimeout);
    } on TimeoutException catch (err, stackTrace) {
      debugPrint(
        '[WebGpuWorkerBackendService] delete_opfs_model($repoId, req=$reqId) timed out: $err\n$stackTrace',
      );
      throw WebGpuWorkerException(
        requestId: reqId,
        error:
            'Timed out waiting for worker deletion confirmation for "$repoId".',
      );
    } finally {
      await replySub.cancel();
    }
    if (streamError != null) {
      Error.throwWithStackTrace(
        streamError!,
        streamErrorStack ?? StackTrace.current,
      );
    }

    if (rawReply == null) {
      throw WebGpuWorkerException(
        requestId: reqId,
        error: _capabilityGate.workerFailure ??
            'Worker response stream closed before confirming deletion of "$repoId".',
      );
    }
    final WorkerResponseMessage parsed =
        WorkerResponseMessage.fromJson(rawReply);
    switch (parsed) {
      case WorkerResponseModelDeleted():
        break;
      case WorkerResponseError(:final String error):
        throw WebGpuWorkerException(requestId: reqId, error: error);
      default:
        throw WebGpuWorkerException(
          requestId: reqId,
          error:
              'Unexpected worker reply to delete_opfs_model: ${parsed.wireType.wireName}',
        );
    }

    if (_selectedModelId != null &&
        _matchesNormalizedRepo(_selectedModelId!, repoId)) {
      _selectedModelId = null;
    }
    if (_initializedModelId != null &&
        _matchesNormalizedRepo(_initializedModelId!, repoId)) {
      _initializedModelId = null;
      _initializedMaxContextLength = null;
    }
    downloadNotifier.clearStoppedProgress(repoId);
  }

  Future<bool> _isOpfsModelCached(String targetId) async {
    final String normalized =
        WebGpuWorkerBackendService.resolveHubRepo(targetId);
    if (normalized.isEmpty) return false;
    if (downloadNotifier.currentState.isModelVerified(normalized)) {
      return true;
    }
    try {
      final List<ModelCatalogueEntry> entries = await listModels();
      for (final ModelCatalogueEntry entry in entries) {
        if (entry.installState != ModelInstallState.ready) continue;
        if (_matchesNormalizedRepo(entry.id, normalized) ||
            (entry.hubRepo != null &&
                _matchesNormalizedRepo(entry.hubRepo!, normalized))) {
          return true;
        }
      }
      return false;
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[WebGpuWorkerBackendService] Failed verifying OPFS cache for /model $targetId: $err\n$stackTrace',
      );
      return false;
    }
  }

  Future<List<HubModelSummaryDto>> _searchHubModelsOnBackendImpl(
    HubSearchRequestDto request,
  ) async {
    await ensureHubCredentialsHydrated();
    return WebGpuWorkerHubClient.searchHubModels(
      transport: transport,
      requestId: ++_requestCounter,
      request: request,
      hfToken: _resolveEffectiveHfToken(null),
      fallbackBaseUrl: effectiveHubBaseUrl,
    );
  }

  Future<List<HfHubModelEntry>> _searchBrowserHubEntriesImpl({
    String? query,
    required HfHubSizeOption size,
    required HfHubModalityOption modality,
    required HfHubSortOption sort,
    required int limit,
    String? hfToken,
  }) async {
    await ensureHubCredentialsHydrated();
    final List<WebHubModelCardWire> cards =
        await WebGpuWorkerHubClient.fetchCards(
            transport: transport,
            requestId: ++_requestCounter,
            query: query,
            sizeBucket: size.wireKey,
            modalityFilter: modality.wireKey,
            sort: sort.wireKey,
            limit: limit,
            compatibleOnly: true,
            includePinned: query == null || query.trim().isEmpty,
            hfToken: _resolveEffectiveHfToken(hfToken),
            baseUrl: effectiveHubBaseUrl);
    return cards
        .map((WebHubModelCardWire c) => c.toBrowserEntry())
        .toList(growable: false);
  }

  Future<String> _generateEphemeralBtwImpl(
      String convId, String question) async {
    final String targetModel = requireModelId(null);
    await _ensureModelAndContextLoaded(targetModel);
    final List<Map<String, String>> prior =
        List<Map<String, String>>.of(_convStore.history[convId] ?? const []);
    return WebGpuWorkerHubClient.runEphemeralBtw(
        transport: transport,
        requestId: ++_requestCounter,
        convId: convId,
        question: question,
        priorHistory: prior,
        sampling: sampling);
  }

  Future<SlashCommandOutcome> _executeSlashCommandOnBackendImpl(
      String convId, String cmd) async {
    final bool opfs = _convStore.usesOpfsWorkerStore;
    if (opfs) await _convStore.ensureHydrated();
    final SlashCommandOutcome outcome = await WebGpuWorkerSlashExecutor.execute(
        convId: convId,
        cmd: cmd,
        convStore: _convStore,
        transport: transport,
        isModelCached: _isOpfsModelCached,
        onSelectModel: (String id) => _selectedModelId =
            id.trim().startsWith(_kCloudModelPrefix)
                ? id.trim()
                : WebGpuWorkerBackendService.resolveHubRepo(id),
        setBranch: setBranch,
        forkConversation: forkConversation,
        generateEphemeralBtw: _generateEphemeralBtwImpl);
    if (opfs) await flushConversationStore();
    return outcome;
  }

  bool _handleTrajectoryWakeupEventImpl(Map<String, dynamic> msg) {
    if (msg[WebTrajectoryWakeupWireKey.typeField.wireName] !=
        WebTrajectoryWakeupWireKey.eventType.wireName) {
      return false;
    }
    final Object? rawTurns =
        msg[WebTrajectoryWakeupWireKey.enqueuedTurns.wireName];
    if (rawTurns is! List) return true;
    final bool isLeader =
        msg[WebTrajectoryWakeupWireKey.isLeader.wireName] != false;
    for (final Object? entry in rawTurns) {
      final WebTrajectoryWakeupTurn? parsed =
          WebTrajectoryWakeupTurn.tryFromWire(entry, isLeader: isLeader);
      if (parsed == null) continue;
      final TurnQueueController existing =
          _queueManager.getQueue(parsed.conversationId);
      final bool alreadyQueued = existing.items.any(
        (QueuedMessageItem item) => item.queueId == parsed.queueId,
      );
      if (!alreadyQueued) {
        _queueManager.queueMessage(
          parsed.conversationId,
          QueuedMessageItem(
            queueId: parsed.queueId,
            promptText: parsed.promptText,
            attachmentIds: const <String>[],
            kind: const QueueItemKind.nextTurn(),
            createdAtMs: PlatformInt64Util.from(parsed.queuedAtMs),
          ),
        );
      }
      _opfsWakeupQueueIds.add(parsed.queueId);
      if (!_trajectoryWakeupController.isClosed) {
        _trajectoryWakeupController.add(parsed);
      }
    }
    return true;
  }

  void _hydratePersistedQueuedTurnsImpl(
    String convId,
    List<QueuedMessageItem> items,
  ) {
    final TurnQueueController existing = _queueManager.getQueue(convId);
    for (final QueuedMessageItem item in items) {
      final bool alreadyQueued = existing.items.any(
        (QueuedMessageItem q) => q.queueId == item.queueId,
      );
      if (!alreadyQueued) {
        _queueManager.queueMessage(convId, item);
      }
      _opfsWakeupQueueIds.add(item.queueId);
    }
  }

  void _consumeOpfsQueuedTurnIfTrackedImpl(String convId, String queueId) {
    if (!_opfsWakeupQueueIds.remove(queueId)) return;
    if (!_convStore.usesOpfsWorkerStore) return;
    unawaited(
      transport.sendRequestJson(<String, dynamic>{
        WebTrajectoryWakeupWireKey.typeField.wireName:
            WebTrajectoryWakeupWireKey.dequeueTurnOp.wireName,
        _kWireRequestIdKey: ++_requestCounter,
        WebTrajectoryWakeupWireKey.conversationId.wireName: convId,
      }).then<void>(
        (void _) {},
        onError: (Object err, StackTrace st) {
          debugPrint(
            '[WebGpuWorkerBackendService] Failed draining OPFS wakeup turn for $convId: $err\n$st',
          );
        },
      ),
    );
  }

  Stream<TurnEvent> _interruptAndSendNowImpl(
    String conv,
    String queueId, {
    String? currentTurn,
  }) async* {
    final QueuedMessageItem? removed = await removeQueuedMessage(conv, queueId);
    if (removed == null) {
      yield const TurnFailed(TurnFailureMessages.queuedMessageMissing);
      return;
    }
    final String? stopTarget = currentTurn ?? _convActiveTurns[conv];
    if (stopTarget != null && stopTarget.isNotEmpty) await stop(stopTarget);
    yield* send(
        conv, WebGpuWorkerBackendService._typedInput(removed.promptText));
  }

  Future<List<RunSnapshot>> _getRunsImpl() async {
    final List<RunSnapshot> local = _runHelper.getRunsSnapshot();
    if (!kIsWeb) return local;
    return WebGpuWorkerHubClient.mergeWorkerSubagentRuns(
        localRuns: local, executeToolCall: _executeToolCall);
  }

  void _disposeImpl() {
    if (_convStore.usesOpfsWorkerStore) {
      unawaited(flushConversationStore().whenComplete(_convStore.dispose));
    } else {
      _convStore.dispose();
    }
    _responseSubscription?.cancel();
    _capabilityGate.releaseProbeWaiters();
    _statsController.close();
    _logController.close();
    _trajectoryWakeupController.close();
  }
}
