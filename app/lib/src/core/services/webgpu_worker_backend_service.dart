import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated.dart'
    show PlatformInt64Util;

import '../../features/composer/models/line_review_comment.dart';
import '../../features/mcp/mcp_models.dart';
import '../../features/model/providers/hf_browser_download_notifier.dart';
import '../../features/model/providers/opfs_quota_probe.dart';
import '../../features/settings/data/browser_config_storage.dart';
import '../../features/settings/data/sampling_defaults_config_dto.dart';
import '../../rust/api/dto.dart' hide SlashCommandOutcome;
import '../../rust/api/mirror/ids.dart';
import '../../rust/api/mirror/models.dart' hide McpRpcDirection, McpRpcLogEntry;
import '../constants/app_constants.dart';
import '../markdown/flm_markdown_ast.dart';
import '../markdown/rust_markdown_bridge.dart';
import 'backend_service.dart';
import 'remote_backend_service.dart';
import 'turn_event.dart';
import 'known_hub_aliases_generated.dart';
import 'web_worker_transport.dart';
import 'webgpu_capability_gate.dart';
import 'webgpu_worker_catalogue_mapper.dart';
import 'webgpu_worker_chat_orchestrator.dart';
import 'webgpu_worker_cloud_delegate.dart';
import 'webgpu_worker_conversation_store.dart';
import 'webgpu_worker_hub_client.dart';
import 'webgpu_worker_markdown.dart';
import 'webgpu_worker_protocol.dart';
import 'webgpu_worker_slash_executor.dart';
import 'webgpu_worker_providers.dart';
import 'worker_protocol_generated.dart';

export '../../features/model/providers/hf_browser_download_notifier.dart'
    show
        HfBrowserDownloadNotifier,
        HfBrowserDownloadState,
        HfBrowserDownloadStatus;
export 'known_hub_aliases_generated.dart';
export 'webgpu_worker_chat_orchestrator.dart';
export 'webgpu_worker_conversation_store.dart';
export 'webgpu_worker_protocol.dart';
export 'webgpu_worker_providers.dart';
export 'worker_protocol_generated.dart';

part 'webgpu_worker_backend_service_helpers.dart';

/// Flutter Web backend service driving `flm-web` inside a Dedicated Web Worker.
class WebGpuWorkerBackendService
    with DefaultSlashAndHubCapableMixin
    implements
        BackendService,
        SlashCapableBackendService,
        HubSearchCapableBackendService,
        TurnPauseCapableBackendService {
  static final Map<String, Object?> workerStorage = <String, Object?>{};
  final Map<String, Object?> _storage;
  final WebWorkerRpcTransport transport;
  final HfBrowserDownloadNotifier downloadNotifier;

  final String? defaultModelId;
  final int defaultMaxContextLength;
  int? configuredTargetMaxContextLength;
  SamplingParameters sampling;
  EffectiveTurnProfileConfig? profileConfig;
  String? systemPrompt;
  Set<String>? enabledTools;
  int maxAgenticToolSteps = ClientAgenticRunHelper.defaultMaxSteps;

  /// Optional remote delegate executing `cloud:<preset>/<model>` turns on Web instead of OPFS.
  BackendService? cloudTurnDelegate;

  late final WebGpuWorkerConversationStore _convStore;
  late final WebGpuWorkerChatOrchestrator _chatOrchestrator;

  List<ConversationSummary> get conversations => _convStore.conversations;
  Map<String, List<Map<String, String>>> get history => _convStore.history;
  Map<String, List<MessageNodeDto>> get trajectoryByConversation =>
      _convStore.trajectoryByConversation;
  final WebGpuQueueManager _queueManager = WebGpuQueueManager();
  final List<RunSnapshot> _runs = <RunSnapshot>[];
  late final ClientAgenticRunHelper _runHelper = ClientAgenticRunHelper(_runs);
  final Map<String, ApprovalDecision> _approvalDecisions =
      <String, ApprovalDecision>{};
  final Map<String, Completer<ApprovalDecision>> _pendingApprovals =
      <String, Completer<ApprovalDecision>>{};
  final Set<String> _toolsRequiringApproval = <String>{};
  final Set<String> _toolsExemptFromApproval = <String>{};
  final Map<String, Set<String>> _conversationApprovedTools =
      <String, Set<String>>{};
  String? _foregroundConversationId;
  final StreamController<StatsFrame> _statsController =
      StreamController<StatsFrame>.broadcast();
  final StreamController<LogRecord> _logController =
      StreamController<LogRecord>.broadcast();
  final StreamController<WebTrajectoryWakeupTurn> _trajectoryWakeupController =
      StreamController<WebTrajectoryWakeupTurn>.broadcast();
  final Set<String> _opfsWakeupQueueIds = <String>{};

  StreamSubscription<Map<String, dynamic>>? _responseSubscription;
  late final WebGpuGlobalEventDispatcher _globalDispatcher;
  String? _selectedModelId;
  String? _initializedModelId;
  String? _activeGenerationModelId;
  int? _initializedMaxContextLength;
  int _requestCounter = 0;

  /// Currently selected model identifier on the browser worker, if any.
  String? get selectedModelId => _selectedModelId;

  /// Currently initialized model identifier in the browser worker engine, if any.
  String? get initializedModelId => _initializedModelId;
  int _activeRequestId = 0;
  (int, int, int, double, double, double)? _lastLiveStatsSig;
  final Map<String, int> _turnToRequestId = <String, int>{};
  final Map<String, int> _convToRequestId = <String, int>{};
  final Map<String, String> _convActiveTurns = <String, String>{};
  final Set<String> _activeDelegatedCloudTurns = <String>{};
  final Set<String> _pausedTurns = <String>{};
  final Set<String> _abortedTurns = <String>{};
  final Set<int> _abortedRequestIds = <int>{};
  final Map<int, Completer<void>> _pauseGates = <int, Completer<void>>{};
  final Map<String, int> _activeDownloadRequestIds = <String, int>{};
  final Map<String, StreamController<DownloadProgress>>
      _activeDownloadControllers =
      <String, StreamController<DownloadProgress>>{};
  final Set<int> _cancelledDownloadRequestIds = <int>{};
  final Set<int> _inFlightInitRequestIds = <int>{};

  final String? hubBaseUrl;
  String? configuredHubEndpoint;
  String? configuredHfToken;
  int _hubEndpointRevision = 0;
  int _hubTokenRevision = 0;
  Future<void>? _hubCredentialsHydrationFuture;
  Future<void> Function()? _hubCredentialsHydrationStarter;

  /// Monotonic revision bumped whenever [updateHubCredentials] mutates the Hub endpoint.
  int get hubEndpointRevision => _hubEndpointRevision;

  /// Monotonic revision bumped whenever [updateHubCredentials] mutates the Hub bearer token.
  int get hubTokenRevision => _hubTokenRevision;

  /// Combined Hub credential revision counter for diagnostics.
  int get hubCredentialsRevision => _hubEndpointRevision + _hubTokenRevision;

  /// Registers an in-flight startup Hub credential hydration future.
  void attachHubCredentialsHydration(Future<void> future) =>
      _attachHubCredentialsHydrationImpl(future);

  /// Registers a lazy one-shot Hub credential hydration loader executed on first Hub RPC.
  void attachHubCredentialsHydrationLoader(Future<void> Function() loader) =>
      _hubCredentialsHydrationStarter = loader;

  /// Awaits any in-flight startup Hub credential hydration before issuing Hub RPCs.
  Future<void> ensureHubCredentialsHydrated() =>
      _ensureHubCredentialsHydratedImpl();

  late final WebGpuCapabilityGate _capabilityGate;
  final Duration probeTimeout;
  static const Duration defaultProbeTimeout =
      WebGpuCapabilityGate.defaultProbeTimeout;
  static String probeTimeoutError(Duration timeout) =>
      WebGpuCapabilityGate.probeTimeoutError(timeout);
  static String protocolMismatchError(FormatException err) =>
      WebGpuWorkerProtocol.protocolMismatchError(err);
  static const Duration cachedModelsListTimeout =
      WebGpuWorkerProtocol.cachedModelsListTimeout;
  static const String kWorkerFinishReasonDownloadComplete =
      WebGpuWorkerProtocol.kWorkerFinishReasonDownloadComplete;
  static const String opfsModelsPrefix = WebGpuWorkerProtocol.opfsModelsPrefix;
  static const String noModelSelectedError =
      WebGpuWorkerProtocol.noModelSelectedError;
  static const String kDeepReasoningPresetId = 'thinking_on';
  static const String kDeepReasoningPresetAliasId = 'deep_reasoning';
  static const String _presetHyphenSeparator = '-';
  static const String _presetUnderscoreSeparator = '_';
  static const Set<String> _thinkingEnabledPresetIds = <String>{
    kDeepReasoningPresetId,
    kDeepReasoningPresetAliasId,
  };
  static String opfsModelPath(String repoId) =>
      WebGpuWorkerProtocol.opfsModelPath(repoId);
  static String resolveHubRepo(String modelOrRepoId) =>
      WebGpuWorkerProtocol.resolveHubRepo(modelOrRepoId);

  /// Updates the configured Hugging Face Hub mirror endpoint and/or bearer token.
  void updateHubCredentials({
    String? endpoint,
    String? hfToken,
    bool updateEndpoint = true,
    bool updateHfToken = true,
  }) =>
      _updateHubCredentialsImpl(
        endpoint: endpoint,
        hfToken: hfToken,
        updateEndpoint: updateEndpoint,
        updateHfToken: updateHfToken,
      );

  String? get effectiveHubBaseUrl => _resolveEffectiveHubBaseUrlImpl();

  String requireModelId(String? requested) {
    for (final String? candidate in <String?>[
      requested,
      _selectedModelId,
      _initializedModelId,
      downloadNotifier.currentState.hasRepoSelected
          ? downloadNotifier.currentState.repoId
          : null,
      defaultModelId
    ]) {
      final String resolved = resolveHubRepo(candidate ?? '');
      if (resolved.isNotEmpty) return resolved;
    }
    throw WebGpuWorkerException(
        requestId: _requestCounter, error: noModelSelectedError);
  }

  WebGpuWorkerBackendService(
      {WebWorkerRpcTransport? transport,
      HfBrowserDownloadNotifier? downloadNotifier,
      Map<String, Object?>? storage,
      this.defaultModelId,
      this.hubBaseUrl,
      this.defaultMaxContextLength = AppConstants.defaultMaxContextLength,
      this.sampling = const SamplingParameters(),
      this.probeTimeout = defaultProbeTimeout,
      bool hasWebGpuAdapter = true,
      bool supportsBrowserApis = true,
      bool? enableOpfsChatStore,
      BrowserConfigStorage? browserStorage,
      WorkerCapabilityProbeStatus? initialProbeStatus,
      BrowserConfigStorage? legacyBrowserStorage,
      String legacyBrowserStorageKey =
          WebGpuWorkerStoreCodec.webGpuStoreStorageKey,
      Duration chatStoreRpcTimeout =
          WebGpuWorkerConversationStore.defaultRpcTimeout,
      void Function(String warning)? onChatStoreWarning})
      : _storage = storage ?? workerStorage,
        transport = transport ?? WebWorkerRpcTransport(),
        downloadNotifier = downloadNotifier ?? HfBrowserDownloadNotifier() {
    final bool effectiveEnableOpfs = enableOpfsChatStore ?? kIsWeb;
    final bool useBridgeMode = effectiveEnableOpfs &&
        browserStorage != null &&
        legacyBrowserStorage == null;
    _convStore = WebGpuWorkerConversationStore(_storage,
        workerTransport:
            (effectiveEnableOpfs && !useBridgeMode) ? this.transport : null,
        allocateRequestId: () => ++_requestCounter,
        rpcTimeout: chatStoreRpcTimeout,
        browserStorage: legacyBrowserStorage ?? browserStorage,
        browserStorageKey: legacyBrowserStorageKey,
        onMigrationWarning: onChatStoreWarning,
        onHydratedQueuedTurns: _hydratePersistedQueuedTurnsImpl);
    _chatOrchestrator = WebGpuWorkerChatOrchestrator(transport: this.transport);
    _workspaceStorage = WebGpuWorkspaceStorage(transport: this.transport);
    _capabilityGate = WebGpuCapabilityGate(
        transport: this.transport,
        onChanged: this.downloadNotifier.refreshVerdict,
        probeTimeout: probeTimeout,
        hasWebGpuAdapter: hasWebGpuAdapter,
        supportsBrowserApis: supportsBrowserApis,
        initialProbeStatus: initialProbeStatus);
    this.downloadNotifier.bindBackend(this);
    _globalDispatcher = WebGpuGlobalEventDispatcher(
        capabilityGate: _capabilityGate,
        downloadNotifier: this.downloadNotifier,
        isCancelledDownloadRequest: _cancelledDownloadRequestIds.contains,
        onEngineInitialized: _handleWorkerEngineInitialized,
        onEngineInitFailed: () {
          _initializedModelId = null;
          _initializedMaxContextLength = null;
        },
        onCachedModelsList: (WorkerResponseCachedModelsList response) {
          if (this.downloadNotifier.currentState.isIdle &&
              response.models.isNotEmpty) {
            WebGpuWorkerProtocol.parseCachedModelsResponse(
              response: response,
              requestId: response.requestId,
              onSelectDefaultModel: (String id) => _selectedModelId ??= id,
              downloadNotifier: this.downloadNotifier,
            );
          }
        });
    _responseSubscription =
        this.transport.responses.listen(_handleGlobalWorkerEvent);
    if (useBridgeMode) {
      _convStore.attachOpfsChatStore(
          transport: this.transport,
          nextRequestId: () => ++_requestCounter,
          selectedModelIdProvider: () => _selectedModelId);
    }
    this.downloadNotifier.refreshVerdict();
  }

  /// Updates browser support flags / the worker probe status and re-evaluates [BrowserModelVerdict] (`L67.6.5`).
  void updateAdapterLimits(
          {bool? hasWebGpuAdapter,
          bool? supportsBrowserApis,
          WorkerCapabilityProbeStatus? probeStatus}) =>
      _capabilityGate.update(
          hasWebGpuAdapter: hasWebGpuAdapter,
          supportsBrowserApis: supportsBrowserApis,
          probeStatus: probeStatus);

  /// Evaluates the typed [BrowserModelVerdict] (`L67.6.5`) from browser support, worker failures and the last probe.
  BrowserModelVerdict evaluateModelVerdict() => _capabilityGate.evaluate();

  /// Sends a `WorkerRequest::Probe` to the Web Worker to refresh capability status.
  ///
  /// A transport failure is recorded on the typed verdict path before being rethrown.
  Future<void> probeCapabilities() => _capabilityGate.sendProbe();

  void _handleGlobalWorkerEvent(Map<String, dynamic> msg) {
    if (_handleTrajectoryWakeupEventImpl(msg)) return;
    if (_convStore.handleWorkerEvent(msg)) return;
    if (WebGpuWorkerStoreCodec.isControlOverlayMessage(msg)) return;
    _globalDispatcher.handleEvent(msg);
  }

  /// Streams live `DownloadProgress` events (`downloading`, `verifying`, `ready`, `failed`)
  /// for [modelOrRepoId] over `WorkerRequestMessage.downloadHfModel`, gated by [BrowserModelVerdict] (`L67.6.3`, `L67.6.5`).
  Stream<DownloadProgress> streamBrowserModelDownload(
      {required String repoId,
      String revision = 'main',
      String? hfToken}) async* {
    await ensureHubCredentialsHydrated();
    final String normalizedRepo = resolveHubRepo(repoId);
    final String normalizedRevision =
        revision.trim().isEmpty ? 'main' : revision.trim();
    final String? sanitizedToken = _resolveEffectiveHfToken(hfToken);
    if (normalizedRepo.isEmpty) {
      downloadNotifier.setFailed(
          repoId: HfBrowserDownloadState.noRepoSelected,
          revision: normalizedRevision,
          errorMessage: HfBrowserDownloadNotifier.noRepoSelectedError);
      yield DownloadProgress.failed(
          error: HfBrowserDownloadNotifier.noRepoSelectedError);
      return;
    }

    final BrowserModelVerdict verdict = evaluateModelVerdict();
    downloadNotifier.updateVerdict(verdict);
    final bool canProceed = verdict.isRunnable ||
        verdict.status == BrowserModelVerdictStatus.persistenceRefused;
    if (!canProceed) {
      downloadNotifier.setFailed(
          repoId: normalizedRepo,
          revision: normalizedRevision,
          errorMessage: verdict.reason);
      yield DownloadProgress.failed(error: verdict.reason);
      return;
    }

    final int? existingReqId = _activeDownloadRequestIds[normalizedRepo];
    if (existingReqId != null) {
      final StreamController<DownloadProgress>? existingCtrl =
          _activeDownloadControllers[normalizedRepo];
      if (existingCtrl != null && !existingCtrl.isClosed) {
        debugPrint(
          '[WebGpuWorkerBackendService] Refusing duplicate download for '
          '$normalizedRepo while request $existingReqId is active.',
        );
        yield DownloadProgress.failed(
          error: 'Download already in progress for $normalizedRepo.',
        );
        return;
      }
      _activeDownloadRequestIds.remove(normalizedRepo);
      _activeDownloadControllers.remove(normalizedRepo);
    }

    if (kIsWeb) {
      unawaited(requestOpfsPersistentStorage());
    }
    _requestCounter++;
    final int downloadReqId = _requestCounter;
    _activeDownloadRequestIds[normalizedRepo] = downloadReqId;
    yield* WebGpuWorkerProtocol.streamBrowserDownload(
        transport: transport,
        requestId: downloadReqId,
        normalizedRepo: normalizedRepo,
        normalizedRevision: normalizedRevision,
        sanitizedToken: sanitizedToken,
        effectiveHubBaseUrl: effectiveHubBaseUrl,
        downloadNotifier: downloadNotifier,
        onModelSelected: (String modelId) => _selectedModelId = modelId,
        onRegisterController: (StreamController<DownloadProgress> ctrl) {
          _activeDownloadControllers[normalizedRepo] = ctrl;
        },
        onDoneOrCancelled: () {
          if (_activeDownloadRequestIds[normalizedRepo] == downloadReqId) {
            _activeDownloadRequestIds.remove(normalizedRepo);
            _activeDownloadControllers.remove(normalizedRepo);
          }
        });
  }

  /// Downloads a HuggingFace Hub model repository into Browser OPFS via [streamBrowserModelDownload].
  Future<void> downloadHuggingFaceModel(
      {required String repoId,
      String revision = 'main',
      String? hfToken}) async {
    bool reachedReady = false;
    await for (final DownloadProgress progress in streamBrowserModelDownload(
      repoId: repoId,
      revision: revision,
      hfToken: hfToken,
    )) {
      if (progress is DownloadProgress_Failed) throw StateError(progress.error);
      if (progress is DownloadProgress_Ready) reachedReady = true;
    }
    if (!reachedReady) {
      throw StateError(
        'Model download for $repoId terminated before verification completed',
      );
    }
  }

  /// Parses [text] with the worker's `flm-markdown` (`WorkerRequest::RenderMarkdown`).
  Future<FlmMdDocument> renderMarkdown(String text) =>
      WebGpuWorkerMarkdownRenderer(transport)
          .renderMarkdown(text, requestId: ++_requestCounter);

  /// Lists models verified in Browser OPFS (`list_cached_opfs_models`), evicting poisoned `<1 MiB` entries.
  @override
  Future<List<ModelCatalogueEntry>> listModels() =>
      WebGpuWorkerProtocol.listCachedModels(
          transport: transport,
          requestId: ++_requestCounter,
          allocateDeleteRequestId: () => ++_requestCounter,
          onSelectDefaultModel: (String id) => _selectedModelId ??= id,
          onPoisonedModelPurged: (String repo) {
            if (_selectedModelId == repo) _selectedModelId = null;
            if (_initializedModelId == repo) _initializedModelId = null;
          },
          downloadNotifier: downloadNotifier);

  /// Marks an already-verified OPFS model as selected without re-downloading it over HTTP.
  void selectVerifiedModel(String modelOrRepoId, {required int sizeBytes}) {
    final String resolved = resolveHubRepo(modelOrRepoId);
    if (resolved.isEmpty) return;
    _selectedModelId = resolved;
    final int bytes = sizeBytes > 0 ? sizeBytes : 1;
    downloadNotifier.setVerifiedInOpfs(
        repoId: resolved, doneBytes: bytes, totalBytes: bytes);
  }

  /// Renames a conversation in the conversation store and persists it to OPFS.
  @override
  Future<void> renameConversation(String convId, String newTitle) =>
      _convStore.renameAsync(convId, newTitle);

  /// Flushes any debounced or in-flight `OpfsChatStore` worker writes (`L181.C`).
  Future<void> flushConversationStore({bool rethrowLastError = false}) =>
      _convStore.flushPendingWrites(rethrowLastError: rethrowLastError);

  /// Appends every Rust-mirrored [KnownHubAliases] entry that is not already cached in
  /// OPFS as a `notInstalled` row, mirroring `ChatApp::list_catalogue` on native.
  static List<ModelCatalogueEntry> mergeWithKnownAliases(
          List<ModelCatalogueEntry> cached) =>
      WebGpuWorkerCatalogueMapper.mergeWithKnownAliases(cached);

  /// Initializes the specified model in the Web Worker (`WorkerRequestMessage.initialize`).
  Future<void> loadModel(String modelId, {int? maxContextLength}) =>
      _loadModelImpl(modelId, maxContextLength: maxContextLength);

  /// Aborts an active generation stream in the Web Worker (`WorkerRequestMessage.abort`).
  Future<void> abortGeneration({int? requestId}) async {
    final int targetReqId = requestId ?? _activeRequestId;
    await transport.sendRequestJson(
        WebGpuWorkerProtocol.buildAbortPayload(requestId: targetReqId));
  }

  void _emitLiveStats(
      {required StreamController<TurnEvent> eventController,
      required int promptTokens,
      required int completionTokens,
      required double tokPerSec,
      required double ttftMs,
      required double itlMs}) {
    final sig = (
      _activeRequestId,
      promptTokens,
      completionTokens,
      tokPerSec,
      ttftMs,
      itlMs
    );
    if (_lastLiveStatsSig == sig) return;
    _lastLiveStatsSig = sig;
    final bool hasStatsSub =
        !_statsController.isClosed && _statsController.hasListener;
    if (hasStatsSub) {
      _statsController.add(TrajectoryNodeBuilder.buildLiveStatsFrame(
          promptTokens: promptTokens,
          completionTokens: completionTokens,
          tokPerSec: tokPerSec,
          ttftMs: ttftMs,
          itlMs: itlMs,
          contextBudget: configuredMaxContextLength));
    }
    if (!eventController.isClosed && (!hasStatsSub || completionTokens <= 1)) {
      eventController.add(TurnStatsSampled(
          tokensPerSecond: tokPerSec,
          ttftMs: ttftMs,
          interTokenLatencyMs: itlMs));
    }
  }

  /// Sends a prompt message to the WebGPU Worker via `WorkerRequestMessage.initialize`
  /// and `WorkerRequestMessage.generate` and streams decoded `TurnEvent`s back.
  Stream<TurnEvent> sendMessage(String promptOrConversationId,
      {UserInput? input,
      String? modelId,
      double? temperature,
      double? topP,
      int? maxTokens,
      bool? enableThinking,
      int? reasoningBudget}) async* {
    final String convId =
        input != null ? promptOrConversationId : 'conv_webgpu_default';
    final String promptText = input != null
        ? LineReviewComment.injectWireAnchorsIfMissing(
            input.text, input.lineComments)
        : promptOrConversationId;
    final String? candidateModel =
        (input?.modelOverride ?? modelId ?? _selectedModelId)?.trim();
    final BackendService? remoteDelegate = cloudTurnDelegate;
    if (candidateModel != null &&
        candidateModel.startsWith('cloud:') &&
        remoteDelegate != null) {
      final int cloudReqId = ++_requestCounter;
      final bool? delegatedEnableThinking = enableThinking ??
          input?.enableThinking ??
          _presetDefaultEnableThinking(convId);
      final UserInput effectiveCloudInput = input != null
          ? (input.enableThinking == delegatedEnableThinking
              ? input
              : UserInput(
                  text: input.text,
                  attachments: input.attachments,
                  lineComments: input.lineComments,
                  enableThinking: delegatedEnableThinking,
                  modelOverride: input.modelOverride,
                  inputProvenance: input.inputProvenance,
                ).withClientMessageId(input.clientMessageId))
          : UserInput(
              text: promptText,
              attachments: const <AttachmentRef>[],
              lineComments: const <LineCommentAnchor>[],
              enableThinking: delegatedEnableThinking,
              modelOverride: candidateModel,
              inputProvenance: InputProvenance.typed);
      yield* WebGpuWorkerCloudDelegateCoordinator.streamDelegatedCloudTurn(
          remoteDelegate: remoteDelegate,
          convStore: _convStore,
          convId: convId,
          input: effectiveCloudInput,
          targetCloudModel: candidateModel,
          requestId: cloudReqId,
          onRegisterActiveTurn: (String cloudTurnId) {
            _convActiveTurns[convId] = cloudTurnId;
            _activeDelegatedCloudTurns.add(cloudTurnId);
          },
          onUnregisterActiveTurn: (String cloudTurnId) {
            _activeDelegatedCloudTurns.remove(cloudTurnId);
            if (_convActiveTurns[convId] == cloudTurnId) {
              _convActiveTurns.remove(convId);
            }
          });
      return;
    }
    final String targetModel = requireModelId(candidateModel);

    if (_convStore.usesOpfsWorkerStore) {
      await _convStore.ensureHydrated();
    }
    final EffectiveTurnProfile resolvedProfile = _resolveTurnProfile(
      convId: convId,
      modelId: targetModel,
      explicitTemperature: temperature,
      explicitTopP: topP,
      explicitMaxTokens: maxTokens,
      explicitEnableThinking: enableThinking ?? input?.enableThinking,
    );
    final int requestId = ++_requestCounter;
    final String turnId = 'turn_$requestId';
    final bool isContinuationTurn =
        promptText.trim() == 'Continue response from where it stopped.' &&
            _convStore.hasTrailingAssistantMessage(convId);
    final String messageId = isContinuationTurn
        ? (_convStore.lastAssistantMessageId(convId) ?? 'msg_$requestId')
        : 'msg_$requestId';
    final String userMsgId = (input?.clientMessageId != null &&
            input!.clientMessageId!.trim().isNotEmpty)
        ? input.clientMessageId!.trim()
        : 'msg_${requestId}_user';
    _abortedTurns.remove(turnId);
    _abortedTurns.remove(convId);
    _activeGenerationModelId = targetModel;
    _registerActiveTurnState(convId: convId, turnId: turnId, reqId: requestId);

    yield TurnStarted(turnId: turnId, messageId: messageId);

    bool turnSettled = false;
    try {
      await _ensureModelAndContextLoaded(targetModel);
      if (_abortedTurns.contains(turnId) ||
          _abortedRequestIds.contains(requestId)) {
        return;
      }
      if (!isContinuationTurn) {
        _convStore.recordUserTurn(
            convId: convId,
            promptText: promptText,
            userMsgId: userMsgId,
            targetModel: targetModel,
            attachments: input?.attachments ?? const <AttachmentRef>[]);
      }
      await for (final TurnEvent ev
          in _chatOrchestrator.streamAgenticGenerationTurn(
              convId: convId,
              turnId: turnId,
              baseMessageId: messageId,
              targetModel: targetModel,
              temperature: resolvedProfile.temperature,
              topP: resolvedProfile.topP,
              topK: resolvedProfile.topK,
              maxTokens: resolvedProfile.maxOutputTokens ??
                  ConfigSamplingSectionDto.defaultOutputCap,
              seed: resolvedProfile.seed,
              enableThinking: resolvedProfile.enableThinking,
              reasoningBudget: reasoningBudget,
              systemPrompt: resolvedProfile.systemPrompt,
              enabledTools: enabledTools,
              convStore: _convStore,
              appendInitialStep: isContinuationTurn,
              allocateStepRequestId: (int step) => _allocateStepRequestId(
                  convId: convId,
                  turnId: turnId,
                  initialRequestId: requestId,
                  step: step),
              isTurnAborted: () =>
                  _abortedTurns.contains(turnId) ||
                  _abortedTurns.contains(convId),
              isStepPaused: _pauseGates.containsKey,
              waitIfPaused: _waitWhileStepPaused,
              onEmitLiveStats: _emitLiveStats,
              requiresApproval: (String toolName) =>
                  _requiresToolApproval(toolName, convId: convId),
              awaitApproval: (String approvalId, String toolName) =>
                  _awaitToolApproval(approvalId,
                      convId: convId, toolName: toolName),
              executeToolCall: _executeToolCall,
              maxSteps: maxAgenticToolSteps)) {
        if (ev is TurnCompleted || ev is TurnFailed) turnSettled = true;
        yield ev;
      }
    } finally {
      final int activeReqId = _turnToRequestId[turnId] ?? requestId;
      final bool wasAborted = !turnSettled ||
          _abortedTurns.contains(turnId) ||
          _abortedRequestIds.contains(activeReqId);
      if (!turnSettled && _abortedRequestIds.add(activeReqId)) {
        unawaited(abortGeneration(requestId: activeReqId).then<void>((_) {},
            onError: (Object err, StackTrace st) => debugPrint(
                '[WebGpuWorkerBackendService] abort($activeReqId): $err\n$st')));
      }
      if (wasAborted) {
        WebGpuWorkerCloudDelegateCoordinator.finalizeStoppedAssistantPartial(
            convStore: _convStore, convId: convId, messageId: messageId);
      }
      _cleanupCompletedTurnState(
          convId: convId, turnId: turnId, initialRequestId: requestId);
      if (_turnToRequestId.isEmpty && _convToRequestId.isEmpty) {
        _activeGenerationModelId = null;
      }
      await flushConversationStore();
    }
  }

  void _registerActiveTurnState(
      {required String convId, required String turnId, required int reqId}) {
    _activeRequestId = reqId;
    _turnToRequestId[turnId] = reqId;
    _convToRequestId[convId] = reqId;
    _convActiveTurns[convId] = turnId;
    if (_pausedTurns.contains(convId) || _pausedTurns.contains(turnId)) {
      _pausedTurns.add(turnId);
      _pauseGates.putIfAbsent(reqId, Completer<void>.new);
    }
  }

  int _allocateStepRequestId(
      {required String convId,
      required String turnId,
      required int initialRequestId,
      required int step}) {
    final int stepReqId = step == 0 ? initialRequestId : ++_requestCounter;
    _registerActiveTurnState(convId: convId, turnId: turnId, reqId: stepReqId);
    return stepReqId;
  }

  Future<void> _waitWhileStepPaused(int stepReqId) async {
    while (_pauseGates.containsKey(stepReqId)) {
      final Completer<void>? gate = _pauseGates[stepReqId];
      if (gate == null || gate.isCompleted) break;
      await gate.future;
    }
  }

  void _cleanupCompletedTurnState(
      {required String convId,
      required String turnId,
      required int initialRequestId}) {
    final int? lastReqId = _turnToRequestId.remove(turnId);
    if (lastReqId != null && _convToRequestId[convId] == lastReqId) {
      _convToRequestId.remove(convId);
    } else if (_convToRequestId[convId] == initialRequestId) {
      _convToRequestId.remove(convId);
    }
    final bool ownsConvSlot =
        _convActiveTurns[convId] == null || _convActiveTurns[convId] == turnId;
    if (_convActiveTurns[convId] == turnId) _convActiveTurns.remove(convId);
    _pausedTurns.remove(turnId);
    _abortedTurns.remove(turnId);
    if (ownsConvSlot) {
      _pausedTurns.remove(convId);
      _abortedTurns.remove(convId);
    }
    for (final int rid in <int>{
      initialRequestId,
      if (lastReqId != null) lastReqId
    }) {
      final Completer<void>? gate = _pauseGates.remove(rid);
      if (gate != null && !gate.isCompleted) {
        gate.complete();
      }
    }
  }

  /// When true (`SessionExecutionMode.yolo` / Auto-Approve), skips interactive
  /// tool approval prompts while preserving filesystem/sandbox denylists.
  bool autoApproveAllTools = false;

  /// Configures whether [toolName] requires explicit user approval (`ToolApprovalRequested`)
  /// before executing during a browser agentic turn.
  void setToolRequiresApproval(String toolName, bool required) =>
      _setToolRequiresApprovalImpl(toolName, required);

  @override
  Future<void> init(AppConfig config) async {
    final String requestedFromConfig = resolveHubRepo(config.modelsDir ?? '');
    if (requestedFromConfig.isNotEmpty) _selectedModelId = requestedFromConfig;
    final String? model = _selectedModelId ?? defaultModelId;
    if (model == null || model.trim().isEmpty) return;
    await loadModel(model, maxContextLength: config.maxTurnTokens);
  }

  static const bool kWorkerProtocolHasReasoningChannel =
      WebGpuWorkerProtocol.kWorkerProtocolHasReasoningChannel;
  static const bool kWorkerProtocolHasToolCalling =
      WebGpuWorkerProtocol.kWorkerProtocolHasToolCalling;

  int get _effectiveTargetMaxContextLength =>
      configuredTargetMaxContextLength ?? defaultMaxContextLength;

  int get configuredMaxContextLength =>
      _initializedMaxContextLength ?? _effectiveTargetMaxContextLength;

  @override
  Future<BackendCaps> getCapabilities() async {
    await _capabilityGate.awaitProbe();
    final String? failure = _capabilityGate.workerFailure;
    if (failure != null) {
      throw WebGpuWorkerException(
          requestId: WebWorkerTransportException.diagnosticRequestId,
          error: failure);
    }
    return BackendCaps(
        supportsReasoning: kWorkerProtocolHasReasoningChannel,
        supportsTools: kWorkerProtocolHasToolCalling,
        maxContextLength: configuredMaxContextLength,
        executionPath: ExecutionPath.webGpu);
  }

  @override
  Future<List<ConversationSummary>> listConversations(Page page) =>
      _convStore.list(page);

  @override
  Future<String> createConversation(String preset) => _convStore.create(preset);

  @override
  Future<String> forkConversation(
          {required String id, String? fromMessageId, String? title}) =>
      _convStore.fork(id: id, fromMessageId: fromMessageId, title: title);

  @override
  Future<ConversationSummary> getConversation(String id) => _convStore.get(id);

  @override
  Future<void> deleteConversation(String id) async {
    await _convStore.delete(id);
    _queueManager.removeQueue(id);
  }

  @override
  Future<void> setBranch(String conv, String branch) =>
      _convStore.setBranch(conv, branch);

  late final WebGpuWorkspaceStorage _workspaceStorage;

  @override
  Future<TrajectoryPage> loadMessagesPage(String conv,
          {int? beforeIndex, required int limit}) =>
      _convStore.loadMessagesPage(conv, beforeIndex: beforeIndex, limit: limit);

  @override
  Future<TrajectoryMessage?> loadMessageFullPayload(
          String conv, String msgId) =>
      _convStore.loadMessageFullPayload(conv, msgId);

  @override
  Future<SessionState?> getSessionState() => _convStore.getSessionState();

  @override
  Future<void> putSessionState(SessionState state) =>
      _convStore.putSessionState(state);

  Future<List<String>> workspaceRoots() async => _workspaceStorage.roots();
  Future<List<String>> workspaceListDir(String p) async =>
      _workspaceStorage.listDir(p);
  Future<String> workspaceReadFile(String p) async =>
      _workspaceStorage.readFile(p);
  Future<void> workspaceWriteFile(String p, String c) async =>
      _workspaceStorage.writeFile(p, c);
  Future<Map<String, Object?>> _executeToolCall(
      String toolName, Map<String, Object?> params) async {
    final int requestId = ++_requestCounter;
    final Stopwatch sw = Stopwatch()..start();
    final Map<String, Object?> result =
        await _chatOrchestrator.dispatchWorkerToolCall(
            requestId: requestId,
            toolName: toolName,
            params: params,
            workspaceStorage: _workspaceStorage);
    sw.stop();
    _runHelper.recordToolCallTraffic(
        toolName: toolName,
        params: params,
        result: result,
        latencyMs: sw.elapsedMilliseconds);
    _storage['last_script_run'] = result;
    return result;
  }

  Future<Map<String, Object?>> runScript(String scriptSource,
      {Map<String, Object?> args = const <String, Object?>{}}) async {
    return _executeToolCall(
        'run_script', <String, Object?>{'script': scriptSource, 'args': args});
  }

  Future<Map<String, Object?>> renderMarkdownAst(String md) async {
    final FlmMdDocument ast = RustMarkdownBridge.parse(md);
    return <String, Object?>{
      'type': 'render_markdown_ast',
      'text': md,
      'blocks': ast.blocks.length,
      'ast': ast
    };
  }

  @override
  Stream<TurnEvent> send(String conv, UserInput input) =>
      sendMessage(conv, input: input);

  static UserInput _typedInput(String text) => UserInput(
      text: text,
      attachments: const <AttachmentRef>[],
      lineComments: const <LineCommentAnchor>[],
      inputProvenance: InputProvenance.typed);

  Stream<TurnEvent> regenerateMessage(String conv, String msg) async* {
    if (_convStore.usesOpfsWorkerStore) {
      await _convStore.ensureHydrated();
    }
    final RegeneratedOrEditedTurnContext popped =
        _convStore.popForRegenerateContext(conv, msg);
    final BackendService? delegate = cloudTurnDelegate;
    if (delegate is RemoteBackendService && popped.userMsgId != null) {
      delegate.rewindFromMessage(conv, popped.userMsgId!,
          fallbackPromptText: popped.promptText);
    }
    final UserInput input = UserInput(
            text: popped.promptText,
            attachments: popped.attachments,
            lineComments: const <LineCommentAnchor>[],
            modelOverride: popped.modelOverride,
            inputProvenance: InputProvenance.typed)
        .withClientMessageId(popped.userMsgId);
    yield* sendMessage(conv, input: input, modelId: popped.modelOverride);
  }

  @override
  Stream<TurnEvent> regenerate(String conv, String msg) =>
      regenerateMessage(conv, msg);

  Stream<TurnEvent> editMessage(String conv, String msg, String text) async* {
    if (_convStore.usesOpfsWorkerStore) {
      await _convStore.ensureHydrated();
    }
    final RegeneratedOrEditedTurnContext? preserved =
        _convStore.truncateForEditContext(conv, msg);
    final BackendService? delegate = cloudTurnDelegate;
    if (delegate is RemoteBackendService) {
      delegate.rewindFromMessage(conv, preserved?.userMsgId ?? msg,
          fallbackPromptText: preserved?.promptText);
    }
    final UserInput input = UserInput(
            text: text,
            attachments: preserved?.attachments ?? const <AttachmentRef>[],
            lineComments: const <LineCommentAnchor>[],
            modelOverride: preserved?.modelOverride,
            inputProvenance: InputProvenance.typed)
        .withClientMessageId(preserved?.userMsgId);
    yield* sendMessage(conv, input: input, modelId: preserved?.modelOverride);
  }

  @override
  Stream<TurnEvent> editAndBranch(String conv, String msg, String text) =>
      editMessage(conv, msg, text);

  /// Rewinds a failed or dangling turn starting at [msgId] (and delegates to [cloudTurnDelegate] when present).
  void rewindFromMessage(String conv, String msgId,
      {String? fallbackPromptText}) {
    _convStore.truncateForEdit(conv, msgId);
    final BackendService? delegate = cloudTurnDelegate;
    if (delegate is RemoteBackendService) {
      delegate.rewindFromMessage(conv, msgId,
          fallbackPromptText: fallbackPromptText);
    }
  }

  int? _resolveRequestIdForTurnOrConv(String turnOrConv) {
    final int? byTurn = _turnToRequestId[turnOrConv];
    if (byTurn != null) return byTurn;
    final int? byConv = _convToRequestId[turnOrConv];
    if (byConv != null) return byConv;
    return int.tryParse(turnOrConv.replaceFirst('turn_', ''));
  }

  @override
  Future<void> stop([String turn = '']) =>
      WebGpuWorkerCloudDelegateCoordinator.stopTrackedTurns(
          turn: turn,
          convStore: _convStore,
          turnToRequestId: _turnToRequestId,
          convToRequestId: _convToRequestId,
          convActiveTurns: _convActiveTurns,
          activeDelegatedCloudTurns: _activeDelegatedCloudTurns,
          abortedTurns: _abortedTurns,
          pausedTurns: _pausedTurns,
          abortedRequestIds: _abortedRequestIds,
          pauseGates: _pauseGates,
          pendingApprovals: _pendingApprovals,
          activeRequestId: _activeRequestId,
          cloudTurnDelegate: cloudTurnDelegate,
          resolveRequestId: _resolveRequestIdForTurnOrConv,
          abortGeneration: abortGeneration);

  @override
  bool isTurnPaused(String turn) {
    if (_pausedTurns.contains(turn)) return true;
    final activeTurn = _convActiveTurns[turn];
    if (activeTurn != null && _pausedTurns.contains(activeTurn)) return true;
    if (cloudTurnDelegate
        case final TurnPauseCapableBackendService pauseDelegate) {
      return pauseDelegate.isTurnPaused(turn) ||
          (activeTurn != null && pauseDelegate.isTurnPaused(activeTurn));
    }
    return false;
  }

  String? _delegatedCloudTurnFor(String turn, String? activeTurn) {
    final resolved = activeTurn ?? turn;
    return (_activeDelegatedCloudTurns.contains(turn) ||
            _activeDelegatedCloudTurns.contains(resolved))
        ? resolved
        : null;
  }

  Future<void> _sendTurnControlOp(String op, String turn, int? reqId) =>
      transport.sendRequestJson(<String, Object?>{
        'control_op': op,
        if (reqId != null) 'request_id': reqId,
        'turn_id': turn
      });

  @override
  Future<void> pauseTurn(String turn) async {
    _pausedTurns.add(turn);
    final activeTurn = _convActiveTurns[turn];
    if (activeTurn != null) _pausedTurns.add(activeTurn);
    final cloudTurn = _delegatedCloudTurnFor(turn, activeTurn);
    if (cloudTurn != null && cloudTurnDelegate != null) {
      await cloudTurnDelegate!.pauseTurn(cloudTurn);
      return;
    }
    final reqId = _resolveRequestIdForTurnOrConv(turn);
    if (reqId != null) _pauseGates.putIfAbsent(reqId, Completer<void>.new);
    await _sendTurnControlOp('pause_turn', turn, reqId);
  }

  @override
  Future<void> resumeTurn(String turn) async {
    _pausedTurns.remove(turn);
    final activeTurn = _convActiveTurns[turn];
    if (activeTurn != null) _pausedTurns.remove(activeTurn);
    for (final entry in _convActiveTurns.entries) {
      if (entry.value == turn) _pausedTurns.remove(entry.key);
    }
    final cloudTurn = _delegatedCloudTurnFor(turn, activeTurn);
    if (cloudTurn != null && cloudTurnDelegate != null) {
      await cloudTurnDelegate!.resumeTurn(cloudTurn);
      return;
    }
    final reqId = _resolveRequestIdForTurnOrConv(turn);
    if (reqId != null) {
      _pausedTurns.remove('turn_$reqId');
      final gate = _pauseGates.remove(reqId);
      if (gate != null && !gate.isCompleted) gate.complete();
    }
    await _sendTurnControlOp('resume_turn', turn, reqId);
  }

  @override
  Future<void> respondToApproval(String id, ApprovalDecision decision) async {
    _approvalDecisions[id] = decision;
    _storage['approval_decisions'] = Map<String, String>.fromEntries(
        _approvalDecisions.entries.map((e) => MapEntry(e.key, e.value.name)));
    final Completer<ApprovalDecision>? pending = _pendingApprovals.remove(id);
    if (pending != null && !pending.isCompleted) {
      pending.complete(decision);
      return;
    }
    await cloudTurnDelegate?.respondToApproval(id, decision);
  }

  Map<String, ApprovalDecision> get approvalDecisions =>
      Map<String, ApprovalDecision>.unmodifiable(_approvalDecisions);
  String? get foregroundConversationId => _foregroundConversationId;
  @override
  Stream<DownloadProgress> downloadModel(String id) =>
      streamBrowserModelDownload(repoId: id);

  @override
  Future<bool> cancelDownload(String id) => _cancelDownloadImpl(id);

  @override
  Future<void> deleteModel(String id) => _deleteModelImpl(id);

  @override
  Future<Uint8List> exportConversation(String conv, ExportFormat fmt) =>
      _convStore.exportConversation(conv, fmt);
  @override
  Stream<StatsFrame> getStatsStream() => _statsController.stream;
  @override
  Stream<LogRecord> getLogStream() => _logController.stream;

  /// Broadcast stream of cross-trajectory wakeup turns enqueued into OPFS by background scripts.
  Stream<WebTrajectoryWakeupTurn> get trajectoryWakeups =>
      _trajectoryWakeupController.stream;
  @override
  Future<List<ConversationSearchResult>> searchConversations(String query,
          {int limit = 50}) =>
      _convStore.searchConversations(query, limit: limit);

  @override
  Future<int> queueMessage(String conv, QueuedMessageItem item) async =>
      _queueManager.queueMessage(conv, item);

  @override
  Future<TurnQueueController> getQueue(String conv) async =>
      _queueManager.getQueue(conv);

  @override
  Future<QueuedMessageItem?> removeQueuedMessage(
      String conv, String qId) async {
    _consumeOpfsQueuedTurnIfTrackedImpl(conv, qId);
    return _queueManager.removeQueuedMessage(conv, qId);
  }

  @override
  Future<bool> reorderQueue(String conv, int fromIndex, int toIndex) async =>
      _queueManager.reorderQueue(conv, fromIndex, toIndex);

  @override
  Future<bool> editQueuedMessage(String conv, String qId, String text,
          List<String> attachments) async =>
      _queueManager.editQueuedMessage(conv, qId, text, attachments);

  @override
  Future<void> pauseQueue(String conv, {bool onError = false}) async =>
      _queueManager.pauseQueue(conv, onError: onError);
  @override
  Future<void> resumeQueue(String conv) async =>
      _queueManager.resumeQueue(conv);
  @override
  Future<void> clearQueue(String conv) async => _queueManager.clearQueue(conv);

  @override
  Stream<TurnEvent> interruptAndSendNow(String conv, String queueId,
          {String? currentTurn}) =>
      _interruptAndSendNowImpl(conv, queueId, currentTurn: currentTurn);

  @override
  Stream<TurnEvent> startRun(RunSpec spec, UserInput input) =>
      _runHelper.startRun(
          spec: spec,
          input: input,
          sendTurn: send,
          executeToolCall: (ClientParsedToolCall call) async =>
              jsonEncode(await _executeToolCall(call.name, call.arguments)),
          maxSteps: maxAgenticToolSteps);

  @override
  Future<void> stopRun(String runId) => _runHelper.stopRun(runId,
      onStopTurn: (String? turnId) => stop(turnId ?? ''));
  @override
  Future<List<RunSnapshot>> getRuns() => _getRunsImpl();

  @override
  Future<SwarmActivitySummary> getSwarmActivitySummary() async {
    final List<RunSnapshot> runs = await getRuns();
    return ClientAgenticRunHelper.computeSwarmActivitySummary(runs);
  }

  /// Whether live browser Hugging Face Hub discovery RPCs are available on [transport].
  bool get supportsLiveHubDiscovery => kIsWeb;

  @override
  Future<List<HubModelSummaryDto>> searchHubModelsOnBackend(
          HubSearchRequestDto request) =>
      _searchHubModelsOnBackendImpl(request);

  /// Fetches live enriched [HfHubModelEntry] items for [HfBrowserDownloadNotifier].
  Future<List<HfHubModelEntry>> searchBrowserHubEntries(
          {String? query,
          required HfHubSizeOption size,
          required HfHubModalityOption modality,
          required HfHubSortOption sort,
          int limit = 24,
          String? hfToken}) =>
      _searchBrowserHubEntriesImpl(
          query: query,
          size: size,
          modality: modality,
          sort: sort,
          limit: limit,
          hfToken: hfToken);

  @override
  Future<RunSnapshot?> getRun(String runId) async => _runHelper.getRun(runId);
  @override
  Future<List<RunSnapshot>> getChildRuns(String parentId) async =>
      _runHelper.getChildRuns(parentId);
  @override
  Future<void> setForeground(String? conversationId) async =>
      _storage['foreground_conversation_id'] =
          _foregroundConversationId = conversationId;
  @override
  Future<List<McpRpcLogEntry>> getMcpTrafficLogs(
          {String? serverId, int? limit}) async =>
      _runHelper.getMcpTrafficLogs(serverId: serverId, limit: limit);

  void dispose() => _disposeImpl();

  void reloadWorkspaceFromStorage() =>
      _workspaceStorage.reloadFromBrowserStorage();
  Future<void> respondToQuestion(String convId, String answer,
          {String? questionId}) =>
      executeSlashCommand(convId, '/answer ${answer.trim()}');

  @override
  Future<SlashCommandOutcome> executeSlashCommandOnBackend(
          String convId, String cmd) =>
      _executeSlashCommandOnBackendImpl(convId, cmd);
}
