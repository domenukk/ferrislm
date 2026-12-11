import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:ferrislm_app/src/core/constants/app_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_io.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_store_codec.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/composer/models/slash_command_descriptors_generated.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_token_counter.dart';
import 'package:ferrislm_app/src/features/mcp/mcp_models.dart';
import 'package:ferrislm_app/src/features/model/models/model_fitness_dto.dart';
import 'package:ferrislm_app/src/features/settings/data/browser_config_storage.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart' hide SlashCommandOutcome;
import 'package:ferrislm_app/src/rust/api/mirror/errors.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart'
    hide McpRpcDirection, McpRpcLogEntry;
import 'package:flutter/foundation.dart' show kIsWeb;

import 'mock_backend_fixtures.dart';
import 'mock_inference_script.dart';

export 'mock_backend_fixtures.dart';

part 'mock_backend_service_queue_and_runs.dart';
part 'mock_backend_service_trajectories.dart';

/// Registers [MockBackendService] as the default test backend factory when
/// `RustLib.instance.initialized` is false in widget tests (`L168.A.1`).
void ensureDefaultTestBackendRegistered() {
  BackendServiceProviderConfig.defaultTestBackendFactory ??=
      () => MockBackendService(seedConversations: false);
  if (!DynamicLibraryChatRuntimeService.instance.hasBoundKeyActionSymbols) {
    ComposerTokenCounter.ffiCountTokensOverride ??=
        (String text) => text.trim().isEmpty ? 0 : (text.length + 3) ~/ 4;
    debugOverrideModelFitnessEvaluator ??= ({
      required String modelId,
      required int weightBytes,
      int? numHiddenLayers,
      required int availableRamBytes,
    }) {
      final int kvBytes = ((numHiddenLayers ?? 28) * 4 * 1024 * 1024);
      final int planned = weightBytes + kvBytes;
      final ModelFitVerdict verdict = planned <= (availableRamBytes * 3) ~/ 5
          ? ModelFitVerdict.fit
          : (planned <= availableRamBytes
              ? ModelFitVerdict.tight
              : ModelFitVerdict.oom);
      return ModelFitnessDto(
        modelId: modelId,
        verdict: verdict,
        badgeLabel: verdict.badgeLabel,
        plannedContextLen: 4096,
        plannedPrefillChunk: 2048,
        residentWeightBytes: weightBytes,
        kvCacheBytes: kvBytes,
        totalPlannedBytes: planned,
        availableBudgetBytes: availableRamBytes,
        shortfallBytes:
            planned > availableRamBytes ? planned - availableRamBytes : 0,
      );
    };
  }
}

final bool _registerDefaultTestBackend = () {
  ensureDefaultTestBackendRegistered();
  return true;
}();

/// In-memory test backend that replays scripted inference for widget and integration tests.
class MockBackendService
    implements
        BackendService,
        HubSearchCapableBackendService,
        SlashCapableBackendService,
        SandboxCapableBackendService {
  final Duration firstTokenDelay;
  final Duration interTokenDelay;
  final Duration toolExecutionDelay;
  final Duration downloadStepDelay;
  ExecutionPath activeExecutionPath;

  final List<ConversationSummary> _conversations = <ConversationSummary>[];
  final Map<String, Completer<ApprovalDecision>> _pendingApprovals =
      <String, Completer<ApprovalDecision>>{};
  final Set<String> _stoppedTurns = <String>{};
  final Map<String, TurnQueueController> _queues =
      <String, TurnQueueController>{};
  final List<ModelCatalogueEntry> _catalogue = <ModelCatalogueEntry>[];
  final Map<String, List<TrajectoryMessage>> _trajectories =
      <String, List<TrajectoryMessage>>{};
  SessionState? _sessionState;
  int _turnCounter = 0;
  final BrowserConfigStorage? _browserStorage;

  MockBackendService({
    this.activeExecutionPath = ExecutionPath.mock,
    List<ConversationSummary>? initialConversations,
    bool seedConversations = false,
    List<ModelCatalogueEntry>? catalogue,
    this.firstTokenDelay = MockInferenceTiming.timeToFirstToken,
    this.interTokenDelay = MockInferenceTiming.interToken,
    this.toolExecutionDelay = MockInferenceTiming.toolExecution,
    this.downloadStepDelay = MockInferenceTiming.downloadStep,
    BrowserConfigStorage? browserStorage,
  }) : _browserStorage = browserStorage ??
            (kIsWeb && initialConversations == null && !seedConversations
                ? const BrowserConfigStorage()
                : null) {
    assert(_registerDefaultTestBackend);
    BackendServiceProviderConfig.defaultTestBackendFactory ??=
        () => MockBackendService(seedConversations: false);
    if (initialConversations != null) {
      _conversations.addAll(initialConversations);
    }
    if (seedConversations) {
      _seedConversations();
    }
    if (_conversations.isEmpty && _browserStorage != null) {
      final HydratedBrowserConversationStore? hydrated =
          WebGpuWorkerStoreCodec.loadStoreSnapshot(
        storage: _browserStorage,
        storageKey: WebGpuWorkerStoreCodec.mockStoreStorageKey,
      );
      if (hydrated != null) {
        _conversations.addAll(hydrated.conversations);
        _trajectories.addAll(hydrated.trajectories);
        _sessionState = hydrated.sessionState;
        _turnCounter = hydrated.trajectories.values
            .fold<int>(0, (int acc, List<MessageNodeDto> l) => acc + l.length);
      }
    }
    _catalogue.addAll(catalogue ?? defaultCatalogue());
  }

  void _persistBrowserStore() {
    final BrowserConfigStorage? storage = _browserStorage;
    if (storage == null) return;
    WebGpuWorkerStoreCodec.saveStoreSnapshot(
      storage: storage,
      storageKey: WebGpuWorkerStoreCodec.mockStoreStorageKey,
      conversations: _conversations,
      trajectories: _trajectories,
      sessionState: _sessionState,
    );
  }

  /// Builds the scripted default catalogue: two installed entries and one downloadable entry.
  static List<ModelCatalogueEntry> defaultCatalogue() =>
      MockBackendFixtures.defaultCatalogue();

  static ModelCatalogueEntry _installedEntry({
    required String id,
    required bool supportsVision,
    required bool supportsAudio,
  }) =>
      MockBackendFixtures.installedEntry(
        id: id,
        supportsVision: supportsVision,
        supportsAudio: supportsAudio,
      );

  /// Creates a mock that streams without any delay, for deterministic tests.
  factory MockBackendService.instant({
    ExecutionPath activeExecutionPath = ExecutionPath.mock,
    List<ConversationSummary>? initialConversations,
    bool seedConversations = false,
  }) {
    return MockBackendService(
      activeExecutionPath: activeExecutionPath,
      initialConversations: initialConversations,
      seedConversations: seedConversations,
      firstTokenDelay: Duration.zero,
      interTokenDelay: Duration.zero,
      toolExecutionDelay: Duration.zero,
      downloadStepDelay: Duration.zero,
    );
  }

  void _seedConversations() {
    final seeded = MockBackendFixtures.buildSeedConversations(
      startConversationIndex: _conversations.length,
      startTurnCounter: _turnCounter,
      modelName: activeExecutionPath.name,
    );
    _turnCounter = seeded.nextTurnCounter;
    _conversations.addAll(seeded.conversations);
    for (final entry in seeded.trajectories.entries) {
      seedTrajectory(entry.key, entry.value);
    }
  }

  /// Allocates the identifiers of the next scripted turn.
  ({String turnId, String messageId, String toolCallId}) _nextTurnIds() {
    _turnCounter += 1;
    final turnId = 'turn_mock_$_turnCounter';
    return (
      turnId: turnId,
      messageId: 'msg_mock_$_turnCounter',
      toolCallId: '${turnId}_tool',
    );
  }

  /// Completion tokens reported for a fully streamed [script] answer.
  static int _scriptedCompletionTokens(MockInferenceScript script) =>
      MockBackendFixtures.scriptedCompletionTokens(script);

  ConversationSummary _summary({
    required String id,
    required String title,
    required String preset,
    int messageCount = 0,
  }) =>
      MockBackendFixtures.buildSummary(
        id: id,
        title: title,
        preset: preset,
        messageCount: messageCount,
      );

  @override
  Future<void> init(AppConfig config) async {}

  @override
  Future<BackendCaps> getCapabilities() async {
    return BackendCaps(
      supportsReasoning: true,
      supportsTools: true,
      maxContextLength: AppConstants.defaultMaxContextLength,
      executionPath: activeExecutionPath,
    );
  }

  @override
  Future<List<ConversationSummary>> listConversations(Page page) async {
    final start = page.offset.toInt();
    final count = page.limit.toInt();
    if (start >= _conversations.length) return <ConversationSummary>[];
    return _conversations.skip(start).take(count).toList();
  }

  @override
  Future<String> createConversation(String preset) async {
    _turnCounter += 1;
    final id = 'conv_${DateTime.now().millisecondsSinceEpoch}_$_turnCounter';
    _conversations.insert(
      0,
      _summary(id: id, title: 'Conversation $id', preset: preset),
    );
    _persistBrowserStore();
    return id;
  }

  @override
  Future<ConversationSummary> getConversation(String id) async {
    return _conversations.firstWhere(
      (c) => c.id.field0 == id,
      orElse: () =>
          throw ChatError.conversationNotFound(id: ConversationId(field0: id)),
    );
  }

  @override
  Future<void> deleteConversation(String id) async {
    _conversations.removeWhere((c) => c.id.field0 == id);
    _trajectories.remove(id);
    _persistBrowserStore();
  }

  @override
  Future<void> renameConversation(String id, String title) async {
    final String trimmed = title.trim();
    if (trimmed.isEmpty) return;
    final int idx = _conversations.indexWhere((c) => c.id.field0 == id);
    if (idx != -1) {
      final ConversationSummary prev = _conversations[idx];
      _conversations[idx] = ConversationSummary(
        id: prev.id,
        title: trimmed,
        createdAt: prev.createdAt,
        updatedAt: prev.updatedAt,
        messageCount: prev.messageCount,
        activeBranch: prev.activeBranch,
        preset: prev.preset,
      );
      _persistBrowserStore();
    }
  }

  @override
  Future<String> forkConversation({
    required String id,
    String? fromMessageId,
    String? title,
  }) async {
    _turnCounter += 1;
    final newId =
        'conv_fork_${DateTime.now().millisecondsSinceEpoch}_$_turnCounter';
    final parent = _conversations.firstWhere(
      (c) => c.id.field0 == id,
      orElse: () => _summary(
        id: id,
        title: 'Conversation $id',
        preset: 'default',
      ),
    );
    final List<TrajectoryMessage> sourceMessages =
        _trajectories[id] ?? const <TrajectoryMessage>[];
    final List<TrajectoryMessage> forkedMessages;
    if (fromMessageId != null && fromMessageId.isNotEmpty) {
      final int cutoffIdx = sourceMessages.indexWhere(
        (TrajectoryMessage m) => m.id.field0 == fromMessageId,
      );
      forkedMessages = cutoffIdx >= 0
          ? List<TrajectoryMessage>.from(
              sourceMessages.sublist(0, cutoffIdx + 1),
            )
          : List<TrajectoryMessage>.from(sourceMessages);
    } else {
      forkedMessages = List<TrajectoryMessage>.from(sourceMessages);
    }
    _trajectories[newId] = forkedMessages;
    _conversations.insert(
      0,
      _summary(
        id: newId,
        title: title ?? 'Fork: ${parent.title}',
        preset: parent.preset.field0,
        messageCount: forkedMessages.length,
      ),
    );
    _persistBrowserStore();
    return newId;
  }

  @override
  Future<void> setBranch(String conv, String branch) async {}

  /// Replaces the recorded trajectory for [conv] (test seeding hook).
  void seedTrajectory(String conv, List<TrajectoryMessage> messages) =>
      _seedTrajectoryImpl(conv, messages);

  @override
  Future<TrajectoryPage> loadMessagesPage(
    String conv, {
    int? beforeIndex,
    required int limit,
  }) =>
      _loadMessagesPageImpl(conv, beforeIndex: beforeIndex, limit: limit);

  @override
  Future<TrajectoryMessage?> loadMessageFullPayload(
    String conv,
    String messageId,
  ) =>
      _loadMessageFullPayloadImpl(conv, messageId);

  @override
  Future<SessionState?> getSessionState() async => _sessionState;

  @override
  Future<void> putSessionState(SessionState state) async {
    _sessionState = state;
    _persistBrowserStore();
  }

  @override
  Stream<TurnEvent> send(String conv, UserInput input) {
    final promptTitle = input.text.trim();
    String? titleToEmit;
    final convIdx = _conversations.indexWhere((c) => c.id.field0 == conv);
    if (convIdx != -1) {
      final existing = _conversations[convIdx];
      final isDefault = existing.title.startsWith('Conversation ') ||
          existing.title == 'New Conversation' ||
          existing.title == 'New Chat' ||
          existing.title.trim().isEmpty;
      final newTitle =
          (isDefault && promptTitle.isNotEmpty) ? promptTitle : existing.title;
      if (isDefault && promptTitle.isNotEmpty) {
        titleToEmit = promptTitle;
      }
      _conversations[convIdx] = ConversationSummary(
        id: existing.id,
        title: newTitle,
        createdAt: existing.createdAt,
        updatedAt: BigInt.from(DateTime.now().millisecondsSinceEpoch ~/ 1000),
        messageCount: existing.messageCount + BigInt.two,
        activeBranch: existing.activeBranch,
        preset: existing.preset,
      );
    }
    _recordUserMessage(conv, input.text, input.attachments);
    return _runTurn(
      MockInferenceScript.forPrompt(input.text),
      conv: conv,
      titleToEmit: titleToEmit,
    );
  }

  @override
  Stream<TurnEvent> regenerate(String conv, String msg) {
    return _runTurn(MockInferenceScript.regenerated, conv: conv);
  }

  @override
  Stream<TurnEvent> editAndBranch(String conv, String msg, String text) {
    _recordUserMessage(conv, text, const <AttachmentRef>[]);
    return _runTurn(MockInferenceScript.forPrompt(text), conv: conv);
  }

  @override
  Future<void> stop(String turn) async {
    _stoppedTurns.add(turn);
  }

  @override
  Future<void> respondToApproval(String id, ApprovalDecision decision) async {
    final pending = _pendingApprovals.remove(id);
    if (pending != null && !pending.isCompleted) {
      pending.complete(decision);
    }
  }

  /// Replays [script] as a turn event stream for conversation [conv].
  ///
  /// Only turns that reach [TurnCompleted] are appended to the mock's trajectory record;
  /// stopped or denied turns leave no assistant entry.
  Stream<TurnEvent> _runTurn(
    MockInferenceScript script, {
    required String conv,
    String? titleToEmit,
  }) async* {
    final ids = _nextTurnIds();
    final turnId = ids.turnId;
    final messageId = ids.messageId;
    final toolCallId = ids.toolCallId;
    yield TurnStarted(turnId: turnId, messageId: messageId);
    if (titleToEmit != null && titleToEmit.isNotEmpty) {
      yield TitleGenerated(titleToEmit);
    }

    if (firstTokenDelay > Duration.zero) {
      await Future<void>.delayed(firstTokenDelay);
    }

    await for (final chunk in _chunks(script.reasoning)) {
      if (_isStopped(turnId)) return;
      yield ReasoningDelta(chunk);
    }

    final tool = script.tool;
    if (tool != null) {
      final callId = toolCallId;
      if (tool.requiresApproval) {
        yield ToolApprovalRequested(
          approvalId: callId,
          toolName: tool.name,
          formattedArguments: tool.formattedArguments,
        );
        final decision = await _awaitApproval(callId);
        if (decision != ApprovalDecision.allowOnce &&
            decision != ApprovalDecision.allowConversation) {
          // The tool never ran, so no tool card is emitted for it.
          yield const TurnFailed(MockTurnMessages.toolDeniedFailure);
          return;
        }
      }
      if (_isStopped(turnId)) return;
      yield ToolCallStarted(
        callId: callId,
        toolName: tool.name,
        argumentsJson: tool.argumentsJson,
      );
      if (toolExecutionDelay > Duration.zero) {
        await Future<void>.delayed(toolExecutionDelay);
      }
      yield ToolCallCompleted(
        callId: callId,
        succeeded: true,
        resultPreview: tool.resultPreview,
        duration: toolExecutionDelay,
      );
    }

    await for (final chunk in _chunks(script.answer)) {
      if (_isStopped(turnId)) return;
      yield TextDelta(chunk);
    }

    yield const TurnStatsSampled(
      tokensPerSecond: MockInferenceTiming.reportedTokensPerSecond,
      ttftMs: MockInferenceTiming.reportedTtftMs,
      interTokenLatencyMs: MockInferenceTiming.reportedInterTokenLatencyMs,
    );
    final reportedCompletionTokens = _scriptedCompletionTokens(script);
    final int reportedPromptTokens = _wordCount(script.reasoning) > 0
        ? _wordCount(script.reasoning)
        : _wordCount(script.answer).clamp(1, 4096);
    _recordAssistantMessage(
      conv: conv,
      messageId: messageId,
      script: script,
      toolCallId: toolCallId,
      completionTokens: reportedCompletionTokens,
      status: TurnExecutionStatus.completed,
    );
    yield TurnCompleted(
      promptTokens: reportedPromptTokens,
      completionTokens: reportedCompletionTokens,
      tokensPerSecond: MockInferenceTiming.reportedTokensPerSecond,
      ttftMs: MockInferenceTiming.reportedTtftMs,
      modelId: MockModelCatalogue.installedMultimodalId,
      weightsFormat: 'Affine 4-bit (group=64)',
      peakRssBytes: MockInferenceTiming.reportedHostRssBytes,
      peakVramBytes: 671088640,
      expertsLoadedFromDiskCount: 8,
      bytesStreamedFromDisk: 33554432,
      expertActivationHeatmap: const <List<int>>[
        <int>[6, 1, 0, 4, 2, 0, 5, 1],
        <int>[2, 5, 3, 0, 6, 1, 0, 3],
        <int>[0, 3, 7, 2, 1, 4, 2, 0],
        <int>[4, 0, 2, 6, 0, 5, 3, 2],
      ],
      layerTimings: const <LayerTimingBreakdownModel>[
        LayerTimingBreakdownModel(
          layerIdx: 0,
          attentionUs: 380,
          moeRoutingUs: 72,
          moeDispatchUs: 840,
          repairIoUs: 0,
        ),
        LayerTimingBreakdownModel(
          layerIdx: 1,
          attentionUs: 395,
          moeRoutingUs: 76,
          moeDispatchUs: 890,
          repairIoUs: 120,
        ),
        LayerTimingBreakdownModel(
          layerIdx: 2,
          attentionUs: 370,
          moeRoutingUs: 70,
          moeDispatchUs: 810,
          repairIoUs: 0,
        ),
        LayerTimingBreakdownModel(
          layerIdx: 3,
          attentionUs: 405,
          moeRoutingUs: 78,
          moeDispatchUs: 910,
          repairIoUs: 145,
        ),
      ],
    );
  }

  Future<ApprovalDecision> _awaitApproval(String approvalId) {
    final completer = Completer<ApprovalDecision>();
    _pendingApprovals[approvalId] = completer;
    return completer.future;
  }

  bool _isStopped(String turnId) => _stoppedTurns.contains(turnId);

  /// Splits [text] into whitespace-preserving chunks paced by [interTokenDelay].
  Stream<String> _chunks(String text) async* {
    final words = text.split(' ');
    for (var i = 0; i < words.length; i += kMockChunkWordCount) {
      final end = (i + kMockChunkWordCount).clamp(0, words.length);
      final chunk = words.sublist(i, end).join(' ');
      yield i == 0 ? chunk : ' $chunk';
      if (interTokenDelay > Duration.zero) {
        await Future<void>.delayed(interTokenDelay);
      }
    }
  }

  static int _wordCount(String text) =>
      text.split(RegExp(r'\s+')).where((w) => w.isNotEmpty).length;

  @override
  Stream<DownloadProgress> downloadModel(String id) async* {
    final bool alreadyReady = _catalogue.any(
      (ModelCatalogueEntry e) =>
          (e.id == id || e.hubRepo == id) &&
          e.installState == ModelInstallState.ready,
    );
    if (!alreadyReady) {
      yield DownloadProgress.downloading(
        doneBytes: BigInt.from(500000000),
        totalBytes: BigInt.from(1000000000),
        bytesPerS: 25000000.0,
        etaSecs: BigInt.from(20),
      );
      if (downloadStepDelay > Duration.zero) {
        await Future<void>.delayed(downloadStepDelay);
      }
      _setInstallState(id, ModelInstallState.ready);
    }
    yield DownloadProgress.ready(
      path: 'models/$id',
      bytesOnDisk: BigInt.from(1000000000),
    );
  }

  @override
  Future<bool> cancelDownload(String id) async {
    _setInstallState(id, ModelInstallState.notInstalled);
    return true;
  }

  @override
  Future<void> deleteModel(String id) async {
    _setInstallState(id, ModelInstallState.notInstalled);
  }

  void _setInstallState(String id, ModelInstallState state) {
    for (int i = 0; i < _catalogue.length; i++) {
      final ModelCatalogueEntry entry = _catalogue[i];
      if (entry.id == id) {
        _catalogue[i] = ModelCatalogueEntry(
          id: entry.id,
          hubRepo: entry.hubRepo,
          installState: state,
          statusMessage: null,
          localPath:
              state == ModelInstallState.ready ? 'models/${entry.id}' : null,
          diskUsageBytes: state == ModelInstallState.ready
              ? BigInt.from(MockModelCatalogue.installedDiskUsageBytes)
              : BigInt.zero,
          appRamOverheadBytes: entry.appRamOverheadBytes,
          architecture: entry.architecture,
          numHiddenLayers: entry.numHiddenLayers,
          quantization: entry.quantization,
          supportsVision: entry.supportsVision,
          supportsAudio: entry.supportsAudio,
          supportsThinking: entry.supportsThinking,
          supportsTools: entry.supportsTools,
        );
        return;
      }
    }
    if (state == ModelInstallState.ready) {
      _catalogue.add(
          _installedEntry(id: id, supportsVision: false, supportsAudio: false));
    }
  }

  @override
  Future<List<ModelCatalogueEntry>> listModels() async =>
      List<ModelCatalogueEntry>.unmodifiable(_catalogue);

  @override
  Future<Uint8List> exportConversation(String conv, ExportFormat fmt) async {
    final text = fmt == ExportFormat.jsonl
        ? '{"type":"header","format":"flm.trajectory.jsonl","version":1,'
            '"tree":{"conversation_id":"$conv"}}\n'
        : '# Export of Conversation $conv\n\n*Generated by Flm*';
    return Uint8List.fromList(utf8.encode(text));
  }

  @override
  Stream<StatsFrame> getStatsStream() async* {
    var convTokensIn = 0;
    var convTokensOut = 0;
    var turnTokensIn = 0;
    var turnTokensOut = 0;
    for (final messages in _trajectories.values) {
      for (final m in messages) {
        if (m.role == Role.user || m.role == Role.system) {
          convTokensIn += m.effectiveTokens;
          if (m.effectiveTokens > 0) {
            turnTokensIn = m.effectiveTokens;
          }
        } else {
          final int promptTok = m.stats?.promptTokens ?? 0;
          if (promptTok > 0) {
            convTokensIn += promptTok;
            turnTokensIn = promptTok;
          }
          convTokensOut += m.effectiveTokens;
          turnTokensOut = m.effectiveTokens;
        }
      }
    }
    final turnTokensTotal = turnTokensIn + turnTokensOut;
    final convTokensTotal = convTokensIn + convTokensOut;
    final double prefillTokPerSec =
        (turnTokensIn > 0 && MockInferenceTiming.reportedTtftMs > 0)
            ? (turnTokensIn * 1000.0 / MockInferenceTiming.reportedTtftMs)
            : MockInferenceTiming.reportedTokensPerSecond;
    yield StatsFrame(
      tokensPerSecond: MockInferenceTiming.reportedTokensPerSecond,
      ttftMs: MockInferenceTiming.reportedTtftMs,
      interTokenLatencyMs: MockInferenceTiming.reportedInterTokenLatencyMs,
      interTokenLatencyP50Ms: MockInferenceTiming.reportedInterTokenLatencyMs,
      interTokenLatencyP95Ms: MockInferenceTiming.reportedInterTokenLatencyMs,
      prefillTokensPerSecond: prefillTokPerSec,
      activeSessions: BigInt.from(_conversations.length),
      queueDepth: BigInt.zero,
      turnTokensIn: turnTokensIn,
      turnTokensOut: turnTokensOut,
      turnTokensTotal: turnTokensTotal,
      convTokensIn: convTokensIn,
      convTokensOut: convTokensOut,
      convTokensTotal: convTokensTotal,
      lifetimeTokensIn: BigInt.from(convTokensIn),
      lifetimeTokensOut: BigInt.from(convTokensOut),
      lifetimeTokensTotal: BigInt.from(convTokensTotal),
      contextUsed: convTokensTotal,
      contextBudget: AppConstants.defaultMaxContextLength,
      compactionCount: 0,
      memoryReclaimedBytes: BigInt.zero,
      hostRssBytes: BigInt.zero,
    );
  }

  @override
  Stream<LogRecord> getLogStream() async* {}

  @override
  Future<List<ConversationSearchResult>> searchConversations(
    String query, {
    int limit = 50,
  }) async {
    final q = query.toLowerCase().trim();
    if (q.isEmpty) return <ConversationSearchResult>[];
    final results = <ConversationSearchResult>[];
    for (final conv in _conversations) {
      final title = conv.title;
      final lowerTitle = title.toLowerCase();
      final matchIdx = lowerTitle.indexOf(q);
      if (matchIdx >= 0) {
        results.add(
          ConversationSearchResult(
            conversationId: conv.id,
            conversationTitle: title,
            messageId: null,
            role: null,
            score: 1.0,
            snippet: title,
            highlightOffsets: <HighlightOffset>[
              HighlightOffset(
                start: BigInt.from(matchIdx),
                end: BigInt.from(matchIdx + q.length),
              ),
            ],
            timestamp: conv.updatedAt,
          ),
        );
      }
      if (results.length >= limit) break;
    }
    return results;
  }

  @override
  Future<int> queueMessage(String conv, QueuedMessageItem item) =>
      _queueMessageImpl(conv, item);

  @override
  Future<TurnQueueController> getQueue(String conv) => _getQueueImpl(conv);

  @override
  Future<QueuedMessageItem?> removeQueuedMessage(
    String conv,
    String queueId,
  ) =>
      _removeQueuedMessageImpl(conv, queueId);

  @override
  Future<bool> reorderQueue(String conv, int fromIndex, int toIndex) =>
      _reorderQueueImpl(conv, fromIndex, toIndex);

  @override
  Future<bool> editQueuedMessage(
    String conv,
    String queueId,
    String newText,
    List<String> newAttachments,
  ) =>
      _editQueuedMessageImpl(conv, queueId, newText, newAttachments);

  @override
  Future<void> pauseQueue(String conv, {bool onError = false}) =>
      _pauseQueueImpl(conv, onError: onError);

  @override
  Future<void> resumeQueue(String conv) => _resumeQueueImpl(conv);

  @override
  Future<void> clearQueue(String conv) => _clearQueueImpl(conv);

  @override
  Stream<TurnEvent> interruptAndSendNow(
    String conv,
    String queueId, {
    String? currentTurn,
  }) =>
      _interruptAndSendNowImpl(conv, queueId, currentTurn: currentTurn);

  final List<RunSnapshot> _runs = <RunSnapshot>[];

  /// Replaces the active/historical swarm runs for test seeding and UI previews.
  void seedRuns(List<RunSnapshot> runs) => _seedRunsImpl(runs);

  @override
  Stream<TurnEvent> startRun(RunSpec spec, UserInput input) =>
      _startRunImpl(spec, input);

  @override
  Future<void> stopRun(String runId) => _stopRunImpl(runId);

  @override
  Future<List<RunSnapshot>> getRuns() => _getRunsImpl();

  @override
  Future<SwarmActivitySummary> getSwarmActivitySummary() =>
      _getSwarmActivitySummaryImpl();

  @override
  Future<RunSnapshot?> getRun(String runId) => _getRunImpl(runId);

  @override
  Future<List<RunSnapshot>> getChildRuns(String parentId) =>
      _getChildRunsImpl(parentId);

  @override
  Future<void> setForeground(String? conversationId) =>
      _setForegroundImpl(conversationId);

  @override
  Future<List<McpRpcLogEntry>> getMcpTrafficLogs({
    String? serverId,
    int? limit,
  }) =>
      _getMcpTrafficLogsImpl(serverId: serverId, limit: limit);

  /// Recorded Hub search requests for test inspection.
  final List<HubSearchRequestDto> recordedHubSearchRequests =
      <HubSearchRequestDto>[];

  @override
  Future<List<ModelSizeBucketDescriptorDto>> listModelSizeBuckets() =>
      _listModelSizeBucketsImpl();

  @override
  Future<List<HubModelSummaryDto>> searchHubModels(
    HubSearchRequestDto request,
  ) =>
      _searchHubModelsImpl(request);

  /// Filters and sorts the curated Hugging Face Hub model catalog for [request].
  static List<HubModelSummaryDto> filterCuratedHubCatalog(
    HubSearchRequestDto request,
  ) =>
      MockBackendFixtures.filterCuratedHubCatalog(request);

  @override
  Future<SlashCommandOutcome> executeSlashCommand(
    String convId,
    String cmd,
  ) =>
      executeSlashCommandOnBackend(convId, cmd);

  Future<SlashCommandOutcome> executeSlashCommandOnBackend(
    String convId,
    String cmd,
  ) async {
    final overrideFn =
        BackendServiceSlashAndRuntimeCatalog.ffiSlashCommandEvaluatorOverride;
    final SlashCommandOutcome outcome = overrideFn != null
        ? await overrideFn(convId, cmd)
        : _evaluateMockTestSlashCommand(convId, cmd);
    switch (outcome) {
      case SlashOutcomeUndone():
        stepBackTrajectoryTurns(convId, 1);
      case SlashOutcomeRewound(:final turns, :final mode):
        if (mode.trim().toLowerCase() != 'code') {
          stepBackTrajectoryTurns(convId, turns);
        }
      case SlashOutcomeClear():
        clearTrajectory(convId);
      default:
        break;
    }
    return outcome;
  }

  static SlashCommandOutcome _evaluateMockTestSlashCommand(
    String convId,
    String cmd,
  ) {
    final String trimmed = cmd.trim();
    final List<String> parts = trimmed
        .split(RegExp(r'\s+'))
        .where((String s) => s.isNotEmpty)
        .toList(growable: false);
    final String head = parts.isNotEmpty ? parts.first.toLowerCase() : '';
    final String rest = trimmed.length > head.length
        ? trimmed.substring(head.length).trim()
        : '';
    return switch (head) {
      '/clear' => const SlashCommandOutcome.clear(),
      '/undo' => const SlashCommandOutcome.undone(messageCount: 1),
      '/think' => SlashCommandOutcome.thinkingChanged(
          mode: rest.isEmpty ? 'auto' : rest.toLowerCase(),
        ),
      '/plan' => SlashCommandOutcome.planModeChanged(
          enabled: rest.isEmpty ||
              rest.toLowerCase() == 'on' ||
              rest.toLowerCase() == 'true',
          approved: rest.toLowerCase() == 'approve',
        ),
      '/model' => SlashCommandOutcome.modelSwitched(modelId: rest),
      '/tools' => SlashCommandOutcome.message(
          text: BackendServiceSlashAndRuntimeCatalog.formatGroupedToolsSummary(
            excludeMobileOnly: false,
          ),
        ),
      '/help' => () {
          final StringBuffer buf = StringBuffer(
            '### ferrisLM Slash Commands (${GeneratedSlashCommands.all.length} available)\n\n',
          );
          for (final CanonicalSlashCommandDescriptor c
              in GeneratedSlashCommands.all) {
            buf.writeln('- `${c.usage}` — ${c.description}');
          }
          return SlashCommandOutcome.message(text: buf.toString().trimRight());
        }(),
      '/rewind' => () {
          final List<String> tokens = rest.isEmpty
              ? const <String>[]
              : rest
                  .split(RegExp(r'\s+'))
                  .where((String s) => s.isNotEmpty)
                  .toList(growable: false);
          final int turns =
              tokens.isNotEmpty ? (int.tryParse(tokens.first) ?? 1) : 1;
          final String mode =
              tokens.length > 1 ? tokens[1].toLowerCase() : 'conversation';
          return SlashCommandOutcome.rewound(
            turns: turns,
            mode: mode,
            targetNodeId: 'node_rewound',
            restoredFilesCount: 0,
            summary: 'Rewound $turns turn(s) ($mode).',
          );
        }(),
      _ => SlashCommandOutcome.message(text: 'Executed `$trimmed` on $convId.'),
    };
  }

  @override
  Future<String> getSlashCommandDescriptorsJson() async =>
      BackendServiceSlashAndRuntimeCatalog
          .canonicalSlashCommandDescriptorsJson();

  @override
  Future<String> getThinkingModeDescriptorsJson() async =>
      BackendServiceSlashAndRuntimeCatalog
          .canonicalThinkingModeDescriptorsJson();

  @override
  Future<String> getCompactionModeDescriptorsJson() async =>
      BackendServiceSlashAndRuntimeCatalog
          .canonicalCompactionModeDescriptorsJson();

  @override
  Future<String> getSessionModeDescriptorsJson() async =>
      BackendServiceSlashAndRuntimeCatalog
          .canonicalSessionModeDescriptorsJson();

  @override
  Future<String> getBuiltinToolDescriptorsJson() async =>
      BackendServiceSlashAndRuntimeCatalog
          .canonicalBuiltinToolDescriptorsJson();

  Future<void> respondToQuestion(
    String convId,
    String answer, {
    String? questionId,
  }) =>
      _respondToQuestionImpl(convId, answer, questionId: questionId);
}
