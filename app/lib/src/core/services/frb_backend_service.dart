import 'dart:async';
import 'dart:typed_data';

import 'package:flutter/foundation.dart'
    show TargetPlatform, debugPrint, defaultTargetPlatform, kIsWeb;

import '../../rust/frb_generated.dart';
import '../../rust/api/app.dart' as frb_app;
import '../../rust/api/caps.dart' as frb_caps;
import '../../rust/api/conversation.dart' as frb_conv;
import '../../rust/api/device_bridge.dart' as frb_device_bridge;
import '../../rust/api/dto.dart' hide SlashCommandOutcome;
import '../../rust/api/embedded_server.dart';
import '../../rust/api/export.dart' as frb_export;
import '../../rust/api/log.dart' as frb_log;
import '../../rust/api/mirror/ids.dart';
import '../../rust/api/mirror/models.dart' hide McpRpcDirection, McpRpcLogEntry;
import '../../rust/api/model.dart' as frb_model;
import '../../rust/api/personal_assistant.dart';
import '../../rust/api/session.dart' as frb_session;
import '../../rust/api/stats.dart' as frb_stats;
import '../../rust/api/storage.dart';
import '../../rust/api/training.dart';
import '../../features/benchmark/models/model_benchmark_report.dart';
import '../../features/mcp/mcp_models.dart';
import '../../features/model/domain/hub_model_info_sheet_dto.dart'
    as hub_info_sheet;
import '../../features/terminal/terminal_workspace_command_runner.dart';
import '../markdown/rust_markdown_bridge.dart';
import 'backend_service.dart';
import 'frb_benchmark_bridge.dart';
import 'frb_catalogue_bridge.dart';
import 'frb_chat_bridge.dart';
import 'frb_chat_event_adapter.dart';
import 'host_device_bridge.dart';
import 'turn_event.dart';
import 'workspace_server_foreground_coordinator.dart';

export 'frb_benchmark_bridge.dart';
export 'frb_catalogue_bridge.dart';
export 'frb_chat_bridge.dart';

const FrbChatBridge _frbChat = FrbChatBridge();
const FrbBenchmarkBridge _frbBenchmark = FrbBenchmarkBridge();
const FrbCatalogueBridge _frbCatalogue = FrbCatalogueBridge();

/// Typed exception thrown when [FrbBackendService] is invoked before `RustLib` FFI initialization (`L181.D`).
final class FrbBackendUninitializedException extends StateError {
  FrbBackendUninitializedException(this.operation)
      : super(
          'RustLib FFI is not initialized; cannot invoke FrbBackendService.$operation before init.',
        );

  final String operation;
}

/// Registered FRB FFI bindings (`L139.A.1`, `L139.F.1`).
class FrbBackendFfiBindings {
  const FrbBackendFfiBindings({
    required this.executeSlashCommandJson,
    required this.runModelBenchmarkStream,
    required this.cancelActiveModelBenchmark,
    required this.searchHuggingfaceHub,
    required this.inspectHuggingfaceRepoCompatibility,
    this.downloadModelWithOptions = defaultDownloadModelWithOptions,
    this.cancelDownload = defaultCancelDownload,
    this.cancelScriptRun = defaultCancelScriptRun,
    this.isInitialized,
  });

  final Future<String> Function({
    required String convId,
    required String command,
  }) executeSlashCommandJson;

  final Stream<ModelBenchmarkEvent> Function({
    required ModelBenchmarkConfig config,
  }) runModelBenchmarkStream;

  final Future<bool> Function() cancelActiveModelBenchmark;

  final Future<List<HubModelSummaryDto>> Function({
    required HubSearchRequestDto request,
  }) searchHuggingfaceHub;

  final Future<FlmCompatibilityKindDto> Function({
    required String repoId,
    String? hubEndpoint,
    String? hubTokenEnv,
  }) inspectHuggingfaceRepoCompatibility;

  final Stream<DownloadProgress> Function({
    required String id,
    String? hubTokenEnv,
    String? hubEndpoint,
  }) downloadModelWithOptions;

  final Future<bool> Function({required String id}) cancelDownload;

  final Future<bool> Function() cancelScriptRun;

  final bool Function()? isInitialized;

  static FrbBackendFfiBindings? active;
}

/// Creates the default [`FrbBackendFfiBindings`] wired to the native `flm-ffi` bridge (`L139.A.1`, `L139.F.1`).
FrbBackendFfiBindings createDefaultFrbBackendFfiBindings() {
  return FrbBackendFfiBindings(
    isInitialized: () => RustLib.instance.initialized,
    executeSlashCommandJson: defaultExecuteSlashCommandJson,
    runModelBenchmarkStream: defaultRunModelBenchmarkStream,
    cancelActiveModelBenchmark: defaultCancelActiveModelBenchmark,
    searchHuggingfaceHub: defaultSearchHuggingfaceHub,
    inspectHuggingfaceRepoCompatibility:
        defaultInspectHuggingfaceRepoCompatibility,
    downloadModelWithOptions: defaultDownloadModelWithOptions,
    cancelDownload: defaultCancelDownload,
    cancelScriptRun: defaultCancelScriptRun,
  );
}

/// Real implementation of [BackendService] invoking native Rust APIs via `flutter_rust_bridge`.
class FrbBackendService
    with DefaultSlashAndHubCapableMixin
    implements
        BackendService,
        BenchmarkCapableBackendService,
        SlashCapableBackendService,
        HubSearchCapableBackendService,
        TurnPauseCapableBackendService {
  const FrbBackendService({this.ffiBindings});

  final FrbBackendFfiBindings? ffiBindings;

  static bool _benchmarkCancelRequested = false;
  static final Map<String, String> pendingQuestionAnswers = <String, String>{};
  static final Set<String> _pausedTurns = <String>{};
  static const Duration _deviceBridgePumpInterval = Duration(milliseconds: 500);
  static const int _deviceStatusRefreshEveryTicks = 30;
  static Timer? _deviceBridgePumpTimer;
  static bool _deviceBridgePumpInFlight = false;
  static int _deviceBridgePumpTick = 0;

  /// Stops the background host device bridge side-effect pump timer (if running).
  static void stopDeviceBridgePump() {
    _deviceBridgePumpTimer?.cancel();
    _deviceBridgePumpTimer = null;
    _deviceBridgePumpInFlight = false;
    _deviceBridgePumpTick = 0;
  }

  static Future<void> _runDeviceBridgePumpCycle(bool refreshStatus) async {
    try {
      await const FlutterHostDeviceBridge().drainSideEffectsAndPollEvents(
        refreshDeviceStatus: refreshStatus,
      );
      await WorkspaceServerForegroundCoordinator.instance.syncIfAndroid();
    } catch (err, st) {
      debugPrint('Device bridge pump cycle failed: $err\n$st');
    } finally {
      _deviceBridgePumpInFlight = false;
    }
  }

  static bool get _isMobilePlatform =>
      !kIsWeb &&
      (defaultTargetPlatform == TargetPlatform.android ||
          defaultTargetPlatform == TargetPlatform.iOS);

  static bool get _hasNativeDeviceBridgePlugin =>
      _isMobilePlatform ||
      (!kIsWeb && defaultTargetPlatform == TargetPlatform.macOS);

  static void _startDeviceBridgePump() {
    if (!_hasNativeDeviceBridgePlugin ||
        !RustLib.instance.initialized ||
        _deviceBridgePumpTimer != null) {
      return;
    }
    _deviceBridgePumpTimer = Timer.periodic(_deviceBridgePumpInterval, (_) {
      if (_deviceBridgePumpInFlight || !RustLib.instance.initialized) {
        return;
      }
      _deviceBridgePumpInFlight = true;
      _deviceBridgePumpTick += 1;
      final bool refreshStatus =
          _deviceBridgePumpTick % _deviceStatusRefreshEveryTicks == 0;
      unawaited(_runDeviceBridgePumpCycle(refreshStatus));
    });
  }

  FrbBackendFfiBindings _resolveFfiBindings() =>
      ffiBindings ??
      FrbBackendFfiBindings.active ??
      createDefaultFrbBackendFfiBindings();

  bool _isBridgeInitialized() {
    if (RustLib.instance.initialized) {
      return true;
    }
    final FrbBackendFfiBindings? custom =
        ffiBindings ?? FrbBackendFfiBindings.active;
    if (custom != null && (custom.isInitialized?.call() ?? true)) {
      return true;
    }
    return false;
  }

  void _requireRustInitialized(String operation) {
    if (!_isBridgeInitialized()) {
      throw FrbBackendUninitializedException(operation);
    }
  }

  /// Initializes all active FFI binding tables and [`TurnControlAndHandoffFfiBridge.instance`] (`L139.A.1`–`L139.A.4`).
  static void initializeDefaultFrbBindings() {
    FrbBackendFfiBindings.active = createDefaultFrbBackendFfiBindings();
    RustMarkdownFrbBindings.active = createDefaultRustMarkdownFrbBindings();
    RustMarkdownBridge.clearCaches();
    TerminalFrbBindings.active = createDefaultTerminalFrbBindings();
    TrainingStudioFfiBindings.active = createDefaultTrainingStudioFfiBindings();
    AdaptersFfiBindings.active = createDefaultAdaptersFfiBindings();
    StorageAnalyzerFfiBindings.active =
        createDefaultStorageAnalyzerFfiBindings();
    EmbeddedServerFfiBindings.active = createDefaultEmbeddedServerFfiBindings();
    PersonalAssistantFfiBindings.active =
        createDefaultPersonalAssistantFfiBindings();
    frb_session.ConversationAdapterFfiBindings.active =
        frb_session.createDefaultConversationAdapterFfiBindings();
    TurnControlAndHandoffFfiBridge.instance.bindRustFfi();
  }

  /// Synchronizes native platform telemetry into Rust and starts the background
  /// host device bridge side-effect pump (`Android`, `iOS`, and `macOS`).
  ///
  /// On `Linux` / `Windows` (no `MethodChannel` plugin), attaches `SystemHostDeviceBridge` directly.
  static Future<void> syncAndStartDeviceBridge() async {
    if (!_hasNativeDeviceBridgePlugin) {
      try {
        if (RustLib.instance.initialized) {
          await frb_device_bridge.attachSystemHostDeviceBridge();
        }
      } catch (err, st) {
        debugPrint('Desktop device bridge attach failed: $err\n$st');
      }
      return;
    }
    try {
      await const FlutterHostDeviceBridge().syncNativeTelemetry();
    } catch (err, st) {
      debugPrint('Initial device bridge sync failed: $err\n$st');
    } finally {
      _startDeviceBridgePump();
    }
  }

  @override
  Future<void> init(AppConfig config) async {
    initializeDefaultFrbBindings();
    await frb_app.initApp(cfg: config);
    await syncAndStartDeviceBridge();
  }

  @override
  Future<BackendCaps> getCapabilities() async {
    _requireRustInitialized('getCapabilities');
    return frb_caps.capabilities();
  }

  @override
  Future<List<ConversationSummary>> listConversations(Page page) async {
    _requireRustInitialized('listConversations');
    return frb_conv.listConversations(page: page);
  }

  @override
  Future<String> createConversation(String preset) async {
    _requireRustInitialized('createConversation');
    return frb_conv.createConversation(preset: preset);
  }

  @override
  Future<ConversationSummary> getConversation(String id) async {
    _requireRustInitialized('getConversation');
    return frb_conv.getConversation(id: id);
  }

  @override
  Future<void> deleteConversation(String id) async {
    _requireRustInitialized('deleteConversation');
    await frb_conv.deleteConversation(id: id);
  }

  @override
  Future<void> renameConversation(String id, String title) async {
    _requireRustInitialized('renameConversation');
    await frb_conv.renameConversation(id: id, title: title);
  }

  @override
  Future<String> forkConversation({
    required String id,
    String? fromMessageId,
    String? title,
  }) async {
    _requireRustInitialized('forkConversation');
    return frb_conv.forkConversation(
      id: id,
      fromMessageId: fromMessageId,
      title: title,
    );
  }

  @override
  Future<void> setBranch(String conv, String branch) async {
    _requireRustInitialized('setBranch');
    await frb_conv.setBranch(conv: conv, branch: branch);
  }

  @override
  Future<TrajectoryPage> loadMessagesPage(
    String conv, {
    int? beforeIndex,
    required int limit,
  }) async {
    _requireRustInitialized('loadMessagesPage');
    return frb_conv.loadMessagesPage(
      conv: conv,
      beforeIndex: beforeIndex != null ? BigInt.from(beforeIndex) : null,
      limit: BigInt.from(limit),
    );
  }

  @override
  Future<TrajectoryMessage?> loadMessageFullPayload(
    String conv,
    String messageId,
  ) async {
    _requireRustInitialized('loadMessageFullPayload');
    return frb_conv.loadMessageFullPayload(conv: conv, msg: messageId);
  }

  @override
  Future<SessionState?> getSessionState() async {
    _requireRustInitialized('getSessionState');
    return frb_session.sessionStateGet();
  }

  @override
  Future<void> putSessionState(SessionState state) async {
    _requireRustInitialized('putSessionState');
    await frb_session.sessionStatePut(state: state);
  }

  static final Map<String, String> _convActiveTurns = <String, String>{};

  Stream<TurnEvent> _trackTurnLifecycle(
    String conv,
    Stream<TurnEvent> source, {
    String? explicitModelOverride,
  }) async* {
    String? trackedTurnId;
    Timer? osModelTurnPollTimer;
    bool osModelPollInFlight = false;
    final String? trimmedOverride = explicitModelOverride?.trim();
    final bool isExplicitOsModel =
        trimmedOverride != null && trimmedOverride.startsWith('os/');
    final bool isExplicitNonOsModel = trimmedOverride != null &&
        trimmedOverride.isNotEmpty &&
        !isExplicitOsModel;
    final bool allowOsModelPolling = !isExplicitNonOsModel &&
        _hasNativeDeviceBridgePlugin &&
        RustLib.instance.initialized;

    Future<void> runOsModelDispatch() async {
      try {
        await const FlutterHostDeviceBridge().dispatchPendingOsModelRequests();
      } catch (err, st) {
        debugPrint('OS local model turn dispatch poll failed: $err\n$st');
      } finally {
        osModelPollInFlight = false;
      }
    }

    void triggerOsModelDispatch() {
      if (!allowOsModelPolling || osModelPollInFlight) {
        return;
      }
      osModelPollInFlight = true;
      unawaited(runOsModelDispatch());
    }

    void ensureOsModelPollingActive() {
      if (!allowOsModelPolling) return;
      triggerOsModelDispatch();
      osModelTurnPollTimer ??= Timer.periodic(
        const Duration(milliseconds: 25),
        (_) => triggerOsModelDispatch(),
      );
    }

    void stopOsModelPolling() {
      osModelTurnPollTimer?.cancel();
      osModelTurnPollTimer = null;
    }

    if (allowOsModelPolling) {
      ensureOsModelPollingActive();
    }
    try {
      await for (final TurnEvent event in source) {
        if (event is TurnStarted) {
          trackedTurnId = event.turnId;
          _convActiveTurns[conv] = event.turnId;
          if (_pausedTurns.remove(conv)) {
            _pausedTurns.add(event.turnId);
          }
          if (allowOsModelPolling) {
            ensureOsModelPollingActive();
          }
        } else if (event is ToolCallCompleted) {
          if (allowOsModelPolling) {
            ensureOsModelPollingActive();
          }
        } else if (!isExplicitOsModel &&
            (event is TextDelta ||
                event is ReasoningDelta ||
                event is ToolCallStarted)) {
          // Once a non-pinned (Auto) turn begins streaming tokens/tools,
          // stop the 25ms OS-model poll until the next step boundary.
          stopOsModelPolling();
        }
        yield event;
      }
    } finally {
      stopOsModelPolling();
      _pausedTurns.remove(conv);
      final String? activeTid = trackedTurnId ?? _convActiveTurns.remove(conv);
      if (activeTid != null) {
        _pausedTurns.remove(activeTid);
        if (_convActiveTurns[conv] == activeTid) {
          _convActiveTurns.remove(conv);
        }
      }
    }
  }

  @override
  Stream<TurnEvent> send(String conv, UserInput input) => _trackTurnLifecycle(
        conv,
        _frbChat
            .send(conv: conv, input: input)
            .map(FrbChatEventAdapter.decodeWireJson),
        explicitModelOverride: input.modelOverride,
      );

  @override
  Stream<TurnEvent> regenerate(String conv, String msg) => _trackTurnLifecycle(
        conv,
        _frbChat
            .regenerate(conv: conv, msg: msg)
            .map(FrbChatEventAdapter.decodeWireJson),
      );

  @override
  Stream<TurnEvent> editAndBranch(String conv, String msg, String text) =>
      _trackTurnLifecycle(
        conv,
        _frbChat
            .editAndBranch(conv: conv, msg: msg, text: text)
            .map(FrbChatEventAdapter.decodeWireJson),
      );

  @override
  Future<void> stop(String turn) {
    _pausedTurns.remove(turn);
    final String? mappedTurn = _convActiveTurns.remove(turn);
    if (mappedTurn != null) {
      _pausedTurns.remove(mappedTurn);
    }
    return _frbChat.stop(turn: mappedTurn ?? turn);
  }

  @override
  bool isTurnPaused(String turn) {
    if (_pausedTurns.contains(turn)) return true;
    final String? mappedTurn = _convActiveTurns[turn];
    return mappedTurn != null && _pausedTurns.contains(mappedTurn);
  }

  @override
  Future<void> pauseTurn(String turn) async {
    final String target = _convActiveTurns[turn] ?? turn;
    _pausedTurns.add(target);
    await TurnControlAndHandoffFfiBridge.instance.pauseTurn(target);
  }

  @override
  Future<void> resumeTurn(String turn) async {
    _pausedTurns.remove(turn);
    final String? mappedTurn = _convActiveTurns[turn];
    if (mappedTurn != null) {
      _pausedTurns.remove(mappedTurn);
    }
    await TurnControlAndHandoffFfiBridge.instance
        .resumeTurn(mappedTurn ?? turn);
  }

  @override
  Future<void> respondToApproval(String id, ApprovalDecision decision) =>
      _frbChat.respondToApproval(id: id, decision: decision);

  @override
  Stream<DownloadProgress> downloadModel(String id) =>
      frb_model.downloadModel(id: id);

  /// Downloads a model checkpoint with optional custom Hub token environment variable and endpoint (`crates/flm-ffi/src/api/model.rs:108`, `L139.F.1`).
  Stream<DownloadProgress> downloadModelWithOptions(
    String id, {
    String? hubTokenEnv,
    String? hubEndpoint,
  }) async* {
    final FrbBackendFfiBindings resolved = _resolveFfiBindings();
    if (!(resolved.isInitialized?.call() ?? true)) {
      throw StateError(
        'RustLib FFI is not initialized; cannot download model "$id" with options.',
      );
    }
    yield* resolved.downloadModelWithOptions(
      id: id,
      hubTokenEnv: hubTokenEnv,
      hubEndpoint: hubEndpoint,
    );
  }

  /// Cancels an in-flight model download matching [id] (`crates/flm-ffi/src/api/model.rs:283`, `L139.F.1`).
  @override
  Future<bool> cancelDownload(String id) async {
    final FrbBackendFfiBindings resolved = _resolveFfiBindings();
    if (!(resolved.isInitialized?.call() ?? true)) {
      throw StateError(
        'RustLib FFI is not initialized; cannot cancel download "$id".',
      );
    }
    return resolved.cancelDownload(id: id);
  }

  /// Cancels any active workspace script execution (`crates/flm-ffi/src/api/scripts.rs:388`, `L139.F.1`).
  Future<bool> cancelScriptRun() async {
    final FrbBackendFfiBindings resolved = _resolveFfiBindings();
    if (!(resolved.isInitialized?.call() ?? true)) {
      throw StateError(
        'RustLib FFI is not initialized; cannot cancel script run.',
      );
    }
    return resolved.cancelScriptRun();
  }

  @override
  Future<void> deleteModel(String id) => frb_model.deleteModel(id: id);

  @override
  Future<Uint8List> exportConversation(String conv, ExportFormat fmt) =>
      frb_export.export_(conv: conv, fmt: fmt);

  @override
  Stream<StatsFrame> getStatsStream() {
    if (!_isBridgeInitialized()) {
      return Stream<StatsFrame>.error(
        FrbBackendUninitializedException('getStatsStream'),
      );
    }
    return frb_stats.statsStream();
  }

  @override
  Stream<LogRecord> getLogStream() {
    if (!_isBridgeInitialized()) {
      return Stream<LogRecord>.error(
        FrbBackendUninitializedException('getLogStream'),
      );
    }
    return frb_log.logStream();
  }

  @override
  Future<List<ConversationSearchResult>> searchConversations(
    String query, {
    int limit = 50,
  }) async {
    _requireRustInitialized('searchConversations');
    return frb_conv.searchConversations(
      query: query,
      limit: BigInt.from(limit),
    );
  }

  @override
  Future<int> queueMessage(String conv, QueuedMessageItem item) async {
    _requireRustInitialized('queueMessage');
    final res = await _frbChat.queueMessage(conv: conv, item: item);
    return res.toInt();
  }

  @override
  Future<TurnQueueController> getQueue(String conv) async {
    _requireRustInitialized('getQueue');
    return _frbChat.getQueue(conv: conv);
  }

  @override
  Future<QueuedMessageItem?> removeQueuedMessage(String conv, String queueId) =>
      _frbChat.removeQueuedMessage(conv: conv, queueId: queueId);

  @override
  Future<bool> reorderQueue(String conv, int fromIndex, int toIndex) =>
      _frbChat.reorderQueue(
        conv: conv,
        fromIndex: BigInt.from(fromIndex),
        toIndex: BigInt.from(toIndex),
      );

  @override
  Future<bool> editQueuedMessage(
    String conv,
    String queueId,
    String newText,
    List<String> newAttachments,
  ) =>
      _frbChat.editQueuedMessage(
        conv: conv,
        queueId: queueId,
        newText: newText,
        newAttachments: newAttachments,
      );

  @override
  Future<void> pauseQueue(String conv, {bool onError = false}) =>
      _frbChat.pauseQueue(conv: conv, onError: onError);

  @override
  Future<void> resumeQueue(String conv) => _frbChat.resumeQueue(conv: conv);

  @override
  Future<void> clearQueue(String conv) => _frbChat.clearQueue(conv: conv);

  @override
  Stream<TurnEvent> interruptAndSendNow(
    String conv,
    String queueId, {
    String? currentTurn,
  }) =>
      _frbChat
          .interruptAndSendNow(
            conv: conv,
            queueId: queueId,
            currentTurn: currentTurn,
          )
          .map(FrbChatEventAdapter.decodeWireJson);

  @override
  Stream<TurnEvent> startRun(RunSpec spec, UserInput input) => _frbChat
      .startRun(spec: spec, input: input)
      .map(FrbChatEventAdapter.decodeWireJson);

  @override
  Future<void> stopRun(String runId) => _frbChat.stopRun(run: runId);

  @override
  Future<List<RunSnapshot>> getRuns() async {
    _requireRustInitialized('getRuns');
    return _frbChat.getRuns();
  }

  @override
  Future<SwarmActivitySummary> getSwarmActivitySummary() async {
    _requireRustInitialized('getSwarmActivitySummary');
    return _frbChat.getSwarmActivitySummary();
  }

  @override
  Future<RunSnapshot?> getRun(String runId) async {
    _requireRustInitialized('getRun');
    return _frbChat.getRun(run: runId);
  }

  @override
  Future<List<RunSnapshot>> getChildRuns(String parentId) async {
    _requireRustInitialized('getChildRuns');
    return _frbChat.getChildRuns(parent: parentId);
  }

  @override
  Future<void> setForeground(String? conversationId) async {
    _requireRustInitialized('setForeground');
    await _frbChat.setForeground(conv: conversationId);
  }

  @override
  Future<List<ModelCatalogueEntry>> listModels() async {
    _requireRustInitialized('listModels');
    return frb_model.listModels();
  }

  @override
  Future<List<McpRpcLogEntry>> getMcpTrafficLogs({
    String? serverId,
    int? limit,
  }) async {
    _requireRustInitialized('getMcpTrafficLogs');
    final rawLogs = await frb_stats.mcpTrafficLogs(
      serverId: serverId,
      limit: limit != null ? BigInt.from(limit) : null,
    );
    return rawLogs.map(McpRpcLogEntry.fromFrb).toList();
  }

  @override
  Future<SlashCommandOutcome> executeSlashCommandOnBackend(
    String convId,
    String cmd,
  ) {
    return _frbChat.executeSlashCommand(
      convId: convId,
      commandLine: cmd,
      bindings: _resolveFfiBindings(),
    );
  }

  @override
  Future<String> getSlashCommandDescriptorsJson() async {
    _requireRustInitialized('getSlashCommandDescriptorsJson');
    return frb_caps.getSlashCommandDescriptorsJson();
  }

  @override
  Future<String> getThinkingModeDescriptorsJson() async {
    _requireRustInitialized('getThinkingModeDescriptorsJson');
    return frb_caps.getThinkingModeDescriptorsJson();
  }

  @override
  Future<String> getCompactionModeDescriptorsJson() async {
    _requireRustInitialized('getCompactionModeDescriptorsJson');
    return frb_caps.getCompactionModeDescriptorsJson();
  }

  @override
  Future<String> getSessionModeDescriptorsJson() async {
    _requireRustInitialized('getSessionModeDescriptorsJson');
    return frb_caps.getSessionModeDescriptorsJson();
  }

  @override
  Future<String> getBuiltinToolDescriptorsJson() async {
    _requireRustInitialized('getBuiltinToolDescriptorsJson');
    return frb_caps.getBuiltinToolDescriptorsJson();
  }

  @override
  Future<List<HubModelSummaryDto>> searchHubModelsOnBackend(
    HubSearchRequestDto request,
  ) {
    return _frbCatalogue.searchHuggingfaceHub(
      request,
      bindings: _resolveFfiBindings(),
    );
  }

  /// Inspects Hugging Face repository compatibility via `crates/flm-ffi/src/api/model.rs` (`L139.A.1`).
  Future<FlmCompatibilityKindDto> inspectHuggingfaceRepoCompatibility(
    String repoId, {
    String? hubEndpoint,
    String? hubTokenEnv,
  }) {
    return _frbCatalogue.inspectHuggingfaceRepoCompatibility(
      repoId,
      hubEndpoint: hubEndpoint,
      hubTokenEnv: hubTokenEnv,
      bindings: _resolveFfiBindings(),
    );
  }

  /// Computes detailed model metadata for the Model Info Sheet (`crates/flm-ffi/src/api/model.rs:956`, `L165.F.1`).
  hub_info_sheet.HubModelInfoSheetDto getHubModelInfoSheet(
    HubModelSummaryDto summary, {
    int deviceBudgetMb = 8192,
    List<hub_info_sheet.HubModelShardFileDto> repoFiles =
        const <hub_info_sheet.HubModelShardFileDto>[],
  }) {
    return hub_info_sheet.getHubModelInfoSheet(
      summary: summary,
      deviceBudgetMb: deviceBudgetMb,
      repoFiles: repoFiles,
    );
  }

  Future<void> respondToQuestion(
    String convId,
    String answer, {
    String? questionId,
  }) async {
    final String qid = (questionId != null && questionId.trim().isNotEmpty)
        ? questionId.trim()
        : (convId.isEmpty ? 'active' : convId);
    final String cleanAnswer = answer.trim();
    pendingQuestionAnswers[qid] = cleanAnswer;
    pendingQuestionAnswers[convId.isEmpty ? 'active' : convId] = cleanAnswer;
    final FrbBackendFfiBindings resolved = _resolveFfiBindings();
    if (RustLib.instance.initialized) {
      await frb_app.answerOpenQuestion(
        questionId: qid,
        answer: cleanAnswer,
      );
      return;
    }
    if (ffiBindings != null ||
        (FrbBackendFfiBindings.active != null &&
            (resolved.isInitialized?.call() ?? true))) {
      await _frbChat.executeSlashCommand(
        convId: convId.isEmpty ? 'active' : convId,
        commandLine: '/answer $qid $cleanAnswer',
        bindings: resolved,
      );
      return;
    }
    throw FrbBackendUninitializedException('respondToQuestion');
  }

  @override
  Stream<ModelBenchmarkEvent> runModelBenchmark(
    ModelBenchmarkConfig config,
  ) {
    _benchmarkCancelRequested = false;
    FrbBenchmarkBridge.cancelRequested = false;
    return _frbBenchmark.runModelBenchmarkStream(
      modelId: config.modelId,
      preset: config.presetName,
      customPrompt: config.promptText,
      config: config,
      bindings: _resolveFfiBindings(),
      isCancelRequested: () => _benchmarkCancelRequested,
    );
  }

  @override
  Future<bool> cancelModelBenchmark() {
    _benchmarkCancelRequested = true;
    FrbBenchmarkBridge.cancelRequested = true;
    return _frbBenchmark.cancelActiveBenchmark(
      bindings: _resolveFfiBindings(),
    );
  }
}
