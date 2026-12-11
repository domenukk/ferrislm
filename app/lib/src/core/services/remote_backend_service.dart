import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/foundation.dart' show debugPrint;

import '../../features/chat/data/trajectory_json_codec.dart';
import '../../features/mcp/mcp_models.dart';
import '../../features/model/presentation/cloud_tier_models.dart'
    show CloudProviderPresetOption, extractCanonicalRemoteEndpointHost;
import '../../features/settings/data/agent_tunables_config_patches.dart'
    show ConfigAgentTunablesDto;
import '../../features/terminal/terminal_workspace_command_runner.dart';
import '../../rust/api/dto.dart' hide SlashCommandOutcome;
import '../../rust/api/mirror/errors.dart';
import '../../rust/api/mirror/ids.dart';
import '../../rust/api/mirror/models.dart' hide McpRpcDirection, McpRpcLogEntry;
import '../network/http_transport.dart';
import 'backend_service.dart';
import 'client_network_tool_executor.dart';
import 'effective_turn_profile.dart';
import 'remote_backend_protocol.dart';
import 'turn_event.dart';

export 'effective_turn_profile.dart';
export 'remote_backend_protocol.dart';

part 'remote_backend_chat_streamer.dart';
part 'remote_backend_models_and_search.dart';
part 'remote_backend_sse_resilience.dart';
part 'remote_backend_workspace_and_session.dart';

final class _PendingRemoteApproval {
  final String turnId;
  final String convId;
  final Completer<ApprovalDecision> completer;

  const _PendingRemoteApproval({
    required this.turnId,
    required this.convId,
    required this.completer,
  });
}

/// Resolved endpoint and API key for a `cloud:<preset>/<model>` entry.
typedef ResolvedCloudModelCredentials = ({
  String endpointUrl,
  String apiKey,
  String? providerWire,
});

/// Callback resolving per-model encrypted credentials on Web / pure-Dart runtimes.
typedef CloudModelCredentialResolver = Future<ResolvedCloudModelCredentials?>
    Function(String modelId);

/// Production remote backend service supporting `flm-serve`, OpenAI-compatible APIs,
/// Anthropic `/v1/messages`, and Google Gemini `:streamGenerateContent?alt=sse`.
class RemoteBackendService
    with DefaultSlashAndHubCapableMixin
    implements
        BackendService,
        SlashCapableBackendService,
        HubSearchCapableBackendService,
        TurnPauseCapableBackendService {
  String _baseUrl;
  String _bearerToken;
  String? _providerWire;
  String? _defaultModel;
  bool requireToolApproval;
  int _maxAgenticToolSteps;
  CloudModelCredentialResolver? cloudModelCredentialResolver;
  SamplingParameters sampling;
  EffectiveTurnProfileConfig? profileConfig;
  String? systemPrompt;
  Set<String>? enabledTools;
  final HttpTransport _transport;
  final Duration streamInactivityTimeout;
  final Duration initialReconnectDelay;
  final Duration maxReconnectDelay;
  final int maxReconnectAttempts;

  final List<ConversationSummary> _conversations = <ConversationSummary>[];
  final Map<String, List<RemoteHistoryMessage>> _history =
      <String, List<RemoteHistoryMessage>>{};
  final RemoteQueueManager _queueManager = RemoteQueueManager();
  final Map<String, _PendingRemoteApproval> _pendingApprovals =
      <String, _PendingRemoteApproval>{};
  final Set<String> _stoppedTurns = <String>{};
  final Map<String, Completer<void>> _pausedTurns = <String, Completer<void>>{};
  final Map<String, String> _convToActiveTurnId = <String, String>{};
  final Map<String, Completer<void>> _activeTurnAbortCompleters =
      <String, Completer<void>>{};
  final Map<String, StreamSubscription<String>> _activeSseSubscriptions =
      <String, StreamSubscription<String>>{};
  final Map<String, StreamController<String>> _activeSseAttemptControllers =
      <String, StreamController<String>>{};
  final Map<String, Completer<void>> _activeModelCheckCancels =
      <String, Completer<void>>{};
  final List<RunSnapshot> _runs = <RunSnapshot>[];
  late final ClientAgenticRunHelper _runHelper = ClientAgenticRunHelper(_runs);
  final StreamController<StatsFrame> _statsController =
      StreamController<StatsFrame>.broadcast();
  final StreamController<LogRecord> _logController =
      StreamController<LogRecord>.broadcast();
  final StreamController<RemoteStreamedAudioChunk> _audioChunkController =
      StreamController<RemoteStreamedAudioChunk>.broadcast();

  /// Optional callback invoked whenever a streamed SSE turn delivers a base64 audio chunk.
  void Function(RemoteStreamedAudioChunk chunk)? onAudioChunk;
  int _turnCounter = 0;
  int _convCounter = 0;

  /// Broadcast stream of incremental synthesized audio chunks received over remote SSE turns.
  Stream<RemoteStreamedAudioChunk> get audioChunkStream =>
      _audioChunkController.stream;

  void _emitStreamedAudioChunk(RemoteStreamedAudioChunk chunk) {
    onAudioChunk?.call(chunk);
    if (!_audioChunkController.isClosed) {
      _audioChunkController.add(chunk);
    }
  }

  RemoteBackendService({
    required String baseUrl,
    String bearerToken = '',
    String? providerWire,
    String? defaultModel,
    this.requireToolApproval = false,
    int maxAgenticToolSteps = ConfigAgentTunablesDto.defaultMaxTurnSteps,
    this.cloudModelCredentialResolver,
    this.sampling = const SamplingParameters(),
    this.profileConfig,
    this.systemPrompt,
    this.enabledTools,
    HttpTransport? transport,
    this.streamInactivityTimeout =
        RemoteBackendProtocol.defaultStreamInactivityTimeout,
    this.initialReconnectDelay =
        RemoteBackendProtocol.defaultInitialReconnectDelay,
    this.maxReconnectDelay = RemoteBackendProtocol.defaultMaxReconnectDelay,
    this.maxReconnectAttempts =
        RemoteBackendProtocol.defaultMaxReconnectAttempts,
  })  : _baseUrl = baseUrl,
        _bearerToken = bearerToken,
        _providerWire = providerWire,
        _defaultModel = defaultModel,
        _maxAgenticToolSteps = maxAgenticToolSteps.clamp(
          ConfigAgentTunablesDto.minMaxTurnSteps,
          ConfigAgentTunablesDto.maxSchemaMaxTurnSteps,
        ),
        _transport = transport ?? HttpTransport();

  String get baseUrl => _baseUrl;
  String get bearerToken => _bearerToken;
  String? get providerWire => _providerWire;
  String? get defaultModel => _defaultModel;
  int get maxAgenticToolSteps => _maxAgenticToolSteps;

  /// Hot-updates endpoint, provider dialect, default model, token, profile, tools, and sampling in place without wiping conversations.
  void updateConfiguration({
    required String baseUrl,
    required String bearerToken,
    String? providerWire,
    String? defaultModel,
    SamplingParameters? sampling,
    EffectiveTurnProfileConfig? profileConfig,
    String? systemPrompt,
    bool clearSystemPrompt = false,
    Set<String>? enabledTools,
    bool updateEnabledTools = false,
    bool? requireToolApproval,
    int? maxAgenticToolSteps,
    CloudModelCredentialResolver? cloudModelCredentialResolver,
  }) {
    _baseUrl = baseUrl;
    _bearerToken = bearerToken;
    _providerWire = providerWire;
    if (defaultModel != null) {
      _defaultModel = defaultModel;
    }
    if (sampling != null) {
      this.sampling = sampling;
    }
    if (profileConfig != null) {
      this.profileConfig = profileConfig;
    }
    if (clearSystemPrompt) {
      this.systemPrompt = null;
    } else if (systemPrompt != null) {
      this.systemPrompt = systemPrompt;
    }
    if (updateEnabledTools || enabledTools != null) {
      this.enabledTools = EffectiveToolFilter.normalizeAllowlist(enabledTools);
    }
    if (requireToolApproval != null) {
      this.requireToolApproval = requireToolApproval;
    }
    if (maxAgenticToolSteps != null) {
      _maxAgenticToolSteps = maxAgenticToolSteps.clamp(
        ConfigAgentTunablesDto.minMaxTurnSteps,
        ConfigAgentTunablesDto.maxSchemaMaxTurnSteps,
      );
    }
    if (cloudModelCredentialResolver != null) {
      this.cloudModelCredentialResolver = cloudModelCredentialResolver;
    }
  }

  String get _normalizedBaseUrl =>
      RemoteBackendProtocol.normalizeBaseUrl(_baseUrl);

  RemoteProviderDialect _resolveDialect({
    String? baseUrlOverride,
    String? providerOverride,
    String? modelOverride,
  }) =>
      RemoteProviderDialect.resolve(
        baseUrl: baseUrlOverride ?? _baseUrl,
        providerWire: providerOverride ?? _providerWire,
        modelOverride: modelOverride,
      );

  Map<String, String> _buildHeaders({
    RemoteProviderDialect? dialect,
    String? tokenOverride,
    bool isSse = false,
  }) =>
      RemoteProviderWireCodec.buildHeaders(
        dialect: dialect ?? _resolveDialect(),
        bearerToken: tokenOverride ?? _bearerToken,
        isSse: isSse,
      );

  @override
  Future<void> init(AppConfig config) async {}

  @override
  Future<BackendCaps> getCapabilities() async {
    final RemoteProviderDialect dialect = _resolveDialect();
    if (dialect == RemoteProviderDialect.anthropic ||
        dialect == RemoteProviderDialect.gemini) {
      final Uri modelsUri = RemoteProviderWireCodec.resolveRouteUri(
        _normalizedBaseUrl,
        RemoteBackendProtocol.modelsRoute,
      );
      final HttpResponseData res = await _transport.get(
        modelsUri,
        headers: _buildHeaders(dialect: dialect),
      );
      if (!res.isSuccess) {
        throw RemoteBackendHttpException(
          uri: modelsUri,
          statusCode: res.statusCode,
          body: res.body,
        );
      }
      return const BackendCaps(
        supportsReasoning: true,
        supportsTools: true,
        maxContextLength: RemoteBackendProtocol.fallbackCloudContextWindow,
        executionPath: ExecutionPath.remote,
      );
    }

    final Uri capUri = RemoteProviderWireCodec.resolveRouteUri(
      _normalizedBaseUrl,
      RemoteBackendProtocol.capabilitiesRoute,
    );
    final HttpResponseData res = await _transport.get(
      capUri,
      headers: _buildHeaders(dialect: dialect),
    );
    if (res.isSuccess) {
      return RemoteBackendProtocol.parseCapabilities(capUri, res.body);
    }
    if (res.statusCode == RemoteBackendProtocol.statusNotFound ||
        res.statusCode == RemoteBackendProtocol.statusNotImplemented) {
      final Uri modelsUri = RemoteProviderWireCodec.resolveRouteUri(
        _normalizedBaseUrl,
        RemoteBackendProtocol.modelsRoute,
      );
      final HttpResponseData fallback = await _transport.get(
        modelsUri,
        headers: _buildHeaders(dialect: dialect),
      );
      if (fallback.isSuccess) {
        return const BackendCaps(
          supportsReasoning: true,
          supportsTools: true,
          maxContextLength: RemoteBackendProtocol.fallbackCloudContextWindow,
          executionPath: ExecutionPath.remote,
        );
      }
      throw RemoteBackendHttpException(
        uri: modelsUri,
        statusCode: fallback.statusCode,
        body: fallback.body,
      );
    }
    throw RemoteBackendHttpException(
      uri: capUri,
      statusCode: res.statusCode,
      body: res.body,
    );
  }

  /// Ensures a conversation record exists locally (used when Web delegates a `cloud:` turn).
  void ensureConversationExists(String convId, {String title = 'New Chat'}) {
    if (_conversations.any((ConversationSummary c) => c.id.field0 == convId)) {
      return;
    }
    final BigInt seconds =
        BigInt.from(DateTime.now().millisecondsSinceEpoch ~/ 1000);
    _conversations.insert(
      0,
      ConversationSummary(
        id: ConversationId(field0: convId),
        title: title,
        createdAt: seconds,
        updatedAt: seconds,
        messageCount: BigInt.zero,
        activeBranch: const BranchId(field0: 'main'),
        preset: const PresetId(field0: 'default'),
      ),
    );
    _history.putIfAbsent(convId, () => <RemoteHistoryMessage>[]);
  }

  void _syncConversationMessageCount(
    String conv,
    List<RemoteHistoryMessage> history,
  ) {
    final int idx = _conversations.indexWhere((c) => c.id.field0 == conv);
    if (idx != -1) {
      final ConversationSummary old = _conversations[idx];
      _conversations[idx] = ConversationSummary(
        id: old.id,
        title: old.title,
        createdAt: old.createdAt,
        updatedAt: BigInt.from(DateTime.now().millisecondsSinceEpoch ~/ 1000),
        messageCount: BigInt.from(
          history.where((m) => m.role != RemoteHistoryRole.tool).length,
        ),
        activeBranch: old.activeBranch,
        preset: old.preset,
      );
    }
  }

  /// Synchronizes [convId]'s history from Web/local [MessageNodeDto] trajectory nodes before a delegated `cloud:*` turn.
  void syncHistoryFromTrajectoryNodes(
    String convId,
    List<MessageNodeDto> nodes, {
    String title = 'New Chat',
  }) =>
      _syncHistoryFromTrajectoryNodesImpl(convId, nodes, title: title);

  /// Rewinds the conversation history from [msgId] (inclusive of its user prompt and any partial tool steps) before a retry.
  void rewindFromMessage(
    String conv,
    String msgId, {
    String? fallbackPromptText,
  }) {
    final List<RemoteHistoryMessage>? history = _history[conv];
    if (history == null || history.isEmpty) return;
    final RemoteHistoryMessage? removed =
        RemoteBackendProtocol.truncateForEditPreservingContext(history, msgId);
    if (removed == null) {
      while (history.isNotEmpty) {
        final RemoteHistoryMessage tail = history.last;
        if (tail.role == RemoteHistoryRole.tool) {
          history.removeLast();
          continue;
        }
        if (tail.role == RemoteHistoryRole.assistant &&
            (tail.content.trim().isEmpty || tail.toolCalls.isNotEmpty)) {
          history.removeLast();
          continue;
        }
        break;
      }
      if (history.isNotEmpty &&
          history.last.role == RemoteHistoryRole.user &&
          (fallbackPromptText == null ||
              history.last.content == fallbackPromptText)) {
        history.removeLast();
      }
    }
    while (history.isNotEmpty &&
        (history.last.role == RemoteHistoryRole.tool ||
            (history.last.role == RemoteHistoryRole.assistant &&
                history.last.toolCalls.isNotEmpty))) {
      history.removeLast();
    }
    _syncConversationMessageCount(conv, history);
  }

  @override
  Future<List<ConversationSummary>> listConversations(Page page) async {
    final int start = page.offset.toInt();
    final int count = page.limit.toInt();
    if (start >= _conversations.length) return <ConversationSummary>[];
    return _conversations.skip(start).take(count).toList();
  }

  @override
  Future<String> createConversation(String preset) async {
    _convCounter++;
    final String id =
        'conv_${DateTime.now().millisecondsSinceEpoch}_$_convCounter';
    final BigInt seconds =
        BigInt.from(DateTime.now().millisecondsSinceEpoch ~/ 1000);
    final ConversationSummary summary = ConversationSummary(
      id: ConversationId(field0: id),
      title: 'New Chat',
      createdAt: seconds,
      updatedAt: seconds,
      messageCount: BigInt.zero,
      activeBranch: const BranchId(field0: 'main'),
      preset: PresetId(field0: preset),
    );
    _conversations.insert(0, summary);
    _history[id] = <RemoteHistoryMessage>[];
    return id;
  }

  @override
  Future<String> forkConversation({
    required String id,
    String? fromMessageId,
    String? title,
  }) async {
    final ConversationSummary parent = await getConversation(id);
    _convCounter++;
    final String forkId =
        'conv_fork_${DateTime.now().millisecondsSinceEpoch}_$_convCounter';
    final BigInt seconds =
        BigInt.from(DateTime.now().millisecondsSinceEpoch ~/ 1000);
    final List<RemoteHistoryMessage> parentHistory =
        _history[id] ?? const <RemoteHistoryMessage>[];
    final List<RemoteHistoryMessage> slicedHistory;
    if (fromMessageId != null && fromMessageId.trim().isNotEmpty) {
      final String targetId = fromMessageId.trim();
      int cutIdx = -1;
      for (int i = 0; i < parentHistory.length; i++) {
        if ((parentHistory[i].id ?? 'msg_${id}_$i') == targetId) {
          cutIdx = i;
          break;
        }
      }
      slicedHistory =
          cutIdx >= 0 ? parentHistory.sublist(0, cutIdx + 1) : parentHistory;
    } else {
      slicedHistory = parentHistory;
    }
    final List<RemoteHistoryMessage> forkedHistory = <RemoteHistoryMessage>[
      for (final RemoteHistoryMessage m in slicedHistory)
        RemoteHistoryMessage(
          id: m.id,
          role: m.role,
          content: m.content,
          attachments: m.attachments,
          lineComments: m.lineComments,
          toolCalls: m.toolCalls,
          toolCallId: m.toolCallId,
          toolName: m.toolName,
          modelOverride: m.modelOverride,
        ),
    ];
    final BigInt forkedCount =
        (fromMessageId != null && fromMessageId.trim().isNotEmpty)
            ? BigInt.from(forkedHistory.length)
            : (parentHistory.isNotEmpty
                ? BigInt.from(forkedHistory.length)
                : parent.messageCount);
    final ConversationSummary summary = ConversationSummary(
      id: ConversationId(field0: forkId),
      title: title ?? 'Fork: ${parent.title}',
      createdAt: seconds,
      updatedAt: seconds,
      messageCount: forkedCount,
      activeBranch: const BranchId(field0: 'main'),
      preset: parent.preset,
    );
    _conversations.insert(0, summary);
    _history[forkId] = forkedHistory;
    return forkId;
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
    _history.remove(id);
    _queueManager.removeQueue(id);
  }

  @override
  Future<void> renameConversation(String id, String title) async {
    final String trimmed = title.trim();
    if (trimmed.isEmpty) return;
    final int idx = _conversations.indexWhere((c) => c.id.field0 == id);
    if (idx != -1) {
      final ConversationSummary old = _conversations[idx];
      _conversations[idx] = ConversationSummary(
        id: old.id,
        title: trimmed,
        createdAt: old.createdAt,
        updatedAt: BigInt.from(DateTime.now().millisecondsSinceEpoch ~/ 1000),
        messageCount: old.messageCount,
        activeBranch: old.activeBranch,
        preset: old.preset,
      );
    }
  }

  @override
  Future<void> setBranch(String conv, String branch) async {
    final int idx = _conversations.indexWhere((c) => c.id.field0 == conv);
    if (idx != -1) {
      final ConversationSummary old = _conversations[idx];
      _conversations[idx] = ConversationSummary(
        id: old.id,
        title: old.title,
        createdAt: old.createdAt,
        updatedAt: BigInt.from(DateTime.now().millisecondsSinceEpoch ~/ 1000),
        messageCount: old.messageCount,
        activeBranch: BranchId(field0: branch),
        preset: old.preset,
      );
    }
  }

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
  Future<SessionState?> getSessionState() => _getSessionStateImpl();

  @override
  Future<void> putSessionState(SessionState state) =>
      _putSessionStateImpl(state);

  Future<List<String>> workspaceRoots() => _workspaceRootsImpl();

  Future<List<Map<String, Object?>>> workspaceListDir(String path) =>
      _workspaceListDirImpl(path);

  Future<String> workspaceReadFile(String path) => _workspaceReadFileImpl(path);

  Future<int> workspaceWriteFile(String path, String content) =>
      _workspaceWriteFileImpl(path, content);

  Future<Map<String, Object?>> runScript(String code) => _runScriptImpl(code);

  @override
  Stream<TurnEvent> send(String conv, UserInput input) =>
      _sendImpl(conv, input);

  @override
  Stream<TurnEvent> regenerate(String conv, String msg) =>
      _regenerateImpl(conv, msg);

  @override
  Stream<TurnEvent> editAndBranch(String conv, String msg, String text) =>
      _editAndBranchImpl(conv, msg, text);

  String _resolveActiveTurnId(String turnOrConv) =>
      _convToActiveTurnId[turnOrConv] ?? turnOrConv;

  @override
  bool isTurnPaused(String turn) {
    final String resolved = _resolveActiveTurnId(turn);
    return _pausedTurns.containsKey(resolved) || _pausedTurns.containsKey(turn);
  }

  @override
  Future<void> pauseTurn(String turn) async {
    final String resolved = _resolveActiveTurnId(turn);
    _pausedTurns.putIfAbsent(resolved, Completer<void>.new);
    await _postStreamControl(
      resolved,
      RemoteBackendProtocol.controlActionPause,
    );
  }

  @override
  Future<void> resumeTurn(String turn) async {
    final String resolved = _resolveActiveTurnId(turn);
    for (final String key in <String>{resolved, turn}) {
      final Completer<void>? completer = _pausedTurns.remove(key);
      if (completer != null && !completer.isCompleted) {
        completer.complete();
      }
    }
    await _postStreamControl(
      resolved,
      RemoteBackendProtocol.controlActionResume,
    );
  }

  @override
  Future<void> stop([String turn = '']) async {
    final String trimmed = turn.trim();
    final Set<String> targetKeys;
    if (trimmed.isEmpty) {
      targetKeys = <String>{
        ..._convToActiveTurnId.keys,
        ..._convToActiveTurnId.values,
        ..._activeTurnAbortCompleters.keys,
        ..._activeSseSubscriptions.keys,
        ..._activeSseAttemptControllers.keys,
      };
    } else {
      final String resolved = _resolveActiveTurnId(trimmed);
      targetKeys = <String>{resolved, trimmed};
    }
    for (final String key in targetKeys) {
      _stoppedTurns.add(key);
      final Completer<void>? paused = _pausedTurns.remove(key);
      if (paused != null && !paused.isCompleted) {
        paused.complete();
      }
      final Completer<void>? abortCompleter =
          _activeTurnAbortCompleters.remove(key);
      if (abortCompleter != null && !abortCompleter.isCompleted) {
        abortCompleter.complete();
      }
      final StreamController<String>? attemptCtrl =
          _activeSseAttemptControllers.remove(key);
      if (attemptCtrl != null && !attemptCtrl.isClosed) {
        unawaited(attemptCtrl.close());
      }
      final StreamSubscription<String>? sub =
          _activeSseSubscriptions.remove(key);
      if (sub != null) {
        unawaited(sub.cancel());
      }
    }
    if (trimmed.isEmpty) {
      for (final _PendingRemoteApproval pending
          in _pendingApprovals.values.toList(growable: false)) {
        if (!pending.completer.isCompleted) {
          pending.completer.complete(ApprovalDecision.deny);
        }
      }
      _pendingApprovals.clear();
    } else {
      final String resolved = _resolveActiveTurnId(trimmed);
      final List<String> matchingApprovalIds = <String>[
        for (final MapEntry<String, _PendingRemoteApproval> entry
            in _pendingApprovals.entries)
          if (entry.value.turnId == resolved ||
              entry.value.turnId == trimmed ||
              entry.value.convId == trimmed)
            entry.key,
      ];
      for (final String approvalId in matchingApprovalIds) {
        final _PendingRemoteApproval? pending =
            _pendingApprovals.remove(approvalId);
        if (pending != null && !pending.completer.isCompleted) {
          pending.completer.complete(ApprovalDecision.deny);
        }
      }
      await _postStreamControl(
        resolved,
        RemoteBackendProtocol.controlActionCancel,
      );
    }
  }

  @override
  Future<void> respondToApproval(String id, ApprovalDecision decision) async {
    final _PendingRemoteApproval? pending = _pendingApprovals.remove(id);
    if (pending != null && !pending.completer.isCompleted) {
      pending.completer.complete(decision);
    }
  }

  Future<void> respondToQuestion(
    String convId,
    String answer, {
    String? questionId,
  }) =>
      executeSlashCommand(convId, '/answer ${answer.trim()}');

  @override
  Stream<DownloadProgress> downloadModel(String id) => _downloadModelImpl(id);

  @override
  Future<bool> cancelDownload(String id) async {
    final String trimmed = id.trim();
    if (trimmed.isEmpty || trimmed == '*') {
      final bool hadAny = _activeModelCheckCancels.isNotEmpty;
      for (final Completer<void> c in _activeModelCheckCancels.values) {
        if (!c.isCompleted) c.complete();
      }
      _activeModelCheckCancels.clear();
      return hadAny;
    }
    final Completer<void>? completer = _activeModelCheckCancels.remove(trimmed);
    if (completer != null && !completer.isCompleted) {
      completer.complete();
      return true;
    }
    return false;
  }

  @override
  Future<void> deleteModel(String id) async {
    throw UnsupportedError(
      'Remote models cannot be deleted via RemoteBackendService: $id',
    );
  }

  Map<String, List<MessageNodeDto>> get _messagesByConv =>
      <String, List<MessageNodeDto>>{
        for (final ConversationSummary c in _conversations)
          c.id.field0: _buildLocalTrajectoryNodes(c.id.field0),
      };

  @override
  Future<Uint8List> exportConversation(String conv, ExportFormat fmt) async {
    final ConversationSummary summary = await getConversation(conv);
    final List<MessageNodeDto> messages = _buildLocalTrajectoryNodes(conv);
    return TrajectoryNodeBuilder.exportConversationBytes(
      summary,
      messages,
      fmt,
    );
  }

  @override
  Stream<StatsFrame> getStatsStream() => _statsController.stream;

  @override
  Stream<LogRecord> getLogStream() => _logController.stream;

  @override
  Future<List<ConversationSearchResult>> searchConversations(
    String query, {
    int limit = 50,
  }) async =>
      TrajectoryNodeBuilder.search(
        _conversations,
        query,
        limit,
        trajectories: _messagesByConv,
      );

  @override
  Future<int> queueMessage(String conv, QueuedMessageItem item) async =>
      _queueManager.queueMessage(conv, item);

  @override
  Future<TurnQueueController> getQueue(String conv) async =>
      _queueManager.getQueue(conv);

  @override
  Future<QueuedMessageItem?> removeQueuedMessage(
    String conv,
    String queueId,
  ) async =>
      _queueManager.removeQueuedMessage(conv, queueId);

  @override
  Future<bool> reorderQueue(String conv, int fromIndex, int toIndex) async =>
      _queueManager.reorderQueue(conv, fromIndex, toIndex);

  @override
  Future<bool> editQueuedMessage(
    String conv,
    String queueId,
    String newText,
    List<String> newAttachments,
  ) async =>
      _queueManager.editQueuedMessage(conv, queueId, newText, newAttachments);

  @override
  Future<SlashCommandOutcome> executeSlashCommandOnBackend(
    String convId,
    String cmd,
  ) =>
      _executeSlashCommandOnBackendImpl(convId, cmd);

  @override
  Future<List<HubModelSummaryDto>> searchHubModelsOnBackend(
    HubSearchRequestDto request,
  ) =>
      _searchHubModelsOnBackendImpl(request);

  @override
  Future<void> pauseQueue(String conv, {bool onError = false}) async =>
      _queueManager.pauseQueue(conv, onError: onError);

  @override
  Future<void> resumeQueue(String conv) async =>
      _queueManager.resumeQueue(conv);

  @override
  Future<void> clearQueue(String conv) async => _queueManager.clearQueue(conv);

  @override
  Stream<TurnEvent> interruptAndSendNow(
    String conv,
    String queueId, {
    String? currentTurn,
  }) =>
      _interruptAndSendNowImpl(conv, queueId, currentTurn: currentTurn);

  @override
  Stream<TurnEvent> startRun(RunSpec spec, UserInput input) =>
      _runHelper.startRun(
        spec: spec,
        input: input,
        sendTurn: send,
        maxSteps: _maxAgenticToolSteps,
      );

  @override
  Future<void> stopRun(String runId) => _runHelper.stopRun(
        runId,
        onStopTurn: (String? turnId) async {
          if (turnId != null && turnId.isNotEmpty) {
            await stop(turnId);
          }
        },
      );

  @override
  Future<List<RunSnapshot>> getRuns() async => _runHelper.getRunsSnapshot();

  @override
  Future<SwarmActivitySummary> getSwarmActivitySummary() async =>
      ClientAgenticRunHelper.computeSwarmActivitySummary(_runs);

  @override
  Future<RunSnapshot?> getRun(String runId) async => _runHelper.getRun(runId);

  @override
  Future<List<RunSnapshot>> getChildRuns(String parentId) async =>
      _runHelper.getChildRuns(parentId);

  @override
  Future<void> setForeground(String? conversationId) async {}

  @override
  Future<List<ModelCatalogueEntry>> listModels() => _listModelsImpl();

  /// Transcribes a WAV audio clip via `POST /v1/audio/transcriptions` using standard
  /// RFC 7578 `multipart/form-data` (`file=@speech.wav`, optional `model`, optional `prompt`),
  /// routing `cloud:` profiles and credentials through [_resolveEffectiveTarget].
  Future<String> transcribeAudioWav(
    Uint8List wavBytes, {
    String? modelOverride,
    String? promptHint,
    String filename = 'speech.wav',
  }) async {
    if (wavBytes.isEmpty) {
      throw ArgumentError.value(
        wavBytes,
        'wavBytes',
        'Audio WAV payload must not be empty',
      );
    }
    final HttpTransport transport = _transport;
    if (transport is! BinaryHttpTransport) {
      throw UnsupportedError(
        'Configured HttpTransport does not implement BinaryHttpTransport for multipart/form-data WAV uploads.',
      );
    }
    final String? effectiveModel =
        (modelOverride != null && modelOverride.trim().isNotEmpty)
            ? modelOverride.trim()
            : (_defaultModel != null && _defaultModel!.trim().isNotEmpty
                ? _defaultModel!.trim()
                : null);
    final ({
      String effectiveBaseUrl,
      String effectiveToken,
      RemoteProviderDialect dialect,
    }) target = await _resolveEffectiveTarget(effectiveModel);
    final Uri uri = RemoteProviderWireCodec.resolveRouteUri(
      target.effectiveBaseUrl,
      RemoteBackendProtocol.audioTranscriptionsRoute,
    );
    final String? wireModel = RemoteBackendProtocol.normalizeWireModelId(
      effectiveModel,
    );
    final MultipartAudioTranscriptionRequest multipart =
        RemoteBackendMultimodalProtocol.buildMultipartAudioTranscriptionRequest(
      wavBytes: wavBytes,
      model: wireModel,
      promptHint: promptHint,
      filename: filename,
    );
    final Map<String, String> headers = _buildHeaders(
      dialect: target.dialect,
      tokenOverride: target.effectiveToken,
    );
    headers['Content-Type'] = multipart.contentTypeHeader;
    headers['Accept'] = 'application/json';
    final HttpResponseData res = await transport.postBytes(
      uri,
      headers: headers,
      bodyBytes: multipart.bodyBytes,
    );
    if (!res.isSuccess) {
      throw RemoteBackendHttpException(
        uri: uri,
        statusCode: res.statusCode,
        body: res.body,
      );
    }
    final Object? decoded = RemoteBackendProtocol.decodeJsonBody(uri, res.body);
    if (decoded is! Map<String, Object?> || decoded['text'] is! String) {
      throw RemoteBackendPayloadException(
        uri: uri,
        reason: 'expected JSON object with string "text" field',
      );
    }
    return (decoded['text'] as String).trim();
  }

  @override
  Future<List<McpRpcLogEntry>> getMcpTrafficLogs({
    String? serverId,
    int? limit,
  }) async =>
      _runHelper.getMcpTrafficLogs(serverId: serverId, limit: limit);

  /// Cancels active remote turns and SSE streams, closes broadcast controllers,
  /// and releases the underlying HTTP transport client.
  void dispose() {
    final Set<String> activeKeys = <String>{
      ..._convToActiveTurnId.keys,
      ..._convToActiveTurnId.values,
      ..._activeTurnAbortCompleters.keys,
      ..._activeSseSubscriptions.keys,
      ..._activeSseAttemptControllers.keys,
    };
    for (final String key in activeKeys) {
      _stoppedTurns.add(key);
      final Completer<void>? paused = _pausedTurns.remove(key);
      if (paused != null && !paused.isCompleted) {
        paused.complete();
      }
      final Completer<void>? abortCompleter =
          _activeTurnAbortCompleters.remove(key);
      if (abortCompleter != null && !abortCompleter.isCompleted) {
        abortCompleter.complete();
      }
      final StreamController<String>? attemptCtrl =
          _activeSseAttemptControllers.remove(key);
      if (attemptCtrl != null && !attemptCtrl.isClosed) {
        unawaited(attemptCtrl.close());
      }
      final StreamSubscription<String>? sub =
          _activeSseSubscriptions.remove(key);
      if (sub != null) {
        unawaited(sub.cancel());
      }
    }
    _convToActiveTurnId.clear();
    for (final _PendingRemoteApproval pending
        in _pendingApprovals.values.toList(growable: false)) {
      if (!pending.completer.isCompleted) {
        pending.completer.complete(ApprovalDecision.deny);
      }
    }
    _pendingApprovals.clear();
    for (final Completer<void> cancel
        in _activeModelCheckCancels.values.toList(growable: false)) {
      if (!cancel.isCompleted) {
        cancel.complete();
      }
    }
    _activeModelCheckCancels.clear();
    if (!_statsController.isClosed) {
      unawaited(_statsController.close());
    }
    if (!_logController.isClosed) {
      unawaited(_logController.close());
    }
    if (!_audioChunkController.isClosed) {
      unawaited(_audioChunkController.close());
    }
    if (_transport case final CloseableHttpTransport closeable) {
      closeable.close();
    }
  }
}
