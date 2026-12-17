import 'dart:async';
import 'dart:typed_data';

import 'package:flutter/foundation.dart'
    show debugPrint, kIsWeb, visibleForTesting;

import '../../features/settings/data/browser_config_storage.dart';
import '../../rust/api/mirror/errors.dart';
import '../../rust/api/mirror/ids.dart';
import '../../rust/api/mirror/models.dart';
import 'backend_service.dart';
import 'web_worker_transport.dart';
import 'webgpu_conversation_summary_cache.dart';
import 'webgpu_opfs_chat_store_bridge.dart';
import 'webgpu_worker_protocol.dart';
import 'webgpu_worker_store_codec.dart';

export 'webgpu_conversation_summary_cache.dart'
    show RegeneratedOrEditedTurnContext;
export 'webgpu_opfs_chat_store_bridge.dart'
    show OpfsChatStoreWire, WebGpuOpfsChatStoreBridge;
export 'webgpu_worker_store_codec.dart';

part 'webgpu_worker_conversation_store_queries.dart';

/// OPFS-worker-backed conversation, trajectory DAG, and session state store for
/// [WebGpuWorkerBackendService] (`L181.C`).
class WebGpuWorkerConversationStore {
  static const Duration defaultRpcTimeout = Duration(seconds: 60);
  static const Duration defaultStreamingPersistDebounce =
      Duration(milliseconds: 250);
  static const String _logPrefix = '[WebGpuWorkerConversationStore]';
  static const String _defaultBranchName = 'main';
  static const String _defaultConversationTitle = 'New Chat';
  static const String _forkTitlePrefix = 'Fork: ';
  static const String _conversationIdPrefix = 'conv_webgpu_';
  static const String _forkConversationIdPrefix = 'conv_webgpu_fork_';
  static const String _branchSessionDelimiter = '#';
  static const String _clearedLegacySentinel = '';
  static const String _emptyJsonObject = '{}';
  static const String _storageKeyConversations = 'conversations';
  static const String _storageKeyTrajectories = 'trajectories';
  static const String _storageKeySessionState = 'session_state';
  static const String _keyId = 'id';
  static const String _keyRole = 'role';
  static const String _keyContent = 'content';
  static const String _roleUser = 'user';
  static const String _roleAssistant = 'assistant';
  static const String _roleTool = 'tool';
  static const int _msPerSecond = 1000;
  static const int _defaultSearchLimit = 50;
  static const int _standaloneInitialRequestId = 900000;
  static const Set<String> _snapshotReadyTypes = {
    WebGpuWorkerStoreCodec.respChatStoreSnapshotReady
  };
  static const Set<String> _mutationResponseTypes =
      WebGpuWorkerStoreCodec.chatStoreResponseTypes;
  static const Set<String> _conversationsListTypes = {
    WebGpuWorkerStoreCodec.respChatStoreConversationsList
  };
  static const Set<String> _conversationReadyTypes = {
    WebGpuWorkerStoreCodec.respChatStoreConversationReady
  };
  static const String _summaryFieldSep = '\x1f';
  static const String _summaryRecordSep = '\x1e';

  final Map<String, Object?> _storage;
  final WebWorkerRpcTransport? _workerTransport;
  final int Function()? _allocateRequestId;
  final Duration rpcTimeout;
  final Duration streamingPersistDebounce;
  final BrowserConfigStorage? _browserStorage;
  final String _browserStorageKey;
  final void Function(String warning)? _onMigrationWarning;
  final void Function(String convId, List<QueuedMessageItem> items)?
      _onHydratedQueuedTurns;

  final List<ConversationSummary> _conversations = <ConversationSummary>[];
  final Map<String, List<Map<String, String>>> _history =
      <String, List<Map<String, String>>>{};
  final Map<String, List<MessageNodeDto>> _trajectoryByConversation =
      <String, List<MessageNodeDto>>{};
  final Map<String, Timer> _streamingDebounceTimers = <String, Timer>{};
  final Set<String> _locallyDeletedIds = <String>{};

  SessionState? _cachedSessionState;
  WebGpuOpfsChatStoreBridge? _opfsBridge;
  String? Function()? _selectedModelIdProvider;
  bool _hydratedFromLegacyBrowserStorage = false;
  Future<void>? _hydrationFuture;
  Future<void> _writeChain = Future<void>.value();
  Object? _lastPersistError;
  bool _workerHydrated = false;
  bool _legacyMigrationAttempted = false;
  bool _disposed = false;
  int _standaloneRequestCounter = _standaloneInitialRequestId;
  String? _lastWrittenSummarySignature;
  int _summaryCacheWriteCount = 0;

  @visibleForTesting
  int get debugSummaryCacheWriteCount => _summaryCacheWriteCount;

  WebGpuWorkerConversationStore(Map<String, Object?> storage,
      {WebWorkerRpcTransport? workerTransport,
      int Function()? allocateRequestId,
      this.rpcTimeout = defaultRpcTimeout,
      this.streamingPersistDebounce = defaultStreamingPersistDebounce,
      BrowserConfigStorage? browserStorage,
      String browserStorageKey = WebGpuWorkerStoreCodec.webGpuStoreStorageKey,
      void Function(String warning)? onMigrationWarning,
      void Function(String convId, List<QueuedMessageItem> items)?
          onHydratedQueuedTurns})
      : _storage = storage,
        _workerTransport = workerTransport,
        _allocateRequestId = allocateRequestId,
        _browserStorage =
            browserStorage ?? (kIsWeb ? const BrowserConfigStorage() : null),
        _browserStorageKey = browserStorageKey,
        _onMigrationWarning = onMigrationWarning,
        _onHydratedQueuedTurns = onHydratedQueuedTurns {
    _hydrateFromInitialStorage();
  }

  bool get usesOpfsWorkerStore =>
      _workerTransport != null || _opfsBridge != null;
  Object? get lastPersistError => _lastPersistError;
  List<ConversationSummary> get conversations => _conversations;
  Map<String, List<Map<String, String>>> get history => _history;
  Map<String, List<MessageNodeDto>> get trajectoryByConversation =>
      _trajectoryByConversation;
  SessionState? get cachedSessionState => _cachedSessionState;

  static BigInt _nowSecs() =>
      BigInt.from(DateTime.now().millisecondsSinceEpoch ~/ _msPerSecond);

  void _reportWarning(String message) {
    debugPrint(message);
    _onMigrationWarning?.call(message);
  }

  int _nextRequestId() => _allocateRequestId != null
      ? _allocateRequestId()
      : ++_standaloneRequestCounter;

  Future<Map<String, dynamic>> _sendStoreRpc(WebWorkerRpcTransport transport,
      Map<String, Object?> Function(int reqId) buildPayload,
      {Set<String> expectedTypes = _snapshotReadyTypes}) {
    final reqId = _nextRequestId();
    return WebGpuWorkerStoreCodec.sendChatStoreRpc(
        transport: transport,
        payload: buildPayload(reqId),
        requestId: reqId,
        expectedTypes: expectedTypes,
        timeout: rpcTimeout);
  }

  ConversationSummary? _findSummary(String convId) {
    for (final c in _conversations) {
      if (c.id.field0 == convId) return c;
    }
    return null;
  }

  String _allocateUniqueId(String prefix) {
    final nowMs = DateTime.now().millisecondsSinceEpoch;
    var id = '$prefix$nowMs';
    for (var suffix = 1; _findSummary(id) != null; suffix++) {
      id = '$prefix${nowMs}_$suffix';
    }
    _locallyDeletedIds.remove(id);
    return id;
  }

  List<Map<String, String>> _historyFor(String convId) =>
      _history.putIfAbsent(convId, () => <Map<String, String>>[]);

  List<MessageNodeDto> _trajectoryFor(String convId) =>
      _trajectoryByConversation.putIfAbsent(convId, () => <MessageNodeDto>[]);

  void _hydrateFromInitialStorage() {
    if (_storage[_storageKeyConversations] case final List<Object?> items) {
      _conversations.addAll(items.whereType<ConversationSummary>());
    }
    if (_storage[_storageKeyTrajectories]
        case final Map<Object?, Object?> map) {
      map.forEach((key, value) {
        if (key is String && value is List) {
          _populateTrajectoryAndHistory(
              key, value.whereType<MessageNodeDto>().toList());
        }
      });
    }
    if (_storage[_storageKeySessionState] case final SessionState session) {
      _cachedSessionState = session;
    }
    if (_workerTransport == null &&
        _conversations.isEmpty &&
        _trajectoryByConversation.isEmpty &&
        _cachedSessionState == null &&
        _browserStorage != null) {
      final hydrated = WebGpuWorkerStoreCodec.loadStoreSnapshot(
          storage: _browserStorage,
          storageKey: _browserStorageKey,
          onMalformedEntry: _onMigrationWarning);
      if (hydrated != null) {
        _conversations.addAll(hydrated.conversations);
        hydrated.trajectories.forEach(_populateTrajectoryAndHistory);
        _cachedSessionState = hydrated.sessionState;
        _hydratedFromLegacyBrowserStorage = true;
        _syncInMemoryStorage();
      }
    }
  }

  /// Connects this store to `flm-web`'s OPFS-backed `OpfsChatStore` over [transport] (`L181.C`).
  void attachOpfsChatStore(
      {required WebWorkerRpcTransport transport,
      required int Function() nextRequestId,
      String? Function()? selectedModelIdProvider}) {
    _selectedModelIdProvider = selectedModelIdProvider;
    final bridge = WebGpuOpfsChatStoreBridge(
        transport: transport,
        nextRequestId: nextRequestId,
        onRemoteSnapshot: _handleHydratedOpfsSnapshot,
        onLegacyMigrationConfirmed: _clearLegacyLocalStorageDump);
    _opfsBridge = bridge;
    bridge.requestInitialLoad();
  }

  /// Forwards worker events to the active [WebGpuOpfsChatStoreBridge], if attached.
  bool handleWorkerEvent(Map<String, dynamic> msg) =>
      _opfsBridge?.handleWorkerEvent(msg) ?? false;

  void _clearLegacyLocalStorageDump() {
    _hydratedFromLegacyBrowserStorage = false;
    _browserStorage?.delete(_browserStorageKey);
  }

  void _handleHydratedOpfsSnapshot(
      HydratedBrowserConversationStore snapshot, int _) {
    final opfsHasData = snapshot.conversations.isNotEmpty ||
        snapshot.trajectories.isNotEmpty ||
        snapshot.sessionState != null;
    if (opfsHasData) {
      _conversations
        ..clear()
        ..addAll(snapshot.conversations);
      _history.clear();
      _trajectoryByConversation.clear();
      snapshot.trajectories.forEach(_populateTrajectoryAndHistory);
      if (_onHydratedQueuedTurns case final callback?) {
        snapshot.queuedTurns.forEach(callback);
      }
      if (snapshot.sessionState != null) {
        _cachedSessionState = snapshot.sessionState;
      }
      _syncInMemoryStorage();
      _clearLegacyLocalStorageDump();
      return;
    }
    if (_hydratedFromLegacyBrowserStorage &&
        (_conversations.isNotEmpty || _cachedSessionState != null)) {
      _opfsBridge?.saveSnapshot(
          conversations: _conversations,
          trajectories: _trajectoryByConversation,
          sessionState: _cachedSessionState,
          selectedModelId: _selectedModelIdProvider?.call(),
          isLegacyMigration: true);
    }
  }

  /// Hydrates conversations from `OpfsChatStore` and performs one-time legacy migration (`L181.C`).
  Future<void> ensureHydrated() {
    if (_opfsBridge case final opfs?) return opfs.awaitInitialHydration();
    if (_workerTransport == null || _workerHydrated || _disposed) {
      return Future<void>.value();
    }
    return _hydrationFuture ??= _hydrateFromWorkerAndMigrateLegacy();
  }

  Future<void> _hydrateFromWorkerAndMigrateLegacy() async {
    final transport = _workerTransport;
    if (transport == null) return;
    try {
      final loadResp = await _sendStoreRpc(
          transport,
          (id) => WebGpuWorkerStoreCodec.buildLoadRequest(
              requestId: id, recoverInFlight: true));
      final opfsState = WebGpuWorkerStoreCodec.decodeOpfsSnapshot(
          loadResp[WebGpuWorkerStoreCodec.wireKeySnapshot],
          onMalformedEntry: _onMigrationWarning);
      _mergeHydratedStore(opfsState);
      await _migrateLegacyLocalStorageIfPresent(transport);
      _sortConversationsDescending();
      _syncInMemoryStorage();
      _workerHydrated = true;
    } on Object catch (err, st) {
      _lastPersistError = err;
      _reportWarning('$_logPrefix OpfsChatStore hydration failed: $err\n$st');
    } finally {
      _hydrationFuture = null;
    }
  }

  void _mergeHydratedStore(HydratedBrowserConversationStore hydrated) {
    for (final summary in hydrated.conversations) {
      final id = summary.id.field0;
      if (_locallyDeletedIds.contains(id)) continue;
      if (_findSummary(id) == null) _conversations.add(summary);
      final nodes = hydrated.trajectories[id];
      if (nodes != null && !_trajectoryByConversation.containsKey(id)) {
        _populateTrajectoryAndHistory(id, nodes);
      }
      final queued = hydrated.queuedTurns[id];
      if (queued != null && queued.isNotEmpty) {
        _onHydratedQueuedTurns?.call(id, queued);
      }
    }
    _cachedSessionState ??= hydrated.sessionState;
  }

  Future<void> _migrateLegacyLocalStorageIfPresent(
      WebWorkerRpcTransport transport) async {
    if (_legacyMigrationAttempted) return;
    final legacyStorage = _browserStorage;
    final rawLegacy = legacyStorage?.read(_browserStorageKey);
    if (legacyStorage == null || rawLegacy == null || rawLegacy.isEmpty) {
      _legacyMigrationAttempted = true;
      return;
    }
    final legacy = WebGpuWorkerStoreCodec.loadStoreSnapshot(
        storage: legacyStorage,
        storageKey: _browserStorageKey,
        onMalformedEntry: _reportWarning);
    if (legacy == null) {
      legacyStorage.write(_browserStorageKey, _clearedLegacySentinel);
      _legacyMigrationAttempted = true;
      return;
    }
    final validLegacyIds = <String>{
      for (final c in legacy.conversations) c.id.field0
    };
    for (final trajKey in legacy.trajectories.keys) {
      if (!validLegacyIds.contains(trajKey)) {
        _reportWarning(
            '$_logPrefix Skipping orphaned legacy trajectory key=$trajKey in $_browserStorageKey');
      }
    }
    var migratedCount = 0;
    for (final legacyConv in legacy.conversations) {
      final id = legacyConv.id.field0;
      if (_locallyDeletedIds.contains(id) || _findSummary(id) != null) continue;
      final nodes = <MessageNodeDto>[
        for (final n in (legacy.trajectories[id] ?? const <MessageNodeDto>[]))
          n.executionStatus == TurnExecutionStatus.streaming
              ? WebGpuWorkerStoreCodec.copyNode(n,
                  executionStatus: TurnExecutionStatus.interrupted)
              : n
      ];
      _conversations.add(ConversationSummary(
          id: legacyConv.id,
          title: legacyConv.title,
          createdAt: legacyConv.createdAt,
          updatedAt: legacyConv.updatedAt,
          messageCount: BigInt.from(nodes.length),
          activeBranch: legacyConv.activeBranch,
          preset: legacyConv.preset));
      _populateTrajectoryAndHistory(id, nodes);
      migratedCount += 1;
    }
    var adoptedSession = false;
    if (_cachedSessionState == null && legacy.sessionState != null) {
      final s = legacy.sessionState!;
      _cachedSessionState = SessionState(
          activeConversationId: s.activeConversationId,
          scrollAnchor: s.scrollAnchor,
          composerDraft: s.composerDraft,
          backlog: s.backlog,
          modelOverride: s.modelOverride,
          sessionModeOverride: s.sessionModeOverride,
          workbenchLayout: s.workbenchLayout);
      adoptedSession = true;
    }
    _sortConversationsDescending();
    if (migratedCount > 0 || adoptedSession) {
      await _sendStoreRpc(
          transport,
          (id) => WebGpuWorkerStoreCodec.buildSaveRequest(
              requestId: id,
              conversations: _conversations,
              trajectories: _trajectoryByConversation,
              sessionState: _cachedSessionState),
          expectedTypes: _mutationResponseTypes);
      debugPrint(
          '$_logPrefix Migrated $migratedCount conversation(s) from $_browserStorageKey to OpfsChatStore');
    }
    legacyStorage.write(_browserStorageKey, _clearedLegacySentinel);
    _legacyMigrationAttempted = true;
  }

  void _sortConversationsDescending() {
    _conversations.sort((a, b) {
      final cmp = b.updatedAt.compareTo(a.updatedAt);
      return cmp != 0 ? cmp : a.id.field0.compareTo(b.id.field0);
    });
  }

  Future<void> _enqueueOpfsWrite(
      Future<void> Function(WebWorkerRpcTransport transport) operation,
      {bool completeWithError = true}) {
    final transport = _workerTransport;
    if (transport == null || _disposed) return Future<void>.value();
    final done = Completer<void>();
    _writeChain = _writeChain.then((_) async {
      if (_disposed) {
        done.complete();
        return;
      }
      try {
        if (!_workerHydrated) await ensureHydrated();
        if (_disposed) {
          done.complete();
          return;
        }
        await operation(transport);
        _lastPersistError = null;
        done.complete();
      } on Object catch (err, st) {
        _lastPersistError = err;
        _reportWarning('$_logPrefix OpfsChatStore write failed: $err\n$st');
        completeWithError ? done.completeError(err, st) : done.complete();
      }
    });
    return done.future;
  }

  void _enqueueOpfsWriteBackground(
          Future<void> Function(WebWorkerRpcTransport transport) operation) =>
      unawaited(_enqueueOpfsWrite(operation, completeWithError: false));

  bool _persistViaOpfsBridge({String? changedConversationId}) {
    final opfs = _opfsBridge;
    if (opfs == null) return false;
    if (changedConversationId != null) {
      final summary = _findSummary(changedConversationId);
      if (summary != null) {
        opfs.upsertConversation(
            summary: summary,
            nodes: _trajectoryByConversation[changedConversationId] ??
                const <MessageNodeDto>[],
            sessionState: _cachedSessionState,
            selectedModelId: _selectedModelIdProvider?.call());
        return true;
      }
    }
    opfs.saveSnapshot(
        conversations: _conversations,
        trajectories: _trajectoryByConversation,
        sessionState: _cachedSessionState,
        selectedModelId: _selectedModelIdProvider?.call());
    return true;
  }

  Future<void> _sendConversationUpsert(
      WebWorkerRpcTransport transport, String convId,
      {required bool includeSession}) async {
    final summary = _findSummary(convId);
    if (summary == null) return;
    await _sendStoreRpc(
        transport,
        (id) => WebGpuWorkerStoreCodec.buildUpsertRequest(
            requestId: id,
            summary: summary,
            nodes: List<MessageNodeDto>.of(
                _trajectoryByConversation[convId] ?? const <MessageNodeDto>[]),
            sessionState: includeSession ? _cachedSessionState : null),
        expectedTypes: _mutationResponseTypes);
  }

  Future<void> _persistConversation(String convId,
      {bool includeSession = true, bool background = false}) {
    _streamingDebounceTimers.remove(convId)?.cancel();
    _syncInMemoryStorage();
    if (_workerTransport == null) {
      if (!_persistViaOpfsBridge(changedConversationId: convId)) {
        _persistLegacyBrowserStorage();
      }
      return Future<void>.value();
    }
    Future<void> op(WebWorkerRpcTransport t) =>
        _sendConversationUpsert(t, convId, includeSession: includeSession);
    if (background) {
      _enqueueOpfsWriteBackground(op);
      return Future<void>.value();
    }
    return _enqueueOpfsWrite(op);
  }

  void _persistBg(String convId, {bool includeSession = true}) =>
      unawaited(_persistConversation(convId,
          includeSession: includeSession, background: true));

  void _scheduleStreamingPartialPersist(String convId) {
    if (streamingPersistDebounce <= Duration.zero) {
      _persistBg(convId);
      return;
    }
    _streamingDebounceTimers.putIfAbsent(
        convId,
        () => Timer(streamingPersistDebounce, () {
              _streamingDebounceTimers.remove(convId);
              if (!_disposed) _persistBg(convId);
            }));
  }

  void _flushDebouncedStreamingPartials() {
    for (final convId in _streamingDebounceTimers.keys.toList()) {
      _persistBg(convId);
    }
  }

  /// Flushes debounced streaming partials and awaits active OPFS RPCs (`L181.C`).
  Future<void> flushPendingWrites({bool rethrowLastError = false}) async {
    _flushDebouncedStreamingPartials();
    if (_hydrationFuture case final pending?) await pending;
    await _writeChain;
    if (rethrowLastError && _lastPersistError != null) throw _lastPersistError!;
  }

  Future<ConversationSummary?> _fetchConversationFromOpfs(String convId) async {
    final transport = _workerTransport;
    if (transport == null || _disposed || _locallyDeletedIds.contains(convId)) {
      return null;
    }
    try {
      final resp = await _sendStoreRpc(
          transport,
          (id) => WebGpuWorkerStoreCodec.buildGetRequest(
              requestId: id, conversationId: convId),
          expectedTypes: _conversationReadyTypes);
      final decoded = WebGpuWorkerStoreCodec.decodeOpfsConversation(
          resp[WebGpuWorkerStoreCodec.wireKeyConversation],
          fallbackId: convId,
          onMalformedEntry: _onMigrationWarning);
      if (decoded == null) return null;
      final idx =
          _conversations.indexWhere((c) => c.id.field0 == decoded.$1.id.field0);
      if (idx >= 0) {
        _conversations[idx] = decoded.$1;
      } else {
        _conversations.add(decoded.$1);
        _sortConversationsDescending();
      }
      _populateTrajectoryAndHistory(decoded.$1.id.field0, decoded.$2);
      if (_onHydratedQueuedTurns case final callback?) {
        final List<QueuedMessageItem> hydratedQueue =
            WebGpuWorkerStoreCodec.decodeOpfsQueuedTurns(
                resp[WebGpuWorkerStoreCodec.wireKeyConversation]);
        if (hydratedQueue.isNotEmpty) {
          callback(decoded.$1.id.field0, hydratedQueue);
        }
      }
      _syncInMemoryStorage();
      return decoded.$1;
    } on Object catch (err, st) {
      _reportWarning(
          '$_logPrefix Failed fetching conversation $convId from OPFS: $err\n$st');
      return null;
    }
  }

  void _persistLegacyBrowserStorage() {
    if (_browserStorage case final browser?) {
      WebGpuWorkerStoreCodec.saveStoreSnapshot(
          storage: browser,
          storageKey: _browserStorageKey,
          conversations: _conversations,
          trajectories: _trajectoryByConversation,
          sessionState: _cachedSessionState);
    }
  }

  void _populateTrajectoryAndHistory(
      String convId, List<MessageNodeDto> nodes) {
    _trajectoryByConversation[convId] = nodes;
    _history[convId] = WebGpuWorkerStoreCodec.buildPromptHistory(nodes);
  }

  static String _computeSummaryCacheSignature(
      List<ConversationSummary> summaries) {
    final StringBuffer buf = StringBuffer();
    for (final ConversationSummary s in summaries) {
      buf
        ..write(s.id.field0)
        ..write(_summaryFieldSep)
        ..write(s.title)
        ..write(_summaryFieldSep)
        ..write(s.messageCount)
        ..write(_summaryFieldSep)
        ..write(s.activeBranch.field0)
        ..write(_summaryFieldSep)
        ..write(s.preset.field0)
        ..write(_summaryRecordSep);
    }
    return buf.toString();
  }

  void _syncInMemoryStorage() {
    _storage[_storageKeyConversations] =
        List<ConversationSummary>.of(_conversations);
    _storage[_storageKeyTrajectories] = <String, List<MessageNodeDto>>{
      for (final e in _trajectoryByConversation.entries)
        e.key: List<MessageNodeDto>.of(e.value)
    };
    if (_cachedSessionState != null) {
      _storage[_storageKeySessionState] = _cachedSessionState;
    } else {
      _storage.remove(_storageKeySessionState);
    }
    if (_workerHydrated || _conversations.isNotEmpty) {
      final String signature = _computeSummaryCacheSignature(_conversations);
      if (signature != _lastWrittenSummarySignature) {
        _lastWrittenSummarySignature = signature;
        _summaryCacheWriteCount++;
        WebGpuConversationSummaryCache.write(_browserStorage, _conversations);
      }
    }
  }

  bool hasTrailingAssistantMessage(String convId) {
    final traj = _trajectoryByConversation[convId];
    return traj != null && traj.isNotEmpty && traj.last.role == Role.assistant;
  }

  String? lastAssistantMessageId(String convId) {
    final traj = _trajectoryByConversation[convId];
    if (traj == null) return null;
    for (var i = traj.length - 1; i >= 0; i--) {
      if (traj[i].role == Role.assistant) return traj[i].id.field0;
    }
    return null;
  }

  int estimatedPrefixTokens(String convId) =>
      WebGpuWorkerStoreCodec.estimatePrefixTokens(
          _trajectoryByConversation[convId], _history[convId]);

  String resolveWorkerSessionId(String convId) {
    final trimmed = convId.trim();
    if (trimmed.isEmpty) return '';
    final branch = _findSummary(trimmed)?.activeBranch.field0.trim();
    if (branch != null && branch.isNotEmpty && branch != _defaultBranchName) {
      return '$trimmed$_branchSessionDelimiter$branch';
    }
    return trimmed;
  }

  void ensureConversation(String convId, String promptText) {
    _locallyDeletedIds.remove(convId);
    TrajectoryNodeBuilder.ensureConversation(
        _conversations, convId, promptText);
  }

  bool _applySummaryUpdate(String convId, {String? title, String? branch}) {
    final idx = _conversations.indexWhere((c) => c.id.field0 == convId);
    if (idx == -1) return false;
    final old = _conversations[idx];
    _conversations[idx] = ConversationSummary(
        id: old.id,
        title: title ?? old.title,
        createdAt: old.createdAt,
        updatedAt: _nowSecs(),
        messageCount: old.messageCount,
        activeBranch:
            branch != null ? BranchId(field0: branch) : old.activeBranch,
        preset: old.preset);
    return true;
  }

  void rename(String convId, String newTitle) {
    final trimmed = newTitle.trim();
    if (trimmed.isNotEmpty && _applySummaryUpdate(convId, title: trimmed)) {
      _persistBg(convId, includeSession: false);
    }
  }

  Future<void> renameAsync(String convId, String newTitle) async {
    await ensureHydrated();
    final trimmed = newTitle.trim();
    if (trimmed.isNotEmpty && _applySummaryUpdate(convId, title: trimmed)) {
      await _persistConversation(convId, includeSession: false);
    }
  }

  void syncSummaryCount(String convId, int count) =>
      TrajectoryNodeBuilder.syncConversationCount(
          _conversations, convId, count);

  void _updateActiveSessionConversation(String convId,
      {InFlightTurnRef? inFlight, bool clearInFlight = false}) {
    final prev = _cachedSessionState;
    _cachedSessionState = SessionState(
        activeConversationId: ConversationId(field0: convId),
        scrollAnchor: prev?.scrollAnchor,
        composerDraft: prev?.composerDraft ?? '',
        backlog: prev?.backlog ?? const <String>[],
        modelOverride: prev?.modelOverride,
        sessionModeOverride: prev?.sessionModeOverride,
        workbenchLayout: prev?.workbenchLayout,
        inFlight: clearInFlight ? null : (inFlight ?? prev?.inFlight));
  }

  void persist({String? changedConversationId}) {
    _syncInMemoryStorage();
    if (_workerTransport == null) {
      if (!_persistViaOpfsBridge(
          changedConversationId: changedConversationId)) {
        _persistLegacyBrowserStorage();
      }
      return;
    }
    _enqueueOpfsWriteBackground((transport) => _sendStoreRpc(
        transport,
        (id) => WebGpuWorkerStoreCodec.buildSaveRequest(
            requestId: id,
            conversations: List<ConversationSummary>.of(_conversations),
            trajectories: <String, List<MessageNodeDto>>{
              for (final e in _trajectoryByConversation.entries)
                e.key: List<MessageNodeDto>.of(e.value)
            },
            sessionState: _cachedSessionState),
        expectedTypes: _mutationResponseTypes));
  }

  Future<List<ConversationSummary>> list(Page page) async {
    final bool wasHydrated = _workerHydrated;
    await ensureHydrated();
    await flushPendingWrites();
    if (wasHydrated && _workerTransport != null && !_disposed) {
      await _refreshSummaryListFromOpfs(_workerTransport);
    }
    final start = page.offset.toInt();
    if (start >= _conversations.length) return <ConversationSummary>[];
    return _conversations.skip(start).take(page.limit.toInt()).toList();
  }

  Future<void> _refreshSummaryListFromOpfs(
      WebWorkerRpcTransport transport) async {
    try {
      final resp = await _sendStoreRpc(transport,
          (id) => WebGpuWorkerStoreCodec.buildListRequest(requestId: id),
          expectedTypes: _conversationsListTypes);
      if (resp[WebGpuWorkerStoreCodec.wireKeyConversations]
          case final List<Object?> rawList) {
        final refreshed = <ConversationSummary>[];
        for (var i = 0; i < rawList.length; i++) {
          final row = WebGpuWorkerStoreCodec.decodeOpfsConversationSummaryRow(
              rawList[i]);
          if (row == null) {
            _reportWarning(
                '$_logPrefix Skipping malformed chat_store_list[$i]');
          } else if (!_locallyDeletedIds.contains(row.id.field0)) {
            refreshed.add(row);
          }
        }
        _conversations
          ..clear()
          ..addAll(refreshed);
      }
      if (resp.containsKey(WebGpuWorkerStoreCodec.wireKeySession)) {
        _cachedSessionState = WebGpuWorkerStoreCodec.decodeOpfsSessionState(
            resp[WebGpuWorkerStoreCodec.wireKeySession]);
      }
      _syncInMemoryStorage();
    } on Object catch (err, st) {
      _reportWarning(
          '$_logPrefix Failed refreshing chat_store_list: $err\n$st');
    }
  }

  Future<String> create(String preset) async {
    await ensureHydrated();
    final id = _allocateUniqueId(_conversationIdPrefix);
    final seconds = _nowSecs();
    _conversations.insert(
        0,
        ConversationSummary(
            id: ConversationId(field0: id),
            title: _defaultConversationTitle,
            createdAt: seconds,
            updatedAt: seconds,
            messageCount: BigInt.zero,
            activeBranch: const BranchId(field0: _defaultBranchName),
            preset: PresetId(field0: preset)));
    _history[id] = <Map<String, String>>[];
    _trajectoryByConversation[id] = <MessageNodeDto>[];
    await _persistConversation(id, includeSession: false);
    return id;
  }

  Future<ConversationSummary> get(String id) async {
    await ensureHydrated();
    await flushPendingWrites();
    final found = _findSummary(id) ?? await _fetchConversationFromOpfs(id);
    if (found != null) return found;
    throw ChatError.conversationNotFound(id: ConversationId(field0: id));
  }

  Future<String> fork(
      {required String id, String? fromMessageId, String? title}) async {
    final parent = await get(id);
    await _ensureConversationTrajectoryLoaded(id);
    final forkId = _allocateUniqueId(_forkConversationIdPrefix);
    final seconds = _nowSecs();
    final parentNodes =
        _trajectoryByConversation[id] ?? const <MessageNodeDto>[];
    final targetId = fromMessageId?.trim();
    final cutIdx = (targetId != null && targetId.isNotEmpty)
        ? parentNodes.indexWhere((m) => m.id.field0 == targetId)
        : -1;
    final sliced =
        cutIdx >= 0 ? parentNodes.sublist(0, cutIdx + 1) : parentNodes;
    final forkedNodes = <MessageNodeDto>[
      for (final node in sliced) WebGpuWorkerStoreCodec.copyNode(node)
    ];
    _conversations.insert(
        0,
        ConversationSummary(
            id: ConversationId(field0: forkId),
            title: title ?? '$_forkTitlePrefix${parent.title}',
            createdAt: seconds,
            updatedAt: seconds,
            messageCount: BigInt.from(forkedNodes.length),
            activeBranch: const BranchId(field0: _defaultBranchName),
            preset: parent.preset));
    _populateTrajectoryAndHistory(forkId, forkedNodes);
    await _persistConversation(forkId, includeSession: false);
    return forkId;
  }

  Future<void> delete(String id) async {
    _streamingDebounceTimers.remove(id)?.cancel();
    await ensureHydrated();
    _locallyDeletedIds.add(id);
    _conversations.removeWhere((c) => c.id.field0 == id);
    _history.remove(id);
    _trajectoryByConversation.remove(id);
    if (_cachedSessionState case final prev?
        when prev.activeConversationId?.field0 == id) {
      _cachedSessionState = SessionState(
          activeConversationId:
              _conversations.isEmpty ? null : _conversations.first.id,
          composerDraft: prev.composerDraft,
          backlog: prev.backlog,
          modelOverride: prev.modelOverride,
          sessionModeOverride: prev.sessionModeOverride,
          workbenchLayout: prev.workbenchLayout,
          inFlight: prev.inFlight?.convId.field0 == id ? null : prev.inFlight);
    }
    _syncInMemoryStorage();
    if (_workerTransport == null) {
      if (_opfsBridge case final opfs?) {
        opfs.deleteConversation(id);
      } else {
        _persistLegacyBrowserStorage();
      }
      return;
    }
    await _enqueueOpfsWrite((transport) async {
      final resp = await _sendStoreRpc(
          transport,
          (reqId) => WebGpuWorkerStoreCodec.buildDeleteRequest(
              requestId: reqId, conversationId: id),
          expectedTypes: _mutationResponseTypes);
      if (resp[WebGpuWorkerStoreCodec.wireKeySnapshot]
          case final Map<Object?, Object?> s
          when s.containsKey(WebGpuWorkerStoreCodec.wireKeySession)) {
        _cachedSessionState = WebGpuWorkerStoreCodec.decodeOpfsSessionState(
            s[WebGpuWorkerStoreCodec.wireKeySession]);
        _syncInMemoryStorage();
      }
      _locallyDeletedIds.remove(id);
    });
  }

  Future<void> setBranch(String conv, String branch) async {
    await ensureHydrated();
    if (_applySummaryUpdate(conv, branch: branch)) {
      await _persistConversation(conv, includeSession: false);
    }
  }

  Future<void> _ensureConversationTrajectoryLoaded(String conv) async {
    if (_workerTransport == null) return;
    final cached = _trajectoryByConversation[conv];
    final summary = _findSummary(conv);
    if (cached == null ||
        (summary != null && cached.length != summary.messageCount.toInt())) {
      await _fetchConversationFromOpfs(conv);
    }
  }

  Future<TrajectoryPage> loadMessagesPage(String conv,
      {int? beforeIndex, required int limit}) async {
    await ensureHydrated();
    await flushPendingWrites();
    await _ensureConversationTrajectoryLoaded(conv);
    return TrajectoryNodeBuilder.paginate(
        _trajectoryByConversation[conv] ?? const <MessageNodeDto>[],
        beforeIndex: beforeIndex,
        limit: limit);
  }

  Future<TrajectoryMessage?> loadMessageFullPayload(
      String conv, String msgId) async {
    await ensureHydrated();
    await flushPendingWrites();
    await _ensureConversationTrajectoryLoaded(conv);
    for (final m
        in (_trajectoryByConversation[conv] ?? const <MessageNodeDto>[])) {
      if (m.id.field0 == msgId) return m;
    }
    return null;
  }

  Future<SessionState?> getSessionState() async {
    await ensureHydrated();
    await flushPendingWrites();
    return _cachedSessionState;
  }

  Future<void> putSessionState(SessionState state) async {
    await ensureHydrated();
    _cachedSessionState = state;
    _flushDebouncedStreamingPartials();
    _syncInMemoryStorage();
    if (_workerTransport == null) {
      if (!_persistViaOpfsBridge()) _persistLegacyBrowserStorage();
      return;
    }
    await _enqueueOpfsWrite((transport) => _sendStoreRpc(
        transport,
        (id) => WebGpuWorkerStoreCodec.buildPutSessionRequest(
            requestId: id, sessionState: _cachedSessionState),
        expectedTypes: _mutationResponseTypes));
  }

  void _appendHistory(String convId, String id, String role, String content) =>
      _historyFor(convId).add(
          <String, String>{_keyId: id, _keyRole: role, _keyContent: content});

  void _markInFlight(String convId, String turnId, BigInt startedAtSecs) =>
      _updateActiveSessionConversation(convId,
          inFlight: InFlightTurnRef(
              convId: ConversationId(field0: convId),
              turnId: TurnId(field0: turnId),
              startedAtSecs: startedAtSecs));

  void _finishAssistantRecord(String convId, int count) {
    syncSummaryCount(convId, count);
    _updateActiveSessionConversation(convId, clearInFlight: true);
    _persistBg(convId);
  }

  void recordUserTurn(
      {required String convId,
      required String promptText,
      required String userMsgId,
      required String targetModel,
      List<AttachmentRef> attachments = const <AttachmentRef>[]}) {
    ensureConversation(convId, promptText);
    final serialized = attachments.isEmpty
        ? promptText
        : <String>[
            if (promptText.isNotEmpty) promptText,
            for (final a in attachments)
              '<attachment name="${a.name}" mime_type="${a.mimeType}" hash="${a.hash}" size_bytes="${a.sizeBytes}" />'
          ].join('\n');
    _appendHistory(convId, userMsgId, _roleUser, serialized);
    final traj = _trajectoryFor(convId)
      ..add(TrajectoryNodeBuilder.buildNode(
          id: userMsgId,
          role: Role.user,
          text: promptText,
          model: targetModel,
          attachments: attachments));
    syncSummaryCount(convId, traj.length);
    _markInFlight(convId, userMsgId, _nowSecs());
    _persistBg(convId);
  }

  void recordToolTurn(
      {required String convId,
      required String toolMsgId,
      required String toolOutputText,
      required String targetModel,
      String? assistantMessageId,
      String? toolCallId,
      String? toolName,
      String? argumentsJson,
      bool isError = false,
      Duration? duration}) {
    _appendHistory(convId, toolMsgId, _roleTool, toolOutputText);
    final traj = _trajectoryFor(convId);
    final asstIdx =
        (assistantMessageId != null && toolCallId != null && toolName != null)
            ? traj.indexWhere((m) => m.id.field0 == assistantMessageId)
            : -1;
    if (asstIdx >= 0) {
      final existing = traj[asstIdx];
      traj[asstIdx] =
          WebGpuWorkerStoreCodec.copyNode(existing, content: <ContentPart>[
        ...existing.content,
        ContentPart.toolCall(
            id: ToolCallId(field0: toolCallId!),
            name: toolName!,
            arguments: argumentsJson ?? _emptyJsonObject),
        ContentPart.toolResult(
            id: ToolCallId(field0: toolCallId),
            output: toolOutputText,
            isError: isError)
      ], toolTimings: <ToolCallTiming>[
        ...existing.toolTimings,
        if (duration != null)
          ToolCallTiming(
              id: ToolCallId(field0: toolCallId),
              durationMs: BigInt.from(duration.inMilliseconds))
      ]);
    } else {
      traj.add(TrajectoryNodeBuilder.buildNode(
          id: toolMsgId,
          role: Role.tool,
          text: toolOutputText,
          model: targetModel));
    }
    syncSummaryCount(convId, traj.length);
    _persistBg(convId, includeSession: false);
  }

  void recordAssistantReply(
      {required String convId,
      required String messageId,
      required String targetModel,
      required WebGpuGenerationStreamDecoder decoder,
      String? historyMessageId,
      bool appendToTrajectoryNode = false}) {
    final hist = _historyFor(convId);
    final traj = _trajectoryFor(convId);
    final effectiveHistoryId = historyMessageId ?? messageId;
    final existingIdx = appendToTrajectoryNode
        ? traj.indexWhere((m) => m.id.field0 == messageId)
        : -1;
    if (existingIdx >= 0) {
      final existing = traj[existingIdx];
      final stepText = decoder.assistantReply.toString();
      final stepHistoryText = decoder.buildHistoryContentWithToolCalls();
      final stepReasoning = decoder.reasoningReply.toString();
      if (historyMessageId == null &&
          hist.isNotEmpty &&
          hist.last[_keyRole] == _roleAssistant) {
        final String prevContent = hist.last[_keyContent] ?? '';
        hist.last[_keyContent] = prevContent.isNotEmpty &&
                stepHistoryText.isNotEmpty &&
                !prevContent.endsWith(WebGpuToolCallHistoryCodec.newline) &&
                stepHistoryText.startsWith(
                  WebGpuToolCallHistoryCodec.toolCallOpenTag,
                )
            ? '$prevContent${WebGpuToolCallHistoryCodec.newline}$stepHistoryText'
            : '$prevContent$stepHistoryText';
      } else {
        hist.removeWhere((m) => m[_keyId] == effectiveHistoryId);
        _appendHistory(
          convId,
          effectiveHistoryId,
          _roleAssistant,
          stepHistoryText,
        );
      }
      traj[existingIdx] = WebGpuWorkerStoreCodec.copyNode(existing,
          content: <ContentPart>[
            ...existing.content,
            if (stepReasoning.isNotEmpty) ContentPart.reasoning(stepReasoning),
            if (stepText.isNotEmpty) ContentPart.text(stepText)
          ],
          model: targetModel,
          completionTokenCount:
              (existing.completionTokenCount ?? 0) + decoder.completionTokens,
          stats: decoder.buildTurnStats(),
          executionStatus: TurnExecutionStatus.completed,
          effectiveTokens: existing.effectiveTokens + decoder.completionTokens);
      _finishAssistantRecord(convId, traj.length);
      return;
    }
    hist.removeWhere((m) => m[_keyId] == effectiveHistoryId);
    traj.removeWhere((m) => m.id.field0 == messageId);
    decoder.recordAssistantReply(
        messageId: messageId,
        historyMessageId: effectiveHistoryId,
        targetModel: targetModel,
        history: hist,
        traj: traj);
    _finishAssistantRecord(convId, traj.length);
  }

  void upsertStreamingAssistantPartial(
      {required String convId,
      required String messageId,
      required String targetModel,
      required WebGpuGenerationStreamDecoder decoder}) {
    final replyText = decoder.assistantReply.toString();
    final reasoning = decoder.reasoningReply.toString();
    if (replyText.isEmpty && reasoning.isEmpty) return;
    final nowSecs = _nowSecs();
    final partialNode = TrajectoryMessage(
        id: MessageId(field0: messageId),
        role: Role.assistant,
        content: <ContentPart>[
          if (reasoning.isNotEmpty) ContentPart.reasoning(reasoning),
          if (replyText.isNotEmpty) ContentPart.text(replyText)
        ],
        createdAtSecs: nowSecs,
        model: targetModel,
        completionTokenCount: decoder.completionTokens,
        stats: decoder.buildTurnStats(includeToolCalls: false),
        executionStatus: TurnExecutionStatus.streaming,
        attachments: const <AttachmentRef>[],
        siblingBranches: const <BranchId>[],
        activeSiblingIndex: BigInt.zero,
        effectiveTokens: decoder.completionTokens);
    final traj = _trajectoryFor(convId);
    final idx = traj.indexWhere((m) => m.id.field0 == messageId);
    idx >= 0 ? traj[idx] = partialNode : traj.add(partialNode);
    syncSummaryCount(convId, traj.length);
    _markInFlight(convId, messageId, nowSecs);
    _scheduleStreamingPartialPersist(convId);
  }

  /// Clears the cached in-flight turn marker only if it still matches [turnId].
  bool clearInFlightIfMatching(String convId, String turnId) {
    if (_cachedSessionState?.inFlight?.turnId.field0 != turnId) return false;
    _updateActiveSessionConversation(convId, clearInFlight: true);
    return true;
  }

  void dispose() {
    if (_workerTransport == null && _streamingDebounceTimers.isNotEmpty) {
      _flushDebouncedStreamingPartials();
    }
    _disposed = true;
    for (final timer in _streamingDebounceTimers.values) {
      timer.cancel();
    }
    _streamingDebounceTimers.clear();
  }
}
