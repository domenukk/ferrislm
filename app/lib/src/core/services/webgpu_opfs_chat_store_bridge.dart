import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart' show debugPrint;

import '../../features/chat/data/trajectory_json_codec.dart';
import '../../rust/api/mirror/ids.dart';
import '../../rust/api/mirror/models.dart';
import 'backend_service.dart';
import 'web_worker_transport.dart';
import 'webgpu_worker_store_codec.dart';

/// Wire constants matching `crates/flm-web/src/chat_store.rs` (`OpfsChatStore`).
abstract final class OpfsChatStoreWire {
  static const int schemaVersion = 1;
  static const String keyControlOp = 'control_op';
  static const String keyType = 'type';
  static const String keyRequestId = 'request_id';
  static const String keyRecoverInFlight = 'recover_in_flight';
  static const String keySnapshot = 'snapshot';
  static const String keyConversation = 'conversation';
  static const String keyConversationId = 'conversation_id';
  static const String keySession = 'session';

  static const String opLoadSnapshot = 'load_chat_store_snapshot';
  static const String opSaveSnapshot = 'save_chat_store_snapshot';
  static const String opUpsertConversation = 'upsert_conversation';
  static const String opDeleteConversation = 'delete_conversation';
  static const String respSnapshotReady =
      WebGpuWorkerStoreCodec.respChatStoreSnapshotReady;
  static const String respChatStoreAck =
      WebGpuWorkerStoreCodec.respChatStoreAck;
  static const String respError = 'error';

  static const String statusCompleted = 'completed';
  static const String statusInProgress = 'in_progress';
  static const String statusPaused = 'paused';
  static const String statusInterrupted = 'interrupted';
  static const String statusCancelled = 'cancelled';
  static const String statusFailed = 'failed';
}

/// Bridges [WebGpuWorkerConversationStore] to `flm-web`'s OPFS-backed `OpfsChatStore`
/// (`opfs://chat/conversations_state.json`) so browser conversations and multi-megabyte
/// trajectories never hit the 5 MiB `window.localStorage` quota (`L181.C`).
final class WebGpuOpfsChatStoreBridge {
  static const Duration initialHydrationTimeout = Duration(seconds: 15);
  static const String _defaultBranch = 'main';
  static const String _defaultPreset = 'assistant';

  final WebWorkerRpcTransport _transport;
  final int Function() _nextRequestId;
  final void Function(HydratedBrowserConversationStore snapshot, int requestId)
      _onRemoteSnapshot;
  final void Function() _onLegacyMigrationConfirmed;

  Completer<void>? _initialLoadCompleter;
  int? _initialLoadRequestId;
  int? _migrationSaveRequestId;
  int _latestMutationRequestId = 0;

  WebGpuOpfsChatStoreBridge({
    required WebWorkerRpcTransport transport,
    required int Function() nextRequestId,
    required void Function(
      HydratedBrowserConversationStore snapshot,
      int requestId,
    ) onRemoteSnapshot,
    required void Function() onLegacyMigrationConfirmed,
  })  : _transport = transport,
        _nextRequestId = nextRequestId,
        _onRemoteSnapshot = onRemoteSnapshot,
        _onLegacyMigrationConfirmed = onLegacyMigrationConfirmed;

  /// Requests the persisted `OpfsChatStore` snapshot from the worker, transitioning
  /// any lingering `in_progress` nodes from a prior browser tab reload to `interrupted`.
  void requestInitialLoad() {
    if (_initialLoadCompleter != null) return;
    final Completer<void> completer = Completer<void>();
    _initialLoadCompleter = completer;
    final int reqId = _nextRequestId();
    _initialLoadRequestId = reqId;
    unawaited(
      _sendControlPayload(<String, Object?>{
        OpfsChatStoreWire.keyControlOp: OpfsChatStoreWire.opLoadSnapshot,
        OpfsChatStoreWire.keyRequestId: reqId,
        OpfsChatStoreWire.keyRecoverInFlight: true,
      }).then<void>(
        (_) {},
        onError: (Object err, StackTrace st) {
          debugPrint(
            '[WebGpuOpfsChatStoreBridge] Initial load dispatch failed: $err\n$st',
          );
          _completeInitialLoad();
        },
      ),
    );
  }

  /// Waits briefly for the in-flight initial OPFS snapshot load if one is pending.
  Future<void> awaitInitialHydration() async {
    final Completer<void>? pending = _initialLoadCompleter;
    if (pending == null || pending.isCompleted) return;
    try {
      await pending.future.timeout(initialHydrationTimeout);
    } on TimeoutException {
      _completeInitialLoad();
    }
  }

  /// Handles incoming worker JSON responses; returns `true` when consumed.
  bool handleWorkerEvent(Map<String, dynamic> msg) {
    final String? type = msg[OpfsChatStoreWire.keyType] as String?;
    final int reqId =
        (msg[OpfsChatStoreWire.keyRequestId] as num?)?.toInt() ?? 0;
    if (type == OpfsChatStoreWire.respError &&
        reqId > 0 &&
        reqId == _initialLoadRequestId) {
      _completeInitialLoad();
      return false;
    }
    if (type != OpfsChatStoreWire.respSnapshotReady &&
        type != OpfsChatStoreWire.respChatStoreAck) {
      return false;
    }
    if (_migrationSaveRequestId != null && reqId == _migrationSaveRequestId) {
      _migrationSaveRequestId = null;
      _onLegacyMigrationConfirmed();
    }
    if (type == OpfsChatStoreWire.respSnapshotReady &&
        _initialLoadRequestId != null &&
        reqId == _initialLoadRequestId) {
      final Object? rawSnapshot = msg[OpfsChatStoreWire.keySnapshot];
      if (rawSnapshot is Map<String, dynamic> &&
          _latestMutationRequestId == 0) {
        final HydratedBrowserConversationStore decoded =
            decodeSnapshot(rawSnapshot);
        _onRemoteSnapshot(decoded, reqId);
      }
      _completeInitialLoad();
    }
    return true;
  }

  /// Atomically persists the full snapshot to `opfs://chat/conversations_state.json`.
  void saveSnapshot({
    required List<ConversationSummary> conversations,
    required Map<String, List<MessageNodeDto>> trajectories,
    required SessionState? sessionState,
    String? selectedModelId,
    bool isLegacyMigration = false,
  }) {
    final int reqId = _nextRequestId();
    if (isLegacyMigration) {
      _migrationSaveRequestId = reqId;
    } else {
      _latestMutationRequestId = reqId;
    }
    final Map<String, Object?> snapshot = encodeSnapshot(
      conversations: conversations,
      trajectories: trajectories,
      sessionState: sessionState,
      selectedModelId: selectedModelId,
    );
    unawaited(
      _sendControlPayload(<String, Object?>{
        OpfsChatStoreWire.keyControlOp: OpfsChatStoreWire.opSaveSnapshot,
        OpfsChatStoreWire.keyRequestId: reqId,
        OpfsChatStoreWire.keySnapshot: snapshot,
      }),
    );
  }

  /// Upserts a single conversation record and optional session state in `OpfsChatStore`.
  void upsertConversation({
    required ConversationSummary summary,
    required List<MessageNodeDto> nodes,
    required SessionState? sessionState,
    String? selectedModelId,
  }) {
    final int reqId = _nextRequestId();
    _latestMutationRequestId = reqId;
    unawaited(
      _sendControlPayload(<String, Object?>{
        OpfsChatStoreWire.keyControlOp: OpfsChatStoreWire.opUpsertConversation,
        OpfsChatStoreWire.keyRequestId: reqId,
        OpfsChatStoreWire.keyConversation: encodeConversation(summary, nodes),
        OpfsChatStoreWire.keySession:
            encodeSession(sessionState, selectedModelId: selectedModelId),
      }),
    );
  }

  /// Deletes a single conversation from `OpfsChatStore` by ID.
  void deleteConversation(String conversationId) {
    final int reqId = _nextRequestId();
    _latestMutationRequestId = reqId;
    unawaited(
      _sendControlPayload(<String, Object?>{
        OpfsChatStoreWire.keyControlOp: OpfsChatStoreWire.opDeleteConversation,
        OpfsChatStoreWire.keyRequestId: reqId,
        OpfsChatStoreWire.keyConversationId: conversationId,
      }),
    );
  }

  Future<void> _sendControlPayload(Map<String, Object?> payload) async {
    try {
      await _transport.sendRequestJson(payload);
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[WebGpuOpfsChatStoreBridge] Worker control RPC failed (${payload[OpfsChatStoreWire.keyControlOp]}): $err\n$stackTrace',
      );
    }
  }

  void _completeInitialLoad() {
    final Completer<void>? pending = _initialLoadCompleter;
    if (pending != null && !pending.isCompleted) {
      pending.complete();
    }
  }

  /// Encodes conversations, trajectories, and session into a `WebChatStoreSnapshot` JSON map.
  static Map<String, Object?> encodeSnapshot({
    required List<ConversationSummary> conversations,
    required Map<String, List<MessageNodeDto>> trajectories,
    required SessionState? sessionState,
    String? selectedModelId,
  }) {
    final Map<String, Object?> convMap = <String, Object?>{};
    for (final ConversationSummary summary in conversations) {
      final String id = summary.id.field0;
      final List<MessageNodeDto> nodes =
          trajectories[id] ?? const <MessageNodeDto>[];
      convMap[id] = encodeConversation(summary, nodes);
    }
    return <String, Object?>{
      'schema_version': OpfsChatStoreWire.schemaVersion,
      'session': encodeSession(sessionState, selectedModelId: selectedModelId),
      'conversations': convMap,
    };
  }

  /// Encodes [SessionState] into a `WebPersistedSessionState` map.
  static Map<String, Object?> encodeSession(
    SessionState? sessionState, {
    String? selectedModelId,
  }) {
    return <String, Object?>{
      if (sessionState?.activeConversationId != null)
        'active_conversation_id': sessionState!.activeConversationId!.field0,
      if (selectedModelId != null && selectedModelId.trim().isNotEmpty)
        'selected_model_id': selectedModelId.trim()
      else if (sessionState?.modelOverride != null &&
          sessionState!.modelOverride!.trim().isNotEmpty)
        'selected_model_id': sessionState.modelOverride!.trim(),
      'is_right_inspector_open': false,
      if (sessionState != null)
        'metadata_json': jsonEncode(
          TrajectoryJsonCodec.encodeSessionState(sessionState),
        ),
    };
  }

  /// Encodes a single conversation and its [MessageNodeDto] list into `WebPersistedConversation`.
  static Map<String, Object?> encodeConversation(
    ConversationSummary summary,
    List<MessageNodeDto> nodes,
  ) {
    final List<Map<String, Object?>> wireNodes = <Map<String, Object?>>[];
    String? prevNodeId;
    for (final MessageNodeDto node in nodes) {
      wireNodes.add(_encodeNode(node, parentId: prevNodeId));
      prevNodeId = node.id.field0;
    }
    return <String, Object?>{
      'id': summary.id.field0,
      'title': summary.title,
      'created_at_ms': summary.createdAt.toInt() * 1000,
      'updated_at_ms': summary.updatedAt.toInt() * 1000,
      'is_pinned': false,
      'is_archived': false,
      'unread_count': 0,
      if (prevNodeId != null) 'active_leaf_id': prevNodeId,
      'is_turn_paused': false,
      'nodes': wireNodes,
      'queued_turns': const <Object?>[],
      'active_branch': summary.activeBranch.field0,
      'preset': summary.preset.field0,
    };
  }

  static Map<String, Object?> _encodeNode(
    MessageNodeDto node, {
    required String? parentId,
  }) {
    final StringBuffer textBuf = StringBuffer();
    final StringBuffer reasoningBuf = StringBuffer();
    final List<Map<String, Object?>> toolCalls = <Map<String, Object?>>[];
    final List<Map<String, Object?>> toolResults = <Map<String, Object?>>[];
    for (final ContentPart part in node.content) {
      switch (part) {
        case ContentPart_Text(:final String field0):
          textBuf.write(field0);
        case ContentPart_Reasoning(:final String field0):
          reasoningBuf.write(field0);
        case ContentPart_ToolCall(
            :final ToolCallId id,
            :final String name,
            :final String arguments,
          ):
          toolCalls.add(<String, Object?>{
            'id': id.field0,
            'name': name,
            'arguments_json': arguments,
          });
        case ContentPart_ToolResult(
            :final ToolCallId id,
            :final String output,
            :final bool isError,
          ):
          toolResults.add(<String, Object?>{
            'call_id': id.field0,
            'output': output,
            'is_error': isError,
          });
      }
    }
    final String statusWire = switch (node.executionStatus) {
      TurnExecutionStatus.streaming => OpfsChatStoreWire.statusInProgress,
      TurnExecutionStatus.completed ||
      null =>
        OpfsChatStoreWire.statusCompleted,
      TurnExecutionStatus.stoppedByUser => OpfsChatStoreWire.statusCancelled,
      TurnExecutionStatus.interrupted => OpfsChatStoreWire.statusInterrupted,
      TurnExecutionStatus.failed => OpfsChatStoreWire.statusFailed,
    };
    final int createdMs = (node.createdAtSecs?.toInt() ?? 0) * 1000;
    return <String, Object?>{
      'id': node.id.field0,
      if (parentId != null) 'parent_id': parentId,
      'role':
          RoleWire.values.firstWhere((RoleWire r) => r.role == node.role).wire,
      'content': textBuf.toString(),
      if (reasoningBuf.isNotEmpty) 'reasoning_trace': reasoningBuf.toString(),
      if (toolCalls.isNotEmpty) 'tool_calls': toolCalls,
      if (toolResults.isNotEmpty) 'tool_results': toolResults,
      'status': statusWire,
      'created_at_ms': createdMs >= 0 ? createdMs : 0,
      if (node.model != null) 'model_id': node.model,
      'metadata_json': jsonEncode(WebGpuWorkerStoreCodec.encodeMessage(node)),
    };
  }

  /// Decodes a `WebChatStoreSnapshot` JSON map into [HydratedBrowserConversationStore].
  static HydratedBrowserConversationStore decodeSnapshot(
    Map<String, dynamic> rawSnapshot,
  ) {
    final List<ConversationSummary> convs = <ConversationSummary>[];
    final Map<String, List<MessageNodeDto>> trajs =
        <String, List<MessageNodeDto>>{};
    final Object? rawConvs = rawSnapshot['conversations'];
    if (rawConvs is Map) {
      rawConvs.forEach((Object? key, Object? value) {
        if (key is! String || value is! Map) return;
        final String id = (value['id'] as String?) ?? key;
        if (id.isEmpty) return;
        final List<MessageNodeDto> nodes = _decodeNodeList(id, value['nodes']);
        final int createdMs = (value['created_at_ms'] as num?)?.toInt() ?? 0;
        final int updatedMs =
            (value['updated_at_ms'] as num?)?.toInt() ?? createdMs;
        convs.add(
          ConversationSummary(
            id: ConversationId(field0: id),
            title: (value['title'] as String?) ?? id,
            createdAt: BigInt.from(createdMs ~/ 1000),
            updatedAt: BigInt.from(updatedMs ~/ 1000),
            messageCount: BigInt.from(nodes.length),
            activeBranch: BranchId(
              field0: (value['active_branch'] as String?) ?? _defaultBranch,
            ),
            preset: PresetId(
              field0: (value['preset'] as String?) ?? _defaultPreset,
            ),
          ),
        );
        trajs[id] = nodes;
      });
    }
    convs.sort((a, b) => b.updatedAt.compareTo(a.updatedAt));

    SessionState? sessionState;
    final Object? rawSession = rawSnapshot['session'];
    if (rawSession is Map) {
      final String? metaJson = rawSession['metadata_json'] as String?;
      if (metaJson != null && metaJson.isNotEmpty) {
        try {
          sessionState = TrajectoryJsonCodec.decodeSessionState(
            jsonDecode(metaJson),
            path: 'opfs.session',
          );
        } on Object catch (err, st) {
          debugPrint(
            '[WebGpuOpfsChatStoreBridge] Malformed session metadata_json: $err\n$st',
          );
        }
      }
      final String? activeId = rawSession['active_conversation_id'] as String?;
      if (sessionState == null && activeId != null && activeId.isNotEmpty) {
        sessionState = SessionState(
          activeConversationId: ConversationId(field0: activeId),
          composerDraft: '',
          backlog: const <String>[],
          modelOverride: rawSession['selected_model_id'] as String?,
        );
      }
    }
    return HydratedBrowserConversationStore(
      conversations: convs,
      trajectories: trajs,
      sessionState: sessionState,
    );
  }

  static List<MessageNodeDto> _decodeNodeList(String convId, Object? rawNodes) {
    if (rawNodes is! List) return <MessageNodeDto>[];
    final List<MessageNodeDto> out = <MessageNodeDto>[];
    for (int i = 0; i < rawNodes.length; i++) {
      final Object? item = rawNodes[i];
      if (item is! Map) continue;
      final TurnExecutionStatus? wireStatus = _decodeNodeStatus(item['status']);
      final String? metaJson = item['metadata_json'] as String?;
      if (metaJson != null && metaJson.isNotEmpty) {
        try {
          final Map<String, dynamic> metaMap =
              jsonDecode(metaJson) as Map<String, dynamic>;
          if (wireStatus == TurnExecutionStatus.interrupted) {
            metaMap['execution_status'] =
                TurnExecutionStatusWire.interrupted.wire;
          }
          out.add(
            TrajectoryJsonCodec.decodeMessage(
              metaMap,
              path: 'opfs.$convId[$i]',
            ),
          );
          continue;
        } on Object catch (err, st) {
          debugPrint(
            '[WebGpuOpfsChatStoreBridge] Falling back to core fields for $convId[$i]: $err\n$st',
          );
        }
      }
      final String id = (item['id'] as String?) ?? 'msg_$i';
      final String roleStr = (item['role'] as String?) ?? 'assistant';
      final Role role = RoleWire.values
              .where((RoleWire w) => w.wire == roleStr)
              .firstOrNull
              ?.role ??
          Role.assistant;
      final List<ContentPart> parts = <ContentPart>[];
      final String? reasoning = item['reasoning_trace'] as String?;
      if (reasoning != null && reasoning.isNotEmpty) {
        parts.add(ContentPart.reasoning(reasoning));
      }
      final String content = (item['content'] as String?) ?? '';
      if (content.isNotEmpty || parts.isEmpty) {
        parts.add(ContentPart.text(content));
      }
      final Object? rawCalls = item['tool_calls'];
      if (rawCalls is List) {
        for (final Object? c in rawCalls) {
          if (c is Map) {
            parts.add(
              ContentPart.toolCall(
                id: ToolCallId(field0: (c['id'] as String?) ?? ''),
                name: (c['name'] as String?) ?? '',
                arguments: (c['arguments_json'] as String?) ?? '{}',
              ),
            );
          }
        }
      }
      final Object? rawResults = item['tool_results'];
      if (rawResults is List) {
        for (final Object? r in rawResults) {
          if (r is Map) {
            parts.add(
              ContentPart.toolResult(
                id: ToolCallId(field0: (r['call_id'] as String?) ?? ''),
                output: (r['output'] as String?) ?? '',
                isError: r['is_error'] == true,
              ),
            );
          }
        }
      }
      final int createdMs = (item['created_at_ms'] as num?)?.toInt() ?? 0;
      out.add(
        MessageNodeDto(
          id: MessageId(field0: id),
          role: role,
          content: parts,
          createdAtSecs: createdMs > 0 ? BigInt.from(createdMs ~/ 1000) : null,
          model: item['model_id'] as String?,
          executionStatus: wireStatus,
          attachments: const <AttachmentRef>[],
          siblingBranches: const <BranchId>[],
          activeSiblingIndex: BigInt.zero,
          effectiveTokens: 0,
          toolTimings: const <ToolCallTiming>[],
        ),
      );
    }
    return out;
  }

  static TurnExecutionStatus? _decodeNodeStatus(Object? rawStatus) =>
      switch (rawStatus) {
        OpfsChatStoreWire.statusInProgress => TurnExecutionStatus.streaming,
        OpfsChatStoreWire.statusCancelled => TurnExecutionStatus.stoppedByUser,
        OpfsChatStoreWire.statusPaused ||
        OpfsChatStoreWire.statusInterrupted =>
          TurnExecutionStatus.interrupted,
        OpfsChatStoreWire.statusFailed => TurnExecutionStatus.failed,
        OpfsChatStoreWire.statusCompleted => TurnExecutionStatus.completed,
        _ => null,
      };
}
