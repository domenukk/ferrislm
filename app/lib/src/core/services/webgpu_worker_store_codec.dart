import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart' show debugPrint;
import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated.dart'
    show PlatformInt64Util;

import '../../features/chat/data/trajectory_json_codec.dart';
import '../../features/settings/data/browser_config_storage.dart';
import '../../rust/api/mirror/ids.dart';
import '../../rust/api/mirror/models.dart';
import 'backend_service.dart';
import 'web_worker_transport.dart';
import 'webgpu_tool_call_history_codec.dart';
import 'webgpu_worker_providers.dart' show WebGpuWorkerException;
import 'workspace_service_models.dart' show kLegacyWebGpuWorkspaceStorageKey;

export 'webgpu_tool_call_history_codec.dart';

/// Hydrated browser conversation, trajectory, queued turns, and session snapshot (`L107.C.1`, `L181.C`).
final class HydratedBrowserConversationStore {
  final List<ConversationSummary> conversations;
  final Map<String, List<MessageNodeDto>> trajectories;
  final SessionState? sessionState;
  final Map<String, List<QueuedMessageItem>> queuedTurns;

  const HydratedBrowserConversationStore({
    required this.conversations,
    required this.trajectories,
    required this.sessionState,
    this.queuedTurns = const <String, List<QueuedMessageItem>>{},
  });
}

/// Typed wire codec for browser conversation stores:
/// - Production Web: [`OpfsChatStore`] (`opfs://chat/conversations_state.json`) via `chat_store_*` Worker RPCs (`L181.C`).
/// - One-time legacy migration & test mocks: `BrowserConfigStorage` (`window.localStorage`).
abstract final class WebGpuWorkerStoreCodec {
  static const String webGpuStoreStorageKey =
      'flm_webgpu_conversation_store_v1';
  static const String mockStoreStorageKey = 'flm_mock_conversation_store_v1';
  static const String webGpuWorkspaceStorageKey =
      kLegacyWebGpuWorkspaceStorageKey;

  /// Schema version matching `WEB_CHAT_STORE_SCHEMA_VERSION` in `crates/flm-web/src/chat_store/types.rs`.
  static const int opfsChatStoreSchemaVersion = 1;

  /// Worker RPC request type tags matching `crates/flm-web/src/rpc.rs`.
  static const String rpcChatStoreLoad = 'chat_store_load';
  static const String rpcChatStoreSave = 'chat_store_save';
  static const String rpcChatStoreUpsert = 'chat_store_upsert';
  static const String rpcChatStoreDelete = 'chat_store_delete';
  static const String rpcChatStoreList = 'chat_store_list';
  static const String rpcChatStoreGet = 'chat_store_get';
  static const String rpcChatStorePutSession = 'chat_store_put_session';

  /// Worker RPC response type tags matching `WebControlResponse` in `crates/flm-web/src/chat_store/types.rs`.
  static const String respChatStoreSnapshotReady = 'chat_store_snapshot_ready';
  static const String respChatStoreAck = 'chat_store_ack';
  static const String respChatStoreConversationsList =
      'chat_store_conversations_list';
  static const String respChatStoreConversationReady =
      'chat_store_conversation_ready';
  static const String respChatStoreQueuedTurnReady =
      'chat_store_queued_turn_ready';
  static const String respHubModelsList = 'hub_models_list';
  static const String respError = 'error';

  /// Response types accepted by mutating `chat_store_*` RPCs (`chat_store_ack`
  /// from current workers and `chat_store_snapshot_ready` for legacy mocks).
  static const Set<String> chatStoreResponseTypes = <String>{
    respChatStoreAck,
    respChatStoreSnapshotReady,
  };

  /// Wire envelope field names shared with `crates/flm-web/src/rpc.rs`.
  static const String wireKeyType = 'type';
  static const String wireKeyRequestId = 'request_id';
  static const String wireKeyRecoverInFlight = 'recover_in_flight';
  static const String wireKeySnapshot = 'snapshot';
  static const String wireKeyConversation = 'conversation';
  static const String wireKeyConversations = 'conversations';
  static const String wireKeyConversationId = 'conversation_id';
  static const String wireKeySession = 'session';
  static const String wireKeyError = 'error';
  static const String wireKeyQueuedTurns = 'queued_turns';
  static const String wireKeyQueuedTurnId = 'id';
  static const String wireKeyQueuedTurnText = 'text';
  static const String wireKeyQueuedTurnAtMs = 'queued_at_ms';

  /// Non-engine control response tags routed outside generated `WorkerResponseMessage`.
  static const Set<String> controlOverlayResponseTypes = <String>{
    respChatStoreSnapshotReady,
    respChatStoreAck,
    respChatStoreConversationsList,
    respChatStoreConversationReady,
    respChatStoreQueuedTurnReady,
    respHubModelsList,
  };

  /// Returns `true` when [msg] is a typed `WebControlResponse` overlay payload.
  static bool isControlOverlayMessage(Map<String, Object?> msg) {
    final Object? rawType = msg[wireKeyType];
    return rawType is String &&
        controlOverlayResponseTypes.contains(rawType.trim());
  }

  static Map<String, Object?> buildLoadRequest({
    required int requestId,
    required bool recoverInFlight,
  }) =>
      <String, Object?>{
        wireKeyType: rpcChatStoreLoad,
        wireKeyRequestId: requestId,
        wireKeyRecoverInFlight: recoverInFlight,
      };

  static Map<String, Object?> buildSaveRequest({
    required int requestId,
    required List<ConversationSummary> conversations,
    required Map<String, List<MessageNodeDto>> trajectories,
    required SessionState? sessionState,
  }) =>
      <String, Object?>{
        wireKeyType: rpcChatStoreSave,
        wireKeyRequestId: requestId,
        wireKeySnapshot: encodeOpfsSnapshot(
          conversations: conversations,
          trajectories: trajectories,
          sessionState: sessionState,
        ),
      };

  static Map<String, Object?> buildUpsertRequest({
    required int requestId,
    required ConversationSummary summary,
    required List<MessageNodeDto> nodes,
    SessionState? sessionState,
  }) =>
      <String, Object?>{
        wireKeyType: rpcChatStoreUpsert,
        wireKeyRequestId: requestId,
        wireKeyConversation: encodeOpfsConversation(
          summary: summary,
          nodes: nodes,
        ),
        if (sessionState != null)
          wireKeySession: encodeOpfsSessionState(sessionState),
      };

  static Map<String, Object?> buildDeleteRequest({
    required int requestId,
    required String conversationId,
  }) =>
      <String, Object?>{
        wireKeyType: rpcChatStoreDelete,
        wireKeyRequestId: requestId,
        wireKeyConversationId: conversationId,
      };

  static Map<String, Object?> buildListRequest({required int requestId}) =>
      <String, Object?>{
        wireKeyType: rpcChatStoreList,
        wireKeyRequestId: requestId,
      };

  static Map<String, Object?> buildGetRequest({
    required int requestId,
    required String conversationId,
  }) =>
      <String, Object?>{
        wireKeyType: rpcChatStoreGet,
        wireKeyRequestId: requestId,
        wireKeyConversationId: conversationId,
      };

  static Map<String, Object?> buildPutSessionRequest({
    required int requestId,
    required SessionState? sessionState,
  }) =>
      <String, Object?>{
        wireKeyType: rpcChatStorePutSession,
        wireKeyRequestId: requestId,
        wireKeySession: encodeOpfsSessionState(sessionState),
      };

  /// Sends a correlated `chat_store_*` RPC on [transport] and awaits a reply
  /// matching [requestId] and [expectedTypes], mapping worker error envelopes
  /// to [WebGpuWorkerException].
  static Future<Map<String, dynamic>> sendChatStoreRpc({
    required WebWorkerRpcTransport transport,
    required Map<String, Object?> payload,
    required int requestId,
    required Set<String> expectedTypes,
    required Duration timeout,
  }) async {
    final Completer<Map<String, dynamic>> completer =
        Completer<Map<String, dynamic>>();
    final StreamSubscription<Map<String, dynamic>> sub =
        transport.responses.listen(
      (Map<String, dynamic> msg) {
        if (completer.isCompleted) return;
        final Object? rawReqId = msg[wireKeyRequestId];
        if ((rawReqId is num ? rawReqId.toInt() : null) != requestId) return;
        final Object? rawType = msg[wireKeyType];
        if (rawType == respError) {
          final String errMsg =
              (msg[wireKeyError] as String?) ?? 'OpfsChatStore RPC error';
          completer.completeError(
            WebGpuWorkerException(requestId: requestId, error: errMsg),
          );
          return;
        }
        if (rawType is String && expectedTypes.contains(rawType)) {
          completer.complete(msg);
        }
      },
      onError: (Object err, StackTrace st) {
        if (!completer.isCompleted) completer.completeError(err, st);
      },
      onDone: () {
        if (!completer.isCompleted) {
          completer.completeError(
            WebGpuWorkerException(
              requestId: requestId,
              error: 'OpfsChatStore transport closed before reply',
            ),
          );
        }
      },
    );
    try {
      await transport.sendRequestJson(Map<String, dynamic>.from(payload));
      return await completer.future.timeout(
        timeout,
        onTimeout: () => throw TimeoutException(
          'OpfsChatStore RPC ${payload[wireKeyType]} (id=$requestId) timed out',
          timeout,
        ),
      );
    } finally {
      await sub.cancel();
    }
  }

  static int _nonNegativeInt(int value) => value < 0 ? 0 : value;
  static double _finiteNonNegativeDouble(double value) =>
      value.isFinite && value >= 0 ? value : 0.0;

  /// Shallow-copies [node] with optional field overrides.
  static TrajectoryMessage copyNode(
    MessageNodeDto node, {
    List<ContentPart>? content,
    String? model,
    int? completionTokenCount,
    TurnStats? stats,
    TurnExecutionStatus? executionStatus,
    int? effectiveTokens,
    List<ToolCallTiming>? toolTimings,
  }) =>
      TrajectoryMessage(
        id: node.id,
        role: node.role,
        content: content ?? List<ContentPart>.of(node.content),
        createdAtSecs: node.createdAtSecs,
        model: model ?? node.model,
        completionTokenCount: completionTokenCount ?? node.completionTokenCount,
        stats: stats ?? node.stats,
        executionStatus: executionStatus ?? node.executionStatus,
        attachments: List<AttachmentRef>.of(node.attachments),
        siblingBranches: List<BranchId>.of(node.siblingBranches),
        activeSiblingIndex: node.activeSiblingIndex,
        effectiveTokens: effectiveTokens ?? node.effectiveTokens,
        toolTimings: toolTimings ?? List<ToolCallTiming>.of(node.toolTimings),
      );

  /// Extracts serialized prompt history text for [node], preserving every tool call
  /// across multi-tool / multi-step assistant turns without duplicating verbatim text calls.
  static String extractHistoryTextFromNode(MessageNodeDto node) =>
      WebGpuToolCallHistoryCodec.extractHistoryTextFromNode(node);

  /// Builds worker prompt history records from trajectory [nodes].
  static List<Map<String, String>> buildPromptHistory(
    List<MessageNodeDto> nodes,
  ) {
    final List<Map<String, String>> built = <Map<String, String>>[];
    for (final MessageNodeDto node in nodes) {
      built.add(<String, String>{
        _keyId: node.id.field0,
        _keyRole: switch (node.role) {
          Role.system => 'system',
          Role.user => 'user',
          Role.assistant => 'assistant',
          Role.tool => 'tool',
        },
        _keyContent: extractHistoryTextFromNode(node),
      });
      if (node.role == Role.assistant) {
        int toolIdx = 0;
        for (final ContentPart part in node.content) {
          if (part case ContentPart_ToolResult(:final id, :final output)) {
            toolIdx++;
            built.add(<String, String>{
              _keyId: '${node.id.field0}_tool_${id.field0}_$toolIdx',
              _keyRole: 'tool',
              _keyContent: output.contains('<tool_response')
                  ? output
                  : '<tool_response id="${id.field0}">\n$output\n</tool_response>',
            });
          }
        }
      }
    }
    return built;
  }

  /// Estimates cumulative prefix tokens from trajectory stats or character count.
  static int estimatePrefixTokens(
    List<MessageNodeDto>? trajectory,
    List<Map<String, String>>? history,
  ) {
    if (trajectory != null && trajectory.isNotEmpty) {
      int total = 0;
      for (final MessageNodeDto node in trajectory) {
        final TurnStats? st = node.stats;
        if (st != null && (st.promptTokens > 0 || st.tokensGenerated > 0)) {
          total += st.tokensGenerated;
          if (st.promptTokens > total) {
            total = st.promptTokens + st.tokensGenerated;
          }
        } else {
          total += (extractHistoryTextFromNode(node).length +
                  _charsPerEstimatedToken -
                  1) ~/
              _charsPerEstimatedToken;
        }
      }
      if (total > 0) return total;
    }
    if (history == null || history.isEmpty) return 0;
    int chars = 0;
    for (final Map<String, String> msg in history) {
      chars += (msg[_keyContent] ?? '').length;
    }
    return (chars + _charsPerEstimatedToken - 1) ~/ _charsPerEstimatedToken;
  }

  static const int _msPerSecond = 1000;
  static const int _charsPerEstimatedToken = 4;
  static const String _keyId = 'id';
  static const String _keyRole = 'role';
  static const String _keyContent = 'content';
  static const String _defaultBranch = 'main';
  static const String _defaultPreset = 'assistant';

  static const String _statusCompleted = 'completed';
  static const String _statusInProgress = 'in_progress';
  static const String _statusPaused = 'paused';
  static const String _statusInterrupted = 'interrupted';
  static const String _statusCancelled = 'cancelled';
  static const String _statusFailed = 'failed';

  // ── OpfsChatStore (`WebChatStoreSnapshot`) typed RPC codec (`L181.C`) ─────

  static Map<String, Object?> encodeOpfsSnapshot({
    required List<ConversationSummary> conversations,
    required Map<String, List<MessageNodeDto>> trajectories,
    required SessionState? sessionState,
  }) =>
      <String, Object?>{
        'schema_version': opfsChatStoreSchemaVersion,
        'session': encodeOpfsSessionState(sessionState),
        'conversations': <String, Object?>{
          for (final ConversationSummary summary in conversations)
            summary.id.field0: encodeOpfsConversation(
              summary: summary,
              nodes:
                  trajectories[summary.id.field0] ?? const <MessageNodeDto>[],
            ),
        },
      };

  static Map<String, Object?> encodeOpfsConversation({
    required ConversationSummary summary,
    required List<MessageNodeDto> nodes,
  }) {
    final int createdMs = summary.createdAt.toInt() * _msPerSecond;
    final int updatedMs = summary.updatedAt.toInt() * _msPerSecond;
    final List<Map<String, Object?>> encodedNodes = <Map<String, Object?>>[];
    String? prevId;
    for (final MessageNodeDto node in nodes) {
      encodedNodes.add(encodeOpfsNode(node, parentId: prevId));
      prevId = node.id.field0;
    }
    return <String, Object?>{
      'id': summary.id.field0,
      'title': summary.title,
      'created_at_ms': createdMs < 0 ? 0 : createdMs,
      'updated_at_ms': updatedMs < 0 ? 0 : updatedMs,
      'active_branch': summary.activeBranch.field0,
      'preset': summary.preset.field0,
      if (prevId != null) 'active_leaf_id': prevId,
      'nodes': encodedNodes,
    };
  }

  static Map<String, Object?> encodeOpfsNode(
    MessageNodeDto node, {
    String? parentId,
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
    final int createdMs = (node.createdAtSecs?.toInt() ?? 0) * _msPerSecond;
    final TurnStats? stats = node.stats;
    final String roleStr = switch (node.role) {
      Role.system => 'system',
      Role.user => 'user',
      Role.assistant => 'assistant',
      Role.tool => 'tool',
    };
    final String statusStr = switch (node.executionStatus) {
      null || TurnExecutionStatus.completed => _statusCompleted,
      TurnExecutionStatus.streaming => _statusInProgress,
      TurnExecutionStatus.stoppedByUser => _statusCancelled,
      TurnExecutionStatus.failed => _statusFailed,
      TurnExecutionStatus.interrupted => _statusInterrupted,
    };
    return <String, Object?>{
      'id': node.id.field0,
      if (parentId != null) 'parent_id': parentId,
      'role': roleStr,
      'content': textBuf.toString(),
      if (reasoningBuf.isNotEmpty) 'reasoning_trace': reasoningBuf.toString(),
      if (toolCalls.isNotEmpty) 'tool_calls': toolCalls,
      if (toolResults.isNotEmpty) 'tool_results': toolResults,
      'status': statusStr,
      'created_at_ms': _nonNegativeInt(createdMs),
      if (node.model != null) 'model_id': node.model,
      if (node.completionTokenCount != null)
        'completion_token_count': _nonNegativeInt(node.completionTokenCount!),
      if (node.effectiveTokens > 0) 'effective_tokens': node.effectiveTokens,
      if (stats != null)
        'stats': <String, Object?>{
          'ttft_ms': _finiteNonNegativeDouble(stats.ttftMs),
          'decode_tok_s': _finiteNonNegativeDouble(stats.decodeTokS),
          'total_duration_ms': _finiteNonNegativeDouble(stats.totalDurationMs),
          'tool_call_count': _nonNegativeInt(stats.toolCallCount),
          'tokens_generated': _nonNegativeInt(stats.tokensGenerated),
          'prompt_tokens': _nonNegativeInt(stats.promptTokens),
        },
      if (node.attachments.isNotEmpty)
        'attachments': <Map<String, Object?>>[
          for (final AttachmentRef att in node.attachments)
            <String, Object?>{
              'hash': att.hash,
              'name': att.name,
              'mime_type': att.mimeType,
              'size_bytes': _nonNegativeInt(att.sizeBytes.toInt()),
            },
        ],
      if (node.siblingBranches.isNotEmpty)
        'sibling_branches': <String>[
          for (final BranchId br in node.siblingBranches) br.field0,
        ],
      if (node.activeSiblingIndex > BigInt.zero)
        'active_sibling_index':
            _nonNegativeInt(node.activeSiblingIndex.toInt()),
      if (node.toolTimings.isNotEmpty)
        'tool_timings': <Map<String, Object?>>[
          for (final ToolCallTiming t in node.toolTimings)
            <String, Object?>{
              'id': t.id.field0,
              'duration_ms': _nonNegativeInt(t.durationMs.toInt()),
            },
        ],
    };
  }

  static Map<String, Object?> encodeOpfsSessionState(SessionState? state) {
    if (state == null) {
      return const <String, Object?>{};
    }
    final InFlightTurnRef? inFlight = state.inFlight;
    return <String, Object?>{
      if (state.activeConversationId != null)
        'active_conversation_id': state.activeConversationId!.field0,
      if (state.modelOverride != null) 'selected_model_id': state.modelOverride,
      if (state.scrollAnchor != null) 'scroll_anchor': state.scrollAnchor,
      if (state.composerDraft.isNotEmpty) 'composer_draft': state.composerDraft,
      if (state.backlog.isNotEmpty) 'backlog': state.backlog,
      if (state.sessionModeOverride != null)
        'session_mode_override': SessionExecutionModeWire.values
            .firstWhere((SessionExecutionModeWire v) =>
                v.mode == state.sessionModeOverride)
            .wire,
      if (state.workbenchLayout != null)
        'workbench_layout': state.workbenchLayout,
      if (inFlight != null)
        'in_flight': <String, Object?>{
          'conv_id': inFlight.convId.field0,
          'turn_id': inFlight.turnId.field0,
          'started_at_secs': _nonNegativeInt(inFlight.startedAtSecs.toInt()),
        },
    };
  }

  static HydratedBrowserConversationStore decodeOpfsSnapshot(
    Object? raw, {
    void Function(String warning)? onMalformedEntry,
  }) {
    if (raw is! Map) {
      throw FormatException(
        'Expected WebChatStoreSnapshot object, got ${raw.runtimeType}',
      );
    }
    final List<(int, ConversationSummary)> ordered =
        <(int, ConversationSummary)>[];
    final Map<String, List<MessageNodeDto>> trajectories =
        <String, List<MessageNodeDto>>{};
    final Map<String, List<QueuedMessageItem>> queuedTurns =
        <String, List<QueuedMessageItem>>{};
    final Object? rawConvs = raw[wireKeyConversations];
    if (rawConvs is Map) {
      rawConvs.forEach((Object? key, Object? value) {
        final (ConversationSummary, List<MessageNodeDto>, int)? decoded =
            decodeOpfsConversation(
          value,
          fallbackId: key is String ? key : '',
          onMalformedEntry: onMalformedEntry,
        );
        if (decoded != null) {
          ordered.add((decoded.$3, decoded.$1));
          trajectories[decoded.$1.id.field0] = decoded.$2;
          final List<QueuedMessageItem> hydratedQueue =
              decodeOpfsQueuedTurns(value);
          if (hydratedQueue.isNotEmpty) {
            queuedTurns[decoded.$1.id.field0] = hydratedQueue;
          }
        } else {
          final String warning =
              '[WebGpuWorkerStoreCodec] Skipping malformed OPFS conversation entry key=$key';
          debugPrint(warning);
          onMalformedEntry?.call(warning);
        }
      });
    }
    ordered.sort(((int, ConversationSummary) a, (int, ConversationSummary) b) {
      final int cmp = b.$1.compareTo(a.$1);
      return cmp != 0 ? cmp : a.$2.id.field0.compareTo(b.$2.id.field0);
    });
    final SessionState? session = decodeOpfsSessionState(raw[wireKeySession]);
    return HydratedBrowserConversationStore(
      conversations: <ConversationSummary>[
        for (final (int _, ConversationSummary summary) in ordered) summary,
      ],
      trajectories: trajectories,
      sessionState: session,
      queuedTurns: queuedTurns,
    );
  }

  /// Decodes persisted `queued_turns` entries embedded in an OPFS conversation shard.
  static List<QueuedMessageItem> decodeOpfsQueuedTurns(Object? rawConv) {
    if (rawConv is! Map) return const <QueuedMessageItem>[];
    final Object? rawQueue = rawConv[wireKeyQueuedTurns];
    if (rawQueue is! List || rawQueue.isEmpty) {
      return const <QueuedMessageItem>[];
    }
    final List<QueuedMessageItem> items = <QueuedMessageItem>[];
    for (final Object? entry in rawQueue) {
      if (entry is! Map) continue;
      final String id = (entry[wireKeyQueuedTurnId] ?? '').toString().trim();
      final String text = (entry[wireKeyQueuedTurnText] ?? '').toString();
      if (id.isEmpty || text.isEmpty) continue;
      final Object? rawTs = entry[wireKeyQueuedTurnAtMs];
      final int queuedAtMs =
          rawTs is int ? rawTs : (rawTs is num ? rawTs.toInt() : 0);
      items.add(
        QueuedMessageItem(
          queueId: id,
          promptText: text,
          attachmentIds: const <String>[],
          kind: const QueueItemKind.nextTurn(),
          createdAtMs: PlatformInt64Util.from(queuedAtMs),
        ),
      );
    }
    return items;
  }

  static ConversationSummary? decodeOpfsConversationSummaryRow(Object? raw) {
    if (raw is! Map) return null;
    final String? id = raw['id'] as String?;
    final String? title = raw['title'] as String?;
    if (id == null || id.isEmpty || title == null) return null;
    final int createdMs = (raw['created_at_ms'] as num?)?.toInt() ?? 0;
    final int updatedMs = (raw['updated_at_ms'] as num?)?.toInt() ?? createdMs;
    final int count = (raw['message_count'] as num?)?.toInt() ?? 0;
    final String branch = (raw['active_branch'] as String?) ?? _defaultBranch;
    final String preset = (raw['preset'] as String?) ?? _defaultPreset;
    return ConversationSummary(
      id: ConversationId(field0: id),
      title: title,
      createdAt: BigInt.from(createdMs ~/ _msPerSecond),
      updatedAt: BigInt.from(updatedMs ~/ _msPerSecond),
      messageCount: BigInt.from(count),
      activeBranch: BranchId(field0: branch),
      preset: PresetId(field0: preset),
    );
  }

  static (ConversationSummary, List<MessageNodeDto>, int)?
      decodeOpfsConversation(
    Object? raw, {
    String fallbackId = '',
    void Function(String warning)? onMalformedEntry,
  }) {
    if (raw is! Map) return null;
    final String id = (raw['id'] as String?) ?? fallbackId;
    final String? title = raw['title'] as String?;
    if (id.isEmpty || title == null) return null;
    final int createdMs = (raw['created_at_ms'] as num?)?.toInt() ?? 0;
    final int updatedMs = (raw['updated_at_ms'] as num?)?.toInt() ?? createdMs;
    final String branch = (raw['active_branch'] as String?) ?? _defaultBranch;
    final String preset = (raw['preset'] as String?) ?? _defaultPreset;
    final List<MessageNodeDto> nodes = <MessageNodeDto>[];
    final Object? rawNodes = raw['nodes'];
    if (rawNodes is List) {
      for (int i = 0; i < rawNodes.length; i++) {
        final MessageNodeDto? node = decodeOpfsNode(rawNodes[i]);
        if (node != null) {
          nodes.add(node);
        } else {
          final String warning =
              '[WebGpuWorkerStoreCodec] Skipping malformed OPFS trajectory node $id[$i]';
          debugPrint(warning);
          onMalformedEntry?.call(warning);
        }
      }
    }
    final ConversationSummary summary = ConversationSummary(
      id: ConversationId(field0: id),
      title: title,
      createdAt: BigInt.from(createdMs ~/ _msPerSecond),
      updatedAt: BigInt.from(updatedMs ~/ _msPerSecond),
      messageCount: BigInt.from(nodes.length),
      activeBranch: BranchId(field0: branch),
      preset: PresetId(field0: preset),
    );
    return (summary, nodes, updatedMs);
  }

  static MessageNodeDto? decodeOpfsNode(Object? raw) {
    if (raw is! Map) return null;
    final String? id = raw['id'] as String?;
    final String? roleRaw = raw['role'] as String?;
    if (id == null || id.isEmpty || roleRaw == null) return null;
    final Role role = switch (roleRaw.toLowerCase()) {
      'system' => Role.system,
      'user' => Role.user,
      'assistant' => Role.assistant,
      'tool' => Role.tool,
      _ => Role.user,
    };
    final List<ContentPart> parts = <ContentPart>[];
    final String? reasoning = raw['reasoning_trace'] as String?;
    if (reasoning != null && reasoning.isNotEmpty) {
      parts.add(ContentPart.reasoning(reasoning));
    }
    final String contentText = (raw['content'] as String?) ?? '';
    if (contentText.isNotEmpty) {
      parts.add(ContentPart.text(contentText));
    }
    final Object? rawCalls = raw['tool_calls'];
    final Object? rawResults = raw['tool_results'];
    final Map<String, (String, bool)> resultsByCallId =
        <String, (String, bool)>{};
    if (rawResults is List) {
      for (final Object? res in rawResults) {
        if (res is Map && res['call_id'] is String) {
          resultsByCallId[res['call_id'] as String] = (
            (res['output'] as String?) ?? '',
            (res['is_error'] as bool?) ?? false,
          );
        }
      }
    }
    final Set<String> pairedResultIds = <String>{};
    if (rawCalls is List) {
      for (final Object? call in rawCalls) {
        if (call is Map && call['id'] is String && call['name'] is String) {
          final String callId = call['id'] as String;
          parts.add(
            ContentPart.toolCall(
              id: ToolCallId(field0: callId),
              name: call['name'] as String,
              arguments: (call['arguments_json'] as String?) ?? '{}',
            ),
          );
          final (String, bool)? paired = resultsByCallId[callId];
          if (paired != null) {
            pairedResultIds.add(callId);
            parts.add(
              ContentPart.toolResult(
                id: ToolCallId(field0: callId),
                output: paired.$1,
                isError: paired.$2,
              ),
            );
          }
        }
      }
    }
    resultsByCallId.forEach((String callId, (String, bool) outcome) {
      if (!pairedResultIds.contains(callId)) {
        parts.add(
          ContentPart.toolResult(
            id: ToolCallId(field0: callId),
            output: outcome.$1,
            isError: outcome.$2,
          ),
        );
      }
    });
    final TurnExecutionStatus executionStatus =
        switch ((raw['status'] as String?) ?? _statusCompleted) {
      _statusInProgress => TurnExecutionStatus.streaming,
      _statusPaused || _statusInterrupted => TurnExecutionStatus.interrupted,
      _statusCancelled => TurnExecutionStatus.stoppedByUser,
      _statusFailed => TurnExecutionStatus.failed,
      _ => TurnExecutionStatus.completed,
    };
    final int createdMs = (raw['created_at_ms'] as num?)?.toInt() ?? 0;
    final TurnStats? stats = _decodeOpfsStats(raw['stats']);
    final List<AttachmentRef> attachments =
        _decodeOpfsAttachments(raw['attachments']);
    final List<BranchId> siblingBranches = <BranchId>[
      if (raw['sibling_branches'] case final List<Object?> branches)
        for (final Object? br in branches)
          if (br is String) BranchId(field0: br),
    ];
    final List<ToolCallTiming> timings =
        _decodeOpfsToolTimings(raw['tool_timings']);
    return TrajectoryMessage(
      id: MessageId(field0: id),
      role: role,
      content: parts,
      createdAtSecs:
          createdMs > 0 ? BigInt.from(createdMs ~/ _msPerSecond) : null,
      model: raw['model_id'] as String?,
      completionTokenCount: (raw['completion_token_count'] as num?)?.toInt(),
      stats: stats,
      executionStatus: executionStatus,
      attachments: attachments,
      siblingBranches: siblingBranches,
      activeSiblingIndex:
          BigInt.from((raw['active_sibling_index'] as num?)?.toInt() ?? 0),
      effectiveTokens: (raw['effective_tokens'] as num?)?.toInt() ?? 0,
      toolTimings: timings,
    );
  }

  static TurnStats? _decodeOpfsStats(Object? raw) {
    if (raw is! Map) return null;
    return TurnStats(
      ttftMs: (raw['ttft_ms'] as num?)?.toDouble() ?? 0,
      decodeTokS: (raw['decode_tok_s'] as num?)?.toDouble() ?? 0,
      totalDurationMs: (raw['total_duration_ms'] as num?)?.toDouble() ?? 0,
      toolCallCount: (raw['tool_call_count'] as num?)?.toInt() ?? 0,
      tokensGenerated: (raw['tokens_generated'] as num?)?.toInt() ?? 0,
      promptTokens: (raw['prompt_tokens'] as num?)?.toInt() ?? 0,
    );
  }

  static List<AttachmentRef> _decodeOpfsAttachments(Object? raw) {
    if (raw is! List) return const <AttachmentRef>[];
    final List<AttachmentRef> out = <AttachmentRef>[];
    for (final Object? item in raw) {
      if (item is Map &&
          item['hash'] is String &&
          item['name'] is String &&
          item['mime_type'] is String) {
        out.add(
          AttachmentRef(
            hash: item['hash'] as String,
            name: item['name'] as String,
            mimeType: item['mime_type'] as String,
            sizeBytes: BigInt.from((item['size_bytes'] as num?)?.toInt() ?? 0),
          ),
        );
      }
    }
    return out;
  }

  static List<ToolCallTiming> _decodeOpfsToolTimings(Object? raw) {
    if (raw is! List) return const <ToolCallTiming>[];
    final List<ToolCallTiming> out = <ToolCallTiming>[];
    for (final Object? item in raw) {
      if (item is Map && item['id'] is String) {
        out.add(
          ToolCallTiming(
            id: ToolCallId(field0: item['id'] as String),
            durationMs:
                BigInt.from((item['duration_ms'] as num?)?.toInt() ?? 0),
          ),
        );
      }
    }
    return out;
  }

  static SessionState? decodeOpfsSessionState(Object? raw) {
    if (raw is! Map) return null;
    final String? activeId = raw['active_conversation_id'] as String?;
    final String? modelOverride = (raw['selected_model_id'] as String?) ??
        (raw['model_override'] as String?);
    final String? scrollAnchor = raw['scroll_anchor'] as String?;
    final String composerDraft = (raw['composer_draft'] as String?) ?? '';
    final List<String> backlog = <String>[
      if (raw['backlog'] case final List<Object?> list)
        for (final Object? entry in list)
          if (entry is String) entry,
    ];
    final String? modeRaw = raw['session_mode_override'] as String?;
    SessionExecutionMode? sessionMode;
    if (modeRaw != null) {
      for (final SessionExecutionModeWire candidate
          in SessionExecutionModeWire.values) {
        if (candidate.wire == modeRaw) {
          sessionMode = candidate.mode;
          break;
        }
      }
    }
    final String? workbenchLayout = raw['workbench_layout'] as String?;
    InFlightTurnRef? inFlight;
    if (raw['in_flight'] case final Map<Object?, Object?> refMap) {
      final String? convId = refMap['conv_id'] as String?;
      final String? turnId = refMap['turn_id'] as String?;
      if (convId != null && turnId != null) {
        inFlight = InFlightTurnRef(
          convId: ConversationId(field0: convId),
          turnId: TurnId(field0: turnId),
          startedAtSecs:
              BigInt.from((refMap['started_at_secs'] as num?)?.toInt() ?? 0),
        );
      }
    }
    final bool hasAnyField = activeId != null ||
        modelOverride != null ||
        scrollAnchor != null ||
        composerDraft.isNotEmpty ||
        backlog.isNotEmpty ||
        sessionMode != null ||
        workbenchLayout != null ||
        inFlight != null;
    if (!hasAnyField) return null;
    return SessionState(
      activeConversationId:
          activeId == null ? null : ConversationId(field0: activeId),
      scrollAnchor: scrollAnchor,
      composerDraft: composerDraft,
      backlog: backlog,
      modelOverride: modelOverride,
      sessionModeOverride: sessionMode,
      workbenchLayout: workbenchLayout,
      inFlight: inFlight,
    );
  }

  // ── Legacy `BrowserConfigStorage` (`localStorage`) migration & mock codec ──

  static Map<String, Object?> encodeSummary(ConversationSummary summary) =>
      <String, Object?>{
        'id': summary.id.field0,
        'title': summary.title,
        'created_at': summary.createdAt.toInt(),
        'updated_at': summary.updatedAt.toInt(),
        'message_count': summary.messageCount.toInt(),
        'active_branch': summary.activeBranch.field0,
        'preset': summary.preset.field0,
      };

  static ConversationSummary? tryDecodeSummary(Object? raw) {
    if (raw is! Map) return null;
    final Object? rawId = raw['id'];
    final Object? rawTitle = raw['title'];
    if (rawId is! String || rawId.isEmpty || rawTitle is! String) return null;
    final Object? rawCreated = raw['created_at'];
    final Object? rawUpdated = raw['updated_at'];
    final Object? rawCount = raw['message_count'];
    final Object? rawBranch = raw['active_branch'];
    final Object? rawPreset = raw['preset'];
    if ((rawCreated != null && rawCreated is! num) ||
        (rawUpdated != null && rawUpdated is! num) ||
        (rawCount != null && rawCount is! num) ||
        (rawBranch != null && rawBranch is! String) ||
        (rawPreset != null && rawPreset is! String)) {
      return null;
    }
    final int createdSecs = (rawCreated as num?)?.toInt() ?? 0;
    final int updatedSecs = (rawUpdated as num?)?.toInt() ?? createdSecs;
    final int count = (rawCount as num?)?.toInt() ?? 0;
    final String branch = (rawBranch as String?) ?? _defaultBranch;
    final String preset = (rawPreset as String?) ?? _defaultPreset;
    return ConversationSummary(
      id: ConversationId(field0: rawId),
      title: rawTitle,
      createdAt: BigInt.from(createdSecs),
      updatedAt: BigInt.from(updatedSecs),
      messageCount: BigInt.from(count),
      activeBranch: BranchId(field0: branch),
      preset: PresetId(field0: preset),
    );
  }

  static Map<String, Object?> encodeContentPart(ContentPart part) =>
      switch (part) {
        ContentPart_Text(:final String field0) => <String, Object?>{
            ContentPartWireTag.text.wire: field0,
          },
        ContentPart_Reasoning(:final String field0) => <String, Object?>{
            ContentPartWireTag.reasoning.wire: field0,
          },
        ContentPart_ToolCall(
          :final ToolCallId id,
          :final String name,
          :final String arguments,
        ) =>
          <String, Object?>{
            ContentPartWireTag.toolCall.wire: <String, Object?>{
              'id': id.field0,
              'name': name,
              'arguments': arguments,
            },
          },
        ContentPart_ToolResult(
          :final ToolCallId id,
          :final String output,
          :final bool isError,
        ) =>
          <String, Object?>{
            ContentPartWireTag.toolResult.wire: <String, Object?>{
              'id': id.field0,
              'output': output,
              'is_error': isError,
            },
          },
      };

  static Map<String, Object?> encodeMessage(MessageNodeDto node) {
    final String roleWire =
        RoleWire.values.firstWhere((RoleWire r) => r.role == node.role).wire;
    final TurnStats? stats = node.stats;
    final TurnExecutionStatus? status = node.executionStatus;
    return <String, Object?>{
      'id': node.id.field0,
      'role': roleWire,
      'content': <Map<String, Object?>>[
        for (final ContentPart p in node.content) encodeContentPart(p),
      ],
      'created_at_secs': node.createdAtSecs?.toInt(),
      'model': node.model,
      'completion_token_count': node.completionTokenCount,
      'stats': stats == null
          ? null
          : <String, Object?>{
              'ttft_ms': stats.ttftMs,
              'decode_tok_s': stats.decodeTokS,
              'total_duration_ms': stats.totalDurationMs,
              'tool_call_count': stats.toolCallCount,
              'tokens_generated': stats.tokensGenerated,
              'prompt_tokens': stats.promptTokens,
            },
      'execution_status': status == null
          ? null
          : TurnExecutionStatusWire.values
              .firstWhere((TurnExecutionStatusWire w) => w.status == status)
              .wire,
      'attachments': <Map<String, Object?>>[
        for (final AttachmentRef a in node.attachments)
          <String, Object?>{
            'hash': a.hash,
            'name': a.name,
            'mime_type': a.mimeType,
            'size_bytes': a.sizeBytes.toInt(),
          },
      ],
      'sibling_branches': <String>[
        for (final BranchId b in node.siblingBranches) b.field0,
      ],
      'active_sibling_index': node.activeSiblingIndex.toInt(),
      'effective_tokens': node.effectiveTokens,
      'tool_timings': <Map<String, Object?>>[
        for (final ToolCallTiming t in node.toolTimings)
          <String, Object?>{
            'id': t.id.field0,
            'duration_ms': t.durationMs.toInt(),
          },
      ],
    };
  }

  static void saveStoreSnapshot({
    required BrowserConfigStorage storage,
    required String storageKey,
    required List<ConversationSummary> conversations,
    required Map<String, List<MessageNodeDto>> trajectories,
    required SessionState? sessionState,
  }) {
    try {
      final Map<String, Object?> payload = <String, Object?>{
        'conversations': <Map<String, Object?>>[
          for (final ConversationSummary c in conversations) encodeSummary(c),
        ],
        'trajectories': <String, Object?>{
          for (final MapEntry<String, List<MessageNodeDto>> entry
              in trajectories.entries)
            entry.key: <Map<String, Object?>>[
              for (final MessageNodeDto m in entry.value) encodeMessage(m),
            ],
        },
        'session_state': sessionState == null
            ? null
            : TrajectoryJsonCodec.encodeSessionState(sessionState),
      };
      storage.write(storageKey, jsonEncode(payload));
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[WebGpuWorkerStoreCodec] Failed to save snapshot to $storageKey: $err\n$stackTrace',
      );
    }
  }

  static HydratedBrowserConversationStore? loadStoreSnapshot({
    required BrowserConfigStorage storage,
    required String storageKey,
    void Function(String warning)? onMalformedEntry,
  }) {
    void reportWarning(String message) {
      debugPrint(message);
      onMalformedEntry?.call(message);
    }

    final String? raw = storage.read(storageKey);
    if (raw == null || raw.isEmpty) return null;
    try {
      final Object? decoded = jsonDecode(raw);
      if (decoded is! Map) {
        reportWarning(
          '[WebGpuWorkerStoreCodec] Malformed root snapshot in $storageKey: expected object, got ${decoded.runtimeType}',
        );
        storage.quarantine(storageKey, raw);
        return null;
      }
      final List<ConversationSummary> convs = <ConversationSummary>[];
      final Object? rawConvs = decoded['conversations'];
      if (rawConvs is List) {
        for (int i = 0; i < rawConvs.length; i++) {
          final ConversationSummary? summary = tryDecodeSummary(rawConvs[i]);
          if (summary != null) {
            convs.add(summary);
          } else {
            reportWarning(
              '[WebGpuWorkerStoreCodec] Skipping malformed legacy conversation summary at conversations[$i] in $storageKey',
            );
          }
        }
      } else if (rawConvs != null) {
        reportWarning(
          '[WebGpuWorkerStoreCodec] Skipping malformed legacy conversations field in $storageKey: expected List, got ${rawConvs.runtimeType}',
        );
      }
      final Map<String, List<MessageNodeDto>> trajs =
          <String, List<MessageNodeDto>>{};
      final Object? rawTrajs = decoded['trajectories'];
      if (rawTrajs is Map) {
        rawTrajs.forEach((Object? key, Object? value) {
          if (key is String && value is List) {
            final List<MessageNodeDto> nodes = <MessageNodeDto>[];
            for (int i = 0; i < value.length; i++) {
              try {
                nodes.add(
                  TrajectoryJsonCodec.decodeMessage(
                    value[i],
                    path: 'trajectories.$key[$i]',
                  ),
                );
              } on Object catch (err, st) {
                reportWarning(
                  '[WebGpuWorkerStoreCodec] Skipping malformed message $key[$i] in $storageKey: $err\n$st',
                );
              }
            }
            trajs[key] = nodes;
          } else {
            reportWarning(
              '[WebGpuWorkerStoreCodec] Skipping malformed trajectory entry key=$key in $storageKey: expected List, got ${value.runtimeType}',
            );
          }
        });
      } else if (rawTrajs != null) {
        reportWarning(
          '[WebGpuWorkerStoreCodec] Skipping malformed legacy trajectories field in $storageKey: expected Map, got ${rawTrajs.runtimeType}',
        );
      }
      SessionState? sessionState;
      final Object? rawSession = decoded['session_state'];
      if (rawSession != null) {
        try {
          sessionState = TrajectoryJsonCodec.decodeSessionState(
            rawSession,
            path: 'session_state',
          );
        } on Object catch (err, st) {
          reportWarning(
            '[WebGpuWorkerStoreCodec] Skipping malformed session_state in $storageKey: $err\n$st',
          );
        }
      }
      return HydratedBrowserConversationStore(
        conversations: convs,
        trajectories: trajs,
        sessionState: sessionState,
      );
    } on Object catch (err, stackTrace) {
      reportWarning(
        '[WebGpuWorkerStoreCodec] Failed to decode snapshot from $storageKey: $err\n$stackTrace',
      );
      storage.quarantine(storageKey, raw);
      return null;
    }
  }
}
