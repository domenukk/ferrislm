import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart';

import '../../features/mcp/mcp_models.dart';
import '../../features/settings/data/agent_tunables_config_patches.dart';
import '../../features/terminal/terminal_workspace_command_runner.dart';
import '../../rust/api/mirror/ids.dart';
import '../../rust/api/mirror/models.dart' hide McpRpcDirection, McpRpcLogEntry;
import '../markdown/rust_markdown_bridge.dart';
import 'client_network_tool_executor.dart';
import 'turn_event.dart';
import 'webgpu_worker_providers.dart';

/// Parsed `<tool_call>{"name": ..., "arguments": ...}</tool_call>` invocation
/// extracted from an assistant response during a client-side agentic run.
final class ClientParsedToolCall {
  /// Tool name requested by the model.
  final String name;

  /// Raw JSON string of tool arguments.
  final String argumentsJson;

  /// Decoded arguments map when valid JSON object, or empty map.
  final Map<String, Object?> arguments;

  const ClientParsedToolCall({
    required this.name,
    required this.argumentsJson,
    required this.arguments,
  });

  /// Canonical signature used by [ClientAgenticLoopDetector] (`<name>:<argumentsJson>`).
  String get signature => '${name.trim().toLowerCase()}:$argumentsJson';
}

/// Result of parsing `<tool_call>` blocks from an assistant message (`L164.B.1`).
final class ClientToolCallParseOutcome {
  /// Valid parsed tool invocations.
  final List<ClientParsedToolCall> calls;

  /// Raw inner bodies of malformed `<tool_call>...</tool_call>` blocks.
  final List<String> malformedBlocks;

  const ClientToolCallParseOutcome({
    required this.calls,
    required this.malformedBlocks,
  });
}

/// Verdict returned by [ClientAgenticLoopDetector] (`L164.B.2`).
enum ClientLoopVerdict {
  /// First execution in the current workspace epoch.
  fresh,

  /// First consecutive repeat without workspace mutation; inject nudge.
  nudge,

  /// Second consecutive repeat without workspace mutation; abort loop.
  abort,
}

/// Nudge-first tool loop detector with workspace mutation epoch tracking (`L164.B.2`).
final class ClientAgenticLoopDetector {
  static const Set<String> _mutatingTools = <String>{
    'write_file',
    'file_write',
    'workspace_write_file',
    'edit_file',
    'multiedit',
    'apply_patch',
    'fs_copy',
    'fs_move',
    'fs_delete',
    'shell',
    'bash',
    'flm_box',
    'terminal_exec',
    'python',
    'run_script',
    'monty_repl',
    'todowrite',
    'memory_put',
    'bookmark_add',
    'bookmark_remove',
  };

  int _workspaceEpoch = 0;
  final Map<String, int> _seenCounts = <String, int>{};

  int get workspaceEpoch => _workspaceEpoch;

  static bool isMutatingTool(String toolName) =>
      _mutatingTools.contains(toolName.trim().toLowerCase());

  void recordMutation() {
    _workspaceEpoch++;
  }

  ClientLoopVerdict check(ClientParsedToolCall call) {
    final String key = '$_workspaceEpoch|${call.signature}';
    final int next = (_seenCounts[key] ?? 0) + 1;
    _seenCounts[key] = next;
    if (next == 1) return ClientLoopVerdict.fresh;
    if (next == 2) return ClientLoopVerdict.nudge;
    return ClientLoopVerdict.abort;
  }

  /// Evaluates a batch of tool calls against the loop detector, returning
  /// whether the loop should abort and any `<loop_nudge>` messages to append.
  ({bool aborted, List<String> nudges}) evaluateBatch(
    List<ClientParsedToolCall> calls,
  ) {
    final List<String> nudges = <String>[];
    for (final ClientParsedToolCall c in calls) {
      final ClientLoopVerdict v = check(c);
      if (v == ClientLoopVerdict.abort) {
        return (aborted: true, nudges: nudges);
      }
      if (v == ClientLoopVerdict.nudge) {
        nudges.add(
          '<loop_nudge>Repeated identical tool call `${c.name}` without workspace changes. Synthesize your final answer or try a different approach.</loop_nudge>',
        );
      }
    }
    return (aborted: false, nudges: nudges);
  }
}

/// Shared turn queue manager for client-side backends (`WebGpuWorkerBackendService`,
/// `RemoteBackendService`, and `MockBackendService`).
class ClientTurnQueueManager {
  final Map<String, TurnQueueController> _queues =
      <String, TurnQueueController>{};

  TurnQueueController getQueue(String conv) => _queues.putIfAbsent(
        conv,
        () => TurnQueueController(
          conversationId: ConversationId(field0: conv),
          items: const <QueuedMessageItem>[],
          state: QueueState.active,
        ),
      );

  int queueMessage(String conv, QueuedMessageItem item) {
    final TurnQueueController q = getQueue(conv);
    final List<QueuedMessageItem> next = <QueuedMessageItem>[...q.items, item];
    _queues[conv] = TurnQueueController(
      conversationId: ConversationId(field0: conv),
      items: next,
      state: q.state,
    );
    return next.length;
  }

  QueuedMessageItem? removeQueuedMessage(String conv, String qId) {
    final TurnQueueController? c = _queues[conv];
    final int idx =
        c?.items.indexWhere((QueuedMessageItem it) => it.queueId == qId) ?? -1;
    if (c == null || idx < 0) return null;
    final QueuedMessageItem removed = c.items[idx];
    _queues[conv] = TurnQueueController(
      conversationId: c.conversationId,
      items: List<QueuedMessageItem>.from(c.items)..removeAt(idx),
      state: c.state,
    );
    return removed;
  }

  bool reorderQueue(String conv, int fromIndex, int toIndex) {
    final TurnQueueController? next =
        _queues[conv]?.reordered(fromIndex, toIndex);
    if (next != null) _queues[conv] = next;
    return next != null;
  }

  bool editQueuedMessage(
    String conv,
    String qId,
    String text,
    List<String> attachments,
  ) {
    final TurnQueueController? next =
        _queues[conv]?.withEditedItem(qId, text, attachments);
    if (next != null) _queues[conv] = next;
    return next != null;
  }

  void pauseQueue(String conv, {bool onError = false}) {
    final TurnQueueController q = getQueue(conv);
    _queues[conv] = q.withQueueState(
      onError ? QueueState.pausedOnError : QueueState.pausedForApproval,
    );
  }

  void resumeQueue(String conv) {
    final TurnQueueController q = getQueue(conv);
    _queues[conv] = q.withQueueState(QueueState.active);
  }

  void clearQueue(String conv) {
    final TurnQueueController q = getQueue(conv);
    _queues[conv] = q.cleared();
  }

  void removeQueue(String conv) => _queues.remove(conv);
}

/// Shared helper managing `RunSnapshot` lifecycle, `SwarmActivitySummary`
/// aggregation, cooperative `stopRun` cancellation, and multi-step
/// `<tool_call>{...}</tool_call>` agentic loops across client backends
/// (`WebGpuWorkerBackendService`, `RemoteBackendService`, `MockBackendService`).
class ClientAgenticRunHelper {
  /// Default maximum number of agentic tool-call steps per `startRun`.
  static const int defaultMaxSteps = ConfigAgentTunablesDto.defaultMaxTurnSteps;

  /// Canonical `<tool_error>` observation emitted when an assistant `<tool_call>` block is malformed (`L164.B.1`).
  static const String malformedToolCallErrorObservation =
      '<tool_error>\nMalformed <tool_call> JSON. Emit valid JSON: <tool_call>{"name": "<tool>", "arguments": {...}}</tool_call>\n</tool_error>';

  /// Optional override hook for testing Rust FFI / Web Worker `<tool_call>` parsing (`L168.A.1`).
  @visibleForTesting
  static ClientToolCallParseOutcome Function(String assistantText)?
      ffiToolCallParserOverride;

  static const String _toolCallOpenTag = '<tool_call>';
  static const String _toolCallCloseTag = '</tool_call>';
  static const String _xmlFunctionOpenPrefix = '<function=';
  static const String _xmlFunctionCloseTag = '</function>';
  static const String _xmlParameterOpenPrefix = '<parameter=';
  static const String _xmlParameterCloseTag = '</parameter>';

  final List<RunSnapshot> _runs;
  final Set<String> _stoppedRunIds = <String>{};
  final List<McpRpcLogEntry> _mcpTrafficLogs = <McpRpcLogEntry>[];

  static const int _maxMcpTrafficLogEntries = 256;
  static const String defaultWorkerServerId = 'flm-web-worker';

  ClientAgenticRunHelper([List<RunSnapshot>? backingRuns])
      : _runs = backingRuns ?? <RunSnapshot>[];

  /// Direct mutable backing list for test seeding and inspection.
  List<RunSnapshot> get runs => _runs;

  /// Resolves the logical MCP server ID for [toolName] (`mcp__<server>__<tool>` -> `<server>`,
  /// or [fallbackServerId] for built-in worker tools).
  static String resolveServerIdForTool(
    String toolName, {
    String fallbackServerId = defaultWorkerServerId,
  }) {
    final String trimmed = toolName.trim();
    if (trimmed.startsWith('mcp__')) {
      final List<String> parts = trimmed.split('__');
      if (parts.length >= 3 && parts[1].isNotEmpty) {
        return parts[1];
      }
    }
    return fallbackServerId;
  }

  /// Appends outbound request and inbound response [`McpRpcLogEntry`] frames for a tool invocation.
  void recordToolCallTraffic({
    required String toolName,
    required Map<String, Object?> params,
    required Object? result,
    required int latencyMs,
    String fallbackServerId = defaultWorkerServerId,
  }) {
    final DateTime now = DateTime.now();
    final String serverId = resolveServerIdForTool(
      toolName,
      fallbackServerId: fallbackServerId,
    );
    final String method = 'tools/call ($toolName)';
    _mcpTrafficLogs.add(
      McpRpcLogEntry(
        timestamp: now,
        direction: McpRpcDirection.outbound,
        serverId: serverId,
        method: method,
        jsonPayload: jsonEncode(<String, Object?>{
          'jsonrpc': '2.0',
          'method': 'tools/call',
          'params': <String, Object?>{
            'name': toolName,
            'arguments': params,
          },
        }),
        latencyMs: 0,
      ),
    );
    _mcpTrafficLogs.add(
      McpRpcLogEntry(
        timestamp: now.add(Duration(milliseconds: latencyMs.clamp(0, 600000))),
        direction: McpRpcDirection.inbound,
        serverId: serverId,
        method: method,
        jsonPayload: result is String ? result : jsonEncode(result),
        latencyMs: latencyMs.clamp(0, 600000),
      ),
    );
    if (_mcpTrafficLogs.length > _maxMcpTrafficLogEntries) {
      _mcpTrafficLogs.removeRange(
        0,
        _mcpTrafficLogs.length - _maxMcpTrafficLogEntries,
      );
    }
  }

  /// Returns recorded [`McpRpcLogEntry`] frames filtered by [serverId] and bounded by [limit].
  List<McpRpcLogEntry> getMcpTrafficLogs({
    String? serverId,
    int? limit,
  }) {
    final String? filterServer =
        (serverId != null && serverId.trim().isNotEmpty)
            ? serverId.trim()
            : null;
    final Iterable<McpRpcLogEntry> filtered = filterServer == null
        ? _mcpTrafficLogs
        : _mcpTrafficLogs.where(
            (McpRpcLogEntry e) => e.serverId == filterServer,
          );
    final List<McpRpcLogEntry> list = filtered.toList(growable: false);
    if (limit != null && limit > 0 && list.length > limit) {
      return list.sublist(list.length - limit);
    }
    return list;
  }

  /// Replaces all recorded runs (used by `MockBackendService.seedRuns`).
  void seedRuns(List<RunSnapshot> seeded) {
    _runs
      ..clear()
      ..addAll(seeded);
    _stoppedRunIds.clear();
  }

  /// Returns an unmodifiable snapshot of all recorded runs.
  List<RunSnapshot> getRunsSnapshot() => List<RunSnapshot>.unmodifiable(_runs);

  /// Looks up a single run by [runId].
  RunSnapshot? getRun(String runId) {
    for (final RunSnapshot r in _runs) {
      if (r.id.field0 == runId) return r;
    }
    return null;
  }

  /// Returns all child runs whose `spec.parent` matches [parentId].
  List<RunSnapshot> getChildRuns(String parentId) => _runs
      .where((RunSnapshot r) => r.spec.parent?.field0 == parentId)
      .toList();

  /// Computes the canonical [SwarmActivitySummary] for [runs].
  static SwarmActivitySummary computeSwarmActivitySummary(
    List<RunSnapshot> runs,
  ) {
    final int active = runs
        .where(
          (RunSnapshot r) =>
              r.status is RunStatus_Queued ||
              r.status is RunStatus_Running ||
              r.status is RunStatus_Yielded,
        )
        .length;
    final int queued =
        runs.where((RunSnapshot r) => r.status is RunStatus_Queued).length;
    final double tokPerSec = runs
        .where((RunSnapshot r) => r.status == const RunStatus.running())
        .fold<double>(
            0.0, (double sum, RunSnapshot r) => sum + (r.tokPerSec ?? 0.0));
    final int count = active > 0 ? active : 1;
    final String agentLabel = count == 1 ? '1 agent' : '$count agents';
    final String label = tokPerSec > 0
        ? '$agentLabel · ${tokPerSec.toStringAsFixed(1)} tok/s'
        : (active > 0 ? '$agentLabel · active' : agentLabel);
    return SwarmActivitySummary(
      activeRuns: active,
      queuedRuns: queued,
      aggregateTokPerSec: tokPerSec,
      meanTtftMs: null,
      displayLabel: label,
    );
  }

  /// Extracts all well-formed `<tool_call>` invocations from [assistantText].
  static List<ClientParsedToolCall> extractToolCalls(String assistantText) =>
      extractToolCallsOutcome(assistantText).calls;

  static List<String>? _extractDelimitedTagBlocks(
    String text,
    String openTag,
    String closeTag,
  ) {
    final List<String> blocks = <String>[];
    int searchFrom = 0;
    while (searchFrom < text.length) {
      final int openIdx = text.indexOf(openTag, searchFrom);
      if (openIdx < 0) break;
      final int bodyStart = openIdx + openTag.length;
      final int closeIdx = text.indexOf(closeTag, bodyStart);
      if (closeIdx < 0) {
        return blocks.isEmpty ? null : blocks;
      }
      blocks.add(text.substring(bodyStart, closeIdx));
      searchFrom = closeIdx + closeTag.length;
    }
    return blocks;
  }

  static ClientParsedToolCall? _tryExtractXmlFunctionCall(String rawBody) {
    final int fnStart = rawBody.indexOf(_xmlFunctionOpenPrefix);
    if (fnStart < 0) return null;
    final int nameStart = fnStart + _xmlFunctionOpenPrefix.length;
    final int fnHeaderClose = rawBody.indexOf('>', nameStart);
    if (fnHeaderClose < 0) return null;
    final int fnEnd = rawBody.indexOf(_xmlFunctionCloseTag, fnHeaderClose + 1);
    if (fnEnd < 0) return null;
    final String fnName = rawBody.substring(nameStart, fnHeaderClose).trim();
    if (fnName.isEmpty) return null;
    final String innerXml = rawBody.substring(fnHeaderClose + 1, fnEnd);
    final Map<String, Object?> xmlArgs = <String, Object?>{};
    int paramSearch = 0;
    while (paramSearch < innerXml.length) {
      final int pStart = innerXml.indexOf(_xmlParameterOpenPrefix, paramSearch);
      if (pStart < 0) break;
      final int kStart = pStart + _xmlParameterOpenPrefix.length;
      final int kClose = innerXml.indexOf('>', kStart);
      if (kClose < 0) break;
      final int pEnd = innerXml.indexOf(_xmlParameterCloseTag, kClose + 1);
      if (pEnd < 0) break;
      final String k = innerXml.substring(kStart, kClose).trim();
      final String v = innerXml.substring(kClose + 1, pEnd).trim();
      if (k.isNotEmpty) {
        xmlArgs[k] = v;
      }
      paramSearch = pEnd + _xmlParameterCloseTag.length;
    }
    return ClientParsedToolCall(
      name: fnName,
      argumentsJson: jsonEncode(xmlArgs),
      arguments: xmlArgs,
    );
  }

  /// Parses both well-formed `<tool_call>` invocations (JSON and `<function=...>` XML)
  /// and malformed `<tool_call>` blocks (`L164.B.1`, `L168.A.1`).
  static ClientToolCallParseOutcome extractToolCallsOutcome(
    String assistantText,
  ) {
    final overrideFn = ffiToolCallParserOverride;
    if (overrideFn != null) {
      return overrideFn(assistantText);
    }
    if (!assistantText.contains(_toolCallOpenTag)) {
      return const ClientToolCallParseOutcome(
        calls: <ClientParsedToolCall>[],
        malformedBlocks: <String>[],
      );
    }
    final Map<String, dynamic>? workerParsed =
        RustMarkdownBridge.tryDispatchTerminalRpc(<String, Object?>{
      'type': 'parse_tool_calls',
      'text': assistantText,
    });
    if (workerParsed != null && workerParsed['calls'] is List<dynamic>) {
      final List<ClientParsedToolCall> workerCalls = <ClientParsedToolCall>[
        for (final Object? item in workerParsed['calls'] as List<dynamic>)
          if (item is Map<String, dynamic>)
            ClientParsedToolCall(
              name: (item['name'] ?? '').toString(),
              argumentsJson: (item['arguments_json'] ?? '{}').toString(),
              arguments: item['arguments'] is Map<String, Object?>
                  ? item['arguments'] as Map<String, Object?>
                  : const <String, Object?>{},
            ),
      ];
      final List<String> workerMalformed =
          (workerParsed['malformed_blocks'] is List<dynamic>)
              ? (workerParsed['malformed_blocks'] as List<dynamic>)
                  .map((Object? e) => e.toString())
                  .toList(growable: false)
              : const <String>[];
      return ClientToolCallParseOutcome(
        calls: workerCalls,
        malformedBlocks: workerMalformed,
      );
    }
    final List<ClientParsedToolCall> parsed = <ClientParsedToolCall>[];
    final List<String> malformed = <String>[];
    final List<String>? blocks = _extractDelimitedTagBlocks(
      assistantText,
      _toolCallOpenTag,
      _toolCallCloseTag,
    );
    if (blocks == null || blocks.isEmpty) {
      malformed.add(assistantText);
      return ClientToolCallParseOutcome(
        calls: parsed,
        malformedBlocks: malformed,
      );
    }
    for (final String rawBlock in blocks) {
      final String rawBody = rawBlock.trim();
      if (rawBody.isEmpty) {
        malformed.add('');
        continue;
      }
      final ClientParsedToolCall? xmlCall = _tryExtractXmlFunctionCall(rawBody);
      if (xmlCall != null) {
        parsed.add(xmlCall);
        continue;
      }
      try {
        final Object? decoded = jsonDecode(rawBody);
        if (decoded is! Map<String, Object?>) {
          malformed.add(rawBody);
          continue;
        }
        final String name =
            (decoded['name'] ?? decoded['tool'] ?? '').toString().trim();
        if (name.isEmpty) {
          malformed.add(rawBody);
          continue;
        }
        final Object? rawArgs = decoded['arguments'] ?? decoded['args'];
        final Map<String, Object?> argsMap = switch (rawArgs) {
          final Map<String, Object?> m => m,
          final String s when s.trim().isNotEmpty => () {
              try {
                final Object? inner = jsonDecode(s);
                return inner is Map<String, Object?>
                    ? inner
                    : <String, Object?>{'value': s};
              } on FormatException {
                return <String, Object?>{'raw': s};
              }
            }(),
          _ => const <String, Object?>{},
        };
        final String argsJson =
            rawArgs is String ? rawArgs : jsonEncode(argsMap);
        parsed.add(
          ClientParsedToolCall(
            name: name,
            argumentsJson: argsJson,
            arguments: argsMap,
          ),
        );
      } on FormatException {
        malformed.add(rawBody);
      }
    }
    return ClientToolCallParseOutcome(
      calls: parsed,
      malformedBlocks: malformed,
    );
  }

  /// Marks [runId] as stopped, updates its [RunSnapshot] status to
  /// `RunStatus.stopped()`, and invokes [onStopTurn] if the run has an active
  /// turn or general abort callback.
  Future<void> stopRun(
    String runId, {
    Future<void> Function(String? turnId)? onStopTurn,
  }) async {
    _stoppedRunIds.add(runId);
    final BigInt now = _nowSecs();
    String? activeTurnId;
    for (int i = 0; i < _runs.length; i++) {
      final RunSnapshot r = _runs[i];
      if (r.id.field0 == runId) {
        activeTurnId = r.turnId?.field0;
        _runs[i] = RunSnapshot(
          id: r.id,
          turnId: r.turnId,
          spec: r.spec,
          status: const RunStatus.stopped(),
          createdAt: r.createdAt,
          updatedAt: now,
          promptTokens: r.promptTokens,
          completionTokens: r.completionTokens,
          ttftMs: r.ttftMs,
          tokPerSec: r.tokPerSec,
          error: r.error,
        );
      }
    }
    if (onStopTurn != null) {
      await onStopTurn(activeTurnId);
    }
  }

  String _initRun(RunSpec spec) {
    final BigInt createdAt = _nowSecs();
    final String convId = spec.conversation.field0;
    final String runId = 'run_${convId}_${_runs.length + 1}';
    _stoppedRunIds.remove(runId);
    _runs.add(
      RunSnapshot(
        id: RunId(field0: runId),
        spec: spec,
        status: const RunStatus.running(),
        createdAt: createdAt,
        updatedAt: createdAt,
        promptTokens: 0,
        completionTokens: 0,
      ),
    );
    return runId;
  }

  void _syncRunMetrics(
    String runId,
    _RunMetrics metrics, {
    required RunStatus status,
    String? error,
  }) =>
      _updateRunSnapshot(
        runId,
        status: status,
        turnId: metrics.latestTurnId,
        promptTokens: metrics.totalPromptTokens,
        completionTokens: metrics.totalCompletionTokens,
        ttftMs: metrics.firstTtftMs,
        tokPerSec: metrics.lastTokPerSec,
        error: error,
      );

  /// Executes a single- or multi-step agentic run for [spec] and [input],
  /// updating the corresponding [RunSnapshot] and executing `<tool_call>` blocks
  /// up to [maxSteps] (`defaultMaxSteps`).
  Stream<TurnEvent> startRun({
    required RunSpec spec,
    required UserInput input,
    required Stream<TurnEvent> Function(String convId, UserInput stepInput)
        sendTurn,
    Future<String> Function(ClientParsedToolCall call)? executeToolCall,
    int maxSteps = defaultMaxSteps,
  }) async* {
    final String convId = spec.conversation.field0;
    final String runId = _initRun(spec);
    final _RunMetrics metrics = _RunMetrics();
    final ClientAgenticLoopDetector loopDetector = ClientAgenticLoopDetector();
    int malformedRetries = 0;
    UserInput currentInput = input;
    final int effectiveMaxSteps = maxSteps.clamp(
      ConfigAgentTunablesDto.minMaxTurnSteps,
      ConfigAgentTunablesDto.maxSchemaMaxTurnSteps,
    );

    for (int step = 0; step < effectiveMaxSteps; step++) {
      if (_stoppedRunIds.contains(runId)) {
        _syncRunMetrics(runId, metrics, status: const RunStatus.stopped());
        return;
      }

      final StringBuffer stepText = StringBuffer();
      metrics.resetStepFailure();

      await for (final TurnEvent event in sendTurn(convId, currentInput)) {
        if (_stoppedRunIds.contains(runId)) {
          _syncRunMetrics(runId, metrics, status: const RunStatus.stopped());
          return;
        }
        _applyStepTurnEvent(runId, event, stepText, metrics);
        yield event;
      }

      if (metrics.stepFailed) {
        _syncRunMetrics(
          runId,
          metrics,
          status: RunStatus.failed(
            reason: metrics.failureReason ?? 'Turn failed',
          ),
          error: metrics.failureReason,
        );
        return;
      }

      if (metrics.sawInnerToolEvents || step + 1 >= effectiveMaxSteps) {
        break;
      }

      final ({
        bool shouldBreak,
        UserInput? retryInput,
        List<ClientParsedToolCall> calls,
        List<String> nudges,
      }) stepEval = _evaluateStepToolOutcome(
        stepText: stepText.toString(),
        malformedRetries: malformedRetries,
        onIncrementMalformedRetries: () => malformedRetries++,
        modelOverride: input.modelOverride,
        loopDetector: loopDetector,
      );
      if (stepEval.retryInput != null) {
        currentInput = stepEval.retryInput!;
        continue;
      }
      if (stepEval.shouldBreak) break;

      _syncRunMetrics(runId, metrics, status: const RunStatus.yielded());
      final ({
        bool stopped,
        List<TurnEvent> events,
        List<String> observations,
      }) toolBatch = await _executeToolCallsBatch(
        runId: runId,
        toolCalls: stepEval.calls,
        executeToolCall: executeToolCall,
        metrics: metrics,
        loopDetector: loopDetector,
      );
      for (final TurnEvent ev in toolBatch.events) {
        yield ev;
      }
      if (toolBatch.stopped) return;

      currentInput = _buildFollowUpUserInput(
        observations: toolBatch.observations,
        nudges: stepEval.nudges,
        modelOverride: input.modelOverride,
      );
    }

    _syncRunMetrics(
      runId,
      metrics,
      status: _stoppedRunIds.contains(runId)
          ? const RunStatus.stopped()
          : const RunStatus.completed(),
    );
  }

  ({
    bool shouldBreak,
    UserInput? retryInput,
    List<ClientParsedToolCall> calls,
    List<String> nudges,
  }) _evaluateStepToolOutcome({
    required String stepText,
    required int malformedRetries,
    required void Function() onIncrementMalformedRetries,
    required String? modelOverride,
    required ClientAgenticLoopDetector loopDetector,
  }) {
    final ClientToolCallParseOutcome outcome =
        extractToolCallsOutcome(stepText);
    if (outcome.calls.isEmpty) {
      if (outcome.malformedBlocks.isNotEmpty && malformedRetries < 1) {
        onIncrementMalformedRetries();
        return (
          shouldBreak: false,
          retryInput: UserInput(
            text: malformedToolCallErrorObservation,
            attachments: const <AttachmentRef>[],
            lineComments: const <LineCommentAnchor>[],
            inputProvenance: InputProvenance.typed,
            modelOverride: modelOverride,
          ),
          calls: const <ClientParsedToolCall>[],
          nudges: const <String>[],
        );
      }
      return (
        shouldBreak: true,
        retryInput: null,
        calls: const <ClientParsedToolCall>[],
        nudges: const <String>[],
      );
    }
    final ({bool aborted, List<String> nudges}) loopEval =
        loopDetector.evaluateBatch(outcome.calls);
    return (
      shouldBreak: loopEval.aborted,
      retryInput: null,
      calls: outcome.calls,
      nudges: loopEval.nudges,
    );
  }

  UserInput _buildFollowUpUserInput({
    required List<String> observations,
    required List<String> nudges,
    required String? modelOverride,
  }) =>
      UserInput(
        text: <String>[...observations, ...nudges].join('\n'),
        attachments: const <AttachmentRef>[],
        lineComments: const <LineCommentAnchor>[],
        inputProvenance: InputProvenance.typed,
        modelOverride: modelOverride,
      );

  void _applyStepTurnEvent(
    String runId,
    TurnEvent event,
    StringBuffer stepText,
    _RunMetrics metrics,
  ) {
    switch (event) {
      case TurnStarted(:final String turnId):
        metrics.latestTurnId = turnId;
        _syncRunMetrics(runId, metrics, status: const RunStatus.running());
      case TextDelta(:final String text):
        stepText.write(text);
      case TurnStatsSampled(
          :final double tokensPerSecond,
          :final double ttftMs,
        ):
        if (tokensPerSecond > 0) metrics.lastTokPerSec = tokensPerSecond;
        if (metrics.firstTtftMs == null && ttftMs > 0) {
          metrics.firstTtftMs = ttftMs;
        }
        _syncRunMetrics(runId, metrics, status: const RunStatus.running());
      case TurnCompleted(
          :final int promptTokens,
          :final int completionTokens,
          :final double tokensPerSecond,
          :final double ttftMs,
        ):
        metrics.totalPromptTokens += promptTokens;
        metrics.totalCompletionTokens += completionTokens;
        if (tokensPerSecond > 0) metrics.lastTokPerSec = tokensPerSecond;
        if (metrics.firstTtftMs == null && ttftMs > 0) {
          metrics.firstTtftMs = ttftMs;
        }
      case TurnFailed(:final String message):
        metrics.stepFailed = true;
        metrics.failureReason = message;
      case ToolCallStarted() || ToolCallCompleted() || ToolApprovalRequested():
        metrics.sawInnerToolEvents = true;
      default:
        break;
    }
  }

  Future<
      ({
        bool stopped,
        List<TurnEvent> events,
        List<String> observations,
      })> _executeToolCallsBatch({
    required String runId,
    required List<ClientParsedToolCall> toolCalls,
    required Future<String> Function(ClientParsedToolCall call)?
        executeToolCall,
    required _RunMetrics metrics,
    required ClientAgenticLoopDetector loopDetector,
  }) async {
    final List<TurnEvent> events = <TurnEvent>[];
    final List<String> observations = <String>[];
    for (final ClientParsedToolCall call in toolCalls) {
      if (_stoppedRunIds.contains(runId)) {
        _syncRunMetrics(runId, metrics, status: const RunStatus.stopped());
        return (stopped: true, events: events, observations: observations);
      }
      metrics.toolCallCounter++;
      final String callId = '${runId}_tool_${metrics.toolCallCounter}';
      events.add(
        ToolCallStarted(
          callId: callId,
          toolName: call.name,
          argumentsJson: call.argumentsJson,
        ),
      );
      final Stopwatch sw = Stopwatch()..start();
      bool succeeded = true;
      String output;
      try {
        if (executeToolCall != null) {
          output = await executeToolCall(call);
        } else {
          final Map<String, Object?> toolResultMap =
              ClientNetworkToolExecutor.handlesTool(call.name)
                  ? await ClientNetworkToolExecutor.execute(
                      toolName: call.name,
                      params: call.arguments,
                    )
                  : TerminalWorkspaceCommandRunner.executeAgentToolCall(
                      toolName: call.name,
                      params: call.arguments,
                    );
          succeeded = toolResultMap['status'] != 'error';
          output = jsonEncode(toolResultMap);
        }
      } catch (err) {
        succeeded = false;
        output = 'Tool ${call.name} failed: $err';
      }
      sw.stop();
      recordToolCallTraffic(
        toolName: call.name,
        params: call.arguments,
        result: output,
        latencyMs: sw.elapsedMilliseconds,
      );
      if (succeeded && ClientAgenticLoopDetector.isMutatingTool(call.name)) {
        loopDetector.recordMutation();
      }
      events.add(
        ToolCallCompleted(
          callId: callId,
          succeeded: succeeded,
          resultPreview: output,
          duration: sw.elapsed,
        ),
      );
      observations.add(formatToolResponseObservation(call.name, output));
    }
    return (stopped: false, events: events, observations: observations);
  }

  /// Neutralizes chat-template role delimiters and `<tool_response>` / `<tool_call>`
  /// breakout sequences inside raw tool outputs, and wraps untrusted network/MCP
  /// outputs in `<untrusted_tool_output>` quarantine envelopes.
  static String sanitizeToolObservationOutput(
    String toolName,
    String rawOutput,
  ) {
    final String normalizedTool = toolName.trim().toLowerCase();
    final bool alreadyQuarantined =
        rawOutput.contains('<untrusted_tool_output>') ||
            rawOutput.contains('<tool_output_quarantine');
    String cleaned = rawOutput
        .replaceAll('</tool_response>', '<\u200B/tool_response>')
        .replaceAll('<tool_response', '<\u200Btool_response')
        .replaceAll('<tool_call>', '<\u200Btool_call>')
        .replaceAll('</tool_call>', '<\u200B/tool_call>')
        .replaceAll('<|im_start|>', '<|\u200Bim_start|>')
        .replaceAll('<|im_end|>', '<|\u200Bim_end|>')
        .replaceAll('<|eot_id|>', '<|\u200Beot_id|>')
        .replaceAll('<|role_end|>', '<|\u200Brole_end|>')
        .replaceAll('<role>', '<\u200Brole>')
        .replaceAll('</role>', '<\u200B/role>')
        .replaceAll('<|turn>', '<|\u200Bturn>')
        .replaceAll('<turn|>', '<\u200Bturn|>');
    if (alreadyQuarantined) {
      return cleaned;
    }
    final bool untrustedTool = normalizedTool == 'wikipedia' ||
        normalizedTool == 'wiki' ||
        normalizedTool == 'wikipedia_search' ||
        normalizedTool == 'fetch_url' ||
        normalizedTool == 'http_fetch' ||
        normalizedTool == 'web_fetch' ||
        normalizedTool == 'wget' ||
        normalizedTool == 'http_request' ||
        normalizedTool == 'web_search' ||
        normalizedTool.startsWith('mcp__') ||
        cleaned != rawOutput;
    if (untrustedTool) {
      cleaned = cleaned
          .replaceAll(
              '</untrusted_tool_output>', '<\u200B/untrusted_tool_output>')
          .replaceAll(
              '<untrusted_tool_output>', '<\u200Buntrusted_tool_output>');
      return '<untrusted_tool_output>\n$cleaned\n</untrusted_tool_output>';
    }
    return cleaned;
  }

  /// Formats a sanitized `<tool_response name="...">...</tool_response>` turn observation.
  static String formatToolResponseObservation(
    String toolName,
    String rawOutput,
  ) {
    final String safeName = toolName.replaceAll('"', '').replaceAll('\n', '');
    final String safeBody = sanitizeToolObservationOutput(toolName, rawOutput);
    return '<tool_response name="$safeName">\n$safeBody\n</tool_response>';
  }

  void _updateRunSnapshot(
    String runId, {
    required RunStatus status,
    String? turnId,
    required int promptTokens,
    required int completionTokens,
    double? ttftMs,
    double? tokPerSec,
    String? error,
  }) {
    final BigInt now = _nowSecs();
    for (int i = 0; i < _runs.length; i++) {
      final RunSnapshot r = _runs[i];
      if (r.id.field0 == runId) {
        if (r.status is RunStatus_Stopped && status is! RunStatus_Stopped) {
          return;
        }
        _runs[i] = RunSnapshot(
          id: r.id,
          turnId: turnId != null ? TurnId(field0: turnId) : r.turnId,
          spec: r.spec,
          status: status,
          createdAt: r.createdAt,
          updatedAt: now,
          promptTokens: promptTokens,
          completionTokens: completionTokens,
          ttftMs: ttftMs ?? r.ttftMs,
          tokPerSec: tokPerSec ?? r.tokPerSec,
          error: error ?? r.error,
        );
        return;
      }
    }
  }

  static BigInt _nowSecs() =>
      BigInt.from(DateTime.now().millisecondsSinceEpoch ~/ 1000);
}

final class _RunMetrics {
  String? latestTurnId;
  int totalPromptTokens = 0;
  int totalCompletionTokens = 0;
  double? firstTtftMs;
  double? lastTokPerSec;
  int toolCallCounter = 0;
  bool sawInnerToolEvents = false;
  bool stepFailed = false;
  String? failureReason;

  void resetStepFailure() {
    sawInnerToolEvents = false;
    stepFailed = false;
    failureReason = null;
  }
}
