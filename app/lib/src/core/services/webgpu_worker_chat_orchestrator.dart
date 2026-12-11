import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart' show debugPrint, kIsWeb;

import '../../features/settings/data/agent_tunables_config_patches.dart';
import '../../features/terminal/terminal_workspace_command_runner.dart';
import '../../features/tool/models/tool_visualization_json.dart';
import '../../rust/api/mirror/models.dart';
import '../utils/safe_async_helpers.dart';
import 'client_network_tool_executor.dart';
import 'effective_turn_profile.dart';
import 'turn_event.dart';
import 'web_worker_transport.dart';
import 'webgpu_worker_conversation_store.dart';
import 'webgpu_worker_protocol.dart';
import 'workspace_service_models.dart' show BrowserWorkspaceStorageSync;
import 'worker_protocol_generated.dart';

/// Orchestrates turn execution, generate payload dispatch, response stream
/// decoding, tool-call round-trips, and live telemetry for WebGPU worker chat runs.
class WebGpuWorkerChatOrchestrator {
  /// Production timeout awaiting a `tool_call_result` frame from the Web Worker (`P0-6`).
  static const Duration workerToolCallTimeout = Duration(seconds: 30);

  /// Fast timeout used automatically for in-memory mock transports whose test
  /// fixtures do not emulate `tool_call_result` frames.
  static const Duration inMemoryMockToolCallTimeout =
      Duration(milliseconds: 120);

  static const Set<String> _fileMutationTools = <String>{
    'write_file',
    'file_write',
    'workspace_write_file',
    'edit_file',
    'multiedit',
    'apply_patch',
  };

  static const Set<String> _fileDeleteTools = <String>{
    'fs_delete',
    'delete_file',
  };

  /// Throttled checkpoint interval (`1500 ms`) for snapshotting in-flight partial replies to OPFS.
  static const Duration defaultStreamingCheckpointInterval =
      Duration(milliseconds: 1500);

  final WebWorkerRpcTransport transport;
  final Duration? toolCallTimeout;
  final Duration streamingCheckpointInterval;

  const WebGpuWorkerChatOrchestrator({
    required this.transport,
    this.toolCallTimeout,
    this.streamingCheckpointInterval = defaultStreamingCheckpointInterval,
  });

  /// Effective tool-call timeout honoring explicit overrides while keeping
  /// real browser workers at [workerToolCallTimeout] (`30 s`).
  Duration get effectiveToolCallTimeout =>
      toolCallTimeout ??
      (transport is InMemoryWorkerRpcTransport
          ? inMemoryMockToolCallTimeout
          : workerToolCallTimeout);

  static String? _extractTargetRelPath(
    Map<String, Object?> params,
    Map<String, Object?> result,
  ) {
    final String raw = (params['path'] ??
            params['file_path'] ??
            params['target_file'] ??
            result['path'] ??
            '')
        .toString()
        .trim();
    if (raw.isEmpty) return null;
    final String cleaned = WebGpuWorkspaceStorage.cleanKey(raw);
    return cleaned.isEmpty ? null : cleaned;
  }

  static Map<String, Object?> _buildWebFileDiffVisualization({
    required String relPath,
    required String beforeContent,
    required String afterContent,
  }) {
    final List<String> beforeLines =
        beforeContent.isEmpty ? const <String>[] : beforeContent.split('\n');
    final List<String> afterLines =
        afterContent.isEmpty ? const <String>[] : afterContent.split('\n');
    final List<Map<String, Object?>> hunkLines = <Map<String, Object?>>[];
    final StringBuffer unifiedBuf = StringBuffer()
      ..writeln('--- a/$relPath')
      ..writeln('+++ b/$relPath')
      ..writeln(
        '@@ -${beforeLines.isEmpty ? 0 : 1},${beforeLines.length} '
        '+${afterLines.isEmpty ? 0 : 1},${afterLines.length} @@',
      );
    int linesAdded = 0;
    int linesRemoved = 0;
    for (int i = 0; i < beforeLines.length; i++) {
      final String line = beforeLines[i];
      if (i < afterLines.length && afterLines[i] == line) {
        unifiedBuf.writeln(' $line');
        hunkLines.add(<String, Object?>{
          ToolVisualizationJson.kindKey: 'context',
          ToolVisualizationJson.lineNumberBefore: i + 1,
          ToolVisualizationJson.lineNumberAfter: i + 1,
          ToolVisualizationJson.text: line,
        });
      } else {
        linesRemoved++;
        unifiedBuf.writeln('-$line');
        hunkLines.add(<String, Object?>{
          ToolVisualizationJson.kindKey: 'removed',
          ToolVisualizationJson.lineNumberBefore: i + 1,
          ToolVisualizationJson.lineNumberAfter: null,
          ToolVisualizationJson.text: line,
        });
      }
    }
    for (int i = 0; i < afterLines.length; i++) {
      final String line = afterLines[i];
      if (i < beforeLines.length && beforeLines[i] == line) {
        continue;
      }
      linesAdded++;
      unifiedBuf.writeln('+$line');
      hunkLines.add(<String, Object?>{
        ToolVisualizationJson.kindKey: 'added',
        ToolVisualizationJson.lineNumberBefore: null,
        ToolVisualizationJson.lineNumberAfter: i + 1,
        ToolVisualizationJson.text: line,
      });
    }
    return <String, Object?>{
      ToolVisualizationJson.kindKey: ToolVisualizationJson.kindFileDiff,
      ToolVisualizationJson.path: relPath,
      ToolVisualizationJson.beforeContent: beforeContent,
      ToolVisualizationJson.afterContent: afterContent,
      ToolVisualizationJson.unifiedDiff: unifiedBuf.toString(),
      ToolVisualizationJson.hunks: <Map<String, Object?>>[
        <String, Object?>{
          ToolVisualizationJson.header:
              '@@ -${beforeLines.isEmpty ? 0 : 1},${beforeLines.length} '
                  '+${afterLines.isEmpty ? 0 : 1},${afterLines.length} @@',
          ToolVisualizationJson.lines: hunkLines,
        },
      ],
      ToolVisualizationJson.linesAdded: linesAdded,
      ToolVisualizationJson.linesRemoved: linesRemoved,
      ToolVisualizationJson.canRevert: true,
    };
  }

  /// Dispatches a tool call to the Web Worker (`type: 'tool_call'`), awaits
  /// `tool_call_result` when supported by [transport], and synchronizes
  /// [workspaceStorage] and shared browser workspace storage without double execution (`P0-6`).
  Future<Map<String, Object?>> dispatchWorkerToolCall({
    required int requestId,
    required String toolName,
    required Map<String, Object?> params,
    required WebGpuWorkspaceStorage workspaceStorage,
  }) async {
    final String normalizedTool = toolName.trim().toLowerCase();
    if (ClientNetworkToolExecutor.handlesTool(normalizedTool)) {
      final Map<String, Object?> netResult =
          await ClientNetworkToolExecutor.execute(
        toolName: normalizedTool,
        params: params,
      );
      final bool netOk = netResult['status'] != 'error';
      return <String, Object?>{
        ...netResult,
        'executed': netResult['executed'] ?? netOk,
        'tool': toolName,
        'request_id': requestId,
        'params': params,
      };
    }
    if (kIsWeb) {
      final Map<String, String> browserFiles =
          BrowserWorkspaceStorageSync.readAndMigrateWorkspaceFiles();
      browserFiles.forEach((String k, String v) {
        workspaceStorage.files.putIfAbsent(k, () => v);
      });
    }
    final String? preTargetPath =
        _extractTargetRelPath(params, const <String, Object?>{});
    final String beforeContent = preTargetPath != null
        ? (workspaceStorage.files[preTargetPath] ?? '')
        : '';

    final Completer<Map<String, dynamic>?> replyCompleter =
        Completer<Map<String, dynamic>?>();
    final StreamSubscription<Map<String, dynamic>> sub =
        transport.responses.listen((Map<String, dynamic> msg) {
      if (replyCompleter.isCompleted) return;
      final String tag = (msg[kWorkerProtocolTypeKey] as String? ?? '').trim();
      final int? msgReqId = (msg['request_id'] as num?)?.toInt();
      if (tag == 'tool_call_result' &&
          (msgReqId == null || msgReqId == requestId)) {
        replyCompleter.complete(msg);
      }
    });

    Map<String, Object?> execResult;
    try {
      await transport.sendRequestJson(<String, Object?>{
        'type': 'tool_call',
        'request_id': requestId,
        'tool_name': toolName,
        'name': toolName,
        'tool': toolName,
        'params': params,
      });

      final Map<String, dynamic>? workerReply = await replyCompleter.future
          .timeout(effectiveToolCallTimeout, onTimeout: () => null);
      if (workerReply != null) {
        final Object? rawRes = workerReply['result'];
        execResult = rawRes is Map
            ? Map<String, Object?>.from(rawRes)
            : Map<String, Object?>.from(workerReply);
        workspaceStorage.syncToolCallMutation(toolName, params, execResult);
      } else {
        execResult = TerminalWorkspaceCommandRunner.executeAgentToolCall(
          toolName: toolName,
          params: params,
          workspaceFiles: workspaceStorage.files,
        );
      }
    } finally {
      await cancelSubscriptionSafely(sub, tag: 'WebGpuWorkerChatOrchestrator');
    }

    final bool succeeded = execResult['status'] != 'error';
    final String? targetRelPath = _extractTargetRelPath(params, execResult);
    if (succeeded && targetRelPath != null) {
      if (_fileDeleteTools.contains(normalizedTool)) {
        workspaceStorage.files.remove(targetRelPath);
        if (kIsWeb) {
          BrowserWorkspaceStorageSync.mirrorWorkerFilesToBrowserStorage(
            workspaceStorage.files,
            deletedPaths: <String>{targetRelPath},
          );
        }
      } else if (_fileMutationTools.contains(normalizedTool)) {
        if (kIsWeb) {
          BrowserWorkspaceStorageSync.mirrorWorkerFilesToBrowserStorage(
            workspaceStorage.files,
          );
        }
        if (execResult[ToolVisualizationJson.resultKey] == null) {
          final String afterContent =
              workspaceStorage.files[targetRelPath] ?? '';
          execResult = <String, Object?>{
            ...execResult,
            ToolVisualizationJson.resultKey: _buildWebFileDiffVisualization(
              relPath: targetRelPath,
              beforeContent: beforeContent,
              afterContent: afterContent,
            ),
          };
        }
      }
    }

    final String scriptText =
        (params['script'] ?? params['code'] ?? params['command'] ?? '')
            .toString();
    return <String, Object?>{
      ...execResult,
      'executed': execResult['executed'] ?? succeeded,
      'tool': toolName,
      'request_id': requestId,
      'code_len': scriptText.length,
      'params': params,
    };
  }

  static Map<String, Object?> _decodeToolArgumentsMap(String rawArgs) {
    final String trimmed = rawArgs.trim();
    if (trimmed.isEmpty) return const <String, Object?>{};
    try {
      final Object? decoded = jsonDecode(trimmed);
      if (decoded is Map<String, Object?>) return decoded;
      if (decoded is Map) return Map<String, Object?>.from(decoded);
      return <String, Object?>{'value': decoded};
    } on FormatException catch (err, st) {
      debugPrint(
        '[WebGpuWorkerChatOrchestrator] Malformed tool arguments JSON: $err\n$st',
      );
      return <String, Object?>{'raw': trimmed};
    }
  }

  /// Executes a multi-step agentic generation turn (`WorkerResponse::ToolCalls` or
  /// `<tool_call>` -> tool execution -> `Role.tool` `<tool_response>` -> next step) up to [maxSteps].
  Stream<TurnEvent> streamAgenticGenerationTurn({
    required String convId,
    required String turnId,
    required String baseMessageId,
    required String targetModel,
    required double temperature,
    required double topP,
    int? topK,
    required int maxTokens,
    int? seed,
    bool? enableThinking,
    int? reasoningBudget,
    String? systemPrompt,
    Set<String>? enabledTools,
    required WebGpuWorkerConversationStore convStore,
    required int Function(int step) allocateStepRequestId,
    required bool Function() isTurnAborted,
    bool Function(int stepRequestId)? isStepPaused,
    required Future<void> Function(int stepRequestId) waitIfPaused,
    required void Function({
      required StreamController<TurnEvent> eventController,
      required int promptTokens,
      required int completionTokens,
      required double tokPerSec,
      required double ttftMs,
      required double itlMs,
    }) onEmitLiveStats,
    required bool Function(String toolName) requiresApproval,
    required Future<ApprovalDecision> Function(
      String approvalId,
      String toolName,
    ) awaitApproval,
    required Future<Map<String, Object?>> Function(
      String toolName,
      Map<String, Object?> params,
    ) executeToolCall,
    bool appendInitialStep = false,
    int maxSteps = ClientAgenticRunHelper.defaultMaxSteps,
  }) async* {
    final _AgenticTurnMetrics metrics = _AgenticTurnMetrics();
    int toolCallCounter = 0;
    int malformedRetries = 0;
    final ClientAgenticLoopDetector loopDetector = ClientAgenticLoopDetector();
    final int effectiveMaxSteps = maxSteps.clamp(
      ConfigAgentTunablesDto.minMaxTurnSteps,
      ConfigAgentTunablesDto.maxSchemaMaxTurnSteps,
    );

    for (int step = 0; step < effectiveMaxSteps; step++) {
      if (isTurnAborted()) return;
      final int stepReqId = allocateStepRequestId(step);
      final StringBuffer stepReplyText = StringBuffer();
      final List<WorkerToolCallItem> stepStructuredCalls =
          <WorkerToolCallItem>[];
      await for (final TurnEvent event in _streamSingleAgenticGenerationStep(
        step: step,
        stepReqId: stepReqId,
        convId: convId,
        baseMessageId: baseMessageId,
        targetModel: targetModel,
        temperature: temperature,
        topP: topP,
        topK: topK,
        maxTokens: maxTokens,
        seed: seed,
        enableThinking: enableThinking,
        reasoningBudget: reasoningBudget,
        systemPrompt: systemPrompt,
        appendInitialStep: appendInitialStep,
        convStore: convStore,
        isStepPaused: isStepPaused,
        waitIfPaused: waitIfPaused,
        onEmitLiveStats: onEmitLiveStats,
        stepReplyText: stepReplyText,
        stepStructuredCalls: stepStructuredCalls,
        metrics: metrics,
      )) {
        yield event;
        if (event is TurnFailed) return;
      }

      if (isTurnAborted() || step + 1 >= effectiveMaxSteps) break;
      final ({
        bool shouldBreak,
        bool shouldContinue,
        List<({String? explicitId, ClientParsedToolCall call})> calls,
        List<String> nudges,
      }) stepEval = _evaluateStepToolCalls(
        convId: convId,
        stepReqId: stepReqId,
        targetModel: targetModel,
        stepReplyText: stepReplyText.toString(),
        structuredToolCalls: stepStructuredCalls,
        malformedRetries: malformedRetries,
        onIncrementMalformedRetries: () => malformedRetries++,
        convStore: convStore,
        loopDetector: loopDetector,
      );
      if (stepEval.shouldContinue) continue;
      if (stepEval.shouldBreak) break;

      bool stepDeniedOrAborted = false;
      await for (final TurnEvent toolEv in _streamStepToolCalls(
        convId: convId,
        turnId: turnId,
        baseMessageId: baseMessageId,
        stepReqId: stepReqId,
        targetModel: targetModel,
        convStore: convStore,
        toolCalls: stepEval.calls,
        enabledTools: enabledTools,
        nextCallSeq: () => ++toolCallCounter,
        isTurnAborted: isTurnAborted,
        requiresApproval: requiresApproval,
        awaitApproval: awaitApproval,
        executeToolCall: executeToolCall,
        loopDetector: loopDetector,
        onDeniedOrAborted: () => stepDeniedOrAborted = true,
      )) {
        yield toolEv;
      }
      if (stepDeniedOrAborted || isTurnAborted()) return;
      _recordLoopNudges(
        convStore: convStore,
        convId: convId,
        stepReqId: stepReqId,
        targetModel: targetModel,
        nudges: stepEval.nudges,
      );
    }

    final int resolvedPromptTokens = metrics.totalPromptTokens > 0
        ? metrics.totalPromptTokens
        : convStore.estimatedPrefixTokens(convId).clamp(1, 131072);
    yield TurnCompleted(
      promptTokens: resolvedPromptTokens,
      completionTokens: metrics.totalCompletionTokens,
      tokensPerSecond: metrics.lastTokPerSec,
      ttftMs: metrics.firstTtftMs ?? 0.0,
      peakRssBytes: metrics.peakRssBytes ??
          WebGpuGenerationStreamDecoder.defaultEstimatedPeakRssBytes,
      peakVramBytes: metrics.peakVramBytes ??
          WebGpuGenerationStreamDecoder.defaultEstimatedPeakVramBytes,
      modelId: targetModel,
      weightsFormat: metrics.weightsFormat ??
          WebGpuGenerationStreamDecoder.defaultQuantizationFormat,
    );
  }

  ({
    bool shouldBreak,
    bool shouldContinue,
    List<({String? explicitId, ClientParsedToolCall call})> calls,
    List<String> nudges,
  }) _evaluateStepToolCalls({
    required String convId,
    required int stepReqId,
    required String targetModel,
    required String stepReplyText,
    required List<WorkerToolCallItem> structuredToolCalls,
    required int malformedRetries,
    required int Function() onIncrementMalformedRetries,
    required WebGpuWorkerConversationStore convStore,
    required ClientAgenticLoopDetector loopDetector,
  }) {
    if (structuredToolCalls.isNotEmpty) {
      final List<({String? explicitId, ClientParsedToolCall call})> mapped =
          <({String? explicitId, ClientParsedToolCall call})>[
        for (final WorkerToolCallItem item in structuredToolCalls)
          if (item.name.trim().isNotEmpty)
            (
              explicitId: item.id.trim().isNotEmpty ? item.id.trim() : null,
              call: ClientParsedToolCall(
                name: item.name.trim(),
                argumentsJson: item.argumentsJson.trim().isEmpty
                    ? '{}'
                    : item.argumentsJson,
                arguments: _decodeToolArgumentsMap(item.argumentsJson),
              ),
            ),
      ];
      if (mapped.isEmpty) {
        return (
          shouldBreak: true,
          shouldContinue: false,
          calls: const <({String? explicitId, ClientParsedToolCall call})>[],
          nudges: const <String>[],
        );
      }
      final ({bool aborted, List<String> nudges}) loopEval =
          loopDetector.evaluateBatch(
        <ClientParsedToolCall>[for (final m in mapped) m.call],
      );
      return (
        shouldBreak: loopEval.aborted,
        shouldContinue: false,
        calls: mapped,
        nudges: loopEval.nudges,
      );
    }
    final ClientToolCallParseOutcome outcome =
        ClientAgenticRunHelper.extractToolCallsOutcome(stepReplyText);
    if (outcome.calls.isEmpty) {
      if (outcome.malformedBlocks.isNotEmpty && malformedRetries < 1) {
        final int attempt = onIncrementMalformedRetries();
        convStore.recordToolTurn(
          convId: convId,
          toolMsgId: 'msg_${stepReqId}_malformed_$attempt',
          toolOutputText:
              ClientAgenticRunHelper.malformedToolCallErrorObservation,
          targetModel: targetModel,
        );
        return (
          shouldBreak: false,
          shouldContinue: true,
          calls: const <({String? explicitId, ClientParsedToolCall call})>[],
          nudges: const <String>[],
        );
      }
      return (
        shouldBreak: true,
        shouldContinue: false,
        calls: const <({String? explicitId, ClientParsedToolCall call})>[],
        nudges: const <String>[],
      );
    }
    final ({bool aborted, List<String> nudges}) loopEval =
        loopDetector.evaluateBatch(outcome.calls);
    return (
      shouldBreak: loopEval.aborted,
      shouldContinue: false,
      calls: <({String? explicitId, ClientParsedToolCall call})>[
        for (final ClientParsedToolCall c in outcome.calls)
          (explicitId: null, call: c),
      ],
      nudges: loopEval.nudges,
    );
  }

  void _recordLoopNudges({
    required WebGpuWorkerConversationStore convStore,
    required String convId,
    required int stepReqId,
    required String targetModel,
    required List<String> nudges,
  }) {
    for (int i = 0; i < nudges.length; i++) {
      convStore.recordToolTurn(
        convId: convId,
        toolMsgId: 'msg_${stepReqId}_nudge_${i + 1}',
        toolOutputText: nudges[i],
        targetModel: targetModel,
      );
    }
  }

  Stream<TurnEvent> _streamSingleAgenticGenerationStep({
    required int step,
    required int stepReqId,
    required String convId,
    required String baseMessageId,
    required String targetModel,
    required double temperature,
    required double topP,
    int? topK,
    required int maxTokens,
    int? seed,
    bool? enableThinking,
    int? reasoningBudget,
    String? systemPrompt,
    required bool appendInitialStep,
    required WebGpuWorkerConversationStore convStore,
    bool Function(int stepRequestId)? isStepPaused,
    required Future<void> Function(int stepRequestId) waitIfPaused,
    required void Function({
      required StreamController<TurnEvent> eventController,
      required int promptTokens,
      required int completionTokens,
      required double tokPerSec,
      required double ttftMs,
      required double itlMs,
    }) onEmitLiveStats,
    required StringBuffer stepReplyText,
    required List<WorkerToolCallItem> stepStructuredCalls,
    required _AgenticTurnMetrics metrics,
  }) async* {
    final String stepHistoryId =
        step == 0 ? baseMessageId : '${baseMessageId}_step_${step + 1}';
    final bool appendToExisting = appendInitialStep || step > 0;
    final List<WorkerChatMessage> historyMessages =
        WebGpuWorkerProtocol.buildWorkerChatMessages(
      convStore.history[convId] ?? const <Map<String, String>>[],
      stepReqId,
    );
    final String? cleanSystem = systemPrompt?.trim();
    final bool prependSystem = cleanSystem != null &&
        cleanSystem.isNotEmpty &&
        (historyMessages.isEmpty ||
            historyMessages.first.role != WorkerChatRole.system);
    final List<WorkerChatMessage> workerMessages = prependSystem
        ? <WorkerChatMessage>[
            WorkerChatMessage.text(
              id: 'msg_${stepReqId}_system',
              role: WorkerChatRole.system,
              text: cleanSystem,
            ),
            ...historyMessages,
          ]
        : historyMessages;
    final String workerSessionId = convStore.resolveWorkerSessionId(convId);

    await for (final TurnEvent event in streamGenerationTurn(
      requestId: stepReqId,
      workerMessages: workerMessages,
      temperature: temperature,
      topP: topP,
      topK: topK,
      maxTokens: maxTokens,
      seed: seed,
      enableThinking: enableThinking,
      reasoningBudget: reasoningBudget,
      clientHandlesToolCalls: true,
      sessionId: workerSessionId,
      onEmitLiveStats: onEmitLiveStats,
      onFlushPartial: !appendToExisting
          ? (WebGpuGenerationStreamDecoder decoder) {
              convStore.upsertStreamingAssistantPartial(
                convId: convId,
                messageId: baseMessageId,
                targetModel: targetModel,
                decoder: decoder,
              );
            }
          : null,
      isPaused: isStepPaused != null ? () => isStepPaused(stepReqId) : null,
      waitIfPaused: () => waitIfPaused(stepReqId),
      onFinish: (WebGpuGenerationStreamDecoder decoder) {
        if (decoder.structuredToolCalls.isNotEmpty) {
          stepStructuredCalls.addAll(decoder.structuredToolCalls);
        }
        convStore.recordAssistantReply(
          convId: convId,
          messageId: baseMessageId,
          targetModel: targetModel,
          decoder: decoder,
          historyMessageId:
              appendInitialStep && step == 0 ? null : stepHistoryId,
          appendToTrajectoryNode: appendToExisting,
        );
      },
    )) {
      if (event is TextDelta) {
        stepReplyText.write(event.text);
        yield event;
      } else if (event is TurnCompleted) {
        metrics.recordCompletion(event);
      } else {
        yield event;
      }
    }
  }

  Stream<TurnEvent> _streamStepToolCalls({
    required String convId,
    required String turnId,
    required String baseMessageId,
    required int stepReqId,
    required String targetModel,
    required WebGpuWorkerConversationStore convStore,
    required List<({String? explicitId, ClientParsedToolCall call})> toolCalls,
    required Set<String>? enabledTools,
    required int Function() nextCallSeq,
    required bool Function() isTurnAborted,
    required bool Function(String toolName) requiresApproval,
    required Future<ApprovalDecision> Function(
      String approvalId,
      String toolName,
    ) awaitApproval,
    required Future<Map<String, Object?>> Function(
      String toolName,
      Map<String, Object?> params,
    ) executeToolCall,
    required ClientAgenticLoopDetector loopDetector,
    required void Function() onDeniedOrAborted,
  }) async* {
    for (final ({String? explicitId, ClientParsedToolCall call}) entry
        in toolCalls) {
      final ClientParsedToolCall call = entry.call;
      if (isTurnAborted()) {
        onDeniedOrAborted();
        return;
      }
      final int seq = nextCallSeq();
      final String callId = entry.explicitId ?? '${turnId}_tool_$seq';
      if (!EffectiveToolFilter.isToolAllowed(call.name, enabledTools)) {
        final String disabledJson =
            EffectiveToolFilter.disabledToolErrorJson(call.name);
        yield ToolCallStarted(
          callId: callId,
          toolName: call.name,
          argumentsJson: call.argumentsJson,
        );
        yield ToolCallCompleted(
          callId: callId,
          succeeded: false,
          resultPreview: disabledJson,
          duration: Duration.zero,
        );
        convStore.recordToolTurn(
          convId: convId,
          toolMsgId: 'msg_${stepReqId}_tool_$seq',
          toolOutputText: ClientAgenticRunHelper.formatToolResponseObservation(
            call.name,
            disabledJson,
          ),
          targetModel: targetModel,
          assistantMessageId: baseMessageId,
          toolCallId: callId,
          toolName: call.name,
          argumentsJson: call.argumentsJson,
          isError: true,
          duration: Duration.zero,
        );
        continue;
      }
      if (requiresApproval(call.name)) {
        yield ToolApprovalRequested(
          approvalId: callId,
          toolName: call.name,
          formattedArguments: call.argumentsJson,
        );
        final ApprovalDecision decision =
            await awaitApproval(callId, call.name);
        if (decision != ApprovalDecision.allowOnce &&
            decision != ApprovalDecision.allowConversation) {
          final String deniedJson = jsonEncode(<String, Object?>{
            'status': 'error',
            'code': 'permission_denied',
            'tool': call.name,
            'error': "Tool '${call.name}' execution denied by user.",
          });
          yield ToolCallStarted(
            callId: callId,
            toolName: call.name,
            argumentsJson: call.argumentsJson,
          );
          yield ToolCallCompleted(
            callId: callId,
            succeeded: false,
            resultPreview: deniedJson,
            duration: Duration.zero,
          );
          convStore.recordToolTurn(
            convId: convId,
            toolMsgId: 'msg_${stepReqId}_tool_$seq',
            toolOutputText:
                ClientAgenticRunHelper.formatToolResponseObservation(
              call.name,
              deniedJson,
            ),
            targetModel: targetModel,
            assistantMessageId: baseMessageId,
            toolCallId: callId,
            toolName: call.name,
            argumentsJson: call.argumentsJson,
            isError: true,
            duration: Duration.zero,
          );
          continue;
        }
      }
      if (isTurnAborted()) {
        onDeniedOrAborted();
        return;
      }
      yield ToolCallStarted(
        callId: callId,
        toolName: call.name,
        argumentsJson: call.argumentsJson,
      );
      final Stopwatch sw = Stopwatch()..start();
      final Map<String, Object?> execMap =
          await executeToolCall(call.name, call.arguments);
      sw.stop();
      final bool succeeded = execMap['status'] != 'error';
      if (succeeded && ClientAgenticLoopDetector.isMutatingTool(call.name)) {
        loopDetector.recordMutation();
      }
      final String outputJson = jsonEncode(execMap);
      yield ToolCallCompleted(
        callId: callId,
        succeeded: succeeded,
        resultPreview: outputJson,
        duration: sw.elapsed,
      );
      convStore.recordToolTurn(
        convId: convId,
        toolMsgId: 'msg_${stepReqId}_tool_$seq',
        toolOutputText: ClientAgenticRunHelper.formatToolResponseObservation(
          call.name,
          outputJson,
        ),
        targetModel: targetModel,
        assistantMessageId: baseMessageId,
        toolCallId: callId,
        toolName: call.name,
        argumentsJson: call.argumentsJson,
        isError: !succeeded,
        duration: sw.elapsed,
      );
    }
  }

  Stream<TurnEvent> streamGenerationTurn({
    required int requestId,
    required List<WorkerChatMessage> workerMessages,
    required double temperature,
    required double topP,
    int? topK,
    required int maxTokens,
    int? seed,
    bool? enableThinking,
    int? reasoningBudget,
    bool? clientHandlesToolCalls,
    String? sessionId,
    required void Function({
      required StreamController<TurnEvent> eventController,
      required int promptTokens,
      required int completionTokens,
      required double tokPerSec,
      required double ttftMs,
      required double itlMs,
    }) onEmitLiveStats,
    void Function(WebGpuGenerationStreamDecoder decoder)? onTokenDelta,
    void Function(WebGpuGenerationStreamDecoder decoder)? onFlushPartial,
    bool Function()? isPaused,
    Future<void> Function()? waitIfPaused,
    required void Function(WebGpuGenerationStreamDecoder decoder) onFinish,
  }) async* {
    final StreamController<TurnEvent> eventController =
        StreamController<TurnEvent>();
    final int estimatedPromptTokens =
        WebGpuWorkerProtocol.estimatePromptTokens(workerMessages);
    final WebGpuGenerationStreamDecoder decoder = WebGpuGenerationStreamDecoder(
      requestId: requestId,
      promptTokens: estimatedPromptTokens,
    );
    StreamSubscription<Map<String, dynamic>>? sub;
    Timer? checkpointTimer;
    bool hasDirtyPartial = false;
    bool stepFinished = false;

    void cancelCheckpointTimer() {
      checkpointTimer?.cancel();
      checkpointTimer = null;
    }

    void flushDirtyPartialNow() {
      cancelCheckpointTimer();
      if (!hasDirtyPartial || stepFinished) return;
      hasDirtyPartial = false;
      onFlushPartial?.call(decoder);
    }

    void markPartialDirty() {
      if (onFlushPartial == null || stepFinished) return;
      hasDirtyPartial = true;
      if (checkpointTimer?.isActive ?? false) return;
      checkpointTimer = Timer(
        streamingCheckpointInterval,
        flushDirtyPartialNow,
      );
    }

    try {
      sub = transport.responses.listen(
        (Map<String, dynamic> msg) => _handleWorkerResponseMessage(
          msg: msg,
          requestId: requestId,
          eventController: eventController,
          decoder: decoder,
          onEmitLiveStats: onEmitLiveStats,
          onTokenDelta: (WebGpuGenerationStreamDecoder d) {
            onTokenDelta?.call(d);
            markPartialDirty();
          },
          onFinish: (WebGpuGenerationStreamDecoder d) {
            stepFinished = true;
            hasDirtyPartial = false;
            cancelCheckpointTimer();
            onFinish(d);
          },
        ),
      );

      await transport.sendRequestJson(
        WebGpuWorkerProtocol.buildGeneratePayload(
          requestId: requestId,
          messages: workerMessages,
          temperature: temperature,
          topP: topP,
          topK: topK,
          maxTokens: maxTokens,
          seed: seed,
          enableThinking: enableThinking,
          reasoningBudget: reasoningBudget,
          clientHandlesToolCalls: clientHandlesToolCalls,
          sessionId: sessionId,
        ),
      );

      await for (final TurnEvent event in eventController.stream) {
        if (waitIfPaused != null &&
            (event is TextDelta || event is ReasoningDelta)) {
          if (isPaused?.call() ?? false) {
            flushDirtyPartialNow();
          }
          await waitIfPaused();
        }
        yield event;
      }
    } finally {
      if (hasDirtyPartial && !stepFinished) {
        flushDirtyPartialNow();
      } else {
        cancelCheckpointTimer();
      }
      await cancelSubscriptionSafely(sub, tag: 'WebGpuWorkerChatOrchestrator');
      if (!eventController.isClosed) {
        if (eventController.hasListener) {
          await eventController.close();
        } else {
          unawaited(eventController.close());
        }
      }
    }
  }

  void _handleWorkerResponseMessage({
    required Map<String, dynamic> msg,
    required int requestId,
    required StreamController<TurnEvent> eventController,
    required WebGpuGenerationStreamDecoder decoder,
    required void Function({
      required StreamController<TurnEvent> eventController,
      required int promptTokens,
      required int completionTokens,
      required double tokPerSec,
      required double ttftMs,
      required double itlMs,
    }) onEmitLiveStats,
    void Function(WebGpuGenerationStreamDecoder decoder)? onTokenDelta,
    required void Function(WebGpuGenerationStreamDecoder decoder) onFinish,
  }) {
    if (eventController.isClosed) return;
    final int? msgReqId = (msg['request_id'] as num?)?.toInt();
    if (msgReqId != null && msgReqId != requestId) return;

    final bool isTelemetry = decoder.tryHandleRawTelemetry(
      msg,
      onEmitLiveStats: (pTokens, cTokens, tokPerSec, ttftMs, itlMs) {
        onEmitLiveStats(
          eventController: eventController,
          promptTokens: pTokens,
          completionTokens: cTokens,
          tokPerSec: tokPerSec,
          ttftMs: ttftMs,
          itlMs: itlMs,
        );
      },
    );
    if (isTelemetry || WebGpuGlobalEventDispatcher.isOverlayMessage(msg)) {
      return;
    }

    try {
      final WorkerResponseMessage parsed = WorkerResponseMessage.fromJson(msg);
      switch (parsed) {
        case WorkerResponseInitResult(
            :final bool success,
            :final String? error,
          ):
          if (!success) {
            eventController.add(
              TurnFailed(error ?? 'WebGPU engine initialization failed'),
            );
            eventController.close();
          }
        case WorkerResponseTokenChunk():
          decoder.handleTokenChunk(
            parsed,
            onEvent: eventController.add,
            onEmitLiveStats: (pTokens, cTokens, tokPerSec, ttftMs, itlMs) {
              onEmitLiveStats(
                eventController: eventController,
                promptTokens: pTokens,
                completionTokens: cTokens,
                tokPerSec: tokPerSec,
                ttftMs: ttftMs,
                itlMs: itlMs,
              );
            },
          );
          onTokenDelta?.call(decoder);
        case WorkerResponseToolCalls():
          decoder.handleToolCalls(parsed);
        case WorkerResponseFinish():
          final TurnCompleted completion = decoder.handleFinish();
          onFinish(decoder);
          eventController.add(completion);
          eventController.close();
        case WorkerResponseError(:final String error):
          decoder.stopwatch.stop();
          eventController.add(TurnFailed(error));
          eventController.close();
        default:
          break;
      }
    } catch (err, stackTrace) {
      debugPrint(
        'Ignored unrecognized worker generation event: $err\n$stackTrace',
      );
    }
  }
}

final class _AgenticTurnMetrics {
  int totalPromptTokens = 0;
  int totalCompletionTokens = 0;
  double? firstTtftMs;
  double lastTokPerSec = 0.0;
  String? weightsFormat;
  int? peakRssBytes;
  int? peakVramBytes;

  void recordCompletion(TurnCompleted event) {
    totalPromptTokens += event.promptTokens;
    totalCompletionTokens += event.completionTokens;
    if (event.tokensPerSecond > 0) {
      lastTokPerSec = event.tokensPerSecond;
    }
    if (firstTtftMs == null && event.ttftMs > 0) {
      firstTtftMs = event.ttftMs;
    }
    if (event.weightsFormat != null && event.weightsFormat!.isNotEmpty) {
      weightsFormat = event.weightsFormat;
    }
    if (event.peakRssBytes != null &&
        event.peakRssBytes! > (peakRssBytes ?? 0)) {
      peakRssBytes = event.peakRssBytes;
    }
    if (event.peakVramBytes != null &&
        event.peakVramBytes! > (peakVramBytes ?? 0)) {
      peakVramBytes = event.peakVramBytes;
    }
  }
}
