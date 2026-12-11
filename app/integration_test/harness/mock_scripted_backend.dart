import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:ferrislm_app/src/core/constants/app_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service.dart';
import '../../test/helpers/mock_backend_service.dart';
import '../../test/helpers/mock_inference_script.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/features/mcp/mcp_models.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart'
    hide McpRpcDirection, McpRpcLogEntry;

import '../constants/scenario_constants.dart';
import '../models/scenario_event.dart';
import '../models/scripted_scenario.dart';
import 'virtual_clock.dart';

/// Scripted mock backend replaying declarative scenario events.
class MockScriptedBackend implements BackendService {
  static const BranchId _kMainBranch = BranchId(field0: 'main');
  static const List<BranchId> _kMainBranchOnly = <BranchId>[_kMainBranch];

  final ScriptedScenario? scenario;
  final VirtualClock clock;
  final List<ConversationSummary> _conversations = <ConversationSummary>[];
  final List<String> recordedCalls = <String>[];

  /// Store of record for message history, projected from the replayed scripted turns.
  final Map<String, List<TrajectoryMessage>> _trajectories =
      <String, List<TrajectoryMessage>>{};

  /// Persisted session state round-tripped in memory for the lifetime of the harness.
  SessionState? _sessionState;

  /// Scripted model catalogue shared with [MockBackendService].
  final List<ModelCatalogueEntry> _catalogue =
      MockBackendService.defaultCatalogue();

  int _messageCounter = 0;
  ExecutionPath activeExecutionPath;
  bool isStopped = false;
  String? lastApprovedId;
  ApprovalDecision? lastDecision;

  MockScriptedBackend({
    this.scenario,
    VirtualClock? clock,
    ExecutionPath? executionPath,
  })  : clock = clock ?? VirtualClock(),
        activeExecutionPath = executionPath ??
            _mapExecutionPath(scenario?.executionPath ?? 'mock') {
    _initConversations();
  }

  void _initConversations() {
    if (scenario == null) return;
    for (final c in scenario!.initialConversations) {
      final id = c['id']?.toString() ?? 'conv_0';
      final title = c['title']?.toString() ?? 'Conversation';
      final preset = c['preset']?.toString() ?? 'default';
      _conversations.add(
        ConversationSummary(
          id: ConversationId(field0: id),
          title: title,
          createdAt: BigInt.from(clock.millisecondsSinceEpoch ~/ 1000),
          updatedAt: BigInt.from(clock.millisecondsSinceEpoch ~/ 1000),
          messageCount: BigInt.zero,
          activeBranch: const BranchId(field0: 'main'),
          preset: PresetId(field0: preset),
        ),
      );
    }
  }

  static ExecutionPath _mapExecutionPath(String path) {
    switch (path) {
      case ScenarioConstants.execCpuReference:
        return ExecutionPath.cpuReference;
      case ScenarioConstants.execGpuVulkan:
        return ExecutionPath.gpuVulkan;
      case ScenarioConstants.execRemote:
        return ExecutionPath.remote;
      default:
        return ExecutionPath.mock;
    }
  }

  @override
  Future<void> init(AppConfig config) async {
    recordedCalls.add('init');
  }

  @override
  Future<BackendCaps> getCapabilities() async {
    recordedCalls.add('getCapabilities');
    return BackendCaps(
      supportsReasoning: true,
      supportsTools: true,
      maxContextLength: AppConstants.defaultMaxContextLength,
      executionPath: activeExecutionPath,
    );
  }

  @override
  Future<List<ConversationSummary>> listConversations(Page page) async {
    recordedCalls.add('listConversations');
    final start = page.offset.toInt();
    final count = page.limit.toInt();
    if (start >= _conversations.length) return <ConversationSummary>[];
    return _conversations.skip(start).take(count).toList();
  }

  @override
  Future<String> createConversation(String preset) async {
    recordedCalls.add('createConversation:$preset');
    final id = 'conv_${clock.millisecondsSinceEpoch}';
    final summary = ConversationSummary(
      id: ConversationId(field0: id),
      title: 'Conversation $id',
      createdAt: BigInt.from(clock.millisecondsSinceEpoch ~/ 1000),
      updatedAt: BigInt.from(clock.millisecondsSinceEpoch ~/ 1000),
      messageCount: BigInt.zero,
      activeBranch: const BranchId(field0: 'main'),
      preset: PresetId(field0: preset),
    );
    _conversations.insert(0, summary);
    return id;
  }

  @override
  Future<ConversationSummary> getConversation(String id) async {
    recordedCalls.add('getConversation:$id');
    return _conversations.firstWhere(
      (c) => c.id.field0 == id,
      orElse: () => ConversationSummary(
        id: ConversationId(field0: id),
        title: 'Conversation $id',
        createdAt: BigInt.from(clock.millisecondsSinceEpoch ~/ 1000),
        updatedAt: BigInt.from(clock.millisecondsSinceEpoch ~/ 1000),
        messageCount: BigInt.zero,
        activeBranch: const BranchId(field0: 'main'),
        preset: const PresetId(field0: 'default'),
      ),
    );
  }

  @override
  Future<void> deleteConversation(String id) async {
    recordedCalls.add('deleteConversation:$id');
    _conversations.removeWhere((c) => c.id.field0 == id);
    _trajectories.remove(id);
  }

  @override
  Future<void> renameConversation(String id, String title) async {
    recordedCalls.add('renameConversation:$id:$title');
    final int idx = _conversations.indexWhere((c) => c.id.field0 == id);
    if (idx != -1) {
      final ConversationSummary old = _conversations[idx];
      _conversations[idx] = ConversationSummary(
        id: old.id,
        title: title,
        createdAt: old.createdAt,
        updatedAt: BigInt.from(clock.millisecondsSinceEpoch ~/ 1000),
        messageCount: old.messageCount,
        activeBranch: old.activeBranch,
        preset: old.preset,
      );
    }
  }

  @override
  Future<String> forkConversation({
    required String id,
    String? fromMessageId,
    String? title,
  }) async {
    recordedCalls.add('forkConversation:$id:$fromMessageId');
    _messageCounter += 1;
    final newId = 'conv_fork_${clock.millisecondsSinceEpoch}_$_messageCounter';
    final parent = _conversations.firstWhere(
      (c) => c.id.field0 == id,
      orElse: () => ConversationSummary(
        id: ConversationId(field0: id),
        title: 'Conversation $id',
        createdAt: BigInt.from(clock.millisecondsSinceEpoch ~/ 1000),
        updatedAt: BigInt.from(clock.millisecondsSinceEpoch ~/ 1000),
        messageCount: BigInt.zero,
        activeBranch: _kMainBranch,
        preset: const PresetId(field0: 'default'),
      ),
    );
    _conversations.insert(
      0,
      ConversationSummary(
        id: ConversationId(field0: newId),
        title: title ?? 'Fork: ${parent.title}',
        createdAt: BigInt.from(clock.millisecondsSinceEpoch ~/ 1000),
        updatedAt: BigInt.from(clock.millisecondsSinceEpoch ~/ 1000),
        messageCount: BigInt.zero,
        activeBranch: _kMainBranch,
        preset: parent.preset,
      ),
    );
    return newId;
  }

  @override
  Future<void> setBranch(String conv, String branch) async {
    recordedCalls.add('setBranch:$conv:$branch');
  }

  @override
  Stream<TurnEvent> send(String conv, UserInput input) {
    recordedCalls.add('send:$conv:${input.text}');
    isStopped = false;
    _recordUserMessage(conv, input.text, input.attachments);
    return _replay(conv, _turnForPrompt(input.text));
  }

  @override
  Stream<TurnEvent> regenerate(String conv, String msg) {
    recordedCalls.add('regenerate:$conv:$msg');
    isStopped = false;
    return _replay(
      conv,
      scenario?.turns.isNotEmpty ?? false ? scenario!.turns.last : null,
    );
  }

  @override
  Stream<TurnEvent> editAndBranch(String conv, String msg, String text) {
    recordedCalls.add('editAndBranch:$conv:$msg:$text');
    isStopped = false;
    _recordUserMessage(conv, text, const <AttachmentRef>[]);
    return _replay(conv, _turnForPrompt(text));
  }

  /// Finds the scripted turn whose prompt matches [prompt], if any.
  ScenarioTurn? _turnForPrompt(String prompt) {
    final turns = scenario?.turns ?? const <ScenarioTurn>[];
    if (turns.isEmpty) return null;
    for (final turn in turns) {
      if (turn.promptText == prompt) return turn;
    }
    return turns.first;
  }

  /// Replays the scripted events of [turn] as typed turn events and records the
  /// resulting assistant message in the [conv] trajectory once the replay ends.
  Stream<TurnEvent> _replay(String conv, ScenarioTurn? turn) async* {
    if (turn == null) return;
    final replayed = <ScenarioEvent>[];
    for (final event in turn.events) {
      if (isStopped) break;
      replayed.add(event);
      yield _toTurnEvent(event);
    }
    _recordAssistantMessage(conv, replayed, stopped: isStopped);
  }

  BigInt _clockSecs() => BigInt.from(
      clock.millisecondsSinceEpoch ~/ Duration.millisecondsPerSecond);

  String _nextMessageId(String suffix) {
    _messageCounter += 1;
    return 'msg_scripted_${_messageCounter}_$suffix';
  }

  void _recordUserMessage(
    String conv,
    String text,
    List<AttachmentRef> attachments,
  ) {
    _trajectories.putIfAbsent(conv, () => <TrajectoryMessage>[]).add(
          TrajectoryMessage(
            id: MessageId(field0: _nextMessageId('user')),
            role: Role.user,
            content: <ContentPart>[ContentPart.text(text)],
            createdAtSecs: _clockSecs(),
            model: null,
            completionTokenCount: null,
            stats: null,
            executionStatus: null,
            attachments: attachments,
            siblingBranches: _kMainBranchOnly,
            activeSiblingIndex: BigInt.zero,
            effectiveTokens: 0,
          ),
        );
  }

  /// Projects the replayed scripted [events] into one persisted assistant message.
  void _recordAssistantMessage(
    String conv,
    List<ScenarioEvent> events, {
    required bool stopped,
  }) {
    final content = <ContentPart>[];
    final reasoning = StringBuffer();
    final text = StringBuffer();
    var toolCallCount = 0;
    var completionTokens = 0;
    ScenarioEvent? done;
    var failed = false;
    for (final event in events) {
      switch (event.type) {
        case ScenarioConstants.eventReasoning:
          reasoning.write(event.reasoningChunk ?? event.text ?? '');
        case ScenarioConstants.eventDelta:
          text.write(event.text ?? '');
          completionTokens += 1;
        case ScenarioConstants.eventToolCall:
          toolCallCount += 1;
          content.add(
            ContentPart.toolCall(
              id: ToolCallId(field0: event.toolId ?? ''),
              name: event.toolName ?? '',
              arguments: event.toolArguments ?? '',
            ),
          );
        case ScenarioConstants.eventToolResult:
          content.add(
            ContentPart.toolResult(
              id: ToolCallId(field0: event.toolId ?? ''),
              output: event.toolResult ?? '',
              isError: false,
            ),
          );
        case ScenarioConstants.eventDone:
          done = event;
        case ScenarioConstants.eventError:
          failed = true;
      }
    }
    if (reasoning.isNotEmpty) {
      content.insert(0, ContentPart.reasoning(reasoning.toString()));
    }
    if (text.isNotEmpty) {
      content.add(ContentPart.text(text.toString()));
    }
    final TurnExecutionStatus status;
    if (failed) {
      status = TurnExecutionStatus.failed;
    } else if (stopped) {
      status = TurnExecutionStatus.stoppedByUser;
    } else if (done != null) {
      status = TurnExecutionStatus.completed;
    } else {
      status = TurnExecutionStatus.streaming;
    }
    _trajectories.putIfAbsent(conv, () => <TrajectoryMessage>[]).add(
          TrajectoryMessage(
            id: MessageId(field0: _nextMessageId('assistant')),
            role: Role.assistant,
            content: content,
            createdAtSecs: _clockSecs(),
            model: activeExecutionPath.name,
            completionTokenCount: completionTokens,
            stats: done == null
                ? null
                : TurnStats(
                    ttftMs: done.ttftMs ?? 0.0,
                    decodeTokS: done.tokensPerSecond ?? 0.0,
                    totalDurationMs: done.ttftMs ?? 0.0,
                    toolCallCount: toolCallCount,
                    tokensGenerated: completionTokens,
                    promptTokens: 0,
                  ),
            executionStatus: status,
            attachments: const <AttachmentRef>[],
            siblingBranches: _kMainBranchOnly,
            activeSiblingIndex: BigInt.zero,
            effectiveTokens: completionTokens,
          ),
        );
  }

  @override
  Future<TrajectoryPage> loadMessagesPage(
    String conv, {
    int? beforeIndex,
    required int limit,
  }) async {
    recordedCalls.add('loadMessagesPage:$conv:$beforeIndex:$limit');
    final all = _trajectories[conv] ?? const <TrajectoryMessage>[];
    final total = all.length;
    final effectiveLimit = limit < 1 ? 1 : limit;
    final end = (beforeIndex ?? total).clamp(0, total);
    final start = end - effectiveLimit < 0 ? 0 : end - effectiveLimit;
    final anchors = <HumanPromptAnchor>[];
    var turnNumber = 0;
    for (var i = 0; i < all.length; i++) {
      final m = all[i];
      if (m.role != Role.user) continue;
      turnNumber += 1;
      final firstText = m.content.whereType<ContentPart_Text>().firstOrNull;
      anchors.add(
        HumanPromptAnchor(
          messageId: m.id,
          turnNumber: turnNumber,
          messageIndex: BigInt.from(i),
          snippet: firstText?.field0 ?? '',
          followingToolSteps: 0,
        ),
      );
    }
    return TrajectoryPage(
      messages: all.sublist(start, end),
      totalMessages: BigInt.from(total),
      startIndex: BigInt.from(start),
      endIndex: BigInt.from(end),
      hasOlder: start > 0,
      humanPromptAnchors: anchors,
      totalTokens: all
          .sublist(start, end)
          .fold<int>(0, (sum, m) => sum + m.effectiveTokens),
    );
  }

  @override
  Future<TrajectoryMessage?> loadMessageFullPayload(
    String conv,
    String messageId,
  ) async {
    recordedCalls.add('loadMessageFullPayload:$conv:$messageId');
    final all = _trajectories[conv] ?? const <TrajectoryMessage>[];
    return all.where((m) => m.id.field0 == messageId).firstOrNull;
  }

  @override
  Future<SessionState?> getSessionState() async {
    recordedCalls.add('getSessionState');
    return _sessionState;
  }

  @override
  Future<void> putSessionState(SessionState state) async {
    recordedCalls.add('putSessionState:${state.activeConversationId?.field0}');
    _sessionState = state;
  }

  @override
  Future<List<ModelCatalogueEntry>> listModels() async {
    recordedCalls.add('listModels');
    return List<ModelCatalogueEntry>.unmodifiable(_catalogue);
  }

  /// Converts a declarative fixture event into a [TurnEvent].
  ///
  /// Throws [ArgumentError] on unknown event tags so malformed fixtures fail
  /// loudly rather than silently replaying a shorter stream.
  TurnEvent _toTurnEvent(ScenarioEvent event) {
    switch (event.type) {
      case ScenarioConstants.eventDelta:
        return TextDelta(event.text ?? '');
      case ScenarioConstants.eventReasoning:
        return ReasoningDelta(event.reasoningChunk ?? event.text ?? '');
      case ScenarioConstants.eventToolCall:
        return ToolCallStarted(
          callId: event.toolId ?? '',
          toolName: event.toolName ?? '',
          argumentsJson: event.toolArguments ?? '',
        );
      case ScenarioConstants.eventToolResult:
        return ToolCallCompleted(
          callId: event.toolId ?? '',
          succeeded: true,
          resultPreview: event.toolResult ?? '',
          duration: Duration(milliseconds: event.durationMs ?? 0),
        );
      case ScenarioConstants.eventApprovalRequest:
        return ToolApprovalRequested(
          approvalId: event.approvalId ?? '',
          toolName: event.toolName ?? '',
          formattedArguments: event.toolArguments ?? '',
        );
      case ScenarioConstants.eventStats:
        return TurnStatsSampled(
          tokensPerSecond: event.tokensPerSecond ?? 0.0,
          ttftMs: event.ttftMs ?? 0.0,
          interTokenLatencyMs: 0.0,
        );
      case ScenarioConstants.eventDone:
        return TurnCompleted(
          promptTokens: 0,
          completionTokens: 0,
          tokensPerSecond: event.tokensPerSecond ?? 0.0,
          ttftMs: event.ttftMs ?? 0.0,
        );
      case ScenarioConstants.eventError:
        return TurnFailed(event.errorMessage ?? '');
      default:
        throw ArgumentError.value(
          event.type,
          'event.type',
          'Unknown scripted scenario event tag',
        );
    }
  }

  @override
  Future<void> stop(String turn) async {
    recordedCalls.add('stop:$turn');
    isStopped = true;
  }

  @override
  Future<void> respondToApproval(String id, ApprovalDecision decision) async {
    recordedCalls.add('respondToApproval:$id:$decision');
    lastApprovedId = id;
    lastDecision = decision;
  }

  @override
  Stream<DownloadProgress> downloadModel(String id) async* {
    recordedCalls.add('downloadModel:$id');
    yield DownloadProgress.downloading(
      doneBytes: BigInt.from(500000000),
      totalBytes: BigInt.from(1000000000),
      bytesPerS: 25000000.0,
      etaSecs: BigInt.from(20),
    );
  }

  @override
  Future<bool> cancelDownload(String id) async {
    recordedCalls.add('cancelDownload:$id');
    return true;
  }

  @override
  Future<void> deleteModel(String id) async {
    recordedCalls.add('deleteModel:$id');
  }

  @override
  Future<Uint8List> exportConversation(String conv, ExportFormat fmt) async {
    recordedCalls.add('exportConversation:$conv:$fmt');
    final text = fmt == ExportFormat.jsonl
        ? '{"conversation_id": "$conv", "messages": []}'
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
          turnTokensIn = m.effectiveTokens;
        } else {
          convTokensOut += m.effectiveTokens;
          turnTokensOut = m.effectiveTokens;
        }
      }
    }
    final turnTokensTotal = turnTokensIn + turnTokensOut;
    final convTokensTotal = convTokensIn + convTokensOut;
    yield StatsFrame(
      tokensPerSecond: MockInferenceTiming.reportedTokensPerSecond,
      ttftMs: MockInferenceTiming.reportedTtftMs,
      interTokenLatencyMs: MockInferenceTiming.reportedInterTokenLatencyMs,
      interTokenLatencyP50Ms: MockInferenceTiming.reportedInterTokenLatencyMs,
      interTokenLatencyP95Ms: MockInferenceTiming.reportedInterTokenLatencyMs,
      prefillTokensPerSecond: MockInferenceTiming.reportedTokensPerSecond,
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

  final Map<String, TurnQueueController> _queues =
      <String, TurnQueueController>{};

  @override
  Future<List<ConversationSearchResult>> searchConversations(
    String query, {
    int limit = 50,
  }) async {
    recordedCalls.add('searchConversations:$query');
    final q = query.toLowerCase().trim();
    if (q.isEmpty) return <ConversationSearchResult>[];
    final results = <ConversationSearchResult>[];
    for (final conv in _conversations) {
      final title = conv.title;
      final matchIdx = title.toLowerCase().indexOf(q);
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
  Future<int> queueMessage(String conv, QueuedMessageItem item) async {
    recordedCalls.add('queueMessage:$conv:${item.queueId}');
    final controller = _queues.putIfAbsent(
      conv,
      () => TurnQueueController(
        conversationId: ConversationId(field0: conv),
        items: <QueuedMessageItem>[],
        state: QueueState.active,
      ),
    );
    final updatedItems = List<QueuedMessageItem>.from(controller.items)
      ..add(item);
    _queues[conv] = TurnQueueController(
      conversationId: controller.conversationId,
      items: updatedItems,
      state: controller.state,
    );
    return updatedItems.length;
  }

  @override
  Future<TurnQueueController> getQueue(String conv) async {
    recordedCalls.add('getQueue:$conv');
    return _queues.putIfAbsent(
      conv,
      () => TurnQueueController(
        conversationId: ConversationId(field0: conv),
        items: <QueuedMessageItem>[],
        state: QueueState.active,
      ),
    );
  }

  @override
  Future<QueuedMessageItem?> removeQueuedMessage(
      String conv, String queueId) async {
    recordedCalls.add('removeQueuedMessage:$conv:$queueId');
    final controller = _queues[conv];
    if (controller == null) return null;
    final idx = controller.items.indexWhere((it) => it.queueId == queueId);
    if (idx < 0) return null;
    final removed = controller.items[idx];
    final updated = List<QueuedMessageItem>.from(controller.items)
      ..removeAt(idx);
    _queues[conv] = TurnQueueController(
      conversationId: controller.conversationId,
      items: updated,
      state: controller.state,
    );
    return removed;
  }

  @override
  Future<bool> reorderQueue(String conv, int fromIndex, int toIndex) async {
    recordedCalls.add('reorderQueue:$conv:$fromIndex->$toIndex');
    final controller = _queues[conv];
    if (controller == null) return false;
    if (fromIndex < 0 || fromIndex >= controller.items.length) return false;
    final updated = List<QueuedMessageItem>.from(controller.items);
    final item = updated.removeAt(fromIndex);
    final target = toIndex > fromIndex ? toIndex - 1 : toIndex;
    final clamped = target.clamp(0, updated.length);
    updated.insert(clamped, item);
    _queues[conv] = TurnQueueController(
      conversationId: controller.conversationId,
      items: updated,
      state: controller.state,
    );
    return true;
  }

  @override
  Future<bool> editQueuedMessage(
    String conv,
    String queueId,
    String newText,
    List<String> newAttachments,
  ) async {
    recordedCalls.add('editQueuedMessage:$conv:$queueId');
    final controller = _queues[conv];
    if (controller == null) return false;
    final idx = controller.items.indexWhere((it) => it.queueId == queueId);
    if (idx < 0) return false;
    final old = controller.items[idx];
    final edited = QueuedMessageItem(
      queueId: old.queueId,
      kind: old.kind,
      promptText: newText,
      attachmentIds: newAttachments,
      createdAtMs: old.createdAtMs,
    );
    final updated = List<QueuedMessageItem>.from(controller.items)
      ..[idx] = edited;
    _queues[conv] = TurnQueueController(
      conversationId: controller.conversationId,
      items: updated,
      state: controller.state,
    );
    return true;
  }

  @override
  Future<void> pauseQueue(String conv, {bool onError = false}) async {
    recordedCalls.add('pauseQueue:$conv');
    final controller = await getQueue(conv);
    _queues[conv] = TurnQueueController(
      conversationId: controller.conversationId,
      items: controller.items,
      state: onError ? QueueState.pausedOnError : QueueState.pausedForApproval,
    );
  }

  @override
  Future<void> resumeQueue(String conv) async {
    recordedCalls.add('resumeQueue:$conv');
    final controller = await getQueue(conv);
    _queues[conv] = TurnQueueController(
      conversationId: controller.conversationId,
      items: controller.items,
      state: QueueState.active,
    );
  }

  @override
  Future<void> clearQueue(String conv) async {
    recordedCalls.add('clearQueue:$conv');
    final controller = await getQueue(conv);
    _queues[conv] = TurnQueueController(
      conversationId: controller.conversationId,
      items: <QueuedMessageItem>[],
      state: controller.state,
    );
  }

  @override
  Stream<TurnEvent> interruptAndSendNow(
    String conv,
    String queueId, {
    String? currentTurn,
  }) async* {
    recordedCalls.add('interruptAndSendNow:$conv:$queueId');
    if (currentTurn != null) {
      await stop(currentTurn);
    }
    final removed = await removeQueuedMessage(conv, queueId);
    final text = removed?.promptText ?? '';
    yield* send(
      conv,
      UserInput(
        text: text,
        attachments: const <AttachmentRef>[],
        lineComments: const <LineCommentAnchor>[],
        inputProvenance: InputProvenance.typed,
      ),
    );
  }

  final List<RunSnapshot> _runs = <RunSnapshot>[];

  @override
  Stream<TurnEvent> startRun(RunSpec spec, UserInput input) async* {
    recordedCalls.add('startRun:${spec.conversation.field0}');
    yield* send(spec.conversation.field0, input);
  }

  @override
  Future<void> stopRun(String runId) async {
    recordedCalls.add('stopRun:$runId');
  }

  @override
  Future<List<RunSnapshot>> getRuns() async => List<RunSnapshot>.from(_runs);

  @override
  Future<RunSnapshot?> getRun(String runId) async {
    for (final RunSnapshot r in _runs) {
      if (r.id.field0 == runId) {
        return r;
      }
    }
    return null;
  }

  @override
  Future<List<RunSnapshot>> getChildRuns(String parentId) async {
    return _runs.where((r) => r.spec.parent?.field0 == parentId).toList();
  }

  @override
  Future<void> setForeground(String? conversationId) async {
    recordedCalls.add('setForeground:$conversationId');
  }

  @override
  Future<List<McpRpcLogEntry>> getMcpTrafficLogs({
    String? serverId,
    int? limit,
  }) async =>
      const <McpRpcLogEntry>[];

  @override
  Future<SwarmActivitySummary> getSwarmActivitySummary() async =>
      const SwarmActivitySummary(
        activeRuns: 0,
        queuedRuns: 0,
        aggregateTokPerSec: 0.0,
        meanTtftMs: null,
        displayLabel: 'Idle',
      );

  Future<void> respondToQuestion(
    String convId,
    String answer, {
    String? questionId,
  }) =>
      executeSlashCommand(convId, '/answer ${answer.trim()}');
}
