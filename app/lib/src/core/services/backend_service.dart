import 'dart:convert';
import 'dart:typed_data';

import '../../features/benchmark/models/model_benchmark_report.dart';
import '../../features/composer/models/line_review_comment.dart';
import '../../features/composer/providers/composer_token_counter.dart';
import '../../features/mcp/mcp_models.dart';
import '../../rust/api/dto.dart' hide SlashCommandOutcome;
import '../../rust/api/mirror/ids.dart';
import '../../rust/api/mirror/models.dart' hide McpRpcDirection, McpRpcLogEntry;
import 'hub_search_json_parser.dart';
import 'slash_command_evaluator.dart';
import 'turn_event.dart';

export '../models/user_input.dart' show UserInputClientMetadataExtension;
export 'slash_command_evaluator.dart';

/// Marker capability interface implemented by in-memory sandbox or test backends (`L168.A.1`).
abstract interface class SandboxCapableBackendService {}

/// Backend operations that an implementation may declare unavailable on its platform.
enum BackendOperation {
  /// Paginated read of the persisted active-branch trajectory.
  loadMessagesPage('load_messages_page'),

  /// On-demand recall of a single untruncated persisted message.
  loadMessageFullPayload('load_message_full_payload'),

  /// Read of the persisted UI session state.
  getSessionState('session_state_get'),

  /// Write of the persisted UI session state.
  putSessionState('session_state_put'),

  /// Live model benchmark stream.
  runModelBenchmark('run_model_benchmark');

  const BackendOperation(this.wireName);

  /// Stable identifier matching the Rust FFI entrypoint name.
  final String wireName;
}

/// Typed error raised when a [BackendService] cannot perform [operation] on its platform.
///
/// Raised instead of returning fabricated data so callers can surface the gap explicitly.
class UnsupportedBackendOperation implements Exception {
  /// The operation that is unavailable.
  final BackendOperation operation;

  /// Runtime type name of the backend that declined the operation.
  final String backendName;

  /// Human-readable explanation of why the capability is unavailable.
  final String reason;

  const UnsupportedBackendOperation({
    required this.operation,
    required this.backendName,
    required this.reason,
  });

  @override
  String toString() =>
      'UnsupportedBackendOperation(${operation.wireName} via $backendName): '
      '$reason';
}

/// Abstract contract for the Flm inference backend service (Local Rust FFI or Remote/Mock).
abstract class BackendService {
  /// Loads a page of the persisted active-branch trajectory for [conv].
  ///
  /// [beforeIndex] is the exclusive end of the slice (defaults to the trajectory tail) and
  /// [limit] bounds the number of messages returned.
  Future<TrajectoryPage> loadMessagesPage(
    String conv, {
    int? beforeIndex,
    required int limit,
  });

  /// Loads the full untruncated persisted message [messageId], or null if absent.
  Future<TrajectoryMessage?> loadMessageFullPayload(
    String conv,
    String messageId,
  );

  /// Retrieves the persisted UI session state, if any was saved.
  Future<SessionState?> getSessionState();

  /// Persists the UI session state so the next launch resumes where this one stopped.
  Future<void> putSessionState(SessionState state);

  /// Initializes backend state with runtime storage configuration.
  Future<void> init(AppConfig config);

  /// Queries runtime engine capabilities and active execution path.
  Future<BackendCaps> getCapabilities();

  /// Lists paginated conversation summaries from store.
  Future<List<ConversationSummary>> listConversations(Page page);

  /// Creates a new conversation initialized with the given preset.
  Future<String> createConversation(String preset);

  /// Retrieves metadata summary for a single conversation.
  ///
  /// Throws `ChatError.conversationNotFound` when no conversation with [id]
  /// exists; implementations never fabricate a summary for unknown ids.
  Future<ConversationSummary> getConversation(String id);

  /// Deletes conversation data by ID.
  Future<void> deleteConversation(String id);

  /// Renames a conversation and persists the updated title.
  Future<void> renameConversation(String id, String title) async {}

  /// Forks a conversation from a specific message ID with optional title (`L158.B.1`).
  Future<String> forkConversation({
    required String id,
    String? fromMessageId,
    String? title,
  });

  /// Switches active branch for a conversation.
  Future<void> setBranch(String conv, String branch);

  /// Submits prompt to a conversation, streaming output event chunks.
  Stream<TurnEvent> send(String conv, UserInput input);

  /// Regenerates an assistant message along a sibling variant branch.
  Stream<TurnEvent> regenerate(String conv, String msg);

  /// Edits a previous message and forks a new branch.
  Stream<TurnEvent> editAndBranch(String conv, String msg, String text);

  /// Cancels an in-progress generation turn immediately.
  Future<void> stop(String turn);

  /// Submits user decision for an interactive tool approval authorization.
  Future<void> respondToApproval(String id, ApprovalDecision decision);

  /// Downloads, verifies, and repacks model weights.
  Stream<DownloadProgress> downloadModel(String id);

  /// Cancels an in-progress model download.
  Future<bool> cancelDownload(String id);

  /// Deletes an installed model from local storage.
  Future<void> deleteModel(String id);

  /// Exports conversation in JSON or Markdown format.
  Future<Uint8List> exportConversation(String conv, ExportFormat fmt);

  /// Stream of real-time inference telemetry frames.
  Stream<StatsFrame> getStatsStream();

  /// Stream of bridged application log records.
  Stream<LogRecord> getLogStream();

  /// Searches all conversations and message nodes using full-text index.
  Future<List<ConversationSearchResult>> searchConversations(
    String query, {
    int limit = 50,
  });

  /// Appends a message item to the conversation queue.
  Future<int> queueMessage(String conv, QueuedMessageItem item);

  /// Retrieves the current turn queue for a conversation.
  Future<TurnQueueController> getQueue(String conv);

  /// Removes a queued message from a conversation's queue.
  Future<QueuedMessageItem?> removeQueuedMessage(String conv, String queueId);

  /// Reorders a message within the queue.
  Future<bool> reorderQueue(String conv, int fromIndex, int toIndex);

  /// Edits a queued message in place.
  Future<bool> editQueuedMessage(
    String conv,
    String queueId,
    String newText,
    List<String> newAttachments,
  );

  /// Pauses the conversation queue.
  Future<void> pauseQueue(String conv, {bool onError = false});

  /// Resumes the conversation queue.
  Future<void> resumeQueue(String conv);

  /// Clears all queued items for a conversation.
  Future<void> clearQueue(String conv);

  /// Immediately dequeues and streams a queued message, interrupting active turn.
  Stream<TurnEvent> interruptAndSendNow(
    String conv,
    String queueId, {
    String? currentTurn,
  });

  /// Starts an agent run, streaming execution events.
  Stream<TurnEvent> startRun(RunSpec spec, UserInput input);

  /// Cancels an in-progress agent run.
  Future<void> stopRun(String runId);

  /// Retrieves point-in-time snapshots for all managed runs.
  Future<List<RunSnapshot>> getRuns();

  /// Retrieves aggregated swarm activity summary across all managed runs.
  Future<SwarmActivitySummary> getSwarmActivitySummary();

  /// Retrieves snapshot for a specific run ID if known.
  Future<RunSnapshot?> getRun(String runId);

  /// Lists child run snapshots for a given parent run ID.
  Future<List<RunSnapshot>> getChildRuns(String parentId);

  /// Sets foreground conversation for interactive priority elevation.
  Future<void> setForeground(String? conversationId);

  /// Lists installed checkpoints and known downloadable catalogue entries.
  Future<List<ModelCatalogueEntry>> listModels();

  /// Retrieves recorded MCP JSON-RPC traffic frames (`L76.D.5`).
  Future<List<McpRpcLogEntry>> getMcpTrafficLogs({
    String? serverId,
    int? limit,
  });
}

/// Capability interface for backends supporting Hugging Face Hub model search and size-bucket discovery (`L98.C.1`).
abstract interface class HubSearchCapableBackendService {
  /// Returns the canonical parameter-count size buckets (`All`, `<1B`, `1B–3B`, `4B (3B–5B)`, `8B (7B–10B)`, `10B–20B`, `20B+`).
  Future<List<ModelSizeBucketDescriptorDto>> listModelSizeBuckets();

  /// Searches Hugging Face Hub models with parameter-bucket filtering and sort order.
  Future<List<HubModelSummaryDto>> searchHubModels(
    HubSearchRequestDto request,
  );
}

extension BackendServiceHubSearch on BackendService {
  /// Returns the canonical parameter-count size buckets (`All`, `<1B`, `1B–3B`, `4B (3B–5B)`, `8B (7B–10B)`, `10B–20B`, `20B+`).
  Future<List<ModelSizeBucketDescriptorDto>> listModelSizeBuckets() async {
    if (this is HubSearchCapableBackendService) {
      return (this as HubSearchCapableBackendService).listModelSizeBuckets();
    }
    return ModelSizeBucketDescriptorDto.canonicalList;
  }

  /// Searches Hugging Face Hub models with parameter-bucket filtering and sort order.
  Future<List<HubModelSummaryDto>> searchHubModels(
    HubSearchRequestDto request,
  ) async {
    if (this is HubSearchCapableBackendService) {
      return (this as HubSearchCapableBackendService).searchHubModels(
        request,
      );
    }
    return const <HubModelSummaryDto>[];
  }

  /// Parses a JSON array of `HubModelSummary` / `HubModelSummaryDto` objects from
  /// `/v1/flm/hub/search` or Hugging Face `/api/models?full=true`.
  static List<HubModelSummaryDto> parseHubSearchJson(
    List<dynamic> decoded,
    HubSearchRequestDto request,
  ) =>
      HubSearchJsonParser.parse(decoded, request);

  /// Submits user answer for an interactive `ask_question` decision gate (`L95.B.1`).
  Future<void> respondToQuestion(
    String convId,
    String answer, {
    String? questionId,
  }) =>
      executeSlashCommand(convId, '/answer ${answer.trim()}');

  /// Cancels any active generation turn when no specific turn ID is tracked on the caller side.
  Future<void> stopActiveTurn() => stop('');

  /// Pauses an active generation turn stream when supported by the backend.
  Future<void> pauseTurn(String turn) async {
    if (this is TurnPauseCapableBackendService) {
      await (this as TurnPauseCapableBackendService).pauseTurn(turn);
    }
  }

  /// Resumes a previously paused generation turn stream when supported by the backend.
  Future<void> resumeTurn(String turn) async {
    if (this is TurnPauseCapableBackendService) {
      await (this as TurnPauseCapableBackendService).resumeTurn(turn);
    }
  }

  /// Returns `true` when [turn] is currently paused on the backend.
  bool isTurnPaused(String turn) {
    if (this is TurnPauseCapableBackendService) {
      return (this as TurnPauseCapableBackendService).isTurnPaused(turn);
    }
    return false;
  }

  /// Streams live [`ModelBenchmarkEvent`] frames (`Warmup -> Prefill -> DecodeToken -> Completed`)
  /// from the shared Rust benchmark runner (`L115.B.1`, `L115.B.2`).
  Stream<ModelBenchmarkEvent> runModelBenchmark(ModelBenchmarkConfig config) {
    if (this is BenchmarkCapableBackendService) {
      return (this as BenchmarkCapableBackendService).runModelBenchmark(config);
    }
    throw UnsupportedBackendOperation(
      operation: BackendOperation.runModelBenchmark,
      backendName: runtimeType.toString(),
      reason: '$runtimeType does not implement BenchmarkCapableBackendService',
    );
  }

  /// Cancels an active in-app model benchmark run (`L115.B.1`, `L115.B.2`).
  Future<bool> cancelModelBenchmark() async {
    if (this is BenchmarkCapableBackendService) {
      return (this as BenchmarkCapableBackendService).cancelModelBenchmark();
    }
    return false;
  }
}

/// Capability interface for backends supporting in-flight turn stream pausing and resumption.
abstract interface class TurnPauseCapableBackendService {
  /// Pauses an active generation turn stream.
  Future<void> pauseTurn(String turn);

  /// Resumes a previously paused generation turn stream.
  Future<void> resumeTurn(String turn);

  /// Returns `true` when [turn] is currently paused.
  bool isTurnPaused(String turn);
}

/// Capability interface for backends exposing the shared Rust model benchmark runner (`L115.B.1`, `L115.B.2`).
abstract interface class BenchmarkCapableBackendService {
  /// Executes the shared Rust model benchmark runner and streams live [`ModelBenchmarkEvent`]s.
  Stream<ModelBenchmarkEvent> runModelBenchmark(ModelBenchmarkConfig config);

  /// Signals cancellation of any active model benchmark run.
  Future<bool> cancelModelBenchmark();
}

/// Canonical trajectory message node DTO alias (`L125.A.1`).
typedef MessageNodeDto = TrajectoryMessage;

/// Shared capability mixin implementing [SlashCapableBackendService] and [HubSearchCapableBackendService] (`L125.A.1`).
mixin DefaultSlashAndHubCapableMixin
    implements SlashCapableBackendService, HubSearchCapableBackendService {
  Future<SlashCommandOutcome> executeSlashCommandOnBackend(
    String convId,
    String cmd,
  ) =>
      BackendServiceSlashAndRuntimeCatalog.evaluateSlashCommandViaFfi(
        convId,
        cmd,
      );

  Future<List<HubModelSummaryDto>> searchHubModelsOnBackend(
    HubSearchRequestDto request,
  ) async =>
      const <HubModelSummaryDto>[];

  @override
  Future<SlashCommandOutcome> executeSlashCommand(String convId, String cmd) =>
      executeSlashCommandOnBackend(convId, cmd);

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

  @override
  Future<List<ModelSizeBucketDescriptorDto>> listModelSizeBuckets() async =>
      ModelSizeBucketDescriptorDto.canonicalList;

  @override
  Future<List<HubModelSummaryDto>> searchHubModels(
    HubSearchRequestDto request,
  ) =>
      searchHubModelsOnBackend(request);
}

/// Helper builder for trajectory message nodes (`MessageNodeDto` / `TrajectoryMessage`) (`L125.A.1`).
abstract final class TrajectoryNodeBuilder {
  static MessageNodeDto buildNode({
    required String id,
    required Role role,
    required String text,
    String? reasoning,
    String? model,
    List<AttachmentRef> attachments = const <AttachmentRef>[],
    int? completionTokens,
    TurnStats? stats,
  }) {
    final parts = <ContentPart>[
      if (reasoning != null && reasoning.isNotEmpty)
        ContentPart.reasoning(reasoning),
      ContentPart.text(text),
    ];
    final estTokens = completionTokens != null && completionTokens > 0
        ? completionTokens
        : ComposerTokenCounter.countTokens(text).clamp(1, 1000000);
    return MessageNodeDto(
      id: MessageId(field0: id),
      role: role,
      content: parts,
      createdAtSecs: BigInt.from(DateTime.now().millisecondsSinceEpoch ~/ 1000),
      model: model,
      completionTokenCount: completionTokens,
      stats: stats,
      executionStatus: TurnExecutionStatus.completed,
      attachments: attachments,
      siblingBranches: const <BranchId>[BranchId(field0: 'main')],
      activeSiblingIndex: BigInt.zero,
      effectiveTokens: estTokens,
    );
  }

  static TrajectoryPage paginate(
    List<MessageNodeDto> all, {
    int? beforeIndex,
    required int limit,
  }) {
    final end = (beforeIndex != null && beforeIndex < all.length)
        ? beforeIndex.clamp(0, all.length)
        : all.length;
    final start = (end - limit).clamp(0, end);
    final anchors = <HumanPromptAnchor>[
      for (int i = 0; i < all.length; i++)
        if (all[i].role == Role.user)
          HumanPromptAnchor(
            messageId: all[i].id,
            turnNumber: i + 1,
            messageIndex: BigInt.from(i),
            snippet: all[i].content.isNotEmpty
                ? all[i]
                    .content
                    .first
                    .maybeWhen(text: (t) => t, orElse: () => '')
                : '',
            followingToolSteps: 0,
          ),
    ];
    final totalTok = all.fold<int>(0, (sum, m) => sum + m.effectiveTokens);
    return TrajectoryPage(
      messages: all.sublist(start, end),
      totalMessages: BigInt.from(all.length),
      startIndex: BigInt.from(start),
      endIndex: BigInt.from(end),
      hasOlder: start > 0,
      humanPromptAnchors: anchors,
      totalTokens: totalTok,
    );
  }

  static void ensureConversation(
    List<ConversationSummary> convs,
    String convId,
    String promptText,
  ) {
    final idx = convs.indexWhere((c) => c.id.field0 == convId);
    final nowSecs = BigInt.from(DateTime.now().millisecondsSinceEpoch ~/ 1000);
    final trimmed = LineReviewComment.stripPromptEnvelopesForTitle(promptText);
    if (idx == -1) {
      convs.insert(
        0,
        ConversationSummary(
          id: ConversationId(field0: convId),
          title: trimmed.isNotEmpty ? trimmed : 'New Chat',
          createdAt: nowSecs,
          updatedAt: nowSecs,
          messageCount: BigInt.zero,
          activeBranch: const BranchId(field0: 'main'),
          preset: const PresetId(field0: 'assistant'),
        ),
      );
    } else if (convs[idx].title == 'New Chat' && trimmed.isNotEmpty) {
      final old = convs[idx];
      convs[idx] = ConversationSummary(
        id: old.id,
        title: trimmed,
        createdAt: old.createdAt,
        updatedAt: nowSecs,
        messageCount: old.messageCount,
        activeBranch: old.activeBranch,
        preset: old.preset,
      );
    }
  }

  static void syncConversationCount(
    List<ConversationSummary> convs,
    String convId,
    int count,
  ) {
    final idx = convs.indexWhere((c) => c.id.field0 == convId);
    if (idx != -1) {
      final old = convs[idx];
      convs[idx] = ConversationSummary(
        id: old.id,
        title: old.title,
        createdAt: old.createdAt,
        updatedAt: BigInt.from(DateTime.now().millisecondsSinceEpoch ~/ 1000),
        messageCount: BigInt.from(count),
        activeBranch: old.activeBranch,
        preset: old.preset,
      );
    }
  }

  static String extractNodeText(MessageNodeDto node) {
    final StringBuffer buf = StringBuffer();
    for (final ContentPart part in node.content) {
      part.when(
        text: (String t) => buf.write(t),
        reasoning: (String r) {
          if (r.isNotEmpty) {
            buf.write('<think>$r</think>\n');
          }
        },
        toolCall: (ToolCallId id, String name, String arguments) {
          buf.write(
            '<tool_call>{"id":"${id.field0}","name":"$name","arguments":$arguments}</tool_call>',
          );
        },
        toolResult: (ToolCallId id, String output, bool isError) {
          buf.write(output);
        },
      );
    }
    return buf.toString();
  }

  static Uint8List exportConversationBytes(
    ConversationSummary summary,
    List<MessageNodeDto> messages,
    ExportFormat fmt,
  ) {
    if (fmt == ExportFormat.markdown) {
      final StringBuffer md = StringBuffer('# ${summary.title}\n');
      for (final MessageNodeDto msg in messages) {
        final String roleName = msg.role.name;
        final String body = extractNodeText(msg);
        md.write('\n## $roleName\n$body\n');
      }
      return Uint8List.fromList(utf8.encode(md.toString()));
    }
    final Map<String, Object?> payload = <String, Object?>{
      'id': summary.id.field0,
      'title': summary.title,
      'created_at': summary.createdAt.toInt(),
      'updated_at': summary.updatedAt.toInt(),
      'active_branch': summary.activeBranch.field0,
      'preset': summary.preset.field0,
      'messages': <Map<String, Object?>>[
        for (final MessageNodeDto msg in messages)
          <String, Object?>{
            'id': msg.id.field0,
            'role': msg.role.name,
            'content': extractNodeText(msg),
            'created_at_secs': (msg.createdAtSecs ?? summary.updatedAt).toInt(),
            if (msg.model != null) 'model': msg.model,
          },
      ],
    };
    return Uint8List.fromList(utf8.encode(jsonEncode(payload)));
  }

  static List<ConversationSearchResult> search(
    List<ConversationSummary> convs,
    String query,
    int limit, {
    Map<String, List<MessageNodeDto>>? trajectories,
  }) {
    final q = query.trim().toLowerCase();
    if (q.isEmpty) return const <ConversationSearchResult>[];
    final results = <ConversationSearchResult>[];
    for (final conv in convs) {
      final matchIdx = conv.title.toLowerCase().indexOf(q);
      if (matchIdx >= 0) {
        results.add(ConversationSearchResult(
          conversationId: conv.id,
          conversationTitle: conv.title,
          score: 1.0,
          snippet: conv.title,
          highlightOffsets: <HighlightOffset>[
            HighlightOffset(
              start: BigInt.from(matchIdx),
              end: BigInt.from(matchIdx + q.length),
            ),
          ],
          timestamp: conv.updatedAt,
        ));
        if (results.length >= limit) return results;
        continue;
      }
      final List<MessageNodeDto>? nodes = trajectories?[conv.id.field0];
      if (nodes == null || nodes.isEmpty) continue;
      for (final MessageNodeDto node in nodes) {
        final String bodyText = extractNodeText(node);
        final int bodyIdx = bodyText.toLowerCase().indexOf(q);
        if (bodyIdx >= 0) {
          results.add(ConversationSearchResult(
            conversationId: conv.id,
            messageId: node.id,
            conversationTitle: conv.title,
            role: node.role,
            score: 0.9,
            snippet: bodyText,
            highlightOffsets: <HighlightOffset>[
              HighlightOffset(
                start: BigInt.from(bodyIdx),
                end: BigInt.from(bodyIdx + q.length),
              ),
            ],
            timestamp: node.createdAtSecs ?? conv.updatedAt,
          ));
          break;
        }
      }
      if (results.length >= limit) return results;
    }
    return results;
  }

  static String popForRegenerate(
    List<Map<String, String>> history,
    List<MessageNodeDto> traj,
  ) {
    String lastPrompt = 'Regenerate response';
    if (traj.isNotEmpty) {
      if (traj.last.role == Role.assistant) traj.removeLast();
      if (traj.isNotEmpty && traj.last.role == Role.user) {
        final lastUser = traj.removeLast();
        lastPrompt = lastUser.content.isNotEmpty
            ? lastUser.content.first.maybeWhen(
                text: (t) => t,
                orElse: () => lastPrompt,
              )
            : lastPrompt;
      }
    }
    if (history.isNotEmpty) {
      if (history.last['role'] == 'assistant') history.removeLast();
      if (history.isNotEmpty && history.last['role'] == 'user') {
        lastPrompt = history.removeLast()['content'] ?? lastPrompt;
      }
    }
    return lastPrompt;
  }

  static void truncateForEdit(
    List<Map<String, String>> history,
    List<MessageNodeDto> traj,
    String msgId,
  ) {
    final idx = traj.indexWhere((m) => m.id.field0 == msgId);
    if (idx != -1) {
      traj.removeRange(idx, traj.length);
      if (idx < history.length) {
        history.removeRange(idx, history.length);
      }
    }
  }

  static StatsFrame buildLiveStatsFrame({
    required int promptTokens,
    required int completionTokens,
    required double tokPerSec,
    required double ttftMs,
    required double itlMs,
    required int contextBudget,
  }) =>
      StatsFrame(
        tokensPerSecond: tokPerSec,
        ttftMs: ttftMs,
        interTokenLatencyMs: itlMs,
        interTokenLatencyP50Ms: itlMs,
        interTokenLatencyP95Ms: itlMs * 1.2,
        prefillTokensPerSecond: tokPerSec * 2.0,
        activeSessions: BigInt.one,
        queueDepth: BigInt.zero,
        turnTokensIn: promptTokens,
        turnTokensOut: completionTokens,
        turnTokensTotal: promptTokens + completionTokens,
        convTokensIn: promptTokens,
        convTokensOut: completionTokens,
        convTokensTotal: promptTokens + completionTokens,
        lifetimeTokensIn: BigInt.from(promptTokens),
        lifetimeTokensOut: BigInt.from(completionTokens),
        lifetimeTokensTotal: BigInt.from(promptTokens + completionTokens),
        contextUsed: promptTokens + completionTokens,
        contextBudget: contextBudget,
        compactionCount: 0,
        memoryReclaimedBytes: BigInt.zero,
        hostRssBytes: BigInt.zero,
      );
}
