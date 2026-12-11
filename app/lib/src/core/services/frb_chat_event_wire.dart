import '../constants/tool_action_constants.dart';

/// Strongly-typed `event_type` wire discriminators emitted by Rust
/// `flm_ffi::WireTurnEvent` (`flm_chat::ChatEvent::event_type` plus async inbox
/// promotions/completions).
enum FrbWireEventType {
  turnStarted('turn_started'),
  resumed('resumed'),
  queued('queued'),
  delta('delta'),
  assistantDelta('assistant_delta'),
  reasoning('reasoning'),
  thinkingDelta('thinking_delta'),
  turnCommitted('turn_committed'),
  toolCall('tool_call'),
  approvalRequest('approval_request'),
  approvalWithdrawn('approval_withdrawn'),
  userQuestionRequested('user_question_requested'),
  userNotice('user_notice'),
  toolResult('tool_result'),
  pendingAsync('pending_async'),
  asyncToolCompleted('async_tool_completed'),
  contextCompacted('context_compacted'),
  stats('stats'),
  inferenceTelemetry('inference_telemetry'),
  title('title'),
  done('done'),
  error('error'),
  conflictResolutionRequired('conflict_resolution_required'),
  eventLoss('event_loss'),
  toolStream('tool_stream'),
  btwStreamDelta('btw_stream_delta'),
  operationProgress('operation_progress'),
  livePhaseChanged('live_phase_changed'),
  terminalBlockStarted('terminal_block_started'),
  terminalOutputDelta('terminal_output_delta'),
  terminalBlockFinished('terminal_block_finished'),
  conversationSummaryUpdated('conversation_summary_updated'),
  attentionAlert('attention_alert'),
  ensembleTurnCreated('ensemble_turn_created'),
  ensembleBranchUpdated('ensemble_branch_updated'),
  ensembleTurnResolved('ensemble_turn_resolved');

  /// Canonical JSON `event_type` tag emitted by Rust.
  final String wireName;

  const FrbWireEventType(this.wireName);

  static final Map<String, FrbWireEventType> _byWireName =
      <String, FrbWireEventType>{
    for (final FrbWireEventType entry in values) entry.wireName: entry,
  };

  /// Resolves [raw] into a typed [FrbWireEventType], or `null` if unrecognized.
  static FrbWireEventType? tryFromWire(String raw) => _byWireName[raw];
}

/// Strongly-typed wire `status`/`outcome` discriminator inside JSON tool
/// execution preview envelopes (`flm_agent::security::hardening::STATUS_PENDING_ASYNC`).
enum FrbToolWireOutcome {
  pendingAsync('PendingAsync'),
  completed('Completed');

  /// Canonical wire label serialized inside tool preview JSON objects.
  final String wireName;

  const FrbToolWireOutcome(this.wireName);

  static final Map<String, FrbToolWireOutcome> _byWireName =
      <String, FrbToolWireOutcome>{
    for (final FrbToolWireOutcome entry in values) entry.wireName: entry,
  };

  /// Resolves [raw] into a typed [FrbToolWireOutcome], or `null` if unrecognized.
  static FrbToolWireOutcome? tryFromWire(String raw) => _byWireName[raw];

  /// Returns `true` when either [status] or [outcome] denotes `PendingAsync`.
  static bool isPendingAsyncEnvelope({
    required Object? status,
    required Object? outcome,
  }) =>
      (status is String && tryFromWire(status) == pendingAsync) ||
      (outcome is String && tryFromWire(outcome) == pendingAsync);
}

/// Strongly-typed wire severity slugs for `user_notice` payloads.
enum FrbNoticeSeverityWire {
  info('info'),
  success('success'),
  warning('warning'),
  error('error');

  /// Canonical wire severity slug.
  final String wireName;

  const FrbNoticeSeverityWire(this.wireName);

  static final Map<String, FrbNoticeSeverityWire> _byWireName =
      <String, FrbNoticeSeverityWire>{
    for (final FrbNoticeSeverityWire entry in values) entry.wireName: entry,
  };

  /// Resolves [raw] into a typed [FrbNoticeSeverityWire], or `null` if unrecognized.
  static FrbNoticeSeverityWire? tryFromWire(String raw) => _byWireName[raw];
}

/// Strongly-typed wire placement slugs for `user_notice` payloads.
enum FrbNoticePlacementWire {
  inlineTurn('inline_turn'),
  toastPill('toast_pill'),
  systemBanner('system_banner');

  /// Canonical wire placement slug.
  final String wireName;

  const FrbNoticePlacementWire(this.wireName);

  static final Map<String, FrbNoticePlacementWire> _byWireName =
      <String, FrbNoticePlacementWire>{
    for (final FrbNoticePlacementWire entry in values) entry.wireName: entry,
  };

  /// Resolves [raw] into a typed [FrbNoticePlacementWire], or `null` if unrecognized.
  static FrbNoticePlacementWire? tryFromWire(String raw) => _byWireName[raw];
}

/// Strongly-typed wire status names for `terminal_block_finished` events.
enum FrbTerminalBlockWireStatus {
  running('Running'),
  succeeded('Succeeded'),
  failed('Failed'),
  cancelled('Cancelled');

  /// Canonical wire status label.
  final String wireName;

  const FrbTerminalBlockWireStatus(this.wireName);

  static final Map<String, FrbTerminalBlockWireStatus> _byWireName =
      <String, FrbTerminalBlockWireStatus>{
    for (final FrbTerminalBlockWireStatus entry in values)
      entry.wireName: entry,
  };

  /// Resolves [raw] into a typed [FrbTerminalBlockWireStatus], or `null` if unrecognized.
  static FrbTerminalBlockWireStatus? tryFromWire(String raw) =>
      _byWireName[raw];
}

/// Strongly-typed wire runtime family slugs for `live_phase_changed` events.
enum FrbRuntimeFamilyWire {
  osSystem('os_system'),
  localWeights('local_weights'),
  cloudApi('cloud_api');

  /// Canonical wire runtime family slug.
  final String wireName;

  const FrbRuntimeFamilyWire(this.wireName);

  static final Map<String, FrbRuntimeFamilyWire> _byWireName =
      <String, FrbRuntimeFamilyWire>{
    for (final FrbRuntimeFamilyWire entry in values) entry.wireName: entry,
  };

  /// Resolves [raw] into a typed [FrbRuntimeFamilyWire], or `null` if unrecognized.
  static FrbRuntimeFamilyWire? tryFromWire(String raw) => _byWireName[raw];
}

/// Shared JSON payload field keys for `WireTurnEvent` envelopes and nested payloads.
abstract final class FrbChatEventWireKeys {
  // Common envelope fields
  static const String eventType = 'event_type';
  static const String turnId = 'turn_id';
  static const String messageId = 'message_id';
  static const String position = 'position';
  static const String text = 'text';
  static const String id = 'id';
  static const String summary = 'summary';
  static const String summaryPreview = 'summary_preview';
  static const String detail = 'detail';
  static const String message = 'message';
  static const String title = 'title';

  // Tool, approval, and async task fields
  static const String callId = 'call_id';
  static const String toolName = 'tool_name';
  static const String argumentsJson = 'arguments_json';
  static const String configPreview = 'config_preview';
  static const String permission = 'permission';
  static const String pendingAsync = 'pending_async';
  static const String asyncTaskId = 'async_task_id';
  static const String taskId = 'task_id';
  static const String status = 'status';
  static const String outcome = 'outcome';
  static const String succeeded = 'succeeded';
  static const String durationMs = 'duration_ms';
  static const String isError = 'is_error';
  static const String outputText = 'output_text';

  // User question fields
  static const String options = 'options';
  static const String questions = 'questions';
  static const String questionId = 'question_id';
  static const String question = 'question';
  static const String allowMultiple = 'allow_multiple';
  static const String isMultiSelect = 'is_multi_select';
  static const String contextWhy = 'context_why';
  static const String allowFreeText = 'allow_free_text';
  static const String timeoutMs = 'timeout_ms';

  // User notice fields
  static const String severity = 'severity';
  static const String placement = 'placement';
  static const String dedupKey = 'dedup_key';
  static const String occurrenceCount = 'occurrence_count';
  static const String systemPriority = 'system_priority';
  static const String conversationId = 'conversation_id';

  // Context compaction fields
  static const String removedMessages = 'removed_messages';
  static const String reclaimedBytes = 'reclaimed_bytes';
  static const String beforeTokens = 'before_tokens';
  static const String afterTokens = 'after_tokens';
  static const String evictedTurns = 'evicted_turns';
  static const String preservedBookmarksCount = 'preserved_bookmarks_count';
  static const String preservedUserPromptsCount =
      'preserved_user_prompts_count';

  // Inference telemetry and turn completion fields
  static const String promptTokens = 'prompt_tokens';
  static const String completionTokens = 'completion_tokens';
  static const String tokensPerSecond = 'tokens_per_second';
  static const String ttftMs = 'ttft_ms';
  static const String interTokenLatencyMs = 'inter_token_latency_ms';
  static const String peakRssBytes = 'peak_rss_bytes';
  static const String peakVramBytes = 'peak_vram_bytes';
  static const String modelId = 'model_id';
  static const String toolCallsCount = 'tool_calls_count';
  static const String weightsFormat = 'weights_format';
  static const String expertsLoadedFromDiskCount =
      'experts_loaded_from_disk_count';
  static const String bytesStreamedFromDisk = 'bytes_streamed_from_disk';
  static const String expertActivationHeatmap = 'expert_activation_heatmap';
  static const String layerTimings = 'layer_timings';
  static const String layerIdx = 'layer_idx';
  static const String attentionUs = 'attention_us';
  static const String moeRoutingUs = 'moe_routing_us';
  static const String moeDispatchUs = 'moe_dispatch_us';
  static const String repairIoUs = 'repair_io_us';

  // Stream sequencing, conflict, and operation progress fields
  static const String conflictedPaths = 'conflicted_paths';
  static const String droppedEvents = 'dropped_events';
  static const String dropped = 'dropped';
  static const String sinceSeq = 'since_seq';
  static const String seq = 'seq';
  static const String isStderr = 'is_stderr';
  static const String operation = 'operation';
  static const String done = 'done';
  static const String total = 'total';
  static const String stage = 'stage';

  // Terminal block fields
  static const String blockId = 'block_id';
  static const String origin = 'origin';
  static const String command = 'command';
  static const String cwd = 'cwd';

  // Live phase snapshot fields
  static const String phaseKind = 'phase_kind';
  static const String isDegradedOrRetrying = 'is_degraded_or_retrying';
  static const String badgeLabel = 'badge_label';
  static const String familyBadgeLabel = 'family_badge_label';
  static const String compositeBadgeLabel = 'composite_badge_label';
  static const String statusLine = 'status_line';
  static const String runtimeFamily = 'runtime_family';
  static const String cliLine = 'cli_line';
  static const String retryAttempt = 'retry_attempt';
  static const String attempt = 'attempt';
  static const String maxRetryAttempts = 'max_retry_attempts';
  static const String maxAttempts = 'max_attempts';
  static const String nextRetryInMs = 'next_retry_in_ms';
}

/// Canonical wire defaults, JSON structural prefixes, and diagnostic formatters
/// used by `FrbChatEventAdapter`.
abstract final class FrbChatEventWireDefaults {
  static const String emptyText = '';
  static const int zeroInt = 0;
  static const double zeroDouble = 0.0;
  static const int defaultNoticeOccurrenceCount = 1;

  static const String jsonArrayPrefix = '[';
  static const String jsonObjectPrefix = '{';

  static const String unknownError = 'Unknown error';
  static const String unknownNoticeId = 'ntc_unknown';
  static const String logTag = '[FrbChatEventAdapter]';
  static const String unrecognizedWireEventTagPrefix =
      'unrecognized wire event tag ';

  /// Formats the detail suffix passed to `TurnFailureMessages.malformedStreamChunk`.
  static String unrecognizedWireEventTag(String rawEventType) =>
      '$unrecognizedWireEventTagPrefix"$rawEventType"';

  /// Joins non-empty [familyBadge] and [badge] with the shared dot separator.
  static String compositeBadge(String familyBadge, String badge) =>
      familyBadge.isNotEmpty
          ? '$familyBadge${ToolActionConstants.dotSeparatorWithSpaces}$badge'
          : badge;

  static String nonJsonQuestionsLog(FormatException err, StackTrace st) =>
      '$logTag Non-JSON questions in UserQuestionRequested: $err\n$st';

  static String nonJsonUserNoticeLog(FormatException err, StackTrace st) =>
      '$logTag Non-JSON arguments_json in user_notice: $err\n$st';

  static String nonJsonToolPreviewLog(FormatException err, StackTrace st) =>
      '$logTag Non-JSON tool preview text in ToolCallCompleted: $err\n$st';

  static String nonJsonSummaryLog(FormatException err, StackTrace st) =>
      '$logTag Non-JSON summary in ConversationSummaryUpdated: $err\n$st';
}
