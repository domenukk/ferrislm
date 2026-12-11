import '../../../rust/api/mirror/ids.dart';
import '../../../rust/api/mirror/models.dart';

/// Thrown when a trajectory or session JSON payload from `flm-serve` does not match the
/// serde shape of the shared `flm_chat` types.
class TrajectoryJsonFormatException implements Exception {
  /// JSON pointer-like path of the offending value (e.g. `messages[2].role`).
  final String path;

  /// Human-readable description of the mismatch.
  final String reason;

  const TrajectoryJsonFormatException({
    required this.path,
    required this.reason,
  });

  @override
  String toString() => 'TrajectoryJsonFormatException($path): $reason';
}

/// Serde wire names of `flm_agent::Role` (default PascalCase variant names).
enum RoleWire {
  system('System', Role.system),
  user('User', Role.user),
  assistant('Assistant', Role.assistant),
  tool('Tool', Role.tool);

  const RoleWire(this.wire, this.role);

  final String wire;
  final Role role;
}

/// Serde wire names of `flm_chat::TurnExecutionStatus` (`rename_all = "snake_case"`).
enum TurnExecutionStatusWire {
  streaming('streaming', TurnExecutionStatus.streaming),
  completed('completed', TurnExecutionStatus.completed),
  stoppedByUser('stopped_by_user', TurnExecutionStatus.stoppedByUser),
  failed('failed', TurnExecutionStatus.failed),
  interrupted('interrupted', TurnExecutionStatus.interrupted);

  const TurnExecutionStatusWire(this.wire, this.status);

  final String wire;
  final TurnExecutionStatus status;
}

/// Serde wire names of `flm_config::SessionExecutionMode` (`rename_all = "snake_case"`).
enum SessionExecutionModeWire {
  standard('standard', SessionExecutionMode.standard),
  anonymous('anonymous', SessionExecutionMode.anonymous),
  yolo('yolo', SessionExecutionMode.yolo),
  planReadOnly('plan_read_only', SessionExecutionMode.planReadOnly);

  const SessionExecutionModeWire(this.wire, this.mode);

  final String wire;
  final SessionExecutionMode mode;
}

/// Externally tagged variant names of `flm_agent::ContentPart`.
enum ContentPartWireTag {
  text('Text'),
  reasoning('Reasoning'),
  toolCall('ToolCall'),
  toolResult('ToolResult');

  const ContentPartWireTag(this.wire);

  final String wire;
}

/// Decodes and encodes the JSON bodies of the `flm-serve` trajectory and session routes
/// into the FRB-mirrored Dart types, so the remote backend observes the identical shapes as
/// the in-process bridge.
final class TrajectoryJsonCodec {
  const TrajectoryJsonCodec._();

  static const String _kKeyMessages = 'messages';
  static const String _kKeyTotalMessages = 'total_messages';
  static const String _kKeyStartIndex = 'start_index';
  static const String _kKeyEndIndex = 'end_index';
  static const String _kKeyHasOlder = 'has_older';
  static const String _kKeyHumanPromptAnchors = 'human_prompt_anchors';
  static const String _kKeyId = 'id';
  static const String _kKeyRole = 'role';
  static const String _kKeyContent = 'content';
  static const String _kKeyCreatedAtSecs = 'created_at_secs';
  static const String _kKeyModel = 'model';
  static const String _kKeyCompletionTokenCount = 'completion_token_count';
  static const String _kKeyStats = 'stats';
  static const String _kKeyExecutionStatus = 'execution_status';
  static const String _kKeyAttachments = 'attachments';
  static const String _kKeySiblingBranches = 'sibling_branches';
  static const String _kKeyActiveSiblingIndex = 'active_sibling_index';
  static const String _kKeyName = 'name';
  static const String _kKeyArguments = 'arguments';
  static const String _kKeyOutput = 'output';
  static const String _kKeyIsError = 'is_error';
  static const String _kKeyTtftMs = 'ttft_ms';
  static const String _kKeyDecodeTokS = 'decode_tok_s';
  static const String _kKeyTotalDurationMs = 'total_duration_ms';
  static const String _kKeyToolCallCount = 'tool_call_count';
  static const String _kKeyTokensGenerated = 'tokens_generated';
  static const String _kKeyPromptTokens = 'prompt_tokens';
  static const String _kKeyHash = 'hash';
  static const String _kKeyMimeType = 'mime_type';
  static const String _kKeySizeBytes = 'size_bytes';
  static const String _kKeyMessageId = 'message_id';
  static const String _kKeyTurnNumber = 'turn_number';
  static const String _kKeyMessageIndex = 'message_index';
  static const String _kKeySnippet = 'snippet';
  static const String _kKeyFollowingToolSteps = 'following_tool_steps';
  static const String _kKeyActiveConversationId = 'active_conversation_id';
  static const String _kKeyScrollAnchor = 'scroll_anchor';
  static const String _kKeyComposerDraft = 'composer_draft';
  static const String _kKeyBacklog = 'backlog';
  static const String _kKeyModelOverride = 'model_override';
  static const String _kKeySessionModeOverride = 'session_mode_override';
  static const String _kKeyWorkbenchLayout = 'workbench_layout';
  static const String _kKeyInFlight = 'in_flight';
  static const String _kKeyConvId = 'conv_id';
  static const String _kKeyTurnId = 'turn_id';
  static const String _kKeyStartedAtSecs = 'started_at_secs';
  static const String _kKeyEffectiveTokens = 'effective_tokens';
  static const String _kKeyTotalTokens = 'total_tokens';
  static const String _kKeyToolTimings = 'tool_timings';
  static const String _kKeyDurationMs = 'duration_ms';

  /// Decodes a `TrajectoryPage` JSON object.
  static TrajectoryPage decodePage(Object? json, {String path = r'$'}) {
    final map = _requireMap(json, path);
    return TrajectoryPage(
      messages: _requireList(map, _kKeyMessages, path, decodeMessage),
      totalMessages: _requireBigInt(map, _kKeyTotalMessages, path),
      startIndex: _requireBigInt(map, _kKeyStartIndex, path),
      endIndex: _requireBigInt(map, _kKeyEndIndex, path),
      hasOlder: _requireBool(map, _kKeyHasOlder, path),
      humanPromptAnchors: _requireList(
        map,
        _kKeyHumanPromptAnchors,
        path,
        _decodeHumanPromptAnchor,
      ),
      totalTokens: _optionalInt(map, _kKeyTotalTokens, path) ?? 0,
    );
  }

  /// Decodes a `TrajectoryMessage` JSON object.
  static TrajectoryMessage decodeMessage(Object? json, {String path = r'$'}) {
    final map = _requireMap(json, path);
    return TrajectoryMessage(
      id: MessageId(field0: _requireString(map, _kKeyId, path)),
      role: _decodeEnum<RoleWire>(
        _requireString(map, _kKeyRole, path),
        RoleWire.values,
        (v) => v.wire,
        '$path.$_kKeyRole',
      ).role,
      content: _requireList(map, _kKeyContent, path, _decodeContentPart),
      createdAtSecs: _optionalBigInt(map, _kKeyCreatedAtSecs, path),
      model: _optionalString(map, _kKeyModel, path),
      completionTokenCount: _optionalInt(map, _kKeyCompletionTokenCount, path),
      stats: switch (map[_kKeyStats]) {
        null => null,
        final Object raw => _decodeTurnStats(raw, path: '$path.$_kKeyStats'),
      },
      executionStatus: switch (_optionalString(
        map,
        _kKeyExecutionStatus,
        path,
      )) {
        null => null,
        final String raw => _decodeEnum<TurnExecutionStatusWire>(
            raw,
            TurnExecutionStatusWire.values,
            (v) => v.wire,
            '$path.$_kKeyExecutionStatus',
          ).status,
      },
      attachments: _requireList(
        map,
        _kKeyAttachments,
        path,
        _decodeAttachmentRef,
      ),
      siblingBranches: _requireList(
        map,
        _kKeySiblingBranches,
        path,
        (raw, {required String path}) =>
            BranchId(field0: _requireStringValue(raw, path)),
      ),
      activeSiblingIndex: _requireBigInt(map, _kKeyActiveSiblingIndex, path),
      effectiveTokens: _optionalInt(map, _kKeyEffectiveTokens, path) ?? 0,
      toolTimings: map[_kKeyToolTimings] == null
          ? const <ToolCallTiming>[]
          : _requireList(map, _kKeyToolTimings, path, _decodeToolCallTiming),
    );
  }

  /// Decodes a `SessionState` JSON object.
  static SessionState decodeSessionState(Object? json, {String path = r'$'}) {
    final map = _requireMap(json, path);
    return SessionState(
      activeConversationId: switch (_optionalString(
        map,
        _kKeyActiveConversationId,
        path,
      )) {
        null => null,
        final String id => ConversationId(field0: id),
      },
      scrollAnchor: _optionalString(map, _kKeyScrollAnchor, path),
      composerDraft: _requireString(map, _kKeyComposerDraft, path),
      backlog: _requireList(
        map,
        _kKeyBacklog,
        path,
        (raw, {required String path}) => _requireStringValue(raw, path),
      ),
      modelOverride: _optionalString(map, _kKeyModelOverride, path),
      sessionModeOverride: switch (_optionalString(
        map,
        _kKeySessionModeOverride,
        path,
      )) {
        null => null,
        final String raw => _decodeEnum<SessionExecutionModeWire>(
            raw,
            SessionExecutionModeWire.values,
            (v) => v.wire,
            '$path.$_kKeySessionModeOverride',
          ).mode,
      },
      workbenchLayout: _optionalString(map, _kKeyWorkbenchLayout, path),
      inFlight: switch (map[_kKeyInFlight]) {
        null => null,
        final Object raw => _decodeInFlightTurnRef(
            raw,
            path: '$path.$_kKeyInFlight',
          ),
      },
    );
  }

  /// Encodes a `SessionState` into the serde JSON shape accepted by `PUT /v1/flm/session`.
  static Map<String, Object?> encodeSessionState(SessionState state) {
    final InFlightTurnRef? inFlight = state.inFlight;
    return <String, Object?>{
      _kKeyActiveConversationId: state.activeConversationId?.field0,
      _kKeyScrollAnchor: state.scrollAnchor,
      _kKeyComposerDraft: state.composerDraft,
      _kKeyBacklog: state.backlog,
      _kKeyModelOverride: state.modelOverride,
      _kKeySessionModeOverride: switch (state.sessionModeOverride) {
        null => null,
        final SessionExecutionMode mode => SessionExecutionModeWire.values
            .firstWhere((v) => v.mode == mode)
            .wire,
      },
      _kKeyWorkbenchLayout: state.workbenchLayout,
      _kKeyInFlight: switch (inFlight) {
        null => null,
        final InFlightTurnRef ref => <String, Object?>{
            _kKeyConvId: ref.convId.field0,
            _kKeyTurnId: ref.turnId.field0,
            _kKeyStartedAtSecs: ref.startedAtSecs.toInt(),
          },
      },
    };
  }

  static ContentPart _decodeContentPart(Object? json, {required String path}) {
    final map = _requireMap(json, path);
    if (map.length != 1) {
      throw TrajectoryJsonFormatException(
        path: path,
        reason: 'expected exactly one externally tagged variant key, '
            'got ${map.keys.toList()}',
      );
    }
    final entry = map.entries.first;
    final tag = _decodeEnum<ContentPartWireTag>(
      entry.key,
      ContentPartWireTag.values,
      (v) => v.wire,
      path,
    );
    final variantPath = '$path.${entry.key}';
    return switch (tag) {
      ContentPartWireTag.text => ContentPart.text(
          _requireStringValue(entry.value, variantPath),
        ),
      ContentPartWireTag.reasoning => ContentPart.reasoning(
          _requireStringValue(entry.value, variantPath),
        ),
      ContentPartWireTag.toolCall => () {
          final inner = _requireMap(entry.value, variantPath);
          return ContentPart.toolCall(
            id: ToolCallId(field0: _requireString(inner, _kKeyId, variantPath)),
            name: _requireString(inner, _kKeyName, variantPath),
            arguments: _requireString(inner, _kKeyArguments, variantPath),
          );
        }(),
      ContentPartWireTag.toolResult => () {
          final inner = _requireMap(entry.value, variantPath);
          return ContentPart.toolResult(
            id: ToolCallId(field0: _requireString(inner, _kKeyId, variantPath)),
            output: _requireString(inner, _kKeyOutput, variantPath),
            isError: _requireBool(inner, _kKeyIsError, variantPath),
          );
        }(),
    };
  }

  static TurnStats _decodeTurnStats(Object? json, {required String path}) {
    final map = _requireMap(json, path);
    return TurnStats(
      ttftMs: _requireDouble(map, _kKeyTtftMs, path),
      decodeTokS: _requireDouble(map, _kKeyDecodeTokS, path),
      totalDurationMs: _requireDouble(map, _kKeyTotalDurationMs, path),
      toolCallCount: _requireInt(map, _kKeyToolCallCount, path),
      tokensGenerated: _requireInt(map, _kKeyTokensGenerated, path),
      promptTokens: _requireInt(map, _kKeyPromptTokens, path),
    );
  }

  static AttachmentRef _decodeAttachmentRef(
    Object? json, {
    required String path,
  }) {
    final map = _requireMap(json, path);
    return AttachmentRef(
      hash: _requireString(map, _kKeyHash, path),
      name: _requireString(map, _kKeyName, path),
      mimeType: _requireString(map, _kKeyMimeType, path),
      sizeBytes: _requireBigInt(map, _kKeySizeBytes, path),
    );
  }

  static ToolCallTiming _decodeToolCallTiming(
    Object? json, {
    required String path,
  }) {
    final map = _requireMap(json, path);
    return ToolCallTiming(
      id: ToolCallId(field0: _requireString(map, _kKeyId, path)),
      durationMs: _requireBigInt(map, _kKeyDurationMs, path),
    );
  }

  static HumanPromptAnchor _decodeHumanPromptAnchor(
    Object? json, {
    required String path,
  }) {
    final map = _requireMap(json, path);
    return HumanPromptAnchor(
      messageId: MessageId(field0: _requireString(map, _kKeyMessageId, path)),
      turnNumber: _requireInt(map, _kKeyTurnNumber, path),
      messageIndex: _requireBigInt(map, _kKeyMessageIndex, path),
      snippet: _requireString(map, _kKeySnippet, path),
      followingToolSteps: _requireInt(map, _kKeyFollowingToolSteps, path),
    );
  }

  static InFlightTurnRef _decodeInFlightTurnRef(
    Object? json, {
    required String path,
  }) {
    final map = _requireMap(json, path);
    return InFlightTurnRef(
      convId: ConversationId(field0: _requireString(map, _kKeyConvId, path)),
      turnId: TurnId(field0: _requireString(map, _kKeyTurnId, path)),
      startedAtSecs: _requireBigInt(map, _kKeyStartedAtSecs, path),
    );
  }

  static T _decodeEnum<T extends Enum>(
    String raw,
    List<T> values,
    String Function(T) wireOf,
    String path,
  ) {
    for (final value in values) {
      if (wireOf(value) == raw) return value;
    }
    throw TrajectoryJsonFormatException(
      path: path,
      reason: "unknown variant '$raw'; expected one of "
          '${values.map(wireOf).toList()}',
    );
  }

  static Map<String, Object?> _requireMap(Object? json, String path) {
    if (json is Map<String, Object?>) return json;
    if (json is Map) return json.cast<String, Object?>();
    throw TrajectoryJsonFormatException(
      path: path,
      reason: 'expected JSON object, got ${json.runtimeType}',
    );
  }

  static List<T> _requireList<T>(
    Map<String, Object?> map,
    String key,
    String path,
    T Function(Object? raw, {required String path}) decodeItem,
  ) {
    final raw = map[key];
    if (raw is! List) {
      throw TrajectoryJsonFormatException(
        path: '$path.$key',
        reason: 'expected JSON array, got ${raw.runtimeType}',
      );
    }
    final out = <T>[];
    for (int i = 0; i < raw.length; i++) {
      out.add(decodeItem(raw[i], path: '$path.$key[$i]'));
    }
    return out;
  }

  static String _requireStringValue(Object? raw, String path) {
    if (raw is String) return raw;
    throw TrajectoryJsonFormatException(
      path: path,
      reason: 'expected string, got ${raw.runtimeType}',
    );
  }

  static String _requireString(
    Map<String, Object?> map,
    String key,
    String path,
  ) =>
      _requireStringValue(map[key], '$path.$key');

  static String? _optionalString(
    Map<String, Object?> map,
    String key,
    String path,
  ) =>
      switch (map[key]) {
        null => null,
        final Object raw => _requireStringValue(raw, '$path.$key'),
      };

  static bool _requireBool(Map<String, Object?> map, String key, String path) {
    final raw = map[key];
    if (raw is bool) return raw;
    throw TrajectoryJsonFormatException(
      path: '$path.$key',
      reason: 'expected boolean, got ${raw.runtimeType}',
    );
  }

  static int _requireIntValue(Object? raw, String path) {
    if (raw is int) return raw;
    throw TrajectoryJsonFormatException(
      path: path,
      reason: 'expected integer, got ${raw.runtimeType}',
    );
  }

  static int _requireInt(Map<String, Object?> map, String key, String path) =>
      _requireIntValue(map[key], '$path.$key');

  static int? _optionalInt(Map<String, Object?> map, String key, String path) =>
      switch (map[key]) {
        null => null,
        final Object raw => _requireIntValue(raw, '$path.$key'),
      };

  static BigInt _requireBigInt(
    Map<String, Object?> map,
    String key,
    String path,
  ) =>
      BigInt.from(_requireIntValue(map[key], '$path.$key'));

  static BigInt? _optionalBigInt(
    Map<String, Object?> map,
    String key,
    String path,
  ) =>
      switch (map[key]) {
        null => null,
        final Object raw => BigInt.from(_requireIntValue(raw, '$path.$key')),
      };

  static double _requireDouble(
    Map<String, Object?> map,
    String key,
    String path,
  ) {
    final raw = map[key];
    if (raw is num) return raw.toDouble();
    throw TrajectoryJsonFormatException(
      path: '$path.$key',
      reason: 'expected number, got ${raw.runtimeType}',
    );
  }
}
