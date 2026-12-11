// GENERATED CODE - DO NOT MODIFY BY HAND.
// Wire discriminators and strict field readers.
// Source of truth: crates/flm-web/src/protocol.rs
// Regenerate with: python3 scripts/gen_worker_protocol.py
// Checked in CI by: python3 scripts/check_generated.py
// WorkerRequest tags: `"initialize"`, `"generate"`, `"abort"`, `"probe"`, `"download_hf_model"`, `"list_cached_opfs_models"`, `"delete_opfs_model"`, `"render_markdown"`, `"render_highlighted_code"`, `"config_snapshot"`, `"config_apply_key_values"`, `"bench_kv_cache"`
// WorkerResponse tags: `"init_result"`, `"token_chunk"`, `"tool_calls"`, `"finish"`, `"error"`, `"probe_result"`, `"download_progress"`, `"cached_models_list"`, `"model_deleted"`, `"markdown_document"`, `"highlighted_code"`, `"config_snapshot_ready"`, `"kv_cache_bench_report"`

const String kWorkerProtocolTypeKey = 'type';
const String kWorkerProtocolTopKKey = 'top_k';
const String kWorkerProtocolSeedKey = 'seed';
const String kWorkerProtocolSessionIdKey = 'session_id';
const String kWorkerProtocolEnableThinkingKey = 'enable_thinking';
const String kWorkerProtocolReasoningBudgetKey = 'reasoning_budget';
const String kWorkerProtocolClientHandlesToolCallsKey =
    'client_handles_tool_calls';
const String kWorkerProtocolTypeToolCalls = 'tool_calls';

/// Reads a required integer field of [variant], throwing [FormatException] when absent or non-numeric.
int requireWorkerInt(Map<String, dynamic> map, String key, String variant) {
  final Object? value = map[key];
  if (value is num) return value.toInt();
  throw FormatException('$variant is missing numeric field "$key": $map');
}

/// Reads a required floating-point field of [variant], throwing [FormatException] when absent or non-numeric.
double requireWorkerDouble(
    Map<String, dynamic> map, String key, String variant) {
  final Object? value = map[key];
  if (value is num) return value.toDouble();
  throw FormatException('$variant is missing numeric field "$key": $map');
}

/// Reads a required string field of [variant], throwing [FormatException] when absent or not a string.
String requireWorkerString(
    Map<String, dynamic> map, String key, String variant) {
  final Object? value = map[key];
  if (value is String) return value;
  throw FormatException('$variant is missing string field "$key": $map');
}

/// Reads a required boolean field of [variant], throwing [FormatException] when absent or not a bool.
bool requireWorkerBool(Map<String, dynamic> map, String key, String variant) {
  final Object? value = map[key];
  if (value is bool) return value;
  throw FormatException('$variant is missing boolean field "$key": $map');
}

/// Reads a required list field of [variant], throwing [FormatException] when absent or not a list.
List<Object?> requireWorkerList(
    Map<String, dynamic> map, String key, String variant) {
  final Object? value = map[key];
  if (value is List) return value;
  throw FormatException('$variant is missing list field "$key": $map');
}

/// Reads a required object field of [variant], throwing [FormatException] when absent or not a map.
Map<String, dynamic> requireWorkerMap(
    Map<String, dynamic> map, String key, String variant) {
  final Object? value = map[key];
  if (value is Map) return Map<String, dynamic>.from(value);
  throw FormatException('$variant is missing object field "$key": $map');
}

/// Reads a required list of JSON objects, throwing [FormatException] when absent, not a list, or holding a non-object entry.
List<Map<String, dynamic>> requireWorkerObjectList(
    Map<String, dynamic> map, String key, String variant) {
  final List<Object?> entries = requireWorkerList(map, key, variant);
  return entries.map((Object? entry) {
    if (entry is Map) return Map<String, dynamic>.from(entry);
    throw FormatException(
        '$variant has a non-object entry in list field "$key": $entry');
  }).toList(growable: false);
}

/// Canonical `snake_case` wire discriminator tags for `WorkerRequest`.
enum WorkerRequestWireType {
  initialize('initialize'),
  generate('generate'),
  abort('abort'),
  probe('probe'),
  downloadHfModel('download_hf_model'),
  listCachedOpfsModels('list_cached_opfs_models'),
  deleteOpfsModel('delete_opfs_model'),
  renderMarkdown('render_markdown'),
  renderHighlightedCode('render_highlighted_code');

  const WorkerRequestWireType(this.wireName);
  final String wireName;

  /// Parses a strict `snake_case` wire tag, throwing [FormatException] on legacy PascalCase or unknown tags.
  static WorkerRequestWireType fromWireName(String raw) {
    for (final WorkerRequestWireType candidate
        in WorkerRequestWireType.values) {
      if (candidate.wireName == raw) {
        return candidate;
      }
    }
    throw FormatException(
      'Unsupported or non-snake_case WorkerRequest discriminator "$raw"',
    );
  }
}

/// Canonical `snake_case` wire discriminator tags for `WorkerResponse`.
enum WorkerResponseWireType {
  initResult('init_result'),
  tokenChunk('token_chunk'),
  toolCalls(kWorkerProtocolTypeToolCalls),
  finish('finish'),
  error('error'),
  probeResult('probe_result'),
  downloadProgress('download_progress'),
  cachedModelsList('cached_models_list'),
  modelDeleted('model_deleted'),
  markdownDocument('markdown_document'),
  highlightedCode('highlighted_code');

  const WorkerResponseWireType(this.wireName);
  final String wireName;

  /// Parses a strict `snake_case` wire tag, throwing [FormatException] on legacy PascalCase or unknown tags.
  static WorkerResponseWireType fromWireName(String raw) {
    for (final WorkerResponseWireType candidate
        in WorkerResponseWireType.values) {
      if (candidate.wireName == raw) {
        return candidate;
      }
    }
    throw FormatException(
      'Unsupported or non-snake_case WorkerResponse discriminator "$raw"',
    );
  }
}

/// Message author role matching `flm_agent::Role` (`System`, `User`, `Assistant`, `Tool`).
enum WorkerChatRole {
  system('System'),
  user('User'),
  assistant('Assistant'),
  tool('Tool');

  const WorkerChatRole(this.wireName);
  final String wireName;
  static WorkerChatRole fromWireName(String raw) {
    final String normalized = raw.trim().toLowerCase();
    return switch (normalized) {
      'system' => WorkerChatRole.system,
      'user' => WorkerChatRole.user,
      'assistant' => WorkerChatRole.assistant,
      'tool' => WorkerChatRole.tool,
      _ => throw FormatException('Unknown WorkerChatRole "$raw"'),
    };
  }
}
