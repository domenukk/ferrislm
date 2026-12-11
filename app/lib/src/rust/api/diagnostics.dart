// ignore_for_file: invalid_use_of_internal_member, unused_import, unnecessary_import, non_constant_identifier_names

import 'dart:convert';

import 'package:flutter/foundation.dart';

import '../../core/markdown/rust_markdown_bridge.dart';
import '../../core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) '../../core/services/frb_chat_event_ffi_io.dart';
import '../frb_generated.dart';

/// Diagnostic string when no model is attached to provide a context window (`crates/flm-common/src/context_ledger.rs:29`).
const String strCapacityModelNotAttached = 'context: model not attached';

/// Diagnostic string when a checkpoint declares a zero-length context window (`crates/flm-common/src/context_ledger.rs:31`).
const String strCapacityZeroWindow =
    'context: checkpoint declared zero max_position_embeddings';

/// Named zone within the model context window (`crates/flm-common/src/context_ledger.rs:227`, `L114.D.1`, `L139.F.1`).
enum ContextZoneDto {
  /// Zone 0a: System prompt and persona instructions.
  systemPrompt('system_prompt', true),

  /// Zone 0b: Active tool declarations and JSON schemas.
  toolSchemas('tool_schemas', true),

  /// Zone 0c: Skills catalog and active `SKILL.md` frontmatter/bodies.
  skillCatalog('skill_catalog', true),

  /// Zone 1a: Workspace roots, file attachments metadata, and persistent memories.
  workspaceAndMemories('workspace_and_memories', false),

  /// Multimodal attachment placeholder token spans from `PromptPlan`.
  attachments('attachments', false),

  /// Zone 2: Conversation turn history, reasoning traces, and tool call outputs.
  conversation('conversation', false);

  final String wireKey;
  final bool cachedInZone0ByDefault;

  const ContextZoneDto(this.wireKey, this.cachedInZone0ByDefault);

  static ContextZoneDto fromWire(String raw) {
    return switch (raw.trim()) {
      'system_prompt' || 'SystemPrompt' => ContextZoneDto.systemPrompt,
      'tool_schemas' || 'ToolSchemas' => ContextZoneDto.toolSchemas,
      'skill_catalog' || 'SkillCatalog' => ContextZoneDto.skillCatalog,
      'workspace_and_memories' ||
      'WorkspaceAndMemories' =>
        ContextZoneDto.workspaceAndMemories,
      'attachments' || 'Attachments' => ContextZoneDto.attachments,
      _ => ContextZoneDto.conversation,
    };
  }
}

/// Context window capacity sum type (`crates/flm-common/src/context_ledger.rs:77`, `L114.D.1`, `L139.F.1`).
sealed class ContextCapacityDto {
  const ContextCapacityDto();

  /// Concrete capacity derived from `ModelConfig.max_position_embeddings`.
  const factory ContextCapacityDto.known(int maxTokens) =
      ContextCapacityKnownDto;

  /// No model is attached, or the checkpoint did not declare a valid token window.
  const factory ContextCapacityDto.unavailable({
    String reason,
  }) = ContextCapacityUnavailableDto;

  Map<String, Object?> toJson();

  factory ContextCapacityDto.fromJson(Map<String, dynamic> json) {
    final String status = (json['status'] ?? '').toString();
    if (status == 'known') {
      final int limit = (json['value'] as num?)?.toInt() ?? 0;
      return ContextCapacityDto.known(limit);
    }
    final Object? val = json['value'];
    if (val is Map<String, dynamic> && val['reason'] != null) {
      return ContextCapacityDto.unavailable(reason: val['reason'].toString());
    }
    return ContextCapacityDto.unavailable(
      reason: (json['reason'] ?? strCapacityModelNotAttached).toString(),
    );
  }
}

/// Concrete known token capacity.
final class ContextCapacityKnownDto extends ContextCapacityDto {
  final int maxTokens;

  const ContextCapacityKnownDto(this.maxTokens);

  @override
  Map<String, Object?> toJson() => <String, Object?>{
        'status': 'known',
        'value': maxTokens,
      };
}

/// Unavailable context capacity with a typed reason.
final class ContextCapacityUnavailableDto extends ContextCapacityDto {
  final String reason;

  const ContextCapacityUnavailableDto({
    this.reason = strCapacityModelNotAttached,
  });

  @override
  Map<String, Object?> toJson() => <String, Object?>{
        'status': 'unavailable',
        'reason': reason,
      };
}

/// Measured token occupancy for a single [ContextZoneDto] (`crates/flm-common/src/context_ledger.rs:274`).
class ContextZoneUsageDto {
  final ContextZoneDto zone;
  final int tokens;
  final bool cachedInZone0;

  const ContextZoneUsageDto({
    required this.zone,
    required this.tokens,
    required this.cachedInZone0,
  });

  Map<String, Object?> toJson() => <String, Object?>{
        'zone': zone.wireKey,
        'tokens': tokens,
        'cached_in_zone0': cachedInZone0,
      };

  factory ContextZoneUsageDto.fromJson(Map<String, dynamic> json) {
    final ContextZoneDto z =
        ContextZoneDto.fromWire((json['zone'] ?? 'conversation').toString());
    return ContextZoneUsageDto(
      zone: z,
      tokens: (json['tokens'] as num?)?.toInt() ?? 0,
      cachedInZone0:
          (json['cached_in_zone0'] as bool?) ?? z.cachedInZone0ByDefault,
    );
  }
}

/// Tokenizer-measured conversation context ledger (`crates/flm-common/src/context_ledger.rs:299`, `L114.D.1`, `L139.F.1`).
class ContextLedgerDto {
  final ContextCapacityDto capacity;
  final List<ContextZoneUsageDto> zones;
  final int used;

  const ContextLedgerDto({
    required this.capacity,
    required this.zones,
    required this.used,
  });

  /// Returns the measured token count for [zone] (`0` if absent).
  int zoneTokens(ContextZoneDto zone) {
    for (final ContextZoneUsageDto entry in zones) {
      if (entry.zone == zone) {
        return entry.tokens;
      }
    }
    return 0;
  }

  Map<String, Object?> toJson() => <String, Object?>{
        'capacity': capacity.toJson(),
        'zones': zones.map((ContextZoneUsageDto z) => z.toJson()).toList(),
        'used': used,
      };

  factory ContextLedgerDto.fromJson(Map<String, dynamic> json) {
    final Map<String, dynamic> capMap = json['capacity'] is Map<String, dynamic>
        ? json['capacity'] as Map<String, dynamic>
        : const <String, dynamic>{};
    final List<ContextZoneUsageDto> parsedZones =
        (json['zones'] as List<dynamic>? ?? const <dynamic>[])
            .whereType<Map<String, dynamic>>()
            .map(ContextZoneUsageDto.fromJson)
            .toList(growable: false);
    final int sumUsed = parsedZones.fold<int>(
      0,
      (int acc, ContextZoneUsageDto z) => acc + z.tokens,
    );
    return ContextLedgerDto(
      capacity: ContextCapacityDto.fromJson(capMap),
      zones: parsedZones,
      used: (json['used'] as num?)?.toInt() ?? sumUsed,
    );
  }
}

/// Mirror of `flm_runtime::RenderedPromptDiagnostic` (`crates/flm-ffi/src/api/diagnostics.rs:204`, `L114.B.1`, `L139.F.1`).
class RenderedPromptDiagnosticDto {
  final String chatTemplateStyle;
  final String modelType;
  final int renderedByteLen;
  final String leadingPreview;
  final String trailingPreview;

  const RenderedPromptDiagnosticDto({
    required this.chatTemplateStyle,
    required this.modelType,
    required this.renderedByteLen,
    required this.leadingPreview,
    required this.trailingPreview,
  });

  Map<String, Object?> toJson() => <String, Object?>{
        'chat_template_style': chatTemplateStyle,
        'model_type': modelType,
        'rendered_byte_len': renderedByteLen,
        'leading_preview': leadingPreview,
        'trailing_preview': trailingPreview,
      };

  factory RenderedPromptDiagnosticDto.fromJson(Map<String, dynamic> json) {
    return RenderedPromptDiagnosticDto(
      chatTemplateStyle: (json['chat_template_style'] ?? '').toString(),
      modelType: (json['model_type'] ?? '').toString(),
      renderedByteLen: (json['rendered_byte_len'] as num?)?.toInt() ?? 0,
      leadingPreview: (json['leading_preview'] ?? '').toString(),
      trailingPreview: (json['trailing_preview'] ?? '').toString(),
    );
  }
}

/// Mirror of `flm_runtime::SubmittedSamplingDiagnostic` (`crates/flm-ffi/src/api/diagnostics.rs:211`, `L114.B.1`, `L139.F.1`).
class SubmittedSamplingDiagnosticDto {
  final double temperature;
  final double? topP;
  final int? topK;
  final double? repetitionPenalty;
  final int? seed;

  const SubmittedSamplingDiagnosticDto({
    required this.temperature,
    this.topP,
    this.topK,
    this.repetitionPenalty,
    this.seed,
  });

  Map<String, Object?> toJson() => <String, Object?>{
        'temperature': temperature,
        'top_p': topP,
        'top_k': topK,
        'repetition_penalty': repetitionPenalty,
        'seed': seed,
      };

  factory SubmittedSamplingDiagnosticDto.fromJson(Map<String, dynamic> json) {
    return SubmittedSamplingDiagnosticDto(
      temperature: (json['temperature'] as num?)?.toDouble() ?? 0.0,
      topP: (json['top_p'] as num?)?.toDouble(),
      topK: (json['top_k'] as num?)?.toInt(),
      repetitionPenalty: (json['repetition_penalty'] as num?)?.toDouble(),
      seed: (json['seed'] as num?)?.toInt(),
    );
  }
}

/// Counts tokens for [text] via `crates/flm-ffi/src/api/diagnostics.rs:100` (`L114.D.1`, `L139.F.1`, `L168.A.2`).
Future<int> countTokens({required String text}) async {
  if (!RustLib.instance.initialized) {
    throw StateError('RustLib is not initialized for countTokens');
  }
  final String payload = jsonEncode(<String, Object?>{
    'op': 'count_tokens',
    'text': text,
  });
  final String rawJson =
      DynamicLibraryChatRuntimeService.instance.dispatchDiagnosticsRpc(payload);
  final Object? decoded = jsonDecode(rawJson);
  if (decoded is int) {
    return decoded;
  }
  if (decoded is Map<String, dynamic> && decoded['tokens'] is num) {
    return (decoded['tokens'] as num).toInt();
  }
  throw StateError('Unexpected countTokens FFI payload: $rawJson');
}

/// Snake-case FFI alias for [countTokens] (`crates/flm-ffi/src/api/diagnostics.rs:100`).
Future<int> count_tokens({required String text}) => countTokens(text: text);

/// Assembles a tokenizer-measured [ContextLedgerDto] for a conversation (`crates/flm-ffi/src/api/diagnostics.rs:114`, `L114.D.1`, `L139.F.1`, `L168.A.2`).
Future<ContextLedgerDto> measureConversationContextLedger({
  required ContextCapacityDto capacity,
  String systemPrompt = '',
  String toolSchemas = '',
  String skillCatalog = '',
  String workspaceAndMemories = '',
  String conversationText = '',
  List<int> attachmentSpans = const <int>[],
}) async {
  if (!RustLib.instance.initialized) {
    throw StateError(
      'RustLib is not initialized for measureConversationContextLedger',
    );
  }
  final String payload = jsonEncode(<String, Object?>{
    'op': 'measure_conversation_context_ledger',
    'capacity': capacity.toJson(),
    'system_prompt': systemPrompt,
    'tool_schemas': toolSchemas,
    'skill_catalog': skillCatalog,
    'workspace_and_memories': workspaceAndMemories,
    'conversation_text': conversationText,
    'attachment_spans': attachmentSpans,
  });
  final String rawJson =
      DynamicLibraryChatRuntimeService.instance.dispatchDiagnosticsRpc(payload);
  final Object? decoded = jsonDecode(rawJson);
  if (decoded is Map<String, dynamic> && decoded.containsKey('zones')) {
    return ContextLedgerDto.fromJson(decoded);
  }
  throw StateError(
    'Unexpected measureConversationContextLedger FFI payload: $rawJson',
  );
}

/// Snake-case FFI alias for [measureConversationContextLedger] (`crates/flm-ffi/src/api/diagnostics.rs:114`).
Future<ContextLedgerDto> measure_conversation_context_ledger({
  required ContextCapacityDto capacity,
  String systemPrompt = '',
  String toolSchemas = '',
  String skillCatalog = '',
  String workspaceAndMemories = '',
  String conversationText = '',
  List<int> attachmentSpans = const <int>[],
}) =>
    measureConversationContextLedger(
      capacity: capacity,
      systemPrompt: systemPrompt,
      toolSchemas: toolSchemas,
      skillCatalog: skillCatalog,
      workspaceAndMemories: workspaceAndMemories,
      conversationText: conversationText,
      attachmentSpans: attachmentSpans,
    );

/// Renders the context HUD summary string from a [ContextLedgerDto] (`crates/flm-ffi/src/api/diagnostics.rs:145`, `L139.F.1`, `L168.A.2`).
///
/// Never emits `'%'` when `ledger.capacity` is [ContextCapacityUnavailableDto].
Future<String> renderContextHudLabel({required ContextLedgerDto ledger}) async {
  if (!RustLib.instance.initialized) {
    throw StateError('RustLib is not initialized for renderContextHudLabel');
  }
  final String payload = jsonEncode(<String, Object?>{
    'op': 'render_context_hud_label',
    'ledger': ledger.toJson(),
  });
  final String rawJson =
      DynamicLibraryChatRuntimeService.instance.dispatchDiagnosticsRpc(payload);
  final Object? decoded = jsonDecode(rawJson);
  if (decoded is String && decoded.isNotEmpty) {
    return decoded;
  }
  if (decoded is Map<String, dynamic> && decoded['label'] is String) {
    return decoded['label'] as String;
  }
  throw StateError('Unexpected renderContextHudLabel FFI payload: $rawJson');
}

/// Snake-case FFI alias for [renderContextHudLabel] (`crates/flm-ffi/src/api/diagnostics.rs:145`).
Future<String> render_context_hud_label({required ContextLedgerDto ledger}) =>
    renderContextHudLabel(ledger: ledger);

/// Returns the most recently captured [RenderedPromptDiagnosticDto] from `flm-runtime` (`crates/flm-ffi/src/api/diagnostics.rs:204`, `L114.B.1`, `L139.F.1`, `L168.A.2`).
Future<RenderedPromptDiagnosticDto?>
    captureLastRenderedPromptDiagnostic() async {
  if (!RustLib.instance.initialized) {
    throw StateError(
      'RustLib is not initialized for captureLastRenderedPromptDiagnostic',
    );
  }
  final String payload = jsonEncode(<String, Object?>{
    'op': 'capture_last_rendered_prompt_diagnostic',
  });
  final String rawJson =
      DynamicLibraryChatRuntimeService.instance.dispatchDiagnosticsRpc(payload);
  if (rawJson.trim().isEmpty || rawJson.trim() == 'null') {
    return null;
  }
  final Object? decoded = jsonDecode(rawJson);
  if (decoded is Map<String, dynamic> &&
      decoded.containsKey('chat_template_style')) {
    return RenderedPromptDiagnosticDto.fromJson(decoded);
  }
  return null;
}

/// Snake-case FFI alias for [captureLastRenderedPromptDiagnostic] (`crates/flm-ffi/src/api/diagnostics.rs:204`).
Future<RenderedPromptDiagnosticDto?>
    capture_last_rendered_prompt_diagnostic() =>
        captureLastRenderedPromptDiagnostic();

/// Returns the most recently captured [SubmittedSamplingDiagnosticDto] from `flm-runtime` (`crates/flm-ffi/src/api/diagnostics.rs:211`, `L114.B.1`, `L139.F.1`, `L168.A.2`).
Future<SubmittedSamplingDiagnosticDto?>
    captureLastSubmittedSamplingDiagnostic() async {
  if (!RustLib.instance.initialized) {
    throw StateError(
      'RustLib is not initialized for captureLastSubmittedSamplingDiagnostic',
    );
  }
  final String payload = jsonEncode(<String, Object?>{
    'op': 'capture_last_submitted_sampling_diagnostic',
  });
  final String rawJson =
      DynamicLibraryChatRuntimeService.instance.dispatchDiagnosticsRpc(payload);
  if (rawJson.trim().isEmpty || rawJson.trim() == 'null') {
    return null;
  }
  final Object? decoded = jsonDecode(rawJson);
  if (decoded is Map<String, dynamic> && decoded.containsKey('temperature')) {
    return SubmittedSamplingDiagnosticDto.fromJson(decoded);
  }
  return null;
}

/// Snake-case FFI alias for [captureLastSubmittedSamplingDiagnostic] (`crates/flm-ffi/src/api/diagnostics.rs:211`).
Future<SubmittedSamplingDiagnosticDto?>
    capture_last_submitted_sampling_diagnostic() =>
        captureLastSubmittedSamplingDiagnostic();

/// On-demand drilldown payload for a single context zone, tool schema, or skill (`crates/flm-agent/src/context/budget.rs`).
@immutable
class ContextDrilldownDetailDto {
  final String target;
  final String title;
  final String zoneBadge;
  final int tokens;
  final int bytes;
  final String syntax;
  final String body;

  const ContextDrilldownDetailDto({
    required this.target,
    required this.title,
    required this.zoneBadge,
    required this.tokens,
    required this.bytes,
    required this.syntax,
    required this.body,
  });

  factory ContextDrilldownDetailDto.fromJson(Map<String, dynamic> json) {
    return ContextDrilldownDetailDto(
      target: (json['target'] ?? '').toString(),
      title: (json['title'] ?? '').toString(),
      zoneBadge: (json['zone_badge'] ?? '').toString(),
      tokens: (json['tokens'] as num?)?.toInt() ?? 0,
      bytes: (json['bytes'] as num?)?.toInt() ?? 0,
      syntax: (json['syntax'] ?? 'markdown').toString(),
      body: (json['body'] ?? '').toString(),
    );
  }
}

/// Queries the native Rust `ContextInspectorReport` metrics (tokens & UTF-8 bytes per zone, tool, and skill)
/// via `flm_diagnostics_rpc_json` (`'op': 'inspect_context_report'`).
///
/// Returns `null` if the native FFI library is unavailable.
Map<String, dynamic>? tryInspectContextReportSync({
  String? convId,
  int maxContextTokens = 131072,
  bool supportsTools = true,
}) {
  final Map<String, Object?> request = <String, Object?>{
    'op': 'inspect_context_report',
    'conv_id': convId,
    'max_context_tokens': maxContextTokens,
    'supports_tools': supportsTools,
  };
  try {
    final String rawJson = DynamicLibraryChatRuntimeService.instance
        .dispatchDiagnosticsRpc(jsonEncode(request));
    if (rawJson.trim().isNotEmpty && rawJson.trim() != 'null') {
      final Object? decoded = jsonDecode(rawJson);
      if (decoded is Map<String, dynamic> &&
          decoded.containsKey('system_instructions_tokens')) {
        return decoded;
      }
    }
  } catch (err) {
    debugPrint('tryInspectContextReportSync native fallback: $err');
  }
  final Map<String, dynamic>? webDecoded =
      RustMarkdownBridge.tryDispatchTerminalRpc(request);
  if (webDecoded != null &&
      webDecoded.containsKey('system_instructions_tokens')) {
    return webDecoded;
  }
  return null;
}

/// Queries the native Rust or browser WASM on-demand drilldown payload for [target] (`"system"`,
/// `"tools"`, `"skills"`, `"memory"`, `"summary"`, `"turns"`, or any individual tool/skill name).
///
/// Returns `null` if the target does not exist or neither FFI nor WASM bridge is available.
ContextDrilldownDetailDto? tryInspectContextDrilldownSync({
  required String target,
  String? convId,
  int maxContextTokens = 131072,
  bool supportsTools = true,
}) {
  final Map<String, Object?> request = <String, Object?>{
    'op': 'inspect_context_drilldown',
    'conv_id': convId,
    'target': target,
    'max_context_tokens': maxContextTokens,
    'supports_tools': supportsTools,
  };
  try {
    final String rawJson = DynamicLibraryChatRuntimeService.instance
        .dispatchDiagnosticsRpc(jsonEncode(request));
    if (rawJson.trim().isNotEmpty && rawJson.trim() != 'null') {
      final Object? decoded = jsonDecode(rawJson);
      if (decoded is Map<String, dynamic> &&
          decoded.containsKey('body') &&
          decoded.containsKey('title')) {
        return ContextDrilldownDetailDto.fromJson(decoded);
      }
    }
  } catch (err) {
    debugPrint('tryInspectContextDrilldownSync native fallback: $err');
  }
  final Map<String, dynamic>? webDecoded =
      RustMarkdownBridge.tryDispatchTerminalRpc(request);
  if (webDecoded != null &&
      webDecoded.containsKey('body') &&
      webDecoded.containsKey('title')) {
    return ContextDrilldownDetailDto.fromJson(webDecoded);
  }
  return null;
}
