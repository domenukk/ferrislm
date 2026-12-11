// ignore_for_file: invalid_use_of_internal_member

import 'dart:async';
import 'dart:convert';

import '../../features/benchmark/models/model_benchmark_report.dart';
import '../../rust/api/benchmark.dart' as frb_benchmark;
import '../../rust/api/chat.dart' as frb_chat_ffi;
import '../../rust/frb_generated.dart';
import 'frb_backend_service.dart';
import 'frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'frb_chat_event_ffi_io.dart';

/// Native FFI bridge for running, monitoring, and cancelling model benchmarks.
class FrbBenchmarkBridge {
  const FrbBenchmarkBridge();

  static bool cancelRequested = false;

  /// Streams model benchmark progress and scorecard events from Rust FFI
  /// `run_model_benchmark_stream` (`crates/flm-ffi/src/api/benchmark.rs:70`) (`L139.A.1`, `L168.A.2`).
  Stream<ModelBenchmarkEvent> runModelBenchmarkStream({
    required String modelId,
    required String preset,
    String? customPrompt,
    ModelBenchmarkConfig? config,
    FrbBackendFfiBindings? bindings,
    bool Function()? isCancelRequested,
  }) async* {
    final ModelBenchmarkConfig effective = config ??
        ModelBenchmarkConfig(
          modelId: modelId,
          presetName: preset,
          promptTokens: 32,
          decodeTokens: 16,
          promptText: customPrompt,
        );
    final FrbBackendFfiBindings resolved = bindings ??
        FrbBackendFfiBindings.active ??
        createDefaultFrbBackendFfiBindings();
    if (!(resolved.isInitialized?.call() ?? true)) {
      throw StateError(
        'RustLib FFI is not initialized; cannot run model benchmark for "${effective.modelId}".',
      );
    }
    await for (final ModelBenchmarkEvent event
        in resolved.runModelBenchmarkStream(config: effective)) {
      final bool cancelled = isCancelRequested?.call() ?? cancelRequested;
      if (cancelled && event is! ModelBenchmarkCancelledEvent) {
        final int completed = switch (event) {
          ModelBenchmarkDecodeTokenEvent(:final int index) => index,
          _ => 0,
        };
        yield ModelBenchmarkCancelledEvent(completedTokens: completed);
        return;
      }
      yield event;
    }
  }

  /// Cancels an active model benchmark via Rust FFI `cancel_active_model_benchmark`
  /// (`crates/flm-ffi/src/api/benchmark.rs:158`) (`L139.A.1`, `L168.A.2`).
  Future<bool> cancelActiveBenchmark({
    FrbBackendFfiBindings? bindings,
  }) async {
    cancelRequested = true;
    final FrbBackendFfiBindings resolved = bindings ??
        FrbBackendFfiBindings.active ??
        createDefaultFrbBackendFfiBindings();
    if (!(resolved.isInitialized?.call() ?? true)) {
      return false;
    }
    return resolved.cancelActiveModelBenchmark();
  }
}

/// Default implementation of [runModelBenchmarkStream] dispatching through [runModelBenchmarkEvents] (`L168.A.2`).
Stream<ModelBenchmarkEvent> defaultRunModelBenchmarkStream({
  required ModelBenchmarkConfig config,
}) =>
    runModelBenchmarkEvents(
      config: config,
      eventParser: parseModelBenchmarkEventFromJson,
    );

/// Streams non-opaque [ModelBenchmarkEvent] frames from Rust FFI (`L168.A.2`).
Stream<ModelBenchmarkEvent> runModelBenchmarkEvents({
  required ModelBenchmarkConfig config,
  required ModelBenchmarkEvent Function(Map<String, dynamic> json) eventParser,
}) async* {
  if (!RustLib.instance.initialized) {
    throw StateError('RustLib is not initialized.');
  }
  if (RustLib.instance.api is! RustLibApiImpl) {
    try {
      final Stream<frb_benchmark.ModelBenchmarkEvent> stream =
          frb_benchmark.runModelBenchmarkStream(
        config: DartModelBenchmarkConfig.fromDomain(config),
      );
      bool yieldedAny = false;
      await for (final frb_benchmark.ModelBenchmarkEvent ev in stream) {
        if (ev is DartModelBenchmarkEvent) {
          yieldedAny = true;
          yield ev.event;
        }
      }
      if (yieldedAny) {
        return;
      }
    } on Object {
      // Fall through to native C-FFI benchmark dispatch.
    }
  }
  final String payload = jsonEncode(<String, Object?>{
    'model_id': config.modelId,
    'preset': config.presetName,
    'preset_name': config.presetName,
    'prompt_tokens': config.promptTokens,
    'decode_tokens': config.decodeTokens,
    'warmup_tokens': config.warmupTokens,
    'prompt_text': config.promptText,
  });
  final String rawJson =
      DynamicLibraryChatRuntimeService.instance.dispatchBenchmarkRpc(payload);
  if (rawJson.trim().isEmpty) {
    throw StateError(
      'Native FFI run_model_benchmark_stream returned empty payload for "${config.modelId}".',
    );
  }
  final Object? decoded = jsonDecode(rawJson);
  if (decoded is List<dynamic>) {
    for (final Object? item in decoded) {
      if (item is Map<String, dynamic>) {
        yield eventParser(item);
      }
    }
    return;
  }
  if (decoded is Map<String, dynamic>) {
    yield eventParser(decoded);
    return;
  }
  throw FormatException('Invalid benchmark event stream payload: $rawJson');
}

/// Concrete Dart wrapper around [ModelBenchmarkConfig] implementing [frb_benchmark.ModelBenchmarkConfig] (`L168.A.2`).
class DartModelBenchmarkConfig implements frb_benchmark.ModelBenchmarkConfig {
  final String modelId;
  final String presetName;
  final int promptTokens;
  final int decodeTokens;
  final int warmupTokens;
  final String? promptText;

  const DartModelBenchmarkConfig({
    required this.modelId,
    required this.presetName,
    required this.promptTokens,
    required this.decodeTokens,
    this.warmupTokens = 4,
    this.promptText,
  });

  factory DartModelBenchmarkConfig.fromDomain(ModelBenchmarkConfig config) =>
      DartModelBenchmarkConfig(
        modelId: config.modelId,
        presetName: config.presetName,
        promptTokens: config.promptTokens,
        decodeTokens: config.decodeTokens,
        warmupTokens: config.warmupTokens,
        promptText: config.promptText,
      );

  ModelBenchmarkConfig toDomain() => ModelBenchmarkConfig(
        modelId: modelId,
        presetName: presetName,
        promptTokens: promptTokens,
        decodeTokens: decodeTokens,
        warmupTokens: warmupTokens,
        promptText: promptText,
      );

  @override
  void dispose() {}

  @override
  bool get isDisposed => false;
}

/// Concrete Dart wrapper around [ModelBenchmarkEvent] implementing [frb_benchmark.ModelBenchmarkEvent] (`L168.A.2`).
class DartModelBenchmarkEvent implements frb_benchmark.ModelBenchmarkEvent {
  final ModelBenchmarkEvent event;

  const DartModelBenchmarkEvent(this.event);

  @override
  void dispose() {}

  @override
  bool get isDisposed => false;
}

/// Default implementation of [cancelActiveModelBenchmark] dispatching to `frb_benchmark.cancelModelBenchmark` (`L168.A.2`).
Future<bool> defaultCancelActiveModelBenchmark() async {
  if (!RustLib.instance.initialized) {
    return false;
  }
  try {
    return await frb_benchmark.cancelModelBenchmark();
  } on Object {
    final String raw = DynamicLibraryChatRuntimeService.instance
        .dispatchBenchmarkRpc('{"op":"cancel"}');
    if (raw.trim().isNotEmpty) {
      final Object? decoded = jsonDecode(raw);
      if (decoded is bool) {
        return decoded;
      }
      if (decoded is Map<String, dynamic> && decoded['cancelled'] is bool) {
        return decoded['cancelled'] as bool;
      }
    }
    await frb_chat_ffi.stop(turn: '');
    return true;
  }
}

/// Parses a JSON-serialized [`ModelBenchmarkEvent`] emitted by `crates/flm-ffi/src/api/benchmark.rs` (`L139.A.1`).
ModelBenchmarkEvent parseModelBenchmarkEventFromJson(
  Map<String, dynamic> json,
) {
  final String kind =
      (json['kind'] ?? json['type'] ?? json['event_type'] ?? '').toString();
  final Map<String, dynamic> progress =
      (json['progress'] as Map<String, dynamic>?) ?? json;
  return switch (kind) {
    'warmup' || 'Warmup' => ModelBenchmarkWarmupEvent(
        ModelBenchmarkPhaseProgress(
          phase: progress['phase'] as String? ?? 'warmup',
          completedTokens: (progress['completed_tokens'] as num?)?.toInt() ?? 0,
          totalTokens: (progress['total_tokens'] as num?)?.toInt() ?? 0,
          elapsedMs: (progress['elapsed_ms'] as num?)?.toDouble() ?? 0.0,
          statusMessage: progress['status_message'] as String? ?? '',
        ),
      ),
    'prefill' || 'Prefill' => ModelBenchmarkPrefillEvent(
        ModelBenchmarkPhaseProgress(
          phase: progress['phase'] as String? ?? 'prefill',
          completedTokens: (progress['completed_tokens'] as num?)?.toInt() ?? 0,
          totalTokens: (progress['total_tokens'] as num?)?.toInt() ?? 0,
          elapsedMs: (progress['elapsed_ms'] as num?)?.toDouble() ?? 0.0,
          statusMessage: progress['status_message'] as String? ?? '',
        ),
      ),
    'decode_token' || 'DecodeToken' => ModelBenchmarkDecodeTokenEvent(
        index: (json['index'] as num?)?.toInt() ?? 1,
        total: (json['total'] as num?)?.toInt() ?? 1,
        tokenText: json['token_text'] as String? ?? '',
        instantaneousTokPerS:
            (json['instantaneous_tok_per_s'] as num?)?.toDouble() ?? 0.0,
        rssBytes: (json['rss_bytes'] as num?)?.toInt() ?? 0,
        vramBytes: (json['vram_bytes'] as num?)?.toInt() ?? 0,
      ),
    'cancelled' || 'Cancelled' => ModelBenchmarkCancelledEvent(
        completedTokens: (json['completed_tokens'] as num?)?.toInt() ?? 0,
      ),
    'completed' || 'Completed' => ModelBenchmarkCompletedEvent(
        parseModelBenchmarkReportFromJson(
          (json['report'] as Map<String, dynamic>?) ?? json,
        ),
      ),
    _ => ModelBenchmarkCompletedEvent(parseModelBenchmarkReportFromJson(json)),
  };
}

/// Parses a JSON-serialized [`ModelBenchmarkReport`] from benchmark telemetry payload.
ModelBenchmarkReport parseModelBenchmarkReportFromJson(
  Map<String, dynamic> json,
) {
  final List<PhaseBreakdownEntry> phases =
      (json['phase_breakdown'] as List<dynamic>? ?? const <dynamic>[])
          .whereType<Map<String, dynamic>>()
          .map(
            (Map<String, dynamic> p) => PhaseBreakdownEntry(
              phaseKey: p['phase_key'] as String? ?? '',
              label: p['label'] as String? ?? '',
              durationUs: (p['duration_us'] as num?)?.toDouble() ?? 0.0,
              percentage: (p['percentage'] as num?)?.toDouble() ?? 0.0,
            ),
          )
          .toList(growable: false);
  final Map<String, dynamic> r =
      (json['residency_receipt'] as Map<String, dynamic>?) ??
          const <String, dynamic>{};
  return ModelBenchmarkReport(
    modelId: json['model_id'] as String? ?? '',
    presetName: json['preset_name'] as String? ?? '',
    promptTokens: (json['prompt_tokens'] as num?)?.toInt() ?? 0,
    decodeTokens: (json['decode_tokens'] as num?)?.toInt() ?? 0,
    warmupTokens: (json['warmup_tokens'] as num?)?.toInt() ?? 0,
    prefillTokPerS: (json['prefill_tok_per_s'] as num?)?.toDouble() ?? 0.0,
    decodeTokPerS: (json['decode_tok_per_s'] as num?)?.toDouble() ?? 0.0,
    ttftMs: (json['ttft_ms'] as num?)?.toDouble() ?? 0.0,
    itlP10Ms: (json['itl_p10_ms'] as num?)?.toDouble() ?? 0.0,
    itlP50Ms: (json['itl_p50_ms'] as num?)?.toDouble() ?? 0.0,
    itlP90Ms: (json['itl_p90_ms'] as num?)?.toDouble() ?? 0.0,
    itlMpr: (json['itl_mpr'] as num?)?.toDouble() ?? 1.0,
    gpuSaturationPct: (json['gpu_saturation_pct'] as num?)?.toDouble() ?? 0.0,
    peakRssBytes: (json['peak_rss_bytes'] as num?)?.toInt() ?? 0,
    peakVramBytes: (json['peak_vram_bytes'] as num?)?.toInt() ?? 0,
    phaseBreakdown: phases,
    residencyReceipt: ResidencyAndMemoryReceipt(
      residencyClass: r['residency_class'] as String? ?? 'Class D',
      streamMode: r['stream_mode'] as String? ?? 'ZeroIo',
      expertHitRatePct: (r['expert_hit_rate_pct'] as num?)?.toDouble() ?? 0.0,
      slotPoolAdmittedSlots:
          (r['slot_pool_admitted_slots'] as num?)?.toInt() ?? 0,
      slotPoolCapacitySlots:
          (r['slot_pool_capacity_slots'] as num?)?.toInt() ?? 0,
      peakRssBytes: (r['peak_rss_bytes'] as num?)?.toInt() ?? 0,
      rssBudgetBytes: (r['rss_budget_bytes'] as num?)?.toInt() ?? 0,
      peakVramBytes: (r['peak_vram_bytes'] as num?)?.toInt() ?? 0,
      vramBudgetBytes: (r['vram_budget_bytes'] as num?)?.toInt() ?? 0,
    ),
    generatedPreview: json['generated_preview'] as String? ?? '',
    markdownReceipt: json['markdown_receipt'] as String? ?? '',
    jsonReceipt: json['json_receipt'] as String? ?? '{}',
  );
}
