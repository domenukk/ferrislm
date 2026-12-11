import 'package:flutter/foundation.dart';

import '../../../core/constants/benchmark_constants.dart';

/// Canonical execution phase classification for benchmark progress and breakdown (`L173.B.2`).
enum BenchmarkPhaseKind {
  warmup(wireKey: 'warmup', label: 'Warmup'),
  prefill(wireKey: 'prefill', label: 'Prefill'),
  decode(wireKey: 'decode', label: 'Decode'),
  attention(wireKey: 'attention', label: 'Attention'),
  moeRouter(wireKey: 'router', label: 'MoE Router'),
  moeExperts(wireKey: 'moe', label: 'MoE'),
  expertGemv(wireKey: 'gemv', label: 'Expert GEMV'),
  expertCacheIo(
    wireKey: 'slot_pool_repair_io',
    label: BenchmarkConstants.expertCacheIoLabel,
  ),
  gpuSubmitAndWait(wireKey: 'gpu_submit_and_wait', label: 'GPU Submit & Wait'),
  lmHead(wireKey: 'lm_head', label: 'LM Head'),
  awaitRoutingReadback(
    wireKey: 'await_routing_readback',
    label: 'Await Routing Readback',
  ),
  custom(wireKey: 'custom', label: '');

  const BenchmarkPhaseKind({required this.wireKey, required this.label});

  final String wireKey;
  final String label;

  static BenchmarkPhaseKind fromWire(String raw) {
    final String normalized =
        raw.trim().toLowerCase().replaceAll(RegExp(r'[\s\-/]+'), '_');
    return switch (normalized) {
      'warmup' => BenchmarkPhaseKind.warmup,
      'prefill' => BenchmarkPhaseKind.prefill,
      'decode' => BenchmarkPhaseKind.decode,
      'attention' || 'attn' => BenchmarkPhaseKind.attention,
      'router' || 'moe_router' => BenchmarkPhaseKind.moeRouter,
      'moe' => BenchmarkPhaseKind.moeExperts,
      'gemv' || 'expert_gemv' => BenchmarkPhaseKind.expertGemv,
      'io' ||
      'slotpool_repair_i_o' ||
      'slot_pool_repair_io' ||
      'expert_cache_io' =>
        BenchmarkPhaseKind.expertCacheIo,
      'gpu_submit_and_wait' => BenchmarkPhaseKind.gpuSubmitAndWait,
      'lm_head' => BenchmarkPhaseKind.lmHead,
      'await_routing_readback' => BenchmarkPhaseKind.awaitRoutingReadback,
      _ => BenchmarkPhaseKind.custom,
    };
  }
}

/// Canonical memory residency classification with user-facing display labels (`L173.B.2`).
enum ResidencyClassKind {
  classA(wireKey: 'class_a', label: 'In-Memory'),
  classB(wireKey: 'class_b', label: 'Cached'),
  classC(wireKey: 'class_c', label: 'Hybrid Streamed'),
  classD(wireKey: 'class_d', label: 'Disk-Streamed'),
  resident(wireKey: 'resident', label: 'In-Memory'),
  streaming(
    wireKey: 'tier_2_streaming',
    label: BenchmarkConstants.streamingLabel,
  ),
  custom(wireKey: 'custom', label: '');

  const ResidencyClassKind({required this.wireKey, required this.label});

  final String wireKey;
  final String label;

  static ResidencyClassKind fromWire(String raw) {
    final String normalized =
        raw.trim().toLowerCase().replaceAll(RegExp(r'[\s\-]+'), '_');
    return switch (normalized) {
      'class_a' => ResidencyClassKind.classA,
      'class_b' => ResidencyClassKind.classB,
      'class_c' => ResidencyClassKind.classC,
      'class_d' => ResidencyClassKind.classD,
      'resident' || 'tier_1_resident' => ResidencyClassKind.resident,
      'tier_2_streaming' ||
      'tier2streaming' ||
      'streaming' =>
        ResidencyClassKind.streaming,
      _ => ResidencyClassKind.custom,
    };
  }

  String formatDisplay(String raw) {
    if (this != ResidencyClassKind.custom) {
      return label;
    }
    return BenchmarkConstants.formatIdentifierLabel(
      BenchmarkConstants.sanitizeDisplayLabel(raw),
    );
  }
}

/// Canonical weight streaming / prefetch mode with user-facing display labels (`L173.B.2`).
enum StreamModeKind {
  zeroIo(wireKey: 'zero_io', label: 'No Disk I/O'),
  fullDeviceResident(
    wireKey: 'full_device_resident',
    label: 'Full Device Resident',
  ),
  prefetch(
    wireKey: 'verify_prefetch',
    label: BenchmarkConstants.prefetchLabel,
  ),
  streaming(wireKey: 'streaming', label: BenchmarkConstants.streamingLabel),
  expertCache(
    wireKey: 'slot_pool',
    label: BenchmarkConstants.expertCacheLabel,
  ),
  custom(wireKey: 'custom', label: '');

  const StreamModeKind({required this.wireKey, required this.label});

  final String wireKey;
  final String label;

  static StreamModeKind fromWire(String raw) {
    final String normalized =
        raw.trim().toLowerCase().replaceAll(RegExp(r'[\s\-]+'), '_');
    return switch (normalized) {
      'zeroio' || 'zero_io' => StreamModeKind.zeroIo,
      'fulldeviceresident' ||
      'full_device_resident' =>
        StreamModeKind.fullDeviceResident,
      'verifyprefetch' ||
      'verify_prefetch' ||
      'prefetch' =>
        StreamModeKind.prefetch,
      'streaming' ||
      'demandstreaming' ||
      'demand_streaming' =>
        StreamModeKind.streaming,
      'slotpool' ||
      'slot_pool' ||
      'expertcache' ||
      'expert_cache' =>
        StreamModeKind.expertCache,
      _ => StreamModeKind.custom,
    };
  }

  String formatDisplay(String raw) {
    if (this != StreamModeKind.custom) {
      return label;
    }
    return BenchmarkConstants.formatIdentifierLabel(
      BenchmarkConstants.sanitizeDisplayLabel(raw),
    );
  }
}

/// Canonical workload presets for the In-App Model Benchmark Studio (`L115.B.2`).
enum ModelBenchmarkPresetKind {
  /// Quick 16-token probe (`32` prompt tokens, `16` decode tokens, `4` warmup tokens).
  quick16TokenProbe(
    label: 'Quick 16-Token Probe',
    defaultPromptTokens: 32,
    defaultDecodeTokens: 16,
    defaultWarmupTokens: 4,
  ),

  /// Standard 64-token decode (`128` prompt tokens, `64` decode tokens, `8` warmup tokens).
  standard64TokenDecode(
    label: 'Standard 64-Token Decode',
    defaultPromptTokens: 128,
    defaultDecodeTokens: 64,
    defaultWarmupTokens: 8,
  ),

  /// Long-context prefill stress (`512` prompt tokens, `32` decode tokens, `4` warmup tokens).
  longContextPrefillStress(
    label: 'Long-Context Prefill Stress',
    defaultPromptTokens: 512,
    defaultDecodeTokens: 32,
    defaultWarmupTokens: 4,
  );

  const ModelBenchmarkPresetKind({
    required this.label,
    required this.defaultPromptTokens,
    required this.defaultDecodeTokens,
    required this.defaultWarmupTokens,
  });

  final String label;
  final int defaultPromptTokens;
  final int defaultDecodeTokens;
  final int defaultWarmupTokens;

  ModelBenchmarkConfig toConfig(String modelId) => ModelBenchmarkConfig(
        modelId: modelId,
        presetName: label,
        promptTokens: defaultPromptTokens,
        decodeTokens: defaultDecodeTokens,
        warmupTokens: defaultWarmupTokens,
      );
}

/// Configuration payload passed to `BackendService.runModelBenchmark` (`L115.B.1`, `L115.B.2`).
@immutable
class ModelBenchmarkConfig {
  final String modelId;
  final String presetName;
  final int promptTokens;
  final int decodeTokens;
  final int warmupTokens;
  final String? promptText;

  const ModelBenchmarkConfig({
    required this.modelId,
    required this.presetName,
    required this.promptTokens,
    required this.decodeTokens,
    this.warmupTokens = 4,
    this.promptText,
  });

  ModelBenchmarkConfig copyWith({
    String? modelId,
    String? presetName,
    int? promptTokens,
    int? decodeTokens,
    int? warmupTokens,
    String? promptText,
  }) {
    return ModelBenchmarkConfig(
      modelId: modelId ?? this.modelId,
      presetName: presetName ?? this.presetName,
      promptTokens: promptTokens ?? this.promptTokens,
      decodeTokens: decodeTokens ?? this.decodeTokens,
      warmupTokens: warmupTokens ?? this.warmupTokens,
      promptText: promptText ?? this.promptText,
    );
  }
}

/// Progress snapshot emitted during `Warmup` and `Prefill` phases (`L115.B.1`).
@immutable
class ModelBenchmarkPhaseProgress {
  final String phase;
  final int completedTokens;
  final int totalTokens;
  final double elapsedMs;
  final String statusMessage;

  const ModelBenchmarkPhaseProgress({
    required this.phase,
    required this.completedTokens,
    required this.totalTokens,
    required this.elapsedMs,
    required this.statusMessage,
  });

  BenchmarkPhaseKind get phaseKind => BenchmarkPhaseKind.fromWire(phase);
}

/// Single phase entry in the normalized execution breakdown (`L115.B.1`).
@immutable
class PhaseBreakdownEntry {
  final String phaseKey;
  final String label;
  final double durationUs;
  final double percentage;

  const PhaseBreakdownEntry({
    required this.phaseKey,
    required this.label,
    required this.durationUs,
    required this.percentage,
  });

  BenchmarkPhaseKind get phaseKind => BenchmarkPhaseKind.fromWire(phaseKey);

  String get displayLabel {
    if (label.isNotEmpty) {
      return BenchmarkConstants.sanitizeDisplayLabel(label);
    }
    final BenchmarkPhaseKind resolved = phaseKind;
    if (resolved != BenchmarkPhaseKind.custom) {
      return resolved.label;
    }
    return BenchmarkConstants.sanitizeDisplayLabel(phaseKey);
  }
}

/// Residency classification, streaming mode, MoE expert cache hit rate, and RAM/VRAM receipt (`L115.B.1`).
@immutable
class ResidencyAndMemoryReceipt {
  final String residencyClass;
  final String streamMode;
  final double expertHitRatePct;
  final int slotPoolAdmittedSlots;
  final int slotPoolCapacitySlots;
  final int peakRssBytes;
  final int rssBudgetBytes;
  final int peakVramBytes;
  final int vramBudgetBytes;

  const ResidencyAndMemoryReceipt({
    required this.residencyClass,
    required this.streamMode,
    required this.expertHitRatePct,
    required this.slotPoolAdmittedSlots,
    required this.slotPoolCapacitySlots,
    required this.peakRssBytes,
    required this.rssBudgetBytes,
    required this.peakVramBytes,
    required this.vramBudgetBytes,
  });

  ResidencyClassKind get residencyClassKind =>
      ResidencyClassKind.fromWire(residencyClass);

  StreamModeKind get streamModeKind => StreamModeKind.fromWire(streamMode);

  String get displayResidencyClass =>
      residencyClassKind.formatDisplay(residencyClass);

  String get displayStreamMode => streamModeKind.formatDisplay(streamMode);
}

/// Final hardware scorecard produced by the shared Rust benchmark state machine (`L115.B.1`, `L115.B.2`).
@immutable
class ModelBenchmarkReport {
  final String modelId;
  final String presetName;
  final int promptTokens;
  final int decodeTokens;
  final int warmupTokens;
  final double prefillTokPerS;
  final double decodeTokPerS;
  final double ttftMs;
  final double itlP10Ms;
  final double itlP50Ms;
  final double itlP90Ms;
  final double itlMpr;
  final double gpuSaturationPct;
  final int peakRssBytes;
  final int peakVramBytes;
  final List<PhaseBreakdownEntry> phaseBreakdown;
  final ResidencyAndMemoryReceipt residencyReceipt;
  final String generatedPreview;
  final String markdownReceipt;
  final String jsonReceipt;

  const ModelBenchmarkReport({
    required this.modelId,
    required this.presetName,
    required this.promptTokens,
    required this.decodeTokens,
    required this.warmupTokens,
    required this.prefillTokPerS,
    required this.decodeTokPerS,
    required this.ttftMs,
    required this.itlP10Ms,
    required this.itlP50Ms,
    required this.itlP90Ms,
    required this.itlMpr,
    required this.gpuSaturationPct,
    required this.peakRssBytes,
    required this.peakVramBytes,
    required this.phaseBreakdown,
    required this.residencyReceipt,
    required this.generatedPreview,
    required this.markdownReceipt,
    required this.jsonReceipt,
  });
}

/// Sealed streaming event hierarchy emitted by `BackendService.runModelBenchmark` (`L115.B.1`).
sealed class ModelBenchmarkEvent {
  const ModelBenchmarkEvent();
}

/// Warmup phase progress event.
final class ModelBenchmarkWarmupEvent extends ModelBenchmarkEvent {
  final ModelBenchmarkPhaseProgress progress;
  const ModelBenchmarkWarmupEvent(this.progress);
}

/// Prompt prefill phase progress event.
final class ModelBenchmarkPrefillEvent extends ModelBenchmarkEvent {
  final ModelBenchmarkPhaseProgress progress;
  const ModelBenchmarkPrefillEvent(this.progress);
}

/// Live decode token progress event with instantaneous `tok/s`, RSS, and VRAM.
final class ModelBenchmarkDecodeTokenEvent extends ModelBenchmarkEvent {
  final int index;
  final int total;
  final String tokenText;
  final double instantaneousTokPerS;
  final int rssBytes;
  final int vramBytes;

  const ModelBenchmarkDecodeTokenEvent({
    required this.index,
    required this.total,
    required this.tokenText,
    required this.instantaneousTokPerS,
    required this.rssBytes,
    required this.vramBytes,
  });
}

/// Terminal completed benchmark scorecard event.
final class ModelBenchmarkCompletedEvent extends ModelBenchmarkEvent {
  final ModelBenchmarkReport report;
  const ModelBenchmarkCompletedEvent(this.report);
}

/// Terminal cancelled benchmark event.
final class ModelBenchmarkCancelledEvent extends ModelBenchmarkEvent {
  final int completedTokens;
  const ModelBenchmarkCancelledEvent({required this.completedTokens});
}
