/// Per-layer execution timing breakdown in microseconds (`us`), mirroring Rust `flm_chat::LayerTimingBreakdown`.
class LayerTimingBreakdownModel {
  /// 0-based decoder layer index.
  final int layerIdx;

  /// Microseconds spent in attention for this layer.
  final int attentionUs;

  /// Microseconds spent in router gate + top-k selection.
  final int moeRoutingUs;

  /// Microseconds spent dispatching routed expert GEMVs.
  final int moeDispatchUs;

  /// Microseconds spent waiting on synchronous expert slot repair I/O.
  final int repairIoUs;

  const LayerTimingBreakdownModel({
    required this.layerIdx,
    required this.attentionUs,
    required this.moeRoutingUs,
    required this.moeDispatchUs,
    required this.repairIoUs,
  });

  /// Total microseconds elapsed for this layer.
  int get totalUs => attentionUs + moeRoutingUs + moeDispatchUs + repairIoUs;
}

/// Turn execution telemetry exactly as reported by the inference backend.
///
/// Scalars the backend may omit are nullable and lists it may omit are empty;
/// nothing is ever substituted with a fabricated value. Consumers must render
/// an explicit "not reported" state for `null` scalars and empty lists.
class MessageStats {
  /// Average decode throughput in tokens per second (`0.0` when unknown).
  final double tokensPerSecond;

  /// Wall-clock duration of the turn as measured by the app.
  final Duration totalDuration;

  /// Time to first token in milliseconds (`0.0` when unknown).
  final double ttftMs;

  /// Prompt token count.
  final int promptTokens;

  /// Generated completion token count.
  final int completionTokens;

  /// Prompt plus completion token count.
  final int totalTokens;

  /// Mounted model identifier reported by the backend (`model_id` on the
  /// wire), or `null` when the backend did not report one.
  final String? modelId;

  /// Weight quantization/format label reported by the backend, or `null`
  /// when the backend did not report one.
  final String? weightsFormat;

  /// Peak host RSS in bytes reported by the backend, or `null` when not
  /// reported.
  final int? peakRssBytes;

  /// Peak device VRAM allocation in bytes reported by the backend, or `null`
  /// when not reported.
  final int? peakVramBytes;

  /// Number of MoE experts streamed from disk during the turn, or `null` when
  /// not reported.
  final int? expertsLoadedFromDiskCount;

  /// Bytes streamed from disk for expert slot repair during the turn, or
  /// `null` when not reported.
  final int? bytesStreamedFromDisk;

  /// `[layer][expert]` routing-frequency matrix reported by the backend;
  /// empty when not reported.
  final List<List<int>> expertActivationHeatmap;

  /// Per-layer timing breakdown reported by the backend; empty when not
  /// reported.
  final List<LayerTimingBreakdownModel> layerTimings;

  const MessageStats({
    this.tokensPerSecond = 0.0,
    this.totalDuration = Duration.zero,
    this.ttftMs = 0.0,
    this.promptTokens = 0,
    this.completionTokens = 0,
    this.totalTokens = 0,
    this.modelId,
    this.weightsFormat,
    this.peakRssBytes,
    this.peakVramBytes,
    this.expertsLoadedFromDiskCount,
    this.bytesStreamedFromDisk,
    this.expertActivationHeatmap = const <List<int>>[],
    this.layerTimings = const <LayerTimingBreakdownModel>[],
  });

  /// Whether the backend reported a non-empty expert activation heatmap.
  bool get hasExpertActivationHeatmap => expertActivationHeatmap.isNotEmpty;

  /// Whether the backend reported a non-empty per-layer timing breakdown.
  bool get hasLayerTimings => layerTimings.isNotEmpty;

  /// Returns a copy with the given fields replaced; `null` arguments keep the
  /// current value (nullable metrics cannot be cleared through this method).
  MessageStats copyWith({
    double? tokensPerSecond,
    Duration? totalDuration,
    double? ttftMs,
    int? promptTokens,
    int? completionTokens,
    int? totalTokens,
    String? modelId,
    String? weightsFormat,
    int? peakRssBytes,
    int? peakVramBytes,
    int? expertsLoadedFromDiskCount,
    int? bytesStreamedFromDisk,
    List<List<int>>? expertActivationHeatmap,
    List<LayerTimingBreakdownModel>? layerTimings,
  }) {
    return MessageStats(
      tokensPerSecond: tokensPerSecond ?? this.tokensPerSecond,
      totalDuration: totalDuration ?? this.totalDuration,
      ttftMs: ttftMs ?? this.ttftMs,
      promptTokens: promptTokens ?? this.promptTokens,
      completionTokens: completionTokens ?? this.completionTokens,
      totalTokens: totalTokens ?? this.totalTokens,
      modelId: modelId ?? this.modelId,
      weightsFormat: weightsFormat ?? this.weightsFormat,
      peakRssBytes: peakRssBytes ?? this.peakRssBytes,
      peakVramBytes: peakVramBytes ?? this.peakVramBytes,
      expertsLoadedFromDiskCount:
          expertsLoadedFromDiskCount ?? this.expertsLoadedFromDiskCount,
      bytesStreamedFromDisk:
          bytesStreamedFromDisk ?? this.bytesStreamedFromDisk,
      expertActivationHeatmap:
          expertActivationHeatmap ?? this.expertActivationHeatmap,
      layerTimings: layerTimings ?? this.layerTimings,
    );
  }
}
