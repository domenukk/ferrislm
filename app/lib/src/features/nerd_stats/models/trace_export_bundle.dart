import 'dart:convert';

import '../../../core/constants/nerd_stats_constants.dart';
import '../../../core/constants/platform_constants.dart';
import 'nerd_stats_data.dart';

/// Single time-series telemetry sample within an exported trace.
class TraceFrame {
  /// Creates a trace frame sample.
  const TraceFrame({
    required this.tMs,
    required this.tokS,
    required this.rssBytes,
    required this.gpuBytes,
    required this.frameBuildMs,
    required this.frameRasterMs,
    this.expertHitRate,
    this.ioMbS,
  });

  /// Timestamp offset in milliseconds from trace start.
  final int tMs;

  /// Generation decode rate at sample point.
  final double tokS;

  /// Process resident set size in bytes.
  final int rssBytes;

  /// GPU buffer allocations in bytes.
  final int gpuBytes;

  /// Expert LRU hit rate (null - blocked on L13.6).
  final double? expertHitRate;

  /// IO throughput in MB/s (null - blocked on L13.6).
  final double? ioMbS;

  /// Flutter widget build time in milliseconds.
  final double frameBuildMs;

  /// Flutter rasterizer time in milliseconds.
  final double frameRasterMs;

  /// Converts frame to JSON map, guaranteeing null representation for blocked metrics.
  Map<String, dynamic> toJson() {
    return <String, dynamic>{
      't_ms': tMs,
      'tok_s': tokS,
      'rss_bytes': rssBytes,
      'gpu_bytes': gpuBytes,
      'expert_hit_rate': expertHitRate,
      'io_mb_s': ioMbS,
      'frame_build_ms': frameBuildMs,
      'frame_raster_ms': frameRasterMs,
    };
  }
}

/// JSON trace bundle matching the exact schema emitted by `flm bench`.
class TraceExportBundle {
  /// Creates a trace export bundle.
  const TraceExportBundle({
    required this.schemaVersion,
    required this.generatedAt,
    required this.source,
    required this.device,
    required this.executionPath,
    required this.model,
    required this.run,
    required this.summary,
    required this.frames,
    required this.blockedMetrics,
    required this.notes,
  });

  /// Creates a bundle from active stats data and history samples with strict capping and downsampling.
  factory TraceExportBundle.fromData({
    required NerdStatsData currentData,
    required List<NerdStatsData> history,
    required Map<String, dynamic> deviceInfo,
    String executionPath = kExecutionPathCpuReference,
    String finishReason = 'stop',
  }) {
    return TraceExportBundle(
      schemaVersion: kTraceSchemaVersion,
      generatedAt: DateTime.now().toUtc().toIso8601String(),
      source: kTraceSourceApp,
      device: deviceInfo,
      executionPath: executionPath,
      model: _buildModelSpec(),
      run: _buildRunSummary(currentData, finishReason),
      summary: _buildPerfSummary(currentData, history),
      frames: _buildFrames(history),
      blockedMetrics: kAllBlockedMetrics,
      notes: kTraceNotes,
    );
  }

  static List<TraceFrame> _buildFrames(List<NerdStatsData> history) {
    final List<NerdStatsData> sampledHistory = _downsampleHistory(
      history,
      kTraceMaxFrames,
    );
    int startTimeMs = 0;
    if (sampledHistory.isNotEmpty) {
      startTimeMs = sampledHistory.first.timestamp.millisecondsSinceEpoch;
    }
    return sampledHistory.map((NerdStatsData sample) {
      final int elapsedMs =
          sample.timestamp.millisecondsSinceEpoch - startTimeMs;
      final int rssBytes = (sample.hostRssMb * 1024 * 1024).round();
      return TraceFrame(
        tMs: elapsedMs < 0 ? 0 : elapsedMs,
        tokS: sample.tokensPerSecond,
        rssBytes: rssBytes,
        gpuBytes: 0,
        expertHitRate: null,
        ioMbS: null,
        frameBuildMs: sample.frameBuildMs,
        frameRasterMs: sample.frameRasterMs,
      );
    }).toList();
  }

  static Map<String, dynamic> _buildModelSpec() {
    return <String, dynamic>{
      'id': kDefaultModelId,
      'spec': <String, dynamic>{
        'architecture': kDefaultArchitecture,
        'layers': kMoeLayersCount,
        'experts': kMoeExpertsCount,
        'top_k': kMoeTopK,
      },
      'quant': kDefaultQuantScheme,
      'repacked': true,
    };
  }

  static Map<String, dynamic> _buildRunSummary(
    NerdStatsData currentData,
    String finishReason,
  ) {
    final int durationMs = (currentData.ttftMs +
            (currentData.turnTokensOut * currentData.interTokenLatencyP50Ms))
        .round();
    return <String, dynamic>{
      'prompt_tokens': currentData.turnTokensIn,
      'generated_tokens': currentData.turnTokensOut,
      'duration_ms': durationMs,
      'finish_reason': finishReason,
    };
  }

  static Map<String, dynamic> _buildPerfSummary(
    NerdStatsData currentData,
    List<NerdStatsData> history,
  ) {
    double peakRssMb = currentData.hostRssMb;
    for (final NerdStatsData sample in history) {
      if (sample.hostRssMb > peakRssMb) {
        peakRssMb = sample.hostRssMb;
      }
    }
    return <String, dynamic>{
      'decode_tok_s': currentData.tokensPerSecond,
      'prefill_tok_s': currentData.prefillTokensPerSecond,
      'ttft_ms': currentData.ttftMs,
      'inter_token_ms_p50': currentData.interTokenLatencyP50Ms,
      'inter_token_ms_p95': currentData.interTokenLatencyP95Ms,
      'peak_host_rss_bytes': (peakRssMb * 1024 * 1024).round(),
      'peak_gpu_bytes': 0,
      'expert_hit_rate': null,
      'bytes_read_per_token': null,
    };
  }

  /// Schema version.
  final int schemaVersion;

  /// ISO-8601 UTC timestamp of export creation.
  final String generatedAt;

  /// Telemetry emission source ("app").
  final String source;

  /// Device hardware descriptor map.
  final Map<String, dynamic> device;

  /// Execution path identifier (e.g. "gpu_vulkan", "cpu_reference").
  final String executionPath;

  /// Model architecture specification and repack metadata.
  final Map<String, dynamic> model;

  /// Run statistics (tokens and duration).
  final Map<String, dynamic> run;

  /// Overall summary metrics.
  final Map<String, dynamic> summary;

  /// Time series frames.
  final List<TraceFrame> frames;

  /// List of metrics that are blocked/unsupported.
  final List<String> blockedMetrics;

  /// Diagnostic notes describing why metrics are blocked.
  final String notes;

  /// Serializes trace bundle to standard JSON map, ensuring ZERO prompt text is present.
  Map<String, dynamic> toJson() {
    return <String, dynamic>{
      'schema_version': schemaVersion,
      'generated_at': generatedAt,
      'source': source,
      'device': device,
      'execution_path': executionPath,
      'model': model,
      'run': run,
      'summary': summary,
      'frames': frames.map((TraceFrame f) => f.toJson()).toList(),
      'blocked_metrics': blockedMetrics,
      'notes': notes,
    };
  }

  /// Formats the bundle as JSON string.
  String toJsonString({bool pretty = true}) {
    if (pretty) {
      return const JsonEncoder.withIndent('  ').convert(toJson());
    }
    return jsonEncode(toJson());
  }

  /// Uniform downsampling helper capping frames to maxCount.
  static List<NerdStatsData> _downsampleHistory(
    List<NerdStatsData> source,
    int maxCount,
  ) {
    if (source.length <= maxCount) {
      return List<NerdStatsData>.from(source);
    }
    final List<NerdStatsData> result = <NerdStatsData>[];
    final double step = source.length / maxCount;
    for (int i = 0; i < maxCount; i++) {
      final int index = (i * step).floor().clamp(0, source.length - 1);
      result.add(source[index]);
    }
    return result;
  }
}
