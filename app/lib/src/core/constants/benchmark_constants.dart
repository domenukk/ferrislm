import 'package:flutter/material.dart';

/// Centralized widget keys, semantic labels, formatters, and layout metrics for
/// the Model Benchmark Studio (`ModelBenchmarkSheet`, `BenchmarkPresetSelectorCard`,
/// `BenchmarkLiveProgressCard`, `BenchmarkCompletedScorecard`, and `ModelBenchmarkNotifier`).
abstract final class BenchmarkConstants {
  // --- Widget Keys ---
  static const Key sheetKey = Key('model_benchmark_sheet');
  static const Key closeButtonKey = Key('benchmark_sheet_close_button');
  static const Key cancelButtonKey = Key('benchmark_cancel_button');
  static const Key runButtonKey = Key('benchmark_run_button');
  static const Key errorBannerKey = Key('benchmark_error_banner');
  static const Key presetCardKey = Key('benchmark_preset_card');
  static const Key configuredPromptTokensKey =
      Key('benchmark_configured_prompt_tokens');
  static const Key configuredDecodeTokensKey =
      Key('benchmark_configured_decode_tokens');
  static const Key liveProgressCardKey = Key('benchmark_live_progress_card');
  static const Key phaseStatusLabelKey = Key('benchmark_phase_status_label');
  static const Key liveInstantaneousTpsKey =
      Key('benchmark_live_instantaneous_tps');
  static const Key decodeProgressBarKey = Key('benchmark_decode_progress_bar');
  static const Key liveSparklineKey = Key('benchmark_live_sparkline');
  static const Key liveTokenPreviewKey = Key('benchmark_live_token_preview');
  static const Key liveRssLabelKey = Key('benchmark_live_rss_label');
  static const Key liveVramLabelKey = Key('benchmark_live_vram_label');
  static const Key completedScorecardKey = Key('benchmark_completed_scorecard');
  static const Key copyMarkdownButtonKey =
      Key('benchmark_copy_markdown_button');
  static const Key exportJsonButtonKey = Key('benchmark_export_json_button');
  static const Key scorecardPrefillTpsKey = Key('scorecard_prefill_tps');
  static const Key scorecardDecodeTpsKey = Key('scorecard_decode_tps');
  static const Key scorecardTtftMsKey = Key('scorecard_ttft_ms');
  static const Key scorecardItlQuantilesKey = Key('scorecard_itl_quantiles');
  static const Key scorecardGpuSaturationKey = Key('scorecard_gpu_saturation');
  static const Key scorecardResidencyClassKey =
      Key('scorecard_residency_class');
  static const Key scorecardStreamModeKey = Key('scorecard_stream_mode');
  static const Key scorecardExpertHitRateKey = Key('scorecard_expert_hit_rate');
  static const Key scorecardPhaseBreakdownBarKey =
      Key('scorecard_phase_breakdown_bar');

  static Key presetChipKey(String presetName) =>
      Key('benchmark_preset_$presetName');
  static Key phaseBreakdownItemKey(String phaseKey) =>
      Key('phase_breakdown_$phaseKey');

  // --- Phase & Error Strings ---
  static const String defaultModelId = 'edge0-8b';
  static const String idlePhaseLabel = 'Idle';
  static const String startingWarmupPhaseLabel = 'Starting Warmup...';
  static const String completedPhaseLabel = 'Completed';
  static const String failedPhaseLabel = 'Failed';
  static const String backendUnavailablePhaseLabel = 'Backend Unavailable';
  static const String backendUnavailableErrorMessage =
      'Model benchmark runner requires an active native or WebGPU inference backend.';
  static const String missingDataDash = '—';
  static const String closeTooltip = 'Close';
  static const String hardwareScorecardTitle = 'Hardware Scorecard';
  static const String copyMarkdownAction = 'Copy Markdown';
  static const String completedMemorySummarySeparator = ' · ';
  static const String rssShortPrefix = 'App Memory ';
  static const String vramShortPrefix = 'VRAM ';

  // --- Clean User-Facing Display Labels ---
  static const String streamingLabel = 'Streaming';
  static const String prefetchLabel = 'Prefetch';
  static const String expertCacheLabel = 'Expert Cache';
  static const String expertCacheIoLabel = 'Expert Cache I/O';
  static const String lowMemoryExitLabel = 'low-memory exit';

  static String sanitizeDisplayLabel(String raw) {
    final String trimmed = raw.trim();
    if (trimmed.isEmpty) return trimmed;
    return trimmed
        .replaceAll(
          RegExp(r'SlotPool\s+Repair\s+I/O', caseSensitive: false),
          expertCacheIoLabel,
        )
        .replaceAll(
          RegExp(r'Tier-2\s+Streaming', caseSensitive: false),
          streamingLabel,
        )
        .replaceAll(
          RegExp(r'Verify\s+Prefetch', caseSensitive: false),
          prefetchLabel,
        )
        .replaceAll(
          RegExp(r'SlotPool', caseSensitive: false),
          expertCacheLabel,
        )
        .replaceAll(
          RegExp(r'MemoryLimiter:AnonSwap', caseSensitive: false),
          lowMemoryExitLabel,
        );
  }

  static String decodingPhaseLabel(int index, int total) =>
      'Decoding ($index / $total)';
  static String cancelledPhaseLabel(int completedTokens) =>
      'Cancelled ($completedTokens tokens)';
  static String instantTokPerSLabel(double tps) =>
      '${tps.toStringAsFixed(1)} tok/s';
  static String avgTokPerSLabel(double tps) =>
      '${tps.toStringAsFixed(2)} tok/s';
  static String msLabel(double ms) => '${ms.toStringAsFixed(2)} ms';
  static String itlQuantilesValue(
    double p10,
    double p50,
    double p90,
    double mpr,
  ) =>
      '${p10.toStringAsFixed(2)} / ${p50.toStringAsFixed(2)} / ${p90.toStringAsFixed(2)} ms (${mpr.toStringAsFixed(2)}x)';
  static String pctLabel(double pct) => '${pct.toStringAsFixed(1)}%';
  static String expertHitRateValue(
    double pct,
    int admittedSlots,
    int capacitySlots,
  ) =>
      '${pct.toStringAsFixed(1)}% ($admittedSlots/$capacitySlots)';
  static String phaseLegendValue(
    String label,
    double pct,
    double durationUs,
  ) {
    final String formattedDuration = durationUs >= 1000.0
        ? '${(durationUs / 1000.0).toStringAsFixed(1)} ms'
        : '${durationUs.toStringAsFixed(1)} µs';
    return '$label: ${pct.toStringAsFixed(1)}% ($formattedDuration)';
  }

  static String formatIdentifierLabel(String raw) {
    final String trimmed = raw.trim();
    if (trimmed.isEmpty || trimmed.contains(' ')) {
      return trimmed;
    }
    return trimmed
        .replaceAllMapped(
          RegExp(r'([a-z0-9])([A-Z])'),
          (Match m) => '${m[1]} ${m[2]}',
        )
        .replaceAll('_', ' ');
  }

  // --- Layout & Sizing Constants ---
  static const double modalSheetHeightFactor = 0.9;
  static const double dialogMaxWidth = 720.0;
  static const double compactScorecardTableBreakpoint = 520.0;
  static const double headerHorizontalPadding = 16.0;
  static const double headerVerticalPadding = 8.0;
  static const double headerDividerAlpha = 0.4;
  static const double completedSummaryHorizontalPadding = 12.0;
  static const double completedSummaryVerticalPadding = 8.0;
  static const double completedSummaryIconSize = 15.0;
  static const double completedMemorySummaryMaxWidthFactor = 0.72;
  static const double scorecardTableRowVerticalPadding = 6.0;
  static const double scorecardTablePairGap = 20.0;
  static const double scorecardTableDividerAlpha = 0.22;
  static const Color lightPhase4Color = Color(0xFFB45309);
  static const Color darkPhase4Color = Color(0xFFF59E0B);
  static const Color lightPhase5Color = Color(0xFF0F766E);
  static const Color darkPhase5Color = Color(0xFF2DD4BF);
  static const Color lightPhase6Color = Color(0xFF6D28D9);
  static const Color darkPhase6Color = Color(0xFFA78BFA);
  static const double sparklineHeight = 44.0;
  static const double sparklineFillAlpha = 0.16;
  static const int tokenPreviewMaxLines = 3;
  static const double tokenPreviewBorderRadius = 8.0;
  static const double compactMemoryGaugeBreakpoint = 440.0;
  static const double gaugeBarSpacing = 4.0;
  static const double actionButtonMinWidth = 64.0;
  static const double actionButtonMinHeight = 36.0;
  static const double actionButtonHorizontalPadding = 10.0;
  static const double actionButtonVerticalPadding = 6.0;
  static const double actionButtonIconSize = 15.0;
  static const double phaseBarHeight = 20.0;
  static const double phaseBarBorderRadius = 6.0;
  static const double phaseLegendHorizontalPadding = 6.0;
  static const double phaseLegendVerticalPadding = 2.0;
  static const double phaseLegendBorderRadius = 4.0;
  static const double phaseLegendBgAlpha = 0.5;
  static const double metricBadgeHorizontalPadding = 12.0;
  static const double metricBadgeVerticalPadding = 8.0;
  static const double metricBadgeBorderRadius = 8.0;
  static const double metricBadgeLabelSpacing = 2.0;
  static const double selectedPresetFillAlpha = 0.35;
  static const double selectedPresetBorderAlpha = 0.6;
  static const double errorBannerBgAlpha = 0.14;
  static const double errorBannerBorderAlpha = 0.45;
  static const int minPromptTokens = 1;
  static const int maxPromptTokens = 32768;
  static const int minDecodeTokens = 1;
  static const int maxDecodeTokens = 4096;
  static const int defaultPromptTokens = 32;
  static const int defaultDecodeTokens = 16;
}
