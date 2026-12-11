import 'package:flutter/foundation.dart';

import '../../../core/constants/nerd_stats_constants.dart';
import '../../../rust/api/mirror/models.dart';
import 'android_exit_info.dart';

/// Default GPU/host SlotPool residency budget in bytes (512 MiB).
const int kDefaultSlotPoolTargetBytes = 536870912;

/// Real-time live inference and host system performance metrics snapshot.
enum DeviceThermalState {
  nominal('Nominal'),
  fair('Fair'),
  serious('Serious'),
  critical('Critical');

  const DeviceThermalState(this.displayName);

  /// Human-readable thermal state label for UI display.
  final String displayName;
}

@immutable
class NerdStatsData {
  /// Creates an immutable stats data snapshot.
  const NerdStatsData({
    required this.tokensPerSecond,
    required this.prefillTokensPerSecond,
    required this.ttftMs,
    required this.interTokenLatencyP50Ms,
    required this.interTokenLatencyP95Ms,
    required this.activeSessions,
    required this.queueDepth,
    required this.turnTokensIn,
    required this.turnTokensOut,
    required this.turnTokensTotal,
    required this.convTokensIn,
    required this.convTokensOut,
    required this.convTokensTotal,
    required this.lifetimeTokensIn,
    required this.lifetimeTokensOut,
    required this.lifetimeTokensTotal,
    required this.contextUsed,
    required this.contextBudget,
    required this.compactionCount,
    required this.memoryReclaimedBytes,
    required this.hostRssMb,
    required this.cpuUsagePercent,
    required this.thermalState,
    required this.frameRasterMs,
    required this.frameBuildMs,
    required this.droppedFrames,
    required this.timestamp,
    this.lastAndroidExitRecord,
    this.isClampedForAnonSwapSafety = false,
    this.slotPoolTargetBytes = kDefaultSlotPoolTargetBytes,
    this.lastTrimMemoryLevel = 0,
    this.lastProfilingAnomaly,
  });

  /// Factory creating an initial zeroed snapshot.
  factory NerdStatsData.initial() {
    return NerdStatsData(
      tokensPerSecond: 0.0,
      prefillTokensPerSecond: 0.0,
      ttftMs: 0.0,
      interTokenLatencyP50Ms: 0.0,
      interTokenLatencyP95Ms: 0.0,
      activeSessions: 0,
      queueDepth: 0,
      turnTokensIn: 0,
      turnTokensOut: 0,
      turnTokensTotal: 0,
      convTokensIn: 0,
      convTokensOut: 0,
      convTokensTotal: 0,
      lifetimeTokensIn: 0,
      lifetimeTokensOut: 0,
      lifetimeTokensTotal: 0,
      contextUsed: 0,
      contextBudget: kDefaultContextBudgetTokens,
      compactionCount: 0,
      memoryReclaimedBytes: 0,
      hostRssMb: 0.0,
      cpuUsagePercent: 0.0,
      thermalState: DeviceThermalState.nominal,
      frameRasterMs: 0.0,
      frameBuildMs: 0.0,
      droppedFrames: 0,
      timestamp: DateTime.now(),
      lastAndroidExitRecord: null,
      isClampedForAnonSwapSafety: false,
      slotPoolTargetBytes: kDefaultSlotPoolTargetBytes,
      lastTrimMemoryLevel: 0,
      lastProfilingAnomaly: null,
    );
  }

  /// Instantaneous decode rate in tokens per second.
  final double tokensPerSecond;

  /// Prefill throughput in tokens per second.
  final double prefillTokensPerSecond;

  /// Time to first token in milliseconds.
  final double ttftMs;

  /// Median inter-token latency in milliseconds (p50).
  final double interTokenLatencyP50Ms;

  /// 95th-percentile inter-token latency in milliseconds (p95).
  final double interTokenLatencyP95Ms;

  /// Active concurrent conversation sessions in memory.
  final int activeSessions;

  /// Pending inference request queue depth.
  final int queueDepth;

  /// Input prompt tokens consumed in current turn.
  final int turnTokensIn;

  /// Output tokens generated in current turn.
  final int turnTokensOut;

  /// Total tokens in current turn.
  final int turnTokensTotal;

  /// Input prompt tokens across current conversation.
  final int convTokensIn;

  /// Output tokens across current conversation.
  final int convTokensOut;

  /// Total tokens in conversation.
  final int convTokensTotal;

  /// Cumulative lifetime input tokens.
  final int lifetimeTokensIn;

  /// Cumulative lifetime output tokens.
  final int lifetimeTokensOut;

  /// Cumulative lifetime total tokens.
  final int lifetimeTokensTotal;

  /// Number of tokens currently occupying the context window.
  final int contextUsed;

  /// Maximum context token capacity.
  final int contextBudget;

  /// Number of times context tree was compacted.
  final int compactionCount;

  /// Total host memory reclaimed by compactions in bytes.
  final int memoryReclaimedBytes;

  /// Host process resident set size (RSS) in Megabytes.
  final double hostRssMb;

  /// CPU utilization percentage (0.0 - 100.0).
  final double cpuUsagePercent;

  /// Thermal state ('nominal', 'fair', 'serious', 'critical').
  final DeviceThermalState thermalState;

  /// Flutter rasterizer frame duration in milliseconds.
  final double frameRasterMs;

  /// Flutter widget tree build duration in milliseconds.
  final double frameBuildMs;

  /// Number of stats frames shed due to backpressure.
  final int droppedFrames;

  /// Snapshot recording timestamp.
  final DateTime timestamp;

  /// Most recent historical Android process exit record (`ApplicationExitInfo`), if any.
  final AndroidExitRecord? lastAndroidExitRecord;

  /// True if KV context and SlotPool budgets are clamped by 50% due to `MemoryLimiter:AnonSwap`.
  final bool isClampedForAnonSwapSafety;

  /// Current target residency budget in bytes for the GPU/host `SlotPool`.
  final int slotPoolTargetBytes;

  /// Most recent Android `onTrimMemory(level)` callback value received (`0` if none).
  final int lastTrimMemoryLevel;

  /// Most recent Android 15+ `ProfilingManager` anomaly trigger details, if any.
  final String? lastProfilingAnomaly;

  /// Returns a copy of this data with updated fields.
  NerdStatsData copyWith({
    double? tokensPerSecond,
    double? prefillTokensPerSecond,
    double? ttftMs,
    double? interTokenLatencyP50Ms,
    double? interTokenLatencyP95Ms,
    int? activeSessions,
    int? queueDepth,
    int? turnTokensIn,
    int? turnTokensOut,
    int? turnTokensTotal,
    int? convTokensIn,
    int? convTokensOut,
    int? convTokensTotal,
    int? lifetimeTokensIn,
    int? lifetimeTokensOut,
    int? lifetimeTokensTotal,
    int? contextUsed,
    int? contextBudget,
    int? compactionCount,
    int? memoryReclaimedBytes,
    double? hostRssMb,
    double? cpuUsagePercent,
    DeviceThermalState? thermalState,
    double? frameRasterMs,
    double? frameBuildMs,
    int? droppedFrames,
    DateTime? timestamp,
    AndroidExitRecord? lastAndroidExitRecord,
    bool? isClampedForAnonSwapSafety,
    int? slotPoolTargetBytes,
    int? lastTrimMemoryLevel,
    String? lastProfilingAnomaly,
  }) {
    return NerdStatsData(
      tokensPerSecond: tokensPerSecond ?? this.tokensPerSecond,
      prefillTokensPerSecond:
          prefillTokensPerSecond ?? this.prefillTokensPerSecond,
      ttftMs: ttftMs ?? this.ttftMs,
      interTokenLatencyP50Ms:
          interTokenLatencyP50Ms ?? this.interTokenLatencyP50Ms,
      interTokenLatencyP95Ms:
          interTokenLatencyP95Ms ?? this.interTokenLatencyP95Ms,
      activeSessions: activeSessions ?? this.activeSessions,
      queueDepth: queueDepth ?? this.queueDepth,
      turnTokensIn: turnTokensIn ?? this.turnTokensIn,
      turnTokensOut: turnTokensOut ?? this.turnTokensOut,
      turnTokensTotal: turnTokensTotal ?? this.turnTokensTotal,
      convTokensIn: convTokensIn ?? this.convTokensIn,
      convTokensOut: convTokensOut ?? this.convTokensOut,
      convTokensTotal: convTokensTotal ?? this.convTokensTotal,
      lifetimeTokensIn: lifetimeTokensIn ?? this.lifetimeTokensIn,
      lifetimeTokensOut: lifetimeTokensOut ?? this.lifetimeTokensOut,
      lifetimeTokensTotal: lifetimeTokensTotal ?? this.lifetimeTokensTotal,
      contextUsed: contextUsed ?? this.contextUsed,
      contextBudget: contextBudget ?? this.contextBudget,
      compactionCount: compactionCount ?? this.compactionCount,
      memoryReclaimedBytes: memoryReclaimedBytes ?? this.memoryReclaimedBytes,
      hostRssMb: hostRssMb ?? this.hostRssMb,
      cpuUsagePercent: cpuUsagePercent ?? this.cpuUsagePercent,
      thermalState: thermalState ?? this.thermalState,
      frameRasterMs: frameRasterMs ?? this.frameRasterMs,
      frameBuildMs: frameBuildMs ?? this.frameBuildMs,
      droppedFrames: droppedFrames ?? this.droppedFrames,
      timestamp: timestamp ?? this.timestamp,
      lastAndroidExitRecord:
          lastAndroidExitRecord ?? this.lastAndroidExitRecord,
      isClampedForAnonSwapSafety:
          isClampedForAnonSwapSafety ?? this.isClampedForAnonSwapSafety,
      slotPoolTargetBytes: slotPoolTargetBytes ?? this.slotPoolTargetBytes,
      lastTrimMemoryLevel: lastTrimMemoryLevel ?? this.lastTrimMemoryLevel,
      lastProfilingAnomaly: lastProfilingAnomaly ?? this.lastProfilingAnomaly,
    );
  }

  /// Updates available metrics from a received FFI [`StatsFrame`].
  NerdStatsData updateFromFrame(
    StatsFrame frame, {
    double? interTokenLatencyP50Ms,
    double? interTokenLatencyP95Ms,
    double? prefillTokensPerSecond,
  }) {
    final double frameTokPerSec = frame.tokensPerSecond.toDouble();
    final double frameTtftMs = frame.ttftMs.toDouble();
    final double frameItlMs = frame.interTokenLatencyMs.toDouble();
    final double frameP50 = frame.interTokenLatencyP50Ms.toDouble();
    final double frameP95 = frame.interTokenLatencyP95Ms.toDouble();
    final double framePrefill = frame.prefillTokensPerSecond.toDouble();

    final double nextP50 =
        interTokenLatencyP50Ms ?? (frameP50 > 0 ? frameP50 : frameItlMs);
    final double nextP95 =
        interTokenLatencyP95Ms ?? (frameP95 > 0 ? frameP95 : frameItlMs);
    final double nextPrefill = prefillTokensPerSecond ??
        (framePrefill > 0 ? framePrefill : this.prefillTokensPerSecond);

    final double frameRssMb = frame.hostRssBytes > BigInt.zero
        ? (frame.hostRssBytes.toDouble() / (1024.0 * 1024.0))
        : hostRssMb;

    final Object? cb = frame.contextBudget;
    final int budgetVal = cb is num ? cb.toInt() : (int.tryParse('$cb') ?? 0);
    final int effectiveContextBudget = budgetVal > 0
        ? (isClampedForAnonSwapSafety ? (budgetVal ~/ 2) : budgetVal)
        : contextBudget;
    final int rawContextUsed =
        frame.contextUsed > 0 ? frame.contextUsed : contextUsed;
    final int effectiveContextUsed = rawContextUsed.clamp(
      0,
      effectiveContextBudget,
    );

    return copyWith(
      tokensPerSecond: frameTokPerSec > 0 ? frameTokPerSec : tokensPerSecond,
      prefillTokensPerSecond: nextPrefill,
      ttftMs: frameTtftMs > 0 ? frameTtftMs : ttftMs,
      interTokenLatencyP50Ms:
          nextP50 > 0 ? nextP50 : this.interTokenLatencyP50Ms,
      interTokenLatencyP95Ms:
          nextP95 > 0 ? nextP95 : this.interTokenLatencyP95Ms,
      activeSessions: frame.activeSessions.toInt(),
      queueDepth: frame.queueDepth.toInt(),
      turnTokensIn: frame.turnTokensIn > 0 ? frame.turnTokensIn : turnTokensIn,
      turnTokensOut:
          frame.turnTokensOut > 0 ? frame.turnTokensOut : turnTokensOut,
      turnTokensTotal:
          frame.turnTokensTotal > 0 ? frame.turnTokensTotal : turnTokensTotal,
      convTokensIn: frame.convTokensIn > 0 ? frame.convTokensIn : convTokensIn,
      convTokensOut:
          frame.convTokensOut > 0 ? frame.convTokensOut : convTokensOut,
      convTokensTotal:
          frame.convTokensTotal > 0 ? frame.convTokensTotal : convTokensTotal,
      lifetimeTokensIn: frame.lifetimeTokensIn > BigInt.zero
          ? frame.lifetimeTokensIn.toInt()
          : lifetimeTokensIn,
      lifetimeTokensOut: frame.lifetimeTokensOut > BigInt.zero
          ? frame.lifetimeTokensOut.toInt()
          : lifetimeTokensOut,
      lifetimeTokensTotal: frame.lifetimeTokensTotal > BigInt.zero
          ? frame.lifetimeTokensTotal.toInt()
          : lifetimeTokensTotal,
      contextUsed: effectiveContextUsed,
      contextBudget: effectiveContextBudget,
      compactionCount:
          frame.compactionCount > 0 ? frame.compactionCount : compactionCount,
      memoryReclaimedBytes: frame.memoryReclaimedBytes > BigInt.zero
          ? frame.memoryReclaimedBytes.toInt()
          : memoryReclaimedBytes,
      hostRssMb: frameRssMb > 0 ? frameRssMb : hostRssMb,
      timestamp: DateTime.now(),
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is NerdStatsData &&
          runtimeType == other.runtimeType &&
          tokensPerSecond == other.tokensPerSecond &&
          prefillTokensPerSecond == other.prefillTokensPerSecond &&
          ttftMs == other.ttftMs &&
          interTokenLatencyP50Ms == other.interTokenLatencyP50Ms &&
          interTokenLatencyP95Ms == other.interTokenLatencyP95Ms &&
          activeSessions == other.activeSessions &&
          queueDepth == other.queueDepth &&
          turnTokensIn == other.turnTokensIn &&
          turnTokensOut == other.turnTokensOut &&
          turnTokensTotal == other.turnTokensTotal &&
          convTokensIn == other.convTokensIn &&
          convTokensOut == other.convTokensOut &&
          convTokensTotal == other.convTokensTotal &&
          lifetimeTokensIn == other.lifetimeTokensIn &&
          lifetimeTokensOut == other.lifetimeTokensOut &&
          lifetimeTokensTotal == other.lifetimeTokensTotal &&
          contextUsed == other.contextUsed &&
          contextBudget == other.contextBudget &&
          compactionCount == other.compactionCount &&
          memoryReclaimedBytes == other.memoryReclaimedBytes &&
          hostRssMb == other.hostRssMb &&
          cpuUsagePercent == other.cpuUsagePercent &&
          thermalState == other.thermalState &&
          frameRasterMs == other.frameRasterMs &&
          frameBuildMs == other.frameBuildMs &&
          droppedFrames == other.droppedFrames &&
          timestamp == other.timestamp &&
          lastAndroidExitRecord == other.lastAndroidExitRecord &&
          isClampedForAnonSwapSafety == other.isClampedForAnonSwapSafety &&
          slotPoolTargetBytes == other.slotPoolTargetBytes &&
          lastTrimMemoryLevel == other.lastTrimMemoryLevel &&
          lastProfilingAnomaly == other.lastProfilingAnomaly;

  @override
  int get hashCode => Object.hashAll(<Object?>[
        tokensPerSecond,
        prefillTokensPerSecond,
        ttftMs,
        interTokenLatencyP50Ms,
        interTokenLatencyP95Ms,
        activeSessions,
        queueDepth,
        turnTokensIn,
        turnTokensOut,
        turnTokensTotal,
        convTokensIn,
        convTokensOut,
        convTokensTotal,
        lifetimeTokensIn,
        lifetimeTokensOut,
        lifetimeTokensTotal,
        contextUsed,
        contextBudget,
        compactionCount,
        memoryReclaimedBytes,
        hostRssMb,
        cpuUsagePercent,
        thermalState,
        frameRasterMs,
        frameBuildMs,
        droppedFrames,
        timestamp,
        lastAndroidExitRecord,
        isClampedForAnonSwapSafety,
        slotPoolTargetBytes,
        lastTrimMemoryLevel,
        lastProfilingAnomaly,
      ]);
}
