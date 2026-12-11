import 'dart:async';
import 'dart:collection';
import 'dart:convert';

import 'package:flutter/foundation.dart' show debugPrint;
import 'package:flutter/scheduler.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/nerd_stats_constants.dart';
import '../../../core/platform/platform_detector.dart';
import '../../../core/services/backend_service.dart';
import '../../../core/services/backend_service_provider.dart';
import '../../../core/utils/platform_utils.dart';
import '../../../rust/api/app.dart';
import '../../../rust/api/mirror/models.dart';
import '../models/android_exit_info.dart';
import '../models/nerd_stats_data.dart';
import '../models/trace_export_bundle.dart';

const String _kJsonKeyMadviseBytesReclaimed = 'madvise_bytes_reclaimed';
const String _kJsonKeyTargetSlotPoolBytes = 'target_slot_pool_bytes';
const String _kJsonKeyTargetSlotPoolCap = 'target_slot_pool_cap';
const int _kMinLegacyByteBudgetThresholdBytes = 1024 * 1024;
const Duration _kMinStreamEmitInterval = Duration(milliseconds: 100);
const double _kMicrosPerMillisecond = 1000.0;

/// Callback type for invoking Android `onTrimMemory(level)` over FFI, returning JSON `MemoryTrimReport`.
typedef TrimMemoryFfiCallback = Future<String> Function({required int level});

/// Provider for the Android trim memory FFI callback, overridable in unit/widget tests.
final Provider<TrimMemoryFfiCallback> trimMemoryFfiCallbackProvider =
    Provider<TrimMemoryFfiCallback>((Ref ref) => onAndroidTrimMemory);

/// State provider for the Developer Nerd Stats toggle (**off by default** per L18.18).
final StateProvider<bool> nerdStatsEnabledProvider = StateProvider<bool>(
  (Ref ref) => kDefaultNerdStatsEnabled,
);

/// Platform detector provider for device descriptor queries.
final Provider<PlatformDetector> platformDetectorProvider =
    Provider<PlatformDetector>((Ref ref) => const DefaultPlatformDetector());

/// Gated telemetry stream: emits frames only when nerd stats is enabled, zero-cost when off.
final StreamProvider<StatsFrame> statsStreamGatedProvider =
    StreamProvider<StatsFrame>((Ref ref) {
  final bool isEnabled = ref.watch(nerdStatsEnabledProvider);
  if (!isEnabled) {
    return const Stream<StatsFrame>.empty();
  }

  try {
    return ref.watch(backendServiceProvider).getStatsStream();
  } catch (err, stackTrace) {
    debugPrint('Stats stream subscription unavailable: $err\n$stackTrace');
    return const Stream<StatsFrame>.empty();
  }
});

/// State notifier managing live telemetry updates, Android MemoryLimiter bridge, and rolling history.
class NerdStatsNotifier extends StateNotifier<NerdStatsData> {
  /// Creates the nerd stats state notifier with bounded ring buffer and Android lifecycle bridge.
  NerdStatsNotifier(
    this.ref, {
    MethodChannel? memoryLimiterChannel,
    TrimMemoryFfiCallback? trimMemoryFfiCallback,
  })  : _hasExplicitMemoryLimiterChannel = memoryLimiterChannel != null,
        _memoryLimiterChannel = memoryLimiterChannel ??
            const MethodChannel(kMemoryLimiterChannelName),
        _trimMemoryFfiCallback = trimMemoryFfiCallback ?? onAndroidTrimMemory,
        super(NerdStatsData.initial()) {
    _initSubscription();
    _initMemoryLimiterBridge();
  }

  /// Reference to riverpod container.
  final Ref ref;

  final bool _hasExplicitMemoryLimiterChannel;
  final MethodChannel _memoryLimiterChannel;
  final TrimMemoryFfiCallback _trimMemoryFfiCallback;
  final Queue<NerdStatsData> _history = Queue<NerdStatsData>();
  StreamSubscription<StatsFrame>? _subscription;
  Timer? _coalesceEmitTimer;
  StatsFrame? _pendingStreamFrame;
  DateTime? _lastStreamEmitAt;
  bool _timingsCallbackRegistered = false;
  double _latestFrameBuildMs = 0.0;
  double _latestFrameRasterMs = 0.0;

  void _initSubscription() {
    ref.listen<bool>(nerdStatsEnabledProvider, (_, bool isEnabled) {
      if (isEnabled) {
        _startListening();
      } else {
        _stopListening();
      }
    });

    ref.listen<BackendService>(backendServiceProvider, (_, __) {
      if (ref.read(nerdStatsEnabledProvider)) {
        _startListening();
      }
    });

    if (ref.read(nerdStatsEnabledProvider)) {
      _startListening();
    }
  }

  void _initMemoryLimiterBridge() {
    _memoryLimiterChannel.setMethodCallHandler(_handleMemoryLimiterMethodCall);
    final bool isAndroidTarget =
        ref.read(platformDetectorProvider).currentPlatform ==
            TargetPlatformType.android;
    if (_hasExplicitMemoryLimiterChannel ||
        (isAndroidTarget && !PlatformUtils.isTestEnvironment)) {
      unawaited(pollHistoricalExitReasons());
    }
  }

  Future<dynamic> _handleMemoryLimiterMethodCall(MethodCall call) async {
    switch (call.method) {
      case kMethodOnTrimMemory:
        int level = 0;
        String? source;
        final Object? args = call.arguments;
        if (args is num) {
          level = args.toInt();
        } else if (args is Map<Object?, Object?>) {
          final Object? rawLevel = args['level'];
          level = rawLevel is num ? rawLevel.toInt() : 0;
          source = args['source'] as String?;
        }
        await handleTrimMemory(level, source: source);
        return true;
      case kMethodOnProfilingAnomaly:
        String details = '';
        final Object? args = call.arguments;
        if (args is String) {
          details = args;
        } else if (args is Map<Object?, Object?>) {
          details = (args['details'] as String?) ?? args.toString();
        }
        recordProfilingAnomaly(details);
        return true;
      default:
        return null;
    }
  }

  /// Queries `getHistoricalExitReasons` over `com.ferrislm.app/memory_limiter` (API 30+).
  Future<void> pollHistoricalExitReasons() async {
    try {
      final List<Object?>? rawList = await _memoryLimiterChannel
          .invokeMethod<List<Object?>>(kMethodGetHistoricalExitReasons);
      if (!mounted) return;
      if (rawList == null || rawList.isEmpty) {
        return;
      }
      final List<AndroidExitRecord> records = <AndroidExitRecord>[];
      for (final Object? item in rawList) {
        if (item is Map<Object?, Object?>) {
          records.add(AndroidExitRecord.fromMap(item));
        }
      }
      if (records.isNotEmpty) {
        ingestHistoricalExitRecords(records);
      }
    } catch (err, stackTrace) {
      // Safe fallback on desktop/iOS/test environments without Android ActivityManager
      debugPrint(
          '[NerdStatsProviders] Historical exit reason query skipped: $err\n$stackTrace');
    }
  }

  /// Ingests a list of historical [AndroidExitRecord] entries ordered newest-first.
  void ingestHistoricalExitRecords(List<AndroidExitRecord> records) {
    if (records.isEmpty) {
      return;
    }
    ingestAndroidExitRecord(records.first);
  }

  /// Ingests a single [AndroidExitRecord] and applies [MemoryBudgetClampPolicy] if
  /// `MemoryLimiter:AnonSwap` is detected (`isClampedForAnonSwapSafety = true`).
  void ingestAndroidExitRecord(AndroidExitRecord record) {
    final bool alreadyClamped = state.isClampedForAnonSwapSafety;
    final MemoryBudgetClampPolicy policy =
        MemoryBudgetClampPolicy.fromExitRecord(
      latestRecord: record,
      defaultContextBudget: state.contextBudget,
      defaultSlotPoolTargetBytes: state.slotPoolTargetBytes,
    );
    final int nextContextBudget =
        alreadyClamped ? state.contextBudget : policy.clampedContextBudget;
    final int nextSlotPoolBytes = alreadyClamped
        ? state.slotPoolTargetBytes
        : policy.clampedSlotPoolTargetBytes;

    final NerdStatsData updated = state.copyWith(
      lastAndroidExitRecord: record,
      isClampedForAnonSwapSafety:
          alreadyClamped || policy.isClampedForAnonSwapSafety,
      contextBudget: nextContextBudget,
      slotPoolTargetBytes: nextSlotPoolBytes,
      contextUsed: state.contextUsed.clamp(0, nextContextBudget),
      timestamp: DateTime.now(),
    );
    _recordSample(updated);
    state = updated;
  }

  /// Handles Android `onTrimMemory(level)` callbacks by invoking `flm-ffi` `onAndroidTrimMemory(level: level)`,
  /// deserializing the returned `MemoryTrimReport` JSON, and updating telemetry state with authentic byte values.
  Future<void> handleTrimMemory(int level, {String? source}) async {
    int reclaimedBytes = 0;
    int? targetSlotPoolBytes;
    bool ffiSucceeded = false;

    try {
      final String reportJson = await _trimMemoryFfiCallback(level: level);
      if (!mounted) return;
      ffiSucceeded = true;
      final Object? decoded = jsonDecode(reportJson);
      if (decoded is Map<String, dynamic>) {
        final Object? rawReclaimed = decoded[_kJsonKeyMadviseBytesReclaimed];
        if (rawReclaimed is num) {
          reclaimedBytes = rawReclaimed.toInt();
        }
        if (decoded.containsKey(_kJsonKeyTargetSlotPoolBytes)) {
          final Object? rawTargetBytes = decoded[_kJsonKeyTargetSlotPoolBytes];
          if (rawTargetBytes is num && rawTargetBytes.toInt() > 0) {
            targetSlotPoolBytes = rawTargetBytes.toInt();
          }
        } else {
          final Object? rawLegacyCap = decoded[_kJsonKeyTargetSlotPoolCap];
          if (rawLegacyCap is num &&
              rawLegacyCap.toInt() >= _kMinLegacyByteBudgetThresholdBytes) {
            targetSlotPoolBytes = rawLegacyCap.toInt();
          }
        }
      }
    } catch (err, stackTrace) {
      debugPrint(
        'onAndroidTrimMemory FFI call failed for level $level: $err\n$stackTrace',
      );
      if (!mounted) return;
    }

    final int updatedSlotPoolBytes =
        targetSlotPoolBytes ?? state.slotPoolTargetBytes;

    final NerdStatsData updated = state.copyWith(
      lastTrimMemoryLevel: level,
      slotPoolTargetBytes: updatedSlotPoolBytes,
      compactionCount:
          ffiSucceeded ? state.compactionCount + 1 : state.compactionCount,
      memoryReclaimedBytes: state.memoryReclaimedBytes + reclaimedBytes,
      timestamp: DateTime.now(),
    );
    _recordSample(updated);
    state = updated;
  }

  /// Records an Android 15+ `ProfilingManager` anomaly trigger event.
  void recordProfilingAnomaly(String details) {
    final NerdStatsData updated = state.copyWith(
      lastProfilingAnomaly: details,
      timestamp: DateTime.now(),
    );
    _recordSample(updated);
    state = updated;
  }

  void _startListening() {
    _subscription?.cancel();
    _coalesceEmitTimer?.cancel();
    _coalesceEmitTimer = null;
    _pendingStreamFrame = null;
    try {
      final backend = ref.read(backendServiceProvider);
      _subscription = backend.getStatsStream().listen(
        _onStreamFrame,
        onError: (Object err, StackTrace stackTrace) {
          debugPrint('Stats stream error: $err\n$stackTrace');
        },
      );
    } catch (err, stackTrace) {
      debugPrint(
        'Stats stream listener initialization skipped: $err\n$stackTrace',
      );
    }

    if (!_timingsCallbackRegistered) {
      try {
        SchedulerBinding.instance.addTimingsCallback(_onFrameTimings);
        _timingsCallbackRegistered = true;
      } catch (err, stackTrace) {
        debugPrint('Failed to add frame timings callback: $err\n$stackTrace');
      }
    }
  }

  void _stopListening() {
    _coalesceEmitTimer?.cancel();
    _coalesceEmitTimer = null;
    _pendingStreamFrame = null;
    _subscription?.cancel();
    _subscription = null;
    if (_timingsCallbackRegistered) {
      _timingsCallbackRegistered = false;
      try {
        SchedulerBinding.instance.removeTimingsCallback(_onFrameTimings);
      } catch (err, stackTrace) {
        debugPrint(
          'Failed to remove frame timings callback: $err\n$stackTrace',
        );
      }
    }
  }

  void _onFrameTimings(List<FrameTiming> timings) {
    if (timings.isEmpty) return;
    final FrameTiming last = timings.last;
    _latestFrameBuildMs =
        last.buildDuration.inMicroseconds / _kMicrosPerMillisecond;
    _latestFrameRasterMs =
        last.rasterDuration.inMicroseconds / _kMicrosPerMillisecond;
  }

  void _onStreamFrame(StatsFrame frame) {
    final DateTime now = DateTime.now();
    final DateTime? lastEmit = _lastStreamEmitAt;
    if (lastEmit == null ||
        now.difference(lastEmit) >= _kMinStreamEmitInterval) {
      _coalesceEmitTimer?.cancel();
      _coalesceEmitTimer = null;
      _pendingStreamFrame = null;
      _lastStreamEmitAt = now;
      ingestFrame(frame);
      return;
    }
    _pendingStreamFrame = frame;
    if (_coalesceEmitTimer?.isActive ?? false) {
      return;
    }
    final Duration remaining =
        _kMinStreamEmitInterval - now.difference(lastEmit);
    _coalesceEmitTimer = Timer(remaining, () {
      _coalesceEmitTimer = null;
      final StatsFrame? pending = _pendingStreamFrame;
      _pendingStreamFrame = null;
      if (mounted && pending != null) {
        _lastStreamEmitAt = DateTime.now();
        ingestFrame(pending);
      }
    });
  }

  /// Ingests a new [`StatsFrame`] projected directly from the Rust `StatsTracker`.
  void ingestFrame(StatsFrame frame) {
    final NerdStatsData updated = state.updateFromFrame(frame).copyWith(
          frameBuildMs: _latestFrameBuildMs > 0
              ? _latestFrameBuildMs
              : state.frameBuildMs,
          frameRasterMs: _latestFrameRasterMs > 0
              ? _latestFrameRasterMs
              : state.frameRasterMs,
        );
    _recordSample(updated);
    state = updated;
  }

  /// Projects turn completion telemetry reported by the Rust runtime.
  void recordTurnCompleted({
    required int promptTokens,
    required int completionTokens,
    double? tokensPerSecond,
    double? prefillTokensPerSecond,
    double? ttftMs,
    double? interTokenLatencyP50Ms,
    double? interTokenLatencyP95Ms,
    int? peakRssBytes,
    int? contextUsed,
  }) {
    final int turnTotal = promptTokens + completionTokens;
    final int newTurnIn = promptTokens;
    final int newTurnOut = completionTokens;
    final int newConvIn = state.convTokensIn + promptTokens;
    final int newConvOut = state.convTokensOut + completionTokens;
    final int newConvTotal = newConvIn + newConvOut;
    final int newLifeIn = state.lifetimeTokensIn + promptTokens;
    final int newLifeOut = state.lifetimeTokensOut + completionTokens;

    final double resolvedTtftMs =
        (ttftMs != null && ttftMs > 0) ? ttftMs : state.ttftMs;
    final double resolvedTokPerSec =
        (tokensPerSecond != null && tokensPerSecond > 0)
            ? tokensPerSecond
            : state.tokensPerSecond;
    final double resolvedP50 =
        (interTokenLatencyP50Ms != null && interTokenLatencyP50Ms > 0)
            ? interTokenLatencyP50Ms
            : state.interTokenLatencyP50Ms;
    final double resolvedP95 =
        (interTokenLatencyP95Ms != null && interTokenLatencyP95Ms > 0)
            ? interTokenLatencyP95Ms
            : state.interTokenLatencyP95Ms;
    final double resolvedPrefillRate =
        (prefillTokensPerSecond != null && prefillTokensPerSecond > 0)
            ? prefillTokensPerSecond
            : (state.prefillTokensPerSecond > 0
                ? state.prefillTokensPerSecond
                : (promptTokens > 0 && resolvedTtftMs > 0
                    ? (promptTokens * 1000.0) / resolvedTtftMs
                    : 0.0));
    final double resolvedRssMb = (peakRssBytes != null && peakRssBytes > 0)
        ? (peakRssBytes / (1024.0 * 1024.0))
        : state.hostRssMb;
    final int resolvedContextUsed = (contextUsed ?? newConvTotal).clamp(
      0,
      state.contextBudget,
    );

    final NerdStatsData updated = state.copyWith(
      tokensPerSecond: resolvedTokPerSec,
      ttftMs: resolvedTtftMs,
      interTokenLatencyP50Ms: resolvedP50,
      interTokenLatencyP95Ms: resolvedP95,
      turnTokensIn: newTurnIn,
      turnTokensOut: newTurnOut,
      turnTokensTotal: turnTotal,
      convTokensIn: newConvIn,
      convTokensOut: newConvOut,
      convTokensTotal: newConvTotal,
      lifetimeTokensIn: newLifeIn,
      lifetimeTokensOut: newLifeOut,
      lifetimeTokensTotal: newLifeIn + newLifeOut,
      contextUsed: resolvedContextUsed,
      hostRssMb: resolvedRssMb,
      prefillTokensPerSecond: resolvedPrefillRate,
      frameBuildMs:
          _latestFrameBuildMs > 0 ? _latestFrameBuildMs : state.frameBuildMs,
      frameRasterMs:
          _latestFrameRasterMs > 0 ? _latestFrameRasterMs : state.frameRasterMs,
      timestamp: DateTime.now(),
    );
    _recordSample(updated);
    state = updated;
  }

  /// Projects a context compaction event from the Rust runtime.
  void recordCompaction({
    required int removedMessages,
    required int reclaimedBytes,
    int? contextUsed,
  }) {
    final NerdStatsData updated = state.copyWith(
      compactionCount: state.compactionCount + 1,
      memoryReclaimedBytes: state.memoryReclaimedBytes + reclaimedBytes,
      contextUsed: (contextUsed ?? state.contextUsed).clamp(
        0,
        state.contextBudget,
      ),
      timestamp: DateTime.now(),
    );
    _recordSample(updated);
    state = updated;
  }

  /// Ingests host system metrics (RSS, CPU, thermal, frame raster times).
  void recordHostMetrics({
    double? hostRssMb,
    double? cpuUsagePercent,
    DeviceThermalState? thermalState,
    double? frameRasterMs,
    double? frameBuildMs,
    int? contextUsed,
  }) {
    if (frameBuildMs != null) {
      _latestFrameBuildMs = frameBuildMs;
    }
    if (frameRasterMs != null) {
      _latestFrameRasterMs = frameRasterMs;
    }
    final NerdStatsData updated = state.copyWith(
      hostRssMb: hostRssMb ?? state.hostRssMb,
      cpuUsagePercent: cpuUsagePercent ?? state.cpuUsagePercent,
      thermalState: thermalState ?? state.thermalState,
      frameRasterMs: frameRasterMs ??
          (_latestFrameRasterMs > 0
              ? _latestFrameRasterMs
              : state.frameRasterMs),
      frameBuildMs: frameBuildMs ??
          (_latestFrameBuildMs > 0 ? _latestFrameBuildMs : state.frameBuildMs),
      contextUsed: contextUsed ?? state.contextUsed,
    );
    _recordSample(updated);
    state = updated;
  }

  void _recordSample(NerdStatsData sample) {
    _history.addLast(sample);
    while (_history.length > kMaxRollingSamples) {
      _history.removeFirst();
    }
  }

  /// Returns an immutable copy of recent time-series samples.
  List<NerdStatsData> get history => List<NerdStatsData>.unmodifiable(_history);

  List<double> _projectHistory(double Function(NerdStatsData) selector) =>
      _history.map(selector).toList(growable: false);

  @override
  void dispose() {
    _stopListening();
    _memoryLimiterChannel.setMethodCallHandler(null);
    super.dispose();
  }
}

/// Primary Riverpod provider for active Nerd Stats data.
final StateNotifierProvider<NerdStatsNotifier, NerdStatsData>
    nerdStatsNotifierProvider =
    StateNotifierProvider<NerdStatsNotifier, NerdStatsData>(
  (Ref ref) => NerdStatsNotifier(
    ref,
    trimMemoryFfiCallback: ref.watch(trimMemoryFfiCallbackProvider),
  ),
);

/// Provider exposing the active [MemoryBudgetClampPolicy] derived from historical Android exit telemetry.
final Provider<MemoryBudgetClampPolicy> memoryBudgetClampPolicyProvider =
    Provider<MemoryBudgetClampPolicy>((Ref ref) {
  final NerdStatsData data = ref.watch(nerdStatsNotifierProvider);
  if (data.isClampedForAnonSwapSafety) {
    return MemoryBudgetClampPolicy(
      isClampedForAnonSwapSafety: true,
      clampedContextBudget: data.contextBudget,
      clampedSlotPoolTargetBytes: data.slotPoolTargetBytes,
      scaleFactor: 0.5,
    );
  }
  return MemoryBudgetClampPolicy.fromExitRecord(
    latestRecord: data.lastAndroidExitRecord,
    defaultContextBudget: data.contextBudget,
    defaultSlotPoolTargetBytes: data.slotPoolTargetBytes,
  );
});

/// Rolling throughput history for sparkline visualisation.
final Provider<List<double>> rollingThroughputHistoryProvider =
    Provider<List<double>>((Ref ref) {
  ref.watch(nerdStatsNotifierProvider);
  final NerdStatsNotifier notifier = ref.watch(
    nerdStatsNotifierProvider.notifier,
  );
  return notifier._projectHistory((NerdStatsData d) => d.tokensPerSecond);
});

/// Rolling inter-token latency history for sparkline visualisation.
final Provider<List<double>> rollingLatencyHistoryProvider =
    Provider<List<double>>((Ref ref) {
  ref.watch(nerdStatsNotifierProvider);
  final NerdStatsNotifier notifier = ref.watch(
    nerdStatsNotifierProvider.notifier,
  );
  return notifier._projectHistory(
    (NerdStatsData d) => d.interTokenLatencyP50Ms,
  );
});

/// Rolling host RSS history for sparkline visualisation.
final Provider<List<double>> rollingRssHistoryProvider = Provider<List<double>>(
  (Ref ref) {
    ref.watch(nerdStatsNotifierProvider);
    final NerdStatsNotifier notifier = ref.watch(
      nerdStatsNotifierProvider.notifier,
    );
    return notifier._projectHistory((NerdStatsData d) => d.hostRssMb);
  },
);

/// Provider generating the full JSON trace export bundle.
final Provider<TraceExportBundle> traceExportProvider =
    Provider<TraceExportBundle>((Ref ref) {
  final NerdStatsData currentData = ref.watch(nerdStatsNotifierProvider);
  final NerdStatsNotifier notifier = ref.watch(
    nerdStatsNotifierProvider.notifier,
  );
  final PlatformDetector detector = ref.watch(platformDetectorProvider);

  return TraceExportBundle.fromData(
    currentData: currentData,
    history: notifier.history,
    deviceInfo: detector.getDeviceInfo(),
  );
});
