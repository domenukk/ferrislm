import 'package:flutter/foundation.dart';

import '../../../core/constants/nerd_stats_constants.dart';

/// Enhanced enumeration of Android `ApplicationExitInfo` process termination reasons (API 30+, `docs/android.md` §1.3.4, `L43.4`).
enum AndroidExitReason {
  unknown(
    reasonCode: 0,
    displayName: 'Unknown',
    androidConstantName: 'REASON_UNKNOWN',
  ),
  exitSelf(
    reasonCode: 1,
    displayName: 'Exit Self',
    androidConstantName: 'REASON_EXIT_SELF',
  ),
  signaled(
    reasonCode: 2,
    displayName: 'Signaled',
    androidConstantName: 'REASON_SIGNALED',
  ),
  lowMemory(
    reasonCode: 3,
    displayName: 'Low Memory (LMKD)',
    androidConstantName: 'REASON_LOW_MEMORY',
  ),
  crash(
    reasonCode: 4,
    displayName: 'Application Crash',
    androidConstantName: 'REASON_CRASH',
  ),
  crashNative(
    reasonCode: 5,
    displayName: 'Native Crash',
    androidConstantName: 'REASON_CRASH_NATIVE',
  ),
  anr(
    reasonCode: 6,
    displayName: 'Application Not Responding',
    androidConstantName: 'REASON_ANR',
  ),
  initializationFailure(
    reasonCode: 7,
    displayName: 'Initialization Failure',
    androidConstantName: 'REASON_INITIALIZATION_FAILURE',
  ),
  permissionChange(
    reasonCode: 8,
    displayName: 'Permission Change',
    androidConstantName: 'REASON_PERMISSION_CHANGE',
  ),
  excessiveResourceUsage(
    reasonCode: 9,
    displayName: 'Excessive Resource Usage (MemoryLimiter)',
    androidConstantName: 'REASON_EXCESSIVE_RESOURCE_USAGE',
  ),
  userRequested(
    reasonCode: 10,
    displayName: 'User Requested',
    androidConstantName: 'REASON_USER_REQUESTED',
  ),
  userStopped(
    reasonCode: 11,
    displayName: 'User Stopped',
    androidConstantName: 'REASON_USER_STOPPED',
  ),
  dependencyDied(
    reasonCode: 12,
    displayName: 'Dependency Died',
    androidConstantName: 'REASON_DEPENDENCY_DIED',
  ),
  other(
    reasonCode: 13,
    displayName: 'Other / System Reason',
    androidConstantName: 'REASON_OTHER',
  ),
  freezer(
    reasonCode: 14,
    displayName: 'Cached App Freezer',
    androidConstantName: 'REASON_FREEZER',
  );

  const AndroidExitReason({
    required this.reasonCode,
    required this.displayName,
    required this.androidConstantName,
  });

  /// Integer reason code matching `android.app.ApplicationExitInfo.REASON_*`.
  final int reasonCode;

  /// Alias for [reasonCode].
  int get code => reasonCode;

  /// Human-readable reason title for diagnostic UI display.
  final String displayName;

  /// Canonical Android SDK constant name.
  final String androidConstantName;

  /// Resolves an [AndroidExitReason] from its integer `ApplicationExitInfo.reason` code.
  static AndroidExitReason fromCode(int rawCode) {
    for (final AndroidExitReason candidate in AndroidExitReason.values) {
      if (candidate.reasonCode == rawCode) {
        return candidate;
      }
    }
    return AndroidExitReason.unknown;
  }

  /// Resolves an [AndroidExitReason] from a raw integer reason code or string identifier.
  static AndroidExitReason fromReason(Object? raw) {
    if (raw is AndroidExitReason) {
      return raw;
    }
    if (raw is num) {
      final int codeVal = raw.toInt();
      for (final AndroidExitReason candidate in AndroidExitReason.values) {
        if (candidate.reasonCode == codeVal) {
          return candidate;
        }
      }
      return AndroidExitReason.other;
    }
    if (raw is String) {
      final String normalized = raw.trim().toLowerCase();
      if (normalized.contains('excessive') || normalized.contains('anonswap')) {
        return AndroidExitReason.excessiveResourceUsage;
      }
      if (normalized.contains('lowmemory') ||
          normalized.contains('low_memory')) {
        return AndroidExitReason.lowMemory;
      }
      if (normalized.contains('crash')) {
        return AndroidExitReason.crash;
      }
      if (normalized.contains('anr')) {
        return AndroidExitReason.anr;
      }
    }
    return AndroidExitReason.other;
  }
}

/// Strongly-typed snapshot of a single Android historical process exit event (`ApplicationExitInfo`).
@immutable
class AndroidExitRecord {
  /// Creates an immutable [AndroidExitRecord].
  const AndroidExitRecord({
    required this.reason,
    required this.description,
    int? timestampMs,
    int? timestamp,
    required this.pssKb,
    required this.rssKb,
    bool? isAnonSwapLimiterKill,
    bool? isAnonSwapKill,
  })  : timestampMs = timestampMs ?? timestamp ?? 0,
        _isAnonSwapLimiterKillOverride =
            isAnonSwapLimiterKill ?? isAnonSwapKill;

  /// Factory parsing a map returned by the `com.ferrislm.app/memory_limiter` MethodChannel.
  factory AndroidExitRecord.fromMap(Map<Object?, Object?> map) {
    final String desc = (map['description'] as String?) ?? '';
    final AndroidExitReason parsedReason =
        desc.contains(kMemoryLimiterAnonSwapToken)
            ? AndroidExitReason.excessiveResourceUsage
            : AndroidExitReason.fromReason(map['reason']);
    final int ts = (map['timestampMs'] as num?)?.toInt() ??
        (map['timestamp'] as num?)?.toInt() ??
        0;
    final int pss =
        (map['pssKb'] as num?)?.toInt() ?? (map['pss'] as num?)?.toInt() ?? 0;
    final int rss =
        (map['rssKb'] as num?)?.toInt() ?? (map['rss'] as num?)?.toInt() ?? 0;
    final bool? explicitFlag = (map['isAnonSwapLimiterKill'] as bool?) ??
        (map['isAnonSwapKill'] as bool?);

    return AndroidExitRecord(
      reason: parsedReason,
      description: desc,
      timestampMs: ts,
      pssKb: pss,
      rssKb: rss,
      isAnonSwapLimiterKill:
          explicitFlag ?? desc.contains(kMemoryLimiterAnonSwapToken),
    );
  }

  /// Categorized Android process exit reason.
  final AndroidExitReason reason;

  /// Raw OS exit description string (e.g. `"MemoryLimiter:AnonSwap"` on Android 17).
  final String description;

  /// Epoch timestamp in milliseconds when the process termination occurred.
  final int timestampMs;

  /// Alias for [timestampMs].
  int get timestamp => timestampMs;

  /// Last measured Proportional Set Size (PSS) in KiB prior to exit.
  final int pssKb;

  /// Last measured Resident Set Size (RSS) in KiB prior to exit.
  final int rssKb;

  final bool? _isAnonSwapLimiterKillOverride;

  /// True when the historical process exit was triggered by Android 17 `MemoryLimiter:AnonSwap`.
  bool get isAnonSwapLimiterKill =>
      _isAnonSwapLimiterKillOverride ??
      description.contains(kMemoryLimiterAnonSwapToken);

  /// Alias for [isAnonSwapLimiterKill].
  bool get isAnonSwapKill => isAnonSwapLimiterKill;

  /// Converts this record to a serializable map for trace export bundles.
  Map<String, Object> toJson() {
    return <String, Object>{
      'reason': reason.name,
      'reasonCode': reason.reasonCode,
      'description': description,
      'timestampMs': timestampMs,
      'pssKb': pssKb,
      'rssKb': rssKb,
      'isAnonSwapLimiterKill': isAnonSwapLimiterKill,
    };
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AndroidExitRecord &&
          runtimeType == other.runtimeType &&
          reason == other.reason &&
          description == other.description &&
          timestampMs == other.timestampMs &&
          pssKb == other.pssKb &&
          rssKb == other.rssKb &&
          isAnonSwapLimiterKill == other.isAnonSwapLimiterKill;

  @override
  int get hashCode => Object.hash(
        reason,
        description,
        timestampMs,
        pssKb,
        rssKb,
        isAnonSwapLimiterKill,
      );
}

/// Policy that automatically clamps KV context and SlotPool residency budgets by 50%
/// whenever an Android 17 `MemoryLimiter:AnonSwap` termination is detected.
@immutable
class MemoryBudgetClampPolicy {
  /// Creates an explicit [MemoryBudgetClampPolicy].
  const MemoryBudgetClampPolicy({
    required this.isClampedForAnonSwapSafety,
    required this.clampedContextBudget,
    required this.clampedSlotPoolTargetBytes,
    this.scaleFactor = kDefaultBudgetScaleFactor,
  });

  /// Evaluates the most recent [AndroidExitRecord] against the active runtime budgets.
  factory MemoryBudgetClampPolicy.fromExitRecord({
    AndroidExitRecord? latestRecord,
    int defaultContextBudget = kDefaultContextBudgetTokens,
    int defaultSlotPoolTargetBytes = 0,
  }) {
    final bool shouldClamp =
        latestRecord != null && latestRecord.isAnonSwapLimiterKill;
    final int clampedContext =
        shouldClamp ? (defaultContextBudget ~/ 2) : defaultContextBudget;
    final int clampedSlotPool = shouldClamp
        ? (defaultSlotPoolTargetBytes ~/ 2)
        : defaultSlotPoolTargetBytes;
    final double scale = (defaultContextBudget > 0)
        ? (clampedContext / defaultContextBudget)
        : kDefaultBudgetScaleFactor;
    return MemoryBudgetClampPolicy(
      isClampedForAnonSwapSafety: shouldClamp,
      clampedContextBudget: clampedContext,
      clampedSlotPoolTargetBytes: clampedSlotPool,
      scaleFactor: scale,
    );
  }

  /// True when conservative 50% residency clamping is active due to prior AnonSwap kill.
  final bool isClampedForAnonSwapSafety;

  /// Active KV context window token budget after clamping.
  final int clampedContextBudget;

  /// Active GPU/host SlotPool residency target in bytes after clamping.
  final int clampedSlotPoolTargetBytes;

  /// Multiplier applied to default budgets (`0.5` when clamped, `1.0` otherwise).
  final double scaleFactor;

  /// Applies the clamp policy to an arbitrary context token budget.
  int applyToContextBudget(int defaultBudget) =>
      (defaultBudget * scaleFactor).round();

  /// Applies the clamp policy to an arbitrary slot pool byte target.
  int applyToSlotPoolTarget(int defaultTargetBytes) =>
      (defaultTargetBytes * scaleFactor).round();

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is MemoryBudgetClampPolicy &&
          runtimeType == other.runtimeType &&
          isClampedForAnonSwapSafety == other.isClampedForAnonSwapSafety &&
          clampedContextBudget == other.clampedContextBudget &&
          clampedSlotPoolTargetBytes == other.clampedSlotPoolTargetBytes &&
          scaleFactor == other.scaleFactor;

  @override
  int get hashCode => Object.hash(
        isClampedForAnonSwapSafety,
        clampedContextBudget,
        clampedSlotPoolTargetBytes,
        scaleFactor,
      );
}
