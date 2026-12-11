import 'package:flutter/material.dart';

import '../../../core/utils/safe_json.dart';

/// Per-turn routing policy override in the composer (`L116.D.1`).
enum ComposerRoutingPolicy {
  /// Smart lightweight pre-agent scheduler (`Tiny -> Small -> Large -> SmallCloud -> LargeCloud`).
  auto('auto', 'Auto', Icons.auto_awesome_rounded),

  /// Pin a specific model or tier slot for this turn (`PinModel` / `PinTier`).
  pin('pin', 'Pin Model / Tier', Icons.push_pin_rounded),

  /// Strictly local tiers only for this turn (`Tiny -> Small -> Large`).
  disableCloud('disable_cloud', 'Disable Cloud', Icons.cloud_off_rounded),

  /// Run local `Tiny` pre-agent first; escalate directly to `SmallCloud` / `LargeCloud`.
  forceCloudWithPreAgent(
    'force_cloud_with_pre_agent',
    'Cloud (Local Compression)',
    Icons.bolt_rounded,
  );

  final String wireSlug;
  final String label;
  final IconData icon;

  const ComposerRoutingPolicy(this.wireSlug, this.label, this.icon);
}

/// Structured provenance trace badge emitted by `schedule_turn_with_pre_agent` (`TurnScheduleTrace`, `L116.D.1`).
@immutable
class TurnScheduleTraceProvenance {
  final String? initialTier;
  final String initialModelId;
  final String? finalTier;
  final String finalModelId;
  final String recommendedThinkingMode;
  final bool answeredDirectlyByPreAgent;
  final bool coalescedIntoActivePrefill;
  final String? dynamicallyUpgradedFromTier;
  final int triageAttempts;
  final String summaryBadge;

  const TurnScheduleTraceProvenance({
    this.initialTier,
    required this.initialModelId,
    this.finalTier,
    required this.finalModelId,
    this.recommendedThinkingMode = 'normal',
    this.answeredDirectlyByPreAgent = false,
    this.coalescedIntoActivePrefill = false,
    this.dynamicallyUpgradedFromTier,
    this.triageAttempts = 0,
    required this.summaryBadge,
  });

  Map<String, Object?> toJson() => <String, Object?>{
        'initial_tier': initialTier,
        'initial_model_id': initialModelId,
        'final_tier': finalTier,
        'final_model_id': finalModelId,
        'recommended_thinking_mode': recommendedThinkingMode,
        'answered_directly_by_pre_agent': answeredDirectlyByPreAgent,
        'coalesced_into_active_prefill': coalescedIntoActivePrefill,
        'dynamically_upgraded_from_tier': dynamicallyUpgradedFromTier,
        'triage_attempts': triageAttempts,
        'summary_badge': summaryBadge,
      };

  factory TurnScheduleTraceProvenance.fromJson(Map<String, dynamic> json) {
    final String finalTier =
        (json['final_tier'] ?? json['tier'] ?? 'small').toString();
    final String finalModelId =
        (json['final_model_id'] ?? json['model_id'] ?? '').toString();
    final bool direct =
        safeJsonBool(json['answered_directly_by_pre_agent'], false);
    return TurnScheduleTraceProvenance(
      initialTier: json['initial_tier']?.toString() ?? 'tiny',
      initialModelId: (json['initial_model_id'] ?? '').toString(),
      finalTier: finalTier,
      finalModelId: finalModelId,
      recommendedThinkingMode:
          (json['recommended_thinking_mode'] ?? 'normal').toString(),
      answeredDirectlyByPreAgent: direct,
      coalescedIntoActivePrefill:
          safeJsonBool(json['coalesced_into_active_prefill'], false),
      dynamicallyUpgradedFromTier:
          json['dynamically_upgraded_from_tier']?.toString(),
      triageAttempts: safeJsonInt(json['triage_attempts'], 0, min: 0),
      summaryBadge: (json['summary_badge'] ??
              (direct ? 'Direct (Tiny)' : 'Triage (Tiny → $finalTier)'))
          .toString(),
    );
  }
}

/// Immutable composer routing override state (`L116.D.1`).
@immutable
class ComposerRoutingOverrideState {
  final ComposerRoutingPolicy policy;
  final String? pinnedTier;
  final String? pinnedModelId;
  final TurnScheduleTraceProvenance? latestTrace;

  const ComposerRoutingOverrideState({
    this.policy = ComposerRoutingPolicy.auto,
    this.pinnedTier,
    this.pinnedModelId,
    this.latestTrace,
  });

  ComposerRoutingOverrideState copyWith({
    ComposerRoutingPolicy? policy,
    String? pinnedTier,
    bool clearPinnedTier = false,
    String? pinnedModelId,
    bool clearPinnedModelId = false,
    TurnScheduleTraceProvenance? latestTrace,
  }) {
    return ComposerRoutingOverrideState(
      policy: policy ?? this.policy,
      pinnedTier: clearPinnedTier ? null : (pinnedTier ?? this.pinnedTier),
      pinnedModelId:
          clearPinnedModelId ? null : (pinnedModelId ?? this.pinnedModelId),
      latestTrace: latestTrace ?? this.latestTrace,
    );
  }

  Map<String, Object?> toJson() => <String, Object?>{
        'policy': policy.wireSlug,
        'pinnedTier': pinnedTier,
        'pinnedModelId': pinnedModelId,
        if (latestTrace != null) 'latestTrace': latestTrace!.toJson(),
      };

  static ComposerRoutingOverrideState? tryFromJson(Map<String, Object?>? json) {
    if (json == null || json.isEmpty) return null;
    final String? slug = safeJsonString(json['policy']);
    final ComposerRoutingPolicy resolvedPolicy = ComposerRoutingPolicy.values
            .where((ComposerRoutingPolicy p) => p.wireSlug == slug)
            .firstOrNull ??
        ComposerRoutingPolicy.auto;
    final Object? rawTrace = json['latestTrace'];
    return ComposerRoutingOverrideState(
      policy: resolvedPolicy,
      pinnedTier: safeJsonString(json['pinnedTier']),
      pinnedModelId: safeJsonString(json['pinnedModelId']),
      latestTrace: rawTrace is Map
          ? TurnScheduleTraceProvenance.fromJson(
              rawTrace.cast<String, dynamic>(),
            )
          : null,
    );
  }
}
