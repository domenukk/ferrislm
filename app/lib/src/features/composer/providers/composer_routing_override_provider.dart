import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/markdown/rust_markdown_bridge.dart';
import '../../../core/services/backend_service_provider.dart';
import '../../../core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) '../../../core/services/frb_chat_event_ffi_io.dart';
import '../../../rust/api/catalogue.dart';
import '../../../rust/api/mirror/models.dart';
import '../../../rust/frb_generated.dart';
import '../../chat/providers/chat_session_restore.dart';
import '../../layout/providers/desktop_layout_provider.dart';
import '../../model/presentation/cloud_tier_controls.dart'
    show ModelTierSlotOption, unifiedTierCatalogueProvider;
import '../models/composer_routing_policy.dart';
import 'composer_token_counter.dart';

export '../models/composer_routing_policy.dart';

/// Signature for the Rust FFI / backend service pre-agent routing hook (`L168.A.1`).
typedef PreAgentTurnScheduleHook = Future<TurnScheduleTraceProvenance>
    Function({
  required String userRequest,
  String? cloudPolicy,
  String? pinModelId,
  String? pinTier,
  required int estimatedPromptTokens,
});

/// Optional override hook for testing `scheduleTurnWithPreAgent` FFI delegation (`L168.A.1`).
@visibleForTesting
PreAgentTurnScheduleHook? debugOverridePreAgentScheduleHook;

/// Optional override hook for testing `parseTurnRoutingDirective` FFI delegation (`L168.A.1`).
@visibleForTesting
TurnRoutingDirective Function({
  String? cloudPolicy,
  String? pinModelId,
  String? pinTier,
})? debugOverrideParseTurnRoutingDirective;

const String _kRpcKeyType = 'type';
const String _kRpcKeyOp = 'op';
const String _kOpParseTurnRoutingDirective = 'parse_turn_routing_directive';
const String _kRpcKeyCloudPolicy = 'cloud_policy';
const String _kRpcKeyPinModelId = 'pin_model_id';
const String _kRpcKeyPinTier = 'pin_tier';
const String _kRpcKeyStatus = 'status';
const String _kRpcKeyError = 'error';
const String _kRpcStatusError = 'error';
const String _kRpcTypeTerminalRpcError = 'terminal_rpc_error';
const String _kCatalogueActionPrefix = '__catalogue__:';

bool _isRoutingRpcErrorPayload(Map<String, dynamic> decoded) =>
    decoded[_kRpcKeyStatus] == _kRpcStatusError ||
    decoded[_kRpcKeyType] == _kRpcTypeTerminalRpcError ||
    decoded.containsKey(_kRpcKeyError);

TurnRoutingDirective _constructDeterministicRoutingDirective({
  String? cloudPolicy,
  String? pinModelId,
  String? pinTier,
}) {
  final String? trimmedModel = pinModelId?.trim();
  if (trimmedModel != null && trimmedModel.isNotEmpty) {
    return TurnRoutingDirective.pinModel(modelId: trimmedModel);
  }
  final String? trimmedTier = pinTier?.trim();
  if (trimmedTier != null && trimmedTier.isNotEmpty) {
    return TurnRoutingDirective.pinTier(
      tier: ModelTierSlot.parse(trimmedTier),
    );
  }
  return TurnRoutingDirective.smartSchedule(
    cloudPolicy: TurnCloudPolicy.parse(cloudPolicy),
  );
}

TurnRoutingDirective _resolveRoutingDirectiveFromRustFfi({
  String? cloudPolicy,
  String? pinModelId,
  String? pinTier,
}) {
  final overrideFn = debugOverrideParseTurnRoutingDirective;
  if (overrideFn != null) {
    return overrideFn(
      cloudPolicy: cloudPolicy,
      pinModelId: pinModelId,
      pinTier: pinTier,
    );
  }
  final Map<String, Object?> request = <String, Object?>{
    _kRpcKeyType: _kOpParseTurnRoutingDirective,
    _kRpcKeyOp: _kOpParseTurnRoutingDirective,
    _kRpcKeyCloudPolicy: cloudPolicy,
    _kRpcKeyPinModelId: pinModelId,
    _kRpcKeyPinTier: pinTier,
  };
  if (DynamicLibraryChatRuntimeService.instance.hasBoundKeyActionSymbols) {
    final String rawJson = DynamicLibraryChatRuntimeService.instance
        .dispatchKeyAction('$_kCatalogueActionPrefix${jsonEncode(request)}');
    final Object? decoded = jsonDecode(rawJson);
    if (decoded is Map<String, dynamic>) {
      if (_isRoutingRpcErrorPayload(decoded)) {
        throw StateError(
          'parse_turn_routing_directive FFI error: ${decoded[_kRpcKeyError] ?? rawJson}',
        );
      }
      return TurnRoutingDirective.fromJson(decoded);
    }
  }
  final Map<String, dynamic>? workerResp =
      RustMarkdownBridge.tryDispatchTerminalRpc(request);
  if (workerResp != null) {
    if (!_isRoutingRpcErrorPayload(workerResp)) {
      return TurnRoutingDirective.fromJson(workerResp);
    }
    if (workerResp[_kRpcKeyType] != _kRpcTypeTerminalRpcError) {
      throw StateError(
        'parse_turn_routing_directive worker error: ${workerResp[_kRpcKeyError] ?? workerResp}',
      );
    }
  }
  return _constructDeterministicRoutingDirective(
    cloudPolicy: cloudPolicy,
    pinModelId: pinModelId,
    pinTier: pinTier,
  );
}

TurnScheduleTraceProvenance _traceFromDirective({
  required TurnRoutingDirective directive,
  required int promptTokens,
  required bool hasAttachments,
  Map<String, String?> tierRoster = const <String, String?>{},
  String defaultModelId = '',
}) {
  const int fastTokenCeiling = 16;
  const int deepTokenFloor = 64;
  if (directive is TurnRoutingPinModel) {
    return TurnScheduleTraceProvenance(
      initialTier: 'pinned',
      initialModelId: directive.modelId,
      finalTier: 'pinned',
      finalModelId: directive.modelId,
      summaryBadge: 'Pinned',
    );
  }
  if (directive is TurnRoutingPinTier) {
    final String slot = directive.tier.wireKey;
    final String resolved = tierRoster[slot] ?? defaultModelId;
    return TurnScheduleTraceProvenance(
      initialTier: slot,
      initialModelId: resolved,
      finalTier: slot,
      finalModelId: resolved,
      summaryBadge: 'Pinned',
    );
  }
  final TurnCloudPolicy cloudPolicy = directive is TurnRoutingSmartSchedule
      ? directive.cloudPolicy
      : TurnCloudPolicy.auto;
  final bool isDirectTiny =
      !hasAttachments && promptTokens > 0 && promptTokens <= fastTokenCeiling;
  final bool isDeep = hasAttachments || promptTokens >= deepTokenFloor;
  final String? configuredSmallCloud = tierRoster['small_cloud']?.trim();
  final String? configuredLargeCloud = tierRoster['large_cloud']?.trim();
  final bool hasSmallCloud =
      configuredSmallCloud != null && configuredSmallCloud.isNotEmpty;
  final bool hasLargeCloud =
      configuredLargeCloud != null && configuredLargeCloud.isNotEmpty;
  final bool hasLocalLarge = (tierRoster['large']?.trim().isNotEmpty ?? false);
  final bool hasLocalSmall = (tierRoster['small']?.trim().isNotEmpty ?? false);

  final String finalTier = switch (cloudPolicy) {
    TurnCloudPolicy.forceCloudWithPreAgent => isDirectTiny
        ? 'tiny'
        : (isDeep
            ? (hasLargeCloud ? 'large_cloud' : 'small_cloud')
            : (hasSmallCloud
                ? 'small_cloud'
                : (hasLargeCloud ? 'large_cloud' : 'small_cloud'))),
    TurnCloudPolicy.disableCloud =>
      isDirectTiny ? 'tiny' : (isDeep ? 'large' : 'small'),
    TurnCloudPolicy.auto => isDirectTiny
        ? 'tiny'
        : (isDeep
            ? (hasLocalLarge
                ? 'large'
                : (hasLargeCloud ? 'large_cloud' : 'large'))
            : (hasLocalSmall
                ? 'small'
                : (hasSmallCloud ? 'small_cloud' : 'small'))),
  };
  final bool isCloudTier =
      finalTier == 'small_cloud' || finalTier == 'large_cloud';
  final String fallbackModel = isCloudTier ? '' : defaultModelId;
  final String resolvedModel = tierRoster[finalTier] ?? fallbackModel;
  final String badge =
      isDirectTiny ? 'Direct (Tiny)' : 'Triage (Tiny → $finalTier)';
  return TurnScheduleTraceProvenance(
    initialTier: 'tiny',
    initialModelId: tierRoster['tiny'] ?? '',
    finalTier: finalTier,
    finalModelId: resolvedModel,
    recommendedThinkingMode: isDeep ? 'deep' : 'normal',
    answeredDirectlyByPreAgent: isDirectTiny,
    triageAttempts: 1,
    summaryBadge: badge,
  );
}

/// Controller for per-turn composer routing policy & `schedule_turn_with_pre_agent` trace (`L116.D.1`, `L168.A.1`).
class ComposerRoutingOverrideNotifier
    extends StateNotifier<ComposerRoutingOverrideState> {
  final PreAgentTurnScheduleHook? _scheduleHook;
  final ValueChanged<ComposerRoutingOverrideState>? _onPersist;
  final Map<String, String?> Function()? _readTierRoster;

  ComposerRoutingOverrideNotifier({
    PreAgentTurnScheduleHook? scheduleHook,
    ValueChanged<ComposerRoutingOverrideState>? onPersist,
    Map<String, String?> Function()? readTierRoster,
  })  : _scheduleHook = scheduleHook,
        _onPersist = onPersist,
        _readTierRoster = readTierRoster,
        super(
          const ComposerRoutingOverrideState(
            latestTrace: TurnScheduleTraceProvenance(
              initialTier: 'tiny',
              initialModelId: '',
              finalTier: 'small',
              finalModelId: '',
              recommendedThinkingMode: 'normal',
              summaryBadge: 'Triage (Tiny → Small)',
            ),
          ),
        );

  /// Restores [ComposerRoutingOverrideState] from a persisted JSON map without re-emitting a write.
  void restoreFromJsonMap(Map<String, Object?> raw) {
    final ComposerRoutingOverrideState? restored =
        ComposerRoutingOverrideState.tryFromJson(raw);
    if (restored != null) {
      state = restored;
    }
  }

  void setPolicy(
    ComposerRoutingPolicy policy, {
    String? pinnedTier,
    String? pinnedModelId,
  }) {
    final badge = switch (policy) {
      ComposerRoutingPolicy.auto => 'Triage (Tiny → Small)',
      ComposerRoutingPolicy.pin =>
        'Pinned (${pinnedTier ?? pinnedModelId ?? 'small'})',
      ComposerRoutingPolicy.disableCloud => 'Local Only (Tiny → Small → Large)',
      ComposerRoutingPolicy.forceCloudWithPreAgent =>
        'Pre-Agent (Tiny → SmallCloud)',
    };
    state = state.copyWith(
      policy: policy,
      pinnedTier: pinnedTier,
      clearPinnedTier: policy != ComposerRoutingPolicy.pin,
      pinnedModelId: pinnedModelId,
      clearPinnedModelId: policy != ComposerRoutingPolicy.pin,
      latestTrace: TurnScheduleTraceProvenance(
        initialTier: policy == ComposerRoutingPolicy.pin
            ? (pinnedTier ?? 'small')
            : 'tiny',
        initialModelId: pinnedModelId ?? '',
        finalTier: pinnedTier ??
            (policy == ComposerRoutingPolicy.forceCloudWithPreAgent
                ? 'small_cloud'
                : 'small'),
        finalModelId: pinnedModelId ?? '',
        summaryBadge: badge,
      ),
    );
    _onPersist?.call(state);
  }

  /// Evaluates `schedule_turn_with_pre_agent` via the Rust FFI / backend service pre-agent routing hook (`L168.A.1`).
  Future<TurnScheduleTraceProvenance> scheduleTurnWithPreAgent({
    required String userRequest,
    int? estimatedPromptTokens,
  }) async {
    final String? cloudPolicyWire = state.policy == ComposerRoutingPolicy.pin
        ? null
        : state.policy.wireSlug;
    final String? pinModelId =
        state.policy == ComposerRoutingPolicy.pin ? state.pinnedModelId : null;
    final String? pinTier =
        state.policy == ComposerRoutingPolicy.pin ? state.pinnedTier : null;
    if (estimatedPromptTokens == null &&
        kIsWeb &&
        !ComposerTokenCounter.isBridgeReady) {
      await RustMarkdownBridge.ensureWebBridgeLoaded();
    }
    final int resolvedTokens =
        estimatedPromptTokens ?? ComposerTokenCounter.countTokens(userRequest);

    final PreAgentTurnScheduleHook? hook =
        _scheduleHook ?? debugOverridePreAgentScheduleHook;
    if (hook != null) {
      final TurnScheduleTraceProvenance trace = await hook(
        userRequest: userRequest,
        cloudPolicy: cloudPolicyWire,
        pinModelId: pinModelId,
        pinTier: pinTier,
        estimatedPromptTokens: resolvedTokens,
      );
      state = state.copyWith(latestTrace: trace);
      return trace;
    }

    TurnRoutingDirective directive;
    if (isRealRustLibBridgeReady) {
      directive = await parseTurnRoutingDirective(
        cloudPolicy: cloudPolicyWire,
        pinModelId: pinModelId,
        pinTier: pinTier,
      );
    } else {
      directive = _resolveRoutingDirectiveFromRustFfi(
        cloudPolicy: cloudPolicyWire,
        pinModelId: pinModelId,
        pinTier: pinTier,
      );
    }
    final Map<String, String?> liveRoster =
        _readTierRoster?.call() ?? const <String, String?>{};
    final TurnScheduleTraceProvenance trace = _traceFromDirective(
      directive: directive,
      promptTokens: resolvedTokens,
      hasAttachments: false,
      tierRoster: liveRoster,
    );
    state = state.copyWith(latestTrace: trace);
    return trace;
  }

  /// Resolves the effective model ID and human-readable routing reason for a turn via Rust FFI directive parsing & BPE token count (`L168.A.1`).
  ({String modelId, String reason}) resolveTurnBinding({
    required String prompt,
    required bool hasAttachments,
    required String? explicitOverride,
    required String defaultModelId,
    Map<String, String?> tierRoster = const <String, String?>{},
  }) {
    final String? effectivePinModel =
        (explicitOverride != null && explicitOverride.isNotEmpty)
            ? explicitOverride
            : (state.policy == ComposerRoutingPolicy.pin
                ? state.pinnedModelId
                : null);
    final String? effectivePinTier =
        (effectivePinModel == null && state.policy == ComposerRoutingPolicy.pin)
            ? (state.pinnedTier ?? 'small')
            : null;
    final String? cloudPolicyWire =
        (effectivePinModel == null && effectivePinTier == null)
            ? state.policy.wireSlug
            : null;

    final TurnRoutingDirective directive = _resolveRoutingDirectiveFromRustFfi(
      cloudPolicy: cloudPolicyWire,
      pinModelId: effectivePinModel,
      pinTier: effectivePinTier,
    );
    final int bpeTokens = ComposerTokenCounter.countTokens(prompt);
    final Map<String, String?> effectiveRoster = tierRoster.isNotEmpty
        ? tierRoster
        : (_readTierRoster?.call() ?? const <String, String?>{});
    final TurnScheduleTraceProvenance trace = _traceFromDirective(
      directive: directive,
      promptTokens: bpeTokens,
      hasAttachments: hasAttachments,
      tierRoster: effectiveRoster,
      defaultModelId: defaultModelId,
    );
    final String reason = switch (directive) {
      TurnRoutingPinModel() || TurnRoutingPinTier() => 'Pinned',
      TurnRoutingSmartSchedule(:final cloudPolicy) => switch (cloudPolicy) {
          TurnCloudPolicy.forceCloudWithPreAgent =>
            trace.answeredDirectlyByPreAgent
                ? 'Auto · Fast'
                : (trace.finalTier == 'large_cloud'
                    ? 'Auto · Cloud Deep'
                    : 'Auto · Cloud'),
          TurnCloudPolicy.disableCloud => trace.answeredDirectlyByPreAgent
              ? 'Auto · Local Fast'
              : (trace.finalTier == 'large'
                  ? 'Auto · Local Deep'
                  : 'Auto · Local'),
          TurnCloudPolicy.auto => trace.answeredDirectlyByPreAgent
              ? 'Auto · Fast'
              : (trace.finalTier == 'large_cloud'
                  ? 'Auto · Cloud Deep'
                  : (trace.finalTier == 'small_cloud'
                      ? 'Auto · Cloud'
                      : (trace.finalTier == 'large' ? 'Auto · Deep' : 'Auto'))),
        },
      _ => 'Auto',
    };
    state = state.copyWith(latestTrace: trace);
    return (modelId: trace.finalModelId, reason: reason);
  }
}

final composerRoutingOverrideProvider = StateNotifierProvider<
    ComposerRoutingOverrideNotifier, ComposerRoutingOverrideState>(
  (ref) => ComposerRoutingOverrideNotifier(
    readTierRoster: () {
      final roster = ref.read(unifiedTierCatalogueProvider).activeTierRoster;
      return <String, String?>{
        for (final MapEntry<ModelTierSlotOption, String?> e in roster.entries)
          e.key.slug: e.value,
      };
    },
    onPersist: (ComposerRoutingOverrideState routingState) {
      unawaited(() async {
        try {
          final backend = ref.read(backendServiceProvider);
          final String patchJson = jsonEncode(<String, Object?>{
            'routingOverride': routingState.toJson(),
          });
          await ChatSessionLifecycleHelpers.patchSessionState(
            backend,
            (SessionState? existing) => SessionState(
              activeConversationId: existing?.activeConversationId,
              scrollAnchor: existing?.scrollAnchor,
              composerDraft: existing?.composerDraft ?? '',
              backlog: existing?.backlog ?? const <String>[],
              modelOverride: existing?.modelOverride,
              sessionModeOverride: existing?.sessionModeOverride,
              workbenchLayout: DesktopLayoutState.mergeLayoutJsonWithExisting(
                patchJson,
                existing?.workbenchLayout,
              ),
              inFlight: existing?.inFlight,
            ),
          );
        } on Object catch (err) {
          debugPrint('[ComposerRoutingOverride] persistence skipped: $err');
        }
      }());
    },
  ),
);
