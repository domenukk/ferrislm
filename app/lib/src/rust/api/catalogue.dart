// ignore_for_file: invalid_use_of_internal_member, unused_import, unnecessary_import, non_constant_identifier_names

import 'dart:convert';

import 'package:flutter/foundation.dart' show debugPrint;
import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated.dart';

import '../../core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) '../../core/services/frb_chat_event_ffi_io.dart';
import '../frb_generated.dart';

/// Canonical model tier slots (`crates/flm-common/src/tiers.rs`, `L116.D.1`, `L139.F.1`).
enum ModelTierSlot {
  tiny('tiny'),
  small('small'),
  large('large'),
  smallCloud('small_cloud'),
  largeCloud('large_cloud');

  final String wireKey;

  const ModelTierSlot(this.wireKey);

  static ModelTierSlot parse(String raw) {
    return switch (raw.trim().toLowerCase()) {
      'tiny' => ModelTierSlot.tiny,
      'small' => ModelTierSlot.small,
      'large' => ModelTierSlot.large,
      'small_cloud' ||
      'small-cloud' ||
      'smallcloud' =>
        ModelTierSlot.smallCloud,
      'large_cloud' ||
      'large-cloud' ||
      'largecloud' =>
        ModelTierSlot.largeCloud,
      _ => throw FormatException(
          'Unknown model tier slot "$raw"; expected tiny, small, large, small_cloud, or large_cloud.',
        ),
    };
  }
}

/// Cloud escalation policy for Smart Tier Scheduling (`crates/flm-ffi/src/api/catalogue.rs:349`, `L116.D.1`, `L139.F.1`).
enum TurnCloudPolicy {
  auto('auto'),
  disableCloud('disable_cloud'),
  forceCloudWithPreAgent('force_cloud_with_pre_agent');

  final String wireKey;

  const TurnCloudPolicy(this.wireKey);

  static TurnCloudPolicy parse(String? raw) {
    if (raw == null || raw.trim().isEmpty || raw.trim() == 'auto') {
      return TurnCloudPolicy.auto;
    }
    return switch (raw.trim().toLowerCase()) {
      'disable_cloud' ||
      'disable-cloud' ||
      'local' ||
      'local_only' =>
        TurnCloudPolicy.disableCloud,
      'force_cloud_with_pre_agent' ||
      'force-cloud-with-pre-agent' ||
      'force_cloud' ||
      'force-cloud' =>
        TurnCloudPolicy.forceCloudWithPreAgent,
      _ => throw FormatException(
          'Unknown cloud policy "$raw"; expected auto, disable_cloud, or force_cloud_with_pre_agent.',
        ),
    };
  }
}

/// Per-turn routing directive (`crates/flm-ffi/src/api/catalogue.rs:327`, `L116.D.1`, `L139.F.1`).
abstract class TurnRoutingDirective {
  const TurnRoutingDirective();

  const factory TurnRoutingDirective.pinModel({
    required String modelId,
  }) = TurnRoutingPinModel;

  const factory TurnRoutingDirective.pinTier({
    required ModelTierSlot tier,
  }) = TurnRoutingPinTier;

  const factory TurnRoutingDirective.smartSchedule({
    required TurnCloudPolicy cloudPolicy,
  }) = TurnRoutingSmartSchedule;

  factory TurnRoutingDirective.fromJson(Map<String, dynamic> json) {
    final String kind = (json['kind'] ?? json['type'] ?? '').toString();
    if (kind == 'pin_model' || json['model_id'] is String) {
      return TurnRoutingDirective.pinModel(
        modelId: (json['model_id'] ?? '').toString(),
      );
    }
    if (kind == 'pin_tier' || json['tier'] is String) {
      return TurnRoutingDirective.pinTier(
        tier: ModelTierSlot.parse((json['tier'] ?? 'small').toString()),
      );
    }
    return TurnRoutingDirective.smartSchedule(
      cloudPolicy: TurnCloudPolicy.parse(json['cloud_policy']?.toString()),
    );
  }
}

extension TurnRoutingDirectiveToJson on TurnRoutingDirective {
  Map<String, Object?> toJson() {
    final self = this;
    if (self is TurnRoutingPinModel) {
      return self.toJson();
    }
    if (self is TurnRoutingPinTier) {
      return self.toJson();
    }
    if (self is TurnRoutingSmartSchedule) {
      return self.toJson();
    }
    return <String, Object?>{};
  }
}

/// Pins a specific model ID for the turn.
final class TurnRoutingPinModel extends TurnRoutingDirective {
  final String modelId;

  const TurnRoutingPinModel({required this.modelId});

  Map<String, Object?> toJson() => <String, Object?>{
        'kind': 'pin_model',
        'model_id': modelId,
      };
}

/// Pins a specific tier slot for the turn.
final class TurnRoutingPinTier extends TurnRoutingDirective {
  final ModelTierSlot tier;

  const TurnRoutingPinTier({required this.tier});

  Map<String, Object?> toJson() => <String, Object?>{
        'kind': 'pin_tier',
        'tier': tier.wireKey,
      };
}

/// Uses smart tier scheduling with the given [cloudPolicy].
final class TurnRoutingSmartSchedule extends TurnRoutingDirective {
  final TurnCloudPolicy cloudPolicy;

  const TurnRoutingSmartSchedule({required this.cloudPolicy});

  Map<String, Object?> toJson() => <String, Object?>{
        'kind': 'smart_schedule',
        'cloud_policy': cloudPolicy.wireKey,
      };
}

/// Enables or disables an on-device OS system model (`os/apple-foundation-models`,
/// `os/android-gemini-nano`, `os/web-prompt-api`) in the unified model catalogue
/// (`crates/flm-ffi/src/api/catalogue.rs:301`, `L139.F.1`, `L168.A.2`).
Future<bool> setOsSystemModelEnabled({
  required String id,
  required bool enabled,
}) async {
  if (!RustLib.instance.initialized) {
    throw StateError(
      'RustLib is not initialized for setOsSystemModelEnabled($id)',
    );
  }
  final String trimmedId = id.trim();
  if (trimmedId.isEmpty) {
    throw ArgumentError.value(id, 'id', 'OS system model id cannot be empty');
  }
  try {
    return await RustLib.instance.api.crateApiCatalogueSetOsSystemModelEnabled(
      id: trimmedId,
      enabled: enabled,
    );
  } on Object catch (err) {
    debugPrint(
      '[FlmCatalogue] setOsSystemModelEnabled($trimmedId) FRB fallback to C-FFI: $err',
    );
  }
  final String payload = jsonEncode(<String, Object?>{
    'op': 'set_os_system_model_enabled',
    'id': trimmedId,
    'enabled': enabled,
  });
  final String rawJson =
      DynamicLibraryChatRuntimeService.instance.dispatchCatalogueRpc(payload);
  if (rawJson.trim().isNotEmpty) {
    final Object? decoded = jsonDecode(rawJson);
    if (decoded is bool) return decoded;
    if (decoded is Map<String, dynamic> && decoded['enabled'] is bool) {
      return decoded['enabled'] as bool;
    }
  }
  return enabled;
}

/// Synchronously queries the Rust SSOT (`flm-config` / `flm-ffi`) for the resolved
/// context window of [modelId] when the native FFI bridge is bound, or returns `null`
/// when running in pure-Dart unit/widget test mode without a native dylib.
int? resolveModelContextWindowSync(String modelId) {
  final String trimmed = modelId.trim();
  if (trimmed.isEmpty) {
    return null;
  }
  if (!RustLib.instance.initialized) {
    return null;
  }
  try {
    if (!DynamicLibraryChatRuntimeService.instance.hasBoundKeyActionSymbols) {
      return null;
    }
    final String payload = jsonEncode(<String, Object?>{
      'op': 'resolve_model_context_window',
      'model_id': trimmed,
    });
    final String rawJson =
        DynamicLibraryChatRuntimeService.instance.dispatchCatalogueRpc(payload);
    if (rawJson.trim().isEmpty) {
      return null;
    }
    final Object? decoded = jsonDecode(rawJson);
    if (decoded is Map<String, dynamic>) {
      final Object? rawCtx = decoded['context_window'];
      if (rawCtx is num && rawCtx > 0) {
        return rawCtx.toInt();
      }
    }
  } on Object catch (err) {
    debugPrint(
      '[FlmCatalogue] resolveModelContextWindowSync($trimmed) fallback: $err',
    );
    return null;
  }
  return null;
}

/// Snake-case FFI alias for [setOsSystemModelEnabled] (`crates/flm-ffi/src/api/catalogue.rs:301`).
Future<bool> set_os_system_model_enabled({
  required String id,
  required bool enabled,
}) =>
    setOsSystemModelEnabled(id: id, enabled: enabled);

/// Probes a remote/cloud endpoint via Rust FFI (`crates/flm-ffi/src/api/catalogue.rs:777`).
Future<ProbedRemoteModelCapabilities> probeRemoteModelEndpoint({
  required String preset,
  required String endpointUrl,
  required String remoteModelId,
  String? apiKey,
  String? customDisplayName,
}) =>
    RustLib.instance.api.crateApiCatalogueProbeRemoteModelEndpoint(
      preset: preset,
      endpointUrl: endpointUrl,
      remoteModelId: remoteModelId,
      apiKey: apiKey,
      customDisplayName: customDisplayName,
    );

/// Registers a remote/cloud model in the unified model list via Rust FFI (`crates/flm-ffi/src/api/catalogue.rs:485`).
Future<String> addRemoteCatalogueModel({
  required RemoteModelRegistrationDto dto,
}) =>
    RustLib.instance.api.crateApiCatalogueAddRemoteCatalogueModel(dto: dto);

/// Removes a remote/cloud model entry from `[[model_tiers.remote_models]]` via Rust FFI (`crates/flm-ffi/src/api/catalogue.rs:543`).
Future<bool> removeRemoteCatalogueModel({
  required String id,
}) =>
    RustLib.instance.api.crateApiCatalogueRemoveRemoteCatalogueModel(id: id);

/// Assigns the single active model for a [ModelTierSlot] via Rust FFI (`crates/flm-ffi/src/api/catalogue.rs:869`).
Future<ActiveTierRoster> setActiveTierModel({
  required String tier,
  String? modelId,
}) =>
    RustLib.instance.api.crateApiCatalogueSetActiveTierModel(
      tier: tier,
      modelId: modelId,
    );

/// Parses a per-turn routing directive from optional CLI/UI override fields
/// (`crates/flm-ffi/src/api/catalogue.rs:327`, `L116.D.1`, `L139.F.1`, `L168.A.2`).
Future<TurnRoutingDirective> parseTurnRoutingDirective({
  String? cloudPolicy,
  String? pinModelId,
  String? pinTier,
}) async {
  if (!RustLib.instance.initialized) {
    throw StateError(
      'RustLib is not initialized for parseTurnRoutingDirective',
    );
  }
  if (pinTier != null && pinTier.trim().isNotEmpty) {
    ModelTierSlot.parse(pinTier);
  }
  TurnCloudPolicy.parse(cloudPolicy);

  if (RustLib.instance.api is! RustLibApiImpl) {
    try {
      final TurnRoutingDirective direct =
          await RustLib.instance.api.crateApiCatalogueParseTurnRoutingDirective(
        cloudPolicy: cloudPolicy,
        pinModelId: pinModelId,
        pinTier: pinTier,
      );
      if (direct is TurnRoutingPinModel ||
          direct is TurnRoutingPinTier ||
          direct is TurnRoutingSmartSchedule) {
        return direct;
      }
    } on Object {
      // Fall through to C-FFI catalogue dispatch.
    }
  }

  final String payload = jsonEncode(<String, Object?>{
    'op': 'parse_turn_routing_directive',
    'cloud_policy': cloudPolicy,
    'pin_model_id': pinModelId,
    'pin_tier': pinTier,
  });
  final String rawJson =
      DynamicLibraryChatRuntimeService.instance.dispatchCatalogueRpc(payload);
  final Object? decoded = jsonDecode(rawJson);
  if (decoded is Map<String, dynamic> &&
      (decoded.containsKey('kind') ||
          decoded.containsKey('model_id') ||
          decoded.containsKey('tier') ||
          decoded.containsKey('cloud_policy'))) {
    return TurnRoutingDirective.fromJson(decoded);
  }
  throw StateError(
      'Unexpected parseTurnRoutingDirective FFI payload: $rawJson');
}

/// Snake-case FFI alias for [parseTurnRoutingDirective] (`crates/flm-ffi/src/api/catalogue.rs:327`).
Future<TurnRoutingDirective> parse_turn_routing_directive({
  String? cloudPolicy,
  String? pinModelId,
  String? pinTier,
}) =>
    parseTurnRoutingDirective(
      cloudPolicy: cloudPolicy,
      pinModelId: pinModelId,
      pinTier: pinTier,
    );

abstract class ActiveTierRoster implements RustOpaqueInterface {}

abstract class ProbedRemoteModelCapabilities implements RustOpaqueInterface {}

abstract class TurnScheduleTrace implements RustOpaqueInterface {}

enum ModelFitVerdict {
  fit,
  tight,
  oom,
}

class ModelFitnessCandidateDto {
  final String modelId;
  final BigInt weightBytes;
  final BigInt? numHiddenLayers;

  const ModelFitnessCandidateDto({
    required this.modelId,
    required this.weightBytes,
    this.numHiddenLayers,
  });

  @override
  int get hashCode =>
      modelId.hashCode ^ weightBytes.hashCode ^ numHiddenLayers.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ModelFitnessCandidateDto &&
          runtimeType == other.runtimeType &&
          modelId == other.modelId &&
          weightBytes == other.weightBytes &&
          numHiddenLayers == other.numHiddenLayers;
}

class ModelFitnessDto {
  final String modelId;
  final ModelFitVerdict verdict;
  final String badgeLabel;
  final BigInt plannedContextLen;
  final BigInt plannedPrefillChunk;
  final BigInt residentWeightBytes;
  final BigInt kvCacheBytes;
  final BigInt totalPlannedBytes;
  final BigInt availableBudgetBytes;
  final BigInt shortfallBytes;
  final int recommendationRank;

  const ModelFitnessDto({
    required this.modelId,
    required this.verdict,
    required this.badgeLabel,
    required this.plannedContextLen,
    required this.plannedPrefillChunk,
    required this.residentWeightBytes,
    required this.kvCacheBytes,
    required this.totalPlannedBytes,
    required this.availableBudgetBytes,
    required this.shortfallBytes,
    required this.recommendationRank,
  });

  @override
  int get hashCode =>
      modelId.hashCode ^
      verdict.hashCode ^
      badgeLabel.hashCode ^
      plannedContextLen.hashCode ^
      plannedPrefillChunk.hashCode ^
      residentWeightBytes.hashCode ^
      kvCacheBytes.hashCode ^
      totalPlannedBytes.hashCode ^
      availableBudgetBytes.hashCode ^
      shortfallBytes.hashCode ^
      recommendationRank.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ModelFitnessDto &&
          runtimeType == other.runtimeType &&
          modelId == other.modelId &&
          verdict == other.verdict &&
          badgeLabel == other.badgeLabel &&
          plannedContextLen == other.plannedContextLen &&
          plannedPrefillChunk == other.plannedPrefillChunk &&
          residentWeightBytes == other.residentWeightBytes &&
          kvCacheBytes == other.kvCacheBytes &&
          totalPlannedBytes == other.totalPlannedBytes &&
          availableBudgetBytes == other.availableBudgetBytes &&
          shortfallBytes == other.shortfallBytes &&
          recommendationRank == other.recommendationRank;
}

class RemoteModelRegistrationDto {
  final String preset;
  final String endpointUrl;
  final String remoteModelId;
  final String? displayName;
  final String? apiKey;
  final int? contextWindow;
  final bool? supportsVision;
  final bool? supportsAudio;
  final bool? supportsVideo;
  final bool? supportsTools;
  final bool? supportsThinking;
  final String? assignActiveTier;
  final List<String> useCaseTags;

  const RemoteModelRegistrationDto({
    required this.preset,
    required this.endpointUrl,
    required this.remoteModelId,
    this.displayName,
    this.apiKey,
    this.contextWindow,
    this.supportsVision,
    this.supportsAudio,
    this.supportsVideo,
    this.supportsTools,
    this.supportsThinking,
    this.assignActiveTier,
    required this.useCaseTags,
  });

  @override
  int get hashCode =>
      preset.hashCode ^
      endpointUrl.hashCode ^
      remoteModelId.hashCode ^
      displayName.hashCode ^
      apiKey.hashCode ^
      contextWindow.hashCode ^
      supportsVision.hashCode ^
      supportsAudio.hashCode ^
      supportsVideo.hashCode ^
      supportsTools.hashCode ^
      supportsThinking.hashCode ^
      assignActiveTier.hashCode ^
      useCaseTags.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is RemoteModelRegistrationDto &&
          runtimeType == other.runtimeType &&
          preset == other.preset &&
          endpointUrl == other.endpointUrl &&
          remoteModelId == other.remoteModelId &&
          displayName == other.displayName &&
          apiKey == other.apiKey &&
          contextWindow == other.contextWindow &&
          supportsVision == other.supportsVision &&
          supportsAudio == other.supportsAudio &&
          supportsVideo == other.supportsVideo &&
          supportsTools == other.supportsTools &&
          supportsThinking == other.supportsThinking &&
          assignActiveTier == other.assignActiveTier &&
          useCaseTags == other.useCaseTags;
}

class HubSearchQueryDto {
  final String? search;
  final String sort;
  final String modality;
  final String sizeBucket;
  final BigInt limit;
  final BigInt deviceBudgetMb;

  const HubSearchQueryDto({
    this.search,
    required this.sort,
    required this.modality,
    required this.sizeBucket,
    required this.limit,
    required this.deviceBudgetMb,
  });

  @override
  int get hashCode =>
      search.hashCode ^
      sort.hashCode ^
      modality.hashCode ^
      sizeBucket.hashCode ^
      limit.hashCode ^
      deviceBudgetMb.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is HubSearchQueryDto &&
          runtimeType == other.runtimeType &&
          search == other.search &&
          sort == other.sort &&
          modality == other.modality &&
          sizeBucket == other.sizeBucket &&
          limit == other.limit &&
          deviceBudgetMb == other.deviceBudgetMb;
}
