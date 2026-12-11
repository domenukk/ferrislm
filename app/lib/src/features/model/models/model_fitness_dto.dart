import 'dart:convert';
import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/markdown/rust_markdown_bridge.dart';
import '../../../core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) '../../../core/services/frb_chat_event_ffi_io.dart';
import '../../../rust/api/keybindings.dart';
import '../../../rust/frb_generated.dart';

/// Canonical fit badge labels and budget constants matching `crates/flm-ffi/src/api/catalogue.rs` (`L150.D.2`).
const String fitBadgeComfortable = 'Fits comfortably';
const String fitBadgeTight = 'Tight fit';
const String fitBadgeExceedsRam = 'Exceeds RAM';
const int defaultFitnessRamBudgetBytes = 8 * 1024 * 1024 * 1024;
const int comfortableFitUtilizationNumerator = 3;
const int comfortableFitUtilizationDenominator = 5;
const int frontierModelWeightFloorBytes = 15 * 1024 * 1024 * 1024;
const int classSStreamedMoeResidentWeightBytes = 3100000000;

/// Hardware memory fit verdict derived from Rust `evaluate_model_fitness` (`crates/flm-ffi/src/api/catalogue.rs`, `L150.D.2`).
enum ModelFitVerdict {
  fit('fit', fitBadgeComfortable, 0),
  tight('tight', fitBadgeTight, 1),
  oom('oom', fitBadgeExceedsRam, 2);

  final String wireKey;
  final String badgeLabel;
  final int severityOrder;
  const ModelFitVerdict(this.wireKey, this.badgeLabel, this.severityOrder);

  static ModelFitVerdict fromWire(String raw) {
    return switch (raw.trim().toLowerCase()) {
      'fit' || 'fits' || 'fits comfortably' => ModelFitVerdict.fit,
      'tight' || 'fits_reduced' || 'tight fit' => ModelFitVerdict.tight,
      _ => ModelFitVerdict.oom,
    };
  }
}

/// Input descriptor for evaluating a candidate model's hardware fitness (`L150.D.2`).
class ModelFitnessCandidateDto {
  final String modelId;
  final int weightBytes;
  final int? numHiddenLayers;

  const ModelFitnessCandidateDto({
    required this.modelId,
    required this.weightBytes,
    this.numHiddenLayers,
  });

  Map<String, Object?> toJson() => <String, Object?>{
        'model_id': modelId.trim(),
        'weight_bytes': math.max(0, weightBytes),
        'num_hidden_layers': numHiddenLayers != null && numHiddenLayers! > 0
            ? numHiddenLayers
            : null,
      };
}

/// Hardware fitness evaluation DTO matching `crates/flm-ffi/src/api/catalogue.rs::ModelFitnessDto` (`L150.D.2`).
class ModelFitnessDto {
  final String modelId;
  final ModelFitVerdict verdict;
  final String badgeLabel;
  final int plannedContextLen;
  final int plannedPrefillChunk;
  final int residentWeightBytes;
  final int kvCacheBytes;
  final int totalPlannedBytes;
  final int availableBudgetBytes;
  final int shortfallBytes;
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
    this.recommendationRank = 0,
  });

  ModelFitnessDto copyWith({int? recommendationRank}) => ModelFitnessDto(
        modelId: modelId,
        verdict: verdict,
        badgeLabel: badgeLabel,
        plannedContextLen: plannedContextLen,
        plannedPrefillChunk: plannedPrefillChunk,
        residentWeightBytes: residentWeightBytes,
        kvCacheBytes: kvCacheBytes,
        totalPlannedBytes: totalPlannedBytes,
        availableBudgetBytes: availableBudgetBytes,
        shortfallBytes: shortfallBytes,
        recommendationRank: recommendationRank ?? this.recommendationRank,
      );

  Map<String, Object?> toJson() => <String, Object?>{
        'model_id': modelId,
        'verdict': verdict.wireKey,
        'badge_label': badgeLabel,
        'planned_context_len': plannedContextLen,
        'planned_prefill_chunk': plannedPrefillChunk,
        'resident_weight_bytes': residentWeightBytes,
        'kv_cache_bytes': kvCacheBytes,
        'total_planned_bytes': totalPlannedBytes,
        'available_budget_bytes': availableBudgetBytes,
        'shortfall_bytes': shortfallBytes,
        'recommendation_rank': recommendationRank,
      };

  /// Deserializes a [ModelFitnessDto] from a Rust `evaluate_model_fitness` JSON string (`L168.A.1`).
  factory ModelFitnessDto.fromRustJson(String rawJson) {
    final Object? decoded = jsonDecode(rawJson);
    if (decoded is Map<String, dynamic>) {
      return ModelFitnessDto.fromJson(decoded);
    }
    throw FormatException(
      'Expected JSON object for ModelFitnessDto, got: $rawJson',
    );
  }

  factory ModelFitnessDto.fromJson(Map<String, dynamic> json) {
    final ModelFitVerdict resolved = ModelFitVerdict.fromWire(
      (json['verdict'] ?? json['badge_label'] ?? 'oom').toString(),
    );
    return ModelFitnessDto(
      modelId: (json['model_id'] ?? '').toString(),
      verdict: resolved,
      badgeLabel: (json['badge_label'] ?? resolved.badgeLabel).toString(),
      plannedContextLen: (json['planned_context_len'] as num?)?.toInt() ?? 4096,
      plannedPrefillChunk:
          (json['planned_prefill_chunk'] as num?)?.toInt() ?? 2048,
      residentWeightBytes:
          (json['resident_weight_bytes'] as num?)?.toInt() ?? 0,
      kvCacheBytes: (json['kv_cache_bytes'] as num?)?.toInt() ?? 0,
      totalPlannedBytes: (json['total_planned_bytes'] as num?)?.toInt() ?? 0,
      availableBudgetBytes:
          (json['available_budget_bytes'] as num?)?.toInt() ?? 0,
      shortfallBytes: (json['shortfall_bytes'] as num?)?.toInt() ?? 0,
      recommendationRank: (json['recommendation_rank'] as num?)?.toInt() ?? 0,
    );
  }
}

/// Signature for evaluating model hardware fitness (`L150.D.2`).
typedef ModelFitnessEvaluator = ModelFitnessDto Function({
  required String modelId,
  required int weightBytes,
  int? numHiddenLayers,
  required int availableRamBytes,
});

/// Optional override hook for testing synchronous Rust catalogue fitness RPCs (`L168.A.1`).
@visibleForTesting
String Function(Map<String, Object?> request)? debugOverrideCatalogueRpcJson;

/// Optional override hook for testing [evaluateModelFitness] (`L168.A.1`).
@visibleForTesting
ModelFitnessEvaluator? debugOverrideModelFitnessEvaluator;

/// Returns `true` when synchronous Rust catalogue fitness RPC dispatch is currently available.
bool get isCatalogueFitnessBridgeReady =>
    debugOverrideModelFitnessEvaluator != null ||
    debugOverrideCatalogueRpcJson != null ||
    DynamicLibraryChatRuntimeService.instance.hasBoundKeyActionSymbols ||
    RustMarkdownBridge.hasTerminalRpcBridge;

String _dispatchCatalogueRpcJson(Map<String, Object?> request) {
  final String Function(Map<String, Object?>)? overrideFn =
      debugOverrideCatalogueRpcJson;
  if (overrideFn != null) {
    return overrideFn(request);
  }
  final String payload = jsonEncode(request);
  if (DynamicLibraryChatRuntimeService.instance.hasBoundKeyActionSymbols) {
    return DynamicLibraryChatRuntimeService.instance.dispatchKeyAction(
      '__catalogue__:$payload',
    );
  }
  final Map<String, dynamic>? workerResp =
      RustMarkdownBridge.tryDispatchTerminalRpc(request);
  if (workerResp != null) {
    return jsonEncode(workerResp);
  }
  throw StateError(
    'Rust FFI / Web Worker bridge is not loaded for catalogue fitness RPC (${request["op"]}).',
  );
}

/// Evaluates hardware memory fitness via Rust `evaluate_model_fitness` and returns the raw JSON payload (`L168.A.1`).
String evaluateModelFitnessJson({
  required String modelId,
  required int weightBytes,
  int? numHiddenLayers,
  required int availableRamBytes,
}) {
  return _dispatchCatalogueRpcJson(<String, Object?>{
    'op': 'evaluate_model_fitness',
    'model_id': modelId.trim(),
    'weight_bytes': math.max(0, weightBytes),
    'num_hidden_layers':
        numHiddenLayers != null && numHiddenLayers > 0 ? numHiddenLayers : null,
    'available_ram_bytes': math.max(0, availableRamBytes),
  });
}

/// Evaluates hardware memory fitness for a candidate model via Rust FFI `evaluate_model_fitness` (`L150.D.2`, `L168.A.1`).
ModelFitnessDto evaluateModelFitness({
  required String modelId,
  required int weightBytes,
  int? numHiddenLayers,
  required int availableRamBytes,
}) {
  final ModelFitnessEvaluator? overrideEval =
      debugOverrideModelFitnessEvaluator;
  if (overrideEval != null) {
    return overrideEval(
      modelId: modelId,
      weightBytes: weightBytes,
      numHiddenLayers: numHiddenLayers,
      availableRamBytes: availableRamBytes,
    );
  }
  final String rawJson = evaluateModelFitnessJson(
    modelId: modelId,
    weightBytes: weightBytes,
    numHiddenLayers: numHiddenLayers,
    availableRamBytes: availableRamBytes,
  );
  return ModelFitnessDto.fromRustJson(rawJson);
}

/// Queries Rust FFI `evaluate_model_fitness` when `RustLib` is initialized, falling back to [evaluator].
Future<ModelFitnessDto> evaluateModelFitnessFfi({
  required String modelId,
  required int weightBytes,
  int? numHiddenLayers,
  required int availableRamBytes,
  ModelFitnessEvaluator evaluator = evaluateModelFitness,
}) async {
  if (isRealRustLibBridgeReady) {
    final String payload = jsonEncode(<String, Object?>{
      'op': 'evaluate_model_fitness',
      'model_id': modelId.trim(),
      'weight_bytes': math.max(0, weightBytes),
      'num_hidden_layers': numHiddenLayers != null && numHiddenLayers > 0
          ? numHiddenLayers
          : null,
      'available_ram_bytes': math.max(0, availableRamBytes),
    });
    try {
      final String rawJson =
          await dispatchKeyAction(actionId: '__catalogue__:$payload');
      if (rawJson.trim().isNotEmpty) {
        return ModelFitnessDto.fromRustJson(rawJson);
      }
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[evaluateModelFitnessFfi] FFI dispatch fallback for $modelId: $err\n$stackTrace',
      );
    }
  }
  return evaluator(
    modelId: modelId,
    weightBytes: weightBytes,
    numHiddenLayers: numHiddenLayers,
    availableRamBytes: availableRamBytes,
  );
}

/// Evaluates and ranks candidate models for [availableRamBytes] via Rust `recommend_models_for_ram_bytes` (`L150.D.2`, `L168.A.1`).
List<ModelFitnessDto> recommendModelsForRamBytes({
  required List<ModelFitnessCandidateDto> candidates,
  required int availableRamBytes,
  ModelFitnessEvaluator evaluator = evaluateModelFitness,
}) {
  if (candidates.isEmpty) {
    return const <ModelFitnessDto>[];
  }
  if (identical(evaluator, evaluateModelFitness) &&
      debugOverrideModelFitnessEvaluator == null) {
    final String rawJson = _dispatchCatalogueRpcJson(<String, Object?>{
      'op': 'recommend_models_for_ram_bytes',
      'candidates': <Map<String, Object?>>[
        for (final ModelFitnessCandidateDto cand in candidates) cand.toJson(),
      ],
      'available_ram_bytes': math.max(0, availableRamBytes),
    });
    final Object? decoded = jsonDecode(rawJson);
    final List<dynamic>? rawList = switch (decoded) {
      final List<dynamic> list => list,
      final Map<String, dynamic> map when map['models'] is List<dynamic> =>
        map['models'] as List<dynamic>,
      _ => null,
    };
    if (rawList != null) {
      return rawList
          .whereType<Map<String, dynamic>>()
          .map(ModelFitnessDto.fromJson)
          .toList(growable: false);
    }
  }

  final List<({ModelFitnessDto dto, int index})> evaluated =
      <({ModelFitnessDto dto, int index})>[
    for (int i = 0; i < candidates.length; i++)
      (
        dto: evaluator(
          modelId: candidates[i].modelId,
          weightBytes: candidates[i].weightBytes,
          numHiddenLayers: candidates[i].numHiddenLayers,
          availableRamBytes: availableRamBytes,
        ),
        index: i,
      ),
  ];

  evaluated.sort((a, b) {
    final int verdictCmp =
        a.dto.verdict.severityOrder.compareTo(b.dto.verdict.severityOrder);
    if (verdictCmp != 0) return verdictCmp;
    if (a.dto.verdict == ModelFitVerdict.fit) {
      final int plannedCmp =
          b.dto.totalPlannedBytes.compareTo(a.dto.totalPlannedBytes);
      if (plannedCmp != 0) return plannedCmp;
    } else {
      final int plannedCmp =
          a.dto.totalPlannedBytes.compareTo(b.dto.totalPlannedBytes);
      if (plannedCmp != 0) return plannedCmp;
    }
    return a.index.compareTo(b.index);
  });

  return <ModelFitnessDto>[
    for (int idx = 0; idx < evaluated.length; idx++)
      evaluated[idx].dto.copyWith(recommendationRank: idx),
  ];
}

/// Provider supplying the [ModelFitnessEvaluator] for hardware fitness badges and recommendations (`L150.D.2`).
final Provider<ModelFitnessEvaluator> modelFitnessEvaluatorProvider =
    Provider<ModelFitnessEvaluator>((Ref ref) => evaluateModelFitness);
