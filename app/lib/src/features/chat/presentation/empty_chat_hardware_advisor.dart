import 'dart:async';

import 'package:flutter/foundation.dart' show debugPrint;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) '../../../core/services/frb_chat_event_ffi_io.dart'
    as ffi_bridge;
import '../../../core/services/known_hub_aliases_generated.dart';
import '../../../core/utils/platform_utils.dart';
import '../../../rust/api/dto.dart' show ModelInstallState;
import '../../../rust/api/mirror/models.dart' show ModelStatus;
import '../../model/models/model_item.dart';
import '../../model/providers/model_manager_provider.dart';

class _AsyncHardwareProbeNotifier
    extends StateNotifier<ffi_bridge.HardwareProbeResult?> {
  _AsyncHardwareProbeNotifier() : super(null) {
    if (!PlatformUtils.isTestEnvironment) {
      unawaited(_hydrate());
    }
  }

  Future<void> _hydrate() async {
    final ffi_bridge.HardwareProbeResult? probed =
        await Future<ffi_bridge.HardwareProbeResult?>(
      ffi_bridge.FrbChatEventFfi.probeHardware,
    );
    if (mounted) {
      state = probed;
    }
  }
}

final StateNotifierProvider<_AsyncHardwareProbeNotifier,
        ffi_bridge.HardwareProbeResult?> _asyncHardwareProbeProvider =
    StateNotifierProvider<_AsyncHardwareProbeNotifier,
        ffi_bridge.HardwareProbeResult?>(
  (Ref _) => _AsyncHardwareProbeNotifier(),
);

/// Provider supplying the optional [ffi_bridge.HardwareProbeResult] for hardware-aware model selection.
///
/// In widget tests where [PlatformUtils.isTestEnvironment] is true and no override is supplied,
/// returns `null` so default recommended model resolution stays deterministic across host machines.
final Provider<ffi_bridge.HardwareProbeResult?> hardwareProbeProvider =
    Provider<ffi_bridge.HardwareProbeResult?>((Ref ref) {
  return ref.watch(_asyncHardwareProbeProvider);
});

/// Hardware-aware model fitness evaluator and recommendation advisor (`L150.D.2`).
abstract final class EmptyChatHardwareAdvisor {
  /// Bytes per Mebibyte constant for RAM conversions.
  static const int bytesPerMib = 1024 * 1024;

  /// Canonical recommended fast 4B model ID surfaced for everyday general chat (`KNOWN_HUB_ALIASES`).
  static const String recommendedModelId = 'qwen3.5-4b';

  /// Canonical recommended model title surfaced on startup.
  static const String recommendedModelLabel = 'qwen3.5-4b (Recommended)';

  /// Resolves the effective device RAM budget in bytes from [availableMemoryBytes],
  /// [probe], or [modelState.evaluatedRamBudgetBytes] (`L150.D.2`).
  static int resolveEffectiveRamBytes(
    ModelManagerState modelState, {
    ffi_bridge.HardwareProbeResult? probe,
    int? availableMemoryBytes,
  }) {
    if (availableMemoryBytes != null && availableMemoryBytes > 0) {
      return availableMemoryBytes;
    }
    if (probe != null) {
      final bool isUnified =
          probe.hardwareTier.toLowerCase().contains('unified') ||
              probe.availableVramMib == 0;
      if (!isUnified && probe.availableVramMib > 0) {
        final int hostRamMib = probe.availableRamMib > 0
            ? probe.availableRamMib
            : probe.totalRamMib;
        final int effectiveMib = hostRamMib > probe.availableVramMib
            ? hostRamMib
            : probe.availableVramMib;
        return effectiveMib * bytesPerMib;
      }
      final int ramMib = probe.availableRamMib > 0
          ? probe.availableRamMib
          : (probe.totalRamMib > 0
              ? probe.totalRamMib
              : probe.availableVramMib);
      if (ramMib > 0) {
        return ramMib * bytesPerMib;
      }
    }
    return modelState.evaluatedRamBudgetBytes > 0
        ? modelState.evaluatedRamBudgetBytes
        : defaultFitnessRamBudgetBytes;
  }

  /// Evaluates and ranks candidate models in [modelState] using Rust's
  /// `evaluate_model_fitness` / `recommend_models_for_ram_bytes` SSOT (`L150.D.2`).
  static List<ModelFitnessDto> evaluateCatalogueFitness(
    ModelManagerState modelState, {
    ffi_bridge.HardwareProbeResult? probe,
    int? availableMemoryBytes,
    ModelFitnessEvaluator evaluator = evaluateModelFitness,
  }) {
    final int ramBytes = resolveEffectiveRamBytes(
      modelState,
      probe: probe,
      availableMemoryBytes: availableMemoryBytes,
    );
    try {
      if (modelState.models.isEmpty) {
        return <ModelFitnessDto>[
          evaluator(
            modelId: recommendedModelId,
            weightBytes: 0,
            availableRamBytes: ramBytes,
          ),
        ];
      }
      final List<ModelItem> downloadableModels = modelState.models
          .where((ModelItem item) => item.isDownloadable)
          .toList(growable: false);
      if (downloadableModels.isEmpty) {
        return <ModelFitnessDto>[
          evaluator(
            modelId: recommendedModelId,
            weightBytes: 0,
            availableRamBytes: ramBytes,
          ),
        ];
      }
      return recommendModelsForRamBytes(
        candidates: <ModelFitnessCandidateDto>[
          for (final ModelItem item in downloadableModels)
            ModelFitnessCandidateDto(
              modelId: item.id,
              weightBytes: item.sizeBytes,
              numHiddenLayers: item.numHiddenLayers,
            ),
        ],
        availableRamBytes: ramBytes,
        evaluator: evaluator,
      );
    } on StateError catch (err) {
      debugPrint(
        '[EmptyChatHardwareAdvisor] Synchronous fitness bridge deferred to Dedicated Web Worker: $err',
      );
      return const <ModelFitnessDto>[];
    }
  }

  /// Resolves the recommended 1-click setup model directly from `evaluate_model_fitness`
  /// (`ModelFitnessDto` ranking), never blindly selecting `edge0-35b` when smaller
  /// models exist in the catalogue (`L150.D.2`).
  ///
  /// Pass [precomputedFitness] when the caller already computed [evaluateCatalogueFitness]
  /// in the same build pass to avoid duplicate synchronous FFI fitness probes.
  static ModelItem resolveRecommendedModel(
    ModelManagerState modelState, {
    ffi_bridge.HardwareProbeResult? probe,
    int? availableMemoryBytes,
    ModelFitnessEvaluator evaluator = evaluateModelFitness,
    List<ModelFitnessDto>? precomputedFitness,
  }) {
    final List<ModelFitnessDto> ranked = precomputedFitness ??
        evaluateCatalogueFitness(
          modelState,
          probe: probe,
          availableMemoryBytes: availableMemoryBytes,
          evaluator: evaluator,
        );
    ModelItem? firstRankedMatch;
    ModelFitnessDto? firstRankedDto;
    for (final ModelFitnessDto dto in ranked) {
      for (final ModelItem item in modelState.models) {
        if (item.id == dto.modelId) {
          firstRankedMatch = item;
          firstRankedDto = dto;
          break;
        }
      }
      if (firstRankedMatch != null) break;
    }
    // Prefer the canonical 4B general-chat model when the top-ranked Fit choice sits in the
    // same <=4B tier (e.g. a heavier multimodal 2B checkpoint whose vision/audio weights make
    // its file slightly larger than qwen3.5-4b).
    if (firstRankedMatch != null &&
        firstRankedDto != null &&
        firstRankedDto.verdict == ModelFitVerdict.fit &&
        firstRankedMatch.id != recommendedModelId &&
        firstRankedMatch.sizeBytes <= KnownHubAliases.maxBytes4B) {
      final bool canonicalFits = ranked.any(
        (ModelFitnessDto dto) =>
            dto.modelId == recommendedModelId &&
            dto.verdict == ModelFitVerdict.fit,
      );
      if (canonicalFits) {
        for (final ModelItem item in modelState.models) {
          if (item.id == recommendedModelId) {
            return item;
          }
        }
      }
    }
    if (firstRankedMatch != null) {
      return firstRankedMatch;
    }
    for (final ModelItem item in modelState.models) {
      if (item.id == recommendedModelId) {
        return item;
      }
    }
    if (modelState.models.isNotEmpty) {
      return modelState.models.first;
    }
    return const ModelItem(
      id: recommendedModelId,
      name: recommendedModelId,
      description: 'Qwen3.5-4B · 4-bit everyday chat model',
      sizeBytes: 0,
      capabilities: ModelModalityCapabilities(
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsTools: true,
      ),
      status: ModelStatus.failed,
      installState: ModelInstallState.notInstalled,
    );
  }
}
