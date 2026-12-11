import 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_io.dart'
    as ffi_bridge;
import 'package:ferrislm_app/src/features/chat/presentation/empty_chat_hardware_advisor.dart';
import 'package:ferrislm_app/src/features/chat/presentation/empty_chat_onboarding_coordinator.dart';
import 'package:ferrislm_app/src/features/composer/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/presentation/cloud_tier_controls.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_state.dart';
import 'package:ferrislm_app/src/features/settings/presentation/backend_picker.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('EmptyChatHardwareAdvisor', () {
    const emptyState = ModelManagerState(models: <ModelItem>[]);

    test('resolveEffectiveRamBytes prioritizes explicit override', () {
      final ram = EmptyChatHardwareAdvisor.resolveEffectiveRamBytes(
        emptyState,
        availableMemoryBytes: 8 * 1024 * 1024 * 1024,
      );
      expect(ram, equals(8 * 1024 * 1024 * 1024));
    });

    test('resolveEffectiveRamBytes uses probe RAM when available', () {
      const probe = ffi_bridge.HardwareProbeResult(
        gpuOrNpuName: 'Test GPU',
        totalRamMib: 16384,
        availableRamMib: 12288,
        availableVramMib: 4096,
        recommendedModelPreset: 'qwen3.5-4b',
        hardwareTier: 'class_a_fast',
      );
      final ram = EmptyChatHardwareAdvisor.resolveEffectiveRamBytes(
        emptyState,
        probe: probe,
      );
      expect(ram, equals(12288 * 1024 * 1024));
    });

    test('resolveEffectiveRamBytes falls back to total RAM when available is 0',
        () {
      const probe = ffi_bridge.HardwareProbeResult(
        gpuOrNpuName: 'Test GPU',
        totalRamMib: 16384,
        availableRamMib: 0,
        availableVramMib: 4096,
        recommendedModelPreset: 'qwen3.5-4b',
        hardwareTier: 'class_a_fast',
      );
      final ram = EmptyChatHardwareAdvisor.resolveEffectiveRamBytes(
        emptyState,
        probe: probe,
      );
      expect(ram, equals(16384 * 1024 * 1024));
    });

    test('resolveEffectiveRamBytes falls back to default budget', () {
      final ram = EmptyChatHardwareAdvisor.resolveEffectiveRamBytes(emptyState);
      expect(ram, equals(defaultFitnessRamBudgetBytes));
    });

    test('resolveRecommendedModel returns default model when catalog is empty',
        () {
      final model =
          EmptyChatHardwareAdvisor.resolveRecommendedModel(emptyState);
      expect(model.id, equals(EmptyChatHardwareAdvisor.recommendedModelId));
      expect(model.id, equals('qwen3.5-4b'));
    });

    test('evaluateCatalogueFitness evaluates catalog candidates', () {
      const candidate = ModelItem(
        id: 'qwen3.5-4b',
        name: 'Qwen 3.5 4B',
        description: 'Test model',
        sizeBytes: 2500000000,
        capabilities: ModelModalityCapabilities(
          supportsVision: false,
          supportsAudio: false,
          supportsThinking: true,
          supportsTools: true,
        ),
        status: ModelStatus.ready,
        installState: ModelInstallState.ready,
      );
      const stateWithModel = ModelManagerState(models: <ModelItem>[candidate]);
      final fitnessList = EmptyChatHardwareAdvisor.evaluateCatalogueFitness(
        stateWithModel,
        availableMemoryBytes: 8 * 1024 * 1024 * 1024,
      );
      expect(fitnessList, isNotEmpty);
      expect(fitnessList.first.modelId, equals('qwen3.5-4b'));
    });
  });

  group('EmptyChatOnboardingCoordinator', () {
    const testTierState = UnifiedTierCatalogueState(
      activeTierRoster: <ModelTierSlotOption, String?>{},
      cloudCatalogueModels: <String, String>{},
      subagentTierMatrix: <String, ModelTierSlotOption>{},
    );

    test('kZeroModelGuardPrompt constant contract', () {
      expect(kZeroModelGuardPrompt,
          equals('Download or connect a model to start chatting'));
    });

    test('hasReadyInferenceModel returns true when active model exists', () {
      const readyModel = ModelItem(
        id: 'edge0-8b',
        name: 'Edge0-8B',
        description: 'Active model',
        sizeBytes: 4000000000,
        capabilities: ModelModalityCapabilities(
          supportsVision: false,
          supportsAudio: false,
          supportsThinking: true,
          supportsTools: true,
        ),
        status: ModelStatus.ready,
        installState: ModelInstallState.ready,
      );
      final modelState = const ModelManagerState(
        models: <ModelItem>[readyModel],
        activeModelId: 'edge0-8b',
      );
      final hasModel = hasReadyInferenceModel(
        modelState: modelState,
        settings: const SettingsState(),
        tierState: testTierState,
        composer: const ComposerState(),
        routingState: const ComposerRoutingOverrideState(),
      );
      expect(hasModel, isTrue);
    });

    test('hasReadyInferenceModel returns true for remoteServer backend mode',
        () {
      final hasModel = hasReadyInferenceModel(
        modelState: const ModelManagerState(models: <ModelItem>[]),
        settings:
            const SettingsState(backendMode: InferenceBackendMode.remoteServer),
        tierState: testTierState,
        composer: const ComposerState(),
        routingState: const ComposerRoutingOverrideState(),
      );
      expect(hasModel, isTrue);
    });

    test(
        'hasReadyInferenceModel validates cloud override against configured cloud catalogue',
        () {
      const configuredCloudTierState = UnifiedTierCatalogueState(
        activeTierRoster: <ModelTierSlotOption, String?>{},
        cloudCatalogueModels: <String, String>{
          'cloud:google/gemini-2.5-pro': 'Gemini 2.5 Pro',
        },
        subagentTierMatrix: <String, ModelTierSlotOption>{},
      );
      expect(
        hasReadyInferenceModel(
          modelState: const ModelManagerState(models: <ModelItem>[]),
          settings: const SettingsState(),
          tierState: configuredCloudTierState,
          composer: const ComposerState(
              selectedModelOverride: 'cloud:google/gemini-2.5-pro'),
          routingState: const ComposerRoutingOverrideState(),
        ),
        isTrue,
      );
      expect(
        hasReadyInferenceModel(
          modelState: const ModelManagerState(models: <ModelItem>[]),
          settings: const SettingsState(),
          tierState: testTierState,
          composer: const ComposerState(
              selectedModelOverride: 'cloud:google/gemini-2.5-pro'),
          routingState: const ComposerRoutingOverrideState(),
        ),
        isFalse,
      );
    });

    test('hasReadyInferenceModel returns false when zero models are loaded',
        () {
      final hasModel = hasReadyInferenceModel(
        modelState: const ModelManagerState(
          models: <ModelItem>[],
          catalogueState: ModelCatalogueLoadState.loaded,
        ),
        settings: const SettingsState(),
        tierState: testTierState,
        composer: const ComposerState(),
        routingState: const ComposerRoutingOverrideState(),
      );
      expect(hasModel, isFalse);
    });
  });
}
