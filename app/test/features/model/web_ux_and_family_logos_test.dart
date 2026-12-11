import 'package:ferrislm_app/src/core/services/known_hub_aliases_generated.dart';
import 'package:ferrislm_app/src/core/services/webgpu_conversation_summary_cache.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_catalogue_mapper.dart';
import 'package:ferrislm_app/src/features/chat/presentation/empty_chat_hardware_advisor.dart';
import 'package:ferrislm_app/src/features/model/domain/model_detailed_info_data.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/presentation/hub_explorer_panel.dart'
    show HubModelCapabilityBadge;
import 'package:ferrislm_app/src/features/model/presentation/widgets/model_family_logo_svg.dart';
import 'package:ferrislm_app/src/features/model/providers/hf_browser_download_notifier.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/settings/data/browser_config_storage.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('Web UX, family SVG logos, recommendation & fast sidebar cache', () {
    test('ModelFamilyEmblem resolves every major open-weights & cloud family',
        () {
      expect(
        ModelFamilyEmblem.resolve(repoId: 'Qwen/Qwen3-VL-4B-Instruct'),
        equals(ModelFamilyEmblem.qwen),
      );
      expect(
        ModelFamilyEmblem.resolve(repoId: 'google/gemma-4-e4b-it'),
        equals(ModelFamilyEmblem.gemma),
      );
      expect(
        ModelFamilyEmblem.resolve(repoId: 'Edge0/Edge0-35B-A3B-preview'),
        equals(ModelFamilyEmblem.edge0),
      );
      expect(
        ModelFamilyEmblem.resolve(repoId: 'meta-llama/Llama-3.3-70B-Instruct'),
        equals(ModelFamilyEmblem.llama),
      );
      expect(
        ModelFamilyEmblem.resolve(repoId: 'mistralai/Mistral-Small-24B'),
        equals(ModelFamilyEmblem.mistral),
      );
      expect(
        ModelFamilyEmblem.resolve(repoId: 'deepseek-ai/DeepSeek-R1'),
        equals(ModelFamilyEmblem.deepseek),
      );
      expect(
        ModelFamilyEmblem.resolve(
          repoId: 'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B',
        ),
        equals(ModelFamilyEmblem.deepseek),
      );
      expect(
        ModelFamilyEmblem.resolve(repoId: 'microsoft/Phi-4-mini'),
        equals(ModelFamilyEmblem.phi),
      );
      expect(
        ModelFamilyEmblem.resolve(repoId: 'openai/whisper-large-v3-turbo'),
        equals(ModelFamilyEmblem.whisper),
      );
      expect(
        ModelFamilyEmblem.resolve(repoId: 'unsloth/Inkling-2-Mini-GGUF'),
        equals(ModelFamilyEmblem.inkling),
      );
      expect(
        ModelFamilyEmblem.resolve(repoId: 'Xylolabs/GigaChat4-37B-A4B'),
        equals(ModelFamilyEmblem.gigachat),
      );
      expect(
        ModelFamilyEmblem.resolve(repoId: 'custom/unknown-model'),
        equals(ModelFamilyEmblem.generic),
      );
      expect(
        ModelFamilyEmblem.resolve(
          repoId: 'os/apple-foundation-models',
          isOsSystem: true,
        ),
        equals(ModelFamilyEmblem.osSystem),
      );
    });

    test(
        'EmptyChatHardwareAdvisor recommends qwen3.5-4b on 8 GiB Web catalogue instead of gemma-4-e2b or gemma-4-e4b',
        () {
      final List<ModelItem> webCatalogue =
          WebGpuWorkerCatalogueMapper.mergeWithKnownAliases(
        const [],
      ).map(ModelManagerNotifier.modelItemFromCatalogueEntry).toList();
      final ModelManagerState state = ModelManagerState(
        models: webCatalogue,
        evaluatedRamBudgetBytes: defaultFitnessRamBudgetBytes,
      );

      final ModelItem recommended =
          EmptyChatHardwareAdvisor.resolveRecommendedModel(
        state,
        availableMemoryBytes: 8 * 1024 * 1024 * 1024,
      );
      expect(recommended.id, equals('qwen3.5-4b'));
      expect(
        recommended.sizeBytes,
        lessThanOrEqualTo(KnownHubAliases.maxBytes4B),
      );
    });

    test('WebGpuConversationSummaryCache round-trips summaries cleanly', () {
      const BrowserConfigStorage storage = BrowserConfigStorage();
      storage.delete(WebGpuConversationSummaryCache.storageKey);
      addTearDown(
        () => storage.delete(WebGpuConversationSummaryCache.storageKey),
      );
      expect(WebGpuConversationSummaryCache.read(storage), isNull);

      final List<ConversationSummary> input = <ConversationSummary>[
        ConversationSummary(
          id: const ConversationId(field0: 'conv_webgpu_1'),
          title: 'Fast Web Load',
          createdAt: BigInt.from(1700000000),
          updatedAt: BigInt.from(1700000010),
          messageCount: BigInt.from(4),
          activeBranch: const BranchId(field0: 'main'),
          preset: const PresetId(field0: 'assistant'),
        ),
      ];
      WebGpuConversationSummaryCache.write(storage, input);

      final List<ConversationSummary>? restored =
          WebGpuConversationSummaryCache.read(storage);
      expect(restored, isNotNull);
      expect(restored!.length, equals(1));
      expect(restored.first.id.field0, equals('conv_webgpu_1'));
      expect(restored.first.title, equals('Fast Web Load'));
      expect(restored.first.messageCount, equals(BigInt.from(4)));
    });

    test(
        'ModelDetailedInfoData.fromBrowserHubEntry populates full specs and capabilities',
        () {
      final HfHubModelEntry entry = defaultHubExplorerCatalog.first;
      final ModelDetailedInfoData data =
          ModelDetailedInfoData.fromBrowserHubEntry(entry);

      expect(data.repoId, equals('Qwen/Qwen3-VL-4B-Instruct'));
      expect(data.author, equals('Qwen'));
      expect(data.contextLengthTokens, equals(128 * 1024));
      expect(data.licenseLabel, equals('Apache-2.0'));
      expect(
        data.capabilityBadges,
        containsAll(<HubModelCapabilityBadge>[
          HubModelCapabilityBadge.visionMultimodal,
          HubModelCapabilityBadge.thinkingReasoning,
          HubModelCapabilityBadge.toolCalling,
        ]),
      );
    });
  });
}
