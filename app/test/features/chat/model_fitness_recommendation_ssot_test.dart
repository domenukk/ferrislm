import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_io.dart'
    as ffi_bridge;
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/presentation/empty_chat_view.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const int _bytesPerMib = 1024 * 1024;
const int _bytesPerGib = 1024 * 1024 * 1024;

List<ModelCatalogueEntry> _buildFitnessCatalogue({
  ModelInstallState installState = ModelInstallState.notInstalled,
}) =>
    <ModelCatalogueEntry>[
      ModelCatalogueEntry(
        id: 'edge0-35b',
        hubRepo: 'Edge0/Edge0-35B-A3B-preview',
        installState: installState,
        statusMessage: null,
        localPath: null,
        diskUsageBytes: BigInt.from(19250000000),
        appRamOverheadBytes: BigInt.zero,
        architecture: 'edge0_moe',
        numHiddenLayers: BigInt.from(40),
        quantization: null,
        supportsVision: true,
        supportsAudio: true,
        supportsThinking: true,
        supportsTools: true,
      ),
      ModelCatalogueEntry(
        id: 'edge0-8b',
        hubRepo: 'Edge0/Edge0-8B-A1B-preview',
        installState: installState,
        statusMessage: null,
        localPath: null,
        diskUsageBytes: BigInt.from(4500000000),
        appRamOverheadBytes: BigInt.zero,
        architecture: 'edge0_moe',
        numHiddenLayers: BigInt.from(32),
        quantization: null,
        supportsVision: true,
        supportsAudio: true,
        supportsThinking: true,
        supportsTools: true,
      ),
      ModelCatalogueEntry(
        id: 'qwen3.5-4b',
        hubRepo: 'mlx-community/Qwen3.5-4B-MLX-4bit',
        installState: installState,
        statusMessage: null,
        localPath: null,
        diskUsageBytes: BigInt.from(2650000000),
        appRamOverheadBytes: BigInt.zero,
        architecture: 'qwen3',
        numHiddenLayers: BigInt.from(36),
        quantization: null,
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsTools: true,
      ),
      ModelCatalogueEntry(
        id: 'qwen3.5-0.8b',
        hubRepo: 'mlx-community/Qwen3.5-0.8B-MLX-4bit',
        installState: installState,
        statusMessage: null,
        localPath: null,
        diskUsageBytes: BigInt.from(550000000),
        appRamOverheadBytes: BigInt.zero,
        architecture: 'qwen3',
        numHiddenLayers: BigInt.from(28),
        quantization: null,
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsTools: true,
      ),
    ];

void main() {
  group('L150.D.2 Model fitness recommendation SSOT tests', () {
    test(
      '1. evaluateModelFitness and recommendModelsForRamBytes produce Fit, Tight (including Class S Streamed MoE), and Oom verdicts matching Rust FitPlan::solve',
      () {
        final List<ModelFitnessCandidateDto> candidates =
            <ModelFitnessCandidateDto>[
          const ModelFitnessCandidateDto(
            modelId: 'edge0-35b',
            weightBytes: 19250000000,
            numHiddenLayers: 40,
          ),
          const ModelFitnessCandidateDto(
            modelId: 'edge0-8b',
            weightBytes: 4500000000,
            numHiddenLayers: 32,
          ),
          const ModelFitnessCandidateDto(
            modelId: 'qwen3.5-4b',
            weightBytes: 2650000000,
            numHiddenLayers: 36,
          ),
          const ModelFitnessCandidateDto(
            modelId: 'qwen3.5-0.8b',
            weightBytes: 550000000,
            numHiddenLayers: 28,
          ),
        ];

        // 8 GiB default budget: qwen3.5-4b & qwen3.5-0.8b -> Fit, edge0-8b -> Tight, edge0-35b -> Tight (Class S Streamed MoE)
        final List<ModelFitnessDto> ranked8Gib = recommendModelsForRamBytes(
          candidates: candidates,
          availableRamBytes: 8 * _bytesPerGib,
        );
        expect(ranked8Gib.first.modelId, equals('qwen3.5-4b'));
        expect(ranked8Gib.first.verdict, equals(ModelFitVerdict.fit));
        expect(ranked8Gib.first.badgeLabel, equals(fitBadgeComfortable));
        expect(ranked8Gib.first.recommendationRank, equals(0));

        final Map<String, ModelFitnessDto> byId8Gib = <String, ModelFitnessDto>{
          for (final ModelFitnessDto dto in ranked8Gib) dto.modelId: dto,
        };
        expect(byId8Gib['qwen3.5-0.8b']?.verdict, equals(ModelFitVerdict.fit));
        expect(
          byId8Gib['qwen3.5-0.8b']?.badgeLabel,
          equals('Fits comfortably'),
        );
        expect(byId8Gib['edge0-8b']?.verdict, equals(ModelFitVerdict.tight));
        expect(byId8Gib['edge0-8b']?.badgeLabel, equals('Tight fit'));
        expect(byId8Gib['edge0-35b']?.verdict, equals(ModelFitVerdict.tight));
        expect(byId8Gib['edge0-35b']?.badgeLabel, equals('Tight fit'));
        expect(byId8Gib['edge0-35b']?.shortfallBytes, equals(0));

        // 3.5 GiB constrained budget: edge0-35b & edge0-8b -> Oom
        final List<ModelFitnessDto> ranked3500Mib = recommendModelsForRamBytes(
          candidates: candidates,
          availableRamBytes: 3500 * _bytesPerMib,
        );
        final Map<String, ModelFitnessDto> byId3500Mib =
            <String, ModelFitnessDto>{
          for (final ModelFitnessDto dto in ranked3500Mib) dto.modelId: dto,
        };
        expect(byId3500Mib['edge0-35b']?.verdict, equals(ModelFitVerdict.oom));
        expect(byId3500Mib['edge0-35b']?.badgeLabel, equals('Exceeds RAM'));
        expect(byId3500Mib['edge0-35b']?.shortfallBytes, greaterThan(0));

        // 16 GiB high-RAM budget: edge0-8b -> Fit (rank 0), edge0-35b -> Tight (Class S Streamed MoE)
        final List<ModelFitnessDto> ranked16Gib = recommendModelsForRamBytes(
          candidates: candidates,
          availableRamBytes: 16 * _bytesPerGib,
        );
        expect(ranked16Gib.first.modelId, equals('edge0-8b'));
        expect(ranked16Gib.first.verdict, equals(ModelFitVerdict.fit));
        expect(ranked16Gib.first.badgeLabel, equals('Fits comfortably'));

        // Round-trip JSON wire serialization parity with Rust ModelFitnessDto
        final Map<String, Object?> wireJson = ranked8Gib.first.toJson();
        final ModelFitnessDto parsed = ModelFitnessDto.fromJson(
          Map<String, dynamic>.from(wireJson),
        );
        expect(parsed.modelId, equals('qwen3.5-4b'));
        expect(parsed.verdict, equals(ModelFitVerdict.fit));
        expect(parsed.badgeLabel, equals('Fits comfortably'));
        expect(
          parsed.totalPlannedBytes,
          equals(ranked8Gib.first.totalPlannedBytes),
        );
      },
    );

    testWidgets(
      '2. EmptyChatView recommends qwen3.5-4b (Small) with Tiny, Medium (edge0-8b), and Large (edge0-35b Streamed MoE) quick-download options on 8 GiB devices',
      (WidgetTester tester) async {
        final MockBackendService backend = MockBackendService(
          catalogue: _buildFitnessCatalogue(),
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(backend),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: EmptyChatView(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('empty_chat_download_model_qwen3.5-4b')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('empty_chat_open_models_button')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('empty_chat_alt_download_qwen3.5-0.8b')),
          findsNothing,
        );
        expect(
          find.byKey(const Key('empty_chat_alt_download_edge0-8b')),
          findsNothing,
        );
        expect(
          find.byKey(const Key('empty_chat_alt_download_edge0-35b')),
          findsNothing,
        );
        expect(find.text('Choose Another Model or Server'), findsNothing);
      },
    );

    testWidgets(
      '3. Gate R: Supplying insufficient device VRAM/RAM flips recommended model to smaller tier and excludes Exceeds RAM tiers',
      (WidgetTester tester) async {
        final MockBackendService backend = MockBackendService(
          catalogue: _buildFitnessCatalogue(),
        );

        // Constrained 3.5 GiB RAM / 1 GiB VRAM device:
        // edge0-35b -> Exceeds RAM, edge0-8b -> Exceeds RAM, qwen3.5-4b -> Tight fit, qwen3.5-0.8b -> Fits comfortably.
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(backend),
              hardwareProbeProvider.overrideWithValue(
                const ffi_bridge.HardwareProbeResult(
                  gpuOrNpuName: 'Constrained Mobile GPU',
                  availableVramMib: 1024,
                  availableRamMib: 3500,
                  totalRamMib: 4096,
                  recommendedModelPreset: 'qwen3.5-0.8b',
                  hardwareTier: 'class_s_streaming',
                ),
              ),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: EmptyChatView(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Recommendation flips from qwen3.5-4b down to qwen3.5-0.8b
        expect(
          find.byKey(const Key('empty_chat_download_model_qwen3.5-0.8b')),
          findsOneWidget,
        );
        expect(
          find.text('Download Qwen 3.5 0.8B'),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('empty_chat_download_model_qwen3.5-4b')),
          findsNothing,
        );
        expect(
          find.byKey(const Key('empty_chat_open_models_button')),
          findsOneWidget,
        );
        expect(find.text('All models'), findsOneWidget);
      },
    );

    testWidgets(
      '4. ModelManagerNotifier updates modelFitnessById and activeModelOrNull from evaluate_model_fitness when RAM budget changes',
      (WidgetTester tester) async {
        final MockBackendService backend = MockBackendService(
          catalogue: _buildFitnessCatalogue(
            installState: ModelInstallState.ready,
          ),
        );

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
        );
        addTearDown(container.dispose);

        final ModelManagerNotifier notifier = container.read(
          modelManagerProvider.notifier,
        );
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(home: SizedBox.shrink()),
          ),
        );
        await tester.pumpAndSettle();

        ModelManagerState state = container.read(modelManagerProvider);

        // Under default 8 GiB budget, qwen3.5-4b is the top-ranked Fit ready model
        expect(state.activeModelOrNull?.id, equals('qwen3.5-4b'));
        expect(
          state.modelFitnessById['qwen3.5-4b']?.badgeLabel,
          equals('Fits comfortably'),
        );
        expect(
          state.modelFitnessById['edge0-8b']?.badgeLabel,
          equals('Tight fit'),
        );
        expect(
          state.modelFitnessById['edge0-35b']?.badgeLabel,
          equals('Tight fit'),
        );

        // Shrink device RAM budget to 3500 MiB: qwen3.5-0.8b becomes the only Fit model and edge0-8b/edge0-35b exceed RAM
        notifier.updateDeviceRamBudgetBytes(3500 * _bytesPerMib);
        state = container.read(modelManagerProvider);
        expect(
          state.modelFitnessById['qwen3.5-0.8b']?.badgeLabel,
          equals('Fits comfortably'),
        );
        expect(
          state.modelFitnessById['qwen3.5-4b']?.badgeLabel,
          equals('Tight fit'),
        );
        expect(
          state.modelFitnessById['edge0-8b']?.badgeLabel,
          equals('Exceeds RAM'),
        );
        expect(
          state.modelFitnessById['edge0-35b']?.badgeLabel,
          equals('Exceeds RAM'),
        );

        final ModelItem resolvedLowRam = EmptyChatView.resolveRecommendedModel(
          state,
        );
        expect(resolvedLowRam.id, equals('qwen3.5-0.8b'));
      },
    );
  });
}
