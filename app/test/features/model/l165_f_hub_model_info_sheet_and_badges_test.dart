import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/model/presentation/hub_explorer_panel.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_manager_screen.dart';
import 'package:ferrislm_app/src/features/models/providers/model_provider.dart'
    hide ModelFitVerdict, ModelFitnessDto;
import 'package:ferrislm_app/src/rust/api/catalogue.dart'
    show ModelFitVerdict, ModelFitnessDto;
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/features/model/domain/hub_model_info_sheet_dto.dart'
    as frb_model;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

final class _FakeHubBackendService extends MockBackendService {
  final List<HubModelSummaryDto> hubModels;
  final List<String> downloadedRepoIds = <String>[];

  _FakeHubBackendService({
    required this.hubModels,
    super.catalogue,
  }) : super(
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
        );

  @override
  Future<List<HubModelSummaryDto>> searchHubModels(
    HubSearchRequestDto request,
  ) async {
    final String q = (request.query ?? '').trim().toLowerCase();
    return hubModels.where((HubModelSummaryDto item) {
      if (q.isNotEmpty &&
          !item.repoId.toLowerCase().contains(q) &&
          !item.modelName.toLowerCase().contains(q)) {
        return false;
      }
      if (!request.sizeBucket.matches(item.parameterCount)) {
        return false;
      }
      return true;
    }).toList(growable: false);
  }

  @override
  Stream<DownloadProgress> downloadModel(String id) {
    downloadedRepoIds.add(id);
    return super.downloadModel(id);
  }
}

void main() {
  final List<HubModelSummaryDto> sampleHubModels = <HubModelSummaryDto>[
    HubModelSummaryDto(
      repoId: 'Edge0/Edge0-8B-A1B-preview',
      author: 'Edge0-8B',
      modelName: 'Edge0-8B-A1B-preview',
      downloads: 410000,
      likes: 1620,
      trendingScore: 98.4,
      parameterCount: 8000000000,
      formattedParams: '8.0B',
      estimatedDiskBytes: 4500000000,
      quantizationHint: '4-bit',
      pipelineTag: 'image-text-to-text',
      tags: const <String>[
        'safetensors',
        'qwen3_moe',
        '4-bit',
        'vision',
        'thinking',
        'tools',
        'code',
        'moe',
        'audio',
      ],
      supportsVision: true,
      supportsAudio: true,
      supportsThinking: true,
      supportsTools: true,
      deviceFitBadge: 'Fits in RAM • ~1.4 GB SlotPool',
      compatibilityBadge: 'Supported (qwen3_moe, 4-bit)',
      isPinnedOfficial: true,
      fitness: ModelFitnessDto(
        modelId: 'Edge0/Edge0-8B-A1B-preview',
        verdict: ModelFitVerdict.fit,
        badgeLabel: 'Fits comfortably',
        plannedContextLen: BigInt.from(32768),
        plannedPrefillChunk: BigInt.from(2048),
        residentWeightBytes: BigInt.from(1500000000),
        kvCacheBytes: BigInt.from(268435456),
        totalPlannedBytes: BigInt.from(1768435456),
        availableBudgetBytes: BigInt.from(6442450944),
        shortfallBytes: BigInt.zero,
        recommendationRank: 0,
      ),
    ),
    HubModelSummaryDto(
      repoId: 'mlx-community/Qwen3.5-0.8B-MLX-4bit',
      author: 'mlx-community',
      modelName: 'Qwen3.5-0.8B-MLX-4bit',
      downloads: 360000,
      likes: 1340,
      trendingScore: 84.2,
      parameterCount: 800000000,
      formattedParams: '0.8B',
      estimatedDiskBytes: 550000000,
      quantizationHint: '4-bit',
      pipelineTag: 'image-text-to-text',
      tags: const <String>[
        'safetensors',
        'qwen3',
        '4-bit',
        'vision',
        'thinking',
        'tools',
        'code',
        'fast',
      ],
      supportsVision: true,
      supportsAudio: false,
      supportsThinking: true,
      supportsTools: true,
      deviceFitBadge: 'Fits comfortably (~0.8 GB RAM)',
      compatibilityBadge: 'Supported (qwen3, 4-bit)',
      isPinnedOfficial: true,
    ),
  ];

  group(
      'L165.F.1 HuggingFace Search/Download, Capability Badges & Model Info Sheet',
      () {
    testWidgets(
      'HubExplorerPanel renders capability symbols/badges on both desktop and phone viewports and opens ModelInfoSheet to trigger download',
      (WidgetTester tester) async {
        for (final Size viewport in const <Size>[
          Size(1200, 860),
          Size(390, 844),
        ]) {
          tester.view.physicalSize = viewport;
          tester.view.devicePixelRatio = 1.0;
          addTearDown(() {
            tester.view.resetPhysicalSize();
            tester.view.resetDevicePixelRatio();
          });

          final _FakeHubBackendService fakeBackend = _FakeHubBackendService(
            hubModels: sampleHubModels,
          );
          final ProviderContainer container = ProviderContainer(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(fakeBackend),
              modelManagerProvider.overrideWith(
                (Ref ref) => ModelManagerNotifier(fakeBackend),
              ),
            ],
          );
          addTearDown(container.dispose);

          await tester.pumpWidget(
            UncontrolledProviderScope(
              container: container,
              child: const MaterialApp(
                home: Scaffold(
                  body: SingleChildScrollView(
                    child: HubExplorerPanel(
                      initialBucket: ModelSizeBucketDto.all,
                    ),
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();

          expect(tester.takeException(), isNull);

          // Verify both models appear in All bucket
          const String edge08bRepo = 'Edge0/Edge0-8B-A1B-preview';
          const String qwenCompactRepo = 'mlx-community/Qwen3.5-0.8B-MLX-4bit';
          expect(find.byKey(const Key('hub_model_card_$edge08bRepo')),
              findsOneWidget);
          expect(
            find.byKey(const Key('hub_model_card_$qwenCompactRepo')),
            findsOneWidget,
          );

          // Verify capability badges (Vision, Thinking, Tools, Code, MoE, Audio, Fast)
          expect(
            find.byKey(const Key('hub_capability_badge_${edge08bRepo}_vision')),
            findsOneWidget,
          );
          expect(
            find.byKey(
                const Key('hub_capability_badge_${edge08bRepo}_thinking')),
            findsOneWidget,
          );
          expect(
            find.byKey(const Key('hub_capability_badge_${edge08bRepo}_tools')),
            findsOneWidget,
          );
          expect(
            find.byKey(const Key('hub_capability_badge_${edge08bRepo}_code')),
            findsOneWidget,
          );
          expect(
            find.byKey(const Key('hub_capability_badge_${edge08bRepo}_moe')),
            findsOneWidget,
          );
          expect(
            find.byKey(const Key('hub_capability_badge_${edge08bRepo}_audio')),
            findsOneWidget,
          );
          expect(
            find.byKey(
              const Key('hub_capability_badge_${qwenCompactRepo}_fast'),
            ),
            findsOneWidget,
          );

          // Tap the Model Info button on Edge0-8B card
          final Finder infoBtn = find.byKey(
            const Key('hub_model_info_button_$edge08bRepo'),
          );
          await tester.ensureVisible(infoBtn);
          await tester.tap(infoBtn);
          await tester.pumpAndSettle();

          // Verify ModelInfoSheet displays detailed Rust-computed metadata
          expect(find.byKey(ModelInfoSheet.sheetKey), findsOneWidget);
          expect(
            find.byKey(const Key('model_info_sheet_repo_id')),
            findsOneWidget,
          );
          expect(find.text(edge08bRepo), findsWidgets);
          expect(
            tester
                .widget<Text>(
                  find.byKey(const Key('model_info_architecture_value')),
                )
                .data,
            contains('qwen3_moe'),
          );
          expect(
            tester
                .widget<Text>(find.byKey(const Key('model_info_params_value')))
                .data,
            equals('8.0B'),
          );
          expect(
            tester
                .widget<Text>(
                  find.byKey(const Key('model_info_quantization_value')),
                )
                .data,
            contains('4-bit'),
          );
          expect(
            tester
                .widget<Text>(
                  find.byKey(const Key('model_info_context_length_value')),
                )
                .data,
            contains('tokens'),
          );
          expect(
            find.byKey(const Key('model_info_sheet_device_fit_section')),
            findsOneWidget,
          );
          expect(
            find.byKey(const Key('model_info_sheet_shards_section')),
            findsNothing,
          );
          expect(find.text('config.json'), findsNothing);
          expect(find.text('tokenizer.json'), findsNothing);
          expect(
            find.byKey(const Key('model_info_sheet_hub_stats_section')),
            findsOneWidget,
          );
          expect(find.text('Downloads: 410.0K'), findsOneWidget);
          expect(find.text('Likes: 1.6K'), findsOneWidget);

          // Trigger download directly from ModelInfoSheet
          final Finder actionBtn = find.byKey(ModelInfoSheet.actionButtonKey);
          await tester.ensureVisible(actionBtn);
          await tester.tap(actionBtn);
          await tester.pumpAndSettle();

          // Sheet closed and download triggered
          expect(find.byKey(ModelInfoSheet.sheetKey), findsNothing);
          expect(fakeBackend.downloadedRepoIds, contains(edge08bRepo));
        }
      },
    );

    testWidgets(
      'Catalogue ModelCard renders capability badges and opens ModelInfoSheet with architecture and layer details',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1024, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final _FakeHubBackendService fakeBackend = _FakeHubBackendService(
          hubModels: sampleHubModels,
          catalogue: <ModelCatalogueEntry>[
            ModelCatalogueEntry(
              id: 'qwen3.5-4b',
              displayName: 'Qwen3.5-4B-MLX-4bit',
              runtimeFamily: 'local_weights',
              providerLabel: 'Local Weights (Installed)',
              appRamOverheadBytes: BigInt.from(2650000000),
              sizeTag: '4.0B',
              hubRepo: 'mlx-community/Qwen3.5-4B-MLX-4bit',
              installState: ModelInstallState.ready,
              statusMessage: null,
              localPath: 'models/qwen3.5-4b',
              diskUsageBytes: BigInt.from(2650000000),
              architecture: 'qwen3',
              numHiddenLayers: BigInt.from(36),
              quantization: ModelQuantization.affine4Bit(
                groupSize: BigInt.from(64),
              ),
              supportsVision: true,
              supportsAudio: false,
              supportsThinking: true,
              supportsTools: true,
            ),
          ],
        );

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(fakeBackend),
            modelManagerProvider.overrideWith(
              (Ref ref) => ModelManagerNotifier(fakeBackend),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: ModelManagerScreen(),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder card = find.byKey(const Key('model_card_tap_qwen3.5-4b'));
        expect(card, findsOneWidget);
        await tester.tap(card);
        await tester.pumpAndSettle();

        for (final String slug in <String>[
          'vision',
          'thinking',
          'tools',
        ]) {
          expect(
              find.byKey(Key('model_info_capability_$slug')), findsOneWidget);
        }
        expect(
          find.byKey(const Key('model_info_capability_code')),
          findsNothing,
          reason:
              'Unflagged catalogue checkpoints must not infer Code capability from model name codenames',
        );
        expect(find.byKey(ModelInfoSheet.sheetKey), findsOneWidget);
        expect(
          tester
              .widget<Text>(
                find.byKey(const Key('model_info_architecture_value')),
              )
              .data,
          equals('qwen3 (36L)'),
        );
        expect(
          find.byKey(const Key('model_info_sheet_shards_section')),
          findsNothing,
        );

        await tester.tap(find.byKey(ModelInfoSheet.closeButtonKey));
        await tester.pumpAndSettle();
        expect(find.byKey(ModelInfoSheet.sheetKey), findsNothing);

        final ModelDetailedInfoData probedData =
            ModelDetailedInfoData.fromHubModel(
          sampleHubModels.first,
          repoFiles: const <frb_model.HubModelShardFileDto>[
            frb_model.HubModelShardFileDto(
              path: 'model-00001-of-00002.safetensors',
              sizeBytes: 2250000000,
              kind: 'weights',
            ),
          ],
        );
        expect(probedData.shardFiles, hasLength(1));
        expect(
          probedData.shardFiles.single.path,
          equals('model-00001-of-00002.safetensors'),
        );
      },
    );

    testWidgets(
      'ModelInfoSheet and HubExplorerFilterBar support multi-dtype Tensor Types, Active MoE params, License, relative Updated age, and Task filter chips',
      (WidgetTester tester) async {
        final HubModelSummaryDto deepseekModel = HubModelSummaryDto(
          repoId: 'deepseek-ai/DeepSeek-V4.1-Flash-1017',
          author: 'deepseek-ai',
          modelName: 'DeepSeek-V4.1-Flash-1017',
          downloads: 51911,
          likes: 2350,
          trendingScore: 845.0,
          parameterCount: 763000000000,
          formattedParams: '763.0B',
          pipelineTag: 'image-text-to-text',
          tags: const <String>[
            'safetensors',
            'safetensors_dtypes:BF16 · F32 · F8_E4M3 · I8',
            'active_params:A42.0B',
            'license:mit',
            'model_type:deepseek_v41',
            'updated:Updated 6d ago',
            'vision',
            'thinking',
            'moe',
          ],
          supportsVision: true,
          supportsThinking: true,
          supportsTools: true,
          isPinnedOfficial: false,
        );

        final ModelDetailedInfoData detail =
            ModelDetailedInfoData.fromHubModel(deepseekModel);
        expect(
          detail.tensorDtypesLabel,
          equals('BF16 · F32 · F8_E4M3 · I8'),
        );
        expect(detail.activeParamsLabel, equals('A42.0B'));
        expect(detail.licenseLabel, equals('MIT'));
        expect(detail.modelTypeTag, equals('deepseek_v41'));
        expect(detail.updatedAgeLabel, equals('Updated 6d ago'));

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: ModelInfoSheet(info: detail),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          tester
              .widget<Text>(
                find.byKey(const Key('model_info_tensor_dtypes_value')),
              )
              .data,
          equals('BF16 · F32 · F8_E4M3 · I8'),
        );
        expect(
          tester
              .widget<Text>(
                find.byKey(const Key('model_info_active_params_value')),
              )
              .data,
          equals('A42.0B / token'),
        );
        expect(
          tester
              .widget<Text>(find.byKey(const Key('model_info_license_value')))
              .data,
          equals('MIT'),
        );
        expect(
          tester
              .widget<Text>(find.byKey(const Key('model_info_updated_value')))
              .data,
          equals('Updated 6d ago'),
        );
      },
    );

    test(
      'getHubModelInfoSheet derives architecture and capability badges from structured metadata without codename heuristics',
      () {
        final HubModelSummaryDto structuredModel = HubModelSummaryDto(
          repoId: 'org/custom-unnamed-checkpoint',
          author: 'org',
          modelName: 'custom-unnamed-checkpoint',
          downloads: 1200,
          likes: 42,
          trendingScore: 10.0,
          parameterCount: 1500000000,
          formattedParams: '1.5B',
          quantizationHint: '4-bit',
          pipelineTag: 'image-text-to-text',
          tags: const <String>[
            'model_type:hybrid_ssm_moe',
            'active_params:A300M',
            'reasoning',
            'code',
          ],
          supportsVision: true,
          supportsAudio: false,
          supportsThinking: false,
          supportsTools: true,
          isPinnedOfficial: false,
        );

        final frb_model.HubModelInfoSheetDto sheet =
            frb_model.getHubModelInfoSheet(summary: structuredModel);
        expect(sheet.architectureFamily, equals('hybrid_ssm_moe'));
        expect(
          sheet.quantizationScheme,
          equals('4-bit Affine (group_size=64)'),
        );
        expect(
          sheet.capabilityBadges,
          containsAll(<String>[
            'vision',
            'thinking',
            'tools',
            'code',
            'moe',
            'fast',
          ]),
        );
        expect(sheet.capabilityBadges, isNot(contains('audio')));

        // A bare model without capability flags or structured tags must not gain badges from name substrings.
        final HubModelSummaryDto bareModel = HubModelSummaryDto(
          repoId: 'org/synthetic-a3b-vision-coder-untagged',
          author: 'org',
          modelName: 'synthetic-a3b-vision-coder-untagged',
          downloads: 10,
          likes: 1,
          trendingScore: 1.0,
          parameterCount: 8000000000,
          formattedParams: '8.0B',
          tags: const <String>['safetensors'],
          supportsVision: false,
          supportsAudio: false,
          supportsThinking: false,
          supportsTools: false,
          isPinnedOfficial: false,
        );
        final frb_model.HubModelInfoSheetDto bareSheet =
            frb_model.getHubModelInfoSheet(summary: bareModel);
        expect(bareSheet.architectureFamily, equals('transformer'));
        expect(bareSheet.capabilityBadges, isEmpty);
      },
    );
  });
}
