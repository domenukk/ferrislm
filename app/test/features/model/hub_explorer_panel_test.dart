import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/presentation/hub_explorer_panel.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_manager_screen.dart';
import 'package:ferrislm_app/src/features/model/presentation/onboarding_wizard_modal.dart';
import 'package:ferrislm_app/src/features/model/providers/hf_browser_download_notifier.dart'
    show HfRepoDownloadEntry;
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart' show ModelStatus;

class _RecordingMockBackendService extends MockBackendService {
  _RecordingMockBackendService()
      : super(
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
        );

  final List<String> downloadedRepoIds = <String>[];

  @override
  Stream<DownloadProgress> downloadModel(String id) {
    downloadedRepoIds.add(id);
    return super.downloadModel(id);
  }
}

void main() {
  testWidgets(
    'HubExplorerPanel renders dynamic size bucket chips from listModelSizeBuckets and defaults to All + Optimal',
    (WidgetTester tester) async {
      final _RecordingMockBackendService backend =
          _RecordingMockBackendService();

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: HubExplorerPanel(),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Verify all 7 canonical size bucket items are dynamically rendered inside the compact Size menu.
      await tester.tap(find.byKey(const Key('hub_size_menu')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('hub_size_bucket_all')), findsOneWidget);
      expect(find.byKey(const Key('hub_size_bucket_sub_1b')), findsOneWidget);
      expect(find.byKey(const Key('hub_size_bucket_1b_3b')), findsOneWidget);
      expect(find.byKey(const Key('hub_size_bucket_3b_5b')), findsOneWidget);
      expect(find.byKey(const Key('hub_size_bucket_7b_10b')), findsOneWidget);
      expect(find.byKey(const Key('hub_size_bucket_10b_20b')), findsOneWidget);
      expect(find.byKey(const Key('hub_size_bucket_over_20b')), findsOneWidget);
      await tester.tapAt(const Offset(4.0, 4.0));
      await tester.pumpAndSettle();

      expect(backend.recordedHubSearchRequests.length, 1);
      expect(
        backend.recordedHubSearchRequests.first.sizeBucket,
        ModelSizeBucketDto.all,
      );
      expect(
        backend.recordedHubSearchRequests.first.sort,
        HubSortOrderDto.optimal,
      );

      // Default All + Optimal view surfaces <1B, 4B, and 12B+ models together.
      expect(
        find.byKey(const Key('hub_model_card_Qwen/Qwen3-4B-Instruct')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('hub_model_card_Qwen/Qwen3-0.6B')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('hub_model_card_google/gemma-4-12B-it')),
        findsOneWidget,
      );
      expect(find.text('4.0B'), findsWidgets);
      expect(
        find.byWidgetPredicate(
          (Widget w) =>
              w is OnboardingSvgIcon && w.glyph == OnboardingSvgGlyph.download,
        ),
        findsWidgets,
      );
      expect(
        find.byWidgetPredicate(
          (Widget w) =>
              w is OnboardingSvgIcon && w.glyph == OnboardingSvgGlyph.heart,
        ),
        findsWidgets,
      );
      expect(find.textContaining(' dl'), findsNothing);
      expect(find.textContaining(' likes'), findsNothing);
    },
  );

  testWidgets(
    'Entering search query and switching sort to Downloads re-queries searchHubModels',
    (WidgetTester tester) async {
      final _RecordingMockBackendService backend =
          _RecordingMockBackendService();

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: HubExplorerPanel(),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.enterText(
        find.byKey(const Key('hub_explorer_search_field')),
        'gemma',
      );
      await tester.pumpAndSettle();

      expect(backend.recordedHubSearchRequests.last.query, 'gemma');
      expect(
        find.byKey(const Key('hub_model_card_google/gemma-3-4b-it')),
        findsOneWidget,
      );

      await tester.tap(find.byKey(const Key('hub_sort_menu')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('hub_sort_downloads')));
      await tester.pumpAndSettle();

      expect(
        backend.recordedHubSearchRequests.last.sort,
        HubSortOrderDto.downloads,
      );
    },
  );

  testWidgets(
    'Clicking Download on a HubModelSummaryDto card triggers downloadModel in modelManagerProvider',
    (WidgetTester tester) async {
      final _RecordingMockBackendService backend =
          _RecordingMockBackendService();

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
          child: const MaterialApp(
            home: ModelManagerScreen(),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Switch to Explore Hugging Face Hub tab in ModelManagerScreen.
      final Finder hubTab =
          find.byKey(const Key('model_manager_tab_hub_explorer'));
      await tester.ensureVisible(hubTab);
      await tester.pumpAndSettle();
      await tester.tap(hubTab);
      await tester.pumpAndSettle();

      final Finder downloadBtn = find.byKey(
        const Key('hub_model_download_Qwen/Qwen3-4B-Instruct'),
      );
      await tester.ensureVisible(downloadBtn);
      await tester.pumpAndSettle();
      expect(downloadBtn, findsOneWidget);
      await tester.tap(downloadBtn);
      await tester.pumpAndSettle();

      expect(
        backend.downloadedRepoIds,
        contains('Qwen/Qwen3-4B-Instruct'),
      );
      final ProviderContainer container = ProviderScope.containerOf(
        tester.element(find.byType(ModelManagerScreen)),
      );
      expect(
        container
            .read(modelManagerProvider)
            .models
            .any((m) => m.id == 'Qwen/Qwen3-4B-Instruct'),
        isTrue,
      );
    },
  );

  testWidgets(
    'OnboardingWizardModal under OnboardingPathway.huggingFace renders HubExplorerPanel and selecting a 4B model passes repoId to onComplete',
    (WidgetTester tester) async {
      final _RecordingMockBackendService backend =
          _RecordingMockBackendService();
      OnboardingPathway? completedPathway;
      String? completedModelId;

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
          child: MaterialApp(
            home: Scaffold(
              body: OnboardingWizardModal(
                initialPathway: OnboardingPathway.huggingFace,
                onComplete: (pathway, modelOrEndpoint) {
                  completedPathway = pathway;
                  completedModelId = modelOrEndpoint;
                },
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('onboarding_hub_explorer_panel')),
        findsOneWidget,
      );

      final Finder selectBtn = find.byKey(
        const Key('hub_model_download_Qwen/Qwen3-4B-Instruct'),
      );
      expect(selectBtn, findsOneWidget);

      // Verify tapping the Model Info button inside OnboardingWizardModal (picker mode)
      // opens ModelInfoSheet immediately on top without being blocked by ModalGate.
      final Finder infoBtn = find.byKey(
        const Key('hub_model_info_button_Qwen/Qwen3-4B-Instruct'),
      );
      await tester.ensureVisible(infoBtn);
      await tester.pumpAndSettle();
      await tester.tap(infoBtn);
      await tester.pumpAndSettle();
      expect(find.byKey(ModelInfoSheet.sheetKey), findsOneWidget);
      await tester.tap(find.byKey(ModelInfoSheet.closeButtonKey));
      await tester.pumpAndSettle();
      expect(find.byKey(ModelInfoSheet.sheetKey), findsNothing);

      await tester.ensureVisible(selectBtn);
      await tester.pumpAndSettle();
      await tester.tap(selectBtn);
      await tester.pumpAndSettle();

      final Finder startChattingBtn = find.text('Start Chatting');
      await tester.ensureVisible(startChattingBtn);
      await tester.pumpAndSettle();
      await tester.tap(startChattingBtn);
      await tester.pumpAndSettle();

      expect(completedPathway, OnboardingPathway.huggingFace);
      expect(completedModelId, 'Qwen/Qwen3-4B-Instruct');
    },
  );

  testWidgets(
    'Entering an owner/repo query in HubExplorerPanel shows direct download card and downloads from Hugging Face',
    (WidgetTester tester) async {
      final _RecordingMockBackendService backend =
          _RecordingMockBackendService();

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: HubExplorerPanel(),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.enterText(
        find.byKey(const Key('hub_explorer_search_field')),
        'custom-org/custom-llama-3b',
      );
      await tester.pumpAndSettle();

      expect(
        backend.recordedHubSearchRequests.last.sizeBucket,
        ModelSizeBucketDto.all,
      );
      expect(
        find.byKey(const Key('hub_direct_repo_download_card')),
        findsOneWidget,
      );

      await tester.tap(
        find.byKey(const Key('hub_direct_repo_download_button')),
      );
      await tester.pumpAndSettle();

      expect(
        backend.downloadedRepoIds,
        contains('custom-org/custom-llama-3b'),
      );
    },
  );

  testWidgets(
    'HubModelCard displays capability symbols on mobile viewport and opens Model Info bottom sheet',
    (WidgetTester tester) async {
      await tester.binding.setSurfaceSize(const Size(375, 812));
      addTearDown(() => tester.binding.setSurfaceSize(null));

      final _RecordingMockBackendService backend =
          _RecordingMockBackendService();

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: HubExplorerPanel(),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Capability badges & compact download glyph render cleanly on narrow mobile (< 440px).
      expect(
        find.byTooltip(HubModelCapabilityBadge.visionMultimodal.fullLabel),
        findsWidgets,
      );
      expect(
        find.byWidgetPredicate(
          (Widget w) =>
              w is OnboardingSvgIcon && w.glyph == OnboardingSvgGlyph.download,
        ),
        findsWidgets,
      );
      expect(find.textContaining(' dl'), findsNothing);
      expect(find.textContaining(' likes'), findsNothing);

      final Finder infoBtn = find.byKey(
        const Key('hub_model_info_button_google/gemma-3-4b-it'),
      );
      expect(infoBtn, findsOneWidget);
      await tester.ensureVisible(infoBtn);
      await tester.pumpAndSettle();
      await tester.tap(infoBtn);
      await tester.pumpAndSettle();

      expect(find.byKey(ModelInfoSheet.sheetKey), findsOneWidget);
      expect(find.byKey(const Key('model_info_sheet_repo_id')), findsOneWidget);
      expect(find.byKey(const Key('model_info_sheet_author')), findsOneWidget);
      expect(find.text('Architecture & Specification'), findsOneWidget);
      expect(find.text('Capabilities & Modalities'), findsOneWidget);
    },
  );

  testWidgets(
    'HubExplorerPanel renders Optimal sort first, dispatches HubSortOrderDto.optimal, and displays tabular score & compact age',
    (WidgetTester tester) async {
      final _RecordingMockBackendService backend =
          _RecordingMockBackendService();

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: HubExplorerPanel(),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('hub_sort_menu')));
      await tester.pumpAndSettle();
      final Finder optimalItem = find.byKey(const Key('hub_sort_optimal'));
      final Finder trendingItem = find.byKey(const Key('hub_sort_trending'));
      expect(optimalItem, findsOneWidget);
      expect(trendingItem, findsOneWidget);
      expect(
        tester.getTopLeft(optimalItem).dy,
        lessThan(tester.getTopLeft(trendingItem).dy),
      );

      expect(
        backend.recordedHubSearchRequests.first.sort,
        HubSortOrderDto.optimal,
      );
      expect(
        backend.recordedHubSearchRequests.first.sizeBucket,
        ModelSizeBucketDto.all,
      );

      await tester.tap(trendingItem);
      await tester.pumpAndSettle();
      expect(
        backend.recordedHubSearchRequests.last.sort,
        HubSortOrderDto.trending,
      );

      await tester.tap(find.byKey(const Key('hub_sort_menu')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('hub_sort_optimal')));
      await tester.pumpAndSettle();

      expect(
        backend.recordedHubSearchRequests.last.sort,
        HubSortOrderDto.optimal,
      );

      final HubModelSummaryDto scored = HubModelSummaryDto(
        repoId: 'org-a/scored-model-4b',
        author: 'org-a',
        modelName: 'scored-model-4b',
        downloads: 12000,
        likes: 420,
        trendingScore: 88.0,
        optimalScore: 87.4,
        formattedParams: '4.0B',
        estimatedDiskBytes: 2500000000,
        tags: const <String>['updated:Updated 9d ago'],
        isPinnedOfficial: false,
      );
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: HubModelCard(
              item: scored,
              onActionPressed: () {},
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('hub_optimal_score_org-a/scored-model-4b')),
        findsNothing,
      );
      expect(find.textContaining('9d'), findsOneWidget);
      expect(find.textContaining('9d ago'), findsNothing);
    },
  );

  testWidgets(
    'HubExplorerPanel filters client-side task chips, shows empty-filter reset, updates initialSort via didUpdateWidget, and uses concise search hints',
    (WidgetTester tester) async {
      final _CustomHubBackendService backend = _CustomHubBackendService(
        models: <HubModelSummaryDto>[
          HubModelSummaryDto(
            repoId: 'org/vision-moe-8b',
            author: 'org',
            modelName: 'vision-moe-8b',
            downloads: 50000,
            likes: 800,
            trendingScore: 95.0,
            optimalScore: 91.2,
            parameterCount: 8000000000,
            formattedParams: '8.0B',
            estimatedDiskBytes: 4500000000,
            supportsVision: true,
            supportsThinking: true,
            supportsTools: true,
            tags: const <String>['moe', 'vision', 'thinking', 'tools'],
            deviceFitBadge: 'Class S MoE • 1.4 GB SlotPool • ~28 tok/s',
            isPinnedOfficial: false,
          ),
          HubModelSummaryDto(
            repoId: 'org/italian-4b-base',
            author: 'org',
            modelName: 'italian-4b-base',
            downloads: 12000,
            likes: 150,
            trendingScore: 70.0,
            optimalScore: 76.5,
            parameterCount: 4000000000,
            formattedParams: '4.0B',
            estimatedDiskBytes: 2500000000,
            tags: const <String>['safetensors', 'base'],
            deviceFitBadge: 'Fits in RAM • ~40 tok/s',
            isPinnedOfficial: false,
          ),
        ],
      );

      tester.view.physicalSize = const Size(1200, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: HubExplorerPanel(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Wide search hint matches updated concise phrasing.
      final TextField wideSearch = tester.widget<TextField>(
        find.byKey(const Key('hub_explorer_search_field')),
      );
      expect(
        wideSearch.decoration?.hintText,
        'Search Hugging Face Hub (edge0-35b, qwen, gemma, inkling) or owner/repo...',
      );

      // Switch to Vision -> only vision-moe-8b remains.
      await tester.tap(find.byKey(const Key('hub_task_filter_vision')));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const Key('hub_model_card_org/vision-moe-8b')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('hub_model_card_org/italian-4b-base')),
        findsNothing,
      );

      // Switch to Base Only -> italian-4b-base matches (not falsely rejected by "-it" substring).
      await tester.tap(find.byKey(const Key('hub_task_filter_base')));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const Key('hub_model_card_org/italian-4b-base')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('hub_model_card_org/vision-moe-8b')),
        findsNothing,
      );

      // Switch to Audio (0 matches) -> displays empty-filter state + Show all tasks reset button.
      await tester.tap(find.byKey(const Key('hub_task_filter_audio')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('hub_explorer_empty')), findsOneWidget);
      expect(find.textContaining('"Audio"'), findsOneWidget);
      final Finder resetBtn =
          find.byKey(HubExplorerStatusViews.clearTaskFilterButtonKey);
      expect(resetBtn, findsOneWidget);

      await tester.tap(resetBtn);
      await tester.pumpAndSettle();
      expect(
        find.byKey(const Key('hub_model_card_org/vision-moe-8b')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('hub_model_card_org/italian-4b-base')),
        findsOneWidget,
      );

      // Updating initialSort via didUpdateWidget triggers a fresh search with the new sort.
      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: HubExplorerPanel(
                compact: true,
                initialSort: HubSortOrderDto.downloads,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(
        backend.recordedHubSearchRequests.last.sort,
        HubSortOrderDto.downloads,
      );
      final TextField compactSearch = tester.widget<TextField>(
        find.byKey(const Key('hub_explorer_search_field')),
      );
      expect(
        compactSearch.decoration?.hintText,
        'Search models or owner/repo...',
      );
    },
  );

  testWidgets(
    'HubModelCard surfaces sanitized concise device-fit badges without duplicating disk size',
    (WidgetTester tester) async {
      final List<HubModelSummaryDto> items = <HubModelSummaryDto>[
        HubModelSummaryDto(
          repoId: 'org/dense-fits-4b',
          author: 'org',
          modelName: 'dense-fits-4b',
          downloads: 1000,
          likes: 50,
          trendingScore: 20.0,
          formattedParams: '4.0B',
          estimatedDiskBytes: 2500000000,
          deviceFitBadge: 'Fits in RAM • ~32 tok/s',
          isPinnedOfficial: false,
        ),
        HubModelSummaryDto(
          repoId: 'org/streamed-moe-35b',
          author: 'org',
          modelName: 'streamed-moe-35b',
          downloads: 2000,
          likes: 80,
          trendingScore: 40.0,
          formattedParams: '35.0B',
          estimatedDiskBytes: 19250000000,
          deviceFitBadge: 'Class S MoE • 1.4 GB SlotPool • ~24 tok/s',
          isPinnedOfficial: false,
        ),
        HubModelSummaryDto(
          repoId: 'org/too-large-70b',
          author: 'org',
          modelName: 'too-large-70b',
          downloads: 3000,
          likes: 90,
          trendingScore: 30.0,
          formattedParams: '70.0B',
          estimatedDiskBytes: 42000000000,
          deviceFitBadge: 'Exceeds RAM (45000 MB > 8192 MB)',
          isPinnedOfficial: false,
        ),
        HubModelSummaryDto(
          repoId: 'org/web-disk-only-2b',
          author: 'org',
          modelName: 'web-disk-only-2b',
          downloads: 4000,
          likes: 100,
          trendingScore: 25.0,
          formattedParams: '2.0B',
          estimatedDiskBytes: 1500000000,
          deviceFitBadge: '1.40 GB',
          isPinnedOfficial: false,
        ),
      ];

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ListView(
              children: items
                  .map(
                    (HubModelSummaryDto item) => HubModelCard(
                      item: item,
                      onActionPressed: () {},
                    ),
                  )
                  .toList(growable: false),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('hub_fit_badge_org/dense-fits-4b')),
        findsOneWidget,
      );
      expect(find.text('Fits RAM'), findsOneWidget);

      expect(
        find.byKey(const Key('hub_fit_badge_org/streamed-moe-35b')),
        findsOneWidget,
      );
      expect(find.text('Streams'), findsOneWidget);
      expect(find.textContaining('Class S'), findsNothing);
      expect(find.textContaining('SlotPool'), findsNothing);
      expect(
        find.byTooltip('Streamed MoE • 1.4 GB Active RAM • ~24 tok/s'),
        findsOneWidget,
      );

      expect(
        find.byKey(const Key('hub_fit_badge_org/too-large-70b')),
        findsOneWidget,
      );
      expect(find.text('Exceeds RAM'), findsOneWidget);

      // Pure disk size string must not be rendered as a duplicate fit badge.
      expect(
        find.byKey(const Key('hub_fit_badge_org/web-disk-only-2b')),
        findsNothing,
      );
    },
  );

  testWidgets(
    'OnboardingWizardModal defaults Hub pathway to All + Optimal while preserving tier-slot bucket browsing',
    (WidgetTester tester) async {
      final _RecordingMockBackendService backend =
          _RecordingMockBackendService();

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
          child: MaterialApp(
            home: Scaffold(
              body: OnboardingWizardModal(
                initialPathway: OnboardingPathway.huggingFace,
                onComplete: (_, __) {},
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(
        backend.recordedHubSearchRequests.first.sizeBucket,
        ModelSizeBucketDto.all,
      );
      expect(
        backend.recordedHubSearchRequests.first.sort,
        HubSortOrderDto.optimal,
      );

      // Switching to Models -> tapping an empty tier slot ("large") scopes Hub to 10B-20B.
      final Finder modelsTab = find.widgetWithText(
        ChoiceChip,
        OnboardingPathway.officialModels.label,
      );
      await tester.tap(modelsTab);
      await tester.pumpAndSettle();

      final Finder largeBrowseCard =
          find.byKey(const Key('onboarding_browse_hf_large'));
      await tester.ensureVisible(largeBrowseCard);
      await tester.pumpAndSettle();
      await tester.tap(largeBrowseCard);
      await tester.pumpAndSettle();

      expect(
        backend.recordedHubSearchRequests.last.sizeBucket,
        ModelSizeBucketDto.b10To20,
      );
      expect(
        backend.recordedHubSearchRequests.last.sort,
        HubSortOrderDto.optimal,
      );

      // Leaving the tier-slot Hub view and reopening HF Hub directly resets back to All.
      await tester.tap(modelsTab);
      await tester.pumpAndSettle();
      await tester.tap(
        find.widgetWithText(ChoiceChip, OnboardingPathway.huggingFace.label),
      );
      await tester.pumpAndSettle();

      expect(
        backend.recordedHubSearchRequests.last.sizeBucket,
        ModelSizeBucketDto.all,
      );
    },
  );

  testWidgets(
    'HubModelCard downloading state displays percentage, determinate ring, formatted speed tooltip, and triggers onCancelDownload',
    (WidgetTester tester) async {
      const String repoId = 'org/progress-4b';
      final HubModelSummaryDto item = HubModelSummaryDto(
        repoId: repoId,
        author: 'org',
        modelName: 'progress-4b',
        downloads: 5000,
        likes: 120,
        trendingScore: 45.0,
        formattedParams: '4.0B',
        estimatedDiskBytes: 2000 * 1024 * 1024,
        isPinnedOfficial: false,
      );
      final ModelItem downloadingLocal = ModelItem(
        id: repoId,
        name: 'progress-4b',
        description: 'Downloading checkpoint',
        sizeBytes: 2000 * 1024 * 1024,
        status: ModelStatus.downloading,
        installState: ModelInstallState.downloading,
        hubRepo: repoId,
        progress: DownloadProgress.downloading(
          doneBytes: BigInt.from(240 * 1024 * 1024),
          totalBytes: BigInt.from(2000 * 1024 * 1024),
          bytesPerS: 25.0 * 1024 * 1024,
        ),
        capabilities: const ModelModalityCapabilities(
          supportsVision: false,
          supportsAudio: false,
          supportsThinking: true,
          supportsTools: true,
        ),
      );
      bool cancelTriggered = false;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: HubModelCard(
              item: item,
              localItem: downloadingLocal,
              onActionPressed: () {},
              onCancelDownload: () => cancelTriggered = true,
            ),
          ),
        ),
      );
      await tester.pump();

      expect(find.text('12%'), findsOneWidget);
      final CircularProgressIndicator ring =
          tester.widget<CircularProgressIndicator>(
        find.byKey(const Key('hub_model_progress_ring_$repoId')),
      );
      expect(ring.value, closeTo(0.12, 0.001));
      expect(
        find.byTooltip('240.0 MB / 1.95 GB · 25.0 MB/s'),
        findsOneWidget,
      );

      final Finder cancelBtn =
          find.byKey(const Key('hub_model_cancel_$repoId'));
      expect(cancelBtn, findsOneWidget);
      expect(
          find.byTooltip(HubModelCard.cancelDownloadTooltip), findsOneWidget);
      await tester.tap(cancelBtn);
      await tester.pump();
      expect(cancelTriggered, isTrue);

      // Browser download fallback also renders exact percentage and determinate ring.
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: HubModelCard(
              item: item,
              browserDownloadEntry: const HfRepoDownloadEntry(
                repoId: repoId,
                status: HfBrowserDownloadStatus.downloading,
                doneBytes: 500 * 1024 * 1024,
                totalBytes: 1000 * 1024 * 1024,
                bytesPerSec: 12.5 * 1024 * 1024,
              ),
              onActionPressed: () {},
              onCancelDownload: () {},
            ),
          ),
        ),
      );
      await tester.pump();

      expect(find.text('50%'), findsOneWidget);
      final CircularProgressIndicator browserRing =
          tester.widget<CircularProgressIndicator>(
        find.byKey(const Key('hub_model_progress_ring_$repoId')),
      );
      expect(browserRing.value, closeTo(0.5, 0.001));
      expect(
        find.byTooltip('500.0 MB / 1000.0 MB · 12.5 MB/s'),
        findsOneWidget,
      );
    },
  );

  testWidgets(
    'HubModelCard and HubDirectRepoDownloadCard with isDownloadAllowed=false render disabled muted controls with HTTPS required tooltip',
    (WidgetTester tester) async {
      const String repoId = 'org/insecure-http-4b';
      final HubModelSummaryDto item = HubModelSummaryDto(
        repoId: repoId,
        author: 'org',
        modelName: 'insecure-http-4b',
        downloads: 1200,
        likes: 40,
        trendingScore: 22.0,
        formattedParams: '4.0B',
        estimatedDiskBytes: 2400000000,
        isPinnedOfficial: false,
      );
      bool actionCalled = false;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Column(
              children: <Widget>[
                HubModelCard(
                  item: item,
                  isDownloadAllowed: false,
                  onActionPressed: () => actionCalled = true,
                ),
                HubDirectRepoDownloadCard(
                  repoId: 'org/direct-repo',
                  isDownloadAllowed: false,
                  onDownload: () => actionCalled = true,
                ),
              ],
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final Finder cardDownloadFinder =
          find.byKey(const Key('hub_model_download_$repoId'));
      final IconButton cardDownloadBtn =
          tester.widget<IconButton>(cardDownloadFinder);
      expect(cardDownloadBtn.onPressed, isNull);
      expect(
        cardDownloadBtn.tooltip,
        HubModelCard.httpsRequiredDownloadTooltip,
      );
      final OnboardingSvgIcon icon = cardDownloadBtn.icon as OnboardingSvgIcon;
      expect(icon.color?.a, closeTo(0.35, 0.02));

      final Finder directBtnFinder =
          find.byKey(const Key('hub_direct_repo_download_button'));
      final ButtonStyleButton directBtn =
          tester.widget<ButtonStyleButton>(directBtnFinder);
      expect(directBtn.onPressed, isNull);

      expect(
        find.byTooltip(HubModelCard.httpsRequiredDownloadTooltip),
        findsNWidgets(2),
      );

      await tester.tap(cardDownloadFinder, warnIfMissed: false);
      await tester.tap(directBtnFinder, warnIfMissed: false);
      await tester.pump();
      expect(actionCalled, isFalse);
    },
  );
}

final class _CustomHubBackendService extends MockBackendService {
  _CustomHubBackendService({required this.models})
      : super(
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
        );

  final List<HubModelSummaryDto> models;

  @override
  Future<List<HubModelSummaryDto>> searchHubModels(
    HubSearchRequestDto request,
  ) async {
    recordedHubSearchRequests.add(request);
    return models;
  }
}
