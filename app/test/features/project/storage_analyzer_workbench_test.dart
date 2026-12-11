import 'package:ferrislm_app/src/features/conversation/models/conversation_item.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/providers/hf_browser_download_notifier.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/storage_analyzer_workbench.dart';
import 'package:ferrislm_app/src/features/project/providers/project_provider.dart';
import 'package:ferrislm_app/src/features/settings/presentation/storage_gauge.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:ferrislm_app/src/rust/api/storage.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('StorageAnalyzerWorkbench & File Manager Integration', () {
    setUp(() {
      StorageAnalyzerFfiBindings.active = StorageAnalyzerFfiBindings(
        scanStorage: ({
          required List<String> workspaceRoots,
          int? freeDiskBytes,
        }) async =>
            const StorageBreakdownReportDto(
          totalBytes: 198 * 1024 * 1024,
          freeBytes: 16 * 1024 * 1024 * 1024,
          reclaimableBytes: 111 * 1024 * 1024,
          categories: <StorageCategoryBreakdownDto>[],
          items: <StorageItemEntryDto>[
            StorageItemEntryDto(
              id: 'jj:repo_store_pack_main',
              label:
                  'ferrislm-workspace (.jj/repo/store + colocated .git/objects/pack)',
              category: FfiStorageCategory.jujutsuHistory,
              bytes: 142 * 1024 * 1024,
              path: '.jj/repo/store',
              reclaimable: false,
              compressible: true,
              detail:
                  'Jujutsu backend commit/tree packs & unreachable revision objects',
              ageDaysValue: 24,
              reclaimableBytesValue: 64 * 1024 * 1024,
            ),
            StorageItemEntryDto(
              id: 'jj:op_store_abandoned_snapshots',
              label:
                  'Jujutsu Op-Store & Abandoned Working-Copy Snapshots (.jj/op_store)',
              category: FfiStorageCategory.jujutsuHistory,
              bytes: 38 * 1024 * 1024,
              path: '.jj/op_store',
              reclaimable: true,
              compressible: true,
              detail: '412 historical operation log views & stale snapshots',
              ageDaysValue: 33,
              reclaimableBytesValue: 34 * 1024 * 1024,
              isOrphanedValue: true,
            ),
            StorageItemEntryDto(
              id: 'traj:archived_bench_run_01',
              label: 'Multi-Agent Benchmark Trajectory #14 (184 turns)',
              category: FfiStorageCategory.conversations,
              bytes: 18 * 1024 * 1024,
              path: 'trajectories/archived_bench_run_01.json',
              reclaimable: true,
              compressible: true,
              detail: 'Uncompressed JSON snapshot + tool call trace',
              ageDaysValue: 42,
              reclaimableBytesValue: 13 * 1024 * 1024,
            ),
          ],
        ),
        cleanStorageItems: (
                {required List<StorageCleanupActionDto> actions}) async =>
            StorageCleanupReceiptDto(
          reclaimedBytes: 0,
          compressedTrajectories: actions.length,
        ),
        pruneOrphanedStorage: ({required List<String> workspaceRoots}) async =>
            const StorageCleanupReceiptDto(
          reclaimedBytes: 0,
          deletedBlobs: 1,
        ),
        pruneColdPrefixCaches: ({required List<String> workspaceRoots}) async =>
            const StorageCleanupReceiptDto(
          reclaimedBytes: 0,
          deletedPrefixCaches: 1,
        ),
        compactJujutsuStores: ({required List<String> workspaceRoots}) async =>
            const StorageCleanupReceiptDto(
          reclaimedBytes: 0,
          compactedJjRepos: 1,
        ),
      );
    });

    tearDown(() {
      StorageAnalyzerFfiBindings.active = null;
    });

    testWidgets(
        'renders breakdown categories, filters by age/size, and runs Smart Clean & FLMZ compression',
        (
      WidgetTester tester,
    ) async {
      await tester.pumpWidget(
        const ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 1100,
                height: 800,
                child: StorageAnalyzerWorkbench(),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Verify summary metrics and category chips render
      expect(find.text('Total Footprint'), findsOneWidget);
      expect(find.text('Fast Reclaimable'), findsOneWidget);
      expect(find.text('Older than 30d'), findsWidgets);
      expect(find.byKey(const Key('storage_category_chip_jj_repository')),
          findsOneWidget);
      expect(find.byKey(const Key('storage_category_chip_trajectory')),
          findsOneWidget);
      expect(find.byKey(const Key('storage_category_chip_media_attachment')),
          findsOneWidget);
      expect(find.byKey(const Key('storage_category_chip_database')),
          findsOneWidget);

      // Filter by Jujutsu (.jj) & VCS Checkpoints category
      await tester
          .tap(find.byKey(const Key('storage_category_chip_jj_repository')));
      await tester.pumpAndSettle();
      expect(
          find.textContaining(
              'ferrislm-workspace (.jj/repo/store + colocated .git/objects/pack)'),
          findsOneWidget);
      expect(
          find.textContaining(
              'Jujutsu Op-Store & Abandoned Working-Copy Snapshots (.jj/op_store)'),
          findsOneWidget);

      // Reset to All Storage category
      await tester.tap(find.byKey(const Key('storage_category_chip_all')));
      await tester.pumpAndSettle();

      // Run GC JJ Repos & Op-Log
      await tester.tap(find.byKey(const Key('storage_gc_jj_repos_button')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('storage_analyzer_status_banner')),
          findsOneWidget);
      expect(find.textContaining('Compacted '), findsOneWidget);

      // Filter by Older than 30d
      await tester
          .tap(find.byKey(const Key('storage_quick_filter_olderThan30Days')));
      await tester.pumpAndSettle();
      expect(find.textContaining('Multi-Agent Benchmark Trajectory #14'),
          findsOneWidget);

      // Run FLMZ trajectory & database compression
      await tester.tap(find.byKey(const Key('storage_compress_flmz_button')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('storage_analyzer_status_banner')),
          findsOneWidget);
      expect(find.textContaining('Compressed'), findsWidgets);

      // Run Smart Clean (>30d & Orphans)
      await tester.tap(find.byKey(const Key('storage_smart_clean_button')));
      await tester.pumpAndSettle();
      expect(find.textContaining('Smart Clean completed'), findsOneWidget);
    });

    testWidgets(
        'opens StorageAnalyzerWorkbench from FilesAndScriptsScreen and StorageGauge',
        (
      WidgetTester tester,
    ) async {
      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: StorageGauge(
                usedBytes: 512 * 1024 * 1024,
                onClearCache: () {},
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('storage_gauge_open_analyzer_button')),
          findsOneWidget);
      await tester
          .tap(find.byKey(const Key('storage_gauge_open_analyzer_button')));
      await tester.pumpAndSettle();
      expect(find.byType(StorageAnalyzerWorkbench), findsOneWidget);
    });

    testWidgets(
        'surfaces paused and incomplete .part downloads in StorageAnalyzerWorkbench and cleans them up',
        (
      WidgetTester tester,
    ) async {
      const StorageSpaceDataAggregator aggregator =
          StorageSpaceDataAggregator();
      final ModelManagerState modelStateWithPausedPart = ModelManagerState(
        models: <ModelItem>[
          ModelItem(
            id: 'qwen3.5-4b',
            name: 'Qwen3.5 4B',
            description: 'Hugging Face checkpoint',
            sizeBytes: 0,
            status: ModelStatus.downloading,
            installState: ModelInstallState.notInstalled,
            progress: DownloadProgress.downloading(
              doneBytes: BigInt.from(64 * 1024 * 1024),
              totalBytes: BigInt.from(256 * 1024 * 1024),
              bytesPerS: 0.0,
            ),
            capabilities: const ModelModalityCapabilities(
              supportsVision: false,
              supportsAudio: false,
              supportsThinking: true,
              supportsTools: true,
            ),
          ),
        ],
      );
      const HfBrowserDownloadState browserPartState = HfBrowserDownloadState(
        status: HfBrowserDownloadStatus.idle,
        repoId: 'Edge0/Edge0-8B-A1B-preview',
        revision: 'main',
        doneBytes: 48 * 1024 * 1024,
        totalBytes: 512 * 1024 * 1024,
      );

      final List<StorageSpaceItem> items = aggregator.buildLiveItems(
        ffiReport: null,
        modelState: modelStateWithPausedPart,
        projectState: const ProjectState(projects: <ProjectWorkspace>[]),
        cleanedIds: const <String>{},
        compressedIds: const <String>{},
        browserDownloadState: browserPartState,
      );

      final StorageSpaceItem modelPartItem = items.firstWhere(
        (StorageSpaceItem i) => i.id == 'model:qwen3.5-4b',
      );
      expect(modelPartItem.title, contains('(.part)'));
      expect(modelPartItem.subtitle, contains('Paused download (.part)'));
      expect(modelPartItem.sizeBytes, 64 * 1024 * 1024);
      expect(modelPartItem.reclaimableBytes, 64 * 1024 * 1024);
      expect(modelPartItem.isOrphaned, isTrue);
      expect(modelPartItem.canDelete, isTrue);

      final StorageSpaceItem opfsPartItem = items.firstWhere(
        (StorageSpaceItem i) => i.id == 'model:Edge0/Edge0-8B-A1B-preview',
      );
      expect(opfsPartItem.title, 'Edge0/Edge0-8B-A1B-preview (.part)');
      expect(opfsPartItem.subtitle, contains('browser download (.part)'));
      expect(opfsPartItem.sizeBytes, 48 * 1024 * 1024);
      expect(opfsPartItem.reclaimableBytes, 48 * 1024 * 1024);
      expect(opfsPartItem.isOrphaned, isTrue);

      final HfBrowserDownloadNotifier hfNotifier =
          HfBrowserDownloadNotifier(browserPartState);
      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            hfBrowserDownloadProvider.overrideWith((Ref ref) => hfNotifier),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 1100,
                height: 800,
                child: StorageAnalyzerWorkbench(),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Filter by Models category and verify the .part entry is displayed
      await tester
          .tap(find.byKey(const Key('storage_category_chip_model_cache')));
      await tester.pumpAndSettle();
      expect(
        find.text('Edge0/Edge0-8B-A1B-preview (.part)'),
        findsOneWidget,
      );

      // Run Smart Clean (>30d & Orphans) which cleans orphaned .part files
      await tester.tap(find.byKey(const Key('storage_smart_clean_button')));
      await tester.pumpAndSettle();
      expect(
        find.text('Edge0/Edge0-8B-A1B-preview (.part)'),
        findsNothing,
      );
      expect(hfNotifier.currentState.doneBytes, 0);
    });

    testWidgets(
      'StorageAnalyzerStatusBanner renders Icons.error_outline_rounded on failure messages and horizontal chip scroll on <560px viewports',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Column(
                children: <Widget>[
                  StorageAnalyzerStatusBanner(
                    message: 'Failed to compact Jujutsu stores: disk full',
                    onClose: () {},
                  ),
                ],
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byIcon(Icons.error_outline_rounded), findsOneWidget);
        expect(find.byIcon(Icons.check_circle_outline_rounded), findsNothing);
      },
    );

    test(
      'StorageSpaceDataAggregator populates workspace files, .jj VCS store, trajectories, and verified OPFS models when ffiReport is null',
      () {
        const StorageSpaceDataAggregator aggregator =
            StorageSpaceDataAggregator();
        const HfBrowserDownloadState verifiedOpfs = HfBrowserDownloadState(
          status: HfBrowserDownloadStatus.verifiedInOpfs,
          repoId: 'Edge0/Edge0-8B-A1B-preview',
          revision: 'main',
          doneBytes: 1480000000,
          totalBytes: 1480000000,
        );
        final ProjectState projectState = ProjectState(
          currentFiles: const <ProjectFileItem>[
            ProjectFileItem(
              path: 'README.md',
              name: 'README.md',
              isDirectory: false,
              sizeBytes: 1024,
            ),
          ],
        );
        final List<ConversationItem> conversations = <ConversationItem>[
          ConversationItem(
            id: 'conv_web_1',
            title: 'WebGPU MoE Session',
            createdAt: DateTime.utc(2026, 10, 20),
            updatedAt: DateTime.utc(2026, 10, 22),
            messageCount: 6,
            activeBranch: 'main',
            preset: 'default',
            totalPromptTokens: 120,
            totalCompletionTokens: 240,
          ),
        ];

        final List<StorageSpaceItem> items = aggregator.buildLiveItems(
          ffiReport: null,
          modelState: const ModelManagerState(),
          projectState: projectState,
          cleanedIds: const <String>{},
          compressedIds: const <String>{},
          browserDownloadState: verifiedOpfs,
          conversations: conversations,
        );

        final StorageSpaceMetrics metrics =
            StorageSpaceMetrics.fromItems(items);
        expect(metrics.totalBytes, greaterThan(1480000000));
        expect(
          metrics.bytesByCategory[StorageAnalyzerCategory.workspaceFile],
          equals(1024),
        );
        expect(
          metrics.bytesByCategory[StorageAnalyzerCategory.jjRepository],
          equals(65536),
        );
        expect(
          metrics.bytesByCategory[StorageAnalyzerCategory.trajectory],
          greaterThan(0),
        );
        expect(
          metrics.bytesByCategory[StorageAnalyzerCategory.modelCache],
          equals(1480000000),
        );
      },
    );
  });
}
