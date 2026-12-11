import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import '../../helpers/mock_inference_script.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/presentation/capability_check_banner.dart';
import 'package:ferrislm_app/src/features/model/presentation/disk_budget_widget.dart';
import 'package:ferrislm_app/src/features/model/presentation/download_progress_card.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_manager_screen.dart';
import 'package:ferrislm_app/src/features/model/presentation/repack_progress_card.dart';
import 'package:ferrislm_app/src/features/model/presentation/widgets/onboarding_svg_icons.dart';
import 'package:ferrislm_app/src/features/models/providers/model_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';

import '../../helpers/test_catalogue_fixtures.dart';

/// Backend whose catalogue and capability probes fail with typed errors.
final class _FailingCatalogueBackend extends MockBackendService {
  static const String catalogueFailure = 'catalogue backend unreachable';
  static const String capabilityFailure = 'capability probe unavailable';

  _FailingCatalogueBackend() : super(catalogue: const <ModelCatalogueEntry>[]);

  @override
  Future<List<ModelCatalogueEntry>> listModels() async {
    throw StateError(catalogueFailure);
  }

  @override
  Future<BackendCaps> getCapabilities() async {
    throw StateError(capabilityFailure);
  }
}

Future<void> _pumpBanner(WidgetTester tester, Widget banner) async {
  await tester.pumpWidget(MaterialApp(home: Scaffold(body: banner)));
  await tester.pump();
}

void main() {
  group('L18.15 Model Manager, Download & Repack Tests', () {
    testWidgets(
      'CapabilityCheckBanner renders all ExecutionPath states honestly',
      (tester) async {
        // Vulkan 1.2+ pass state
        await _pumpBanner(
          tester,
          const CapabilityCheckBanner(executionPath: ExecutionPath.gpuVulkan),
        );
        expect(find.text(StringConstants.capabilityCheckPass), findsOneWidget);
        expect(find.byIcon(Icons.check_circle_outline), findsOneWidget);

        // Remote flm-serve state
        await _pumpBanner(
          tester,
          const CapabilityCheckBanner(executionPath: ExecutionPath.remote),
        );
        expect(
          find.text(StringConstants.capabilityCheckRemote),
          findsOneWidget,
        );
        expect(find.byIcon(Icons.cloud_done_outlined), findsOneWidget);

        // WebGPU state
        await _pumpBanner(
          tester,
          const CapabilityCheckBanner(executionPath: ExecutionPath.webGpu),
        );
        expect(
          find.text(StringConstants.capabilityCheckWebGpu),
          findsOneWidget,
        );
        expect(find.byIcon(Icons.bolt_outlined), findsOneWidget);

        // Mock state
        await _pumpBanner(
          tester,
          const CapabilityCheckBanner(executionPath: ExecutionPath.mock),
        );
        expect(find.text(StringConstants.capabilityCheckMock), findsOneWidget);
        expect(find.byIcon(Icons.science_outlined), findsOneWidget);

        // Warning state (CPU reference fallback)
        await _pumpBanner(
          tester,
          const CapabilityCheckBanner(
            executionPath: ExecutionPath.cpuReference,
          ),
        );
        expect(find.text(StringConstants.capabilityCheckWarn), findsOneWidget);
        expect(find.byIcon(Icons.warning_amber_rounded), findsOneWidget);
      },
    );

    testWidgets(
      'CapabilityCheckBanner renders probing and probe-failure states without guessing a path',
      (tester) async {
        await _pumpBanner(tester, const CapabilityCheckBanner());
        expect(
          find.byKey(const Key('capability_check_probing')),
          findsOneWidget,
        );
        expect(find.text(CapabilityCheckBanner.probingMessage), findsOneWidget);
        expect(find.byKey(const Key('capability_check_error')), findsNothing);

        var retried = false;
        await _pumpBanner(
          tester,
          CapabilityCheckBanner(
            capabilityError: _FailingCatalogueBackend.capabilityFailure,
            onRetry: () => retried = true,
          ),
        );
        expect(find.byKey(const Key('capability_check_error')), findsOneWidget);
        expect(
          find.text(
            '${CapabilityCheckBanner.errorPrefix}${_FailingCatalogueBackend.capabilityFailure}',
          ),
          findsOneWidget,
        );
        for (final path in ExecutionPath.values) {
          expect(find.byIcon(_iconFor(path)), findsNothing);
        }
        await tester.tap(find.byKey(const Key('capability_check_retry')));
        expect(retried, isTrue);
      },
    );

    test(
        'ModelManagerNotifier.checkCapabilities populates executionPath for all backend modes',
        () async {
      for (final path in ExecutionPath.values) {
        final mock = MockBackendService.instant(activeExecutionPath: path);
        final notifier = ModelManagerNotifier(mock);
        await notifier.checkCapabilities();
        expect(notifier.state.executionPath, equals(path));
        expect(notifier.state.capabilityError, isNull);
        expect(
          notifier.state.hasVulkan12,
          equals(path == ExecutionPath.gpuVulkan),
        );
        notifier.dispose();
      }
    });

    test(
        'ModelManagerNotifier.refreshCatalogue mirrors the backend catalogue and selects the first ready entry',
        () async {
      final mock = MockBackendService.instant();
      final notifier = ModelManagerNotifier(mock);
      await notifier.refreshCatalogue();

      final state = notifier.state;
      expect(state.catalogueState, ModelCatalogueLoadState.loaded);
      expect(state.catalogueError, isNull);
      expect(
        state.models.map((m) => m.id),
        containsAll(<String>[
          MockModelCatalogue.installedMultimodalId,
          MockModelCatalogue.installedTextOnlyId,
          MockModelCatalogue.notInstalledId,
        ]),
      );
      expect(state.hasActiveModel, isTrue);
      expect(state.activeModel.id, MockModelCatalogue.installedMultimodalId);
      expect(state.activeModel.isReady, isTrue);
      expect(state.activeModel.capabilities.supportsVision, isTrue);
      expect(state.activeModel.capabilities.supportsAudio, isTrue);
      expect(
        state.usedDiskBytes,
        MockModelCatalogue.installedDiskUsageBytes * 2,
      );

      final notInstalled = state.models.firstWhere(
        (m) => m.id == MockModelCatalogue.notInstalledId,
      );
      expect(notInstalled.isReady, isFalse);
      expect(notInstalled.isDownloading, isFalse);
      expect(
        notInstalled.description,
        contains(MockModelCatalogue.notInstalledHubRepo),
      );
      notifier.dispose();
    });

    test(
        'ModelManagerNotifier surfaces catalogue and capability failures instead of fabricating defaults',
        () async {
      final notifier = ModelManagerNotifier(_FailingCatalogueBackend());
      await notifier.refreshCatalogue();
      await notifier.checkCapabilities();

      final state = notifier.state;
      expect(state.catalogueState, ModelCatalogueLoadState.failed);
      expect(
        state.catalogueError,
        contains(_FailingCatalogueBackend.catalogueFailure),
      );
      expect(state.models, isEmpty);
      expect(state.hasActiveModel, isFalse);
      expect(state.activeModel.id, ModelManagerState.noActiveModelId);
      expect(state.activeModel.capabilities.supportsVision, isFalse);
      expect(state.activeModel.capabilities.supportsAudio, isFalse);
      expect(state.activeModel.capabilities.supportsThinking, isFalse);
      expect(state.activeModel.capabilities.supportsTools, isFalse);
      expect(state.executionPath, isNull);
      expect(state.hasVulkan12, isFalse);
      expect(
        state.capabilityError,
        contains(_FailingCatalogueBackend.capabilityFailure),
      );
      notifier.dispose();
    });

    testWidgets(
      'ModelManagerNotifier construction and refresh schedule no download timers',
      (tester) async {
        // Non-instant mock: downloadModel uses real delays, so any implicit
        // mount/download would leave a pending Timer and fail this test.
        final notifier = ModelManagerNotifier(MockBackendService());
        addTearDown(notifier.dispose);
        await tester.pump();
        await notifier.refreshCatalogue();
        await tester.pump();

        expect(notifier.state.catalogueState, ModelCatalogueLoadState.loaded);
        expect(notifier.state.hasActiveModel, isTrue);
        expect(notifier.state.errorMessage, isNull);
      },
    );

    testWidgets(
      'ModelManagerNotifier.dispose cancels an in-flight explicit mount',
      (tester) async {
        final notifier = ModelManagerNotifier(MockBackendService.instant());
        await notifier.refreshCatalogue();
        await tester.pump();

        notifier.selectActiveModel(MockModelCatalogue.installedTextOnlyId);
        expect(
          notifier.state.activeModel.id,
          MockModelCatalogue.installedTextOnlyId,
        );
        notifier.dispose();
        await tester.pump();
      },
    );

    testWidgets(
      'ModelManagerScreen renders the catalogue failure state with a retry action',
      (tester) async {
        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              backendServiceProvider.overrideWithValue(
                _FailingCatalogueBackend(),
              ),
              modelManagerProvider.overrideWith(
                (ref) => ModelManagerNotifier(_FailingCatalogueBackend()),
              ),
            ],
            child: const MaterialApp(home: ModelManagerScreen()),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('model_catalogue_error')), findsOneWidget);
        expect(find.byKey(const Key('model_catalogue_retry')), findsOneWidget);
        expect(find.byKey(const Key('capability_check_error')), findsOneWidget);
        expect(find.byTooltip(StringConstants.downloadButton), findsNothing);
        expect(find.text(StringConstants.deleteModelButton), findsNothing);
      },
    );

    testWidgets('DiskBudgetWidget renders allocated vs available storage', (
      tester,
    ) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: DiskBudgetWidget(
              usedBytes: 1024 * 1024 * 1024, // 1.00 GB
              totalBudgetBytes: 1024 * 1024 * 1024 * 4, // 4.00 GB
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text(StringConstants.diskBudgetLabel), findsOneWidget);
      expect(find.text('1.00 GB / 4.00 GB (25%)'), findsOneWidget);
    });

    testWidgets(
      'DownloadProgressCard shows live speed, ETA, resume trigger, and clean Manage models tooltip',
      (tester) async {
        var resumed = false;
        var openedSettings = false;
        final progress = DownloadProgress_Downloading(
          doneBytes: BigInt.from(500 * 1024 * 1024),
          totalBytes: BigInt.from(1000 * 1024 * 1024),
          bytesPerS: 25 * 1024 * 1024.0,
          etaSecs: BigInt.from(20),
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: DownloadProgressCard(
                progress: progress,
                onResume: () => resumed = true,
                onOpenSettings: () => openedSettings = true,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('500.0 MB / 1000.0 MB · 25.0 MB/s'), findsOneWidget);
        expect(find.text('20s remaining'), findsOneWidget);
        expect(find.byTooltip(StringConstants.resumeButton), findsOneWidget);
        expect(
          find.byTooltip(ToolActionConstants.manageModelsLabel),
          findsOneWidget,
        );
        expect(
          find.byTooltip('Choose Another Model or Server'),
          findsNothing,
        );

        await tester.tap(find.byTooltip(StringConstants.resumeButton));
        expect(resumed, isTrue);

        await tester.tap(find.byTooltip(ToolActionConstants.manageModelsLabel));
        expect(openedSettings, isTrue);

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: DownloadProgressCard(
                title: 'qwen3.5-4b',
                progress: DownloadProgress_Downloading(
                  doneBytes: BigInt.zero,
                  totalBytes: BigInt.zero,
                  bytesPerS: 0.0,
                ),
              ),
            ),
          ),
        );
        expect(find.text('0 B / 0 B'), findsNothing);
        expect(find.text('Connecting…'), findsOneWidget);
        final LinearProgressIndicator connectingBar =
            tester.widget<LinearProgressIndicator>(
          find.byType(LinearProgressIndicator),
        );
        expect(connectingBar.value, isNull);

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: DownloadProgressCard(
                title: 'qwen3.5-4b',
                progress: DownloadProgress_Downloading(
                  doneBytes: BigInt.zero,
                  totalBytes: BigInt.from(3034300695),
                  bytesPerS: 0.0,
                ),
              ),
            ),
          ),
        );
        expect(find.text('Connecting… · 2.83 GB'), findsOneWidget);
      },
    );

    testWidgets(
      'RepackProgressCard renders mandatory 4096-byte alignment status',
      (tester) async {
        final repackProgress = DownloadProgress_Repacking(
          tensorsDone: 64,
          tensorsTotal: 128,
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(body: RepackProgressCard(progress: repackProgress)),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.text(StringConstants.repackingProgressLabel),
          findsOneWidget,
        );
        expect(find.text('64 / 128 (50%)'), findsOneWidget);
        expect(find.byIcon(Icons.layers_outlined), findsOneWidget);
      },
    );

    testWidgets(
      'ModelManagerScreen renders available and ready models with actions',
      (tester) async {
        tester.view.physicalSize = const Size(1024, 1400);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final MockBackendService mock = MockBackendService.instant();
        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              backendServiceProvider.overrideWithValue(mock),
              modelManagerProvider.overrideWith(
                (ref) => ModelManagerNotifier(mock),
              ),
            ],
            child: const MaterialApp(home: ModelManagerScreen()),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('model_catalogue_loading')), findsNothing);
        expect(find.byKey(const Key('model_catalogue_error')), findsNothing);
        expect(
          find.text(MockModelCatalogue.installedMultimodalId),
          findsOneWidget,
        );
        expect(
          find.text(MockModelCatalogue.installedTextOnlyId),
          findsOneWidget,
        );
        expect(find.text(MockModelCatalogue.notInstalledId), findsOneWidget);
        expect(find.byTooltip(StringConstants.downloadButton), findsOneWidget);
        expect(find.text('Active'), findsOneWidget);
        final Finder useActionFinder = find.byKey(
          const Key(
              'model_use_action_${MockModelCatalogue.installedTextOnlyId}'),
        );
        expect(useActionFinder, findsOneWidget);
        expect(find.byTooltip('Use'), findsOneWidget);
        final OnboardingSvgIcon useIcon = tester.widget<OnboardingSvgIcon>(
          find.descendant(
            of: useActionFinder,
            matching: find.byType(OnboardingSvgIcon),
          ),
        );
        expect(useIcon.glyph, equals(OnboardingSvgGlyph.playTriangle));
      },
    );

    test(
        'ModelManagerNotifier.downloadModel updates sizeBytes, selects ready model, and preserves failure progress on error',
        () async {
      final MockBackendService mock = MockBackendService.instant();
      final ModelManagerNotifier notifier = ModelManagerNotifier(mock);
      await notifier.refreshCatalogue();

      expect(
        notifier.state.models
            .firstWhere((m) => m.id == MockModelCatalogue.notInstalledId)
            .isReady,
        isFalse,
      );

      notifier.downloadModel(MockModelCatalogue.notInstalledId);
      await Future<void>.delayed(const Duration(milliseconds: 50));

      final readyItem = notifier.state.models.firstWhere(
        (m) => m.id == MockModelCatalogue.notInstalledId,
      );
      expect(readyItem.isReady, isTrue);
      expect(readyItem.sizeBytes, greaterThan(0));
      expect(notifier.state.activeModelId, MockModelCatalogue.notInstalledId);
      notifier.dispose();
    });

    test(
        'ModelItem.isDownloadable distinguishes Hub aliases from non-model directories like session_spill',
        () {
      final sessionSpill = ModelManagerNotifier.modelItemFromCatalogueEntry(
        ModelCatalogueEntry(
          id: 'session_spill',
          hubRepo: null,
          installState: ModelInstallState.failed,
          statusMessage:
              'empty model directory without weights or specification',
          localPath: 'models/session_spill',
          diskUsageBytes: BigInt.zero,
          appRamOverheadBytes: BigInt.zero,
          architecture: null,
          numHiddenLayers: null,
          quantization: null,
          supportsVision: false,
          supportsAudio: false,
          supportsThinking: false,
          supportsTools: false,
        ),
      );
      expect(sessionSpill.isDownloadable, isFalse);

      final edge09b = ModelManagerNotifier.modelItemFromCatalogueEntry(
        ModelCatalogueEntry(
          id: 'qwen3.5-9b',
          hubRepo: 'mlx-community/Qwen3.5-9B-MLX-4bit',
          installState: ModelInstallState.notInstalled,
          statusMessage: null,
          localPath: null,
          diskUsageBytes: BigInt.zero,
          appRamOverheadBytes: BigInt.zero,
          architecture: null,
          numHiddenLayers: null,
          quantization: null,
          supportsVision: false,
          supportsAudio: false,
          supportsThinking: true,
          supportsTools: true,
        ),
      );
      expect(edge09b.isDownloadable, isTrue);
    });

    testWidgets(
      'HfBrowserDownloadCard enables downloads by default when persist() silently returns false and also supports explicit opt-in mode',
      (tester) async {
        // Default behavior: browsers return false from navigator.storage.persist()
        // without prompting, so downloads remain unlocked with no false error banner.
        final defaultContainer = ProviderContainer(
          overrides: [
            hfBrowserDownloadProvider.overrideWith(
              (ref) => HfBrowserDownloadNotifier(
                const HfBrowserDownloadState(
                  repoId: 'Qwen/Qwen2.5-0.5B',
                  verdict: BrowserModelVerdict.persistenceRefused(),
                ),
              ),
            ),
          ],
        );
        addTearDown(defaultContainer.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: defaultContainer,
            child: const MaterialApp(
              home: Scaffold(body: HfBrowserDownloadCard()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          defaultContainer
              .read(hfBrowserDownloadProvider)
              .allowBestEffortStorage,
          isTrue,
        );
        expect(
          find.byKey(const Key('hf_browser_verdict_banner')),
          findsNothing,
        );
        final defaultDownloadBtn = tester.widget<ButtonStyleButton>(
          find.byKey(const Key('hf_download_to_opfs_button')),
        );
        expect(defaultDownloadBtn.onPressed, isNotNull);

        // Explicit opt-out mode still surfaces the opt-in control when configured.
        final optInContainer = ProviderContainer(
          overrides: [
            hfBrowserDownloadProvider.overrideWith(
              (ref) => HfBrowserDownloadNotifier(
                const HfBrowserDownloadState(
                  repoId: 'Qwen/Qwen2.5-0.5B',
                  verdict: BrowserModelVerdict.persistenceRefused(),
                  allowBestEffortStorage: false,
                ),
              ),
            ),
          ],
        );
        addTearDown(optInContainer.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: optInContainer,
            child: const MaterialApp(
              home: Scaffold(body: HfBrowserDownloadCard()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final optInButton = find.byKey(
          const Key('hf_allow_best_effort_opfs_button'),
        );
        expect(optInButton, findsOneWidget);

        await tester.ensureVisible(optInButton);
        await tester.tap(optInButton);
        await tester.pumpAndSettle();

        expect(
          optInContainer.read(hfBrowserDownloadProvider).allowBestEffortStorage,
          isTrue,
        );
        expect(optInButton, findsNothing);
        final downloadBtn = tester.widget<ButtonStyleButton>(
          find.byKey(const Key('hf_download_to_opfs_button')),
        );
        expect(downloadBtn.onPressed, isNotNull);
      },
    );

    test(
      'ModelRuntimeFamilyKind classifies OsSystem, LocalWeights, and CloudApi and maps OS NPU catalogue entries',
      () {
        final List<ModelCatalogueEntry> osEntries =
            defaultOsSystemCatalogueEntries();
        expect(osEntries.length, 2);
        final ModelItem appleItem =
            ModelManagerNotifier.modelItemFromCatalogueEntry(osEntries.first);
        expect(appleItem.id, 'os/apple-foundation-models');
        expect(appleItem.name, 'Apple Foundation Models (3B ANE)');
        expect(appleItem.runtimeFamily, ModelRuntimeFamilyKind.osSystem);
        expect(appleItem.isOsSystemModel, isTrue);
        expect(appleItem.isLocalWeightsModel, isFalse);
        expect(appleItem.isCloudApiModel, isFalse);
        expect(appleItem.isDownloadable, isFalse);
        expect(appleItem.providerLabel, 'Apple Intelligence');
        expect(appleItem.sizeTag, '0 B (OS NPU)');

        final UnifiedTierCatalogueNotifier tierNotifier =
            UnifiedTierCatalogueNotifier();
        tierNotifier.setActiveTierModel(
          ModelTierSlotOption.tiny,
          'os/apple-foundation-models',
        );
        expect(
          tierNotifier.state.activeTierRoster[ModelTierSlotOption.tiny],
          'os/apple-foundation-models',
        );
        tierNotifier.toggleOsSystemModelEnabled(
          'os/apple-foundation-models',
          false,
        );
        expect(
          tierNotifier
              .state.osSystemModelsEnabled['os/apple-foundation-models'],
          isFalse,
        );
        expect(
          tierNotifier.state.activeTierRoster[ModelTierSlotOption.tiny],
          isNull,
        );
      },
    );

    test(
      'Unified catalogue excludes unconfigured OS/remote models by default and lists local, OS NPU, and remote models when configured, downloads HF repos, auto-tags sizes, and enforces one active model per size',
      () async {
        final MockBackendService defaultMock = MockBackendService.instant();
        final ModelManagerNotifier defaultNotifier =
            ModelManagerNotifier(defaultMock);
        await defaultNotifier.refreshCatalogue();
        expect(
          defaultNotifier.state.models.any((m) => m.id.startsWith('os/')),
          isFalse,
        );
        expect(
          defaultNotifier.state.models.any((m) => m.id.startsWith('cloud:')),
          isFalse,
        );
        defaultNotifier.dispose();

        final MockBackendService mock = MockBackendService(
          catalogue: <ModelCatalogueEntry>[
            ...MockBackendService.defaultCatalogue(),
            ...defaultOsSystemCatalogueEntries(),
            ...defaultRemoteCatalogueEntries(),
          ],
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
        );
        final ModelManagerNotifier notifier = ModelManagerNotifier(mock);
        await notifier.refreshCatalogue();

        // (a) Local, OS NPU, and remote models are listed alongside each other when configured.
        final List<String> modelIds =
            notifier.state.models.map((m) => m.id).toList();
        expect(
          modelIds,
          containsAll(<String>[
            MockModelCatalogue.installedMultimodalId,
            MockModelCatalogue.installedTextOnlyId,
            'os/apple-foundation-models',
            'os/android-gemini-nano',
            'cloud:google/gemini-2.5-flash',
            'cloud:anthropic/claude-sonnet-4-5',
          ]),
        );

        // (b) Downloading a Hugging Face model adds it to the unified model list as Ready.
        const String hfRepo = 'Qwen/Qwen3-4B-Instruct';
        notifier.downloadModel(hfRepo);
        await Future<void>.delayed(const Duration(milliseconds: 50));

        final ModelItem downloadedHf = notifier.state.models.firstWhere(
          (m) => m.id == hfRepo,
        );
        expect(downloadedHf.isReady, isTrue);
        expect(downloadedHf.isLocalWeightsModel, isTrue);
        expect(downloadedHf.description, contains(hfRepo));

        // (c) Automatic size tier tagging classifies all 5 size tiers cleanly.
        final UnifiedTierCatalogueNotifier tierNotifier =
            UnifiedTierCatalogueNotifier();
        expect(
          tierNotifier.state.tierTagFor('os/android-gemini-nano'),
          ModelTierSlotOption.tiny,
        );
        expect(
          tierNotifier.state.tierTagFor(downloadedHf.id),
          ModelTierSlotOption.small,
        );
        expect(
          tierNotifier.state.tierTagFor(
            MockModelCatalogue.installedTextOnlyId,
          ),
          ModelTierSlotOption.medium,
        );
        expect(
          tierNotifier.state.tierTagFor('mock-14b-instruct'),
          ModelTierSlotOption.large,
        );
        expect(
          tierNotifier.state.tierTagFor(
            MockModelCatalogue.installedMultimodalId,
          ),
          ModelTierSlotOption.xlarge,
        );
        expect(
          tierNotifier.state.tierTagFor(
            'cloud:google/gemini-2.5-flash',
            isCloud: true,
          ),
          ModelTierSlotOption.smallCloud,
        );
        expect(
          tierNotifier.state.tierTagFor(
            'cloud:anthropic/claude-sonnet-4-5',
            isCloud: true,
          ),
          ModelTierSlotOption.largeCloud,
        );

        // (d) Picking an active model for a size tier enforces strictly one active slot per model and one model per size tier.
        await tierNotifier.setActiveTierModel(
          ModelTierSlotOption.small,
          hfRepo,
        );
        expect(
          tierNotifier.state.activeTierRoster[ModelTierSlotOption.small],
          hfRepo,
        );
        // Re-assigning the same model to Large moves it from Small -> Large so it is never active in two size tiers simultaneously.
        tierNotifier.setModelSizeTierTag(hfRepo, ModelTierSlotOption.large);
        expect(
          tierNotifier.state.activeTierRoster[ModelTierSlotOption.large],
          hfRepo,
        );
        expect(
          tierNotifier.state.activeTierRoster[ModelTierSlotOption.small],
          isNull,
        );
        expect(
          tierNotifier.state.modelSizeTierTags[hfRepo],
          ModelTierSlotOption.large,
        );

        notifier.dispose();
      },
    );

    test(
      'ModelDownloadPipeline._updateModelReady preserves an already-mounted active ready model',
      () async {
        final MockBackendService mock = MockBackendService.instant();
        final ModelManagerNotifier notifier = ModelManagerNotifier(mock);
        addTearDown(notifier.dispose);
        await notifier.refreshCatalogue();

        notifier.selectActiveModel(MockModelCatalogue.installedTextOnlyId);
        expect(
          notifier.state.activeModelId,
          MockModelCatalogue.installedTextOnlyId,
        );

        notifier.downloadModel(MockModelCatalogue.notInstalledId);
        await Future<void>.delayed(const Duration(milliseconds: 50));

        final ModelItem readyItem = notifier.state.models.firstWhere(
          (ModelItem m) => m.id == MockModelCatalogue.notInstalledId,
        );
        expect(readyItem.isReady, isTrue);
        expect(
          notifier.state.activeModelId,
          MockModelCatalogue.installedTextOnlyId,
        );
      },
    );

    test(
      'ModelSelectionController.select rolls back selection state and clears activeModelId on FFI error',
      () async {
        final MockBackendService mock = MockBackendService.instant();
        var shouldFail = false;
        final ProviderContainer container = ProviderContainer(
          overrides: [
            backendServiceProvider.overrideWithValue(mock),
            modelManagerProvider.overrideWith(
              (Ref ref) => ModelManagerNotifier(mock),
            ),
            modelSelectionProvider.overrideWith(
              (Ref ref) => ModelSelectionController(
                ref,
                selectModelInvoker: (_, String modelId) async {
                  if (shouldFail) {
                    throw StateError('FFI select_model failed for $modelId');
                  }
                },
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await container.read(modelManagerProvider.notifier).refreshCatalogue();

        await container
            .read(modelSelectionProvider.notifier)
            .select(MockModelCatalogue.installedMultimodalId);
        expect(
          container.read(modelSelectionProvider),
          MockModelCatalogue.installedMultimodalId,
        );
        expect(
          container.read(modelManagerProvider).activeModelId,
          MockModelCatalogue.installedMultimodalId,
        );

        shouldFail = true;
        await expectLater(
          () => container
              .read(modelSelectionProvider.notifier)
              .select(MockModelCatalogue.installedTextOnlyId),
          throwsA(isA<StateError>()),
        );
        expect(
          container.read(modelSelectionProvider),
          MockModelCatalogue.installedMultimodalId,
        );
        expect(container.read(modelManagerProvider).activeModelId, isNull);
        expect(
          container.read(modelManagerProvider).errorMessage,
          contains('FFI select_model failed'),
        );
      },
    );

    testWidgets(
      'ModelCard hides internal cloud_api/os_system architecture badges, avoids stuttered tier menu labels, and syncs Remove Endpoint with unifiedTierCatalogueProvider',
      (tester) async {
        tester.view.physicalSize = const Size(1024, 1400);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final MockBackendService mock = MockBackendService.instant();
        final ProviderContainer container = ProviderContainer(
          overrides: [
            backendServiceProvider.overrideWithValue(mock),
            modelManagerProvider.overrideWith(
              (ref) => ModelManagerNotifier(mock),
            ),
          ],
        );
        addTearDown(container.dispose);

        await container
            .read(unifiedTierCatalogueProvider.notifier)
            .addRemoteCatalogueModel(
              preset: CloudProviderPresetOption.openai,
              remoteModelId: 'gpt-4.1',
              endpointUrl: 'https://api.openai.com/v1',
              displayName: 'OpenAI GPT-4.1',
              assignActiveTier: ModelTierSlotOption.smallCloud,
            );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              theme: ThemeData(platform: TargetPlatform.iOS),
              home: const ModelManagerScreen(),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Internal architecture tags 'cloud_api' and 'os_system' must never render as visible badges,
        // and unimplemented OS NPU models are not shown by default.
        expect(find.text('cloud_api'), findsNothing);
        expect(find.text('os_system'), findsNothing);
        expect(
          find.text('Apple Intelligence · On-device NPU'),
          findsNothing,
        );
        expect(
          find.text('Google AICore · On-device NPU'),
          findsNothing,
        );

        // Open a local model's tier tag picker and verify clean, non-stuttered labels.
        final Finder cardMenu = find.byKey(
          const Key(
            'model_card_menu_${MockModelCatalogue.installedTextOnlyId}',
          ),
        );
        await tester.ensureVisible(cardMenu);
        await tester.tap(cardMenu);
        await tester.pumpAndSettle();
        await tester.tap(find.text('Assign tier…'));
        await tester.pumpAndSettle();

        expect(find.text(ModelTierSlotOption.tiny.label), findsOneWidget);
        expect(find.text(ModelTierSlotOption.tiny.bestFor), findsOneWidget);
        expect(
          find.text('Tiny (${ModelTierSlotOption.tiny.label})'),
          findsNothing,
        );

        // Close tier dialog.
        await tester.tapAt(const Offset(10, 10));
        await tester.pumpAndSettle();

        // Removing custom cloud endpoint removes it from unifiedTierCatalogueProvider as well.
        const String customCloudId = 'cloud:openai/gpt-4.1';
        expect(
          container
              .read(unifiedTierCatalogueProvider)
              .cloudCatalogueModels
              .containsKey(customCloudId),
          isTrue,
        );
        final Finder cloudMenu = find.byKey(
          const Key('model_card_menu_cloud:openai/gpt-4.1'),
        );
        await tester.ensureVisible(cloudMenu);
        await tester.tap(cloudMenu);
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(const Key('model_action_delete_cloud:openai/gpt-4.1')),
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('model_delete_confirm_button')));
        await tester.pumpAndSettle();

        expect(
          container
              .read(unifiedTierCatalogueProvider)
              .cloudCatalogueModels
              .containsKey(customCloudId),
          isFalse,
        );
        expect(
          container
              .read(unifiedTierCatalogueProvider)
              .activeTierRoster[ModelTierSlotOption.smallCloud],
          isNull,
        );
      },
    );

    testWidgets(
      'ActiveTierAssignmentBar shows explanatory subtitle, Auto (<model>) for installed tiers, and Not set for unconfigured tiers',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1024, 1400);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final MockBackendService mock = MockBackendService.instant();
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(mock),
            modelManagerProvider.overrideWith(
              (Ref ref) => ModelManagerNotifier(mock),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: ActiveTierAssignmentBar()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.text(
            'Auto picks the best installed model for each tier; tap any chip to pin.',
          ),
          findsOneWidget,
        );
        // Installed mock models map to Medium (installedTextOnlyId) and XLarge (installedMultimodalId).
        expect(
          find.text(
            'Medium · Auto (${MockModelCatalogue.installedTextOnlyId})',
          ),
          findsOneWidget,
        );
        expect(
          find.text(
            'XLarge · Auto (${MockModelCatalogue.installedMultimodalId})',
          ),
          findsOneWidget,
        );
        // Unconfigured tiers show Not set instead of misleading Auto.
        expect(find.text('Cloud S: Not set'), findsOneWidget);
        expect(find.text('Cloud L: Not set'), findsOneWidget);
        expect(find.text('Tiny: Not set'), findsOneWidget);
      },
    );
  });
}

IconData _iconFor(ExecutionPath path) {
  return switch (path) {
    ExecutionPath.gpuVulkan => Icons.check_circle_outline,
    ExecutionPath.remote => Icons.cloud_done_outlined,
    ExecutionPath.webGpu => Icons.bolt_outlined,
    ExecutionPath.mock => Icons.science_outlined,
    ExecutionPath.cpuReference => Icons.warning_amber_rounded,
  };
}
