import 'dart:async';
import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_io.dart'
    as ffi_bridge;
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/presentation/empty_chat_view.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/chat/providers/turn_queue_provider.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/presentation/onboarding_wizard_modal.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/test_catalogue_fixtures.dart';
import '../../support/test_fonts.dart';

class _SpyBackendService extends MockBackendService {
  final List<String> downloadedModelIds = <String>[];
  int sendCallCount = 0;

  _SpyBackendService({required List<ModelCatalogueEntry> catalogue})
      : super(
          catalogue: catalogue,
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
        );

  @override
  Stream<DownloadProgress> downloadModel(String id) {
    downloadedModelIds.add(id);
    return super.downloadModel(id);
  }

  @override
  Stream<TurnEvent> send(String conv, UserInput input) {
    sendCallCount += 1;
    return super.send(conv, input);
  }
}

List<ModelCatalogueEntry> _buildUninstalledCatalogue() => <ModelCatalogueEntry>[
      ModelCatalogueEntry(
        id: 'edge0-35b',
        hubRepo: 'Edge0/Edge0-35B-A3B-preview',
        installState: ModelInstallState.notInstalled,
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
        installState: ModelInstallState.notInstalled,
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
        id: 'qwen3.5-0.8b',
        hubRepo: 'mlx-community/Qwen3.5-0.8B-MLX-4bit',
        installState: ModelInstallState.notInstalled,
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
      ModelCatalogueEntry(
        id: 'qwen3.5-4b',
        hubRepo: 'mlx-community/Qwen3.5-4B-MLX-4bit',
        installState: ModelInstallState.notInstalled,
        statusMessage: null,
        localPath: null,
        diskUsageBytes: BigInt.from(2650000000),
        appRamOverheadBytes: BigInt.zero,
        architecture: 'qwen3',
        numHiddenLayers: BigInt.from(36),
        quantization: null,
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsTools: true,
      ),
      ...defaultOsSystemCatalogueEntries(),
      ...defaultRemoteCatalogueEntries(),
    ];

void main() {
  group('L147.B.1 First-run consolidation & zero-model guard', () {
    testWidgets(
      '1. EmptyChatView recommends qwen3.5-4b by default (or qwen3.5-0.8b on <6GB / edge0-8b on >=12GB) and offers Tiny, Medium, and Large quick-download chips',
      (WidgetTester tester) async {
        final _SpyBackendService backend = _SpyBackendService(
          catalogue: _buildUninstalledCatalogue(),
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

        final Element element = tester.element(find.byType(EmptyChatView));
        final ProviderContainer container = ProviderScope.containerOf(element);
        final ModelManagerState modelState =
            container.read(modelManagerProvider);

        expect(modelState.hasActiveModel, isFalse);
        expect(
          container.read(settingsProvider).hasCompletedOnboarding,
          isFalse,
          reason:
              'Unconfigured default OS/Cloud catalogue entries must never cause onboarding to break early on startup',
        );
        expect(
          modelState.models.first.id,
          equals('edge0-35b'),
          reason:
              'Even when edge0-35b is first in the catalogue list, EmptyChatView must not pick it',
        );

        expect(
          find.byKey(const Key('empty_chat_download_model_qwen3.5-4b')),
          findsOneWidget,
        );
        expect(
          find.text('Download Qwen 3.5 4B'),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('empty_chat_download_model_edge0-35b')),
          findsNothing,
        );
        expect(
          find.byKey(const Key('empty_chat_open_models_button')),
          findsOneWidget,
        );
        expect(find.text('All models'), findsOneWidget);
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

        // Verify hardware-aware overrides (< 6 GB -> qwen3.5-0.8b, >= 12 GB -> edge0-8b)
        final ModelItem lowRamModel = EmptyChatView.resolveRecommendedModel(
          modelState,
          probe: const ffi_bridge.HardwareProbeResult(
            gpuOrNpuName: 'CPU',
            availableVramMib: 1024,
            availableRamMib: 3500,
            totalRamMib: 4096,
            recommendedModelPreset: 'qwen3.5-0.8b',
            hardwareTier: 'class_s_streaming',
          ),
        );
        expect(lowRamModel.id, equals('qwen3.5-0.8b'));

        final ModelItem highRamModel = EmptyChatView.resolveRecommendedModel(
          modelState,
          probe: const ffi_bridge.HardwareProbeResult(
            gpuOrNpuName: 'Metal',
            availableVramMib: 8192,
            availableRamMib: 14000,
            totalRamMib: 16384,
            recommendedModelPreset: 'edge0-8b-q4',
            hardwareTier: 'class_r_resident',
          ),
        );
        expect(highRamModel.id, equals('edge0-8b'));
      },
    );

    testWidgets(
      '2. Tapping 1-click download button on EmptyChatView triggers downloadModel(qwen3.5-4b) and completing download marks hasCompletedOnboarding == true',
      (WidgetTester tester) async {
        final _SpyBackendService backend = _SpyBackendService(
          catalogue: _buildUninstalledCatalogue(),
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

        final Element element = tester.element(find.byType(EmptyChatView));
        final ProviderContainer container = ProviderScope.containerOf(element);
        expect(
            container.read(settingsProvider).hasCompletedOnboarding, isFalse);

        await tester.tap(
          find.byKey(const Key('empty_chat_download_model_qwen3.5-4b')),
        );
        await tester.pumpAndSettle();

        expect(backend.downloadedModelIds, equals(<String>['qwen3.5-4b']));
        expect(container.read(modelManagerProvider).hasActiveModel, isTrue);
        expect(container.read(settingsProvider).hasCompletedOnboarding, isTrue);
      },
    );

    testWidgets(
      '3. When hasActiveModel == false and no remote/cloud model is configured, submitting in ChatComposer does NOT dispatch a turn and opens OnboardingWizardModal',
      (WidgetTester tester) async {
        final _SpyBackendService backend = _SpyBackendService(
          catalogue: _buildUninstalledCatalogue(),
        );
        final List<String> submittedTexts = <String>[];

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(backend),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 0,
                  onSubmit: (String text) {
                    submittedTexts.add(text);
                  },
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Element element = tester.element(find.byType(ChatComposer));
        final ProviderContainer container = ProviderScope.containerOf(element);
        expect(container.read(modelManagerProvider).hasActiveModel, isFalse);

        // Composer shows actionable zero-model hint text.
        expect(find.text(kZeroModelGuardPrompt), findsOneWidget);

        // Enter a prompt and tap send in ChatComposer.
        await tester.enterText(
          find.byKey(const Key('chat_composer_text_field')),
          'Hello world without a model',
        );
        await tester.pump();

        await tester.tap(
          find.byKey(const Key('composer_send_multimodal_button')),
        );
        await tester.pumpAndSettle();

        // Turn must NOT be dispatched to backend; prompt is queued and OnboardingWizardModal opens instead.
        expect(submittedTexts, isEmpty);
        expect(backend.sendCallCount, equals(0));
        expect(container.read(chatProvider).messages, isEmpty);
        expect(
          container
              .read(turnQueueProvider)
              .items
              .map((QueuedMessageItem i) => i.promptText),
          equals(<String>['Hello world without a model']),
        );
        expect(find.byType(OnboardingWizardModal), findsOneWidget);

        // Dismiss modal and verify hasCompletedOnboarding is still false, interruptAndSendNow is blocked, and direct ChatNotifier.sendMessage is also guarded.
        Navigator.of(element).pop();
        await tester.pumpAndSettle();
        expect(
          container.read(settingsProvider).hasCompletedOnboarding,
          isFalse,
        );

        final String queuedId =
            container.read(turnQueueProvider).items.first.queueId;
        await container
            .read(turnQueueProvider.notifier)
            .interruptAndSendNow(queuedId);
        await tester.pump();
        expect(
          container.read(turnQueueProvider).items.length,
          equals(1),
          reason:
              'interruptAndSendNow must refuse to dequeue or send while no model is ready',
        );
        expect(backend.sendCallCount, equals(0));

        await container
            .read(chatProvider.notifier)
            .sendMessage('Direct programmatic send attempt', const []);
        await tester.pump();

        expect(backend.sendCallCount, equals(0));
        expect(container.read(chatProvider).messages, isEmpty);
        expect(
          container.read(chatProvider).errorMessage,
          equals(kZeroModelGuardPrompt),
        );
      },
    );

    test(
      '4. welcome_onboarding_screen.dart and first_run_hero_card.dart no longer exist on disk',
      () {
        final File welcomeOnboardingFile = File(
          'lib/src/features/settings/presentation/welcome_onboarding_screen.dart',
        );
        final File firstRunHeroCardFile = File(
          'lib/src/features/chat/presentation/widgets/first_run_hero_card.dart',
        );

        expect(
          welcomeOnboardingFile.existsSync(),
          isFalse,
          reason: 'welcome_onboarding_screen.dart must be deleted',
        );
        expect(
          firstRunHeroCardFile.existsSync(),
          isFalse,
          reason: 'first_run_hero_card.dart must be deleted',
        );
      },
    );

    test(
      '5. selectActiveModel rejects un-downloaded models and requires download first',
      () async {
        final _SpyBackendService backend = _SpyBackendService(
          catalogue: _buildUninstalledCatalogue(),
        );
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
        );
        addTearDown(container.dispose);

        final ModelManagerNotifier notifier =
            container.read(modelManagerProvider.notifier);
        await notifier.refreshCatalogue();

        expect(container.read(modelManagerProvider).hasActiveModel, isFalse);

        // Attempting to select an un-downloaded model must fail and NOT set activeModelId.
        notifier.selectActiveModel('qwen3.5-4b');
        expect(container.read(modelManagerProvider).activeModelId, isNull);
        expect(container.read(modelManagerProvider).hasActiveModel, isFalse);
        expect(
          container.read(modelManagerProvider).errorMessage,
          contains('must be downloaded before it can be selected'),
        );
      },
    );

    testWidgets(
      '6. OnboardingWizardModal dialog requires model download before Start Chatting is enabled and updates reactively',
      (WidgetTester tester) async {
        final _SpyBackendService backend = _SpyBackendService(
          catalogue: _buildUninstalledCatalogue(),
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(backend),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 0,
                  onSubmit: (_) {},
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Element element = tester.element(find.byType(ChatComposer));
        final ProviderContainer container = ProviderScope.containerOf(element);

        // Trigger zero-model guard to open OnboardingWizardModal.
        await tester.enterText(
          find.byKey(const Key('chat_composer_text_field')),
          'Trigger onboarding modal',
        );
        await tester.pump();
        await tester.tap(
          find.byKey(const Key('composer_send_multimodal_button')),
        );
        await tester.pumpAndSettle();

        expect(find.byType(OnboardingWizardModal), findsOneWidget);
        expect(
          container
              .read(turnQueueProvider)
              .items
              .map((QueuedMessageItem i) => i.promptText),
          equals(<String>['Trigger onboarding modal']),
        );
        expect(backend.sendCallCount, equals(0));

        // Tapping Start Chatting before downloading must NOT close modal or complete onboarding.
        final Finder startChattingBtn = find.text('Start Chatting');
        await tester.ensureVisible(startChattingBtn);
        await tester.pumpAndSettle();
        await tester.tap(startChattingBtn);
        await tester.pumpAndSettle();

        expect(find.byType(OnboardingWizardModal), findsOneWidget);
        expect(
          container.read(settingsProvider).hasCompletedOnboarding,
          isFalse,
        );
        expect(backend.downloadedModelIds, isEmpty);

        // Now download the first-party edge0-8b model inside the modal (the
        // official tiles list `KNOWN_HUB_ALIASES`, which is first-party only).
        final Finder downloadBtn = find.byKey(
          const Key('onboarding_download_edge0_8b'),
        );
        await tester.ensureVisible(downloadBtn);
        await tester.pumpAndSettle();
        await tester.tap(downloadBtn);
        await tester.pumpAndSettle();

        expect(backend.downloadedModelIds, equals(<String>['edge0-8b']));
        expect(find.byIcon(Icons.check_circle_rounded), findsOneWidget);

        // Now Start Chatting is enabled, completes onboarding cleanly, and drains the queued prompt.
        await tester.ensureVisible(startChattingBtn);
        await tester.pumpAndSettle();
        await tester.tap(startChattingBtn);
        await tester.pumpAndSettle();

        expect(find.byType(OnboardingWizardModal), findsNothing);
        expect(container.read(modelManagerProvider).hasActiveModel, isTrue);
        expect(
          container.read(modelManagerProvider).activeModel.id,
          equals('edge0-8b'),
        );
        expect(container.read(settingsProvider).hasCompletedOnboarding, isTrue);
        expect(container.read(turnQueueProvider).items, isEmpty);
        expect(backend.sendCallCount, equals(1));
      },
    );

    testWidgets(
      '7. Submitting a prompt while a model is downloading queues the message without sending, and completing the download automatically drains the queue',
      (WidgetTester tester) async {
        final StreamController<DownloadProgress> downloadController =
            StreamController<DownloadProgress>.broadcast();
        addTearDown(downloadController.close);
        final _ControlledDownloadBackendService backend =
            _ControlledDownloadBackendService(
          catalogue: _buildUninstalledCatalogue(),
          downloadStream: downloadController.stream,
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(backend),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 0,
                  onSubmit: (_) {},
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Element element = tester.element(find.byType(ChatComposer));
        final ProviderContainer container = ProviderScope.containerOf(element);

        // Start downloading qwen3.5-4b so its status is downloading.
        container
            .read(modelManagerProvider.notifier)
            .downloadModel('qwen3.5-4b');
        downloadController.add(
          DownloadProgress.downloading(
            doneBytes: BigInt.from(500000000),
            totalBytes: BigInt.from(2650000000),
            bytesPerS: 10000000.0,
          ),
        );
        await tester.pump();
        expect(container.read(modelManagerProvider).hasActiveModel, isFalse);
        expect(
          container
              .read(modelManagerProvider)
              .models
              .any((ModelItem m) => m.id == 'qwen3.5-4b' && m.isDownloading),
          isTrue,
        );

        // Submit a prompt while download is in progress.
        await tester.enterText(
          find.byKey(const Key('chat_composer_text_field')),
          'Queued prompt during model download',
        );
        await tester.pump();
        await tester.tap(
          find.byKey(const Key('composer_send_multimodal_button')),
        );
        await tester.pump();

        // Must NOT send immediately or open OnboardingWizardModal; must enqueue in turnQueueProvider.
        expect(find.byType(OnboardingWizardModal), findsNothing);
        expect(backend.sendCallCount, equals(0));
        expect(
          container
              .read(turnQueueProvider)
              .items
              .map((QueuedMessageItem i) => i.promptText),
          equals(<String>['Queued prompt during model download']),
        );

        // Complete the download -> model becomes ready -> queued prompt automatically drains and sends!
        downloadController.add(
          DownloadProgress.ready(
            path: '/tmp/models/qwen3.5-4b',
            bytesOnDisk: BigInt.from(2650000000),
          ),
        );
        await tester.pumpAndSettle();

        expect(container.read(modelManagerProvider).hasActiveModel, isTrue);
        expect(container.read(turnQueueProvider).items, isEmpty);
        expect(backend.sendCallCount, equals(1));
        expect(
          container.read(chatProvider).messages.any(
                (m) =>
                    m.content.contains('Queued prompt during model download'),
              ),
          isTrue,
        );
      },
    );

    testWidgets(
      '8. Onboarding & EmptyChatView show live progress, Pause/Resume/Cancel controls, and allow exploring the app during background download',
      (WidgetTester tester) async {
        await loadRealTestFonts();
        tester.view.physicalSize = const Size(1100.0, 820.0);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final StreamController<DownloadProgress> downloadController =
            StreamController<DownloadProgress>.broadcast();
        addTearDown(downloadController.close);

        final _ControlledDownloadBackendService backend =
            _ControlledDownloadBackendService(
          catalogue: _buildUninstalledCatalogue(),
          downloadStream: downloadController.stream,
        );

        final GlobalKey boundaryKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(backend),
            ],
            child: RepaintBoundary(
              key: boundaryKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: Scaffold(
                  body: Column(
                    children: <Widget>[
                      const Expanded(child: EmptyChatView()),
                      ChatComposer(
                        isStreaming: false,
                        totalContextTokens: 0,
                        onSubmit: (_) {},
                        onStop: () {},
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Capture Screenshot 1: Zero-model initial state on EmptyChatView + ChatComposer.
        await _saveBoundaryScreenshot(
          tester,
          boundaryKey,
          'onboarding_1_zero_model_empty_chat.png',
        );

        final Element element = tester.element(find.byType(EmptyChatView));
        final ProviderContainer container = ProviderScope.containerOf(element);

        // User submits a prompt before any model is installed -> prompt is queued & OnboardingWizardModal opens.
        await tester.enterText(
          find.byKey(const Key('chat_composer_text_field')),
          'Explain how MoE expert routing works on Vulkan',
        );
        await tester.pump();
        await tester.tap(
          find.byKey(const Key('composer_send_multimodal_button')),
        );
        await tester.pumpAndSettle();

        expect(find.byType(OnboardingWizardModal), findsOneWidget);
        expect(
          container.read(turnQueueProvider).items.single.promptText,
          equals('Explain how MoE expert routing works on Vulkan'),
        );

        // Start downloading the first-party edge0-8b model inside OnboardingWizardModal.
        await tester.tap(
          find.byKey(const Key('onboarding_download_edge0_8b')),
        );
        downloadController.add(
          DownloadProgress.downloading(
            doneBytes: BigInt.from(2025000000),
            totalBytes: BigInt.from(4500000000),
            bytesPerS: 44564480.0,
            etaSecs: BigInt.from(56),
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 100));

        // Verify progress text, Pause/Cancel buttons, and "Explore App" button inside OnboardingWizardModal.
        expect(
          find.byKey(const Key('onboarding_pause_edge0_8b')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('onboarding_cancel_edge0_8b')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('onboarding_modal_explore_app_button')),
          findsOneWidget,
        );
        expect(find.textContaining('Downloading 45%'), findsOneWidget);

        // Capture Screenshot 2: OnboardingWizardModal during active download with Pause, Cancel, and Explore App controls.
        await _saveBoundaryScreenshot(
          tester,
          boundaryKey,
          'onboarding_2_wizard_downloading_with_controls.png',
        );

        // Tap "Explore App" to dismiss OnboardingWizardModal while download continues in the background!
        await tester.tap(
          find.byKey(const Key('onboarding_modal_explore_app_button')),
        );
        for (int i = 0; i < 6; i++) {
          await tester.pump(const Duration(milliseconds: 60));
        }

        expect(find.byType(OnboardingWizardModal), findsNothing);
        expect(
          find.byKey(const Key('empty_chat_active_download_card')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('empty_chat_queued_turns_badge')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('download_pause_button')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('download_cancel_button')),
          findsOneWidget,
        );

        // Enter a second draft prompt in the composer to visually demonstrate the active Queue Next button (schedule_send_rounded).
        await tester.enterText(
          find.byType(TextField),
          'Compare Mixture-of-Experts vs dense 8B',
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 250));
        expect(
          find.descendant(
            of: find.byType(ChatComposer),
            matching: find.byIcon(Icons.schedule_send_rounded),
          ),
          findsOneWidget,
        );

        // Capture Screenshot 3: Exploring the app during background model download with live progress card, queued prompt, and active queue-send button!
        await _saveBoundaryScreenshot(
          tester,
          boundaryKey,
          'onboarding_3_explore_app_during_download_and_queue.png',
        );
        await tester.enterText(find.byType(TextField), '');
        await tester.pump();

        // Tap Pause on the DownloadProgressCard -> transitions to paused state with Resume and Cancel buttons!
        await tester.tap(find.byKey(const Key('download_pause_button')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 100));

        final ModelItem pausedItem = container
            .read(modelManagerProvider)
            .models
            .firstWhere((ModelItem m) => m.id == 'edge0-8b');
        expect(pausedItem.isDownloading, isFalse);
        expect(pausedItem.isDownloadPaused, isTrue);
        expect(find.text('edge0-8b'), findsWidgets);
        expect(
          find.byKey(const Key('download_resume_button')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('download_cancel_button')),
          findsOneWidget,
        );

        // Capture Screenshot 4: Paused download state with Resume and Cancel controls.
        await _saveBoundaryScreenshot(
          tester,
          boundaryKey,
          'onboarding_4_download_paused_resume_or_cancel.png',
        );

        // Tap Resume -> transitions back to active downloading state.
        await tester.tap(find.byKey(const Key('download_resume_button')));
        downloadController.add(
          DownloadProgress.downloading(
            doneBytes: BigInt.from(2500000000),
            totalBytes: BigInt.from(4500000000),
            bytesPerS: 44564480.0,
            etaSecs: BigInt.from(45),
          ),
        );
        await tester.pump();
        final ModelItem resumedItem = container
            .read(modelManagerProvider)
            .models
            .firstWhere((ModelItem m) => m.id == 'edge0-8b');
        expect(resumedItem.isDownloading, isTrue);
        expect(resumedItem.isDownloadPaused, isFalse);

        // Tap Cancel -> cancels download and resets to initial Setup state.
        await tester.tap(find.byKey(const Key('download_cancel_button')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 100));

        final ModelItem cancelledItem = container
            .read(modelManagerProvider)
            .models
            .firstWhere((ModelItem m) => m.id == 'edge0-8b');
        expect(cancelledItem.isDownloading, isFalse);
        expect(cancelledItem.isDownloadPaused, isFalse);
        expect(
          find.byKey(const Key('empty_chat_active_download_card')),
          findsNothing,
        );
        // With the transfer cancelled, EmptyChatView falls back to its
        // hardware-ranked catalogue recommendation.
        expect(
          find.text('Download Qwen 3.5 4B'),
          findsOneWidget,
        );
      },
    );
  });
}

String get _kScreenshotOutputDir =>
    Platform.environment['FLM_SCREENSHOT_DIR'] ?? Directory.systemTemp.path;

Future<void> _saveBoundaryScreenshot(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String filename,
) async {
  await tester.runAsync(() async {
    final BuildContext? ctx = boundaryKey.currentContext;
    if (ctx == null) {
      return;
    }
    final RenderObject? ro = ctx.findRenderObject();
    if (ro is! RenderRepaintBoundary) {
      return;
    }
    final Directory outDir = Directory(_kScreenshotOutputDir);
    if (!outDir.existsSync()) {
      outDir.createSync(recursive: true);
    }
    final ui.Image image = await ro.toImage(pixelRatio: 1.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    if (byteData == null) {
      return;
    }
    final Uint8List pngBytes = byteData.buffer.asUint8List();
    await File('$_kScreenshotOutputDir/$filename')
        .writeAsBytes(pngBytes, flush: true);
  });
}

class _ControlledDownloadBackendService extends _SpyBackendService {
  final Stream<DownloadProgress> downloadStream;
  final Set<String> _readyModelIds = <String>{};

  _ControlledDownloadBackendService({
    required super.catalogue,
    required this.downloadStream,
  });

  @override
  Stream<DownloadProgress> downloadModel(String id) {
    downloadedModelIds.add(id);
    return downloadStream.map((DownloadProgress progress) {
      if (progress is DownloadProgress_Ready) {
        _readyModelIds.add(id);
      }
      return progress;
    });
  }

  @override
  Future<List<ModelCatalogueEntry>> listModels() async {
    final List<ModelCatalogueEntry> base = await super.listModels();
    return <ModelCatalogueEntry>[
      for (final ModelCatalogueEntry entry in base)
        if (_readyModelIds.contains(entry.id))
          ModelCatalogueEntry(
            id: entry.id,
            hubRepo: entry.hubRepo,
            installState: ModelInstallState.ready,
            statusMessage: null,
            localPath: 'models/${entry.id}',
            diskUsageBytes: entry.diskUsageBytes,
            appRamOverheadBytes: entry.appRamOverheadBytes,
            architecture: entry.architecture,
            numHiddenLayers: entry.numHiddenLayers,
            quantization: entry.quantization,
            supportsVision: entry.supportsVision,
            supportsAudio: entry.supportsAudio,
            supportsThinking: entry.supportsThinking,
            supportsTools: entry.supportsTools,
          )
        else
          entry,
    ];
  }
}
