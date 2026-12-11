import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/presentation/empty_chat_onboarding_coordinator.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_manager_screen.dart';
import 'package:ferrislm_app/src/features/model/presentation/onboarding_wizard_modal.dart';
import 'package:ferrislm_app/src/features/models/providers/model_provider.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

const String _kEdge08bModelId = 'edge0-8b';
const String _kEdge035bModelId = 'edge0-35b';
const String _kQwen354bModelId = 'qwen3.5-4b';
const String _kQwen3508bModelId = 'qwen3.5-0.8b';
const String _kAdversarialNonexistentModelId =
    'malicious-nonexistent-checkpoint';
const String _kWhitespaceModelId = '   ';
const String _kWhitespaceRemoteUrl = '   \t\n  ';
const String _kMultipleSpacesRemoteUrl = '    ';
const String _kSingleSpaceRemoteUrl = ' ';
const String _kValidRemoteUrl = 'http://127.0.0.1:8080';
const String _kEmptyWeightsDirPath = '/data/models/empty_weights_dir';
const String _kWhitespacePath = '   ';
const String _kSimulatedChecksumError = 'SHA-256 digest verification failed';
const String _kNoWeightsError =
    'Directory contains no model weights (.safetensors, .gguf)';
const String _kHubRepoQwen4b = 'mlx-community/Qwen3.5-4B-MLX-4bit';
const String _kHubRepoEdge8b = 'Edge0/Edge0-8B-A1B-preview';
const String _kHubRepoEdge35b = 'Edge0/Edge0-35B-A3B-preview';
const String _kHubRepoQwen08b = 'mlx-community/Qwen3.5-0.8B-MLX-4bit';
const String _kArchQwen = 'qwen3';
const String _kArchEdgeMoe = 'edge0_moe';

final BigInt _kBytesInflight = BigInt.from(500000000);
final BigInt _kBytesTotal = BigInt.from(4500000000);
const double _kSpeedBytesPerSec = 45000000.0;
final BigInt _kEtaSeconds = BigInt.from(25);

List<ModelCatalogueEntry> _buildUninstalledCatalogue() => <ModelCatalogueEntry>[
      ModelCatalogueEntry(
        id: _kEdge035bModelId,
        hubRepo: _kHubRepoEdge35b,
        installState: ModelInstallState.notInstalled,
        statusMessage: null,
        localPath: null,
        diskUsageBytes: BigInt.from(19250000000),
        appRamOverheadBytes: BigInt.zero,
        architecture: _kArchEdgeMoe,
        numHiddenLayers: BigInt.from(40),
        quantization: null,
        supportsVision: true,
        supportsAudio: true,
        supportsThinking: true,
        supportsTools: true,
      ),
      ModelCatalogueEntry(
        id: _kEdge08bModelId,
        hubRepo: _kHubRepoEdge8b,
        installState: ModelInstallState.notInstalled,
        statusMessage: null,
        localPath: null,
        diskUsageBytes: BigInt.from(4500000000),
        appRamOverheadBytes: BigInt.zero,
        architecture: _kArchEdgeMoe,
        numHiddenLayers: BigInt.from(32),
        quantization: null,
        supportsVision: true,
        supportsAudio: true,
        supportsThinking: true,
        supportsTools: true,
      ),
      ModelCatalogueEntry(
        id: _kQwen3508bModelId,
        hubRepo: _kHubRepoQwen08b,
        installState: ModelInstallState.notInstalled,
        statusMessage: null,
        localPath: null,
        diskUsageBytes: BigInt.from(550000000),
        appRamOverheadBytes: BigInt.zero,
        architecture: _kArchQwen,
        numHiddenLayers: BigInt.from(28),
        quantization: null,
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsTools: true,
      ),
      ModelCatalogueEntry(
        id: _kQwen354bModelId,
        hubRepo: _kHubRepoQwen4b,
        installState: ModelInstallState.notInstalled,
        statusMessage: null,
        localPath: null,
        diskUsageBytes: BigInt.from(2650000000),
        appRamOverheadBytes: BigInt.zero,
        architecture: _kArchQwen,
        numHiddenLayers: BigInt.from(36),
        quantization: null,
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsTools: true,
      ),
    ];

class _AdversarialDownloadBackendService extends MockBackendService {
  final StreamController<DownloadProgress> downloadStreamController =
      StreamController<DownloadProgress>.broadcast();
  final List<String> downloadedModelIds = <String>[];

  _AdversarialDownloadBackendService({
    required super.catalogue,
  }) : super(
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
        );

  @override
  Stream<DownloadProgress> downloadModel(String id) {
    downloadedModelIds.add(id);
    return downloadStreamController.stream;
  }
}

void main() {
  group('Onboarding Adversarial & Model Guard Security Verification', () {
    testWidgets(
      '1. Adversarial Start Button Tap: Start Chatting button is disabled when an un-downloaded model is selected and tap does not invoke callback',
      (WidgetTester tester) async {
        OnboardingPathway? invokedPathway;
        String? invokedValue;

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: OnboardingWizardModal(
                  isModelDownloaded: (String modelId) => false,
                  onComplete: (OnboardingPathway pathway, String value) {
                    invokedPathway = pathway;
                    invokedValue = value;
                  },
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder startBtnFinder = find.widgetWithText(
          FilledButton,
          StringConstants.onboardingStartChattingButton,
        );
        expect(startBtnFinder, findsOneWidget);

        final FilledButton initialButton =
            tester.widget<FilledButton>(startBtnFinder);
        expect(
          initialButton.onPressed,
          isNull,
          reason:
              'Start Chatting must be disabled when default model is un-downloaded',
        );

        await tester.tap(startBtnFinder);
        await tester.pump();

        expect(
          invokedPathway,
          isNull,
          reason: 'Callback must not be invoked on disabled button tap',
        );
        expect(invokedValue, isNull);

        for (final KnownHubAlias alias in KnownHubAliases.all) {
          final Finder radioFinder = find.byKey(
            Key('onboarding_official_model_${alias.widgetKeySuffix}'),
          );
          await tester.ensureVisible(radioFinder);
          await tester.pumpAndSettle();
          await tester.tap(radioFinder);
          await tester.pump();

          final FilledButton buttonAfterRadio =
              tester.widget<FilledButton>(startBtnFinder);
          expect(
            buttonAfterRadio.onPressed,
            isNull,
            reason:
                'Start Chatting must remain disabled when un-downloaded radio ${alias.alias} is tapped',
          );

          await tester.tap(startBtnFinder);
          await tester.pump();
          expect(invokedPathway, isNull);
          expect(invokedValue, isNull);
        }
      },
    );

    test(
      '2. Adversarial Controller Select: ModelSelectionController.select rejects un-downloaded models and does not set active model',
      () async {
        final MockBackendService backend = MockBackendService(
          catalogue: _buildUninstalledCatalogue(),
        );
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
        );
        addTearDown(container.dispose);

        await container.read(modelManagerProvider.notifier).refreshCatalogue();

        final ModelSelectionController controller =
            container.read(modelSelectionProvider.notifier);

        expect(container.read(modelSelectionProvider), isNull);
        expect(container.read(modelManagerProvider).activeModelId, isNull);
        expect(container.read(modelManagerProvider).hasActiveModel, isFalse);

        await controller.select(_kEdge08bModelId);
        expect(
          container.read(modelSelectionProvider),
          isNull,
          reason: 'ModelSelectionController must reject un-downloaded edge0-8b',
        );
        expect(
          container.read(modelManagerProvider).activeModelId,
          isNull,
          reason: 'Active model must remain null for un-downloaded edge0-8b',
        );
        expect(container.read(modelManagerProvider).hasActiveModel, isFalse);
        expect(
          container.read(modelManagerProvider).errorMessage,
          contains('must be downloaded before it can be selected'),
        );

        await controller.select(_kQwen354bModelId);
        expect(
          container.read(modelSelectionProvider),
          isNull,
          reason:
              'ModelSelectionController must reject un-downloaded qwen3.5-4b',
        );
        expect(container.read(modelManagerProvider).activeModelId, isNull);
        expect(container.read(modelManagerProvider).hasActiveModel, isFalse);

        await controller.select(_kAdversarialNonexistentModelId);
        expect(
          container.read(modelSelectionProvider),
          isNull,
          reason:
              'ModelSelectionController must reject non-existent model checkpoint',
        );
        expect(container.read(modelManagerProvider).activeModelId, isNull);
        expect(container.read(modelManagerProvider).hasActiveModel, isFalse);

        await controller.select(_kWhitespaceModelId);
        expect(container.read(modelSelectionProvider), isNull);
        expect(container.read(modelManagerProvider).activeModelId, isNull);
        expect(container.read(modelManagerProvider).hasActiveModel, isFalse);
      },
    );

    testWidgets(
      '3. Adversarial Download Failure / Cancellation: Start Chatting remains disabled and hasCompletedOnboarding remains false',
      (WidgetTester tester) async {
        final _AdversarialDownloadBackendService backend =
            _AdversarialDownloadBackendService(
          catalogue: _buildUninstalledCatalogue(),
        );
        addTearDown(backend.downloadStreamController.close);

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(backend),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: Consumer(
                  builder: (
                    BuildContext consumerContext,
                    WidgetRef ref,
                    _,
                  ) {
                    final ModelManagerState modelState =
                        ref.watch(modelManagerProvider);
                    return SingleChildScrollView(
                      child: OnboardingWizardModal(
                        isModelDownloaded: (String modelId) {
                          final String trimmed = modelId.trim().toLowerCase();
                          return modelState.models.any(
                            (ModelItem m) =>
                                m.isReady &&
                                (m.id.toLowerCase() == trimmed ||
                                    m.name.toLowerCase() == trimmed ||
                                    (m.hubRepo ?? '').toLowerCase() == trimmed),
                          );
                        },
                        isModelDownloading: (String modelId) {
                          final String trimmed = modelId.trim().toLowerCase();
                          return modelState.models.any(
                            (ModelItem m) =>
                                m.isDownloading &&
                                (m.id.toLowerCase() == trimmed ||
                                    m.name.toLowerCase() == trimmed ||
                                    (m.hubRepo ?? '').toLowerCase() == trimmed),
                          );
                        },
                        isModelDownloadPaused: (String modelId) {
                          final String trimmed = modelId.trim().toLowerCase();
                          return modelState.models.any(
                            (ModelItem m) =>
                                m.isDownloadPaused &&
                                (m.id.toLowerCase() == trimmed ||
                                    m.name.toLowerCase() == trimmed ||
                                    (m.hubRepo ?? '').toLowerCase() == trimmed),
                          );
                        },
                        onDownloadModel: (String modelId) {
                          ref
                              .read(modelManagerProvider.notifier)
                              .downloadModel(modelId);
                        },
                        onCancelDownload: (String modelId) {
                          unawaited(
                            ref
                                .read(modelManagerProvider.notifier)
                                .cancelDownload(modelId),
                          );
                        },
                        onComplete: (
                          OnboardingPathway pathway,
                          String value,
                        ) {
                          ref
                              .read(settingsProvider.notifier)
                              .completeOnboarding();
                        },
                      ),
                    );
                  },
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Element element = tester.element(
          find.byType(OnboardingWizardModal),
        );
        final ProviderContainer container = ProviderScope.containerOf(element);

        expect(
          container.read(settingsProvider).hasCompletedOnboarding,
          isFalse,
        );

        final Finder startBtnFinder = find.widgetWithText(
          FilledButton,
          StringConstants.onboardingStartChattingButton,
        );
        expect(
          tester.widget<FilledButton>(startBtnFinder).onPressed,
          isNull,
        );

        // The official tiles list first-party flagship aliases only.
        final Finder downloadBtn = find.byKey(
          const Key('onboarding_download_edge0_8b'),
        );
        await tester.ensureVisible(downloadBtn);
        await tester.pumpAndSettle();
        await tester.tap(downloadBtn);
        backend.downloadStreamController.add(
          DownloadProgress.downloading(
            doneBytes: _kBytesInflight,
            totalBytes: _kBytesTotal,
            bytesPerS: _kSpeedBytesPerSec,
            etaSecs: _kEtaSeconds,
          ),
        );
        await tester.pump();

        expect(
          tester.widget<FilledButton>(startBtnFinder).onPressed,
          isNull,
          reason: 'Start Chatting must be disabled while model is downloading',
        );
        await tester.tap(startBtnFinder);
        await tester.pump();
        expect(
          container.read(settingsProvider).hasCompletedOnboarding,
          isFalse,
        );

        backend.downloadStreamController.add(
          const DownloadProgress.failed(
            error: _kSimulatedChecksumError,
          ),
        );
        await tester.pump();

        final ModelItem failedItem = container
            .read(modelManagerProvider)
            .models
            .firstWhere((ModelItem m) => m.id == _kEdge08bModelId);
        expect(failedItem.status, equals(ModelStatus.failed));
        expect(failedItem.isReady, isFalse);

        expect(
          tester.widget<FilledButton>(startBtnFinder).onPressed,
          isNull,
          reason: 'Start Chatting must remain disabled after download failure',
        );
        await tester.tap(startBtnFinder);
        await tester.pump();
        expect(
          container.read(settingsProvider).hasCompletedOnboarding,
          isFalse,
        );

        await tester.tap(downloadBtn);
        backend.downloadStreamController.add(
          DownloadProgress.downloading(
            doneBytes: _kBytesInflight,
            totalBytes: _kBytesTotal,
            bytesPerS: _kSpeedBytesPerSec,
            etaSecs: _kEtaSeconds,
          ),
        );
        await tester.pump();

        final Finder cancelBtn = find.byKey(
          const Key('onboarding_cancel_edge0_8b'),
        );
        expect(cancelBtn, findsOneWidget);
        await tester.tap(cancelBtn);
        await tester.pumpAndSettle();

        final ModelItem cancelledItem = container
            .read(modelManagerProvider)
            .models
            .firstWhere((ModelItem m) => m.id == _kEdge08bModelId);
        expect(cancelledItem.isReady, isFalse);
        expect(cancelledItem.isDownloading, isFalse);

        expect(
          tester.widget<FilledButton>(startBtnFinder).onPressed,
          isNull,
          reason:
              'Start Chatting must remain disabled after download cancellation',
        );
        await tester.tap(startBtnFinder);
        await tester.pump();
        expect(
          container.read(settingsProvider).hasCompletedOnboarding,
          isFalse,
        );
      },
    );

    testWidgets(
      '4. Adversarial Empty / Whitespace Remote URL: Invalid remote URLs keep Start Chatting disabled',
      (WidgetTester tester) async {
        OnboardingPathway? invokedPathway;
        String? invokedValue;

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: OnboardingWizardModal(
                  onComplete: (OnboardingPathway pathway, String value) {
                    invokedPathway = pathway;
                    invokedValue = value;
                  },
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder remoteTabFinder =
            find.text(OnboardingPathway.remoteServer.label);
        await tester.ensureVisible(remoteTabFinder);
        await tester.pumpAndSettle();
        await tester.tap(remoteTabFinder, warnIfMissed: false);
        await tester.pumpAndSettle();

        final Finder startBtnFinder = find.widgetWithText(
          FilledButton,
          StringConstants.onboardingStartChattingButton,
        );
        final Finder urlFieldFinder = find.widgetWithText(
          TextField,
          StringConstants.onboardingPathwayRemoteServer,
        );
        final Finder remoteModelFieldFinder = find.byKey(
          OnboardingWizardModal.remoteServerModelIdFieldKey,
        );
        expect(urlFieldFinder, findsOneWidget);
        expect(remoteModelFieldFinder, findsOneWidget);

        expect(
          tester.widget<FilledButton>(startBtnFinder).onPressed,
          isNull,
          reason: 'Start Chatting must be disabled for empty remote URL',
        );
        await tester.tap(startBtnFinder);
        await tester.pump();
        expect(invokedPathway, isNull);
        expect(invokedValue, isNull);

        await tester.enterText(urlFieldFinder, _kSingleSpaceRemoteUrl);
        await tester.pump();
        expect(
          tester.widget<FilledButton>(startBtnFinder).onPressed,
          isNull,
          reason: 'Start Chatting must be disabled for single-space remote URL',
        );
        await tester.tap(startBtnFinder);
        await tester.pump();
        expect(invokedPathway, isNull);

        await tester.enterText(urlFieldFinder, _kMultipleSpacesRemoteUrl);
        await tester.pump();
        expect(
          tester.widget<FilledButton>(startBtnFinder).onPressed,
          isNull,
          reason:
              'Start Chatting must be disabled for multiple-space remote URL',
        );
        await tester.tap(startBtnFinder);
        await tester.pump();
        expect(invokedPathway, isNull);

        await tester.enterText(urlFieldFinder, _kWhitespaceRemoteUrl);
        await tester.pump();
        expect(
          tester.widget<FilledButton>(startBtnFinder).onPressed,
          isNull,
          reason:
              'Start Chatting must be disabled for mixed-whitespace remote URL',
        );
        await tester.tap(startBtnFinder);
        await tester.pump();
        expect(invokedPathway, isNull);

        await tester.enterText(urlFieldFinder, _kValidRemoteUrl);
        await tester.pump();
        expect(
          tester.widget<FilledButton>(startBtnFinder).onPressed,
          isNull,
          reason:
              'Start Chatting must remain disabled when Remote Model ID is empty',
        );

        await tester.enterText(remoteModelFieldFinder, _kWhitespaceModelId);
        await tester.pump();
        expect(
          tester.widget<FilledButton>(startBtnFinder).onPressed,
          isNull,
          reason:
              'Start Chatting must remain disabled when Remote Model ID is whitespace',
        );

        await tester.enterText(remoteModelFieldFinder, 'explicit-remote-model');
        await tester.pump();
        expect(
          tester.widget<FilledButton>(startBtnFinder).onPressed,
          isNotNull,
          reason:
              'Start Chatting must become enabled when both valid remote URL and explicit Model ID are supplied',
        );

        await tester.enterText(urlFieldFinder, _kMultipleSpacesRemoteUrl);
        await tester.pump();
        expect(
          tester.widget<FilledButton>(startBtnFinder).onPressed,
          isNull,
          reason:
              'Start Chatting must revert to disabled when URL is cleared to spaces',
        );
        await tester.tap(startBtnFinder);
        await tester.pump();
        expect(invokedPathway, isNull);
        expect(invokedValue, isNull);
      },
    );

    testWidgets(
      '5. Local Disk Empty Directory: Selecting an empty directory with no weights cannot be selected as ready',
      (WidgetTester tester) async {
        final _AdversarialDownloadBackendService backend =
            _AdversarialDownloadBackendService(
          catalogue: _buildUninstalledCatalogue(),
        );
        addTearDown(backend.downloadStreamController.close);

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(backend),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: Consumer(
                  builder: (
                    BuildContext consumerContext,
                    WidgetRef ref,
                    _,
                  ) {
                    return SingleChildScrollView(
                      child: OnboardingWizardModal(
                        onComplete: (
                          OnboardingPathway pathway,
                          String value,
                        ) {
                          ref
                              .read(modelManagerProvider.notifier)
                              .downloadModel(value);
                        },
                      ),
                    );
                  },
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Element element = tester.element(
          find.byType(OnboardingWizardModal),
        );
        final ProviderContainer container = ProviderScope.containerOf(element);

        await tester.tap(find.text(OnboardingPathway.localDisk.label));
        await tester.pumpAndSettle();

        final Finder startBtnFinder = find.widgetWithText(
          FilledButton,
          StringConstants.onboardingStartChattingButton,
        );
        final Finder localDiskField = find.widgetWithText(
          TextField,
          StringConstants.onboardingPathwayLocalDisk,
        );
        expect(localDiskField, findsOneWidget);

        expect(
          tester.widget<FilledButton>(startBtnFinder).onPressed,
          isNull,
          reason: 'Start Chatting must be disabled for empty local disk path',
        );

        await tester.enterText(localDiskField, _kWhitespacePath);
        await tester.pump();
        expect(
          tester.widget<FilledButton>(startBtnFinder).onPressed,
          isNull,
          reason:
              'Start Chatting must be disabled for whitespace local disk path',
        );

        await tester.enterText(localDiskField, _kEmptyWeightsDirPath);
        await tester.pump();
        expect(
          tester.widget<FilledButton>(startBtnFinder).onPressed,
          isNotNull,
        );

        await tester.tap(startBtnFinder);
        await tester.pump();

        expect(
          backend.downloadedModelIds,
          contains(_kEmptyWeightsDirPath),
        );

        backend.downloadStreamController.add(
          const DownloadProgress.failed(
            error: _kNoWeightsError,
          ),
        );
        await tester.pump();

        final ModelManagerState modelState =
            container.read(modelManagerProvider);
        final ModelItem? emptyDirModel = modelState.models
            .where((ModelItem m) => m.id == _kEmptyWeightsDirPath)
            .firstOrNull;

        expect(
          emptyDirModel?.isReady ?? false,
          isFalse,
          reason: 'Empty directory with no weights must not be ready',
        );
        expect(
          modelState.activeModelId,
          isNot(equals(_kEmptyWeightsDirPath)),
        );
        expect(modelState.hasActiveModel, isFalse);

        await container
            .read(modelSelectionProvider.notifier)
            .select(_kEmptyWeightsDirPath);
        expect(
          container.read(modelSelectionProvider),
          isNull,
          reason:
              'ModelSelectionController must reject selecting an un-weighted empty directory',
        );
        expect(
          container.read(modelManagerProvider).activeModelId,
          isNull,
        );
        expect(container.read(modelManagerProvider).hasActiveModel, isFalse);

        container
            .read(modelManagerProvider.notifier)
            .selectActiveModel(_kEmptyWeightsDirPath);
        expect(
          container.read(modelManagerProvider).activeModelId,
          isNull,
        );
        expect(container.read(modelManagerProvider).hasActiveModel, isFalse);
        expect(
          container.read(modelManagerProvider).errorMessage,
          contains('must be downloaded before it can be selected'),
        );
      },
    );

    testWidgets(
      '6. Gate R (Finding 4a): onTestConnection throwing exception resets _isTestingConnection cleanly and surfaces failure',
      (WidgetTester tester) async {
        int attempts = 0;
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: OnboardingWizardModal(
                  initialPathway: OnboardingPathway.remoteServer,
                  onTestConnection: (String endpoint, String apiKey) async {
                    attempts += 1;
                    if (attempts == 1) {
                      throw StateError('TLS handshake failed');
                    }
                    return true;
                  },
                  onComplete: (_, __) {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder testBtn = find.widgetWithText(
          FilledButton,
          StringConstants.onboardingTestConnectionButton,
        );
        expect(testBtn, findsOneWidget);
        await tester.tap(testBtn);
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(
          tester.widget<FilledButton>(testBtn).onPressed,
          isNotNull,
          reason:
              'Test Connection button must re-enable in finally block even if onTestConnection throws',
        );

        await tester.tap(testBtn);
        await tester.pumpAndSettle();
        expect(attempts, equals(2));
        expect(find.text('Connected'), findsOneWidget);
      },
    );

    testWidgets(
      '7. Gate R (Finding 4a): showOnboardingWizardDialog awaits addRemoteCatalogueModel before popping, surfaces failure inline, and completes cleanly without disposed WidgetRef crash',
      (WidgetTester tester) async {
        ModalGate.resetForTesting();
        int registerCalls = 0;
        final UnifiedTierCatalogueNotifier customTierNotifier =
            UnifiedTierCatalogueNotifier(
          registerRemoteModelFfi: (_) async {
            registerCalls += 1;
            if (registerCalls == 1) {
              throw StateError('401 Unauthorized registering remote model');
            }
            return 'cloud:openai/gpt-4.1';
          },
        );
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(
              MockBackendService.instant(),
            ),
            settingsConfigGatewayProvider.overrideWithValue(
              BrowserSettingsConfigGateway(),
            ),
            unifiedTierCatalogueProvider.overrideWith(
              (_) => customTierNotifier,
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: Consumer(
                  builder: (BuildContext ctx, WidgetRef ref, _) => FilledButton(
                    key: const Key('open_onboarding_btn'),
                    onPressed: () => unawaited(
                      showOnboardingWizardDialog(ctx, ref),
                    ),
                    child: const Text('Open Onboarding'),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('open_onboarding_btn')));
        await tester.pumpAndSettle();
        expect(find.byType(OnboardingWizardModal), findsOneWidget);

        final Finder remoteTabFinder =
            find.text(OnboardingPathway.remoteServer.label);
        await tester.ensureVisible(remoteTabFinder);
        await tester.pumpAndSettle();
        await tester.tap(remoteTabFinder, warnIfMissed: false);
        await tester.pumpAndSettle();

        final Finder urlField = find.widgetWithText(
          TextField,
          StringConstants.onboardingPathwayRemoteServer,
        );
        final Finder modelField = find.byKey(
          OnboardingWizardModal.remoteServerModelIdFieldKey,
        );
        await tester.enterText(urlField, 'https://api.openai.com/v1');
        await tester.enterText(modelField, 'gpt-4.1');
        await tester.pump();

        final Finder startBtn = find.widgetWithText(
          FilledButton,
          StringConstants.onboardingStartChattingButton,
        );

        // First attempt throws 401 -> modal stays open, surfaces inline error, does not complete onboarding.
        await tester.tap(startBtn);
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(find.byType(OnboardingWizardModal), findsOneWidget);
        expect(
          find.byKey(OnboardingWizardModal.remoteServerErrorTextKey),
          findsOneWidget,
        );
        expect(
          container.read(settingsProvider).hasCompletedOnboarding,
          isFalse,
        );

        // Second attempt succeeds -> modal pops cleanly without reading disposed dialogRef.
        await tester.tap(startBtn);
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(find.byType(OnboardingWizardModal), findsNothing);
        expect(
          container.read(composerProvider).selectedModelOverride,
          equals('cloud:openai/gpt-4.1'),
        );
        expect(
          container.read(settingsProvider).hasCompletedOnboarding,
          isTrue,
        );
      },
    );

    testWidgets(
      '8. Gate R (Round-2 Areas 4 & 5): ModelManagerScreen import wizard sets composer modelOverride on remote server, and OnboardingWizardModal preserves saved cloud slots across API key edits & guards Save double-taps',
      (WidgetTester tester) async {
        ModalGate.resetForTesting();
        final UnifiedTierCatalogueNotifier customTierNotifier =
            UnifiedTierCatalogueNotifier(
          registerRemoteModelFfi: (_) async => 'cloud:openai/gpt-4.1',
        );
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(
              MockBackendService.instant(),
            ),
            settingsConfigGatewayProvider.overrideWithValue(
              BrowserSettingsConfigGateway(),
            ),
            unifiedTierCatalogueProvider.overrideWith(
              (_) => customTierNotifier,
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

        await tester.tap(find.byKey(ModelManagerAppBar.addMenuKey));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('import_model_button')));
        await tester.pumpAndSettle();
        expect(find.byType(OnboardingWizardModal), findsOneWidget);

        final Finder remoteTabFinder =
            find.text(OnboardingPathway.remoteServer.label);
        await tester.ensureVisible(remoteTabFinder);
        await tester.pumpAndSettle();
        await tester.tap(remoteTabFinder, warnIfMissed: false);
        await tester.pumpAndSettle();
        await tester.enterText(
          find.widgetWithText(
            TextField,
            StringConstants.onboardingPathwayRemoteServer,
          ),
          'https://api.openai.com/v1',
        );
        await tester.enterText(
          find.byKey(OnboardingWizardModal.remoteServerModelIdFieldKey),
          'gpt-4.1',
        );
        await tester.pump();
        await tester
            .tap(find.widgetWithText(FilledButton, 'Import & Activate'));
        await tester.pumpAndSettle();

        expect(
          container.read(composerProvider).selectedModelOverride,
          equals('cloud:openai/gpt-4.1'),
        );

        // Now verify OnboardingWizardModal per-slot API key preservation & Save double-tap guard.
        Map<String, String> latestConfiguredClouds = <String, String>{};
        int largeCloudRegisterCalls = 0;
        final Completer<String> slowLargeSave = Completer<String>();

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: OnboardingWizardModal(
                  onConfiguredTierModels: (_, Map<String, String> clouds) {
                    latestConfiguredClouds = Map<String, String>.from(clouds);
                  },
                  onRegisterCloudSlotModel: ({
                    required ModelTierSlotOption slot,
                    required CloudProviderPresetOption preset,
                    required String remoteModelId,
                    required String endpointUrl,
                    String? apiKey,
                  }) {
                    if (slot == ModelTierSlotOption.largeCloud) {
                      largeCloudRegisterCalls += 1;
                      return slowLargeSave.future;
                    }
                    return Future<String>.value(
                      'cloud:${preset.slug}/$remoteModelId',
                    );
                  },
                  onComplete: (_, __) {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Expand and save small_cloud with Google key.
        final Finder smallRow = find.byKey(
          const Key('onboarding_cloud_tier_small_cloud'),
        );
        await tester.ensureVisible(smallRow);
        await tester.tap(smallRow);
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('onboarding_cloud_model_id_small_cloud')),
          'gemini-2.5-flash',
        );
        await tester.enterText(
          find.byKey(const Key('onboarding_cloud_api_key_small_cloud')),
          'AIzaTestKeySmall',
        );
        await tester.pump();
        final Finder smallSaveBtn = find.byKey(
          const Key('onboarding_cloud_save_small_cloud'),
        );
        await tester.ensureVisible(smallSaveBtn);
        await tester.pumpAndSettle();
        await tester.tap(smallSaveBtn);
        await tester.pumpAndSettle();
        expect(
          latestConfiguredClouds.keys,
          contains('cloud:google/gemini-2.5-flash'),
        );

        // 2. Expand large_cloud: its API key field is empty, and double-tapping Save while in flight must only register once AND keep small_cloud!
        final Finder largeRow = find.byKey(
          const Key('onboarding_cloud_tier_large_cloud'),
        );
        await tester.ensureVisible(largeRow);
        await tester.tap(largeRow);
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('onboarding_cloud_model_id_large_cloud')),
          'claude-sonnet-4',
        );
        await tester.enterText(
          find.byKey(const Key('onboarding_cloud_api_key_large_cloud')),
          '',
        );
        await tester.pump();
        await tester.enterText(
          find.byKey(const Key('onboarding_cloud_api_key_large_cloud')),
          'sk-ant-test',
        );
        await tester.pump();

        final Finder largeSaveBtn = find.byKey(
          const Key('onboarding_cloud_save_large_cloud'),
        );
        await tester.ensureVisible(largeSaveBtn);
        await tester.pumpAndSettle();
        await tester.tap(largeSaveBtn);
        await tester.tap(largeSaveBtn);
        await tester.pump();
        expect(
          largeCloudRegisterCalls,
          equals(1),
          reason:
              'Concurrent double-tap on Save must not invoke onRegisterCloudSlotModel twice',
        );

        slowLargeSave.complete('cloud:anthropic/claude-sonnet-4');
        await tester.pumpAndSettle();
        expect(
          latestConfiguredClouds.keys,
          containsAll(<String>[
            'cloud:google/gemini-2.5-flash',
            'cloud:anthropic/claude-sonnet-4',
          ]),
        );

        // Re-expand large_cloud and clear its API key field -> already-saved slots must NOT be dropped!
        await tester.tap(largeRow);
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('onboarding_cloud_api_key_large_cloud')),
          '',
        );
        await tester.pump();
        // Trigger _emitConfiguredTierModels via Start Chatting / check Start Chatting stays enabled!
        final Finder startBtn = find.widgetWithText(
          FilledButton,
          StringConstants.onboardingStartChattingButton,
        );
        expect(
          tester.widget<FilledButton>(startBtn).onPressed,
          isNotNull,
          reason:
              'Already-saved cloud slots must remain active even when an API key field is edited',
        );
      },
    );
  });
}
