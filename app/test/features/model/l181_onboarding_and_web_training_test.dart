import 'dart:async';
import 'dart:io';
import 'dart:typed_data';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/attachment_store_io.dart'
    show loadAttachmentFromDiskOrDb, persistAttachmentToDiskOrDbAsync;
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_io.dart'
    as ffi_bridge;
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/presentation/empty_chat_onboarding_coordinator.dart';
import 'package:ferrislm_app/src/features/composer/chat_composer.dart'
    show ComposerRoutingOverrideState;
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/model/presentation/cloud_tier_controls.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_training_studio_sheet.dart';
import 'package:ferrislm_app/src/features/model/presentation/onboarding_download_state_resolver.dart';
import 'package:ferrislm_app/src/features/model/presentation/onboarding_wizard_modal.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_state.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/training.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';

final class _RecordingDownloadBackend extends MockBackendService {
  final List<String> downloadCalls = <String>[];
  final List<String> cancelCalls = <String>[];
  final List<String> deleteCalls = <String>[];

  _RecordingDownloadBackend() : super(catalogue: const <ModelCatalogueEntry>[]);

  @override
  Stream<DownloadProgress> downloadModel(String id) {
    downloadCalls.add(id);
    return super.downloadModel(id);
  }

  @override
  Future<bool> cancelDownload(String id) async {
    cancelCalls.add(id);
    return true;
  }

  @override
  Future<void> deleteModel(String id) async {
    deleteCalls.add(id);
  }
}

final class _RecordingWorkerTransport implements WebWorkerRpcTransport {
  final List<Map<String, dynamic>> sentRequests = <Map<String, dynamic>>[];
  final StreamController<Map<String, dynamic>> _responses =
      StreamController<Map<String, dynamic>>.broadcast();

  @override
  Stream<Map<String, dynamic>> get responses => _responses.stream;

  @override
  Future<void> sendRequestJson(Map<String, dynamic> request) async {
    sentRequests.add(Map<String, dynamic>.from(request));
    final WorkerRequestMessage parsed = WorkerRequestMessage.fromJson(request);
    if (parsed
        case WorkerRequestDeleteOpfsModel(
          :final int requestId,
          :final String repoId,
        )) {
      scheduleMicrotask(() {
        if (!_responses.isClosed) {
          _responses.add(
            WorkerResponseMessage.modelDeleted(
              requestId: requestId,
              repoId: repoId,
            ).toJson(),
          );
        }
      });
    }
  }

  @override
  void dispose() {
    unawaited(_responses.close());
  }
}

ModelFitnessDto _stubFitnessEvaluator({
  required String modelId,
  required int weightBytes,
  int? numHiddenLayers,
  required int availableRamBytes,
}) {
  return ModelFitnessDto(
    modelId: modelId,
    verdict: ModelFitVerdict.fit,
    badgeLabel: 'Fits comfortably',
    plannedContextLen: 4096,
    plannedPrefillChunk: 512,
    residentWeightBytes: weightBytes,
    kvCacheBytes: 0,
    totalPlannedBytes: weightBytes,
    availableBudgetBytes: availableRamBytes,
    shortfallBytes: 0,
    recommendationRank: 0,
  );
}

void main() {
  group('L181.D Onboarding, Hardware Probe, Cloud Dialog & Web Training', () {
    test(
      'Local Disk registration selects real file and folder without calling downloadModel()',
      () async {
        final Directory tmpDir =
            await Directory.systemTemp.createTemp('l181_local_model_');
        addTearDown(() async {
          if (await tmpDir.exists()) {
            await tmpDir.delete(recursive: true);
          }
        });
        final File ggufFile = File('${tmpDir.path}/custom-q4.gguf');
        await ggufFile.writeAsBytes(Uint8List.fromList(<int>[1, 2, 3, 4, 5]));

        final Directory checkpointDir =
            Directory('${tmpDir.path}/my-safetensors-model');
        await checkpointDir.create();
        await File('${checkpointDir.path}/config.json')
            .writeAsString('{"model_type":"qwen3"}');
        await File('${checkpointDir.path}/model.safetensors')
            .writeAsBytes(Uint8List(128));

        final _RecordingDownloadBackend backend = _RecordingDownloadBackend();
        final ModelManagerNotifier modelNotifier = ModelManagerNotifier(
          backend,
          fitnessEvaluator: _stubFitnessEvaluator,
        );
        addTearDown(modelNotifier.dispose);
        final UnifiedTierCatalogueNotifier tierNotifier =
            UnifiedTierCatalogueNotifier();
        addTearDown(tierNotifier.dispose);

        final bool fileOk = await OnboardingDownloadStateResolver
            .registerAndSelectLocalDiskPath(
          ggufFile.path,
          modelNotifier: modelNotifier,
          tierNotifier: tierNotifier,
        );
        expect(fileOk, isTrue);
        expect(backend.downloadCalls, isEmpty);
        expect(modelNotifier.state.activeModelId, equals(ggufFile.path));
        expect(modelNotifier.state.activeModel.isReady, isTrue);
        expect(modelNotifier.state.activeModel.sizeBytes, equals(5));

        final bool dirOk = await OnboardingDownloadStateResolver
            .registerAndSelectLocalDiskPath(
          checkpointDir.path,
          modelNotifier: modelNotifier,
          tierNotifier: tierNotifier,
        );
        expect(dirOk, isTrue);
        expect(backend.downloadCalls, isEmpty);
        expect(modelNotifier.state.activeModelId, equals(checkpointDir.path));
        expect(modelNotifier.state.activeModel.sizeBytes, equals(128));

        final bool missingOk = await modelNotifier.registerLocalDiskModel(
          '${tmpDir.path}/does_not_exist.gguf',
        );
        expect(missingOk, isFalse);
        expect(backend.downloadCalls, isEmpty);
      },
    );

    testWidgets(
      'Hardware banner detects CPU vs software vs GPU accurately and uses zero OPFS jargon',
      (WidgetTester tester) async {
        const ffi_bridge.HardwareProbeResult cpuDefaultPreset =
            ffi_bridge.HardwareProbeResult(
          gpuOrNpuName: 'CPU SIMD (AVX2)',
          availableVramMib: 0,
          availableRamMib: 16384,
          recommendedModelPreset: 'edge0-8b-streaming',
          hardwareTier: 'class_s_streaming',
        );
        expect(hasHardwareGpuAcceleration(cpuDefaultPreset), isFalse);

        for (final String swAdapter in <String>[
          'llvmpipe (LLVM 19.1.0, 256 bits)',
          'Mesa lavapipe',
          'Google SwiftShader',
          'cpu',
          'fallback',
          '',
          'Integrated Vulkan / CPU SIMD',
        ]) {
          expect(
            hasHardwareGpuAcceleration(
              ffi_bridge.HardwareProbeResult(
                gpuOrNpuName: swAdapter,
                availableVramMib: 0,
                availableRamMib: 16384,
                recommendedModelPreset: 'edge0-8b-q4',
                hardwareTier: 'class_s_streaming',
              ),
            ),
            isFalse,
            reason: 'Adapter "$swAdapter" must not be classified as GPU',
          );
        }

        expect(
          hasHardwareGpuAcceleration(
            const ffi_bridge.HardwareProbeResult(
              gpuOrNpuName: 'AMD Radeon PRO W6400',
              availableVramMib: 4096,
              availableRamMib: 32768,
              recommendedModelPreset: 'edge0-8b-q4',
              hardwareTier: 'cpu_only',
            ),
          ),
          isFalse,
        );

        const ffi_bridge.HardwareProbeResult realGpuProbe =
            ffi_bridge.HardwareProbeResult(
          gpuOrNpuName: 'AMD Radeon PRO W6400',
          availableVramMib: 4096,
          availableRamMib: 32768,
          recommendedModelPreset: 'edge0-8b-q4',
          hardwareTier: 'vulkan_gpu',
        );
        expect(hasHardwareGpuAcceleration(realGpuProbe), isTrue);

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: Column(
                children: <Widget>[
                  OnboardingHardwareProbeBanner(
                      overrideProbe: cpuDefaultPreset),
                  OnboardingHardwareProbeBanner(
                    overrideProbe: ffi_bridge.HardwareProbeResult(
                      gpuOrNpuName: 'WebGPU Adapter',
                      availableVramMib: 0,
                      availableRamMib: 0,
                      recommendedModelPreset: 'qwen3.5-0.8b',
                      hardwareTier: 'webgpu',
                    ),
                  ),
                ],
              ),
            ),
          ),
        );

        expect(find.text('CPU'), findsOneWidget);
        expect(find.text('16 GB RAM'), findsOneWidget);
        expect(find.text('Browser storage · WebGPU'), findsOneWidget);
        expect(find.textContaining('OPFS'), findsNothing);
        expect(find.text('Vulkan GPU'), findsNothing);
      },
    );

    testWidgets(
      'Onboarding wizard uses separate tab controllers, supports Local Disk pickers, hides Local Disk on Web, and hydrates cloud tiers',
      (WidgetTester tester) async {
        OnboardingPathway? completedPathway;
        String? completedValue;
        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);
        await container
            .read(unifiedTierCatalogueProvider.notifier)
            .addRemoteCatalogueModel(
              preset: CloudProviderPresetOption.openai,
              remoteModelId: 'gpt-4o-mini',
              endpointUrl: 'https://api.openai.com/v1',
              apiKey: 'env:OPENAI_API_KEY',
              assignActiveTier: ModelTierSlotOption.smallCloud,
            );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: OnboardingWizardModal(
                  onPickLocalModelFolder: () async => '/opt/models/qwen3-local',
                  onPickLocalModelFile: () async =>
                      '/opt/models/custom-q4_k_m.gguf',
                  onComplete: (OnboardingPathway p, String v) {
                    completedPathway = p;
                    completedValue = v;
                  },
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Hydrated cloud slot renders configured model & enables Start Chatting.
        expect(find.text('openai/gpt-4o-mini'), findsOneWidget);
        final FilledButton startOnModels = tester.widget<FilledButton>(
          find.widgetWithText(FilledButton, 'Start Chatting'),
        );
        expect(startOnModels.onPressed, isNotNull);

        // Enter URL in Server tab, then switch to Local Disk: must be empty!
        await tester.tap(
          find.text(StringConstants.onboardingPathwayRemoteServer),
        );
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(OnboardingWizardModal.remoteServerEndpointFieldKey),
          'https://api.example.com/v1',
        );
        await tester.pump();

        await tester.tap(find.text(StringConstants.onboardingPathwayLocalDisk));
        await tester.pumpAndSettle();
        final TextField localFieldBefore = tester.widget<TextField>(
          find.byKey(OnboardingLocalDiskSection.pathFieldKey),
        );
        expect(localFieldBefore.controller?.text, isEmpty);

        // Trigger folder picker, then file picker.
        await tester.tap(
          find.byKey(OnboardingLocalDiskSection.browseFolderButtonKey),
        );
        await tester.pumpAndSettle();
        expect(localFieldBefore.controller?.text, '/opt/models/qwen3-local');

        await tester.tap(
          find.byKey(OnboardingLocalDiskSection.browseFileButtonKey),
        );
        await tester.pumpAndSettle();
        expect(
          localFieldBefore.controller?.text,
          '/opt/models/custom-q4_k_m.gguf',
        );

        // Switch back to Server tab: URL stayed intact, unaffected by Local Disk.
        await tester.tap(
          find.text(StringConstants.onboardingPathwayRemoteServer),
        );
        await tester.pumpAndSettle();
        final TextField serverFieldAfter = tester.widget<TextField>(
          find.byKey(OnboardingWizardModal.remoteServerEndpointFieldKey),
        );
        expect(serverFieldAfter.controller?.text, 'https://api.example.com/v1');

        // Complete via Local Disk.
        await tester.tap(find.text(StringConstants.onboardingPathwayLocalDisk));
        await tester.pumpAndSettle();
        await tester.tap(
          find.widgetWithText(
            FilledButton,
            StringConstants.onboardingStartChattingButton,
          ),
        );
        await tester.pumpAndSettle();
        expect(completedPathway, equals(OnboardingPathway.localDisk));
        expect(completedValue, equals('/opt/models/custom-q4_k_m.gguf'));

        // On Web (`isWebOverride: true`), Local Disk tab is hidden.
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: OnboardingWizardModal(
                isWebOverride: true,
                initialPathway: OnboardingPathway.localDisk,
                onComplete: (_, __) {},
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(
          find.text(StringConstants.onboardingPathwayLocalDisk),
          findsNothing,
        );
        expect(find.text('Local'), findsNothing);
      },
    );

    test(
      'Web onboarding per-model download progress, isVerifiedInOpfs, and pause/cancel target exact repo',
      () async {
        final KnownHubAlias tinyAlias = KnownHubAliases.all.firstWhere(
          (KnownHubAlias a) => a.alias == 'qwen3.5-0.8b',
        );
        const ModelManagerState emptyModels = ModelManagerState();
        final HfBrowserDownloadState downloadingTiny =
            HfBrowserDownloadState.downloading(
          repoId: tinyAlias.repo,
          doneBytes: 420,
          totalBytes: 1000,
          bytesPerSec: 1024,
        );

        expect(
          OnboardingDownloadStateResolver.isModelDownloading(
            'qwen3.5-0.8b',
            modelState: emptyModels,
            hfDownloadState: downloadingTiny,
            isWeb: true,
          ),
          isTrue,
        );
        expect(
          OnboardingDownloadStateResolver.resolveProgress(
            'qwen3.5-0.8b',
            modelState: emptyModels,
            hfDownloadState: downloadingTiny,
            isWeb: true,
          ),
          closeTo(0.42, 1e-6),
        );
        for (final KnownHubAlias other in KnownHubAliases.all) {
          if (other.alias == 'qwen3.5-0.8b') continue;
          expect(
            OnboardingDownloadStateResolver.isModelDownloading(
              other.alias,
              modelState: emptyModels,
              hfDownloadState: downloadingTiny,
              isWeb: true,
            ),
            isFalse,
            reason:
                '${other.alias} must not show downloading for tiny download',
          );
          expect(
            OnboardingDownloadStateResolver.resolveProgress(
              other.alias,
              modelState: emptyModels,
              hfDownloadState: downloadingTiny,
              isWeb: true,
            ),
            equals(0.0),
          );
        }

        final HfBrowserDownloadState verifiedTiny =
            HfBrowserDownloadState.verifiedInOpfs(
          repoId: tinyAlias.repo,
          doneBytes: 1000,
          totalBytes: 1000,
        );
        expect(
          OnboardingDownloadStateResolver.isModelDownloaded(
            'qwen3.5-0.8b',
            modelState: emptyModels,
            hfDownloadState: verifiedTiny,
            isWeb: true,
          ),
          isTrue,
        );
        expect(
          OnboardingDownloadStateResolver.isModelDownloaded(
            'edge0-8b',
            modelState: emptyModels,
            hfDownloadState: verifiedTiny,
            isWeb: true,
          ),
          isFalse,
        );
        expect(
          hasReadyInferenceModel(
            modelState: emptyModels,
            settings: const SettingsState(),
            tierState: const UnifiedTierCatalogueState(
              activeTierRoster: <ModelTierSlotOption, String?>{},
              cloudCatalogueModels: <String, String>{},
              subagentTierMatrix: <String, ModelTierSlotOption>{},
            ),
            composer: const ComposerState(),
            routingState: const ComposerRoutingOverrideState(),
            hfDownloadState: verifiedTiny,
            isWeb: true,
          ),
          isTrue,
        );

        // Verify Web pause & cancel route to hfDownloadNotifier, not modelNotifier.
        final _RecordingDownloadBackend nativeBackend =
            _RecordingDownloadBackend();
        final ModelManagerNotifier modelNotifier = ModelManagerNotifier(
          nativeBackend,
          fitnessEvaluator: _stubFitnessEvaluator,
        );
        addTearDown(modelNotifier.dispose);
        final _RecordingWorkerTransport workerTransport =
            _RecordingWorkerTransport();
        final HfBrowserDownloadNotifier hfNotifier =
            HfBrowserDownloadNotifier(downloadingTiny);
        addTearDown(hfNotifier.dispose);
        final WebGpuWorkerBackendService webBackend =
            WebGpuWorkerBackendService(
          transport: workerTransport,
          downloadNotifier: hfNotifier,
          storage: <String, Object?>{},
          enableOpfsChatStore: false,
        );
        addTearDown(webBackend.dispose);

        await OnboardingDownloadStateResolver.pauseDownload(
          'qwen3.5-0.8b',
          modelNotifier: modelNotifier,
          hfDownloadNotifier: hfNotifier,
          isWeb: true,
        );
        expect(nativeBackend.cancelCalls, isEmpty);
        expect(hfNotifier.currentState.isIdle, isTrue);
        expect(hfNotifier.currentState.doneBytes, equals(420));
        expect(
          OnboardingDownloadStateResolver.isModelDownloadPaused(
            'qwen3.5-0.8b',
            modelState: emptyModels,
            hfDownloadState: hfNotifier.currentState,
            isWeb: true,
          ),
          isTrue,
        );
        expect(
          OnboardingDownloadStateResolver.isModelDownloadPaused(
            'edge0-8b',
            modelState: emptyModels,
            hfDownloadState: hfNotifier.currentState,
            isWeb: true,
          ),
          isFalse,
        );

        await OnboardingDownloadStateResolver.cancelDownload(
          'qwen3.5-0.8b',
          modelNotifier: modelNotifier,
          hfDownloadNotifier: hfNotifier,
          isWeb: true,
        );
        expect(nativeBackend.deleteCalls, isEmpty);
        expect(hfNotifier.currentState.doneBytes, equals(0));
        expect(
          workerTransport.sentRequests.any(
              (Map<String, dynamic> r) => r['type'] == 'delete_opfs_model'),
          isTrue,
        );
      },
    );

    testWidgets(
      'AddCloudModelDialog obscures raw tokens, toggles visibility, and shows env:VAR references clearly',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          const ProviderScope(
            child: MaterialApp(
              home: Scaffold(body: AddCloudModelDialog()),
            ),
          ),
        );

        final Finder keyFinder =
            find.byKey(const Key('add_cloud_model_api_key_field'));
        await tester.enterText(keyFinder, 'sk-secret-raw-token-12345');
        await tester.pump();
        expect(tester.widget<TextField>(keyFinder).obscureText, isTrue);

        // Toggle visibility icon -> reveals raw token, toggle again -> obscures.
        final Finder toggleBtn = find.byKey(
          const Key(AddCloudModelDialog.toggleObscureApiKeyButtonKey),
        );
        await tester.tap(toggleBtn);
        await tester.pump();
        expect(tester.widget<TextField>(keyFinder).obscureText, isFalse);
        await tester.tap(toggleBtn);
        await tester.pump();
        expect(tester.widget<TextField>(keyFinder).obscureText, isTrue);

        // Entering env:VAR_NAME renders clearly without obscuring.
        await tester.enterText(keyFinder, 'env:GOOGLE_API_KEY');
        await tester.pump();
        expect(tester.widget<TextField>(keyFinder).obscureText, isFalse);
      },
    );

    testWidgets(
      'Web training fails loudly with TrainingUnsupportedOnWebException and never fakes Admitted & queued',
      (WidgetTester tester) async {
        TrainingStudioFfiBindings.active = null;
        const TrainingStudioJobRequestDto req = TrainingStudioJobRequestDto(
          workflow: 'fine_tune_checkpoint',
          modelId: 'qwen3.5-0.8b',
          paramFilter: 'attn-router-lora',
          outputPath: 'adapters/out.safetensors',
        );
        await expectLater(
          () => dispatchTrainingStudioJob(req, isWebOverride: true),
          throwsA(isA<TrainingUnsupportedOnWebException>()),
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(
                MockBackendService(catalogue: const <ModelCatalogueEntry>[]),
              ),
              modelFitnessEvaluatorProvider
                  .overrideWithValue(_stubFitnessEvaluator),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  width: 960,
                  height: 820,
                  child: ModelTrainingStudioSheet(
                    initialModelId: 'qwen3.5-0.8b',
                    isWebOverride: true,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(
          find.byKey(const Key('training_studio_start_job_button')),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('training_studio_status_banner')),
          findsOneWidget,
        );
        expect(
          find.textContaining('not supported in browser builds'),
          findsOneWidget,
        );
        expect(find.textContaining('Admitted & queued'), findsNothing);
      },
    );

    testWidgets(
      'Async FerrisSessionStorage and AttachmentStore persist cleanly inside FakeAsync widget tests',
      (WidgetTester tester) async {
        final Directory tempDir = await tester.runAsync(
          () => Directory.systemTemp.createTemp('l181_async_io_'),
        ) as Directory;
        addTearDown(() async {
          if (await tempDir.exists()) {
            await tempDir.delete(recursive: true);
          }
        });

        final FerrisSessionStorage sessionStorage =
            FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
        sessionStorage.writeAutosave(
          const FerrisGameState(
            xp: 77,
            level: 2,
            gridTiles: [],
          ),
        );
        expect(sessionStorage.readAutosave()?['xp'], equals(77));

        final FerrisSaveSlotSummary slot = sessionStorage.saveNamedSlot(
          slotId: 'async_slot',
          displayName: 'Async Slot',
          gameState: const FerrisGameState(
            level: 3,
            xp: 150,
            gridTiles: [],
          ),
        );
        expect(sessionStorage.listSavedSlots().single.level, equals(3));

        final Uint8List mediaBytes = Uint8List.fromList(<int>[9, 8, 7, 6]);
        final Future<void> persistFuture = persistAttachmentToDiskOrDbAsync(
          id: 'att_l181',
          contentHash: 'hash_l181_async',
          filename: 'sample.bin',
          mimeType: 'application/octet-stream',
          bytes: mediaBytes,
          overrideMediaDir: Directory('${tempDir.path}/media'),
        );
        expect(
          loadAttachmentFromDiskOrDb(
            id: 'att_l181',
            contentHash: 'hash_l181_async',
          ),
          equals(mediaBytes),
        );

        await tester.runAsync(() async {
          await persistFuture;
          await sessionStorage.flushPendingWrites();
          expect(await File(slot.filePath).exists(), isTrue);
          expect(
            await File('${tempDir.path}/media/hash_l181_async.bin').exists(),
            isTrue,
          );
        });
      },
    );

    testWidgets(
      'Local Disk path validation rejects .bin/mmproj, accepts E:/UNC/file/content URIs, and awaits registration errors inline',
      (WidgetTester tester) async {
        final List<String> registrationCalls = <String>[];
        final List<String> completedValues = <String>[];
        final List<String> savedApiKeys = <String>[];
        final List<ModelTierSlotOption> configuredRemoteSlots =
            <ModelTierSlotOption>[];

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: OnboardingWizardModal(
                initialPathway: OnboardingPathway.localDisk,
                onSaveApiKey: savedApiKeys.add,
                onRegisterLocalDiskModel: (String path) async {
                  registrationCalls.add(path);
                  if (path.contains('missing')) {
                    return 'Local model path not found: "$path".';
                  }
                  return null;
                },
                onConfigureRemoteServer: ({
                  required String endpointUrl,
                  required String remoteModelId,
                  required String apiKey,
                  required ModelTierSlotOption slot,
                }) async {
                  configuredRemoteSlots.add(slot);
                },
                onComplete: (OnboardingPathway p, String v) {
                  completedValues.add('${p.name}:$v');
                },
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder pathField =
            find.byKey(OnboardingLocalDiskSection.pathFieldKey);
        final Finder submitBtn = find.widgetWithText(
          FilledButton,
          StringConstants.onboardingStartChattingButton,
        );

        // .bin and mmproj*.gguf must stay disabled via shared validator SSOT.
        await tester.enterText(pathField, '/opt/models/pytorch_model.bin');
        await tester.pump();
        expect(tester.widget<FilledButton>(submitBtn).onPressed, isNull);

        await tester.enterText(pathField, '/opt/models/mmproj-f16.gguf');
        await tester.pump();
        expect(tester.widget<FilledButton>(submitBtn).onPressed, isNull);

        // Extended drive letter, UNC share, file://, and Android SAF content:// must be enabled.
        for (final String validPath in <String>[
          r'E:\models\weights.gguf',
          r'\\nas\models\qwen.gguf',
          'file:///opt/models/qwen.gguf',
          'content://com.android.externalstorage.documents/tree/primary%3AModels',
        ]) {
          await tester.enterText(pathField, validPath);
          await tester.pump();
          expect(
            tester.widget<FilledButton>(submitBtn).onPressed,
            isNotNull,
            reason: 'Path should be accepted for validation: $validPath',
          );
        }

        // Failed async registration MUST keep modal open and surface inline error.
        await tester.enterText(pathField, '/opt/models/missing.gguf');
        await tester.pump();
        await tester.tap(submitBtn);
        await tester.pumpAndSettle();
        expect(registrationCalls, equals(<String>['/opt/models/missing.gguf']));
        expect(completedValues, isEmpty);
        expect(
          find.byKey(OnboardingLocalDiskSection.pickerErrorKey),
          findsOneWidget,
        );
        expect(
            find.textContaining('Local model path not found'), findsOneWidget);

        // Editing path clears inline error; typing an abandoned API key on Server tab
        // MUST NOT leak into onSaveApiKey when completing Local Disk!
        await tester
            .tap(find.text(StringConstants.onboardingPathwayRemoteServer));
        await tester.pumpAndSettle();
        final Finder apiKeyField = find.widgetWithText(
          TextField,
          'API Key / Token (optional)',
        );
        if (apiKeyField.evaluate().isNotEmpty) {
          await tester.enterText(apiKeyField, 'sk-abandoned-server-key');
          await tester.pump();
        }
        // Switch back to Local Disk with valid path.
        await tester.tap(find.text(StringConstants.onboardingPathwayLocalDisk));
        await tester.pumpAndSettle();
        await tester.enterText(pathField, '/opt/models/valid.gguf');
        await tester.pump();
        expect(
          find.byKey(OnboardingLocalDiskSection.pickerErrorKey),
          findsNothing,
        );
        await tester.tap(submitBtn);
        await tester.pumpAndSettle();
        expect(completedValues,
            equals(<String>['localDisk:/opt/models/valid.gguf']));
        expect(savedApiKeys, isEmpty);

        // Server tab tier slot selector passes largeCloud to onConfigureRemoteServer.
        await tester
            .tap(find.text(StringConstants.onboardingPathwayRemoteServer));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(OnboardingWizardModal.remoteServerEndpointFieldKey),
          'https://api.openai.com/v1',
        );
        await tester.enterText(
          find.byKey(OnboardingWizardModal.remoteServerModelIdFieldKey),
          'gpt-4.1',
        );
        await tester.tap(
          find.byKey(const Key('onboarding_remote_server_slot_large_cloud')),
        );
        await tester.pump();
        await tester.tap(submitBtn);
        await tester.pumpAndSettle();
        expect(
          configuredRemoteSlots,
          equals(<ModelTierSlotOption>[ModelTierSlotOption.largeCloud]),
        );
      },
    );

    test(
      'OnboardingDownloadStateResolver honors hardware probe qwen3.5-2b/4b presets and avoids stale WebGPU label on native zero-RAM probe',
      () {
        const ffi_bridge.HardwareProbeResult preset2b =
            ffi_bridge.HardwareProbeResult(
          gpuOrNpuName: 'Apple M4 GPU',
          availableVramMib: 0,
          availableRamMib: 8192,
          recommendedModelPreset: 'qwen3.5-2b',
          hardwareTier: 'class_s_streaming',
        );
        expect(
          OnboardingDownloadStateResolver.recommendOfficialAlias(
            preset2b,
            KnownHubAliases.all,
          ),
          equals('qwen3.5-2b'),
        );
        const ffi_bridge.HardwareProbeResult preset4b =
            ffi_bridge.HardwareProbeResult(
          gpuOrNpuName: 'Apple M4 GPU',
          availableVramMib: 0,
          availableRamMib: 8192,
          recommendedModelPreset: 'qwen3.5-4b',
          hardwareTier: 'class_s_streaming',
        );
        expect(
          OnboardingDownloadStateResolver.recommendOfficialAlias(
            preset4b,
            KnownHubAliases.all,
          ),
          equals('qwen3.5-4b'),
        );
        for (final KnownHubAlias alias in KnownHubAliases.all) {
          expect(
            OnboardingDownloadStateResolver.slotForAlias(alias).isCloud,
            isFalse,
          );
        }
      },
    );

    testWidgets(
      'OnboardingHardwareProbeBanner displays RAM unavailable instead of Browser storage · WebGPU on native zero-RAM probe',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: OnboardingHardwareProbeBanner(
                overrideProbe: ffi_bridge.HardwareProbeResult(
                  gpuOrNpuName: 'CPU',
                  availableVramMib: 0,
                  availableRamMib: 0,
                  recommendedModelPreset: 'qwen3.5-0.8b',
                  hardwareTier: 'cpu_only',
                ),
              ),
            ),
          ),
        );
        expect(find.text('RAM unavailable'), findsOneWidget);
        expect(find.text('Browser storage · WebGPU'), findsNothing);
      },
    );
  });
}
