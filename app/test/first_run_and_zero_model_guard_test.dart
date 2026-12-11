import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/startup/app_startup_controller.dart';
import 'package:ferrislm_app/src/core/startup/test_action_runner.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_turn_dispatch_coordinator.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'helpers/mock_backend_service.dart';

final Provider<Ref> _testRefProvider = Provider<Ref>((Ref ref) => ref);

class _CleanInstallBackend extends MockBackendService {
  final List<ModelCatalogueEntry> _entries;

  _CleanInstallBackend()
      : _entries = <ModelCatalogueEntry>[
          ModelCatalogueEntry(
            id: 'mlx-community__Qwen3.5-0.8B-MLX-4bit',
            hubRepo: 'mlx-community/Qwen3.5-0.8B-MLX-4bit',
            installState: ModelInstallState.notInstalled,
            statusMessage: null,
            localPath: null,
            diskUsageBytes: BigInt.from(550000000),
            appRamOverheadBytes: BigInt.zero,
            architecture: 'qwen3',
            numHiddenLayers: BigInt.from(28),
            quantization: null,
            supportsVision: false,
            supportsAudio: false,
            supportsThinking: true,
            supportsTools: true,
          ),
        ],
        super(downloadStepDelay: Duration.zero);

  @override
  Future<List<ModelCatalogueEntry>> listModels() async =>
      List<ModelCatalogueEntry>.unmodifiable(_entries);

  @override
  Stream<DownloadProgress> downloadModel(String id) async* {
    yield DownloadProgress.downloading(
      doneBytes: BigInt.from(275000000),
      totalBytes: BigInt.from(550000000),
      bytesPerS: 55000000.0,
      etaSecs: BigInt.from(5),
    );
    _entries[0] = ModelCatalogueEntry(
      id: 'mlx-community__Qwen3.5-0.8B-MLX-4bit',
      hubRepo: 'mlx-community/Qwen3.5-0.8B-MLX-4bit',
      installState: ModelInstallState.ready,
      statusMessage: null,
      localPath: 'models/mlx-community__Qwen3.5-0.8B-MLX-4bit',
      diskUsageBytes: BigInt.from(550000000),
      appRamOverheadBytes: BigInt.zero,
      architecture: 'qwen3',
      numHiddenLayers: BigInt.from(28),
      quantization: null,
      supportsVision: false,
      supportsAudio: false,
      supportsThinking: true,
      supportsTools: true,
    );
    yield DownloadProgress.ready(
      path: 'models/mlx-community__Qwen3.5-0.8B-MLX-4bit',
      bytesOnDisk: BigInt.from(550000000),
    );
  }
}

void main() {
  group(
      'First-Run Zero-Model Guard & Single-Flight Startup (L171.B.1, L171.B.2)',
      () {
    test(
      'clean install zero-model guard blocks until first model download completes and then dispatches without relaunch',
      () async {
        final _CleanInstallBackend backend = _CleanInstallBackend();
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
        );
        addTearDown(container.dispose);

        final Ref ref = container.read(_testRefProvider);
        final ModelManagerNotifier notifier =
            container.read(modelManagerProvider.notifier);
        await notifier.refreshCatalogue();

        expect(ChatTurnDispatchCoordinator.hasReadyModel(ref: ref), isFalse);
        expect(
          await ChatTurnDispatchCoordinator.ensureReadyModel(ref: ref),
          isFalse,
        );

        // User downloads first model by Hugging Face owner/name ID on a clean install.
        notifier.downloadModel('mlx-community/Qwen3.5-0.8B-MLX-4bit');
        await Future<void>.delayed(const Duration(milliseconds: 20));

        expect(ChatTurnDispatchCoordinator.hasReadyModel(ref: ref), isTrue);
        expect(
          await ChatTurnDispatchCoordinator.ensureReadyModel(ref: ref),
          isTrue,
        );

        final ({String modelId, String reason}) binding =
            ChatTurnDispatchCoordinator.resolveModelBinding(
          ref: ref,
          prompt: 'Hello after first download',
          attachments: const <AttachmentItem>[],
        );
        expect(
          binding.modelId,
          equals('mlx-community__Qwen3.5-0.8B-MLX-4bit'),
        );
      },
    );

    test(
      'FfiBackendService deduplicates concurrent initApp calls for the same modelsDir',
      () async {
        FfiBackendService.resetForTesting();
        addTearDown(FfiBackendService.resetForTesting);

        final Completer<void> initGate = Completer<void>();
        int underlyingInitCalls = 0;

        final FfiBackendService service = FfiBackendService(
          initRunnerOverride: (AppConfig cfg) async {
            underlyingInitCalls += 1;
            await initGate.future;
          },
        );

        final Future<void> call1 =
            service.initApp(modelsDir: '/tmp/flm-test-models');
        final Future<void> call2 =
            service.initApp(modelsDir: '/tmp/flm-test-models');
        final Future<void> call3 = FfiBackendService.ensureAppInitialized(
          cfg: AppConfig(
            storeDir: '/tmp/flm-test-models',
            maxConversations: BigInt.from(200),
            autoTitle: true,
          ),
          initRunner: (_) async {
            underlyingInitCalls += 1;
          },
        );

        expect(FfiBackendService.hasInFlightInit, isTrue);
        initGate.complete();
        await Future.wait(<Future<void>>[call1, call2, call3]);

        expect(underlyingInitCalls, equals(1));
        expect(
          FfiBackendService.initializedModelsDir,
          equals('/tmp/flm-test-models'),
        );

        // Subsequent call for the already-initialized directory is a fast no-op.
        await service.initApp(modelsDir: '/tmp/flm-test-models');
        expect(underlyingInitCalls, equals(1));
      },
    );

    test(
      'AppStartupController.initialize shares _initFuture across overlapping startup calls',
      () async {
        final Completer<void> bootstrapGate = Completer<void>();
        int bootstrapInvocations = 0;

        final AppStartupController controller =
            AppStartupController.bootstrapping(
          bootstrapTask: (AppStartupStageCallback onStage) async {
            bootstrapInvocations += 1;
            onStage(AppStartupPhase.openingWorkspace);
            await bootstrapGate.future;
          },
          maxSplashDuration: const Duration(seconds: 5),
        );
        addTearDown(controller.dispose);

        final Future<void> concurrent1 = controller.initialize();
        final Future<void> concurrent2 = controller.runBootstrap();

        bootstrapGate.complete();
        await Future.wait(<Future<void>>[concurrent1, concurrent2]);

        expect(bootstrapInvocations, equals(1));
        expect(controller.state.phase, equals(AppStartupPhase.ready));
        expect(controller.state.isBootstrapComplete, isTrue);

        // Calling initialize() once already ready is a no-op.
        await controller.initialize();
        expect(bootstrapInvocations, equals(1));
      },
    );

    test(
      'FlmTestActionRunner.checkTriggerFile atomically renames flm_test_trigger.json to .processing and executes once',
      () async {
        final Directory tempDir =
            Directory.systemTemp.createTempSync('flm_trigger_test_');
        addTearDown(() {
          if (tempDir.existsSync()) {
            tempDir.deleteSync(recursive: true);
          }
        });

        final File triggerFile = File('${tempDir.path}/flm_test_trigger.json');
        triggerFile.writeAsStringSync(
          jsonEncode(<String, Object?>{'action': 'open_models'}),
        );

        int executionCount = 0;
        final List<bool> outcomes = await Future.wait(<Future<bool>>[
          FlmTestActionRunner.checkTriggerFile(
            storeDir: tempDir.path,
            onTrigger: (_) async {
              executionCount += 1;
              await Future<void>.delayed(const Duration(milliseconds: 10));
            },
          ),
          FlmTestActionRunner.checkTriggerFile(
            storeDir: tempDir.path,
            onTrigger: (_) async {
              executionCount += 1;
            },
          ),
        ]);

        expect(outcomes.where((bool ran) => ran).length, equals(1));
        expect(executionCount, equals(1));
        expect(triggerFile.existsSync(), isFalse);
        expect(
          File('${tempDir.path}/flm_test_trigger.json.processing').existsSync(),
          isFalse,
        );
      },
    );
  });
}
