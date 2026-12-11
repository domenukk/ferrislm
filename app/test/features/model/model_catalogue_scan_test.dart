import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

void main() {
  group('L70.C.3 Model Catalogue Scan & OPFS Quota Probe Tests', () {
    const caps = ModelModalityCapabilities(
      supportsVision: false,
      supportsAudio: false,
      supportsThinking: true,
      supportsTools: true,
    );

    test(
      'ModelItem defaults to failed/notInstalled and is never ready by default',
      () {
        const item = ModelItem(
          id: 'unverified-model',
          name: 'Unverified Model',
          description: 'Unverified checkpoint',
          sizeBytes: 1234567,
          capabilities: caps,
        );

        expect(item.status, equals(ModelStatus.failed));
        expect(item.installState, equals(ModelInstallState.notInstalled));
        expect(item.isReady, isFalse);
        expect(item.isNotInstalled, isTrue);
        expect(item.isInstalled, isFalse);
      },
    );

    test(
        'modelItemFromCatalogueEntry preserves notInstalled status and disables isReady',
        () {
      final uninstalledEntry = ModelCatalogueEntry(
        id: 'qwen3.5-9b',
        hubRepo: 'mlx-community/Qwen3.5-9B-MLX-4bit',
        installState: ModelInstallState.notInstalled,
        statusMessage: 'Not yet downloaded',
        localPath: null,
        diskUsageBytes: BigInt.zero,
        appRamOverheadBytes: BigInt.zero,
        architecture: 'qwen2',
        numHiddenLayers: BigInt.from(36),
        quantization: null,
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsTools: true,
      );

      final item = ModelManagerNotifier.modelItemFromCatalogueEntry(
        uninstalledEntry,
      );
      expect(item.id, equals('qwen3.5-9b'));
      expect(item.status, equals(ModelStatus.failed));
      expect(item.installState, equals(ModelInstallState.notInstalled));
      expect(item.isReady, isFalse);
      expect(item.isNotInstalled, isTrue);
    });

    test(
      'modelItemFromCatalogueEntry marks ready entries with isReady true',
      () {
        final readyEntry = ModelCatalogueEntry(
          id: 'edge0-8b-ready',
          hubRepo: 'Edge0/Edge0-8B-A1B-preview',
          installState: ModelInstallState.ready,
          statusMessage: null,
          localPath: '/data/models/edge0-8b-ready',
          diskUsageBytes: BigInt.from(1024 * 1024 * 1000),
          appRamOverheadBytes: BigInt.zero,
          architecture: 'qwen2',
          numHiddenLayers: BigInt.from(32),
          quantization: null,
          supportsVision: true,
          supportsAudio: false,
          supportsThinking: true,
          supportsTools: true,
        );

        final item = ModelManagerNotifier.modelItemFromCatalogueEntry(
          readyEntry,
        );
        expect(item.status, equals(ModelStatus.ready));
        expect(item.installState, equals(ModelInstallState.ready));
        expect(item.isReady, isTrue);
        expect(item.isInstalled, isTrue);
      },
    );

    test(
        'ModelManagerNotifier with only uninstalled models has no active ready model',
        () async {
      final uninstalledOnly = <ModelCatalogueEntry>[
        ModelCatalogueEntry(
          id: 'uninstalled-1',
          hubRepo: 'test/repo-1',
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
          supportsTools: false,
        ),
      ];

      final mock = MockBackendService(catalogue: uninstalledOnly);
      final notifier = ModelManagerNotifier(mock);
      await notifier.refreshCatalogue();

      expect(notifier.state.hasActiveModel, isFalse);
      expect(
        notifier.state.activeModel.id,
        equals(ModelManagerState.noActiveModelId),
      );
      expect(notifier.state.activeModel.isReady, isFalse);
      expect(notifier.state.usedDiskBytes, equals(0));
      notifier.dispose();
    });

    test(
      'refreshStorageStats probes OPFS quota on Web and updates budget bytes',
      () async {
        const int fakeQuota = 1024 * 1024 * 1024 * 32; // 32 GiB
        const int fakeUsage = 1024 * 1024 * 1024 * 4; // 4 GiB

        ModelManagerNotifier.testOpfsQuotaProbe =
            () async => (quotaBytes: fakeQuota, usageBytes: fakeUsage);
        addTearDown(() {
          ModelManagerNotifier.testOpfsQuotaProbe = null;
        });

        final mock = MockBackendService.instant();
        final notifier = ModelManagerNotifier(mock);

        await notifier.refreshStorageStats();

        expect(notifier.state.totalBudgetBytes, equals(fakeQuota));
        expect(notifier.state.usedDiskBytes, equals(fakeUsage));
        expect(notifier.state.storageStatsError, isNull);
        notifier.dispose();
      },
    );

    test(
        'refreshStorageStats surfaces storageStatsError when OPFS quota probe fails',
        () async {
      ModelManagerNotifier.testOpfsQuotaProbe = () async => null;
      addTearDown(() {
        ModelManagerNotifier.testOpfsQuotaProbe = null;
      });

      final mock = MockBackendService.instant();
      final notifier = ModelManagerNotifier(mock);

      await notifier.refreshStorageStats();

      expect(
        notifier.state.storageStatsError,
        equals('Browser storage quota unavailable'),
      );
      notifier.dispose();
    });
  });
}
