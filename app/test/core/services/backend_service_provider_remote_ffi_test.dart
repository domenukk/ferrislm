import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/frb_backend_service.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/presentation/backend_picker.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/config.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/frb_generated.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../features/settings/recording_config_gateway.dart';
import '../../support/test_vault_delegate.dart';

const String kMockRemoteUrl = 'http://127.0.0.1:8080';
const String kMockBearerToken = 'secret-token-123';

class FakeRustLibApi implements RustLibApi {
  FfiBackendConfig? lastConfiguredBackend;

  @override
  Future<void> crateApiAppConfigureBackend({
    required FfiBackendConfig config,
  }) async {
    lastConfiguredBackend = config;
  }

  @override
  dynamic noSuchMethod(Invocation invocation) {
    return null;
  }
}

ConfigOverviewDto _copyWithEndpoints(
  ConfigOverviewDto dto, {
  String? remoteEndpoint,
  String? defaultBackend,
}) {
  return copyDto(
    dto,
    remoteEndpoint: remoteEndpoint,
    defaultBackend: defaultBackend,
  );
}

RecordingConfigGateway createTestGateway({
  String remoteUrl = kMockRemoteUrl,
  String defaultBackend = 'remote',
}) {
  final initial = _copyWithEndpoints(
    baseConfigDto,
    remoteEndpoint: remoteUrl,
    defaultBackend: defaultBackend,
  );
  return RecordingConfigGateway(
    current: initial,
    reduce: (ConfigOverviewDto dto, SettingsPatch patch) {
      if (patch is RemoteEndpointPatch) {
        return _copyWithEndpoints(dto, remoteEndpoint: patch.endpoint);
      }
      if (patch is DefaultBackendPatch) {
        return _copyWithEndpoints(
          dto,
          defaultBackend: patch.mode.routingTarget,
        );
      }
      return RecordingConfigGateway.reduceCommonPatches(dto, patch);
    },
  );
}

void main() {
  setUp(() {
    KeystoreSecureTokenStorage.debugDefaultTestVaultDelegate =
        InMemoryTestVaultDelegate();
  });

  tearDown(() {
    KeystoreSecureTokenStorage.debugDefaultTestVaultDelegate = null;
  });

  group('backendServiceProvider remote routing (L70.C.1)', () {
    group('when RustLib is uninitialized (pure Dart unit test fallback)', () {
      test(
        'routes to RemoteBackendService on native desktop platform',
        () async {
          final gateway = createTestGateway();
          final container = ProviderContainer(
            overrides: [
              settingsConfigGatewayProvider.overrideWithValue(gateway),
              platformDetectorProvider.overrideWithValue(
                const DefaultPlatformDetector(
                  platformOverride: TargetPlatformType.linux,
                ),
              ),
            ],
          );
          addTearDown(container.dispose);

          await container
              .read(settingsProvider.notifier)
              .setBackendMode(InferenceBackendMode.remoteServer);
          await container
              .read(settingsProvider.notifier)
              .setRemoteUrl(kMockRemoteUrl);
          await container
              .read(settingsProvider.notifier)
              .setBearerToken(kMockBearerToken);

          final service = container.read(backendServiceProvider);
          expect(service, isA<RemoteBackendService>());
          final remote = service as RemoteBackendService;
          expect(remote.baseUrl, equals(kMockRemoteUrl));
          expect(remote.bearerToken, equals(kMockBearerToken));
        },
      );

      test('routes to RemoteBackendService on web platform', () async {
        final gateway = createTestGateway();
        final container = ProviderContainer(
          overrides: [
            settingsConfigGatewayProvider.overrideWithValue(gateway),
            platformDetectorProvider.overrideWithValue(
              const DefaultPlatformDetector(
                platformOverride: TargetPlatformType.web,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await container
            .read(settingsProvider.notifier)
            .setBackendMode(InferenceBackendMode.remoteServer);
        await container
            .read(settingsProvider.notifier)
            .setRemoteUrl(kMockRemoteUrl);

        final service = container.read(backendServiceProvider);
        expect(service, isA<RemoteBackendService>());
      });
    });

    group('when RustLib is initialized', () {
      late FakeRustLibApi fakeApi;

      setUpAll(() {
        fakeApi = FakeRustLibApi();
        RustLib.initMock(api: fakeApi);
      });

      tearDownAll(() {
        RustLib.dispose();
      });

      test(
          'routes to FrbBackendService on native platforms and calls configureBackend with token',
          () async {
        fakeApi.lastConfiguredBackend = null;
        final gateway = createTestGateway();
        final container = ProviderContainer(
          overrides: [
            settingsConfigGatewayProvider.overrideWithValue(gateway),
            platformDetectorProvider.overrideWithValue(
              const DefaultPlatformDetector(
                platformOverride: TargetPlatformType.linux,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await container
            .read(settingsProvider.notifier)
            .setBackendMode(InferenceBackendMode.remoteServer);
        await container
            .read(settingsProvider.notifier)
            .setRemoteUrl(kMockRemoteUrl);
        await container
            .read(settingsProvider.notifier)
            .setBearerToken(kMockBearerToken);

        final service = container.read(backendServiceProvider);
        expect(service, isA<FrbBackendService>());

        // Allow unawaited async configureBackend call to dispatch
        await Future<void>.delayed(Duration.zero);

        expect(fakeApi.lastConfiguredBackend, isNotNull);
        final config = fakeApi.lastConfiguredBackend!;
        expect(
          config,
          equals(
            const FfiBackendConfig.remote(
              url: kMockRemoteUrl,
              authToken: kMockBearerToken,
            ),
          ),
        );
      });

      test(
        'passes null authToken when bearerToken is empty in settings',
        () async {
          fakeApi.lastConfiguredBackend = null;
          final gateway = createTestGateway();
          final container = ProviderContainer(
            overrides: [
              settingsConfigGatewayProvider.overrideWithValue(gateway),
              platformDetectorProvider.overrideWithValue(
                const DefaultPlatformDetector(
                  platformOverride: TargetPlatformType.macos,
                ),
              ),
            ],
          );
          addTearDown(container.dispose);

          await container
              .read(settingsProvider.notifier)
              .setBackendMode(InferenceBackendMode.remoteServer);
          await container
              .read(settingsProvider.notifier)
              .setRemoteUrl(kMockRemoteUrl);
          await container.read(settingsProvider.notifier).setBearerToken('');

          final service = container.read(backendServiceProvider);
          expect(service, isA<FrbBackendService>());

          await Future<void>.delayed(Duration.zero);

          expect(fakeApi.lastConfiguredBackend, isNotNull);
          final config = fakeApi.lastConfiguredBackend!;
          expect(
            config,
            equals(
              const FfiBackendConfig.remote(
                url: kMockRemoteUrl,
                authToken: null,
              ),
            ),
          );
        },
      );

      test(
          'routes to RemoteBackendService on web platform even when RustLib is initialized',
          () async {
        final gateway = createTestGateway();
        final container = ProviderContainer(
          overrides: [
            settingsConfigGatewayProvider.overrideWithValue(gateway),
            platformDetectorProvider.overrideWithValue(
              const DefaultPlatformDetector(
                platformOverride: TargetPlatformType.web,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await container
            .read(settingsProvider.notifier)
            .setBackendMode(InferenceBackendMode.remoteServer);
        await container
            .read(settingsProvider.notifier)
            .setRemoteUrl(kMockRemoteUrl);

        final service = container.read(backendServiceProvider);
        expect(service, isA<RemoteBackendService>());
      });
    });
  });
}
