import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import '../../support/test_vault_delegate.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/features/model/presentation/hf_mirror_settings_dialog.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_manager_screen.dart';

void main() {
  group('L70.C.3 HfMirrorSettings Persistence Tests', () {
    const String testMirrorUrl = 'https://mirror.internal.flm.org';
    const String testBearerToken = 'hf_test_secret_token_1234567890';

    KeystoreSecureTokenStorage createTestStorage() =>
        KeystoreSecureTokenStorage(
          forceVolatileTestMode: true,
          testVaultDelegate: InMemoryTestVaultDelegate(),
        );

    testWidgets(
      'HfMirrorSettingsDialog defaults mirror URL to empty so saving only a token never redirects to hf-mirror.com',
      (tester) async {
        final KeystoreSecureTokenStorage storage = createTestStorage();
        final WebGpuWorkerBackendService webGpuService =
            WebGpuWorkerBackendService(
          transport: InMemoryWorkerRpcTransport(),
        );
        addTearDown(webGpuService.dispose);

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              secureTokenStorageProvider.overrideWithValue(storage),
              webGpuWorkerBackendServiceProvider
                  .overrideWithValue(webGpuService),
              backendServiceProvider.overrideWithValue(webGpuService),
            ],
            child: Consumer(
              builder: (BuildContext context, WidgetRef ref, Widget? _) {
                ref.watch(backendServiceProvider);
                return const MaterialApp(
                  home: Scaffold(body: HfMirrorSettingsDialog()),
                );
              },
            ),
          ),
        );
        await tester.pumpAndSettle();

        final TextFormField urlField = tester.widget<TextFormField>(
          find.byKey(const Key('hf_mirror_url_field')),
        );
        expect(urlField.initialValue, equals(''));
        expect(find.text('https://hf-mirror.com'), findsNothing);
        expect(find.byKey(const Key('hf_mirror_url_field')), findsOneWidget);
        expect(find.byKey(const Key('hf_mirror_token_field')), findsOneWidget);
        expect(find.byKey(const Key('hf_mirror_save_button')), findsOneWidget);

        // Save only an HF token without typing a mirror URL.
        await tester.enterText(
          find.byKey(const Key('hf_mirror_token_field')),
          testBearerToken,
        );
        await tester.tap(find.byKey(const Key('hf_mirror_save_button')));
        await tester.pumpAndSettle();

        expect(await storage.readHfMirrorUrl(), isNull);
        expect(await storage.readHfBearerToken(), equals(testBearerToken));
        expect(webGpuService.configuredHubEndpoint, isNull);
        expect(webGpuService.effectiveHubBaseUrl, isNull);
        expect(webGpuService.configuredHfToken, equals(testBearerToken));
      },
    );

    testWidgets(
      'HfMirrorSettingsDialog loads persisted credentials from SecureTokenStorage',
      (tester) async {
        final KeystoreSecureTokenStorage storage = createTestStorage();
        await storage.writeHfMirrorUrl(testMirrorUrl);
        await storage.writeHfBearerToken(testBearerToken);

        await tester.pumpWidget(
          ProviderScope(
            overrides: [secureTokenStorageProvider.overrideWithValue(storage)],
            child: const MaterialApp(
              home: Scaffold(body: HfMirrorSettingsDialog()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text(testMirrorUrl), findsOneWidget);
        expect(find.text(testBearerToken), findsOneWidget);
      },
    );

    testWidgets(
      'HfMirrorSettingsDialog saves edited URL and token to SecureTokenStorage on Save & Close',
      (tester) async {
        final KeystoreSecureTokenStorage storage = createTestStorage();

        var savedCalled = false;
        await tester.pumpWidget(
          ProviderScope(
            overrides: [secureTokenStorageProvider.overrideWithValue(storage)],
            child: MaterialApp(
              home: Scaffold(
                body: HfMirrorSettingsDialog(onSaved: () => savedCalled = true),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(const Key('hf_mirror_url_field')),
          testMirrorUrl,
        );
        await tester.enterText(
          find.byKey(const Key('hf_mirror_token_field')),
          testBearerToken,
        );
        await tester.tap(find.byKey(const Key('hf_mirror_save_button')));
        await tester.pumpAndSettle();

        expect(savedCalled, isTrue);
        expect(await storage.readHfMirrorUrl(), equals(testMirrorUrl));
        expect(await storage.readHfBearerToken(), equals(testBearerToken));
      },
    );

    testWidgets(
      'ModelManagerScreen opens HfMirrorSettingsDialog and persists token',
      (tester) async {
        tester.view.physicalSize = const Size(1024, 1400);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final KeystoreSecureTokenStorage storage = createTestStorage();
        final MockBackendService mockBackend = MockBackendService.instant();

        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              secureTokenStorageProvider.overrideWithValue(storage),
              backendServiceProvider.overrideWithValue(mockBackend),
            ],
            child: const MaterialApp(home: ModelManagerScreen()),
          ),
        );
        await tester.pumpAndSettle();

        // Tap mirror settings button in app bar
        await tester.tap(find.byKey(const Key('model_manager_more_menu')));
        await tester.pumpAndSettle();
        await tester
            .tap(find.byKey(const Key('model_manager_hf_mirror_button')));
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('hf_mirror_save_button')), findsOneWidget);

        await tester.enterText(
          find.byKey(const Key('hf_mirror_url_field')),
          testMirrorUrl,
        );
        await tester.enterText(
          find.byKey(const Key('hf_mirror_token_field')),
          testBearerToken,
        );
        await tester.tap(find.byKey(const Key('hf_mirror_save_button')));
        await tester.pumpAndSettle();

        expect(await storage.readHfMirrorUrl(), equals(testMirrorUrl));
        expect(await storage.readHfBearerToken(), equals(testBearerToken));
      },
    );

    testWidgets(
      'HfMirrorSettingsDialog immediately syncs active WebGpuWorkerBackendService Hub credentials on save',
      (tester) async {
        final KeystoreSecureTokenStorage storage = createTestStorage();
        final WebGpuWorkerBackendService webGpuService =
            WebGpuWorkerBackendService(
          transport: InMemoryWorkerRpcTransport(),
        );
        addTearDown(webGpuService.dispose);

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              secureTokenStorageProvider.overrideWithValue(storage),
              webGpuWorkerBackendServiceProvider
                  .overrideWithValue(webGpuService),
              backendServiceProvider.overrideWithValue(webGpuService),
            ],
            child: Consumer(
              builder: (BuildContext context, WidgetRef ref, Widget? _) {
                ref.watch(backendServiceProvider);
                return const MaterialApp(
                  home: Scaffold(body: HfMirrorSettingsDialog()),
                );
              },
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(const Key('hf_mirror_url_field')),
          testMirrorUrl,
        );
        await tester.enterText(
          find.byKey(const Key('hf_mirror_token_field')),
          testBearerToken,
        );
        await tester.tap(find.byKey(const Key('hf_mirror_save_button')));
        await tester.pumpAndSettle();

        expect(webGpuService.configuredHubEndpoint, equals(testMirrorUrl));
        expect(webGpuService.configuredHfToken, equals(testBearerToken));
        expect(webGpuService.effectiveHubBaseUrl, equals(testMirrorUrl));
      },
    );
  });
}
