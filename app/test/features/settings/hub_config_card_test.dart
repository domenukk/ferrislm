import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/hub_config_card.dart';
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;

import '../../support/test_vault_delegate.dart';

void main() {
  group('L150.F.1 HubConfigCard & HubSettingsPatch Tests', () {
    late BrowserSettingsConfigGateway gateway;

    setUp(() {
      gateway = BrowserSettingsConfigGateway();
    });

    tearDown(() {
      gateway.dispose();
    });

    testWidgets(
      'renders default [hub] settings and persists preset selection, custom endpoint, parallelism slider, and token via gateway',
      (WidgetTester tester) async {
        ConfigHubSectionDto? latestCallbackValue;

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
              secureTokenStorageProvider.overrideWithValue(
                KeystoreSecureTokenStorage(
                  forceVolatileTestMode: true,
                  testVaultDelegate: InMemoryTestVaultDelegate(),
                ),
              ),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: HubConfigCard(
                    gateway: gateway,
                    onChanged: (ConfigHubSectionDto next) {
                      latestCallbackValue = next;
                    },
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(HubConfigCard.cardKey), findsOneWidget);
        expect(find.text(HubConfigCard.cardTitle), findsOneWidget);
        expect(find.byKey(HubConfigCard.presetOfficialKey), findsOneWidget);
        expect(find.byKey(HubConfigCard.presetHfMirrorKey), findsOneWidget);
        expect(find.byKey(HubConfigCard.presetCustomKey), findsOneWidget);
        expect(find.text('4 files'), findsOneWidget);
        expect(find.text(HubConfigCard.tokenAnonymousBadge), findsOneWidget);

        // 1. Tap HF-Mirror preset chip
        await tester.tap(find.byKey(HubConfigCard.presetHfMirrorKey));
        await tester.pumpAndSettle();

        expect(
          latestCallbackValue?.endpoint,
          ConfigHubSectionDto.hfMirrorEndpoint,
        );
        final frb_config.ConfigOverviewDto snapAfterMirror =
            await gateway.snapshot();
        expect(
          snapAfterMirror.hub.endpoint,
          ConfigHubSectionDto.hfMirrorEndpoint,
        );
        expect(snapAfterMirror.tomlText, contains('[hub]'));
        expect(
          snapAfterMirror.tomlText,
          contains('endpoint = "https://hf-mirror.com"'),
        );

        // 2. Tap Custom preset chip and enter a custom HTTPS mirror URL
        await tester.tap(find.byKey(HubConfigCard.presetCustomKey));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(HubConfigCard.endpointFieldKey),
          'https://mirror.internal.example/hf',
        );
        await tester.pump(HubConfigCard.persistenceDebounceDuration);
        await tester.pumpAndSettle();

        final frb_config.ConfigOverviewDto snapAfterCustom =
            await gateway.snapshot();
        expect(
          snapAfterCustom.hub.endpoint,
          'https://mirror.internal.example/hf',
        );

        // 3. Adjust parallel file transfers slider to 8
        final Slider parallelSlider = tester.widget<Slider>(
          find.byKey(HubConfigCard.parallelismSliderKey),
        );
        expect(parallelSlider.onChanged, isNotNull);
        parallelSlider.onChanged!(8.0);
        await tester.pumpAndSettle();

        expect(find.text('8 files'), findsOneWidget);
        final frb_config.ConfigOverviewDto snapAfterParallel =
            await gateway.snapshot();
        expect(snapAfterParallel.hub.maxParallelFiles, 8);
        expect(snapAfterParallel.tomlText, contains('max_parallel_files = 8'));

        // 4. Enter access token and toggle obscure button
        TextField tokenField = tester.widget<TextField>(
          find.byKey(HubConfigCard.tokenFieldKey),
        );
        expect(tokenField.obscureText, isTrue);

        await tester.tap(find.byKey(HubConfigCard.tokenObscureButtonKey));
        await tester.pumpAndSettle();
        tokenField = tester.widget<TextField>(
          find.byKey(HubConfigCard.tokenFieldKey),
        );
        expect(tokenField.obscureText, isFalse);

        await tester.enterText(
          find.byKey(HubConfigCard.tokenFieldKey),
          'hf_secret_token_123',
        );
        await tester.pump(HubConfigCard.persistenceDebounceDuration);
        await tester.pumpAndSettle();

        expect(find.text(HubConfigCard.tokenConfiguredBadge), findsOneWidget);
        final frb_config.ConfigOverviewDto snapAfterToken =
            await gateway.snapshot();
        expect(snapAfterToken.hub.hasToken, isTrue);

        // 5. Clearing access token updates onChanged callback and gateway snapshot
        await tester.enterText(
          find.byKey(HubConfigCard.tokenFieldKey),
          '',
        );
        await tester.pump(HubConfigCard.persistenceDebounceDuration);
        await tester.pumpAndSettle();

        expect(find.text(HubConfigCard.tokenAnonymousBadge), findsOneWidget);
        expect(latestCallbackValue?.hasToken, isFalse);
        final frb_config.ConfigOverviewDto snapAfterClearToken =
            await gateway.snapshot();
        expect(snapAfterClearToken.hub.hasToken, isFalse);
      },
    );

    testWidgets(
      'Gate R: HubConfigCard and HubSettingsPatch reject non-http(s) URL scheme (ftp://...) with inline error',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: HubConfigCard(gateway: gateway),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(HubConfigCard.endpointErrorTextKey), findsNothing);

        // Enter an invalid ftp:// URL into the endpoint field
        await tester.enterText(
          find.byKey(HubConfigCard.endpointFieldKey),
          'ftp://hf-mirror.com',
        );
        await tester.pumpAndSettle();

        // Inline error must be displayed and invalid URL must not be persisted
        expect(find.byKey(HubConfigCard.endpointErrorTextKey), findsOneWidget);
        expect(
          find.textContaining('https:// or http://'),
          findsOneWidget,
        );
        final frb_config.ConfigOverviewDto snap = await gateway.snapshot();
        expect(snap.hub.endpoint, isNot('ftp://hf-mirror.com'));

        // Direct patch validation also rejects ftp:// scheme and out-of-range parallelism
        final HubSettingsPatch badSchemePatch = SettingsHubPatch.hubSettings(
          endpoint: 'ftp://hf-mirror.com',
          maxParallelFiles: 4,
        );
        expect(badSchemePatch.validate, throwsArgumentError);
        await expectLater(
          () => gateway.applyPatch(badSchemePatch),
          throwsArgumentError,
        );

        final HubSettingsPatch zeroParallelPatch = SettingsHubPatch.hubSettings(
          endpoint: 'https://huggingface.co',
          maxParallelFiles: 0,
        );
        expect(zeroParallelPatch.validate, throwsArgumentError);
      },
    );

    testWidgets(
      'HubConfigCard immediately syncs active WebGpuWorkerBackendService endpoint and token',
      (WidgetTester tester) async {
        final WebGpuWorkerBackendService webGpuService =
            WebGpuWorkerBackendService(
          transport: InMemoryWorkerRpcTransport(),
        );
        addTearDown(webGpuService.dispose);

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
              secureTokenStorageProvider.overrideWithValue(
                KeystoreSecureTokenStorage(
                  forceVolatileTestMode: true,
                  testVaultDelegate: InMemoryTestVaultDelegate(),
                ),
              ),
              webGpuWorkerBackendServiceProvider
                  .overrideWithValue(webGpuService),
              backendServiceProvider.overrideWithValue(webGpuService),
            ],
            child: Consumer(
              builder: (BuildContext context, WidgetRef ref, Widget? _) {
                ref.watch(backendServiceProvider);
                return MaterialApp(
                  home: Scaffold(
                    body: SingleChildScrollView(
                      child: HubConfigCard(gateway: gateway),
                    ),
                  ),
                );
              },
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(HubConfigCard.presetHfMirrorKey));
        await tester.pumpAndSettle();
        expect(
          webGpuService.configuredHubEndpoint,
          equals(ConfigHubSectionDto.hfMirrorEndpoint),
        );

        await tester.enterText(
          find.byKey(HubConfigCard.tokenFieldKey),
          'hf_live_card_sync_token',
        );
        await tester.pump(HubConfigCard.persistenceDebounceDuration);
        await tester.pumpAndSettle();
        expect(
          webGpuService.configuredHfToken,
          equals('hf_live_card_sync_token'),
        );
        expect(
          webGpuService.configuredHubEndpoint,
          equals(ConfigHubSectionDto.hfMirrorEndpoint),
        );
      },
    );

    testWidgets(
      'Gate R [#19]: HubConfigCard debounces rapid keystrokes and cancels timers safely on dispose',
      (WidgetTester tester) async {
        final InMemoryTestVaultDelegate vaultDelegate =
            InMemoryTestVaultDelegate();
        final KeystoreSecureTokenStorage storage = KeystoreSecureTokenStorage(
          forceVolatileTestMode: true,
          testVaultDelegate: vaultDelegate,
        );
        final List<ConfigHubSectionDto> emitted = <ConfigHubSectionDto>[];

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
              secureTokenStorageProvider.overrideWithValue(storage),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: HubConfigCard(
                    gateway: gateway,
                    onChanged: emitted.add,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(HubConfigCard.tokenFieldKey),
          'hf_1',
        );
        await tester.pump(const Duration(milliseconds: 50));
        await tester.enterText(
          find.byKey(HubConfigCard.tokenFieldKey),
          'hf_12',
        );
        await tester.pump(const Duration(milliseconds: 50));
        await tester.enterText(
          find.byKey(HubConfigCard.tokenFieldKey),
          'hf_123456',
        );
        // Before debounce fires, writes have not been flushed yet.
        expect(emitted, isEmpty);
        expect(await storage.readHfBearerToken(), isNull);

        await tester.pump(HubConfigCard.persistenceDebounceDuration);
        await tester.pumpAndSettle();
        // Rapid keystrokes coalesced into a single debounced write.
        expect(emitted, hasLength(1));
        expect(await storage.readHfBearerToken(), equals('hf_123456'));

        // Disposing while a debounce timer is pending cancels cleanly with zero errors.
        await tester.enterText(
          find.byKey(HubConfigCard.endpointFieldKey),
          'https://pending-dispose.example',
        );
        await tester.pumpWidget(const SizedBox.shrink());
        await tester.pump(HubConfigCard.persistenceDebounceDuration);
        expect(tester.takeException(), isNull);
        expect(await storage.readHfMirrorUrl(), isNull);
      },
    );
  });
}
