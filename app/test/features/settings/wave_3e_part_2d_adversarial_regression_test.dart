import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:ferrislm_app/src/app.dart';
import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/core/startup/app_startup_controller.dart';
import 'package:ferrislm_app/src/core/theme/app_theme_mode.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_routing_override_provider.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/presentation/cloud_tier_controls.dart';
import 'package:ferrislm_app/src/features/model/presentation/hf_mirror_settings_dialog.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_card.dart';
import 'package:ferrislm_app/src/features/model/providers/model_card_summary_provider.dart';
import 'package:ferrislm_app/src/features/models/providers/model_provider.dart';
import 'package:ferrislm_app/src/features/settings/data/browser_config_storage.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_error.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/hub_config_card.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_load_state.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/catalogue.dart' as frb_catalogue;
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:ferrislm_app/src/rust/api/storage.dart' as frb_storage;
import 'package:ferrislm_app/src/rust/frb_generated.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';
import '../../support/test_vault_delegate.dart';
import 'recording_config_gateway.dart';

const String _kBrowserConfigStorageKey = 'flm_browser_config_v1';
const String _kSecretBeforeInit = 'flm_web_secret_before_rust_init';
const String _kSecretDuringInit = 'flm_web_secret_during_rust_init';
const List<int> _kRustMagicPrefix = <int>[0x45, 0x30, 0x45, 0x4E, 0x43];

final class _FlippingVaultDelegate implements VaultFfiDelegate {
  bool ready = false;

  @override
  bool get isReady => ready;

  @override
  Uint8List encryptSecret({
    required Uint8List masterKey,
    required String wireKey,
    required String plaintext,
  }) {
    final BytesBuilder builder = BytesBuilder()
      ..add(_kRustMagicPrefix)
      ..add(utf8.encode('$wireKey::$plaintext'));
    return builder.toBytes();
  }

  @override
  String decryptSecret({
    required Uint8List masterKey,
    required String wireKey,
    required Uint8List envelope,
  }) {
    if (envelope.length < _kRustMagicPrefix.length) {
      throw StateError('Truncated Rust vault envelope');
    }
    for (int i = 0; i < _kRustMagicPrefix.length; i++) {
      if (envelope[i] != _kRustMagicPrefix[i]) {
        throw StateError('Invalid Rust vault magic header');
      }
    }
    final String body = utf8.decode(envelope.sublist(_kRustMagicPrefix.length));
    final String expectedPrefix = '$wireKey::';
    if (!body.startsWith(expectedPrefix)) {
      throw StateError('Mismatched Rust vault AAD wireKey');
    }
    return body.substring(expectedPrefix.length);
  }

  @override
  Future<void> writeSecret({
    required String vaultPath,
    required String wireKey,
    required String secret,
    Uint8List? customMasterKey,
  }) =>
      throw UnimplementedError();

  @override
  Future<String?> readSecret({
    required String vaultPath,
    required String wireKey,
    Uint8List? customMasterKey,
  }) =>
      throw UnimplementedError();

  @override
  Future<bool> deleteSecret({
    required String vaultPath,
    required String wireKey,
    Uint8List? customMasterKey,
  }) =>
      throw UnimplementedError();

  @override
  Future<Map<String, Uint8List>> listCiphertexts({
    required String vaultPath,
    Uint8List? customMasterKey,
  }) =>
      throw UnimplementedError();
}

final class _TagAuthenticatedWebCryptoDouble
    implements WebSessionCryptoDelegate {
  static const int _versionByte = 0x01;
  static const int _fnvOffset = 0x811C9DC5;
  static const int _fnvPrime = 0x01000193;
  static const int _mask31 = 0x7FFFFFFF;
  static const int _byteMask = 0xFF;

  int _ivSeq = 0;

  int _mac(Uint8List key, String wireKey, Uint8List cipher, int iv) {
    int acc = _fnvOffset ^ iv;
    for (final int b in key) {
      acc = ((acc ^ b) * _fnvPrime) & _mask31;
    }
    for (final int b in utf8.encode(wireKey)) {
      acc = ((acc ^ b) * _fnvPrime) & _mask31;
    }
    for (final int b in cipher) {
      acc = ((acc ^ b) * _fnvPrime) & _mask31;
    }
    return acc;
  }

  @override
  Future<Uint8List> encryptSecret({
    required Uint8List masterKey,
    required String wireKey,
    required String plaintext,
  }) async {
    final int iv = ++_ivSeq;
    final Uint8List raw = Uint8List.fromList(utf8.encode(plaintext));
    final Uint8List outBody = Uint8List(raw.length);
    for (int i = 0; i < raw.length; i++) {
      outBody[i] =
          (raw[i] + masterKey[i % masterKey.length] + iv + i) & _byteMask;
    }
    final int tag = _mac(masterKey, wireKey, outBody, iv);
    final BytesBuilder builder = BytesBuilder()
      ..addByte(_versionByte)
      ..add(<int>[
        (iv >> 24) & _byteMask,
        (iv >> 16) & _byteMask,
        (iv >> 8) & _byteMask,
        iv & _byteMask,
      ])
      ..add(outBody)
      ..add(<int>[
        (tag >> 24) & _byteMask,
        (tag >> 16) & _byteMask,
        (tag >> 8) & _byteMask,
        tag & _byteMask,
      ]);
    return builder.toBytes();
  }

  @override
  Future<String> decryptSecret({
    required Uint8List masterKey,
    required String wireKey,
    required Uint8List envelope,
  }) async {
    if (envelope.length < 9 || envelope[0] != _versionByte) {
      throw StateError('Invalid WebCrypto v1 envelope header');
    }
    final int iv = (envelope[1] << 24) |
        (envelope[2] << 16) |
        (envelope[3] << 8) |
        envelope[4];
    final Uint8List body = envelope.sublist(5, envelope.length - 4);
    final int actualTag = (envelope[envelope.length - 4] << 24) |
        (envelope[envelope.length - 3] << 16) |
        (envelope[envelope.length - 2] << 8) |
        envelope[envelope.length - 1];
    if (actualTag != _mac(masterKey, wireKey, body, iv)) {
      throw StateError('WebCrypto authentication tag mismatch');
    }
    final Uint8List plain = Uint8List(body.length);
    for (int i = 0; i < body.length; i++) {
      plain[i] =
          (body[i] - masterKey[i % masterKey.length] - iv - i) & _byteMask;
    }
    return utf8.decode(plain);
  }
}

final class _DummyActiveTierRoster implements frb_catalogue.ActiveTierRoster {
  const _DummyActiveTierRoster();

  @override
  dynamic noSuchMethod(Invocation invocation) => null;
}

final class _ThrowingPartialMockRustLibApi implements RustLibApi {
  @override
  dynamic noSuchMethod(Invocation invocation) =>
      throw UnimplementedError('Partial mock called: ${invocation.memberName}');
}

final class _NoopBackendService implements BackendService {
  @override
  dynamic noSuchMethod(Invocation invocation) =>
      throw UnimplementedError('Unused BackendService method');
}

final class _PassiveModelManagerNotifier extends ModelManagerNotifier {
  _PassiveModelManagerNotifier(List<ModelItem> models)
      : super(_NoopBackendService()) {
    state = state.copyWith(
      models: models,
      catalogueState: ModelCatalogueLoadState.loaded,
    );
  }

  @override
  Future<void> refreshCatalogue() async {}

  @override
  Future<void> checkCapabilities() async {}

  @override
  Future<void> deleteModel(String id) async {}
}

final class _BootstrapRaceGateway implements SettingsConfigGateway {
  _BootstrapRaceGateway({
    required this.preBootstrapBlocker,
    required this.postBootstrapDto,
  });

  final Completer<void> preBootstrapBlocker;
  final frb_config.ConfigOverviewDto postBootstrapDto;
  final StreamController<frb_config.ConfigOverviewDto> updatesController =
      StreamController<frb_config.ConfigOverviewDto>.broadcast();
  bool bootstrapFinished = false;
  int snapshotCalls = 0;

  @override
  Future<frb_config.ConfigOverviewDto> snapshot() async {
    snapshotCalls += 1;
    if (!bootstrapFinished) {
      await preBootstrapBlocker.future;
      throw const ConfigStoreUnavailable(reason: 'init_app still running');
    }
    return postBootstrapDto;
  }

  @override
  Future<frb_config.ConfigOverviewDto> apply(SettingsPatch patch) async =>
      postBootstrapDto;

  @override
  Stream<frb_config.ConfigOverviewDto> updates() => updatesController.stream;
}

final class _TransientNonSettingsErrorGateway implements SettingsConfigGateway {
  _TransientNonSettingsErrorGateway(this.current);

  frb_config.ConfigOverviewDto current;
  bool failNextWithStateError = false;
  final StreamController<frb_config.ConfigOverviewDto> updatesController =
      StreamController<frb_config.ConfigOverviewDto>.broadcast();

  @override
  Future<frb_config.ConfigOverviewDto> snapshot() async => current;

  @override
  Future<frb_config.ConfigOverviewDto> apply(SettingsPatch patch) async {
    if (failNextWithStateError) {
      failNextWithStateError = false;
      throw StateError('Transient non-SettingsConfigError failure');
    }
    current = RecordingConfigGateway.reduceCommonPatches(current, patch);
    return current;
  }

  @override
  Stream<frb_config.ConfigOverviewDto> updates() => updatesController.stream;
}

final class _FailingSecureTokenStorage implements SecureTokenStorage {
  @override
  StorageSecurityMode get securityMode => StorageSecurityMode.encryptedKeystore;

  @override
  List<String> get auditLog => const <String>[];

  @override
  Future<String?> readToken(SecureTokenKey key) async => null;

  @override
  Future<void> writeToken(SecureTokenKey key, String token) async {
    throw StateError('Secure keystore locked for ${key.wireName}');
  }

  @override
  Future<void> saveToken(SecureTokenKey key, String token) =>
      writeToken(key, token);

  @override
  Future<void> deleteToken(SecureTokenKey key) async {
    throw StateError('Secure keystore delete failed for ${key.wireName}');
  }

  @override
  Future<void> writeBearerToken(String token) =>
      writeToken(SecureTokenKey.apiBearerToken, token);

  @override
  Future<String?> readBearerToken() => readToken(SecureTokenKey.apiBearerToken);

  @override
  Future<void> deleteBearerToken() =>
      deleteToken(SecureTokenKey.apiBearerToken);

  @override
  Future<void> writeHfBearerToken(String token) =>
      writeToken(SecureTokenKey.hfBearerToken, token);

  @override
  Future<String?> readHfBearerToken() =>
      readToken(SecureTokenKey.hfBearerToken);

  @override
  Future<void> deleteHfBearerToken() =>
      deleteToken(SecureTokenKey.hfBearerToken);

  @override
  Future<void> writeHfMirrorUrl(String url) =>
      writeToken(SecureTokenKey.hfMirrorUrl, url);

  @override
  Future<String?> readHfMirrorUrl() => readToken(SecureTokenKey.hfMirrorUrl);

  @override
  Future<void> deleteHfMirrorUrl() => deleteToken(SecureTokenKey.hfMirrorUrl);
}

void main() {
  group('Wave 3E Part-2D Adversarial Gate R Regression Suite', () {
    test(
      'Gate R [P1-1]: Web browser session mode preserves readable AEAD envelope across RustLib.init and RustLib.dispose transitions',
      () async {
        final _FlippingVaultDelegate vaultDelegate = _FlippingVaultDelegate();
        final _TagAuthenticatedWebCryptoDouble webCrypto =
            _TagAuthenticatedWebCryptoDouble();
        final KeystoreSecureTokenStorage webStorage =
            KeystoreSecureTokenStorage(
          isWebRuntimeOverride: true,
          testVaultDelegate: vaultDelegate,
          testWebCryptoDelegate: webCrypto,
        );

        // 1. Write before RustLib.init() (vaultDelegate.isReady == false)
        vaultDelegate.ready = false;
        await webStorage.writeBearerToken(_kSecretBeforeInit);
        expect(await webStorage.readBearerToken(), equals(_kSecretBeforeInit));

        // 2. Flip vaultDelegate.isReady -> true (RustLib.init() completed)
        vaultDelegate.ready = true;
        expect(
          await webStorage.readBearerToken(),
          equals(_kSecretBeforeInit),
          reason:
              'Token written before RustLib.init() must remain readable after RustLib.init()',
        );

        // 3. Write while RustLib.init() is active, then flip ready -> false (RustLib.dispose())
        await webStorage.writeHfBearerToken(_kSecretDuringInit);
        expect(
          await webStorage.readHfBearerToken(),
          equals(_kSecretDuringInit),
        );
        vaultDelegate.ready = false;
        expect(
          await webStorage.readHfBearerToken(),
          equals(_kSecretDuringInit),
          reason:
              'Token written in browser session mode must remain readable after RustLib.dispose()',
        );

        // 4. Bonus: pre-existing Rust vault envelope injected while ready == true dispatches by magic header
        vaultDelegate.ready = true;
        final Uint8List rustEnv = vaultDelegate.encryptSecret(
          masterKey: Uint8List.fromList(List<int>.filled(32, 0x07)),
          wireKey: SecureTokenKey.hfMirrorUrl.wireName,
          plaintext: 'https://hf-mirror.com',
        );
        webStorage.replaceVolatileCiphertextForTesting(
          SecureTokenKey.hfMirrorUrl.wireName,
          rustEnv,
        );
        expect(
          await webStorage.readHfMirrorUrl(),
          equals('https://hf-mirror.com'),
        );
      },
    );

    test(
      'Gate R [P1-3 (Dart)]: CloudProviderPresetOption.detectFromUrlAndToken enforces exact host matching and rejects subdomain, prefix, path, and userinfo @ spoofs',
      () {
        // Spoofed URLs MUST NOT match Google / Anthropic / OpenRouter / OpenAI
        for (final String spoofUrl in <String>[
          'https://evilgenerativelanguage.googleapis.com/v1beta',
          'https://generativelanguage.googleapis.com.evil.com/v1beta',
          'https://generativelanguage.googleapis.com@evil.com/v1beta',
          'https://@generativelanguage.googleapis.com/v1beta',
          'https://evil.com/generativelanguage.googleapis.com',
          'https://evilapi.anthropic.com/v1',
          'https://api.anthropic.com.evil.com/v1',
          'https://api.anthropic.com@evil.com/v1',
          'https://evilopenrouter.ai/api/v1',
          'https://openrouter.ai@evil.com/api/v1',
          'https://evilapi.openai.com/v1',
          'https://api.openai.com.evil.com/v1',
          'https://generativelanguage.googleapis.com../v1beta',
        ]) {
          expect(
            CloudProviderPresetOption.detectFromUrlAndToken(
              url: spoofUrl,
              token: '',
            ),
            equals(CloudProviderPresetOption.flmServe),
            reason: 'Spoofed URL must not match cloud preset: $spoofUrl',
          );
        }

        // Userinfo @ spoof with Google/Anthropic-shaped token MUST STILL reject Google/Anthropic
        expect(
          CloudProviderPresetOption.detectFromUrlAndToken(
            url: 'https://generativelanguage.googleapis.com@evil.com/v1beta',
            token: 'AIzaSySpoofAttempt12345',
          ),
          equals(CloudProviderPresetOption.flmServe),
        );

        // Canonical exact hosts (including uppercase & single trailing FQDN dot) MUST match
        expect(
          CloudProviderPresetOption.detectFromUrlAndToken(
            url: 'https://GENERATIVELANGUAGE.GOOGLEAPIS.COM./v1beta',
            token: '',
          ),
          equals(CloudProviderPresetOption.google),
        );
        expect(
          CloudProviderPresetOption.detectFromUrlAndToken(
            url: 'https://api.anthropic.com./v1',
            token: '',
          ),
          equals(CloudProviderPresetOption.anthropic),
        );
        expect(
          CloudProviderPresetOption.detectFromUrlAndToken(
            url: 'https://openrouter.ai/api/v1',
            token: '',
          ),
          equals(CloudProviderPresetOption.openrouter),
        );
        expect(
          CloudProviderPresetOption.detectFromUrlAndToken(
            url: 'https://api.openai.com/v1',
            token: '',
          ),
          equals(CloudProviderPresetOption.openai),
        );
        expect(
          CloudProviderPresetOption.detectFromUrlAndToken(
            url: '',
            token: 'AIzaSyValidEmptyUrlKey',
          ),
          equals(CloudProviderPresetOption.google),
        );
        expect(
          CloudProviderPresetOption.detectFromUrlAndToken(
            url: '',
            token: 'sk-ant-api03-valid',
          ),
          equals(CloudProviderPresetOption.anthropic),
        );
      },
    );

    test(
      'Gate R [P1-4]: BrowserSettingsConfigGateway + UnifiedTierCatalogueNotifier persist remoteModels, activeModelTiers, and subagentRoleTiers without self-wiping newly added cloud models',
      () async {
        const BrowserConfigStorage storage = BrowserConfigStorage();
        storage.write(_kBrowserConfigStorageKey, '');

        final BrowserSettingsConfigGateway writerGateway =
            BrowserSettingsConfigGateway(storage: storage);
        addTearDown(writerGateway.dispose);

        final UnifiedTierCatalogueNotifier writerNotifier =
            UnifiedTierCatalogueNotifier(gateway: writerGateway);
        addTearDown(writerNotifier.dispose);
        await Future<void>.delayed(const Duration(milliseconds: 20));

        final String addedId = await writerNotifier.addRemoteCatalogueModel(
          preset: CloudProviderPresetOption.openai,
          remoteModelId: 'gpt-4.1-mini',
          endpointUrl: 'https://api.openai.com/v1',
          displayName: 'GPT-4.1 Mini Web',
          assignActiveTier: ModelTierSlotOption.smallCloud,
          contextWindowTokens: 128000,
        );
        writerNotifier.setSubagentRoleTier(
          'coder',
          ModelTierSlotOption.smallCloud,
        );
        await Future<void>.delayed(const Duration(milliseconds: 50));

        expect(addedId, equals('cloud:openai/gpt-4.1-mini'));
        expect(
          writerNotifier.state.cloudCatalogueModels,
          containsPair('cloud:openai/gpt-4.1-mini', 'GPT-4.1 Mini Web'),
          reason:
              'Adding a cloud model in browser mode must not be wiped by subsequent tier patch broadcasts',
        );
        expect(
          writerNotifier.state.activeTierRoster[ModelTierSlotOption.smallCloud],
          equals('cloud:openai/gpt-4.1-mini'),
        );

        // Reload in a brand-new gateway + notifier from BrowserConfigStorage
        final BrowserSettingsConfigGateway readerGateway =
            BrowserSettingsConfigGateway(storage: storage);
        addTearDown(readerGateway.dispose);
        final frb_config.ConfigOverviewDto reloadedDto =
            await readerGateway.snapshot();
        expect(reloadedDto.remoteModels, hasLength(1));
        expect(
            reloadedDto.remoteModels.single.id, equals('openai/gpt-4.1-mini'));
        expect(
          reloadedDto.activeModelTiers.any(
            (e) =>
                e.slot == 'small_cloud' && e.modelId == 'openai/gpt-4.1-mini',
          ),
          isTrue,
          reason:
              'activeModelTiers must round-trip through BrowserConfigStorage',
        );
        expect(
          reloadedDto.subagentRoleTiers.any(
            (e) => e.role == 'coder' && e.slot == 'small_cloud',
          ),
          isTrue,
          reason:
              'subagentRoleTiers must round-trip through BrowserConfigStorage',
        );

        final UnifiedTierCatalogueNotifier readerNotifier =
            UnifiedTierCatalogueNotifier(gateway: readerGateway);
        addTearDown(readerNotifier.dispose);
        await Future<void>.delayed(const Duration(milliseconds: 30));

        expect(
          readerNotifier.state.cloudCatalogueModels,
          containsPair('cloud:openai/gpt-4.1-mini', 'GPT-4.1 Mini Web'),
        );
        expect(
          readerNotifier.state.activeTierRoster[ModelTierSlotOption.smallCloud],
          equals('cloud:openai/gpt-4.1-mini'),
        );
        expect(
          readerNotifier.state.subagentTierMatrix['coder'],
          equals(ModelTierSlotOption.smallCloud),
        );

        // Removing the cloud model persists removal to BrowserConfigStorage
        final bool removed = await readerNotifier.removeRemoteCatalogueModel(
          'cloud:openai/gpt-4.1-mini',
        );
        expect(removed, isTrue);
        await Future<void>.delayed(const Duration(milliseconds: 30));
        final BrowserSettingsConfigGateway postDeleteGateway =
            BrowserSettingsConfigGateway(storage: storage);
        addTearDown(postDeleteGateway.dispose);
        final frb_config.ConfigOverviewDto postDeleteDto =
            await postDeleteGateway.snapshot();
        expect(postDeleteDto.remoteModels, isEmpty);
      },
    );

    testWidgets(
      'Gate R [P1-5a]: ModelCard._pickTier catches setActiveTierModel failures via NotificationCoordinator and guards unmounted WidgetRef after dialog await',
      (WidgetTester tester) async {
        const ModelItem cloudModel = ModelItem(
          id: 'cloud:openai/gpt-4.1-mini',
          name: 'GPT-4.1 Mini',
          description: 'Cloud test model',
          sizeBytes: 0,
          capabilities: ModelModalityCapabilities(
            supportsVision: true,
            supportsAudio: false,
            supportsThinking: false,
            supportsTools: true,
          ),
          status: ModelStatus.ready,
        );
        final UnifiedTierCatalogueNotifier failingTierNotifier =
            UnifiedTierCatalogueNotifier(
          setActiveTierModelFfi: (
              {required String tier, String? modelId}) async {
            throw StateError('Simulated FFI tier failure for $tier');
          },
        );
        final _PassiveModelManagerNotifier managerNotifier =
            _PassiveModelManagerNotifier(const <ModelItem>[cloudModel]);

        final ValueNotifier<bool> showCard = ValueNotifier<bool>(true);
        addTearDown(showCard.dispose);

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            unifiedTierCatalogueProvider
                .overrideWith((ref) => failingTierNotifier),
            modelManagerProvider.overrideWith((ref) => managerNotifier),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: ValueListenableBuilder<bool>(
                  valueListenable: showCard,
                  builder: (BuildContext context, bool visible, _) {
                    if (!visible) {
                      return const SizedBox.shrink();
                    }
                    return ModelCard(
                      model: cloudModel,
                      notifier: managerNotifier,
                      verdict: const BrowserModelVerdict.runnable(),
                    );
                  },
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Trigger _pickTier when setActiveTierModel throws -> must surface via NotificationCoordinator without uncaught exception
        await tester.tap(
          find.byKey(const Key('model_card_menu_cloud:openai/gpt-4.1-mini')),
        );
        await tester.pumpAndSettle();
        await tester.tap(find.text('Assign tier…'));
        await tester.pumpAndSettle();
        await tester.tap(find.text('Cloud Small'));
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(
          container.read(notificationCoordinatorProvider).activeToast?.severity,
          equals(NoticeSeverity.error),
        );

        // 2. Open Assign tier… dialog, unmount ModelCard before selecting option -> must not touch unmounted WidgetRef
        await tester.tap(
          find.byKey(const Key('model_card_menu_cloud:openai/gpt-4.1-mini')),
        );
        await tester.pumpAndSettle();
        await tester.tap(find.text('Assign tier…'));
        await tester.pumpAndSettle();

        showCard.value = false;
        await tester.pump();

        await tester.tap(find.text('Cloud Large'));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
      },
    );

    test(
      'Gate R [P1-5b]: Partial RustLib.initMock does not trigger unimplemented FRB calls in selectModel, modelCardSummaryProvider, evaluateModelFitnessFfi, scheduleTurnWithPreAgent, or StorageAnalyzerFfiBindings',
      () async {
        RustLib.initMock(api: _ThrowingPartialMockRustLibApi());
        addTearDown(() {
          if (RustLib.instance.initialized) {
            RustLib.dispose();
          }
        });
        expect(RustLib.instance.initialized, isTrue);
        expect(isRealRustLibBridgeReady, isFalse);

        // 1. selectModel returns cleanly without calling crateApiModelSelectSelectModel
        await selectModel(_NoopBackendService(), 'local/qwen3-4b');

        // 2. modelCardSummaryProvider returns null cleanly without calling fetchHubModelCardSummary
        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);
        final String? summary = await container.read(
          modelCardSummaryProvider('Qwen/Qwen3-4B').future,
        );
        expect(summary, isNull);

        // 3. evaluateModelFitnessFfi uses fallback evaluator cleanly without calling dispatchKeyAction
        final ModelFitnessDto fitness = await evaluateModelFitnessFfi(
          modelId: 'Qwen/Qwen3-4B',
          weightBytes: 2 * 1024 * 1024 * 1024,
          availableRamBytes: 16 * 1024 * 1024 * 1024,
          evaluator: ({
            required String modelId,
            required int weightBytes,
            int? numHiddenLayers,
            required int availableRamBytes,
          }) =>
              ModelFitnessDto(
            modelId: modelId,
            verdict: ModelFitVerdict.fit,
            badgeLabel: fitBadgeComfortable,
            plannedContextLen: 8192,
            plannedPrefillChunk: 2048,
            residentWeightBytes: weightBytes,
            kvCacheBytes: 0,
            totalPlannedBytes: weightBytes,
            availableBudgetBytes: availableRamBytes,
            shortfallBytes: 0,
          ),
        );
        expect(fitness.verdict, equals(ModelFitVerdict.fit));

        // 4. ComposerRoutingOverrideNotifier.scheduleTurnWithPreAgent uses deterministic directive without calling crateApiCatalogueParseTurnRoutingDirective
        final ComposerRoutingOverrideNotifier routing =
            ComposerRoutingOverrideNotifier();
        addTearDown(routing.dispose);
        final TurnScheduleTraceProvenance trace =
            await routing.scheduleTurnWithPreAgent(
          userRequest: 'Hello',
          estimatedPromptTokens: 4,
        );
        expect(trace.initialTier, equals('tiny'));

        // 5. StorageAnalyzerFfiBindings.isActiveOrRustInitialized is false under partial mock
        frb_storage.StorageAnalyzerFfiBindings.active = null;
        expect(
          frb_storage.StorageAnalyzerFfiBindings.isActiveOrRustInitialized,
          isFalse,
        );
      },
    );

    test(
      'Gate R [P1-5c]: UnifiedTierCatalogueNotifier FIFO _enqueue prevents failed mutation rollback from clobbering concurrent committed mutation',
      () async {
        final Completer<void> failFirstGate = Completer<void>();
        final UnifiedTierCatalogueNotifier notifier =
            UnifiedTierCatalogueNotifier(
          setActiveTierModelFfi: (
              {required String tier, String? modelId}) async {
            if (tier == ModelTierSlotOption.smallCloud.slug) {
              await failFirstGate.future;
              throw StateError('Rejected small_cloud');
            }
            return const _DummyActiveTierRoster();
          },
        );
        addTearDown(notifier.dispose);

        final Future<void> firstOp = notifier.setActiveTierModel(
          ModelTierSlotOption.smallCloud,
          'cloud:openai/gpt-4.1-mini',
        );
        final Future<void> secondOp = notifier.setActiveTierModel(
          ModelTierSlotOption.largeCloud,
          'cloud:anthropic/claude-sonnet-4-5',
        );

        await Future<void>.delayed(const Duration(milliseconds: 10));
        failFirstGate.complete();

        await expectLater(firstOp, throwsStateError);
        await secondOp;

        expect(
          notifier.state.activeTierRoster[ModelTierSlotOption.smallCloud],
          isNull,
          reason: 'Failed first op must roll back its own slot',
        );
        expect(
          notifier.state.activeTierRoster[ModelTierSlotOption.largeCloud],
          equals('cloud:anthropic/claude-sonnet-4-5'),
          reason:
              'Rollback of failed first op must NEVER clobber concurrent committed second op',
        );
      },
    );

    testWidgets(
      'Gate R [P1-6a]: FlmApp reloads in-flight SettingsLoading and UnifiedTierCatalogueNotifier when isBootstrapComplete flips to true after splash deadline',
      (WidgetTester tester) async {
        final Completer<void> bootstrapCompleter = Completer<void>();
        final Completer<void> preBootstrapSnapshotBlocker = Completer<void>();
        final frb_config.ConfigOverviewDto readyDto = copyDto(
          baseConfigDto,
          activePreset: 'rust_ace',
          remoteModels: const <frb_config.ConfigRemoteModelEntryDto>[
            frb_config.ConfigRemoteModelEntryDto(
              id: 'google/gemini-2.5-pro',
              displayName: 'Gemini 2.5 Pro Post-Init',
              preset: 'google',
              endpointUrl: 'https://generativelanguage.googleapis.com/v1beta',
              remoteModelId: 'gemini-2.5-pro',
              hasApiKey: true,
              contextWindow: 1048576,
              candidateTiers: <String>['large_cloud'],
              useCaseTags: <String>['coding'],
            ),
          ],
        );
        final _BootstrapRaceGateway raceGateway = _BootstrapRaceGateway(
          preBootstrapBlocker: preBootstrapSnapshotBlocker,
          postBootstrapDto: readyDto,
        );
        addTearDown(raceGateway.updatesController.close);

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            settingsConfigGatewayProvider.overrideWithValue(raceGateway),
            secureTokenStorageProvider.overrideWithValue(
              KeystoreSecureTokenStorage(
                forceVolatileTestMode: true,
                testVaultDelegate: InMemoryTestVaultDelegate(),
              ),
            ),
            appStartupProvider.overrideWith(
              (Ref ref) => AppStartupController.bootstrapping(
                maxSplashDuration: const Duration(milliseconds: 50),
                bootstrapTask: (_) => bootstrapCompleter.future,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const FlmApp(),
          ),
        );

        // Advance past splash deadline so AdaptiveScaffold mounts BEFORE bootstrap finishes
        await tester.pump(const Duration(milliseconds: 80));
        await tester.pump();
        // Read unifiedTierCatalogueProvider while bootstrap is still incomplete (snapshot fails/blocks)
        expect(
          container.read(unifiedTierCatalogueProvider).cloudCatalogueModels,
          isEmpty,
        );
        // Confirm settingsLoadStateProvider is STILL SettingsLoading (not SettingsLoadFailed yet!)
        expect(
          container.read(settingsLoadStateProvider),
          isA<SettingsLoading>(),
        );

        // Now bootstrap finishes while pre-init snapshot is STILL in flight!
        raceGateway.bootstrapFinished = true;
        bootstrapCompleter.complete();
        await tester.pump();

        // Release the pre-bootstrap in-flight snapshot error AFTER isBootstrapComplete flipped true
        preBootstrapSnapshotBlocker.complete();
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 50));

        expect(
          container.read(settingsLoadStateProvider),
          isA<SettingsReady>(),
          reason:
              'Post-bootstrap reload must run after in-flight pre-init _initialize completes',
        );
        expect(
          container.read(settingsProvider).activePreset,
          equals('rust_ace'),
        );
        expect(
          container.read(unifiedTierCatalogueProvider).cloudCatalogueModels,
          containsPair(
            'cloud:google/gemini-2.5-pro',
            'Gemini 2.5 Pro Post-Init',
          ),
          reason:
              'UnifiedTierCatalogueNotifier must reload once isBootstrapComplete flips to true',
        );
        expect(
          raceGateway.updatesController.hasListener,
          isTrue,
          reason:
              'UnifiedTierCatalogueNotifier must attach updates subscription on reload',
        );
      },
    );

    testWidgets(
      'Gate R [P1-6b]: ConfigProjectionNotifier._applyQueue is zone-safe under FakeAsync widget binding and never poisoned by non-SettingsConfigError exceptions',
      (WidgetTester tester) async {
        final _TransientNonSettingsErrorGateway gateway =
            _TransientNonSettingsErrorGateway(baseConfigDto);
        addTearDown(gateway.updatesController.close);
        late final ConfigProjectionNotifier notifier;
        Zone.root.run(() {
          notifier = ConfigProjectionNotifier(
            gateway: gateway,
            secureTokenStorage: KeystoreSecureTokenStorage(
              forceVolatileTestMode: true,
              testVaultDelegate: InMemoryTestVaultDelegate(),
            ),
          );
        });
        addTearDown(notifier.dispose);
        await tester.pump();

        // 1. Throw a raw StateError (non-SettingsConfigError) during _apply
        gateway.failNextWithStateError = true;
        await expectLater(
          () => notifier.setThemeMode(AppThemeMode.dark),
          throwsStateError,
        );

        // 2. Subsequent _apply MUST NOT be poisoned by the previous rejected future
        await notifier.setThemeMode(AppThemeMode.light);
        expect(notifier.state.themeMode, equals(AppThemeMode.light));
        expect(gateway.current.themeMode, equals('light'));

        // 3. Cross-zone check: notifier constructed in Zone.root completes _apply inside FakeAsync zone
        bool completed = false;
        notifier.setTemperature(0.55).then((_) {
          completed = true;
        });
        await tester.pump();
        expect(completed, isTrue);
        expect(notifier.state.temperature, closeTo(0.55, 1e-6));
      },
    );

    test(
      'Gate R [P2-2]: TomlConfigMutator.overlayJson rejects whitespace-only remoteModels id and sanitizes non-positive contextWindow',
      () {
        int corruptedCount = 0;
        final frb_config.ConfigOverviewDto overlaid =
            TomlConfigMutator.overlayJson(
          TomlConfigMutator.defaultDto(),
          <String, dynamic>{
            'remoteModels': <Map<String, dynamic>>[
              <String, dynamic>{
                'id': '   ',
                'displayName': 'Blank Whitespace ID',
                'contextWindow': 8192,
              },
              <String, dynamic>{
                'id': 'openai/gpt-4.1',
                'displayName': 'GPT-4.1',
                'contextWindow': -1,
              },
              <String, dynamic>{
                'id': 'anthropic/claude-sonnet-4-5',
                'displayName': 'Claude Sonnet 4.5',
                'contextWindow': 0,
              },
            ],
          },
          onFieldCorrupted: () {
            corruptedCount += 1;
          },
        );

        expect(
          overlaid.remoteModels.map((e) => e.id).toList(),
          equals(<String>['openai/gpt-4.1', 'anthropic/claude-sonnet-4-5']),
        );
        expect(overlaid.remoteModels[0].contextWindow, isNull);
        expect(overlaid.remoteModels[1].contextWindow, isNull);
        expect(corruptedCount, greaterThanOrEqualTo(3));
      },
    );

    testWidgets(
      'Gate R [P2-3]: HfMirrorSettingsDialog and HubConfigCard surface SecureTokenStorage failures to user via NotificationCoordinator',
      (WidgetTester tester) async {
        final _FailingSecureTokenStorage failingStorage =
            _FailingSecureTokenStorage();
        final BrowserSettingsConfigGateway gateway =
            BrowserSettingsConfigGateway();
        addTearDown(gateway.dispose);

        // 1. HfMirrorSettingsDialog surfaces failure without closing silently
        final ProviderContainer dialogContainer = ProviderContainer(
          overrides: <Override>[
            secureTokenStorageProvider.overrideWithValue(failingStorage),
          ],
        );
        addTearDown(dialogContainer.dispose);

        bool savedCalled = false;
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: dialogContainer,
            child: MaterialApp(
              home: Scaffold(
                body: HfMirrorSettingsDialog(
                  onSaved: () => savedCalled = true,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('hf_mirror_save_button')));
        await tester.pumpAndSettle();

        expect(savedCalled, isFalse);
        expect(
          dialogContainer
              .read(notificationCoordinatorProvider)
              .activeToast
              ?.severity,
          equals(NoticeSeverity.error),
          reason:
              'HfMirrorSettingsDialog must surface SecureTokenStorage write failure via NotificationCoordinator',
        );

        // 2. HubConfigCard surfaces SecureTokenStorage failure
        final ProviderContainer cardContainer = ProviderContainer(
          overrides: <Override>[
            settingsConfigGatewayProvider.overrideWithValue(gateway),
            secureTokenStorageProvider.overrideWithValue(failingStorage),
          ],
        );
        addTearDown(cardContainer.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: cardContainer,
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

        await tester.enterText(
          find.byKey(HubConfigCard.tokenFieldKey),
          'hf_secret_will_fail_storage',
        );
        await tester.pump(HubConfigCard.persistenceDebounceDuration);
        await tester.pumpAndSettle();

        expect(find.byKey(HubConfigCard.tokenErrorTextKey), findsOneWidget);
        expect(
          cardContainer
              .read(notificationCoordinatorProvider)
              .activeToast
              ?.severity,
          equals(NoticeSeverity.error),
          reason:
              'HubConfigCard must surface SecureTokenStorage token write failure via NotificationCoordinator',
        );

        await tester.tap(find.byKey(HubConfigCard.presetHfMirrorKey));
        await tester.pumpAndSettle();
        expect(find.byKey(HubConfigCard.endpointErrorTextKey), findsOneWidget);
      },
    );
  });
}
