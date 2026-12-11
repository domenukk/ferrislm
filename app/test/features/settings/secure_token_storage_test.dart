import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_io.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_error.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_load_state.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/frb_generated.dart';
import 'package:flutter_test/flutter_test.dart';

import 'recording_config_gateway.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group(
      'L38.F2 & [S-01] Pure-Rust AES-256-GCM SecureTokenStorage Security Tests',
      () {
    const String testSecretToken = 'flm_live_bearer_secret_token_987654321';

    test(
      'fails loudly with StateError before RustLib.init and rejects all-zero 32-byte keys',
      () async {
        expect(RustLib.instance.initialized, isFalse);

        expect(
          () => KeystoreSecureTokenStorage(
            forceVolatileTestMode: true,
            customMasterKey: Uint8List(32),
          ),
          throwsArgumentError,
        );

        final Directory tempDir =
            Directory.systemTemp.createTempSync('uninit_vault_');
        addTearDown(() {
          if (tempDir.existsSync()) {
            tempDir.deleteSync(recursive: true);
          }
        });

        final KeystoreSecureTokenStorage uninitializedDiskVault =
            KeystoreSecureTokenStorage(
          vaultFilePath: '${tempDir.path}/keystore_vault.enc',
        );
        await expectLater(
          () => uninitializedDiskVault.writeBearerToken(testSecretToken),
          throwsStateError,
        );
        await expectLater(
          () => uninitializedDiskVault.readBearerToken(),
          throwsStateError,
        );
        await expectLater(
          () => uninitializedDiskVault.deleteBearerToken(),
          throwsStateError,
        );
        expect(
          () => uninitializedDiskVault.dumpEncryptedCiphertexts(),
          throwsStateError,
        );

        final KeystoreSecureTokenStorage uninitializedVolatileVault =
            KeystoreSecureTokenStorage(forceVolatileTestMode: true);
        await expectLater(
          () => uninitializedVolatileVault.writeBearerToken(testSecretToken),
          throwsStateError,
        );
      },
    );

    test(
      'Gate R Finding 1.1: secure_token_storage.dart isolates dart:io behind conditional imports for dart2wasm',
      () {
        final String storageSource = File(
          'lib/src/core/services/secure_token_storage.dart',
        ).readAsStringSync();
        expect(
          storageSource.contains("import 'dart:io'"),
          isFalse,
          reason:
              'secure_token_storage.dart must isolate dart:io behind conditional imports for dart2wasm',
        );
      },
    );

    test(
      'Gate R Finding 1.3: ConfigProjectionNotifier._initialize catches pre-init vault StateError and transitions loadState to SettingsLoadFailed',
      () async {
        expect(RustLib.instance.initialized, isFalse);
        final Directory tempDir =
            Directory.systemTemp.createTempSync('pre_init_settings_vault_');
        addTearDown(() {
          if (tempDir.existsSync()) {
            tempDir.deleteSync(recursive: true);
          }
        });
        final KeystoreSecureTokenStorage uninitializedDiskVault =
            KeystoreSecureTokenStorage(
          vaultFilePath: '${tempDir.path}/keystore_vault.enc',
        );
        final RecordingConfigGateway readyGateway =
            RecordingConfigGateway(current: baseConfigDto);
        addTearDown(readyGateway.external.close);
        final ConfigProjectionNotifier preInitNotifier =
            ConfigProjectionNotifier(
          gateway: readyGateway,
          secureTokenStorage: uninitializedDiskVault,
        );
        addTearDown(preInitNotifier.dispose);
        await preInitNotifier.initialLoad;
        expect(
          preInitNotifier.loadState.state,
          isA<SettingsLoadFailed>(),
          reason:
              'Pre-init vault StateError must transition loadState to SettingsLoadFailed rather than stranding SettingsLoading',
        );
        expect(
          (preInitNotifier.loadState.state as SettingsLoadFailed).error,
          isA<ConfigStoreUnavailable>(),
        );
      },
    );

    test(
      'Gate R Finding 1.2: Web browser session mode returns null on Frame-1 readBearerToken and encrypts session tokens with AEAD tamper rejection',
      () async {
        expect(RustLib.instance.initialized, isFalse);
        final KeystoreSecureTokenStorage webVault = KeystoreSecureTokenStorage(
          isWebRuntimeOverride: true,
          testWebCryptoDelegate: _AuthenticatedWebSessionCryptoDouble(),
        );
        expect(
          webVault.securityMode,
          equals(StorageSecurityMode.volatileBrowserSession),
        );
        expect(webVault.securityMode.isEncrypted, isTrue);
        expect(webVault.securityMode.isVolatile, isTrue);
        expect(webVault.vaultFilePath, isNull);

        // Frame 1 with empty vault on Web MUST return null cleanly without throwing StateError
        expect(await webVault.readBearerToken(), isNull);

        final RecordingConfigGateway webGateway =
            RecordingConfigGateway(current: baseConfigDto);
        addTearDown(webGateway.external.close);
        final ConfigProjectionNotifier webSettings = ConfigProjectionNotifier(
          gateway: webGateway,
          secureTokenStorage: webVault,
        );
        addTearDown(webSettings.dispose);
        await webSettings.initialLoad;
        expect(webSettings.loadState.state, isA<SettingsReady>());

        await webVault.writeBearerToken(testSecretToken);
        final Uint8List? ct1 = webVault
            .dumpEncryptedCiphertexts()[SecureTokenKey.apiBearerToken.wireName];
        expect(ct1, isNotNull);
        await webVault.writeBearerToken(testSecretToken);
        final Uint8List? ct2 = webVault
            .dumpEncryptedCiphertexts()[SecureTokenKey.apiBearerToken.wireName];
        expect(ct2, isNotNull);
        expect(ct1, isNot(equals(ct2)));
        expect(latin1.decode(ct2!).contains(testSecretToken), isFalse);
        expect(await webVault.readBearerToken(), equals(testSecretToken));

        final Uint8List corrupted = Uint8List.fromList(ct2);
        corrupted[corrupted.length - 1] ^= 0x01;
        webVault.replaceVolatileCiphertextForTesting(
          SecureTokenKey.apiBearerToken.wireName,
          corrupted,
        );
        await expectLater(
          () => webVault.readBearerToken(),
          throwsStateError,
        );

        await webVault.deleteBearerToken();
        expect(await webVault.readBearerToken(), isNull);
      },
    );

    test(
      'Gate R Finding 3: FIFO _opQueue serializes rapid keystroke writes and delete without stale listCiphertexts overwrite or queue poisoning',
      () async {
        final Completer<void> releaseFirstListCiphertexts = Completer<void>();
        bool firstListIntercepted = false;
        final _DelayedTestVaultDelegate delayedDelegate =
            _DelayedTestVaultDelegate(
          onBeforeListReturn: () async {
            if (!firstListIntercepted) {
              firstListIntercepted = true;
              await releaseFirstListCiphertexts.future;
            }
          },
        );

        final KeystoreSecureTokenStorage vault = KeystoreSecureTokenStorage(
          vaultFilePath: '/virtual/fifo_test_vault.enc',
          testVaultDelegate: delayedDelegate,
        );

        // Fire rapid keystrokes + delete concurrently without awaiting intermediate ops.
        // Without FIFO serialization, w1 snapshots listCiphertexts({'apiBearerToken': 'k1'}) on FRB worker 1,
        // del deletes on FRB worker 2, and w1's stale listCiphertexts completion resurrects 'k1' in _encryptedVault!
        final Future<void> w1 = vault.writeBearerToken('k1');
        final Future<void> w2 = vault.writeBearerToken('k12');
        final Future<void> del = vault.deleteBearerToken();

        await Future<void>.delayed(const Duration(milliseconds: 10));
        releaseFirstListCiphertexts.complete();

        await Future.wait<void>(<Future<void>>[w1, w2, del]);

        expect(await vault.readBearerToken(), isNull);
        expect(
          vault.dumpEncryptedCiphertexts().containsKey(
                SecureTokenKey.apiBearerToken.wireName,
              ),
          isFalse,
          reason:
              'Stale listCiphertexts from earlier keystroke must never resurrect a deleted token',
        );
        expect(
          await vault.listEncryptedCiphertextsAsync(),
          isEmpty,
        );

        // Verify an error in one queued op surfaces to its caller without poisoning subsequent ops
        delayedDelegate.failNextWrite = true;
        await expectLater(
          () => vault.writeBearerToken('should_fail'),
          throwsStateError,
        );
        await vault.writeBearerToken('recovered_after_error');
        expect(await vault.readBearerToken(), equals('recovered_after_error'));
      },
    );

    group('with initialized native flm-ffi AES-256-GCM bridge', () {
      setUpAll(() async {
        final extLib = resolveNativeFlmFfiExternalLibrary();
        expect(extLib, isNotNull);
        if (!RustLib.instance.initialized) {
          await RustLib.init(externalLibrary: extLib);
        }
      });

      test(
        'Saving API bearer token writes through SecureTokenStorage and never writes plaintext to public config',
        () async {
          final KeystoreSecureTokenStorage secureStorage =
              KeystoreSecureTokenStorage(forceVolatileTestMode: true);

          final SettingsNotifier notifier = SettingsNotifier(
            secureTokenStorage: secureStorage,
          );
          addTearDown(notifier.dispose);

          await notifier.setRemoteUrl('https://inference.flm.internal:8443');
          await notifier.setBearerToken(testSecretToken);

          expect(notifier.state.bearerToken, equals(testSecretToken));

          final String? retrievedToken = await secureStorage.readBearerToken();
          expect(retrievedToken, equals(testSecretToken));

          expect(
            notifier.state.rustConfigToml.contains(testSecretToken),
            isFalse,
            reason: 'agent.toml representation must never contain secret token',
          );
        },
      );

      test(
        'KeystoreSecureTokenStorage encrypts with fresh CSPRNG AES-256-GCM nonces and rejects bitflip tamper',
        () async {
          final KeystoreSecureTokenStorage secureStorage =
              KeystoreSecureTokenStorage(forceVolatileTestMode: true);

          expect(
            secureStorage.securityMode,
            equals(StorageSecurityMode.volatileTestMemory),
          );
          expect(secureStorage.securityMode.isEncrypted, isTrue);
          expect(secureStorage.securityMode.isVolatile, isTrue);
          expect(
            secureStorage.auditLog
                .any((msg) => msg.contains('VOLATILE_TEST_MODE')),
            isTrue,
          );

          await secureStorage.writeBearerToken(testSecretToken);
          final Uint8List? ctFirst = secureStorage.dumpEncryptedCiphertexts()[
              SecureTokenKey.apiBearerToken.wireName];
          expect(ctFirst, isNotNull);

          await secureStorage.writeBearerToken(testSecretToken);
          final Uint8List? ctSecond = secureStorage.dumpEncryptedCiphertexts()[
              SecureTokenKey.apiBearerToken.wireName];
          expect(ctSecond, isNotNull);
          expect(
            ctFirst,
            isNot(equals(ctSecond)),
            reason:
                'Encrypting identical secret twice must yield distinct CSPRNG ciphertexts',
          );

          final String rawLatin1 = latin1.decode(ctSecond!);
          expect(
            rawLatin1.contains(testSecretToken),
            isFalse,
            reason: 'Raw vault bytes must be encrypted and omit plaintext',
          );
          expect(
            ctSecond.length,
            greaterThan(utf8.encode(testSecretToken).length + 28),
          );
          expect(
              await secureStorage.readBearerToken(), equals(testSecretToken));

          final Uint8List tampered = Uint8List.fromList(ctSecond);
          tampered[tampered.length - 1] ^= 0x01;
          secureStorage.replaceVolatileCiphertextForTesting(
            SecureTokenKey.apiBearerToken.wireName,
            tampered,
          );
          await expectLater(
            () => secureStorage.readBearerToken(),
            throwsStateError,
          );
        },
      );

      test(
        'KeystoreSecureTokenStorage disk mode enforces 0600 permissions, deletes cleanly, and rejects on-disk tamper',
        () async {
          final Directory tempDir =
              Directory.systemTemp.createTempSync('s01_disk_vault_');
          addTearDown(() {
            if (tempDir.existsSync()) {
              tempDir.deleteSync(recursive: true);
            }
          });
          final String vaultPath = '${tempDir.path}/keystore_vault.enc';

          final KeystoreSecureTokenStorage diskVault =
              KeystoreSecureTokenStorage(vaultFilePath: vaultPath);
          expect(
            diskVault.securityMode,
            equals(StorageSecurityMode.encryptedKeystore),
          );

          await diskVault.writeBearerToken(testSecretToken);
          expect(await diskVault.readBearerToken(), equals(testSecretToken));

          final Map<String, Uint8List> listed =
              await diskVault.listEncryptedCiphertextsAsync();
          expect(
            listed.containsKey(SecureTokenKey.apiBearerToken.wireName),
            isTrue,
          );

          if (Platform.isLinux || Platform.isMacOS) {
            final FileStat vaultStat = File(vaultPath).statSync();
            final FileStat keyStat = File('$vaultPath.key').statSync();
            expect(vaultStat.mode & 0x1ff, equals(0x180));
            expect(keyStat.mode & 0x1ff, equals(0x180));
          }

          await diskVault.deleteBearerToken();
          expect(await diskVault.readBearerToken(), isNull);

          // Re-write and corrupt the outer container on disk
          await diskVault.writeBearerToken(testSecretToken);
          final File vaultFile = File(vaultPath);
          final Uint8List rawBytes = vaultFile.readAsBytesSync();
          rawBytes[rawBytes.length - 1] ^= 0x80;
          vaultFile.writeAsBytesSync(rawBytes, flush: true);

          await expectLater(
            () => diskVault.readBearerToken(),
            throwsStateError,
          );
        },
      );

      test(
        'SettingsNotifier initial load restores token from SecureTokenStorage',
        () async {
          final KeystoreSecureTokenStorage secureStorage =
              KeystoreSecureTokenStorage(forceVolatileTestMode: true);

          await secureStorage.writeBearerToken(testSecretToken);

          final SettingsNotifier restoredNotifier = SettingsNotifier(
            secureTokenStorage: secureStorage,
          );
          addTearDown(restoredNotifier.dispose);

          await restoredNotifier.initialLoad;

          expect(restoredNotifier.state.bearerToken, equals(testSecretToken));
        },
      );

      test(
        'Clearing bearer token deletes secret from SecureTokenStorage',
        () async {
          final KeystoreSecureTokenStorage secureStorage =
              KeystoreSecureTokenStorage(forceVolatileTestMode: true);
          final SettingsNotifier notifier = SettingsNotifier(
            secureTokenStorage: secureStorage,
          );
          addTearDown(notifier.dispose);

          await notifier.setBearerToken(testSecretToken);
          expect(
            await secureStorage.readBearerToken(),
            equals(testSecretToken),
          );

          await notifier.setBearerToken('');
          expect(await secureStorage.readBearerToken(), isNull);
        },
      );
    });
  });
}

final class _DelayedTestVaultDelegate implements VaultFfiDelegate {
  _DelayedTestVaultDelegate({required this.onBeforeListReturn});

  final Future<void> Function() onBeforeListReturn;
  final Map<String, Uint8List> _entries = <String, Uint8List>{};
  bool failNextWrite = false;
  int _seq = 0;

  @override
  bool get isReady => true;

  @override
  Uint8List encryptSecret({
    required Uint8List masterKey,
    required String wireKey,
    required String plaintext,
  }) {
    final int id = ++_seq;
    return Uint8List.fromList(utf8.encode('$wireKey::$id::$plaintext'));
  }

  @override
  String decryptSecret({
    required Uint8List masterKey,
    required String wireKey,
    required Uint8List envelope,
  }) {
    final String decoded = utf8.decode(envelope);
    final List<String> parts = decoded.split('::');
    if (parts.length < 3 || parts.first != wireKey) {
      throw StateError('Corrupted test envelope');
    }
    return parts.sublist(2).join('::');
  }

  @override
  Future<void> writeSecret({
    required String vaultPath,
    required String wireKey,
    required String secret,
    Uint8List? customMasterKey,
  }) async {
    if (secret == 'k1') {
      await Future<void>.delayed(const Duration(milliseconds: 20));
    }
    if (failNextWrite) {
      failNextWrite = false;
      throw StateError('Simulated vault write failure');
    }
    _entries[wireKey] = encryptSecret(
      masterKey: customMasterKey ?? Uint8List.fromList(List<int>.filled(32, 7)),
      wireKey: wireKey,
      plaintext: secret,
    );
  }

  @override
  Future<String?> readSecret({
    required String vaultPath,
    required String wireKey,
    Uint8List? customMasterKey,
  }) async {
    final Uint8List? env = _entries[wireKey];
    if (env == null) return null;
    return decryptSecret(
      masterKey: customMasterKey ?? Uint8List.fromList(List<int>.filled(32, 7)),
      wireKey: wireKey,
      envelope: env,
    );
  }

  @override
  Future<bool> deleteSecret({
    required String vaultPath,
    required String wireKey,
    Uint8List? customMasterKey,
  }) async {
    return _entries.remove(wireKey) != null;
  }

  @override
  Future<Map<String, Uint8List>> listCiphertexts({
    required String vaultPath,
    Uint8List? customMasterKey,
  }) async {
    // Snapshot on disk/worker thread BEFORE async return delivery to main isolate
    final Map<String, Uint8List> workerSnapshot =
        Map<String, Uint8List>.from(_entries);
    await onBeforeListReturn();
    return Map<String, Uint8List>.unmodifiable(workerSnapshot);
  }
}

final class _AuthenticatedWebSessionCryptoDouble
    implements WebSessionCryptoDelegate {
  int _nonceCounter = 0;

  int _computeTag(Uint8List masterKey, String wireKey, Uint8List body, int iv) {
    int acc = 0x811C9DC5 ^ iv;
    for (final int b in masterKey) {
      acc = ((acc ^ b) * 0x01000193) & 0x7FFFFFFF;
    }
    for (final int b in utf8.encode(wireKey)) {
      acc = ((acc ^ b) * 0x01000193) & 0x7FFFFFFF;
    }
    for (final int b in body) {
      acc = ((acc ^ b) * 0x01000193) & 0x7FFFFFFF;
    }
    return acc;
  }

  @override
  Future<Uint8List> encryptSecret({
    required Uint8List masterKey,
    required String wireKey,
    required String plaintext,
  }) async {
    final int iv = ++_nonceCounter;
    final Uint8List plainBytes = Uint8List.fromList(utf8.encode(plaintext));
    final Uint8List masked = Uint8List(plainBytes.length);
    for (int i = 0; i < plainBytes.length; i++) {
      masked[i] =
          plainBytes[i] ^ masterKey[i % masterKey.length] ^ ((iv + i) & 0xFF);
    }
    final int tag = _computeTag(masterKey, wireKey, masked, iv);
    final BytesBuilder out = BytesBuilder()
      ..addByte(0x01)
      ..add(<int>[
        (iv >> 24) & 0xFF,
        (iv >> 16) & 0xFF,
        (iv >> 8) & 0xFF,
        iv & 0xFF,
      ])
      ..add(masked)
      ..add(<int>[
        (tag >> 24) & 0xFF,
        (tag >> 16) & 0xFF,
        (tag >> 8) & 0xFF,
        tag & 0xFF,
      ]);
    return out.toBytes();
  }

  @override
  Future<String> decryptSecret({
    required Uint8List masterKey,
    required String wireKey,
    required Uint8List envelope,
  }) async {
    if (envelope.length < 9 || envelope[0] != 0x01) {
      throw StateError('Invalid test web envelope');
    }
    final int iv = (envelope[1] << 24) |
        (envelope[2] << 16) |
        (envelope[3] << 8) |
        envelope[4];
    final Uint8List masked = envelope.sublist(5, envelope.length - 4);
    final int gotTag = (envelope[envelope.length - 4] << 24) |
        (envelope[envelope.length - 3] << 16) |
        (envelope[envelope.length - 2] << 8) |
        envelope[envelope.length - 1];
    final int expectedTag = _computeTag(masterKey, wireKey, masked, iv);
    if (gotTag != expectedTag) {
      throw StateError('Authentication tag mismatch');
    }
    final Uint8List plainBytes = Uint8List(masked.length);
    for (int i = 0; i < masked.length; i++) {
      plainBytes[i] =
          masked[i] ^ masterKey[i % masterKey.length] ^ ((iv + i) & 0xFF);
    }
    return utf8.decode(plainBytes);
  }
}
