import 'dart:async' show Completer;
import 'dart:math' show Random;

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../rust/api/vault.dart' as frb_vault;
import '../../rust/frb_generated.dart';
import 'secure_token_platform_stub.dart'
    if (dart.library.io) 'secure_token_platform_io.dart'
    if (dart.library.js_interop) 'secure_token_platform_web.dart'
    as platform_impl;

/// Strongly-typed enum representing the active security posture of token storage.
enum StorageSecurityMode {
  nativeKeychain(
    wireName: 'native_keychain',
    displayName: 'OS Native Keychain / Keystore',
    isEncrypted: true,
    isVolatile: false,
  ),
  encryptedKeystore(
    wireName: 'encrypted_keystore',
    displayName: 'Authenticated Encrypted Keystore',
    isEncrypted: true,
    isVolatile: false,
  ),
  volatileBrowserSession(
    wireName: 'volatile_browser_session',
    displayName: 'Volatile WebCrypto AES-256-GCM Browser Session',
    isEncrypted: true,
    isVolatile: true,
  ),
  volatileTestMemory(
    wireName: 'volatile_test_memory',
    displayName: 'Volatile Encrypted In-Memory Fallback (Test Mode)',
    isEncrypted: true,
    isVolatile: true,
  );

  const StorageSecurityMode({
    required this.wireName,
    required this.displayName,
    required this.isEncrypted,
    required this.isVolatile,
  });

  final String wireName;
  final String displayName;
  final bool isEncrypted;
  final bool isVolatile;
}

/// Strongly-typed secret keys persisted exclusively via [SecureTokenStorage].
enum SecureTokenKey {
  apiBearerToken(
    wireName: 'flm_secure_api_bearer_token',
    displayName: 'Remote API Bearer Token',
  ),
  hfBearerToken(
    wireName: 'flm_secure_hf_bearer_token',
    displayName: 'Hugging Face API Bearer Token',
  ),
  hfMirrorUrl(
    wireName: 'flm_secure_hf_mirror_url',
    displayName: 'Hugging Face Mirror URL',
  );

  const SecureTokenKey({required this.wireName, required this.displayName});

  static const SecureTokenKey huggingface = hfBearerToken;

  final String wireName;
  final String displayName;
}

/// Alias for [SecureTokenKey] used by provider-keyed token storage callers.
typedef TokenProvider = SecureTokenKey;

/// Strongly-typed secure token storage interface ensuring API tokens are encrypted at rest
/// and never persisted in plaintext `SharedPreferences` or `localStorage`.
abstract interface class SecureTokenStorage {
  /// Active security mode (native keychain, encrypted OS vault file, browser session, or volatile test memory).
  StorageSecurityMode get securityMode;

  /// Audit log of storage mode transitions and fallback events.
  List<String> get auditLog;

  /// Writes a secret token under [key].
  Future<void> writeToken(SecureTokenKey key, String token);

  /// Alias for [writeToken] saving [token] under [key].
  Future<void> saveToken(SecureTokenKey key, String token) =>
      writeToken(key, token);

  /// Reads a secret token under [key], returning `null` if absent.
  Future<String?> readToken(SecureTokenKey key);

  /// Deletes the secret token under [key].
  Future<void> deleteToken(SecureTokenKey key);

  /// Convenience helper for writing the primary remote API bearer token.
  Future<void> writeBearerToken(String token) =>
      writeToken(SecureTokenKey.apiBearerToken, token);

  /// Convenience helper for reading the primary remote API bearer token.
  Future<String?> readBearerToken() => readToken(SecureTokenKey.apiBearerToken);

  /// Convenience helper for deleting the primary remote API bearer token.
  Future<void> deleteBearerToken() =>
      deleteToken(SecureTokenKey.apiBearerToken);

  /// Convenience helper for writing the Hugging Face API bearer token.
  Future<void> writeHfBearerToken(String token) =>
      writeToken(SecureTokenKey.hfBearerToken, token);

  /// Convenience helper for reading the Hugging Face API bearer token.
  Future<String?> readHfBearerToken() =>
      readToken(SecureTokenKey.hfBearerToken);

  /// Convenience helper for deleting the Hugging Face API bearer token.
  Future<void> deleteHfBearerToken() =>
      deleteToken(SecureTokenKey.hfBearerToken);

  /// Convenience helper for writing the Hugging Face mirror URL.
  Future<void> writeHfMirrorUrl(String url) =>
      writeToken(SecureTokenKey.hfMirrorUrl, url);

  /// Convenience helper for reading the Hugging Face mirror URL.
  Future<String?> readHfMirrorUrl() => readToken(SecureTokenKey.hfMirrorUrl);

  /// Convenience helper for deleting the Hugging Face mirror URL.
  Future<void> deleteHfMirrorUrl() => deleteToken(SecureTokenKey.hfMirrorUrl);
}

/// Asynchronous browser session `AES-256-GCM` encryption interface backed by W3C WebCrypto `crypto.subtle`.
abstract interface class WebSessionCryptoDelegate {
  /// Encrypts [plaintext] into an authenticated `AES-256-GCM` envelope bound to [wireKey].
  Future<Uint8List> encryptSecret({
    required Uint8List masterKey,
    required String wireKey,
    required String plaintext,
  });

  /// Decrypts and authenticates an `AES-256-GCM` [envelope] bound to [wireKey].
  Future<String> decryptSecret({
    required Uint8List masterKey,
    required String wireKey,
    required Uint8List envelope,
  });
}

/// Default production [WebSessionCryptoDelegate] delegating to `window.crypto.subtle` `AES-256-GCM`.
final class BrowserSubtleCryptoDelegate implements WebSessionCryptoDelegate {
  const BrowserSubtleCryptoDelegate();

  @override
  Future<Uint8List> encryptSecret({
    required Uint8List masterKey,
    required String wireKey,
    required String plaintext,
  }) =>
      platform_impl.platformWebCryptoEncryptSecret(
        masterKey: masterKey,
        wireKey: wireKey,
        plaintext: plaintext,
      );

  @override
  Future<String> decryptSecret({
    required Uint8List masterKey,
    required String wireKey,
    required Uint8List envelope,
  }) =>
      platform_impl.platformWebCryptoDecryptSecret(
        masterKey: masterKey,
        wireKey: wireKey,
        envelope: envelope,
      );
}

/// Strongly-typed delegate to the pure-Rust `AES-256-GCM` vault (`crates/flm-ffi/src/api/vault.rs`, `[S-01]`).
///
/// Production code uses [FrbVaultFfiDelegate] exclusively, which fails loudly with [StateError]
/// whenever the native/WASM `flm-ffi` bridge is not initialized. Pure-Dart unit tests running
/// without `libflm_ffi` may inject a `@visibleForTesting` test double.
abstract interface class VaultFfiDelegate {
  /// Whether the underlying vault bridge is initialized and ready.
  bool get isReady;

  /// Encrypts [plaintext] into an authenticated `AES-256-GCM` envelope bound to [wireKey].
  Uint8List encryptSecret({
    required Uint8List masterKey,
    required String wireKey,
    required String plaintext,
  });

  /// Decrypts and authenticates an `AES-256-GCM` [envelope] bound to [wireKey].
  String decryptSecret({
    required Uint8List masterKey,
    required String wireKey,
    required Uint8List envelope,
  });

  /// Encrypts and atomically persists [secret] under [wireKey] in [vaultPath] (`0600` permissions).
  Future<void> writeSecret({
    required String vaultPath,
    required String wireKey,
    required String secret,
    Uint8List? customMasterKey,
  });

  /// Reads and authenticates [wireKey] from [vaultPath], returning `null` if absent.
  Future<String?> readSecret({
    required String vaultPath,
    required String wireKey,
    Uint8List? customMasterKey,
  });

  /// Deletes [wireKey] from [vaultPath], returning `true` if removed.
  Future<bool> deleteSecret({
    required String vaultPath,
    required String wireKey,
    Uint8List? customMasterKey,
  });

  /// Lists raw authenticated entry ciphertexts stored in [vaultPath].
  Future<Map<String, Uint8List>> listCiphertexts({
    required String vaultPath,
    Uint8List? customMasterKey,
  });
}

/// Production [VaultFfiDelegate] delegating 100% of cryptography and `0600` file persistence
/// to `crates/flm-ffi/src/api/vault.rs` (`AES-256-GCM`, `SystemRandom`, `O_NOFOLLOW`).
final class FrbVaultFfiDelegate implements VaultFfiDelegate {
  const FrbVaultFfiDelegate();

  static const String _uninitializedBridgeMessage =
      'RustLib native/WASM FFI bridge is not initialized; pure-Rust AES-256-GCM vault requires flm-ffi.';

  @override
  bool get isReady => isRealRustLibBridgeReady;

  void _requireReady() {
    if (!isReady) {
      throw StateError(_uninitializedBridgeMessage);
    }
  }

  Never _rethrowAsStateError(String operation, Object error) {
    if (error is StateError) {
      throw error;
    }
    throw StateError('Authenticated Rust vault $operation failed: $error');
  }

  @override
  Uint8List encryptSecret({
    required Uint8List masterKey,
    required String wireKey,
    required String plaintext,
  }) {
    _requireReady();
    try {
      return frb_vault.vaultEncryptSecret(
        masterKey: masterKey,
        wireKey: wireKey,
        plaintext: plaintext,
      );
    } on Object catch (error) {
      _rethrowAsStateError('encryptSecret($wireKey)', error);
    }
  }

  @override
  String decryptSecret({
    required Uint8List masterKey,
    required String wireKey,
    required Uint8List envelope,
  }) {
    _requireReady();
    try {
      return frb_vault.vaultDecryptSecret(
        masterKey: masterKey,
        wireKey: wireKey,
        envelope: envelope,
      );
    } on Object catch (error) {
      _rethrowAsStateError('decryptSecret($wireKey)', error);
    }
  }

  @override
  Future<void> writeSecret({
    required String vaultPath,
    required String wireKey,
    required String secret,
    Uint8List? customMasterKey,
  }) async {
    _requireReady();
    try {
      await frb_vault.vaultWriteSecret(
        vaultPath: vaultPath,
        wireKey: wireKey,
        secret: secret,
        customMasterKey: customMasterKey,
      );
    } on Object catch (error) {
      _rethrowAsStateError('writeSecret($wireKey)', error);
    }
  }

  @override
  Future<String?> readSecret({
    required String vaultPath,
    required String wireKey,
    Uint8List? customMasterKey,
  }) async {
    _requireReady();
    try {
      return await frb_vault.vaultReadSecret(
        vaultPath: vaultPath,
        wireKey: wireKey,
        customMasterKey: customMasterKey,
      );
    } on Object catch (error) {
      _rethrowAsStateError('readSecret($wireKey)', error);
    }
  }

  @override
  Future<bool> deleteSecret({
    required String vaultPath,
    required String wireKey,
    Uint8List? customMasterKey,
  }) async {
    _requireReady();
    try {
      return await frb_vault.vaultDeleteSecret(
        vaultPath: vaultPath,
        wireKey: wireKey,
        customMasterKey: customMasterKey,
      );
    } on Object catch (error) {
      _rethrowAsStateError('deleteSecret($wireKey)', error);
    }
  }

  @override
  Future<Map<String, Uint8List>> listCiphertexts({
    required String vaultPath,
    Uint8List? customMasterKey,
  }) async {
    _requireReady();
    try {
      final List<frb_vault.VaultCiphertextEntryDto> entries =
          await frb_vault.vaultListCiphertexts(
        vaultPath: vaultPath,
        customMasterKey: customMasterKey,
      );
      return <String, Uint8List>{
        for (final frb_vault.VaultCiphertextEntryDto entry in entries)
          entry.wireKey: entry.ciphertext,
      };
    } on Object catch (error) {
      _rethrowAsStateError('listCiphertexts', error);
    }
  }
}

/// Authenticated encrypted keystore with native OS keychain channel integration,
/// pure-Rust `AES-256-GCM` `0600` file-backed OS vault persistence (`[S-01]`) when the plugin
/// channel is absent on native platforms, W3C WebCrypto `AES-256-GCM` volatile session storage
/// on Web (`kIsWeb`), and explicit opt-in volatile memory mode for unit tests.
class KeystoreSecureTokenStorage implements SecureTokenStorage {
  static const int masterKeyByteLength = 32;
  static const int _byteMask = 0xFF;
  static const int _nonZeroFallbackByte = 0x01;
  static const List<int> _rustVaultMagicPrefix = <int>[
    0x45,
    0x30,
    0x45,
    0x4E,
    0x43,
  ];
  static const String _channelName =
      'plugins.it_nomads.com/flutter_secure_storage';
  static const String _volatileFallbackNotice =
      'VOLATILE_TEST_MODE: Platform keychain channel unavailable; using authenticated encrypted in-memory keystore.';
  static const String _browserSessionNotice =
      'VOLATILE_BROWSER_SESSION: Running on Web; storing session secrets in memory using authenticated AES-256-GCM.';
  static const String _encryptedKeystoreNotice =
      'ENCRYPTED_OS_VAULT: Platform keychain channel unavailable; persisting AES-256-GCM authenticated ciphertexts via pure-Rust 0600 keystore vault.';
  static const String _missingVaultPathError =
      'OS keychain channel is unavailable and no persistent vault file path could be resolved.';
  static const String _methodWrite = 'write';
  static const String _methodRead = 'read';
  static const String _methodDelete = 'delete';
  static const String _paramKey = 'key';
  static const String _paramValue = 'value';

  /// Optional global test-only override used exclusively by pure-Dart unit/widget test suites
  /// that run without loading `libflm_ffi`. Must remain `null` in all production code.
  @visibleForTesting
  static VaultFfiDelegate? debugDefaultTestVaultDelegate;

  final MethodChannel _channel;
  final VaultFfiDelegate _vaultDelegate;
  final WebSessionCryptoDelegate _webCryptoDelegate;
  final bool allowTestMemoryFallback;
  final bool _useVolatileMemoryOnly;
  final bool _useBrowserSessionMemory;
  final String? _vaultFilePath;
  final Uint8List? _customMasterKey;
  final Uint8List _volatileSessionKey;
  final Map<String, Uint8List> _encryptedVault = <String, Uint8List>{};
  final List<String> _auditLog = <String>[];
  StorageSecurityMode _securityMode;
  Future<void>? _opQueue;

  KeystoreSecureTokenStorage({
    MethodChannel? channel,
    bool forceVolatileTestMode = false,
    this.allowTestMemoryFallback = false,
    String? vaultFilePath,
    List<int>? masterKey,
    List<int>? customMasterKey,
    @visibleForTesting VaultFfiDelegate? testVaultDelegate,
    @visibleForTesting bool? isWebRuntimeOverride,
    @visibleForTesting WebSessionCryptoDelegate? testWebCryptoDelegate,
  })  : _channel = channel ?? const MethodChannel(_channelName),
        _vaultDelegate = testVaultDelegate ??
            debugDefaultTestVaultDelegate ??
            const FrbVaultFfiDelegate(),
        _webCryptoDelegate =
            testWebCryptoDelegate ?? const BrowserSubtleCryptoDelegate(),
        _useVolatileMemoryOnly =
            forceVolatileTestMode || allowTestMemoryFallback,
        _useBrowserSessionMemory =
            !(forceVolatileTestMode || allowTestMemoryFallback) &&
                vaultFilePath == null &&
                (isWebRuntimeOverride ?? kIsWeb),
        _vaultFilePath = (forceVolatileTestMode ||
                allowTestMemoryFallback ||
                (vaultFilePath == null && (isWebRuntimeOverride ?? kIsWeb)))
            ? null
            : (vaultFilePath ?? platform_impl.resolveDefaultOsVaultFilePath()),
        _customMasterKey = _validateOptionalMasterKey(
          masterKey ?? customMasterKey,
        ),
        _volatileSessionKey = _validateOptionalMasterKey(
              masterKey ?? customMasterKey,
            ) ??
            _generateCsprngSessionKey(),
        _securityMode = (forceVolatileTestMode || allowTestMemoryFallback)
            ? StorageSecurityMode.volatileTestMemory
            : (vaultFilePath != null
                ? StorageSecurityMode.encryptedKeystore
                : ((isWebRuntimeOverride ?? kIsWeb)
                    ? StorageSecurityMode.volatileBrowserSession
                    : StorageSecurityMode.nativeKeychain)) {
    if (_useVolatileMemoryOnly) {
      _recordVolatileFallback();
    } else if (_useBrowserSessionMemory) {
      _recordBrowserSessionMode();
    } else if (vaultFilePath != null) {
      _recordEncryptedVaultMode();
    }
  }

  bool get _isInMemoryVault =>
      _useVolatileMemoryOnly || _useBrowserSessionMemory;

  /// Returns `true` when [wireKey] is currently resident in this session's in-memory encrypted vault.
  bool hasStoredInMemorySecretSync(String wireKey) {
    final String normalized = wireKey.trim();
    if (normalized.isEmpty) return false;
    final Uint8List? stored = _encryptedVault[normalized];
    return stored != null && stored.isNotEmpty;
  }

  /// Enqueues [action] onto a per-instance FIFO queue so rapid per-keystroke writes, reads,
  /// cipher listings, and deletes strictly preserve causal order across FRB's worker pool,
  /// while guaranteeing a failure in one queued operation never poisons subsequent operations.
  Future<T> _enqueue<T>(Future<T> Function() action) async {
    final Future<void>? previous = _opQueue;
    final Completer<void> gate = Completer<void>();
    final Future<void> currentBarrier = gate.future;
    _opQueue = currentBarrier;
    try {
      if (previous != null) {
        await previous;
      }
      return await action();
    } finally {
      if (identical(_opQueue, currentBarrier)) {
        _opQueue = null;
      }
      gate.complete();
    }
  }

  static Uint8List? _validateOptionalMasterKey(List<int>? rawKey) {
    if (rawKey == null) {
      return null;
    }
    if (rawKey.length != masterKeyByteLength) {
      throw ArgumentError.value(
        rawKey.length,
        'customMasterKey',
        'Vault master key must be exactly $masterKeyByteLength bytes.',
      );
    }
    final Uint8List copy = Uint8List.fromList(rawKey);
    final bool allZero = copy.every((int byte) => (byte & _byteMask) == 0);
    if (allZero) {
      throw ArgumentError(
        'All-zero $masterKeyByteLength-byte vault master key is forbidden.',
      );
    }
    return copy;
  }

  static bool _hasRustVaultEnvelopeHeader(Uint8List envelope) {
    if (envelope.length < _rustVaultMagicPrefix.length) {
      return false;
    }
    for (int i = 0; i < _rustVaultMagicPrefix.length; i++) {
      if (envelope[i] != _rustVaultMagicPrefix[i]) {
        return false;
      }
    }
    return true;
  }

  static Uint8List _generateCsprngSessionKey() {
    final Random rng = Random.secure();
    final Uint8List bytes = Uint8List(masterKeyByteLength);
    bool anyNonZero = false;
    for (int i = 0; i < masterKeyByteLength; i++) {
      final int b = rng.nextInt(_byteMask + 1);
      bytes[i] = b;
      if (b != 0) {
        anyNonZero = true;
      }
    }
    if (!anyNonZero) {
      bytes[0] = _nonZeroFallbackByte;
    }
    return bytes;
  }

  void _recordVolatileFallback() {
    if (_securityMode != StorageSecurityMode.volatileTestMemory) {
      _securityMode = StorageSecurityMode.volatileTestMemory;
    }
    if (!_auditLog.contains(_volatileFallbackNotice)) {
      _auditLog.add(_volatileFallbackNotice);
      debugPrint(_volatileFallbackNotice);
    }
  }

  void _recordBrowserSessionMode() {
    if (_securityMode != StorageSecurityMode.volatileBrowserSession) {
      _securityMode = StorageSecurityMode.volatileBrowserSession;
    }
    if (!_auditLog.contains(_browserSessionNotice)) {
      _auditLog.add(_browserSessionNotice);
    }
  }

  void _recordEncryptedVaultMode() {
    if (_securityMode != StorageSecurityMode.encryptedKeystore) {
      _securityMode = StorageSecurityMode.encryptedKeystore;
    }
    if (!_auditLog.contains(_encryptedKeystoreNotice)) {
      _auditLog.add(_encryptedKeystoreNotice);
    }
  }

  void _transitionOnChannelUnavailable() {
    if (_useVolatileMemoryOnly) {
      _recordVolatileFallback();
      return;
    }
    if (_useBrowserSessionMemory) {
      _recordBrowserSessionMode();
      return;
    }
    if (_vaultFilePath == null) {
      throw StateError(_missingVaultPathError);
    }
    _recordEncryptedVaultMode();
  }

  String _requireVaultFilePath() {
    final String? path = _vaultFilePath;
    if (path == null || path.trim().isEmpty) {
      throw StateError(_missingVaultPathError);
    }
    return path;
  }

  @override
  StorageSecurityMode get securityMode => _securityMode;

  /// Path to the encrypted OS keystore vault file when backed by disk (`null` in volatile test/browser modes).
  String? get vaultFilePath => _vaultFilePath;

  @override
  List<String> get auditLog => List<String>.unmodifiable(_auditLog);

  /// Returns a snapshot of raw authenticated `AES-256-GCM` ciphertexts cached in memory for test auditing.
  Map<String, Uint8List> dumpEncryptedCiphertexts() {
    if (!_isInMemoryVault && !_vaultDelegate.isReady) {
      throw StateError(
        'Cannot inspect encrypted vault ciphertexts before the Rust FFI vault bridge is initialized.',
      );
    }
    return Map<String, Uint8List>.unmodifiable(_encryptedVault);
  }

  /// Queries the pure-Rust vault directly on disk (or in-memory session/test vault) for raw `AES-256-GCM` ciphertexts.
  Future<Map<String, Uint8List>> listEncryptedCiphertextsAsync() =>
      _enqueue(_listEncryptedCiphertextsUnlocked);

  Future<Map<String, Uint8List>> _listEncryptedCiphertextsUnlocked() async {
    if (_isInMemoryVault) {
      return Map<String, Uint8List>.unmodifiable(_encryptedVault);
    }
    final String path = _requireVaultFilePath();
    final Map<String, Uint8List> entries = await _vaultDelegate.listCiphertexts(
      vaultPath: path,
      customMasterKey: _customMasterKey,
    );
    _encryptedVault
      ..clear()
      ..addAll(entries);
    return Map<String, Uint8List>.unmodifiable(_encryptedVault);
  }

  /// Test-only hook allowing tamper-rejection tests to corrupt an in-memory ciphertext envelope.
  @visibleForTesting
  void replaceVolatileCiphertextForTesting(
    String wireKey,
    Uint8List tamperedEnvelope,
  ) {
    if (!_isInMemoryVault) {
      throw StateError(
        'replaceVolatileCiphertextForTesting is only supported in volatile in-memory modes.',
      );
    }
    _encryptedVault[wireKey] = Uint8List.fromList(tamperedEnvelope);
  }

  @override
  Future<void> writeToken(SecureTokenKey key, String token) =>
      writeCustomSecret(key.wireName, token);

  @override
  Future<void> saveToken(SecureTokenKey key, String token) =>
      writeToken(key, token);

  @override
  Future<String?> readToken(SecureTokenKey key) =>
      readCustomSecret(key.wireName);

  @override
  Future<void> deleteToken(SecureTokenKey key) =>
      deleteCustomSecret(key.wireName);

  /// Writes an arbitrary named secret (such as an SSH private key) into the keystore.
  Future<void> writeCustomSecret(String wireKey, String secret) =>
      _enqueue(() => _writeCustomSecretUnlocked(wireKey, secret));

  Future<void> _writeCustomSecretUnlocked(String wireKey, String secret) async {
    if (!_isInMemoryVault &&
        _securityMode == StorageSecurityMode.nativeKeychain) {
      try {
        await _channel.invokeMethod<void>(_methodWrite, <String, String>{
          _paramKey: wireKey,
          _paramValue: secret,
        });
        return;
      } on MissingPluginException catch (err, stackTrace) {
        debugPrint(
          '[SecureTokenStorage] Native keychain write MissingPluginException for $wireKey: $err\n$stackTrace',
        );
        _transitionOnChannelUnavailable();
      } on PlatformException catch (err, stackTrace) {
        debugPrint(
          '[SecureTokenStorage] Native keychain write PlatformException for $wireKey: $err\n$stackTrace',
        );
        _transitionOnChannelUnavailable();
      }
    }

    if (_useVolatileMemoryOnly) {
      _encryptedVault[wireKey] = _vaultDelegate.encryptSecret(
        masterKey: _volatileSessionKey,
        wireKey: wireKey,
        plaintext: secret,
      );
      return;
    }

    if (_useBrowserSessionMemory) {
      _encryptedVault[wireKey] = await _webCryptoDelegate.encryptSecret(
        masterKey: _volatileSessionKey,
        wireKey: wireKey,
        plaintext: secret,
      );
      return;
    }

    final String path = _requireVaultFilePath();
    await _vaultDelegate.writeSecret(
      vaultPath: path,
      wireKey: wireKey,
      secret: secret,
      customMasterKey: _customMasterKey,
    );
    final Map<String, Uint8List> refreshed =
        await _vaultDelegate.listCiphertexts(
      vaultPath: path,
      customMasterKey: _customMasterKey,
    );
    _encryptedVault
      ..clear()
      ..addAll(refreshed);
  }

  /// Reads an arbitrary named secret from the keystore, returning `null` if absent.
  Future<String?> readCustomSecret(String wireKey) =>
      _enqueue(() => _readCustomSecretUnlocked(wireKey));

  Future<String?> _readCustomSecretUnlocked(String wireKey) async {
    if (!_isInMemoryVault &&
        _securityMode == StorageSecurityMode.nativeKeychain) {
      try {
        final String? result = await _channel.invokeMethod<String>(
          _methodRead,
          <String, String>{_paramKey: wireKey},
        );
        return result;
      } on MissingPluginException catch (err, stackTrace) {
        debugPrint(
          '[SecureTokenStorage] Native keychain read MissingPluginException for $wireKey: $err\n$stackTrace',
        );
        _transitionOnChannelUnavailable();
      } on PlatformException catch (err, stackTrace) {
        debugPrint(
          '[SecureTokenStorage] Native keychain read PlatformException for $wireKey: $err\n$stackTrace',
        );
        _transitionOnChannelUnavailable();
      }
    }

    if (_useVolatileMemoryOnly) {
      final Uint8List? envelope = _encryptedVault[wireKey];
      if (envelope == null) {
        return null;
      }
      return _vaultDelegate.decryptSecret(
        masterKey: _volatileSessionKey,
        wireKey: wireKey,
        envelope: envelope,
      );
    }

    if (_useBrowserSessionMemory) {
      final Uint8List? envelope = _encryptedVault[wireKey];
      if (envelope == null) {
        return null;
      }
      if (_hasRustVaultEnvelopeHeader(envelope) && _vaultDelegate.isReady) {
        return _vaultDelegate.decryptSecret(
          masterKey: _volatileSessionKey,
          wireKey: wireKey,
          envelope: envelope,
        );
      }
      return _webCryptoDelegate.decryptSecret(
        masterKey: _volatileSessionKey,
        wireKey: wireKey,
        envelope: envelope,
      );
    }

    final String path = _requireVaultFilePath();
    return _vaultDelegate.readSecret(
      vaultPath: path,
      wireKey: wireKey,
      customMasterKey: _customMasterKey,
    );
  }

  /// Deletes an arbitrary named secret from the keystore.
  Future<void> deleteCustomSecret(String wireKey) =>
      _enqueue(() => _deleteCustomSecretUnlocked(wireKey));

  Future<void> _deleteCustomSecretUnlocked(String wireKey) async {
    if (!_isInMemoryVault &&
        _securityMode == StorageSecurityMode.nativeKeychain) {
      try {
        await _channel.invokeMethod<void>(_methodDelete, <String, String>{
          _paramKey: wireKey,
        });
        return;
      } on MissingPluginException catch (err, stackTrace) {
        debugPrint(
          '[SecureTokenStorage] Native keychain delete MissingPluginException for $wireKey: $err\n$stackTrace',
        );
        _transitionOnChannelUnavailable();
      } on PlatformException catch (err, stackTrace) {
        debugPrint(
          '[SecureTokenStorage] Native keychain delete PlatformException for $wireKey: $err\n$stackTrace',
        );
        _transitionOnChannelUnavailable();
      }
    }

    if (_isInMemoryVault) {
      _encryptedVault.remove(wireKey);
      return;
    }

    final String path = _requireVaultFilePath();
    await _vaultDelegate.deleteSecret(
      vaultPath: path,
      wireKey: wireKey,
      customMasterKey: _customMasterKey,
    );
    _encryptedVault.remove(wireKey);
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

/// Canonical vault wire-key constructors matching `crates/flm-config/src/model_tiers/secret_ref.rs`.
abstract final class VaultSecretWireKeys {
  static const String providerPresetPrefix = 'flm_secure_provider_token:';
  static const String remoteModelApiKeyPrefix = 'flm_remote_model_api_key:';

  /// Constructs `'flm_secure_provider_token:<preset_slug>'`.
  static String providerPreset(String presetSlug) =>
      '$providerPresetPrefix${presetSlug.trim().toLowerCase()}';

  /// Constructs `'flm_remote_model_api_key:<canonical_id>'`.
  static String remoteModelApiKey(String canonicalId) =>
      '$remoteModelApiKeyPrefix${canonicalId.trim()}';

  /// Returns `true` only for self-hosted/generic presets (`flm_serve`, `custom`) allowed
  /// to read legacy [SecureTokenKey.apiBearerToken] when no provider-scoped token exists.
  static bool allowsLegacyBearerFallback(String presetSlug) {
    final String clean = presetSlug.trim().toLowerCase();
    return clean == 'flm_serve' || clean == 'custom';
  }
}

/// Strongly-typed per-provider and per-model secret helpers on [SecureTokenStorage].
extension SecureTokenStorageProviderVaultExtension on SecureTokenStorage {
  static final Expando<Map<String, String>> _fallbackCustomSecrets =
      Expando<Map<String, String>>('SecureTokenStorageCustomSecrets');

  Map<String, String> get _customMap =>
      _fallbackCustomSecrets[this] ??= <String, String>{};

  /// Writes an arbitrary encrypted secret under [wireKey].
  Future<void> writeNamedSecret(String wireKey, String secret) {
    final SecureTokenStorage self = this;
    if (self is KeystoreSecureTokenStorage) {
      return self.writeCustomSecret(wireKey, secret);
    }
    _customMap[wireKey] = secret;
    return Future<void>.value();
  }

  /// Reads an arbitrary encrypted secret under [wireKey], returning `null` if absent.
  Future<String?> readNamedSecret(String wireKey) {
    final SecureTokenStorage self = this;
    if (self is KeystoreSecureTokenStorage) {
      return self.readCustomSecret(wireKey);
    }
    return Future<String?>.value(_customMap[wireKey]);
  }

  /// Deletes an arbitrary encrypted secret under [wireKey].
  Future<void> deleteNamedSecret(String wireKey) {
    final SecureTokenStorage self = this;
    if (self is KeystoreSecureTokenStorage) {
      return self.deleteCustomSecret(wireKey);
    }
    _customMap.remove(wireKey);
    return Future<void>.value();
  }

  /// Persists or deletes the per-provider token under `'flm_secure_provider_token:<presetSlug>'`.
  Future<void> writeProviderToken(String presetSlug, String token) {
    final String wireKey = VaultSecretWireKeys.providerPreset(presetSlug);
    if (token.isEmpty) {
      return deleteNamedSecret(wireKey);
    }
    return writeNamedSecret(wireKey, token);
  }

  /// Reads the per-provider token under `'flm_secure_provider_token:<presetSlug>'`.
  ///
  /// Only falls back to [SecureTokenKey.apiBearerToken] when [allowLegacyFallback] is `true`
  /// AND [presetSlug] is `'flm_serve'` or `'custom'` (never copying legacy tokens into named
  /// third-party cloud provider slots).
  Future<String?> readProviderToken(
    String presetSlug, {
    bool allowLegacyFallback = false,
  }) async {
    final String wireKey = VaultSecretWireKeys.providerPreset(presetSlug);
    final String? direct = await readNamedSecret(wireKey);
    if (direct != null) {
      return direct;
    }
    if (!allowLegacyFallback ||
        !VaultSecretWireKeys.allowsLegacyBearerFallback(presetSlug)) {
      return null;
    }
    final String? legacy = await readBearerToken();
    if (legacy != null && legacy.isNotEmpty) {
      return legacy;
    }
    return null;
  }

  /// Deletes the per-provider token under `'flm_secure_provider_token:<presetSlug>'`.
  Future<void> deleteProviderToken(String presetSlug) =>
      deleteNamedSecret(VaultSecretWireKeys.providerPreset(presetSlug));

  /// Encrypts and stores a per-model remote catalogue API key under `'flm_remote_model_api_key:<canonicalId>'`.
  Future<void> writeRemoteModelApiKey(String canonicalId, String apiKey) {
    final String trimmed = apiKey.trim();
    if (trimmed.isEmpty) {
      return deleteRemoteModelApiKey(canonicalId);
    }
    return writeNamedSecret(
      VaultSecretWireKeys.remoteModelApiKey(canonicalId),
      trimmed,
    );
  }

  /// Reads a per-model remote catalogue API key under `'flm_remote_model_api_key:<canonicalId>'`.
  Future<String?> readRemoteModelApiKey(String canonicalId) => readNamedSecret(
        VaultSecretWireKeys.remoteModelApiKey(canonicalId),
      );

  /// Deletes a per-model remote catalogue API key under `'flm_remote_model_api_key:<canonicalId>'`.
  Future<void> deleteRemoteModelApiKey(String canonicalId) => deleteNamedSecret(
        VaultSecretWireKeys.remoteModelApiKey(canonicalId),
      );

  /// Reconciles a persisted `ConfigRemoteModelEntryDto.hasApiKey` flag against the active
  /// storage posture so a fresh browser reload (`volatileBrowserSession` with no stored key)
  /// never misreports a stale `hasApiKey: true` (`L181.D`).
  bool reconcileRemoteModelHasApiKey({
    required String canonicalId,
    required bool persistedHasApiKey,
  }) {
    if (securityMode != StorageSecurityMode.volatileBrowserSession) {
      return persistedHasApiKey;
    }
    final String cleanId = canonicalId.trim().startsWith('cloud:')
        ? canonicalId.trim().substring('cloud:'.length).trim()
        : canonicalId.trim();
    if (cleanId.isEmpty) {
      return false;
    }
    final String wireKey = VaultSecretWireKeys.remoteModelApiKey(cleanId);
    final SecureTokenStorage self = this;
    if (self is KeystoreSecureTokenStorage) {
      if (self.hasStoredInMemorySecretSync(wireKey)) {
        return true;
      }
      final int slash = cleanId.indexOf('/');
      if (slash > 0) {
        final String presetSlug = cleanId.substring(0, slash);
        if (self.hasStoredInMemorySecretSync(
          VaultSecretWireKeys.providerPreset(presetSlug),
        )) {
          return true;
        }
      }
      return false;
    }
    final String? direct = _customMap[wireKey];
    return direct != null && direct.isNotEmpty;
  }
}

/// Global provider for [SecureTokenStorage].
final secureTokenStorageProvider = Provider<SecureTokenStorage>((ref) {
  return KeystoreSecureTokenStorage(
    forceVolatileTestMode: platform_impl.isFlutterTestEnvironment,
  );
});
