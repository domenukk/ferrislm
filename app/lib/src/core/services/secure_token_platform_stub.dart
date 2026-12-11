import 'dart:typed_data';

/// Resolves the default persistent OS keystore vault file path when `dart:io` is available.
String? resolveDefaultOsVaultFilePath() => null;

/// Reads a host OS environment variable when `dart:io` is available (`null` on Web/stub).
String? readHostEnvironmentVariable(String name) => null;

/// Whether the current isolate is executing inside a Flutter unit/widget test harness.
bool get isFlutterTestEnvironment => false;

/// Encrypts [plaintext] using browser WebCrypto `AES-256-GCM` when running in a browser context.
Future<Uint8List> platformWebCryptoEncryptSecret({
  required Uint8List masterKey,
  required String wireKey,
  required String plaintext,
}) {
  throw UnsupportedError(
    'Browser WebCrypto SubtleCrypto is unavailable on non-web stub targets.',
  );
}

/// Decrypts and authenticates [envelope] using browser WebCrypto `AES-256-GCM` in a browser context.
Future<String> platformWebCryptoDecryptSecret({
  required Uint8List masterKey,
  required String wireKey,
  required Uint8List envelope,
}) {
  throw UnsupportedError(
    'Browser WebCrypto SubtleCrypto is unavailable on non-web stub targets.',
  );
}
