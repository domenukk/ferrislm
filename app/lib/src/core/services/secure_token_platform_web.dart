import 'dart:convert';
import 'dart:js_interop';
import 'dart:js_interop_unsafe';
import 'dart:math' show Random;
import 'dart:typed_data';

const String _cryptoGlobalProperty = 'crypto';
const String _subtleProperty = 'subtle';
const String _importKeyMethod = 'importKey';
const String _encryptMethod = 'encrypt';
const String _decryptMethod = 'decrypt';
const String _rawKeyFormat = 'raw';
const String _aesGcmAlgorithm = 'AES-GCM';
const String _encryptUsage = 'encrypt';
const String _decryptUsage = 'decrypt';
const String _algNameKey = 'name';
const String _algIvKey = 'iv';
const String _algAdditionalDataKey = 'additionalData';
const String _algTagLengthKey = 'tagLength';

const int _envelopeVersionV1 = 0x01;
const int _masterKeyByteLength = 32;
const int _byteMask = 0xFF;
const int _aesGcmIvBytes = 12;
const int _aesGcmTagBits = 128;
const int _aesGcmTagBytes = 16;
const int _minEnvelopeBytes = 1 + _aesGcmIvBytes + _aesGcmTagBytes;
const int _byteCeiling = 256;

void _validateWebCryptoMasterKey(Uint8List masterKey) {
  if (masterKey.length != _masterKeyByteLength) {
    throw ArgumentError.value(
      masterKey.length,
      'masterKey',
      'WebCrypto AES-256-GCM masterKey must be exactly $_masterKeyByteLength bytes.',
    );
  }
  final bool allZero = masterKey.every((int byte) => (byte & _byteMask) == 0);
  if (allZero) {
    throw ArgumentError(
      'All-zero $_masterKeyByteLength-byte WebCrypto masterKey is forbidden.',
    );
  }
}

/// Returns `null` on Web because browsers have no POSIX OS filesystem keystore path.
String? resolveDefaultOsVaultFilePath() => null;

/// Returns `null` on Web because browsers do not expose host OS environment variables.
String? readHostEnvironmentVariable(String name) => null;

/// Returns `false` on Web production/browser sessions.
bool get isFlutterTestEnvironment => false;

JSObject _requireSubtleCrypto() {
  final JSAny? cryptoRaw = globalContext.getProperty<JSAny?>(
    _cryptoGlobalProperty.toJS,
  );
  if (cryptoRaw != null && cryptoRaw.isA<JSObject>()) {
    final JSObject cryptoObj = cryptoRaw as JSObject;
    final JSAny? subtleRaw = cryptoObj.getProperty<JSAny?>(
      _subtleProperty.toJS,
    );
    if (subtleRaw != null && subtleRaw.isA<JSObject>()) {
      return subtleRaw as JSObject;
    }
  }
  throw StateError(
    'Browser WebCrypto SubtleCrypto (AES-256-GCM) is unavailable; '
    'requires a secure context (HTTPS or localhost).',
  );
}

JSObject _buildKeyAlgorithm() {
  final JSObject alg = JSObject();
  alg.setProperty(_algNameKey.toJS, _aesGcmAlgorithm.toJS);
  return alg;
}

JSObject _buildAesGcmParams(Uint8List iv, Uint8List aad) {
  final JSObject params = JSObject();
  params.setProperty(_algNameKey.toJS, _aesGcmAlgorithm.toJS);
  params.setProperty(_algIvKey.toJS, Uint8List.fromList(iv).toJS);
  params.setProperty(
    _algAdditionalDataKey.toJS,
    Uint8List.fromList(aad).toJS,
  );
  params.setProperty(_algTagLengthKey.toJS, _aesGcmTagBits.toJS);
  return params;
}

Future<JSObject> _importAesGcmKey(
  JSObject subtle,
  Uint8List masterKey,
  String usage,
) async {
  final JSPromise<JSObject> promise =
      subtle.callMethodVarArgs<JSPromise<JSObject>>(
    _importKeyMethod.toJS,
    <JSAny?>[
      _rawKeyFormat.toJS,
      Uint8List.fromList(masterKey).toJS,
      _buildKeyAlgorithm(),
      false.toJS,
      <JSString>[usage.toJS].toJS,
    ],
  );
  return promise.toDart;
}

/// Encrypts [plaintext] into an authenticated `AES-256-GCM` envelope bound to [wireKey] via W3C WebCrypto.
Future<Uint8List> platformWebCryptoEncryptSecret({
  required Uint8List masterKey,
  required String wireKey,
  required String plaintext,
}) async {
  _validateWebCryptoMasterKey(masterKey);
  if (wireKey.trim().isEmpty) {
    throw StateError('WebCrypto vault wireKey must not be empty.');
  }
  final JSObject subtle = _requireSubtleCrypto();
  final Random rng = Random.secure();
  final Uint8List iv = Uint8List(_aesGcmIvBytes);
  for (int i = 0; i < _aesGcmIvBytes; i++) {
    iv[i] = rng.nextInt(_byteCeiling);
  }
  final Uint8List aad = Uint8List.fromList(utf8.encode(wireKey));
  final Uint8List plainBytes = Uint8List.fromList(utf8.encode(plaintext));
  try {
    final JSObject cryptoKey = await _importAesGcmKey(
      subtle,
      masterKey,
      _encryptUsage,
    );
    final JSPromise<JSArrayBuffer> encPromise =
        subtle.callMethodVarArgs<JSPromise<JSArrayBuffer>>(
      _encryptMethod.toJS,
      <JSAny?>[
        _buildAesGcmParams(iv, aad),
        cryptoKey,
        plainBytes.toJS,
      ],
    );
    final ByteBuffer cipherBuffer = (await encPromise.toDart).toDart;
    final Uint8List cipherWithTag = cipherBuffer.asUint8List();
    final Uint8List envelope = Uint8List(
      1 + _aesGcmIvBytes + cipherWithTag.length,
    );
    envelope[0] = _envelopeVersionV1;
    envelope.setRange(1, 1 + _aesGcmIvBytes, iv);
    envelope.setRange(
      1 + _aesGcmIvBytes,
      envelope.length,
      cipherWithTag,
    );
    return envelope;
  } on Object catch (err) {
    if (err is StateError) {
      rethrow;
    }
    throw StateError(
      'Browser WebCrypto AES-256-GCM encrypt($wireKey) failed: $err',
    );
  }
}

/// Decrypts and authenticates an `AES-256-GCM` [envelope] bound to [wireKey] via W3C WebCrypto.
Future<String> platformWebCryptoDecryptSecret({
  required Uint8List masterKey,
  required String wireKey,
  required Uint8List envelope,
}) async {
  _validateWebCryptoMasterKey(masterKey);
  if (wireKey.trim().isEmpty) {
    throw StateError('WebCrypto vault wireKey must not be empty.');
  }
  if (envelope.length < _minEnvelopeBytes ||
      envelope[0] != _envelopeVersionV1) {
    throw StateError(
      'Invalid or truncated WebCrypto AES-256-GCM envelope for $wireKey.',
    );
  }
  final JSObject subtle = _requireSubtleCrypto();
  final Uint8List iv = envelope.sublist(1, 1 + _aesGcmIvBytes);
  final Uint8List cipherWithTag = envelope.sublist(1 + _aesGcmIvBytes);
  final Uint8List aad = Uint8List.fromList(utf8.encode(wireKey));
  try {
    final JSObject cryptoKey = await _importAesGcmKey(
      subtle,
      masterKey,
      _decryptUsage,
    );
    final JSPromise<JSArrayBuffer> decPromise =
        subtle.callMethodVarArgs<JSPromise<JSArrayBuffer>>(
      _decryptMethod.toJS,
      <JSAny?>[
        _buildAesGcmParams(iv, aad),
        cryptoKey,
        cipherWithTag.toJS,
      ],
    );
    final ByteBuffer plainBuffer = (await decPromise.toDart).toDart;
    return utf8.decode(plainBuffer.asUint8List());
  } on Object catch (err) {
    if (err is StateError) {
      rethrow;
    }
    throw StateError(
      'Browser WebCrypto AES-256-GCM decrypt($wireKey) failed: $err',
    );
  }
}
