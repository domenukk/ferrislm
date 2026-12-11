import 'dart:convert';
import 'dart:typed_data';

import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';

/// Test-only [VaultFfiDelegate] double used strictly inside pure-Dart unit and widget tests
/// (`app/test/**`) that exercise UI/provider flows without loading `libflm_ffi`.
///
/// Real cryptographic `AES-256-GCM` FFI verification runs against `libflm_ffi` in
/// `test/features/settings/secure_token_storage_test.dart` and
/// `test/services/l125_terminal_ssh_and_keystore_test.dart`.
final class InMemoryTestVaultDelegate implements VaultFfiDelegate {
  final Map<String, Map<String, Uint8List>> _filesByPath =
      <String, Map<String, Uint8List>>{};
  int _sequence = 1;

  @override
  bool get isReady => true;

  static String _bytesToHex(List<int> bytes) {
    final StringBuffer sb = StringBuffer();
    for (final int b in bytes) {
      sb.write((b & 0xFF).toRadixString(16).padLeft(2, '0'));
    }
    return sb.toString();
  }

  static List<int> _hexToBytes(String hex) {
    if (hex.length.isOdd) {
      throw StateError('Malformed hex payload in test vault double.');
    }
    final List<int> out = <int>[];
    for (int i = 0; i < hex.length; i += 2) {
      out.add(int.parse(hex.substring(i, i + 2), radix: 16));
    }
    return out;
  }

  @override
  Uint8List encryptSecret({
    required Uint8List masterKey,
    required String wireKey,
    required String plaintext,
  }) {
    if (wireKey.trim().isEmpty) {
      throw StateError('Test vault wireKey must not be empty.');
    }
    final int seq = _sequence++;
    final String recordJson = jsonEncode(<String, Object>{
      'seq': seq,
      'key_hex': _bytesToHex(masterKey),
      'wire_key': wireKey,
      'secret_hex': _bytesToHex(utf8.encode(plaintext)),
    });
    return Uint8List.fromList(utf8.encode(recordJson));
  }

  @override
  String decryptSecret({
    required Uint8List masterKey,
    required String wireKey,
    required Uint8List envelope,
  }) {
    final Object? decoded;
    try {
      decoded = jsonDecode(utf8.decode(envelope));
    } on Object catch (err) {
      throw StateError('Tampered or malformed test vault envelope: $err');
    }
    if (decoded is! Map<String, dynamic>) {
      throw StateError('Malformed test vault record.');
    }
    if (decoded['key_hex'] != _bytesToHex(masterKey)) {
      throw StateError('Master key mismatch in test vault double.');
    }
    if (decoded['wire_key'] != wireKey) {
      throw StateError('Wire key mismatch in test vault double.');
    }
    final Object? secretHex = decoded['secret_hex'];
    if (secretHex is! String) {
      throw StateError('Missing secret_hex in test vault double.');
    }
    return utf8.decode(_hexToBytes(secretHex));
  }

  @override
  Future<void> writeSecret({
    required String vaultPath,
    required String wireKey,
    required String secret,
    Uint8List? customMasterKey,
  }) async {
    final Uint8List effectiveKey =
        customMasterKey ?? Uint8List.fromList(List<int>.filled(32, 0x42));
    final Map<String, Uint8List> bucket =
        _filesByPath.putIfAbsent(vaultPath, () => <String, Uint8List>{});
    bucket[wireKey] = encryptSecret(
      masterKey: effectiveKey,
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
    final Map<String, Uint8List>? bucket = _filesByPath[vaultPath];
    if (bucket == null) {
      return null;
    }
    final Uint8List? ct = bucket[wireKey];
    if (ct == null) {
      return null;
    }
    final Uint8List effectiveKey =
        customMasterKey ?? Uint8List.fromList(List<int>.filled(32, 0x42));
    return decryptSecret(
      masterKey: effectiveKey,
      wireKey: wireKey,
      envelope: ct,
    );
  }

  @override
  Future<bool> deleteSecret({
    required String vaultPath,
    required String wireKey,
    Uint8List? customMasterKey,
  }) async {
    final Map<String, Uint8List>? bucket = _filesByPath[vaultPath];
    if (bucket == null) {
      return false;
    }
    return bucket.remove(wireKey) != null;
  }

  @override
  Future<Map<String, Uint8List>> listCiphertexts({
    required String vaultPath,
    Uint8List? customMasterKey,
  }) async {
    final Map<String, Uint8List>? bucket = _filesByPath[vaultPath];
    if (bucket == null) {
      return const <String, Uint8List>{};
    }
    return Map<String, Uint8List>.unmodifiable(bucket);
  }
}
