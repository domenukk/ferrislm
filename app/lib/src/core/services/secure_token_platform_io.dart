import 'dart:io' show Directory, Platform;

import 'package:flutter/foundation.dart';

import '../platform/platform_detector.dart';
import '../startup/store_dir.dart';
import '../utils/platform_utils.dart';

const String _xdgConfigHomeEnv = 'XDG_CONFIG_HOME';
const String _homeEnv = 'HOME';
const String _userProfileEnv = 'USERPROFILE';
const String _rootSlash = '/';
const String _defaultVaultSubpath = 'ferrislm/keystore_vault.enc';
const String _defaultHomeConfigSubpath = '.config/ferrislm/keystore_vault.enc';
const String _defaultVaultFileName = 'keystore_vault.enc';
const String _fallbackTempVaultFileName = 'ferrislm_keystore_vault.enc';
const String _cacheDirSuffix = '/cache';
const String _filesDirInfix = '/files';

/// Resolves the default persistent OS keystore vault file path on native `dart:io` platforms.
String? resolveDefaultOsVaultFilePath() {
  if (kIsWeb) {
    return null;
  }
  final String? xdgConfig = Platform.environment[_xdgConfigHomeEnv];
  if (xdgConfig != null && xdgConfig.trim().isNotEmpty) {
    return '${xdgConfig.trim()}/$_defaultVaultSubpath';
  }
  final String? home =
      Platform.environment[_homeEnv] ?? Platform.environment[_userProfileEnv];
  if (home != null && home.trim().isNotEmpty && home.trim() != _rootSlash) {
    return '${home.trim()}/$_defaultHomeConfigSubpath';
  }
  try {
    const DefaultPlatformDetector detector = DefaultPlatformDetector();
    final String storeRoot = resolvePersistentStoreDir(
      StoreDirEnvironment(
        platform: detector.currentPlatform,
        env: Platform.environment,
        systemTempPath: Directory.systemTemp.path,
      ),
    );
    return '$storeRoot/$_defaultVaultFileName';
  } on Object catch (err, st) {
    debugPrint(
      '[SecureTokenStorage] resolvePersistentStoreDir fallback: $err\n$st',
    );
    final String sysTemp = Directory.systemTemp.path;
    if (sysTemp.endsWith(_cacheDirSuffix)) {
      final String parent = sysTemp.substring(
        0,
        sysTemp.length - _cacheDirSuffix.length,
      );
      return '$parent$_filesDirInfix/$_fallbackTempVaultFileName';
    }
    return '$sysTemp/$_fallbackTempVaultFileName';
  }
}

/// Reads a host OS environment variable on native `dart:io` platforms.
String? readHostEnvironmentVariable(String name) {
  if (kIsWeb) {
    return null;
  }
  return Platform.environment[name];
}

/// Whether the current native isolate is executing inside a Flutter unit/widget test harness.
bool get isFlutterTestEnvironment => PlatformUtils.isTestEnvironment;

/// Throws on `dart:io` platforms because native targets use the pure-Rust `flm-ffi` `AES-256-GCM` vault.
Future<Uint8List> platformWebCryptoEncryptSecret({
  required Uint8List masterKey,
  required String wireKey,
  required String plaintext,
}) {
  throw StateError(
    'Browser WebCrypto SubtleCrypto cannot be invoked on native dart:io targets ($wireKey).',
  );
}

/// Throws on `dart:io` platforms because native targets use the pure-Rust `flm-ffi` `AES-256-GCM` vault.
Future<String> platformWebCryptoDecryptSecret({
  required Uint8List masterKey,
  required String wireKey,
  required Uint8List envelope,
}) {
  throw StateError(
    'Browser WebCrypto SubtleCrypto cannot be invoked on native dart:io targets ($wireKey).',
  );
}
