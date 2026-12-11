/// Persistent app-data ("store") directory resolution.
///
/// The store holds downloaded models, conversations, session spills, and checkpoints. It must
/// survive app restarts, OS cache purges, and upgrades, so it is never placed in a temp or cache
/// directory:
///
/// * Explicit override: `$FLM_STORE_DIR` on any platform.
/// * iOS: `<container>/Library/Application Support/ferrislm`.
/// * Android: `<app data>/files/flm_store`.
/// * macOS: `$XDG_DATA_HOME/ferrislm`, else `~/Library/Application Support/ferrislm`.
/// * Linux: `$XDG_DATA_HOME/ferrislm`, else `~/.local/share/ferrislm`.
/// * Windows: `%LOCALAPPDATA%\ferrislm`, else `%APPDATA%\ferrislm`, else `%USERPROFILE%\AppData\Local\ferrislm`.
///
/// Web builds never reach this code; browser storage (OPFS) persistence is requested by the
/// `flm-web` worker via `navigator.storage.persist()`.
library;

import 'dart:io';

import 'package:flutter/foundation.dart';

import '../platform/platform_detector.dart';

/// Environment variable overriding the store directory (tests, CI, power users).
const String kEnvStoreDir = 'FLM_STORE_DIR';
const String _kEnvHome = 'HOME';
const String _kEnvUserProfile = 'USERPROFILE';
const String _kEnvLocalAppData = 'LOCALAPPDATA';
const String _kEnvAppData = 'APPDATA';
const String _kEnvXdgDataHome = 'XDG_DATA_HOME';

const String _kAppDirName = 'ferrislm';
const String _kStoreSubdir = 'flm_store';
const String _kModelsDirName = 'models';
const String _kAndroidLegacyStoreDir =
    '/data/data/com.ferrislm.app/files/flm_store';

/// Marker entries proving a directory actually holds a previous ferrisLM store.
const List<String> _kStoreMarkers = <String>[
  _kModelsDirName,
  'agent.toml',
  'trajectories.redb',
  'trajectories_journal.jsonl',
  'session_spill',
  'checkpoints',
];

/// Thrown when no persistent location can be determined. The app refuses to silently fall back
/// to a temporary directory, because that would lose all user data on the next OS purge.
class StoreDirUnavailableError extends StateError {
  StoreDirUnavailableError(super.message);
}

/// Pure inputs for [resolvePersistentStoreDir], injectable for tests.
@immutable
class StoreDirEnvironment {
  const StoreDirEnvironment({
    required this.platform,
    required this.env,
    required this.systemTempPath,
  });

  /// Host platform the app runs on.
  final TargetPlatformType platform;

  /// Process environment variables.
  final Map<String, String> env;

  /// `Directory.systemTemp.path` (used to locate the app sandbox on iOS/Android).
  final String systemTempPath;

  String? _env(String key) {
    final String? value = env[key]?.trim();
    if (value == null || value.isEmpty) {
      return null;
    }
    return _stripTrailingSeparators(value);
  }
}

String _stripTrailingSeparators(String path) {
  String out = path;
  while (out.length > 1 && (out.endsWith('/') || out.endsWith(r'\'))) {
    out = out.substring(0, out.length - 1);
  }
  return out;
}

String _parentOf(String path) {
  final String trimmed = _stripTrailingSeparators(path);
  final int idx = trimmed.lastIndexOf(RegExp(r'[/\\]'));
  if (idx <= 0) {
    return trimmed;
  }
  return trimmed.substring(0, idx);
}

String _lastSegment(String path) {
  final String trimmed = _stripTrailingSeparators(path);
  final int idx = trimmed.lastIndexOf(RegExp(r'[/\\]'));
  return idx < 0 ? trimmed : trimmed.substring(idx + 1);
}

/// Walks ancestors of [tempPath] to find the parent of a sandbox directory named in [markerNames].
String? _findContainerAboveSegment(String tempPath, Set<String> markerNames) {
  String current = _stripTrailingSeparators(tempPath);
  while (current.isNotEmpty) {
    final String seg = _lastSegment(current);
    final String parent = _parentOf(current);
    if (parent == current) {
      break;
    }
    if (markerNames.contains(seg)) {
      return parent;
    }
    current = parent;
  }
  return null;
}

String _joinSegments(String base, List<String> segments,
    {bool preferBackslash = false}) {
  final String cleanBase = _stripTrailingSeparators(base);
  final String sep =
      cleanBase.contains(r'\') || (preferBackslash && !cleanBase.contains('/'))
          ? r'\'
          : '/';
  return <String>[cleanBase, ...segments].join(sep);
}

/// Resolve the persistent store directory without touching the filesystem.
///
/// Throws [StoreDirUnavailableError] instead of ever returning a temp/cache location.
String resolvePersistentStoreDir(StoreDirEnvironment e) {
  final String? override = e._env(kEnvStoreDir);
  if (override != null) {
    return override;
  }
  final String? home = e._env(_kEnvHome);
  final String? xdg = e._env(_kEnvXdgDataHome);
  if (xdg != null && e.platform != TargetPlatformType.web) {
    return _joinSegments(
      xdg,
      const <String>[_kAppDirName],
      preferBackslash: e.platform == TargetPlatformType.windows,
    );
  }
  switch (e.platform) {
    case TargetPlatformType.ios:
      final String? container = home ??
          _findContainerAboveSegment(e.systemTempPath, const <String>{'tmp'});
      if (container == null || container.isEmpty) {
        throw StoreDirUnavailableError(
          'Cannot locate the iOS app container (HOME unset, temp dir '
          '"${e.systemTempPath}" is not inside <container>/tmp)',
        );
      }
      return _joinSegments(container,
          const <String>['Library', 'Application Support', _kAppDirName]);
    case TargetPlatformType.android:
      final String? appDataDir = _findContainerAboveSegment(
            e.systemTempPath,
            const <String>{'cache', 'code_cache'},
          ) ??
          home;
      if (appDataDir != null && appDataDir.isNotEmpty) {
        return _joinSegments(
            appDataDir, const <String>['files', _kStoreSubdir]);
      }
      throw StoreDirUnavailableError(
        'Cannot locate the Android app container (temp dir '
        '"${e.systemTempPath}" is not inside <app_data>/cache and HOME is unset)',
      );
    case TargetPlatformType.macos:
      if (home == null) {
        throw StoreDirUnavailableError(
            'HOME and XDG_DATA_HOME are unset on macOS');
      }
      return _joinSegments(
          home, const <String>['Library', 'Application Support', _kAppDirName]);
    case TargetPlatformType.windows:
      final String? appDataBase =
          e._env(_kEnvLocalAppData) ?? e._env(_kEnvAppData);
      if (appDataBase != null) {
        return _joinSegments(appDataBase, const <String>[_kAppDirName],
            preferBackslash: true);
      }
      final String? profile = e._env(_kEnvUserProfile) ?? home;
      if (profile == null) {
        throw StoreDirUnavailableError(
            'LOCALAPPDATA, APPDATA, USERPROFILE, HOME, and XDG_DATA_HOME are unset on Windows');
      }
      return _joinSegments(
        profile,
        const <String>['AppData', 'Local', _kAppDirName],
        preferBackslash: true,
      );
    case TargetPlatformType.linux:
    case TargetPlatformType.unknown:
      if (home == null) {
        throw StoreDirUnavailableError(
            'XDG_DATA_HOME and HOME are unset on Linux');
      }
      return _joinSegments(
          home, const <String>['.local', 'share', _kAppDirName]);
    case TargetPlatformType.web:
      throw StoreDirUnavailableError(
          'Web builds persist via OPFS, not a filesystem store dir');
  }
}

/// Every location an older build may have used, newest first. Pure (no filesystem access).
List<String> legacyStoreDirCandidates(StoreDirEnvironment e) {
  final String? home = e._env(_kEnvHome);
  final List<String> out = <String>[
    // Silent temp fallback used by builds up to 2026-10 when HOME was unset (all platforms).
    '${_stripTrailingSeparators(e.systemTempPath)}/$_kStoreSubdir',
  ];
  switch (e.platform) {
    case TargetPlatformType.ios:
      final String container = home ??
          (_findContainerAboveSegment(
                e.systemTempPath,
                const <String>{'tmp'},
              ) ??
              '');
      if (container.isNotEmpty) {
        out.add('$container/Documents');
        out.add('$container/Documents/$_kStoreSubdir');
      }
    case TargetPlatformType.android:
      out.add(_kAndroidLegacyStoreDir);
    case TargetPlatformType.macos:
    case TargetPlatformType.linux:
    case TargetPlatformType.unknown:
    case TargetPlatformType.windows:
      if (home != null) {
        out.add('$home/.config/$_kAppDirName');
        out.add('$home/.cache/$_kAppDirName/store');
      }
    case TargetPlatformType.web:
      break;
  }
  return out;
}

bool _looksLikeStore(Directory dir) {
  if (!dir.existsSync()) {
    return false;
  }
  return _kStoreMarkers.any(
    (String m) =>
        FileSystemEntity.typeSync('${dir.path}/$m', followLinks: false) !=
        FileSystemEntityType.notFound,
  );
}

bool _isEmptyOrMissing(Directory dir) =>
    !dir.existsSync() || dir.listSync().isEmpty;

/// Move every entry of [legacy] into [target]. Entries already present in [target] are left in
/// place in [legacy] (never overwritten), so a partial migration can be retried safely.
void migrateStoreEntries(Directory legacy, Directory target) {
  target.createSync(recursive: true);
  for (final FileSystemEntity entity in legacy.listSync(followLinks: false)) {
    final String name = _lastSegment(entity.path);
    final String dest = '${target.path}/$name';
    if (FileSystemEntity.typeSync(dest, followLinks: false) !=
        FileSystemEntityType.notFound) {
      debugPrint(
          '[StoreDir] Skipping "$name": already present in ${target.path}');
      continue;
    }
    entity.renameSync(dest);
  }
}

/// Resolve, create, and (if needed) populate the persistent store directory.
///
/// If the resolved store is empty and an older build left data in a legacy location, that data is
/// moved over so upgrades never lose models or conversations. Failures are logged loudly; a failed
/// migration leaves the legacy data untouched for a later retry.
String preparePersistentStoreDir(TargetPlatformType platform) {
  final StoreDirEnvironment env = StoreDirEnvironment(
    platform: platform,
    env: Platform.environment,
    systemTempPath: Directory.systemTemp.path,
  );
  final String storePath = resolvePersistentStoreDir(env);
  final Directory store = Directory(storePath);
  final bool needsMigration = _isEmptyOrMissing(store);
  store.createSync(recursive: true);
  if (needsMigration && env._env(kEnvStoreDir) == null) {
    for (final String candidate in legacyStoreDirCandidates(env)) {
      final Directory legacy = Directory(candidate);
      if (_stripTrailingSeparators(legacy.absolute.path) ==
              _stripTrailingSeparators(store.absolute.path) ||
          !_looksLikeStore(legacy)) {
        continue;
      }
      try {
        migrateStoreEntries(legacy, store);
        debugPrint('[StoreDir] Migrated legacy store $candidate -> $storePath');
        break;
      } on FileSystemException catch (err, stackTrace) {
        debugPrint(
          '[StoreDir] Migration from $candidate failed; legacy data left in place: $err\n$stackTrace',
        );
      }
    }
  }
  debugPrint('[StoreDir] Persistent store: $storePath');
  return storePath;
}
