import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';

import '../../../core/platform/platform_detector.dart';
import '../../../core/startup/store_dir.dart';
import '../../../core/utils/platform_utils.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';

const String _tempSuffix = '.tmp';
const String _corruptSuffix = '.corrupt';
const String _jsonIndent = '  ';

/// Native asynchronous filesystem implementation storing Ferris Sanctuary autosaves
/// and named save slots inside the session directory (`sessionDir`) without blocking
/// the UI isolate (`L181.D`).
final class FerrisSessionStoragePlatform {
  final String? customSessionDirectoryPath;
  final String? legacySessionDirectoryPathOverride;

  const FerrisSessionStoragePlatform({
    this.customSessionDirectoryPath,
    this.legacySessionDirectoryPathOverride,
  });

  static final Map<String, Map<String, Object?>> _autosaveCacheByDir =
      <String, Map<String, Object?>>{};
  static final Map<String, Map<String, FerrisSaveSlotSummary>> _slotCacheByDir =
      <String, Map<String, FerrisSaveSlotSummary>>{};
  static final Map<String, String> _pendingAutosavesByPath = <String, String>{};
  static final Set<String> _activeAutosaveFlushes = <String>{};
  static final Map<String, Future<void>> _ioChainsByDir =
      <String, Future<void>>{};
  static final Set<String> _migratedDirs = <String>{};
  static int _tmpWriteSeq = 0;

  static String _legacyTempSessionDirPath() =>
      '${Directory.systemTemp.path}/ferrislm_sessions/${FerrisGameConstants.sessionSubdirectoryName}';

  String _resolvedLegacyDirPath() =>
      legacySessionDirectoryPathOverride?.trim().isNotEmpty == true
          ? legacySessionDirectoryPathOverride!.trim()
          : _legacyTempSessionDirPath();

  bool get _shouldAttemptLegacyMigration =>
      legacySessionDirectoryPathOverride != null ||
      (!PlatformUtils.isTestEnvironment && customSessionDirectoryPath == null);

  @visibleForTesting
  static void clearInMemoryCacheForTesting() {
    _autosaveCacheByDir.clear();
    _slotCacheByDir.clear();
    _migratedDirs.clear();
  }

  bool hasPendingDiskHydration() {
    final String dirPath = resolveSessionDirectoryPath();
    if (_autosaveCacheByDir.containsKey(dirPath) ||
        _slotCacheByDir.containsKey(dirPath)) {
      return false;
    }
    try {
      if (Directory(dirPath).existsSync()) {
        return true;
      }
      if (_shouldAttemptLegacyMigration && !_migratedDirs.contains(dirPath)) {
        final String legacyPath = _resolvedLegacyDirPath();
        if (legacyPath != dirPath && Directory(legacyPath).existsSync()) {
          return true;
        }
      }
    } on FileSystemException catch (err) {
      debugPrint(
        '[FerrisSessionStorage] hasPendingDiskHydration check failed: $err',
      );
      return true;
    }
    return false;
  }

  /// Releases timer resources; native IO writes are serialized per directory
  /// and guarded against deleted teardown roots.
  void dispose() {}

  String resolveSessionDirectoryPath() {
    final String? custom = customSessionDirectoryPath?.trim();
    if (custom != null && custom.isNotEmpty) {
      if (custom.endsWith(FerrisGameConstants.sessionSubdirectoryName)) {
        return custom;
      }
      return '$custom/${FerrisGameConstants.sessionSubdirectoryName}';
    }

    final String? envSessionDir = Platform
        .environment[FerrisGameConstants.defaultSessionDirEnvVar]
        ?.trim();
    if (envSessionDir != null && envSessionDir.isNotEmpty) {
      return '$envSessionDir/${FerrisGameConstants.sessionSubdirectoryName}';
    }

    if (PlatformUtils.isTestEnvironment) {
      return '${Directory.systemTemp.path}/ferrislm_test_sessions_${pid}_${identityHashCode(this)}/${FerrisGameConstants.sessionSubdirectoryName}';
    }

    final String? home = Platform.environment['HOME']?.trim();
    if (home != null && home.isNotEmpty && home != '/') {
      return '$home/.local/share/ferrislm/sessions/${FerrisGameConstants.sessionSubdirectoryName}';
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
      return '$storeRoot/sessions/${FerrisGameConstants.sessionSubdirectoryName}';
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[FerrisSessionStorage] resolvePersistentStoreDir fallback: $err\n$stackTrace',
      );
      return _legacyTempSessionDirPath();
    }
  }

  static Future<T> _enqueueDirResultTask<T>(
    String dirPath,
    Future<T> Function() action,
  ) {
    return Zone.root.run(() {
      final Future<void> prev = _ioChainsByDir[dirPath] ?? Future<void>.value();
      final Future<T> next = prev.then<void>(
        (_) {},
        onError: (Object err, StackTrace st) {
          debugPrint(
            '[FerrisSessionStorage] Prior async I/O error: $err\n$st',
          );
        },
      ).then((_) => Zone.root.run(action));
      _ioChainsByDir[dirPath] = next.then<void>(
        (_) {},
        onError: (Object err, StackTrace st) {
          debugPrint(
            '[FerrisSessionStorage] Queued async I/O error ($dirPath): $err\n$st',
          );
        },
      );
      return next;
    });
  }

  static Future<void> _enqueueDirTask(
    String dirPath,
    Future<void> Function() action,
  ) =>
      _enqueueDirResultTask<void>(dirPath, action);

  /// Waits for all queued asynchronous disk writes to settle.
  Future<void> flushPendingWrites() => flush();

  Future<bool> _isCustomRootRemovedAsync() async {
    final String? custom = customSessionDirectoryPath?.trim();
    if (custom == null ||
        custom.isEmpty ||
        custom.endsWith(FerrisGameConstants.sessionSubdirectoryName)) {
      return false;
    }
    return !(await Directory(custom).exists());
  }

  Future<void> _migrateLegacySessionIfNeededAsync(String resolvedPath) async {
    if (!_shouldAttemptLegacyMigration ||
        _migratedDirs.contains(resolvedPath)) {
      return;
    }
    _migratedDirs.add(resolvedPath);
    final String legacyPath = _resolvedLegacyDirPath();
    if (legacyPath == resolvedPath) {
      return;
    }
    final Directory legacyDir = Directory(legacyPath);
    if (!await legacyDir.exists()) {
      return;
    }
    try {
      final Directory targetDir = Directory(resolvedPath);
      if (!await targetDir.exists()) {
        await targetDir.create(recursive: true);
      }
      await _migrateLegacySessionEntriesAsync(legacyDir, targetDir);
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[FerrisSessionStorage] Legacy session migration skipped: $err\n$stackTrace',
      );
    }
  }

  Future<Directory?> _ensureSessionDirectoryAsync() async {
    if (await _isCustomRootRemovedAsync()) {
      return null;
    }
    final String resolvedPath = resolveSessionDirectoryPath();
    final Directory dir = Directory(resolvedPath);
    if (!await dir.exists()) {
      await dir.create(recursive: true);
    }
    await _migrateLegacySessionIfNeededAsync(resolvedPath);
    return dir;
  }

  Future<void> _atomicWriteStringAsync({
    required Directory dir,
    required String targetPath,
    required String payload,
  }) async {
    final File tmpFile = File('$targetPath.$pid.${++_tmpWriteSeq}$_tempSuffix');
    try {
      if (!await dir.exists()) {
        return;
      }
      await tmpFile.writeAsString(payload, flush: true);
      if (!await dir.exists() || !await tmpFile.exists()) {
        return;
      }
      await tmpFile.rename(targetPath);
    } on PathNotFoundException catch (err) {
      debugPrint(
        '[FerrisSessionStorage] Atomic write skipped after parent dir removal (${dir.path}): $err',
      );
      await _cleanupOrphanTempFileAsync(tmpFile);
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[FerrisSessionStorage] Atomic write failed ($targetPath): $err\n$stackTrace',
      );
      await _cleanupOrphanTempFileAsync(tmpFile);
    }
  }

  static Future<void> _cleanupOrphanTempFileAsync(File tmpFile) async {
    try {
      if (await tmpFile.exists()) {
        await tmpFile.delete();
      }
    } on Object catch (err) {
      debugPrint(
        '[FerrisSessionStorage] Temp file cleanup skipped (${tmpFile.path}): $err',
      );
    }
  }

  static Future<void> _migrateLegacySessionEntriesAsync(
    Directory sourceDir,
    Directory targetDir,
  ) async {
    await for (final FileSystemEntity entity in sourceDir.list()) {
      if (entity is! File) {
        continue;
      }
      final String name =
          entity.uri.pathSegments.isEmpty ? '' : entity.uri.pathSegments.last;
      if (name.isEmpty) {
        continue;
      }
      final File dest = File('${targetDir.path}/$name');
      if (await dest.exists()) {
        continue;
      }
      try {
        await entity.rename(dest.path);
      } on FileSystemException {
        await entity.copy(dest.path);
        await entity.delete();
      }
    }
  }

  static Future<void> _quarantineCorruptFileAsync(
    File sourceFile,
    String rawContent,
  ) async {
    final String corruptPath = '${sourceFile.path}$_corruptSuffix';
    try {
      await File(corruptPath).writeAsString(rawContent, flush: true);
      debugPrint(
        '[FerrisSessionStorage] Quarantined corrupted session JSON ${sourceFile.path} -> $corruptPath',
      );
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[FerrisSessionStorage] Failed to write quarantine file $corruptPath: $err\n$stackTrace',
      );
    }
  }

  static Map<String, Object?> _salvagePartialJsonObject(String raw) {
    final Map<String, Object?> salvaged = <String, Object?>{};
    final RegExp pairPattern = RegExp(
      r'"([A-Za-z0-9_]+)"\s*:\s*("(?:\\.|[^"\\])*"|true|false|null|-?\d+(?:\.\d+)?|\[[^\]]*\]|\{[^}]*\})',
    );
    for (final RegExpMatch match in pairPattern.allMatches(raw)) {
      final String key = match.group(1)!;
      final String rawVal = match.group(2)!;
      try {
        salvaged[key] = jsonDecode(rawVal);
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[FerrisSessionStorage] Skipping unsalvageable field "$key": $err\n$stackTrace',
        );
      }
    }
    return salvaged;
  }

  Future<void> _drainAutosaveQueue(String dirPath, String targetPath) async {
    if (_activeAutosaveFlushes.contains(targetPath)) {
      return;
    }
    _activeAutosaveFlushes.add(targetPath);
    try {
      final Directory? dir = await _ensureSessionDirectoryAsync();
      if (dir == null) {
        _pendingAutosavesByPath.remove(targetPath);
        return;
      }
      while (_pendingAutosavesByPath.containsKey(targetPath)) {
        final String? payload = _pendingAutosavesByPath.remove(targetPath);
        if (payload == null) {
          break;
        }
        if (await _isCustomRootRemovedAsync()) {
          _pendingAutosavesByPath.remove(targetPath);
          return;
        }
        await _atomicWriteStringAsync(
          dir: dir,
          targetPath: targetPath,
          payload: payload,
        );
      }
    } on PathNotFoundException catch (err) {
      _pendingAutosavesByPath.remove(targetPath);
      debugPrint(
        '[FerrisSessionStorage] Autosave skipped after directory removal ($dirPath): $err',
      );
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[FerrisSessionStorage] async atomic writeAutosave failed ($dirPath): $err\n$stackTrace',
      );
    } finally {
      _activeAutosaveFlushes.remove(targetPath);
    }
  }

  void writeAutosave(Map<String, Object?> stateJson) {
    try {
      final String dirPath = resolveSessionDirectoryPath();
      final Map<String, Object?> sanitized =
          sanitizeJsonEncodableMap(stateJson);
      _autosaveCacheByDir[dirPath] = sanitized;
      final String targetPath =
          '$dirPath/${FerrisGameConstants.autosaveFileName}';
      final String formatted =
          const JsonEncoder.withIndent(_jsonIndent).convert(sanitized);
      _pendingAutosavesByPath[targetPath] = formatted;
      unawaited(
        _enqueueDirTask(
          dirPath,
          () => _drainAutosaveQueue(dirPath, targetPath),
        ),
      );
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[FerrisSessionStorage] writeAutosave failed: $err\n$stackTrace',
      );
    }
  }

  Future<void> flush() async {
    final String dirPath = resolveSessionDirectoryPath();
    while (true) {
      final Future<void>? active = _ioChainsByDir[dirPath];
      if (active == null) {
        return;
      }
      await active;
      if (identical(_ioChainsByDir[dirPath], active)) {
        return;
      }
    }
  }

  Map<String, Object?>? readAutosave() {
    final String dirPath = resolveSessionDirectoryPath();
    final Map<String, Object?>? cached = _autosaveCacheByDir[dirPath];
    if (cached != null) {
      return Map<String, Object?>.from(cached);
    }
    return null;
  }

  Future<Map<String, Object?>?> readAutosaveAsync() {
    final String dirPath = resolveSessionDirectoryPath();
    return _enqueueDirResultTask<Map<String, Object?>?>(dirPath, () async {
      await _migrateLegacySessionIfNeededAsync(dirPath);
      final Map<String, Object?>? cached = _autosaveCacheByDir[dirPath];
      if (cached != null) {
        return Map<String, Object?>.from(cached);
      }
      File? file;
      String? raw;
      try {
        final Directory dir = Directory(dirPath);
        if (!await dir.exists()) {
          return null;
        }
        file = File('${dir.path}/${FerrisGameConstants.autosaveFileName}');
        if (!await file.exists()) {
          return null;
        }
        raw = await file.readAsString();
        final Object? decoded = jsonDecode(raw);
        if (decoded is Map) {
          final Map<String, Object?> map = decoded.cast<String, Object?>();
          _autosaveCacheByDir[dirPath] = map;
          return Map<String, Object?>.from(map);
        }
        debugPrint(
          '[FerrisSessionStorage] readAutosave expected JSON Map in ${file.path}, got ${decoded.runtimeType}',
        );
        await _quarantineCorruptFileAsync(file, raw);
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[FerrisSessionStorage] readAutosave failed: $err\n$stackTrace',
        );
        if (file != null && raw != null) {
          await _quarantineCorruptFileAsync(file, raw);
          final Map<String, Object?> salvaged = _salvagePartialJsonObject(raw);
          if (salvaged.isNotEmpty) {
            _autosaveCacheByDir[dirPath] = salvaged;
            return salvaged;
          }
        }
        return null;
      }
      return null;
    });
  }

  FerrisSaveSlotSummary saveNamedSlot({
    required String slotId,
    required String displayName,
    required FerrisGameState gameState,
  }) {
    final String sanitizedId =
        slotId.replaceAll(RegExp(r'[^a-zA-Z0-9_-]'), '_');
    final String dirPath = resolveSessionDirectoryPath();
    final String fileName =
        '${FerrisGameConstants.saveSlotFilePrefix}$sanitizedId${FerrisGameConstants.saveSlotFileExtension}';
    final String fullFilePath = '$dirPath/$fileName';

    final FerrisSaveSlotSummary summary = FerrisSaveSlotSummary(
      slotId: sanitizedId,
      displayName: displayName.trim().isEmpty
          ? FerrisGameConstants.defaultQuickSaveName
          : displayName.trim(),
      savedAtIso: DateTime.now().toUtc().toIso8601String(),
      level: gameState.level,
      xp: gameState.xp,
      computeTokens: gameState.computeTokens,
      goldenSparks: gameState.goldenSparks,
      happiness: gameState.happiness,
      energy: gameState.energy,
      resonance: gameState.resonance,
      cosmetics: gameState.equippedCosmetics,
      filePath: fullFilePath,
      stateSnapshot: gameState.toPersistentJson(),
    );

    _slotCacheByDir.putIfAbsent(
      dirPath,
      () => <String, FerrisSaveSlotSummary>{},
    )[sanitizedId] = summary;

    final String formatted = const JsonEncoder.withIndent(_jsonIndent).convert(
      sanitizeJsonEncodableMap(summary.toJson()),
    );
    unawaited(
      _enqueueDirTask(dirPath, () async {
        try {
          final Directory? dir = await _ensureSessionDirectoryAsync();
          if (dir == null) {
            return;
          }
          final String slotPath = '${dir.path}/$fileName';
          await _atomicWriteStringAsync(
            dir: dir,
            targetPath: slotPath,
            payload: formatted,
          );
        } on PathNotFoundException catch (err) {
          debugPrint(
            '[FerrisSessionStorage] saveNamedSlot skipped after dir removal ($fileName): $err',
          );
        } on Object catch (err, stackTrace) {
          debugPrint(
            '[FerrisSessionStorage] saveNamedSlot failed for $fileName: $err\n$stackTrace',
          );
        }
      }),
    );

    return summary;
  }

  List<FerrisSaveSlotSummary> listSavedSlots() {
    final String dirPath = resolveSessionDirectoryPath();
    final Map<String, FerrisSaveSlotSummary>? cached = _slotCacheByDir[dirPath];
    if (cached == null || cached.isEmpty) {
      return const <FerrisSaveSlotSummary>[];
    }
    final List<FerrisSaveSlotSummary> results = cached.values.toList();
    results.sort((a, b) => b.savedAtIso.compareTo(a.savedAtIso));
    return results;
  }

  Future<List<FerrisSaveSlotSummary>> listSavedSlotsAsync() {
    final String dirPath = resolveSessionDirectoryPath();
    return _enqueueDirResultTask<List<FerrisSaveSlotSummary>>(dirPath,
        () async {
      await _migrateLegacySessionIfNeededAsync(dirPath);
      final List<FerrisSaveSlotSummary> results = <FerrisSaveSlotSummary>[];
      try {
        final Directory dir = Directory(dirPath);
        if (!await dir.exists()) {
          return listSavedSlots();
        }
        await for (final FileSystemEntity entity in dir.list()) {
          if (entity is! File) {
            continue;
          }
          final String name = entity.uri.pathSegments.isEmpty
              ? ''
              : entity.uri.pathSegments.last;
          if (!name.startsWith(FerrisGameConstants.saveSlotFilePrefix) ||
              !name.endsWith(FerrisGameConstants.saveSlotFileExtension)) {
            continue;
          }
          String? raw;
          try {
            raw = await entity.readAsString();
            final Object? decoded = jsonDecode(raw);
            if (decoded is Map) {
              results.add(
                FerrisSaveSlotSummary.fromJson(
                  decoded.cast<String, Object?>(),
                  resolvedFilePath: entity.path,
                ),
              );
            } else {
              debugPrint(
                '[FerrisSessionStorage] Expected JSON Map in slot ${entity.path}, got ${decoded.runtimeType}',
              );
              await _quarantineCorruptFileAsync(entity, raw);
            }
          } on Object catch (slotErr, slotSt) {
            debugPrint(
              '[FerrisSessionStorage] Corrupted save slot ${entity.path}: $slotErr\n$slotSt',
            );
            if (raw != null) {
              await _quarantineCorruptFileAsync(entity, raw);
              final Map<String, Object?> salvaged =
                  _salvagePartialJsonObject(raw);
              if (salvaged.isNotEmpty) {
                try {
                  results.add(
                    FerrisSaveSlotSummary.fromJson(
                      salvaged,
                      resolvedFilePath: entity.path,
                    ),
                  );
                } on Object catch (salvageErr, salvageSt) {
                  debugPrint(
                    '[FerrisSessionStorage] Slot salvage failed for ${entity.path}: $salvageErr\n$salvageSt',
                  );
                }
              }
            }
          }
        }
        results.sort((a, b) => b.savedAtIso.compareTo(a.savedAtIso));
        _slotCacheByDir[dirPath] = <String, FerrisSaveSlotSummary>{
          for (final FerrisSaveSlotSummary s in results) s.slotId: s,
        };
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[FerrisSessionStorage] listSavedSlotsAsync failed: $err\n$stackTrace',
        );
        return results;
      }
      return results;
    });
  }

  void deleteSlot(String slotId) {
    final String sanitizedId =
        slotId.replaceAll(RegExp(r'[^a-zA-Z0-9_-]'), '_');
    final String dirPath = resolveSessionDirectoryPath();
    _slotCacheByDir[dirPath]?.remove(sanitizedId);
    final String fileName =
        '${FerrisGameConstants.saveSlotFilePrefix}$sanitizedId${FerrisGameConstants.saveSlotFileExtension}';
    unawaited(
      _enqueueDirTask(dirPath, () async {
        try {
          final File file = File('$dirPath/$fileName');
          if (await file.exists()) {
            await file.delete();
          }
        } on FileSystemException catch (err, stackTrace) {
          debugPrint(
            '[FerrisSessionStorage] deleteSlot($slotId) failed: $err\n$stackTrace',
          );
        }
      }),
    );
  }
}
