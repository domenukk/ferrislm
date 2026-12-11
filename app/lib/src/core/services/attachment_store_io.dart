import 'dart:async';
import 'dart:convert';
import 'dart:developer' as developer;
import 'dart:io';

import 'package:flutter/foundation.dart';

import '../platform/platform_detector.dart';
import '../startup/store_dir.dart';
import '../utils/platform_utils.dart';

const String _mediaDbSubdir = 'media_db';
const String _legacyMediaDbTempName = 'ferrislm_media_db';
const String _downloadsSubdir = 'downloads';
const String _legacyDownloadsTempName = 'ferrislm_downloads';
const String _indexFileName = 'index.json';
const String _tempSuffix = '.tmp';
const String _corruptSuffix = '.corrupt';
const String _binExtension = '.bin';
const String _keyContentHash = 'contentHash';
const String _keyFilename = 'filename';
const String _keyMimeType = 'mimeType';

final Map<String, Map<String, Uint8List>> _blobsByDir =
    <String, Map<String, Uint8List>>{};
final Map<String, Map<String, Map<String, String>>> _indexByDir =
    <String, Map<String, Map<String, String>>>{};
final Map<String, Uint8List> _inFlightPayloadsByKey = <String, Uint8List>{};
final Set<String> _hydratedDirs = <String>{};
final Set<String> _migratedDirs = <String>{};
final Map<String, Future<void>> _ioChainsByDir = <String, Future<void>>{};
int _tmpFileCounter = 0;

String _resolvePersistentSubdirectoryPath(String subdirName) {
  if (PlatformUtils.isTestEnvironment &&
      !Platform.environment.containsKey(kEnvStoreDir)) {
    return '${Directory.systemTemp.path}/ferrislm_test_${pid}_$subdirName';
  }
  const DefaultPlatformDetector detector = DefaultPlatformDetector();
  final String storeRoot = resolvePersistentStoreDir(
    StoreDirEnvironment(
      platform: detector.currentPlatform,
      env: Platform.environment,
      systemTempPath: Directory.systemTemp.path,
    ),
  );
  return '$storeRoot/$subdirName';
}

Future<Directory> _ensurePersistentSubdirectoryAsync(
  String subdirName,
  String legacyTempName,
) async {
  final String dirPath = _resolvePersistentSubdirectoryPath(subdirName);
  final Directory dir = Directory(dirPath);
  if (!await dir.exists()) {
    await dir.create(recursive: true);
  }
  if (!PlatformUtils.isTestEnvironment && !_migratedDirs.contains(dirPath)) {
    _migratedDirs.add(dirPath);
    final String legacyPath = '${Directory.systemTemp.path}/$legacyTempName';
    if (legacyPath != dirPath) {
      final Directory legacyDir = Directory(legacyPath);
      if (await legacyDir.exists()) {
        try {
          await _migrateLegacyEntriesAsync(legacyDir, dir);
        } on Object catch (err, st) {
          debugPrint(
            '[AttachmentStoreIO] Legacy $legacyTempName migration skipped: $err\n$st',
          );
        }
      }
    }
  }
  return dir;
}

Future<void> _migrateLegacyEntriesAsync(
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

String _mediaDbDirectoryPath() =>
    _resolvePersistentSubdirectoryPath(_mediaDbSubdir);

String _sanitizeKey(String raw) {
  final String cleaned = raw.replaceAll(RegExp(r'[^a-zA-Z0-9_.-]'), '_');
  if (cleaned.isEmpty || cleaned == '.' || cleaned == '..') {
    return '_';
  }
  return cleaned.replaceAll('..', '__');
}

@visibleForTesting
String sanitizeAttachmentStoreKeyForTesting(String raw) => _sanitizeKey(raw);

String _canonicalBlobKey({required String id, required String contentHash}) {
  final String trimmedHash = contentHash.trim();
  return trimmedHash.isNotEmpty ? _sanitizeKey(trimmedHash) : _sanitizeKey(id);
}

Future<void> _tryDeleteTempFileBestEffort(File? tempFile) async {
  if (tempFile == null) {
    return;
  }
  try {
    if (await tempFile.exists()) {
      await tempFile.delete();
    }
  } on Object catch (err, st) {
    debugPrint(
      '[AttachmentStoreIO] Temp file cleanup skipped (${tempFile.path}): $err\n$st',
    );
  }
}

Future<void> _enqueueDirTask(
  String dirPath,
  Future<void> Function() action,
) {
  return Zone.root.run(() {
    final Future<void> previous =
        _ioChainsByDir[dirPath] ?? Future<void>.value();
    final Future<void> next = previous.then<void>(
      (_) {},
      onError: (Object err, StackTrace st) {
        debugPrint('[AttachmentStoreIO] Prior I/O task error: $err\n$st');
      },
    ).then((_) => Zone.root.run(action));
    _ioChainsByDir[dirPath] = next;
    return next;
  });
}

Future<Map<String, Map<String, String>>> _readSalvagedAttachmentIndexAsync(
  Directory dir,
) async {
  final File indexFile = File('${dir.path}/$_indexFileName');
  if (!await indexFile.exists()) {
    return <String, Map<String, String>>{};
  }
  String? raw;
  final Map<String, Map<String, String>> salvaged =
      <String, Map<String, String>>{};
  try {
    raw = await indexFile.readAsString();
    final Object? decoded = jsonDecode(raw);
    if (decoded is Map<String, dynamic>) {
      for (final MapEntry<String, dynamic> entry in decoded.entries) {
        if (entry.value is Map) {
          final Map<Object?, Object?> meta =
              entry.value as Map<Object?, Object?>;
          final String? hash = meta[_keyContentHash] as String?;
          if (hash != null && hash.isNotEmpty) {
            salvaged[entry.key] = <String, String>{
              _keyContentHash: hash,
              _keyFilename: (meta[_keyFilename] as String?) ?? '',
              _keyMimeType: (meta[_keyMimeType] as String?) ?? '',
            };
          } else {
            debugPrint(
              '[AttachmentStoreIO] Skipping corrupted attachment index entry "${entry.key}": missing contentHash',
            );
          }
        } else {
          debugPrint(
            '[AttachmentStoreIO] Skipping malformed attachment index entry "${entry.key}": ${entry.value}',
          );
        }
      }
      return salvaged;
    }
    debugPrint(
      '[AttachmentStoreIO] Expected JSON object in ${indexFile.path}, got ${decoded.runtimeType}',
    );
  } on Object catch (e, st) {
    debugPrint(
      '[AttachmentStoreIO] Failed to decode attachment index ${indexFile.path}, quarantining and salvaging entries: $e\n$st',
    );
    if (raw != null) {
      try {
        await File('${indexFile.path}$_corruptSuffix')
            .writeAsString(raw, flush: true);
      } on Object catch (qErr, qSt) {
        debugPrint(
          '[AttachmentStoreIO] Failed to write quarantine index file: $qErr\n$qSt',
        );
      }
      final RegExp entryPattern = RegExp(
        r'"([^"]+)"\s*:\s*\{\s*"contentHash"\s*:\s*"([^"]+)"',
      );
      for (final RegExpMatch match in entryPattern.allMatches(raw)) {
        salvaged[match.group(1)!] = <String, String>{
          _keyContentHash: match.group(2)!,
        };
      }
    }
  }
  return salvaged;
}

Future<void> _ensureIndexHydratedAsync(Directory dir) async {
  if (_hydratedDirs.contains(dir.path)) {
    return;
  }
  final Map<String, Map<String, String>> diskIndex =
      await _readSalvagedAttachmentIndexAsync(dir);
  final Map<String, Map<String, String>> memoryIndex = _indexByDir.putIfAbsent(
    dir.path,
    () => <String, Map<String, String>>{},
  );
  for (final MapEntry<String, Map<String, String>> entry in diskIndex.entries) {
    memoryIndex.putIfAbsent(entry.key, () => entry.value);
  }
  _hydratedDirs.add(dir.path);
}

/// Persists attachment bytes to disk asynchronously without duplicating `${id}.bin` and `${contentHash}.bin` (`L181.D`).
Future<void> persistAttachmentToDiskOrDb({
  required String id,
  required String contentHash,
  required String filename,
  required String mimeType,
  required Uint8List bytes,
}) =>
    persistAttachmentToDiskOrDbAsync(
      id: id,
      contentHash: contentHash,
      filename: filename,
      mimeType: mimeType,
      bytes: bytes,
    );

/// Asynchronously commits attachment bytes and index metadata with atomic temp-file cleanup (`L181.D`).
Future<void> persistAttachmentToDiskOrDbAsync({
  required String id,
  required String contentHash,
  required String filename,
  required String mimeType,
  required Uint8List bytes,
  @visibleForTesting Directory? overrideMediaDir,
  @visibleForTesting
  Future<void> Function(File tempFile, Uint8List bytes)? writeBytesOverride,
  @visibleForTesting
  Future<void> Function(File tempFile, String targetPath)? renameOverride,
}) {
  final String dirPath = overrideMediaDir?.path ?? _mediaDbDirectoryPath();
  final String primaryKey = contentHash.trim().isNotEmpty ? contentHash : id;
  final String blobKey = _canonicalBlobKey(id: id, contentHash: contentHash);
  final Map<String, Uint8List> dirBlobs = _blobsByDir.putIfAbsent(
    dirPath,
    () => <String, Uint8List>{},
  );
  dirBlobs[blobKey] = bytes;
  final Map<String, Map<String, String>> dirIndex = _indexByDir.putIfAbsent(
    dirPath,
    () => <String, Map<String, String>>{},
  );
  dirIndex[id] = <String, String>{
    _keyContentHash: contentHash.isNotEmpty ? contentHash : primaryKey,
    _keyFilename: filename,
    _keyMimeType: mimeType,
  };
  _inFlightPayloadsByKey[primaryKey] = bytes;
  if (id.isNotEmpty) {
    _inFlightPayloadsByKey[id] = bytes;
  }

  return _enqueueDirTask(dirPath, () async {
    File? tmpBlob;
    File? indexTmp;
    try {
      final Directory dir;
      if (overrideMediaDir != null) {
        if (!await overrideMediaDir.exists()) {
          await overrideMediaDir.create(recursive: true);
        }
        dir = overrideMediaDir;
      } else {
        dir = await _ensurePersistentSubdirectoryAsync(
          _mediaDbSubdir,
          _legacyMediaDbTempName,
        );
      }
      await _ensureIndexHydratedAsync(dir);
      final File blobFile = File('${dir.path}/$blobKey$_binExtension');
      if (!await blobFile.exists()) {
        final int seq = ++_tmpFileCounter;
        tmpBlob = File('${dir.path}/$blobKey.$seq$_tempSuffix');
        if (writeBytesOverride != null) {
          await writeBytesOverride(tmpBlob, bytes);
        } else {
          await tmpBlob.writeAsBytes(bytes, flush: true);
        }
        if (renameOverride != null) {
          await renameOverride(tmpBlob, blobFile.path);
        } else {
          await tmpBlob.rename(blobFile.path);
        }
        tmpBlob = null;
      }
      final Map<String, Map<String, String>> currentIndex =
          _indexByDir[dir.path] ?? <String, Map<String, String>>{};
      final int idxSeq = ++_tmpFileCounter;
      indexTmp = File('${dir.path}/index.$idxSeq$_tempSuffix');
      await indexTmp.writeAsString(jsonEncode(currentIndex), flush: true);
      if (renameOverride != null) {
        await renameOverride(indexTmp, '${dir.path}/$_indexFileName');
      } else {
        await indexTmp.rename('${dir.path}/$_indexFileName');
      }
      indexTmp = null;
    } on Object catch (e, st) {
      await _tryDeleteTempFileBestEffort(tmpBlob);
      await _tryDeleteTempFileBestEffort(indexTmp);
      debugPrint(
        '[AttachmentStoreIO] Failed to persist attachment to disk (id=$id): $e\n$st',
      );
      developer.log(
        'Failed to persist attachment to disk',
        error: e,
        stackTrace: st,
      );
    } finally {
      _inFlightPayloadsByKey.remove(primaryKey);
      _inFlightPayloadsByKey.remove(id);
    }
  });
}

/// Awaits all in-flight asynchronous attachment persistence tasks (`L181.D`).
Future<void> flushAttachmentStoreIo() async {
  final List<Future<void>> pending = _ioChainsByDir.values.toList();
  for (final Future<void> task in pending) {
    await task;
  }
}

/// Clears in-memory attachment caches so tests can verify cold asynchronous disk reloads (`L181.D`).
@visibleForTesting
void clearAttachmentIoMemoryCacheForTesting() {
  _blobsByDir.clear();
  _indexByDir.clear();
  _inFlightPayloadsByKey.clear();
  _hydratedDirs.clear();
}

/// Non-blocking cache lookup for UI callers; schedules background hydration on cold miss (`L181.D`).
Uint8List? loadAttachmentFromDiskOrDb({
  required String id,
  required String contentHash,
}) {
  final Uint8List? inFlight =
      (contentHash.isNotEmpty ? _inFlightPayloadsByKey[contentHash] : null) ??
          _inFlightPayloadsByKey[id];
  if (inFlight != null && inFlight.isNotEmpty) {
    return inFlight;
  }
  final String dirPath = _mediaDbDirectoryPath();
  final Map<String, Uint8List>? dirBlobs = _blobsByDir[dirPath];
  if (dirBlobs != null) {
    final String primaryKey =
        _canonicalBlobKey(id: id, contentHash: contentHash);
    final Uint8List? byPrimary = dirBlobs[primaryKey];
    if (byPrimary != null && byPrimary.isNotEmpty) {
      return byPrimary;
    }
    final String? mappedHash = _indexByDir[dirPath]?[id]?[_keyContentHash];
    if (mappedHash != null && mappedHash.isNotEmpty) {
      final Uint8List? byMapped = dirBlobs[_sanitizeKey(mappedHash)];
      if (byMapped != null && byMapped.isNotEmpty) {
        return byMapped;
      }
    }
    final Uint8List? byLegacyId = dirBlobs[_sanitizeKey(id)];
    if (byLegacyId != null && byLegacyId.isNotEmpty) {
      return byLegacyId;
    }
  }
  unawaited(loadAttachmentFromDiskOrDbAsync(id: id, contentHash: contentHash));
  return null;
}

/// Asynchronously loads persisted attachment bytes from disk without blocking the UI isolate (`L181.D`).
Future<Uint8List?> loadAttachmentFromDiskOrDbAsync({
  required String id,
  required String contentHash,
}) async {
  final String dirPath = _mediaDbDirectoryPath();
  await (_ioChainsByDir[dirPath] ?? Future<void>.value());
  try {
    final Directory dir = Directory(dirPath);
    if (!await dir.exists()) {
      return null;
    }
    await _ensureIndexHydratedAsync(dir);
    String resolvedHash = contentHash.trim();
    if (resolvedHash.isEmpty) {
      resolvedHash = _indexByDir[dirPath]?[id]?[_keyContentHash] ?? '';
    }
    final List<String> candidateKeys = <String>[
      if (resolvedHash.isNotEmpty) _sanitizeKey(resolvedHash),
      _sanitizeKey(id),
    ];
    for (final String key in candidateKeys) {
      final File candidateFile = File('${dir.path}/$key$_binExtension');
      if (await candidateFile.exists()) {
        final Uint8List bytes = await candidateFile.readAsBytes();
        if (bytes.isNotEmpty) {
          _blobsByDir.putIfAbsent(
            dirPath,
            () => <String, Uint8List>{},
          )[key] = bytes;
          return bytes;
        }
      }
    }
  } on Object catch (e, st) {
    debugPrint(
      '[AttachmentStoreIO] Failed to load attachment from disk (id=$id, hash=$contentHash): $e\n$st',
    );
    developer.log(
      'Failed to load attachment from disk',
      error: e,
      stackTrace: st,
    );
  }
  return null;
}

/// Non-blocking existence check against the coherent write-through cache (`L181.D`).
bool hasAttachmentOnDiskOrDb(String idOrHash) {
  if (_inFlightPayloadsByKey.containsKey(idOrHash)) {
    return true;
  }
  final String dirPath = _mediaDbDirectoryPath();
  final String cleanKey = _sanitizeKey(idOrHash);
  final Map<String, Uint8List>? dirBlobs = _blobsByDir[dirPath];
  if (dirBlobs != null && dirBlobs.containsKey(cleanKey)) {
    return true;
  }
  final Map<String, Map<String, String>>? dirIndex = _indexByDir[dirPath];
  if (dirIndex != null) {
    if (dirIndex.containsKey(idOrHash)) {
      return true;
    }
    for (final Map<String, String> meta in dirIndex.values) {
      if (meta[_keyContentHash] == idOrHash) {
        return true;
      }
    }
  }
  return false;
}

/// Asynchronously checks whether an attachment exists on disk by ID or SHA-256 content hash (`L181.D`).
Future<bool> hasAttachmentOnDiskOrDbAsync(String idOrHash) async {
  final String dirPath = _mediaDbDirectoryPath();
  await (_ioChainsByDir[dirPath] ?? Future<void>.value());
  try {
    final Directory dir = Directory(dirPath);
    if (!await dir.exists()) {
      return false;
    }
    final File directFile =
        File('${dir.path}/${_sanitizeKey(idOrHash)}$_binExtension');
    if (await directFile.exists()) {
      return true;
    }
    await _ensureIndexHydratedAsync(dir);
    final String? mappedHash =
        _indexByDir[dirPath]?[idOrHash]?[_keyContentHash];
    if (mappedHash != null && mappedHash.isNotEmpty) {
      return await File(
        '${dir.path}/${_sanitizeKey(mappedHash)}$_binExtension',
      ).exists();
    }
  } on Object catch (e, st) {
    debugPrint(
      '[AttachmentStoreIO] Failed to check attachment on disk ($idOrHash): $e\n$st',
    );
    developer.log(
      'Failed to check attachment on disk',
      error: e,
      stackTrace: st,
    );
  }
  return false;
}

Future<String> exportAttachmentFile({
  required String filename,
  required String mimeType,
  required Uint8List bytes,
}) async {
  File? tmpFile;
  try {
    final Directory downloadsDir = await _ensurePersistentSubdirectoryAsync(
      _downloadsSubdir,
      _legacyDownloadsTempName,
    );
    final String safeName = _sanitizeKey(filename);
    final File outFile = File('${downloadsDir.path}/$safeName');
    final int seq = ++_tmpFileCounter;
    tmpFile = File('${outFile.path}.$seq$_tempSuffix');
    await tmpFile.writeAsBytes(bytes, flush: true);
    await tmpFile.rename(outFile.path);
    tmpFile = null;
    return outFile.path;
  } on Object catch (e, st) {
    await _tryDeleteTempFileBestEffort(tmpFile);
    debugPrint(
      '[AttachmentStoreIO] Failed to export attachment file ($filename): $e\n$st',
    );
    developer.log('Failed to export attachment file', error: e, stackTrace: st);
    return filename;
  }
}
