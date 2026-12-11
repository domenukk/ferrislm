import 'dart:convert';
import 'dart:developer' as developer;
import 'dart:js_interop';

import 'package:flutter/foundation.dart';
import 'package:web/web.dart' as web;

const String _kMediaIndexKey = 'ferrislm_media_index';
const String _kMediaKeyPrefix = 'ferrislm_media_';
const String _kCorruptKeySuffix = '.corrupt';
const String _kFieldContentHash = 'contentHash';
const String _kFieldFilename = 'filename';
const String _kFieldMimeType = 'mimeType';
const String _kDisplayNone = 'none';

String? _cachedRawIndex;
Map<String, Map<String, String>>? _cachedParsedIndex;

Map<String, Map<String, String>> _readSalvagedWebIndex() {
  final String? raw = web.window.localStorage.getItem(_kMediaIndexKey);
  if (raw == null || raw.isEmpty) {
    _cachedRawIndex = null;
    _cachedParsedIndex = null;
    return <String, Map<String, String>>{};
  }
  if (raw == _cachedRawIndex && _cachedParsedIndex != null) {
    return <String, Map<String, String>>{
      for (final MapEntry<String, Map<String, String>> entry
          in _cachedParsedIndex!.entries)
        entry.key: Map<String, String>.from(entry.value),
    };
  }
  final Map<String, Map<String, String>> salvaged =
      <String, Map<String, String>>{};
  try {
    final Object? decoded = jsonDecode(raw);
    if (decoded is Map<String, Object?>) {
      for (final MapEntry<String, Object?> entry in decoded.entries) {
        if (entry.value is Map) {
          final Map<Object?, Object?> meta =
              entry.value! as Map<Object?, Object?>;
          final Object? rawHash = meta[_kFieldContentHash];
          final String? hash = rawHash is String ? rawHash : null;
          if (hash != null && hash.isNotEmpty) {
            final Object? rawFilename = meta[_kFieldFilename];
            final Object? rawMime = meta[_kFieldMimeType];
            salvaged[entry.key] = <String, String>{
              _kFieldContentHash: hash,
              _kFieldFilename: rawFilename is String ? rawFilename : '',
              _kFieldMimeType: rawMime is String ? rawMime : '',
            };
          } else {
            debugPrint(
              '[AttachmentStoreWeb] Skipping corrupted index entry "${entry.key}": missing contentHash',
            );
          }
        } else {
          debugPrint(
            '[AttachmentStoreWeb] Skipping malformed index entry "${entry.key}": ${entry.value}',
          );
        }
      }
      _cachedRawIndex = raw;
      _cachedParsedIndex = salvaged;
      return <String, Map<String, String>>{
        for (final MapEntry<String, Map<String, String>> entry
            in salvaged.entries)
          entry.key: Map<String, String>.from(entry.value),
      };
    }
    debugPrint(
      '[AttachmentStoreWeb] Expected JSON object in $_kMediaIndexKey, got ${decoded.runtimeType}',
    );
  } catch (e, st) {
    debugPrint(
      '[AttachmentStoreWeb] Corrupted $_kMediaIndexKey in localStorage, quarantining and salvaging entries: $e\n$st',
    );
    web.window.localStorage.setItem(
      '$_kMediaIndexKey$_kCorruptKeySuffix',
      raw,
    );
    final RegExp entryPattern = RegExp(
      r'"([^"]+)"\s*:\s*\{\s*"contentHash"\s*:\s*"([^"]+)"',
    );
    for (final RegExpMatch match in entryPattern.allMatches(raw)) {
      salvaged[match.group(1)!] = <String, String>{
        _kFieldContentHash: match.group(2)!,
      };
    }
  }
  _cachedRawIndex = raw;
  _cachedParsedIndex = salvaged;
  return salvaged;
}

void _writeKeyWithQuotaEviction(String key, String value) {
  try {
    web.window.localStorage.setItem(key, value);
  } catch (e, st) {
    debugPrint(
      '[AttachmentStoreWeb] localStorage quota exceeded writing $key, evicting oldest entry: $e\n$st',
    );
    final Map<String, Map<String, String>> index = _readSalvagedWebIndex();
    if (index.isNotEmpty) {
      final String oldestId = index.keys.first;
      final String? oldestHash = index.remove(oldestId)?[_kFieldContentHash];
      web.window.localStorage.removeItem('$_kMediaKeyPrefix$oldestId');
      if (oldestHash != null && oldestHash.isNotEmpty) {
        web.window.localStorage.removeItem('$_kMediaKeyPrefix$oldestHash');
      }
      final String encoded = jsonEncode(index);
      web.window.localStorage.setItem(_kMediaIndexKey, encoded);
      _cachedRawIndex = encoded;
      _cachedParsedIndex = index;
    }
    web.window.localStorage.setItem(key, value);
  }
}

Future<void> persistAttachmentToDiskOrDb({
  required String id,
  required String contentHash,
  required String filename,
  required String mimeType,
  required Uint8List bytes,
}) async {
  try {
    final String b64 = base64Encode(bytes);
    final String primaryKey = contentHash.isNotEmpty
        ? '$_kMediaKeyPrefix$contentHash'
        : '$_kMediaKeyPrefix$id';
    _writeKeyWithQuotaEviction(primaryKey, b64);
    if (contentHash.isNotEmpty && id != contentHash) {
      web.window.localStorage.removeItem('$_kMediaKeyPrefix$id');
    }
    final Map<String, Map<String, String>> index = _readSalvagedWebIndex();
    index[id] = <String, String>{
      _kFieldContentHash: contentHash,
      _kFieldFilename: filename,
      _kFieldMimeType: mimeType,
    };
    final String encodedIndex = jsonEncode(index);
    _writeKeyWithQuotaEviction(_kMediaIndexKey, encodedIndex);
    _cachedRawIndex = encodedIndex;
    _cachedParsedIndex = index;
  } catch (e, st) {
    debugPrint(
      '[AttachmentStoreWeb] Failed to persist attachment in localStorage (id=$id): $e\n$st',
    );
    developer.log(
      'Failed to persist attachment in localStorage',
      error: e,
      stackTrace: st,
    );
  }
}

Uint8List? loadAttachmentFromDiskOrDb({
  required String id,
  required String contentHash,
}) {
  try {
    String resolvedHash = contentHash;
    if (resolvedHash.isEmpty) {
      final Map<String, Map<String, String>> index = _readSalvagedWebIndex();
      resolvedHash = index[id]?[_kFieldContentHash] ?? '';
    }
    if (resolvedHash.isNotEmpty) {
      final String hashKey = '$_kMediaKeyPrefix$resolvedHash';
      final String? hashB64 = web.window.localStorage.getItem(hashKey);
      if (hashB64 != null && hashB64.isNotEmpty) {
        try {
          return base64Decode(hashB64);
        } catch (hashErr, hashSt) {
          debugPrint(
            '[AttachmentStoreWeb] Corrupted base64 in $hashKey, quarantining and falling back to id: $hashErr\n$hashSt',
          );
          web.window.localStorage.setItem(
            '$hashKey$_kCorruptKeySuffix',
            hashB64,
          );
        }
      }
    }
    final String idKey = '$_kMediaKeyPrefix$id';
    final String? idB64 = web.window.localStorage.getItem(idKey);
    if (idB64 != null && idB64.isNotEmpty) {
      try {
        return base64Decode(idB64);
      } catch (idErr, idSt) {
        debugPrint(
          '[AttachmentStoreWeb] Corrupted base64 in $idKey, quarantining: $idErr\n$idSt',
        );
        web.window.localStorage.setItem('$idKey$_kCorruptKeySuffix', idB64);
      }
    }
  } catch (e, st) {
    debugPrint(
      '[AttachmentStoreWeb] Failed to decode attachment from localStorage (id=$id, hash=$contentHash): $e\n$st',
    );
    developer.log(
      'Failed to decode attachment from localStorage',
      error: e,
      stackTrace: st,
    );
  }
  return null;
}

bool hasAttachmentOnDiskOrDb(String idOrHash) {
  try {
    if (web.window.localStorage.getItem('$_kMediaKeyPrefix$idOrHash') != null) {
      return true;
    }
    final Map<String, Map<String, String>> index = _readSalvagedWebIndex();
    final String? mappedHash = index[idOrHash]?[_kFieldContentHash];
    if (mappedHash != null && mappedHash.isNotEmpty) {
      return web.window.localStorage.getItem('$_kMediaKeyPrefix$mappedHash') !=
          null;
    }
    return false;
  } catch (e, st) {
    debugPrint(
      '[AttachmentStoreWeb] Failed to query localStorage for attachment ($idOrHash): $e\n$st',
    );
    developer.log(
      'Failed to query localStorage for attachment',
      error: e,
      stackTrace: st,
    );
    return false;
  }
}

Future<String> exportAttachmentFile({
  required String filename,
  required String mimeType,
  required Uint8List bytes,
}) async {
  try {
    final JSArray<web.BlobPart> blobParts = <web.BlobPart>[bytes.toJS].toJS;
    final web.Blob blob = web.Blob(
      blobParts,
      web.BlobPropertyBag(type: mimeType),
    );
    final String url = web.URL.createObjectURL(blob);
    final web.HTMLAnchorElement anchor = web.HTMLAnchorElement()
      ..href = url
      ..download = filename
      ..style.display = _kDisplayNone;
    web.document.body?.appendChild(anchor);
    anchor.click();
    anchor.remove();
    web.URL.revokeObjectURL(url);
  } catch (e, st) {
    debugPrint(
      '[AttachmentStoreWeb] Failed to trigger browser attachment download ($filename): $e\n$st',
    );
    developer.log(
      'Failed to trigger browser attachment download',
      error: e,
      stackTrace: st,
    );
  }
  return 'browser download ($filename)';
}

Future<void> flushAttachmentStoreIo() async {}

Future<void> persistAttachmentToDiskOrDbAsync({
  required String id,
  required String contentHash,
  required String filename,
  required String mimeType,
  required Uint8List bytes,
}) =>
    persistAttachmentToDiskOrDb(
      id: id,
      contentHash: contentHash,
      filename: filename,
      mimeType: mimeType,
      bytes: bytes,
    );

void clearAttachmentIoMemoryCacheForTesting() {
  _cachedRawIndex = null;
  _cachedParsedIndex = null;
}

Future<Uint8List?> loadAttachmentFromDiskOrDbAsync({
  required String id,
  required String contentHash,
}) async =>
    loadAttachmentFromDiskOrDb(id: id, contentHash: contentHash);

Future<bool> hasAttachmentOnDiskOrDbAsync(String idOrHash) async =>
    hasAttachmentOnDiskOrDb(idOrHash);
