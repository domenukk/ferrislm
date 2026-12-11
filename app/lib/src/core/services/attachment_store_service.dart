import 'dart:async' show unawaited;
import 'dart:collection' show LinkedHashMap;
import 'dart:convert';

import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../features/composer/models/attachment_item.dart';
import '../../rust/api/mirror/models.dart' show AttachmentRef;
import 'attachment_store_stub.dart'
    if (dart.library.io) 'attachment_store_io.dart'
    if (dart.library.js_interop) 'attachment_store_web.dart';

/// Exception thrown when an attachment's payload bytes are missing from memory and disk/DB (`L80.H.4`).
class MissingAttachmentException implements Exception {
  final String attachmentId;
  final String contentHash;

  const MissingAttachmentException({
    required this.attachmentId,
    required this.contentHash,
  });

  @override
  String toString() =>
      'MissingAttachmentException(id: $attachmentId, contentHash: $contentHash)';
}

/// Persistent disk/DB media store for trajectory attachments (images, audio clips, documents)
/// backed by a deduplicated, bounded in-RAM LRU cache keyed once by content hash.
class AttachmentStoreService {
  AttachmentStoreService._();

  static final AttachmentStoreService instance = AttachmentStoreService._();

  static const int maxLruCachedEntries = 32;
  static const int maxLruCachedBytes = 32 * 1024 * 1024;

  final Map<String, String> _hashById = <String, String>{};
  final Map<String, ({String name, String mimeType})> _metadataByKey =
      <String, ({String name, String mimeType})>{};
  final LinkedHashMap<String, Uint8List> _lruBytesByHash =
      LinkedHashMap<String, Uint8List>();
  int _currentLruBytes = 0;

  final List<String> _downloadedAttachmentIds = <String>[];
  final List<String> _sharedAttachmentIds = <String>[];

  /// Records of attachments re-downloaded during this session.
  List<String> get downloadedAttachmentIds =>
      List<String>.unmodifiable(_downloadedAttachmentIds);

  /// Records of attachments shared during this session.
  List<String> get sharedAttachmentIds =>
      List<String>.unmodifiable(_sharedAttachmentIds);

  String _canonicalCacheKey(String id, String contentHash) =>
      contentHash.isNotEmpty ? contentHash : id;

  void _insertIntoLru(String cacheKey, Uint8List bytes) {
    final Uint8List? existing = _lruBytesByHash.remove(cacheKey);
    if (existing != null) {
      _currentLruBytes -= existing.length;
    }
    _lruBytesByHash[cacheKey] = bytes;
    _currentLruBytes += bytes.length;

    while (_lruBytesByHash.length > maxLruCachedEntries ||
        (_currentLruBytes > maxLruCachedBytes && _lruBytesByHash.length > 1)) {
      final String oldestKey = _lruBytesByHash.keys.first;
      final Uint8List? evicted = _lruBytesByHash.remove(oldestKey);
      if (evicted != null) {
        _currentLruBytes -= evicted.length;
      }
    }
  }

  Uint8List? _touchLru(String cacheKey) {
    final Uint8List? hit = _lruBytesByHash.remove(cacheKey);
    if (hit != null) {
      _lruBytesByHash[cacheKey] = hit;
    }
    return hit;
  }

  /// Persists attachment payload bytes in the bounded deduplicated LRU cache and schedules atomic disk/DB persistence.
  void storeBytes({
    required String id,
    required String contentHash,
    required String filename,
    required String mimeType,
    required Uint8List bytes,
  }) {
    final String cacheKey = _canonicalCacheKey(id, contentHash);
    if (id.isNotEmpty) {
      _hashById[id] = cacheKey;
      _metadataByKey[id] = (name: filename, mimeType: mimeType);
    }
    _metadataByKey[cacheKey] = (name: filename, mimeType: mimeType);
    _insertIntoLru(cacheKey, bytes);
    unawaited(
      persistAttachmentToDiskOrDbAsync(
        id: id,
        contentHash: contentHash,
        filename: filename,
        mimeType: mimeType,
        bytes: bytes,
      ),
    );
  }

  /// Persists attachment payload bytes asynchronously and awaits atomic disk/DB commit.
  Future<void> storeBytesAsync({
    required String id,
    required String contentHash,
    required String filename,
    required String mimeType,
    required Uint8List bytes,
  }) async {
    final String cacheKey = _canonicalCacheKey(id, contentHash);
    if (id.isNotEmpty) {
      _hashById[id] = cacheKey;
      _metadataByKey[id] = (name: filename, mimeType: mimeType);
    }
    _metadataByKey[cacheKey] = (name: filename, mimeType: mimeType);
    _insertIntoLru(cacheKey, bytes);
    await persistAttachmentToDiskOrDbAsync(
      id: id,
      contentHash: contentHash,
      filename: filename,
      mimeType: mimeType,
      bytes: bytes,
    );
  }

  /// Awaits completion of all queued asynchronous attachment persistence operations (`L181.D`).
  Future<void> flushPersistence() => flushAttachmentStoreIo();

  /// Asynchronously resolves stored bytes from memory or disk without blocking the UI isolate (`L181.D`).
  Future<Uint8List?> tryGetBytesForAsync(AttachmentItem item) async {
    final Uint8List? immediate = tryGetBytesFor(item);
    if (immediate != null) {
      return immediate;
    }
    final Uint8List? fromDisk = await loadAttachmentFromDiskOrDbAsync(
      id: item.id,
      contentHash: item.contentHash,
    );
    if (fromDisk != null) {
      final String cacheKey = _canonicalCacheKey(item.id, item.contentHash);
      if (item.id.isNotEmpty) {
        _hashById[item.id] = cacheKey;
      }
      _insertIntoLru(cacheKey, fromDisk);
    }
    return fromDisk;
  }

  /// Resolves stored bytes for a wire [AttachmentRef] (`hash` / `mimeType` / `name`).
  Uint8List? tryGetBytesForRef(AttachmentRef ref) {
    return tryGetBytesFor(
      AttachmentItem(
        id: 'att_${ref.hash.length >= 16 ? ref.hash.substring(0, 16) : ref.hash}',
        name: ref.name,
        mimeType: ref.mimeType,
        sizeBytes: ref.sizeBytes.toInt(),
        contentHash: ref.hash,
      ),
    );
  }

  /// Looks up stored bytes for an [AttachmentItem] from the deduplicated LRU cache or disk/DB.
  Uint8List? tryGetBytesFor(AttachmentItem item) {
    final String resolvedKey = item.contentHash.isNotEmpty
        ? item.contentHash
        : (_hashById[item.id] ?? item.id);
    final Uint8List? hit = _touchLru(resolvedKey);
    if (hit != null) {
      if (item.id.isNotEmpty) {
        _hashById[item.id] = resolvedKey;
      }
      return hit;
    }

    final String? mappedKey = _hashById[item.id];
    if (mappedKey != null && mappedKey != resolvedKey) {
      final Uint8List? mappedHit = _touchLru(mappedKey);
      if (mappedHit != null) {
        return mappedHit;
      }
    }

    final Uint8List? fromDisk = loadAttachmentFromDiskOrDb(
      id: item.id,
      contentHash: item.contentHash,
    );
    if (fromDisk != null) {
      final String cacheKey = _canonicalCacheKey(item.id, item.contentHash);
      if (item.id.isNotEmpty) {
        _hashById[item.id] = cacheKey;
      }
      _insertIntoLru(cacheKey, fromDisk);
      return fromDisk;
    }

    return null;
  }

  /// Retrieves stored bytes for an [AttachmentItem], throwing [MissingAttachmentException] if absent.
  Uint8List getBytesFor(AttachmentItem item) {
    final Uint8List? bytes = tryGetBytesFor(item);
    if (bytes != null) {
      return bytes;
    }
    throw MissingAttachmentException(
      attachmentId: item.id,
      contentHash: item.contentHash,
    );
  }

  /// Checks whether the attachment payload is persisted in the LRU cache or disk/DB store.
  bool hasStoredPayload(String idOrHash) {
    if (_lruBytesByHash.containsKey(idOrHash)) {
      return true;
    }
    final String? mappedHash = _hashById[idOrHash];
    if (mappedHash != null && _lruBytesByHash.containsKey(mappedHash)) {
      return true;
    }
    return hasAttachmentOnDiskOrDb(idOrHash);
  }

  /// Triggers a platform file download / export to disk for an attachment in the trajectory.
  Future<String> downloadAttachment(
    BuildContext context,
    AttachmentItem item,
  ) async {
    final Uint8List bytes = getBytesFor(item);
    _downloadedAttachmentIds.add(item.id);
    final String savedLocation = await exportAttachmentFile(
      filename: item.name,
      mimeType: item.mimeType,
      bytes: bytes,
    );
    if (context.mounted) {
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(
          content: Text('Downloaded "${item.name}" ($savedLocation)'),
          duration: const Duration(seconds: 2),
        ),
      );
    }
    return savedLocation;
  }

  /// Shares the attachment from the trajectory.
  Future<void> shareAttachment(
    BuildContext context,
    AttachmentItem item,
  ) async {
    final Uint8List bytes = getBytesFor(item);
    _sharedAttachmentIds.add(item.id);
    final String hashPrefix = item.contentHash.length >= 12
        ? item.contentHash.substring(0, 12)
        : item.contentHash;
    final String dataUri =
        'data:${item.mimeType};base64,${base64Encode(bytes)}';
    await Clipboard.setData(
      ClipboardData(
        text:
            'ferrisLM Attachment: ${item.name} (SHA-256: $hashPrefix)\n$dataUri',
      ),
    );
    if (context.mounted) {
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(
          content: Text(
            'Shared "${item.name}" — shareable link & data URI copied to clipboard',
          ),
          duration: const Duration(seconds: 2),
        ),
      );
    }
  }

  /// Generates a minimal valid 1x1 RGBA PNG for testing attachment stores and preview pipelines.
  static Uint8List buildValidPreviewPng() => Uint8List.fromList(<int>[
        0x89,
        0x50,
        0x4e,
        0x47,
        0x0d,
        0x0a,
        0x1a,
        0x0a,
        0x00,
        0x00,
        0x00,
        0x0d,
        0x49,
        0x48,
        0x44,
        0x52,
        0x00,
        0x00,
        0x00,
        0x01,
        0x00,
        0x00,
        0x00,
        0x01,
        0x08,
        0x06,
        0x00,
        0x00,
        0x00,
        0x1f,
        0x15,
        0xc4,
        0x89,
        0x00,
        0x00,
        0x00,
        0x0a,
        0x49,
        0x44,
        0x41,
        0x54,
        0x78,
        0x9c,
        0x63,
        0x00,
        0x01,
        0x00,
        0x00,
        0x05,
        0x00,
        0x01,
        0x0d,
        0x0a,
        0x2d,
        0xb4,
        0x00,
        0x00,
        0x00,
        0x00,
        0x49,
        0x45,
        0x4e,
        0x44,
        0xae,
        0x42,
        0x60,
        0x82,
      ]);
}
