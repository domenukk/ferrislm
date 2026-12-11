import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/foundation.dart';

import '../../features/composer/models/attachment_item.dart';
import '../../rust/api/workspace/ssh_vault.dart' as frb_ssh_vault;
import '../../rust/frb_generated.dart' show isRealRustLibBridgeReady;
import '../services/attachment_store_service.dart';
import 'sha256_isolate_stub.dart' if (dart.library.io) 'sha256_isolate_io.dart'
    as sha_isolate;

/// Single Source of Truth (SSOT) content addressing and cryptographic hashing (FIPS 180-2 compliant)
/// unified on binary Rust/FFI (`frb_ssh_vault.computeSha256Hex`) with zero hex-JSON expansion and
/// off-main-isolate (`Isolate.run`) execution for large media payloads.
class ContentAddressing {
  /// Hook for test suites or perturbation injection.
  static String Function(List<int> bytes)? debugOverrideComputeSha256Hex;

  /// Converts a byte collection to lowercase hexadecimal representation.
  static String bytesToHex(List<int> bytes) {
    final StringBuffer buffer = StringBuffer();
    for (final int b in bytes) {
      buffer.write(b.toRadixString(16).padLeft(2, '0'));
    }
    return buffer.toString();
  }

  /// Converts a hexadecimal string to raw 8-bit bytes.
  static Uint8List hexToBytes(String hex) {
    final int len = hex.length ~/ 2;
    final Uint8List out = Uint8List(len);
    for (int i = 0; i < len; i++) {
      out[i] = int.parse(hex.substring(i * 2, i * 2 + 2), radix: 16);
    }
    return out;
  }

  /// Computes the 64-character lowercase hexadecimal SHA-256 digest of [bytes]
  /// directly over raw binary bytes without intermediate hex/JSON string encoding.
  static String computeSha256Hex(List<int> bytes) {
    final String Function(List<int>)? override = debugOverrideComputeSha256Hex;
    if (override != null) {
      return override(bytes);
    }
    if (isRealRustLibBridgeReady) {
      try {
        return frb_ssh_vault.computeSha256Hex(bytes: bytes);
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[ContentAddressing] Rust binary SHA-256 FFI fallback: $err\n$stackTrace',
        );
      }
    }
    return computePureDartSha256Hex(bytes);
  }

  /// Computes the 64-character lowercase hexadecimal SHA-256 digest off the UI isolate (`Isolate.run` on native IO).
  static Future<String> computeSha256HexAsync(Uint8List bytes) {
    final String Function(List<int>)? override = debugOverrideComputeSha256Hex;
    if (override != null) {
      return Future<String>.value(override(bytes));
    }
    return sha_isolate.runOffMainIsolateSha256(bytes, computePureDartSha256Hex);
  }

  /// Computes the raw 32-byte SHA-256 digest of [bytes].
  static Uint8List computeSha256Bytes(List<int> bytes) {
    return hexToBytes(computeSha256Hex(bytes));
  }

  /// Computes SHA-256 hex digest for [input] string using UTF-8 encoding.
  static String computeSha256String(String input) {
    return computeSha256Hex(utf8.encode(input));
  }
}

const List<int> _kSha256RoundConstants = <int>[
  0x428a2f98,
  0x71374491,
  0xb5c0fbcf,
  0xe9b5dba5,
  0x3956c25b,
  0x59f111f1,
  0x923f82a4,
  0xab1c5ed5,
  0xd807aa98,
  0x12835b01,
  0x243185be,
  0x550c7dc3,
  0x72be5d74,
  0x80deb1fe,
  0x9bdc06a7,
  0xc19bf174,
  0xe49b69c1,
  0xefbe4786,
  0x0fc19dc6,
  0x240ca1cc,
  0x2de92c6f,
  0x4a7484aa,
  0x5cb0a9dc,
  0x76f988da,
  0x983e5152,
  0xa831c66d,
  0xb00327c8,
  0xbf597fc7,
  0xc6e00bf3,
  0xd5a79147,
  0x06ca6351,
  0x14292967,
  0x27b70a85,
  0x2e1b2138,
  0x4d2c6dfc,
  0x53380d13,
  0x650a7354,
  0x766a0abb,
  0x81c2c92e,
  0x92722c85,
  0xa2bfe8a1,
  0xa81a664b,
  0xc24b8b70,
  0xc76c51a3,
  0xd192e819,
  0xd6990624,
  0xf40e3585,
  0x106aa070,
  0x19a4c116,
  0x1e376c08,
  0x2748774c,
  0x34b0bcb5,
  0x391c0cb3,
  0x4ed8aa4a,
  0x5b9cca4f,
  0x682e6ff3,
  0x748f82ee,
  0x78a5636f,
  0x84c87814,
  0x8cc70208,
  0x90befffa,
  0xa4506ceb,
  0xbef9a3f7,
  0xc67178f2,
];

/// Top-level FIPS 180-2 compliant streaming 64-byte-block SHA-256 function safe to pass into [Isolate.run].
///
/// Streams [bytes] directly in 64-byte blocks with an `O(1)` 128-byte tail buffer so hashing
/// a 100 MB media file never allocates a second 100 MB padded copy.
String computePureDartSha256Hex(List<int> bytes) {
  int h0 = 0x6a09e667;
  int h1 = 0xbb67ae85;
  int h2 = 0x3c6ef372;
  int h3 = 0xa54ff53a;
  int h4 = 0x510e527f;
  int h5 = 0x9b05688c;
  int h6 = 0x1f83d9ab;
  int h7 = 0x5be0cd19;

  int rotr(int x, int n) => ((x >>> n) | (x << (32 - n))) & 0xFFFFFFFF;
  final Uint32List w = Uint32List(64);

  void compressBlock(List<int> buf, int offset) {
    for (int t = 0; t < 16; t++) {
      final int off = offset + t * 4;
      w[t] = ((buf[off] & 0xFF) << 24) |
          ((buf[off + 1] & 0xFF) << 16) |
          ((buf[off + 2] & 0xFF) << 8) |
          (buf[off + 3] & 0xFF);
    }
    for (int t = 16; t < 64; t++) {
      final int s0 =
          rotr(w[t - 15], 7) ^ rotr(w[t - 15], 18) ^ (w[t - 15] >>> 3);
      final int s1 =
          rotr(w[t - 2], 17) ^ rotr(w[t - 2], 19) ^ (w[t - 2] >>> 10);
      w[t] = (w[t - 16] + s0 + w[t - 7] + s1) & 0xFFFFFFFF;
    }

    int a = h0;
    int b = h1;
    int c = h2;
    int d = h3;
    int e = h4;
    int f = h5;
    int g = h6;
    int h = h7;

    for (int t = 0; t < 64; t++) {
      final int s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      final int ch = g ^ (e & (f ^ g));
      final int t1 =
          (h + s1 + ch + _kSha256RoundConstants[t] + w[t]) & 0xFFFFFFFF;
      final int s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      final int maj = (a & b) ^ (c & (a ^ b));
      final int t2 = (s0 + maj) & 0xFFFFFFFF;

      h = g;
      g = f;
      f = e;
      e = (d + t1) & 0xFFFFFFFF;
      d = c;
      c = b;
      b = a;
      a = (t1 + t2) & 0xFFFFFFFF;
    }

    h0 = (h0 + a) & 0xFFFFFFFF;
    h1 = (h1 + b) & 0xFFFFFFFF;
    h2 = (h2 + c) & 0xFFFFFFFF;
    h3 = (h3 + d) & 0xFFFFFFFF;
    h4 = (h4 + e) & 0xFFFFFFFF;
    h5 = (h5 + f) & 0xFFFFFFFF;
    h6 = (h6 + g) & 0xFFFFFFFF;
    h7 = (h7 + h) & 0xFFFFFFFF;
  }

  final int len = bytes.length;
  final int fullLen = len & ~63;
  for (int chunk = 0; chunk < fullLen; chunk += 64) {
    compressBlock(bytes, chunk);
  }

  final int rem = len - fullLen;
  final int tailLen = rem < 56 ? 64 : 128;
  final Uint8List tail = Uint8List(tailLen);
  for (int i = 0; i < rem; i++) {
    tail[i] = bytes[fullLen + i] & 0xFF;
  }
  tail[rem] = 0x80;
  final int bitLen = len * 8;
  for (int i = 0; i < 8; i++) {
    tail[tailLen - 1 - i] = (bitLen >>> (i * 8)) & 0xFF;
  }
  for (int chunk = 0; chunk < tailLen; chunk += 64) {
    compressBlock(tail, chunk);
  }

  String toHex32(int val) => val.toRadixString(16).padLeft(8, '0');
  return '${toHex32(h0)}${toHex32(h1)}${toHex32(h2)}${toHex32(h3)}${toHex32(h4)}${toHex32(h5)}${toHex32(h6)}${toHex32(h7)}';
}

/// Utility for platform file ingestion, persistent disk/DB media storage, and MIME detection.
class FileIngestionHelper {
  /// Computes the 64-character lowercase hex SHA-256 digest via [ContentAddressing].
  static String computeSha256Hex(List<int> bytes) =>
      ContentAddressing.computeSha256Hex(bytes);

  /// Computes the 64-character lowercase hex SHA-256 digest off the UI isolate.
  static Future<String> computeSha256HexAsync(Uint8List bytes) =>
      ContentAddressing.computeSha256HexAsync(bytes);

  /// Computes the raw 32-byte SHA-256 digest via [ContentAddressing].
  static Uint8List computeSha256Bytes(List<int> bytes) =>
      ContentAddressing.computeSha256Bytes(bytes);

  /// Computes the SHA-256 hex digest for a string via [ContentAddressing].
  static String computeSha256String(String input) =>
      ContentAddressing.computeSha256String(input);

  /// Detects standard MIME types from filename extension.
  static String detectMimeType(String filename) {
    final String lower = filename.toLowerCase();
    if (lower.endsWith('.md')) return 'text/markdown';
    if (lower.endsWith('.txt')) return 'text/plain';
    if (lower.endsWith('.html') || lower.endsWith('.htm')) return 'text/html';
    if (lower.endsWith('.json')) return 'application/json';
    if (lower.endsWith('.csv')) return 'text/csv';
    if (lower.endsWith('.pdf')) return 'application/pdf';
    if (lower.endsWith('.png')) return 'image/png';
    if (lower.endsWith('.jpg') || lower.endsWith('.jpeg')) return 'image/jpeg';
    if (lower.endsWith('.webp')) return 'image/webp';
    if (lower.endsWith('.gif')) return 'image/gif';
    if (lower.endsWith('.svg')) return 'image/svg+xml';
    if (lower.endsWith('.mp4') || lower.endsWith('.m4v')) return 'video/mp4';
    if (lower.endsWith('.mov')) return 'video/quicktime';
    if (lower.endsWith('.mkv')) return 'video/x-matroska';
    if (lower.endsWith('.avi')) return 'video/x-msvideo';
    if (lower.endsWith('.webm')) return 'video/webm';
    if (lower.endsWith('.wav')) return 'audio/wav';
    if (lower.endsWith('.mp3')) return 'audio/mpeg';
    if (lower.endsWith('.m4a')) return 'audio/mp4';
    if (lower.endsWith('.ogg')) return 'audio/ogg';
    if (lower.endsWith('.py')) return 'text/x-python';
    if (lower.endsWith('.rs')) return 'text/x-rust';
    if (lower.endsWith('.js')) return 'application/javascript';
    if (lower.endsWith('.ts')) return 'application/typescript';
    return 'application/octet-stream';
  }

  /// Creates a content-addressed [AttachmentItem] off the UI isolate and persists it asynchronously.
  static Future<AttachmentItem> createFromBytesAsync({
    required String filename,
    required Uint8List bytes,
    String? mimeTypeOverride,
  }) async {
    final String hash = await ContentAddressing.computeSha256HexAsync(bytes);
    final String mime = mimeTypeOverride ?? detectMimeType(filename);
    final String id = 'att_${hash.substring(0, 16)}';

    if (sha_isolate.isRunningInFakeAsyncZone()) {
      AttachmentStoreService.instance.storeBytes(
        id: id,
        contentHash: hash,
        filename: filename,
        mimeType: mime,
        bytes: bytes,
      );
    } else {
      await AttachmentStoreService.instance.storeBytesAsync(
        id: id,
        contentHash: hash,
        filename: filename,
        mimeType: mime,
        bytes: bytes,
      );
    }

    return AttachmentItem(
      id: id,
      name: filename,
      mimeType: mime,
      sizeBytes: bytes.length,
      contentHash: hash,
    );
  }

  /// Creates a content-addressed [AttachmentItem] from text content off the UI isolate.
  static Future<AttachmentItem> createFromTextAsync({
    required String filename,
    required String textContent,
    String? mimeTypeOverride,
  }) {
    final Uint8List bytes = Uint8List.fromList(utf8.encode(textContent));
    return createFromBytesAsync(
      filename: filename,
      bytes: bytes,
      mimeTypeOverride: mimeTypeOverride,
    );
  }

  /// Sniffs magic header bytes for common raster image formats (`PNG`, `JPEG`, `GIF`, `WebP`, `BMP`).
  static ({String mimeType, String extension})? sniffImageFormat(
    Uint8List bytes,
  ) {
    if (bytes.length >= 8 &&
        bytes[0] == 0x89 &&
        bytes[1] == 0x50 &&
        bytes[2] == 0x4E &&
        bytes[3] == 0x47 &&
        bytes[4] == 0x0D &&
        bytes[5] == 0x0A &&
        bytes[6] == 0x1A &&
        bytes[7] == 0x0A) {
      return (mimeType: 'image/png', extension: 'png');
    }
    if (bytes.length >= 3 &&
        bytes[0] == 0xFF &&
        bytes[1] == 0xD8 &&
        bytes[2] == 0xFF) {
      return (mimeType: 'image/jpeg', extension: 'jpg');
    }
    if (bytes.length >= 6 &&
        bytes[0] == 0x47 &&
        bytes[1] == 0x49 &&
        bytes[2] == 0x46 &&
        bytes[3] == 0x38 &&
        (bytes[4] == 0x37 || bytes[4] == 0x39) &&
        bytes[5] == 0x61) {
      return (mimeType: 'image/gif', extension: 'gif');
    }
    if (bytes.length >= 12 &&
        bytes[0] == 0x52 &&
        bytes[1] == 0x49 &&
        bytes[2] == 0x46 &&
        bytes[3] == 0x46 &&
        bytes[8] == 0x57 &&
        bytes[9] == 0x45 &&
        bytes[10] == 0x42 &&
        bytes[11] == 0x50) {
      return (mimeType: 'image/webp', extension: 'webp');
    }
    if (bytes.length >= 2 && bytes[0] == 0x42 && bytes[1] == 0x4D) {
      return (mimeType: 'image/bmp', extension: 'bmp');
    }
    return null;
  }

  static String _replaceOrAppendExtension(String filename, String ext) {
    final int dotIdx = filename.lastIndexOf('.');
    final int slashIdx = filename.replaceAll('\\', '/').lastIndexOf('/');
    final String base =
        (dotIdx > slashIdx + 1) ? filename.substring(0, dotIdx) : filename;
    return '$base.$ext';
  }

  /// Creates and persists an image attachment off the UI isolate from real image bytes,
  /// aligning filename extension and MIME type with magic header bytes when recognizable.
  static Future<AttachmentItem> createImageAttachmentAsync({
    required String filename,
    required Uint8List pngBytes,
  }) {
    if (pngBytes.isEmpty) {
      throw EmptyAttachmentPayloadException(filename);
    }
    final ({String mimeType, String extension})? sniffed =
        sniffImageFormat(pngBytes);
    if (sniffed != null) {
      return createFromBytesAsync(
        filename: _replaceOrAppendExtension(filename, sniffed.extension),
        bytes: pngBytes,
        mimeTypeOverride: sniffed.mimeType,
      );
    }
    final String detected = detectMimeType(filename);
    final bool isKnownImage = detected.startsWith('image/');
    final String effectiveName = isKnownImage ? filename : '$filename.png';
    final String effectiveMime = isKnownImage ? detected : 'image/png';
    return createFromBytesAsync(
      filename: effectiveName,
      bytes: pngBytes,
      mimeTypeOverride: effectiveMime,
    );
  }

  /// Creates and persists a video clip attachment off the UI isolate from real [videoBytes].
  static Future<AttachmentItem> createVideoAttachmentAsync({
    required String filename,
    required Uint8List videoBytes,
  }) {
    if (videoBytes.isEmpty) {
      throw EmptyAttachmentPayloadException(filename);
    }
    final String detected = detectMimeType(filename);
    final bool isKnownVideo = detected.startsWith('video/');
    final String effectiveName = isKnownVideo ? filename : '$filename.mp4';
    final String effectiveMime = isKnownVideo ? detected : 'video/mp4';
    return createFromBytesAsync(
      filename: effectiveName,
      bytes: videoBytes,
      mimeTypeOverride: effectiveMime,
    );
  }

  /// Creates and persists a voice / audio clip attachment off the UI isolate from real [audioBytes].
  static Future<AttachmentItem> createAudioAttachmentAsync({
    required String filename,
    required Uint8List audioBytes,
  }) {
    if (audioBytes.isEmpty) {
      throw EmptyAttachmentPayloadException(filename);
    }
    final String detected = detectMimeType(filename);
    final bool isKnownAudio = detected.startsWith('audio/');
    final String effectiveName = isKnownAudio ? filename : '$filename.wav';
    final String effectiveMime = isKnownAudio ? detected : 'audio/wav';
    return createFromBytesAsync(
      filename: effectiveName,
      bytes: audioBytes,
      mimeTypeOverride: effectiveMime,
    );
  }

  /// Creates a content-addressed [AttachmentItem] from byte payload and persists it in [AttachmentStoreService].
  static AttachmentItem createFromBytes({
    required String filename,
    required Uint8List bytes,
    String? mimeTypeOverride,
  }) {
    final String hash = ContentAddressing.computeSha256Hex(bytes);
    final String mime = mimeTypeOverride ?? detectMimeType(filename);
    final String id = 'att_${hash.substring(0, 16)}';

    AttachmentStoreService.instance.storeBytes(
      id: id,
      contentHash: hash,
      filename: filename,
      mimeType: mime,
      bytes: bytes,
    );

    return AttachmentItem(
      id: id,
      name: filename,
      mimeType: mime,
      sizeBytes: bytes.length,
      contentHash: hash,
    );
  }

  /// Creates a content-addressed [AttachmentItem] from text content.
  static AttachmentItem createFromText({
    required String filename,
    required String textContent,
    String? mimeTypeOverride,
  }) {
    final Uint8List bytes = Uint8List.fromList(utf8.encode(textContent));
    return createFromBytes(
      filename: filename,
      bytes: bytes,
      mimeTypeOverride: mimeTypeOverride,
    );
  }

  /// Creates and persists an image attachment from real [pngBytes].
  static AttachmentItem createImageAttachment({
    required String filename,
    required Uint8List pngBytes,
  }) {
    if (pngBytes.isEmpty) {
      throw EmptyAttachmentPayloadException(filename);
    }
    final String detected = detectMimeType(filename);
    final bool isKnownImage = detected.startsWith('image/');
    final String effectiveName = isKnownImage ? filename : '$filename.png';
    final String effectiveMime = isKnownImage ? detected : 'image/png';
    return createFromBytes(
      filename: effectiveName,
      bytes: pngBytes,
      mimeTypeOverride: effectiveMime,
    );
  }

  /// Creates and persists a video clip attachment from real [videoBytes].
  static AttachmentItem createVideoAttachment({
    required String filename,
    required Uint8List videoBytes,
  }) {
    if (videoBytes.isEmpty) {
      throw EmptyAttachmentPayloadException(filename);
    }
    final String detected = detectMimeType(filename);
    final bool isKnownVideo = detected.startsWith('video/');
    final String effectiveName = isKnownVideo ? filename : '$filename.mp4';
    final String effectiveMime = isKnownVideo ? detected : 'video/mp4';
    return createFromBytes(
      filename: effectiveName,
      bytes: videoBytes,
      mimeTypeOverride: effectiveMime,
    );
  }

  /// Creates and persists a voice / audio clip attachment from real [audioBytes].
  static AttachmentItem createAudioAttachment({
    required String filename,
    required Uint8List audioBytes,
  }) {
    if (audioBytes.isEmpty) {
      throw EmptyAttachmentPayloadException(filename);
    }
    final String detected = detectMimeType(filename);
    final bool isKnownAudio = detected.startsWith('audio/');
    final String effectiveName = isKnownAudio ? filename : '$filename.wav';
    final String effectiveMime = isKnownAudio ? detected : 'audio/wav';
    return createFromBytes(
      filename: effectiveName,
      bytes: audioBytes,
      mimeTypeOverride: effectiveMime,
    );
  }
}

/// Raised when an attachment is requested without any byte payload.
class EmptyAttachmentPayloadException implements Exception {
  final String filename;

  const EmptyAttachmentPayloadException(this.filename);

  @override
  String toString() =>
      'EmptyAttachmentPayloadException: "$filename" has no byte payload to attach.';
}
