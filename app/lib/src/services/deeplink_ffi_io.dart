import 'dart:convert';
import 'dart:ffi' as ffi;
import 'dart:io';
import 'dart:typed_data' show BytesBuilder;

import 'package:flutter/foundation.dart';

import '../core/services/flm_native_library.dart';
import 'deeplink_security_policy.dart';

/// Maximum file size in bytes (2 MiB) read into memory when opening a source file via `flm://open`.
const int kMaxDeepLinkOpenFileBytes = 2 * 1024 * 1024;

const String _kFileUriPrefix = 'file://';
const String _kErrMissingWorkspaceRoot =
    'Cannot open deep-link file without an active configured workspace root';
const String _kErrWorkspaceRootInvalid =
    'Configured workspace root is not an accessible directory';
const String _kErrWorkspaceRootFilesystemRoot =
    'Configured workspace root must not be the filesystem root';
const String _kErrSensitivePathPrefix =
    'Refusing to open sensitive system or credential path: ';
const String _kErrNotRegularFile =
    'Target path is not a regular file (symlinks, directories, FIFOs, sockets, and device nodes are rejected)';
const String _kErrOutsideWorkspace =
    'Target file resolves outside the active workspace root';
const String _kErrExceedsPreviewLimitPrefix = 'File exceeds ';
const String _kErrExceedsPreviewLimitSuffix = '-byte preview limit';
const String _kLogStatSkippedPrefix =
    '[platformTryStatRegularFileBytes] stat skipped for ';

typedef _ParseDeeplinkNative = ffi.Size Function(
  ffi.Pointer<ffi.Uint8> uriPtr,
  ffi.Size uriLen,
);
typedef _ParseDeeplinkDart = int Function(
  ffi.Pointer<ffi.Uint8> uriPtr,
  int uriLen,
);

typedef _LastDeeplinkPtrNative = ffi.Pointer<ffi.Uint8> Function();
typedef _LastDeeplinkPtrDart = ffi.Pointer<ffi.Uint8> Function();

bool _deeplinkFfiLookupAttempted = false;
_ParseDeeplinkDart? _parseDeeplinkFn;
_LastDeeplinkPtrDart? _lastDeeplinkPtrFn;

void _ensureDeeplinkFfiLoaded() {
  if (_deeplinkFfiLookupAttempted) {
    return;
  }
  _deeplinkFfiLookupAttempted = true;

  try {
    final ffi.DynamicLibrary dylib = FlmNativeLibrary.instance.dynamicLibrary;
    _parseDeeplinkFn =
        dylib.lookupFunction<_ParseDeeplinkNative, _ParseDeeplinkDart>(
      NativeFfiConstants.symbolParseDeeplink,
    );
    _lastDeeplinkPtrFn =
        dylib.lookupFunction<_LastDeeplinkPtrNative, _LastDeeplinkPtrDart>(
      NativeFfiConstants.symbolLastDeeplinkPtr,
    );
  } catch (err, stackTrace) {
    debugPrint(
      '[DeepLinkService] Native deeplink symbol lookup failed: $err\n$stackTrace',
    );
  }
}

/// Parses and validates a deep-link URI via Rust FFI (`flm_ffi_parse_deeplink`).
///
/// Returns JSON string `{"ok": true, "deeplink": {...}}` or `{"ok": false, "error": "..."}`,
/// or `null` if native FFI is unavailable (`L84.I.3`, `D-04`).
String? platformParseDeeplinkFfi(String rawUri) {
  _ensureDeeplinkFfiLoaded();
  final _ParseDeeplinkDart? parseFn = _parseDeeplinkFn;
  final _LastDeeplinkPtrDart? ptrFn = _lastDeeplinkPtrFn;
  if (parseFn == null || ptrFn == null) {
    return null;
  }
  final Uint8List rawBytes = utf8.encode(rawUri);
  final ffi.Pointer<ffi.Uint8> buf =
      FlmNativeLibrary.instance.malloc(rawBytes.length + 1);
  try {
    if (rawBytes.isNotEmpty) {
      buf.asTypedList(rawBytes.length).setAll(0, rawBytes);
    }
    buf[rawBytes.length] = 0;
    final int respLen = parseFn(buf, rawBytes.length);
    if (respLen <= 0) {
      return null;
    }
    final ffi.Pointer<ffi.Uint8> respPtr = ptrFn();
    return utf8.decode(
      respPtr.asTypedList(respLen),
      allowMalformed: true,
    );
  } finally {
    FlmNativeLibrary.instance.free(buf);
  }
}

/// Reads UTF-8 source contents of [filePath] inside [workspaceRoot] for `flm://open` deep links (`D-04`).
///
/// Enforces:
/// 1. Sensitive system and credential path blocklist (`.ssh`, `.aws`, `.gnupg`, `.env`, `/etc/passwd`, `/dev/`, etc.).
/// 2. Active non-root [workspaceRoot] directory requirement (failing closed when absent).
/// 3. `FileSystemEntity.type(filePath, followLinks: false) == FileSystemEntityType.file` BEFORE opening
///    (rejecting symlinks, directories, FIFOs, sockets, and character/block devices such as `/dev/zero`).
/// 4. Canonical `resolveSymbolicLinks()` containment strictly inside `canonicalRoot/`.
/// 5. Non-blocking async bounded byte stream (`openRead(0, kMaxDeepLinkOpenFileBytes + 1)`).
Future<String> platformReadDeepLinkFile(
  String filePath, {
  required String? workspaceRoot,
}) async {
  final String? initialSensitive =
      DeepLinkSecurityPolicy.detectSensitivePathViolation(filePath);
  if (initialSensitive != null) {
    throw FileSystemException(
      '$_kErrSensitivePathPrefix$initialSensitive',
      filePath,
    );
  }
  final String? trimmedRoot = workspaceRoot?.trim();
  if (trimmedRoot == null || trimmedRoot.isEmpty) {
    throw FileSystemException(_kErrMissingWorkspaceRoot, filePath);
  }
  if (DeepLinkSecurityPolicy.isFilesystemOrShareRoot(trimmedRoot)) {
    throw FileSystemException(_kErrWorkspaceRootFilesystemRoot, trimmedRoot);
  }
  final FileSystemEntityType rootType =
      await FileSystemEntity.type(trimmedRoot, followLinks: true);
  if (rootType != FileSystemEntityType.directory) {
    throw FileSystemException(_kErrWorkspaceRootInvalid, trimmedRoot);
  }
  final String rawCanonicalRoot =
      await Directory(trimmedRoot).resolveSymbolicLinks();
  final String canonicalRoot = DeepLinkSecurityPolicy.stripTrailingSeparators(
    Platform.isWindows
        ? DeepLinkSecurityPolicy.stripWindowsExtendedPrefix(rawCanonicalRoot)
        : rawCanonicalRoot,
  );
  if (DeepLinkSecurityPolicy.isFilesystemOrShareRoot(canonicalRoot)) {
    throw FileSystemException(_kErrWorkspaceRootFilesystemRoot, canonicalRoot);
  }

  final FileSystemEntityType rawTargetType =
      await FileSystemEntity.type(filePath, followLinks: false);
  if (rawTargetType != FileSystemEntityType.file) {
    throw FileSystemException(_kErrNotRegularFile, filePath);
  }

  final String rawCanonicalTarget = await File(filePath).resolveSymbolicLinks();
  final String canonicalTarget = Platform.isWindows
      ? DeepLinkSecurityPolicy.stripWindowsExtendedPrefix(rawCanonicalTarget)
      : rawCanonicalTarget;
  final String? resolvedSensitive =
      DeepLinkSecurityPolicy.detectSensitivePathViolation(canonicalTarget);
  if (resolvedSensitive != null) {
    throw FileSystemException(
      '$_kErrSensitivePathPrefix$resolvedSensitive',
      filePath,
    );
  }
  final FileSystemEntityType canonicalTargetType =
      await FileSystemEntity.type(canonicalTarget, followLinks: false);
  if (canonicalTargetType != FileSystemEntityType.file) {
    throw FileSystemException(_kErrNotRegularFile, filePath);
  }

  if (!DeepLinkSecurityPolicy.isPathStrictlyInsideWorkspace(
    canonicalTarget: canonicalTarget,
    canonicalRoot: canonicalRoot,
    isWindows: Platform.isWindows,
  )) {
    throw FileSystemException(_kErrOutsideWorkspace, filePath);
  }

  final Stream<List<int>> byteStream =
      File(canonicalTarget).openRead(0, kMaxDeepLinkOpenFileBytes + 1);
  final BytesBuilder builder = BytesBuilder(copy: false);
  int totalBytes = 0;
  await for (final List<int> chunk in byteStream) {
    totalBytes += chunk.length;
    if (totalBytes > kMaxDeepLinkOpenFileBytes) {
      throw FileSystemException(
        '$_kErrExceedsPreviewLimitPrefix$kMaxDeepLinkOpenFileBytes$_kErrExceedsPreviewLimitSuffix',
        filePath,
      );
    }
    builder.add(chunk);
  }
  return utf8.decode(builder.takeBytes());
}

/// Returns the byte size of [pathOrUri] if it is an existing regular file on disk, or `0` otherwise.
int platformTryStatRegularFileBytes(String pathOrUri) {
  try {
    final String resolvedPath = pathOrUri.startsWith(_kFileUriPrefix)
        ? Uri.parse(pathOrUri).toFilePath()
        : pathOrUri;
    final FileStat stat = FileStat.statSync(resolvedPath);
    if (stat.type == FileSystemEntityType.file && stat.size >= 0) {
      return stat.size;
    }
  } on Object catch (err) {
    debugPrint('$_kLogStatSkippedPrefix$pathOrUri: $err');
  }
  return 0;
}
