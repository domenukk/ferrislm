import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import '../../rust/api/workspace.dart'
    show
        WorkspaceEntry,
        WorkspaceFileContent,
        WorkspaceRootAccess,
        WorkspaceRootKind;

/// Method channel shared with `StorageAccessPlugin` (Android/iOS/macOS).
const MethodChannel storageAccessChannel = MethodChannel(
  'com.ferrislm.app/storage_access',
);

/// Method names on [storageAccessChannel]; keep in sync with the native plugins.
enum StorageAccessMethod {
  capabilities('capabilities'),
  pickFolder('pickFolder'),
  persistedTreeUris('persistedTreeUris'),
  externalFilesDirs('externalFilesDirs'),
  releaseTree('releaseTree'),
  treeList('treeList'),
  treeRead('treeRead'),
  treeWrite('treeWrite'),
  treeDelete('treeDelete'),
  treeMkdir('treeMkdir');

  const StorageAccessMethod(this.wireName);

  /// Name passed to `MethodChannel.invokeMethod`.
  final String wireName;
}

/// Typed error codes raised by the native plugins as `PlatformException.code`.
enum StorageAccessErrorCode {
  permissionDenied('permission_denied'),
  notFound('not_found'),
  notADirectory('not_a_directory'),
  notAFile('not_a_file'),
  alreadyExists('already_exists'),
  io('io'),
  invalidArgument('invalid_argument'),
  unsupported('unsupported'),
  activityUnavailable('activity_unavailable'),
  unknown('unknown');

  const StorageAccessErrorCode(this.wireName);

  /// Code string on the wire.
  final String wireName;

  /// Maps a wire code to the enum; unrecognised codes are [unknown].
  static StorageAccessErrorCode fromWire(String code) {
    for (final candidate in values) {
      if (candidate.wireName == code) return candidate;
    }
    return StorageAccessErrorCode.unknown;
  }
}

/// Typed failure raised by [StorageAccessBridge] for native errors.
class StorageAccessException implements Exception {
  /// Classified error code.
  final StorageAccessErrorCode code;

  /// Native diagnostic message.
  final String message;

  const StorageAccessException({required this.code, required this.message});

  @override
  String toString() => 'StorageAccessException(${code.wireName}): $message';
}

/// Raised when a native reply does not match the documented payload shape.
class StorageAccessProtocolException implements Exception {
  /// Method whose reply was malformed.
  final StorageAccessMethod method;

  /// Description of the shape violation.
  final String detail;

  const StorageAccessProtocolException({
    required this.method,
    required this.detail,
  });

  @override
  String toString() =>
      'StorageAccessProtocolException(${method.wireName}): $detail';
}

/// Raised when the current platform has no native storage access plugin.
class StorageAccessUnsupportedException implements Exception {
  /// Platform that lacks the plugin.
  final TargetPlatform? platform;

  /// Whether the caller runs in a browser.
  final bool isWeb;

  const StorageAccessUnsupportedException({
    required this.platform,
    required this.isWeb,
  });

  @override
  String toString() => isWeb
      ? 'StorageAccessUnsupportedException(web)'
      : 'StorageAccessUnsupportedException(${platform?.name})';
}

/// Capabilities reported by the native plugin.
class StorageAccessCapabilities {
  /// Whether a folder picker is available.
  final bool canPickFolder;

  /// Whether the platform exposes SAF document trees (Android only).
  final bool supportsDocumentTrees;

  /// Whether the platform reports app-scoped external storage dirs (Android only).
  final bool supportsExternalFilesDirs;

  const StorageAccessCapabilities({
    required this.canPickFolder,
    required this.supportsDocumentTrees,
    required this.supportsExternalFilesDirs,
  });
}

/// Result of a successful folder pick.
class PickedFolder {
  /// Root kind the folder should be registered as.
  final WorkspaceRootKind kind;

  /// Access mode Rust should assume for the location.
  final WorkspaceRootAccess access;

  /// Filesystem path or `content://` tree URI.
  final String pathOrUri;

  /// Human readable label (last path segment or SAF display name).
  final String displayName;

  /// Whether the grant permits writes.
  final bool writable;

  const PickedFolder({
    required this.kind,
    required this.access,
    required this.pathOrUri,
    required this.displayName,
    required this.writable,
  });
}

/// One Android app-scoped external storage directory (`Context.getExternalFilesDirs`).
class ExternalFilesDir {
  /// Absolute path on the volume.
  final String path;

  /// Volume label suitable for display (e.g. `Internal shared storage`, `SD card`).
  final String displayName;

  /// Whether the volume is removable (SD card / USB).
  final bool removable;

  const ExternalFilesDir({
    required this.path,
    required this.displayName,
    required this.removable,
  });
}

/// One persisted SAF tree grant.
class PersistedTreeUri {
  /// `content://` tree URI.
  final String uri;

  /// Display name resolved from the document provider.
  final String displayName;

  /// Whether the persisted permission includes write.
  final bool writable;

  const PersistedTreeUri({
    required this.uri,
    required this.displayName,
    required this.writable,
  });
}

/// Dart half of the native storage access plugin (SAF trees, security-scoped folders).
class StorageAccessBridge {
  /// Creates a bridge; [channel] and [platform] are injectable for tests.
  const StorageAccessBridge({
    MethodChannel channel = storageAccessChannel,
    TargetPlatform? platformOverride,
    bool? isWebOverride,
  })  : _channel = channel,
        _platformOverride = platformOverride,
        _isWebOverride = isWebOverride;

  final MethodChannel _channel;
  final TargetPlatform? _platformOverride;
  final bool? _isWebOverride;

  bool get _isWeb => _isWebOverride ?? kIsWeb;

  TargetPlatform get _platform => _platformOverride ?? defaultTargetPlatform;

  /// Whether a native plugin exists for the current platform.
  bool get isSupported {
    if (_isWeb) return false;
    return switch (_platform) {
      TargetPlatform.android ||
      TargetPlatform.iOS ||
      TargetPlatform.macOS =>
        true,
      TargetPlatform.linux ||
      TargetPlatform.windows ||
      TargetPlatform.fuchsia =>
        false,
    };
  }

  /// Whether the current platform exposes Android document trees.
  bool get supportsDocumentTrees =>
      !_isWeb && _platform == TargetPlatform.android;

  void _requireSupported() {
    if (!isSupported) {
      throw StorageAccessUnsupportedException(
        platform: _isWeb ? null : _platform,
        isWeb: _isWeb,
      );
    }
  }

  Future<T?> _invoke<T>(
    StorageAccessMethod method, [
    Map<String, Object?>? arguments,
  ]) async {
    _requireSupported();
    try {
      return await _channel.invokeMethod<T>(method.wireName, arguments);
    } on PlatformException catch (err, stackTrace) {
      debugPrint(
        '[StorageAccessBridge] PlatformException in _invoke(${method.wireName}): $err\n$stackTrace',
      );
      throw StorageAccessException(
        code: StorageAccessErrorCode.fromWire(err.code),
        message: err.message ?? err.code,
      );
    } on MissingPluginException catch (err, stackTrace) {
      debugPrint(
        '[StorageAccessBridge] MissingPluginException in _invoke(${method.wireName}): $err\n$stackTrace',
      );
      throw StorageAccessException(
        code: StorageAccessErrorCode.unsupported,
        message: err.message ?? 'storage access plugin not registered',
      );
    }
  }

  Future<Map<Object?, Object?>> _invokeMap(
    StorageAccessMethod method, [
    Map<String, Object?>? arguments,
  ]) async {
    final reply = await _invoke<Map<Object?, Object?>>(method, arguments);
    if (reply == null) {
      throw StorageAccessProtocolException(
        method: method,
        detail: 'expected a map reply, got null',
      );
    }
    return reply;
  }

  Future<List<Map<Object?, Object?>>> _invokeMapList(
    StorageAccessMethod method, [
    Map<String, Object?>? arguments,
  ]) async {
    final reply = await _invoke<List<Object?>>(method, arguments);
    if (reply == null) {
      throw StorageAccessProtocolException(
        method: method,
        detail: 'expected a list reply, got null',
      );
    }
    final maps = <Map<Object?, Object?>>[];
    for (final item in reply) {
      if (item is! Map<Object?, Object?>) {
        throw StorageAccessProtocolException(
          method: method,
          detail: 'list item is not a map: ${item.runtimeType}',
        );
      }
      maps.add(item);
    }
    return maps;
  }

  /// Queries what the native plugin can do on this device.
  Future<StorageAccessCapabilities> capabilities() async {
    const method = StorageAccessMethod.capabilities;
    final map = await _invokeMap(method);
    final reader = _PayloadReader(method, map);
    return StorageAccessCapabilities(
      canPickFolder: reader.boolean('canPickFolder'),
      supportsDocumentTrees: reader.boolean('supportsDocumentTrees'),
      supportsExternalFilesDirs: reader.boolean('supportsExternalFilesDirs'),
    );
  }

  /// Opens the platform folder picker; returns `null` when the user cancels.
  Future<PickedFolder?> pickFolder() async {
    const method = StorageAccessMethod.pickFolder;
    final reply = await _invoke<Map<Object?, Object?>>(method);
    if (reply == null) return null;
    final reader = _PayloadReader(method, reply);
    final accessWire = reader.string('access');
    final access = switch (accessWire) {
      'native_fs' => WorkspaceRootAccess.nativeFs,
      'platform_document_tree' => WorkspaceRootAccess.platformDocumentTree,
      _ => throw StorageAccessProtocolException(
          method: method,
          detail: 'unknown access mode "$accessWire"',
        ),
    };
    final kind = switch (access) {
      WorkspaceRootAccess.nativeFs => WorkspaceRootKind.userGrantedFolder,
      WorkspaceRootAccess.platformDocumentTree =>
        WorkspaceRootKind.externalStorage,
    };
    return PickedFolder(
      kind: kind,
      access: access,
      pathOrUri: reader.string('pathOrUri'),
      displayName: reader.string('displayName'),
      writable: reader.boolean('writable'),
    );
  }

  /// Lists SAF tree URIs the app still holds persistable permissions for.
  Future<List<PersistedTreeUri>> persistedTreeUris() async {
    const method = StorageAccessMethod.persistedTreeUris;
    final maps = await _invokeMapList(method);
    return maps.map((map) {
      final reader = _PayloadReader(method, map);
      return PersistedTreeUri(
        uri: reader.string('uri'),
        displayName: reader.string('displayName'),
        writable: reader.boolean('writable'),
      );
    }).toList(growable: false);
  }

  /// Lists app-scoped external storage directories (`getExternalFilesDirs`).
  Future<List<ExternalFilesDir>> externalFilesDirs() async {
    const method = StorageAccessMethod.externalFilesDirs;
    final maps = await _invokeMapList(method);
    return maps.map((map) {
      final reader = _PayloadReader(method, map);
      return ExternalFilesDir(
        path: reader.string('path'),
        displayName: reader.string('displayName'),
        removable: reader.boolean('removable'),
      );
    }).toList(growable: false);
  }

  /// Releases a persisted tree permission (and stops security-scoped access on Apple).
  Future<void> releaseTree(String uri) async {
    await _invoke<void>(StorageAccessMethod.releaseTree, <String, Object?>{
      'uri': uri,
    });
  }

  /// Lists a directory inside a SAF tree.
  Future<List<WorkspaceEntry>> treeList(String treeUri, String relPath) async {
    const method = StorageAccessMethod.treeList;
    final maps = await _invokeMapList(method, <String, Object?>{
      'treeUri': treeUri,
      'relPath': relPath,
    });
    return maps.map((map) {
      final reader = _PayloadReader(method, map);
      return WorkspaceEntry(
        name: reader.string('name'),
        relPath: reader.string('relPath'),
        isDir: reader.boolean('isDir'),
        sizeBytes: BigInt.from(reader.integer('sizeBytes')),
        modifiedAtMs: reader.optionalInteger('modifiedAtMs').map(BigInt.from),
        mime: reader.string('mime'),
      );
    }).toList(growable: false);
  }

  /// Reads a file inside a SAF tree, capped at [maxBytes].
  Future<WorkspaceFileContent> treeRead(
    String treeUri,
    String relPath, {
    required int maxBytes,
  }) async {
    const method = StorageAccessMethod.treeRead;
    final map = await _invokeMap(method, <String, Object?>{
      'treeUri': treeUri,
      'relPath': relPath,
      'maxBytes': maxBytes,
    });
    final reader = _PayloadReader(method, map);
    return WorkspaceFileContent(
      text: reader.optionalString('text'),
      bytesBase64: reader.optionalString('bytesBase64'),
      truncated: reader.boolean('truncated'),
      mime: reader.string('mime'),
    );
  }

  /// Creates or replaces a text file inside a SAF tree.
  Future<WorkspaceEntry> treeWrite(
    String treeUri,
    String relPath,
    String text,
  ) async {
    const method = StorageAccessMethod.treeWrite;
    final map = await _invokeMap(method, <String, Object?>{
      'treeUri': treeUri,
      'relPath': relPath,
      'text': text,
    });
    return _entryFrom(method, map);
  }

  /// Deletes a document or directory tree inside a SAF tree.
  Future<void> treeDelete(String treeUri, String relPath) async {
    await _invoke<void>(StorageAccessMethod.treeDelete, <String, Object?>{
      'treeUri': treeUri,
      'relPath': relPath,
    });
  }

  /// Creates a directory inside a SAF tree.
  Future<WorkspaceEntry> treeMkdir(String treeUri, String relPath) async {
    const method = StorageAccessMethod.treeMkdir;
    final map = await _invokeMap(method, <String, Object?>{
      'treeUri': treeUri,
      'relPath': relPath,
    });
    return _entryFrom(method, map);
  }

  WorkspaceEntry _entryFrom(
    StorageAccessMethod method,
    Map<Object?, Object?> map,
  ) {
    final reader = _PayloadReader(method, map);
    return WorkspaceEntry(
      name: reader.string('name'),
      relPath: reader.string('relPath'),
      isDir: reader.boolean('isDir'),
      sizeBytes: BigInt.from(reader.integer('sizeBytes')),
      modifiedAtMs: reader.optionalInteger('modifiedAtMs').map(BigInt.from),
      mime: reader.string('mime'),
    );
  }
}

extension on int? {
  BigInt? map(BigInt Function(int) convert) {
    final value = this;
    return value == null ? null : convert(value);
  }
}

/// Strict reader that turns shape violations into [StorageAccessProtocolException].
class _PayloadReader {
  final StorageAccessMethod method;
  final Map<Object?, Object?> map;

  const _PayloadReader(this.method, this.map);

  Never _fail(String key, String expected) {
    throw StorageAccessProtocolException(
      method: method,
      detail: 'field "$key" expected $expected, got ${map[key].runtimeType}',
    );
  }

  String string(String key) {
    final value = map[key];
    return value is String ? value : _fail(key, 'String');
  }

  String? optionalString(String key) {
    final value = map[key];
    if (value == null) return null;
    return value is String ? value : _fail(key, 'String?');
  }

  bool boolean(String key) {
    final value = map[key];
    return value is bool ? value : _fail(key, 'bool');
  }

  int integer(String key) {
    final value = map[key];
    return value is int ? value : _fail(key, 'int');
  }

  int? optionalInteger(String key) {
    final value = map[key];
    if (value == null) return null;
    return value is int ? value : _fail(key, 'int?');
  }
}
