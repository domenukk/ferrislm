import 'workspace_service.dart';

/// [WorkspaceService] for configurations without a real filesystem; every call throws.
final class UnavailableWorkspaceService implements WorkspaceService {
  /// Why no workspace exists.
  final WorkspaceUnavailableReason reason;

  const UnavailableWorkspaceService(this.reason);

  @override
  WorkspaceAvailability get availability => WorkspaceUnavailable(reason);

  @override
  FolderPickerAvailability get folderPickerAvailability =>
      FolderPickerUnavailable(reason.description);

  Never _throw(WorkspaceOperation operation) =>
      throw WorkspaceUnsupportedBackendOperation(
        operation: operation,
        backendName: '$UnavailableWorkspaceService',
        reason: reason,
      );

  @override
  Future<List<WorkspaceRoot>> roots() async => _throw(WorkspaceOperation.roots);

  @override
  Future<List<WorkspaceEntry>> listDir(String rootId, String relPath) async =>
      _throw(WorkspaceOperation.listDir);

  @override
  Future<WorkspaceFileContent> readFile(
    String rootId,
    String relPath, {
    required int maxBytes,
  }) async =>
      _throw(WorkspaceOperation.readFile);

  @override
  Future<WorkspaceEntry> writeFile(
    String rootId,
    String relPath,
    String text,
  ) async =>
      _throw(WorkspaceOperation.writeFile);

  @override
  Future<void> delete(String rootId, String relPath) async =>
      _throw(WorkspaceOperation.delete);

  @override
  Future<WorkspaceEntry> mkdir(String rootId, String relPath) async =>
      _throw(WorkspaceOperation.mkdir);

  @override
  Future<WorkspaceRoot> registerRoot({
    required WorkspaceRootKind kind,
    required String pathOrUri,
    required String displayName,
    required bool writable,
  }) async =>
      _throw(WorkspaceOperation.registerRoot);

  @override
  Future<void> unregisterRoot(String rootId) async =>
      _throw(WorkspaceOperation.unregisterRoot);

  @override
  Future<WorkspaceRoot?> pickAndRegisterFolder() async =>
      _throw(WorkspaceOperation.pickFolder);
}

/// Sandboxed in-memory / browser-persisted [WorkspaceService] implementation.
final class SandboxMemoryWorkspaceService implements WorkspaceService {
  SandboxMemoryWorkspaceService({
    List<WorkspaceRoot>? roots,
    Map<String, Map<String, String>>? files,
    Set<String>? dirs,
    this.onSnapshotChanged,
  })  : _roots = List<WorkspaceRoot>.of(
          roots ?? const <WorkspaceRoot>[defaultSandboxWorkspaceRoot],
        ),
        _files = <String, Map<String, String>>{
          for (final root
              in (roots ?? const <WorkspaceRoot>[defaultSandboxWorkspaceRoot]))
            root.id: Map<String, String>.of(files?[root.id] ?? const {}),
        },
        _dirs = Set<String>.of(dirs ?? const <String>{});

  factory SandboxMemoryWorkspaceService.fromSnapshot(
    Map<String, Object?>? snapshot, {
    void Function(Map<String, Object?> snapshot)? onSnapshotChanged,
  }) {
    final rawFiles = snapshot?['files'];
    final bool hasExplicitFilesMap = rawFiles is Map;
    final parsedFiles = <String, String>{};
    if (rawFiles is Map) {
      for (final entry in rawFiles.entries) {
        final k = entry.key;
        final v = entry.value;
        if (k is String && v is String) {
          parsedFiles[k] = v;
        }
      }
    }
    final rawDirs = snapshot?['dirs'];
    final parsedDirs = <String>{};
    if (rawDirs is List) {
      for (final item in rawDirs) {
        if (item is String && item.isNotEmpty) parsedDirs.add(item);
      }
    }
    if (!hasExplicitFilesMap && parsedFiles.isEmpty && parsedDirs.isEmpty) {
      parsedFiles.addAll(defaultWorkspaceStarterFiles);
    }
    return SandboxMemoryWorkspaceService(
      roots: const <WorkspaceRoot>[defaultSandboxWorkspaceRoot],
      files: <String, Map<String, String>>{
        defaultSandboxWorkspaceRoot.id: parsedFiles,
      },
      dirs: parsedDirs,
      onSnapshotChanged: onSnapshotChanged,
    );
  }

  final List<WorkspaceRoot> _roots;
  final Map<String, Map<String, String>> _files;
  final Set<String> _dirs;
  final void Function(Map<String, Object?> snapshot)? onSnapshotChanged;

  void _notifySnapshot() {
    final cb = onSnapshotChanged;
    if (cb == null) return;
    final rootFiles = _files[defaultSandboxWorkspaceRoot.id] ?? const {};
    cb(<String, Object?>{
      'files': Map<String, String>.of(rootFiles),
      'dirs': _dirs.toList(growable: false),
    });
  }

  Map<String, String> _root(String rootId) {
    final files = _files[rootId];
    if (files == null) throw WorkspaceError.rootNotFound(rootId: rootId);
    return files;
  }

  static String _name(String relPath) => relPath.split('/').last;

  static String mimeForPath(String relPath) {
    final lower = relPath.toLowerCase();
    if (lower.endsWith('.md')) return 'text/markdown';
    if (lower.endsWith('.py')) return 'text/x-python';
    if (lower.endsWith('.rs')) return 'text/x-rust';
    if (lower.endsWith('.json')) return 'application/json';
    if (lower.endsWith('.csv')) return 'text/csv';
    if (lower.endsWith('.html')) return 'text/html';
    return 'text/plain';
  }

  WorkspaceEntry _fileEntry(String relPath, String text) => WorkspaceEntry(
        name: _name(relPath),
        relPath: relPath,
        isDir: false,
        sizeBytes: BigInt.from(text.length),
        modifiedAtMs: BigInt.from(DateTime.now().millisecondsSinceEpoch),
        mime: mimeForPath(relPath),
      );

  WorkspaceEntry _dirEntry(String relPath) => WorkspaceEntry(
        name: _name(relPath),
        relPath: relPath,
        isDir: true,
        sizeBytes: BigInt.zero,
        modifiedAtMs: BigInt.from(DateTime.now().millisecondsSinceEpoch),
        mime: 'inode/directory',
      );

  @override
  WorkspaceAvailability get availability => const WorkspaceAvailable();

  @override
  FolderPickerAvailability get folderPickerAvailability =>
      const FolderPickerUnavailable(
        'Native folder picker is unavailable in sandboxed memory mode.',
      );

  @override
  Future<List<WorkspaceRoot>> roots() async =>
      List<WorkspaceRoot>.unmodifiable(_roots);

  @override
  Future<List<WorkspaceEntry>> listDir(String rootId, String relPath) async {
    final files = _root(rootId);
    final prefix = relPath.isEmpty ? '' : '$relPath/';
    final entries = <String, WorkspaceEntry>{};
    for (final entry in files.entries) {
      if (!entry.key.startsWith(prefix)) continue;
      final rest = entry.key.substring(prefix.length);
      final slash = rest.indexOf('/');
      if (slash < 0) {
        entries[rest] = _fileEntry(entry.key, entry.value);
      } else {
        final dir = rest.substring(0, slash);
        entries.putIfAbsent(dir, () => _dirEntry('$prefix$dir'));
      }
    }
    for (final dir in _dirs) {
      if (!dir.startsWith(prefix)) continue;
      final rest = dir.substring(prefix.length);
      if (rest.isEmpty) continue;
      final slash = rest.indexOf('/');
      if (slash < 0) {
        entries.putIfAbsent(rest, () => _dirEntry(dir));
      } else {
        final childDir = rest.substring(0, slash);
        entries.putIfAbsent(childDir, () => _dirEntry('$prefix$childDir'));
      }
    }
    return entries.values.toList(growable: false);
  }

  @override
  Future<WorkspaceFileContent> readFile(
    String rootId,
    String relPath, {
    required int maxBytes,
  }) async {
    final text = _root(rootId)[relPath];
    if (text == null) throw WorkspaceError.notFound(relPath: relPath);
    final truncated = text.length > maxBytes;
    return WorkspaceFileContent(
      text: truncated ? text.substring(0, maxBytes) : text,
      bytesBase64: null,
      truncated: truncated,
      mime: mimeForPath(relPath),
    );
  }

  @override
  Future<WorkspaceEntry> writeFile(
    String rootId,
    String relPath,
    String text,
  ) async {
    _root(rootId)[relPath] = text;
    _notifySnapshot();
    return _fileEntry(relPath, text);
  }

  @override
  Future<void> delete(String rootId, String relPath) async {
    final files = _root(rootId);
    final prefix = '$relPath/';
    final removedDirect = files.remove(relPath) != null;
    final nestedKeys =
        files.keys.where((k) => k.startsWith(prefix)).toList(growable: false);
    for (final k in nestedKeys) {
      files.remove(k);
    }
    final removedDir = _dirs.remove(relPath);
    _dirs.removeWhere((d) => d.startsWith(prefix));
    if (!removedDirect && nestedKeys.isEmpty && !removedDir) {
      throw WorkspaceError.notFound(relPath: relPath);
    }
    _notifySnapshot();
  }

  @override
  Future<WorkspaceEntry> mkdir(String rootId, String relPath) async {
    _root(rootId);
    if (!_dirs.add(relPath)) {
      throw WorkspaceError.alreadyExists(relPath: relPath);
    }
    _notifySnapshot();
    return _dirEntry(relPath);
  }

  @override
  Future<WorkspaceRoot> registerRoot({
    required WorkspaceRootKind kind,
    required String pathOrUri,
    required String displayName,
    required bool writable,
  }) async {
    final root = WorkspaceRoot(
      id: 'sandbox-${_roots.length}',
      kind: kind,
      access: WorkspaceRootAccess.nativeFs,
      displayName: displayName,
      pathOrUri: pathOrUri,
      writable: writable,
    );
    _roots.add(root);
    _files[root.id] = <String, String>{};
    return root;
  }

  @override
  Future<void> unregisterRoot(String rootId) async {
    _roots.removeWhere((r) => r.id == rootId);
    if (_files.remove(rootId) == null) {
      throw WorkspaceError.rootNotFound(rootId: rootId);
    }
  }

  @override
  Future<WorkspaceRoot?> pickAndRegisterFolder() async => null;
}
