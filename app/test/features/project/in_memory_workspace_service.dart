import 'package:ferrislm_app/src/core/services/workspace_service.dart';

/// In-memory [WorkspaceService] for provider tests.
///
/// Stores text files per root in a flat `relPath -> text` map and derives
/// directory listings from path prefixes, so tests exercise the real
/// [ProjectNotifier] state machine without a Rust runtime.
final class InMemoryWorkspaceService implements WorkspaceService {
  InMemoryWorkspaceService({
    required List<WorkspaceRoot> roots,
    Map<String, Map<String, String>>? files,
    this.modifiedAtByPath = const <String, int>{},
    this.folderToPick,
  })  : _roots = List<WorkspaceRoot>.of(roots),
        _files = <String, Map<String, String>>{
          for (final root in roots)
            root.id: Map<String, String>.of(files?[root.id] ?? const {}),
        };

  final List<WorkspaceRoot> _roots;
  final Map<String, Map<String, String>> _files;
  final Map<String, int> modifiedAtByPath;
  final Set<String> _dirs = <String>{};

  /// Root returned by [pickAndRegisterFolder]; `null` simulates a cancelled picker.
  final WorkspaceRoot? folderToPick;

  /// Every `(operation, rootId, relPath)` call in order, for assertions.
  final List<String> calls = <String>[];

  static int _defaultModifiedAtForPath(String relPath) {
    final int nowMs = DateTime.now().millisecondsSinceEpoch;
    final String name = _name(relPath);
    return switch (name) {
      'eval_pipeline.py' => nowMs - (3 * 60 * 1000),
      'kernel_dispatch.rs' => nowMs - (18 * 60 * 1000),
      'release_notes.md' => nowMs - (45 * 60 * 1000),
      'benchmarks.csv' => nowMs - (90 * 60 * 1000),
      _ => nowMs - (((relPath.hashCode.abs() % 50) + 5) * 60 * 1000),
    };
  }

  @override
  WorkspaceAvailability get availability => const WorkspaceAvailable();

  @override
  FolderPickerAvailability get folderPickerAvailability => folderToPick == null
      ? const FolderPickerUnavailable('no folder configured for test')
      : const FolderPickerAvailable();

  Map<String, String> _root(String rootId) {
    final files = _files[rootId];
    if (files == null) throw WorkspaceError.rootNotFound(rootId: rootId);
    return files;
  }

  static String _name(String relPath) => relPath.split('/').last;

  WorkspaceEntry _fileEntry(String relPath, String text) => WorkspaceEntry(
        name: _name(relPath),
        relPath: relPath,
        isDir: false,
        sizeBytes: BigInt.from(text.length),
        modifiedAtMs: BigInt.from(
          modifiedAtByPath[relPath] ?? _defaultModifiedAtForPath(relPath),
        ),
        mime: 'text/plain',
      );

  WorkspaceEntry _dirEntry(String relPath) => WorkspaceEntry(
        name: _name(relPath),
        relPath: relPath,
        isDir: true,
        sizeBytes: BigInt.zero,
        modifiedAtMs: null,
        mime: 'inode/directory',
      );

  @override
  Future<List<WorkspaceRoot>> roots() async {
    calls.add('roots');
    return List<WorkspaceRoot>.unmodifiable(_roots);
  }

  @override
  Future<List<WorkspaceEntry>> listDir(String rootId, String relPath) async {
    calls.add('listDir:$rootId:$relPath');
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
      if (dir.startsWith(prefix) &&
          !dir.substring(prefix.length).contains('/')) {
        entries.putIfAbsent(_name(dir), () => _dirEntry(dir));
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
    calls.add('readFile:$rootId:$relPath');
    final text = _root(rootId)[relPath];
    if (text == null) throw WorkspaceError.notFound(relPath: relPath);
    final truncated = text.length > maxBytes;
    return WorkspaceFileContent(
      text: truncated ? text.substring(0, maxBytes) : text,
      bytesBase64: null,
      truncated: truncated,
      mime: 'text/plain',
    );
  }

  @override
  Future<WorkspaceEntry> writeFile(
    String rootId,
    String relPath,
    String text,
  ) async {
    calls.add('writeFile:$rootId:$relPath');
    _root(rootId)[relPath] = text;
    return _fileEntry(relPath, text);
  }

  @override
  Future<void> delete(String rootId, String relPath) async {
    calls.add('delete:$rootId:$relPath');
    if (_root(rootId).remove(relPath) == null && !_dirs.remove(relPath)) {
      throw WorkspaceError.notFound(relPath: relPath);
    }
  }

  @override
  Future<WorkspaceEntry> mkdir(String rootId, String relPath) async {
    calls.add('mkdir:$rootId:$relPath');
    _root(rootId);
    if (!_dirs.add(relPath)) {
      throw WorkspaceError.alreadyExists(relPath: relPath);
    }
    return _dirEntry(relPath);
  }

  @override
  Future<WorkspaceRoot> registerRoot({
    required WorkspaceRootKind kind,
    required String pathOrUri,
    required String displayName,
    required bool writable,
  }) async {
    calls.add('registerRoot:$pathOrUri');
    final root = WorkspaceRoot(
      id: 'test-${_roots.length}',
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
    calls.add('unregisterRoot:$rootId');
    _roots.removeWhere((root) => root.id == rootId);
    if (_files.remove(rootId) == null) {
      throw WorkspaceError.rootNotFound(rootId: rootId);
    }
  }

  @override
  Future<WorkspaceRoot?> pickAndRegisterFolder() async {
    calls.add('pickAndRegisterFolder');
    final picked = folderToPick;
    if (picked == null) return null;
    return registerRoot(
      kind: picked.kind,
      pathOrUri: picked.pathOrUri,
      displayName: picked.displayName,
      writable: picked.writable,
    );
  }
}
