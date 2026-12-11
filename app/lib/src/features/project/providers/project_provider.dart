import 'dart:async';

import 'package:flutter/foundation.dart' show debugPrint, kIsWeb;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/services/workspace_service.dart';
import '../../studio/presentation/webview_sandbox_dom_inspector.dart';
import '../data/workspace_mappers.dart';
import '../models/project_workspace.dart';
import 'project_directory_index_coordinator.dart';
import 'project_file_revision_coordinator.dart';
import 'project_pins_and_artifacts_coordinator.dart';

export 'project_directory_index_coordinator.dart';
export 'project_file_revision_coordinator.dart';
export 'project_pins_and_artifacts_coordinator.dart';

/// Lifecycle phase of the workspace behind the File Browser.
sealed class WorkspacePhase {
  const WorkspacePhase();
}

/// Roots or the current directory are being loaded.
final class WorkspaceLoading extends WorkspacePhase {
  const WorkspaceLoading();
}

/// Roots and the current directory listing are up to date.
final class WorkspaceReady extends WorkspacePhase {
  const WorkspaceReady();
}

/// No workspace exists for the active backend / platform.
final class WorkspaceUnavailablePhase extends WorkspacePhase {
  /// Why no workspace exists.
  final WorkspaceUnavailableReason reason;

  const WorkspaceUnavailablePhase(this.reason);
}

/// The last workspace operation failed with a typed error.
final class WorkspaceFailed extends WorkspacePhase {
  /// Operation that failed.
  final WorkspaceOperation operation;

  /// Error raised by the service (a `WorkspaceError`, `StorageAccessException`, ...).
  final Object error;

  const WorkspaceFailed({required this.operation, required this.error});

  /// Human readable description.
  String get message => error.toString();
}

/// Root path marker used by the browser breadcrumb.
const String workspaceRootPath = '/';

/// State of the active project, file browser listing, and collection list.
class ProjectState {
  final ProjectWorkspace? activeProject;
  final List<ProjectWorkspace> projects;

  /// Entries of [currentDirectoryPath] inside [activeProject].
  final List<ProjectFileItem> currentFiles;

  /// Current directory, `/` for the root of the active project.
  final String currentDirectoryPath;
  final WorkspacePhase phase;

  const ProjectState({
    this.activeProject,
    this.projects = const <ProjectWorkspace>[],
    this.currentFiles = const <ProjectFileItem>[],
    this.currentDirectoryPath = workspaceRootPath,
    this.phase = const WorkspaceLoading(),
  });

  /// Files and folders of the current directory level.
  List<ProjectFileItem> get filesInCurrentDirectory => currentFiles;

  /// Whether a load is in flight.
  bool get isLoading => phase is WorkspaceLoading;

  ProjectState copyWith({
    ProjectWorkspace? Function()? activeProject,
    List<ProjectWorkspace>? projects,
    List<ProjectFileItem>? currentFiles,
    String? currentDirectoryPath,
    WorkspacePhase? phase,
  }) {
    return ProjectState(
      activeProject:
          activeProject != null ? activeProject() : this.activeProject,
      projects: projects ?? this.projects,
      currentFiles: currentFiles ?? this.currentFiles,
      currentDirectoryPath: currentDirectoryPath ?? this.currentDirectoryPath,
      phase: phase ?? this.phase,
    );
  }
}

/// Async state machine over [WorkspaceService] driving the File Browser.
class ProjectNotifier extends StateNotifier<ProjectState> {
  ProjectNotifier(this._service) : super(const ProjectState()) {
    if (_service is SandboxMemoryWorkspaceService) {
      _webWorkspaceSyncSub = BrowserWorkspaceStorageSync
          .workspaceFilesSyncStream
          .listen(_handleExternalWebWorkspaceSync);
    }
    unawaited(refreshRoots());
  }

  final WorkspaceService _service;
  StreamSubscription<Map<String, String>>? _webWorkspaceSyncSub;

  /// Loaded text content keyed by `rootId:relPath`, kept across directory reloads.
  final Map<String, ProjectFileItem> _loadedContent =
      <String, ProjectFileItem>{};

  /// Monotonic token invalidating stale directory loads.
  int _loadGeneration = 0;

  @override
  void dispose() {
    unawaited(_webWorkspaceSyncSub?.cancel());
    super.dispose();
  }

  void _handleExternalWebWorkspaceSync(Map<String, String> unifiedFiles) {
    if (!mounted || _service is! SandboxMemoryWorkspaceService) return;
    unawaited(
        _applyWebWorkspaceFilesToService(unifiedFiles, reloadAfter: true));
  }

  Future<void> _syncUnifiedWebWorkspaceIntoService() async {
    if (!kIsWeb || _service is! SandboxMemoryWorkspaceService) return;
    final Map<String, String> unifiedFiles =
        BrowserWorkspaceStorageSync.readAndMigrateWorkspaceFiles();
    if (unifiedFiles.isEmpty) return;
    await _applyWebWorkspaceFilesToService(unifiedFiles, reloadAfter: false);
  }

  Future<void> _applyWebWorkspaceFilesToService(
    Map<String, String> unifiedFiles, {
    required bool reloadAfter,
  }) async {
    final String rootId =
        state.activeProject?.id ?? defaultSandboxWorkspaceRoot.id;
    bool changed = false;
    for (final MapEntry<String, String> entry in unifiedFiles.entries) {
      final String rel = toRelPath(entry.key);
      if (rel.isEmpty) continue;
      String? existingText;
      try {
        final WorkspaceFileContent current = await _service.readFile(
          rootId,
          rel,
          maxBytes: WorkspaceReadLimits.inlinePreviewMaxBytes,
        );
        existingText = current.text;
      } on Object catch (err) {
        debugPrint('[ProjectProvider] web sync probe $rel: $err');
        existingText = null;
      }
      if (existingText != entry.value) {
        try {
          await _service.writeFile(rootId, rel, entry.value);
          _loadedContent.remove(_contentKey(rootId, rel));
          changed = true;
        } on Object catch (err, st) {
          debugPrint('[ProjectProvider] web sync write $rel failed: $err\n$st');
        }
      }
    }
    if (reloadAfter && changed && mounted) {
      await _loadDirectory();
    }
  }

  String _contentKey(String rootId, String path) => '$rootId:$path';

  /// Normalises a browser path (`/`, `/a/b/`, `a/b`) into a service-relative path.
  static String toRelPath(String browserPath) {
    return browserPath
        .split('/')
        .where((segment) => segment.isNotEmpty)
        .join('/');
  }

  /// Looks up a previously loaded or cloned file across any subdirectory in the active root.
  ProjectFileItem? findLoadedFile(String path) {
    final active = state.activeProject;
    if (active == null) return null;
    final String rel = toRelPath(path);
    final ProjectFileItem? direct = _loadedContent[_contentKey(active.id, rel)];
    if (direct != null) return direct;
    final String prefix = '${active.id}:';
    for (final MapEntry<String, ProjectFileItem> entry
        in _loadedContent.entries) {
      if (!entry.key.startsWith(prefix)) continue;
      if (entry.value.path == rel || entry.value.path == path) {
        return entry.value;
      }
    }
    return null;
  }

  /// Resolves cached text content for a relative workspace asset path (`.css`, `.js`, sibling `.html`).
  String? resolveLoadedAssetContent(String relativePath) {
    final String normRel = toRelPath(relativePath);
    final ProjectFileItem? direct = findLoadedFile(normRel);
    if (direct?.content != null) {
      return direct!.content;
    }
    return allLoadedFileItems
        .where(
          (ProjectFileItem f) =>
              toRelPath(f.path) == normRel ||
              f.path == relativePath ||
              f.name == relativePath,
        )
        .map((ProjectFileItem f) => f.content)
        .whereType<String>()
        .firstOrNull;
  }

  /// Reads a relative workspace asset (e.g. `css/style.css` or `js/app.js`) directly from
  /// [WorkspaceService.readFile], falling back to the loaded preview cache (`P1-3`).
  Future<String?> readRelativeAssetText(String relativePath) async {
    final ProjectWorkspace? active = state.activeProject;
    final String normRel = toRelPath(relativePath);
    if (normRel.isEmpty) return null;
    if (active != null && _service.availability is WorkspaceAvailable) {
      try {
        final WorkspaceFileContent content = await _service.readFile(
          active.id,
          normRel,
          maxBytes: WorkspaceReadLimits.inlinePreviewMaxBytes,
        );
        if (content.text != null) {
          final String key = _contentKey(active.id, normRel);
          final ProjectFileItem? existing = _loadedContent[key];
          if (existing != null) {
            _loadedContent[key] = applyFileContent(existing, content);
          }
          return content.text;
        }
      } on Object catch (err) {
        debugPrint(
          '[ProjectProvider] readRelativeAssetText($normRel) fallback to cache: $err',
        );
      }
    }
    return resolveLoadedAssetContent(normRel);
  }

  /// Preloads all relative CSS `<link>` and JS `<script>` assets referenced by [rawHtml]
  /// asynchronously via [WorkspaceService.readFile] so multi-file HTML previews work across
  /// subdirectories (`css/`, `js/`, etc.) (`P1-3`).
  Future<Map<String, String>> preloadHtmlRelativeAssets(
    String rawHtml,
    String pagePath,
  ) async {
    final Set<String> candidatePaths = <String>{};
    final RegExp relStylesheet = RegExp(
      r'\brel\s*=\s*["\x27]stylesheet["\x27]',
      caseSensitive: false,
    );
    final RegExp hrefAttr = RegExp(
      r'\bhref\s*=\s*["\x27]([^"\x27]+)["\x27]',
      caseSensitive: false,
    );
    for (final RegExpMatch m
        in RegExp(r'<link\b[^>]*>', caseSensitive: false).allMatches(rawHtml)) {
      final String tag = m.group(0) ?? '';
      if (!relStylesheet.hasMatch(tag)) continue;
      final String href = hrefAttr.firstMatch(tag)?.group(1) ?? '';
      if (href.isNotEmpty &&
          !href.startsWith('http://') &&
          !href.startsWith('https://') &&
          !href.startsWith('data:')) {
        candidatePaths.add(
          WebviewSandboxDomInspector.resolveSiblingPath(pagePath, href),
        );
      }
    }
    for (final RegExpMatch m in RegExp(
      r'<script\b[^>]*src=["\x27]([^"\x27]+)["\x27][^>]*>\s*</script>',
      caseSensitive: false,
    ).allMatches(rawHtml)) {
      final String src = m.group(1) ?? '';
      if (src.isNotEmpty &&
          !src.startsWith('http://') &&
          !src.startsWith('https://') &&
          !src.startsWith('data:')) {
        candidatePaths.add(
          WebviewSandboxDomInspector.resolveSiblingPath(pagePath, src),
        );
      }
    }
    final Map<String, String> resolved = <String, String>{};
    await Future.wait(
      candidatePaths.map((String rel) async {
        final String? text = await readRelativeAssetText(rel);
        if (text != null) {
          resolved[rel] = text;
        }
      }),
    );
    return resolved;
  }

  /// Returns all loaded/cloned [`ProjectFileItem`]s across all subdirectories of the active workspace.
  List<ProjectFileItem> get allLoadedFileItems {
    final active = state.activeProject;
    if (active == null) return const <ProjectFileItem>[];
    return ProjectDirectoryIndexCoordinator.collectAllLoadedItems(
      _loadedContent,
      state.currentFiles,
      activeRootId: active.id,
    );
  }

  /// Runs [op] and records a typed [WorkspaceFailed] / [WorkspaceUnavailablePhase] on error.
  Future<T?> _guard<T>(
    WorkspaceOperation operation,
    Future<T> Function() op,
  ) async {
    try {
      return await op();
    } on WorkspaceUnsupportedBackendOperation catch (err, stackTrace) {
      debugPrint(
          '[ProjectProvider] WorkspaceUnsupportedBackendOperation in ${operation.name}: $err\n$stackTrace');
      state = state.copyWith(phase: WorkspaceUnavailablePhase(err.reason));
      return null;
    } on WorkspaceError catch (err, stackTrace) {
      debugPrint(
          '[ProjectProvider] WorkspaceError in ${operation.name}: $err\n$stackTrace');
      state = state.copyWith(
        phase: WorkspaceFailed(operation: operation, error: err),
      );
      return null;
    } on StateError catch (err, stackTrace) {
      debugPrint(
          '[ProjectProvider] StateError in ${operation.name} (demo mode fallback): $err\n$stackTrace');
      state = state.copyWith(
        phase: const WorkspaceUnavailablePhase(
          WorkspaceUnavailableReason.demoMode,
        ),
      );
      return null;
    } on Exception catch (err, stackTrace) {
      debugPrint(
          '[ProjectProvider] Exception in ${operation.name}: $err\n$stackTrace');
      state = state.copyWith(
        phase: WorkspaceFailed(operation: operation, error: err),
      );
      return null;
    }
  }

  /// Reloads the root list, keeps the active root when it still exists, then lists it.
  Future<void> refreshRoots() async {
    switch (_service.availability) {
      case WorkspaceUnavailable(reason: final reason):
        state = state.copyWith(
          activeProject: () => null,
          projects: const <ProjectWorkspace>[],
          currentFiles: const <ProjectFileItem>[],
          phase: WorkspaceUnavailablePhase(reason),
        );
        return;
      case WorkspaceAvailable():
        break;
    }
    state = state.copyWith(phase: const WorkspaceLoading());
    final roots = await _guard(WorkspaceOperation.roots, _service.roots);
    if (roots == null) return;

    final previousById = <String, ProjectWorkspace>{
      for (final project in state.projects) project.id: project,
    };
    final projects = roots
        .map((root) => projectFromRoot(root, previous: previousById[root.id]))
        .toList(growable: false);
    final activeId = state.activeProject?.id;
    ProjectWorkspace? active;
    for (final project in projects) {
      if (project.id == activeId) active = project;
    }
    active ??= projects.isEmpty ? null : projects.first;
    final keepPath = active?.id == activeId;

    state = state.copyWith(
      projects: projects,
      activeProject: () => active,
      currentDirectoryPath: keepPath ? null : workspaceRootPath,
    );
    if (active == null) {
      state = state.copyWith(
        currentFiles: const <ProjectFileItem>[],
        phase: const WorkspaceReady(),
      );
      return;
    }
    await _loadDirectory();
  }

  /// Refreshes the currently open directory when a workspace root is active and available,
  /// or reloads roots when none is selected, leaving unavailable/pre-seeded test state intact.
  Future<void> refreshCurrentDirectoryOrRoots() async {
    if (_service.availability is WorkspaceUnavailable) {
      return;
    }
    if (state.activeProject != null) {
      await _loadDirectory();
    } else {
      await refreshRoots();
    }
  }

  /// Selects the active root by ID and lists its top level.
  Future<void> selectProject(String projectId) async {
    ProjectWorkspace? match;
    for (final project in state.projects) {
      if (project.id == projectId) match = project;
    }
    if (match == null) {
      state = state.copyWith(
        phase: WorkspaceFailed(
          operation: WorkspaceOperation.roots,
          error: WorkspaceError.rootNotFound(rootId: projectId),
        ),
      );
      return;
    }
    state = state.copyWith(
      activeProject: () => match,
      currentDirectoryPath: workspaceRootPath,
    );
    await _loadDirectory();
  }

  /// Lists the current directory of the active root, eagerly loading small text previews.
  Future<void> _loadDirectory() async {
    final active = state.activeProject;
    if (active == null) return;
    final generation = ++_loadGeneration;
    final relPath = toRelPath(state.currentDirectoryPath);
    state = state.copyWith(phase: const WorkspaceLoading());
    await _syncUnifiedWebWorkspaceIntoService();
    if (generation != _loadGeneration || !mounted) return;

    final entries = await _guard(
      WorkspaceOperation.listDir,
      () => _service.listDir(active.id, relPath),
    );
    if (entries == null || generation != _loadGeneration || !mounted) return;

    final pinnedPaths = active.pinnedDocs.map((doc) => doc.path).toSet();
    final items = <ProjectFileItem>[];
    final eagerReads = <Future<void>>[];
    var eagerCount = 0;
    for (final entry in entries) {
      final key = _contentKey(active.id, entry.relPath);
      final cached = _loadedContent[key];
      final item = ProjectDirectoryIndexCoordinator.mergeEntryWithCache(
        entry,
        cached,
        pinnedPaths,
      );
      if (entry.isDir && relPath.isEmpty) {
        eagerReads.add(
          _indexSubdirectory(active.id, entry.relPath, pinnedPaths, generation),
        );
      } else if (isEagerPreviewCandidate(entry) &&
          eagerCount < WorkspaceReadLimits.eagerPreviewMaxFiles) {
        eagerCount++;
        eagerReads.add(_readInto(active.id, entry.relPath, generation));
      }
      items.add(item);
    }
    state = state.copyWith(currentFiles: items, phase: const WorkspaceReady());
    await Future.wait(eagerReads);
  }

  /// Indexes subdirectory files (e.g. `scripts/` and `.flm/memory/**`) into [_loadedContent] so
  /// category filters (`Scripts`, `Data`, `Docs`, `Memory`) and search see nested on-disk files.
  Future<void> _indexSubdirectory(
    String rootId,
    String dirRelPath,
    Set<String> pinnedPaths,
    int generation, {
    int depth = 1,
  }) async {
    try {
      final subEntries = await _service.listDir(rootId, dirRelPath);
      if (generation != _loadGeneration || !mounted) return;
      final List<Future<void>> subTasks = <Future<void>>[];
      for (final subEntry in subEntries) {
        if (subEntry.isDir) {
          final String lowerRel = subEntry.relPath.toLowerCase();
          if (depth < 3 &&
              (lowerRel.startsWith('.flm') || lowerRel.startsWith('memory'))) {
            subTasks.add(
              _indexSubdirectory(
                rootId,
                subEntry.relPath,
                pinnedPaths,
                generation,
                depth: depth + 1,
              ),
            );
          }
          continue;
        }
        final String key = _contentKey(rootId, subEntry.relPath);
        if (!_loadedContent.containsKey(key)) {
          _loadedContent[key] = fileItemFromEntry(
            subEntry,
            pinnedPaths: pinnedPaths,
          );
        }
        if (isEagerPreviewCandidate(subEntry)) {
          subTasks.add(_readInto(rootId, subEntry.relPath, generation));
        }
      }
      if (subTasks.isNotEmpty) {
        await Future.wait(subTasks);
      }
    } on WorkspaceError catch (err, stackTrace) {
      debugPrint(
        '[ProjectProvider] Subdirectory index failed for $rootId:$dirRelPath: $err\n$stackTrace',
      );
    } on Exception catch (err, stackTrace) {
      debugPrint(
        '[ProjectProvider] Subdirectory index exception for $rootId:$dirRelPath: $err\n$stackTrace',
      );
    }
  }

  /// Reads one file and merges the result into the listing if it is still current.
  Future<void> _readInto(String rootId, String path, int generation) async {
    ProjectFileItem Function(ProjectFileItem) update;
    try {
      final content = await _service.readFile(
        rootId,
        path,
        maxBytes: WorkspaceReadLimits.inlinePreviewMaxBytes,
      );
      update = (item) => applyFileContent(item, content);
    } on WorkspaceError catch (err, stackTrace) {
      debugPrint(
          '[ProjectProvider] Workspace read failed for $rootId:$path: $err\n$stackTrace');
      update = (item) => item.copyWith(contentError: () => err.toString());
    } on Exception catch (err, stackTrace) {
      debugPrint(
          '[ProjectProvider] Workspace read exception for $rootId:$path: $err\n$stackTrace');
      update = (item) => item.copyWith(contentError: () => err.toString());
    }
    if (generation != _loadGeneration || !mounted) return;
    _replaceItem(rootId, path, update);
  }

  void _replaceItem(
    String rootId,
    String path,
    ProjectFileItem Function(ProjectFileItem) update,
  ) {
    final String key = _contentKey(rootId, path);
    bool matchedInCurrent = false;
    final updated = state.currentFiles.map((item) {
      if (item.path != path) return item;
      matchedInCurrent = true;
      final next = update(item);
      _loadedContent[key] = next;
      return next;
    }).toList(growable: false);
    if (!matchedInCurrent) {
      final ProjectFileItem? existing = _loadedContent[key];
      if (existing != null) {
        _loadedContent[key] = update(existing);
      }
    }
    state = state.copyWith(currentFiles: updated);
  }

  /// Loads the text content of [path] in the active root on demand.
  Future<void> loadFileContent(String path) async {
    final active = state.activeProject;
    if (active == null) return;
    await _readInto(active.id, path, _loadGeneration);
  }

  /// Clears cached file previews, resets navigation to `/`, and reloads workspace roots.
  Future<void> resetAndReload() async {
    _loadedContent.clear();
    state = state.copyWith(
      currentDirectoryPath: workspaceRootPath,
      currentFiles: const <ProjectFileItem>[],
    );
    await refreshRoots();
  }

  /// Re-lists the current directory.
  Future<void> reloadDirectory() => _loadDirectory();

  /// Creates [file] (with its [ProjectFileItem.content] or empty text) in the current directory.
  Future<void> addFile(
    ProjectFileItem file, {
    WorkspaceRevisionAuthor? author,
    String? summary,
  }) async {
    final active = state.activeProject;
    if (active == null) return;
    final text = file.content ?? '';
    final relPath = toRelPath(file.path);
    final written = await _guard(
      WorkspaceOperation.writeFile,
      () => _service.writeFile(active.id, relPath, text),
    );
    if (written == null) return;
    if (kIsWeb && _service is SandboxMemoryWorkspaceService) {
      BrowserWorkspaceStorageSync.mirrorBrowserFileToWorkerStorage(
        relPath: relPath,
        content: text,
      );
    }
    final int nowMs = DateTime.now().millisecondsSinceEpoch;
    final mapped = fileItemFromEntry(
      written,
      pinnedPaths: const <String>{},
    );
    final int createdMs = file.createdAtMs ?? mapped.modifiedAtMs ?? nowMs;
    final WorkspaceRevisionAuthor effectiveAuthor = author ??
        (file.isModifiedByAi
            ? WorkspaceRevisionAuthor.aiAgent
            : WorkspaceRevisionAuthor.user);
    final initialRevision =
        ProjectFileRevisionCoordinator.createInitialRevision(
      relPath: written.relPath,
      text: text,
      createdMs: createdMs,
      sizeBytes: mapped.sizeBytes,
      author: effectiveAuthor,
      summary: summary,
      isModifiedByAi: file.isModifiedByAi,
    );
    _loadedContent[_contentKey(active.id, written.relPath)] = mapped.copyWith(
      createdAtMs: () => createdMs,
      content: () => text,
      isModifiedByAi: file.isModifiedByAi,
      history: file.history.isNotEmpty
          ? file.history
          : <FileRevisionEntry>[initialRevision],
    );
    await _loadDirectory();
  }

  /// Materializes all files of a cloned Git / Jujutsu (`jj git clone`) repository into the
  /// active workspace in a single batch and navigates into `/$repoName`.
  Future<void> importClonedRepository(
    String repoName,
    Map<String, String> files,
  ) async {
    final active = state.activeProject;
    if (active == null) return;
    final int nowMs = DateTime.now().millisecondsSinceEpoch;
    await Future.wait(
      files.entries.map((MapEntry<String, String> entry) async {
        final String relPath = toRelPath(entry.key);
        final String text = entry.value;
        final written = await _guard(
          WorkspaceOperation.writeFile,
          () => _service.writeFile(active.id, relPath, text),
        );
        if (written == null) return;
        final mapped = fileItemFromEntry(
          written,
          pinnedPaths: const <String>{},
        );
        final initialRevision =
            ProjectFileRevisionCoordinator.createClonedRepositoryRevision(
          relPath: written.relPath,
          repoName: repoName,
          text: text,
          timestampMs: nowMs,
          sizeBytes: mapped.sizeBytes,
        );
        _loadedContent[_contentKey(active.id, written.relPath)] =
            mapped.copyWith(
          createdAtMs: () => nowMs,
          content: () => text,
          history: <FileRevisionEntry>[initialRevision],
        );
      }),
    );
    state = state.copyWith(currentDirectoryPath: '/$repoName');
    await _loadDirectory();
  }

  /// Creates a directory named [name] inside the current directory.
  Future<void> createDirectory(String name) async {
    final active = state.activeProject;
    if (active == null) return;
    final parent = toRelPath(state.currentDirectoryPath);
    final relPath = parent.isEmpty ? name : '$parent/$name';
    final created = await _guard(
      WorkspaceOperation.mkdir,
      () => _service.mkdir(active.id, relPath),
    );
    if (created == null) return;
    await _loadDirectory();
  }

  /// Deletes [path] from the active root and unpins it.
  Future<void> deleteFile(String path) async {
    final active = state.activeProject;
    if (active == null) return;
    final relPath = toRelPath(path);
    final deleted = await _guard(WorkspaceOperation.delete, () async {
      await _service.delete(active.id, relPath);
      return true;
    });
    if (deleted == null) return;
    if (kIsWeb && _service is SandboxMemoryWorkspaceService) {
      BrowserWorkspaceStorageSync.mirrorBrowserFileToWorkerStorage(
        relPath: relPath,
        content: null,
      );
    }
    final String key = _contentKey(active.id, relPath);
    final String dirPrefix = '$key/';
    _loadedContent.removeWhere(
      (String k, _) => k == key || k.startsWith(dirPrefix),
    );
    unpinDocument(relPath);
    await _loadDirectory();
  }

  /// Writes [newContent] to [path] in the active root and appends a revision to [ProjectFileItem.history].
  Future<void> updateFileContent(
    String path,
    String newContent, {
    WorkspaceRevisionAuthor author = WorkspaceRevisionAuthor.user,
    String? summary,
  }) async {
    final active = state.activeProject;
    if (active == null) return;
    final relPath = toRelPath(path);
    final written = await _guard(
      WorkspaceOperation.writeFile,
      () => _service.writeFile(active.id, relPath, newContent),
    );
    if (written == null) return;
    if (kIsWeb && _service is SandboxMemoryWorkspaceService) {
      BrowserWorkspaceStorageSync.mirrorBrowserFileToWorkerStorage(
        relPath: relPath,
        content: newContent,
      );
    }
    final int nowMs = DateTime.now().millisecondsSinceEpoch;
    _replaceItem(active.id, relPath, (item) {
      final int newSizeBytes =
          bigIntToInt(written.sizeBytes, field: 'size_bytes');
      final int modifiedMs = written.modifiedAtMs != null
          ? bigIntToInt(written.modifiedAtMs!, field: 'modified_at_ms')
          : nowMs;
      return ProjectFileRevisionCoordinator.applyRevisionToItem(
        item: item,
        newContent: newContent,
        newSizeBytes: newSizeBytes,
        modifiedMs: modifiedMs,
        author: author,
        summary: summary,
      );
    });
    state = state.copyWith(phase: const WorkspaceReady());
  }

  /// Restores [path] to [targetRevision]'s snapshot content and appends a new revision entry.
  Future<void> restoreFileRevision(
    String path,
    FileRevisionEntry targetRevision,
  ) async {
    final snapshot = targetRevision.contentSnapshot;
    if (snapshot == null) return;
    await updateFileContent(
      path,
      snapshot,
      author: WorkspaceRevisionAuthor.user,
      summary: 'Restored v${targetRevision.version} snapshot',
    );
  }

  /// Navigates into [path] (browser path, `/`-rooted) of the active root.
  Future<void> navigateToDirectory(String path) async {
    final rel = toRelPath(path);
    state = state.copyWith(
      currentDirectoryPath: rel.isEmpty ? workspaceRootPath : '/$rel',
    );
    await _loadDirectory();
  }

  /// Opens the native folder picker, registers the folder, and activates it.
  Future<void> pickAndRegisterFolder() async {
    final root = await _guard(
      WorkspaceOperation.pickFolder,
      _service.pickAndRegisterFolder,
    );
    if (root == null) return;
    await refreshRoots();
    await selectProject(root.id);
  }

  /// Removes a registered root and falls back to the first remaining root.
  Future<void> unregisterRoot(String rootId) async {
    final removed = await _guard(WorkspaceOperation.unregisterRoot, () async {
      await _service.unregisterRoot(rootId);
      return true;
    });
    if (removed == null) return;
    final String rootPrefix = '$rootId:';
    _loadedContent.removeWhere((String k, _) => k.startsWith(rootPrefix));
    if (state.activeProject?.id == rootId) {
      state = state.copyWith(
        activeProject: () => null,
        currentDirectoryPath: workspaceRootPath,
      );
    }
    await refreshRoots();
  }

  /// Pins a document to active project context.
  void pinDocument(PinnedDoc doc) {
    final current = state.activeProject;
    if (current == null) return;
    final updated =
        ProjectPinsAndArtifactsCoordinator.pinDocument(current, doc);
    if (identical(updated, current)) return;
    _updateProject(updated);
    _updateFilePinnedStatus(doc.path, true);
  }

  /// Unpins a document from active project context.
  void unpinDocument(String docIdOrPath) {
    final current = state.activeProject;
    if (current == null) return;
    final updated =
        ProjectPinsAndArtifactsCoordinator.unpinDocument(current, docIdOrPath);
    _updateProject(updated);
    _updateFilePinnedStatus(docIdOrPath, false);
  }

  /// Adds a newly generated artifact to the active project.
  void addArtifact(ProjectArtifact artifact) {
    final current = state.activeProject;
    if (current == null) return;
    final updated =
        ProjectPinsAndArtifactsCoordinator.addArtifact(current, artifact);
    _updateProject(updated);
  }

  void _updateProject(ProjectWorkspace updated) {
    final list = ProjectPinsAndArtifactsCoordinator.updateProjectInList(
      state.projects,
      updated,
    );
    state = state.copyWith(projects: list, activeProject: () => updated);
  }

  void _updateFilePinnedStatus(String path, bool isPinned) {
    final updatedFiles =
        ProjectPinsAndArtifactsCoordinator.updateFilePinnedStatus(
      state.currentFiles,
      path,
      isPinned,
    );
    state = state.copyWith(currentFiles: updatedFiles);
  }
}

/// Global provider for project workspace management.
final projectProvider = StateNotifierProvider<ProjectNotifier, ProjectState>((
  ref,
) {
  return ProjectNotifier(ref.watch(workspaceServiceProvider));
});
