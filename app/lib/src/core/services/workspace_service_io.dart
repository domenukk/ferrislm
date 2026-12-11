import 'dart:io' show Platform;

import 'package:flutter/foundation.dart'
    show TargetPlatform, debugPrint, defaultTargetPlatform;

import '../../rust/api/workspace.dart' as frb_workspace;
import '../../rust/frb_generated.dart';
import '../platform/desktop_folder_picker.dart';
import '../platform/storage_access_bridge.dart';
import 'workspace_service.dart';

/// Native [WorkspaceService]: Rust `FsSandbox` for filesystem roots, the platform
/// `StorageAccessPlugin` for Android SAF document trees and Apple security-scoped
/// folders, and `file_picker` directory dialogs on Linux/Windows.
final class FrbWorkspaceService implements WorkspaceService {
  /// Creates the service; [bridge] and [desktopPicker] are injectable for tests.
  FrbWorkspaceService({
    StorageAccessBridge bridge = const StorageAccessBridge(),
    DesktopFolderPicker desktopPicker = const FilePickerFolderPicker(),
  })  : _bridge = bridge,
        _desktopPicker = desktopPicker;

  final StorageAccessBridge _bridge;
  final DesktopFolderPicker _desktopPicker;
  final Map<String, WorkspaceRoot> _rootsById = <String, WorkspaceRoot>{};

  @override
  WorkspaceAvailability get availability => RustLib.instance.initialized
      ? const WorkspaceAvailable()
      : const WorkspaceUnavailable(WorkspaceUnavailableReason.demoMode);

  @override
  FolderPickerAvailability get folderPickerAvailability {
    if (_bridge.isSupported || _desktopPicker.isSupported) {
      return const FolderPickerAvailable();
    }
    return FolderPickerUnavailable(
      'No folder picker is wired for ${defaultTargetPlatform.name}.',
    );
  }

  @override
  Future<List<WorkspaceRoot>> roots() async {
    if (Platform.isAndroid && _bridge.supportsDocumentTrees) {
      try {
        await _syncAndroidPlatformRoots();
      } on StorageAccessException catch (err, stackTrace) {
        debugPrint(
          '[FrbWorkspaceService] Android storage bridge unavailable (${err.code}); continuing with Rust workspace roots: $err\n$stackTrace',
        );
      }
    }
    final roots = await frb_workspace.workspaceRoots();
    _rootsById
      ..clear()
      ..addEntries(roots.map((root) => MapEntry(root.id, root)));
    return roots;
  }

  /// Registers app-scoped external dirs and persisted SAF trees that Rust does not know yet.
  Future<void> _syncAndroidPlatformRoots() async {
    final known = await frb_workspace.workspaceRoots();
    final knownLocations = known.map((root) => root.pathOrUri).toSet();

    final externalDirs = await _bridge.externalFilesDirs();
    for (final dir in externalDirs) {
      if (knownLocations.contains(dir.path)) continue;
      // Do not auto-register non-removable internal emulated app-data when SandboxWorkspace
      // is already the default primary sandbox. Only auto-register physical removable media (SD cards).
      if (!dir.removable) continue;
      final registered = await frb_workspace.workspaceRegisterRoot(
        kind: WorkspaceRootKind.externalStorage,
        pathOrUri: dir.path,
        displayName: dir.displayName,
        writable: true,
      );
      knownLocations.add(registered.pathOrUri);
    }

    final trees = await _bridge.persistedTreeUris();
    for (final tree in trees) {
      if (knownLocations.contains(tree.uri)) continue;
      final registered = await frb_workspace.workspaceRegisterRoot(
        kind: WorkspaceRootKind.externalStorage,
        pathOrUri: tree.uri,
        displayName: tree.displayName,
        writable: tree.writable,
      );
      knownLocations.add(registered.pathOrUri);
    }
  }

  Future<WorkspaceRoot> _root(String rootId) async {
    final cached = _rootsById[rootId];
    if (cached != null) return cached;
    await roots();
    final refreshed = _rootsById[rootId];
    if (refreshed == null) {
      throw frb_workspace.WorkspaceError.rootNotFound(rootId: rootId);
    }
    return refreshed;
  }

  @override
  Future<List<WorkspaceEntry>> listDir(String rootId, String relPath) async {
    final root = await _root(rootId);
    return switch (root.access) {
      WorkspaceRootAccess.nativeFs => frb_workspace.workspaceListDir(
          rootId: rootId,
          relPath: relPath,
        ),
      WorkspaceRootAccess.platformDocumentTree => _bridge.treeList(
          root.pathOrUri,
          relPath,
        ),
    };
  }

  @override
  Future<WorkspaceFileContent> readFile(
    String rootId,
    String relPath, {
    required int maxBytes,
  }) async {
    final root = await _root(rootId);
    return switch (root.access) {
      WorkspaceRootAccess.nativeFs => frb_workspace.workspaceReadFile(
          rootId: rootId,
          relPath: relPath,
          maxBytes: BigInt.from(maxBytes),
        ),
      WorkspaceRootAccess.platformDocumentTree => _bridge.treeRead(
          root.pathOrUri,
          relPath,
          maxBytes: maxBytes,
        ),
    };
  }

  @override
  Future<WorkspaceEntry> writeFile(
    String rootId,
    String relPath,
    String text,
  ) async {
    final root = await _root(rootId);
    return switch (root.access) {
      WorkspaceRootAccess.nativeFs => frb_workspace.workspaceWriteFile(
          rootId: rootId,
          relPath: relPath,
          text: text,
        ),
      WorkspaceRootAccess.platformDocumentTree => _bridge.treeWrite(
          root.pathOrUri,
          relPath,
          text,
        ),
    };
  }

  @override
  Future<void> delete(String rootId, String relPath) async {
    final root = await _root(rootId);
    switch (root.access) {
      case WorkspaceRootAccess.nativeFs:
        await frb_workspace.workspaceDelete(rootId: rootId, relPath: relPath);
      case WorkspaceRootAccess.platformDocumentTree:
        await _bridge.treeDelete(root.pathOrUri, relPath);
    }
  }

  @override
  Future<WorkspaceEntry> mkdir(String rootId, String relPath) async {
    final root = await _root(rootId);
    return switch (root.access) {
      WorkspaceRootAccess.nativeFs => frb_workspace.workspaceMkdir(
          rootId: rootId,
          relPath: relPath,
        ),
      WorkspaceRootAccess.platformDocumentTree => _bridge.treeMkdir(
          root.pathOrUri,
          relPath,
        ),
    };
  }

  @override
  Future<WorkspaceRoot> registerRoot({
    required WorkspaceRootKind kind,
    required String pathOrUri,
    required String displayName,
    required bool writable,
  }) async {
    final root = await frb_workspace.workspaceRegisterRoot(
      kind: kind,
      pathOrUri: pathOrUri,
      displayName: displayName,
      writable: writable,
    );
    _rootsById[root.id] = root;
    return root;
  }

  @override
  Future<void> unregisterRoot(String rootId) async {
    final root = await _root(rootId);
    await frb_workspace.workspaceUnregisterRoot(rootId: rootId);
    _rootsById.remove(rootId);
    if (root.access == WorkspaceRootAccess.platformDocumentTree ||
        (root.kind == WorkspaceRootKind.userGrantedFolder &&
            _isAppleSecurityScopedPlatform)) {
      await _bridge.releaseTree(root.pathOrUri);
    }
  }

  bool get _isAppleSecurityScopedPlatform =>
      defaultTargetPlatform == TargetPlatform.iOS ||
      defaultTargetPlatform == TargetPlatform.macOS;

  @override
  Future<WorkspaceRoot?> pickAndRegisterFolder() async {
    final picked = _bridge.isSupported
        ? await _bridge.pickFolder()
        : await pickDesktopFolder(_desktopPicker);
    if (picked == null) return null;
    return registerRoot(
      kind: picked.kind,
      pathOrUri: picked.pathOrUri,
      displayName: picked.displayName,
      writable: picked.writable,
    );
  }
}

/// Creates the native workspace service.
WorkspaceService createLocalWorkspaceService() => FrbWorkspaceService();
