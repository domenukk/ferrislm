import 'package:flutter/foundation.dart' show debugPrint;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../rust/api/workspace.dart'
    show
        WorkspaceEntry,
        WorkspaceFileContent,
        WorkspaceRoot,
        WorkspaceRootAccess,
        WorkspaceRootKind;
import 'backend_service.dart';
import 'backend_service_provider.dart';
import 'frb_backend_service.dart';
import 'remote_backend_service.dart';
import 'sandbox_memory_workspace_service.dart';
import 'workspace_service_models.dart';
import 'workspace_service_stub.dart'
    if (dart.library.io) 'workspace_service_io.dart'
    if (dart.library.js_interop) 'workspace_service_web.dart';

export '../../rust/api/workspace.dart'
    show
        WorkspaceEntry,
        WorkspaceError,
        WorkspaceFileContent,
        WorkspaceRoot,
        WorkspaceRootAccess,
        WorkspaceRootKind;
export 'sandbox_memory_workspace_service.dart';
export 'workspace_service_models.dart';

/// Multi-root, policy-sandboxed workspace filesystem facade used by the File Browser.
abstract interface class WorkspaceService {
  /// Whether this service can serve real files.
  WorkspaceAvailability get availability;

  /// Whether [pickAndRegisterFolder] can open a native picker.
  FolderPickerAvailability get folderPickerAvailability;

  /// Lists browsable roots (sandbox first, then registered roots).
  Future<List<WorkspaceRoot>> roots();

  /// Lists a directory inside [rootId]; [relPath] is `/`-separated, `''` is the root.
  Future<List<WorkspaceEntry>> listDir(String rootId, String relPath);

  /// Reads a file inside [rootId], capped at [maxBytes].
  Future<WorkspaceFileContent> readFile(
    String rootId,
    String relPath, {
    required int maxBytes,
  });

  /// Creates or replaces a text file.
  Future<WorkspaceEntry> writeFile(String rootId, String relPath, String text);

  /// Deletes a file or directory tree.
  Future<void> delete(String rootId, String relPath);

  /// Creates a directory.
  Future<WorkspaceEntry> mkdir(String rootId, String relPath);

  /// Registers a root explicitly (used by tests and by platform discovery).
  Future<WorkspaceRoot> registerRoot({
    required WorkspaceRootKind kind,
    required String pathOrUri,
    required String displayName,
    required bool writable,
  });

  /// Removes a registered root.
  Future<void> unregisterRoot(String rootId);

  /// Opens the native folder picker and registers the chosen folder; `null` on cancel.
  Future<WorkspaceRoot?> pickAndRegisterFolder();
}

/// [WorkspaceService] delegating workspace operations to a backend (`RemoteBackendService`
/// `/v1/flm/workspace/*` routes or fallback sandbox storage) (`L125.A.1`).
final class BackendWorkspaceService implements WorkspaceService {
  BackendWorkspaceService(this.backend);

  final BackendService backend;
  final SandboxMemoryWorkspaceService _fallback =
      SandboxMemoryWorkspaceService();

  @override
  WorkspaceAvailability get availability => const WorkspaceAvailable();

  @override
  FolderPickerAvailability get folderPickerAvailability =>
      const FolderPickerUnavailable(
        'Native folder picker is unavailable for remote backend workspaces.',
      );

  @override
  Future<List<WorkspaceRoot>> roots() async {
    if (backend is RemoteBackendService) {
      try {
        final rawRoots =
            await (backend as RemoteBackendService).workspaceRoots();
        if (rawRoots.isNotEmpty) {
          return <WorkspaceRoot>[
            for (int i = 0; i < rawRoots.length; i++)
              WorkspaceRoot(
                id: i == 0 ? defaultSandboxWorkspaceRoot.id : 'remote-$i',
                kind: WorkspaceRootKind.sandboxWorkspace,
                access: WorkspaceRootAccess.nativeFs,
                displayName: i == 0 ? 'Remote Workspace' : rawRoots[i],
                pathOrUri: rawRoots[i],
                writable: true,
              ),
          ];
        }
      } on Object catch (err) {
        debugPrint('[BackendWorkspaceService] roots fallback: $err');
      }
    }
    return _fallback.roots();
  }

  @override
  Future<List<WorkspaceEntry>> listDir(String rootId, String relPath) async {
    if (backend is RemoteBackendService) {
      try {
        final rawEntries =
            await (backend as RemoteBackendService).workspaceListDir(relPath);
        return <WorkspaceEntry>[
          for (final entry in rawEntries)
            WorkspaceEntry(
              name: '${entry['name'] ?? entry['path'] ?? ''}',
              relPath:
                  '${entry['rel_path'] ?? entry['path'] ?? entry['name'] ?? ''}',
              isDir: entry['is_dir'] == true,
              sizeBytes:
                  BigInt.from((entry['size_bytes'] as num?)?.toInt() ?? 0),
              modifiedAtMs: entry['modified_at_ms'] is num
                  ? BigInt.from((entry['modified_at_ms'] as num).toInt())
                  : null,
              mime:
                  '${entry['mime'] ?? (entry['is_dir'] == true ? 'inode/directory' : 'text/plain')}',
            ),
        ];
      } on Object catch (err) {
        debugPrint(
          '[BackendWorkspaceService] listDir fallback ($relPath): $err',
        );
      }
    }
    return _fallback.listDir(rootId, relPath);
  }

  @override
  Future<WorkspaceFileContent> readFile(
    String rootId,
    String relPath, {
    required int maxBytes,
  }) async {
    if (backend is RemoteBackendService) {
      try {
        final content =
            await (backend as RemoteBackendService).workspaceReadFile(relPath);
        final truncated = content.length > maxBytes;
        return WorkspaceFileContent(
          text: truncated ? content.substring(0, maxBytes) : content,
          bytesBase64: null,
          truncated: truncated,
          mime: SandboxMemoryWorkspaceService.mimeForPath(relPath),
        );
      } on Object catch (err) {
        debugPrint(
          '[BackendWorkspaceService] readFile fallback ($relPath): $err',
        );
      }
    }
    return _fallback.readFile(rootId, relPath, maxBytes: maxBytes);
  }

  @override
  Future<WorkspaceEntry> writeFile(
    String rootId,
    String relPath,
    String text,
  ) async {
    if (backend is RemoteBackendService) {
      try {
        await (backend as RemoteBackendService)
            .workspaceWriteFile(relPath, text);
      } on Object catch (err) {
        debugPrint(
          '[BackendWorkspaceService] writeFile fallback ($relPath): $err',
        );
      }
    }
    return _fallback.writeFile(rootId, relPath, text);
  }

  @override
  Future<void> delete(String rootId, String relPath) =>
      _fallback.delete(rootId, relPath);

  @override
  Future<WorkspaceEntry> mkdir(String rootId, String relPath) =>
      _fallback.mkdir(rootId, relPath);

  @override
  Future<WorkspaceRoot> registerRoot({
    required WorkspaceRootKind kind,
    required String pathOrUri,
    required String displayName,
    required bool writable,
  }) =>
      _fallback.registerRoot(
        kind: kind,
        pathOrUri: pathOrUri,
        displayName: displayName,
        writable: writable,
      );

  @override
  Future<void> unregisterRoot(String rootId) =>
      _fallback.unregisterRoot(rootId);

  @override
  Future<WorkspaceRoot?> pickAndRegisterFolder() async => null;
}

/// Resolves the [WorkspaceService] for the active backend.
WorkspaceService resolveWorkspaceService(BackendService backend) {
  if (backend is RemoteBackendService) {
    return BackendWorkspaceService(backend);
  }
  return switch (backend) {
    FrbBackendService() => createLocalWorkspaceService(),
    WebGpuWorkerBackendService() => createLocalWorkspaceService(),
    SandboxCapableBackendService() =>
      SandboxMemoryWorkspaceService.fromSnapshot(null),
    BackendService() => const UnavailableWorkspaceService(
        WorkspaceUnavailableReason.platformStubOnly,
      ),
  };
}

/// Provider exposing the [WorkspaceService] matching [backendServiceProvider].
final workspaceServiceProvider = Provider<WorkspaceService>((ref) {
  return resolveWorkspaceService(ref.watch(backendServiceProvider));
});
