import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/providers/project_provider.dart';
import 'package:ferrislm_app/src/rust/api/workspace.dart'
    show WorkspaceError_NotFound;

import 'in_memory_workspace_service.dart';

const WorkspaceRoot _sandbox = WorkspaceRoot(
  id: 'sandbox',
  kind: WorkspaceRootKind.sandboxWorkspace,
  access: WorkspaceRootAccess.nativeFs,
  displayName: 'Workspace',
  pathOrUri: '/tmp/flm_workspace',
  writable: true,
);

const WorkspaceRoot _granted = WorkspaceRoot(
  id: 'granted-1',
  kind: WorkspaceRootKind.userGrantedFolder,
  access: WorkspaceRootAccess.nativeFs,
  displayName: 'Docs',
  pathOrUri: '/home/user/Docs',
  writable: false,
);

Future<void> _settle() => Future<void>.delayed(Duration.zero);

void main() {
  group('ProjectNotifier', () {
    test(
      'loads roots, activates the first one and lists its top level',
      () async {
        final service = InMemoryWorkspaceService(
          roots: const [_sandbox, _granted],
          files: {
            'sandbox': {'notes.md': '# hi', 'src/main.rs': 'fn main() {}'},
          },
        );
        final notifier = ProjectNotifier(service);
        addTearDown(notifier.dispose);
        await notifier.refreshRoots();
        await _settle();

        final state = notifier.state;
        expect(state.phase, isA<WorkspaceReady>());
        expect(state.projects.map((p) => p.id), ['sandbox', 'granted-1']);
        expect(state.activeProject?.id, 'sandbox');
        expect(state.activeProject?.kind, WorkspaceRootKind.sandboxWorkspace);
        expect(state.currentDirectoryPath, workspaceRootPath);
        expect(state.filesInCurrentDirectory.map((f) => f.name).toSet(), {
          'notes.md',
          'src',
        });
        final notes = state.filesInCurrentDirectory.singleWhere(
          (f) => f.name == 'notes.md',
        );
        expect(
          notes.content,
          '# hi',
          reason: 'small text files are eager-read',
        );
        expect(notes.mimeType, 'text/plain');
        expect(notes.modifiedAtMs, isNotNull);
        final src = state.filesInCurrentDirectory.singleWhere(
          (f) => f.name == 'src',
        );
        expect(src.isDirectory, isTrue);
        expect(src.formattedSize, 'Folder');
        expect(
          src.previewUnavailableReason,
          FilePreviewUnavailableReason.directory,
        );
      },
    );

    test('navigates into and out of sub directories via the service', () async {
      final service = InMemoryWorkspaceService(
        roots: const [_sandbox],
        files: {
          'sandbox': {'src/main.rs': 'fn main() {}'},
        },
      );
      final notifier = ProjectNotifier(service);
      addTearDown(notifier.dispose);
      await notifier.refreshRoots();

      await notifier.navigateToDirectory('/src');
      expect(notifier.state.currentDirectoryPath, '/src');
      expect(notifier.state.filesInCurrentDirectory.map((f) => f.path), [
        'src/main.rs',
      ]);
      expect(service.calls, contains('listDir:sandbox:src'));

      await notifier.navigateToDirectory(workspaceRootPath);
      expect(notifier.state.currentDirectoryPath, workspaceRootPath);
      expect(notifier.state.filesInCurrentDirectory.map((f) => f.name), [
        'src',
      ]);
    });

    test(
      'addFile / updateFileContent / deleteFile round-trip through writes',
      () async {
        final service = InMemoryWorkspaceService(roots: const [_sandbox]);
        final notifier = ProjectNotifier(service);
        addTearDown(notifier.dispose);
        await notifier.refreshRoots();

        await notifier.addFile(
          const ProjectFileItem(
            path: '/todo.md',
            name: 'todo.md',
            isDirectory: false,
            sizeBytes: 0,
            content: '- [ ] one',
          ),
        );
        expect(service.calls, contains('writeFile:sandbox:todo.md'));
        expect(notifier.state.filesInCurrentDirectory.single.path, 'todo.md');
        expect(
          notifier.state.filesInCurrentDirectory.single.content,
          '- [ ] one',
        );

        await notifier.updateFileContent('todo.md', '- [x] one');
        expect(
          notifier.state.filesInCurrentDirectory.single.content,
          '- [x] one',
        );
        expect(notifier.state.filesInCurrentDirectory.single.sizeBytes, 9);

        notifier.pinDocument(
          const PinnedDoc(
            id: 'todo.md',
            path: 'todo.md',
            name: 'todo.md',
            mimeType: 'text/markdown',
            sizeBytes: 9,
            contentHash: 'deadbeef',
            pinnedAtMs: 1,
            estimatedTokens: 4,
          ),
        );
        expect(notifier.state.activeProject?.pinnedDocs.length, 1);
        expect(notifier.state.filesInCurrentDirectory.single.isPinned, isTrue);

        await notifier.deleteFile('todo.md');
        expect(service.calls, contains('delete:sandbox:todo.md'));
        expect(notifier.state.filesInCurrentDirectory, isEmpty);
        expect(notifier.state.activeProject?.pinnedDocs, isEmpty);
        expect(notifier.state.phase, isA<WorkspaceReady>());
      },
    );

    test(
      'typed WorkspaceError surfaces as WorkspaceFailed with the operation',
      () async {
        final service = InMemoryWorkspaceService(roots: const [_sandbox]);
        final notifier = ProjectNotifier(service);
        addTearDown(notifier.dispose);
        await notifier.refreshRoots();

        await notifier.deleteFile('missing.txt');
        final phase = notifier.state.phase;
        expect(phase, isA<WorkspaceFailed>());
        final failed = phase as WorkspaceFailed;
        expect(failed.operation, WorkspaceOperation.delete);
        expect(failed.error, isA<WorkspaceError>());
        expect(
          switch (failed.error as WorkspaceError) {
            WorkspaceError_NotFound(:final relPath) => relPath,
            _ => null,
          },
          'missing.txt',
        );
      },
    );

    test('selectProject with an unknown id records RootNotFound', () async {
      final service = InMemoryWorkspaceService(roots: const [_sandbox]);
      final notifier = ProjectNotifier(service);
      addTearDown(notifier.dispose);
      await notifier.refreshRoots();

      await notifier.selectProject('nope');
      expect(notifier.state.activeProject?.id, 'sandbox');
      expect(notifier.state.phase, isA<WorkspaceFailed>());
    });

    test(
      'pickAndRegisterFolder registers and activates the picked root',
      () async {
        final service = InMemoryWorkspaceService(
          roots: const [_sandbox],
          folderToPick: _granted,
        );
        final notifier = ProjectNotifier(service);
        addTearDown(notifier.dispose);
        await notifier.refreshRoots();

        await notifier.pickAndRegisterFolder();
        expect(notifier.state.projects.length, 2);
        expect(notifier.state.activeProject?.rootPath, _granted.pathOrUri);
        expect(notifier.state.activeProject?.writable, isFalse);
        expect(
          notifier.state.activeProject?.kind,
          WorkspaceRootKind.userGrantedFolder,
        );
      },
    );

    test('cancelled picker leaves the state untouched', () async {
      final service = InMemoryWorkspaceService(roots: const [_sandbox]);
      final notifier = ProjectNotifier(service);
      addTearDown(notifier.dispose);
      await notifier.refreshRoots();
      final callsBefore = service.calls.length;

      await notifier.pickAndRegisterFolder();
      expect(notifier.state.projects.length, 1);
      expect(service.calls.length, callsBefore + 1);
      expect(service.calls.last, 'pickAndRegisterFolder');
    });

    test(
      'unavailable service yields WorkspaceUnavailablePhase and no files',
      () async {
        const service = UnavailableWorkspaceService(
          WorkspaceUnavailableReason.webWorkerHasNoFilesystemApi,
        );
        final notifier = ProjectNotifier(service);
        addTearDown(notifier.dispose);
        await notifier.refreshRoots();

        final phase = notifier.state.phase;
        expect(phase, isA<WorkspaceUnavailablePhase>());
        expect(
          (phase as WorkspaceUnavailablePhase).reason,
          WorkspaceUnavailableReason.webWorkerHasNoFilesystemApi,
        );
        expect(notifier.state.projects, isEmpty);
        expect(notifier.state.activeProject, isNull);
        expect(notifier.state.filesInCurrentDirectory, isEmpty);
      },
    );
  });
}
