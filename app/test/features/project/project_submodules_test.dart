import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/providers/project_directory_index_coordinator.dart';
import 'package:ferrislm_app/src/features/project/providers/project_file_revision_coordinator.dart';
import 'package:ferrislm_app/src/features/project/providers/project_pins_and_artifacts_coordinator.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact_kind.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('ProjectFileRevisionCoordinator', () {
    test('computeDiffStats computes added and removed lines accurately', () {
      final statsEmpty =
          ProjectFileRevisionCoordinator.computeDiffStats('', '');
      expect(statsEmpty.linesAdded, equals(0));
      expect(statsEmpty.linesRemoved, equals(0));

      final statsNew =
          ProjectFileRevisionCoordinator.computeDiffStats('', 'line 1\nline 2');
      expect(statsNew.linesAdded, equals(2));
      expect(statsNew.linesRemoved, equals(0));

      final statsModified = ProjectFileRevisionCoordinator.computeDiffStats(
        'line 1\nline 2\nline 3',
        'line 1\nmodified line 2\nline 3\nline 4',
      );
      expect(statsModified.linesAdded, equals(2));
      expect(statsModified.linesRemoved, equals(1));
    });

    test(
        'createInitialRevision derives version 1 and deterministic Jujutsu IDs',
        () {
      final initial = ProjectFileRevisionCoordinator.createInitialRevision(
        relPath: 'src/main.rs',
        text: 'fn main() {}',
        createdMs: 1700000000000,
        sizeBytes: 12,
        author: WorkspaceRevisionAuthor.user,
        summary: 'Initial commit',
      );

      expect(initial.version, equals(1));
      expect(initial.timestampMs, equals(1700000000000));
      expect(initial.author, equals(WorkspaceRevisionAuthor.user));
      expect(initial.summary, equals('Initial commit'));
      expect(initial.sizeBytes, equals(12));
      expect(initial.linesAdded, equals(1));
      expect(initial.linesRemoved, equals(0));
      expect(initial.contentSnapshot, equals('fn main() {}'));
      expect(initial.jjChangeId, isNotEmpty);
      expect(initial.jjCommitId, isNotEmpty);
      expect(initial.jjOperationId, isNotEmpty);
    });

    test('createClonedRepositoryRevision formats summary with repository name',
        () {
      final rev = ProjectFileRevisionCoordinator.createClonedRepositoryRevision(
        relPath: 'README.md',
        repoName: 'my-project',
        text: '# My Project',
        timestampMs: 1700000005000,
        sizeBytes: 12,
      );

      expect(rev.version, equals(1));
      expect(rev.summary, equals('Cloned via jj git clone (my-project)'));
      expect(rev.contentSnapshot, equals('# My Project'));
    });

    test(
        'applyRevisionToItem increments version, calculates diff, and prepends history',
        () {
      final initialRev = ProjectFileRevisionCoordinator.createInitialRevision(
        relPath: 'README.md',
        text: 'Hello World',
        createdMs: 1700000000000,
        sizeBytes: 11,
        author: WorkspaceRevisionAuthor.user,
      );

      final item = ProjectFileItem(
        name: 'README.md',
        path: 'README.md',
        isDirectory: false,
        sizeBytes: 11,
        content: 'Hello World',
        history: <FileRevisionEntry>[initialRev],
      );

      final updated = ProjectFileRevisionCoordinator.applyRevisionToItem(
        item: item,
        newContent: 'Hello World\nNew Line Added',
        newSizeBytes: 26,
        modifiedMs: 1700000010000,
        author: WorkspaceRevisionAuthor.aiAgent,
        summary: 'Added new line via agent',
      );

      expect(updated.latestVersion, equals(2));
      expect(updated.content, equals('Hello World\nNew Line Added'));
      expect(updated.sizeBytes, equals(26));
      expect(updated.isModifiedByAi, isTrue);
      expect(updated.history.length, equals(2));
      expect(updated.history.first.version, equals(2));
      expect(updated.history.first.summary, equals('Added new line via agent'));
      expect(updated.history.first.linesAdded, equals(1));
      expect(updated.history.first.linesRemoved, equals(0));
    });
  });

  group('ProjectPinsAndArtifactsCoordinator', () {
    const project = ProjectWorkspace(
      id: 'proj-1',
      name: 'Test Project',
      kind: WorkspaceRootKind.sandboxWorkspace,
      access: WorkspaceRootAccess.nativeFs,
      rootPath: '/workspace/test',
      writable: true,
    );

    test('pinDocument adds new document and prevents duplicate pins', () {
      const doc1 = PinnedDoc(
        id: 'doc-1',
        name: 'Architecture',
        path: 'docs/arch.md',
        mimeType: 'text/markdown',
        sizeBytes: 100,
        contentHash: 'hash1',
        pinnedAtMs: 1700000000000,
      );
      final updated =
          ProjectPinsAndArtifactsCoordinator.pinDocument(project, doc1);

      expect(updated.pinnedDocs.length, equals(1));
      expect(updated.pinnedDocs.first.id, equals('doc-1'));

      final duplicate =
          ProjectPinsAndArtifactsCoordinator.pinDocument(updated, doc1);
      expect(identical(duplicate, updated), isTrue);
    });

    test('unpinDocument removes pinned doc by ID or path', () {
      const doc1 = PinnedDoc(
        id: 'doc-1',
        name: 'Doc 1',
        path: 'docs/doc1.md',
        mimeType: 'text/plain',
        sizeBytes: 50,
        contentHash: 'hash1',
        pinnedAtMs: 1700000000000,
      );
      const doc2 = PinnedDoc(
        id: 'doc-2',
        name: 'Doc 2',
        path: 'docs/doc2.md',
        mimeType: 'text/plain',
        sizeBytes: 60,
        contentHash: 'hash2',
        pinnedAtMs: 1700000001000,
      );
      var proj = ProjectPinsAndArtifactsCoordinator.pinDocument(project, doc1);
      proj = ProjectPinsAndArtifactsCoordinator.pinDocument(proj, doc2);
      expect(proj.pinnedDocs.length, equals(2));

      final afterRemove = ProjectPinsAndArtifactsCoordinator.unpinDocument(
          proj, 'docs/doc1.md');
      expect(afterRemove.pinnedDocs.length, equals(1));
      expect(afterRemove.pinnedDocs.first.id, equals('doc-2'));
    });

    test('addArtifact appends new artifact to project collection', () {
      const artifact = ProjectArtifact(
        id: 'art-1',
        title: 'Plan',
        kind: ArtifactKind.document,
        version: 1,
        parentTurnId: 'turn-1',
        createdAtMs: 1700000000000,
        tokenCount: 120,
        previewSnippet: 'Step 1: Do work',
      );
      final updated =
          ProjectPinsAndArtifactsCoordinator.addArtifact(project, artifact);
      expect(updated.artifacts.length, equals(1));
      expect(updated.artifacts.first.id, equals('art-1'));
    });

    test('updateFilePinnedStatus updates only matching items', () {
      const item1 = ProjectFileItem(
        name: 'a.txt',
        path: 'a.txt',
        isDirectory: false,
        sizeBytes: 10,
      );
      const item2 = ProjectFileItem(
        name: 'b.txt',
        path: 'b.txt',
        isDirectory: false,
        sizeBytes: 20,
      );

      final updated = ProjectPinsAndArtifactsCoordinator.updateFilePinnedStatus(
        <ProjectFileItem>[item1, item2],
        'a.txt',
        true,
      );

      expect(updated[0].isPinned, isTrue);
      expect(updated[1].isPinned, isFalse);
    });

    test('updateProjectInList updates target project in collection', () {
      final p1 = project.copyWith(name: 'Original Name');
      const p2 = ProjectWorkspace(
        id: 'proj-2',
        name: 'Other',
        kind: WorkspaceRootKind.sandboxWorkspace,
        access: WorkspaceRootAccess.nativeFs,
        rootPath: '/other',
        writable: true,
      );
      final updatedP1 = p1.copyWith(name: 'Updated Name');

      final result = ProjectPinsAndArtifactsCoordinator.updateProjectInList(
        <ProjectWorkspace>[p1, p2],
        updatedP1,
      );

      expect(result.first.name, equals('Updated Name'));
      expect(result.last.name, equals('Other'));
    });
  });

  group('ProjectDirectoryIndexCoordinator', () {
    test('mergeEntryWithCache preserves history and content when size matches',
        () {
      final entry = WorkspaceEntry(
        name: 'lib.rs',
        relPath: 'src/lib.rs',
        isDir: false,
        sizeBytes: BigInt.from(42),
        modifiedAtMs: BigInt.from(1700000000000),
        mime: 'text/x-rust',
      );

      const cached = ProjectFileItem(
        name: 'lib.rs',
        path: 'src/lib.rs',
        isDirectory: false,
        sizeBytes: 42,
        modifiedAtMs: 1700000000000,
        content: 'pub fn test() {}',
        isModifiedByAi: true,
        createdAtMs: 1699999000000,
        history: <FileRevisionEntry>[
          FileRevisionEntry(
            version: 1,
            timestampMs: 1699999000000,
            author: WorkspaceRevisionAuthor.aiAgent,
            summary: 'Initial',
            sizeBytes: 42,
            linesAdded: 1,
            linesRemoved: 0,
            contentSnapshot: 'pub fn test() {}',
          ),
        ],
      );

      final merged = ProjectDirectoryIndexCoordinator.mergeEntryWithCache(
        entry,
        cached,
        const <String>{'src/lib.rs'},
      );

      expect(merged.isPinned, isTrue);
      expect(merged.isModifiedByAi, isTrue);
      expect(merged.createdAtMs, equals(1699999000000));
      expect(merged.content, equals('pub fn test() {}'));
      expect(merged.history.length, equals(1));
    });

    test('collectAllLoadedItems collects non-dir entries', () {
      const item1 = ProjectFileItem(
        name: 'a.txt',
        path: 'a.txt',
        isDirectory: false,
        sizeBytes: 10,
        content: 'Content A',
      );
      const item2 = ProjectFileItem(
        name: 'b.txt',
        path: 'b.txt',
        isDirectory: false,
        sizeBytes: 20,
        content: 'Content B',
      );
      const dirItem = ProjectFileItem(
        name: 'docs',
        path: 'docs',
        isDirectory: true,
        sizeBytes: 0,
      );

      final loadedContent = <String, ProjectFileItem>{
        'root:a.txt': item1,
        'root:docs': dirItem,
      };
      final currentFiles = <ProjectFileItem>[item1, item2];

      final allItems = ProjectDirectoryIndexCoordinator.collectAllLoadedItems(
        loadedContent,
        currentFiles,
      );

      expect(allItems.length, equals(2));
      expect(allItems.any((item) => item.isDirectory), isFalse);
      expect(allItems.firstWhere((i) => i.path == 'a.txt').content,
          equals('Content A'));
      expect(allItems.firstWhere((i) => i.path == 'b.txt').content,
          equals('Content B'));
    });
  });
}
