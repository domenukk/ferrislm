import '../models/project_workspace.dart';

/// Computed line additions and deletions between two text buffers.
class ProjectDiffStats {
  final int linesAdded;
  final int linesRemoved;

  const ProjectDiffStats({
    required this.linesAdded,
    required this.linesRemoved,
  });
}

/// Pure coordinator responsible for workspace file revision derivation,
/// line-level diff accounting, and Jujutsu change ID tracking.
class ProjectFileRevisionCoordinator {
  const ProjectFileRevisionCoordinator._();

  /// Calculates added and removed lines between [oldText] and [newText].
  static ProjectDiffStats computeDiffStats(String oldText, String newText) {
    final List<String> oldLines =
        oldText.isEmpty ? const <String>[] : oldText.split('\n');
    final List<String> newLines =
        newText.isEmpty ? const <String>[] : newText.split('\n');
    final Set<String> oldSet = oldLines.toSet();
    final Set<String> newSet = newLines.toSet();

    final int added = newLines.where((line) => !oldSet.contains(line)).length;
    final int removed = oldLines.where((line) => !newSet.contains(line)).length;

    return ProjectDiffStats(
      linesAdded:
          added > 0 ? added : (newText.isNotEmpty && oldText.isEmpty ? 1 : 0),
      linesRemoved: removed,
    );
  }

  /// Constructs the initial (v1) [FileRevisionEntry] for a newly created file.
  static FileRevisionEntry createInitialRevision({
    required String relPath,
    required String text,
    required int createdMs,
    required int sizeBytes,
    required WorkspaceRevisionAuthor author,
    String? summary,
    bool isModifiedByAi = false,
  }) {
    final int linesAdded = text.isEmpty ? 0 : text.split('\n').length;
    final String effectiveSummary = summary ??
        (isModifiedByAi
            ? 'Created by AI Agent ($relPath)'
            : 'Created $relPath');

    return FileRevisionEntry(
      version: 1,
      timestampMs: createdMs,
      author: author,
      summary: effectiveSummary,
      sizeBytes: sizeBytes,
      linesAdded: linesAdded,
      linesRemoved: 0,
      contentSnapshot: text,
      jjChangeId: FileRevisionEntry.deriveJjChangeId(relPath, 1),
      jjCommitId: FileRevisionEntry.deriveJjHexId(
        '$relPath:$createdMs',
        1,
        salt: 0x101,
      ),
      jjOperationId: FileRevisionEntry.deriveJjHexId(
        '$relPath:$createdMs',
        1,
        salt: 0x202,
      ),
    );
  }

  /// Constructs an initial [FileRevisionEntry] for files imported from a cloned repository.
  static FileRevisionEntry createClonedRepositoryRevision({
    required String relPath,
    required String repoName,
    required String text,
    required int timestampMs,
    required int sizeBytes,
  }) {
    return FileRevisionEntry(
      version: 1,
      timestampMs: timestampMs,
      author: WorkspaceRevisionAuthor.user,
      summary: 'Cloned via jj git clone ($repoName)',
      sizeBytes: sizeBytes,
      linesAdded: text.isEmpty ? 0 : text.split('\n').length,
      linesRemoved: 0,
      contentSnapshot: text,
      jjChangeId: FileRevisionEntry.deriveJjChangeId(relPath, 1),
      jjCommitId: FileRevisionEntry.deriveJjHexId(
        '$relPath:$timestampMs',
        1,
        salt: 0x101,
      ),
      jjOperationId: FileRevisionEntry.deriveJjHexId(
        '$relPath:$timestampMs',
        1,
        salt: 0x202,
      ),
    );
  }

  /// Produces an updated [ProjectFileItem] after writing [newContent], deriving the
  /// next version number, line diff statistics, and Jujutsu revision ledger entry.
  static ProjectFileItem applyRevisionToItem({
    required ProjectFileItem item,
    required String newContent,
    required int newSizeBytes,
    required int modifiedMs,
    required WorkspaceRevisionAuthor author,
    String? summary,
  }) {
    final List<FileRevisionEntry> priorHistory = item.effectiveHistory
        .map(
          (rev) => rev.version == item.latestVersion &&
                  rev.contentSnapshot == null &&
                  item.content != null
              ? FileRevisionEntry(
                  version: rev.version,
                  timestampMs: rev.timestampMs,
                  author: rev.author,
                  summary: rev.summary,
                  sizeBytes: rev.sizeBytes,
                  linesAdded: rev.linesAdded,
                  linesRemoved: rev.linesRemoved,
                  contentSnapshot: item.content,
                  jjChangeId: rev.jjChangeId,
                  jjCommitId: rev.jjCommitId,
                  jjOperationId: rev.jjOperationId,
                )
              : rev,
        )
        .toList(growable: false);

    final ProjectDiffStats stats =
        computeDiffStats(item.content ?? '', newContent);
    final int nextVersion = item.latestVersion + 1;

    final FileRevisionEntry nextEntry = FileRevisionEntry(
      version: nextVersion,
      timestampMs: modifiedMs,
      author: author,
      summary: summary ?? 'Edited ${item.name} in workbench',
      sizeBytes: newSizeBytes,
      linesAdded: stats.linesAdded,
      linesRemoved: stats.linesRemoved,
      contentSnapshot: newContent,
      jjChangeId: FileRevisionEntry.deriveJjChangeId(item.path, nextVersion),
      jjCommitId: FileRevisionEntry.deriveJjHexId(
        '${item.path}:$modifiedMs',
        nextVersion,
        salt: 0x101,
      ),
      jjOperationId: FileRevisionEntry.deriveJjHexId(
        '${item.path}:$modifiedMs',
        nextVersion,
        salt: 0x202,
      ),
    );

    return item.copyWith(
      content: () => newContent,
      contentTruncated: false,
      isBinary: false,
      contentError: () => null,
      sizeBytes: newSizeBytes,
      createdAtMs: () => item.effectiveCreatedAtMs,
      modifiedAtMs: () => modifiedMs,
      isModifiedByAi:
          author == WorkspaceRevisionAuthor.aiAgent || item.isModifiedByAi,
      history: <FileRevisionEntry>[nextEntry, ...priorHistory],
    );
  }
}
