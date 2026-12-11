import '../models/project_workspace.dart';

/// Pure coordinator responsible for managing pinned documents, project artifacts,
/// and workspace-level file pin status synchronization.
class ProjectPinsAndArtifactsCoordinator {
  const ProjectPinsAndArtifactsCoordinator._();

  /// Pins [doc] to [project], returning an updated [ProjectWorkspace].
  ///
  /// Returns [project] unchanged if a document with matching ID or path is already pinned.
  static ProjectWorkspace pinDocument(ProjectWorkspace project, PinnedDoc doc) {
    if (project.pinnedDocs.any((d) => d.id == doc.id || d.path == doc.path)) {
      return project;
    }
    final List<PinnedDoc> updatedDocs = List<PinnedDoc>.from(project.pinnedDocs)
      ..add(doc);
    return project.copyWith(pinnedDocs: updatedDocs);
  }

  /// Unpins [docIdOrPath] from [project], returning an updated [ProjectWorkspace].
  static ProjectWorkspace unpinDocument(
      ProjectWorkspace project, String docIdOrPath) {
    final List<PinnedDoc> updatedDocs = project.pinnedDocs
        .where((d) => d.id != docIdOrPath && d.path != docIdOrPath)
        .toList(growable: false);
    return project.copyWith(pinnedDocs: updatedDocs);
  }

  /// Adds [artifact] to [project], returning an updated [ProjectWorkspace].
  static ProjectWorkspace addArtifact(
    ProjectWorkspace project,
    ProjectArtifact artifact,
  ) {
    final List<ProjectArtifact> updatedArtifacts =
        List<ProjectArtifact>.from(project.artifacts)..add(artifact);
    return project.copyWith(artifacts: updatedArtifacts);
  }

  /// Updates the `isPinned` state of file items matching [path] in [files].
  static List<ProjectFileItem> updateFilePinnedStatus(
    List<ProjectFileItem> files,
    String path,
    bool isPinned,
  ) {
    return files
        .map(
          (item) =>
              item.path == path ? item.copyWith(isPinned: isPinned) : item,
        )
        .toList(growable: false);
  }

  /// Replaces or updates [updated] in [projects] by matching project ID.
  static List<ProjectWorkspace> updateProjectInList(
    List<ProjectWorkspace> projects,
    ProjectWorkspace updated,
  ) {
    return projects
        .map((p) => p.id == updated.id ? updated : p)
        .toList(growable: false);
  }
}
