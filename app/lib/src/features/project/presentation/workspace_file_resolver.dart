import '../models/project_workspace.dart';
import '../providers/project_provider.dart';

/// Pure resolution utility to map a selected file path string to a loaded [ProjectFileItem].
class WorkspaceFileResolver {
  const WorkspaceFileResolver._();

  static const String _pathSeparator = '/';
  static const String _currentDirSegment = '.';
  static const String _parentDirSegment = '..';
  static const String _readmeFileNameLower = 'readme.md';
  static const String _markdownExtensionLower = '.md';

  /// Normalizes [rawPath] by stripping leading/intermediate `./` segments and rejecting `..`.
  static String normalizeRelativePath(String rawPath) {
    final List<String> rawSegments = rawPath
        .trim()
        .split(_pathSeparator)
        .where((String s) => s.isNotEmpty)
        .toList();
    if (rawSegments.contains(_parentDirSegment)) {
      return '';
    }
    return rawSegments
        .where((String s) => s != _currentDirSegment)
        .join(_pathSeparator);
  }

  /// Resolves [selectedPath] against [projectState] or queries [notifier] for deep loaded files.
  ///
  /// If [allowAutoSelectReadme] is true and no file is explicitly selected, auto-selects
  /// `README.md`, any markdown document, or the first non-directory file.
  static ProjectFileItem? resolve({
    required ProjectState projectState,
    required ProjectNotifier notifier,
    String? selectedPath,
    bool allowAutoSelectReadme = false,
  }) {
    if (selectedPath != null && selectedPath.isNotEmpty) {
      final String normalizedRel = normalizeRelativePath(selectedPath);
      if (normalizedRel.isEmpty) {
        return null;
      }
      final String baseLower = normalizedRel
              .split(_pathSeparator)
              .where((String s) => s.isNotEmpty)
              .lastOrNull
              ?.toLowerCase() ??
          normalizedRel.toLowerCase();

      for (final ProjectFileItem f in projectState.currentFiles) {
        if (!f.isDirectory &&
            (f.path == selectedPath ||
                f.path == '$_pathSeparator$selectedPath' ||
                f.path == normalizedRel ||
                f.path == '$_pathSeparator$normalizedRel' ||
                normalizeRelativePath(f.path) == normalizedRel)) {
          return f;
        }
      }
      final ProjectFileItem? exactLoaded =
          notifier.findLoadedFile(normalizedRel) ??
              notifier.findLoadedFile(selectedPath);
      if (exactLoaded != null && !exactLoaded.isDirectory) {
        return exactLoaded;
      }

      for (final ProjectFileItem f in notifier.allLoadedFileItems) {
        if (!f.isDirectory && normalizeRelativePath(f.path) == normalizedRel) {
          return f;
        }
      }

      if (!normalizedRel.contains(_pathSeparator)) {
        for (final ProjectFileItem f in projectState.currentFiles) {
          if (!f.isDirectory && f.name.toLowerCase() == baseLower) {
            return f;
          }
        }
        for (final ProjectFileItem f in notifier.allLoadedFileItems) {
          if (!f.isDirectory && f.name.toLowerCase() == baseLower) {
            return f;
          }
        }
      }
      return null;
    }

    if (allowAutoSelectReadme) {
      for (final ProjectFileItem f in projectState.currentFiles) {
        if (!f.isDirectory && f.path.toLowerCase() == _readmeFileNameLower) {
          return f;
        }
      }
      for (final ProjectFileItem f in projectState.currentFiles) {
        if (!f.isDirectory &&
            f.path.toLowerCase().endsWith(_markdownExtensionLower)) {
          return f;
        }
      }
      for (final ProjectFileItem f in projectState.currentFiles) {
        if (!f.isDirectory) {
          return f;
        }
      }
    }
    return null;
  }
}
