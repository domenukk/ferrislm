import 'dart:io';

const String _virtualWorkspacePrefix = '/workspace';

/// Checks whether [cwd] is a real host directory containing any entry in [candidateNames].
bool hostDirectoryContainsPythonVenv(String cwd, List<String> candidateNames) {
  final String trimmed = cwd.trim();
  if (trimmed.isEmpty ||
      trimmed == _virtualWorkspacePrefix ||
      trimmed.startsWith('$_virtualWorkspacePrefix/')) {
    return false;
  }
  try {
    final Directory root = Directory(trimmed);
    if (!root.existsSync()) {
      return false;
    }
    final String sep = Platform.pathSeparator;
    final String normalized = trimmed.endsWith(sep)
        ? trimmed.substring(0, trimmed.length - 1)
        : trimmed;
    for (final String name in candidateNames) {
      if (Directory('$normalized$sep$name').existsSync()) {
        return true;
      }
    }
  } on FileSystemException {
    return false;
  }
  return false;
}
