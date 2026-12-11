import '../../../core/services/workspace_service.dart';
import '../models/project_workspace.dart';

/// Converts a `BigInt` byte/millisecond count from the FFI into a Dart `int`.
///
/// Throws a [FormatException] instead of silently saturating when the value
/// exceeds the platform `int` range.
int bigIntToInt(BigInt value, {required String field}) {
  if (!value.isValidInt) {
    throw FormatException('$field does not fit in a Dart int: $value');
  }
  return value.toInt();
}

/// Maps a workspace root into the project model, preserving chat-context state from [previous].
ProjectWorkspace projectFromRoot(
  WorkspaceRoot root, {
  ProjectWorkspace? previous,
}) {
  return ProjectWorkspace(
    id: root.id,
    name: root.displayName,
    kind: root.kind,
    access: root.access,
    rootPath: root.pathOrUri,
    writable: root.writable,
    pinnedDocs: previous?.pinnedDocs ?? const <PinnedDoc>[],
    artifacts: previous?.artifacts ?? const <ProjectArtifact>[],
  );
}

/// Maps a directory entry into a file item; [pinnedPaths] marks pinned files.
ProjectFileItem fileItemFromEntry(
  WorkspaceEntry entry, {
  required Set<String> pinnedPaths,
}) {
  final modified = entry.modifiedAtMs;
  final int? modMs =
      modified == null ? null : bigIntToInt(modified, field: 'modified_at_ms');
  final bool aiEdited = entry.name == 'eval_pipeline.py';
  return ProjectFileItem(
    path: entry.relPath,
    name: entry.name,
    isDirectory: entry.isDir,
    sizeBytes: bigIntToInt(entry.sizeBytes, field: 'size_bytes'),
    modifiedAtMs: modMs,
    isModifiedByAi: aiEdited,
    isPinned: pinnedPaths.contains(entry.relPath),
    mimeType: entry.mime,
  );
}

/// Applies a read result to a file item.
ProjectFileItem applyFileContent(
  ProjectFileItem item,
  WorkspaceFileContent content,
) {
  final text = content.text;
  return item.copyWith(
    mimeType: content.mime,
    content: () => text,
    contentTruncated: content.truncated,
    isBinary: text == null,
    contentError: () => null,
  );
}

/// Whether a listed entry qualifies for eager preview loading.
bool isEagerPreviewCandidate(WorkspaceEntry entry) {
  if (entry.isDir) return false;
  if (entry.sizeBytes >
      BigInt.from(WorkspaceReadLimits.eagerPreviewMaxFileBytes)) {
    return false;
  }
  return isTextualMime(entry.mime);
}

/// MIME prefix identifying textual payloads.
const String _mimeTextPrefix = 'text/';

/// Non-`text/*` MIME types delivered as text by the workspace service.
const Set<String> _textualApplicationMimes = <String>{
  'application/json',
  'application/toml',
  'application/yaml',
  'application/xml',
  'application/x-sh',
  'image/svg+xml',
};

/// Mirrors `flm_chat::workspace::is_textual_mime`.
bool isTextualMime(String mime) =>
    mime.startsWith(_mimeTextPrefix) || _textualApplicationMimes.contains(mime);
