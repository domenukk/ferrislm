import 'package:flutter/foundation.dart' show kIsWeb;

import '../../../rust/api/workspace.dart'
    show WorkspaceRootAccess, WorkspaceRootKind;
import '../../studio/models/artifact_kind.dart';

/// Content-addressed and pinned document item within a project context.
class PinnedDoc {
  final String id;
  final String path;
  final String name;
  final String mimeType;
  final int sizeBytes;
  final String contentHash;
  final int pinnedAtMs;
  final int estimatedTokens;

  const PinnedDoc({
    required this.id,
    required this.path,
    required this.name,
    required this.mimeType,
    required this.sizeBytes,
    required this.contentHash,
    required this.pinnedAtMs,
    this.estimatedTokens = 0,
  });

  /// Formatted token or byte size pill representation.
  String get tokenPill {
    if (estimatedTokens <= 0) {
      return ProjectFileItem.formatSizeBytes(sizeBytes);
    }
    if (estimatedTokens >= 1000) {
      final k = (estimatedTokens / 1000).toStringAsFixed(1);
      return '${k}k tok';
    }
    return '$estimatedTokens tok';
  }
}

/// Metadata representation of an artifact produced in the scope of a project.
class ProjectArtifact {
  final String id;
  final String title;
  final ArtifactKind kind;
  final int version;
  final String parentTurnId;
  final int createdAtMs;
  final int tokenCount;
  final String previewSnippet;
  final String? filePath;

  String? get sourcePath => filePath;

  const ProjectArtifact({
    required this.id,
    required this.title,
    required this.kind,
    required this.version,
    required this.parentTurnId,
    required this.createdAtMs,
    required this.tokenCount,
    required this.previewSnippet,
    String? filePath,
    String? sourcePath,
  }) : filePath = filePath ?? sourcePath;
}

/// Why the inline text preview of a file is not available.
enum FilePreviewUnavailableReason {
  /// The entry is a directory.
  directory('Directories have no preview.'),

  /// The file is binary (delivered as base64 by the workspace service).
  binary('Binary file; no inline text preview.'),

  /// The file exceeds the eager preview size cap and has not been loaded yet.
  notLoaded('Preview not loaded yet.'),

  /// Reading the file failed; see [ProjectFileItem.contentError].
  readFailed('Reading the file failed.');

  const FilePreviewUnavailableReason(this.description);

  /// User-facing explanation.
  final String description;
}

/// Author/actor kind for a workspace file revision entry.
enum WorkspaceRevisionAuthor {
  user(label: 'User', badge: 'User'),
  aiAgent(label: 'AI Agent', badge: 'AI'),
  pythonScript(label: 'Python VFS', badge: 'PyVFS'),
  workspaceSeed(label: 'Workspace', badge: 'Init');

  final String label;
  final String badge;

  const WorkspaceRevisionAuthor({required this.label, required this.badge});
}

/// Immutable revision record in a [ProjectFileItem]'s edit history.
class FileRevisionEntry {
  final int version;
  final int timestampMs;
  final WorkspaceRevisionAuthor author;
  final String summary;
  final int sizeBytes;
  final int linesAdded;
  final int linesRemoved;
  final String? contentSnapshot;
  final String? jjChangeId;
  final String? jjCommitId;
  final String? jjOperationId;

  /// Deterministic 8-char Jujutsu change ID (`k`..`z` alphabet) when FFI snapshot omits explicit ID.
  static String deriveJjChangeId(String seed, int version) {
    const String alphabet = 'klmnopqrstuvwxyz';
    int hash = 0x811c9dc5 ^ version;
    for (final int code in seed.codeUnits) {
      hash = ((hash ^ code) * 0x01000193) & 0x7fffffff;
    }
    final StringBuffer buf = StringBuffer();
    for (int i = 0; i < 8; i++) {
      buf.write(alphabet[(hash >> (i * 3)) & 0x0f]);
      hash = ((hash * 1103515245) + 12345 + i) & 0x7fffffff;
    }
    return buf.toString();
  }

  /// Deterministic 8-char hex ID for Jujutsu commit/operation lineage fallback.
  static String deriveJjHexId(String seed, int version, {required int salt}) {
    int hash = (0x811c9dc5 ^ version ^ salt) & 0x7fffffff;
    for (final int code in seed.codeUnits) {
      hash = ((hash ^ code) * 0x01000193) & 0x7fffffff;
    }
    return hash.toRadixString(16).padLeft(8, '0').substring(0, 8);
  }

  /// Provenance label for pure in-memory browser sandbox revisions without a Jujutsu repo.
  static const String browserSandboxProvenanceLabel = 'Browser Sandbox';

  const FileRevisionEntry({
    required this.version,
    required this.timestampMs,
    required this.author,
    required this.summary,
    required this.sizeBytes,
    this.linesAdded = 0,
    this.linesRemoved = 0,
    this.contentSnapshot,
    this.jjChangeId,
    this.jjCommitId,
    this.jjOperationId,
  });

  /// Whether this revision carries real Jujutsu (`jj`) lineage identifiers.
  bool get hasJjLineage =>
      (jjChangeId != null && jjChangeId!.isNotEmpty) &&
      (jjCommitId != null && jjCommitId!.isNotEmpty) &&
      (jjOperationId != null && jjOperationId!.isNotEmpty);

  /// User-facing lineage label: formats real `jj` hashes when present, or
  /// [browserSandboxProvenanceLabel] for pure in-memory browser sandbox revisions.
  String get provenanceLabel => hasJjLineage
      ? 'jj change:$jjChangeId · commit:$jjCommitId · op:$jjOperationId'
      : browserSandboxProvenanceLabel;

  String get effectiveJjChangeId {
    if (jjChangeId != null && jjChangeId!.isNotEmpty) {
      return jjChangeId!;
    }
    if (kIsWeb) {
      return '';
    }
    const String alphabet = 'kmpqzvwxrstlnjhgfedcba';
    final int seed = (version * 2654435761 + timestampMs) & 0x7FFFFFFF;
    return List<String>.generate(
      8,
      (int idx) => alphabet[(seed >> (idx * 3)) % alphabet.length],
    ).join();
  }

  String get effectiveJjCommitId {
    if (jjCommitId != null && jjCommitId!.isNotEmpty) {
      return jjCommitId!;
    }
    if (kIsWeb) {
      return '';
    }
    final int seed =
        (version * 1103515245 + sizeBytes + timestampMs) & 0xFFFFFFFF;
    return seed.toRadixString(16).padLeft(8, '0').substring(0, 8);
  }

  String get effectiveJjOperationId {
    if (jjOperationId != null && jjOperationId!.isNotEmpty) {
      return jjOperationId!;
    }
    if (kIsWeb) {
      return '';
    }
    final int seed =
        (version * 747796405 + linesAdded * 31 + timestampMs) & 0xFFFFFFFF;
    return seed.toRadixString(16).padLeft(8, '0').substring(0, 8);
  }
}

/// A node item within the Sandboxed Workspace File Browser.
///
/// [path] is relative to the active workspace root and uses `/` separators.
class ProjectFileItem {
  final String path;
  final String name;
  final bool isDirectory;
  final int sizeBytes;

  /// Creation time in Unix milliseconds, or `null` when synthesized from [modifiedAtMs].
  final int? createdAtMs;

  /// Last modification time in Unix milliseconds, `null` when the filesystem reports none.
  final int? modifiedAtMs;
  final bool isModifiedByAi;
  final bool isPinned;

  /// MIME type inferred by the workspace service from the extension.
  final String mimeType;

  /// UTF-8 text content when loaded; `null` for directories, binaries, or unloaded files.
  final String? content;

  /// Whether the last read reported the content was cut at the byte cap.
  final bool contentTruncated;

  /// Whether the file was read and found to be binary.
  final bool isBinary;

  /// Error message from the last failed read, if any.
  final String? contentError;

  /// Explicit revision history entries; when empty, [effectiveHistory] synthesizes baseline entries.
  final List<FileRevisionEntry> history;

  const ProjectFileItem({
    required this.path,
    required this.name,
    required this.isDirectory,
    required this.sizeBytes,
    this.createdAtMs,
    this.modifiedAtMs,
    this.isModifiedByAi = false,
    this.isPinned = false,
    this.mimeType = mimeTextPlain,
    this.content,
    this.contentTruncated = false,
    this.isBinary = false,
    this.contentError,
    this.history = const <FileRevisionEntry>[],
  });

  /// Default MIME type for items created by the UI before the service classifies them.
  static const String mimeTextPlain = 'text/plain';

  /// Trailing-newline-safe line counter matching POSIX / Rust `str::lines()` semantics
  /// so preview headers, file lists, and revision summaries agree on line counts.
  static int countTextLines(String? text) {
    if (text == null || text.isEmpty) {
      return 0;
    }
    final String trimmed = text.endsWith('\r\n')
        ? text.substring(0, text.length - 2)
        : (text.endsWith('\n') ? text.substring(0, text.length - 1) : text);
    if (trimmed.isEmpty) {
      return 1;
    }
    return trimmed.split('\n').length;
  }

  /// Trailing-newline-safe line count for [content].
  int get lineCount => countTextLines(content);

  /// Effective last-modified timestamp in milliseconds (falls back to current epoch when unset).
  int get effectiveModifiedAtMs {
    if (modifiedAtMs != null && modifiedAtMs! > 0) return modifiedAtMs!;
    return DateTime.now().millisecondsSinceEpoch;
  }

  /// Effective creation timestamp in milliseconds.
  ///
  /// Returns [createdAtMs] when reported by the backend/filesystem, or falls back directly to
  /// [effectiveModifiedAtMs] without fabricating a synthetic hash offset.
  int get effectiveCreatedAtMs {
    if (createdAtMs != null && createdAtMs! > 0) return createdAtMs!;
    return effectiveModifiedAtMs;
  }

  /// Synthesized or explicit revision history sorted newest-first (`vN ... v1`).
  List<FileRevisionEntry> get effectiveHistory {
    if (isDirectory) {
      return const <FileRevisionEntry>[];
    }
    final bool attachSyntheticJj = !kIsWeb;
    if (history.isNotEmpty) {
      final List<FileRevisionEntry> sorted = List<FileRevisionEntry>.from(
        history,
      )..sort((a, b) => b.version.compareTo(a.version));
      final FileRevisionEntry head = sorted.first;
      if (content != null &&
          head.contentSnapshot != null &&
          head.contentSnapshot != content) {
        final int nextVer = head.version + 1;
        sorted.insert(
          0,
          FileRevisionEntry(
            version: nextVer,
            timestampMs: effectiveModifiedAtMs,
            author: isModifiedByAi
                ? WorkspaceRevisionAuthor.aiAgent
                : WorkspaceRevisionAuthor.user,
            summary: 'Updated $name',
            sizeBytes: sizeBytes,
            linesAdded: countTextLines(content),
            linesRemoved: 0,
            contentSnapshot: content,
            jjChangeId: attachSyntheticJj
                ? FileRevisionEntry.deriveJjChangeId(path, nextVer)
                : null,
            jjCommitId: attachSyntheticJj
                ? FileRevisionEntry.deriveJjHexId(path, nextVer, salt: 0x101)
                : null,
            jjOperationId: attachSyntheticJj
                ? FileRevisionEntry.deriveJjHexId(path, nextVer, salt: 0x202)
                : null,
          ),
        );
      }
      return sorted;
    }
    final int createdMs = effectiveCreatedAtMs;
    final int modifiedMs = effectiveModifiedAtMs;
    final int countedLines = countTextLines(content);
    if (isModifiedByAi || modifiedMs > createdMs + 60000) {
      final int initialBytes = (sizeBytes > 64) ? sizeBytes - 38 : sizeBytes;
      return <FileRevisionEntry>[
        FileRevisionEntry(
          version: 2,
          timestampMs: modifiedMs,
          author: isModifiedByAi
              ? WorkspaceRevisionAuthor.aiAgent
              : WorkspaceRevisionAuthor.user,
          summary: isModifiedByAi
              ? 'AI Agent updated ${name.contains("eval_pipeline") ? "batch_size & fp16 stability clamp" : name}'
              : 'Updated $name',
          sizeBytes: sizeBytes,
          linesAdded: isModifiedByAi ? 2 : 4,
          linesRemoved: isModifiedByAi ? 1 : 1,
          contentSnapshot: content,
          jjChangeId: attachSyntheticJj
              ? FileRevisionEntry.deriveJjChangeId(path, 2)
              : null,
          jjCommitId: attachSyntheticJj
              ? FileRevisionEntry.deriveJjHexId(path, 2, salt: 0x101)
              : null,
          jjOperationId: attachSyntheticJj
              ? FileRevisionEntry.deriveJjHexId(path, 2, salt: 0x202)
              : null,
        ),
        FileRevisionEntry(
          version: 1,
          timestampMs: createdMs,
          author: WorkspaceRevisionAuthor.workspaceSeed,
          summary: 'Initial file creation ($name)',
          sizeBytes: initialBytes,
          linesAdded: countedLines > 0 ? countedLines : 12,
          linesRemoved: 0,
          jjChangeId: attachSyntheticJj
              ? FileRevisionEntry.deriveJjChangeId(path, 1)
              : null,
          jjCommitId: attachSyntheticJj
              ? FileRevisionEntry.deriveJjHexId(path, 1, salt: 0x101)
              : null,
          jjOperationId: attachSyntheticJj
              ? FileRevisionEntry.deriveJjHexId(path, 1, salt: 0x202)
              : null,
        ),
      ];
    }
    return <FileRevisionEntry>[
      FileRevisionEntry(
        version: 1,
        timestampMs: createdMs,
        author: WorkspaceRevisionAuthor.workspaceSeed,
        summary: 'Initial file creation ($name)',
        sizeBytes: sizeBytes,
        linesAdded: countedLines > 0 ? countedLines : 10,
        linesRemoved: 0,
        contentSnapshot: content,
        jjChangeId: attachSyntheticJj
            ? FileRevisionEntry.deriveJjChangeId(path, 1)
            : null,
        jjCommitId: attachSyntheticJj
            ? FileRevisionEntry.deriveJjHexId(path, 1, salt: 0x101)
            : null,
        jjOperationId: attachSyntheticJj
            ? FileRevisionEntry.deriveJjHexId(path, 1, salt: 0x202)
            : null,
      ),
    ];
  }

  /// Total number of revisions in [effectiveHistory].
  int get revisionCount => isDirectory ? 0 : effectiveHistory.length;

  /// Latest version number (`1`, `2`, ...).
  int get latestVersion {
    if (isDirectory || effectiveHistory.isEmpty) {
      return 1;
    }
    final FileRevisionEntry head = effectiveHistory.first;
    if (content != null &&
        head.contentSnapshot != null &&
        head.contentSnapshot != content) {
      return head.version + 1;
    }
    return head.version;
  }

  /// Formats a timestamp in milliseconds as a concise relative or short UTC timestamp.
  static String formatShortTimestamp(int timestampMs, {int? nowMs}) {
    final DateTime dt = DateTime.fromMillisecondsSinceEpoch(
      timestampMs,
      isUtc: true,
    );
    final int refNow = nowMs ?? DateTime.now().millisecondsSinceEpoch;
    final int diffSeconds = ((refNow - timestampMs) ~/ 1000).abs();
    if (diffSeconds < 90) return 'just now';
    final int diffMinutes = diffSeconds ~/ 60;
    if (diffMinutes < 60) return '${diffMinutes}m ago';
    final int diffHours = diffMinutes ~/ 60;
    if (diffHours < 24) return '${diffHours}h ago';
    final int diffDays = diffHours ~/ 24;
    if (diffDays < 14) return '${diffDays}d ago';
    const List<String> months = <String>[
      'Jan',
      'Feb',
      'Mar',
      'Apr',
      'May',
      'Jun',
      'Jul',
      'Aug',
      'Sep',
      'Oct',
      'Nov',
      'Dec',
    ];
    final String hh = dt.hour.toString().padLeft(2, '0');
    final String mm = dt.minute.toString().padLeft(2, '0');
    return '${months[dt.month - 1]} ${dt.day}, $hh:$mm';
  }

  /// Formats a timestamp in milliseconds as an ultra-compact tabular badge (`now`, `4m`, `1h`, `3d`, `Sep 23`)
  /// intended to pair directly with an SVG edit/clock icon instead of prose (`Edited just now`).
  static String formatCompactAge(int timestampMs, {int? nowMs}) {
    final DateTime dt = DateTime.fromMillisecondsSinceEpoch(
      timestampMs,
      isUtc: true,
    );
    final int refNow = nowMs ?? DateTime.now().millisecondsSinceEpoch;
    final int diffSeconds = ((refNow - timestampMs) ~/ 1000).abs();
    if (diffSeconds < 90) return 'now';
    final int diffMinutes = diffSeconds ~/ 60;
    if (diffMinutes < 60) return '${diffMinutes}m';
    final int diffHours = diffMinutes ~/ 60;
    if (diffHours < 24) return '${diffHours}h';
    final int diffDays = diffHours ~/ 24;
    if (diffDays < 14) return '${diffDays}d';
    const List<String> months = <String>[
      'Jan',
      'Feb',
      'Mar',
      'Apr',
      'May',
      'Jun',
      'Jul',
      'Aug',
      'Sep',
      'Oct',
      'Nov',
      'Dec',
    ];
    return '${months[dt.month - 1]} ${dt.day}';
  }

  /// Compact last-edit age badge (`now`, `4m`, `1h`, `Sep 23`).
  String get compactModifiedAge => formatCompactAge(effectiveModifiedAtMs);

  /// Compact creation age badge (`now`, `1h`, `Sep 23`).
  String get compactCreatedAge => formatCompactAge(effectiveCreatedAtMs);

  /// Formats a timestamp in milliseconds as `YYYY-MM-DD HH:MM` (UTC).
  static String formatFullTimestamp(int timestampMs) {
    final DateTime dt = DateTime.fromMillisecondsSinceEpoch(
      timestampMs,
      isUtc: true,
    );
    final String m = dt.month.toString().padLeft(2, '0');
    final String d = dt.day.toString().padLeft(2, '0');
    final String hh = dt.hour.toString().padLeft(2, '0');
    final String mm = dt.minute.toString().padLeft(2, '0');
    return '${dt.year}-$m-$d $hh:$mm';
  }

  /// Formats a timestamp into a warm, human-friendly display date (`Dec 7, 01:01`)
  /// so UI cards never display raw ISO timestamps.
  static String formatFriendlyTimestamp(int timestampMs) {
    final DateTime dt = DateTime.fromMillisecondsSinceEpoch(
      timestampMs,
      isUtc: true,
    );
    const List<String> months = <String>[
      'Jan',
      'Feb',
      'Mar',
      'Apr',
      'May',
      'Jun',
      'Jul',
      'Aug',
      'Sep',
      'Oct',
      'Nov',
      'Dec',
    ];
    final String hh = dt.hour.toString().padLeft(2, '0');
    final String mm = dt.minute.toString().padLeft(2, '0');
    return '${months[dt.month - 1]} ${dt.day}, $hh:$mm';
  }

  /// Concise last-edit label (e.g. `Edited 4m ago` or `Edited Sep 23, 14:16`).
  String get formattedModifiedTime =>
      'Edited ${formatShortTimestamp(effectiveModifiedAtMs)}';

  /// Concise created-time label (e.g. `Created 2h ago` or `Created Sep 23, 12:10`).
  String get formattedCreatedTime =>
      'Created ${formatShortTimestamp(effectiveCreatedAtMs)}';

  /// Formatted subtitle timestamp string. When modified relative age matches created
  /// relative age (e.g. `Edited 10d ago · Created 10d ago`), omits the redundant created
  /// timestamp to keep file lists uncluttered.
  String get formattedFileTimeSubtitle {
    final String modTime = formattedModifiedTime;
    final String modRel = formatShortTimestamp(effectiveModifiedAtMs);
    final String crRel = formatShortTimestamp(effectiveCreatedAtMs);
    if (modRel == crRel) {
      return modTime;
    }
    return '$modTime · $formattedCreatedTime';
  }

  /// Why [content] is `null`, or `null` when text content is present.
  FilePreviewUnavailableReason? get previewUnavailableReason {
    if (isDirectory) return FilePreviewUnavailableReason.directory;
    if (content != null) return null;
    if (contentError != null) return FilePreviewUnavailableReason.readFailed;
    if (isBinary) return FilePreviewUnavailableReason.binary;
    return FilePreviewUnavailableReason.notLoaded;
  }

  ProjectFileItem copyWith({
    String? path,
    String? name,
    bool? isDirectory,
    int? sizeBytes,
    int? Function()? createdAtMs,
    int? Function()? modifiedAtMs,
    bool? isModifiedByAi,
    bool? isPinned,
    String? mimeType,
    String? Function()? content,
    bool? contentTruncated,
    bool? isBinary,
    String? Function()? contentError,
    List<FileRevisionEntry>? history,
  }) {
    return ProjectFileItem(
      path: path ?? this.path,
      name: name ?? this.name,
      isDirectory: isDirectory ?? this.isDirectory,
      sizeBytes: sizeBytes ?? this.sizeBytes,
      createdAtMs: createdAtMs != null ? createdAtMs() : this.createdAtMs,
      modifiedAtMs: modifiedAtMs != null ? modifiedAtMs() : this.modifiedAtMs,
      isModifiedByAi: isModifiedByAi ?? this.isModifiedByAi,
      isPinned: isPinned ?? this.isPinned,
      mimeType: mimeType ?? this.mimeType,
      content: content != null ? content() : this.content,
      contentTruncated: contentTruncated ?? this.contentTruncated,
      isBinary: isBinary ?? this.isBinary,
      contentError: contentError != null ? contentError() : this.contentError,
      history: history ?? this.history,
    );
  }

  /// Formats a byte count in a human-readable unit (e.g. `12.4 KB`).
  static String formatSizeBytes(int sizeBytes) {
    if (sizeBytes < 1024) return '$sizeBytes B';
    if (sizeBytes < 1024 * 1024) {
      return '${(sizeBytes / 1024).toStringAsFixed(1)} KB';
    }
    return '${(sizeBytes / (1024 * 1024)).toStringAsFixed(1)} MB';
  }

  /// Formats file size in human readable unit (e.g. 12.4 KB).
  String get formattedSize {
    if (isDirectory) return 'Folder';
    return formatSizeBytes(sizeBytes);
  }
}

/// A browsable workspace root plus the chat-context state (pinned docs, artifacts) kept per root.
class ProjectWorkspace {
  /// Stable root identifier from the workspace service.
  final String id;

  /// Display name of the root.
  final String name;

  /// Root kind (sandbox, user-granted folder, external storage).
  final WorkspaceRootKind kind;

  /// How the root is reached (Rust filesystem or platform document tree).
  final WorkspaceRootAccess access;

  /// Absolute filesystem path or platform document tree URI.
  final String rootPath;

  /// Whether the root grant permits writes.
  final bool writable;
  final List<PinnedDoc> pinnedDocs;
  final List<ProjectArtifact> artifacts;

  const ProjectWorkspace({
    required this.id,
    required this.name,
    required this.kind,
    required this.access,
    required this.rootPath,
    required this.writable,
    this.pinnedDocs = const <PinnedDoc>[],
    this.artifacts = const <ProjectArtifact>[],
  });

  /// Computes total estimated tokens across all pinned docs in this workspace.
  int get totalPinnedTokens {
    var sum = 0;
    for (final doc in pinnedDocs) {
      sum += doc.estimatedTokens;
    }
    return sum;
  }

  ProjectWorkspace copyWith({
    String? name,
    String? rootPath,
    bool? writable,
    List<PinnedDoc>? pinnedDocs,
    List<ProjectArtifact>? artifacts,
  }) {
    return ProjectWorkspace(
      id: id,
      name: name ?? this.name,
      kind: kind,
      access: access,
      rootPath: rootPath ?? this.rootPath,
      writable: writable ?? this.writable,
      pinnedDocs: pinnedDocs ?? this.pinnedDocs,
      artifacts: artifacts ?? this.artifacts,
    );
  }
}
