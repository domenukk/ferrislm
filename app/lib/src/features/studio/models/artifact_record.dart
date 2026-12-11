import 'artifact_diff.dart';
import 'artifact_kind.dart';
import 'artifact_version.dart';

/// Root artifact document containing title, kind, and full version history.
class ArtifactRecord {
  /// Unique identifier within the conversation / project workspace.
  final String id;

  /// Project workspace identifier.
  final String projectId;

  /// Strongly-typed artifact kind taxonomy variant.
  final ArtifactKind kind;

  /// Human-readable title of this artifact.
  final String title;

  /// 1-based active version sequence number.
  final int currentVersion;

  /// Chronological list of all immutable versions (index 0 = v1).
  final List<ArtifactVersion> versions;

  /// Creation timestamp.
  final DateTime createdAt;

  /// Last modification timestamp.
  final DateTime updatedAt;

  String get identifier => id;
  String get content => currentContent;
  int get activeVersionNumber => currentVersion;

  ArtifactRecord({
    String? id,
    String? identifier,
    this.projectId = 'default',
    required this.kind,
    required this.title,
    int? currentVersion,
    int? activeVersionNumber,
    required this.versions,
    DateTime? createdAt,
    DateTime? updatedAt,
  })  : id = id ?? identifier ?? 'art_1',
        currentVersion = currentVersion ?? activeVersionNumber ?? 1,
        createdAt = createdAt ?? DateTime.now(),
        updatedAt = updatedAt ?? DateTime.now();

  /// Factory constructing a record with initial version 1.
  factory ArtifactRecord.initial({
    String? id,
    String? identifier,
    String projectId = 'default',
    required ArtifactKind kind,
    required String title,
    required String content,
    DateTime? createdAt,
  }) {
    final now = createdAt ?? DateTime.now();
    final v1 = ArtifactVersion(
      version: 1,
      content: content,
      summary: 'Initial version',
      createdAt: now,
    );
    final recId = id ?? identifier ?? 'art_1';
    return ArtifactRecord(
      id: recId,
      projectId: projectId,
      kind: kind,
      title: title,
      currentVersion: 1,
      versions: <ArtifactVersion>[v1],
      createdAt: now,
      updatedAt: now,
    );
  }

  /// Convenience constructor for tests/fixtures.
  factory ArtifactRecord.fromVersionList({
    required String id,
    String projectId = 'default',
    required ArtifactKind kind,
    required String title,
    required List<ArtifactVersion> versions,
    int? currentVersion,
    DateTime? createdAt,
    DateTime? updatedAt,
  }) {
    final now = DateTime.now();
    final cVer =
        currentVersion ?? (versions.isNotEmpty ? versions.last.version : 1);
    return ArtifactRecord(
      id: id,
      projectId: projectId,
      kind: kind,
      title: title,
      currentVersion: cVer,
      versions: versions,
      createdAt: createdAt ?? now,
      updatedAt: updatedAt ?? now,
    );
  }

  /// Retrieves the selected version entry.
  ArtifactVersion? get currentVersionEntry {
    for (final v in versions) {
      if (v.version == currentVersion) return v;
    }
    return versions.isNotEmpty ? versions.last : null;
  }

  /// Retrieves the latest chronological version entry.
  ArtifactVersion? get latestVersionEntry =>
      versions.isNotEmpty ? versions.last : null;

  /// Active version entry (never null unless versions is empty).
  ArtifactVersion get activeVersion {
    if (versions.isEmpty) {
      return ArtifactVersion(version: 1, content: '', createdAt: createdAt);
    }
    final entry = currentVersionEntry;
    return entry ?? versions.last;
  }

  /// 0-based index of the currently active version.
  int get activeVersionIndex =>
      (currentVersion - 1).clamp(0, versions.isEmpty ? 0 : versions.length - 1);

  /// Latest version sequence number.
  int get latestVersionNumber =>
      versions.isNotEmpty ? versions.last.version : 1;

  /// Active content string of the selected version.
  String get currentContent => activeVersion.content;

  /// Latest content string.
  String get latestContent => latestVersionEntry?.content ?? '';

  /// Total number of versions available.
  int get versionCount => versions.length;

  /// Returns true if currently scrubbed to the latest version.
  bool get isLatest => currentVersion == latestVersionNumber;

  /// Version count label (e.g. "v1", "v2 • Latest").
  String get versionLabel {
    final num = activeVersion.version;
    if (num == versions.length && versions.length > 1) {
      return 'v$num • Latest';
    }
    return 'v$num';
  }

  /// Appends a new immutable version and updates `currentVersion`.
  ArtifactRecord addVersion(
    String content, {
    String summary = '',
    DateTime? createdAt,
  }) {
    final nextVer = versions.length + 1;
    final now = createdAt ?? DateTime.now();
    final newVersion = ArtifactVersion(
      version: nextVer,
      content: content,
      summary: summary,
      createdAt: now,
    );
    final updatedList = List<ArtifactVersion>.from(versions)..add(newVersion);
    return copyWith(
      currentVersion: nextVer,
      versions: updatedList,
      updatedAt: now,
    );
  }

  /// Appends an existing [`ArtifactVersion`] entry.
  ArtifactRecord addVersionEntry(ArtifactVersion version) {
    final nextVer = versions.length + 1;
    final updatedVersion = version.copyWith(version: nextVer);
    final updatedList = List<ArtifactVersion>.from(versions)
      ..add(updatedVersion);
    return copyWith(
      currentVersion: nextVer,
      versions: updatedList,
      updatedAt: version.createdAt,
    );
  }

  /// Alias for appending a version by content or version object.
  ArtifactRecord withNewVersion(
    dynamic contentOrVersion, {
    String summary = '',
  }) {
    if (contentOrVersion is ArtifactVersion) {
      return addVersionEntry(contentOrVersion);
    }
    return addVersion(contentOrVersion.toString(), summary: summary);
  }

  /// Scrubs the current active version.
  ArtifactRecord scrubToVersion(int version) {
    if (version < 1 || version > versions.length) {
      return this;
    }
    return copyWith(currentVersion: version);
  }

  /// Alias for `scrubToVersion`.
  ArtifactRecord scrubTo(int version) => scrubToVersion(version);

  /// Computes diff between two versions of this artifact.
  ArtifactDiff diffVersions(int oldVersion, int newVersion) {
    final oldEntry = versions.where((v) => v.version == oldVersion).firstOrNull;
    final newEntry = versions.where((v) => v.version == newVersion).firstOrNull;
    return ArtifactDiff.compute(
      oldEntry?.content ?? '',
      newEntry?.content ?? '',
      oldVersion,
      newVersion,
    );
  }

  /// Alias for `diffVersions`.
  ArtifactDiff computeDiffBetween(int oldVersion, int newVersion) =>
      diffVersions(oldVersion, newVersion);

  /// Computes diff between baseline version and current version.
  ArtifactDiff computeDiff({int oldVersionNumber = 1}) {
    return diffVersions(oldVersionNumber, currentVersion);
  }

  /// Extracts `<flm-artifact ...>` or `<flm:artifact ...>` envelope records from a string.
  static List<ArtifactRecord> parseEnvelopes(String text) {
    final pattern = RegExp(
      r'<flm[-:]artifact\b([^>]*)>([\s\S]*?)(?:</flm[-:]artifact>|$)',
      caseSensitive: false,
    );

    final results = <ArtifactRecord>[];
    for (final match in pattern.allMatches(text)) {
      final header = match.group(1) ?? '';
      final content = (match.group(2) ?? '').trim();
      final id = _extractAttr(header, 'id') ??
          _extractAttr(header, 'identifier') ??
          'art_${results.length + 1}';
      final kindStr = _extractAttr(header, 'kind') ??
          _extractAttr(header, 'type') ??
          'document';
      final kind = ArtifactKind.fromWireName(kindStr);
      final title = _extractAttr(header, 'title') ?? kind.displayName;

      results.add(
        ArtifactRecord.initial(
          id: id,
          kind: kind,
          title: title,
          content: content,
        ),
      );
    }

    return results;
  }

  static String? _extractAttr(String tag, String attrName) {
    final doublePattern = '$attrName="';
    final doublePos = tag.indexOf(doublePattern);
    if (doublePos != -1) {
      final start = doublePos + doublePattern.length;
      final end = tag.indexOf('"', start);
      if (end != -1) {
        return tag.substring(start, end);
      }
    }

    final singlePattern = "$attrName='";
    final singlePos = tag.indexOf(singlePattern);
    if (singlePos != -1) {
      final start = singlePos + singlePattern.length;
      final end = tag.indexOf("'", start);
      if (end != -1) {
        return tag.substring(start, end);
      }
    }

    return null;
  }

  ArtifactRecord copyWith({
    String? id,
    String? projectId,
    ArtifactKind? kind,
    String? title,
    int? currentVersion,
    List<ArtifactVersion>? versions,
    DateTime? createdAt,
    DateTime? updatedAt,
  }) {
    return ArtifactRecord(
      id: id ?? this.id,
      projectId: projectId ?? this.projectId,
      kind: kind ?? this.kind,
      title: title ?? this.title,
      currentVersion: currentVersion ?? this.currentVersion,
      versions: versions ?? this.versions,
      createdAt: createdAt ?? this.createdAt,
      updatedAt: updatedAt ?? this.updatedAt,
    );
  }
}
