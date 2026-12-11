/// Immutable version entry for an artifact document.
class ArtifactVersion {
  /// 1-based version sequence number (1, 2, ...).
  final int version;

  /// Complete text or source payload of this version.
  final String content;

  /// Optional change summary or description.
  final String summary;

  /// Author of this version (e.g. "assistant", "user").
  final String author;

  /// Creation timestamp.
  final DateTime createdAt;

  const ArtifactVersion({
    int? version,
    int? versionNumber,
    required this.content,
    this.summary = '',
    this.author = 'assistant',
    required this.createdAt,
  }) : version = version ?? versionNumber ?? 1;

  /// Factory constructor for version 1.
  factory ArtifactVersion.v1(
    String content, {
    DateTime? createdAt,
    String summary = '',
    String author = 'assistant',
  }) {
    return ArtifactVersion(
      version: 1,
      content: content,
      summary: summary,
      author: author,
      createdAt: createdAt ?? DateTime.now(),
    );
  }

  /// Alias getter for version number.
  int get versionNumber => version;

  /// Short display label, e.g. "v1", "v2".
  String get versionLabel => 'v$version';

  ArtifactVersion copyWith({
    int? version,
    int? versionNumber,
    String? content,
    String? summary,
    String? author,
    DateTime? createdAt,
  }) {
    return ArtifactVersion(
      version: version ?? versionNumber ?? this.version,
      content: content ?? this.content,
      summary: summary ?? this.summary,
      author: author ?? this.author,
      createdAt: createdAt ?? this.createdAt,
    );
  }
}
