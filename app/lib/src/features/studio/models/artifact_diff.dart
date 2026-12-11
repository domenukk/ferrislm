import 'dart:math';

/// Classification of a single diff line.
enum DiffKind {
  unchanged,
  addition,
  deletion;

  static const DiffKind insertion = DiffKind.addition;
}

/// A line in a computed diff with 1-based source coordinates.
class DiffLine {
  final DiffKind kind;
  final String content;
  final int? oldLineNumber;
  final int? newLineNumber;

  const DiffLine({
    required this.kind,
    required this.content,
    this.oldLineNumber,
    this.newLineNumber,
  });

  String get text => content;
  bool get isAddition => kind == DiffKind.addition;
  bool get isDeletion => kind == DiffKind.deletion;
  bool get isUnchanged => kind == DiffKind.unchanged;

  int? get oldLineno => oldLineNumber;
  int? get newLineno => newLineNumber;
}

/// A hunk containing contiguous changes surrounded by context lines.
class DiffHunk {
  final int oldStart;
  final int oldLines;
  final int newStart;
  final int newLines;
  final List<DiffLine> lines;

  const DiffHunk({
    required this.oldStart,
    required this.oldLines,
    required this.newStart,
    required this.newLines,
    required this.lines,
  });
}

/// Complete diff comparing two versions of an artifact.
class ArtifactDiff {
  final int oldVersion;
  final int newVersion;
  final List<DiffLine> lines;
  final List<DiffHunk> hunks;
  final int additionsCount;
  final int deletionsCount;

  const ArtifactDiff({
    required this.oldVersion,
    required this.newVersion,
    required this.lines,
    required this.hunks,
    required this.additionsCount,
    required this.deletionsCount,
  });

  bool get hasChanges => additionsCount > 0 || deletionsCount > 0;

  /// Computes a full line diff comparing `oldContent` to `newContent`.
  static ArtifactDiff compute(
    String oldContent,
    String newContent, [
    int oldVersion = 1,
    int newVersion = 2,
  ]) {
    final oldLines = oldContent.isEmpty ? <String>[] : oldContent.split('\n');
    final newLines = newContent.isEmpty ? <String>[] : newContent.split('\n');

    final diffLines = _computeLcsDiff(oldLines, newLines);
    final additions = diffLines.where((l) => l.isAddition).length;
    final deletions = diffLines.where((l) => l.isDeletion).length;
    final hunks = _buildDiffHunks(diffLines, 3);

    return ArtifactDiff(
      oldVersion: oldVersion,
      newVersion: newVersion,
      lines: diffLines,
      hunks: hunks,
      additionsCount: additions,
      deletionsCount: deletions,
    );
  }

  static List<DiffLine> _computeLcsDiff(
    List<String> oldLines,
    List<String> newLines,
  ) {
    final n = oldLines.length;
    final m = newLines.length;

    final dp = List<List<int>>.generate(
      n + 1,
      (_) => List<int>.filled(m + 1, 0),
    );

    for (var i = 0; i < n; i++) {
      for (var j = 0; j < m; j++) {
        if (oldLines[i] == newLines[j]) {
          dp[i + 1][j + 1] = dp[i][j] + 1;
        } else {
          dp[i + 1][j + 1] = max(dp[i + 1][j], dp[i][j + 1]);
        }
      }
    }

    var i = n;
    var j = m;
    final rev = <DiffLine>[];

    while (i > 0 || j > 0) {
      if (i > 0 && j > 0 && oldLines[i - 1] == newLines[j - 1]) {
        rev.add(
          DiffLine(
            kind: DiffKind.unchanged,
            content: oldLines[i - 1],
            oldLineNumber: i,
            newLineNumber: j,
          ),
        );
        i--;
        j--;
      } else if (j > 0 && (i == 0 || dp[i][j - 1] >= dp[i - 1][j])) {
        rev.add(
          DiffLine(
            kind: DiffKind.addition,
            content: newLines[j - 1],
            oldLineNumber: null,
            newLineNumber: j,
          ),
        );
        j--;
      } else if (i > 0) {
        rev.add(
          DiffLine(
            kind: DiffKind.deletion,
            content: oldLines[i - 1],
            oldLineNumber: i,
            newLineNumber: null,
          ),
        );
        i--;
      }
    }

    return rev.reversed.toList();
  }

  static List<DiffHunk> _buildDiffHunks(List<DiffLine> lines, int context) {
    if (lines.isEmpty || lines.every((l) => l.isUnchanged)) {
      return const <DiffHunk>[];
    }

    final changeIndices = <int>[];
    for (var idx = 0; idx < lines.length; idx++) {
      if (!lines[idx].isUnchanged) {
        changeIndices.add(idx);
      }
    }

    final groups = <(int, int)>[];
    for (final idx in changeIndices) {
      final start = max(0, idx - context);
      final end = min(lines.length, idx + context + 1);
      if (groups.isNotEmpty && start <= groups.last.$2) {
        final last = groups.removeLast();
        groups.add((last.$1, max(last.$2, end)));
      } else {
        groups.add((start, end));
      }
    }

    final hunks = <DiffHunk>[];
    for (final group in groups) {
      final chunk = lines.sublist(group.$1, group.$2);
      final oldStart = chunk
              .where((l) => l.oldLineNumber != null)
              .firstOrNull
              ?.oldLineNumber ??
          1;
      final newStart = chunk
              .where((l) => l.newLineNumber != null)
              .firstOrNull
              ?.newLineNumber ??
          1;
      final oldLines = chunk.where((l) => !l.isAddition).length;
      final newLines = chunk.where((l) => !l.isDeletion).length;

      hunks.add(
        DiffHunk(
          oldStart: oldStart,
          oldLines: oldLines,
          newStart: newStart,
          newLines: newLines,
          lines: chunk,
        ),
      );
    }
    return hunks;
  }
}
