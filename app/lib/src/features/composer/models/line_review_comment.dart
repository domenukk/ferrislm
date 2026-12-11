import '../../../rust/api/mirror/models.dart' show LineCommentAnchor;

/// Immutable model representing a user comment anchored to a specific `(filePath, lineNumber)`
/// in a file read or modified by the agent, linked into the next reply as structured context.
class LineReviewComment {
  final String id;
  final String filePath;
  final int lineNumber;
  final String lineContent;
  final String comment;
  final bool isDiffAddition;
  final bool isDiffDeletion;
  final String? fullFileSource;

  const LineReviewComment({
    required this.id,
    required this.filePath,
    required this.lineNumber,
    required this.lineContent,
    required this.comment,
    this.isDiffAddition = false,
    this.isDiffDeletion = false,
    this.fullFileSource,
  });

  /// Short filename basename (e.g., `slots.rs` from `crates/flm-stream/src/slots.rs`).
  String get basename {
    final normalized = filePath.replaceAll('\\', '/');
    final idx = normalized.lastIndexOf('/');
    return idx >= 0 ? normalized.substring(idx + 1) : normalized;
  }

  /// Compact `filename:line` badge label (e.g., `slots.rs:42`).
  String get locationLabel => '$basename:$lineNumber';

  /// Converts this review comment to the Rust-wire [LineCommentAnchor] DTO.
  LineCommentAnchor toWireAnchor() {
    final String trimmedLine = lineContent.trim();
    return LineCommentAnchor(
      filePath: filePath,
      lineNumber: BigInt.from(lineNumber < 1 ? 1 : lineNumber),
      lineContent: trimmedLine.isEmpty ? null : lineContent,
      comment: comment.trim(),
    );
  }

  /// Opening XML tag delimiting structured code review comments in prompts.
  static const String promptBlockOpenTag = '<code_review_comments>';

  /// Closing XML tag delimiting structured code review comments in prompts.
  static const String promptBlockCloseTag = '</code_review_comments>';

  static const String _continuationIndent = '    ';

  /// Normalizes a workspace file path (`\` -> `/`, trims leading `./` and `/`).
  static String normalizePathForMatch(String rawPath) {
    String norm = rawPath.trim().replaceAll('\\', '/');
    while (norm.startsWith('./')) {
      norm = norm.substring(2);
    }
    while (norm.startsWith('/')) {
      norm = norm.substring(1);
    }
    return norm;
  }

  /// Returns true when [commentPath] targets [targetPath] without falsely colliding
  /// across two different directories sharing the same [targetName] (e.g. `a/mod.rs` vs `b/mod.rs`).
  static bool matchesFilePath(
    String commentPath,
    String targetPath,
    String targetName,
  ) {
    final String normComment = normalizePathForMatch(commentPath);
    final String normTarget = normalizePathForMatch(targetPath);
    if (normComment.isEmpty) {
      return false;
    }
    if (normComment == normTarget) {
      return true;
    }
    final bool commentIsBareName = !normComment.contains('/');
    final bool targetIsBareName = !normTarget.contains('/');
    if (commentIsBareName || targetIsBareName) {
      final String normName = normalizePathForMatch(targetName);
      if (normName.isNotEmpty && normComment == normName) {
        return true;
      }
      if (targetIsBareName &&
          normTarget.isNotEmpty &&
          normComment.endsWith('/$normTarget')) {
        return true;
      }
      if (commentIsBareName && normTarget.endsWith('/$normComment')) {
        return true;
      }
    }
    return false;
  }

  /// Wraps [value] in the shortest CommonMark inline code fence longer than any
  /// backtick run inside [value], preserving exact single-backtick output when no backticks occur.
  static String wrapMarkdownInlineCode(String value) {
    int maxRun = 0;
    int currentRun = 0;
    for (int i = 0; i < value.length; i++) {
      if (value.codeUnitAt(i) == 0x60) {
        currentRun++;
        if (currentRun > maxRun) {
          maxRun = currentRun;
        }
      } else {
        currentRun = 0;
      }
    }
    final String fence = '`' * (maxRun + 1);
    final bool needsPadding = maxRun > 0 &&
        (value.startsWith('`') ||
            value.endsWith('`') ||
            value.startsWith(' ') ||
            value.endsWith(' '));
    return needsPadding ? '$fence $value $fence' : '$fence$value$fence';
  }

  /// Unwraps a CommonMark inline code span starting at [startIndex] in [source],
  /// returning the decoded content and the index immediately after the closing fence.
  static ({String content, int nextIndex})? _readMarkdownInlineCodeSpan(
    String source,
    int startIndex,
  ) {
    if (startIndex >= source.length || source.codeUnitAt(startIndex) != 0x60) {
      return null;
    }
    int fenceLen = 0;
    while (startIndex + fenceLen < source.length &&
        source.codeUnitAt(startIndex + fenceLen) == 0x60) {
      fenceLen++;
    }
    final int contentStart = startIndex + fenceLen;
    int pos = contentStart;
    while (pos < source.length) {
      if (source.codeUnitAt(pos) == 0x60) {
        int run = 0;
        while (
            pos + run < source.length && source.codeUnitAt(pos + run) == 0x60) {
          run++;
        }
        if (run == fenceLen) {
          String inner = source.substring(contentStart, pos);
          if (inner.length >= 2 &&
              inner.startsWith(' ') &&
              inner.endsWith(' ') &&
              inner.trim().isNotEmpty) {
            inner = inner.substring(1, inner.length - 1);
          }
          return (content: inner, nextIndex: pos + run);
        }
        pos += run;
      } else {
        pos++;
      }
    }
    return null;
  }

  static String _formatCommentBody(String rawComment) {
    final String normalized =
        rawComment.trim().replaceAll('\r\n', '\n').replaceAll('\r', '\n');
    final List<String> lines = normalized.split('\n');
    if (lines.length <= 1) {
      return normalized;
    }
    final StringBuffer sb = StringBuffer(lines.first);
    for (int i = 1; i < lines.length; i++) {
      sb.write('\n$_continuationIndent${lines[i]}');
    }
    return sb.toString();
  }

  static String _sanitizeSingleLineSpan(String raw) {
    return raw
        .trim()
        .replaceAll('\r\n', '\n')
        .replaceAll('\r', ' ')
        .replaceAll('\n', ' ');
  }

  /// Formats this comment into the canonical `<code_review_comments>` entry matching
  /// `flm_chat::types::LineCommentAnchor::format_for_prompt`.
  String formatPromptEntry() {
    final String wrappedPath =
        wrapMarkdownInlineCode(_sanitizeSingleLineSpan(filePath));
    final String formattedComment = _formatCommentBody(comment);
    final String trimmedCode = _sanitizeSingleLineSpan(lineContent);
    final int safeLine = lineNumber < 1 ? 1 : lineNumber;
    if (trimmedCode.isNotEmpty) {
      final String wrappedCode = wrapMarkdownInlineCode(trimmedCode);
      return '- file: $wrappedPath, line: $safeLine\n'
          '  code: $wrappedCode\n'
          '  comment: $formattedComment';
    }
    return '- file: $wrappedPath, line: $safeLine\n'
        '  comment: $formattedComment';
  }

  /// Formats a list of [LineReviewComment]s into a `<code_review_comments>` XML block.
  static String formatPromptBlock(List<LineReviewComment> comments) {
    if (comments.isEmpty) {
      return '';
    }
    final entries = comments.map((c) => c.formatPromptEntry()).join('\n');
    return '$promptBlockOpenTag\n$entries\n$promptBlockCloseTag';
  }

  /// Returns true when every entry in [comments] is already serialized inside [text].
  static bool alreadyContainsComments(
    String text,
    List<LineReviewComment> comments,
  ) {
    if (comments.isEmpty) {
      return true;
    }
    if (!text.contains(promptBlockOpenTag)) {
      return false;
    }
    for (final LineReviewComment c in comments) {
      if (!text.contains(c.formatPromptEntry())) {
        return false;
      }
    }
    return true;
  }

  /// Formats wire [LineCommentAnchor] entries into the canonical `<code_review_comments>` XML block.
  static String formatWireAnchorsPromptBlock(List<LineCommentAnchor> anchors) {
    if (anchors.isEmpty) {
      return '';
    }
    final List<LineReviewComment> converted = _fromWireAnchors(anchors);
    return formatPromptBlock(converted);
  }

  static List<LineReviewComment> _fromWireAnchors(
    List<LineCommentAnchor> anchors,
  ) {
    return <LineReviewComment>[
      for (int i = 0; i < anchors.length; i++)
        LineReviewComment(
          id: 'wire_${i}_${anchors[i].lineNumber}',
          filePath: anchors[i].filePath,
          lineNumber: anchors[i].lineNumber.toInt(),
          lineContent: anchors[i].lineContent ?? '',
          comment: anchors[i].comment,
        ),
    ];
  }

  /// Prepends a canonical `<code_review_comments>` block for [anchors] when [text] does not
  /// already embed all of them, matching Rust `UserInput::effective_prompt_text`.
  static String injectWireAnchorsIfMissing(
    String text,
    List<LineCommentAnchor> anchors,
  ) {
    if (anchors.isEmpty) {
      return text;
    }
    final List<LineReviewComment> converted = _fromWireAnchors(anchors);
    if (alreadyContainsComments(text, converted)) {
      return text;
    }
    final String block = formatPromptBlock(converted);
    final String trimmedText = text.trim();
    if (trimmedText.isEmpty) {
      return block;
    }
    return '$block\n$trimmedText';
  }

  /// Matches `<code_review_comments>...</code_review_comments>` where the closing tag sits at
  /// column 0 (so indented `</code_review_comments>` inside a multiline comment never terminates early),
  /// plus single-line `<code_review_comments>...</code_review_comments>` blocks.
  static final RegExp _promptBlockPattern = RegExp(
    r'(?:^<code_review_comments>[ \t]*\r?\n([\s\S]*?)^</code_review_comments>[ \t]*\r?\n?)|(?:<code_review_comments>([^\r\n]*?)</code_review_comments>[ \t]*\r?\n?)',
    multiLine: true,
  );

  static final RegExp _sttSystemEnvelopePattern = RegExp(
    r'<SYSTEM>\s*The following text is from speech to text[\s\S]*?</SYSTEM>\s*',
    caseSensitive: false,
  );

  /// Strips `<code_review_comments>` and `<SYSTEM>` speech-to-text envelopes from [raw]
  /// so conversation titles, sidebar previews, and headers stay clean.
  static String stripPromptEnvelopesForTitle(String raw) {
    return stripPromptBlock(raw)
        .replaceAll(_sttSystemEnvelopePattern, '')
        .trim();
  }

  /// Strips the `<code_review_comments>...</code_review_comments>` block from a raw prompt string
  /// for clean prose rendering inside [MessageBubble].
  static String stripPromptBlock(String raw) {
    return raw.replaceAll(_promptBlockPattern, '').trim();
  }

  static final RegExp _fileEntryPrefix = RegExp(r'^-\s*file:\s*');
  static final RegExp _lineSuffixPattern = RegExp(r'^\s*,\s*line:\s*(\d+)\s*$');
  static final RegExp _codeLinePrefix = RegExp(r'^  code:\s*');
  static final RegExp _commentLinePrefix = RegExp(r'^  comment:\s*');

  /// Parses all [LineReviewComment] entries embedded in any `<code_review_comments>` blocks,
  /// preserving backticks inside `code` spans, indented `- file:` bullets, and `</code_review_comments>` inside comments.
  static List<LineReviewComment> parseFromPromptBlock(String raw) {
    if (!raw.contains(promptBlockOpenTag)) {
      return const <LineReviewComment>[];
    }
    final Iterable<RegExpMatch> blockMatches =
        _promptBlockPattern.allMatches(raw);
    final List<LineReviewComment> results = <LineReviewComment>[];
    int idx = 0;

    for (final RegExpMatch blockMatch in blockMatches) {
      final String body = (blockMatch.group(1) ?? blockMatch.group(2) ?? '')
          .replaceAll('\r\n', '\n')
          .replaceAll('\r', '\n');
      final List<String> lines = body.split('\n');
      int i = 0;
      while (i < lines.length) {
        final String lineAtCol0 = lines[i];
        if (lineAtCol0.startsWith(' ') || lineAtCol0.startsWith('\t')) {
          i++;
          continue;
        }
        final RegExpMatch? filePrefix = _fileEntryPrefix.firstMatch(lineAtCol0);
        if (filePrefix == null) {
          i++;
          continue;
        }
        final ({String content, int nextIndex})? pathSpan =
            _readMarkdownInlineCodeSpan(lineAtCol0, filePrefix.end);
        if (pathSpan == null) {
          i++;
          continue;
        }
        final String afterPath = lineAtCol0.substring(pathSpan.nextIndex);
        final RegExpMatch? lineMatch = _lineSuffixPattern.firstMatch(afterPath);
        if (lineMatch == null) {
          i++;
          continue;
        }
        final String path = pathSpan.content.trim().isEmpty
            ? 'unknown'
            : pathSpan.content.trim();
        final int parsedLine = int.tryParse(lineMatch.group(1) ?? '1') ?? 1;
        final int lineNum = parsedLine < 1 ? 1 : parsedLine;
        String code = '';
        final List<String> commentLines = <String>[];
        bool inComment = false;
        i++;

        while (i < lines.length) {
          final String current = lines[i];
          if (!current.startsWith(' ') &&
              !current.startsWith('\t') &&
              _fileEntryPrefix.hasMatch(current)) {
            break;
          }
          if (!inComment) {
            final RegExpMatch? codeMatch = _codeLinePrefix.firstMatch(current);
            if (codeMatch != null) {
              final ({String content, int nextIndex})? codeSpan =
                  _readMarkdownInlineCodeSpan(current, codeMatch.end);
              if (codeSpan != null) {
                code = codeSpan.content.trim();
              } else {
                code = current.substring(codeMatch.end).trim();
              }
              i++;
              continue;
            }
            final RegExpMatch? commentMatch =
                _commentLinePrefix.firstMatch(current);
            if (commentMatch != null) {
              commentLines.add(current.substring(commentMatch.end).trimRight());
              inComment = true;
              i++;
              continue;
            }
            if (current.trim().isEmpty) {
              i++;
              continue;
            }
            break;
          } else {
            if (current.startsWith(_continuationIndent)) {
              commentLines.add(current.substring(_continuationIndent.length));
            } else if (current.startsWith('  ')) {
              commentLines.add(current.substring(2));
            } else if (current.trim().isEmpty) {
              commentLines.add('');
            } else {
              commentLines.add(current);
            }
            i++;
          }
        }

        while (commentLines.isNotEmpty && commentLines.last.trim().isEmpty) {
          commentLines.removeLast();
        }
        final String note = commentLines.join('\n').trim();
        if (note.isNotEmpty) {
          final bool looksLikeDiffAdd =
              code.startsWith('+') && !code.startsWith('++');
          final bool looksLikeDiffDel = code.startsWith('-') &&
              !code.startsWith('--') &&
              !code.startsWith('->');
          results.add(
            LineReviewComment(
              id: 'parsed_${idx}_$lineNum',
              filePath: path,
              lineNumber: lineNum,
              lineContent: code,
              comment: note,
              isDiffAddition: looksLikeDiffAdd,
              isDiffDeletion: looksLikeDiffDel,
            ),
          );
          idx++;
        }
      }
    }
    return results;
  }

  LineReviewComment copyWith({
    String? id,
    String? filePath,
    int? lineNumber,
    String? lineContent,
    String? comment,
    bool? isDiffAddition,
    bool? isDiffDeletion,
    String? fullFileSource,
  }) {
    return LineReviewComment(
      id: id ?? this.id,
      filePath: filePath ?? this.filePath,
      lineNumber: lineNumber ?? this.lineNumber,
      lineContent: lineContent ?? this.lineContent,
      comment: comment ?? this.comment,
      isDiffAddition: isDiffAddition ?? this.isDiffAddition,
      isDiffDeletion: isDiffDeletion ?? this.isDiffDeletion,
      fullFileSource: fullFileSource ?? this.fullFileSource,
    );
  }

  @override
  bool operator ==(Object other) {
    if (identical(this, other)) return true;
    return other is LineReviewComment &&
        other.id == id &&
        other.filePath == filePath &&
        other.lineNumber == lineNumber &&
        other.lineContent == lineContent &&
        other.comment == comment &&
        other.isDiffAddition == isDiffAddition &&
        other.isDiffDeletion == isDiffDeletion &&
        other.fullFileSource == fullFileSource;
  }

  @override
  int get hashCode => Object.hash(
        id,
        filePath,
        lineNumber,
        lineContent,
        comment,
        isDiffAddition,
        isDiffDeletion,
        fullFileSource,
      );

  @override
  String toString() =>
      'LineReviewComment($locationLabel, id: $id, addition: $isDiffAddition, deletion: $isDiffDeletion)';
}
