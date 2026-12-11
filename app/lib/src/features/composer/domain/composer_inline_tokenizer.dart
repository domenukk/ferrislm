import 'package:flutter/widgets.dart';

import '../models/slash_command.dart';
import '../models/trajectory_quote_link.dart';
import '../presentation/composer_overlay_types.dart';
import '../presentation/slash_command_autocomplete.dart';

/// Strongly-typed inline token categories emitted by [ComposerInlineTokenizer].
enum ComposerInlineTokenKind {
  plain,
  fencedCode,
  inlineCode,
  slashCommand,
  fileMention,
  trajectoryRef,
  trajectoryQuote,
  blockquote,
  bold,
  italic,
  strikethrough,
  inlineShell,
}

/// Immutable UTF-16 slice produced by [ComposerInlineTokenizer.tokenize].
@immutable
class ComposerInlineToken {
  final ComposerInlineTokenKind kind;
  final int start;
  final int end;
  final String text;

  const ComposerInlineToken({
    required this.kind,
    required this.start,
    required this.end,
    required this.text,
  });

  int get length => end - start;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ComposerInlineToken &&
          other.kind == kind &&
          other.start == start &&
          other.end == end &&
          other.text == text;

  @override
  int get hashCode => Object.hash(kind, start, end, text);

  @override
  String toString() => 'ComposerInlineToken($kind, [$start, $end), "$text")';
}

/// Structured result returned by [extractInlineSlashCommand].
@immutable
class InlineSlashInvocation {
  final SlashCommand command;
  final String commandLine;
  final String remainingPrompt;
  final bool isLeading;

  const InlineSlashInvocation({
    required this.command,
    required this.commandLine,
    required this.remainingPrompt,
    required this.isLeading,
  });

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is InlineSlashInvocation &&
          other.command.commandLower == command.commandLower &&
          other.commandLine == commandLine &&
          other.remainingPrompt == remainingPrompt &&
          other.isLeading == isLeading;

  @override
  int get hashCode => Object.hash(
        command.commandLower,
        commandLine,
        remainingPrompt,
        isLeading,
      );
}

/// Deterministic single-pass O(n) inline scanner for composer highlighting,
/// inline slash extraction, and chat bubble token parity.
abstract final class ComposerInlineTokenizer {
  const ComposerInlineTokenizer._();

  static const int _space = 0x20;
  static const int _tab = 0x09;
  static const int _newline = 0x0A;
  static const int _carriageReturn = 0x0D;
  static const int _bang = 0x21;
  static const int _doubleQuote = 0x22;
  static const int _singleQuote = 0x27;
  static const int _openParen = 0x28;
  static const int _closeParen = 0x29;
  static const int _asterisk = 0x2A;
  static const int _comma = 0x2C;
  static const int _hyphen = 0x2D;
  static const int _dot = 0x2E;
  static const int _slash = 0x2F;
  static const int _digit0 = 0x30;
  static const int _digit9 = 0x39;
  static const int _colon = 0x3A;
  static const int _semicolon = 0x3B;
  static const int _equals = 0x3D;
  static const int _greaterThan = 0x3E;
  static const int _question = 0x3F;
  static const int _at = 0x40;
  static const int _upperA = 0x41;
  static const int _upperZ = 0x5A;
  static const int _openBracket = 0x5B;
  static const int _closeBracket = 0x5D;
  static const int _underscore = 0x5F;
  static const int _backtick = 0x60;
  static const int _lowerA = 0x61;
  static const int _lowerZ = 0x7A;
  static const int _openBrace = 0x7B;
  static const int _closeBrace = 0x7D;
  static const int _tilde = 0x7E;

  static const int _minFenceBackticks = 3;
  static const int _doubleDelimiterLen = 2;
  static const int _maxInlineBacktickBitmask = 62;

  static const String _fileHandlePrefix = '@file:';
  static const String _systemOpenTag = '<SYSTEM>';
  static const String _systemCloseTag = '</SYSTEM>';
  static const String _reviewOpenTag = '<code_review_comments>';
  static const String _reviewCloseTag = '</code_review_comments>';
  static const String _singleSpace = ' ';

  /// Canonical zero-arg unit command aliases matching Rust `flm-agent` SSOT.
  static const Map<String, String> slashCommandAliasesLower = <String, String>{
    '/status': '/stats',
    '/checkpoint': '/undo',
  };

  /// Typed `@prefix:` handles classified as [ComposerInlineTokenKind.trajectoryRef].
  static const List<String> trajectoryRefPrefixes = <String>[
    '@agent:',
    '@subagent:',
    '@tool:',
    '@msg:',
    '@turn:',
    '@think:',
    '@thought:',
    '@artifact:',
    '@script:',
    '@output:',
    '@selection:',
  ];

  /// Known bare `@file.ext` workspace file extensions.
  static const Set<String> bareMentionFileExtensions = <String>{
    '.rs',
    '.dart',
    '.py',
    '.ts',
    '.js',
    '.html',
    '.css',
    '.scss',
    '.json',
    '.toml',
    '.yaml',
    '.yml',
    '.md',
    '.txt',
    '.sh',
    '.kt',
    '.swift',
    '.sql',
    '.wgsl',
    '.xml',
    '.csv',
  };

  static final RegExp _lineSuffixPattern = RegExp(
    r'(?:#[Ll]?\d+(?:[-–][Ll]?\d+)?|:\d+(?:[-–]\d+|:\d+)?)$',
  );

  /// Precomputed lowercase set for [SlashCommand.defaultCommands] plus canonical aliases.
  static final Set<String> defaultKnownSlashCommandsLower =
      Set<String>.unmodifiable(
    buildKnownSlashCommandsLower(SlashCommand.defaultCommands),
  );

  /// Builds the lowercase lookup set for [catalog] plus canonical unit aliases.
  static Set<String> buildKnownSlashCommandsLower(
    Iterable<SlashCommand> catalog,
  ) {
    final Set<String> known = <String>{};
    for (final SlashCommand cmd in catalog) {
      if (cmd.commandLower.isNotEmpty) {
        known.add(cmd.commandLower);
      }
    }
    for (final MapEntry<String, String> alias
        in slashCommandAliasesLower.entries) {
      if (known.contains(alias.value)) {
        known.add(alias.key);
      }
    }
    return known;
  }

  /// Resolves [rawCommand] against [catalog], falling back to canonical aliases
  /// (e.g. `/status` -> `/stats`, `/checkpoint` -> `/undo`).
  static SlashCommand? resolveSlashCommand(
    String rawCommand,
    Iterable<SlashCommand> catalog,
  ) {
    final String lower = rawCommand.trim().toLowerCase();
    if (lower.isEmpty) return null;
    for (final SlashCommand cmd in catalog) {
      if (cmd.commandLower == lower) {
        return cmd;
      }
    }
    final String? aliasTarget = slashCommandAliasesLower[lower];
    if (aliasTarget == null) return null;
    for (final SlashCommand cmd in catalog) {
      if (cmd.commandLower == aliasTarget) {
        return SlashCommand(
          command: lower,
          description: cmd.description,
          icon: cmd.icon,
          usage: lower,
          category: cmd.category,
          isDestructive: cmd.isDestructive,
          source: cmd.source,
        );
      }
    }
    return null;
  }

  /// Returns whether [word] is a valid typed trajectory handle (`@file:...`, `@agent:...`, etc.)
  /// with a non-empty payload after `:`.
  static bool isTypedTrajectoryHandle(String word) {
    final String trimmed = word.trim();
    if (!trimmed.startsWith('@')) return false;
    final String lower = trimmed.toLowerCase();
    if (lower.startsWith(_fileHandlePrefix)) {
      return trimmed.length > _fileHandlePrefix.length;
    }
    for (final String prefix in trajectoryRefPrefixes) {
      if (lower.startsWith(prefix)) {
        return trimmed.length > prefix.length;
      }
    }
    return false;
  }

  static final RegExp _horizontalSpacePattern = RegExp(r'[ \t]+');

  /// Splits any pure leading `@handle` line(s) prepended by
  /// `ComposerState.buildSubmissionPrompt()` from [content] so message bubbles
  /// render them once in the top tray without duplicating raw handles in prose.
  static ({List<String> leadingHandles, String bodyContent})
      splitPureLeadingHandleLines(String content) {
    if (content.isEmpty) {
      return (leadingHandles: const <String>[], bodyContent: '');
    }
    final int len = content.length;
    final List<String> handles = <String>[];
    final Set<String> seen = <String>{};
    int lineStart = 0;

    while (lineStart < len) {
      final int nlIdx = content.indexOf('\n', lineStart);
      final int lineEnd = nlIdx < 0 ? len : nlIdx;
      final int nextLineStart = nlIdx < 0 ? len : nlIdx + 1;
      final String trimmedLine = content.substring(lineStart, lineEnd).trim();
      if (trimmedLine.isEmpty) {
        if (handles.isEmpty) {
          lineStart = nextLineStart;
          continue;
        }
        break;
      }
      if (trimmedLine.codeUnitAt(0) != _at) {
        break;
      }
      final List<String> parts = trimmedLine.split(_horizontalSpacePattern);
      if (parts.isEmpty || !parts.every(isTypedTrajectoryHandle)) {
        break;
      }
      for (final String handle in parts) {
        if (seen.add(handle)) {
          handles.add(handle);
        }
      }
      lineStart = nextLineStart;
    }

    if (handles.isEmpty) {
      return (leadingHandles: const <String>[], bodyContent: content);
    }

    while (lineStart < len) {
      final int nlIdx = content.indexOf('\n', lineStart);
      final int lineEnd = nlIdx < 0 ? len : nlIdx;
      if (content.substring(lineStart, lineEnd).trim().isNotEmpty) {
        break;
      }
      lineStart = nlIdx < 0 ? len : nlIdx + 1;
    }
    final String body = lineStart < len ? content.substring(lineStart) : '';
    return (leadingHandles: handles, bodyContent: body);
  }

  /// Tokenizes [text] into contiguous, non-overlapping spans partitioning `[0, text.length)`.
  static List<ComposerInlineToken> tokenize(
    String text, {
    required Set<String> knownSlashCommandsLower,
    bool includeMarkdownFormatting = true,
  }) {
    final int len = text.length;
    if (len == 0) {
      return const <ComposerInlineToken>[];
    }

    final List<ComposerInlineToken> tokens = <ComposerInlineToken>[];
    int plainStart = -1;
    int unmatchedSmallTicksMask = 0;
    Set<int>? unmatchedLargeTicks;
    int noBoldUntil = -1;
    int noStrikeUntil = -1;
    int noItalicUntil = -1;

    void flushPlain(int end) {
      if (plainStart >= 0 && end > plainStart) {
        tokens.add(
          ComposerInlineToken(
            kind: ComposerInlineTokenKind.plain,
            start: plainStart,
            end: end,
            text: text.substring(plainStart, end),
          ),
        );
      }
      plainStart = -1;
    }

    void emit(ComposerInlineTokenKind kind, int start, int end) {
      flushPlain(start);
      tokens.add(
        ComposerInlineToken(
          kind: kind,
          start: start,
          end: end,
          text: text.substring(start, end),
        ),
      );
    }

    bool isTickCountUnmatched(int count) {
      if (count <= _maxInlineBacktickBitmask) {
        return (unmatchedSmallTicksMask & (1 << count)) != 0;
      }
      return unmatchedLargeTicks?.contains(count) ?? false;
    }

    void markTickCountUnmatched(int count) {
      if (count <= _maxInlineBacktickBitmask) {
        unmatchedSmallTicksMask |= 1 << count;
      } else {
        (unmatchedLargeTicks ??= <int>{}).add(count);
      }
    }

    int i = 0;
    while (i < len) {
      final int cu = text.codeUnitAt(i);
      final bool atLineStart = i == 0 ||
          text.codeUnitAt(i - 1) == _newline ||
          text.codeUnitAt(i - 1) == _carriageReturn;
      final bool atTokenBoundary =
          i == 0 || _isTokenPrecedingBoundary(text.codeUnitAt(i - 1));

      if (cu == _backtick) {
        final int tickRunEnd = _consumeSameChar(text, i, _backtick);
        final int tickCount = tickRunEnd - i;

        if (tickCount >= _minFenceBackticks &&
            _isAtLineStartAllowingSpaces(text, i)) {
          final int? fenceEnd = _tryMatchFencedCodeEnd(text, i, tickCount);
          if (fenceEnd != null) {
            emit(ComposerInlineTokenKind.fencedCode, i, fenceEnd);
            i = fenceEnd;
            continue;
          }
        }

        if (!isTickCountUnmatched(tickCount)) {
          final int? closeEnd =
              _findMatchingBacktickRunEnd(text, tickRunEnd, tickCount);
          if (closeEnd != null) {
            emit(ComposerInlineTokenKind.inlineCode, i, closeEnd);
            i = closeEnd;
            continue;
          }
          markTickCountUnmatched(tickCount);
        }

        if (plainStart < 0) plainStart = i;
        i = tickRunEnd;
        continue;
      }

      if (cu == _openBracket) {
        final int? quoteEnd = _tryMatchTrajectoryQuoteEnd(text, i);
        if (quoteEnd != null) {
          emit(ComposerInlineTokenKind.trajectoryQuote, i, quoteEnd);
          i = quoteEnd;
          continue;
        }
      }

      if (atLineStart && cu == _bang && _isInlineShellPrefix(text, i)) {
        emit(ComposerInlineTokenKind.inlineShell, i, i + 1);
        i++;
        continue;
      }

      if (atLineStart &&
          cu == _greaterThan &&
          i + 1 < len &&
          text.codeUnitAt(i + 1) == _space) {
        final int lineEnd = _findLineEnd(text, i);
        emit(ComposerInlineTokenKind.blockquote, i, lineEnd);
        i = lineEnd;
        continue;
      }

      if (atTokenBoundary &&
          cu == _slash &&
          knownSlashCommandsLower.isNotEmpty) {
        final int? slashEnd =
            _tryMatchSlashCommandEnd(text, i, knownSlashCommandsLower);
        if (slashEnd != null) {
          emit(ComposerInlineTokenKind.slashCommand, i, slashEnd);
          i = slashEnd;
          continue;
        }
      }

      if (atTokenBoundary && cu == _at) {
        final ({ComposerInlineTokenKind kind, int end})? mention =
            _tryMatchAtMention(text, i);
        if (mention != null) {
          emit(mention.kind, i, mention.end);
          i = mention.end;
          continue;
        }
      }

      if (includeMarkdownFormatting) {
        if (cu == _asterisk &&
            i + 1 < len &&
            text.codeUnitAt(i + 1) == _asterisk) {
          if (i >= noBoldUntil) {
            final ({int? end, int searchedUntil}) match =
                _findDoubleDelimiterEnd(text, i, _asterisk);
            if (match.end != null) {
              emit(ComposerInlineTokenKind.bold, i, match.end!);
              i = match.end!;
              continue;
            }
            noBoldUntil = match.searchedUntil;
          }
          if (plainStart < 0) plainStart = i;
          i += _doubleDelimiterLen;
          continue;
        }

        if (cu == _tilde && i + 1 < len && text.codeUnitAt(i + 1) == _tilde) {
          if (i >= noStrikeUntil) {
            final ({int? end, int searchedUntil}) match =
                _findDoubleDelimiterEnd(text, i, _tilde);
            if (match.end != null) {
              emit(ComposerInlineTokenKind.strikethrough, i, match.end!);
              i = match.end!;
              continue;
            }
            noStrikeUntil = match.searchedUntil;
          }
          if (plainStart < 0) plainStart = i;
          i += _doubleDelimiterLen;
          continue;
        }

        if (cu == _asterisk && i >= noItalicUntil) {
          final ({int? end, int searchedUntil}) match =
              _findSingleItalicEnd(text, i);
          if (match.end != null) {
            emit(ComposerInlineTokenKind.italic, i, match.end!);
            i = match.end!;
            continue;
          }
          noItalicUntil = match.searchedUntil;
        }
      }

      if (plainStart < 0) plainStart = i;
      i++;
    }

    flushPlain(len);
    return tokens;
  }

  static bool _isHorizontalWhitespace(int cu) => cu == _space || cu == _tab;

  static bool _isLineBreak(int cu) => cu == _newline || cu == _carriageReturn;

  static bool _isWhitespace(int cu) =>
      _isHorizontalWhitespace(cu) || _isLineBreak(cu);

  static bool _isTokenPrecedingBoundary(int cu) =>
      _isWhitespace(cu) ||
      cu == _openParen ||
      cu == _openBracket ||
      cu == _openBrace;

  static bool _isCommandChar(int cu) =>
      (cu >= _lowerA && cu <= _lowerZ) ||
      (cu >= _upperA && cu <= _upperZ) ||
      (cu >= _digit0 && cu <= _digit9) ||
      cu == _hyphen ||
      cu == _underscore;

  static bool _isWordChar(int cu) =>
      (cu >= _lowerA && cu <= _lowerZ) ||
      (cu >= _upperA && cu <= _upperZ) ||
      (cu >= _digit0 && cu <= _digit9) ||
      cu == _underscore;

  static bool _isTrailingMentionPunctuation(int cu) =>
      cu == _dot ||
      cu == _comma ||
      cu == _semicolon ||
      cu == _closeParen ||
      cu == _closeBracket ||
      cu == _closeBrace ||
      cu == _question ||
      cu == _bang ||
      cu == _colon ||
      cu == _doubleQuote ||
      cu == _singleQuote;

  static int _consumeSameChar(String text, int start, int target) {
    final int len = text.length;
    int idx = start;
    while (idx < len && text.codeUnitAt(idx) == target) {
      idx++;
    }
    return idx;
  }

  static bool _isAtLineStartAllowingSpaces(String text, int index) {
    int cursor = index - 1;
    while (cursor >= 0) {
      final int cu = text.codeUnitAt(cursor);
      if (_isLineBreak(cu)) return true;
      if (!_isHorizontalWhitespace(cu)) return false;
      cursor--;
    }
    return true;
  }

  static int _findLineEnd(String text, int start) {
    final int len = text.length;
    int idx = start;
    while (idx < len && !_isLineBreak(text.codeUnitAt(idx))) {
      idx++;
    }
    return idx;
  }

  static int? _tryMatchFencedCodeEnd(String text, int start, int fenceLen) {
    final int len = text.length;
    final int firstLineEnd = _findLineEnd(text, start + fenceLen);
    if (firstLineEnd >= len) {
      return null;
    }

    int lineStart = firstLineEnd;
    while (lineStart < len && _isLineBreak(text.codeUnitAt(lineStart))) {
      lineStart++;
    }

    while (lineStart < len) {
      int cursor = lineStart;
      while (cursor < len && _isHorizontalWhitespace(text.codeUnitAt(cursor))) {
        cursor++;
      }
      if (cursor < len && text.codeUnitAt(cursor) == _backtick) {
        final int closeRunEnd = _consumeSameChar(text, cursor, _backtick);
        if (closeRunEnd - cursor >= fenceLen) {
          int trailing = closeRunEnd;
          while (trailing < len &&
              _isHorizontalWhitespace(text.codeUnitAt(trailing))) {
            trailing++;
          }
          if (trailing == len || _isLineBreak(text.codeUnitAt(trailing))) {
            return trailing;
          }
        }
      }
      final int nextLineEnd = _findLineEnd(text, lineStart);
      lineStart = nextLineEnd;
      while (lineStart < len && _isLineBreak(text.codeUnitAt(lineStart))) {
        lineStart++;
      }
    }

    // Unclosed multi-line fenced code block protects following lines from
    // misclassifying `/cmd` or `@ref` while the user is typing.
    return len;
  }

  static int? _findMatchingBacktickRunEnd(
    String text,
    int searchFrom,
    int targetCount,
  ) {
    final int len = text.length;
    int idx = searchFrom;
    while (idx < len) {
      if (text.codeUnitAt(idx) == _backtick) {
        final int runEnd = _consumeSameChar(text, idx, _backtick);
        if (runEnd - idx == targetCount) {
          return runEnd;
        }
        idx = runEnd;
      } else {
        idx++;
      }
    }
    return null;
  }

  static int? _tryMatchTrajectoryQuoteEnd(String text, int start) {
    final int len = text.length;
    int labelIdx = start + 1;
    while (labelIdx < len) {
      final int cu = text.codeUnitAt(labelIdx);
      if (cu == _closeBracket) break;
      if (_isLineBreak(cu)) return null;
      labelIdx++;
    }
    if (labelIdx <= start + 1 || labelIdx + 1 >= len) return null;
    if (text.codeUnitAt(labelIdx + 1) != _openParen) return null;
    final int uriStart = labelIdx + 2;
    if (!text.startsWith(TrajectoryQuoteLink.schemePrefix, uriStart)) {
      return null;
    }
    int uriIdx = uriStart + TrajectoryQuoteLink.schemePrefix.length;
    while (uriIdx < len) {
      final int cu = text.codeUnitAt(uriIdx);
      if (cu == _closeParen) {
        return uriIdx > uriStart + TrajectoryQuoteLink.schemePrefix.length
            ? uriIdx + 1
            : null;
      }
      if (_isWhitespace(cu)) return null;
      uriIdx++;
    }
    return null;
  }

  static bool _isInlineShellPrefix(String text, int index) {
    final int len = text.length;
    if (index + 1 >= len) {
      return index == 0;
    }
    final int next = text.codeUnitAt(index + 1);
    if (next == _openBracket || next == _equals || next == _bang) {
      return false;
    }
    return !_isWhitespace(next);
  }

  static int? _tryMatchSlashCommandEnd(
    String text,
    int start,
    Set<String> knownSlashCommandsLower,
  ) {
    final int len = text.length;
    int end = start + 1;
    while (end < len && _isCommandChar(text.codeUnitAt(end))) {
      end++;
    }
    if (end <= start + 1) return null;
    if (end < len) {
      final int next = text.codeUnitAt(end);
      if (next == _slash || _isWordChar(next)) {
        return null;
      }
      if (next == _dot &&
          end + 1 < len &&
          _isWordChar(text.codeUnitAt(end + 1))) {
        return null;
      }
    }
    final String candidateLower = text.substring(start, end).toLowerCase();
    return knownSlashCommandsLower.contains(candidateLower) ? end : null;
  }

  static ({ComposerInlineTokenKind kind, int end})? _tryMatchAtMention(
    String text,
    int start,
  ) {
    final int len = text.length;
    int rawEnd = start + 1;
    while (rawEnd < len && !_isWhitespace(text.codeUnitAt(rawEnd))) {
      rawEnd++;
    }
    int tokenEnd = rawEnd;
    while (tokenEnd > start + 1 &&
        _isTrailingMentionPunctuation(text.codeUnitAt(tokenEnd - 1))) {
      tokenEnd--;
    }
    if (tokenEnd <= start + 1) return null;

    final String rawToken = text.substring(start, tokenEnd);
    final String lower = rawToken.toLowerCase();
    if (lower.startsWith(_fileHandlePrefix)) {
      return rawToken.length > _fileHandlePrefix.length
          ? (kind: ComposerInlineTokenKind.fileMention, end: tokenEnd)
          : null;
    }
    for (final String prefix in trajectoryRefPrefixes) {
      if (lower.startsWith(prefix)) {
        return rawToken.length > prefix.length
            ? (kind: ComposerInlineTokenKind.trajectoryRef, end: tokenEnd)
            : null;
      }
    }

    final String bareTarget = rawToken.substring(1);
    if (bareTarget.contains('@')) {
      return null;
    }
    final String pathCore = bareTarget.replaceFirst(_lineSuffixPattern, '');
    if (pathCore.isEmpty) {
      return null;
    }
    if (pathCore.contains('/')) {
      final bool hasNonSlashSegment =
          pathCore.split('/').any((String segment) => segment.isNotEmpty);
      if (hasNonSlashSegment) {
        return (kind: ComposerInlineTokenKind.fileMention, end: tokenEnd);
      }
    }
    if (_hasKnownFileExtension(pathCore)) {
      return (kind: ComposerInlineTokenKind.fileMention, end: tokenEnd);
    }
    return null;
  }

  static bool _hasKnownFileExtension(String pathCore) {
    final int dotIdx = pathCore.lastIndexOf('.');
    if (dotIdx <= 0 || dotIdx >= pathCore.length - 1) {
      return false;
    }
    final String ext = pathCore.substring(dotIdx).toLowerCase();
    return bareMentionFileExtensions.contains(ext);
  }

  static ({int? end, int searchedUntil}) _findDoubleDelimiterEnd(
    String text,
    int start,
    int delim,
  ) {
    final int len = text.length;
    final int innerStart = start + _doubleDelimiterLen;
    if (innerStart >= len) {
      return (end: null, searchedUntil: len);
    }
    final int firstInner = text.codeUnitAt(innerStart);
    if (_isWhitespace(firstInner) || firstInner == delim) {
      return (end: null, searchedUntil: start + 1);
    }

    int idx = innerStart + 1;
    while (idx + 1 < len) {
      final int cu = text.codeUnitAt(idx);
      if (cu == _newline && text.codeUnitAt(idx + 1) == _newline) {
        return (end: null, searchedUntil: idx + 2);
      }
      if (cu == delim &&
          text.codeUnitAt(idx + 1) == delim &&
          !_isWhitespace(text.codeUnitAt(idx - 1))) {
        return (end: idx + _doubleDelimiterLen, searchedUntil: idx);
      }
      idx++;
    }
    return (end: null, searchedUntil: len);
  }

  static ({int? end, int searchedUntil}) _findSingleItalicEnd(
    String text,
    int start,
  ) {
    final int len = text.length;
    final int innerStart = start + 1;
    if (innerStart >= len) {
      return (end: null, searchedUntil: len);
    }
    final int firstInner = text.codeUnitAt(innerStart);
    if (_isWhitespace(firstInner) || firstInner == _asterisk) {
      return (end: null, searchedUntil: start + 1);
    }

    int idx = innerStart + 1;
    while (idx < len) {
      final int cu = text.codeUnitAt(idx);
      if (cu == _newline &&
          idx + 1 < len &&
          text.codeUnitAt(idx + 1) == _newline) {
        return (end: null, searchedUntil: idx + 2);
      }
      if (cu == _asterisk) {
        final bool nextIsAsterisk =
            idx + 1 < len && text.codeUnitAt(idx + 1) == _asterisk;
        if (nextIsAsterisk) {
          idx += _doubleDelimiterLen;
          continue;
        }
        if (!_isWhitespace(text.codeUnitAt(idx - 1))) {
          return (end: idx + 1, searchedUntil: idx);
        }
      }
      idx++;
    }
    return (end: null, searchedUntil: len);
  }

  /// Replaces an active `/token` or inserts [command] at [selection] without
  /// clobbering surrounding prose or producing double trailing spaces.
  static ({String text, int cursorOffset}) replaceOrInsertSlashCommand({
    required String text,
    required TextSelection selection,
    required SlashCommand command,
    ComposerActiveTriggerToken? activeTrigger,
  }) {
    if (activeTrigger != null &&
        activeTrigger.kind == ComposerPopupKind.slashCommand) {
      return _replaceRangeWithSlashCommand(
        text: text,
        start: activeTrigger.tokenStartOffset,
        end: activeTrigger.tokenEndOffset,
        commandText: command.command,
        ensureLeadingSpace: false,
      );
    }

    if (selection.isValid) {
      final int clampedBase = selection.baseOffset.clamp(0, text.length);
      final ComposerActiveTriggerToken? extracted =
          SlashCommandAutocomplete.extractActiveTriggerToken(
        text: text,
        cursorOffset: clampedBase,
      );
      if (extracted != null &&
          extracted.kind == ComposerPopupKind.slashCommand) {
        return _replaceRangeWithSlashCommand(
          text: text,
          start: extracted.tokenStartOffset,
          end: extracted.tokenEndOffset,
          commandText: command.command,
          ensureLeadingSpace: false,
        );
      }
    }

    final int start =
        selection.isValid ? selection.start.clamp(0, text.length) : text.length;
    final int end = selection.isValid
        ? selection.end.clamp(start, text.length)
        : text.length;
    return _replaceRangeWithSlashCommand(
      text: text,
      start: start,
      end: end,
      commandText: command.command,
      ensureLeadingSpace: true,
    );
  }

  static ({String text, int cursorOffset}) _replaceRangeWithSlashCommand({
    required String text,
    required int start,
    required int end,
    required String commandText,
    required bool ensureLeadingSpace,
  }) {
    final int clampedStart = start.clamp(0, text.length);
    final int clampedEnd = end.clamp(clampedStart, text.length);
    final String before = text.substring(0, clampedStart);
    final String after = text.substring(clampedEnd);

    final String leading = (ensureLeadingSpace &&
            before.isNotEmpty &&
            !_isWhitespace(before.codeUnitAt(before.length - 1)))
        ? _singleSpace
        : '';

    final bool hasFollowingHorizontalSpace =
        after.isNotEmpty && _isHorizontalWhitespace(after.codeUnitAt(0));
    final String trailing = hasFollowingHorizontalSpace ? '' : _singleSpace;
    final String updated = '$before$leading$commandText$trailing$after';
    final int cursorOffset =
        before.length + leading.length + commandText.length + 1;
    return (text: updated, cursorOffset: cursorOffset);
  }

  /// Extracts the first known leading or mid-line `/command` invocation from
  /// [prompt] while ignoring commands inside inline code, fenced code blocks,
  /// blockquotes, or URLs/paths, and preserving leading metadata envelopes.
  static InlineSlashInvocation? extractInvocation({
    required String prompt,
    required List<SlashCommand> catalog,
  }) {
    if (prompt.trim().isEmpty || catalog.isEmpty) {
      return null;
    }

    final ({List<String> envelopes, String prose}) split =
        _splitLeadingEnvelopesAndProse(prompt);
    final String prose = split.prose.trim();
    if (prose.isEmpty || !prose.contains('/')) {
      return null;
    }

    final Set<String> knownLower = buildKnownSlashCommandsLower(catalog);
    final List<ComposerInlineToken> tokens = tokenize(
      prose,
      knownSlashCommandsLower: knownLower,
      includeMarkdownFormatting: false,
    );

    ComposerInlineToken? firstSlash;
    for (final ComposerInlineToken token in tokens) {
      if (token.kind == ComposerInlineTokenKind.slashCommand) {
        firstSlash = token;
        break;
      }
    }
    if (firstSlash == null) {
      return null;
    }

    final SlashCommand? matched = resolveSlashCommand(firstSlash.text, catalog);
    if (matched == null) {
      return null;
    }

    final bool isLeading = firstSlash.start == 0;
    if (isLeading) {
      return InlineSlashInvocation(
        command: matched,
        commandLine: prose,
        remainingPrompt: '',
        isLeading: true,
      );
    }

    final String beforeCmd = prose.substring(0, firstSlash.start).trim();
    final String afterCmd = prose.substring(firstSlash.end).trim();

    if (matched.argSignature.isEmpty) {
      final String cleanedProse =
          _removeSpanCollapsingSpaces(prose, firstSlash.start, firstSlash.end);
      return InlineSlashInvocation(
        command: matched,
        commandLine: matched.command,
        remainingPrompt: _reattachEnvelopes(split.envelopes, cleanedProse),
        isLeading: false,
      );
    }

    if (afterCmd.isNotEmpty) {
      return InlineSlashInvocation(
        command: matched,
        commandLine: '${matched.command} $afterCmd',
        remainingPrompt: _reattachEnvelopes(split.envelopes, beforeCmd),
        isLeading: false,
      );
    }

    final String commandLine = beforeCmd.isNotEmpty
        ? '${matched.command} $beforeCmd'
        : matched.command;
    return InlineSlashInvocation(
      command: matched,
      commandLine: commandLine,
      remainingPrompt: '',
      isLeading: false,
    );
  }

  static ({List<String> envelopes, String prose})
      _splitLeadingEnvelopesAndProse(String prompt) {
    final List<String> envelopes = <String>[];
    String remaining = prompt.trimLeft();

    bool peeled = true;
    while (peeled) {
      peeled = false;
      final String upper = remaining.toUpperCase();
      if (upper.startsWith(_systemOpenTag)) {
        final int closeIdx = upper.indexOf(_systemCloseTag);
        if (closeIdx >= 0) {
          final int blockEnd = closeIdx + _systemCloseTag.length;
          envelopes.add(remaining.substring(0, blockEnd).trim());
          remaining = remaining.substring(blockEnd).trimLeft();
          peeled = true;
          continue;
        }
      }
      if (remaining.startsWith(_reviewOpenTag)) {
        final int closeIdx = remaining.indexOf(_reviewCloseTag);
        if (closeIdx >= 0) {
          final int blockEnd = closeIdx + _reviewCloseTag.length;
          envelopes.add(remaining.substring(0, blockEnd).trim());
          remaining = remaining.substring(blockEnd).trimLeft();
          peeled = true;
          continue;
        }
      }
    }

    final ({List<String> leadingHandles, String bodyContent}) handleSplit =
        splitPureLeadingHandleLines(remaining);
    if (handleSplit.leadingHandles.isNotEmpty) {
      envelopes.add(handleSplit.leadingHandles.join(_singleSpace));
      remaining = handleSplit.bodyContent;
    }

    return (envelopes: envelopes, prose: remaining);
  }

  static String _reattachEnvelopes(List<String> envelopes, String body) {
    final String trimmedBody = body.trim();
    if (trimmedBody.isEmpty) {
      return '';
    }
    if (envelopes.isEmpty) {
      return trimmedBody;
    }
    return '${envelopes.join('\n')}\n$trimmedBody';
  }

  static String _removeSpanCollapsingSpaces(String text, int start, int end) {
    final String before = text.substring(0, start);
    final String after = text.substring(end);
    final String trimmedBefore = before.replaceFirst(RegExp(r'[ \t]+$'), '');
    final String trimmedAfter = after.replaceFirst(RegExp(r'^[ \t]+'), '');
    if (trimmedBefore.isEmpty) {
      return trimmedAfter.trim();
    }
    if (trimmedAfter.isEmpty) {
      return trimmedBefore.trim();
    }
    final bool needsSpace =
        !_isLineBreak(trimmedBefore.codeUnitAt(trimmedBefore.length - 1)) &&
            !_isLineBreak(trimmedAfter.codeUnitAt(0));
    final String joined = needsSpace
        ? '$trimmedBefore$_singleSpace$trimmedAfter'
        : '$trimmedBefore$trimmedAfter';
    return joined.replaceAll(RegExp(r'[ \t]{2,}'), _singleSpace).trim();
  }
}

/// Top-level cursor-aware slash command insertion helper.
({String text, int cursorOffset}) insertSlashCommandAtCursor({
  required String text,
  required TextSelection selection,
  required SlashCommand command,
  ComposerActiveTriggerToken? activeTrigger,
}) =>
    ComposerInlineTokenizer.replaceOrInsertSlashCommand(
      text: text,
      selection: selection,
      command: command,
      activeTrigger: activeTrigger,
    );

/// Top-level inline slash invocation extractor preserving leading prompt envelopes.
InlineSlashInvocation? extractInlineSlashCommand({
  required String prompt,
  required List<SlashCommand> catalog,
}) =>
    ComposerInlineTokenizer.extractInvocation(
      prompt: prompt,
      catalog: catalog,
    );
