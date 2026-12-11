import 'models/terminal_models.dart';

/// Concise local Python & Shell completion hints used ONLY when the live Rust
/// completion bridge has not returned candidates yet (e.g. Web cold-start or
/// headless widget environments without native `.so`).
abstract final class TerminalFallbackCompletions {
  static const String _fnBadge = 'fn';
  static const String _kwBadge = 'kw';
  static const String _magicBadge = 'magic';
  static const String _cmdBadge = 'cmd';
  static const String _histBadge = 'hist';
  static const String _histDetail = 'Recent command';
  static const String _newline = '\n';

  static const List<TerminalCompletionCandidate> pythonCatalog =
      <TerminalCompletionCandidate>[
    TerminalCompletionCandidate(
      insertText: 'print()',
      displayLabel: 'print()',
      kind: TerminalCompletionKind.builtin,
      kindBadge: _fnBadge,
      detail: 'Print objects to stdout',
    ),
    TerminalCompletionCandidate(
      insertText: 'len()',
      displayLabel: 'len()',
      kind: TerminalCompletionKind.builtin,
      kindBadge: _fnBadge,
      detail: 'Return item count of a container',
    ),
    TerminalCompletionCandidate(
      insertText: 'range()',
      displayLabel: 'range()',
      kind: TerminalCompletionKind.builtin,
      kindBadge: _fnBadge,
      detail: 'Generate an integer sequence',
    ),
    TerminalCompletionCandidate(
      insertText: 'enumerate()',
      displayLabel: 'enumerate()',
      kind: TerminalCompletionKind.builtin,
      kindBadge: _fnBadge,
      detail: 'Yield (index, value) pairs',
    ),
    TerminalCompletionCandidate(
      insertText: 'def ',
      displayLabel: 'def ',
      kind: TerminalCompletionKind.keyword,
      kindBadge: _kwBadge,
      detail: 'Define a function',
    ),
    TerminalCompletionCandidate(
      insertText: 'for ',
      displayLabel: 'for ',
      kind: TerminalCompletionKind.keyword,
      kindBadge: _kwBadge,
      detail: 'Iterate over an iterable',
    ),
    TerminalCompletionCandidate(
      insertText: 'import ',
      displayLabel: 'import ',
      kind: TerminalCompletionKind.keyword,
      kindBadge: _kwBadge,
      detail: 'Import a Python module',
    ),
    TerminalCompletionCandidate(
      insertText: 'async def ',
      displayLabel: 'async def ',
      kind: TerminalCompletionKind.keyword,
      kindBadge: _kwBadge,
      detail: 'Define an async coroutine',
    ),
    TerminalCompletionCandidate(
      insertText: 'from ',
      displayLabel: 'from ',
      kind: TerminalCompletionKind.keyword,
      kindBadge: _kwBadge,
      detail: 'Import specific names from a module',
    ),
    TerminalCompletionCandidate(
      insertText: 'return ',
      displayLabel: 'return ',
      kind: TerminalCompletionKind.keyword,
      kindBadge: _kwBadge,
      detail: 'Return a value from a function',
    ),
    TerminalCompletionCandidate(
      insertText: 'class ',
      displayLabel: 'class ',
      kind: TerminalCompletionKind.keyword,
      kindBadge: _kwBadge,
      detail: 'Define a class',
    ),
    TerminalCompletionCandidate(
      insertText: 'with ',
      displayLabel: 'with ',
      kind: TerminalCompletionKind.keyword,
      kindBadge: _kwBadge,
      detail: 'Enter a context manager block',
    ),
    TerminalCompletionCandidate(
      insertText: '%timeit',
      displayLabel: '%timeit',
      kind: TerminalCompletionKind.magic,
      kindBadge: _magicBadge,
      detail: 'Benchmark statement execution time',
    ),
    TerminalCompletionCandidate(
      insertText: '%who',
      displayLabel: '%who',
      kind: TerminalCompletionKind.magic,
      kindBadge: _magicBadge,
      detail: 'List interactive variable names',
    ),
    TerminalCompletionCandidate(
      insertText: '%reset',
      displayLabel: '%reset',
      kind: TerminalCompletionKind.magic,
      kindBadge: _magicBadge,
      detail: 'Clear interactive namespace',
    ),
    TerminalCompletionCandidate(
      insertText: '%ls',
      displayLabel: '%ls',
      kind: TerminalCompletionKind.magic,
      kindBadge: _magicBadge,
      detail: 'List files in working directory',
    ),
  ];

  static const List<TerminalCompletionCandidate> shellCatalog =
      <TerminalCompletionCandidate>[
    TerminalCompletionCandidate(
      insertText: 'python3',
      displayLabel: 'python3',
      kind: TerminalCompletionKind.applet,
      kindBadge: _cmdBadge,
      detail: 'Run Python 3 interpreter or script',
    ),
    TerminalCompletionCandidate(
      insertText: 'pytest',
      displayLabel: 'pytest',
      kind: TerminalCompletionKind.applet,
      kindBadge: _cmdBadge,
      detail: 'Run Python test suite',
    ),
    TerminalCompletionCandidate(
      insertText: 'uv',
      displayLabel: 'uv',
      kind: TerminalCompletionKind.applet,
      kindBadge: _cmdBadge,
      detail: 'Fast Python package and venv manager',
    ),
    TerminalCompletionCandidate(
      insertText: 'git',
      displayLabel: 'git',
      kind: TerminalCompletionKind.applet,
      kindBadge: _cmdBadge,
      detail: 'Distributed version control',
    ),
    TerminalCompletionCandidate(
      insertText: 'cargo',
      displayLabel: 'cargo',
      kind: TerminalCompletionKind.applet,
      kindBadge: _cmdBadge,
      detail: 'Rust package manager and build tool',
    ),
    TerminalCompletionCandidate(
      insertText: 'ls',
      displayLabel: 'ls',
      kind: TerminalCompletionKind.applet,
      kindBadge: _cmdBadge,
      detail: 'List directory contents',
    ),
    TerminalCompletionCandidate(
      insertText: 'cat',
      displayLabel: 'cat',
      kind: TerminalCompletionKind.applet,
      kindBadge: _cmdBadge,
      detail: 'Print file contents to stdout',
    ),
    TerminalCompletionCandidate(
      insertText: 'rg',
      displayLabel: 'rg',
      kind: TerminalCompletionKind.applet,
      kindBadge: _cmdBadge,
      detail: 'Search files recursively with ripgrep',
    ),
    TerminalCompletionCandidate(
      insertText: 'printf',
      displayLabel: 'printf',
      kind: TerminalCompletionKind.applet,
      kindBadge: _cmdBadge,
      detail: 'Format and print text to stdout',
    ),
  ];

  /// Computes a byte-exact fallback [TerminalCompletionSnapshot] for [safeInput]
  /// at [cursorBytePos] when Rust FFI returned no candidates.
  static TerminalCompletionSnapshot computeFallbackSnapshot({
    required String safeInput,
    required int cursorBytePos,
    required TerminalEngineKind activeEngine,
    required List<String> commandHistory,
    required int maxSuggestions,
  }) {
    final String trimmed = safeInput.trimLeft();
    if (trimmed.isEmpty) {
      return TerminalCompletionSnapshot.empty;
    }
    final int totalBytes = TerminalUtf8Bounds.utf8ByteLength(safeInput);
    final int caretUnit = TerminalUtf8Bounds.utf8ByteToUtf16Offset(
      safeInput,
      cursorBytePos.clamp(0, totalBytes),
    );
    final int leadingLen = safeInput.length - trimmed.length;
    final bool isSingleLineAtEnd =
        !safeInput.contains(_newline) && caretUnit == safeInput.length;
    final List<TerminalCompletionCandidate> catalog =
        activeEngine == TerminalEngineKind.montyRepl
            ? pythonCatalog
            : shellCatalog;

    // 1. Multi-word phrase match (e.g. `async d` -> `async def `) at line start.
    if (isSingleLineAtEnd && trimmed.contains(' ')) {
      final List<TerminalCompletionCandidate> phraseMatches =
          <TerminalCompletionCandidate>[];
      final Set<String> seen = <String>{};
      final String lowerTrimmed = trimmed.toLowerCase();
      for (final TerminalCompletionCandidate entry in catalog) {
        if (entry.insertText.contains(' ') &&
            entry.insertText.toLowerCase().startsWith(lowerTrimmed) &&
            entry.insertText != trimmed &&
            seen.add(entry.insertText)) {
          phraseMatches.add(entry);
          if (phraseMatches.length >= maxSuggestions) {
            break;
          }
        }
      }
      if (phraseMatches.length < maxSuggestions) {
        _appendHistoryPrefixMatches(
          out: phraseMatches,
          seen: seen,
          commandHistory: commandHistory,
          trimmed: trimmed,
          activeEngine: activeEngine,
          maxSuggestions: maxSuggestions,
        );
      }
      if (phraseMatches.isNotEmpty) {
        final int startByte =
            TerminalUtf8Bounds.utf16OffsetToUtf8Byte(safeInput, leadingLen);
        return TerminalCompletionSnapshot(
          replaceStartByte: startByte,
          replaceEndByte: totalBytes,
          commonPrefix: '',
          candidates: phraseMatches,
        );
      }
    }

    // 2. Active token prefix match ending at the caret.
    final int tokenStartUnit = _findTokenStart(safeInput, caretUnit);
    final String token = safeInput.substring(tokenStartUnit, caretUnit);
    if (token.isEmpty) {
      return TerminalCompletionSnapshot.empty;
    }
    final String lowerToken = token.toLowerCase();
    final String before = safeInput.substring(0, tokenStartUnit);
    final String after = safeInput.substring(caretUnit);
    final bool isShellCommandPosition =
        activeEngine != TerminalEngineKind.montyRepl &&
            _isAtShellCommandStart(before);

    final List<TerminalCompletionCandidate> matches =
        <TerminalCompletionCandidate>[];
    final Set<String> seen = <String>{};
    if (activeEngine == TerminalEngineKind.montyRepl ||
        isShellCommandPosition) {
      for (final TerminalCompletionCandidate entry in catalog) {
        final String preview = '$before${entry.insertText}$after';
        if (entry.insertText.toLowerCase().startsWith(lowerToken) &&
            preview != safeInput &&
            seen.add(entry.insertText)) {
          matches.add(entry);
          if (matches.length >= maxSuggestions) {
            break;
          }
        }
      }
    }

    // Include matching full-line history items when completing from the first token at EOL.
    if (isSingleLineAtEnd &&
        tokenStartUnit == leadingLen &&
        matches.length < maxSuggestions) {
      _appendHistoryPrefixMatches(
        out: matches,
        seen: seen,
        commandHistory: commandHistory,
        trimmed: trimmed,
        activeEngine: activeEngine,
        maxSuggestions: maxSuggestions,
      );
    }

    if (matches.isEmpty) {
      return TerminalCompletionSnapshot.empty;
    }
    final int startByte =
        TerminalUtf8Bounds.utf16OffsetToUtf8Byte(safeInput, tokenStartUnit);
    final int endByte =
        TerminalUtf8Bounds.utf16OffsetToUtf8Byte(safeInput, caretUnit);
    return TerminalCompletionSnapshot(
      replaceStartByte: startByte,
      replaceEndByte: endByte,
      commonPrefix: '',
      candidates: matches,
    );
  }

  static void _appendHistoryPrefixMatches({
    required List<TerminalCompletionCandidate> out,
    required Set<String> seen,
    required List<String> commandHistory,
    required String trimmed,
    required TerminalEngineKind activeEngine,
    required int maxSuggestions,
  }) {
    final String lowerTrimmed = trimmed.toLowerCase();
    final TerminalCompletionKind defaultKind =
        activeEngine == TerminalEngineKind.montyRepl
            ? TerminalCompletionKind.builtin
            : TerminalCompletionKind.applet;
    for (final String cmd in commandHistory.reversed) {
      if (cmd.contains(_newline) || cmd == trimmed) {
        continue;
      }
      if (cmd.toLowerCase().startsWith(lowerTrimmed) && seen.add(cmd)) {
        out.add(
          TerminalCompletionCandidate(
            insertText: cmd,
            displayLabel: cmd,
            kind: defaultKind,
            kindBadge: _histBadge,
            detail: _histDetail,
          ),
        );
        if (out.length >= maxSuggestions) {
          break;
        }
      }
    }
  }

  static int _findTokenStart(String text, int caretUnit) {
    int i = caretUnit;
    while (i > 0 && _isTokenChar(text.codeUnitAt(i - 1))) {
      i--;
    }
    return i;
  }

  static bool _isTokenChar(int unit) =>
      (unit >= 0x30 && unit <= 0x39) ||
      (unit >= 0x41 && unit <= 0x5A) ||
      (unit >= 0x61 && unit <= 0x7A) ||
      unit == 0x5F || // _
      unit == 0x25; // %

  static bool _isAtShellCommandStart(String before) {
    final String trimmedRight = before.trimRight();
    if (trimmedRight.isEmpty) {
      return true;
    }
    return trimmedRight.endsWith('|') ||
        trimmedRight.endsWith('&&') ||
        trimmedRight.endsWith('||') ||
        trimmedRight.endsWith(';');
  }
}
