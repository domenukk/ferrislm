import 'models/terminal_models.dart';

/// Fast single-pass local token highlighter and matching-bracket scanner used
/// ONLY when Rust `highlight_terminal_input` returns empty (e.g. Web cold-start
/// or widget tests without the native shared library).
abstract final class TerminalLocalSyntaxHighlighter {
  static const Set<String> _pythonKeywords = <String>{
    'def',
    'class',
    'return',
    'if',
    'elif',
    'else',
    'for',
    'while',
    'in',
    'not',
    'and',
    'or',
    'is',
    'import',
    'from',
    'as',
    'with',
    'try',
    'except',
    'finally',
    'raise',
    'pass',
    'break',
    'continue',
    'lambda',
    'yield',
    'async',
    'await',
    'True',
    'False',
    'None',
    'global',
    'nonlocal',
    'assert',
    'del',
    'match',
    'case',
  };

  static const Set<String> _pythonBuiltins = <String>{
    'print',
    'len',
    'range',
    'enumerate',
    'zip',
    'map',
    'filter',
    'sum',
    'min',
    'max',
    'sorted',
    'list',
    'dict',
    'set',
    'tuple',
    'str',
    'int',
    'float',
    'bool',
    'type',
    'isinstance',
    'open',
    'input',
    'abs',
    'round',
    'any',
    'all',
    'repr',
    'id',
    'dir',
    'help',
    'vars',
    'getattr',
    'setattr',
    'hasattr',
    'super',
    'object',
    'Exception',
    'ValueError',
    'TypeError',
    'KeyError',
    'RuntimeError',
  };

  static const Set<String> _pythonNamespaces = <String>{
    'llm',
    'tools',
    'fs',
    'vfs',
    'os',
    'sys',
    'json',
    'math',
    're',
    'pathlib',
    'asyncio',
  };

  static const Set<String> _pythonStringPrefixes = <String>{
    'f',
    'F',
    'r',
    'R',
    'b',
    'B',
    'u',
    'U',
  };

  static const Set<String> _shellKeywords = <String>{
    'if',
    'then',
    'else',
    'elif',
    'fi',
    'for',
    'while',
    'until',
    'in',
    'do',
    'done',
    'case',
    'esac',
    'export',
    'local',
    'readonly',
    'unset',
    'return',
    'function',
    'set',
    'source',
  };

  static const Set<String> _shellCommonCommands = <String>{
    'python3',
    'python',
    'pytest',
    'uv',
    'pip',
    'git',
    'cargo',
    'rustc',
    'ls',
    'cat',
    'rg',
    'grep',
    'find',
    'cd',
    'pwd',
    'echo',
    'printf',
    'mkdir',
    'rm',
    'cp',
    'mv',
    'touch',
    'chmod',
    'head',
    'tail',
    'wc',
    'sort',
    'uniq',
    'sed',
    'awk',
    'curl',
    'ssh',
    'tar',
    'zip',
    'unzip',
    'which',
    'command',
    'env',
    'sudo',
    'flutter',
    'dart',
    'npm',
    'node',
    'make',
    'docker',
    'pkg',
    'apt',
    'jobs',
    'kill',
    'ps',
    'man',
    'clear',
    'exit',
  };

  static const Set<String> _pythonOperators = <String>{
    '=',
    '+',
    '-',
    '*',
    '/',
    '%',
    '<',
    '>',
    '!',
    '|',
    '&',
    '^',
    '~',
    '@',
  };

  static const Set<String> _shellOperators = <String>{
    '|',
    '&',
    ';',
    '>',
    '<',
    '=',
  };

  static const Map<int, int> _openToCloseBracket = <int, int>{
    0x28: 0x29, // ( )
    0x5B: 0x5D, // [ ]
    0x7B: 0x7D, // { }
  };

  static const Map<int, int> _closeToOpenBracket = <int, int>{
    0x29: 0x28, // ) (
    0x5D: 0x5B, // ] [
    0x7D: 0x7B, // } {
  };

  /// Produces scalar-safe UTF-8 byte [TerminalHighlightSpan]s for [code] in a single pass.
  static List<TerminalHighlightSpan> tokenize({
    required TerminalEngineKind engineKind,
    required String code,
  }) {
    final String safeCode = TerminalUtf8Bounds.stripLoneSurrogates(code);
    if (safeCode.isEmpty) {
      return const <TerminalHighlightSpan>[];
    }
    final List<int> unitToByte = _buildUnitToByteTable(safeCode);
    final List<TerminalHighlightSpan> out = <TerminalHighlightSpan>[];
    if (engineKind == TerminalEngineKind.montyRepl) {
      _tokenizePython(safeCode, unitToByte, out);
    } else {
      _tokenizeShell(safeCode, unitToByte, out);
    }
    return out;
  }

  /// Finds matching `(openUnit, closeUnit)` UTF-16 indices for `()`, `[]`, or `{}`
  /// adjacent to [caretOffset] (checking `caretOffset - 1` then `caretOffset`),
  /// ignoring brackets inside quoted strings or `#` comments.
  static (int, int)? findMatchingBracketPair(
    String text,
    int caretOffset, {
    required bool isPython,
  }) {
    if (text.isEmpty || caretOffset < 0 || caretOffset > text.length) {
      return null;
    }
    final List<int> probeIndices = <int>[
      if (caretOffset > 0) caretOffset - 1,
      if (caretOffset < text.length) caretOffset,
    ];
    final List<bool> isCodeMask = _computeCodeMask(text, isPython: isPython);
    for (final int idx in probeIndices) {
      if (!isCodeMask[idx]) {
        continue;
      }
      final int ch = text.codeUnitAt(idx);
      final int? expectedClose = _openToCloseBracket[ch];
      if (expectedClose != null) {
        int depth = 1;
        for (int i = idx + 1; i < text.length; i++) {
          if (!isCodeMask[i]) {
            continue;
          }
          final int u = text.codeUnitAt(i);
          if (u == ch) {
            depth++;
          } else if (u == expectedClose) {
            depth--;
            if (depth == 0) {
              return (idx, i);
            }
          }
        }
        continue;
      }
      final int? expectedOpen = _closeToOpenBracket[ch];
      if (expectedOpen != null) {
        int depth = 1;
        for (int i = idx - 1; i >= 0; i--) {
          if (!isCodeMask[i]) {
            continue;
          }
          final int u = text.codeUnitAt(i);
          if (u == ch) {
            depth++;
          } else if (u == expectedOpen) {
            depth--;
            if (depth == 0) {
              return (i, idx);
            }
          }
        }
      }
    }
    return null;
  }

  static void _tokenizePython(
    String s,
    List<int> unitToByte,
    List<TerminalHighlightSpan> out,
  ) {
    final int n = s.length;
    bool atLineStart = true;
    int i = 0;
    while (i < n) {
      final int u = s.codeUnitAt(i);
      if (u == 0x0A) {
        atLineStart = true;
        i++;
        continue;
      }
      if (u == 0x20 || u == 0x09 || u == 0x0D) {
        i++;
        continue;
      }
      // Comment `# ...`
      if (u == 0x23) {
        final int nl = s.indexOf('\n', i);
        final int end = nl < 0 ? n : nl;
        _emit(out, unitToByte, i, end, TerminalSyntaxTokenKind.comment);
        i = end;
        continue;
      }
      // IPython line/cell magic `%magic` / `%%magic` at line start.
      if (atLineStart && u == 0x25) {
        int end = i + 1;
        if (end < n && s.codeUnitAt(end) == 0x25) {
          end++;
        }
        while (end < n && _isIdentPart(s.codeUnitAt(end))) {
          end++;
        }
        if (end > i + 1) {
          _emit(out, unitToByte, i, end, TerminalSyntaxTokenKind.flagOrMagic);
          atLineStart = false;
          i = end;
          continue;
        }
      }
      atLineStart = false;
      // Optional Python string prefix (`f"`, `r'`, etc.).
      if (i + 1 < n &&
          _pythonStringPrefixes.contains(s[i]) &&
          (s.codeUnitAt(i + 1) == 0x22 || s.codeUnitAt(i + 1) == 0x27)) {
        final int end = _scanString(s, i + 1, allowTriple: true);
        _emit(out, unitToByte, i, end, TerminalSyntaxTokenKind.stringLiteral);
        i = end;
        continue;
      }
      if (u == 0x22 || u == 0x27) {
        final int end = _scanString(s, i, allowTriple: true);
        _emit(out, unitToByte, i, end, TerminalSyntaxTokenKind.stringLiteral);
        i = end;
        continue;
      }
      if (_isDigit(u)) {
        final int end = _scanNumber(s, i);
        _emit(out, unitToByte, i, end, TerminalSyntaxTokenKind.number);
        i = end;
        continue;
      }
      if (_isIdentStart(u)) {
        int end = i + 1;
        while (end < n && _isIdentPart(s.codeUnitAt(end))) {
          end++;
        }
        final String word = s.substring(i, end);
        if (_pythonKeywords.contains(word)) {
          _emit(out, unitToByte, i, end, TerminalSyntaxTokenKind.keyword);
        } else if (_pythonBuiltins.contains(word)) {
          _emit(
            out,
            unitToByte,
            i,
            end,
            TerminalSyntaxTokenKind.commandOrBuiltin,
          );
        } else if (_pythonNamespaces.contains(word)) {
          _emit(
            out,
            unitToByte,
            i,
            end,
            TerminalSyntaxTokenKind.variableOrNamespace,
          );
        }
        i = end;
        continue;
      }
      if (_pythonOperators.contains(s[i])) {
        int end = i + 1;
        while (end < n && _pythonOperators.contains(s[end])) {
          end++;
        }
        _emit(out, unitToByte, i, end, TerminalSyntaxTokenKind.operatorToken);
        i = end;
        continue;
      }
      i++;
    }
  }

  static void _tokenizeShell(
    String s,
    List<int> unitToByte,
    List<TerminalHighlightSpan> out,
  ) {
    final int n = s.length;
    bool expectCommand = true;
    int i = 0;
    while (i < n) {
      final int u = s.codeUnitAt(i);
      if (u == 0x0A) {
        expectCommand = true;
        i++;
        continue;
      }
      if (u == 0x20 || u == 0x09 || u == 0x0D) {
        i++;
        continue;
      }
      final bool precededBySpace = i == 0 ||
          s.codeUnitAt(i - 1) == 0x20 ||
          s.codeUnitAt(i - 1) == 0x09 ||
          s.codeUnitAt(i - 1) == 0x0A;
      // `# comment` when preceded by whitespace or line start.
      if (u == 0x23 && precededBySpace) {
        final int nl = s.indexOf('\n', i);
        final int end = nl < 0 ? n : nl;
        _emit(out, unitToByte, i, end, TerminalSyntaxTokenKind.comment);
        i = end;
        continue;
      }
      if (u == 0x22 || u == 0x27) {
        final int end = _scanString(s, i, allowTriple: false);
        _emit(out, unitToByte, i, end, TerminalSyntaxTokenKind.stringLiteral);
        expectCommand = false;
        i = end;
        continue;
      }
      // Environment variable `$VAR` or `${VAR}`.
      if (u == 0x24) {
        int end = i + 1;
        if (end < n && s.codeUnitAt(end) == 0x7B) {
          final int close = s.indexOf('}', end + 1);
          end = close < 0 ? n : close + 1;
        } else {
          while (end < n && _isIdentPart(s.codeUnitAt(end))) {
            end++;
          }
          if (end == i + 1 && end < n) {
            final int next = s.codeUnitAt(end);
            if (next == 0x3F || next == 0x23 || next == 0x40 || next == 0x2A) {
              end++;
            }
          }
        }
        if (end > i + 1) {
          _emit(
            out,
            unitToByte,
            i,
            end,
            TerminalSyntaxTokenKind.variableOrNamespace,
          );
          expectCommand = false;
          i = end;
          continue;
        }
      }
      // CLI flag `-f` / `--flag`.
      if (u == 0x2D &&
          precededBySpace &&
          i + 1 < n &&
          !_isShellBreak(s.codeUnitAt(i + 1))) {
        int end = i + 1;
        while (end < n &&
            !_isShellBreak(s.codeUnitAt(end)) &&
            s.codeUnitAt(end) != 0x3D) {
          end++;
        }
        _emit(out, unitToByte, i, end, TerminalSyntaxTokenKind.flagOrMagic);
        expectCommand = false;
        i = end;
        continue;
      }
      // Shell operators `|`, `&&`, `||`, `;`, `>`, `<`, `=`.
      if (_shellOperators.contains(s[i])) {
        int end = i + 1;
        if (end < n && _shellOperators.contains(s[end])) {
          end++;
        }
        final String op = s.substring(i, end);
        _emit(out, unitToByte, i, end, TerminalSyntaxTokenKind.operatorToken);
        if (op == '|' || op == '||' || op == '&&' || op == ';') {
          expectCommand = true;
        }
        i = end;
        continue;
      }
      if (_isDigit(u) && precededBySpace) {
        final int end = _scanNumber(s, i);
        if (end == n || _isShellBreak(s.codeUnitAt(end))) {
          _emit(out, unitToByte, i, end, TerminalSyntaxTokenKind.number);
          expectCommand = false;
          i = end;
          continue;
        }
      }
      if (_isIdentStart(u)) {
        int end = i + 1;
        while (end < n &&
            (_isIdentPart(s.codeUnitAt(end)) || s.codeUnitAt(end) == 0x2D)) {
          end++;
        }
        final String word = s.substring(i, end);
        if (_shellKeywords.contains(word)) {
          _emit(out, unitToByte, i, end, TerminalSyntaxTokenKind.keyword);
          expectCommand = word == 'then' || word == 'do' || word == 'else';
        } else if (expectCommand && _shellCommonCommands.contains(word)) {
          _emit(
            out,
            unitToByte,
            i,
            end,
            TerminalSyntaxTokenKind.commandOrBuiltin,
          );
          expectCommand = word == 'sudo' || word == 'env' || word == 'command';
        } else {
          expectCommand = false;
        }
        i = end;
        continue;
      }
      expectCommand = false;
      i++;
    }
  }

  static List<bool> _computeCodeMask(String s, {required bool isPython}) {
    final int n = s.length;
    final List<bool> mask = List<bool>.filled(n, true);
    int i = 0;
    while (i < n) {
      final int u = s.codeUnitAt(i);
      final bool startsComment = u == 0x23 &&
          (isPython ||
              i == 0 ||
              s.codeUnitAt(i - 1) == 0x20 ||
              s.codeUnitAt(i - 1) == 0x09 ||
              s.codeUnitAt(i - 1) == 0x0A);
      if (startsComment) {
        final int nl = s.indexOf('\n', i);
        final int end = nl < 0 ? n : nl;
        for (int k = i; k < end; k++) {
          mask[k] = false;
        }
        i = end;
        continue;
      }
      if (u == 0x22 || u == 0x27) {
        final int end = _scanString(s, i, allowTriple: isPython);
        for (int k = i; k < end; k++) {
          mask[k] = false;
        }
        i = end;
        continue;
      }
      i++;
    }
    return mask;
  }

  static int _scanString(String s, int start, {required bool allowTriple}) {
    final int n = s.length;
    final String quote = s[start];
    final bool isTriple =
        allowTriple && start + 2 < n && s.startsWith(quote * 3, start);
    int i = start + (isTriple ? 3 : 1);
    while (i < n) {
      final String c = s[i];
      if (c == '\\') {
        i += (i + 1 < n) ? 2 : 1;
        continue;
      }
      if (isTriple) {
        if (i + 2 < n && s.startsWith(quote * 3, i)) {
          return i + 3;
        }
        i++;
      } else {
        if (c == quote) {
          return i + 1;
        }
        if (c == '\n' && allowTriple) {
          return i;
        }
        i++;
      }
    }
    return n;
  }

  static int _scanNumber(String s, int start) {
    final int n = s.length;
    int i = start + 1;
    while (i < n) {
      final int u = s.codeUnitAt(i);
      final bool isNumPart = _isDigit(u) ||
          u == 0x5F || // _
          u == 0x2E || // .
          u == 0x78 || // x
          u == 0x58 || // X
          u == 0x62 || // b
          u == 0x42 || // B
          u == 0x6F || // o
          u == 0x4F || // O
          (u >= 0x61 && u <= 0x66) || // a-f
          (u >= 0x41 && u <= 0x46); // A-F
      if (!isNumPart) {
        break;
      }
      i++;
    }
    return i;
  }

  static List<int> _buildUnitToByteTable(String safeCode) {
    final int n = safeCode.length;
    final List<int> table = List<int>.filled(n + 1, 0);
    int bytes = 0;
    int i = 0;
    while (i < n) {
      table[i] = bytes;
      final int unit = safeCode.codeUnitAt(i);
      if (unit <= 0x7F) {
        bytes += 1;
        i += 1;
      } else if (unit <= 0x7FF) {
        bytes += 2;
        i += 1;
      } else if (TerminalUtf8Bounds.isHighSurrogate(unit) &&
          i + 1 < n &&
          TerminalUtf8Bounds.isLowSurrogate(safeCode.codeUnitAt(i + 1))) {
        table[i + 1] = bytes;
        bytes += 4;
        i += 2;
      } else {
        bytes += 3;
        i += 1;
      }
    }
    table[n] = bytes;
    return table;
  }

  static void _emit(
    List<TerminalHighlightSpan> out,
    List<int> unitToByte,
    int startUnit,
    int endUnit,
    TerminalSyntaxTokenKind kind,
  ) {
    if (endUnit > startUnit) {
      out.add(
        TerminalHighlightSpan(
          startByte: unitToByte[startUnit],
          endByte: unitToByte[endUnit],
          kind: kind,
        ),
      );
    }
  }

  static bool _isDigit(int unit) => unit >= 0x30 && unit <= 0x39;

  static bool _isIdentStart(int unit) =>
      (unit >= 0x41 && unit <= 0x5A) ||
      (unit >= 0x61 && unit <= 0x7A) ||
      unit == 0x5F;

  static bool _isIdentPart(int unit) => _isIdentStart(unit) || _isDigit(unit);

  static bool _isShellBreak(int unit) =>
      unit == 0x20 ||
      unit == 0x09 ||
      unit == 0x0A ||
      unit == 0x0D ||
      unit == 0x7C ||
      unit == 0x26 ||
      unit == 0x3B ||
      unit == 0x3E ||
      unit == 0x3C ||
      unit == 0x29 ||
      unit == 0x28;
}
