import 'package:flutter/material.dart';

/// Typed exception raised when an unrecognized terminal kind wire string is supplied (`L181.B`).
@immutable
class UnsupportedTerminalKindException implements FormatException {
  @override
  final String source;

  const UnsupportedTerminalKindException(this.source);

  @override
  String get message =>
      "unknown terminal kind '$source': expected one of monty_repl, flm_box, "
      'pty_host, sandboxed_shell, bash, termux_bridge';

  @override
  int? get offset => 0;

  @override
  String toString() => 'UnsupportedTerminalKindException: $message';
}

/// Supported 5-engine terminal execution backends (`L92.A.1`, `L181.B`).
enum TerminalEngineKind {
  sandboxedShell(
    id: 'sandboxed_shell',
    label: 'Sandboxed Shell',
    compactLabel: 'Sandbox',
    icon: Icons.security_rounded,
  ),
  flmBox(
    id: 'flm_box',
    label: 'Container Shell (sh)',
    compactLabel: 'Container',
    icon: Icons.inventory_2_outlined,
  ),
  montyRepl(
    id: 'monty_repl',
    label: 'Python REPL (IPython)',
    compactLabel: 'Python',
    icon: Icons.code_rounded,
  ),
  ptyHost(
    id: 'pty_host',
    label: 'Full PTY',
    compactLabel: 'PTY',
    icon: Icons.terminal_rounded,
  ),
  termuxBridge(
    id: 'termux_bridge',
    label: 'Termux Bridge (apt)',
    compactLabel: 'Termux',
    icon: Icons.phonelink_setup_rounded,
  );

  final String id;
  final String label;
  final String compactLabel;
  final IconData icon;

  /// Canonical wire/FFI identifier (`sandboxed_shell`, `flm_box`, `monty_repl`, `pty_host`, `termux_bridge`).
  String get wireName => id;

  const TerminalEngineKind({
    required this.id,
    required this.label,
    required this.compactLabel,
    required this.icon,
  });

  /// Strictly parses a Rust/Dart terminal kind wire identifier, returning `null` if unknown (`L181.B`).
  static TerminalEngineKind? tryParseWire(String raw) {
    final String normalized = raw.trim().toLowerCase();
    return switch (normalized) {
      'monty_repl' ||
      'montyrepl' ||
      'monty' ||
      'python' ||
      'python3' ||
      'py' ||
      'ipython' =>
        TerminalEngineKind.montyRepl,
      'flm_box' || 'flmbox' || 'box' => TerminalEngineKind.flmBox,
      'pty_host' || 'ptyhost' || 'pty' => TerminalEngineKind.ptyHost,
      'sandboxed_shell' ||
      'sandboxedshell' ||
      'sandboxed' ||
      'bash' ||
      'sh' =>
        TerminalEngineKind.sandboxedShell,
      'termux_bridge' ||
      'termuxbridge' ||
      'termux' ||
      'termux_apt' =>
        TerminalEngineKind.termuxBridge,
      _ => null,
    };
  }

  /// Strictly parses a terminal kind wire string, throwing [UnsupportedTerminalKindException] on unknown input.
  static TerminalEngineKind parseWire(String raw) {
    final TerminalEngineKind? parsed = tryParseWire(raw);
    if (parsed == null) {
      throw UnsupportedTerminalKindException(raw);
    }
    return parsed;
  }

  /// Validates and canonicalizes a wire kind string (preserving explicit `bash`/`sh` platform routing).
  static String canonicalizeOpenKind(String raw) {
    final String normalized = raw.trim().toLowerCase();
    if (normalized == 'bash' || normalized == 'sh') {
      return 'bash';
    }
    return parseWire(raw).wireName;
  }
}

/// Strongly-typed severity for a [DiagnosticSlice] (`L181.B`).
enum DiagnosticSeverityKind {
  error('error'),
  warning('warning'),
  note('note');

  final String wireName;
  const DiagnosticSeverityKind(this.wireName);

  static DiagnosticSeverityKind? tryParse(String? raw) {
    if (raw == null) return null;
    return switch (raw.trim().toLowerCase()) {
      'error' => DiagnosticSeverityKind.error,
      'warning' || 'warn' => DiagnosticSeverityKind.warning,
      'note' || 'info' || 'help' => DiagnosticSeverityKind.note,
      _ => null,
    };
  }
}

/// Strongly-typed reason when terminal execution cannot reach a live Rust backend (`L181.B`).
enum TerminalBackendUnavailableReason {
  ffiUninitialized('ffi_uninitialized'),
  unsupportedTerminalKind('unsupported_terminal_kind'),
  sessionOpenFailed('session_open_failed'),
  securityRestricted('security_restricted');

  final String code;
  const TerminalBackendUnavailableReason(this.code);
}

/// Strongly-typed completion category mirroring Rust `CompletionBadgeKind` (`L181.B`).
enum TerminalCompletionKind {
  applet,
  flag,
  subcommand,
  manPage,
  directory,
  file,
  envVar,
  magic,
  bridge,
  namespace,
  builtin,
  keyword,
  variable,
}

/// Single context-aware autocomplete item returned by Rust `terminal_complete_session_input` (`L181.B`).
@immutable
class TerminalCompletionCandidate {
  final String insertText;
  final String displayLabel;
  final TerminalCompletionKind kind;
  final String kindBadge;
  final String detail;

  const TerminalCompletionCandidate({
    required this.insertText,
    required this.displayLabel,
    required this.kind,
    required this.kindBadge,
    required this.detail,
  });
}

/// Structured autocomplete result with exact UTF-8 replacement bounds (`L181.B`).
@immutable
class TerminalCompletionSnapshot {
  final int replaceStartByte;
  final int replaceEndByte;
  final String commonPrefix;
  final List<TerminalCompletionCandidate> candidates;

  const TerminalCompletionSnapshot({
    required this.replaceStartByte,
    required this.replaceEndByte,
    required this.commonPrefix,
    required this.candidates,
  });

  static const TerminalCompletionSnapshot empty = TerminalCompletionSnapshot(
    replaceStartByte: 0,
    replaceEndByte: 0,
    commonPrefix: '',
    candidates: <TerminalCompletionCandidate>[],
  );
}

/// Strongly-typed semantic highlight token kind mirroring Rust `TerminalHighlightKind` (`L181.B`).
enum TerminalSyntaxTokenKind {
  commandOrBuiltin,
  keyword,
  flagOrMagic,
  stringLiteral,
  variableOrNamespace,
  operatorToken,
  comment,
  number,
  identifier,
}

/// Contiguous UTF-8 byte span classified by Rust `highlight_terminal_input` (`L181.B`).
@immutable
class TerminalHighlightSpan {
  final int startByte;
  final int endByte;
  final TerminalSyntaxTokenKind kind;

  const TerminalHighlightSpan({
    required this.startByte,
    required this.endByte,
    required this.kind,
  });
}

/// Strongly-typed sealed hierarchy for incremental streamed chunks from `terminal_stream` (`L181.B`).
@immutable
sealed class TerminalStreamChunk {
  const TerminalStreamChunk();
}

/// Decoded structured chunk carrying sequence number, text payload, and stderr flag.
final class TerminalDecodedChunk extends TerminalStreamChunk {
  final int seq;
  final String text;
  final bool isStderr;

  const TerminalDecodedChunk({
    required this.seq,
    required this.text,
    required this.isStderr,
  });
}

/// Raw unframed stream text emitted by test/custom stream bindings.
final class TerminalPlainChunk extends TerminalStreamChunk {
  final String text;

  const TerminalPlainChunk(this.text);
}

/// Execution origin for a [`TerminalCommandBlock`] (`L92.D.1`).
enum TerminalExecutionOrigin {
  userInteractive(
    id: 'user',
    badgeLabel: 'You',
    icon: Icons.person_outline_rounded,
  ),
  agentShell(
    id: 'agent_shell',
    badgeLabel: 'Agent · shell',
    icon: Icons.smart_toy_outlined,
  ),
  agentPython(
    id: 'agent_python',
    badgeLabel: 'Agent · python',
    icon: Icons.terminal_outlined,
  ),
  agentFileRead(
    id: 'agent_file_read',
    badgeLabel: 'Agent · read',
    icon: Icons.menu_book_outlined,
  ),
  agentFileWrite(
    id: 'agent_file_write',
    badgeLabel: 'Agent · write',
    icon: Icons.note_add_outlined,
  ),
  agentFileEdit(
    id: 'agent_file_edit',
    badgeLabel: 'Agent · edit',
    icon: Icons.edit_note_outlined,
  ),
  subagent(
    id: 'subagent',
    badgeLabel: 'Subagent',
    icon: Icons.satellite_alt_outlined,
  );

  final String id;
  final String badgeLabel;
  final IconData icon;

  const TerminalExecutionOrigin({
    required this.id,
    required this.badgeLabel,
    required this.icon,
  });

  bool get isFileMutation =>
      this == TerminalExecutionOrigin.agentFileWrite ||
      this == TerminalExecutionOrigin.agentFileEdit;

  bool get isScriptExecution =>
      this == TerminalExecutionOrigin.agentShell ||
      this == TerminalExecutionOrigin.agentPython;
}

/// Lifecycle status of a [`TerminalCommandBlock`].
enum TerminalBlockStatus {
  running,
  succeeded,
  failed,
}

/// Clickable file/line diagnostic slice parsed from compiler or traceback output (`L75.E.2`, `L181.B`).
@immutable
class DiagnosticSlice {
  static const int _compactSegmentsThreshold = 2;
  static const int _compactLengthThreshold = 28;

  final String filePath;
  final int line;
  final int? column;
  final String message;
  final DiagnosticSeverityKind? severityKind;
  final String? errorCode;
  final String? _rawSeverity;

  const DiagnosticSlice({
    String? filePath,
    String? file,
    required this.line,
    this.column,
    required this.message,
    String? severity,
    this.severityKind,
    this.errorCode,
  })  : filePath = filePath ?? file ?? '',
        _rawSeverity = severity;

  const DiagnosticSlice.typed({
    required this.filePath,
    required this.line,
    this.column,
    required this.message,
    this.severityKind,
    this.errorCode,
  }) : _rawSeverity = null;

  String get file => filePath;

  DiagnosticSeverityKind? get resolvedSeverityKind =>
      severityKind ?? DiagnosticSeverityKind.tryParse(_rawSeverity);

  String? get severity => resolvedSeverityKind?.wireName ?? _rawSeverity;

  String get chipLabel {
    if (filePath.isEmpty) {
      return errorCode ?? 'line $line';
    }
    return column != null ? '$filePath:$line:$column' : '$filePath:$line';
  }

  /// Compact middle-truncated label preserving the root folder, file basename, and `:line:column`.
  String get displayChipLabel {
    if (filePath.isEmpty) {
      return chipLabel;
    }
    final String suffix = column != null ? '$line:$column' : '$line';
    final List<String> segments = filePath
        .split(RegExp(r'[/\\]'))
        .where((String s) => s.isNotEmpty)
        .toList(growable: false);
    if (segments.length > _compactSegmentsThreshold &&
        filePath.length > _compactLengthThreshold) {
      return '${segments.first}/.../${segments.last}:$suffix';
    }
    return chipLabel;
  }
}

/// Structured terminal execution block model (`L92.D.1`, `L116.D.1`, `L181.B`).
@immutable
class TerminalCommandBlock {
  final int id;
  final String command;
  final String stdout;
  final String stderr;
  final int? exitCode;
  final int durationMs;
  final String? cwd;
  final TerminalBlockStatus? _explicitStatus;
  final TerminalEngineKind engine;
  final TerminalExecutionOrigin origin;
  final List<DiagnosticSlice> diagnostics;

  const TerminalCommandBlock({
    required this.id,
    required this.command,
    this.stdout = '',
    this.stderr = '',
    this.exitCode = 0,
    this.durationMs = 0,
    this.cwd,
    TerminalBlockStatus? status,
    this.engine = TerminalEngineKind.sandboxedShell,
    this.origin = TerminalExecutionOrigin.userInteractive,
    this.diagnostics = const <DiagnosticSlice>[],
  }) : _explicitStatus = status;

  TerminalBlockStatus get status {
    final TerminalBlockStatus? explicit = _explicitStatus;
    if (explicit != null) {
      return explicit;
    }
    final int? code = exitCode;
    if (code == null) {
      return TerminalBlockStatus.running;
    }
    return code == 0
        ? TerminalBlockStatus.succeeded
        : TerminalBlockStatus.failed;
  }

  /// Formats the full block transcript for clipboard copy or AI attachment.
  String formatTranscript() {
    final StringBuffer buf = StringBuffer()..writeln('\$ $command');
    if (stdout.isNotEmpty) {
      buf.writeln(stdout.trimRight());
    }
    if (stderr.isNotEmpty) {
      buf.writeln(stderr.trimRight());
    }
    return buf.toString();
  }

  /// Builds a contextual prompt for `[Fix with AI]` or `[Comment / Send to AI]`.
  String buildFixWithAiPrompt({String? userComment}) {
    final String errText = stderr.isNotEmpty ? stderr : stdout;
    final String header = (userComment != null && userComment.trim().isNotEmpty)
        ? '${userComment.trim()}\n\nContext from terminal block #b_$id (`$command`, exit code ${exitCode ?? 0}):'
        : 'Fix error in terminal block #b_$id (`$command`, exit code ${exitCode ?? 1}):';
    final String diagSuffix = diagnostics.isEmpty
        ? ''
        : '\nDiagnostics:\n${diagnostics.map((DiagnosticSlice d) => '- ${d.chipLabel}: ${d.message}').join('\n')}';
    return '$header\n```\n$errText\n```$diagSuffix';
  }
}

/// Scalar-safe UTF-16 <-> UTF-8 boundary conversions for Rust SSOT terminal completion
/// and syntax highlighting (`L181.B`).
///
/// Clamps mid-surrogate UTF-16 carets (`0xDC00..0xDFFF`) and mid-scalar UTF-8 byte
/// offsets to valid Unicode scalar boundaries so lone surrogates never encode as `U+FFFD`.
abstract final class TerminalUtf8Bounds {
  static const int _utf8OneByteMax = 0x7F;
  static const int _utf8TwoByteMax = 0x7FF;
  static const int _highSurrogateMin = 0xD800;
  static const int _highSurrogateMax = 0xDBFF;
  static const int _lowSurrogateMin = 0xDC00;
  static const int _lowSurrogateMax = 0xDFFF;
  static const int _utf8TwoByteLen = 2;
  static const int _utf8ThreeByteLen = 3;
  static const int _utf8FourByteLen = 4;
  static const int _surrogatePairUtf16Len = 2;

  static bool isHighSurrogate(int codeUnit) =>
      codeUnit >= _highSurrogateMin && codeUnit <= _highSurrogateMax;

  static bool isLowSurrogate(int codeUnit) =>
      codeUnit >= _lowSurrogateMin && codeUnit <= _lowSurrogateMax;

  /// Clamps [rawUtf16Offset] into `[0, text.length]` on a valid Unicode scalar boundary.
  static int clampUtf16Offset(String text, int rawUtf16Offset) {
    int offset = rawUtf16Offset.clamp(0, text.length);
    if (offset > 0 &&
        offset < text.length &&
        isLowSurrogate(text.codeUnitAt(offset)) &&
        isHighSurrogate(text.codeUnitAt(offset - 1))) {
      offset -= 1;
    }
    return offset;
  }

  /// Removes any unpaired UTF-16 surrogates from [text] so UTF-8 encoding never emits `U+FFFD`.
  static String stripLoneSurrogates(String text) {
    StringBuffer? buf;
    int copiedUntil = 0;
    int i = 0;
    while (i < text.length) {
      final int unit = text.codeUnitAt(i);
      if (isHighSurrogate(unit)) {
        if (i + 1 < text.length && isLowSurrogate(text.codeUnitAt(i + 1))) {
          i += _surrogatePairUtf16Len;
          continue;
        }
        buf ??= StringBuffer();
        buf.write(text.substring(copiedUntil, i));
        i += 1;
        copiedUntil = i;
      } else if (isLowSurrogate(unit)) {
        buf ??= StringBuffer();
        buf.write(text.substring(copiedUntil, i));
        i += 1;
        copiedUntil = i;
      } else {
        i += 1;
      }
    }
    if (buf == null) {
      return text;
    }
    buf.write(text.substring(copiedUntil));
    return buf.toString();
  }

  /// Converts a UTF-16 code-unit offset in [text] into a scalar-aligned UTF-8 byte offset.
  static int utf16OffsetToUtf8Byte(String text, int rawUtf16Offset) {
    final int limit = clampUtf16Offset(text, rawUtf16Offset);
    int bytes = 0;
    int i = 0;
    while (i < limit) {
      final int unit = text.codeUnitAt(i);
      if (unit <= _utf8OneByteMax) {
        bytes += 1;
        i += 1;
      } else if (unit <= _utf8TwoByteMax) {
        bytes += _utf8TwoByteLen;
        i += 1;
      } else if (isHighSurrogate(unit)) {
        if (i + 1 < limit && isLowSurrogate(text.codeUnitAt(i + 1))) {
          bytes += _utf8FourByteLen;
          i += _surrogatePairUtf16Len;
        } else {
          i += 1;
        }
      } else if (isLowSurrogate(unit)) {
        i += 1;
      } else {
        bytes += _utf8ThreeByteLen;
        i += 1;
      }
    }
    return bytes;
  }

  /// Returns the exact UTF-8 byte length of all valid Unicode scalars in [text].
  static int utf8ByteLength(String text) =>
      utf16OffsetToUtf8Byte(text, text.length);

  /// Converts a UTF-8 byte offset into a scalar-aligned UTF-16 code-unit offset in [text].
  static int utf8ByteToUtf16Offset(String text, int rawByteOffset) {
    if (rawByteOffset <= 0 || text.isEmpty) {
      return 0;
    }
    int byteCursor = 0;
    int unitCursor = 0;
    while (unitCursor < text.length) {
      final int unit = text.codeUnitAt(unitCursor);
      final int charUtf8Len;
      final int charUtf16Len;
      if (unit <= _utf8OneByteMax) {
        charUtf8Len = 1;
        charUtf16Len = 1;
      } else if (unit <= _utf8TwoByteMax) {
        charUtf8Len = _utf8TwoByteLen;
        charUtf16Len = 1;
      } else if (isHighSurrogate(unit)) {
        if (unitCursor + 1 < text.length &&
            isLowSurrogate(text.codeUnitAt(unitCursor + 1))) {
          charUtf8Len = _utf8FourByteLen;
          charUtf16Len = _surrogatePairUtf16Len;
        } else {
          unitCursor += 1;
          continue;
        }
      } else if (isLowSurrogate(unit)) {
        unitCursor += 1;
        continue;
      } else {
        charUtf8Len = _utf8ThreeByteLen;
        charUtf16Len = 1;
      }
      if (byteCursor + charUtf8Len > rawByteOffset) {
        return unitCursor;
      }
      byteCursor += charUtf8Len;
      unitCursor += charUtf16Len;
      if (byteCursor == rawByteOffset) {
        return unitCursor;
      }
    }
    return unitCursor;
  }
}
