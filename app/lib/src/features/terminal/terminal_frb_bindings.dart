import 'dart:convert';

import 'package:ferrislm_app/src/rust/api/terminal.dart' as frb_terminal;
import 'package:ferrislm_app/src/rust/api/workspace.dart' as frb_workspace;
import 'package:ferrislm_app/src/rust/frb_generated.dart' show RustLib;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import 'models/terminal_models.dart';
import 'terminal_command_helpers.dart';

typedef TerminalOpenWithOptionsFn = Future<String> Function({
  required String kind,
  String? cwd,
  int? cols,
  int? rows,
});

typedef TerminalExecFn = Future<TerminalCommandExecutionResult> Function({
  required String id,
  required String command,
});

typedef TerminalSetCwdFn = Future<String> Function({
  required String id,
  required String cwd,
});

typedef TerminalInterruptFn = Future<bool> Function({required String id});

typedef TerminalCompleteInputFn = List<String> Function({
  required String engineId,
  required String line,
  required int cursorBytePos,
});

typedef TerminalCompleteInputAsyncFn = Future<List<String>> Function({
  required String engineId,
  required String line,
  required int cursorBytePos,
});

typedef TerminalCompleteSessionInputFn = TerminalCompletionSnapshot Function({
  String? id,
  required String engineId,
  required String line,
  required int cursorBytePos,
});

typedef TerminalHighlightInputFn = List<TerminalHighlightSpan> Function({
  required String engineId,
  required String line,
});

/// Native Rust Flutter Rust Bridge (FRB) bindings for the terminal & `Monty` REPL subsystem (`L181.B`).
class TerminalFrbBindings {
  const TerminalFrbBindings({
    required this.terminalOpen,
    required this.terminalWrite,
    required this.terminalResize,
    required this.terminalStream,
    required this.terminalClose,
    this.terminalOpenWithOptions,
    this.terminalExec,
    this.terminalSetCwd,
    this.terminalInterrupt,
    this.completeInput,
    this.completeInputAsync,
    this.completeSessionInput,
    this.highlightInput,
    this.isInitialized,
  });

  final Future<String> Function({required String kind}) terminalOpen;
  final TerminalOpenWithOptionsFn? terminalOpenWithOptions;
  final TerminalExecFn? terminalExec;
  final Future<String> Function({required String id, required String input})
      terminalWrite;
  final TerminalSetCwdFn? terminalSetCwd;
  final TerminalInterruptFn? terminalInterrupt;
  final Future<void> Function({
    required String id,
    required int cols,
    required int rows,
  }) terminalResize;
  final Future<List<String>> Function({
    required String id,
    required BigInt sinceSeq,
  }) terminalStream;
  final Future<void> Function({required String id}) terminalClose;
  final TerminalCompleteInputFn? completeInput;
  final TerminalCompleteInputAsyncFn? completeInputAsync;
  final TerminalCompleteSessionInputFn? completeSessionInput;
  final TerminalHighlightInputFn? highlightInput;
  final bool Function()? isInitialized;

  static TerminalFrbBindings? active;
}

DiagnosticSeverityKind mapFrbDiagnosticSeverity(
  frb_terminal.TerminalDiagnosticSeverityDto severity,
) =>
    switch (severity) {
      frb_terminal.TerminalDiagnosticSeverityDto.error =>
        DiagnosticSeverityKind.error,
      frb_terminal.TerminalDiagnosticSeverityDto.warning =>
        DiagnosticSeverityKind.warning,
      frb_terminal.TerminalDiagnosticSeverityDto.note =>
        DiagnosticSeverityKind.note,
    };

Future<List<String>> defaultRustCompleteInputAsync({
  required String engineId,
  required String line,
  required int cursorBytePos,
}) =>
    frb_workspace.terminalCompleteInput(
      engineId: engineId,
      line: line,
      cursorBytePos: BigInt.from(cursorBytePos),
    );

DiagnosticSlice mapFrbDiagnosticSlice(frb_terminal.TerminalDiagnosticDto dto) =>
    DiagnosticSlice.typed(
      filePath: dto.filePath ?? '',
      line: dto.line ?? 1,
      column: dto.column,
      message: dto.message,
      severityKind: mapFrbDiagnosticSeverity(dto.severity),
      errorCode: dto.errorCode,
    );

TerminalCommandExecutionResult mapFrbTerminalExecResult(
  frb_terminal.TerminalExecResultDto dto,
) =>
    TerminalCommandExecutionResult(
      stdout: dto.stdout,
      stderr: dto.stderr,
      exitCode: dto.exitCode,
      elapsedMs: dto.elapsedMs.toInt(),
      updatedCwd: dto.cwd,
      blockId: dto.blockId.toInt(),
      engine: TerminalEngineKind.tryParseWire(dto.engineId),
      diagnostics:
          dto.diagnostics.map(mapFrbDiagnosticSlice).toList(growable: false),
    );

TerminalCompletionKind mapFrbCompletionKind(
  frb_terminal.TerminalCompletionKindDto kind,
) =>
    switch (kind) {
      frb_terminal.TerminalCompletionKindDto.applet =>
        TerminalCompletionKind.applet,
      frb_terminal.TerminalCompletionKindDto.flag =>
        TerminalCompletionKind.flag,
      frb_terminal.TerminalCompletionKindDto.subcommand =>
        TerminalCompletionKind.subcommand,
      frb_terminal.TerminalCompletionKindDto.manPage =>
        TerminalCompletionKind.manPage,
      frb_terminal.TerminalCompletionKindDto.directory =>
        TerminalCompletionKind.directory,
      frb_terminal.TerminalCompletionKindDto.file =>
        TerminalCompletionKind.file,
      frb_terminal.TerminalCompletionKindDto.envVar =>
        TerminalCompletionKind.envVar,
      frb_terminal.TerminalCompletionKindDto.magic =>
        TerminalCompletionKind.magic,
      frb_terminal.TerminalCompletionKindDto.bridge =>
        TerminalCompletionKind.bridge,
      frb_terminal.TerminalCompletionKindDto.namespace =>
        TerminalCompletionKind.namespace,
      frb_terminal.TerminalCompletionKindDto.builtin =>
        TerminalCompletionKind.builtin,
      frb_terminal.TerminalCompletionKindDto.keyword =>
        TerminalCompletionKind.keyword,
      frb_terminal.TerminalCompletionKindDto.variable =>
        TerminalCompletionKind.variable,
    };

TerminalCompletionSnapshot mapFrbCompletionResult(
  frb_terminal.TerminalCompletionResultDto dto,
) =>
    TerminalCompletionSnapshot(
      replaceStartByte: dto.replaceStart.toInt(),
      replaceEndByte: dto.replaceEnd.toInt(),
      commonPrefix: dto.commonPrefix,
      candidates: dto.candidates
          .map(
            (frb_terminal.TerminalCompletionItemDto item) =>
                TerminalCompletionCandidate(
              insertText: item.insertText,
              displayLabel: item.displayLabel,
              kind: mapFrbCompletionKind(item.kind),
              kindBadge: item.kindBadge,
              detail: item.detail,
            ),
          )
          .toList(growable: false),
    );

TerminalSyntaxTokenKind mapFrbHighlightKind(
  frb_terminal.TerminalHighlightKindDto kind,
) =>
    switch (kind) {
      frb_terminal.TerminalHighlightKindDto.commandOrBuiltin =>
        TerminalSyntaxTokenKind.commandOrBuiltin,
      frb_terminal.TerminalHighlightKindDto.keyword =>
        TerminalSyntaxTokenKind.keyword,
      frb_terminal.TerminalHighlightKindDto.flagOrMagic =>
        TerminalSyntaxTokenKind.flagOrMagic,
      frb_terminal.TerminalHighlightKindDto.stringLiteral =>
        TerminalSyntaxTokenKind.stringLiteral,
      frb_terminal.TerminalHighlightKindDto.variableOrNamespace =>
        TerminalSyntaxTokenKind.variableOrNamespace,
      frb_terminal.TerminalHighlightKindDto.operator_ =>
        TerminalSyntaxTokenKind.operatorToken,
      frb_terminal.TerminalHighlightKindDto.comment =>
        TerminalSyntaxTokenKind.comment,
      frb_terminal.TerminalHighlightKindDto.number =>
        TerminalSyntaxTokenKind.number,
      frb_terminal.TerminalHighlightKindDto.identifier =>
        TerminalSyntaxTokenKind.identifier,
    };

/// Decodes a streamed chunk line produced by Rust `terminal_stream` into a sealed [TerminalStreamChunk].
TerminalStreamChunk decodeTerminalStreamChunk(String raw) {
  if (raw.startsWith('{') && raw.endsWith('}')) {
    try {
      final Object? parsed = jsonDecode(raw);
      if (parsed is Map<Object?, Object?>) {
        final Object? rawSeq = parsed['seq'];
        final Object? rawText = parsed['text'];
        final Object? rawErr = parsed['is_stderr'];
        if (rawSeq is num && rawText is String) {
          return TerminalDecodedChunk(
            seq: rawSeq.toInt(),
            text: rawText,
            isStderr: rawErr == true,
          );
        }
      }
    } on FormatException {
      return TerminalPlainChunk(raw);
    }
  }
  return TerminalPlainChunk(raw);
}

Future<TerminalCommandExecutionResult> _defaultRustTerminalExec({
  required String id,
  required String command,
}) async {
  final frb_terminal.TerminalExecResultDto dto =
      await frb_terminal.terminalExec(id: id, command: command);
  return mapFrbTerminalExecResult(dto);
}

/// Invokes Rust SSOT `terminal_complete_session_input` directly when FRB is initialized (`L181.B`).
TerminalCompletionSnapshot defaultTerminalCompleteSessionInput({
  String? id,
  required String engineId,
  required String line,
  required int cursorBytePos,
}) {
  if (!RustLib.instance.initialized) {
    return TerminalCompletionSnapshot.empty;
  }
  final String canonicalEngine = TerminalEngineKind.canonicalizeOpenKind(
    engineId,
  );
  final String cleanLine = TerminalUtf8Bounds.stripLoneSurrogates(line);
  final int totalBytes = TerminalUtf8Bounds.utf8ByteLength(cleanLine);
  final int safeCursor = cursorBytePos.clamp(0, totalBytes);
  final frb_terminal.TerminalCompletionResultDto dto =
      frb_terminal.terminalCompleteSessionInput(
    id: id,
    engineId: canonicalEngine,
    line: cleanLine,
    cursorBytePos: BigInt.from(safeCursor),
  );
  return mapFrbCompletionResult(dto);
}

/// Invokes Rust SSOT `terminal_complete_session_input` (`complete_terminal_input`, `L181.B`).
///
/// Contains zero duplicated Dart completion tables: returns an empty list when Rust FRB is uninitialized.
List<String> defaultTerminalCompleteInput({
  required String engineId,
  required String line,
  required int cursorBytePos,
}) {
  if (!RustLib.instance.initialized) {
    return const <String>[];
  }
  final String cleanLine = TerminalUtf8Bounds.stripLoneSurrogates(line);
  final String canonicalEngine = TerminalEngineKind.canonicalizeOpenKind(
    engineId,
  );
  final TerminalCompletionSnapshot snapshot =
      defaultTerminalCompleteSessionInput(
    engineId: canonicalEngine,
    line: cleanLine,
    cursorBytePos: cursorBytePos,
  );
  if (snapshot.candidates.isEmpty) {
    return const <String>[];
  }
  final int startUnit = TerminalUtf8Bounds.utf8ByteToUtf16Offset(
    cleanLine,
    snapshot.replaceStartByte,
  );
  final int rawEndUnit = TerminalUtf8Bounds.utf8ByteToUtf16Offset(
    cleanLine,
    snapshot.replaceEndByte,
  );
  final int endUnit = rawEndUnit < startUnit ? startUnit : rawEndUnit;
  final String prefix = cleanLine.substring(0, startUnit);
  final String suffix = cleanLine.substring(endUnit);
  return snapshot.candidates
      .map((TerminalCompletionCandidate c) => '$prefix${c.insertText}$suffix')
      .toList(growable: false);
}

/// Invokes Rust SSOT `highlight_terminal_input` directly when FRB is initialized (`L181.B`).
List<TerminalHighlightSpan> defaultTerminalHighlightInput({
  required String engineId,
  required String line,
}) {
  final String cleanLine = TerminalUtf8Bounds.stripLoneSurrogates(line);
  if (cleanLine.isEmpty || !RustLib.instance.initialized) {
    return const <TerminalHighlightSpan>[];
  }
  final String canonicalEngine = TerminalEngineKind.canonicalizeOpenKind(
    engineId,
  );
  final List<frb_terminal.TerminalHighlightSpanDto> spans =
      frb_terminal.highlightTerminalInput(
    engineId: canonicalEngine,
    line: cleanLine,
  );
  return spans
      .map(
        (frb_terminal.TerminalHighlightSpanDto s) => TerminalHighlightSpan(
          startByte: s.startByte.toInt(),
          endByte: s.endByte.toInt(),
          kind: mapFrbHighlightKind(s.kind),
        ),
      )
      .toList(growable: false);
}

TerminalFrbBindings createDefaultTerminalFrbBindings({
  TerminalCompleteInputFn? completeInput,
  TerminalCompleteInputAsyncFn? completeInputAsync,
  TerminalCompleteSessionInputFn? completeSessionInput,
  TerminalHighlightInputFn? highlightInput,
}) =>
    TerminalFrbBindings(
      isInitialized: () => RustLib.instance.initialized,
      terminalOpen: frb_terminal.terminalOpen,
      terminalOpenWithOptions: frb_terminal.terminalOpenWithOptions,
      terminalExec: _defaultRustTerminalExec,
      terminalWrite: frb_terminal.terminalWrite,
      terminalSetCwd: frb_terminal.terminalSetCwd,
      terminalInterrupt: frb_terminal.terminalInterrupt,
      terminalResize: frb_terminal.terminalResize,
      terminalStream: frb_terminal.terminalStream,
      terminalClose: frb_terminal.terminalClose,
      completeInput: completeInput ?? defaultTerminalCompleteInput,
      completeInputAsync: completeInputAsync ?? defaultRustCompleteInputAsync,
      completeSessionInput: completeSessionInput ??
          (completeInput != null ? null : defaultTerminalCompleteSessionInput),
      highlightInput: highlightInput ?? defaultTerminalHighlightInput,
    );

final StateProvider<String?> terminalSelectedWorkspaceFilePathProvider =
    StateProvider<String?>((Ref ref) => null);
