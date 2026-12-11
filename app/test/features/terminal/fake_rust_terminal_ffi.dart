import 'dart:convert';

import 'package:ferrislm_app/src/features/terminal/models/terminal_models.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_command_helpers.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_frb_bindings.dart';

/// Recorded `terminalOpenWithOptions` / `terminalOpen` invocation (`L181.B`).
class RecordedTerminalOpen {
  final String sessionId;
  final String kind;
  final String? cwd;
  final int? cols;
  final int? rows;

  const RecordedTerminalOpen({
    required this.sessionId,
    required this.kind,
    required this.cwd,
    required this.cols,
    required this.rows,
  });
}

/// Recorded `terminalExec` invocation preserving exact raw command bytes (`L181.B`).
class RecordedTerminalExec {
  final String sessionId;
  final String engineKind;
  final String cwdBefore;
  final String command;

  const RecordedTerminalExec({
    required this.sessionId,
    required this.engineKind,
    required this.cwdBefore,
    required this.command,
  });
}

/// Typed callback producing a scripted Rust execution response for a session command.
typedef ScriptedTerminalExecHandler = TerminalCommandExecutionResult Function({
  required String sessionId,
  required String engineKind,
  required String cwd,
  required int blockId,
  required String command,
});

/// Typed in-memory test double implementing the Rust FRB terminal contract (`L181.B`).
///
/// Records every session open, command execution (with verbatim multi-line indentation),
/// direct `terminalSetCwd`, `terminalInterrupt`, `terminalResize`, `terminalStream`,
/// `terminalClose`, completion query, and syntax-highlight query.
class FakeRustTerminalFfi {
  int _nextSessionNum = 1;
  int _nextBlockId = 1;

  final Map<String, String> openSessionKinds = <String, String>{};
  final Map<String, String> sessionCwds = <String, String>{};
  final Map<String, (int, int)> sessionSizes = <String, (int, int)>{};
  final Map<String, List<String>> sessionStreamLines = <String, List<String>>{};
  final List<RecordedTerminalOpen> opens = <RecordedTerminalOpen>[];
  final List<RecordedTerminalExec> execs = <RecordedTerminalExec>[];
  final List<(String, String)> writes = <(String, String)>[];
  final List<(String, String)> setCwds = <(String, String)>[];
  final List<String> interrupts = <String>[];
  final List<(String, int, int)> resizes = <(String, int, int)>[];
  final List<String> closes = <String>[];
  final List<(String?, String, String, int)> completionQueries =
      <(String?, String, String, int)>[];
  final List<(String, String)> highlightQueries = <(String, String)>[];

  final Map<String, TerminalCommandExecutionResult> scriptedResponses;
  final ScriptedTerminalExecHandler? onExec;
  final Map<(String, String), TerminalCompletionSnapshot> scriptedCompletions;
  final TerminalHighlightInputFn? onHighlight;

  FakeRustTerminalFfi({
    Map<String, TerminalCommandExecutionResult>? scriptedResponses,
    this.onExec,
    Map<(String, String), TerminalCompletionSnapshot>? scriptedCompletions,
    this.onHighlight,
  })  : scriptedResponses =
            scriptedResponses ?? <String, TerminalCommandExecutionResult>{},
        scriptedCompletions = scriptedCompletions ??
            <(String, String), TerminalCompletionSnapshot>{};

  TerminalFrbBindings toBindings({bool includeOpenWithOptions = true}) {
    Future<String> openImpl({
      required String kind,
      String? cwd,
      int? cols,
      int? rows,
    }) async {
      final String canonical = TerminalEngineKind.canonicalizeOpenKind(kind);
      final String sid = 'rust-$canonical-${_nextSessionNum++}';
      openSessionKinds[sid] = canonical;
      sessionCwds[sid] = cwd ?? kDefaultWorkspaceCwd;
      sessionSizes[sid] = (cols ?? 120, rows ?? 36);
      opens.add(
        RecordedTerminalOpen(
          sessionId: sid,
          kind: canonical,
          cwd: cwd,
          cols: cols,
          rows: rows,
        ),
      );
      return sid;
    }

    return TerminalFrbBindings(
      isInitialized: () => true,
      terminalOpen: ({required String kind}) => openImpl(kind: kind),
      terminalOpenWithOptions: includeOpenWithOptions ? openImpl : null,
      terminalExec: ({required String id, required String command}) async {
        final String? kind = openSessionKinds[id];
        if (kind == null) {
          throw StateError("terminal session '$id' not found");
        }
        final String cwdBefore = sessionCwds[id] ?? kDefaultWorkspaceCwd;
        final int blockId = _nextBlockId++;
        execs.add(
          RecordedTerminalExec(
            sessionId: id,
            engineKind: kind,
            cwdBefore: cwdBefore,
            command: command,
          ),
        );
        final TerminalCommandExecutionResult? scripted =
            scriptedResponses[command];
        final TerminalCommandExecutionResult resolved;
        if (scripted != null) {
          resolved = TerminalCommandExecutionResult(
            stdout: scripted.stdout,
            stderr: scripted.stderr,
            exitCode: scripted.exitCode,
            elapsedMs: scripted.elapsedMs > 0 ? scripted.elapsedMs : 7,
            updatedCwd: scripted.updatedCwd == kDefaultWorkspaceCwd &&
                    cwdBefore != kDefaultWorkspaceCwd
                ? cwdBefore
                : scripted.updatedCwd,
            blockId: blockId,
            engine: scripted.engine ?? TerminalEngineKind.parseWire(kind),
            diagnostics: scripted.diagnostics,
          );
        } else if (onExec != null) {
          resolved = onExec!(
            sessionId: id,
            engineKind: kind,
            cwd: cwdBefore,
            blockId: blockId,
            command: command,
          );
        } else {
          resolved = _defaultExec(
            id: id,
            kind: kind,
            cwd: cwdBefore,
            blockId: blockId,
            command: command,
          );
        }
        sessionCwds[id] = resolved.updatedCwd;
        return resolved;
      },
      terminalWrite: ({required String id, required String input}) async {
        if (!openSessionKinds.containsKey(id)) {
          throw StateError("terminal session '$id' not found");
        }
        writes.add((id, input));
        return 'ACK[$id]:$input';
      },
      terminalSetCwd: ({required String id, required String cwd}) async {
        if (!openSessionKinds.containsKey(id)) {
          throw StateError("terminal session '$id' not found");
        }
        setCwds.add((id, cwd));
        sessionCwds[id] = cwd;
        return cwd;
      },
      terminalInterrupt: ({required String id}) async {
        if (!openSessionKinds.containsKey(id)) {
          throw StateError("terminal session '$id' not found");
        }
        interrupts.add(id);
        return true;
      },
      terminalResize: ({
        required String id,
        required int cols,
        required int rows,
      }) async {
        if (!openSessionKinds.containsKey(id)) {
          throw StateError("terminal session '$id' not found");
        }
        resizes.add((id, cols, rows));
        sessionSizes[id] = (cols, rows);
      },
      terminalStream: ({
        required String id,
        required BigInt sinceSeq,
      }) async {
        final List<String> all = sessionStreamLines[id] ?? const <String>[];
        final int since = sinceSeq.toInt();
        return all.where((String raw) {
          final TerminalStreamChunk chunk = decodeTerminalStreamChunk(raw);
          return switch (chunk) {
            TerminalDecodedChunk(:final int seq) => seq > since,
            TerminalPlainChunk() => since == 0,
          };
        }).toList(growable: false);
      },
      terminalClose: ({required String id}) async {
        openSessionKinds.remove(id);
        closes.add(id);
      },
      completeSessionInput: _completeSession,
      completeInput: ({
        required String engineId,
        required String line,
        required int cursorBytePos,
      }) {
        final TerminalCompletionSnapshot snap = _completeSession(
          id: null,
          engineId: engineId,
          line: line,
          cursorBytePos: cursorBytePos,
        );
        if (snap.candidates.isEmpty) return const <String>[];
        final String clean = TerminalUtf8Bounds.stripLoneSurrogates(line);
        final int startUnit = TerminalUtf8Bounds.utf8ByteToUtf16Offset(
          clean,
          snap.replaceStartByte,
        );
        final int rawEndUnit = TerminalUtf8Bounds.utf8ByteToUtf16Offset(
          clean,
          snap.replaceEndByte,
        );
        final int endUnit = rawEndUnit < startUnit ? startUnit : rawEndUnit;
        final String prefix = clean.substring(0, startUnit);
        final String suffix = clean.substring(endUnit);
        return snap.candidates
            .map(
              (TerminalCompletionCandidate c) =>
                  '$prefix${c.insertText}$suffix',
            )
            .toList(growable: false);
      },
      highlightInput: ({required String engineId, required String line}) {
        final String canonical =
            TerminalEngineKind.canonicalizeOpenKind(engineId);
        highlightQueries.add((canonical, line));
        final TerminalHighlightInputFn? custom = onHighlight;
        if (custom != null) {
          return custom(engineId: canonical, line: line);
        }
        return _defaultHighlight(canonical, line);
      },
    );
  }

  TerminalCommandExecutionResult _defaultExec({
    required String id,
    required String kind,
    required String cwd,
    required int blockId,
    required String command,
  }) {
    final TerminalEngineKind engine = TerminalEngineKind.parseWire(kind);
    if (command == 'pwd') {
      return TerminalCommandExecutionResult(
        stdout: cwd,
        exitCode: 0,
        elapsedMs: 4,
        updatedCwd: cwd,
        blockId: blockId,
        engine: engine,
      );
    }
    if (command == 'cd ..') {
      final List<String> segs =
          cwd.split('/').where((String s) => s.isNotEmpty).toList();
      final String parent = segs.length <= 1
          ? '/${segs.join('/')}'
          : '/${segs.sublist(0, segs.length - 1).join('/')}';
      return TerminalCommandExecutionResult(
        stdout: '',
        exitCode: 0,
        elapsedMs: 3,
        updatedCwd: parent,
        blockId: blockId,
        engine: engine,
      );
    }
    return TerminalCommandExecutionResult(
      stdout: 'OUT[$id]:$command',
      exitCode: 0,
      elapsedMs: 5,
      updatedCwd: cwd,
      blockId: blockId,
      engine: engine,
    );
  }

  TerminalCompletionSnapshot _completeSession({
    String? id,
    required String engineId,
    required String line,
    required int cursorBytePos,
  }) {
    final String canonical = TerminalEngineKind.canonicalizeOpenKind(engineId);
    completionQueries.add((id, canonical, line, cursorBytePos));
    final TerminalCompletionSnapshot? exact =
        scriptedCompletions[(canonical, line)];
    if (exact != null) {
      return exact;
    }
    return TerminalCompletionSnapshot.empty;
  }

  static List<TerminalHighlightSpan> _defaultHighlight(
    String canonicalEngine,
    String line,
  ) {
    final List<int> bytes = utf8.encode(line);
    if (bytes.isEmpty) return const <TerminalHighlightSpan>[];
    final int firstSpace = bytes.indexOf(0x20);
    final int firstEnd = firstSpace < 0 ? bytes.length : firstSpace;
    final TerminalSyntaxTokenKind firstKind = canonicalEngine == 'monty_repl'
        ? TerminalSyntaxTokenKind.keyword
        : TerminalSyntaxTokenKind.commandOrBuiltin;
    if (firstEnd == bytes.length) {
      return <TerminalHighlightSpan>[
        TerminalHighlightSpan(startByte: 0, endByte: firstEnd, kind: firstKind),
      ];
    }
    return <TerminalHighlightSpan>[
      TerminalHighlightSpan(startByte: 0, endByte: firstEnd, kind: firstKind),
      TerminalHighlightSpan(
        startByte: firstEnd + 1,
        endByte: bytes.length,
        kind: TerminalSyntaxTokenKind.flagOrMagic,
      ),
    ];
  }
}
