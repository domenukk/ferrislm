import 'package:flutter/material.dart';

import 'models/terminal_models.dart';
import 'terminal_agent_tool_dispatcher.dart';
import 'terminal_fallback_completions.dart';
import 'terminal_workspace_command_runner.dart';

/// Completion, scalar-safe UTF-8 byte-range replacement, filtering, and chronological
/// block-merging helpers for [UserTerminalPane] backed by Rust SSOT
/// `terminal_complete_session_input` (`L181.B`).
abstract final class TerminalCompletionHelper {
  static const int maxAutocompleteSuggestions = 6;
  static const String _historyKindBadge = 'history';
  static const String _historyDetail = 'Recent command';
  static const String _adaptedKindBadge = 'completion';
  static const String _adaptedDetail = 'Terminal completion';
  static const String _pythonAsyncDetail = 'Python symbol';
  static const String _shellAsyncDetail = 'Shell command';
  static const double _viewportHorizontalPadPx = 24.0;
  static const double _approxCellWidthPx = 7.8;
  static const double _approxCellHeightPx = 18.0;
  static const int _minViewportCols = 20;
  static const int _maxViewportCols = 500;
  static const int _minViewportRows = 4;
  static const int _maxViewportRows = 200;

  static TerminalCompletionKind _defaultCompletionKind(
    TerminalEngineKind engine,
  ) =>
      engine == TerminalEngineKind.montyRepl
          ? TerminalCompletionKind.builtin
          : TerminalCompletionKind.applet;

  /// Returns a copy of [block] with optional field overrides.
  static TerminalCommandBlock copyBlock(
    TerminalCommandBlock block, {
    String? cwd,
    String? stdout,
    String? stderr,
    int? exitCode,
    TerminalBlockStatus? status,
    List<DiagnosticSlice>? diagnostics,
  }) =>
      TerminalCommandBlock(
        id: block.id,
        command: block.command,
        cwd: cwd ?? block.cwd,
        stdout: stdout ?? block.stdout,
        stderr: stderr ?? block.stderr,
        exitCode: exitCode ?? block.exitCode,
        durationMs: block.durationMs,
        engine: block.engine,
        status: status ?? block.status,
        origin: block.origin,
        diagnostics: diagnostics ?? block.diagnostics,
      );

  /// Returns the deduplicated reverse history entry matching [query] at [skip].
  static String? findReverseHistoryMatch(
    List<String> history, {
    required String query,
    required int skip,
  }) {
    if (history.isEmpty) return null;
    final String needle = query.toLowerCase();
    final List<String> matches = <String>[];
    for (final String entry in history.reversed) {
      if ((needle.isEmpty || entry.toLowerCase().contains(needle)) &&
          !matches.contains(entry)) {
        matches.add(entry);
      }
    }
    return matches.isEmpty ? null : matches[skip % matches.length];
  }

  /// Computes bounded terminal `(cols, rows)` from [constraints], or `null` if unbounded/empty.
  static (int, int)? computeViewportGrid(BoxConstraints constraints) {
    if (!constraints.hasBoundedWidth ||
        !constraints.hasBoundedHeight ||
        !constraints.maxWidth.isFinite ||
        !constraints.maxHeight.isFinite ||
        constraints.maxWidth <= 0 ||
        constraints.maxHeight <= 0) {
      return null;
    }
    final double usableWidth =
        (constraints.maxWidth - _viewportHorizontalPadPx).clamp(
      _approxCellWidthPx,
      constraints.maxWidth,
    );
    final int cols = (usableWidth / _approxCellWidthPx)
        .floor()
        .clamp(_minViewportCols, _maxViewportCols);
    final int rows = (constraints.maxHeight / _approxCellHeightPx)
        .floor()
        .clamp(_minViewportRows, _maxViewportRows);
    return (cols, rows);
  }

  /// Reduces [chunks] into `(stdoutDelta, stderrDelta, nextSeq)` advancing monotonically from [lastSeq].
  static (String, String, int) reduceStreamChunks(
    List<TerminalStreamChunk> chunks, {
    required int lastSeq,
  }) {
    int nextSeq = lastSeq;
    final StringBuffer outBuf = StringBuffer();
    final StringBuffer errBuf = StringBuffer();
    for (final TerminalStreamChunk chunk in chunks) {
      switch (chunk) {
        case TerminalDecodedChunk(
            :final int seq,
            :final String text,
            :final bool isStderr,
          ):
          if (seq > nextSeq) {
            nextSeq = seq;
          }
          if (isStderr) {
            errBuf.write(text);
          } else {
            outBuf.write(text);
          }
        case TerminalPlainChunk(:final String text):
          if (outBuf.isNotEmpty) {
            outBuf.writeln();
          }
          outBuf.write(text);
      }
    }
    return (outBuf.toString(), errBuf.toString(), nextSeq);
  }

  /// Resolves the structured Rust SSOT [TerminalCompletionSnapshot] at the caret of [controller].
  ///
  /// Clamps mid-surrogate UTF-16 carets (`0xDC00..0xDFFF`) to valid Unicode scalar boundaries
  /// so 4-byte emojis (`🚀`) and unpaired surrogates never corrupt byte offsets or emit `U+FFFD`.
  /// When the input is empty and [commandHistory] is non-empty, returns recent history items as
  /// structured full-line candidates; when only legacy `completeInput` is wired, adapts its output
  /// into a byte-exact [TerminalCompletionSnapshot].
  static TerminalCompletionSnapshot computeStructuredSnapshot({
    required TextEditingController controller,
    required TerminalEngineKind activeEngine,
    String? sessionId,
    List<String> commandHistory = const <String>[],
    bool includeLocalFallback = true,
  }) {
    final String rawInput = controller.text;
    final String trimmed = rawInput.trimLeft();
    if (trimmed.isEmpty && commandHistory.isNotEmpty) {
      final List<TerminalCompletionCandidate> recent =
          <TerminalCompletionCandidate>[];
      final Set<String> seen = <String>{};
      for (final String cmd in commandHistory.reversed) {
        if (!cmd.contains('\n') && seen.add(cmd)) {
          recent.add(
            TerminalCompletionCandidate(
              insertText: cmd,
              displayLabel: cmd,
              kind: _defaultCompletionKind(activeEngine),
              kindBadge: _historyKindBadge,
              detail: _historyDetail,
            ),
          );
        }
        if (recent.length == maxAutocompleteSuggestions) {
          break;
        }
      }
      if (recent.isNotEmpty) {
        return TerminalCompletionSnapshot(
          replaceStartByte: 0,
          replaceEndByte: TerminalUtf8Bounds.utf8ByteLength(rawInput),
          commonPrefix: '',
          candidates: recent,
        );
      }
    }

    final int rawCaret = controller.selection.isValid
        ? controller.selection.baseOffset
        : rawInput.length;
    final int cursorBytePos =
        TerminalUtf8Bounds.utf16OffsetToUtf8Byte(rawInput, rawCaret);
    final String safeInput = TerminalUtf8Bounds.stripLoneSurrogates(rawInput);
    final int totalBytes = TerminalUtf8Bounds.utf8ByteLength(safeInput);
    final String? lastExecuted =
        commandHistory.isNotEmpty ? commandHistory.last : null;

    // 1. Live-session structured Rust SSOT completion (`terminal_complete_session_input`).
    final TerminalCompletionSnapshot rawSnapshot =
        TerminalWorkspaceCommandRunner.completeSessionInput(
      sessionId: sessionId,
      engine: activeEngine,
      line: safeInput,
      cursorBytePos: cursorBytePos,
    );
    if (rawSnapshot.candidates.isNotEmpty) {
      final int startUnit = TerminalUtf8Bounds.utf8ByteToUtf16Offset(
        safeInput,
        rawSnapshot.replaceStartByte.clamp(0, totalBytes),
      );
      final int rawEndUnit = TerminalUtf8Bounds.utf8ByteToUtf16Offset(
        safeInput,
        rawSnapshot.replaceEndByte.clamp(0, totalBytes),
      );
      final int endUnit = rawEndUnit < startUnit ? startUnit : rawEndUnit;
      final int alignedStartByte =
          TerminalUtf8Bounds.utf16OffsetToUtf8Byte(safeInput, startUnit);
      final int alignedEndByte =
          TerminalUtf8Bounds.utf16OffsetToUtf8Byte(safeInput, endUnit);
      final String before = safeInput.substring(0, startUnit);
      final String after = safeInput.substring(endUnit);
      final List<TerminalCompletionCandidate> filtered = rawSnapshot.candidates
          .where((TerminalCompletionCandidate candidate) {
            final String preview = '$before${candidate.insertText}$after';
            return preview != safeInput &&
                (trimmed.isNotEmpty || preview != lastExecuted);
          })
          .take(maxAutocompleteSuggestions)
          .toList(growable: false);
      if (filtered.isNotEmpty) {
        return TerminalCompletionSnapshot(
          replaceStartByte: alignedStartByte,
          replaceEndByte: alignedEndByte,
          commonPrefix: rawSnapshot.commonPrefix,
          candidates: filtered,
        );
      }
    }

    // 2. Adapt string-based `terminal_complete_input` callback when explicitly injected.
    final List<String>? ffiCompletions =
        TerminalWorkspaceCommandRunner.completeInput(
      engineId: activeEngine.wireName,
      line: safeInput,
      cursorBytePos: cursorBytePos,
    );
    if (ffiCompletions != null && ffiCompletions.isNotEmpty) {
      final int leadingLen = safeInput.length - safeInput.trimLeft().length;
      final int leadingBytes =
          TerminalUtf8Bounds.utf16OffsetToUtf8Byte(safeInput, leadingLen);
      final String leading = safeInput.substring(0, leadingLen);
      final int caretUnit =
          TerminalUtf8Bounds.utf8ByteToUtf16Offset(safeInput, cursorBytePos);
      final String after = safeInput.substring(caretUnit);
      final List<TerminalCompletionCandidate> adapted = ffiCompletions
          .where(
            (String cmd) =>
                cmd != safeInput && (trimmed.isNotEmpty || cmd != lastExecuted),
          )
          .take(maxAutocompleteSuggestions)
          .map((String cmd) {
        final String stripped = (leadingLen > 0 && cmd.startsWith(leading))
            ? cmd.substring(leadingLen)
            : cmd;
        final String insertText = (after.isNotEmpty && stripped.endsWith(after))
            ? stripped.substring(0, stripped.length - after.length)
            : stripped;
        return TerminalCompletionCandidate(
          insertText: insertText,
          displayLabel: insertText,
          kind: _defaultCompletionKind(activeEngine),
          kindBadge: _adaptedKindBadge,
          detail: _adaptedDetail,
        );
      }).toList(growable: false);
      if (adapted.isNotEmpty) {
        final int safeEnd =
            cursorBytePos < leadingBytes ? leadingBytes : cursorBytePos;
        return TerminalCompletionSnapshot(
          replaceStartByte: leadingBytes,
          replaceEndByte: safeEnd,
          commonPrefix: '',
          candidates: adapted,
        );
      }
    }

    // 3. Concise local Python/Shell hint catalog when Rust FFI has not hydrated yet.
    if (includeLocalFallback) {
      return TerminalFallbackCompletions.computeFallbackSnapshot(
        safeInput: safeInput,
        cursorBytePos: cursorBytePos,
        activeEngine: activeEngine,
        commandHistory: commandHistory,
        maxSuggestions: maxAutocompleteSuggestions,
      );
    }
    return TerminalCompletionSnapshot.empty;
  }

  /// Applies a structured [TerminalCompletionCandidate] using scalar-safe Rust UTF-8 byte bounds,
  /// preserving trailing text after the replaced token and placing the caret right after [candidate].
  static void applyStructuredCandidate(
    TextEditingController controller,
    TerminalCompletionSnapshot snapshot,
    TerminalCompletionCandidate candidate,
  ) {
    final String safeText =
        TerminalUtf8Bounds.stripLoneSurrogates(controller.text);
    final int totalBytes = TerminalUtf8Bounds.utf8ByteLength(safeText);
    final int startUnit = TerminalUtf8Bounds.utf8ByteToUtf16Offset(
      safeText,
      snapshot.replaceStartByte.clamp(0, totalBytes),
    );
    final int rawEndUnit = TerminalUtf8Bounds.utf8ByteToUtf16Offset(
      safeText,
      snapshot.replaceEndByte.clamp(0, totalBytes),
    );
    final int endUnit = rawEndUnit < startUnit ? startUnit : rawEndUnit;
    final String before = safeText.substring(0, startUnit);
    final String cleanInsert =
        TerminalUtf8Bounds.stripLoneSurrogates(candidate.insertText);
    final String after = safeText.substring(endUnit);
    final String nextText = '$before$cleanInsert$after';
    final int nextCaret = before.length + cleanInsert.length;
    controller.value = TextEditingValue(
      text: nextText,
      selection: TextSelection.collapsed(offset: nextCaret),
    );
  }

  /// Resolves the active autocomplete snapshot, merging async Rust completions when sync candidates are empty.
  static TerminalCompletionSnapshot resolveEffectiveSnapshot({
    required TextEditingController controller,
    required TerminalEngineKind activeEngine,
    required String? sessionId,
    required List<String> commandHistory,
    required List<String> asyncRustSuggestions,
    required String asyncSuggestionInput,
  }) {
    final TerminalCompletionSnapshot syncSnap = computeStructuredSnapshot(
      controller: controller,
      activeEngine: activeEngine,
      sessionId: sessionId,
      commandHistory: commandHistory,
      includeLocalFallback: false,
    );
    if (syncSnap.candidates.isEmpty &&
        asyncRustSuggestions.isNotEmpty &&
        asyncSuggestionInput == controller.text) {
      return TerminalCompletionSnapshot(
        replaceStartByte: 0,
        replaceEndByte: TerminalUtf8Bounds.utf8ByteLength(controller.text),
        commonPrefix: '',
        candidates: asyncRustSuggestions
            .map(
              (String s) => TerminalCompletionCandidate(
                insertText: s,
                displayLabel: s,
                kind: activeEngine == TerminalEngineKind.montyRepl
                    ? TerminalCompletionKind.builtin
                    : TerminalCompletionKind.applet,
                kindBadge: _adaptedKindBadge,
                detail: activeEngine == TerminalEngineKind.montyRepl
                    ? _pythonAsyncDetail
                    : _shellAsyncDetail,
              ),
            )
            .toList(growable: false),
      );
    }
    if (syncSnap.candidates.isNotEmpty) {
      return syncSnap;
    }
    final String rawInput = controller.text;
    final int rawCaret = controller.selection.isValid
        ? controller.selection.baseOffset
        : rawInput.length;
    return TerminalFallbackCompletions.computeFallbackSnapshot(
      safeInput: TerminalUtf8Bounds.stripLoneSurrogates(rawInput),
      cursorBytePos:
          TerminalUtf8Bounds.utf16OffsetToUtf8Byte(rawInput, rawCaret),
      activeEngine: activeEngine,
      commandHistory: commandHistory,
      maxSuggestions: maxAutocompleteSuggestions,
    );
  }

  /// Returns `true` when [snapshot] is non-empty and every candidate exactly matches
  /// the token already typed inside `[replaceStartByte, replaceEndByte)`.
  static bool allCandidatesExactlyMatchToken(
    String text,
    TerminalCompletionSnapshot snapshot,
  ) {
    if (snapshot.candidates.isEmpty) {
      return false;
    }
    final String safeText = TerminalUtf8Bounds.stripLoneSurrogates(text);
    final int totalBytes = TerminalUtf8Bounds.utf8ByteLength(safeText);
    final int startUnit = TerminalUtf8Bounds.utf8ByteToUtf16Offset(
      safeText,
      snapshot.replaceStartByte.clamp(0, totalBytes),
    );
    final int rawEndUnit = TerminalUtf8Bounds.utf8ByteToUtf16Offset(
      safeText,
      snapshot.replaceEndByte.clamp(0, totalBytes),
    );
    final int endUnit = rawEndUnit < startUnit ? startUnit : rawEndUnit;
    final String typedToken = safeText.substring(startUnit, endUnit);
    return snapshot.candidates.every(
      (TerminalCompletionCandidate c) =>
          TerminalUtf8Bounds.stripLoneSurrogates(c.insertText) == typedToken,
    );
  }

  /// Merges widget, studio, bridge, live-agent, and local interactive blocks chronologically.
  static List<TerminalCommandBlock> mergeChronologicalBlocks({
    required bool cleared,
    required List<TerminalCommandBlock> widgetBlocks,
    required List<TerminalCommandBlock> studioBlocks,
    required List<TerminalCommandBlock> bridgeBlocks,
    required List<TerminalCommandBlock> localBlocks,
    required Map<int, TerminalCommandBlock> blockMutations,
    required Map<int, int> arrivalOrder,
    required int Function() nextArrivalIndex,
  }) {
    if (cleared) {
      return const <TerminalCommandBlock>[];
    }
    final Map<int, TerminalCommandBlock> byId = <int, TerminalCommandBlock>{};
    for (final TerminalCommandBlock b in widgetBlocks) {
      byId[b.id] = blockMutations[b.id] ?? b;
    }
    for (final TerminalCommandBlock b in studioBlocks) {
      byId[b.id] = blockMutations[b.id] ?? b;
    }
    for (final TerminalCommandBlock b in bridgeBlocks) {
      byId[b.id] = blockMutations[b.id] ?? b;
    }
    for (final TerminalCommandBlock b
        in TerminalAgentToolDispatcher.liveBlocksNotifier.value) {
      byId[b.id] = blockMutations[b.id] ?? b;
    }
    for (final TerminalCommandBlock b in localBlocks) {
      byId[b.id] = blockMutations[b.id] ?? b;
    }
    for (final int id in byId.keys) {
      arrivalOrder.putIfAbsent(id, nextArrivalIndex);
    }
    final List<TerminalCommandBlock> merged = byId.values.toList();
    merged.sort(
      (TerminalCommandBlock a, TerminalCommandBlock b) =>
          arrivalOrder[a.id]!.compareTo(arrivalOrder[b.id]!),
    );
    return merged;
  }

  /// Filters raw scrollback lines by lowercase [normalizedQuery].
  static List<String> filterLines(List<String> lines, String normalizedQuery) {
    if (normalizedQuery.isEmpty) {
      return lines;
    }
    return lines
        .where((String line) => line.toLowerCase().contains(normalizedQuery))
        .toList(growable: false);
  }

  static const Set<String> interactiveTuiBinaries = <String>{
    'vim',
    'nvim',
    'vi',
    'nano',
    'htop',
    'top',
    'less',
    'more',
    'man',
    'tmux',
  };

  /// Parses simple interactive full-screen TUI commands (e.g. `vim src/lib.rs`, `htop`, `less Cargo.toml`)
  /// so `Full PTY` command-block mode can hand them off directly to [TerminalVt100View].
  static (String, List<String>)? parseInteractiveTuiCommand(String rawCommand) {
    final String trimmed = rawCommand.trim();
    if (trimmed.isEmpty ||
        trimmed.contains('\n') ||
        trimmed.contains('|') ||
        trimmed.contains(';') ||
        trimmed.contains('&&') ||
        trimmed.contains('>') ||
        trimmed.contains('<')) {
      return null;
    }
    final List<String> tokens = _tokenizeSimpleShellWords(trimmed);
    if (tokens.isEmpty) {
      return null;
    }
    final String prog = tokens.first;
    final String base = prog.split('/').last;
    if (!interactiveTuiBinaries.contains(base)) {
      return null;
    }
    if (tokens
        .any((String t) => t == '--version' || t == '-V' || t == '--help')) {
      return null;
    }
    return (prog, tokens.sublist(1));
  }

  static List<String> _tokenizeSimpleShellWords(String input) {
    final List<String> words = <String>[];
    final StringBuffer current = StringBuffer();
    String? quote;
    for (int i = 0; i < input.length; i++) {
      final String ch = input[i];
      if (quote != null) {
        if (ch == quote) {
          quote = null;
        } else {
          current.write(ch);
        }
      } else if (ch == "'" || ch == '"') {
        quote = ch;
      } else if (ch == ' ' || ch == '\t') {
        if (current.isNotEmpty) {
          words.add(current.toString());
          current.clear();
        }
      } else {
        current.write(ch);
      }
    }
    if (current.isNotEmpty) {
      words.add(current.toString());
    }
    return words;
  }

  /// Resolves the target console engine when loading or interacting with [block].
  static TerminalEngineKind resolveBlockConsoleEngine(
    TerminalCommandBlock block,
  ) {
    final bool isPython = block.origin == TerminalExecutionOrigin.agentPython ||
        block.engine == TerminalEngineKind.montyRepl;
    if (isPython) {
      return TerminalEngineKind.montyRepl;
    }
    return block.engine == TerminalEngineKind.montyRepl
        ? TerminalEngineKind.sandboxedShell
        : block.engine;
  }

  /// Resolves the non-empty lines available for `Attach last N lines` across `VT100`, scrollback, or blocks.
  static List<String> resolveAttachableLines({
    required String? vt100PlainText,
    required List<String> activeScrollback,
    required List<TerminalCommandBlock> activeBlocks,
  }) {
    if (vt100PlainText != null) {
      return vt100PlainText
          .split('\n')
          .where((String l) => l.trim().isNotEmpty)
          .toList(growable: false);
    }
    if (activeScrollback.isNotEmpty) {
      return activeScrollback;
    }
    return activeBlocks
        .expand(
          (TerminalCommandBlock b) =>
              b.formatTranscript().trimRight().split('\n'),
        )
        .toList(growable: false);
  }

  /// Filters structured terminal command blocks by lowercase [normalizedQuery].
  static List<TerminalCommandBlock> filterBlocks(
    List<TerminalCommandBlock> blocks,
    String normalizedQuery,
  ) {
    if (normalizedQuery.isEmpty) {
      return blocks;
    }
    return blocks
        .where(
          (TerminalCommandBlock b) =>
              b.command.toLowerCase().contains(normalizedQuery) ||
              b.stdout.toLowerCase().contains(normalizedQuery) ||
              b.stderr.toLowerCase().contains(normalizedQuery),
        )
        .toList(growable: false);
  }
}
