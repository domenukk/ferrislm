import 'dart:async';

import 'package:flutter/foundation.dart' show debugPrint;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../rust/api/chat.dart' as rust_chat;
import 'models/terminal_models.dart';
import 'terminal_command_helpers.dart';

/// Bookkeeping that keeps the human-visible console in lock-step with what the
/// agent is doing *right now*:
///
/// - **De-duplication.** A single agent `shell` / `python` call reaches the app
///   twice: as chat tool events (`ToolCallStarted` / `ToolStreamChunk` /
///   `ToolCallCompleted`) *and* as terminal-hub events (`TerminalBlockStarted` /
///   `TerminalOutputDelta` / `TerminalBlockFinished`). [linkTerminalBlock] pairs
///   them so the console shows one live entry instead of two copies.
/// - **Frame-coalesced streaming.** High-volume output deltas are buffered and
///   flushed at most once per ~frame ([flushInterval]) so a chatty build log
///   streams smoothly instead of rebuilding the console for every chunk.
/// - **Idempotent Python mirroring.** Agent Python code is mirrored into the
///   shared IPython namespace exactly once per execution, even though the same
///   block is re-derived from many events and studio snapshots.
/// - **Real interruption.** [cancelLinkedToolCall] lets `[Stop]` in the console
///   cancel the underlying agent tool call instead of only relabelling the UI.
abstract final class AgentConsoleLiveLink {
  /// Upper bound on how long streamed output waits before reaching the screen.
  static const Duration flushInterval = Duration(milliseconds: 16);

  /// Tool-derived console ids live far above Rust terminal-hub block ids and
  /// local user cell ids so the three sources can never collide.
  static const int toolBlockIdBase = 1000000;

  static final Map<String, int> _terminalBlockForCall = <String, int>{};
  static final Map<int, String> _callForTerminalBlock = <int, String>{};
  static final Map<String, String> _convForCall = <String, String>{};

  static final Set<String> _pythonSyncedKeys = <String>{};
  static final Map<String, DateTime> _recentPythonCode = <String, DateTime>{};

  static final Map<int, _PendingDelta> _pending = <int, _PendingDelta>{};
  static Timer? _flushTimer;
  static void Function(
          int blockId, String out, String err, Ref? ref, WidgetRef? widgetRef)?
      _flushSink;

  /// Injectable for tests; defaults to the Rust `cancel_tool_call` FFI.
  static Future<void> Function(String conv, String callId) cancelToolCallHook =
      (String conv, String callId) =>
          rust_chat.cancelToolCall(conv: conv, callId: callId);

  /// Clears all links, pending output, and mirrored-execution memory.
  static void reset() {
    _terminalBlockForCall.clear();
    _callForTerminalBlock.clear();
    _convForCall.clear();
    _pythonSyncedKeys.clear();
    _recentPythonCode.clear();
    _pending.clear();
    _flushTimer?.cancel();
    _flushTimer = null;
  }

  static void rememberConversation(String callId, String? convId) {
    if (convId != null && convId.isNotEmpty) _convForCall[callId] = convId;
  }

  static int? terminalBlockForCall(String callId) =>
      _terminalBlockForCall[callId];

  static String? callForTerminalBlock(int blockId) =>
      _callForTerminalBlock[blockId];

  static bool isLinkedCall(String callId) =>
      _terminalBlockForCall.containsKey(callId);

  static void link(String callId, int terminalBlockId) {
    _terminalBlockForCall[callId] = terminalBlockId;
    _callForTerminalBlock[terminalBlockId] = callId;
  }

  /// Picks the running tool-derived block that a freshly started terminal-hub
  /// block belongs to: same kind (Python vs shell), not yet linked, preferring
  /// an exact command match and otherwise the most recently started call.
  static String? findCallForTerminalStart({
    required Map<String, int> toolBlockIdsByCall,
    required List<TerminalCommandBlock> knownBlocks,
    required bool isPython,
    required String command,
  }) {
    String norm(String s) => s.trim().replaceAll(RegExp(r'\s+'), ' ');
    final String target = norm(command);
    String? fallback;
    for (final MapEntry<String, int> e in toolBlockIdsByCall.entries) {
      if (_terminalBlockForCall.containsKey(e.key)) continue;
      final TerminalCommandBlock? b = knownBlocks
          .where((TerminalCommandBlock k) => k.id == e.value)
          .firstOrNull;
      if (b == null || b.status != TerminalBlockStatus.running) continue;
      final bool blockIsPython =
          b.origin == TerminalExecutionOrigin.agentPython;
      if (blockIsPython != isPython) continue;
      final String cmd = norm(b.command);
      if (cmd == target || target.contains(cmd) || cmd.contains(target)) {
        return e.key;
      }
      fallback = e.key; // insertion order ⇒ last one is the most recent call
    }
    return fallback;
  }

  /// Mirrors agent Python [code] into the shared IPython namespace once per
  /// execution [key] (and never twice for the same code within a few seconds,
  /// which covers the tool-event + terminal-event double delivery).
  static void syncPythonOnce(String key, String code, int blockNumber) {
    final String normalized =
        TerminalCommandHelpers.normalizeSnippetPreservingIndentation(code);
    if (normalized.isEmpty || !_pythonSyncedKeys.add(key)) return;
    if (_pythonSyncedKeys.length > 2048) {
      _pythonSyncedKeys.remove(_pythonSyncedKeys.first);
    }
    final DateTime now = DateTime.now();
    final DateTime? last = _recentPythonCode[normalized];
    _recentPythonCode[normalized] = now;
    if (_recentPythonCode.length > 256) {
      _recentPythonCode.remove(_recentPythonCode.keys.first);
    }
    if (last != null && now.difference(last) < const Duration(seconds: 10)) {
      return;
    }
    // Forward into Rust WASM WebTerminalSession when present; on native hosts
    // Rust TerminalSessionHub already owns the shared MontyRepl namespace.
    TerminalCommandHelpers.tryExecuteWasmRustTerminal(
      command: normalized,
      currentCwd: kDefaultWorkspaceCwd,
      engine: TerminalEngineKind.montyRepl,
    );
  }

  /// Queues an output delta for [blockId]; [sink] applies the merged text.
  static void enqueueDelta({
    required int blockId,
    required String text,
    required bool isStderr,
    required Ref? ref,
    required WidgetRef? widgetRef,
    required void Function(
            int blockId, String out, String err, Ref? ref, WidgetRef? widgetRef)
        sink,
  }) {
    _flushSink = sink;
    final _PendingDelta p =
        _pending.putIfAbsent(blockId, () => _PendingDelta(ref, widgetRef));
    (isStderr ? p.err : p.out).write(text);
    p.ref ??= ref;
    p.widgetRef ??= widgetRef;
    _flushTimer ??= Timer(flushInterval, flush);
  }

  /// Applies all buffered output immediately (also called before a block is
  /// finished/stopped so no trailing output is lost or reordered).
  static void flush([int? onlyBlockId]) {
    final void Function(int, String, String, Ref?, WidgetRef?)? sink =
        _flushSink;
    if (sink == null) {
      _pending.clear();
      return;
    }
    final List<int> ids =
        onlyBlockId == null ? _pending.keys.toList() : <int>[onlyBlockId];
    for (final int id in ids) {
      final _PendingDelta? p = _pending.remove(id);
      if (p == null) continue;
      sink(id, p.out.toString(), p.err.toString(), p.ref, p.widgetRef);
    }
    if (_pending.isEmpty) {
      _flushTimer?.cancel();
      _flushTimer = null;
    }
  }

  /// Cancels the agent tool call behind console block [blockId], if known.
  static void cancelLinkedToolCall(int blockId, {String? callId}) {
    final String? resolvedCall = callId ?? _callForTerminalBlock[blockId];
    if (resolvedCall == null) return;
    final String? conv = _convForCall[resolvedCall];
    if (conv == null) return;
    try {
      unawaited(
        cancelToolCallHook(conv, resolvedCall).then<void>(
          (_) {},
          onError: (Object err, StackTrace st) {
            debugPrint('[TerminalAgentLiveLink] cancelToolCall failed: $err');
          },
        ),
      );
    } on Object catch (err) {
      debugPrint('[TerminalAgentLiveLink] cancelToolCall unavailable: $err');
    }
  }
}

class _PendingDelta {
  _PendingDelta(this.ref, this.widgetRef);

  final StringBuffer out = StringBuffer();
  final StringBuffer err = StringBuffer();
  Ref? ref;
  WidgetRef? widgetRef;
}
