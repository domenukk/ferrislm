import 'dart:async';
import 'dart:convert';

import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/services/ssh_key_vault_service.dart';
import 'terminal_agent_tool_dispatcher.dart';
import 'terminal_command_helpers.dart';
import 'terminal_frb_bindings.dart';
import 'widgets/terminal_command_block_card.dart';

export 'terminal_command_helpers.dart';
export 'terminal_frb_bindings.dart';
export 'terminal_syntax_text_editing_controller.dart';

/// End-to-end Rust SSOT command runner for interactive terminals and code block snippets (`L181.B`).
///
/// Routes all shell and `Monty` IPython REPL commands exclusively through Rust FFI
/// (`terminal_open_with_options`, `terminal_exec`, `terminal_set_cwd`, `terminal_interrupt`,
/// `terminal_stream`, `terminal_resize`, `terminal_close`, `terminal_complete_session_input`,
/// `highlight_terminal_input`) or Rust WASM `WebTerminalSession`. Fails loudly with a typed
/// [TerminalBackendUnavailableReason] diagnostic when neither Rust backend is initialized.
class TerminalWorkspaceCommandRunner {
  const TerminalWorkspaceCommandRunner._();

  static const int defaultPtyCols = 120;
  static const int defaultPtyRows = 36;
  static const String termuxPrefixDir = '/data/data/com.termux/files/usr';
  static const String termuxBinDir = '/data/data/com.termux/files/usr/bin';
  static const String termuxHomeDir = '/data/data/com.termux/files/home';
  static const String _privateKeyDeniedMessage =
      'Permission denied (flm-vcs Write-Only SSH Key Vault): private keys '
      '(id_ed25519 / *.pem) are hardware-sealed in KeystoreSecureTokenStorage '
      'and unreadable by shell or agent.';
  static const String _policyRestrictedMessage =
      'Execution restricted by security policy.';

  static final SshKeyVaultService _fallbackStandaloneVault =
      SshKeyVaultService();
  static final List<String> executedSnippetCommands = <String>[];
  static final Map<String, BigInt> _sessionStreamWatermark = <String, BigInt>{};

  static String? _snippetSessionId;
  static String? _snippetSessionKind;
  static String? _snippetSessionCwd;

  static void resetExecutedSnippetCommands() {
    executedSnippetCommands.clear();
    TerminalAgentToolDispatcher.resetLiveBlocks();
  }

  static TerminalCommandExecutionResult _emptyOk(
    String cwd,
    TerminalEngineKind engine,
  ) =>
      TerminalCommandExecutionResult(
        stdout: '',
        exitCode: 0,
        elapsedMs: 0,
        updatedCwd: cwd,
        engine: engine,
      );

  static TerminalCommandExecutionResult _restrictedResult(
    String cwd,
    TerminalEngineKind engine,
  ) =>
      TerminalCommandExecutionResult(
        stdout: '',
        stderr: _policyRestrictedMessage,
        exitCode: kExitCodeBackendUnavailable,
        updatedCwd: cwd,
        engine: engine,
        backendUnavailable: TerminalBackendUnavailableReason.securityRestricted,
      );

  static TerminalCommandExecutionResult _privateKeyDeniedResult(
    String cwd,
    TerminalEngineKind engine,
  ) =>
      TerminalCommandExecutionResult(
        stdout: '',
        stderr: _privateKeyDeniedMessage,
        exitCode: kExitCodePermissionDenied,
        updatedCwd: cwd,
        engine: engine,
      );

  static String encodeEngineOpenSpec({
    required TerminalEngineKind engine,
    String? cwd,
    bool shareWithAgent = true,
  }) {
    final String cleanCwd = (cwd ?? '').trim();
    if (engine == TerminalEngineKind.termuxBridge &&
        (cleanCwd.isEmpty || cleanCwd == kDefaultWorkspaceCwd) &&
        shareWithAgent) {
      return 'termux';
    }
    if ((cleanCwd.isEmpty || cleanCwd == kDefaultWorkspaceCwd) &&
        shareWithAgent) {
      return engine.wireName;
    }
    return jsonEncode(<String, Object?>{
      'engine': engine.wireName,
      if (cleanCwd.isNotEmpty) 'cwd': cleanCwd,
      'share_with_agent': shareWithAgent,
    });
  }

  static bool get isRustPtyInitialized {
    final TerminalFrbBindings? b = TerminalFrbBindings.active;
    if (b == null) return false;
    try {
      return b.isInitialized?.call() ?? true;
    } on Object {
      return false;
    }
  }

  static TerminalFrbBindings? get _pty =>
      isRustPtyInitialized ? TerminalFrbBindings.active : null;

  /// Computes live-session structured Rust SSOT completions (`terminal_complete_session_input`).
  static TerminalCompletionSnapshot completeSessionInput({
    String? sessionId,
    required TerminalEngineKind engine,
    required String line,
    int? cursorBytePos,
  }) {
    final TerminalCompleteSessionInputFn? fn = _pty?.completeSessionInput;
    if (fn == null) {
      return TerminalCompletionSnapshot.empty;
    }
    final String cleanLine = TerminalUtf8Bounds.stripLoneSurrogates(line);
    final int totalBytes = TerminalUtf8Bounds.utf8ByteLength(cleanLine);
    final int bytePos = (cursorBytePos ?? totalBytes).clamp(0, totalBytes);
    try {
      return fn(
        id: sessionId,
        engineId: engine.wireName,
        line: cleanLine,
        cursorBytePos: bytePos,
      );
    } on Object {
      return TerminalCompletionSnapshot.empty;
    }
  }

  /// Computes Rust SSOT completion strings (`terminal_complete_input`).
  static List<String>? completeInput({
    required String engineId,
    required String line,
    int? cursorBytePos,
  }) {
    final TerminalCompleteInputFn? fn = _pty?.completeInput;
    if (fn == null) return null;
    final String cleanLine = TerminalUtf8Bounds.stripLoneSurrogates(line);
    final int totalBytes = TerminalUtf8Bounds.utf8ByteLength(cleanLine);
    final int bytePos = (cursorBytePos ?? totalBytes).clamp(0, totalBytes);
    return fn(engineId: engineId, line: cleanLine, cursorBytePos: bytePos);
  }

  /// Asynchronously computes live-session Rust SSOT completion strings.
  static Future<List<String>> completeInputAsync({
    required String engineId,
    required String line,
    String? sessionId,
    int? cursorBytePos,
  }) async {
    final String cleanLine = TerminalUtf8Bounds.stripLoneSurrogates(line);
    final int totalBytes = TerminalUtf8Bounds.utf8ByteLength(cleanLine);
    final int bytePos = (cursorBytePos ?? totalBytes).clamp(0, totalBytes);
    final String scopedEngine = (sessionId != null && sessionId.isNotEmpty)
        ? '$sessionId|$engineId'
        : engineId;
    final TerminalCompleteInputAsyncFn? asyncFn = _pty?.completeInputAsync;
    if (asyncFn != null) {
      try {
        final List<String> rustItems = await asyncFn(
          engineId: scopedEngine,
          line: cleanLine,
          cursorBytePos: bytePos,
        );
        if (rustItems.isNotEmpty) {
          return rustItems;
        }
      } on Object {
        // Fall through to synchronous completion binding when async binding is unavailable.
      }
    }
    return completeInput(
          engineId: engineId,
          line: cleanLine,
          cursorBytePos: bytePos,
        ) ??
        const <String>[];
  }

  /// Computes Rust SSOT syntax highlighting spans (`highlight_terminal_input`).
  static List<TerminalHighlightSpan> highlightInput({
    required TerminalEngineKind engine,
    required String line,
  }) {
    final TerminalHighlightInputFn? fn = _pty?.highlightInput;
    final String cleanLine = TerminalUtf8Bounds.stripLoneSurrogates(line);
    if (fn == null || cleanLine.isEmpty) {
      return const <TerminalHighlightSpan>[];
    }
    return fn(engineId: engine.wireName, line: cleanLine);
  }

  static ({String canonicalKind, String? specCwd, bool shareWithAgent})?
      _tryParseJsonOpenSpec(String rawKind) {
    final String trimmed = rawKind.trim();
    if (!trimmed.startsWith('{')) return null;
    try {
      final Object? parsed = jsonDecode(trimmed);
      if (parsed is Map<Object?, Object?> && parsed['engine'] is String) {
        final String canonical = TerminalEngineKind.canonicalizeOpenKind(
            parsed['engine']! as String);
        final String? cwd =
            parsed['cwd'] is String ? (parsed['cwd']! as String).trim() : null;
        final bool share = parsed['share_with_agent'] != false;
        return (
          canonicalKind: canonical,
          specCwd: (cwd != null && cwd.isNotEmpty) ? cwd : null,
          shareWithAgent: share,
        );
      }
    } on FormatException {
      return null;
    }
    return null;
  }

  /// Opens a new Rust terminal session with validated [kind] and direct injection-safe [cwd].
  ///
  /// Throws [UnsupportedTerminalKindException] if [kind] is not a recognized terminal kind.
  /// Never emits raw `cd $cwd` shell commands.
  static Future<String?> openRustPtySession({
    String kind = 'sandboxed_shell',
    int cols = defaultPtyCols,
    int rows = defaultPtyRows,
    String? cwd,
    bool skipShellCd = true,
  }) async {
    final ({
      String canonicalKind,
      String? specCwd,
      bool shareWithAgent
    })? jsonSpec = _tryParseJsonOpenSpec(kind);
    final String canonicalKind = jsonSpec != null
        ? jsonSpec.canonicalKind
        : TerminalEngineKind.canonicalizeOpenKind(kind);
    final TerminalFrbBindings? b = _pty;
    if (b == null) return null;
    final String? cleanCwd =
        (cwd != null && cwd.trim().isNotEmpty) ? cwd : jsonSpec?.specCwd;
    if (jsonSpec != null && !jsonSpec.shareWithAgent) {
      final String id = await b.terminalOpen(kind: kind);
      _sessionStreamWatermark[id] = BigInt.zero;
      await b.terminalResize(id: id, cols: cols, rows: rows);
      return id;
    }
    final TerminalOpenWithOptionsFn? openOpts = b.terminalOpenWithOptions;
    if (openOpts != null) {
      final String id = await openOpts(
        kind: canonicalKind,
        cwd: cleanCwd,
        cols: cols,
        rows: rows,
      );
      _sessionStreamWatermark[id] = BigInt.zero;
      return id;
    }
    final String id = await b.terminalOpen(
      kind: jsonSpec != null ? kind : canonicalKind,
    );
    _sessionStreamWatermark[id] = BigInt.zero;
    await b.terminalResize(id: id, cols: cols, rows: rows);
    final TerminalSetCwdFn? setCwd = b.terminalSetCwd;
    if (setCwd != null && cleanCwd != null) {
      await setCwd(id: id, cwd: cleanCwd);
    }
    return id;
  }

  /// Opens a Rust terminal session for [engine] honoring [cwd] and [shareWithAgent].
  static Future<String?> openRustEngineSession({
    required TerminalEngineKind engine,
    String? cwd,
    bool shareWithAgent = true,
    int cols = defaultPtyCols,
    int rows = defaultPtyRows,
  }) {
    final String spec = encodeEngineOpenSpec(
      engine: engine,
      cwd: cwd,
      shareWithAgent: shareWithAgent,
    );
    return openRustPtySession(
      kind: spec,
      cols: cols,
      rows: rows,
      cwd: cwd,
    );
  }

  /// Updates the working directory of [sessionId] directly via `terminal_set_cwd` (zero shell `cd`).
  static Future<String?> setRustSessionCwd(
    String sessionId,
    String cwd,
  ) async {
    final TerminalSetCwdFn? fn = _pty?.terminalSetCwd;
    if (fn == null || cwd.trim().isEmpty) return null;
    return fn(id: sessionId, cwd: cwd);
  }

  /// Executes [command] on [sessionId] with full structured result fidelity (`exit_code`, `stdout`,
  /// `stderr`, `diagnostics`, `elapsed_ms`, `cwd`) and preserved multi-line indentation.
  static Future<TerminalCommandExecutionResult> execRustSessionCommand({
    required String sessionId,
    required String command,
    required String fallbackCwd,
    required TerminalEngineKind engine,
  }) async {
    final TerminalFrbBindings? b = _pty;
    if (b == null) {
      return TerminalCommandHelpers.backendUnavailableResult(
        currentCwd: fallbackCwd,
        engine: engine,
      );
    }
    final Stopwatch sw = Stopwatch()..start();
    try {
      final TerminalExecFn? execFn = b.terminalExec;
      if (execFn != null) {
        final TerminalCommandExecutionResult res = await execFn(
          id: sessionId,
          command: command,
        );
        sw.stop();
        return TerminalCommandExecutionResult(
          stdout: res.stdout,
          stderr: res.stderr,
          exitCode: res.exitCode,
          elapsedMs: res.elapsedMs > 0 ? res.elapsedMs : sw.elapsedMilliseconds,
          updatedCwd: res.updatedCwd.isEmpty ? fallbackCwd : res.updatedCwd,
          blockId: res.blockId,
          engine: res.engine ?? engine,
          diagnostics: res.diagnostics,
        );
      }
      final BigInt since = _sessionStreamWatermark[sessionId] ?? BigInt.zero;
      final String payload = command.endsWith('\n') ? command : '$command\n';
      final String out = await b.terminalWrite(id: sessionId, input: payload);
      final List<String> chunks =
          await streamRustPtyOutput(sessionId, sinceSeq: since);
      sw.stop();
      if (chunks.isNotEmpty) {
        final (BigInt?, TerminalCommandExecutionResult)? parsed =
            TerminalCommandHelpers.tryParseRustChunkJson(
          chunks.last,
          fallbackCwd: fallbackCwd,
        );
        if (parsed != null) {
          if (parsed.$1 != null) {
            _sessionStreamWatermark[sessionId] = parsed.$1!;
          }
          return parsed.$2;
        }
      }
      return TerminalCommandExecutionResult(
        stdout: out,
        exitCode: 0,
        elapsedMs: sw.elapsedMilliseconds,
        updatedCwd: fallbackCwd,
        engine: engine,
      );
    } on Object catch (err) {
      sw.stop();
      return TerminalCommandExecutionResult(
        stdout: '',
        stderr: err.toString(),
        exitCode: 1,
        elapsedMs: sw.elapsedMilliseconds,
        updatedCwd: fallbackCwd,
        engine: engine,
      );
    }
  }

  /// Compatibility alias delegating to [execRustSessionCommand].
  static Future<TerminalCommandExecutionResult> executeRustSessionCommand({
    required String sessionId,
    required String command,
    required String fallbackCwd,
    TerminalEngineKind engine = TerminalEngineKind.sandboxedShell,
  }) =>
      execRustSessionCommand(
        sessionId: sessionId,
        command: command,
        fallbackCwd: fallbackCwd,
        engine: engine,
      );

  /// Sends raw input bytes directly to an active Rust PTY session.
  static Future<String?> writeRustPtyInput(
    String sessionId,
    String input,
  ) async =>
      _pty?.terminalWrite(id: sessionId, input: input);

  /// Delivers atomic non-blocking `Ctrl+C` (`SIGINT` / `KeyboardInterrupt`) to [sessionId].
  static Future<bool> interruptRustPtySession(String sessionId) async {
    final TerminalFrbBindings? b = _pty;
    if (b == null) return false;
    final TerminalInterruptFn? interruptFn = b.terminalInterrupt;
    if (interruptFn != null) {
      return interruptFn(id: sessionId);
    }
    await b.terminalWrite(id: sessionId, input: '\x03');
    return true;
  }

  static Future<void> resizeRustPty(
    String sessionId, {
    required int cols,
    required int rows,
  }) async {
    await _pty?.terminalResize(id: sessionId, cols: cols, rows: rows);
  }

  static Future<List<String>> streamRustPtyOutput(
    String sessionId, {
    BigInt? sinceSeq,
  }) async =>
      await _pty?.terminalStream(
        id: sessionId,
        sinceSeq: sinceSeq ?? BigInt.zero,
      ) ??
      const <String>[];

  /// Streams typed [TerminalStreamChunk] entries decoded from Rust `terminal_stream`.
  static Future<List<TerminalStreamChunk>> streamDecodedChunks(
    String sessionId, {
    required int sinceSeq,
  }) async {
    final List<String> raw = await streamRustPtyOutput(
      sessionId,
      sinceSeq: BigInt.from(sinceSeq < 0 ? 0 : sinceSeq),
    );
    return raw.map(decodeTerminalStreamChunk).toList(growable: false);
  }

  static Future<void> closeRustPtySession(String sessionId) async {
    _sessionStreamWatermark.remove(sessionId);
    if (_snippetSessionId == sessionId) {
      _snippetSessionId = null;
      _snippetSessionKind = null;
      _snippetSessionCwd = null;
    }
    await _pty?.terminalClose(id: sessionId);
  }

  /// Returns or opens a persistent Rust session matching the exact canonical [kind] and [cwd].
  static Future<String?> getOrCreateSnippetPtySession({
    String kind = 'sandboxed_shell',
    String? cwd,
    int cols = defaultPtyCols,
    int rows = defaultPtyRows,
    bool skipShellCd = true,
  }) async {
    final ({
      String canonicalKind,
      String? specCwd,
      bool shareWithAgent
    })? jsonSpec = _tryParseJsonOpenSpec(kind);
    final String canonicalKind = jsonSpec != null
        ? jsonSpec.canonicalKind
        : TerminalEngineKind.canonicalizeOpenKind(kind);
    final TerminalFrbBindings? b = _pty;
    if (b == null) return null;
    if (_snippetSessionId != null && _snippetSessionKind == canonicalKind) {
      if (cwd != null &&
          cwd.trim().isNotEmpty &&
          cwd != _snippetSessionCwd &&
          b.terminalSetCwd != null) {
        final String updated = await b.terminalSetCwd!(
          id: _snippetSessionId!,
          cwd: cwd,
        );
        _snippetSessionCwd = updated;
      }
      return _snippetSessionId;
    }
    if (_snippetSessionId != null) {
      final String oldSid = _snippetSessionId!;
      _snippetSessionId = null;
      _snippetSessionKind = null;
      _snippetSessionCwd = null;
      await b.terminalClose(id: oldSid);
    }
    final String? sid = await openRustPtySession(
      kind: jsonSpec != null ? kind : canonicalKind,
      cols: cols,
      rows: rows,
      cwd: cwd,
      skipShellCd: skipShellCd,
    );
    if (sid != null) {
      _snippetSessionId = sid;
      _snippetSessionKind = canonicalKind;
      _snippetSessionCwd = cwd;
    }
    return sid;
  }

  /// Compatibility alias delegating to [getOrCreateSnippetPtySession].
  static Future<String?> getOrCreatePersistentPtySession({
    String kind = 'sandboxed_shell',
    String? cwd,
    int cols = defaultPtyCols,
    int rows = defaultPtyRows,
  }) =>
      getOrCreateSnippetPtySession(
        kind: kind,
        cwd: cwd,
        cols: cols,
        rows: rows,
      );

  static Future<void> resetPersistentPtySession() async {
    if (_snippetSessionId != null) {
      final String sid = _snippetSessionId!;
      _snippetSessionId = null;
      _snippetSessionKind = null;
      _snippetSessionCwd = null;
      await closeRustPtySession(sid);
    }
  }

  /// Synchronous execution path: routes through Rust WASM `WebTerminalSession` when loaded,
  /// otherwise fails loudly with [TerminalBackendUnavailableReason.ffiUninitialized].
  static TerminalCommandExecutionResult executeCodeBlockSnippet({
    required String rawCommand,
    String currentCwd = kDefaultWorkspaceCwd,
    TerminalEngineKind activeEngine = TerminalEngineKind.sandboxedShell,
    int blockNumber = 1,
    WidgetRef? ref,
    SshKeyVaultService? vault,
    CodeBlockSecurityPolicy securityPolicy =
        CodeBlockSecurityPolicy.unrestricted,
    void Function(String command, TerminalCommandExecutionResult result)?
        onCommandExecuted,
  }) {
    final bool isShell = activeEngine != TerminalEngineKind.montyRepl;
    if (!securityPolicy.canExecute(
      isRunnable: true,
      isShell: isShell,
      code: rawCommand,
    )) {
      return _restrictedResult(currentCwd, activeEngine);
    }
    final String block =
        TerminalCommandHelpers.normalizeSnippetPreservingIndentation(
      rawCommand,
    );
    if (block.isEmpty) {
      return _emptyOk(currentCwd, activeEngine);
    }
    if (TerminalCommandHelpers.attemptsToReadPrivateKey(block)) {
      final TerminalCommandExecutionResult denied =
          _privateKeyDeniedResult(currentCwd, activeEngine);
      onCommandExecuted?.call(block, denied);
      return denied;
    }
    executedSnippetCommands.add(block);
    final TerminalCommandExecutionResult? wasmRes =
        TerminalCommandHelpers.tryExecuteWasmRustTerminal(
      command: block,
      currentCwd: currentCwd,
      engine: activeEngine,
    );
    final TerminalCommandExecutionResult resolved = wasmRes ??
        TerminalCommandHelpers.backendUnavailableResult(
          currentCwd: currentCwd,
          engine: activeEngine,
        );
    onCommandExecuted?.call(block, resolved);
    return resolved;
  }

  /// Asynchronous snippet execution preserving exact leading indentation & multi-line block structure
  /// and propagating full structured Rust execution metadata (`L181.B`).
  static Future<TerminalCommandExecutionResult> executeCodeBlockSnippetAsync({
    required String rawCommand,
    String currentCwd = kDefaultWorkspaceCwd,
    TerminalEngineKind activeEngine = TerminalEngineKind.sandboxedShell,
    int blockNumber = 1,
    WidgetRef? ref,
    SshKeyVaultService? vault,
    CodeBlockSecurityPolicy securityPolicy =
        CodeBlockSecurityPolicy.unrestricted,
    void Function(String command, TerminalCommandExecutionResult result)?
        onCommandExecuted,
  }) async {
    final bool isShell = activeEngine != TerminalEngineKind.montyRepl;
    if (!securityPolicy.canExecute(
      isRunnable: true,
      isShell: isShell,
      code: rawCommand,
    )) {
      return _restrictedResult(currentCwd, activeEngine);
    }
    final String block =
        TerminalCommandHelpers.normalizeSnippetPreservingIndentation(
      rawCommand,
    );
    if (block.isEmpty) {
      return _emptyOk(currentCwd, activeEngine);
    }
    if (TerminalCommandHelpers.attemptsToReadPrivateKey(block)) {
      final TerminalCommandExecutionResult denied =
          _privateKeyDeniedResult(currentCwd, activeEngine);
      onCommandExecuted?.call(block, denied);
      return denied;
    }
    executedSnippetCommands.add(block);

    if (isRustPtyInitialized) {
      final String? sid;
      try {
        sid = await getOrCreateSnippetPtySession(
          kind: activeEngine.wireName,
          cwd: currentCwd,
        );
      } on Object catch (err) {
        final TerminalCommandExecutionResult failed =
            TerminalCommandHelpers.backendUnavailableResult(
          currentCwd: currentCwd,
          engine: activeEngine,
          reason: TerminalBackendUnavailableReason.sessionOpenFailed,
          detail: err.toString(),
        );
        onCommandExecuted?.call(block, failed);
        return failed;
      }
      if (sid != null) {
        final TerminalCommandExecutionResult res = await execRustSessionCommand(
          sessionId: sid,
          command: block,
          fallbackCwd: currentCwd,
          engine: activeEngine,
        );
        _snippetSessionCwd = res.updatedCwd;
        onCommandExecuted?.call(block, res);
        return res;
      }
    }

    final TerminalCommandExecutionResult? wasmRes =
        TerminalCommandHelpers.tryExecuteWasmRustTerminal(
      command: block,
      currentCwd: currentCwd,
      engine: activeEngine,
    );
    final TerminalCommandExecutionResult resolved = wasmRes ??
        TerminalCommandHelpers.backendUnavailableResult(
          currentCwd: currentCwd,
          engine: activeEngine,
        );
    onCommandExecuted?.call(block, resolved);
    return resolved;
  }

  static TerminalCommandExecutionResult execute({
    required WidgetRef ref,
    required String rawCommand,
    required String currentCwd,
    required TerminalEngineKind activeEngine,
    required int blockNumber,
  }) =>
      executeCodeBlockSnippet(
        rawCommand: rawCommand,
        currentCwd: currentCwd,
        activeEngine: activeEngine,
        blockNumber: blockNumber,
        ref: ref,
      );

  static Future<TerminalCommandExecutionResult> executeAsync({
    required WidgetRef ref,
    required String rawCommand,
    required String currentCwd,
    required TerminalEngineKind activeEngine,
    required int blockNumber,
    String? ptySessionId,
    bool shareWithAgent = true,
  }) async {
    final String block =
        TerminalCommandHelpers.normalizeSnippetPreservingIndentation(
      rawCommand,
    );
    if (block.isEmpty) {
      return _emptyOk(currentCwd, activeEngine);
    }
    if (TerminalCommandHelpers.attemptsToReadPrivateKey(block)) {
      return _privateKeyDeniedResult(currentCwd, activeEngine);
    }
    if (isRustPtyInitialized) {
      final String? sid;
      try {
        final String spec = encodeEngineOpenSpec(
          engine: activeEngine,
          cwd: currentCwd,
          shareWithAgent: shareWithAgent,
        );
        sid = ptySessionId ??
            await getOrCreateSnippetPtySession(
              kind: spec,
              cwd: currentCwd,
            );
      } on Object catch (err) {
        return TerminalCommandHelpers.backendUnavailableResult(
          currentCwd: currentCwd,
          engine: activeEngine,
          reason: TerminalBackendUnavailableReason.sessionOpenFailed,
          detail: err.toString(),
        );
      }
      if (sid != null) {
        final TerminalCommandExecutionResult res = await execRustSessionCommand(
          sessionId: sid,
          command: block,
          fallbackCwd: currentCwd,
          engine: activeEngine,
        );
        if (sid == _snippetSessionId) {
          _snippetSessionCwd = res.updatedCwd;
        }
        return res;
      }
    }
    final TerminalCommandExecutionResult? wasmRes =
        TerminalCommandHelpers.tryExecuteWasmRustTerminal(
      command: block,
      currentCwd: currentCwd,
      engine: activeEngine,
    );
    return wasmRes ??
        TerminalCommandHelpers.backendUnavailableResult(
          currentCwd: currentCwd,
          engine: activeEngine,
        );
  }

  /// Dispatches an agent tool call through Rust WASM `WebTerminalSession` (or VFS workspace files).
  static Map<String, Object?> executeAgentToolCall({
    required String toolName,
    required Map<String, Object?> params,
    String currentCwd = kDefaultWorkspaceCwd,
    Map<String, String>? workspaceFiles,
  }) =>
      TerminalAgentToolDispatcher.executeAgentToolCall(
        toolName: toolName,
        params: params,
        fallbackVault: _fallbackStandaloneVault,
        currentCwd: currentCwd,
        workspaceFiles: workspaceFiles,
      );
}
