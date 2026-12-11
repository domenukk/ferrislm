import 'dart:convert';
import 'dart:developer' as developer;

import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/services/ssh_key_vault_service.dart';
import '../../rust/api/workspace_inspect.dart' as rust_inspect;
import '../tool/models/tool_execution.dart';
import '../tool/models/tool_lifecycle.dart';
import 'models/terminal_models.dart';
import 'terminal_agent_live_link.dart';
import 'terminal_agent_vfs_tool_executor.dart';
import 'terminal_workspace_command_runner.dart';
import 'widgets/terminal_command_block_card.dart';

/// Scoped state notifier holding live and completed agent terminal blocks
/// mirrored from chat tool calls and `TerminalBlock*` turn events.
class AgentConsoleBridgeNotifier
    extends StateNotifier<List<TerminalCommandBlock>> {
  AgentConsoleBridgeNotifier() : super(const <TerminalCommandBlock>[]);

  void upsertBlock(TerminalCommandBlock block) {
    final int idx =
        state.indexWhere((TerminalCommandBlock b) => b.id == block.id);
    if (idx < 0) {
      state = <TerminalCommandBlock>[...state, block];
    } else {
      final List<TerminalCommandBlock> next =
          List<TerminalCommandBlock>.from(state);
      next[idx] = block;
      state = next;
    }
  }

  void updateBlock(
    int blockId,
    TerminalCommandBlock Function(TerminalCommandBlock existing) updater,
  ) {
    final int idx =
        state.indexWhere((TerminalCommandBlock b) => b.id == blockId);
    if (idx < 0) return;
    final List<TerminalCommandBlock> next =
        List<TerminalCommandBlock>.from(state);
    next[idx] = updater(next[idx]);
    state = next;
  }

  void removeBlock(int blockId) {
    if (!state.any((TerminalCommandBlock b) => b.id == blockId)) return;
    state = state
        .where((TerminalCommandBlock b) => b.id != blockId)
        .toList(growable: false);
  }

  void clear() {
    state = const <TerminalCommandBlock>[];
  }
}

/// Riverpod provider exposing live agent execution blocks to `UserTerminalPane`.
final agentConsoleBridgeProvider = StateNotifierProvider<
    AgentConsoleBridgeNotifier, List<TerminalCommandBlock>>(
  (Ref ref) => AgentConsoleBridgeNotifier(),
);

/// Dispatches structured agent tool calls and bridges live agent executions
/// into the interactive terminal & IPython console (`UserTerminalPane`).
class TerminalAgentToolDispatcher {
  const TerminalAgentToolDispatcher._();

  /// Standalone live blocks notifier for agent tool calls dispatched without a `Ref`.
  static final ValueNotifier<List<TerminalCommandBlock>> liveBlocksNotifier =
      ValueNotifier<List<TerminalCommandBlock>>(const <TerminalCommandBlock>[]);

  static final Map<String, int> _toolCallIdToBlockId = <String, int>{};
  static int _nextAgentBlockId = AgentConsoleLiveLink.toolBlockIdBase;

  /// Clears standalone recorded agent blocks and resets ID mappings.
  static void resetLiveBlocks() {
    liveBlocksNotifier.value = const <TerminalCommandBlock>[];
    _toolCallIdToBlockId.clear();
    _nextAgentBlockId = AgentConsoleLiveLink.toolBlockIdBase;
    AgentConsoleLiveLink.reset();
  }

  static const String _logName = 'ferrislm.terminal_agent_tool_dispatcher';

  static void _logBridgeError(
    String operation,
    Object error,
    StackTrace stackTrace,
  ) {
    developer.log(
      operation,
      name: _logName,
      error: error,
      stackTrace: stackTrace,
    );
  }

  /// Every block currently known to the console bridge (scoped + standalone).
  static List<TerminalCommandBlock> _knownBlocks(
      Ref? ref, WidgetRef? widgetRef) {
    final Map<int, TerminalCommandBlock> byId = <int, TerminalCommandBlock>{
      for (final TerminalCommandBlock b in liveBlocksNotifier.value) b.id: b,
    };
    try {
      if (ref != null) {
        for (final TerminalCommandBlock b
            in ref.read(agentConsoleBridgeProvider)) {
          byId[b.id] = b;
        }
      }
      if (widgetRef != null) {
        for (final TerminalCommandBlock b
            in widgetRef.read(agentConsoleBridgeProvider)) {
          byId[b.id] = b;
        }
      }
    } on StateError catch (error, stackTrace) {
      _logBridgeError(
        'Reading agentConsoleBridgeProvider failed in _knownBlocks',
        error,
        stackTrace,
      );
    }
    return byId.values.toList(growable: false);
  }

  static void _removeBlock(int blockId, {Ref? ref, WidgetRef? widgetRef}) {
    try {
      ref?.read(agentConsoleBridgeProvider.notifier).removeBlock(blockId);
      widgetRef?.read(agentConsoleBridgeProvider.notifier).removeBlock(blockId);
    } on StateError catch (error, stackTrace) {
      _logBridgeError(
        'Removing block $blockId from agentConsoleBridgeProvider failed',
        error,
        stackTrace,
      );
    }
    final List<TerminalCommandBlock> current = liveBlocksNotifier.value;
    if (current.any((TerminalCommandBlock b) => b.id == blockId)) {
      liveBlocksNotifier.value = current
          .where((TerminalCommandBlock b) => b.id != blockId)
          .toList(growable: false);
    }
  }

  static String? _callForToolBlock(int blockId) {
    for (final MapEntry<String, int> e in _toolCallIdToBlockId.entries) {
      if (e.value == blockId) return e.key;
    }
    return null;
  }

  static int _resolveBlockIdForCall(String callId) {
    return _toolCallIdToBlockId.putIfAbsent(callId, () => ++_nextAgentBlockId);
  }

  static void _upsertStaticBlock(TerminalCommandBlock block) {
    final List<TerminalCommandBlock> current = liveBlocksNotifier.value;
    final int idx =
        current.indexWhere((TerminalCommandBlock b) => b.id == block.id);
    if (idx < 0) {
      liveBlocksNotifier.value = <TerminalCommandBlock>[...current, block];
    } else {
      final List<TerminalCommandBlock> next =
          List<TerminalCommandBlock>.from(current);
      next[idx] = block;
      liveBlocksNotifier.value = next;
    }
  }

  static void _updateStaticBlock(
    int blockId,
    TerminalCommandBlock Function(TerminalCommandBlock existing) updater,
  ) {
    final List<TerminalCommandBlock> current = liveBlocksNotifier.value;
    final int idx =
        current.indexWhere((TerminalCommandBlock b) => b.id == blockId);
    if (idx < 0) return;
    final List<TerminalCommandBlock> next =
        List<TerminalCommandBlock>.from(current);
    next[idx] = updater(next[idx]);
    liveBlocksNotifier.value = next;
  }

  static void _publishBlock(
    TerminalCommandBlock block, {
    Ref? ref,
    WidgetRef? widgetRef,
  }) {
    bool publishedToScoped = false;
    if (ref != null) {
      try {
        ref.read(agentConsoleBridgeProvider.notifier).upsertBlock(block);
        publishedToScoped = true;
      } on StateError catch (error, stackTrace) {
        _logBridgeError(
          'Publishing block ${block.id} via Ref failed',
          error,
          stackTrace,
        );
      }
    }
    if (widgetRef != null) {
      try {
        widgetRef.read(agentConsoleBridgeProvider.notifier).upsertBlock(block);
        publishedToScoped = true;
      } on StateError catch (error, stackTrace) {
        _logBridgeError(
          'Publishing block ${block.id} via WidgetRef failed',
          error,
          stackTrace,
        );
      }
    }
    if (!publishedToScoped) {
      _upsertStaticBlock(block);
    }
  }

  static void _mutateBlock(
    int blockId,
    TerminalCommandBlock Function(TerminalCommandBlock existing) updater, {
    Ref? ref,
    WidgetRef? widgetRef,
  }) {
    if (ref != null) {
      try {
        ref
            .read(agentConsoleBridgeProvider.notifier)
            .updateBlock(blockId, updater);
      } on StateError catch (error, stackTrace) {
        _logBridgeError(
          'Mutating block $blockId via Ref failed',
          error,
          stackTrace,
        );
      }
    }
    if (widgetRef != null) {
      try {
        widgetRef
            .read(agentConsoleBridgeProvider.notifier)
            .updateBlock(blockId, updater);
      } on StateError catch (error, stackTrace) {
        _logBridgeError(
          'Mutating block $blockId via WidgetRef failed',
          error,
          stackTrace,
        );
      }
    }
    _updateStaticBlock(blockId, updater);
  }

  /// Converts a Rust [rust_inspect.WireTerminalCommandBlock] into a UI [TerminalCommandBlock].
  static TerminalCommandBlock blockFromWire(
    rust_inspect.WireTerminalCommandBlock wire, {
    int fallbackId = 1,
  }) {
    final Object? rawId = wire.blockId ?? wire.id;
    final int id = switch (rawId) {
      final int v => v,
      final BigInt v => v.toInt(),
      final num v => v.toInt(),
      final String s => int.tryParse(s) ?? fallbackId,
      _ => fallbackId,
    };
    final String engineRaw = (wire.engine ?? '').toString().toLowerCase();
    final TerminalEngineKind engine = switch (engineRaw) {
      final String s when s.contains('monty') || s.contains('python') =>
        TerminalEngineKind.montyRepl,
      final String s when s.contains('flm_box') || s.contains('container') =>
        TerminalEngineKind.flmBox,
      final String s when s.contains('pty') => TerminalEngineKind.ptyHost,
      final String s when s.contains('termux') =>
        TerminalEngineKind.termuxBridge,
      _ => TerminalEngineKind.sandboxedShell,
    };
    final String originRaw = (wire.origin ?? '').toString().toLowerCase();
    final TerminalExecutionOrigin origin = switch (originRaw) {
      final String s when s.contains('python') =>
        TerminalExecutionOrigin.agentPython,
      final String s when s.contains('subagent') =>
        TerminalExecutionOrigin.subagent,
      final String s when s.contains('read') =>
        TerminalExecutionOrigin.agentFileRead,
      final String s when s.contains('write') =>
        TerminalExecutionOrigin.agentFileWrite,
      final String s when s.contains('edit') =>
        TerminalExecutionOrigin.agentFileEdit,
      final String s when s.contains('shell') || s.contains('agent') =>
        TerminalExecutionOrigin.agentShell,
      _ => TerminalExecutionOrigin.userInteractive,
    };
    final String statusRaw = (wire.status ?? '').toString().toLowerCase();
    final TerminalBlockStatus status = switch (statusRaw) {
      final String s when s.contains('run') => TerminalBlockStatus.running,
      final String s
          when s.contains('fail') ||
              s.contains('err') ||
              s.contains('cancel') =>
        TerminalBlockStatus.failed,
      _ => (wire.exitCode != null && wire.exitCode != 0)
          ? TerminalBlockStatus.failed
          : TerminalBlockStatus.succeeded,
    };
    final Object? rawDur = wire.durationMs;
    final int durationMs = switch (rawDur) {
      final int v => v,
      final BigInt v => v.toInt(),
      final num v => v.toInt(),
      _ => 0,
    };
    final List<DiagnosticSlice> diagnostics = wire.diagnosticSlices
        .map(
          (rust_inspect.DiagnosticSlice d) => DiagnosticSlice(
            filePath: d.filePath ?? '',
            line: d.line?.toInt() ?? 1,
            column: d.column?.toInt(),
            message: d.message,
            severity: d.severity.name,
          ),
        )
        .toList(growable: false);
    if (origin == TerminalExecutionOrigin.agentPython &&
        wire.command.trim().isNotEmpty) {
      AgentConsoleLiveLink.syncPythonOnce('term:$id', wire.command, id);
    }
    return TerminalCommandBlock(
      id: id,
      command: wire.command,
      stdout: wire.stdout,
      stderr: wire.stderr,
      exitCode: wire.exitCode ??
          (status == TerminalBlockStatus.running
              ? null
              : (status == TerminalBlockStatus.failed ? 1 : 0)),
      durationMs: durationMs,
      status: status,
      engine: engine,
      origin: origin,
      diagnostics: diagnostics,
    );
  }

  /// Extracts all [TerminalCommandBlock]s from a [rust_inspect.StudioSnapshot].
  static List<TerminalCommandBlock> blocksFromStudioSnapshot(
    rust_inspect.StudioSnapshot? snapshot,
  ) {
    if (snapshot == null || snapshot.terminalBlocks.isEmpty) {
      return const <TerminalCommandBlock>[];
    }
    return <TerminalCommandBlock>[
      for (int i = 0; i < snapshot.terminalBlocks.length; i++)
        blockFromWire(snapshot.terminalBlocks[i], fallbackId: i + 1),
    ];
  }

  /// Records a live `TerminalBlockStarted` turn event into the console bridge.
  static void recordTerminalBlockStarted({
    required int blockId,
    required String origin,
    required String command,
    required String cwd,
    Ref? ref,
    WidgetRef? widgetRef,
  }) {
    final String lowerOrigin = origin.toLowerCase();
    final bool isPython = lowerOrigin.contains('python');
    final TerminalExecutionOrigin resolvedOrigin = isPython
        ? TerminalExecutionOrigin.agentPython
        : (lowerOrigin.contains('subagent')
            ? TerminalExecutionOrigin.subagent
            : TerminalExecutionOrigin.agentShell);
    final TerminalEngineKind resolvedEngine = isPython
        ? TerminalEngineKind.montyRepl
        : TerminalEngineKind.sandboxedShell;
    if (isPython && command.trim().isNotEmpty) {
      AgentConsoleLiveLink.syncPythonOnce('term:$blockId', command, blockId);
    }
    // The same agent call also arrives as chat tool events; adopt its
    // tool-derived entry so the console shows ONE live block, not two.
    final List<TerminalCommandBlock> known = _knownBlocks(ref, widgetRef);
    final String? linkedCall = AgentConsoleLiveLink.findCallForTerminalStart(
      toolBlockIdsByCall: _toolCallIdToBlockId,
      knownBlocks: known,
      isPython: isPython,
      command: command,
    );
    String carriedStdout = '';
    String carriedStderr = '';
    if (linkedCall != null) {
      final int toolBlockId = _toolCallIdToBlockId[linkedCall]!;
      final TerminalCommandBlock? toolBlock = known
          .where((TerminalCommandBlock b) => b.id == toolBlockId)
          .firstOrNull;
      carriedStdout = toolBlock?.stdout ?? '';
      carriedStderr = toolBlock?.stderr ?? '';
      AgentConsoleLiveLink.link(linkedCall, blockId);
      AgentConsoleLiveLink.flush(toolBlockId);
      _removeBlock(toolBlockId, ref: ref, widgetRef: widgetRef);
    }
    final TerminalCommandBlock block = TerminalCommandBlock(
      id: blockId,
      command: command,
      cwd: cwd.isEmpty ? '/workspace' : cwd,
      stdout: carriedStdout,
      stderr: carriedStderr,
      exitCode: null,
      durationMs: 0,
      status: TerminalBlockStatus.running,
      engine: resolvedEngine,
      origin: resolvedOrigin,
    );
    _publishBlock(block, ref: ref, widgetRef: widgetRef);
  }

  /// Appends a live `TerminalOutputDelta` stdout/stderr chunk to [blockId].
  static void recordTerminalOutputDelta({
    required int blockId,
    required String text,
    required bool isStderr,
    Ref? ref,
    WidgetRef? widgetRef,
  }) {
    if (text.isEmpty) return;
    AgentConsoleLiveLink.enqueueDelta(
      blockId: blockId,
      text: text,
      isStderr: isStderr,
      ref: ref,
      widgetRef: widgetRef,
      sink: _applyBufferedOutput,
    );
  }

  /// Applies coalesced stdout/stderr text (see [AgentConsoleLiveLink.flush]).
  static void _applyBufferedOutput(
    int blockId,
    String out,
    String err,
    Ref? ref,
    WidgetRef? widgetRef,
  ) {
    if (out.isEmpty && err.isEmpty) return;
    _mutateBlock(
      blockId,
      (TerminalCommandBlock b) => TerminalCommandBlock(
        id: b.id,
        command: b.command,
        cwd: b.cwd,
        stdout: '${b.stdout}$out',
        stderr: '${b.stderr}$err',
        exitCode: b.exitCode,
        durationMs: b.durationMs,
        status: b.status,
        engine: b.engine,
        origin: b.origin,
        diagnostics: b.diagnostics,
      ),
      ref: ref,
      widgetRef: widgetRef,
    );
  }

  /// Finalizes a live `TerminalBlockFinished` turn event in the console bridge.
  static void recordTerminalBlockFinished({
    required int blockId,
    required String status,
    int? durationMs,
    Ref? ref,
    WidgetRef? widgetRef,
  }) {
    AgentConsoleLiveLink.flush(blockId);
    final String lower = status.toLowerCase();
    final bool failed = lower.contains('fail') ||
        lower.contains('err') ||
        lower.contains('cancel');
    _mutateBlock(
      blockId,
      (TerminalCommandBlock b) => TerminalCommandBlock(
        id: b.id,
        command: b.command,
        cwd: b.cwd,
        stdout: b.stdout,
        stderr: b.stderr,
        exitCode: failed ? 1 : 0,
        durationMs: durationMs ?? b.durationMs,
        status:
            failed ? TerminalBlockStatus.failed : TerminalBlockStatus.succeeded,
        engine: b.engine,
        origin: b.origin,
        diagnostics: b.diagnostics,
      ),
      ref: ref,
      widgetRef: widgetRef,
    );
  }

  /// Converts a chat [ToolExecution] into a [TerminalCommandBlock] if it is a
  /// console, script, file, or subagent tool.
  static TerminalCommandBlock? blockFromToolExecution(
    ToolExecution tool, {
    int? blockId,
    String defaultCwd = '/workspace',
  }) {
    final String lower = tool.name.trim().toLowerCase();
    TerminalExecutionOrigin? origin;
    TerminalEngineKind engine = TerminalEngineKind.sandboxedShell;

    if (lower == 'python' ||
        lower == 'run_script' ||
        lower == 'monty_repl' ||
        lower == 'code_eval' ||
        lower == 'eval_python') {
      origin = TerminalExecutionOrigin.agentPython;
      engine = TerminalEngineKind.montyRepl;
    } else if (lower == 'shell' ||
        lower == 'shell_exec' ||
        lower == 'bash' ||
        lower == 'run_command' ||
        lower == 'terminal_exec') {
      origin = TerminalExecutionOrigin.agentShell;
      engine = TerminalEngineKind.sandboxedShell;
    } else if (lower == 'read_file' ||
        lower == 'file_read' ||
        lower == 'workspace_read_file') {
      origin = TerminalExecutionOrigin.agentFileRead;
    } else if (lower == 'write_file' ||
        lower == 'file_write' ||
        lower == 'workspace_write_file') {
      origin = TerminalExecutionOrigin.agentFileWrite;
    } else if (lower == 'edit_file' ||
        lower == 'replace_in_file' ||
        lower == 'apply_diff') {
      origin = TerminalExecutionOrigin.agentFileEdit;
    } else if (lower == 'spawn_subagent' ||
        lower == 'invoke_subagent' ||
        lower == 'swarm') {
      origin = TerminalExecutionOrigin.subagent;
    }

    if (origin == null) {
      return null;
    }

    final int resolvedId = blockId ?? _resolveBlockIdForCall(tool.id);
    String command = tool.name;
    String cwd = defaultCwd;

    if (tool.rawArgs.trim().isNotEmpty) {
      try {
        final Object? decoded = jsonDecode(tool.rawArgs);
        if (decoded is Map<String, dynamic>) {
          final String? extractedCwd =
              (decoded['cwd'] ?? decoded['Cwd'])?.toString().trim();
          if (extractedCwd != null && extractedCwd.isNotEmpty) {
            cwd = extractedCwd;
          }
          if (origin == TerminalExecutionOrigin.agentPython) {
            final String code = (decoded['code'] ??
                    decoded['script'] ??
                    decoded['command'] ??
                    decoded['expr'] ??
                    '')
                .toString()
                .trim();
            if (code.isNotEmpty) {
              command = code;
            }
          } else if (origin == TerminalExecutionOrigin.agentShell) {
            final String cmd = (decoded['command'] ??
                    decoded['cmd'] ??
                    decoded['CommandLine'] ??
                    '')
                .toString()
                .trim();
            if (cmd.isNotEmpty) {
              command = cmd;
            }
          } else {
            final String path = (decoded['path'] ??
                    decoded['file_path'] ??
                    decoded['target_file'] ??
                    decoded['role'] ??
                    '')
                .toString()
                .trim();
            if (path.isNotEmpty) {
              command = '${tool.name} $path';
            }
          }
        }
      } on Object catch (error, stackTrace) {
        _logBridgeError(
          'Decoding tool rawArgs JSON failed for tool ${tool.name} (${tool.id})',
          error,
          stackTrace,
        );
      }
    }

    if (origin == TerminalExecutionOrigin.agentPython &&
        command != tool.name &&
        command.trim().isNotEmpty) {
      AgentConsoleLiveLink.syncPythonOnce(
          'call:${tool.id}', command, resolvedId);
    }

    final List<String> outLines = <String>[];
    final List<String> errLines = <String>[];
    for (final ToolStreamLine line in tool.streamLines) {
      if (line.isStderr) {
        errLines.add(line.text);
      } else {
        outLines.add(line.text);
      }
    }
    final String? preview = tool.resultPreview?.trim();
    if (preview != null && preview.isNotEmpty) {
      if (tool.isError && errLines.isEmpty) {
        errLines.add(preview);
      } else if (!tool.isError && outLines.isEmpty) {
        outLines.add(preview);
      }
    }

    final TerminalBlockStatus status = switch (tool.lifecycle) {
      ToolLifecycleState.running ||
      ToolLifecycleState.queued ||
      ToolLifecycleState.pendingAsync =>
        TerminalBlockStatus.running,
      ToolLifecycleState.failed => TerminalBlockStatus.failed,
      ToolLifecycleState.done => tool.isError
          ? TerminalBlockStatus.failed
          : TerminalBlockStatus.succeeded,
    };

    return TerminalCommandBlock(
      id: resolvedId,
      command: command,
      cwd: cwd,
      stdout: outLines.join('\n'),
      stderr: errLines.join('\n'),
      exitCode: status == TerminalBlockStatus.running
          ? null
          : (status == TerminalBlockStatus.failed ? 1 : 0),
      durationMs: tool.duration?.inMilliseconds ?? 0,
      status: status,
      engine: engine,
      origin: origin,
    );
  }

  /// Syncs a live or completed [ToolExecution] into the interactive console bridge.
  static void syncToolExecution(
    ToolExecution tool, {
    Ref? ref,
    WidgetRef? widgetRef,
    String defaultCwd = '/workspace',
    String? convId,
  }) {
    AgentConsoleLiveLink.rememberConversation(tool.id, convId);
    // Already mirrored live by the terminal hub: never re-add a duplicate.
    if (AgentConsoleLiveLink.isLinkedCall(tool.id)) return;
    final TerminalCommandBlock? block = blockFromToolExecution(
      tool,
      defaultCwd: defaultCwd,
    );
    if (block == null) return;
    _publishBlock(block, ref: ref, widgetRef: widgetRef);
  }

  /// Appends a `ToolStreamChunk` delta to an active tool block in the console bridge.
  static void appendToolStreamDelta({
    required String callId,
    required String text,
    required bool isStderr,
    Ref? ref,
    WidgetRef? widgetRef,
  }) {
    // Terminal-hub deltas already stream this call's output verbatim.
    if (AgentConsoleLiveLink.isLinkedCall(callId)) return;
    final int? blockId = _toolCallIdToBlockId[callId];
    if (blockId == null) return;
    recordTerminalOutputDelta(
      blockId: blockId,
      text: text,
      isStderr: isStderr,
      ref: ref,
      widgetRef: widgetRef,
    );
  }

  /// Completes a tool block in the console bridge when `ToolCallCompleted` arrives.
  static void completeToolExecution({
    required String callId,
    required bool succeeded,
    required String resultPreview,
    required Duration duration,
    Ref? ref,
    WidgetRef? widgetRef,
  }) {
    final int? linkedTerminalBlock =
        AgentConsoleLiveLink.terminalBlockForCall(callId);
    final int? blockId = linkedTerminalBlock ?? _toolCallIdToBlockId[callId];
    if (blockId == null) return;
    AgentConsoleLiveLink.flush(blockId);
    final String trimmed = resultPreview.trim();
    _mutateBlock(
      blockId,
      (TerminalCommandBlock b) {
        // `TerminalBlockFinished` is authoritative for linked terminal blocks.
        if (linkedTerminalBlock != null &&
            b.status != TerminalBlockStatus.running) {
          return b;
        }
        final String nextOut = (!succeeded || trimmed.isEmpty)
            ? b.stdout
            : (b.stdout.isEmpty ? trimmed : b.stdout);
        final String nextErr = (succeeded || trimmed.isEmpty)
            ? b.stderr
            : (b.stderr.isEmpty ? trimmed : b.stderr);
        return TerminalCommandBlock(
          id: b.id,
          command: b.command,
          cwd: b.cwd,
          stdout: nextOut,
          stderr: nextErr,
          exitCode: succeeded ? 0 : 1,
          durationMs: duration.inMilliseconds,
          status: succeeded
              ? TerminalBlockStatus.succeeded
              : TerminalBlockStatus.failed,
          engine: b.engine,
          origin: b.origin,
          diagnostics: b.diagnostics,
        );
      },
      ref: ref,
      widgetRef: widgetRef,
    );
  }

  /// Asynchronously sends interactive `stdin` input to a running block through
  /// the live Rust FFI session (`terminalExec`) or WASM `WebTerminalSession` (`L181.B`).
  static Future<TerminalCommandExecutionResult> sendInputToRunningBlockAsync({
    required int blockId,
    required String input,
    required TerminalEngineKind engine,
    String currentCwd = '/workspace',
    String? ptySessionId,
    Ref? ref,
    WidgetRef? widgetRef,
  }) async {
    final String normalized =
        TerminalCommandHelpers.normalizeSnippetPreservingIndentation(input);
    if (normalized.isEmpty) {
      return TerminalCommandExecutionResult(stdout: '', updatedCwd: currentCwd);
    }
    final TerminalCommandExecutionResult execRes = widgetRef != null
        ? await TerminalWorkspaceCommandRunner.executeAsync(
            ref: widgetRef,
            rawCommand: normalized,
            currentCwd: currentCwd,
            activeEngine: engine,
            blockNumber: blockId,
            ptySessionId: ptySessionId,
          )
        : await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
            rawCommand: normalized,
            currentCwd: currentCwd,
            activeEngine: engine,
            blockNumber: blockId,
          );
    _applyStdinResultToBlock(
      blockId: blockId,
      normalized: normalized,
      execRes: execRes,
      ref: ref,
      widgetRef: widgetRef,
    );
    return execRes;
  }

  static void _applyStdinResultToBlock({
    required int blockId,
    required String normalized,
    required TerminalCommandExecutionResult execRes,
    Ref? ref,
    WidgetRef? widgetRef,
  }) {
    final String echoed = execRes.stdout.isNotEmpty
        ? '> $normalized\n${execRes.stdout}'
        : '> $normalized';
    _mutateBlock(
      blockId,
      (TerminalCommandBlock b) => TerminalCommandBlock(
        id: b.id,
        command: b.command,
        cwd: execRes.updatedCwd,
        stdout: b.stdout.isEmpty ? echoed : '${b.stdout}\n$echoed',
        stderr: execRes.stderr.isEmpty
            ? b.stderr
            : (b.stderr.isEmpty
                ? execRes.stderr
                : '${b.stderr}\n${execRes.stderr}'),
        exitCode: b.exitCode,
        durationMs: b.durationMs,
        status: b.status,
        engine: b.engine,
        origin: b.origin,
        diagnostics: execRes.diagnostics.isEmpty
            ? b.diagnostics
            : <DiagnosticSlice>[...b.diagnostics, ...execRes.diagnostics],
      ),
      ref: ref,
      widgetRef: widgetRef,
    );
  }

  /// Interrupts a running agent block (`SIGINT` / exit 130).
  static void stopBlock(
    int blockId, {
    Ref? ref,
    WidgetRef? widgetRef,
  }) {
    AgentConsoleLiveLink.flush(blockId);
    // Interrupt the real agent tool call, not just the console entry.
    AgentConsoleLiveLink.cancelLinkedToolCall(
      blockId,
      callId: AgentConsoleLiveLink.callForTerminalBlock(blockId) ??
          _callForToolBlock(blockId),
    );
    _mutateBlock(
      blockId,
      (TerminalCommandBlock b) => TerminalCommandBlock(
        id: b.id,
        command: b.command,
        cwd: b.cwd,
        stdout: b.stdout,
        stderr: b.stderr.isEmpty ? '[Interrupted by user]' : b.stderr,
        exitCode: 130,
        durationMs: b.durationMs,
        status: TerminalBlockStatus.failed,
        engine: b.engine,
        origin: b.origin,
        diagnostics: b.diagnostics,
      ),
      ref: ref,
      widgetRef: widgetRef,
    );
  }

  /// Executes an agent tool call (`shell`, `python`, `run_script`, `read_file`,
  /// `write_file`, `edit_file`, `list_dir`, `workspace_roots`) using the Rust
  /// WASM `WebTerminalSession` when loaded, or the in-process workspace runner.
  static Map<String, Object?> executeAgentToolCall({
    required String toolName,
    required Map<String, Object?> params,
    required SshKeyVaultService fallbackVault,
    String currentCwd = '/workspace',
    Map<String, String>? workspaceFiles,
  }) =>
      TerminalAgentVfsToolExecutor.execute(
        toolName: toolName,
        params: params,
        fallbackVault: fallbackVault,
        currentCwd: currentCwd,
        workspaceFiles: workspaceFiles,
        allocateBlockId: () => ++_nextAgentBlockId,
        upsertStaticBlock: _upsertStaticBlock,
      );
}
