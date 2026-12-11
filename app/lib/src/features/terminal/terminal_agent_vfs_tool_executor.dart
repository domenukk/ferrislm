import '../../core/markdown/rust_markdown_bridge.dart';
import '../../core/services/ssh_key_vault_service.dart';
import 'models/terminal_models.dart';
import 'terminal_workspace_command_runner.dart';

/// Executes in-process VFS file operations and routes agent `python` / `shell` tool calls
/// strictly through live Rust backends (WASM `WebTerminalSession` or FFI), failing loudly
/// when no Rust execution engine is attached (`L181.B`).
abstract final class TerminalAgentVfsToolExecutor {
  static Map<String, Object?> execute({
    required String toolName,
    required Map<String, Object?> params,
    required SshKeyVaultService fallbackVault,
    required String currentCwd,
    Map<String, String>? workspaceFiles,
    required int Function() allocateBlockId,
    required void Function(TerminalCommandBlock block) upsertStaticBlock,
  }) {
    final Object? wasmResp = RustMarkdownBridge.tryDispatchTerminalRpc(
      <String, Object?>{
        'type': 'tool_call',
        'tool_name': toolName,
        'params': params,
      },
    );
    if (wasmResp is Map<Object?, Object?>) {
      final Object? nested = wasmResp['result'];
      if (nested is Map<Object?, Object?>) {
        return _toStringKeyedMap(nested);
      }
      return _toStringKeyedMap(wasmResp);
    }

    final String norm = toolName.trim().toLowerCase();
    final Map<String, String> files =
        workspaceFiles ?? fallbackVault.workspaceFiles;

    return switch (norm) {
      'workspace_roots' => <String, Object?>{
          'status': 'ok',
          'tool': norm,
          'roots': const <String>['opfs://workspace', kDefaultWorkspaceCwd],
          'cwd': currentCwd,
        },
      'list_dir' ||
      'workspace_list_dir' =>
        _handleListDir(norm, params, files, currentCwd),
      'read_file' ||
      'file_read' ||
      'workspace_read_file' =>
        _handleReadFile(norm, params, files, fallbackVault),
      'write_file' ||
      'file_write' ||
      'workspace_write_file' =>
        _handleWriteFile(norm, params, files, fallbackVault),
      'edit_file' => _handleEditFile(norm, params, files, fallbackVault),
      'python' || 'run_script' || 'monty_repl' => _handlePythonTool(
          norm,
          params,
          currentCwd,
          allocateBlockId: allocateBlockId,
          upsertStaticBlock: upsertStaticBlock,
        ),
      'shell' ||
      'bash' ||
      'sh' ||
      'terminal_exec' ||
      'run_command' ||
      'flm_box' =>
        _handleShellTool(
          norm,
          params,
          currentCwd,
          allocateBlockId: allocateBlockId,
          upsertStaticBlock: upsertStaticBlock,
        ),
      _ => <String, Object?>{
          'status': 'error',
          'executed': false,
          'tool': norm,
          'error_code': 'unsupported_tool',
          'error':
              "Tool '$norm' is not supported by the local VFS fallback executor.",
        },
    };
  }

  static Map<String, Object?> _toStringKeyedMap(Map<Object?, Object?> raw) =>
      <String, Object?>{
        for (final MapEntry<Object?, Object?> e in raw.entries)
          e.key.toString(): e.value,
      };

  static String _normalizeWorkspaceKey(String rawPath) => rawPath
      .replaceFirst(RegExp('^opfs://workspace/?'), '')
      .replaceFirst(RegExp('^/workspace/?'), '')
      .replaceFirst(RegExp('^/+'), '');

  static String _extractPathParam(Map<String, Object?> params) =>
      (params['path'] ??
              params['file_path'] ??
              params['target_file'] ??
              params['dir_path'] ??
              '')
          .toString()
          .trim();

  static Map<String, Object?> _handleListDir(
    String norm,
    Map<String, Object?> params,
    Map<String, String> files,
    String currentCwd,
  ) {
    final String rawPath = _extractPathParam(params);
    final String prefix = _normalizeWorkspaceKey(rawPath);
    final List<Map<String, Object?>> entries = files.entries
        .where(
          (MapEntry<String, String> e) =>
              prefix.isEmpty || e.key.startsWith(prefix),
        )
        .map(
          (MapEntry<String, String> e) => <String, Object?>{
            'name': e.key.split('/').last,
            'path': e.key,
            'is_dir': false,
            'size_bytes': e.value.length,
          },
        )
        .toList(growable: false);
    return <String, Object?>{
      'status': 'ok',
      'tool': norm,
      'path': rawPath.isEmpty ? currentCwd : rawPath,
      'entries': entries,
    };
  }

  static Map<String, Object?> _handleReadFile(
    String norm,
    Map<String, Object?> params,
    Map<String, String> files,
    SshKeyVaultService fallbackVault,
  ) {
    final String rawPath = _extractPathParam(params);
    final String key = _normalizeWorkspaceKey(rawPath);
    final String? content = files[key] ??
        fallbackVault.workspaceFiles[key] ??
        TerminalCommandHelpers.findFileEntry(
          TerminalCommandHelpers.collectWorkspaceFiles(fallbackVault),
          rawPath,
        )?.value;
    if (content == null) {
      return <String, Object?>{
        'status': 'error',
        'tool': norm,
        'path': rawPath,
        'error': "path not found: '$rawPath'",
      };
    }
    return <String, Object?>{
      'status': 'ok',
      'tool': norm,
      'path': rawPath,
      'content': content,
    };
  }

  static Map<String, Object?> _handleWriteFile(
    String norm,
    Map<String, Object?> params,
    Map<String, String> files,
    SshKeyVaultService fallbackVault,
  ) {
    final String rawPath = _extractPathParam(params);
    final String content =
        (params['content'] ?? params['text'] ?? params['code_content'] ?? '')
            .toString();
    final String key = _normalizeWorkspaceKey(rawPath);
    files[key] = content;
    fallbackVault.upsertWorkspaceFile(key, content);
    return <String, Object?>{
      'status': 'ok',
      'tool': norm,
      'path': rawPath,
      'bytes_written': content.length,
    };
  }

  static Map<String, Object?> _handleEditFile(
    String norm,
    Map<String, Object?> params,
    Map<String, String> files,
    SshKeyVaultService fallbackVault,
  ) {
    final String rawPath = _extractPathParam(params);
    final String oldText = (params['old_string'] ??
            params['old_text'] ??
            params['target_content'] ??
            '')
        .toString();
    final String newText = (params['new_string'] ??
            params['new_text'] ??
            params['replacement_content'] ??
            params['content'] ??
            '')
        .toString();
    final String key = _normalizeWorkspaceKey(rawPath);
    final String existing =
        files[key] ?? fallbackVault.workspaceFiles[key] ?? '';
    final String updated = oldText.isEmpty
        ? '$existing$newText'
        : existing.replaceFirst(oldText, newText);
    files[key] = updated;
    fallbackVault.upsertWorkspaceFile(key, updated);
    return <String, Object?>{
      'status': 'ok',
      'tool': norm,
      'path': rawPath,
      'bytes_written': updated.length,
    };
  }

  static Map<String, Object?> _handlePythonTool(
    String norm,
    Map<String, Object?> params,
    String currentCwd, {
    required int Function() allocateBlockId,
    required void Function(TerminalCommandBlock block) upsertStaticBlock,
  }) {
    final String code =
        (params['code'] ?? params['script'] ?? params['command'] ?? '')
            .toString();
    final int blockId = allocateBlockId();
    final TerminalCommandExecutionResult res =
        TerminalWorkspaceCommandRunner.executeCodeBlockSnippet(
      rawCommand: code,
      currentCwd: currentCwd,
      activeEngine: TerminalEngineKind.montyRepl,
      blockNumber: blockId,
    );
    upsertStaticBlock(
      TerminalCommandBlock(
        id: blockId,
        command: code,
        cwd: res.updatedCwd,
        stdout: res.stdout,
        stderr: res.stderr,
        exitCode: res.exitCode,
        durationMs: res.elapsedMs,
        status: res.exitCode == 0
            ? TerminalBlockStatus.succeeded
            : TerminalBlockStatus.failed,
        engine: TerminalEngineKind.montyRepl,
        origin: TerminalExecutionOrigin.agentPython,
        diagnostics: res.diagnostics,
      ),
    );
    return <String, Object?>{
      'status': res.exitCode == 0 ? 'ok' : 'error',
      'executed': res.exitCode == 0,
      'tool': norm,
      'exit_code': res.exitCode,
      'elapsed_ms': res.elapsedMs,
      'cwd': res.updatedCwd,
      'stdout': res.stdout,
      'stderr': res.stderr,
      if (res.backendUnavailable != null)
        'error_code': res.backendUnavailable!.code,
      'code_len': code.length,
    };
  }

  static Map<String, Object?> _handleShellTool(
    String norm,
    Map<String, Object?> params,
    String currentCwd, {
    required int Function() allocateBlockId,
    required void Function(TerminalCommandBlock block) upsertStaticBlock,
  }) {
    final String cmd =
        (params['command'] ?? params['cmd'] ?? params['code'] ?? '').toString();
    if (cmd.isEmpty) {
      return <String, Object?>{
        'status': 'error',
        'executed': false,
        'tool': norm,
        'error_code': 'missing_command',
        'stderr': 'Shell tool invocation requires a non-empty command.',
      };
    }
    final int blockId = allocateBlockId();
    final TerminalCommandExecutionResult res =
        TerminalWorkspaceCommandRunner.executeCodeBlockSnippet(
      rawCommand: cmd,
      currentCwd: currentCwd,
      activeEngine: TerminalEngineKind.flmBox,
      blockNumber: blockId,
    );
    upsertStaticBlock(
      TerminalCommandBlock(
        id: blockId,
        command: cmd,
        cwd: res.updatedCwd,
        stdout: res.stdout,
        stderr: res.stderr,
        exitCode: res.exitCode,
        durationMs: res.elapsedMs,
        status: res.exitCode == 0
            ? TerminalBlockStatus.succeeded
            : TerminalBlockStatus.failed,
        engine: TerminalEngineKind.flmBox,
        origin: TerminalExecutionOrigin.agentShell,
        diagnostics: res.diagnostics,
      ),
    );
    return <String, Object?>{
      'status': res.exitCode == 0 ? 'ok' : 'error',
      'executed': res.exitCode == 0,
      'tool': norm,
      'exit_code': res.exitCode,
      'elapsed_ms': res.elapsedMs,
      'stdout': res.stdout,
      'stderr': res.stderr,
      if (res.backendUnavailable != null)
        'error_code': res.backendUnavailable!.code,
      'cwd': res.updatedCwd,
    };
  }
}
