import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';

import '../../core/constants/layout_constants.dart';
import '../../core/constants/theme_constants.dart';
import '../../core/markdown/rust_markdown_bridge.dart';
import '../../core/notifications/modal_gate.dart';
import '../../core/services/ssh_key_vault_service.dart';
import '../tool/models/tool_visualization.dart';
import '../tool/presentation/interactive_file_diff_modal.dart';
import 'models/terminal_models.dart';

const Color _kCodeSuccessColor = Color(0xFF2EA043);
const Color _kCodeDrawerBgDark = Color(0xFF100705);
const Color _kCodeDrawerBgLight = Color(0xFFF6F1EE);
const int kExitCodeBackendUnavailable = 126;
const int kExitCodePermissionDenied = 13;
const String kDefaultWorkspaceCwd = '/workspace';

BorderSide _codeBorder(ThemeData t) => BorderSide(
    color: t.colorScheme.outlineVariant
        .withValues(alpha: ThemeConstants.borderOpacitySubtle));

@immutable
class CodeBlockExecutionResult {
  final String language;
  final String stdout;
  final String stderr;
  final int exitCode;
  final int durationMs;

  const CodeBlockExecutionResult(
    this.language,
    this.stdout, [
    this.stderr = '',
    this.exitCode = 0,
    this.durationMs = 0,
  ]);

  bool get succeeded => exitCode == 0 && stderr.isEmpty;
}

/// Calm inline status chip kinds for code blocks (`L150.G.2`).
enum CodeBlockStatusChipKind {
  runInTerminal('run_in_terminal', 'Run in terminal',
      Key('code_status_chip_run_in_terminal'), Icons.terminal_rounded),
  copyToClipboard('copy_to_clipboard', 'Copy to clipboard',
      Key('code_status_chip_copy_to_clipboard'), Icons.copy_outlined),
  executionRestricted('execution_restricted', 'Execution restricted',
      Key('code_status_chip_execution_restricted'), Icons.shield_outlined);

  const CodeBlockStatusChipKind(this.id, this.label, this.chipKey, this.icon);
  final String id;
  final String label;
  final Key chipKey;
  final IconData icon;
}

/// Security policy governing snippet execution in terminal and script runners (`L150.G.2`).
@immutable
class CodeBlockSecurityPolicy {
  final bool allowExecution;
  final bool allowShellInTerminal;
  final bool allowScriptRunner;
  final Set<String> blockedCommands;

  const CodeBlockSecurityPolicy({
    this.allowExecution = true,
    this.allowShellInTerminal = true,
    this.allowScriptRunner = true,
    this.blockedCommands = const <String>{},
  });

  static const CodeBlockSecurityPolicy unrestricted = CodeBlockSecurityPolicy();
  static const CodeBlockSecurityPolicy restricted = CodeBlockSecurityPolicy(
    allowExecution: false,
    allowShellInTerminal: false,
    allowScriptRunner: false,
  );
  static const CodeBlockSecurityPolicy scriptOnlyNoShell =
      CodeBlockSecurityPolicy(
    allowExecution: true,
    allowShellInTerminal: false,
    allowScriptRunner: true,
  );

  bool canExecute({
    required bool isRunnable,
    required bool isShell,
    String code = '',
  }) {
    if (!allowExecution || !isRunnable || isCommandBlocked(code)) return false;
    return isShell ? allowShellInTerminal : allowScriptRunner;
  }

  bool isCommandBlocked(String rawCode) {
    if (!allowExecution) return true;
    final String lower = rawCode.trim().toLowerCase();
    return blockedCommands.any(
      (String pat) => pat.isNotEmpty && lower.contains(pat.toLowerCase()),
    );
  }
}

/// Unified action bridge connecting assistant code blocks to `TerminalWorkspaceCommandRunner`,
/// `InteractiveFileDiffModal`, and the workspace editor (`L150.G.2`).
@immutable
class CodeBlockActionBridge {
  final CodeBlockSecurityPolicy securityPolicy;
  final bool routeShellToTerminal;
  final String initialCwd;
  final SshKeyVaultService? vault;
  final void Function(FileInspection inspection)? onOpenDiffModal;
  final void Function(String workspacePath, String code)?
      onApplyToWorkspaceEditor;
  final void Function(String command, TerminalCommandExecutionResult result)?
      onTerminalCommandExecuted;

  const CodeBlockActionBridge({
    this.securityPolicy = CodeBlockSecurityPolicy.unrestricted,
    this.routeShellToTerminal = true,
    this.initialCwd = kDefaultWorkspaceCwd,
    this.vault,
    this.onOpenDiffModal,
    this.onApplyToWorkspaceEditor,
    this.onTerminalCommandExecuted,
  });

  static CodeBlockStatusChipKind resolvePrimaryChip(
    bool isRunnable,
    bool isAllowed,
    CodeBlockSecurityPolicy policy,
  ) {
    if (!policy.allowExecution || (isRunnable && !isAllowed)) {
      return CodeBlockStatusChipKind.executionRestricted;
    }
    return isRunnable
        ? CodeBlockStatusChipKind.runInTerminal
        : CodeBlockStatusChipKind.copyToClipboard;
  }

  static List<CodeBlockStatusChipKind> resolveChips(
    bool isRunnable,
    bool isAllowed,
    CodeBlockSecurityPolicy policy,
  ) {
    const CodeBlockStatusChipKind cpy = CodeBlockStatusChipKind.copyToClipboard;
    final CodeBlockStatusChipKind pri =
        resolvePrimaryChip(isRunnable, isAllowed, policy);
    return pri == cpy
        ? const <CodeBlockStatusChipKind>[cpy]
        : <CodeBlockStatusChipKind>[pri, cpy];
  }

  static Future<FileInspection> openDiffModal(
    BuildContext context,
    FileInspection insp,
    CodeBlockActionBridge? bridge,
  ) async {
    bridge?.onOpenDiffModal?.call(insp);
    if (context.mounted) {
      await ModalGate.show<void>(
        context: context,
        builder: (_) => InteractiveFileDiffModal(inspection: insp),
      );
    }
    return insp;
  }

  static FileInspection parseFileDiffInspection({
    required String title,
    required String code,
  }) {
    String resolvedTitle = title;
    final List<InspectedFileLine> rows = <InspectedFileLine>[];
    int b = 1;
    int a = 1;
    void addRow(
      String pfx,
      DiffLineKind k,
      int ln,
      int? bl,
      int? al,
      String txt,
    ) =>
        rows.add(
          InspectedFileLine(
            rowId: '${pfx}_${ln}_${rows.length}',
            kind: k,
            lineNumber: ln,
            lineNumberBefore: bl,
            lineNumberAfter: al,
            text: txt,
          ),
        );
    final RegExp hunkRe =
        RegExp(r'^@@\s+-(\d+)(?:,\d+)?\s+\+(\d+)(?:,\d+)?\s+@@');
    for (final String line in code.split('\n')) {
      if (line.startsWith('+++ b/')) {
        resolvedTitle = line.substring(6).trim();
      } else if (line.startsWith('--- a/') ||
          line.startsWith('diff --git ') ||
          line.startsWith('index ')) {
        continue;
      } else if (hunkRe.firstMatch(line) case final RegExpMatch m) {
        b = int.tryParse(m.group(1) ?? '1') ?? 1;
        a = int.tryParse(m.group(2) ?? '1') ?? 1;
      } else if (line.startsWith('+') && !line.startsWith('+++')) {
        addRow('added', DiffLineKind.added, a, null, a, line.substring(1));
        a++;
      } else if (line.startsWith('-') && !line.startsWith('---')) {
        addRow('removed', DiffLineKind.removed, b, b, null, line.substring(1));
        b++;
      } else {
        addRow(
          'ctx',
          DiffLineKind.context,
          a,
          b,
          a,
          line.startsWith(' ') ? line.substring(1) : line,
        );
        b++;
        a++;
      }
    }
    return FileInspection(
      title: resolvedTitle,
      lines: rows,
      emptyStateMessage: 'File is empty',
    );
  }
}

class CodeBlockRunOutputDrawer extends StatelessWidget {
  final CodeBlockExecutionResult result;
  final VoidCallback onClose;

  const CodeBlockRunOutputDrawer({
    super.key,
    required this.result,
    required this.onClose,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData t = Theme.of(context);
    final bool ok = result.succeeded;
    final String txt = result.stderr.isNotEmpty
        ? '${result.stdout}\n${result.stderr}'.trim()
        : result.stdout;
    final String statusSummary = ok
        ? 'Output (${result.language} · ${result.durationMs} ms)'
        : 'Output (${result.language} · exit ${result.exitCode} · ${result.durationMs} ms)';
    return Container(
      key: const Key('code_run_output_drawer'),
      color: t.brightness == Brightness.dark
          ? _kCodeDrawerBgDark
          : _kCodeDrawerBgLight,
      padding: const EdgeInsets.fromLTRB(
        LayoutConstants.spacingMedium,
        6.0,
        LayoutConstants.spacingSmall,
        8.0,
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Row(
            children: <Widget>[
              Icon(
                ok
                    ? Icons.check_circle_outline_rounded
                    : Icons.error_outline_rounded,
                size: 13.0,
                color: ok ? _kCodeSuccessColor : t.colorScheme.error,
              ),
              const SizedBox(width: 6.0),
              Expanded(
                child: Text(
                  statusSummary,
                  style: TextStyle(
                    fontSize: 10.5,
                    fontWeight: FontWeight.w700,
                    fontFeatures: const <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                    color: t.colorScheme.onSurfaceVariant,
                  ),
                ),
              ),
              IconButton(
                key: const Key('code_run_output_clear'),
                icon: const Icon(Icons.close_rounded, size: 13.0),
                onPressed: onClose,
              ),
            ],
          ),
          const SizedBox(height: 4.0),
          SelectableText(
            txt,
            key: const Key('code_run_output_text'),
            style: TextStyle(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontSize: 11.5,
              height: 1.4,
              color: result.stderr.isNotEmpty
                  ? t.colorScheme.error
                  : t.colorScheme.onSurface,
            ),
          ),
        ],
      ),
    );
  }
}

/// Calm inline status chip bar for assistant code blocks (`L150.G.2`).
class CodeBlockStatusChipBar extends StatelessWidget {
  final List<CodeBlockStatusChipKind> chips;
  final VoidCallback? onRunInTerminal;
  final VoidCallback? onCopyToClipboard;
  final VoidCallback? onOpenDiffModal;
  final VoidCallback? onApplyToEditor;

  const CodeBlockStatusChipBar({
    super.key,
    required this.chips,
    this.onRunInTerminal,
    this.onCopyToClipboard,
    this.onOpenDiffModal,
    this.onApplyToEditor,
  });

  static Widget buildModalScaffold(
    BuildContext context,
    String tag,
    int lineCount,
    bool runnable,
    bool allowed,
    List<CodeBlockStatusChipKind> chips,
    VoidCallback onRun,
    VoidCallback onCopy,
    VoidCallback? onDiff,
    VoidCallback? onEdit,
    Widget codeView,
    CodeBlockExecutionResult? runResult,
    VoidCallback onClearResult,
  ) {
    final ThemeData t = Theme.of(context);
    final BorderSide b = _codeBorder(t);
    final Icon play = Icon(
      Icons.play_arrow_rounded,
      size: 18.0,
      color: allowed ? ThemeConstants.rustAccentGlow : t.disabledColor,
    );
    return Container(
      key: const Key('code_expanded_modal'),
      decoration: BoxDecoration(
        color: t.brightness == Brightness.dark
            ? ThemeConstants.codeBgDark
            : ThemeConstants.codeBgLight,
        borderRadius: const BorderRadius.vertical(
          top: Radius.circular(LayoutConstants.radiusLarge),
        ),
      ),
      clipBehavior: Clip.antiAlias,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          Container(
            decoration: BoxDecoration(
              color:
                  t.colorScheme.surfaceContainerHighest.withValues(alpha: 0.55),
              border: Border(bottom: b),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Padding(
                  padding: const EdgeInsets.symmetric(
                    horizontal: LayoutConstants.spacingMedium,
                    vertical: 8.0,
                  ),
                  child: Row(
                    children: <Widget>[
                      const Icon(
                        Icons.code_rounded,
                        size: 16.0,
                        color: ThemeConstants.rustAccentGlow,
                      ),
                      const SizedBox(width: 8.0),
                      Expanded(
                        child: Text(
                          '${tag.isEmpty ? "code" : tag} · $lineCount ${lineCount == 1 ? "line" : "lines"}',
                          style: TextStyle(
                            fontFamily: ThemeConstants.monospaceFontFamily,
                            fontSize: 12.5,
                            fontWeight: FontWeight.w700,
                            fontFeatures: const <FontFeature>[
                              FontFeature.tabularFigures(),
                            ],
                            color: t.colorScheme.onSurface,
                          ),
                        ),
                      ),
                      if (runnable)
                        IconButton(
                          key: const Key('code_expanded_modal_run_button'),
                          icon: play,
                          onPressed: allowed ? onRun : null,
                        ),
                      IconButton(
                        key: const Key('code_expanded_modal_close_button'),
                        icon: const Icon(Icons.close_rounded, size: 18.0),
                        onPressed: Navigator.of(context).pop,
                      ),
                    ],
                  ),
                ),
                CodeBlockStatusChipBar(
                  chips: chips,
                  onRunInTerminal: allowed ? onRun : null,
                  onCopyToClipboard: onCopy,
                  onOpenDiffModal: onDiff,
                  onApplyToEditor: onEdit,
                ),
              ],
            ),
          ),
          Expanded(
            child: SingleChildScrollView(
              padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
              child: codeView,
            ),
          ),
          if (runResult != null)
            CodeBlockRunOutputDrawer(
              result: runResult,
              onClose: onClearResult,
            ),
        ],
      ),
    );
  }

  Widget _chip(
    ThemeData t,
    Key k,
    IconData icon,
    String label,
    VoidCallback? tap, [
    bool restricted = false,
    bool primary = false,
  ]) {
    final ColorScheme cs = t.colorScheme;
    final Color fg = restricted
        ? cs.error
        : (primary ? ThemeConstants.rustAccentGlow : cs.onSurfaceVariant);
    final Color bg = (restricted
            ? cs.errorContainer
            : (primary
                ? ThemeConstants.primarySeedColor
                : cs.surfaceContainerHighest))
        .withValues(alpha: restricted ? 0.25 : (primary ? 0.14 : 0.55));
    return InkWell(
      key: k,
      borderRadius: BorderRadius.circular(5),
      onTap: restricted ? null : tap,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 6.0, vertical: 2.5),
        decoration: BoxDecoration(
          color: bg,
          borderRadius: BorderRadius.circular(5),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(icon, size: 11.5, color: fg),
            const SizedBox(width: 3.5),
            Text(
              label,
              style: t.textTheme.labelSmall?.copyWith(
                fontSize: 10,
                fontWeight:
                    primary || restricted ? FontWeight.w700 : FontWeight.w600,
                color: fg,
              ),
            ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData t = Theme.of(context);
    return Padding(
      key: const Key('code_block_status_chip_bar'),
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: 5.0,
      ),
      child: Wrap(
        spacing: 6.0,
        runSpacing: 4.0,
        crossAxisAlignment: WrapCrossAlignment.center,
        children: <Widget>[
          for (final CodeBlockStatusChipKind c in chips)
            switch (c) {
              CodeBlockStatusChipKind.runInTerminal => _chip(
                  t, c.chipKey, c.icon, c.label, onRunInTerminal, false, true),
              CodeBlockStatusChipKind.executionRestricted =>
                _chip(t, c.chipKey, c.icon, c.label, null, true),
              CodeBlockStatusChipKind.copyToClipboard =>
                _chip(t, c.chipKey, c.icon, c.label, onCopyToClipboard),
            },
          if (onOpenDiffModal != null)
            _chip(
              t,
              const Key('code_status_chip_open_diff_modal'),
              Icons.difference_outlined,
              'Inspect diff',
              onOpenDiffModal,
            ),
          if (onApplyToEditor != null)
            _chip(
              t,
              const Key('code_status_chip_apply_to_editor'),
              Icons.edit_note_rounded,
              'Open in editor',
              onApplyToEditor,
            ),
        ],
      ),
    );
  }
}

/// Full-fidelity structured execution result mirroring Rust `TerminalExecResultDto` (`L181.B`).
@immutable
class TerminalCommandExecutionResult {
  final String stdout;
  final String stderr;
  final int exitCode;
  final int elapsedMs;
  final String updatedCwd;
  final int? blockId;
  final TerminalEngineKind? engine;
  final List<DiagnosticSlice> diagnostics;
  final TerminalBackendUnavailableReason? backendUnavailable;

  const TerminalCommandExecutionResult({
    this.stdout = '',
    this.stderr = '',
    this.exitCode = 0,
    this.elapsedMs = 0,
    required this.updatedCwd,
    this.blockId,
    this.engine,
    this.diagnostics = const <DiagnosticSlice>[],
    this.backendUnavailable,
  });

  bool get succeeded => exitCode == 0;

  bool get isBackendUnavailable => backendUnavailable != null;
}

/// Pure helpers for indentation-preserving snippet framing, SSH private-key policy guards,
/// Rust WASM `WebTerminalSession` RPC marshaling, and explicit uninitialized-FFI diagnostics (`L181.B`).
abstract final class TerminalCommandHelpers {
  /// Parses structured `TerminalChunk` JSON returned by Rust `terminal_stream`.
  static (BigInt?, TerminalCommandExecutionResult)? tryParseRustChunkJson(
    String rawJson, {
    required String fallbackCwd,
  }) {
    final String trimmed = rawJson.trim();
    if (!trimmed.startsWith('{')) return null;
    final Object? decoded;
    try {
      decoded = jsonDecode(trimmed);
    } on FormatException catch (err) {
      debugPrint('[TerminalCommandHelpers] non-JSON terminal chunk: $err');
      return null;
    }
    if (decoded is! Map<Object?, Object?>) return null;
    final BigInt? seq = switch (decoded['seq']) {
      final int v => BigInt.from(v),
      final num v => BigInt.from(v.toInt()),
      _ => null,
    };
    final bool hasSeparateStreams =
        decoded.containsKey('stdout') || decoded.containsKey('stderr');
    final bool isStderr = decoded['is_stderr'] == true;
    final String fallbackText = _readString(decoded['text']);
    final String stdout = hasSeparateStreams
        ? _readString(decoded['stdout'])
        : (isStderr ? '' : fallbackText);
    final String stderr = hasSeparateStreams
        ? _readString(decoded['stderr'])
        : (isStderr ? fallbackText : '');
    final int exitCode = _readInt(decoded['exit_code']) ?? (isStderr ? 1 : 0);
    final String rawCwd = _readString(decoded['cwd']).trim();
    return (
      seq,
      TerminalCommandExecutionResult(
        stdout: stdout,
        stderr: stderr,
        exitCode: exitCode,
        updatedCwd: rawCwd.isEmpty ? fallbackCwd : rawCwd,
        diagnostics: _parseWireDiagnostics(decoded['diagnostics']),
      ),
    );
  }

  /// Preserves exact leading indentation and multi-line block structure for Python and shell snippets.
  ///
  /// Only normalizes `\r\n`/`\r` to `\n` and trims leading/trailing newline characters (`0x0A`);
  /// leading spaces/tabs on every line and interior blank/indented lines remain verbatim.
  static String normalizeSnippetPreservingIndentation(String rawCommand) {
    final String unified =
        rawCommand.replaceAll('\r\n', '\n').replaceAll('\r', '\n');
    int start = 0;
    while (start < unified.length && unified.codeUnitAt(start) == 0x0A) {
      start++;
    }
    int end = unified.length;
    while (end > start && unified.codeUnitAt(end - 1) == 0x0A) {
      end--;
    }
    final String slice = unified.substring(start, end);
    if (slice.trim().isEmpty) {
      return '';
    }
    return slice;
  }

  /// Builds an explicit loud failure result when no live Rust terminal backend (FRB or WASM) is initialized.
  static TerminalCommandExecutionResult backendUnavailableResult({
    required String currentCwd,
    required TerminalEngineKind engine,
    TerminalBackendUnavailableReason reason =
        TerminalBackendUnavailableReason.ffiUninitialized,
    String? detail,
  }) {
    final String explanation = detail ??
        'Rust terminal backend (${engine.wireName}) is not initialized; '
            'attach TerminalFrbBindings or WebTerminalSession.';
    final String message =
        'TerminalBackendUnavailableError [${reason.code}]: $explanation';
    return TerminalCommandExecutionResult(
      stdout: '',
      stderr: message,
      exitCode: kExitCodeBackendUnavailable,
      elapsedMs: 0,
      updatedCwd: currentCwd,
      engine: engine,
      backendUnavailable: reason,
      diagnostics: <DiagnosticSlice>[
        DiagnosticSlice.typed(
          filePath: '',
          line: 1,
          message: explanation,
          severityKind: DiagnosticSeverityKind.error,
          errorCode: reason.code,
        ),
      ],
    );
  }

  static bool attemptsToReadPrivateKey(String cmd) {
    final String l = cmd.toLowerCase();
    return RegExp(r'id_(?:ed25519|rsa|ecdsa)').hasMatch(l) ||
        (l.contains('.ssh/') && !l.contains('.pub')) ||
        (l.contains('.pem') &&
            RegExp(r'^\s*(?:cat|head|tail|grep|rg)\s+').hasMatch(l));
  }

  static MapEntry<String, String>? findFileEntry(
    Map<String, String> allFiles,
    String fileArg,
  ) {
    final String cleanArg = fileArg.replaceFirst(RegExp(r'^\./+'), '');
    for (final MapEntry<String, String> e in allFiles.entries) {
      if (e.key == cleanArg ||
          e.key.endsWith('/$cleanArg') ||
          e.key.split('/').last == cleanArg) {
        return e;
      }
    }
    return null;
  }

  static Map<String, String> collectWorkspaceFiles(SshKeyVaultService vault) =>
      Map<String, String>.from(vault.clonedRepositoryFiles);

  /// Routes execution to the live Rust WASM `WebTerminalSession` when loaded, or returns `null`.
  static TerminalCommandExecutionResult? tryExecuteWasmRustTerminal({
    required String command,
    required String currentCwd,
    required TerminalEngineKind engine,
  }) {
    final bool isPython = engine == TerminalEngineKind.montyRepl;
    final Object? rawResp = RustMarkdownBridge.tryDispatchTerminalRpc(
      isPython
          ? <String, Object?>{
              'type': 'run_script',
              'code': command,
              'engine': engine.wireName,
              'cwd': currentCwd,
            }
          : <String, Object?>{
              'type': 'terminal_exec',
              'command': command,
              'engine': engine.wireName,
              'cwd': currentCwd,
            },
    );
    if (rawResp is! Map<Object?, Object?>) {
      return null;
    }
    final String stdout = _readString(rawResp['stdout']);
    final String stderr = _readString(rawResp['stderr']);
    final int exitCode = _readInt(rawResp['exit_code']) ??
        (rawResp['status'] == 'error' ? 1 : 0);
    final int elapsedMs = _readInt(rawResp['elapsed_ms']) ??
        _readInt(rawResp['duration_ms']) ??
        0;
    final String rawCwd = _readString(rawResp['cwd']);
    final String updatedCwd = rawCwd.isEmpty ? currentCwd : rawCwd;
    final List<DiagnosticSlice> diagnostics =
        _parseWireDiagnostics(rawResp['diagnostics']);
    return TerminalCommandExecutionResult(
      stdout: stdout,
      stderr: stderr,
      exitCode: exitCode,
      elapsedMs: elapsedMs,
      updatedCwd: updatedCwd,
      blockId: _readInt(rawResp['block_id']),
      engine: engine,
      diagnostics: diagnostics,
    );
  }

  static String _readString(Object? value) => switch (value) {
        final String s => s,
        null => '',
        final Object other => other.toString(),
      };

  static int? _readInt(Object? value) => switch (value) {
        final int v => v,
        final BigInt v => v.toInt(),
        final num v => v.toInt(),
        final String s => int.tryParse(s),
        _ => null,
      };

  static List<DiagnosticSlice> _parseWireDiagnostics(Object? raw) {
    if (raw is! List<Object?>) {
      return const <DiagnosticSlice>[];
    }
    final List<DiagnosticSlice> out = <DiagnosticSlice>[];
    for (final Object? entry in raw) {
      if (entry is Map<Object?, Object?>) {
        out.add(
          DiagnosticSlice.typed(
            filePath: _readString(entry['file_path']),
            line: _readInt(entry['line']) ?? 1,
            column: _readInt(entry['column']),
            message: _readString(entry['message']),
            severityKind:
                DiagnosticSeverityKind.tryParse(_readString(entry['severity'])),
            errorCode: switch (entry['error_code']) {
              final String code when code.isNotEmpty => code,
              _ => null,
            },
          ),
        );
      }
    }
    return out;
  }
}
