import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/workspace_browser.dart';
import 'package:ferrislm_app/src/features/project/providers/project_provider.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_workspace_command_runner.dart';
import 'package:ferrislm_app/src/features/tool/presentation/interactive_file_diff_modal.dart';
import 'package:ferrislm_app/src/rust/api/scripts.dart' as frb_scripts;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

export 'package:ferrislm_app/src/core/markdown/code_block_expanded_modal.dart';
export 'package:ferrislm_app/src/features/terminal/terminal_workspace_command_runner.dart';
export 'package:ferrislm_app/src/features/tool/presentation/interactive_file_diff_modal.dart'
    show FileInspection, InspectedFileLine, InteractiveFileDiffModal;

typedef CbrP = CodeBlockSecurityPolicy;
typedef CbrB = CodeBlockActionBridge;
typedef CbrK = CodeBlockStatusChipKind;
typedef CbrR = CodeBlockExecutionResult;
typedef CbrS = ScriptRunnerService;

/// Typed synchronous snippet runner contract eliminating `dynamic` duck-typing (`L181.D`).
abstract interface class SyncCodeBlockScriptRunner implements CbrS {
  CbrR runSync({required String language, required String code});
}

/// Typed asynchronous snippet runner contract eliminating `dynamic` duck-typing (`L181.D`).
abstract interface class AsyncCodeBlockScriptRunner implements CbrS {
  Future<CbrR> run({required String language, required String code});
}

void _snack(BuildContext ctx, String msg, [int ms = 1400]) =>
    NotificationCoordinator.notifyFromSnackBar(ctx,
        SnackBar(content: Text(msg), duration: Duration(milliseconds: ms)));

abstract final class CodeBlockRunner {
  static const String executionUnavailableMessage =
      'Execution environment unavailable in this mode. Copy snippet or run via terminal.';
  static const int executionUnavailableExitCode = 127;
  static const String executionRestrictedMessage =
      'Execution restricted by security policy.';
  static const int executionRestrictedExitCode = 126;
  static const String emptySnippetMessage = '(empty snippet)';
  static const String runInTerminalChipLabel = 'Run in terminal';
  static const String copyToClipboardChipLabel = 'Copy to clipboard';
  static const String executionRestrictedChipLabel = 'Execution restricted';

  static CbrP activeSecurityPolicy = CbrP.unrestricted;
  static CbrB? activeBridge;

  static final RegExp _runnableRe = RegExp(
      r'^(python[0-9]?|py|sh|bash|zsh|shell|console|js|javascript|ts|typescript|rust|rs|dart)$');
  static final RegExp _shellRe = RegExp(r'^(sh|bash|zsh|shell|console)$');

  static bool isRunnableLanguage(String rawLanguage) =>
      _runnableRe.hasMatch(normalizeLanguage(rawLanguage));
  static bool isShellLanguage(String rawLanguage) =>
      _shellRe.hasMatch(normalizeLanguage(rawLanguage));
  static bool isDiffOrFileModificationBlock(
          {required String language, required String code}) =>
      RegExp(r'^(diff|patch|udiff)$').hasMatch(normalizeLanguage(language)) ||
      code.contains('@@ -') ||
      (code.contains('--- a/') && code.contains('+++ b/'));

  static CbrP _pol(CbrP? p, CbrB? b) =>
      p ??
      b?.securityPolicy ??
      activeBridge?.securityPolicy ??
      activeSecurityPolicy;
  static bool _ok(String l, String c, CbrP? p, CbrB? b) =>
      _pol(p, b).canExecute(
          isRunnable: isRunnableLanguage(l),
          isShell: isShellLanguage(l),
          code: c);

  static bool isExecutionAllowed(
          {required String language,
          String code = '',
          CbrP? securityPolicy,
          CbrB? bridge}) =>
      _ok(language, code, securityPolicy, bridge);
  static List<CbrK> resolveStatusChips(
          {required String language,
          String code = '',
          CbrP? securityPolicy,
          CbrB? bridge}) =>
      CbrB.resolveChips(
          isRunnableLanguage(language),
          _ok(language, code, securityPolicy, bridge),
          _pol(securityPolicy, bridge));
  static CbrK resolvePrimaryStatusChip(
          {required String language,
          String code = '',
          CbrP? securityPolicy,
          CbrB? bridge}) =>
      CbrB.resolvePrimaryChip(
          isRunnableLanguage(language),
          _ok(language, code, securityPolicy, bridge),
          _pol(securityPolicy, bridge));

  static String normalizeLanguage(String raw) {
    final s = raw.trim().toLowerCase();
    final t = s.isEmpty ? 'text' : s.split(RegExp(r'[\s·:]')).first;
    final dot = t.lastIndexOf('.');
    return dot < 0
        ? t
        : switch (t.substring(dot + 1)) {
            'py' => 'python',
            'rs' => 'rust',
            'sh' || 'js' || 'ts' || 'dart' => t.substring(dot + 1),
            _ => t
          };
  }

  static String deriveWorkspaceScriptPath(
      {required String language, required String code}) {
    final t =
        language.trim().split(RegExp(r'[\s·:]')).first.replaceAll(r'\\', '/');
    if (t.contains('.')) return t.contains('/') ? t : 'scripts/$t';
    final norm = normalizeLanguage(language);
    final ext = switch (norm) {
      'rust' || 'rs' => 'rs',
      'dart' => 'dart',
      'sh' || 'bash' || 'zsh' || 'shell' || 'console' => 'sh',
      _ when norm.startsWith('ts') => 'ts',
      _ when norm.startsWith('js') => 'js',
      _ => 'py'
    };
    final id = RegExp(r'(?:def|fn|function|class)\s+([A-Za-z_][A-Za-z0-9_]*)')
        .firstMatch(code)
        ?.group(1);
    return 'scripts/${id ?? "agent_script"}.$ext';
  }

  static FileInspection buildFileDiffInspection(
          {required String language,
          required String code,
          String? targetPath}) =>
      CbrB.parseFileDiffInspection(
          title: targetPath ??
              deriveWorkspaceScriptPath(language: language, code: code),
          code: code);

  static Future<FileInspection> openInDiffModal(BuildContext context,
          {required String language,
          required String code,
          String? targetPath,
          CbrB? bridge}) =>
      CbrB.openDiffModal(
          context,
          buildFileDiffInspection(
              language: language, code: code, targetPath: targetPath),
          bridge ?? activeBridge);

  static Future<String?> applyToWorkspaceEditor(BuildContext context,
      {required String language, required String code, CbrB? bridge}) async {
    final p = deriveWorkspaceScriptPath(language: language, code: code);
    (bridge ?? activeBridge)?.onApplyToWorkspaceEditor?.call(p, code);
    return await saveSnippetToWorkspace(context,
            language: language, code: code) ??
        p;
  }

  static Future<String?> saveSnippetToWorkspace(BuildContext context,
      {required String language, required String code}) async {
    final p = deriveWorkspaceScriptPath(language: language, code: code);
    try {
      await ProviderScope.containerOf(context, listen: false)
          .read(projectProvider.notifier)
          .addFile(
              ProjectFileItem(
                  path: p,
                  name: p.split('/').last,
                  isDirectory: false,
                  sizeBytes: code.length,
                  content: code,
                  isModifiedByAi: true),
              author: WorkspaceRevisionAuthor.aiAgent,
              summary: 'Saved script ($p)');
      if (context.mounted) {
        openWorkspaceFileInWorkbench(context, p);
        _snack(context, 'Saved $p to workspace', 1600);
      }
      return p;
    } catch (err, st) {
      debugPrint('[CodeBlockRunner] saveSnippetToWorkspace: $err\n$st');
      return null;
    }
  }

  static CbrR _res(String n, Stopwatch sw,
          [String out = '', String err = '', int code = 0]) =>
      CbrR(n, out, err, code, (sw..stop()).elapsedMilliseconds.clamp(1, 60000));
  static CbrR _unavail(String n, Stopwatch sw) => _res(
      n, sw, '', executionUnavailableMessage, executionUnavailableExitCode);

  static CbrR? _pre(String n, String c, Stopwatch sw, CbrS? sr, CbrP? sp,
      CbrB? br, bool routeShell) {
    if (c.isEmpty) return _res(n, sw, emptySnippetMessage);
    final b = br ?? activeBridge, p = _pol(sp, b);
    if (!_ok(n, c, p, b)) {
      return _res(
          n, sw, '', executionRestrictedMessage, executionRestrictedExitCode);
    }
    if (isShellLanguage(n) &&
        (routeShell || (b?.routeShellToTerminal ?? false)) &&
        sr == null) {
      final r = TerminalWorkspaceCommandRunner.executeCodeBlockSnippet(
          rawCommand: c,
          currentCwd: b?.initialCwd ?? '/workspace',
          vault: b?.vault,
          securityPolicy: p,
          onCommandExecuted: b?.onTerminalCommandExecuted);
      return _res(n, sw, r.stdout, r.stderr, r.exitCode);
    }
    if (sr is SandboxScriptRunnerService) {
      final lines = SandboxScriptRunnerService.evaluateInlineSource(c,
          relPath: deriveWorkspaceScriptPath(language: n, code: c),
          runnerName: n);
      return _res(n, sw, lines.join('\n'));
    }
    return null;
  }

  static CbrR executeSnippet(
      {required String language,
      required String code,
      CbrS? scriptRunner,
      CbrP? securityPolicy,
      CbrB? bridge,
      bool routeShellToTerminal = false}) {
    final sw = Stopwatch()..start(),
        n = normalizeLanguage(language),
        c = code.trim();
    final pre = _pre(
        n, c, sw, scriptRunner, securityPolicy, bridge, routeShellToTerminal);
    if (pre != null) return pre;
    if (scriptRunner is SyncCodeBlockScriptRunner) {
      try {
        return scriptRunner.runSync(language: n, code: c);
      } on Object catch (err) {
        debugPrint('[CodeBlockRunner] runSync: $err');
      }
    }
    return _unavail(n, sw);
  }

  static Future<CbrR> executeSnippetAsync(
      {required String language,
      required String code,
      CbrS? scriptRunner,
      CbrP? securityPolicy,
      CbrB? bridge,
      bool routeShellToTerminal = false}) async {
    final sw = Stopwatch()..start(),
        n = normalizeLanguage(language),
        c = code.trim();
    if (c.isEmpty) return _res(n, sw, emptySnippetMessage);
    final b = bridge ?? activeBridge, p = _pol(securityPolicy, b);
    if (!_ok(n, c, p, b)) {
      return _res(
          n, sw, '', executionRestrictedMessage, executionRestrictedExitCode);
    }
    if (isShellLanguage(n) &&
        (routeShellToTerminal || (b?.routeShellToTerminal ?? false)) &&
        scriptRunner == null) {
      final r =
          await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
              rawCommand: code,
              currentCwd: b?.initialCwd ?? '/workspace',
              vault: b?.vault,
              securityPolicy: p,
              onCommandExecuted: b?.onTerminalCommandExecuted);
      return _res(n, sw, r.stdout, r.stderr, r.exitCode);
    }
    final pre = _pre(
        n, c, sw, scriptRunner, securityPolicy, bridge, routeShellToTerminal);
    if (pre != null) return pre;
    if (scriptRunner == null ||
        scriptRunner is UnavailableScriptRunnerService) {
      return _unavail(n, sw);
    }
    return _dispatch(scriptRunner, n, c, sw);
  }

  static Future<CbrR> _dispatch(
      CbrS sr, String n, String c, Stopwatch sw) async {
    if (sr is AsyncCodeBlockScriptRunner) {
      try {
        return await sr.run(language: n, code: c);
      } on Object catch (err) {
        debugPrint('[CodeBlockRunner] async run: $err');
      }
    }
    if (sr is SyncCodeBlockScriptRunner) {
      try {
        return sr.runSync(language: n, code: c);
      } on Object catch (err) {
        debugPrint('[CodeBlockRunner] sync run: $err');
      }
    }
    final rType = n.startsWith('py')
        ? frb_scripts.ScriptRunner.embeddedPython
        : isShellLanguage(n)
            ? frb_scripts.ScriptRunner.systemShell
            : null;
    if (rType == null) return _unavail(n, sw);
    final req = frb_scripts.RunScriptRequest(
        rootId: 'snippets',
        relPath: deriveWorkspaceScriptPath(language: n, code: c),
        runner: rType,
        args: const <String>[]);
    final out = <String>[], err = <String>[];
    var code_ = 0;
    try {
      await for (final ev in sr.runScript(req)) {
        switch (ev) {
          case frb_scripts.ScriptRunEvent_Stdout(:final line):
            out.add(line);
          case frb_scripts.ScriptRunEvent_Stderr(:final line):
            err.add(line);
          case frb_scripts.ScriptRunEvent_ReturnValue(:final valueJson):
            out.add(valueJson);
          case frb_scripts.ScriptRunEvent_Exited(:final code):
            code_ = code;
          case frb_scripts.ScriptRunEvent_Denied(:final reason):
            code_ = 1;
            err.add('Denied: $reason');
          case frb_scripts.ScriptRunEvent_Unavailable(:final reason):
            code_ = executionUnavailableExitCode;
            err.add(reason);
          default:
        }
      }
    } catch (e, st) {
      debugPrint('[CodeBlockRunner] runScript: $e\n$st');
      return _unavail(n, sw);
    }
    return _res(n, sw, out.join('\n'), err.join('\n'), code_);
  }
}
