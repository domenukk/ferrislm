import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/scheduled_tasks_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/services/script_runner_service.dart';
import '../../../../core/services/workspace_service.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../../project/domain/script_kind.dart';
import '../../../project/providers/project_provider.dart';
import '../../providers/scheduled_tasks_provider.dart';

/// Record representation of a quick background script run.
typedef BackgroundScriptRunItem = ({
  String id,
  String command,
  String status,
  String output,
  bool done,
});

/// Quick background script command input, execution trigger, and live output list.
class QuickBackgroundScriptRunner extends ConsumerStatefulWidget {
  final String? initialCommand;

  const QuickBackgroundScriptRunner({
    super.key,
    this.initialCommand,
  });

  @override
  ConsumerState<QuickBackgroundScriptRunner> createState() =>
      _QuickBackgroundScriptRunnerState();
}

class _QuickBackgroundScriptRunnerState
    extends ConsumerState<QuickBackgroundScriptRunner> {
  static const double _hintTextAlpha = 0.60;
  static const double _playIconSize = 15.0;

  late final TextEditingController _bgCommandController;
  final List<BackgroundScriptRunItem> _backgroundRuns =
      <BackgroundScriptRunItem>[];

  @override
  void initState() {
    super.initState();
    _bgCommandController = TextEditingController(
      text: widget.initialCommand ?? '',
    );
  }

  @override
  void dispose() {
    _bgCommandController.dispose();
    super.dispose();
  }

  Future<void> _runBackgroundTaskNow() async {
    final configuredService = ref.read(scriptRunnerServiceProvider);
    final rawCmd = _bgCommandController.text.trim();
    final bool usesInMemorySandbox =
        configuredService is SandboxScriptRunnerService ||
            configuredService is UnavailableScriptRunnerService;
    final cmd = rawCmd.isEmpty && usesInMemorySandbox
        ? ScheduledTasksConstants.defaultBgScript
        : rawCmd;
    if (cmd.isEmpty) return;
    final id = 'bg_${DateTime.now().millisecondsSinceEpoch % 100000}';
    final (:relPath, :args, :runner) = _parseScriptCommand(cmd);
    final rootId = ref.read(projectProvider).activeProject?.id ??
        defaultSandboxWorkspaceRoot.id;

    setState(() {
      _backgroundRuns.insert(
        0,
        (
          id: id,
          command: cmd,
          status: 'Running',
          output: 'Executing $relPath (${runner.label})',
          done: false,
        ),
      );
    });

    final ScriptRunnerService service = configuredService;
    await Future<void>.delayed(const Duration(milliseconds: 50));
    try {
      final (:outcomeText, :captured) = await _collectScriptStream(
        service: service,
        request: RunScriptRequest(
          rootId: rootId,
          relPath: relPath,
          runner: runner,
          args: args,
        ),
      );
      if (!mounted) return;
      final bool failed = outcomeText.startsWith('unavailable:') ||
          outcomeText.startsWith('denied:') ||
          (outcomeText.startsWith('exit ') && outcomeText != 'exit 0');
      final String cleanedOutput = captured.isNotEmpty
          ? captured.replaceAll('Monty sandbox', 'Python sandbox')
          : (failed ? outcomeText : relPath);
      _updateRunResult(
        id: id,
        cmd: cmd,
        status: failed ? 'Failed ($outcomeText)' : 'Completed ($outcomeText)',
        output: cleanedOutput,
      );
    } on Object catch (err, st) {
      debugPrint(
        '[_QuickBackgroundScriptRunner] Background script failed: $err\n$st',
      );
      if (!mounted) return;
      _updateRunResult(
        id: id,
        cmd: cmd,
        status: 'Failed',
        output: err.toString(),
      );
      return;
    }

    if (configuredService is! UnavailableScriptRunnerService) {
      ref.read(scheduledTasksProvider.notifier).refresh();
    }
  }

  ({String relPath, List<String> args, ScriptRunner runner})
      _parseScriptCommand(String cmd) {
    final tokens = cmd.split(RegExp(r'\s+'));
    final bool hasPythonPrefix =
        tokens.first == 'python' || tokens.first == 'python3';
    final String relPath =
        hasPythonPrefix && tokens.length > 1 ? tokens[1] : tokens.first;
    final List<String> args = hasPythonPrefix
        ? (tokens.length > 2 ? tokens.sublist(2) : const <String>[])
        : (tokens.length > 1 ? tokens.sublist(1) : const <String>[]);
    final ScriptRunner runner = (hasPythonPrefix || relPath.endsWith('.py'))
        ? ScriptRunner.embeddedPython
        : ScriptRunner.systemShell;
    return (relPath: relPath, args: args, runner: runner);
  }

  Future<({String outcomeText, String captured})> _collectScriptStream({
    required ScriptRunnerService service,
    required RunScriptRequest request,
  }) async {
    final stdoutBuf = StringBuffer();
    String outcomeText = 'exit 0';
    await for (final event in service.runScript(request)) {
      switch (event) {
        case ScriptRunEvent_Stdout(:final line):
          stdoutBuf.writeln(line);
        case ScriptRunEvent_Stderr(:final line):
          stdoutBuf.writeln(line);
        case ScriptRunEvent_ReturnValue(:final valueJson):
          stdoutBuf.writeln('return $valueJson');
        case ScriptRunEvent_Exited(:final code):
          outcomeText = 'exit $code';
        case ScriptRunEvent_Denied(:final reason):
          outcomeText = 'denied: $reason';
        case ScriptRunEvent_Unavailable(:final reason):
          outcomeText = 'unavailable: $reason';
        case ScriptRunEvent_Started():
          break;
      }
    }
    return (outcomeText: outcomeText, captured: stdoutBuf.toString().trim());
  }

  void _updateRunResult({
    required String id,
    required String cmd,
    required String status,
    required String output,
  }) {
    final idx = _backgroundRuns.indexWhere((r) => r.id == id);
    if (idx >= 0) {
      setState(() {
        _backgroundRuns[idx] = (
          id: id,
          command: cmd,
          status: status,
          output: output,
          done: true,
        );
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;

    return Container(
      key: const Key(ScheduledTasksConstants.quickBgTaskCardKey),
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingSmall,
      ),
      decoration: BoxDecoration(
        color: colors.surfaceContainerLow,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          Row(
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.terminal,
                fallbackIcon: Icons.terminal_rounded,
                size: 16.0,
                color: colors.onSurfaceVariant,
              ),
              const SizedBox(width: 6.0),
              Expanded(
                child: TextField(
                  key: const Key(
                    ScheduledTasksConstants.bgCommandInputKey,
                  ),
                  controller: _bgCommandController,
                  style: const TextStyle(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontSize: 12.0,
                  ),
                  decoration: InputDecoration(
                    isDense: true,
                    filled: false,
                    contentPadding: const EdgeInsets.symmetric(
                      horizontal: LayoutConstants.spacingTiny,
                      vertical: LayoutConstants.spacingSmall,
                    ),
                    hintText: ScheduledTasksConstants.scriptCommandPlaceholder,
                    hintStyle: TextStyle(
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      fontSize: 12.0,
                      color: colors.onSurfaceVariant
                          .withValues(alpha: _hintTextAlpha),
                    ),
                    border: InputBorder.none,
                    enabledBorder: InputBorder.none,
                    focusedBorder: InputBorder.none,
                  ),
                ),
              ),
              FilledButton.tonalIcon(
                key: const Key(
                  ScheduledTasksConstants.bgRunNowButtonKey,
                ),
                style: FilledButton.styleFrom(
                  visualDensity: VisualDensity.compact,
                  padding: const EdgeInsets.symmetric(
                    horizontal: 10.0,
                    vertical: 4.0,
                  ),
                ),
                icon: Builder(
                  builder: (BuildContext iconContext) => OnboardingSvgIcon(
                    glyph: OnboardingSvgGlyph.playTriangle,
                    fallbackIcon: Icons.play_arrow_rounded,
                    size: _playIconSize,
                    color: IconTheme.of(iconContext).color ??
                        colors.onSecondaryContainer,
                  ),
                ),
                label: Text(
                  MediaQuery.sizeOf(context).width <
                          ScheduledTasksConstants.compactButtonBreakpoint
                      ? ScheduledTasksConstants.run
                      : ScheduledTasksConstants.runScript,
                ),
                onPressed: _runBackgroundTaskNow,
              ),
            ],
          ),
          for (final run in _backgroundRuns) ...<Widget>[
            const Divider(height: 10.0),
            Row(
              key: Key(
                ScheduledTasksConstants.localBgTaskRowKey(run.id),
              ),
              children: <Widget>[
                Icon(
                  run.done ? Icons.task_alt_rounded : Icons.sync_rounded,
                  size: 14.0,
                  color: run.done
                      ? const Color(
                          ScheduledTasksConstants.statusArmedColorValue,
                        )
                      : ThemeConstants.rustAccentGlow,
                ),
                const SizedBox(width: 6.0),
                Expanded(
                  child: Text(
                    '${run.status} · ${run.output}',
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodySmall?.copyWith(
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      fontSize: 11.0,
                    ),
                  ),
                ),
              ],
            ),
          ],
        ],
      ),
    );
  }
}
