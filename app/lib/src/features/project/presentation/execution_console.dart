import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../core/constants/artifacts_and_console_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/notifications/notification_coordinator.dart';
import '../../../core/services/script_runner_service.dart';
import '../../../core/widgets/flm_commentable_selection_area.dart';
import '../../../core/widgets/separated_selection_scope.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../domain/script_kind.dart';

/// Which stream a console row came from.
enum ConsoleStreamKind {
  stdout(
    prefix: '',
    color: Color(ArtifactsAndConsoleConstants.stdoutColorValue),
  ),
  stderr(
    prefix: '! ',
    color: Color(ArtifactsAndConsoleConstants.stderrColorValue),
  ),
  returnValue(
    prefix: '= ',
    color: Color(ArtifactsAndConsoleConstants.returnValueColorValue),
  );

  final String prefix;
  final Color color;

  const ConsoleStreamKind({required this.prefix, required this.color});
}

/// One rendered console row.
class ConsoleLine {
  final ConsoleStreamKind kind;
  final String text;

  const ConsoleLine({required this.kind, required this.text});
}

/// Terminal state of a console run.
sealed class ConsoleTerminal {
  const ConsoleTerminal();
}

/// The script exited with a status code.
class ConsoleExited extends ConsoleTerminal {
  final int code;
  final BigInt durationMs;

  const ConsoleExited({required this.code, required this.durationMs});

  bool get isSuccess => code == 0;
}

/// The policy or sandbox refused the run.
class ConsoleDenied extends ConsoleTerminal {
  final String reason;

  const ConsoleDenied(this.reason);
}

/// The requested runner is unavailable on this host.
class ConsoleUnavailable extends ConsoleTerminal {
  final ScriptRunner runner;
  final String reason;

  const ConsoleUnavailable({required this.runner, required this.reason});
}

/// The event stream itself failed (FFI error, uninitialized backend, ...).
class ConsoleStreamFailed extends ConsoleTerminal {
  final String message;

  const ConsoleStreamFailed(this.message);
}

/// The stream closed without a terminal event.
class ConsoleStreamEndedEarly extends ConsoleTerminal {
  const ConsoleStreamEndedEarly();
}

/// Immutable snapshot of a console run.
class ConsoleRunState {
  final String? commandLine;
  final ScriptRunner? runner;
  final BigInt? startedAtMs;
  final List<ConsoleLine> lines;
  final ConsoleTerminal? terminal;

  const ConsoleRunState({
    this.commandLine,
    this.runner,
    this.startedAtMs,
    this.lines = const <ConsoleLine>[],
    this.terminal,
  });

  bool get isRunning => terminal == null;

  ConsoleRunState apply(ScriptRunEvent event) => switch (event) {
        ScriptRunEvent_Started(
          :final commandLine,
          :final runner,
          :final startedAtMs,
        ) =>
          ConsoleRunState(
            commandLine: commandLine,
            runner: runner,
            startedAtMs: startedAtMs,
            lines: lines,
          ),
        ScriptRunEvent_Stdout(:final line) => _withLine(
            ConsoleLine(kind: ConsoleStreamKind.stdout, text: line),
          ),
        ScriptRunEvent_Stderr(:final line) => _withLine(
            ConsoleLine(kind: ConsoleStreamKind.stderr, text: line),
          ),
        ScriptRunEvent_ReturnValue(:final valueJson) => _withLine(
            ConsoleLine(kind: ConsoleStreamKind.returnValue, text: valueJson),
          ),
        ScriptRunEvent_Exited(:final code, :final durationMs) => _withTerminal(
            ConsoleExited(code: code, durationMs: durationMs),
          ),
        ScriptRunEvent_Denied(:final reason) => _withTerminal(
            ConsoleDenied(reason),
          ),
        ScriptRunEvent_Unavailable(:final runner, :final reason) =>
          _withTerminal(
            ConsoleUnavailable(runner: runner, reason: reason),
          ),
      };

  ConsoleRunState _withLine(ConsoleLine line) => ConsoleRunState(
        commandLine: commandLine,
        runner: runner,
        startedAtMs: startedAtMs,
        lines: <ConsoleLine>[...lines, line],
        terminal: terminal,
      );

  ConsoleRunState _withTerminal(ConsoleTerminal next) => ConsoleRunState(
        commandLine: commandLine,
        runner: runner,
        startedAtMs: startedAtMs,
        lines: lines,
        terminal: next,
      );

  /// Plain-text transcript of every rendered line, prefixed by stream kind.
  String get transcript =>
      lines.map((line) => '${line.kind.prefix}${line.text}').join('\n');
}

/// Live console that subscribes to [ScriptRunnerService.runScript] and renders
/// every streamed event; a new [runNonce] restarts the subscription.
class ExecutionConsole extends StatefulWidget {
  final ScriptRunnerService service;
  final RunScriptRequest request;
  final int runNonce;
  final VoidCallback onRerun;
  final ValueChanged<ConsoleRunState> onAttachToChat;

  const ExecutionConsole({
    super.key,
    required this.service,
    required this.request,
    required this.runNonce,
    required this.onRerun,
    required this.onAttachToChat,
  });

  @override
  State<ExecutionConsole> createState() => _ExecutionConsoleState();
}

class _ExecutionConsoleState extends State<ExecutionConsole> {
  static const Color _commandColor = Color(
    ArtifactsAndConsoleConstants.commandColorValue,
  );
  static const Color _successBadge = Color(
    ArtifactsAndConsoleConstants.successBadgeValue,
  );
  static const Color _failureBadge = Color(
    ArtifactsAndConsoleConstants.failureBadgeValue,
  );
  static const Color _neutralBadge = Color(
    ArtifactsAndConsoleConstants.neutralBadgeValue,
  );
  static const Color _successIconColor = Color(
    ArtifactsAndConsoleConstants.successIconColorValue,
  );
  static const Color _failureIconColor = Color(
    ArtifactsAndConsoleConstants.failureIconColorValue,
  );
  static const Color _warningIconColor = Color(
    ArtifactsAndConsoleConstants.warningIconColorValue,
  );

  ConsoleRunState _state = const ConsoleRunState();
  StreamSubscription<ScriptRunEvent>? _subscription;

  @override
  void initState() {
    super.initState();
    _subscribe();
  }

  @override
  void didUpdateWidget(covariant ExecutionConsole oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.runNonce != widget.runNonce ||
        oldWidget.request != widget.request) {
      _subscribe();
    }
  }

  @override
  void dispose() {
    _subscription?.cancel();
    super.dispose();
  }

  void _subscribe() {
    _subscription?.cancel();
    setState(() {
      _state = const ConsoleRunState();
    });
    _subscription = widget.service.runScript(widget.request).listen(
      (event) {
        if (!mounted) return;
        setState(() {
          _state = _state.apply(event);
        });
      },
      onError: (Object error, StackTrace stackTrace) {
        debugPrint(
            '[ExecutionConsole] Script execution stream failed: $error\n$stackTrace');
        if (!mounted) return;
        setState(() {
          _state = _state._withTerminal(
            ConsoleStreamFailed(error.toString()),
          );
        });
      },
      onDone: () {
        if (!mounted || !_state.isRunning) return;
        setState(() {
          _state = _state._withTerminal(const ConsoleStreamEndedEarly());
        });
      },
    );
  }

  Future<void> _stopRun() async {
    final StreamSubscription<ScriptRunEvent>? sub = _subscription;
    _subscription = null;
    try {
      await widget.service.cancelScriptRun();
    } on Object catch (error, stackTrace) {
      debugPrint(
        '[ExecutionConsole] Failed cancelling script run: $error\n$stackTrace',
      );
    }
    await sub?.cancel();
    if (!mounted || !_state.isRunning) return;
    setState(() {
      _state = _state._withTerminal(const ConsoleStreamEndedEarly());
    });
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final bool isDark = theme.brightness == Brightness.dark;
    final Color surfaceFill = isDark
        ? theme.colorScheme.surfaceContainerLowest
        : theme.colorScheme.surfaceContainerLow;
    final Color dividerTint =
        theme.colorScheme.outlineVariant.withValues(alpha: 0.25);
    return Container(
      key: const Key(ArtifactsAndConsoleConstants.consolePanelKey),
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      decoration: BoxDecoration(
        color: surfaceFill,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: SingleChildScrollView(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            _buildHeader(theme),
            Divider(
              color: dividerTint,
              height: ArtifactsAndConsoleConstants.dividerHeight,
            ),
            FlmCommentableSelectionArea(
              sourceLabel: widget.request.relPath,
              fullSourceText: _state.transcript,
              child: SeparatedSelectionScope(
                separator: '\n',
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  mainAxisSize: MainAxisSize.min,
                  children: _buildBody(context),
                ),
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            _buildActionToolbar(theme),
          ],
        ),
      ),
    );
  }

  Widget _buildActionToolbar(ThemeData theme) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            ArtifactsAndConsoleConstants.compactBreakpoint;
        return Wrap(
          spacing: LayoutConstants.spacingSmall,
          runSpacing: LayoutConstants.spacingSmall,
          children: <Widget>[
            Tooltip(
              message: ArtifactsAndConsoleConstants.attachTooltip,
              child: FilledButton.tonalIcon(
                key: const Key(
                  ArtifactsAndConsoleConstants.consoleAttachToChatButtonKey,
                ),
                icon: OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.newChat,
                  fallbackIcon: Icons.add_comment_outlined,
                  size: ArtifactsAndConsoleConstants.consoleActionIconSize,
                  color: theme.colorScheme.onSecondaryContainer,
                ),
                label: Text(
                  isCompact
                      ? ArtifactsAndConsoleConstants.attachCompactButtonLabel
                      : ArtifactsAndConsoleConstants.attachFullButtonLabel,
                ),
                onPressed: () => widget.onAttachToChat(_state),
              ),
            ),
            if (_state.isRunning)
              FilledButton.tonalIcon(
                key: const Key(
                  ArtifactsAndConsoleConstants.consoleStopButtonKey,
                ),
                icon: const OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.stopSquare,
                  fallbackIcon: Icons.stop_circle_outlined,
                  size: ArtifactsAndConsoleConstants.consoleActionIconSize,
                  color: _failureIconColor,
                ),
                label: const Text(
                  ArtifactsAndConsoleConstants.stopButtonLabel,
                ),
                style: FilledButton.styleFrom(
                  backgroundColor: _failureIconColor.withValues(alpha: 0.14),
                  foregroundColor: _failureIconColor,
                ),
                onPressed: _stopRun,
              ),
            FilledButton.tonalIcon(
              key: const Key('execution_console_copy_output_button'),
              icon: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.copySheets,
                fallbackIcon: Icons.copy_outlined,
                size: ArtifactsAndConsoleConstants.consoleActionIconSize,
                color: theme.colorScheme.onSecondaryContainer,
              ),
              label: const Text(SelectionCommentConstants.copyActionLabel),
              onPressed: _state.transcript.isEmpty
                  ? null
                  : () async {
                      await Clipboard.setData(
                        ClipboardData(text: _state.transcript),
                      );
                      if (context.mounted) {
                        NotificationCoordinator.notifyFromSnackBar(
                          context,
                          const SnackBar(
                            content: Text(
                              SelectionCommentConstants
                                  .copiedConsoleOutputNotice,
                            ),
                            duration:
                                SelectionCommentConstants.copyNoticeDuration,
                          ),
                        );
                      }
                    },
            ),
            FilledButton.tonalIcon(
              key: const Key(
                ArtifactsAndConsoleConstants.consoleRerunButtonKey,
              ),
              icon: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.refreshCw,
                fallbackIcon: Icons.refresh_rounded,
                size: ArtifactsAndConsoleConstants.consoleActionIconSize,
                color: theme.colorScheme.onSecondaryContainer,
              ),
              label: const Text(
                ArtifactsAndConsoleConstants.rerunButtonLabel,
              ),
              onPressed: _state.isRunning ? null : widget.onRerun,
            ),
          ],
        );
      },
    );
  }

  Widget _buildHeader(ThemeData theme) {
    final bool isDark = theme.brightness == Brightness.dark;
    final commandLine = _state.commandLine;
    return Row(
      children: <Widget>[
        _buildStatusIcon(),
        const SizedBox(width: 6.0),
        Expanded(
          child: Text(
            commandLine == null
                ? '${ArtifactsAndConsoleConstants.commandLinePrefix}${widget.request.runner.label} ${widget.request.relPath}'
                : '${ArtifactsAndConsoleConstants.commandLinePrefix}$commandLine',
            key: const Key(ArtifactsAndConsoleConstants.consoleCommandLineKey),
            style: TextStyle(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: ArtifactsAndConsoleConstants.monoFontSize,
              fontWeight: FontWeight.bold,
              color: isDark ? _commandColor : theme.colorScheme.primary,
            ),
          ),
        ),
        _buildBadge(),
      ],
    );
  }

  Widget _buildStatusIcon() {
    return switch (_state.terminal) {
      null => const SizedBox(
          width: ArtifactsAndConsoleConstants.consoleProgressSpinnerSize,
          height: ArtifactsAndConsoleConstants.consoleProgressSpinnerSize,
          child: CircularProgressIndicator(
            strokeWidth:
                ArtifactsAndConsoleConstants.consoleProgressStrokeWidth,
          ),
        ),
      ConsoleExited(:final isSuccess) => Icon(
          isSuccess ? Icons.check_circle_rounded : Icons.error_rounded,
          size: ArtifactsAndConsoleConstants.consoleStatusIconSize,
          color: isSuccess ? _successIconColor : _failureIconColor,
        ),
      ConsoleDenied() => const Icon(
          Icons.block_rounded,
          size: ArtifactsAndConsoleConstants.consoleStatusIconSize,
          color: _failureIconColor,
        ),
      ConsoleUnavailable() => const Icon(
          Icons.cloud_off_rounded,
          size: ArtifactsAndConsoleConstants.consoleStatusIconSize,
          color: _warningIconColor,
        ),
      ConsoleStreamFailed() || ConsoleStreamEndedEarly() => const Icon(
          Icons.warning_amber_rounded,
          size: ArtifactsAndConsoleConstants.consoleStatusIconSize,
          color: _warningIconColor,
        ),
    };
  }

  Widget _buildBadge() {
    final (String text, Color color) = switch (_state.terminal) {
      null => (ArtifactsAndConsoleConstants.statusRunning, _neutralBadge),
      ConsoleExited(:final code, :final durationMs, :final isSuccess) => (
          ArtifactsAndConsoleConstants.statusExit(code, durationMs),
          isSuccess ? _successBadge : _failureBadge,
        ),
      ConsoleDenied() => (
          ArtifactsAndConsoleConstants.statusDenied,
          _failureBadge
        ),
      ConsoleUnavailable() => (
          ArtifactsAndConsoleConstants.statusUnavailable,
          _neutralBadge
        ),
      ConsoleStreamFailed() => (
          ArtifactsAndConsoleConstants.statusStreamError,
          _failureBadge
        ),
      ConsoleStreamEndedEarly() => (
          ArtifactsAndConsoleConstants.statusTerminated,
          _failureBadge
        ),
    };
    return Container(
      key: const Key(ArtifactsAndConsoleConstants.consoleStatusBadgeKey),
      padding: const EdgeInsets.symmetric(
        horizontal: ArtifactsAndConsoleConstants.statusBadgePaddingHorizontal,
        vertical: ArtifactsAndConsoleConstants.statusBadgePaddingVertical,
      ),
      decoration: BoxDecoration(
        color: color.withValues(
          alpha: ArtifactsAndConsoleConstants.statusBadgeAlpha,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Text(
        text,
        style: const TextStyle(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          fontSize: ArtifactsAndConsoleConstants.badgeFontSize,
          color: Colors.white,
          fontWeight: FontWeight.bold,
        ),
      ),
    );
  }

  List<Widget> _buildBody(BuildContext context) {
    final theme = Theme.of(context);
    final widgets = <Widget>[
      for (final line in _state.lines)
        Text(
          '${line.kind.prefix}${line.text}',
          style: TextStyle(
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            fontSize: ArtifactsAndConsoleConstants.monoFontSize,
            height: ArtifactsAndConsoleConstants.lineHeight,
            color: line.kind == ConsoleStreamKind.stdout
                ? theme.colorScheme.onSurface
                : line.kind.color,
          ),
        ),
    ];
    final terminal = _state.terminal;
    final String? notice = switch (terminal) {
      null || ConsoleExited() => null,
      ConsoleDenied(:final reason) =>
        ArtifactsAndConsoleConstants.deniedByPolicyNotice(reason),
      ConsoleUnavailable(:final runner, :final reason) =>
        ArtifactsAndConsoleConstants.runnerUnavailableNotice(
          runner.label,
          reason,
        ),
      ConsoleStreamFailed(:final message) =>
        ArtifactsAndConsoleConstants.runFailedNotice(message),
      ConsoleStreamEndedEarly() =>
        ArtifactsAndConsoleConstants.streamEndedEarlyNotice,
    };
    if (notice != null) {
      widgets.add(
        Padding(
          padding: const EdgeInsets.only(top: LayoutConstants.spacingSmall),
          child: Text(
            notice,
            key: const Key(
              ArtifactsAndConsoleConstants.consoleTerminalNoticeKey,
            ),
            style: theme.textTheme.bodySmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              color: _warningIconColor,
            ),
          ),
        ),
      );
    }
    if (widgets.isEmpty && _state.isRunning) {
      widgets.add(
        Text(
          ArtifactsAndConsoleConstants.waitingForOutput,
          key: const Key(
            ArtifactsAndConsoleConstants.consoleWaitingOutputKey,
          ),
          style: theme.textTheme.bodySmall?.copyWith(
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
      );
    }
    return widgets;
  }
}
