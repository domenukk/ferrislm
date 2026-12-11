import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/terminal_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../studio/models/studio_tab.dart';
import '../../terminal/widgets/terminal_command_block_card.dart';

export '../../studio/models/studio_tab.dart';
export '../../terminal/widgets/terminal_command_block_card.dart';

/// Strongly-typed identifier for a terminal command block (`#b_N`, `L92.D.2`).
class TerminalBlockId {
  final int value;

  const TerminalBlockId(this.value);

  String get tag => '#b_$value';

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is TerminalBlockId && other.value == value);

  @override
  int get hashCode => value.hashCode;

  @override
  String toString() => tag;
}

/// Inline chat card rendering a live 5-line streaming tail preview while `shell` or `python`
/// executes, with `[⏹ Stop]` and `[↗ Open in Terminal #b_N]` jump action (`L92.D.2`).
class TerminalExecutionCard extends StatelessWidget {
  static const int defaultMaxTailLines = 5;

  final TerminalBlockId blockId;
  final String command;
  final TerminalExecutionOrigin origin;
  final TerminalBlockStatus status;
  final List<String> outputLines;
  final int maxTailLines;
  final ValueChanged<TerminalBlockId>? onStop;
  final void Function(TerminalBlockId blockId, StudioTab targetTab)?
      onOpenInTerminal;

  const TerminalExecutionCard({
    super.key,
    required this.blockId,
    required this.command,
    this.origin = TerminalExecutionOrigin.agentShell,
    this.status = TerminalBlockStatus.running,
    this.outputLines = const <String>[],
    this.maxTailLines = defaultMaxTailLines,
    this.onStop,
    this.onOpenInTerminal,
  });

  /// Extracts the latest `maxTailLines` (`5`) lines from `outputLines`.
  List<String> get tailPreviewLines {
    if (outputLines.length <= maxTailLines) {
      return outputLines;
    }
    return outputLines.sublist(outputLines.length - maxTailLines);
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isRunning = status == TerminalBlockStatus.running;
    final List<String> tail = tailPreviewLines;
    final bool isNarrow =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;

    return Card(
      key: Key(
          '${ComposerAndCardActionConstants.terminalExecutionCardKeyPrefix}${blockId.value}'),
      color: TerminalConstants.cellBackground,
      surfaceTintColor: Colors.transparent,
      elevation: 0,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        side: BorderSide.none,
      ),
      margin: const EdgeInsets.symmetric(
        vertical: LayoutConstants.spacingSmall,
        horizontal: LayoutConstants.spacingSmall,
      ),
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            _buildHeaderWrap(context, theme, isRunning, isNarrow),
            if (tail.isNotEmpty) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingSmall),
              Container(
                key: Key(
                    '${ComposerAndCardActionConstants.terminalTailPreviewKeyPrefix}${blockId.value}'),
                width: double.infinity,
                padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
                decoration: BoxDecoration(
                  color: TerminalConstants.canvasBackground,
                  borderRadius:
                      BorderRadius.circular(LayoutConstants.radiusSmall),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    for (final String line in tail)
                      Text(
                        line,
                        softWrap: true,
                        style: theme.textTheme.bodySmall?.copyWith(
                          color: TerminalConstants.textPrimary,
                          fontFamily: ThemeConstants.monospaceFontFamily,
                          fontFamilyFallback:
                              ThemeConstants.monospaceFontFallback,
                        ),
                      ),
                  ],
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildHeaderWrap(
    BuildContext context,
    ThemeData theme,
    bool isRunning,
    bool isNarrow,
  ) {
    final bool isPython = origin == TerminalExecutionOrigin.agentPython;
    final Color accentColor = isPython
        ? TerminalConstants.ipythonInPrompt
        : TerminalConstants.shellPrompt;

    return Wrap(
      spacing: LayoutConstants.spacingSmall,
      runSpacing: LayoutConstants.spacingTiny,
      crossAxisAlignment: WrapCrossAlignment.center,
      children: <Widget>[
        Chip(
          backgroundColor: TerminalConstants.headerSurface,
          side: BorderSide.none,
          avatar: Icon(
            origin.icon,
            size: LayoutConstants.iconSizeSmall,
            color: accentColor,
          ),
          label: Text(
            origin.badgeLabel,
            style: const TextStyle(color: TerminalConstants.textPrimary),
          ),
          visualDensity: VisualDensity.compact,
        ),
        Text(
          '\$ $command',
          style: theme.textTheme.bodySmall?.copyWith(
            color: TerminalConstants.textPrimary,
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            fontWeight: FontWeight.w600,
          ),
        ),
        if (status == TerminalBlockStatus.succeeded)
          _buildStatusBadge(
            context,
            icon: Icons.check_circle_rounded,
            label: ComposerAndCardActionConstants.exitZeroStatus,
            color: TerminalConstants.ipythonInPrompt,
          ),
        if (status == TerminalBlockStatus.failed)
          _buildStatusBadge(
            context,
            icon: Icons.error_outline_rounded,
            label: ComposerAndCardActionConstants.failedStatus,
            color: TerminalConstants.stderrRed,
          ),
        if (isRunning)
          TextButton.icon(
            key: Key(
                '${ComposerAndCardActionConstants.terminalStopButtonKeyPrefix}${blockId.value}'),
            style: TextButton.styleFrom(
              foregroundColor: TerminalConstants.stderrRed,
            ),
            onPressed: () => onStop?.call(blockId),
            icon: const Icon(Icons.stop_circle_outlined, size: 16),
            label:
                const Text(ComposerAndCardActionConstants.terminalStopAction),
          ),
        TextButton.icon(
          key: Key(
              '${ComposerAndCardActionConstants.terminalOpenButtonKeyPrefix}${blockId.value}'),
          style: TextButton.styleFrom(
            foregroundColor: TerminalConstants.shellPrompt,
          ),
          onPressed: () => onOpenInTerminal?.call(blockId, StudioTab.terminal),
          icon: const Icon(Icons.open_in_new_rounded, size: 16),
          label: Text(
            isNarrow
                ? '${ComposerAndCardActionConstants.terminalOpenCompactPrefix}#b_${blockId.value}'
                : '${ComposerAndCardActionConstants.terminalOpenPrefix}#b_${blockId.value}',
          ),
        ),
      ],
    );
  }

  Widget _buildStatusBadge(
    BuildContext context, {
    required IconData icon,
    required String label,
    required Color color,
  }) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingMicro,
      ),
      decoration: BoxDecoration(
        color:
            color.withValues(alpha: ThemeConstants.terminalStatusBadgeBgAlpha),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusRound),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(icon, size: LayoutConstants.iconSizeSmall, color: color),
          const SizedBox(width: LayoutConstants.spacingTiny),
          Text(
            label,
            style: Theme.of(context).textTheme.labelSmall?.copyWith(
                  fontWeight: FontWeight.w700,
                  color: color,
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                ),
          ),
        ],
      ),
    );
  }
}
