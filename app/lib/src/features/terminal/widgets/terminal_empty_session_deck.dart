import 'package:flutter/material.dart';

import '../../../core/constants/terminal_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import 'terminal_command_block_card.dart';

/// Strongly-typed clickable starter line rendered on an empty REPL or shell canvas.
@immutable
class _ReplStarterCommand {
  final String command;
  final String description;
  final OnboardingSvgGlyph glyph;
  final IconData fallbackIcon;

  const _ReplStarterCommand({
    required this.command,
    required this.description,
    required this.glyph,
    required this.fallbackIcon,
  });
}

/// Edge-to-edge empty canvas header displayed when a terminal tab has no blocks or output yet.
///
/// Renders directly over [TerminalConstants.canvasBackground] with zero floating card chrome
/// and zero duplicate prompt lines so the single live prompt in [TerminalInputBar] anchors the
/// session. When [showQuickCommands] is `true`, displays subtle, borderless starter lines
/// tailored to the active engine.
class TerminalEmptySessionDeck extends StatelessWidget {
  final String sessionId;
  final String cwd;
  final TerminalEngineKind activeEngine;
  final bool showQuickCommands;
  final ValueChanged<TerminalEngineKind>? onEngineChanged;
  final ValueChanged<String>? onCommandSelected;

  const TerminalEmptySessionDeck({
    super.key,
    required this.sessionId,
    required this.cwd,
    required this.activeEngine,
    this.showQuickCommands = true,
    this.onEngineChanged,
    this.onCommandSelected,
  });

  static const List<_ReplStarterCommand> _pythonStarters =
      <_ReplStarterCommand>[
    _ReplStarterCommand(
      command: '%whos',
      description: 'Inspect active namespace variables',
      glyph: OnboardingSvgGlyph.compass,
      fallbackIcon: Icons.science_outlined,
    ),
    _ReplStarterCommand(
      command: 'sum(range(10))',
      description: 'Evaluate a quick Python expression',
      glyph: OnboardingSvgGlyph.codeBrackets,
      fallbackIcon: Icons.code_rounded,
    ),
    _ReplStarterCommand(
      command: 'import sys; sys.version',
      description: 'Check Python runtime version',
      glyph: OnboardingSvgGlyph.modelsCube,
      fallbackIcon: Icons.data_object_rounded,
    ),
    _ReplStarterCommand(
      command: 'len([x**2 for x in range(8)])',
      description: 'Run a list comprehension',
      glyph: OnboardingSvgGlyph.reasoningSpark,
      fallbackIcon: Icons.auto_awesome_outlined,
    ),
  ];

  static const List<_ReplStarterCommand> _shellStarters = <_ReplStarterCommand>[
    _ReplStarterCommand(
      command: 'jj status',
      description: 'Working copy & parent revision',
      glyph: OnboardingSvgGlyph.terminal,
      fallbackIcon: Icons.terminal_rounded,
    ),
    _ReplStarterCommand(
      command: 'rg --files',
      description: 'List tracked workspace files',
      glyph: OnboardingSvgGlyph.localFolder,
      fallbackIcon: Icons.folder_open_rounded,
    ),
    _ReplStarterCommand(
      command: 'python3 --version',
      description: 'Verify Python runtime environment',
      glyph: OnboardingSvgGlyph.modelsCube,
      fallbackIcon: Icons.data_object_rounded,
    ),
    _ReplStarterCommand(
      command: 'jj diff',
      description: 'Inspect uncommitted workspace diff',
      glyph: OnboardingSvgGlyph.diffCompare,
      fallbackIcon: Icons.difference_outlined,
    ),
  ];

  static List<_ReplStarterCommand> _startersForEngine(
    TerminalEngineKind engine,
  ) =>
      switch (engine) {
        TerminalEngineKind.montyRepl => _pythonStarters,
        TerminalEngineKind.sandboxedShell ||
        TerminalEngineKind.ptyHost ||
        TerminalEngineKind.flmBox ||
        TerminalEngineKind.termuxBridge =>
          _shellStarters,
      };

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isPython = activeEngine == TerminalEngineKind.montyRepl;
    final List<_ReplStarterCommand> starters = _startersForEngine(activeEngine);

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool stackDescription = constraints.maxWidth <
            TerminalConstants.stackedQuickCommandBreakpoint;
        return Padding(
          key: Key('terminal_empty_session_deck_$sessionId'),
          padding: const EdgeInsets.symmetric(
            horizontal: TerminalConstants.starterCanvasHorizontalPad,
            vertical: TerminalConstants.starterCanvasVerticalPad,
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              _buildSessionBanner(theme, isPython),
              if (showQuickCommands) ...<Widget>[
                const SizedBox(height: TerminalConstants.starterSectionTopGap),
                for (final _ReplStarterCommand item in starters)
                  _buildStarterLine(
                    theme: theme,
                    item: item,
                    stackDescription: stackDescription,
                  ),
              ],
            ],
          ),
        );
      },
    );
  }

  Widget _buildSessionBanner(ThemeData theme, bool isPython) {
    final TextStyle baseStyle =
        (theme.textTheme.bodySmall ?? const TextStyle()).copyWith(
      fontFamily: ThemeConstants.monospaceFontFamily,
      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
      color: TerminalConstants.textSecondary,
      fontSize: TerminalConstants.starterBannerFontSize,
      height: TerminalConstants.starterBannerLineHeight,
    );

    return SelectionArea(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Text.rich(
            TextSpan(
              style: baseStyle,
              children: <InlineSpan>[
                TextSpan(
                  text: isPython
                      ? TerminalConstants.pythonReplBannerPrefix
                      : TerminalConstants.shellBannerPrefix,
                  style: const TextStyle(color: TerminalConstants.textMuted),
                ),
                TextSpan(
                  text: cwd,
                  style: TextStyle(
                    color: isPython
                        ? TerminalConstants.syntaxBuiltin
                        : TerminalConstants.shellPrompt,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ],
            ),
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
          ),
          if (isPython && showQuickCommands)
            Padding(
              padding: const EdgeInsets.only(top: 2),
              child: Text(
                TerminalConstants.pythonReplBannerHint,
                maxLines: 2,
                overflow: TextOverflow.ellipsis,
                style: baseStyle.copyWith(
                  color: TerminalConstants.textMuted,
                  fontSize: TerminalConstants.starterHintFontSize,
                ),
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildStarterLine({
    required ThemeData theme,
    required _ReplStarterCommand item,
    required bool stackDescription,
  }) {
    final TextStyle commandStyle =
        (theme.textTheme.bodySmall ?? const TextStyle()).copyWith(
      color: TerminalConstants.textPrimary,
      fontFamily: ThemeConstants.monospaceFontFamily,
      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
      fontWeight: FontWeight.w500,
      fontSize: TerminalConstants.starterCommandFontSize,
      height: TerminalConstants.starterBannerLineHeight,
    );
    final TextStyle descStyle =
        (theme.textTheme.labelSmall ?? const TextStyle()).copyWith(
      fontSize: TerminalConstants.starterDescriptionFontSize,
      color: TerminalConstants.textMuted,
    );

    return InkWell(
      borderRadius: BorderRadius.circular(TerminalConstants.starterRowRadius),
      hoverColor: TerminalConstants.hoverSurface,
      onTap: () => onCommandSelected?.call(item.command),
      child: Padding(
        padding: const EdgeInsets.symmetric(
          horizontal: TerminalConstants.starterRowHorizontalPad,
          vertical: TerminalConstants.starterRowVerticalPad,
        ),
        child: Row(
          children: <Widget>[
            OnboardingSvgIcon(
              glyph: item.glyph,
              fallbackIcon: item.fallbackIcon,
              size: TerminalConstants.starterIconSize,
              color: TerminalConstants.textMuted,
            ),
            const SizedBox(width: 8),
            if (stackDescription)
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  mainAxisSize: MainAxisSize.min,
                  children: <Widget>[
                    Text(
                      item.command,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: commandStyle,
                    ),
                    Text(
                      item.description,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: descStyle,
                    ),
                  ],
                ),
              )
            else ...<Widget>[
              ConstrainedBox(
                constraints: const BoxConstraints(
                  maxWidth: TerminalConstants.starterCommandMaxWidth,
                ),
                child: Text(
                  item.command,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: commandStyle,
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: Text(
                  item.description,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  textAlign: TextAlign.right,
                  style: descStyle,
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}
