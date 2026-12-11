import 'package:flutter/material.dart';

import '../../../core/constants/terminal_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../models/terminal_models.dart';

/// Small origin badge (`You`, `Agent · shell`, `Agent · python`, `Subagent`, …)
/// for a console entry. Agent origins use [TerminalConstants.agentAccent] so
/// agent activity is instantly distinguishable from the user's own commands.
class TerminalBlockOriginBadge extends StatelessWidget {
  final TerminalCommandBlock block;
  final bool isPython;

  /// Renders a borderless, muted variant (used inline for plain user entries).
  final bool subtle;

  const TerminalBlockOriginBadge({
    super.key,
    required this.block,
    required this.isPython,
    this.subtle = false,
  });

  @override
  Widget build(BuildContext context) {
    final bool isAgent =
        block.origin != TerminalExecutionOrigin.userInteractive;
    final Color accent = isAgent
        ? TerminalConstants.agentAccent
        : (isPython
            ? TerminalConstants.ipythonInPrompt
            : TerminalConstants.shellPrompt);
    final Color subtleColor = TerminalConstants.textMuted.withValues(
      alpha: TerminalConstants.subtleOriginBadgeAlpha,
    );
    final TextStyle labelStyle =
        (Theme.of(context).textTheme.labelSmall ?? const TextStyle()).copyWith(
      color: subtle
          ? subtleColor
          : (isAgent ? accent : TerminalConstants.textPrimary),
      fontSize: 10.5,
      fontWeight: subtle ? FontWeight.w500 : FontWeight.w600,
    );
    return Container(
      key: Key('terminal_block_origin_${block.id}'),
      padding: subtle
          ? EdgeInsets.zero
          : const EdgeInsets.symmetric(horizontal: 5, vertical: 1),
      decoration: subtle
          ? null
          : BoxDecoration(
              color: accent.withValues(alpha: 0.14),
              borderRadius: BorderRadius.circular(4),
            ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            block.origin.icon,
            size: 11,
            color: subtle ? subtleColor : accent,
          ),
          const SizedBox(width: 3),
          Text(block.origin.badgeLabel, style: labelStyle),
        ],
      ),
    );
  }
}

/// Static (non-animated, so `pumpAndSettle` stays deterministic) "running"
/// status indicator shown in the meta line of live entries.
class TerminalBlockRunningIndicator extends StatelessWidget {
  const TerminalBlockRunningIndicator({super.key});

  @override
  Widget build(BuildContext context) {
    return const Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Icon(
          Icons.radio_button_checked_rounded,
          size: 10,
          color: TerminalConstants.borderRunning,
        ),
        SizedBox(width: 4),
        Text(
          'running',
          style: TextStyle(
            color: TerminalConstants.shellPrompt,
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            fontSize: 10.5,
            fontWeight: FontWeight.w600,
          ),
        ),
      ],
    );
  }
}

/// Red `exit N` chip for failed entries.
class TerminalBlockExitChip extends StatelessWidget {
  final int exitCode;

  const TerminalBlockExitChip({super.key, required this.exitCode});

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 5, vertical: 1),
      decoration: BoxDecoration(
        color: TerminalConstants.stderrBackground,
        borderRadius: BorderRadius.circular(4),
      ),
      child: Text(
        'exit $exitCode',
        style: const TextStyle(
          color: TerminalConstants.stderrRed,
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          fontSize: 10,
          fontWeight: FontWeight.w700,
          fontFeatures: <FontFeature>[FontFeature.tabularFigures()],
        ),
      ),
    );
  }
}

/// Compact icon action used in a console entry's hover cluster.
class TerminalBlockIconAction extends StatelessWidget {
  final IconData icon;
  final OnboardingSvgGlyph? svgGlyph;
  final String tooltip;
  final Color color;
  final bool highlighted;
  final double minExtent;
  final double iconSize;
  final VoidCallback? onPressed;

  const TerminalBlockIconAction({
    super.key,
    required this.icon,
    this.svgGlyph,
    required this.tooltip,
    required this.color,
    this.highlighted = false,
    this.minExtent = TerminalConstants.blockActionMinExtent,
    this.iconSize = TerminalConstants.blockActionIconSize,
    this.onPressed,
  });

  @override
  Widget build(BuildContext context) {
    final Widget glyphWidget = svgGlyph != null
        ? OnboardingSvgIcon(
            glyph: svgGlyph!,
            fallbackIcon: icon,
            size: iconSize,
            color: color,
            isHighlighted: highlighted,
          )
        : Icon(icon, size: iconSize, color: color);
    return IconButton(
      icon: glyphWidget,
      tooltip: tooltip,
      padding: EdgeInsets.all(
        minExtent <= TerminalConstants.compactBlockActionMinExtent ? 2.5 : 4.0,
      ),
      constraints: BoxConstraints(minWidth: minExtent, minHeight: minExtent),
      visualDensity: VisualDensity.compact,
      style:
          IconButton.styleFrom(tapTargetSize: MaterialTapTargetSize.shrinkWrap),
      onPressed: onPressed,
    );
  }
}

/// Compact text+icon action (`Ctrl+Z`, `Stop`, `Fix with AI`, …) for entries.
class TerminalBlockTextAction extends StatelessWidget {
  final IconData icon;
  final String label;
  final Color color;
  final bool filled;
  final VoidCallback? onPressed;

  const TerminalBlockTextAction({
    super.key,
    required this.icon,
    required this.label,
    required this.color,
    this.filled = false,
    this.onPressed,
  });

  @override
  Widget build(BuildContext context) {
    return TextButton.icon(
      style: TextButton.styleFrom(
        foregroundColor: color,
        backgroundColor: filled ? color.withValues(alpha: 0.14) : null,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(5)),
        visualDensity: VisualDensity.compact,
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 0),
        minimumSize: const Size(32, 26),
      ),
      onPressed: onPressed,
      icon: Icon(icon, size: 13),
      label: Text(
        label,
        style: const TextStyle(fontSize: 11, fontWeight: FontWeight.w600),
      ),
    );
  }
}
