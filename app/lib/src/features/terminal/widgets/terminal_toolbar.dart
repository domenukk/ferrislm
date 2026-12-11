import 'package:flutter/material.dart';

import '../../../core/constants/string_constants.dart';
import '../../../core/constants/terminal_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/widgets/ui_search_bar.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../terminal_input_assist_helper.dart';
import 'terminal_command_block_card.dart';

/// Live banner displayed when an agent is executing a command or script in this session.
///
/// Shows a single, ellipsized line (`⚡ Agent · python  <first line of code>`)
/// so it never pushes the console down; tapping it jumps to the live entry,
/// `[Interact]` hands the prompt over to the agent's engine and `[Stop]`
/// interrupts the run.
class TerminalLiveAgentBanner extends StatelessWidget {
  final String sessionId;
  final TerminalCommandBlock liveAgentBlock;
  final ValueChanged<int>? onStopBlock;
  final ValueChanged<TerminalCommandBlock>? onInteractWithBlock;
  final ValueChanged<TerminalCommandBlock>? onJumpToBlock;

  const TerminalLiveAgentBanner({
    super.key,
    required this.sessionId,
    required this.liveAgentBlock,
    this.onStopBlock,
    this.onInteractWithBlock,
    this.onJumpToBlock,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    const Color accentColor = TerminalConstants.agentAccent;
    final String firstLine = liveAgentBlock.command.trim().split('\n').first;
    final int extraLines = liveAgentBlock.command.trim().split('\n').length - 1;

    return Material(
      color: accentColor.withValues(alpha: 0.10),
      child: InkWell(
        key: Key('terminal_live_agent_banner_$sessionId'),
        onTap:
            onJumpToBlock == null ? null : () => onJumpToBlock!(liveAgentBlock),
        child: Container(
          height: 34,
          padding: const EdgeInsets.only(left: 10, right: 4),
          child: Row(
            children: <Widget>[
              const Icon(Icons.bolt_rounded, size: 14, color: accentColor),
              const SizedBox(width: 6),
              Expanded(
                child: Tooltip(
                  message: liveAgentBlock.command,
                  child: Text(
                    extraLines > 0 ? '$firstLine  (+$extraLines)' : firstLine,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.labelSmall?.copyWith(
                      color: TerminalConstants.textPrimary,
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    ),
                  ),
                ),
              ),
              if (onInteractWithBlock != null)
                Tooltip(
                  message: 'Interact in console',
                  child: IconButton(
                    key: Key('terminal_live_agent_interact_button_$sessionId'),
                    style: IconButton.styleFrom(
                      foregroundColor: TerminalConstants.ipythonInPrompt,
                      visualDensity: VisualDensity.compact,
                      tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                      minimumSize: const Size(28, 28),
                      padding: EdgeInsets.zero,
                    ),
                    onPressed: () => onInteractWithBlock?.call(liveAgentBlock),
                    icon: const Icon(Icons.keyboard_alt_outlined, size: 15),
                  ),
                ),
              Tooltip(
                message: 'Stop execution',
                child: IconButton(
                  key: Key('terminal_live_agent_stop_button_$sessionId'),
                  style: IconButton.styleFrom(
                    foregroundColor: TerminalConstants.stderrRed,
                    visualDensity: VisualDensity.compact,
                    tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                    minimumSize: const Size(28, 28),
                    padding: EdgeInsets.zero,
                  ),
                  onPressed: () => onStopBlock?.call(liveAgentBlock.id),
                  icon: const Icon(Icons.stop_circle_outlined, size: 15),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

/// Floating "↓ Latest" pill shown when the user has scrolled away from the
/// newest output; tapping it re-pins the console to the bottom.
class TerminalJumpToLatestButton extends StatelessWidget {
  final VoidCallback onPressed;

  const TerminalJumpToLatestButton({super.key, required this.onPressed});

  @override
  Widget build(BuildContext context) {
    return Material(
      color: TerminalConstants.headerSurface,
      elevation: 2,
      shadowColor: Colors.black54,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(16),
        side: BorderSide.none,
      ),
      child: Tooltip(
        message: 'Jump to latest output',
        child: InkWell(
          borderRadius: BorderRadius.circular(16),
          onTap: onPressed,
          child: const Padding(
            padding: EdgeInsets.symmetric(horizontal: 9, vertical: 5),
            child: Icon(
              Icons.arrow_downward_rounded,
              size: 15,
              color: TerminalConstants.shellPrompt,
            ),
          ),
        ),
      ),
    );
  }
}

/// Slim "extra keys", engine-tailored symbol accessory, and autocomplete row
/// placed directly above the command input.
///
/// Mirrors the extra-keys row of mobile terminals (Termux / Blink): 1-tap `Tab`
/// completion, `Hints` popup toggle, `↑`/`↓` history, `←`/`→` caret nudges,
/// `↵` indented newline, `⇤` Python dedent, `Ctrl+C` (cancel input / interrupt),
/// `Ctrl+Z` (suspend), engine-aware symbol quick keys, and context-aware
/// suggestion chips. The selected suggestion is visually emphasized.
class TerminalAutocompleteStrip extends StatelessWidget {
  final String sessionId;
  final TerminalEngineKind engine;
  final List<TerminalCompletionCandidate> candidates;
  final int selectedCandidateIndex;
  final bool isPopupOpen;
  final bool canTogglePopup;
  final VoidCallback? onTogglePopup;
  final ValueChanged<TerminalCompletionCandidate>? onApplyCandidate;
  final ValueChanged<int>? onCycleHistory;
  final ValueChanged<int>? onNudgeCaret;
  final VoidCallback? onInsertNewline;
  final VoidCallback? onDedent;
  final ValueChanged<TerminalSymbolKey>? onInsertSymbol;
  final VoidCallback? onSendCtrlZ;
  final VoidCallback? onSendCtrlC;

  const TerminalAutocompleteStrip({
    super.key,
    required this.sessionId,
    this.engine = TerminalEngineKind.sandboxedShell,
    required this.candidates,
    this.selectedCandidateIndex = 0,
    this.isPopupOpen = false,
    this.canTogglePopup = false,
    this.onTogglePopup,
    this.onApplyCandidate,
    this.onCycleHistory,
    this.onNudgeCaret,
    this.onInsertNewline,
    this.onDedent,
    this.onInsertSymbol,
    this.onSendCtrlZ,
    this.onSendCtrlC,
  });

  bool get _isPython => engine == TerminalEngineKind.montyRepl;

  Color _suggestionColor(int index, int safeSelected) => index == safeSelected
      ? (_isPython
          ? TerminalConstants.ipythonInPrompt
          : TerminalConstants.shellPrompt)
      : TerminalConstants.textSecondary;

  static String _chipLabel(TerminalCompletionCandidate candidate) =>
      candidate.displayLabel.isNotEmpty
          ? candidate.displayLabel
          : candidate.insertText;

  static Widget _buildGroupDivider() => Container(
        width: 1,
        height: 16,
        margin: const EdgeInsets.symmetric(horizontal: 5),
        color: TerminalConstants.textMuted.withValues(alpha: 0.22),
      );

  @override
  Widget build(BuildContext context) {
    final int safeSelected = candidates.isEmpty
        ? 0
        : selectedCandidateIndex.clamp(0, candidates.length - 1);
    final TerminalCompletionCandidate? activeCandidate =
        candidates.isEmpty ? null : candidates[safeSelected];
    final List<TerminalSymbolKey> symbolKeys =
        TerminalSymbolKey.keysForEngine(engine);
    final Color accentColor = _isPython
        ? TerminalConstants.ipythonInPrompt
        : TerminalConstants.shellPrompt;

    return Container(
      height: TerminalConstants.toolbarHeight,
      color: TerminalConstants.cellBackground,
      child: SingleChildScrollView(
        key: Key('terminal_autocomplete_strip_$sessionId'),
        scrollDirection: Axis.horizontal,
        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 5),
        child: Row(
          children: <Widget>[
            _TerminalKeyCap(
              key: Key('terminal_tab_key_$sessionId'),
              tooltip: activeCandidate == null
                  ? 'No completions'
                  : 'Complete with "${activeCandidate.insertText}" (Tab)',
              icon: Icons.keyboard_tab_rounded,
              svgGlyph: OnboardingSvgGlyph.queueNext,
              label: 'Tab',
              onPressed: activeCandidate == null
                  ? null
                  : () => onApplyCandidate?.call(activeCandidate),
            ),
            if (onTogglePopup != null &&
                (canTogglePopup || candidates.isNotEmpty))
              _TerminalKeyCap(
                key: TerminalConstants.completionPopupToggleKey(sessionId),
                tooltip: isPopupOpen
                    ? TerminalConstants.completionHintsHideTooltip
                    : TerminalConstants.completionHintsShowTooltip,
                icon: Icons.auto_awesome_outlined,
                svgGlyph: OnboardingSvgGlyph.reasoningSpark,
                label: TerminalConstants.completionHintsToggleLabel,
                color:
                    isPopupOpen ? accentColor : TerminalConstants.textSecondary,
                emphasized: isPopupOpen,
                onPressed: onTogglePopup,
              ),
            _TerminalKeyCap(
              key: Key('terminal_history_prev_$sessionId'),
              tooltip: 'Previous command (↑)',
              icon: Icons.keyboard_arrow_up_rounded,
              svgGlyph: OnboardingSvgGlyph.chevronUp,
              onPressed: () => onCycleHistory?.call(-1),
            ),
            _TerminalKeyCap(
              key: Key('terminal_history_next_$sessionId'),
              tooltip: 'Next command (↓)',
              icon: Icons.keyboard_arrow_down_rounded,
              svgGlyph: OnboardingSvgGlyph.chevronDown,
              onPressed: () => onCycleHistory?.call(1),
            ),
            if (onNudgeCaret != null) ...<Widget>[
              _TerminalKeyCap(
                key: TerminalConstants.caretLeftKey(sessionId),
                tooltip: TerminalConstants.caretLeftTooltip,
                icon: Icons.keyboard_arrow_left_rounded,
                svgGlyph: OnboardingSvgGlyph.chevronLeft,
                onPressed: () => onNudgeCaret!(-1),
              ),
              _TerminalKeyCap(
                key: TerminalConstants.caretRightKey(sessionId),
                tooltip: TerminalConstants.caretRightTooltip,
                icon: Icons.keyboard_arrow_right_rounded,
                svgGlyph: OnboardingSvgGlyph.chevronRight,
                onPressed: () => onNudgeCaret!(1),
              ),
            ],
            if (onInsertNewline != null)
              _TerminalKeyCap(
                key: TerminalConstants.newlineKey(sessionId),
                tooltip: TerminalConstants.newlineKeyTooltip,
                label: TerminalConstants.newlineKeyLabel,
                color: TerminalConstants.textPrimary,
                onPressed: onInsertNewline,
              ),
            if (onDedent != null && _isPython)
              _TerminalKeyCap(
                key: TerminalConstants.dedentKey(sessionId),
                tooltip: TerminalConstants.dedentKeyTooltip,
                label: TerminalConstants.dedentKeyLabel,
                color: TerminalConstants.textPrimary,
                onPressed: onDedent,
              ),
            if (onSendCtrlC != null)
              _TerminalKeyCap(
                key: Key('terminal_ctrl_c_$sessionId'),
                tooltip: 'Cancel input / interrupt (Ctrl+C)',
                label: '^C',
                onPressed: onSendCtrlC,
              ),
            if (onSendCtrlZ != null)
              _TerminalKeyCap(
                key: Key('terminal_ctrl_z_$sessionId'),
                tooltip: 'Suspend foreground job (Ctrl+Z)',
                label: '^Z',
                onPressed: onSendCtrlZ,
              ),
            if (onInsertSymbol != null) ...<Widget>[
              _buildGroupDivider(),
              for (final TerminalSymbolKey symbol in symbolKeys)
                _TerminalKeyCap(
                  key: TerminalConstants.symbolKey(sessionId, symbol.id),
                  tooltip: symbol.tooltip,
                  label: symbol.label,
                  color: symbol.isPair
                      ? TerminalConstants.textPrimary
                      : TerminalConstants.textSecondary,
                  onPressed: () => onInsertSymbol!(symbol),
                ),
            ],
            if (candidates.isNotEmpty && !isPopupOpen) ...<Widget>[
              _buildGroupDivider(),
              for (int i = 0; i < candidates.length; i++)
                _TerminalKeyCap(
                  tooltip: i == safeSelected
                      ? (candidates[i].detail.isNotEmpty
                          ? '${candidates[i].detail} (Tab)'
                          : 'Tab completes this')
                      : (candidates[i].detail.isNotEmpty
                          ? candidates[i].detail
                          : 'Insert'),
                  label: _chipLabel(candidates[i]),
                  color: _suggestionColor(i, safeSelected),
                  emphasized: i == safeSelected,
                  onPressed: () => onApplyCandidate?.call(candidates[i]),
                ),
            ],
          ],
        ),
      ),
    );
  }
}

/// Compact inline `Ctrl+R` reverse history search strip (`i-search:`).
class TerminalReverseSearchBar extends StatelessWidget {
  final String sessionId;
  final TextEditingController controller;
  final String? previewMatch;
  final ValueChanged<String> onQueryChanged;
  final VoidCallback onAccept;
  final VoidCallback onCancel;

  const TerminalReverseSearchBar({
    super.key,
    required this.sessionId,
    required this.controller,
    required this.previewMatch,
    required this.onQueryChanged,
    required this.onAccept,
    required this.onCancel,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      key: Key('terminal_reverse_search_bar_$sessionId'),
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
      color: TerminalConstants.reverseSearchSurface,
      child: Row(
        children: <Widget>[
          const Text(
            'i-search:',
            style: TextStyle(
              color: TerminalConstants.ipythonInPrompt,
              fontSize: 11,
              fontWeight: FontWeight.w700,
            ),
          ),
          const SizedBox(width: 6),
          Expanded(
            flex: 2,
            child: TextField(
              key: Key('terminal_reverse_search_input_$sessionId'),
              controller: controller,
              autofocus: true,
              style: const TextStyle(
                color: TerminalConstants.textPrimary,
                fontSize: 11.5,
              ),
              decoration: const InputDecoration(
                isDense: true,
                border: InputBorder.none,
                contentPadding: EdgeInsets.symmetric(vertical: 4),
                hintText: 'history…',
                hintStyle: TextStyle(
                  color: TerminalConstants.textMuted,
                  fontSize: 11,
                ),
              ),
              onChanged: onQueryChanged,
              onSubmitted: (_) => onAccept(),
            ),
          ),
          const SizedBox(width: 6),
          Expanded(
            flex: 2,
            child: Text(
              previewMatch ?? 'no match',
              key: Key('terminal_reverse_search_match_$sessionId'),
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                color: previewMatch != null
                    ? TerminalConstants.textPrimary
                    : TerminalConstants.textMuted,
                fontSize: 11.5,
              ),
            ),
          ),
          IconButton(
            key: Key('terminal_reverse_search_accept_$sessionId'),
            icon: const Icon(Icons.keyboard_return_rounded, size: 14),
            visualDensity: VisualDensity.compact,
            constraints: const BoxConstraints(minWidth: 26, minHeight: 26),
            padding: const EdgeInsets.all(2),
            onPressed: previewMatch != null ? onAccept : null,
          ),
          IconButton(
            key: Key('terminal_reverse_search_close_$sessionId'),
            icon: const Icon(Icons.close_rounded, size: 14),
            visualDensity: VisualDensity.compact,
            constraints: const BoxConstraints(minWidth: 26, minHeight: 26),
            padding: const EdgeInsets.all(2),
            onPressed: onCancel,
          ),
        ],
      ),
    );
  }
}

/// A compact key-cap button (26px tall) used by [TerminalAutocompleteStrip].
class _TerminalKeyCap extends StatelessWidget {
  final String tooltip;
  final IconData? icon;
  final OnboardingSvgGlyph? svgGlyph;
  final String? label;
  final Color color;
  final bool emphasized;
  final VoidCallback? onPressed;

  const _TerminalKeyCap({
    super.key,
    required this.tooltip,
    this.icon,
    this.svgGlyph,
    this.label,
    this.color = TerminalConstants.textSecondary,
    this.emphasized = false,
    this.onPressed,
  });

  @override
  Widget build(BuildContext context) {
    final Color iconColor =
        emphasized ? color : TerminalConstants.textSecondary;
    return Padding(
      padding: const EdgeInsets.only(right: 4),
      child: Tooltip(
        message: tooltip,
        waitDuration: const Duration(milliseconds: 600),
        child: Material(
          color: emphasized
              ? color.withValues(alpha: 0.16)
              : TerminalConstants.keyCapSurface,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(5),
            side: BorderSide.none,
          ),
          child: InkWell(
            borderRadius: BorderRadius.circular(5),
            onTap: onPressed,
            child: Container(
              height: TerminalConstants.toolbarKeyCapHeight,
              constraints: const BoxConstraints(
                minWidth: TerminalConstants.toolbarKeyCapMinWidth,
              ),
              padding: const EdgeInsets.symmetric(horizontal: 7),
              alignment: Alignment.center,
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  if (svgGlyph != null)
                    OnboardingSvgIcon(
                      glyph: svgGlyph!,
                      fallbackIcon: icon,
                      size: 14,
                      color: iconColor,
                      isHighlighted: emphasized,
                    )
                  else if (icon != null)
                    Icon(icon, size: 14, color: iconColor),
                  if ((svgGlyph != null || icon != null) && label != null)
                    const SizedBox(width: 4),
                  if (label != null)
                    Text(
                      label!,
                      style: TextStyle(
                        color: (svgGlyph != null || icon != null)
                            ? (emphasized
                                ? color
                                : TerminalConstants.textPrimary)
                            : color,
                        fontFamily: ThemeConstants.monospaceFontFamily,
                        fontFamilyFallback:
                            ThemeConstants.monospaceFontFallback,
                        fontSize: 11.5,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

/// Responsive search bar shared across command-block scrollback and live `VT100` viewport search.
class TerminalSearchBar extends StatelessWidget {
  final String sessionId;
  final String query;
  final int matchCount;
  final int totalCount;
  final bool autofocus;
  final ValueChanged<String> onQueryChanged;
  final VoidCallback onClose;

  const TerminalSearchBar({
    super.key,
    required this.sessionId,
    required this.query,
    required this.matchCount,
    required this.totalCount,
    required this.autofocus,
    required this.onQueryChanged,
    required this.onClose,
  });

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isUltraCompact = constraints.maxWidth <
            TerminalConstants.ultraCompactSearchBreakpoint;
        return UiSearchBar(
          searchFieldKey: Key('terminal_search_field_$sessionId'),
          clearButtonKey: Key('terminal_search_clear_button_$sessionId'),
          hintText: isUltraCompact
              ? TerminalConstants.ultraCompactSearchPlaceholder
              : StringConstants.searchTerminalScrollbackPlaceholder,
          query: query,
          onQueryChanged: onQueryChanged,
          matchCount: matchCount,
          totalCount: totalCount,
          dense: true,
          autofocus: autofocus,
          onClose: onClose,
        );
      },
    );
  }
}
