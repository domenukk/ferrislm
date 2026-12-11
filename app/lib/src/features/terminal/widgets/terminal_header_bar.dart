import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';

import '../../../core/constants/terminal_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import 'terminal_command_block_card.dart';

/// Single-row header bar for the terminal & IPython console pane.
///
/// Layout (left → right): status dot + cwd breadcrumb (ellipsized), session
/// tabs + new-session button, engine selector, agent-sharing toggle, then
/// icon-only actions (Search, Fold/Unfold all, Attach last 20 lines, Clear).
/// On narrow widths (< [narrowBreakpoint]) secondary actions collapse into a
/// `⋯` overflow menu so the header never wraps or scrolls horizontally.
class TerminalHeaderBar extends StatelessWidget {
  /// Below this width secondary actions move into the overflow menu.
  static const double narrowBreakpoint = 600.0;

  /// At or above this width the breadcrumb and engine show full labels.
  static const double wideBreakpoint = 860.0;

  final String sessionId;
  final String cwd;
  final List<String> sessionTabs;
  final TerminalEngineKind activeEngine;
  final bool sharedWithAgent;
  final bool? allBlocksFoldedOverride;
  final bool hasEntries;
  final bool? iosAppStoreRestricted;
  final bool searchVisible;
  final bool liveVt100Active;
  final TerminalPythonVenvState pythonVenvState;
  final VoidCallback? onCreatePythonVenv;
  final VoidCallback? onNewSession;
  final ValueChanged<TerminalEngineKind>? onEngineChanged;
  final ValueChanged<bool>? onShareWithAgentChanged;
  final ValueChanged<bool>? onToggleLiveVt100;
  final VoidCallback? onToggleFoldAll;
  final VoidCallback? onClear;
  final void Function(int count)? onAttachLines;
  final VoidCallback? onToggleSearch;

  const TerminalHeaderBar({
    super.key,
    required this.sessionId,
    required this.cwd,
    this.sessionTabs = const <String>[],
    required this.activeEngine,
    required this.sharedWithAgent,
    this.allBlocksFoldedOverride,
    this.hasEntries = false,
    this.iosAppStoreRestricted,
    this.searchVisible = false,
    this.liveVt100Active = false,
    this.pythonVenvState = TerminalPythonVenvState.hidden,
    this.onCreatePythonVenv,
    this.onNewSession,
    this.onEngineChanged,
    this.onShareWithAgentChanged,
    this.onToggleLiveVt100,
    this.onToggleFoldAll,
    this.onClear,
    this.onAttachLines,
    this.onToggleSearch,
  });

  static String _formatCompactCwd(String path) {
    if (path.length <= 16) return path;
    final List<String> segments = path
        .split('/')
        .where((String s) => s.isNotEmpty)
        .toList(growable: false);
    if (segments.isEmpty) return '...';
    final String last = segments.last;
    if (segments.length >= 2) {
      final String candidate = '.../${segments[segments.length - 2]}/$last';
      if (candidate.length <= 20) return candidate;
    }
    if (last.length <= 14) return '.../$last';
    return '...${path.substring(path.length - 13)}';
  }

  bool get _isFolded => allBlocksFoldedOverride ?? false;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Container(
      color: TerminalConstants.headerSurface,
      child: LayoutBuilder(
        builder: (BuildContext context, BoxConstraints constraints) {
          final double width = constraints.maxWidth.isFinite
              ? constraints.maxWidth
              : MediaQuery.sizeOf(context).width;
          final bool isCompact =
              width < TerminalConstants.compactHeaderBreakpoint;
          final bool isNarrow = width < narrowBreakpoint;
          final bool isWide = width >= wideBreakpoint;
          final double gap = isCompact ? 2.0 : 4.0;
          final bool showInlineVenv =
              pythonVenvState != TerminalPythonVenvState.hidden &&
                  (pythonVenvState == TerminalPythonVenvState.active ||
                      onCreatePythonVenv != null) &&
                  width >= TerminalConstants.ultraNarrowVenvOverflowBreakpoint;
          return Padding(
            padding: EdgeInsets.fromLTRB(isCompact ? 8.0 : 10.0, 3.0, 4.0, 3.0),
            child: SizedBox(
              height: TerminalConstants.headerHeight,
              child: Row(
                children: <Widget>[
                  Expanded(
                    child: Row(
                      children: <Widget>[
                        Flexible(child: _buildBreadcrumb(theme, isWide)),
                        if (!isNarrow) ...<Widget>[
                          const SizedBox(width: 6),
                          if (sessionTabs.isNotEmpty)
                            Flexible(
                              child: SingleChildScrollView(
                                key: Key(
                                  'terminal_session_tabs_scroll_$sessionId',
                                ),
                                scrollDirection: Axis.horizontal,
                                child: Row(
                                  mainAxisSize: MainAxisSize.min,
                                  children: _buildSessionTabs(),
                                ),
                              ),
                            ),
                          _buildNewSessionButton(isCompact: isCompact),
                        ],
                      ],
                    ),
                  ),
                  if (showInlineVenv) ...<Widget>[
                    SizedBox(width: gap),
                    _buildPythonVenvChip(isNarrow: isNarrow),
                  ],
                  SizedBox(width: gap),
                  _buildEngineSelector(context, isWide, isCompact: isCompact),
                  SizedBox(width: gap),
                  _buildAgentSharingToggle(isCompact: isCompact),
                  if (!isCompact) const SizedBox(width: 2),
                  if (!isNarrow &&
                      onToggleLiveVt100 != null &&
                      activeEngine == TerminalEngineKind.ptyHost)
                    _HeaderIconButton(
                      key: Key('terminal_vt100_toggle_$sessionId'),
                      icon: Icons.grid_view_rounded,
                      svgGlyph: OnboardingSvgGlyph.gridGallery,
                      tooltip: liveVt100Active
                          ? 'Switch to Command Blocks'
                          : 'Live TUI Screen (VT100)',
                      active: liveVt100Active,
                      compact: isCompact,
                      onPressed: () => onToggleLiveVt100!(!liveVt100Active),
                    ),
                  _HeaderIconButton(
                    key: Key('terminal_search_toggle_$sessionId'),
                    icon: Icons.search_rounded,
                    svgGlyph: OnboardingSvgGlyph.searchLens,
                    tooltip: searchVisible
                        ? 'Close search (Esc)'
                        : 'Search output (Ctrl+F)',
                    active: searchVisible,
                    compact: isCompact,
                    onPressed: onToggleSearch,
                  ),
                  if (hasEntries && !isNarrow) ...<Widget>[
                    _HeaderIconButton(
                      key: Key('terminal_toggle_fold_all_$sessionId'),
                      icon: _isFolded
                          ? Icons.unfold_more_rounded
                          : Icons.unfold_less_rounded,
                      svgGlyph: _isFolded
                          ? OnboardingSvgGlyph.chevronDown
                          : OnboardingSvgGlyph.chevronUp,
                      tooltip:
                          _isFolded ? 'Unfold all output' : 'Fold all output',
                      compact: isCompact,
                      onPressed: onToggleFoldAll,
                    ),
                    _HeaderIconButton(
                      key: Key('attach_terminal_output_$sessionId'),
                      icon: Icons.attach_file_rounded,
                      svgGlyph: OnboardingSvgGlyph.paperclip,
                      tooltip: 'Attach last 20 lines to chat',
                      compact: isCompact,
                      onPressed: () => onAttachLines?.call(20),
                    ),
                  ],
                  if (hasEntries)
                    _HeaderIconButton(
                      key: Key('terminal_clear_button_$sessionId'),
                      icon: Icons.delete_sweep_outlined,
                      svgGlyph: OnboardingSvgGlyph.clearSweep,
                      tooltip: 'Clear console (Ctrl+L)',
                      compact: isCompact,
                      onPressed: onClear,
                    ),
                  if (isNarrow) _buildOverflowMenu(isCompact: isCompact),
                ],
              ),
            ),
          );
        },
      ),
    );
  }

  Widget _buildBreadcrumb(ThemeData theme, bool isWide) {
    return Tooltip(
      message: cwd,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          const OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.localFolder,
            size: 13.0,
            color: TerminalConstants.textSecondary,
          ),
          const SizedBox(width: 5),
          Flexible(
            child: Text(
              isWide ? cwd : _formatCompactCwd(cwd),
              key: Key('terminal_cwd_breadcrumb_$sessionId'),
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.labelMedium?.copyWith(
                color: TerminalConstants.textPrimary,
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontWeight: FontWeight.w700,
              ),
            ),
          ),
        ],
      ),
    );
  }

  List<Widget> _buildSessionTabs() {
    return <Widget>[
      for (final String tab in sessionTabs) ...<Widget>[
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
          decoration: BoxDecoration(
            color: TerminalConstants.elevatedSurface,
            borderRadius: BorderRadius.circular(4),
          ),
          child: Text(
            tab,
            style: const TextStyle(
              color: TerminalConstants.textSecondary,
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: 11,
            ),
          ),
        ),
        const SizedBox(width: 4),
      ],
    ];
  }

  static OnboardingSvgGlyph _glyphForEngine(TerminalEngineKind eng) =>
      switch (eng) {
        TerminalEngineKind.sandboxedShell => OnboardingSvgGlyph.shield,
        TerminalEngineKind.flmBox => OnboardingSvgGlyph.tierMedium,
        TerminalEngineKind.montyRepl => OnboardingSvgGlyph.modelsCube,
        TerminalEngineKind.ptyHost => OnboardingSvgGlyph.gpuSilicon,
        TerminalEngineKind.termuxBridge => OnboardingSvgGlyph.remoteServer,
      };

  Widget _buildNewSessionButton({required bool isCompact}) {
    return _HeaderIconButton(
      key: Key('terminal_new_session_button_$sessionId'),
      icon: Icons.add_rounded,
      svgGlyph: OnboardingSvgGlyph.plus,
      tooltip: 'New terminal session',
      compact: isCompact,
      onPressed: onNewSession,
    );
  }

  List<TerminalEngineKind> _visibleEngines(BuildContext context) {
    final bool isRestrictedIos = iosAppStoreRestricted ??
        (Theme.of(context).platform == TargetPlatform.iOS &&
            !const bool.fromEnvironment('IOS_RESTRICTED_FEATURES'));
    return (kIsWeb || isRestrictedIos)
        ? const <TerminalEngineKind>[
            TerminalEngineKind.flmBox,
            TerminalEngineKind.montyRepl,
          ]
        : TerminalEngineKind.values;
  }

  Widget _buildEngineSelector(
    BuildContext context,
    bool isWide, {
    required bool isCompact,
  }) {
    final TerminalEngineKind defaultEngine =
        kIsWeb ? TerminalEngineKind.flmBox : TerminalEngineKind.sandboxedShell;
    final bool isDefaultEngine = activeEngine == defaultEngine;
    final bool isPython = activeEngine == TerminalEngineKind.montyRepl;
    final Color engineAccent = isPython
        ? TerminalConstants.ipythonInPrompt
        : TerminalConstants.shellPrompt;

    return PopupMenuButton<TerminalEngineKind>(
      key: Key('terminal_engine_selector_$sessionId'),
      initialValue: activeEngine,
      tooltip: 'Switch engine',
      color: TerminalConstants.headerSurface,
      onSelected: (TerminalEngineKind nextEngine) {
        onEngineChanged?.call(nextEngine);
      },
      itemBuilder: (BuildContext context) => _visibleEngines(context)
          .map(
            (TerminalEngineKind eng) => PopupMenuItem<TerminalEngineKind>(
              key: Key('terminal_engine_option_${eng.id}'),
              value: eng,
              height: 38,
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  OnboardingSvgIcon(
                    glyph: _glyphForEngine(eng),
                    fallbackIcon: eng.icon,
                    size: 16,
                    color: eng == activeEngine
                        ? engineAccent
                        : TerminalConstants.textSecondary,
                    isHighlighted: eng == activeEngine,
                  ),
                  const SizedBox(width: 8),
                  Flexible(
                    child: Text(
                      eng.label,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        color: TerminalConstants.textPrimary,
                        fontSize: 12.5,
                        fontWeight: eng == activeEngine
                            ? FontWeight.w700
                            : FontWeight.w400,
                      ),
                    ),
                  ),
                  if (eng == activeEngine) ...<Widget>[
                    const SizedBox(width: 8),
                    const Icon(
                      Icons.check_rounded,
                      size: 14,
                      color: TerminalConstants.textSecondary,
                    ),
                  ],
                ],
              ),
            ),
          )
          .toList(growable: false),
      child: Container(
        height: isCompact
            ? TerminalConstants.headerEngineCompactHeight
            : TerminalConstants.headerEngineHeight,
        padding: EdgeInsets.only(
          left: isCompact ? 5.5 : 7.0,
          right: isCompact ? 2.0 : 3.0,
        ),
        decoration: BoxDecoration(
          color: isDefaultEngine
              ? TerminalConstants.elevatedSurface
              : engineAccent.withValues(alpha: 0.14),
          borderRadius: BorderRadius.circular(6),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            OnboardingSvgIcon(
              glyph: _glyphForEngine(activeEngine),
              fallbackIcon: activeEngine.icon,
              size: isCompact ? 12.0 : 13.0,
              color: isDefaultEngine
                  ? TerminalConstants.textSecondary
                  : engineAccent,
              isHighlighted: !isDefaultEngine,
            ),
            SizedBox(width: isCompact ? 3.5 : 5.0),
            Text(
              isWide ? activeEngine.label : activeEngine.compactLabel,
              style: TextStyle(
                color: TerminalConstants.textPrimary,
                fontWeight: FontWeight.w600,
                fontSize: isCompact ? 11.0 : 11.5,
              ),
            ),
            const SizedBox(width: 2),
            OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.chevronDown,
              fallbackIcon: Icons.arrow_drop_down_rounded,
              size: 12.0,
              color: isDefaultEngine
                  ? TerminalConstants.textSecondary
                  : engineAccent,
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildAgentSharingToggle({required bool isCompact}) {
    final String tooltip = sharedWithAgent
        ? 'Agent can see this console (tap to make private)'
        : 'Console is private to you (tap to share with agent)';
    final IconData icon = sharedWithAgent
        ? Icons.visibility_outlined
        : Icons.visibility_off_outlined;
    final OnboardingSvgGlyph glyph = sharedWithAgent
        ? OnboardingSvgGlyph.visionEye
        : OnboardingSvgGlyph.eyeOff;
    return _HeaderIconButton(
      key: Key('terminal_share_with_agent_$sessionId'),
      icon: icon,
      svgGlyph: glyph,
      tooltip: tooltip,
      active: sharedWithAgent,
      activeColor: TerminalConstants.agentAccent,
      compact: isCompact,
      onPressed: () => onShareWithAgentChanged?.call(!sharedWithAgent),
    );
  }

  Widget _buildPythonVenvChip({required bool isNarrow}) {
    final bool isActive = pythonVenvState == TerminalPythonVenvState.active;
    final String tooltip = isActive
        ? TerminalConstants.activePythonVenvTooltip
        : TerminalConstants.createPythonVenvTooltip;
    final Color fgColor = isActive
        ? TerminalConstants.venvActiveAccent
        : TerminalConstants.textSecondary;
    final Color bgColor = isActive
        ? TerminalConstants.venvActiveAccent.withValues(alpha: 0.14)
        : TerminalConstants.elevatedSurface;

    final Widget content = Container(
      height: 24,
      padding: EdgeInsets.symmetric(horizontal: isNarrow ? 5.0 : 6.5),
      decoration: BoxDecoration(
        color: bgColor,
        borderRadius: BorderRadius.circular(6),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          if (!isNarrow) ...<Widget>[
            OnboardingSvgIcon(
              glyph: isActive
                  ? OnboardingSvgGlyph.readyCheck
                  : OnboardingSvgGlyph.plus,
              fallbackIcon: isActive ? Icons.check_rounded : Icons.add_rounded,
              size: 11.5,
              color: fgColor,
              isHighlighted: isActive,
            ),
            const SizedBox(width: 3.5),
          ],
          Text(
            TerminalConstants.venvBadgeLabel,
            style: TextStyle(
              color: isActive
                  ? TerminalConstants.venvActiveAccent
                  : TerminalConstants.textSecondary,
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: 10.5,
              fontWeight: isActive ? FontWeight.w700 : FontWeight.w600,
            ),
          ),
        ],
      ),
    );

    return Tooltip(
      message: tooltip,
      child: Material(
        key: TerminalConstants.venvActionKey(sessionId),
        color: Colors.transparent,
        borderRadius: BorderRadius.circular(6),
        child: isActive
            ? content
            : InkWell(
                borderRadius: BorderRadius.circular(6),
                onTap: onCreatePythonVenv,
                child: content,
              ),
      ),
    );
  }

  Widget _buildOverflowMenu({required bool isCompact}) {
    final double extent = isCompact
        ? TerminalConstants.headerButtonCompactExtent
        : TerminalConstants.headerButtonExtent;
    return PopupMenuButton<String>(
      key: Key('terminal_header_overflow_$sessionId'),
      tooltip: 'More actions',
      padding: EdgeInsets.zero,
      color: TerminalConstants.headerSurface,
      constraints: const BoxConstraints(minWidth: 200),
      child: SizedBox(
        width: extent,
        height: extent,
        child: const Center(
          child: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.moreVertical,
            fallbackIcon: Icons.more_vert_rounded,
            size: TerminalConstants.headerIconSize,
            color: TerminalConstants.textSecondary,
          ),
        ),
      ),
      onSelected: (String action) {
        switch (action) {
          case 'new':
            onNewSession?.call();
          case 'venv':
            onCreatePythonVenv?.call();
          case 'vt100':
            onToggleLiveVt100?.call(!liveVt100Active);
          case 'fold':
            onToggleFoldAll?.call();
          case 'attach':
            onAttachLines?.call(20);
        }
      },
      itemBuilder: (BuildContext context) => <PopupMenuEntry<String>>[
        _menuItem(
          key: Key('terminal_new_session_button_$sessionId'),
          value: 'new',
          icon: Icons.add_rounded,
          label: 'New session',
          enabled: onNewSession != null,
        ),
        if (pythonVenvState == TerminalPythonVenvState.absent &&
            onCreatePythonVenv != null)
          _menuItem(
            key: Key('terminal_venv_overflow_$sessionId'),
            value: 'venv',
            icon: Icons.data_object_rounded,
            label: TerminalConstants.createPythonVenvTooltip,
          ),
        if (onToggleLiveVt100 != null &&
            activeEngine == TerminalEngineKind.ptyHost)
          _menuItem(
            key: Key('terminal_vt100_toggle_$sessionId'),
            value: 'vt100',
            icon: Icons.grid_view_rounded,
            label: liveVt100Active
                ? 'Switch to Command Blocks'
                : 'Live TUI Screen (VT100)',
          ),
        if (hasEntries) ...<PopupMenuEntry<String>>[
          _menuItem(
            key: Key('terminal_toggle_fold_all_$sessionId'),
            value: 'fold',
            icon: _isFolded
                ? Icons.unfold_more_rounded
                : Icons.unfold_less_rounded,
            label: _isFolded ? 'Unfold all output' : 'Fold all output',
          ),
          _menuItem(
            key: Key('attach_terminal_output_$sessionId'),
            value: 'attach',
            icon: Icons.attach_file_rounded,
            label: 'Attach last 20 lines',
          ),
        ],
      ],
    );
  }

  static PopupMenuItem<String> _menuItem({
    required Key key,
    required String value,
    required IconData icon,
    required String label,
    bool enabled = true,
  }) {
    return PopupMenuItem<String>(
      key: key,
      value: value,
      enabled: enabled,
      height: 38,
      child: Row(
        children: <Widget>[
          Icon(icon, size: 16, color: TerminalConstants.textSecondary),
          const SizedBox(width: 10),
          Flexible(
            child: Text(
              label,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: const TextStyle(
                color: TerminalConstants.textPrimary,
                fontSize: 12.5,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

/// Compact monochrome-at-rest SVG icon button used throughout the terminal header.
class _HeaderIconButton extends StatelessWidget {
  final IconData icon;
  final OnboardingSvgGlyph svgGlyph;
  final String tooltip;
  final VoidCallback? onPressed;
  final bool active;
  final bool compact;
  final Color activeColor;

  const _HeaderIconButton({
    super.key,
    required this.icon,
    required this.svgGlyph,
    required this.tooltip,
    this.onPressed,
    this.active = false,
    this.compact = false,
    this.activeColor = TerminalConstants.shellPrompt,
  });

  @override
  Widget build(BuildContext context) {
    final double extent = compact
        ? TerminalConstants.headerButtonCompactExtent
        : TerminalConstants.headerButtonExtent;
    final double pad = compact
        ? TerminalConstants.headerButtonCompactPadding
        : TerminalConstants.headerButtonPadding;
    return IconButton(
      icon: OnboardingSvgIcon(
        glyph: svgGlyph,
        fallbackIcon: icon,
        size: TerminalConstants.headerIconSize,
        color: active ? activeColor : TerminalConstants.textSecondary,
        isHighlighted: active,
      ),
      tooltip: tooltip,
      isSelected: active,
      style: IconButton.styleFrom(
        backgroundColor: active ? activeColor.withValues(alpha: 0.12) : null,
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
      ),
      padding: EdgeInsets.all(pad),
      constraints: BoxConstraints(minWidth: extent, minHeight: extent),
      visualDensity: VisualDensity.compact,
      onPressed: onPressed,
    );
  }
}

/// Slim horizontal bar listing agent file mutations / script executions from
/// terminal blocks; tapping a chip unfolds the entry and scrolls to it.
class TerminalRunArtifactsBar extends StatelessWidget {
  final String sessionId;
  final List<TerminalCommandBlock> artifactBlocks;
  final ValueChanged<TerminalCommandBlock>? onArtifactTap;

  const TerminalRunArtifactsBar({
    super.key,
    required this.sessionId,
    required this.artifactBlocks,
    this.onArtifactTap,
  });

  @override
  Widget build(BuildContext context) {
    if (artifactBlocks.isEmpty) {
      return const SizedBox.shrink();
    }

    return Container(
      key: Key('terminal_run_artifacts_bar_$sessionId'),
      height: 32,
      decoration: const BoxDecoration(
        color: TerminalConstants.cellBackground,
        border: Border(
          bottom: BorderSide(color: TerminalConstants.borderSubtle),
        ),
      ),
      child: SingleChildScrollView(
        scrollDirection: Axis.horizontal,
        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
        child: Row(
          children: <Widget>[
            const Tooltip(
              message: 'Agent runs & file changes in this session',
              child: Icon(
                Icons.history_rounded,
                size: 14,
                color: TerminalConstants.textMuted,
              ),
            ),
            const SizedBox(width: 6),
            for (final TerminalCommandBlock b in artifactBlocks)
              Padding(
                padding: const EdgeInsets.only(right: 4),
                child: Material(
                  color: TerminalConstants.headerSurface,
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(5),
                  ),
                  child: InkWell(
                    key: Key('terminal_artifact_chip_${b.id}'),
                    borderRadius: BorderRadius.circular(5),
                    onTap: () => onArtifactTap?.call(b),
                    child: Container(
                      height: 24,
                      constraints: const BoxConstraints(maxWidth: 260),
                      padding: const EdgeInsets.symmetric(horizontal: 7),
                      child: Row(
                        mainAxisSize: MainAxisSize.min,
                        children: <Widget>[
                          Icon(
                            b.origin.icon,
                            size: 12,
                            color: b.status == TerminalBlockStatus.failed
                                ? TerminalConstants.stderrRed
                                : TerminalConstants.agentAccent,
                          ),
                          const SizedBox(width: 5),
                          Flexible(
                            child: Text(
                              b.command.split('\n').first,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: const TextStyle(
                                color: TerminalConstants.textPrimary,
                                fontFamily: ThemeConstants.monospaceFontFamily,
                                fontFamilyFallback:
                                    ThemeConstants.monospaceFontFallback,
                                fontSize: 11,
                                letterSpacing:
                                    ThemeConstants.inlineCodeLetterSpacing,
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }
}
