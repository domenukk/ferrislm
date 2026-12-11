import 'package:flutter/material.dart';

import '../../../core/constants/reef_foundry_constants.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import '../providers/reef_tide_run.dart';
import 'reef_foundry_popovers.dart';
import 'reef_foundry_status_pills.dart';

/// Clean, self-explanatory Reef Foundry header bar:
/// - Left: Explicit segmented mode switch (`[ Sandbox ] | [ Tide Run ]`) +
///   honest tabular live rate / Tide Run week-score-budget telemetry.
/// - Center: `InlineStationInspector` inspecting `effectiveGame.tileAt(...)`
///   with live Tide Run queue & overflow countdown telemetry.
/// - Right: Explicit `Speed` (`Pause` / `1×` / `2×`), `Step`, `Blueprints`,
///   `Auto-Pilot`, `?` Strategy Guide, and focused station actions (`Rotate`,
///   `Upgrade`, `Erase`).
class ReefFoundryHeaderBar extends StatelessWidget {
  final FerrisGameThemePalette palette;
  final FerrisGameState game;
  final int pearlsPerMin;
  final int sparksPerMin;
  final TideRunState? tideRunState;
  final int cursorCol;
  final int cursorRow;
  final ReefSimSpeed simSpeed;
  final bool isTideEraseMode;
  final VoidCallback? onStepSimulation;
  final VoidCallback? onCycleSpeed;
  final VoidCallback? onRotateNode;
  final VoidCallback? onUpgradeNode;
  final VoidCallback? onEraseModeToggle;
  final VoidCallback? onToggleTideRun;
  final VoidCallback? onSelectSandboxMode;
  final VoidCallback? onOpenTideLauncher;
  final VoidCallback? onOpenBlueprints;
  final VoidCallback? onOpenAutoPilot;
  final VoidCallback? onOpenStrategyGuide;

  static const Color _unlinkedWarningColor =
      ReefFoundryConstants.unlinkedWarningColor;
  static const Color _terracottaAccentColor =
      ReefFoundryConstants.terracottaAccentColor;

  static const Key _upgradeNodeButtonKey =
      Key(ReefFoundryConstants.upgradeNodeButtonKey);
  static const Key _paletteEmptyKey = Key(ReefFoundryConstants.paletteEmptyKey);

  static const String _labelUpgrade = ReefFoundryConstants.labelUpgrade;
  static const String _labelErase = ReefFoundryConstants.labelErase;
  static const String _labelMax = ReefFoundryConstants.labelMax;

  const ReefFoundryHeaderBar({
    super.key,
    required this.palette,
    required this.game,
    required this.pearlsPerMin,
    this.sparksPerMin = 0,
    this.tideRunState,
    this.cursorCol = -1,
    this.cursorRow = -1,
    this.simSpeed = ReefSimSpeed.normal,
    this.isTideEraseMode = false,
    this.onStepSimulation,
    this.onCycleSpeed,
    this.onRotateNode,
    this.onUpgradeNode,
    this.onEraseModeToggle,
    this.onToggleTideRun,
    this.onSelectSandboxMode,
    this.onOpenTideLauncher,
    this.onOpenBlueprints,
    this.onOpenAutoPilot,
    this.onOpenStrategyGuide,
  });

  Widget _buildQuietBarDivider() => Container(
        width: 1.0,
        height: 12.0,
        margin: const EdgeInsets.symmetric(horizontal: 5.0),
        color: palette.subtleBorder.withValues(alpha: 0.65),
      );

  Widget _buildModeSwitch({required bool isTideRun}) {
    final Color activeBg = isTideRun
        ? ReefFoundryConstants.tealLineColor.withValues(alpha: 0.22)
        : _terracottaAccentColor.withValues(alpha: 0.22);
    final Color activeFg =
        isTideRun ? ReefFoundryConstants.tealLineColor : _terracottaAccentColor;

    Widget segment({
      required Key key,
      required String label,
      required bool selected,
      required VoidCallback? onTap,
    }) {
      return GestureDetector(
        key: key,
        behavior: HitTestBehavior.opaque,
        onTap: onTap,
        child: Container(
          constraints: const BoxConstraints(
            minWidth: ReefFoundryConstants.minTouchTargetExtent,
            minHeight: ReefFoundryConstants.minTouchTargetExtent,
          ),
          alignment: Alignment.center,
          padding: const EdgeInsets.symmetric(horizontal: 10.0),
          decoration: BoxDecoration(
            color: selected ? activeBg : Colors.transparent,
            borderRadius: BorderRadius.circular(999.0),
          ),
          child: Text(
            label,
            style: TextStyle(
              fontFamily: kFontFamilyRoboto,
              fontSize: 10.8,
              fontWeight: selected ? FontWeight.w800 : FontWeight.w600,
              color: selected ? activeFg : palette.secondaryText,
            ),
          ),
        ),
      );
    }

    return Container(
      padding: const EdgeInsets.all(2.0),
      decoration: BoxDecoration(
        color: palette.cardBg.withValues(alpha: 0.65),
        borderRadius: BorderRadius.circular(999.0),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          segment(
            key: const Key(ReefFoundryConstants.modeSandboxButtonKey),
            label: ReefFoundryConstants.labelSandbox,
            selected: !isTideRun,
            onTap: isTideRun ? (onSelectSandboxMode ?? onToggleTideRun) : null,
          ),
          segment(
            key: const Key(ReefFoundryConstants.modeTideRunButtonKey),
            label: ReefFoundryConstants.labelTideRun,
            selected: isTideRun,
            onTap: isTideRun
                ? onOpenTideLauncher
                : (onOpenTideLauncher ?? onToggleTideRun),
          ),
        ],
      ),
    );
  }

  Widget _buildSandboxRateReadout() {
    return Container(
      constraints: const BoxConstraints(
        minHeight: ReefFoundryConstants.minTouchTargetExtent,
      ),
      alignment: Alignment.center,
      padding: const EdgeInsets.symmetric(horizontal: 9.0, vertical: 6.0),
      decoration: BoxDecoration(
        color: palette.cardBg.withValues(alpha: 0.55),
        borderRadius: BorderRadius.circular(999.0),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Text(
            ReefFoundryConstants.incomePerMinute(pearlsPerMin),
            style: TextStyle(
              fontFamily: kFontFamilyRoboto,
              fontSize: 10.8,
              fontWeight: FontWeight.w700,
              color: palette.primaryText,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
          const SizedBox(width: 3.0),
          const FerrisSvgIcon.shell(size: 12.0),
        ],
      ),
    );
  }

  String _resolveUpgradeLabel(
    ReefTile? focusedStation,
    bool hasFocusedStation,
    TideRunState? tideRun,
  ) {
    if (tideRun != null) {
      final int cards = tideRun.ownedCards[DraftCardKind.upgrade] ?? 0;
      return cards > 0 ? '×$cards' : '';
    }
    if (hasFocusedStation &&
        focusedStation != null &&
        focusedStation.kind.isUpgradeableStation) {
      if (focusedStation.level >= FerrisGameConstants.maxStationLevel) {
        return _labelMax;
      }
      return ReefFoundryConstants.upgradeCost(
        FerrisGameConstants.manualUpgradeCostStep * focusedStation.level,
      );
    }
    return '';
  }

  FerrisSvgGlyph? _resolveUpgradeTrailingGlyph(
    ReefTile? focusedStation,
    bool hasFocusedStation,
    TideRunState? tideRun,
  ) {
    if (tideRun != null) return null;
    if (hasFocusedStation &&
        focusedStation != null &&
        focusedStation.kind.isUpgradeableStation &&
        focusedStation.level < FerrisGameConstants.maxStationLevel) {
      return FerrisSvgGlyph.shell;
    }
    return null;
  }

  List<Widget> _buildActionControls({
    required ReefTile? focusedStation,
    required bool hasFocusedStation,
    required bool isEraseMode,
    required bool isNarrow,
    required TideRunState? tideRun,
  }) {
    final bool isRotateActive = hasFocusedStation &&
        focusedStation != null &&
        focusedStation.kind.isBuildablePaletteItem;
    final bool isUpgradeActive = hasFocusedStation &&
        focusedStation != null &&
        focusedStation.kind.isUpgradeableStation;
    final Color rotateAccentColor = isRotateActive
        ? focusedStation.kind.accentColor
        : _terracottaAccentColor;
    final Color upgradeAccentColor = isUpgradeActive
        ? focusedStation.kind.accentColor
        : _terracottaAccentColor;
    final IconData speedIcon = switch (simSpeed) {
      ReefSimSpeed.paused => Icons.pause_rounded,
      ReefSimSpeed.normal => Icons.play_arrow_rounded,
      ReefSimSpeed.fast => Icons.fast_forward_rounded,
    };

    return <Widget>[
      if (onCycleSpeed != null) ...<Widget>[
        CircularControlBadge(
          buttonKey: const Key(ReefFoundryConstants.speedToggleButtonKey),
          icon: speedIcon,
          label: simSpeed.label,
          tooltip: simSpeed.tooltip,
          accentColor: ReefFoundryConstants.tealLineColor,
          isActive: simSpeed != ReefSimSpeed.normal,
          palette: palette,
          onTap: onCycleSpeed,
        ),
        const SizedBox(width: 4.0),
      ],
      CircularControlBadge(
        buttonKey: FerrisGameConstants.stepSimulationButtonKey,
        icon: Icons.skip_next_rounded,
        label: isNarrow ? '' : ReefFoundryConstants.labelStep,
        tooltip: 'Step 1 simulation tick',
        accentColor: _terracottaAccentColor,
        isActive: false,
        palette: palette,
        onTap: onStepSimulation,
      ),
      if (tideRun == null && onOpenBlueprints != null) ...<Widget>[
        const SizedBox(width: 4.0),
        CircularControlBadge(
          buttonKey: const Key(ReefFoundryConstants.blueprintPickerKey),
          icon: Icons.grid_view_rounded,
          label: isNarrow ? '' : ReefFoundryConstants.labelBlueprints,
          tooltip: 'Load a Sandbox Reef Blueprint',
          accentColor: ReefFoundryConstants.amberLineColor,
          isActive: false,
          palette: palette,
          onTap: onOpenBlueprints,
        ),
      ],
      if (tideRun == null && onOpenAutoPilot != null) ...<Widget>[
        const SizedBox(width: 4.0),
        CircularControlBadge(
          buttonKey: const Key(ReefFoundryConstants.autoPilotButtonKey),
          icon: Icons.auto_fix_high_rounded,
          label: isNarrow ? '' : 'Auto',
          tooltip: ReefFoundryConstants.labelAutoPilot,
          accentColor: ReefFoundryConstants.violetLineColor,
          isActive: game.enabledAutoRules.isNotEmpty,
          palette: palette,
          onTap: onOpenAutoPilot,
        ),
      ],
      if (isRotateActive) ...<Widget>[
        const SizedBox(width: 4.0),
        CircularControlBadge(
          buttonKey: FerrisGameConstants.rotateNodeButtonKey,
          svgGlyph: FerrisSvgGlyph.rotateCw,
          tooltip: FerrisGameConstants.labelRotate,
          accentColor: rotateAccentColor,
          isActive: true,
          palette: palette,
          onTap: onRotateNode,
        ),
      ],
      const SizedBox(width: 4.0),
      CircularControlBadge(
        buttonKey: _upgradeNodeButtonKey,
        svgGlyph: FerrisSvgGlyph.upgradeChevrons,
        trailingSvgGlyph: _resolveUpgradeTrailingGlyph(
          focusedStation,
          hasFocusedStation,
          tideRun,
        ),
        label: _resolveUpgradeLabel(focusedStation, hasFocusedStation, tideRun),
        tooltip: tideRun != null
            ? 'Use Station Upgrade card on focused tile'
            : _labelUpgrade,
        accentColor: upgradeAccentColor,
        isActive: isUpgradeActive,
        palette: palette,
        onTap: onUpgradeNode,
      ),
      const SizedBox(width: 4.0),
      CircularControlBadge(
        buttonKey: _paletteEmptyKey,
        svgGlyph: FerrisSvgGlyph.eraseCross,
        tooltip: tideRun != null ? 'Reclaim Current segment' : _labelErase,
        accentColor: _unlinkedWarningColor,
        isActive: isEraseMode,
        palette: palette,
        onTap: onEraseModeToggle,
      ),
      if (onOpenStrategyGuide != null) ...<Widget>[
        const SizedBox(width: 4.0),
        CircularControlBadge(
          buttonKey: const Key(ReefFoundryConstants.strategyGuideButtonKey),
          icon: Icons.help_outline_rounded,
          tooltip: ReefFoundryConstants.labelStrategyGuide,
          accentColor: ReefFoundryConstants.tealLineColor,
          isActive: false,
          palette: palette,
          onTap: onOpenStrategyGuide,
        ),
      ],
    ];
  }

  Widget _buildNarrowLayout({
    required bool isTideRun,
    required Widget modeSwitch,
    required Widget? rateReadout,
    required Widget tidePill,
    required List<Widget> actionControls,
    required Widget? statusGuide,
    required Color? statusAccent,
  }) {
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        SingleChildScrollView(
          scrollDirection: Axis.horizontal,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              modeSwitch,
              const SizedBox(width: 6.0),
              if (!isTideRun && rateReadout != null) ...<Widget>[
                rateReadout,
                const SizedBox(width: 6.0),
              ],
              tidePill,
            ],
          ),
        ),
        const SizedBox(height: 4.0),
        SingleChildScrollView(
          scrollDirection: Axis.horizontal,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: actionControls,
          ),
        ),
        if (statusGuide != null) ...<Widget>[
          const SizedBox(height: 3.0),
          Container(
            width: double.infinity,
            padding: const EdgeInsets.symmetric(horizontal: 8.0, vertical: 3.5),
            decoration: BoxDecoration(
              color: palette.cardBg.withValues(alpha: 0.55),
              borderRadius: BorderRadius.circular(6.0),
            ),
            child: statusGuide,
          ),
        ],
      ],
    );
  }

  Widget _buildWideLayout({
    required bool isTideRun,
    required Widget modeSwitch,
    required Widget? rateReadout,
    required Widget tidePill,
    required List<Widget> actionControls,
    required Widget? statusGuide,
  }) {
    return Row(
      children: <Widget>[
        Expanded(
          child: SingleChildScrollView(
            scrollDirection: Axis.horizontal,
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                modeSwitch,
                _buildQuietBarDivider(),
                if (!isTideRun && rateReadout != null) ...<Widget>[
                  rateReadout,
                  const SizedBox(width: 5.0),
                ],
                tidePill,
                if (statusGuide != null) ...<Widget>[
                  _buildQuietBarDivider(),
                  statusGuide,
                ],
              ],
            ),
          ),
        ),
        const SizedBox(width: 6.0),
        Flexible(
          flex: 0,
          child: SingleChildScrollView(
            scrollDirection: Axis.horizontal,
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: actionControls,
            ),
          ),
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final TideRunState? tideRun = tideRunState;
    final bool isTideRun = tideRun != null;
    // Strict Dual-State Isolation: always inspect effectiveGame (NEVER hidden Sandbox)!
    final FerrisGameState effectiveGame =
        tideRun?.toCanvasGameState(game) ?? game;
    final bool isEraseMode = isTideRun
        ? isTideEraseMode
        : game.selectedBuildKind == ReefNodeKind.empty;
    final bool hasValidCursor = cursorCol >= 0 &&
        cursorCol < FerrisGameConstants.gridCols &&
        cursorRow >= 0 &&
        cursorRow < FerrisGameConstants.gridRows;
    final ReefTile? focusedStation =
        hasValidCursor ? effectiveGame.tileAt(cursorCol, cursorRow) : null;
    final bool isRockHovered =
        hasValidCursor && (tideRun?.isRockAt(cursorCol, cursorRow) ?? false);
    final bool isVentHovered = hasValidCursor &&
        (tideRun?.mapLayout.isThermalVent(cursorCol, cursorRow) ?? false);
    final StationQueueState? focusedQueue = (hasValidCursor && tideRun != null)
        ? tideRun.stationQueues[TideRunState.queueKey(cursorCol, cursorRow)]
        : null;
    final bool hasFocusedStation =
        focusedStation != null && focusedStation.kind != ReefNodeKind.empty;
    final bool showInspector =
        hasFocusedStation || isRockHovered || isVentHovered;

    final int tideWeek = tideRun?.week ?? 1;
    final int tideScore = tideRun?.score ?? game.totalTokensRefined;
    final int tideBudget = tideRun?.availableStreams ??
        game.gridTiles.where((t) => t.kind == ReefNodeKind.conveyor).length;
    final bool isNarrow = MediaQuery.sizeOf(context).width <
        ReefFoundryConstants.narrowBreakpoint;

    final Widget modeSwitch = _buildModeSwitch(isTideRun: isTideRun);
    final Widget? rateReadout = isTideRun ? null : _buildSandboxRateReadout();
    final Widget tidePill = ReefTideRunHeaderPill(
      week: tideWeek,
      score: tideScore,
      budget: tideBudget,
      palette: palette,
      isNarrow: isNarrow,
      isIdleSummary: !isTideRun,
      sparksPerMin: sparksPerMin,
      urchinWarningTicks: tideRun?.ticksUntilNextUrchinWave ?? -1,
      hasActiveUrchins: tideRun?.hasActiveUrchins ?? false,
      onTap: onOpenTideLauncher ?? onToggleTideRun,
    );
    final List<Widget> actionControls = _buildActionControls(
      focusedStation: focusedStation,
      hasFocusedStation: hasFocusedStation,
      isEraseMode: isEraseMode,
      isNarrow: isNarrow,
      tideRun: tideRun,
    );
    final Widget? statusGuide = (showInspector && focusedStation != null)
        ? InlineStationInspector(
            tile: focusedStation,
            gridTiles: effectiveGame.gridTiles,
            palette: palette,
            tideQueue: focusedQueue,
            isRockObstacle: isRockHovered,
            isThermalVent: isVentHovered,
          )
        : null;

    return Padding(
      padding: const EdgeInsets.only(bottom: 2.0),
      child: isNarrow
          ? _buildNarrowLayout(
              isTideRun: isTideRun,
              modeSwitch: modeSwitch,
              rateReadout: rateReadout,
              tidePill: tidePill,
              actionControls: actionControls,
              statusGuide: statusGuide,
              statusAccent: focusedStation?.kind.accentColor,
            )
          : _buildWideLayout(
              isTideRun: isTideRun,
              modeSwitch: modeSwitch,
              rateReadout: rateReadout,
              tidePill: tidePill,
              actionControls: actionControls,
              statusGuide: statusGuide,
            ),
    );
  }
}
