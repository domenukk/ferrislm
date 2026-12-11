import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../../../core/constants/reef_foundry_constants.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import '../providers/ferris_reef_simulator.dart';
import '../providers/reef_tide_run.dart';
import 'ferris_svg_icons.dart';
export 'ferris_svg_icons.dart';

const Color kOchreAccentColor = Color(0xFFD49B54);
const String kFontFamilyRoboto = 'Roboto';

/// Header pill displaying either active Tide Run week, delivered score, and stream budget (`L156.B.4`)
/// or calm Ocean Reef idle yield telemetry with custom Shell & Spark SVG icons.
class ReefTideRunHeaderPill extends StatelessWidget {
  const ReefTideRunHeaderPill({
    super.key,
    required this.week,
    required this.score,
    required this.budget,
    required this.palette,
    this.isNarrow = false,
    this.isIdleSummary = false,
    this.sparksPerMin = 0,
    this.urchinWarningTicks = -1,
    this.hasActiveUrchins = false,
    this.onTap,
  });

  final int week;
  final int score;
  final int budget;
  final FerrisGameThemePalette palette;
  final bool isNarrow;
  final bool isIdleSummary;
  final int sparksPerMin;
  final int urchinWarningTicks;
  final bool hasActiveUrchins;
  final VoidCallback? onTap;

  TextStyle _pillTextStyle() => TextStyle(
        fontFamily: kFontFamilyRoboto,
        fontSize: 10.5,
        fontWeight: FontWeight.w700,
        color: palette.primaryText,
        fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
      );

  List<Widget> _buildIdleContent(TextStyle style) {
    return <Widget>[
      Text('+$sparksPerMin/m', style: style),
      const SizedBox(width: 3.0),
      const FerrisSvgIcon.spark(size: 12.0),
      Text(
        isNarrow ? ' · Tide' : ' · Tide Run',
        style: style.copyWith(
          color: palette.isDark
              ? const Color(0xFF4EB8B2)
              : const Color(0xFF0F766E),
        ),
      ),
    ];
  }

  List<Widget> _buildActiveTideContent(TextStyle style) {
    final bool showUrchinAlert = hasActiveUrchins ||
        (urchinWarningTicks >= 0 &&
            urchinWarningTicks <= TideRunConstants.urchinTelegraphLeadTicks);
    return <Widget>[
      Text('W$week · ', style: style),
      const FerrisSvgIcon.shell(size: 12.0),
      Text(' $score · ', style: style),
      const FerrisSvgIcon.bolt(size: 11.5),
      Text(' $budget', style: style),
      if (showUrchinAlert) ...<Widget>[
        const SizedBox(width: 6.0),
        Text(
          hasActiveUrchins ? '· Urchin!' : '· Wave!',
          style:
              style.copyWith(color: ReefFoundryConstants.overflowCrimsonColor),
        ),
      ],
    ];
  }

  @override
  Widget build(BuildContext context) {
    final TextStyle style = _pillTextStyle();
    final Color waveColor =
        palette.isDark ? const Color(0xFF4EB8B2) : const Color(0xFF0F766E);
    final Widget pill = GestureDetector(
      key: const Key('ferris_tide_run_header_pill'),
      behavior: HitTestBehavior.opaque,
      onTap: onTap,
      child: Container(
        constraints: const BoxConstraints(
          minHeight: ReefFoundryConstants.minTouchTargetExtent,
        ),
        padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 6.0),
        alignment: Alignment.center,
        decoration: BoxDecoration(
          color: palette.isDark
              ? const Color(0xFF28140F).withValues(alpha: 0.65)
              : const Color(0xFFFDF3EE),
          borderRadius: BorderRadius.circular(999.0),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            FerrisSvgIcon.wave(size: 13.5, color: waveColor),
            const SizedBox(width: 4.5),
            ...(isIdleSummary
                ? _buildIdleContent(style)
                : _buildActiveTideContent(style)),
          ],
        ),
      ),
    );
    if (onTap == null) return pill;
    return Tooltip(
      message: isIdleSummary
          ? 'Tap to launch a Weekly Tide Run'
          : 'Active Tide Run · Tap for status, cash out, or map options',
      child: pill,
    );
  }
}

/// Concise inline inspector summary with live Synergy Chain Discovery,
/// Tide Run queue & overflow countdown telemetry, and terrain cues (`L151.D.3`).
class InlineStationInspector extends StatelessWidget {
  const InlineStationInspector({
    super.key,
    required this.tile,
    required this.gridTiles,
    required this.palette,
    this.tideQueue,
    this.isRockObstacle = false,
    this.isThermalVent = false,
  });

  final ReefTile tile;
  final List<ReefTile> gridTiles;
  final FerrisGameThemePalette palette;
  final StationQueueState? tideQueue;
  final bool isRockObstacle;
  final bool isThermalVent;

  static String stationTitle(ReefNodeKind kind) => switch (kind) {
        ReefNodeKind.harvester => 'Clam',
        ReefNodeKind.conveyor => 'Current',
        ReefNodeKind.quantizer => 'Coral',
        ReefNodeKind.splitter => 'Eddy',
        ReefNodeKind.turret => 'Anemone',
        ReefNodeKind.capacitor => 'Geyser',
        ReefNodeKind.prism => 'Prism',
        ReefNodeKind.moeRouter => 'Tide Gate',
        ReefNodeKind.empty => 'Clear',
        ReefNodeKind.coreNest => 'Ferris Cove',
      };

  static String _playfulRole(ReefNodeKind kind) => switch (kind) {
        ReefNodeKind.harvester => '+1',
        ReefNodeKind.conveyor => 'Flow',
        ReefNodeKind.quantizer =>
          '×${FerrisGameConstants.quantizerMultiplierBase.toStringAsFixed(1)}',
        ReefNodeKind.splitter => 'Split',
        ReefNodeKind.turret => '3×3',
        ReefNodeKind.capacitor => '2× Area',
        ReefNodeKind.prism =>
          '×${FerrisGameConstants.prismMultiplierBase.toStringAsFixed(1)}',
        ReefNodeKind.moeRouter => '2× Clone',
        ReefNodeKind.empty => 'Erase',
        ReefNodeKind.coreNest => 'Cove',
      };

  @override
  Widget build(BuildContext context) {
    if (isRockObstacle) {
      return Text(
        'Coral Boulder · Use Reef Dredge card to clear',
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
        style: TextStyle(
          fontFamily: kFontFamilyRoboto,
          fontSize: 10.5,
          fontWeight: FontWeight.w700,
          color: ReefFoundryConstants.amberLineColor,
        ),
      );
    }
    if (tile.kind == ReefNodeKind.empty && isThermalVent) {
      return Text(
        'Thermal Vent (×2 Value) · Build a station here',
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
        style: TextStyle(
          fontFamily: kFontFamilyRoboto,
          fontSize: 10.5,
          fontWeight: FontWeight.w700,
          color: ReefFoundryConstants.thermalVentTealColor,
        ),
      );
    }
    if (tile.kind == ReefNodeKind.coreNest) {
      return Text(
        'Ferris Cove · Collects pearls for Shells, Sparks & XP',
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
        style: TextStyle(
          fontFamily: kFontFamilyRoboto,
          fontSize: 10.5,
          fontWeight: FontWeight.w700,
          color: palette.primaryText,
        ),
      );
    }

    final String title = stationTitle(tile.kind);
    final String roleTag = _playfulRole(tile.kind);

    // Live Tide Run queue & overflow telemetry takes priority when active!
    if (tideQueue != null) {
      final StationQueueState q = tideQueue!;
      final bool overflowing = q.overflowSeconds > 0.0 || q.isOverflowing;
      final double secsLeft = math.max(
        0.0,
        TideRunConstants.maxOverflowSeconds - q.overflowSeconds,
      );
      final String queueDetail = overflowing
          ? 'Queue ${q.queueCount}/${q.maxCapacity} · Flood in ${secsLeft.toStringAsFixed(1)}s!'
          : 'Queue ${q.queueCount}/${q.maxCapacity}${isThermalVent ? ' · Vent ×2' : ''}';
      return Text(
        '$title $roleTag · $queueDetail',
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
        style: TextStyle(
          fontFamily: kFontFamilyRoboto,
          fontSize: 10.5,
          fontWeight: FontWeight.w700,
          color: overflowing
              ? ReefFoundryConstants.overflowCrimsonColor
              : tile.kind.accentColor,
          fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
        ),
      );
    }

    final int nextCol = tile.col + tile.direction.dx;
    final int nextRow = tile.row + tile.direction.dy;
    final bool inBounds = nextCol >= 0 &&
        nextCol < FerrisGameConstants.gridCols &&
        nextRow >= 0 &&
        nextRow < FerrisGameConstants.gridRows;
    final ReefTile? destTile = inBounds
        ? gridTiles[nextRow * FerrisGameConstants.gridCols + nextCol]
        : null;
    final ReefLinkSynergy? synergy =
        (destTile != null && destTile.kind != ReefNodeKind.empty)
            ? FerrisReefSimulator.resolveLinkSynergy(tile.kind, destTile.kind)
            : null;
    final String linkSuffix = synergy != null
        ? 'Synergy: ${synergy.title}'
        : (destTile != null && destTile.kind != ReefNodeKind.empty
            ? '> ${stationTitle(destTile.kind)} · Tap again to rotate'
            : 'Unlinked · Drag to connect');
    final String ventTag = isThermalVent ? ' · Vent ×2' : '';
    return Text(
      '$title Lv.${tile.level} ($roleTag)$ventTag · $linkSuffix',
      maxLines: 1,
      overflow: TextOverflow.ellipsis,
      style: TextStyle(
        fontFamily: kFontFamilyRoboto,
        fontSize: 10.5,
        fontWeight: FontWeight.w700,
        color: synergy?.badgeColor ?? tile.kind.accentColor,
      ),
    );
  }
}

/// Compact control badge supporting custom SVG vector icons, optional numeric label, and trailing currency SVG.
class CircularControlBadge extends StatelessWidget {
  final Key buttonKey;
  final IconData icon;
  final FerrisSvgGlyph? svgGlyph;
  final FerrisSvgGlyph? trailingSvgGlyph;
  final String label;
  final String? tooltip;
  final Color accentColor;
  final bool isActive;
  final FerrisGameThemePalette palette;
  final VoidCallback? onTap;

  const CircularControlBadge({
    super.key,
    required this.buttonKey,
    this.icon = Icons.circle,
    this.svgGlyph,
    this.trailingSvgGlyph,
    this.label = '',
    this.tooltip,
    required this.accentColor,
    required this.isActive,
    required this.palette,
    this.onTap,
  });

  List<Widget> _buildRowChildren(Color fgColor) {
    return <Widget>[
      if (svgGlyph != null)
        FerrisSvgIcon(glyph: svgGlyph!, size: 14.5, color: fgColor)
      else
        Icon(icon, size: 15.0, color: fgColor),
      if (label.isNotEmpty) ...<Widget>[
        const SizedBox(width: 4.0),
        Text(
          label,
          style: TextStyle(
            fontFamily: kFontFamilyRoboto,
            fontSize: 10.5,
            fontWeight: isActive ? FontWeight.w700 : FontWeight.w600,
            color: isActive
                ? (palette.isDark ? palette.primaryText : accentColor)
                : palette.secondaryText,
            fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
          ),
        ),
      ],
      if (trailingSvgGlyph != null) ...<Widget>[
        const SizedBox(width: 3.0),
        FerrisSvgIcon(
          glyph: trailingSvgGlyph!,
          size: 12.5,
          color: kOchreAccentColor,
        ),
      ],
    ];
  }

  @override
  Widget build(BuildContext context) {
    final Color fgColor = isActive ? accentColor : palette.secondaryText;
    final Widget badge = Material(
      key: buttonKey,
      color: Colors.transparent,
      child: InkWell(
        borderRadius: BorderRadius.circular(8.0),
        onTap: onTap,
        child: Container(
          constraints: const BoxConstraints(
            minWidth: ReefFoundryConstants.minTouchTargetExtent,
            minHeight: ReefFoundryConstants.minTouchTargetExtent,
          ),
          alignment: Alignment.center,
          padding: EdgeInsets.symmetric(
            horizontal: label.isEmpty ? 6.0 : 9.0,
            vertical: 6.0,
          ),
          decoration: BoxDecoration(
            color: isActive
                ? accentColor.withValues(alpha: 0.16)
                : palette.cardBg.withValues(alpha: 0.55),
            borderRadius: BorderRadius.circular(8.0),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            mainAxisAlignment: MainAxisAlignment.center,
            children: _buildRowChildren(fgColor),
          ),
        ),
      ),
    );
    if (tooltip == null) return badge;
    return Tooltip(message: tooltip!, child: badge);
  }
}

/// Compact portrait-only station detail & lagoon telemetry card rendered below
/// the square-cell board on tall phone viewports so the lagoon sits framed with
/// useful strategy context instead of floating over empty space.
class ReefPortraitStatusCard extends StatelessWidget {
  final FerrisGameThemePalette palette;
  final FerrisGameState effectiveGame;
  final ReefTile? focusedStation;
  final ReefNodeKind selectedBuildKind;
  final String selectedKindExplanation;
  final TideRunState? tideRunState;
  final int connectedRoutes;
  final int activeSynergyCount;
  final int unlinkedCount;
  final String topSynergyLabel;

  const ReefPortraitStatusCard({
    super.key,
    required this.palette,
    required this.effectiveGame,
    required this.focusedStation,
    required this.selectedBuildKind,
    required this.selectedKindExplanation,
    required this.tideRunState,
    required this.connectedRoutes,
    required this.activeSynergyCount,
    required this.unlinkedCount,
    required this.topSynergyLabel,
  });

  Widget _buildStatChip(String label, String value, Color accent) {
    return Expanded(
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 8.0, vertical: 6.0),
        decoration: BoxDecoration(
          color: palette.elevatedCardBg.withValues(alpha: 0.65),
          borderRadius: BorderRadius.circular(8.0),
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              label,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                fontFamily: kFontFamilyRoboto,
                fontSize: 9.0,
                fontWeight: FontWeight.w700,
                color: palette.secondaryText,
              ),
            ),
            const SizedBox(height: 1.5),
            Text(
              value,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                fontFamily: kFontFamilyRoboto,
                fontSize: 12.0,
                fontWeight: FontWeight.w800,
                color: accent,
                fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildTideRunContent(TideRunState tideRun) {
    final int ticksInWeek = tideRun.tick % TideRunConstants.defaultTicksPerWeek;
    final double weekProgress =
        (ticksInWeek / TideRunConstants.defaultTicksPerWeek).clamp(0.0, 1.0);
    final int ticksLeft = TideRunConstants.defaultTicksPerWeek - ticksInWeek;
    StationQueueState? highestPressure;
    for (final StationQueueState q in tideRun.stationQueues.values) {
      if (highestPressure == null ||
          q.overflowSeconds > highestPressure.overflowSeconds ||
          (q.overflowSeconds == highestPressure.overflowSeconds &&
              q.queueCount > highestPressure.queueCount)) {
        highestPressure = q;
      }
    }
    final bool hasFloodRisk = highestPressure != null &&
        (highestPressure.isOverflowing || highestPressure.overflowSeconds > 0);
    final String pressureSummary = hasFloodRisk
        ? 'Peak Queue ${highestPressure.queueCount}/${highestPressure.maxCapacity} · '
            '${math.max(0.0, TideRunConstants.maxOverflowSeconds - highestPressure.overflowSeconds).toStringAsFixed(1)}s to flood'
        : (highestPressure != null
            ? 'Peak Queue ${highestPressure.queueCount}/${highestPressure.maxCapacity} · Stable'
            : 'All station queues clear');

    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        Row(
          children: <Widget>[
            Expanded(
              child: Text(
                '${tideRun.mapLayout.displayName} · Week ${tideRun.week}',
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  fontFamily: kFontFamilyRoboto,
                  fontSize: 11.5,
                  fontWeight: FontWeight.w800,
                  color: palette.primaryText,
                ),
              ),
            ),
            Text(
              'Draft in $ticksLeft ticks',
              style: TextStyle(
                fontFamily: kFontFamilyRoboto,
                fontSize: 10.0,
                fontWeight: FontWeight.w700,
                color: ReefFoundryConstants.tealLineColor,
                fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
              ),
            ),
          ],
        ),
        const SizedBox(height: 6.0),
        ClipRRect(
          borderRadius: BorderRadius.circular(999.0),
          child: LinearProgressIndicator(
            value: weekProgress,
            minHeight: 5.0,
            backgroundColor: palette.elevatedCardBg,
            valueColor: const AlwaysStoppedAnimation<Color>(
              ReefFoundryConstants.tealLineColor,
            ),
          ),
        ),
        const SizedBox(height: 7.0),
        Text(
          pressureSummary,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: TextStyle(
            fontFamily: kFontFamilyRoboto,
            fontSize: 10.5,
            fontWeight: FontWeight.w700,
            color: hasFloodRisk
                ? ReefFoundryConstants.overflowCrimsonColor
                : palette.secondaryText,
            fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
          ),
        ),
      ],
    );
  }

  Widget _buildSandboxContent() {
    final bool hasFocused =
        focusedStation != null && focusedStation!.kind != ReefNodeKind.empty;
    final ReefNodeKind displayKind =
        hasFocused ? focusedStation!.kind : selectedBuildKind;
    final String heading = hasFocused
        ? '${InlineStationInspector.stationTitle(displayKind)} '
                '${displayKind.isUpgradeableStation ? 'Lv.${focusedStation!.level}' : ''}'
            .trim()
        : 'Build: ${InlineStationInspector.stationTitle(displayKind)}';

    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        Row(
          children: <Widget>[
            Expanded(
              child: Text(
                heading,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  fontFamily: kFontFamilyRoboto,
                  fontSize: 11.5,
                  fontWeight: FontWeight.w800,
                  color: palette.primaryText,
                ),
              ),
            ),
            if (effectiveGame.overclockTicksRemaining > 0)
              Text(
                '2× SURGE (${effectiveGame.overclockTicksRemaining})',
                style: const TextStyle(
                  fontFamily: kFontFamilyRoboto,
                  fontSize: 10.0,
                  fontWeight: FontWeight.w800,
                  color: ReefFoundryConstants.goldHighlightColor,
                  fontFeatures: <FontFeature>[FontFeature.tabularFigures()],
                ),
              ),
          ],
        ),
        const SizedBox(height: 3.0),
        Text(
          selectedKindExplanation,
          maxLines: 2,
          overflow: TextOverflow.ellipsis,
          style: TextStyle(
            fontFamily: kFontFamilyRoboto,
            fontSize: 10.5,
            height: 1.28,
            color: palette.secondaryText,
          ),
        ),
        const SizedBox(height: 8.0),
        Row(
          children: <Widget>[
            _buildStatChip(
              'ROUTES',
              '$connectedRoutes',
              ReefFoundryConstants.tealLineColor,
            ),
            const SizedBox(width: 6.0),
            _buildStatChip(
              'SYNERGIES',
              '$activeSynergyCount',
              ReefFoundryConstants.amberLineColor,
            ),
            const SizedBox(width: 6.0),
            _buildStatChip(
              'UNLINKED',
              '$unlinkedCount',
              unlinkedCount > 0
                  ? ReefFoundryConstants.warningRoseColor
                  : palette.secondaryText,
            ),
          ],
        ),
        const SizedBox(height: 6.0),
        Text(
          topSynergyLabel,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: TextStyle(
            fontFamily: kFontFamilyRoboto,
            fontSize: 10.0,
            fontWeight: FontWeight.w600,
            color: palette.secondaryText,
          ),
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    return Container(
      key: const Key(ReefFoundryConstants.portraitDetailStripKey),
      padding: const EdgeInsets.symmetric(horizontal: 12.0, vertical: 10.0),
      decoration: BoxDecoration(
        color: palette.cardBg.withValues(alpha: 0.72),
        borderRadius: BorderRadius.circular(12.0),
      ),
      child: tideRunState != null
          ? _buildTideRunContent(tideRunState!)
          : _buildSandboxContent(),
    );
  }
}
