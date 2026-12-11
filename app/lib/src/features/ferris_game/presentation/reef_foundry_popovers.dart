import 'package:flutter/material.dart';

import '../../../core/constants/reef_foundry_constants.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import '../providers/ferris_game_provider.dart';
import '../providers/ferris_reef_blueprints.dart';
import '../providers/reef_tide_run.dart';
import 'ferris_svg_icons.dart';

const String _kFontFamilyRoboto = 'Roboto';
const double _kPopoverMaxWidth = 420.0;

/// Simulation speed preset shared across Sandbox and Tide Runs.
enum ReefSimSpeed {
  paused(label: 'II', tooltip: 'Paused · Tap for 1×'),
  normal(label: '1×', tooltip: 'Normal speed · Tap for 2×'),
  fast(label: '2×', tooltip: 'Fast speed · Tap to Pause');

  final String label;
  final String tooltip;

  const ReefSimSpeed({required this.label, required this.tooltip});

  ReefSimSpeed get next => switch (this) {
        ReefSimSpeed.normal => ReefSimSpeed.fast,
        ReefSimSpeed.fast => ReefSimSpeed.paused,
        ReefSimSpeed.paused => ReefSimSpeed.normal,
      };
}

/// Opens the Tide Run Map Selector & Daily Tide launcher popover.
/// When [hasActiveRun] is true, displays active-run status plus safe Cash Out /
/// Abort options so tapping the header stats pill never aborts without consent.
Future<void> showReefTideLauncherPopover({
  required BuildContext context,
  required FerrisGameThemePalette palette,
  required TideMapLayout selectedMap,
  required int earnedStars,
  required void Function(TideMapLayout mapLayout, {int? seedOverride})
      onLaunchRun,
  bool hasActiveRun = false,
  int activeWeek = 1,
  int activeScore = 0,
  VoidCallback? onFinishAndCashOut,
  VoidCallback? onAbortToSandbox,
}) {
  TideMapLayout pickedMap = selectedMap;
  return showDialog<void>(
    context: context,
    barrierColor: Colors.black.withValues(alpha: palette.isDark ? 0.56 : 0.36),
    builder: (BuildContext dialogCtx) {
      return StatefulBuilder(
        builder: (BuildContext ctx, StateSetter setLocalState) {
          return _ReefPopoverFrame(
            palette: palette,
            title: hasActiveRun ? 'Active Tide Run' : 'Launch Tide Run',
            subtitle: hasActiveRun
                ? 'Week $activeWeek · $activeScore pts — cash out to bank rewards or start a fresh map.'
                : 'Keep station queues clear as new Clams & Sea Urchins arrive.',
            leadingGlyph: FerrisSvgGlyph.waveTide,
            accentColor: ReefFoundryConstants.tealLineColor,
            children: <Widget>[
              if (hasActiveRun && onFinishAndCashOut != null) ...<Widget>[
                Row(
                  children: <Widget>[
                    Expanded(
                      child: _PopoverActionButton(
                        buttonKey: const Key(
                          ReefFoundryConstants.tideRunCashOutConfirmKey,
                        ),
                        label: ReefFoundryConstants.labelFinishCashOut,
                        icon: Icons.emoji_events_rounded,
                        accentColor: ReefFoundryConstants.amberLineColor,
                        palette: palette,
                        filled: true,
                        onTap: () {
                          Navigator.of(dialogCtx).pop();
                          onFinishAndCashOut();
                        },
                      ),
                    ),
                    if (onAbortToSandbox != null) ...<Widget>[
                      const SizedBox(width: 8.0),
                      Expanded(
                        child: _PopoverActionButton(
                          buttonKey: const Key(
                            ReefFoundryConstants.tideRunConfirmAbortKey,
                          ),
                          label: ReefFoundryConstants.labelAbortToSandbox,
                          icon: Icons.exit_to_app_rounded,
                          accentColor: ReefFoundryConstants.warningRoseColor,
                          palette: palette,
                          filled: false,
                          onTap: () {
                            Navigator.of(dialogCtx).pop();
                            onAbortToSandbox();
                          },
                        ),
                      ),
                    ],
                  ],
                ),
                const SizedBox(height: 12.0),
              ],
              for (final TideMapLayout layout in TideMapLayout.values)
                _buildMapOptionRow(
                  palette: palette,
                  layout: layout,
                  isSelected: pickedMap == layout,
                  isUnlocked: earnedStars >= layout.requiredTotalStars,
                  onTap: () => setLocalState(() => pickedMap = layout),
                ),
              const SizedBox(height: 12.0),
              Row(
                children: <Widget>[
                  Expanded(
                    child: _PopoverActionButton(
                      buttonKey: const Key(
                        ReefFoundryConstants.dailyTideButtonKey,
                      ),
                      label: ReefFoundryConstants.labelDailyTide,
                      icon: Icons.calendar_today_rounded,
                      accentColor: ReefFoundryConstants.amberLineColor,
                      palette: palette,
                      filled: false,
                      onTap: () {
                        Navigator.of(dialogCtx).pop();
                        onLaunchRun(
                          pickedMap,
                          seedOverride: DailyTide.seedForDate(DateTime.now()),
                        );
                      },
                    ),
                  ),
                  const SizedBox(width: 8.0),
                  Expanded(
                    child: _PopoverActionButton(
                      buttonKey: const Key('reef_start_tide_run_confirm'),
                      label: hasActiveRun
                          ? 'Restart ${pickedMap.displayName}'
                          : 'Start ${pickedMap.displayName}',
                      icon: Icons.play_arrow_rounded,
                      accentColor: ReefFoundryConstants.tealLineColor,
                      palette: palette,
                      filled: true,
                      onTap: () {
                        Navigator.of(dialogCtx).pop();
                        onLaunchRun(pickedMap);
                      },
                    ),
                  ),
                ],
              ),
            ],
          );
        },
      );
    },
  );
}

/// Confirmation dialog before leaving an active Tide Run so players can bank
/// XP/Sparks/Stars via Finish & Cash Out or confirm aborting back to Sandbox.
Future<void> showReefTideExitConfirmDialog({
  required BuildContext context,
  required FerrisGameThemePalette palette,
  required int week,
  required int score,
  required VoidCallback onFinishAndCashOut,
  required VoidCallback onConfirmAbort,
}) {
  return showDialog<void>(
    context: context,
    barrierColor: Colors.black.withValues(alpha: palette.isDark ? 0.56 : 0.36),
    builder: (BuildContext dialogCtx) {
      return _ReefPopoverFrame(
        palette: palette,
        title: 'Leave Active Tide Run?',
        subtitle:
            'Week $week · $score pts — cash out to bank XP, Sparks & Stars, or abort to Sandbox.',
        leadingGlyph: FerrisSvgGlyph.waveTide,
        accentColor: ReefFoundryConstants.amberLineColor,
        children: <Widget>[
          _PopoverActionButton(
            buttonKey: const Key(
              ReefFoundryConstants.tideRunCashOutConfirmKey,
            ),
            label: ReefFoundryConstants.labelFinishCashOut,
            icon: Icons.emoji_events_rounded,
            accentColor: ReefFoundryConstants.tealLineColor,
            palette: palette,
            filled: true,
            onTap: () {
              Navigator.of(dialogCtx).pop();
              onFinishAndCashOut();
            },
          ),
          const SizedBox(height: 8.0),
          Row(
            children: <Widget>[
              Expanded(
                child: _PopoverActionButton(
                  buttonKey: const Key(
                    ReefFoundryConstants.tideRunCancelExitKey,
                  ),
                  label: ReefFoundryConstants.labelKeepPlaying,
                  icon: Icons.play_arrow_rounded,
                  accentColor: palette.secondaryText,
                  palette: palette,
                  filled: false,
                  onTap: () => Navigator.of(dialogCtx).pop(),
                ),
              ),
              const SizedBox(width: 8.0),
              Expanded(
                child: _PopoverActionButton(
                  buttonKey: const Key(
                    ReefFoundryConstants.tideRunConfirmAbortKey,
                  ),
                  label: ReefFoundryConstants.labelAbortToSandbox,
                  icon: Icons.exit_to_app_rounded,
                  accentColor: ReefFoundryConstants.warningRoseColor,
                  palette: palette,
                  filled: false,
                  onTap: () {
                    Navigator.of(dialogCtx).pop();
                    onConfirmAbort();
                  },
                ),
              ),
            ],
          ),
        ],
      );
    },
  );
}

Widget _buildMapOptionRow({
  required FerrisGameThemePalette palette,
  required TideMapLayout layout,
  required bool isSelected,
  required bool isUnlocked,
  required VoidCallback onTap,
}) {
  final Color accent = switch (layout) {
    TideMapLayout.openLagoon => ReefFoundryConstants.tealLineColor,
    TideMapLayout.kelpMaze => ReefFoundryConstants.amberLineColor,
    TideMapLayout.ventRidge => ReefFoundryConstants.coralLineColor,
  };
  return Padding(
    padding: const EdgeInsets.only(bottom: 6.0),
    child: Material(
      color: Colors.transparent,
      child: InkWell(
        key: Key('reef_map_option_${layout.id}'),
        borderRadius: BorderRadius.circular(10.0),
        onTap: onTap,
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 8.0),
          decoration: BoxDecoration(
            color: isSelected
                ? accent.withValues(alpha: palette.isDark ? 0.18 : 0.14)
                : palette.elevatedCardBg.withValues(alpha: 0.55),
            borderRadius: BorderRadius.circular(10.0),
          ),
          child: Row(
            children: <Widget>[
              Icon(
                switch (layout) {
                  TideMapLayout.openLagoon => Icons.waves_rounded,
                  TideMapLayout.kelpMaze => Icons.terrain_rounded,
                  TideMapLayout.ventRidge =>
                    Icons.local_fire_department_rounded,
                },
                size: 18.0,
                color: isSelected ? accent : palette.secondaryText,
              ),
              const SizedBox(width: 10.0),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    Text(
                      layout.displayName,
                      style: TextStyle(
                        fontFamily: _kFontFamilyRoboto,
                        fontSize: 12.5,
                        fontWeight: FontWeight.w700,
                        color: palette.primaryText,
                      ),
                    ),
                    const SizedBox(height: 1.5),
                    Text(
                      layout.description,
                      style: TextStyle(
                        fontFamily: _kFontFamilyRoboto,
                        fontSize: 10.5,
                        color: palette.secondaryText,
                      ),
                    ),
                  ],
                ),
              ),
              if (layout.requiredTotalStars > 0)
                Padding(
                  padding: const EdgeInsets.only(left: 6.0),
                  child: Text(
                    isUnlocked
                        ? '${layout.requiredTotalStars}★'
                        : '${layout.requiredTotalStars}★ Rec',
                    style: TextStyle(
                      fontFamily: _kFontFamilyRoboto,
                      fontSize: 10.0,
                      fontWeight: FontWeight.w700,
                      color: isUnlocked
                          ? ReefFoundryConstants.amberLineColor
                          : palette.secondaryText,
                      fontFeatures: const <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                    ),
                  ),
                ),
            ],
          ),
        ),
      ),
    ),
  );
}

/// Opens the Sandbox Blueprints selector popover wiring `applyBlueprint`
/// with upfront unlock level and net Shell cost badges.
Future<void> showReefBlueprintsPopover({
  required BuildContext context,
  required FerrisGameThemePalette palette,
  required ValueChanged<FoundryBlueprintPreset> onApplyBlueprint,
  int playerLevel = 1,
  int availableShells = 0,
  List<ReefTile> currentGrid = const <ReefTile>[],
}) {
  final List<ReefTile> normalizedGrid = ensureFullReefGrid(currentGrid);
  return showDialog<void>(
    context: context,
    barrierColor: Colors.black.withValues(alpha: palette.isDark ? 0.56 : 0.36),
    builder: (BuildContext dialogCtx) {
      return _ReefPopoverFrame(
        palette: palette,
        title: ReefFoundryConstants.labelBlueprints,
        subtitle: 'Load a ready-to-tune reef layout onto your Sandbox lagoon.',
        leadingIcon: Icons.grid_view_rounded,
        accentColor: ReefFoundryConstants.amberLineColor,
        children: <Widget>[
          for (final FoundryBlueprintPreset preset
              in FoundryBlueprintPreset.values)
            _buildBlueprintOptionRow(
              dialogCtx: dialogCtx,
              palette: palette,
              preset: preset,
              playerLevel: playerLevel,
              availableShells: availableShells,
              normalizedGrid: normalizedGrid,
              onApplyBlueprint: onApplyBlueprint,
            ),
        ],
      );
    },
  );
}

Widget _buildBlueprintOptionRow({
  required BuildContext dialogCtx,
  required FerrisGameThemePalette palette,
  required FoundryBlueprintPreset preset,
  required int playerLevel,
  required int availableShells,
  required List<ReefTile> normalizedGrid,
  required ValueChanged<FoundryBlueprintPreset> onApplyBlueprint,
}) {
  final int requiredLevel = FerrisGameNotifierGrid.blueprintUnlockLevel(preset);
  final List<ReefTile> targetGrid =
      FerrisReefBlueprints.buildBlueprintGrid(preset);
  final int netCost = FerrisGameNotifierGrid.computeBlueprintNetCost(
    currentGrid: normalizedGrid,
    targetGrid: targetGrid,
  );
  final bool isLocked = playerLevel < requiredLevel;
  final bool canAfford = !isLocked && availableShells >= netCost;

  return Padding(
    padding: const EdgeInsets.only(bottom: 6.0),
    child: Opacity(
      opacity: isLocked ? 0.68 : 1.0,
      child: Material(
        color: Colors.transparent,
        child: InkWell(
          key: Key('reef_blueprint_${preset.wireName}'),
          borderRadius: BorderRadius.circular(10.0),
          onTap: () {
            Navigator.of(dialogCtx).pop();
            onApplyBlueprint(preset);
          },
          child: Container(
            padding: const EdgeInsets.symmetric(
              horizontal: 10.0,
              vertical: 8.5,
            ),
            decoration: BoxDecoration(
              color: palette.elevatedCardBg.withValues(alpha: 0.65),
              borderRadius: BorderRadius.circular(10.0),
            ),
            child: Row(
              children: <Widget>[
                Icon(
                  isLocked ? Icons.lock_outline_rounded : preset.icon,
                  size: 18.0,
                  color: isLocked
                      ? palette.secondaryText
                      : ReefFoundryConstants.amberLineColor,
                ),
                const SizedBox(width: 10.0),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: <Widget>[
                      Row(
                        children: <Widget>[
                          Flexible(
                            child: Text(
                              FerrisReefBlueprints.blueprintLabel(preset),
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: TextStyle(
                                fontFamily: _kFontFamilyRoboto,
                                fontSize: 12.5,
                                fontWeight: FontWeight.w700,
                                color: palette.primaryText,
                              ),
                            ),
                          ),
                          const SizedBox(width: 6.0),
                          Text(
                            'Lv.$requiredLevel',
                            style: TextStyle(
                              fontFamily: _kFontFamilyRoboto,
                              fontSize: 10.0,
                              fontWeight: FontWeight.w800,
                              color: isLocked
                                  ? ReefFoundryConstants.warningRoseColor
                                  : palette.secondaryText,
                              fontFeatures: const <FontFeature>[
                                FontFeature.tabularFigures(),
                              ],
                            ),
                          ),
                        ],
                      ),
                      const SizedBox(height: 1.5),
                      Text(
                        FerrisReefBlueprints.blueprintSummary(preset),
                        style: TextStyle(
                          fontFamily: _kFontFamilyRoboto,
                          fontSize: 10.5,
                          color: palette.secondaryText,
                        ),
                      ),
                    ],
                  ),
                ),
                const SizedBox(width: 8.0),
                Column(
                  crossAxisAlignment: CrossAxisAlignment.end,
                  mainAxisSize: MainAxisSize.min,
                  children: <Widget>[
                    Row(
                      mainAxisSize: MainAxisSize.min,
                      children: <Widget>[
                        Text(
                          netCost == 0 ? 'Free' : '$netCost',
                          style: TextStyle(
                            fontFamily: _kFontFamilyRoboto,
                            fontSize: 11.0,
                            fontWeight: FontWeight.w800,
                            color: canAfford
                                ? ReefFoundryConstants.amberLineColor
                                : ReefFoundryConstants.warningRoseColor,
                            fontFeatures: const <FontFeature>[
                              FontFeature.tabularFigures(),
                            ],
                          ),
                        ),
                        if (netCost > 0) ...<Widget>[
                          const SizedBox(width: 3.0),
                          const FerrisSvgIcon.shell(size: 11.5),
                        ],
                      ],
                    ),
                    Text(
                      isLocked
                          ? 'Locked'
                          : (canAfford ? 'Ready' : 'Low Shells'),
                      style: TextStyle(
                        fontFamily: _kFontFamilyRoboto,
                        fontSize: 9.0,
                        fontWeight: FontWeight.w700,
                        color: palette.secondaryText,
                      ),
                    ),
                  ],
                ),
              ],
            ),
          ),
        ),
      ),
    ),
  );
}

/// Opens the Sandbox Auto-Pilot rules popover wiring `toggleAutoPilotRule`.
Future<void> showReefAutoPilotPopover({
  required BuildContext context,
  required FerrisGameThemePalette palette,
  required Set<AutoPilotRuleKind> initialEnabledRules,
  required ValueChanged<AutoPilotRuleKind> onToggleRule,
}) {
  final Set<AutoPilotRuleKind> localEnabled =
      Set<AutoPilotRuleKind>.from(initialEnabledRules);
  return showDialog<void>(
    context: context,
    barrierColor: Colors.black.withValues(alpha: palette.isDark ? 0.56 : 0.36),
    builder: (BuildContext dialogCtx) {
      return StatefulBuilder(
        builder: (BuildContext ctx, StateSetter setLocalState) {
          return _ReefPopoverFrame(
            palette: palette,
            title: ReefFoundryConstants.labelAutoPilot,
            subtitle: 'Optional automation rules for your Sandbox reef.',
            leadingIcon: Icons.auto_fix_high_rounded,
            accentColor: ReefFoundryConstants.violetLineColor,
            children: <Widget>[
              for (final AutoPilotRuleKind rule in AutoPilotRuleKind.values)
                Padding(
                  padding: const EdgeInsets.only(bottom: 6.0),
                  child: Material(
                    color: Colors.transparent,
                    child: InkWell(
                      key: Key('reef_autopilot_rule_${rule.wireName}'),
                      borderRadius: BorderRadius.circular(10.0),
                      onTap: () {
                        setLocalState(() {
                          if (!localEnabled.remove(rule)) {
                            localEnabled.add(rule);
                          }
                        });
                        onToggleRule(rule);
                      },
                      child: Container(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 10.0,
                          vertical: 8.0,
                        ),
                        decoration: BoxDecoration(
                          color: localEnabled.contains(rule)
                              ? rule.accentColor.withValues(
                                  alpha: palette.isDark ? 0.18 : 0.14,
                                )
                              : palette.elevatedCardBg.withValues(alpha: 0.55),
                          borderRadius: BorderRadius.circular(10.0),
                        ),
                        child: Row(
                          children: <Widget>[
                            Icon(
                              rule.icon,
                              size: 17.0,
                              color: localEnabled.contains(rule)
                                  ? rule.accentColor
                                  : palette.secondaryText,
                            ),
                            const SizedBox(width: 9.0),
                            Expanded(
                              child: Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: <Widget>[
                                  Text(
                                    rule.title,
                                    style: TextStyle(
                                      fontFamily: _kFontFamilyRoboto,
                                      fontSize: 11.5,
                                      fontWeight: FontWeight.w700,
                                      color: palette.primaryText,
                                    ),
                                  ),
                                  const SizedBox(height: 1.5),
                                  Text(
                                    rule.description,
                                    style: TextStyle(
                                      fontFamily: _kFontFamilyRoboto,
                                      fontSize: 10.0,
                                      color: palette.secondaryText,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                            const SizedBox(width: 6.0),
                            Switch.adaptive(
                              value: localEnabled.contains(rule),
                              activeTrackColor:
                                  rule.accentColor.withValues(alpha: 0.55),
                              activeThumbColor: rule.accentColor,
                              onChanged: (_) {
                                setLocalState(() {
                                  if (!localEnabled.remove(rule)) {
                                    localEnabled.add(rule);
                                  }
                                });
                                onToggleRule(rule);
                              },
                            ),
                          ],
                        ),
                      ),
                    ),
                  ),
                ),
            ],
          );
        },
      );
    },
  );
}

/// Compact 4-bullet visual Strategy Guide popover explaining synergies,
/// combos, and Sea Urchin defense.
Future<void> showReefStrategyGuidePopover({
  required BuildContext context,
  required FerrisGameThemePalette palette,
}) {
  const List<({IconData icon, Color color, String title, String detail})> tips =
      <({IconData icon, Color color, String title, String detail})>[
    (
      icon: Icons.waves_rounded,
      color: ReefFoundryConstants.tealLineColor,
      title: 'Route Pearls into Ferris Cove',
      detail:
          'Drag across tiles to lay Currents from Clams into Ferris Cove. Pearls falling off the border fizzle for 0 Shells.',
    ),
    (
      icon: Icons.auto_awesome_rounded,
      color: ReefFoundryConstants.amberLineColor,
      title: 'Stack Combo Chains & Clusters',
      detail:
          'Link Clam → Coral → Prism for massive value boosts, place twin Corals or Prisms side-by-side (+20%), and place Geysers beside lanes to clear congestion & charge 2× Tidal Surges.',
    ),
    (
      icon: Icons.flare_rounded,
      color: ReefFoundryConstants.warningRoseColor,
      title: 'Defend Lanes with Sea Anemones',
      detail:
          'Anemones guard a 3×3 radius, converting drifting Sea Urchins into ×4 Golden Pearls and +${FerrisGameConstants.turretZapBonusSparks} Sparks.',
    ),
    (
      icon: Icons.timelapse_rounded,
      color: ReefFoundryConstants.coralLineColor,
      title: 'Beat Tide Runs with Weekly Draft Cards',
      detail:
          'Keep station queues below capacity before the amber → crimson countdown ring fills. Tap drafted cards in the bar to place them or Dredge boulders.',
    ),
  ];

  return showDialog<void>(
    context: context,
    barrierColor: Colors.black.withValues(alpha: palette.isDark ? 0.56 : 0.36),
    builder: (BuildContext dialogCtx) {
      return _ReefPopoverFrame(
        palette: palette,
        title: ReefFoundryConstants.labelStrategyGuide,
        subtitle: 'Four quick tactics for thriving reefs & deep Tide Runs.',
        leadingIcon: Icons.help_outline_rounded,
        accentColor: ReefFoundryConstants.coralLineColor,
        children: <Widget>[
          for (final tip in tips)
            Padding(
              padding: const EdgeInsets.only(bottom: 8.0),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: <Widget>[
                  Container(
                    width: 28.0,
                    height: 28.0,
                    alignment: Alignment.center,
                    decoration: BoxDecoration(
                      shape: BoxShape.circle,
                      color: tip.color.withValues(alpha: 0.16),
                    ),
                    child: Icon(tip.icon, size: 15.0, color: tip.color),
                  ),
                  const SizedBox(width: 10.0),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: <Widget>[
                        Text(
                          tip.title,
                          style: TextStyle(
                            fontFamily: _kFontFamilyRoboto,
                            fontSize: 12.0,
                            fontWeight: FontWeight.w700,
                            color: palette.primaryText,
                          ),
                        ),
                        const SizedBox(height: 1.5),
                        Text(
                          tip.detail,
                          style: TextStyle(
                            fontFamily: _kFontFamilyRoboto,
                            fontSize: 10.5,
                            height: 1.32,
                            color: palette.secondaryText,
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
        ],
      );
    },
  );
}

class _ReefPopoverFrame extends StatelessWidget {
  final FerrisGameThemePalette palette;
  final String title;
  final String subtitle;
  final IconData? leadingIcon;
  final FerrisSvgGlyph? leadingGlyph;
  final Color accentColor;
  final List<Widget> children;

  const _ReefPopoverFrame({
    required this.palette,
    required this.title,
    required this.subtitle,
    this.leadingIcon,
    this.leadingGlyph,
    required this.accentColor,
    required this.children,
  });

  @override
  Widget build(BuildContext context) {
    return Center(
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: _kPopoverMaxWidth),
        child: Material(
          color: Colors.transparent,
          child: Container(
            margin:
                const EdgeInsets.symmetric(horizontal: 16.0, vertical: 20.0),
            padding: const EdgeInsets.all(16.0),
            decoration: BoxDecoration(
              color: palette.cardBg,
              borderRadius: BorderRadius.circular(16.0),
              boxShadow: <BoxShadow>[
                BoxShadow(
                  color: Colors.black.withValues(alpha: 0.35),
                  blurRadius: 24.0,
                  offset: const Offset(0, 8),
                ),
              ],
            ),
            child: SingleChildScrollView(
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: <Widget>[
                  Row(
                    children: <Widget>[
                      Container(
                        width: 30.0,
                        height: 30.0,
                        alignment: Alignment.center,
                        decoration: BoxDecoration(
                          shape: BoxShape.circle,
                          color: accentColor.withValues(alpha: 0.16),
                        ),
                        child: leadingGlyph != null
                            ? FerrisSvgIcon(
                                glyph: leadingGlyph!,
                                size: 16.0,
                                color: accentColor,
                              )
                            : Icon(
                                leadingIcon ?? Icons.waves_rounded,
                                size: 16.0,
                                color: accentColor,
                              ),
                      ),
                      const SizedBox(width: 10.0),
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: <Widget>[
                            Text(
                              title,
                              style: TextStyle(
                                fontFamily: _kFontFamilyRoboto,
                                fontSize: 14.5,
                                fontWeight: FontWeight.w800,
                                color: palette.primaryText,
                              ),
                            ),
                            Text(
                              subtitle,
                              style: TextStyle(
                                fontFamily: _kFontFamilyRoboto,
                                fontSize: 10.5,
                                color: palette.secondaryText,
                              ),
                            ),
                          ],
                        ),
                      ),
                      IconButton(
                        tooltip: 'Close',
                        visualDensity: VisualDensity.compact,
                        icon: Icon(
                          Icons.close_rounded,
                          size: 18.0,
                          color: palette.secondaryText,
                        ),
                        onPressed: () => Navigator.of(context).pop(),
                      ),
                    ],
                  ),
                  const SizedBox(height: 12.0),
                  ...children,
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _PopoverActionButton extends StatelessWidget {
  final Key buttonKey;
  final String label;
  final IconData icon;
  final Color accentColor;
  final FerrisGameThemePalette palette;
  final bool filled;
  final VoidCallback onTap;

  const _PopoverActionButton({
    required this.buttonKey,
    required this.label,
    required this.icon,
    required this.accentColor,
    required this.palette,
    required this.filled,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final Color fg = filled ? const Color(0xFF140B09) : accentColor;
    return Material(
      key: buttonKey,
      color: filled
          ? accentColor
          : accentColor.withValues(alpha: palette.isDark ? 0.16 : 0.12),
      borderRadius: BorderRadius.circular(10.0),
      child: InkWell(
        borderRadius: BorderRadius.circular(10.0),
        onTap: onTap,
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 9.0),
          child: Row(
            mainAxisAlignment: MainAxisAlignment.center,
            children: <Widget>[
              Icon(icon, size: 15.0, color: fg),
              const SizedBox(width: 5.0),
              Flexible(
                child: Text(
                  label,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontFamily: _kFontFamilyRoboto,
                    fontSize: 11.5,
                    fontWeight: FontWeight.w800,
                    color: fg,
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
