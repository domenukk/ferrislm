import 'package:flutter/material.dart';

import '../../../core/constants/ferris_sanctuary_care_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import 'ferris_hud_kit.dart';

const List<FontFeature> _sanctuaryDigits = <FontFeature>[
  FontFeature.tabularFigures(),
];

/// Crisp bespoke vector Kelp Leaf & Sea Pearl icon for Cozy Den's `Snack` action
/// (replacing the legacy blank rounded-square biscuit blob).
class KelpPearlSnackIcon extends StatelessWidget {
  final double size;
  final Color color;

  const KelpPearlSnackIcon({
    super.key,
    required this.size,
    required this.color,
  });

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      width: size,
      height: size,
      child: CustomPaint(
        painter: _KelpPearlSnackPainter(color: color),
      ),
    );
  }
}

class _KelpPearlSnackPainter extends CustomPainter {
  final Color color;

  const _KelpPearlSnackPainter({required this.color});

  static final Paint _fill = Paint()..style = PaintingStyle.fill;
  static final Paint _stroke = Paint()
    ..style = PaintingStyle.stroke
    ..strokeCap = StrokeCap.round
    ..strokeJoin = StrokeJoin.round;
  static final Path _path = Path();

  @override
  void paint(Canvas canvas, Size s) {
    final double w = s.width;
    final double h = s.height;
    final double sw = (s.shortestSide * 0.105).clamp(1.2, 2.2);

    // Curved swaying kelp leaf frond cradling the pearl
    _path
      ..reset()
      ..moveTo(w * 0.16, h * 0.84)
      ..cubicTo(w * 0.10, h * 0.48, w * 0.28, h * 0.18, w * 0.72, h * 0.14)
      ..cubicTo(w * 0.56, h * 0.36, w * 0.42, h * 0.62, w * 0.16, h * 0.84)
      ..close();
    canvas.drawPath(_path, _fill..color = color.withValues(alpha: 0.28));
    canvas.drawPath(
      _path,
      _stroke
        ..color = color
        ..strokeWidth = sw,
    );

    // Leaf midrib vein
    _path
      ..reset()
      ..moveTo(w * 0.20, h * 0.80)
      ..quadraticBezierTo(w * 0.34, h * 0.48, w * 0.60, h * 0.24);
    canvas.drawPath(
      _path,
      _stroke
        ..color = color
        ..strokeWidth = sw * 0.75,
    );

    // Luminous sea pearl nestled in the kelp frond
    final Offset pearlCenter = Offset(w * 0.66, h * 0.64);
    final double pearlR = w * 0.21;
    canvas.drawCircle(
      pearlCenter,
      pearlR,
      _fill..color = color.withValues(alpha: 0.90),
    );
    canvas.drawCircle(
      pearlCenter,
      pearlR,
      _stroke
        ..color = Colors.white.withValues(alpha: 0.65)
        ..strokeWidth = sw * 0.65,
    );
    canvas.drawCircle(
      pearlCenter + Offset(-pearlR * 0.32, -pearlR * 0.32),
      pearlR * 0.30,
      _fill..color = Colors.white.withValues(alpha: 0.92),
    );
  }

  @override
  bool shouldRepaint(covariant _KelpPearlSnackPainter oldDelegate) =>
      oldDelegate.color != color;
}

/// Individual vital indicator progress bar with vector SVG glyph, percentage label, and glowing fill.
class SanctuaryVitalIndicatorBar extends StatelessWidget {
  const SanctuaryVitalIndicatorBar({
    super.key,
    required this.palette,
    this.icon = Icons.circle,
    this.svgGlyph,
    required this.label,
    required this.tooltip,
    required this.progress,
    required this.color,
    this.widgetKey,
  });

  final FerrisGameThemePalette palette;
  final IconData icon;
  final FerrisSvgGlyph? svgGlyph;
  final String label;
  final String tooltip;
  final double progress;
  final Color color;
  final Key? widgetKey;

  Widget _buildHeaderRow() {
    return Row(
      children: <Widget>[
        if (svgGlyph != null)
          FerrisSvgIcon(
            glyph: svgGlyph!,
            size: FerrisSanctuaryCareConstants.vitalIconSize,
            color: color,
          )
        else
          Icon(
            icon,
            size: FerrisSanctuaryCareConstants.vitalIconSize,
            color: color,
          ),
        const SizedBox(width: 4.0),
        Expanded(
          child: Text(
            label,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: FerrisHudStyle.text(
              size: FerrisHudStyle.fontTiny,
              weight: FontWeight.w700,
              color: palette.primaryText,
            ).copyWith(fontFeatures: _sanctuaryDigits),
          ),
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final double clamped = progress.clamp(0.0, 1.0);
    return Tooltip(
      message: tooltip,
      child: SizedBox(
        key: widgetKey,
        width: FerrisSanctuaryCareConstants.vitalCardWidth,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            _buildHeaderRow(),
            const SizedBox(height: 4.0),
            ClipRRect(
              borderRadius: BorderRadius.circular(
                FerrisSanctuaryCareConstants.vitalBarRadius,
              ),
              child: SizedBox(
                height: FerrisSanctuaryCareConstants.vitalBarHeight,
                width: double.infinity,
                child: Stack(
                  children: <Widget>[
                    ColoredBox(
                      color: color.withValues(alpha: 0.18),
                      child: const SizedBox.expand(),
                    ),
                    FractionallySizedBox(
                      widthFactor: clamped.clamp(0.06, 1.0),
                      child: DecoratedBox(
                        decoration: BoxDecoration(
                          color: color,
                          borderRadius: BorderRadius.circular(
                            FerrisSanctuaryCareConstants.vitalBarRadius,
                          ),
                        ),
                        child: const SizedBox.expand(),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

/// Top HUD banner for Cozy Den: Unified Active Pose, No-Dancing toggle,
/// micro-labeled `Bond 0/3`, Care Streak, micro-labeled `Mood ×2.0`,
/// and the 3 Vital Bars (Mood, Energy, Lv.XP).
class SanctuaryVitalsHudBar extends StatelessWidget {
  const SanctuaryVitalsHudBar({
    super.key,
    required this.palette,
    required this.game,
    required this.activePose,
    required this.careStreak,
    this.onToggleNoDancing,
  });

  final FerrisGameThemePalette palette;
  final FerrisGameState game;
  final FerrisCompanionPose activePose;
  final int careStreak;
  final VoidCallback? onToggleNoDancing;

  static String _unifiedPoseLabel(FerrisCompanionPose pose) => switch (pose) {
        FerrisCompanionPose.chill => 'Chill',
        FerrisCompanionPose.still => 'No Dancing',
        FerrisCompanionPose.cuddle => 'Cuddle',
        FerrisCompanionPose.feast => 'Snack',
        FerrisCompanionPose.nap => 'Nap',
        FerrisCompanionPose.rave => 'Rave',
        FerrisCompanionPose.zoomies => 'Zoomies',
      };

  Widget _buildDancingTogglePill() {
    final bool isStill = activePose == FerrisCompanionPose.still;
    final Color fg =
        isStill ? ThemeConstants.rustAccentGlow : palette.secondaryText;
    return Tooltip(
      message: FerrisSanctuaryCareConstants.noDancingLabel,
      child: GestureDetector(
        key: const Key(FerrisSanctuaryCareConstants.noDancingToggleKey),
        onTap: onToggleNoDancing,
        behavior: HitTestBehavior.opaque,
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 6.0, vertical: 2.5),
          decoration: BoxDecoration(
            color: isStill
                ? ThemeConstants.rustAccentGlow.withValues(alpha: 0.16)
                : Colors.transparent,
            borderRadius: BorderRadius.circular(999.0),
          ),
          child: FerrisSvgIcon(
            glyph:
                isStill ? FerrisSvgGlyph.noDancing : FerrisSvgGlyph.dancingOn,
            size: 13.0,
            color: fg,
          ),
        ),
      ),
    );
  }

  Widget _buildTopMetricsRow(FerrisShellColorVariant? nextBondShell) {
    final String bondText = nextBondShell != null
        ? 'Bond ${game.petInteractionsCount}/${nextBondShell.petUnlockThreshold}'
        : 'Bond ${game.petInteractionsCount}';
    final String moodBoostText =
        'Mood ×${game.effectiveFoundryMultiplier.toStringAsFixed(1)}';
    return FittedBox(
      fit: BoxFit.scaleDown,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Text(
            _unifiedPoseLabel(activePose),
            style: FerrisHudStyle.text(
              size: FerrisHudStyle.fontSmall,
              weight: FontWeight.w700,
              color: palette.primaryText,
            ),
          ),
          const SizedBox(width: FerrisSanctuaryCareConstants.hudItemGap),
          _buildDancingTogglePill(),
          const SizedBox(width: FerrisSanctuaryCareConstants.hudItemGap),
          FerrisHudStat(
            key: const Key(FerrisSanctuaryCareConstants.bondCounterKey),
            svgGlyph: FerrisSvgGlyph.cuddleHeart,
            color: FerrisHudAccents.rose,
            value: bondText,
            tooltip: FerrisSanctuaryCareConstants.bondTooltip,
            textColor: palette.primaryText,
          ),
          if (careStreak >= 2) ...<Widget>[
            const SizedBox(width: FerrisSanctuaryCareConstants.hudItemGap),
            FerrisHudStat(
              key: const Key(FerrisSanctuaryCareConstants.comboStreakKey),
              svgGlyph: FerrisSvgGlyph.spark,
              color: FerrisHudAccents.amber,
              value: '×$careStreak',
              tooltip: FerrisSanctuaryCareConstants.comboStreakTooltip,
              textColor: palette.primaryText,
            ),
          ],
          const SizedBox(width: FerrisSanctuaryCareConstants.hudItemGap),
          FerrisHudStat(
            key: const Key(FerrisSanctuaryCareConstants.synergyYieldKey),
            svgGlyph: FerrisSvgGlyph.waveTide,
            color: FerrisHudAccents.tide,
            value: moodBoostText,
            tooltip: FerrisSanctuaryCareConstants.yieldTooltip,
            textColor: palette.secondaryText,
          ),
          if (game.overclockTicksRemaining > 0) ...<Widget>[
            const SizedBox(width: FerrisSanctuaryCareConstants.hudItemGap),
            FerrisHudStat(
              key: const Key(FerrisSanctuaryCareConstants.overclockKey),
              svgGlyph: FerrisSvgGlyph.energyBolt,
              color: FerrisHudAccents.lagoon,
              value: FerrisSanctuaryCareConstants.overclockLabel(
                game.overclockTicksRemaining,
              ),
              tooltip: FerrisSanctuaryCareConstants.overclockTooltip,
              textColor: palette.primaryText,
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildVitalBarsRow({
    required Color moodColor,
    required Color energyColor,
    required Color xpColor,
  }) {
    return FittedBox(
      fit: BoxFit.scaleDown,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          SanctuaryVitalIndicatorBar(
            widgetKey: const Key(FerrisSanctuaryCareConstants.vitalMoodKey),
            palette: palette,
            svgGlyph: FerrisSvgGlyph.moodHeart,
            label:
                'Mood ${FerrisSanctuaryCareConstants.moodLabel(game.happiness)}',
            tooltip: FerrisSanctuaryCareConstants.moodTooltip,
            progress: game.happiness,
            color: moodColor,
          ),
          const SizedBox(width: FerrisSanctuaryCareConstants.hudItemGap),
          SanctuaryVitalIndicatorBar(
            widgetKey: const Key(FerrisSanctuaryCareConstants.vitalEnergyKey),
            palette: palette,
            svgGlyph: FerrisSvgGlyph.energyBolt,
            label:
                'Energy ${FerrisSanctuaryCareConstants.energyLabel(game.energy)}',
            tooltip: FerrisSanctuaryCareConstants.energyTooltip,
            progress: game.energy,
            color: energyColor,
          ),
          const SizedBox(width: FerrisSanctuaryCareConstants.hudItemGap),
          SanctuaryVitalIndicatorBar(
            widgetKey: const Key(FerrisSanctuaryCareConstants.vitalXpKey),
            palette: palette,
            svgGlyph: FerrisSvgGlyph.starXp,
            label: FerrisSanctuaryCareConstants.xpLabel(
              game.level,
              game.levelProgress,
            ),
            tooltip: FerrisSanctuaryCareConstants.xpTooltip,
            progress: game.levelProgress,
            color: xpColor,
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final bool isRave = activePose == FerrisCompanionPose.rave;
    final Color moodColor = isRave
        ? FerrisSanctuaryCareConstants.laserMagenta
        : FerrisHudAccents.coral;
    final Color energyColor = isRave
        ? FerrisSanctuaryCareConstants.sunburstGold
        : FerrisHudAccents.amber;
    final Color xpColor = isRave
        ? FerrisSanctuaryCareConstants.electricCyan
        : FerrisHudAccents.lagoon;

    FerrisShellColorVariant? nextBondShell;
    for (final s in FerrisShellColorVariant.values) {
      if (s.petUnlockThreshold > game.petInteractionsCount &&
          !game.unlockedShellColors.contains(s)) {
        nextBondShell = s;
        break;
      }
    }

    return Padding(
      padding: const EdgeInsets.symmetric(
        vertical: FerrisSanctuaryCareConstants.hudPaddingV,
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          _buildTopMetricsRow(nextBondShell),
          const SizedBox(height: FerrisSanctuaryCareConstants.hudRowGap),
          _buildVitalBarsRow(
            moodColor: moodColor,
            energyColor: energyColor,
            xpColor: xpColor,
          ),
        ],
      ),
    );
  }
}

/// Bottom Care Action Dock: 5 unified actions (`Cuddle`, `Snack`, `Nap`, `Rave`, `Zoomies`)
/// with bespoke Kelp & Pearl Snack vector art, cooldown timers, and keyboard focus outlines.
class SanctuaryCareDock extends StatelessWidget {
  const SanctuaryCareDock({
    super.key,
    required this.palette,
    required this.game,
    required this.activePose,
    required this.selectedDockIndex,
    required this.onSelectDockIndex,
    required this.onTriggerCareAction,
  });

  final FerrisGameThemePalette palette;
  final FerrisGameState game;
  final FerrisCompanionPose activePose;
  final int selectedDockIndex;
  final ValueChanged<int> onSelectDockIndex;
  final ValueChanged<FerrisCompanionAction> onTriggerCareAction;

  static const Map<FerrisCompanionAction, String> _actionEffects =
      <FerrisCompanionAction, String>{
    FerrisCompanionAction.petHead: '+Mood',
    FerrisCompanionAction.feedRustTreat: '+Mood',
    FerrisCompanionAction.powerNap: '+Rest',
    FerrisCompanionAction.crabRaveParty: '+Party',
    FerrisCompanionAction.supernovaHarmony: '+Surge',
  };

  static const Map<FerrisCompanionAction, FerrisCompanionPose> _actionToPose =
      <FerrisCompanionAction, FerrisCompanionPose>{
    FerrisCompanionAction.petHead: FerrisCompanionPose.cuddle,
    FerrisCompanionAction.feedRustTreat: FerrisCompanionPose.feast,
    FerrisCompanionAction.powerNap: FerrisCompanionPose.nap,
    FerrisCompanionAction.crabRaveParty: FerrisCompanionPose.rave,
    FerrisCompanionAction.supernovaHarmony: FerrisCompanionPose.zoomies,
  };

  static const Map<FerrisCompanionAction, FerrisSvgGlyph> _actionGlyphs =
      <FerrisCompanionAction, FerrisSvgGlyph>{
    FerrisCompanionAction.petHead: FerrisSvgGlyph.cuddleHeart,
    FerrisCompanionAction.feedRustTreat: FerrisSvgGlyph.kelpSnack,
    FerrisCompanionAction.powerNap: FerrisSvgGlyph.crescentNap,
    FerrisCompanionAction.crabRaveParty: FerrisSvgGlyph.raveDisco,
    FerrisCompanionAction.supernovaHarmony: FerrisSvgGlyph.supernovaZoomies,
  };

  static const Map<FerrisCompanionAction, FerrisSvgGlyph> _effectGlyphs =
      <FerrisCompanionAction, FerrisSvgGlyph>{
    FerrisCompanionAction.petHead: FerrisSvgGlyph.moodHeart,
    FerrisCompanionAction.feedRustTreat: FerrisSvgGlyph.moodHeart,
    FerrisCompanionAction.powerNap: FerrisSvgGlyph.energyBolt,
    FerrisCompanionAction.crabRaveParty: FerrisSvgGlyph.starXp,
    FerrisCompanionAction.supernovaHarmony: FerrisSvgGlyph.energyBolt,
  };

  String _resolveStatusText({
    required FerrisCompanionAction action,
    required bool isCooling,
    required Duration cooldownLeft,
    required bool hasEnergy,
  }) {
    final String effectTag = _actionEffects[action] ?? '';
    if (isCooling) {
      return '$effectTag · ${FerrisSanctuaryCareConstants.cooldownLeft(cooldownLeft)}';
    }
    if (!hasEnergy) {
      return '$effectTag · ${FerrisSanctuaryCareConstants.lowEnergy}';
    }
    if (action.tokenCost > 0) {
      return '$effectTag · ${FerrisSanctuaryCareConstants.pearlCost(action.tokenCost)}';
    }
    return effectTag;
  }

  Widget _buildDockCircleIcon({
    required FerrisCompanionAction action,
    required bool isSelected,
    required bool isFocused,
    required bool canAfford,
  }) {
    final double buttonSize = isSelected
        ? FerrisSanctuaryCareConstants.dockButtonSelectedSize
        : FerrisSanctuaryCareConstants.dockButtonIdleSize;
    final double glyphSize = isSelected
        ? FerrisSanctuaryCareConstants.dockIconSelectedSize
        : FerrisSanctuaryCareConstants.dockIconIdleSize;
    final Color baseIconColor =
        isSelected ? action.accentColor : palette.secondaryText;
    final Color iconColor = canAfford
        ? baseIconColor
        : baseIconColor.withValues(
            alpha: FerrisSanctuaryCareConstants.dockDimmedAlpha,
          );
    return AnimatedContainer(
      duration: const Duration(
        milliseconds: FerrisSanctuaryCareConstants.dockAnimDurationMs,
      ),
      width: buttonSize,
      height: buttonSize,
      alignment: Alignment.center,
      decoration: BoxDecoration(
        shape: BoxShape.circle,
        color: isSelected
            ? action.accentColor.withValues(
                alpha: FerrisSanctuaryCareConstants.dockGlowSelectedAlpha,
              )
            : palette.cardBg.withValues(alpha: 0.65),
        border: (isSelected || isFocused)
            ? Border.all(
                color: isSelected ? action.accentColor : palette.accentBorder,
                width: FerrisSanctuaryCareConstants.dockBorderSelectedWidth,
              )
            : null,
      ),
      child: action == FerrisCompanionAction.feedRustTreat
          ? KelpPearlSnackIcon(size: glyphSize, color: iconColor)
          : FerrisSvgIcon(
              glyph: _actionGlyphs[action] ?? FerrisSvgGlyph.cuddleHeart,
              size: glyphSize,
              color: iconColor,
            ),
    );
  }

  Widget _buildStatusRow({
    required FerrisCompanionAction action,
    required String statusText,
    required Color effectiveCostColor,
    required bool showShellSvg,
  }) {
    final FerrisSvgGlyph? effectGlyph = _effectGlyphs[action];
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        if (effectGlyph != null) ...<Widget>[
          FerrisSvgIcon(
            glyph: effectGlyph,
            size: 8.5,
            color: effectiveCostColor,
          ),
          const SizedBox(width: 2.0),
        ],
        Text(
          statusText,
          style: FerrisHudStyle.text(
            size: FerrisSanctuaryCareConstants.dockCostFontSize,
            weight: FontWeight.w500,
            color: effectiveCostColor,
          ).copyWith(fontFeatures: _sanctuaryDigits),
        ),
        if (showShellSvg) ...<Widget>[
          const SizedBox(width: 2.5),
          FerrisSvgIcon(
            glyph: FerrisSvgGlyph.shell,
            size: 10.5,
            color: effectiveCostColor,
          ),
        ],
      ],
    );
  }

  Widget _buildDockActionButton(FerrisCompanionAction action) {
    final int actionIndex = FerrisCompanionAction.values.indexOf(action);
    final bool isFocused = selectedDockIndex == actionIndex;
    final bool isSelected = activePose == _actionToPose[action];
    final Duration cooldownLeft = game.careCooldownRemaining(
      action,
      DateTime.now().millisecondsSinceEpoch,
    );
    final bool isCooling = cooldownLeft > Duration.zero;
    final bool hasEnergy = game.canPerformCareAction(action);
    final bool canAfford =
        (game.computeTokens >= action.tokenCost) && hasEnergy && !isCooling;
    final String statusText = _resolveStatusText(
      action: action,
      isCooling: isCooling,
      cooldownLeft: cooldownLeft,
      hasEnergy: hasEnergy,
    );
    final Color effectiveCostColor = isCooling
        ? (palette.isDark
            ? FerrisSanctuaryCareConstants.cooldownSublabelDark
            : FerrisSanctuaryCareConstants.cooldownSublabelLight)
        : (canAfford
            ? palette.secondaryText
            : palette.secondaryText.withValues(
                alpha: FerrisSanctuaryCareConstants.dockSublabelDimmedAlpha,
              ));
    final bool showShellSvg = action.tokenCost > 0 && !isCooling && hasEnergy;
    return _buildDockGestureWrapper(
      action: action,
      actionIndex: actionIndex,
      isSelected: isSelected,
      isFocused: isFocused,
      canAfford: canAfford,
      statusText: statusText,
      effectiveCostColor: effectiveCostColor,
      showShellSvg: showShellSvg,
    );
  }

  Widget _buildDockGestureWrapper({
    required FerrisCompanionAction action,
    required int actionIndex,
    required bool isSelected,
    required bool isFocused,
    required bool canAfford,
    required String statusText,
    required Color effectiveCostColor,
    required bool showShellSvg,
  }) {
    return Tooltip(
      message: '${action.label} — ${action.subtitle}',
      child: GestureDetector(
        key: Key(
          '${FerrisSanctuaryCareConstants.careActionKeyPrefix}${action.wireName}',
        ),
        onTap: () {
          onSelectDockIndex(actionIndex);
          onTriggerCareAction(action);
        },
        child: FittedBox(
          fit: BoxFit.scaleDown,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              _buildDockCircleIcon(
                action: action,
                isSelected: isSelected,
                isFocused: isFocused,
                canAfford: canAfford,
              ),
              const SizedBox(height: FerrisSanctuaryCareConstants.dockLabelGap),
              Text(
                action.label,
                style: FerrisHudStyle.text(
                  size: FerrisHudStyle.fontTiny,
                  weight: isSelected ? FontWeight.w700 : FontWeight.w600,
                  color: isSelected ? action.accentColor : palette.primaryText,
                ),
              ),
              _buildStatusRow(
                action: action,
                statusText: statusText,
                effectiveCostColor: effectiveCostColor,
                showShellSvg: showShellSvg,
              ),
            ],
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      height: FerrisSanctuaryCareConstants.dockHeight,
      child: Center(
        child: FittedBox(
          fit: BoxFit.scaleDown,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              for (final action in FerrisCompanionAction.values)
                Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 8.0),
                  child: _buildDockActionButton(action),
                ),
            ],
          ),
        ),
      ),
    );
  }
}
