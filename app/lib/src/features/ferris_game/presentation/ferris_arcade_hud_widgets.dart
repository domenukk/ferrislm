import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../../../core/constants/ferris_arcade_constants.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import 'ferris_hud_kit.dart';

part 'ferris_arcade_game_over_card.dart';

/// Typography for the Tide Dash & Parry score readouts.
abstract final class ArcadeScoreStyle {
  static const double scoreFontSize = 18.5;
  static const double bestFontSize = 11.5;
  static const double badgeFontSize = 11.0;
  static const double finalScoreFontSize = 34.0;
  static const List<FontFeature> digits = <FontFeature>[
    FontFeature.tabularFigures(),
  ];
}

/// Small circular countdown ring around an icon (power-ups, dash/parry cooldown).
class ArcadeRingGauge extends StatelessWidget {
  const ArcadeRingGauge({
    super.key,
    this.icon = Icons.circle,
    this.svgGlyph,
    required this.progress,
    required this.accent,
    required this.palette,
  });

  static const double _diameter = 22.0;
  static const double _strokeWidth = 2.2;
  static const double _iconSize = 12.5;

  final IconData icon;
  final FerrisSvgGlyph? svgGlyph;
  final double progress;
  final Color accent;
  final FerrisGameThemePalette palette;

  @override
  Widget build(BuildContext context) {
    final double safeProgress =
        (progress.isFinite ? progress : 0.0).clamp(0.0, 1.0);
    return SizedBox(
      width: _diameter,
      height: _diameter,
      child: Stack(
        alignment: Alignment.center,
        children: <Widget>[
          SizedBox(
            width: _diameter,
            height: _diameter,
            child: CircularProgressIndicator(
              value: safeProgress,
              strokeWidth: _strokeWidth,
              backgroundColor: palette.subtleBorder.withValues(alpha: 0.35),
              valueColor: AlwaysStoppedAnimation<Color>(accent),
            ),
          ),
          if (svgGlyph != null)
            FerrisSvgIcon(glyph: svgGlyph!, size: _iconSize, color: accent)
          else
            Icon(icon, size: _iconSize, color: accent),
        ],
      ),
    );
  }
}

/// Top HUD Bar for Tide Dash & Parry: Score, Best, Wave (`W1`..), Combo (`×12`),
/// Active Power-up Ring Gauges, Hearts + 3 Miss-Grace Pips (on BOTH desktop &
/// mobile), Tidal Dash cooldown ring, Sonic Claw Parry ring, and Reset.
class ArcadeTopHudBar extends StatelessWidget {
  const ArcadeTopHudBar({
    super.key,
    required this.palette,
    required this.currentScore,
    required this.bestScore,
    required this.isNewBest,
    required this.waveNumber,
    this.pearlsCaughtInWave,
    required this.waveArchetype,
    required this.catcherCombo,
    required this.comboMult,
    required this.feverSecRemaining,
    this.feverMaxDurationSec = FerrisArcadeConstants.feverDurationSec,
    required this.magnetSecRemaining,
    required this.slowMoSecRemaining,
    required this.bubbleAegisCharges,
    required this.lives,
    required this.gracePipsRemaining,
    required this.isCompactWidth,
    required this.snapCooldownRemaining,
    this.dashCooldownRemaining = 0.0,
    required this.isGameOver,
    this.isPaused = false,
    required this.onRestartRun,
    required this.onTriggerSnap,
    this.onTriggerDash,
  });

  final FerrisGameThemePalette palette;
  final int currentScore;
  final int bestScore;
  final bool isNewBest;
  final int waveNumber;
  final int? pearlsCaughtInWave;
  final TidepoolWaveArchetype waveArchetype;
  final int catcherCombo;
  final double comboMult;
  final double feverSecRemaining;
  final double feverMaxDurationSec;
  final double magnetSecRemaining;
  final double slowMoSecRemaining;
  final int bubbleAegisCharges;
  final int lives;
  final int gracePipsRemaining;
  final bool isCompactWidth;
  final double snapCooldownRemaining;
  final double dashCooldownRemaining;
  final bool isGameOver;
  final bool isPaused;
  final VoidCallback onRestartRun;
  final VoidCallback onTriggerSnap;
  final VoidCallback? onTriggerDash;

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final double maxWidth = constraints.hasBoundedWidth
            ? constraints.maxWidth
            : FerrisArcadeConstants.maxArenaWidth;
        final bool useTwoRowCompact =
            maxWidth < FerrisArcadeConstants.ultraCompactHudBreakpoint;

        if (useTwoRowCompact) {
          return Column(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Row(
                children: <Widget>[
                  Expanded(
                    child: Align(
                      alignment: Alignment.centerLeft,
                      child: FittedBox(
                        fit: BoxFit.scaleDown,
                        alignment: Alignment.centerLeft,
                        child: _buildScoreReadout(),
                      ),
                    ),
                  ),
                  const SizedBox(width: 4.0),
                  ..._buildActionButtons(isCompactWidth: true),
                ],
              ),
              const SizedBox(height: 4.0),
              Row(
                children: <Widget>[
                  Expanded(child: _buildVisualStatusRow()),
                  const SizedBox(width: 6.0),
                  Flexible(
                    flex: 0,
                    child: ConstrainedBox(
                      constraints: BoxConstraints(
                        maxWidth: math.max(64.0, maxWidth * 0.44),
                      ),
                      child: _buildShieldsPill(),
                    ),
                  ),
                ],
              ),
            ],
          );
        }

        final int actionCount = onTriggerDash != null ? 3 : 2;
        final double actionBtnsWidth =
            actionCount * FerrisArcadeConstants.hudActionBtnMinSize;
        final double flexiblePool =
            math.max(120.0, maxWidth - actionBtnsWidth - 20.0);
        final double maxScoreWidth = math.max(56.0, flexiblePool * 0.34);
        final double maxShieldsWidth = math.max(52.0, flexiblePool * 0.30);

        return Row(
          children: <Widget>[
            Flexible(
              flex: 0,
              child: ConstrainedBox(
                constraints: BoxConstraints(maxWidth: maxScoreWidth),
                child: FittedBox(
                  fit: BoxFit.scaleDown,
                  alignment: Alignment.centerLeft,
                  child: _buildScoreReadout(),
                ),
              ),
            ),
            SizedBox(width: isCompactWidth ? 5.0 : 8.0),
            Expanded(child: _buildVisualStatusRow()),
            SizedBox(width: isCompactWidth ? 4.0 : 6.0),
            Flexible(
              flex: 0,
              child: ConstrainedBox(
                constraints: BoxConstraints(maxWidth: maxShieldsWidth),
                child: _buildShieldsPill(),
              ),
            ),
            SizedBox(width: isCompactWidth ? 2.0 : 4.0),
            ..._buildActionButtons(isCompactWidth: isCompactWidth),
          ],
        );
      },
    );
  }

  Widget _buildScoreReadout() {
    final int safeScore = currentScore < 0 ? 0 : currentScore;
    final int safeBest = bestScore < 0 ? 0 : bestScore;
    final Color bestColor =
        isNewBest ? FerrisHudAccents.amber : palette.secondaryText;
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        const FerrisSvgIcon.shell(size: 15.0),
        const SizedBox(width: 4.0),
        Text(
          '$safeScore',
          key: const Key(FerrisArcadeConstants.scoreLabelKey),
          style: TextStyle(
            color: palette.primaryText,
            fontSize: ArcadeScoreStyle.scoreFontSize,
            fontWeight: FontWeight.w900,
            fontFeatures: ArcadeScoreStyle.digits,
          ),
        ),
        const SizedBox(width: 6.0),
        FerrisSvgIcon(
          glyph: FerrisSvgGlyph.trophyCup,
          size: 12.5,
          color: bestColor,
        ),
        const SizedBox(width: 3.0),
        Text(
          '$safeBest',
          key: const Key(FerrisArcadeConstants.bestLabelKey),
          style: TextStyle(
            color: bestColor,
            fontSize: ArcadeScoreStyle.bestFontSize,
            fontWeight: FontWeight.w700,
            fontFeatures: ArcadeScoreStyle.digits,
          ),
        ),
      ],
    );
  }

  Widget _buildVisualStatusRow() {
    final int safeScore = currentScore < 0 ? 0 : currentScore;
    final int? wavePearls = pearlsCaughtInWave;
    final double rawProgress = wavePearls != null
        ? (wavePearls.clamp(0, TidepoolWaveArchetype.pearlsPerWave) /
            TidepoolWaveArchetype.pearlsPerWave)
        : ((safeScore % TidepoolWaveArchetype.scorePerWave) /
            TidepoolWaveArchetype.scorePerWave);
    final double waveProgress = (rawProgress.isFinite
            ? rawProgress
            : FerrisArcadeConstants.minWaveProgressFraction)
        .clamp(FerrisArcadeConstants.minWaveProgressFraction, 1.0);
    final int safeWave = waveNumber < 1 ? 1 : waveNumber;
    final int safeCombo = catcherCombo < 0 ? 0 : catcherCombo;
    final bool hasFever = feverSecRemaining.isFinite && feverSecRemaining > 0.0;
    final Color waveColor =
        hasFever ? FerrisHudAccents.amber : waveArchetype.badgeAccent;

    return Align(
      alignment: Alignment.centerLeft,
      child: FittedBox(
        fit: BoxFit.scaleDown,
        alignment: Alignment.centerLeft,
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Container(
              padding:
                  const EdgeInsets.symmetric(horizontal: 5.5, vertical: 2.0),
              decoration: BoxDecoration(
                color: waveColor.withValues(alpha: 0.16),
                borderRadius: BorderRadius.circular(6.0),
              ),
              child: Text(
                'W$safeWave',
                key: const Key(FerrisArcadeConstants.waveLabelKey),
                style: TextStyle(
                  color: waveColor,
                  fontSize: ArcadeScoreStyle.badgeFontSize,
                  fontWeight: FontWeight.w900,
                  fontFeatures: ArcadeScoreStyle.digits,
                ),
              ),
            ),
            const SizedBox(width: 5.0),
            SizedBox(
              width: isCompactWidth
                  ? FerrisArcadeConstants.waveProgressBarCompactWidth
                  : FerrisArcadeConstants.waveProgressBarStandardWidth,
              height: FerrisArcadeConstants.waveProgressBarHeight,
              child: ClipRRect(
                borderRadius: BorderRadius.circular(999.0),
                child: LinearProgressIndicator(
                  value: waveProgress,
                  backgroundColor: palette.subtleBorder.withValues(alpha: 0.35),
                  valueColor: AlwaysStoppedAnimation<Color>(waveColor),
                ),
              ),
            ),
            if (safeCombo > 0) ...<Widget>[
              const SizedBox(width: 6.0),
              Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  FerrisSvgIcon.bolt(
                    size: 12.5,
                    color: hasFever
                        ? FerrisHudAccents.amber
                        : FerrisHudAccents.coral,
                  ),
                  const SizedBox(width: 2.0),
                  Text(
                    '×$safeCombo',
                    key: const Key(FerrisArcadeConstants.comboLabelKey),
                    style: TextStyle(
                      color: hasFever
                          ? FerrisHudAccents.amber
                          : FerrisHudAccents.coral,
                      fontSize: ArcadeScoreStyle.badgeFontSize,
                      fontWeight: FontWeight.w900,
                      fontFeatures: ArcadeScoreStyle.digits,
                    ),
                  ),
                ],
              ),
            ],
            ..._buildPowerUpRings(),
          ],
        ),
      ),
    );
  }

  List<Widget> _buildPowerUpRings() {
    final double safeFever =
        (feverSecRemaining.isFinite && feverSecRemaining > 0.0)
            ? feverSecRemaining
            : 0.0;
    final double safeFeverMax =
        (feverMaxDurationSec.isFinite && feverMaxDurationSec > 0.0)
            ? feverMaxDurationSec
            : FerrisArcadeConstants.feverDurationSec;
    final double safeMagnet =
        (magnetSecRemaining.isFinite && magnetSecRemaining > 0.0)
            ? magnetSecRemaining
            : 0.0;
    final double safeSlowMo =
        (slowMoSecRemaining.isFinite && slowMoSecRemaining > 0.0)
            ? slowMoSecRemaining
            : 0.0;
    return <Widget>[
      if (safeFever > 0.0) ...<Widget>[
        const SizedBox(width: 6.0),
        ArcadeRingGauge(
          icon: Icons.auto_awesome_rounded,
          svgGlyph: FerrisSvgGlyph.starXp,
          progress: (safeFever / safeFeverMax).clamp(0.0, 1.0),
          accent: FerrisHudAccents.amber,
          palette: palette,
        ),
      ],
      if (safeMagnet > 0.0) ...<Widget>[
        const SizedBox(width: 6.0),
        ArcadeRingGauge(
          icon: Icons.radar_rounded,
          svgGlyph: FerrisSvgGlyph.supernovaZoomies,
          progress: (safeMagnet / FerrisArcadeConstants.magnetDurationSec)
              .clamp(0.0, 1.0),
          accent: FerrisHudAccents.lagoon,
          palette: palette,
        ),
      ],
      if (safeSlowMo > 0.0) ...<Widget>[
        const SizedBox(width: 6.0),
        ArcadeRingGauge(
          icon: Icons.ac_unit_rounded,
          svgGlyph: FerrisSvgGlyph.crescentNap,
          progress: (safeSlowMo / FerrisArcadeConstants.slowMoDurationSec)
              .clamp(0.0, 1.0),
          accent: FerrisHudAccents.tide,
          palette: palette,
        ),
      ],
      if (bubbleAegisCharges > 0) ...<Widget>[
        const SizedBox(width: 6.0),
        ArcadeRingGauge(
          icon: Icons.shield_rounded,
          progress: 1.0,
          accent: FerrisHudAccents.lagoon,
          palette: palette,
        ),
      ],
    ];
  }

  /// Hearts + 3 Miss-Grace pips visible on BOTH desktop and mobile viewports.
  Widget _buildShieldsPill() {
    final int safeLives =
        lives.clamp(0, FerrisArcadeConstants.maxDisplayHeartSlots);
    final int totalHeartSlots = safeLives > FerrisArcadeConstants.maxLives
        ? safeLives
        : FerrisArcadeConstants.maxLives;
    final int safeGrace = gracePipsRemaining.clamp(
      0,
      FerrisArcadeConstants.missedPearlsPerShieldLoss,
    );
    return FittedBox(
      fit: BoxFit.scaleDown,
      child: Padding(
        key: const Key(FerrisArcadeConstants.shieldsPillKey),
        padding: EdgeInsets.symmetric(
          horizontal: isCompactWidth ? 3.0 : 5.0,
          vertical: 2.0,
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            ...List<Widget>.generate(totalHeartSlots, (i) {
              final bool alive = i < safeLives;
              return Padding(
                padding: EdgeInsets.only(left: i == 0 ? 0.0 : 2.5),
                child: FerrisSvgIcon.heart(
                  size: isCompactWidth
                      ? FerrisArcadeConstants.shieldIconSizeCompact
                      : FerrisArcadeConstants.shieldIconSizeStandard,
                  color: alive
                      ? FerrisHudAccents.rose
                      : palette.secondaryText.withValues(alpha: 0.35),
                ),
              );
            }),
            const SizedBox(width: 5.0),
            ...List<Widget>.generate(
              FerrisArcadeConstants.missedPearlsPerShieldLoss,
              (pipIdx) {
                final bool intact = pipIdx < safeGrace;
                return Padding(
                  padding: const EdgeInsets.only(left: 2.0),
                  child: Container(
                    width: FerrisArcadeConstants.gracePipDiameter,
                    height: FerrisArcadeConstants.gracePipDiameter,
                    decoration: BoxDecoration(
                      shape: BoxShape.circle,
                      color: intact
                          ? FerrisHudAccents.lagoon
                          : palette.secondaryText.withValues(alpha: 0.25),
                    ),
                  ),
                );
              },
            ),
          ],
        ),
      ),
    );
  }

  List<Widget> _buildActionButtons({required bool isCompactWidth}) {
    final double safeSnapCooldown =
        (snapCooldownRemaining.isFinite && snapCooldownRemaining > 0.0)
            ? snapCooldownRemaining
            : 0.0;
    final double snapReadiness = 1.0 -
        (safeSnapCooldown / FerrisArcadeConstants.snapCooldownSec)
            .clamp(0.0, 1.0);
    final bool snapReady = !isGameOver && !isPaused && safeSnapCooldown <= 0.0;

    final double safeDashCooldown =
        (dashCooldownRemaining.isFinite && dashCooldownRemaining > 0.0)
            ? dashCooldownRemaining
            : 0.0;
    final double dashReadiness = 1.0 -
        (safeDashCooldown / FerrisArcadeConstants.dashCooldownSec)
            .clamp(0.0, 1.0);
    final bool dashReady = !isGameOver && !isPaused && safeDashCooldown <= 0.0;

    const BoxConstraints actionConstraints = BoxConstraints(
      minWidth: FerrisArcadeConstants.hudActionBtnMinSize,
      minHeight: FerrisArcadeConstants.hudActionBtnMinSize,
    );
    final ButtonStyle actionStyle = IconButton.styleFrom(
      minimumSize: const Size(
        FerrisArcadeConstants.hudActionBtnMinSize,
        FerrisArcadeConstants.hudActionBtnMinSize,
      ),
      padding: EdgeInsets.zero,
      tapTargetSize: MaterialTapTargetSize.shrinkWrap,
    );
    final String dashMsg = dashReady
        ? (isCompactWidth
            ? FerrisArcadeConstants.dashReadyCompactTooltip
            : FerrisArcadeConstants.dashReadyTooltip)
        : (isPaused
            ? FerrisArcadeConstants.pausedTitle
            : FerrisArcadeConstants.dashCooldownTooltip);
    final String snapMsg = snapReady
        ? (isCompactWidth
            ? FerrisArcadeConstants.snapReadyCompactTooltip
            : FerrisArcadeConstants.snapReadyTooltip)
        : (isPaused
            ? FerrisArcadeConstants.pausedTitle
            : FerrisArcadeConstants.snapCooldownTooltip);

    return <Widget>[
      if (onTriggerDash != null)
        Semantics(
          container: true,
          button: true,
          enabled: dashReady,
          label: dashMsg,
          excludeSemantics: true,
          child: Tooltip(
            message: dashMsg,
            preferBelow: false,
            child: IconButton(
              key: const Key(FerrisArcadeConstants.dashButtonKey),
              padding: EdgeInsets.zero,
              constraints: actionConstraints,
              style: actionStyle,
              icon: safeDashCooldown > 0.0
                  ? ArcadeRingGauge(
                      icon: Icons.bolt_rounded,
                      progress: dashReadiness,
                      accent: palette.secondaryText.withValues(alpha: 0.65),
                      palette: palette,
                    )
                  : Icon(
                      Icons.bolt_rounded,
                      color: dashReady
                          ? FerrisHudAccents.amber
                          : palette.secondaryText,
                      size: 18.0,
                    ),
              onPressed: dashReady ? onTriggerDash : null,
            ),
          ),
        ),
      Semantics(
        container: true,
        button: true,
        enabled: snapReady,
        label: snapMsg,
        excludeSemantics: true,
        child: Tooltip(
          message: snapMsg,
          preferBelow: false,
          child: IconButton(
            key: const Key(FerrisArcadeConstants.snapButtonKey),
            padding: EdgeInsets.zero,
            constraints: actionConstraints,
            style: actionStyle,
            icon: safeSnapCooldown > 0.0
                ? ArcadeRingGauge(
                    svgGlyph: FerrisSvgGlyph.waveTide,
                    progress: snapReadiness,
                    accent: palette.secondaryText.withValues(alpha: 0.65),
                    palette: palette,
                  )
                : FerrisSvgIcon(
                    glyph: FerrisSvgGlyph.waveTide,
                    color: snapReady
                        ? FerrisHudAccents.lagoon
                        : palette.secondaryText,
                    size: 16.0,
                  ),
            onPressed: snapReady ? onTriggerSnap : null,
          ),
        ),
      ),
      Semantics(
        container: true,
        button: true,
        enabled: true,
        label: FerrisArcadeConstants.resetRunTooltip,
        excludeSemantics: true,
        child: Tooltip(
          message: FerrisArcadeConstants.resetRunTooltip,
          preferBelow: false,
          child: IconButton(
            key: const Key(FerrisArcadeConstants.resetRunButtonKey),
            padding: EdgeInsets.zero,
            constraints: actionConstraints,
            style: actionStyle,
            icon: FerrisSvgIcon(
              glyph: FerrisSvgGlyph.rotateCw,
              color: palette.secondaryText,
              size: 16.0,
            ),
            onPressed: onRestartRun,
          ),
        ),
      ),
    ];
  }
}

/// Floating on-screen directional controls for touch & accessible play.
class ArcadeDirectionButtons extends StatelessWidget {
  const ArcadeDirectionButtons({
    super.key,
    required this.palette,
    this.onMoveLeft,
    this.onMoveRight,
    this.onHoldLeftChanged,
    this.onHoldRightChanged,
    this.onDash,
    this.onParry,
    this.isDisabled = false,
  });

  final FerrisGameThemePalette palette;
  final VoidCallback? onMoveLeft;
  final VoidCallback? onMoveRight;
  final ValueChanged<bool>? onHoldLeftChanged;
  final ValueChanged<bool>? onHoldRightChanged;
  final VoidCallback? onDash;
  final VoidCallback? onParry;
  final bool isDisabled;

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: <Widget>[
        _ArcadeHoldDirectionButton(
          buttonKey: const Key(FerrisArcadeConstants.moveLeftButtonKey),
          tooltip: FerrisArcadeConstants.moveLeftTooltip,
          icon: Icons.arrow_back_ios_new_rounded,
          palette: palette,
          isDisabled: isDisabled,
          onAccessibleStep: onMoveLeft,
          onHoldChanged: onHoldLeftChanged,
        ),
        _ArcadeHoldDirectionButton(
          buttonKey: const Key(FerrisArcadeConstants.moveRightButtonKey),
          tooltip: FerrisArcadeConstants.moveRightTooltip,
          icon: Icons.arrow_forward_ios_rounded,
          palette: palette,
          isDisabled: isDisabled,
          onAccessibleStep: onMoveRight,
          onHoldChanged: onHoldRightChanged,
        ),
      ],
    );
  }
}

class _ArcadeHoldDirectionButton extends StatefulWidget {
  const _ArcadeHoldDirectionButton({
    required this.buttonKey,
    required this.tooltip,
    required this.icon,
    required this.palette,
    required this.isDisabled,
    this.onAccessibleStep,
    this.onHoldChanged,
  });

  final Key buttonKey;
  final String tooltip;
  final IconData icon;
  final FerrisGameThemePalette palette;
  final bool isDisabled;
  final VoidCallback? onAccessibleStep;
  final ValueChanged<bool>? onHoldChanged;

  @override
  State<_ArcadeHoldDirectionButton> createState() =>
      _ArcadeHoldDirectionButtonState();
}

class _ArcadeHoldDirectionButtonState
    extends State<_ArcadeHoldDirectionButton> {
  bool _handledByPointer = false;

  void _releasePointerFlag() {
    unawaited(
      Future<void>.microtask(() {
        _handledByPointer = false;
      }),
    );
  }

  void _handleAccessiblePress() {
    if (widget.isDisabled) return;
    if (_handledByPointer) {
      _handledByPointer = false;
      return;
    }
    final VoidCallback? step = widget.onAccessibleStep;
    if (step != null) {
      step();
      return;
    }
    final ValueChanged<bool>? hold = widget.onHoldChanged;
    if (hold != null) {
      hold(true);
      hold(false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final bool canInteract = !widget.isDisabled &&
        (widget.onHoldChanged != null || widget.onAccessibleStep != null);
    const BoxConstraints controlConstraints = BoxConstraints.tightFor(
      width: FerrisArcadeConstants.directionButtonControlSize,
      height: FerrisArcadeConstants.directionButtonControlSize,
    );

    return Listener(
      onPointerDown: (_) {
        if (!canInteract) return;
        final ValueChanged<bool>? hold = widget.onHoldChanged;
        if (hold != null) {
          _handledByPointer = true;
          hold(true);
        }
      },
      onPointerUp: (_) {
        if (widget.onHoldChanged != null) {
          widget.onHoldChanged!(false);
          _releasePointerFlag();
        }
      },
      onPointerCancel: (_) {
        if (widget.onHoldChanged != null) {
          widget.onHoldChanged!(false);
          _handledByPointer = false;
        }
      },
      child: Container(
        decoration: BoxDecoration(
          shape: BoxShape.circle,
          color: widget.palette.cardBg.withValues(alpha: 0.62),
        ),
        child: IconButton(
          key: widget.buttonKey,
          tooltip: widget.tooltip,
          padding: EdgeInsets.zero,
          constraints: controlConstraints,
          icon: Icon(
            widget.icon,
            color: canInteract
                ? widget.palette.primaryText
                : widget.palette.secondaryText.withValues(alpha: 0.45),
            size: FerrisArcadeConstants.directionButtonSize,
          ),
          onPressed: canInteract ? _handleAccessiblePress : null,
        ),
      ),
    );
  }
}
