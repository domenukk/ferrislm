import 'dart:async';
import 'package:flutter/material.dart';

import '../../../core/constants/theme_constants.dart';
import 'ferris_multiverse_svg_painter.dart';

/// Animation, pacing, level-up, and evolution constants for Pocket Crabs (`L156.E.4`).
abstract final class PocketBattleAnimationConstants {
  const PocketBattleAnimationConstants._();

  static const Duration turnDelay = Duration(milliseconds: 480);
  static const Duration turnCompletionDelay = Duration(milliseconds: 480);
  static const Duration attackFxDuration = Duration(milliseconds: 340);
  static const Duration morphDuration = Duration(milliseconds: 400);
  static const Duration morphCompletionDelay = Duration(milliseconds: 900);

  static const double neutralTypeMultiplier = 1.0;
  static const int stage2EvolutionLevel = 10;
  static const int stage3EvolutionLevel = 20;
  static const int baseLevelUpHpBoost = 8;
  static const int minXpShare = 6;
  static const int maxCreatureLevel = 99;

  static const double dialogBorderWidth = 3.0;
  static const Color lcdBgColor = Color(0xFFEFF8E0);
  static const Color lcdInkColor = Color(0xFF101810);
  static const Color overlayDimColor = Color(0xB3101810);

  static const String levelUpTitle = 'LEVEL UP!';
  static const String evolutionQueryPrefix = 'WHAT? ';
  static const String evolutionQuerySuffix = ' IS EVOLVING!';
  static const String congratsPrefix = 'CONGRATULATIONS! ';
  static const String congratsMiddle = ' EVOLVED INTO ';
  static const String congratsSuffix = '!';
  static const String dismissButtonLabel = '[A] CONTINUE';
  static const String skipMorphButtonLabel = '[A] ADVANCE';

  // Responsive touch target & sizing metrics (>= 36dp touch accessibility)
  static const double minTouchTargetHeight = 36.0;
  static const double dismissButtonMinWidth = 120.0;
  static const double evolutionMascotSize = 140.0;
  static const double levelUpDialogMaxWidth = 360.0;
}

/// Widget keys for deterministic testing of battle feel elements (`L156.E.4`).
abstract final class PocketBattleAnimationKeys {
  const PocketBattleAnimationKeys._();

  static const Key levelUpDialog = Key('pocket_level_up_dialog');
  static const Key levelUpBanner = Key('pocket_level_up_banner');
  static const Key levelUpDismissButton = Key('pocket_level_up_dismiss_button');
  static const Key evolutionScene = Key('pocket_evolution_scene');
  static const Key evolutionDismissButton =
      Key('pocket_evolution_dismiss_button');
}

/// Turn execution phase for paced combat sequencing (`L156.E.4`).
enum PocketBattleTurnPhase {
  idle,
  playerAttack,
  turnPause,
  enemyAttack;

  bool get isTurnInProgress => this != idle;
}

/// Immutable record of level up progression and stat deltas (`L156.E.4`).
@immutable
class PocketLevelUpStats {
  const PocketLevelUpStats({
    required this.species,
    required this.oldLevel,
    required this.newLevel,
    required this.hpDelta,
    required this.atkDelta,
    required this.defDelta,
    required this.spdDelta,
  });

  final MultiverseFerrisId species;
  final int oldLevel;
  final int newLevel;
  final int hpDelta;
  final int atkDelta;
  final int defDelta;
  final int spdDelta;

  String get levelSpanText => 'Lv. $oldLevel -> Lv. $newLevel';

  String get statDeltasLine =>
      'HP: +$hpDelta | ATK: +$atkDelta | DEF: +$defDelta | SPD: +$spdDelta';

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is PocketLevelUpStats &&
          species == other.species &&
          oldLevel == other.oldLevel &&
          newLevel == other.newLevel &&
          hpDelta == other.hpDelta &&
          atkDelta == other.atkDelta &&
          defDelta == other.defDelta &&
          spdDelta == other.spdDelta;

  @override
  int get hashCode => Object.hash(
        species,
        oldLevel,
        newLevel,
        hpDelta,
        atkDelta,
        defDelta,
        spdDelta,
      );
}

/// Immutable record of an evolution event (`L156.E.4`).
@immutable
class PocketEvolutionEvent {
  const PocketEvolutionEvent({
    required this.species,
    required this.oldStage,
    required this.newStage,
  });

  final MultiverseFerrisId species;
  final int oldStage;
  final int newStage;

  String get oldName => species.stageNameFor(oldStage);
  String get newName => species.stageNameFor(newStage);

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is PocketEvolutionEvent &&
          species == other.species &&
          oldStage == other.oldStage &&
          newStage == other.newStage;

  @override
  int get hashCode => Object.hash(species, oldStage, newStage);
}

/// Banner displaying level-up details and stat deltas (`L156.E.4`).
class PocketLevelUpBanner extends StatelessWidget {
  const PocketLevelUpBanner({
    super.key,
    required this.stats,
  });

  final PocketLevelUpStats stats;

  Widget _buildStatChip(String label, int delta) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 6.0, vertical: 3.0),
      decoration: BoxDecoration(
        color: PocketBattleAnimationConstants.lcdBgColor,
        border: Border.all(
          color: PocketBattleAnimationConstants.lcdInkColor,
          width: 1.2,
        ),
        borderRadius: BorderRadius.circular(3.0),
      ),
      child: Text(
        '$label +$delta',
        style: const TextStyle(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          fontSize: 9.6,
          fontWeight: FontWeight.w800,
          color: PocketBattleAnimationConstants.lcdInkColor,
          letterSpacing: 0.2,
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Container(
      key: PocketBattleAnimationKeys.levelUpBanner,
      padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 8.0),
      decoration: BoxDecoration(
        color: PocketBattleAnimationConstants.lcdBgColor,
        border: Border.all(
          color: PocketBattleAnimationConstants.lcdInkColor,
          width: PocketBattleAnimationConstants.dialogBorderWidth,
        ),
        borderRadius: BorderRadius.circular(4.0),
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Text(
            stats.species.displayName,
            textAlign: TextAlign.center,
            style: const TextStyle(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: 10.5,
              fontWeight: FontWeight.w800,
              color: Color(0xFF15803D),
              letterSpacing: 0.4,
            ),
          ),
          const SizedBox(height: 2.0),
          Text(
            '${PocketBattleAnimationConstants.levelUpTitle} ${stats.levelSpanText}',
            textAlign: TextAlign.center,
            style: const TextStyle(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: 12.0,
              fontWeight: FontWeight.w900,
              color: PocketBattleAnimationConstants.lcdInkColor,
              letterSpacing: 0.5,
            ),
          ),
          const SizedBox(height: 6.0),
          Wrap(
            spacing: 6.0,
            runSpacing: 4.0,
            alignment: WrapAlignment.center,
            children: <Widget>[
              _buildStatChip('HP', stats.hpDelta),
              _buildStatChip('ATK', stats.atkDelta),
              _buildStatChip('DEF', stats.defDelta),
              _buildStatChip('SPD', stats.spdDelta),
            ],
          ),
        ],
      ),
    );
  }
}

/// Full modal popup for level-up notifications with stat deltas (`L156.E.4`).
class PocketLevelUpDialog extends StatelessWidget {
  const PocketLevelUpDialog({
    super.key,
    required this.stats,
    required this.onDismiss,
  });

  final PocketLevelUpStats stats;
  final VoidCallback onDismiss;

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      key: PocketBattleAnimationKeys.levelUpDialog,
      behavior: HitTestBehavior.opaque,
      onTap: onDismiss,
      child: Container(
        color: PocketBattleAnimationConstants.overlayDimColor,
        alignment: Alignment.center,
        padding: const EdgeInsets.symmetric(horizontal: 16.0),
        child: SingleChildScrollView(
          child: ConstrainedBox(
            constraints: const BoxConstraints(
              maxWidth: PocketBattleAnimationConstants.levelUpDialogMaxWidth,
            ),
            child: Container(
              width: double.infinity,
              padding: const EdgeInsets.all(12.0),
              decoration: BoxDecoration(
                color: PocketBattleAnimationConstants.lcdBgColor,
                border: Border.all(
                  color: PocketBattleAnimationConstants.lcdInkColor,
                  width: PocketBattleAnimationConstants.dialogBorderWidth,
                ),
                borderRadius: BorderRadius.circular(6.0),
                boxShadow: const <BoxShadow>[
                  BoxShadow(
                    color: PocketBattleAnimationConstants.lcdInkColor,
                    offset: Offset(3.0, 3.0),
                  ),
                ],
              ),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  PocketLevelUpBanner(stats: stats),
                  const SizedBox(height: 10.0),
                  InkWell(
                    key: PocketBattleAnimationKeys.levelUpDismissButton,
                    onTap: onDismiss,
                    child: Container(
                      constraints: const BoxConstraints(
                        minHeight:
                            PocketBattleAnimationConstants.minTouchTargetHeight,
                        minWidth: PocketBattleAnimationConstants
                            .dismissButtonMinWidth,
                      ),
                      padding: const EdgeInsets.symmetric(
                        horizontal: 16.0,
                        vertical: 8.0,
                      ),
                      alignment: Alignment.center,
                      decoration: BoxDecoration(
                        color: PocketBattleAnimationConstants.lcdInkColor,
                        borderRadius: BorderRadius.circular(4.0),
                      ),
                      child: const Text(
                        PocketBattleAnimationConstants.dismissButtonLabel,
                        style: TextStyle(
                          fontFamily: ThemeConstants.monospaceFontFamily,
                          fontFamilyFallback:
                              ThemeConstants.monospaceFontFallback,
                          fontSize: 10.5,
                          fontWeight: FontWeight.w800,
                          color: PocketBattleAnimationConstants.lcdBgColor,
                          letterSpacing: 0.5,
                        ),
                      ),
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

/// Evolution cutscene with retro SVG morphing and fanfare cues (`L156.E.4`).
class PocketEvolutionScene extends StatefulWidget {
  const PocketEvolutionScene({
    super.key,
    required this.event,
    required this.onDismiss,
  });

  final PocketEvolutionEvent event;
  final VoidCallback onDismiss;

  @override
  State<PocketEvolutionScene> createState() => _PocketEvolutionSceneState();
}

class _PocketEvolutionSceneState extends State<PocketEvolutionScene>
    with SingleTickerProviderStateMixin {
  late final AnimationController _morphController;
  Timer? _completionTimer;
  bool _isEvolved = false;

  @override
  void initState() {
    super.initState();
    _morphController = AnimationController(
      vsync: this,
      duration: PocketBattleAnimationConstants.morphDuration,
    );
    _startMorphSequence();
  }

  void _startMorphSequence() {
    _completionTimer?.cancel();
    _isEvolved = false;
    _morphController
      ..reset()
      ..repeat(reverse: true);
    _completionTimer =
        Timer(PocketBattleAnimationConstants.morphCompletionDelay, () {
      if (!mounted) return;
      setState(() {
        _isEvolved = true;
      });
      _morphController.stop();
    });
  }

  @override
  void didUpdateWidget(covariant PocketEvolutionScene oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.event != oldWidget.event) {
      _startMorphSequence();
    }
  }

  @override
  void dispose() {
    _completionTimer?.cancel();
    _morphController.dispose();
    super.dispose();
  }

  void _handleAdvance() {
    _completionTimer?.cancel();
    if (!_isEvolved) {
      setState(() {
        _isEvolved = true;
      });
      _morphController.stop();
    } else {
      widget.onDismiss();
    }
  }

  @override
  Widget build(BuildContext context) {
    final String oldName = widget.event.oldName.toUpperCase();
    final String newName = widget.event.newName.toUpperCase();
    final String promptText = _isEvolved
        ? '${PocketBattleAnimationConstants.congratsPrefix}$oldName${PocketBattleAnimationConstants.congratsMiddle}$newName${PocketBattleAnimationConstants.congratsSuffix}'
        : '${PocketBattleAnimationConstants.evolutionQueryPrefix}$oldName${PocketBattleAnimationConstants.evolutionQuerySuffix}';

    return GestureDetector(
      key: PocketBattleAnimationKeys.evolutionScene,
      behavior: HitTestBehavior.opaque,
      onTap: _handleAdvance,
      child: Container(
        color: PocketBattleAnimationConstants.lcdBgColor,
        padding: const EdgeInsets.all(12.0),
        alignment: Alignment.center,
        child: SingleChildScrollView(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            mainAxisAlignment: MainAxisAlignment.center,
            children: <Widget>[
              _buildPromptBanner(promptText),
              const SizedBox(height: 12.0),
              SizedBox(
                width: PocketBattleAnimationConstants.evolutionMascotSize,
                height: PocketBattleAnimationConstants.evolutionMascotSize,
                child: AnimatedBuilder(
                  animation: _morphController,
                  builder: (context, _) {
                    final int renderStage = _isEvolved
                        ? widget.event.newStage
                        : (_morphController.value > 0.5
                            ? widget.event.newStage
                            : widget.event.oldStage);
                    return CustomPaint(
                      painter: FerrisMultiverseSvgPainter(
                        species: widget.event.species,
                        evolutionStage: renderStage,
                        retroLcdTint: true,
                        phase: _morphController.value,
                      ),
                    );
                  },
                ),
              ),
              const SizedBox(height: 12.0),
              _buildDismissButton(),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildPromptBanner(String promptText) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 6.0),
      decoration: BoxDecoration(
        border: Border.all(
          color: PocketBattleAnimationConstants.lcdInkColor,
          width: PocketBattleAnimationConstants.dialogBorderWidth,
        ),
        borderRadius: BorderRadius.circular(4.0),
      ),
      child: Text(
        promptText,
        textAlign: TextAlign.center,
        style: const TextStyle(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          fontSize: 10.0,
          fontWeight: FontWeight.w800,
          color: PocketBattleAnimationConstants.lcdInkColor,
          letterSpacing: 0.5,
        ),
      ),
    );
  }

  Widget _buildDismissButton() {
    return InkWell(
      key: PocketBattleAnimationKeys.evolutionDismissButton,
      onTap: _handleAdvance,
      child: Container(
        constraints: const BoxConstraints(
          minHeight: PocketBattleAnimationConstants.minTouchTargetHeight,
          minWidth: PocketBattleAnimationConstants.dismissButtonMinWidth,
        ),
        padding: const EdgeInsets.symmetric(
          horizontal: 16.0,
          vertical: 8.0,
        ),
        alignment: Alignment.center,
        decoration: BoxDecoration(
          color: PocketBattleAnimationConstants.lcdInkColor,
          borderRadius: BorderRadius.circular(4.0),
        ),
        child: Text(
          _isEvolved
              ? PocketBattleAnimationConstants.dismissButtonLabel
              : PocketBattleAnimationConstants.skipMorphButtonLabel,
          style: const TextStyle(
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            fontSize: 10.0,
            fontWeight: FontWeight.w800,
            color: PocketBattleAnimationConstants.lcdBgColor,
          ),
        ),
      ),
    );
  }
}
