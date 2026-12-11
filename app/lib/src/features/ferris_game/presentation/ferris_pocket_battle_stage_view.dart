import 'dart:math' as math;
import 'package:flutter/material.dart';

import 'ferris_multiverse_svg_painter.dart';
import 'ferris_pocket_battle_backdrop_painter.dart';
import 'ferris_pocket_combat_effects.dart';
import 'ferris_pocket_hp_card.dart';

/// Authentic 8-Bit Pokémon Game Boy Battle Stage LCD view with large Front/Back Pixel Sprites,
/// L-Bracket HP HUDs, Evolution Stage halos, and Top-4/Gym Trainer Portrait crests!
class PocketBattleStageView extends StatelessWidget {
  final Animation<double> animation;
  final MultiverseFerrisId enemySpecies;
  final String enemySubtitle;
  final int enemyLevel;
  final int enemyHp;
  final int enemyMaxHp;
  final int enemyEvolutionStage;
  final int? enemyPartyCount;
  final int enemyMaxPartyCount;
  final RivalTrainerSpec? activeTrainer;
  final MultiverseFerrisId playerCrab;
  final int playerLevel;
  final int playerHp;
  final int playerMaxHp;
  final int playerEvolutionStage;
  final int partyCount;
  final int maxPartyCount;
  final double overdriveCharge;
  final double? playerXpRatio;
  final double attackFxProgress;
  final bool attackFromPlayer;
  final MoveAnimStyle attackAnimStyle;
  final bool podCaptureActive;
  final String? combatPopupText;
  final String? nextPartyCrabName;
  final VoidCallback? onSwitchPartyCrab;
  final VoidCallback? onTapEnemySprite;
  final PocketStatusCondition? enemyStatusCondition;
  final PocketStatusCondition? playerStatusCondition;
  final double screenShakeIntensity;
  final List<PocketCombatFloater>? floaters;
  final bool isPodWobbling;
  final bool podWobbleSuccess;
  final bool soundEnabled;
  final bool isEnemyShiny;
  final VoidCallback? onPodWobbleFinished;

  const PocketBattleStageView({
    super.key,
    required this.animation,
    required this.enemySpecies,
    required this.enemySubtitle,
    required this.enemyLevel,
    required this.enemyHp,
    required this.enemyMaxHp,
    this.enemyEvolutionStage = 1,
    this.enemyPartyCount,
    this.enemyMaxPartyCount = 2,
    this.activeTrainer,
    required this.playerCrab,
    required this.playerLevel,
    required this.playerHp,
    required this.playerMaxHp,
    this.playerEvolutionStage = 1,
    required this.partyCount,
    this.maxPartyCount = 3,
    required this.overdriveCharge,
    this.playerXpRatio,
    required this.attackFxProgress,
    required this.attackFromPlayer,
    this.attackAnimStyle = MoveAnimStyle.rustClawSlash,
    required this.podCaptureActive,
    this.combatPopupText,
    this.nextPartyCrabName,
    this.onSwitchPartyCrab,
    this.onTapEnemySprite,
    this.enemyStatusCondition,
    this.playerStatusCondition,
    this.screenShakeIntensity = 0.0,
    this.floaters,
    this.isPodWobbling = false,
    this.podWobbleSuccess = false,
    this.soundEnabled = true,
    this.isEnemyShiny = false,
    this.onPodWobbleFinished,
  });

  @override
  Widget build(BuildContext context) {
    final bool playerAdv =
        playerCrab.type.effectivenessAgainst(enemySpecies.type) > 1.0;
    final bool enemyAdv =
        enemySpecies.type.effectivenessAgainst(playerCrab.type) > 1.0;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints stageConstraints) {
        final bool isCompact = stageConstraints.maxWidth < 460.0;
        final Size enemySpriteSize =
            isCompact ? const Size(128.0, 96.0) : const Size(184.0, 134.0);
        final Size playerSpriteSize =
            isCompact ? const Size(150.0, 112.0) : const Size(220.0, 158.0);

        return AnimatedBuilder(
          animation: animation,
          builder: (context, _) {
            final (Offset enemyMotionOffset, Offset playerMotionOffset) =
                _computeMotionOffsets();

            return CustomPaint(
              painter: PocketBattleArenaBackdropPainter(
                phase: animation.value,
                enemyAuraColor: enemySpecies.primaryColor,
                playerAuraColor: playerCrab.primaryColor,
                overdriveCharge: overdriveCharge,
                attackFxProgress: 0.0,
                attackFromPlayer: attackFromPlayer,
                attackFxColor: attackFromPlayer
                    ? playerCrab.primaryColor
                    : enemySpecies.primaryColor,
                attackAnimStyle: attackAnimStyle,
              ),
              foregroundPainter: PocketBattleAttackFxPainter(
                phase: animation.value,
                attackFxProgress: attackFxProgress,
                attackFromPlayer: attackFromPlayer,
                attackFxColor: attackFromPlayer
                    ? playerCrab.primaryColor
                    : enemySpecies.primaryColor,
                attackAnimStyle: attackAnimStyle,
              ),
              child: Stack(
                children: <Widget>[
                  Padding(
                    padding: EdgeInsets.symmetric(
                      horizontal: isCompact ? 7.0 : 10.0,
                      vertical: isCompact ? 5.0 : 6.0,
                    ),
                    child: Column(
                      children: <Widget>[
                        // TOP HALF: Enemy L-Bracket HUD (Left) + 8-Bit Enemy Front-Sprite grounded on terrace & Trainer Portrait (Right)
                        Expanded(
                          flex: 10,
                          child: _buildEnemyTopHalf(
                            isCompact,
                            enemySpriteSize,
                            enemyMotionOffset,
                            playerAdv,
                            enemyAdv,
                          ),
                        ),
                        // BOTTOM HALF: 8-Bit Player Back-Sprite (Left) + Player L-Bracket HUD (Right)
                        Expanded(
                          flex: 10,
                          child: _buildPlayerBottomHalf(
                            isCompact,
                            playerSpriteSize,
                            playerMotionOffset,
                            playerAdv,
                            enemyAdv,
                          ),
                        ),
                      ],
                    ),
                  ),
                  if (floaters != null && floaters!.isNotEmpty)
                    Positioned.fill(
                      child: PocketCombatFloaterOverlay(
                        floaters: floaters!,
                        isLandscape: !isCompact,
                      ),
                    ),
                  if (combatPopupText != null && combatPopupText!.isNotEmpty)
                    _buildCombatPopupBanner(isCompact),
                  if (isPodWobbling)
                    PocketPodWobbleSuspenseOverlay(
                      key: const Key('pocket_wobbling_crab_pod'),
                      isSuccess: podWobbleSuccess,
                      speciesName:
                          enemySpecies.stageNameFor(enemyEvolutionStage),
                      soundEnabled: soundEnabled,
                      onFinished: onPodWobbleFinished ?? () {},
                    ),
                ],
              ),
            );
          },
        );
      },
    );
  }

  (Offset, Offset) _computeMotionOffsets() {
    final double lungeCurve = attackFxProgress > 0.01
        ? math.sin(attackFxProgress.clamp(0.0, 1.0) * math.pi)
        : 0.0;
    final double hitShake =
        (math.sin(animation.value * math.pi * 8.0) * 4.5 * lungeCurve) +
            (screenShakeIntensity > 0.0
                ? math.sin(animation.value * math.pi * 12.0) *
                    screenShakeIntensity *
                    3.5
                : 0.0);
    final Offset enemyMotionOffset = attackFxProgress > 0.01
        ? (attackFromPlayer
            ? Offset(hitShake, -2.0 * lungeCurve)
            : Offset(-10.0 * lungeCurve, 6.0 * lungeCurve))
        : (screenShakeIntensity > 0.0 ? Offset(hitShake, 0.0) : Offset.zero);
    final Offset playerMotionOffset = attackFxProgress > 0.01
        ? (attackFromPlayer
            ? Offset(11.0 * lungeCurve, -7.0 * lungeCurve)
            : Offset(hitShake, 2.0 * lungeCurve))
        : (screenShakeIntensity > 0.0 ? Offset(hitShake, 0.0) : Offset.zero);
    return (enemyMotionOffset, playerMotionOffset);
  }

  Widget _buildCombatPopupBanner(bool isCompact) {
    const Color ink = Color(0xFF101810);
    final double rightOffset =
        activeTrainer != null ? (isCompact ? 50.0 : 62.0) : 10.0;
    return Positioned(
      top: 6.0,
      left: 8.0,
      right: rightOffset,
      child: IgnorePointer(
        child: Align(
          alignment: Alignment.topRight,
          child: Container(
            key: const Key('pocket_combat_popup_banner'),
            padding: const EdgeInsets.symmetric(
              horizontal: 8.0,
              vertical: 3.0,
            ),
            decoration: BoxDecoration(
              color: const Color(0xFFEFF8E0),
              border: Border.all(color: ink, width: 2.0),
              boxShadow: const <BoxShadow>[
                BoxShadow(color: ink, offset: Offset(2.0, 2.0)),
              ],
            ),
            child: Text(
              combatPopupText!,
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
              textAlign: TextAlign.right,
              style: const TextStyle(
                fontFamily: 'monospace',
                fontSize: 10.5,
                fontWeight: FontWeight.w900,
                color: ink,
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildEnemyTopHalf(
    bool isCompact,
    Size enemySpriteSize,
    Offset enemyMotionOffset,
    bool playerAdv,
    bool enemyAdv,
  ) {
    return Row(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        Expanded(
          flex: isCompact ? 54 : 50,
          child: Align(
            alignment: Alignment.topLeft,
            child: PocketRetroHpCard(
              title: isEnemyShiny
                  ? '★ ${enemySpecies.stageNameFor(enemyEvolutionStage)}'
                  : enemySpecies.stageNameFor(enemyEvolutionStage),
              subtitle:
                  isEnemyShiny ? '★ SHINY • $enemySubtitle' : enemySubtitle,
              type: enemySpecies.type,
              level: enemyLevel,
              hp: enemyHp,
              maxHp: enemyMaxHp,
              partyCount: enemyPartyCount,
              maxPartyCount: enemyMaxPartyCount,
              isPlayer: false,
              statusCondition:
                  enemyStatusCondition ?? PocketBattleStateRegistry.enemyStatus,
              matchupBadge:
                  playerAdv ? 'WEAK 2x' : (enemyAdv ? '½x RES' : null),
              matchupColor:
                  playerAdv ? const Color(0xFF15803D) : const Color(0xFFB45309),
            ),
          ),
        ),
        const SizedBox(width: 6.0),
        Expanded(
          flex: isCompact ? 46 : 50,
          child: _buildEnemySpriteStack(
            isCompact,
            enemySpriteSize,
            enemyMotionOffset,
          ),
        ),
      ],
    );
  }

  Widget _buildEnemySpriteStack(
    bool isCompact,
    Size enemySpriteSize,
    Offset enemyMotionOffset,
  ) {
    const Color ink = Color(0xFF101810);
    return Stack(
      clipBehavior: Clip.none,
      alignment: Alignment.bottomCenter,
      children: <Widget>[
        Padding(
          padding: EdgeInsets.only(
            bottom: isCompact ? 8.0 : 12.0,
          ),
          child: GestureDetector(
            behavior: HitTestBehavior.opaque,
            onTap: onTapEnemySprite,
            child: AnimatedOpacity(
              duration: const Duration(milliseconds: 320),
              opacity: (enemyHp <= 0 || isPodWobbling || podCaptureActive)
                  ? 0.0
                  : 1.0,
              child: AnimatedSlide(
                duration: const Duration(milliseconds: 320),
                offset: enemyHp <= 0 ? const Offset(0.0, 0.45) : Offset.zero,
                child: Transform.translate(
                  offset: enemyMotionOffset,
                  child: Stack(
                    alignment: Alignment.center,
                    children: <Widget>[
                      CustomPaint(
                        size: enemySpriteSize,
                        painter: FerrisMultiverseSvgPainter(
                          species: enemySpecies,
                          phase: animation.value,
                          flipHorizontal: true,
                          retroLcdTint: true,
                          isBackSprite: false,
                          evolutionStage: enemyEvolutionStage,
                        ),
                      ),
                      if (isEnemyShiny)
                        Positioned.fill(
                          child: IgnorePointer(
                            child: CustomPaint(
                              key: const Key('pocket_wild_shiny_sparkles'),
                              painter: _PocketShinySparklesPainter(
                                phase: animation.value,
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
        ),
        if (activeTrainer != null)
          Positioned(
            right: 0.0,
            top: 0.0,
            child: Container(
              key: const Key('pocket_active_trainer_portrait'),
              padding: const EdgeInsets.all(2.0),
              decoration: BoxDecoration(
                color: const Color(0xFFF8FCEF),
                border: Border.all(color: ink, width: 2.0),
                boxShadow: const <BoxShadow>[
                  BoxShadow(color: ink, offset: Offset(2, 2)),
                ],
              ),
              child: CustomPaint(
                size: Size.square(isCompact ? 26.0 : 34.0),
                painter: PocketTrainerPortraitPainter(
                  portrait: activeTrainer!.portrait,
                ),
              ),
            ),
          ),
      ],
    );
  }

  Widget _buildPlayerBottomHalf(
    bool isCompact,
    Size playerSpriteSize,
    Offset playerMotionOffset,
    bool playerAdv,
    bool enemyAdv,
  ) {
    return Row(
      crossAxisAlignment: CrossAxisAlignment.end,
      children: <Widget>[
        Expanded(
          flex: isCompact ? 46 : 50,
          child: Align(
            alignment: Alignment.bottomCenter,
            child: GestureDetector(
              behavior: HitTestBehavior.opaque,
              onTap: onSwitchPartyCrab,
              child: Transform.translate(
                offset: playerMotionOffset,
                child: CustomPaint(
                  size: playerSpriteSize,
                  painter: FerrisMultiverseSvgPainter(
                    species: playerCrab,
                    phase: (animation.value + 0.5) % 1.0,
                    retroLcdTint: true,
                    isBackSprite: true,
                    evolutionStage: playerEvolutionStage,
                  ),
                ),
              ),
            ),
          ),
        ),
        const SizedBox(width: 6.0),
        Expanded(
          flex: isCompact ? 54 : 50,
          child: Align(
            alignment: Alignment.bottomRight,
            child: PocketRetroHpCard(
              title: playerCrab.stageNameFor(playerEvolutionStage),
              subtitle:
                  '${playerCrab.type.label} • STAGE $playerEvolutionStage/3',
              type: playerCrab.type,
              level: playerLevel,
              hp: playerHp,
              maxHp: playerMaxHp,
              partyCount: partyCount,
              maxPartyCount: maxPartyCount,
              overdriveCharge: overdriveCharge,
              xpRatio: playerXpRatio,
              isPlayer: true,
              onTagSwitch: onSwitchPartyCrab,
              statusCondition: playerStatusCondition ??
                  PocketBattleStateRegistry.playerStatus,
              matchupBadge: playerAdv ? '2x ADV' : (enemyAdv ? '2x FOE' : null),
              matchupColor:
                  playerAdv ? const Color(0xFF15803D) : const Color(0xFFB45309),
            ),
          ),
        ),
      ],
    );
  }
}

/// Animated 8-bit golden sparkle overlay rendered over shiny wild encounters.
class _PocketShinySparklesPainter extends CustomPainter {
  final double phase;

  const _PocketShinySparklesPainter({required this.phase});

  static final Paint _sparklePaint = Paint()..isAntiAlias = false;

  @override
  void paint(Canvas canvas, Size size) {
    const Color gold = Color(0xFFFACC15);
    const Color white = Color(0xFFF8FCEF);
    const Color ink = Color(0xFF101810);
    final Offset center = Offset(size.width * 0.5, size.height * 0.45);
    final double rx = size.width * 0.38;
    final double ry = size.height * 0.36;

    for (int i = 0; i < 6; i++) {
      final double angle = phase * math.pi * 2.0 + (i * math.pi / 3.0);
      final double pulse =
          (0.55 + 0.45 * math.sin(phase * math.pi * 6.0 + i * 1.3))
              .clamp(0.25, 1.0);
      final Offset pos = center +
          Offset(
            math.cos(angle) * rx,
            math.sin(angle) * ry,
          );
      final double arm = 3.0 + 3.0 * pulse;
      _sparklePaint.color = ink.withValues(alpha: pulse * 0.75);
      canvas.drawRect(
        Rect.fromCenter(center: pos, width: arm * 2.0 + 2.0, height: 3.5),
        _sparklePaint,
      );
      canvas.drawRect(
        Rect.fromCenter(center: pos, width: 3.5, height: arm * 2.0 + 2.0),
        _sparklePaint,
      );
      _sparklePaint.color = (i.isEven ? gold : white).withValues(alpha: pulse);
      canvas.drawRect(
        Rect.fromCenter(center: pos, width: arm * 2.0, height: 2.0),
        _sparklePaint,
      );
      canvas.drawRect(
        Rect.fromCenter(center: pos, width: 2.0, height: arm * 2.0),
        _sparklePaint,
      );
    }
  }

  @override
  bool shouldRepaint(covariant _PocketShinySparklesPainter oldDelegate) =>
      oldDelegate.phase != phase;
}
