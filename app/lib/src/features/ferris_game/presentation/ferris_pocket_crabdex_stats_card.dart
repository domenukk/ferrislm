import 'package:flutter/material.dart';

import '../../../core/constants/pocket_battle_constants.dart';
import 'ferris_multiverse_svg_painter.dart';
import 'ferris_pocket_crabdex_types.dart';
import 'ferris_pocket_rpg_widgets.dart';

/// Move badge widget with type pill, category symbol, power, and effect tag.
class PocketCrabdexMoveCard extends StatelessWidget {
  final MultiverseMove move;
  final bool isUlt;

  const PocketCrabdexMoveCard({
    super.key,
    required this.move,
    required this.isUlt,
  });

  @override
  Widget build(BuildContext context) {
    final String detailText = move.power > 0
        ? 'PWR ${move.power}${move.effectTag.isNotEmpty ? " · ${move.effectTag}" : ""}'
        : move.effectTag;
    return PocketRpgCard(
      padding: const EdgeInsets.symmetric(horizontal: 6.0, vertical: 4.0),
      backgroundColor:
          isUlt ? PocketRpgPalette.leadGoldBg : PocketRpgPalette.meadowMint,
      borderWidth: CrabdexUiConstants.borderWidthThin,
      shadowOffset: 0.0,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Row(
            children: <Widget>[
              if (isUlt) ...<Widget>[
                const Icon(
                  Icons.star_rounded,
                  size: 10.5,
                  color: Color(0xFFB45309),
                ),
                const SizedBox(width: 2.0),
              ],
              Expanded(
                child: PocketScaleDownText(
                  move.name,
                  fontSize: CrabdexUiConstants.fontSub,
                  alignment: Alignment.centerLeft,
                ),
              ),
            ],
          ),
          const SizedBox(height: 2.0),
          Row(
            children: <Widget>[
              PocketRpgBadge(
                label: move.type.label,
                backgroundColor: move.type.badgeColor,
                textColor: move.type.badgeTextColor,
                fontSize: 7.8,
                padding:
                    const EdgeInsets.symmetric(horizontal: 3.5, vertical: 0.5),
              ),
              const SizedBox(width: 4.0),
              Icon(
                move.category.icon,
                size: 9.5,
                color: PocketRpgPalette.darkGreenSubtext,
              ),
              const SizedBox(width: 2.5),
              Expanded(
                child: PocketScaleDownText(
                  detailText,
                  fontSize: 8.5,
                  color: PocketRpgPalette.darkGreenSubtext,
                  alignment: Alignment.centerLeft,
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }
}

/// Stats (with SPD + pixel stat bars) and 4-move grid sub-page card for Pocket Crabs Crabdex.
class PocketCrabdexStatsCard extends StatelessWidget {
  final MultiverseFerrisId species;
  final int stage;
  final int level;
  final Set<PocketSpecNodeId> unlockedSpecs;
  final double permAtkBonus;
  final double permDefBonus;

  const PocketCrabdexStatsCard({
    super.key,
    required this.species,
    required this.stage,
    required this.level,
    this.unlockedSpecs = const <PocketSpecNodeId>{},
    this.permAtkBonus = 0.0,
    this.permDefBonus = 0.0,
  });

  Widget _buildStatBar(String label, int val, double maxVal, Color color) {
    final double ratio = (val / maxVal).clamp(0.08, 1.0);
    return Row(
      children: <Widget>[
        SizedBox(
          width: 28.0,
          child: Text(
            label,
            style: PocketRpgPalette.mono(
              size: 9.0,
              color: CrabdexUiConstants.ink,
              weight: FontWeight.w900,
            ),
          ),
        ),
        Expanded(
          child: Container(
            height: 7.0,
            decoration: BoxDecoration(
              color: CrabdexUiConstants.cardCream,
              border: Border.all(color: CrabdexUiConstants.ink, width: 1.0),
            ),
            child: FractionallySizedBox(
              alignment: Alignment.centerLeft,
              widthFactor: ratio,
              child: ColoredBox(color: color),
            ),
          ),
        ),
        const SizedBox(width: 4.0),
        SizedBox(
          width: 28.0,
          child: Text(
            '$val',
            textAlign: TextAlign.right,
            style: PocketRpgPalette.mono(
              size: 9.2,
              color: CrabdexUiConstants.ink,
              weight: FontWeight.w900,
            ).copyWith(
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final List<MultiverseMove> allMoves = species.allFourMoves;
    final double aegisMult =
        unlockedSpecs.contains(PocketSpecNodeId.aegisCarapace) ? 0.25 : 0.0;
    final double strikerMult =
        unlockedSpecs.contains(PocketSpecNodeId.strikerFlashCrit)
            ? PocketBattleConstants.strikerSpecCritBonus
            : 0.0;
    final int baseHp = species.baseHp + level * 6 + (stage - 1) * 18;
    final int hp = (baseHp * (1.0 + permDefBonus + aegisMult)).round();
    final int atk =
        (species.atkAt(level, stage) * (1.0 + permAtkBonus + strikerMult))
            .round();
    final int def =
        (species.defAt(level, stage) * (1.0 + permDefBonus + aegisMult))
            .round();
    final int spd = species.spdAt(level, stage);
    final int spc = species.spcAt(level, stage);

    return PocketRpgCard(
      padding: const EdgeInsets.all(6.0),
      backgroundColor: CrabdexUiConstants.listRowIdle,
      borderWidth: CrabdexUiConstants.borderWidthStandard,
      shadowOffset: 0.0,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          Row(
            children: <Widget>[
              Expanded(
                child: _buildStatBar('HP', hp, 260.0, const Color(0xFF16A34A)),
              ),
              const SizedBox(width: 8.0),
              Expanded(
                child:
                    _buildStatBar('ATK', atk, 180.0, const Color(0xFFEA580C)),
              ),
            ],
          ),
          const SizedBox(height: 2.5),
          Row(
            children: <Widget>[
              Expanded(
                child:
                    _buildStatBar('DEF', def, 180.0, const Color(0xFF0284C7)),
              ),
              const SizedBox(width: 8.0),
              Expanded(
                child:
                    _buildStatBar('SPD', spd, 180.0, const Color(0xFF9333EA)),
              ),
            ],
          ),
          const SizedBox(height: 2.5),
          _buildStatBar('SPC', spc, 180.0, const Color(0xFFD97706)),
          const SizedBox(height: 5.0),
          Expanded(
            child: SingleChildScrollView(
              child: Column(
                children: <Widget>[
                  for (int i = 0;
                      i < 2 && i * 2 + 1 < allMoves.length;
                      i++) ...<Widget>[
                    if (i > 0) const SizedBox(height: 4.0),
                    Row(
                      children: <Widget>[
                        Expanded(
                          child: PocketCrabdexMoveCard(
                            move: allMoves[i * 2],
                            isUlt: false,
                          ),
                        ),
                        const SizedBox(width: 5.0),
                        Expanded(
                          child: PocketCrabdexMoveCard(
                            move: allMoves[i * 2 + 1],
                            isUlt: i * 2 + 1 == 3,
                          ),
                        ),
                      ],
                    ),
                  ],
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}
