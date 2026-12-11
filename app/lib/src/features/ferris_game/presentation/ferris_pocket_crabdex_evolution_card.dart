import 'package:flutter/material.dart';

import 'ferris_multiverse_svg_painter.dart';
import 'ferris_pocket_crabdex_types.dart';
import 'ferris_pocket_rpg_widgets.dart';

/// 3-Stage Evolution Chain preview card and evolution action trigger.
class PocketCrabdexEvolutionCard extends StatelessWidget {
  final MultiverseFerrisId species;
  final bool isCaught;
  final int stage;
  final int level;
  final int nextEvoLv;
  final ValueChanged<MultiverseFerrisId> onEvolveSpecies;

  const PocketCrabdexEvolutionCard({
    super.key,
    required this.species,
    required this.isCaught,
    required this.stage,
    required this.level,
    required this.nextEvoLv,
    required this.onEvolveSpecies,
  });

  @override
  Widget build(BuildContext context) {
    final bool canEvolve = isCaught && stage < 3 && level >= nextEvoLv;
    final String evolveBtnLabel = stage >= 3
        ? 'MAX EVO'
        : (!isCaught
            ? 'NOT CAUGHT'
            : (canEvolve
                ? '>EVOLVE S${stage + 1} (LV.$nextEvoLv)'
                : 'NEED LV.$nextEvoLv (S${stage + 1})'));

    return PocketRpgCard(
      padding: const EdgeInsets.all(6.0),
      backgroundColor: CrabdexUiConstants.listRowIdle,
      borderWidth: CrabdexUiConstants.borderWidthStandard,
      shadowOffset: 0.0,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          Expanded(
            flex: 55,
            child: Row(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: <Widget>[
                for (int s = 1; s <= 3; s++) ...<Widget>[
                  if (s > 1)
                    Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 4.0),
                      child: Center(
                        child: Text(
                          '>',
                          style: PocketRpgPalette.mono(
                            size: CrabdexUiConstants.fontTitle,
                            color: CrabdexUiConstants.ink,
                          ),
                        ),
                      ),
                    ),
                  Expanded(child: _buildStagePreviewCard(s)),
                ],
              ],
            ),
          ),
          const SizedBox(height: 5.0),
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 6.0, vertical: 4.0),
            decoration: BoxDecoration(
              color: CrabdexUiConstants.cardCream,
              border: Border.all(
                color: CrabdexUiConstants.ink,
                width: CrabdexUiConstants.borderWidthThin,
              ),
            ),
            child: Text(
              species.lore,
              maxLines: 3,
              overflow: TextOverflow.ellipsis,
              style: PocketRpgPalette.mono(
                size: 9.8,
                color: PocketRpgPalette.darkGreenSubtext,
                weight: FontWeight.w700,
                height: 1.2,
              ),
            ),
          ),
          const SizedBox(height: 5.0),
          _buildTraitAndEvolveRow(
            canEvolve: canEvolve,
            evolveBtnLabel: evolveBtnLabel,
          ),
        ],
      ),
    );
  }

  Widget _buildStagePreviewCard(int s) {
    return PocketRpgCard(
      padding: const EdgeInsets.all(3.0),
      backgroundColor: s == stage
          ? CrabdexUiConstants.listRowSelected
          : (s < stage
              ? CrabdexUiConstants.caughtMint
              : CrabdexUiConstants.cardCream),
      borderWidth: s == stage
          ? CrabdexUiConstants.borderWidthStandard
          : CrabdexUiConstants.borderWidthThin,
      shadowOffset: 0.0,
      child: Column(
        children: <Widget>[
          Expanded(
            child: SizedBox.expand(
              child: CustomPaint(
                painter: FerrisMultiverseSvgPainter(
                  species: species,
                  retroLcdTint: true,
                  evolutionStage: s,
                ),
              ),
            ),
          ),
          const SizedBox(height: 2.0),
          PocketScaleDownText(
            'S$s: ${species.stageNameFor(s)}',
            fontSize: CrabdexUiConstants.fontSub,
          ),
        ],
      ),
    );
  }

  Widget _buildTraitAndEvolveRow({
    required bool canEvolve,
    required String evolveBtnLabel,
  }) {
    return Row(
      children: <Widget>[
        Expanded(
          child: PocketScaleDownText(
            'TRAIT: ${species.specialtyTitle.toUpperCase()}',
            fontSize: CrabdexUiConstants.fontSub,
            color: CrabdexUiConstants.ink,
            alignment: Alignment.centerLeft,
          ),
        ),
        const SizedBox(width: 6.0),
        GestureDetector(
          key: const Key('pocket_crabdex_evolve_btn'),
          onTap: stage < 3 ? () => onEvolveSpecies(species) : null,
          child: PocketRpgCard(
            padding: const EdgeInsets.symmetric(
              horizontal: 10.0,
              vertical: 5.0,
            ),
            backgroundColor: canEvolve
                ? CrabdexUiConstants.evolveOrange
                : PocketRpgPalette.mutedSlate,
            borderWidth: CrabdexUiConstants.borderWidthStandard,
            shadowOffset: CrabdexUiConstants.shadowOffsetSmall,
            child: Text(
              evolveBtnLabel,
              style: PocketRpgPalette.mono(
                size: CrabdexUiConstants.fontSub,
                color: Colors.white,
              ),
            ),
          ),
        ),
      ],
    );
  }
}
