import 'package:flutter/material.dart';

import 'ferris_pocket_crabdex_types.dart';
import 'ferris_pocket_models.dart';
import 'ferris_pocket_pixel_emblems.dart';
import 'ferris_pocket_postgame_models.dart';
import 'ferris_pocket_rpg_widgets.dart';

/// Classic Game Boy Monster List row item (`#01 PRIME FERRIS`... with caught pod icon and bold >= 13px text)
class CrabdexListRowTile extends StatelessWidget {
  final int index;
  final MultiverseFerrisId species;
  final bool isSelected;
  final bool isCaught;
  final bool isSeen;
  final bool isShiny;
  final int stage;
  final VoidCallback onTap;

  const CrabdexListRowTile({
    super.key,
    required this.index,
    required this.species,
    required this.isSelected,
    required this.isCaught,
    required this.isSeen,
    this.isShiny = false,
    required this.stage,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final String numStr = '#${(index + 1).toString().padLeft(2, '0')}';
    final Color bg = isSelected
        ? CrabdexUiConstants.listRowSelected
        : (isCaught
            ? CrabdexUiConstants.caughtMint
            : (isSeen
                ? CrabdexUiConstants.cardCream
                : CrabdexUiConstants.uncaughtBg));

    return GestureDetector(
      key: Key('pocket_crabdex_slot_${species.wireName}'),
      behavior: HitTestBehavior.opaque,
      onTap: onTap,
      child: PocketRpgCard(
        padding: const EdgeInsets.symmetric(horizontal: 7.0, vertical: 4.5),
        backgroundColor: bg,
        borderWidth: isSelected
            ? CrabdexUiConstants.borderWidthThick
            : CrabdexUiConstants.borderWidthThin,
        shadowOffset: isSelected ? CrabdexUiConstants.shadowOffsetSmall : 0.0,
        child: Row(
          children: <Widget>[
            Text(
              isSelected ? '>' : ' ',
              style: PocketRpgPalette.mono(
                size: CrabdexUiConstants.fontBody,
                color: PocketRpgPalette.forestGreenText,
              ),
            ),
            const SizedBox(width: 3.0),
            CustomPaint(
              size: const Size(
                CrabdexUiConstants.podIconSize,
                CrabdexUiConstants.podIconSize,
              ),
              painter: PocketCaughtPodIconPainter(
                isCaught: isCaught,
                isSeen: isSeen,
              ),
            ),
            const SizedBox(width: 5.0),
            Text(
              numStr,
              style: PocketRpgPalette.mono(
                size: CrabdexUiConstants.fontBody,
                color: CrabdexUiConstants.ink,
              ),
            ),
            const SizedBox(width: 6.0),
            Expanded(
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  Flexible(
                    child: PocketScaleDownText(
                      isSeen ? species.stageNameFor(stage) : 'UNKNOWN SPECIES',
                      fontSize: CrabdexUiConstants.fontBody,
                      alignment: Alignment.centerLeft,
                    ),
                  ),
                  if (isShiny) ...<Widget>[
                    const SizedBox(width: 3.0),
                    Text(
                      PocketShinyHelper.shinyStarMark,
                      key: Key('pocket_crabdex_shiny_mark_${species.wireName}'),
                      style: const TextStyle(
                        color: PocketPostgameConstants.shinyGoldDeep,
                        fontSize: CrabdexUiConstants.fontBody,
                        fontWeight: FontWeight.w900,
                      ),
                    ),
                  ],
                ],
              ),
            ),
            const SizedBox(width: 6.0),
            PocketRpgBadge(
              label: species.type.label,
              backgroundColor: species.type.badgeColor,
              textColor: species.type.badgeTextColor,
              fontSize: CrabdexUiConstants.fontSub,
              padding: const EdgeInsets.symmetric(
                horizontal: 4.5,
                vertical: 1.0,
              ),
            ),
          ],
        ),
      ),
    );
  }
}
