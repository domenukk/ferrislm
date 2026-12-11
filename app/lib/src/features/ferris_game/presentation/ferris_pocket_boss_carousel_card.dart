import 'package:flutter/material.dart';

import '../../../core/constants/pocket_spec_constants.dart';
import 'ferris_multiverse_svg_painter.dart';
import 'ferris_pocket_rpg_widgets.dart';

/// Focused Gym Master / Top 4 Boss Carousel View (1 Boss focused at a time)
class PocketFocusedBossCarouselCard extends StatelessWidget {
  final int index;
  final RivalTrainerSpec trainer;
  final bool isDefeated;
  final bool isUnlocked;
  final VoidCallback onPrev;
  final VoidCallback onNext;
  final VoidCallback onChallenge;

  const PocketFocusedBossCarouselCard({
    super.key,
    required this.index,
    required this.trainer,
    required this.isDefeated,
    required this.isUnlocked,
    required this.onPrev,
    required this.onNext,
    required this.onChallenge,
  });

  String _rosterTypesLabel() {
    final List<String> types = <String>[];
    for (final MultiverseFerrisId c in trainer.roster) {
      if (!types.contains(c.type.label)) {
        types.add(c.type.label);
      }
      if (types.length >= 2) break;
    }
    return types.join(' / ');
  }

  @override
  Widget build(BuildContext context) {
    final bool isTop4 = trainer.isTopFour;
    final String tagLabel = isTop4
        ? (trainer.tier == TrainerLeagueTier.champion
            ? 'CHAMPION'
            : 'TOP 4 #${index - 3}')
        : 'REGIONAL GYM #${index + 1}';

    return PocketRpgCard(
      padding: const EdgeInsets.all(PocketSpecConstants.mainPaddingH),
      backgroundColor: !isUnlocked
          ? PocketSpecConstants.uncaughtBg
          : (isDefeated
              ? PocketSpecConstants.caughtMint
              : (isTop4
                  ? PocketSpecConstants.rowSelected
                  : PocketSpecConstants.rowIdle)),
      borderWidth: PocketSpecConstants.borderWidthStandard,
      shadowOffset: PocketSpecConstants.shadowOffsetStandard,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: <Widget>[
          _buildHeaderRow(isTop4: isTop4, tagLabel: tagLabel),
          const SizedBox(height: 4.0),
          Expanded(child: _buildPortraitRow()),
          const SizedBox(height: 4.0),
          Text(
            trainer.name,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            textAlign: TextAlign.center,
            style: PocketRpgPalette.mono(
              size: PocketSpecConstants.fontHeader,
              color: PocketSpecConstants.ink,
            ),
          ),
          const SizedBox(height: 2.0),
          Text(
            'LV.${trainer.baseLevel} • TYPES: ${_rosterTypesLabel()}',
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            textAlign: TextAlign.center,
            style: PocketRpgPalette.mono(
              size: PocketSpecConstants.fontSub,
              color: PocketSpecConstants.forestGreenText,
              weight: FontWeight.w800,
            ),
          ),
          const SizedBox(height: 2.0),
          PocketScaleDownText(
            trainer.title.toUpperCase(),
            fontSize: PocketSpecConstants.fontSub,
            color: PocketSpecConstants.darkGreenSubtext,
          ),
          const SizedBox(height: 5.0),
          _buildChallengeButton(),
        ],
      ),
    );
  }

  Widget _buildHeaderRow({required bool isTop4, required String tagLabel}) {
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: <Widget>[
        Flexible(
          child: PocketRpgBadge(
            label: tagLabel,
            backgroundColor: !isUnlocked
                ? PocketSpecConstants.mutedSlate
                : (isTop4
                    ? PocketSpecConstants.top4Gold
                    : PocketSpecConstants.ink),
            textColor: Colors.white,
            fontSize: PocketSpecConstants.fontSub,
            padding: const EdgeInsets.symmetric(
              horizontal: 4.0,
              vertical: 1.5,
            ),
          ),
        ),
        const SizedBox(width: 4.0),
        if (!isUnlocked || isDefeated)
          PocketBossLockBadge(
            isUnlocked: isUnlocked,
            isDefeated: isDefeated,
            accentColor: trainer.accentColor,
          )
        else
          PocketRpgBadge(
            label: 'BOUNTY: \$${trainer.rewardBucks}',
            backgroundColor: trainer.accentColor,
            textColor: PocketSpecConstants.ink,
            fontSize: PocketSpecConstants.fontSub,
            padding: const EdgeInsets.symmetric(
              horizontal: 4.0,
              vertical: 1.5,
            ),
          ),
      ],
    );
  }

  Widget _buildPortraitRow() {
    return Row(
      crossAxisAlignment: CrossAxisAlignment.center,
      children: <Widget>[
        IconButton(
          key: const Key(PocketSpecConstants.bossPrevButtonKey),
          constraints: const BoxConstraints(minWidth: 44.0, minHeight: 44.0),
          style: IconButton.styleFrom(
            minimumSize: const Size(44.0, 44.0),
            padding: EdgeInsets.zero,
          ),
          icon: const Text(
            '<',
            style: TextStyle(
              fontWeight: FontWeight.w900,
              fontSize: 18.0,
              color: PocketSpecConstants.ink,
            ),
          ),
          onPressed: onPrev,
        ),
        Expanded(
          child: Stack(
            alignment: Alignment.center,
            children: <Widget>[
              AspectRatio(
                aspectRatio: 1.0,
                child: CustomPaint(
                  painter: PocketTrainerPortraitPainter(
                    portrait: trainer.portrait,
                  ),
                ),
              ),
              Positioned(
                right: 8.0,
                bottom: 4.0,
                child: CustomPaint(
                  size: const Size(
                    PocketSpecConstants.bossBadgeSize,
                    PocketSpecConstants.bossBadgeSize,
                  ),
                  painter: PocketBadgeCrestPainter(
                    trainerIndex: index,
                    isUnlocked: isDefeated,
                    accentColor: trainer.accentColor,
                  ),
                ),
              ),
            ],
          ),
        ),
        IconButton(
          key: const Key(PocketSpecConstants.bossNextButtonKey),
          constraints: const BoxConstraints(minWidth: 44.0, minHeight: 44.0),
          style: IconButton.styleFrom(
            minimumSize: const Size(44.0, 44.0),
            padding: EdgeInsets.zero,
          ),
          icon: const Text(
            '>',
            style: TextStyle(
              fontWeight: FontWeight.w900,
              fontSize: 18.0,
              color: PocketSpecConstants.ink,
            ),
          ),
          onPressed: onNext,
        ),
      ],
    );
  }

  Widget _buildChallengeButton() {
    return GestureDetector(
      key: Key(PocketSpecConstants.focusedBossChallengeKey(trainer.id)),
      behavior: HitTestBehavior.opaque,
      onTap: isUnlocked ? onChallenge : null,
      child: ConstrainedBox(
        constraints: const BoxConstraints(minHeight: 42.0),
        child: PocketRpgCard(
          padding: const EdgeInsets.symmetric(
            vertical: 8.0,
            horizontal: 6.0,
          ),
          backgroundColor: isUnlocked
              ? PocketSpecConstants.ink
              : PocketSpecConstants.mutedSlate,
          borderWidth: PocketSpecConstants.borderWidthThin,
          shadowOffset: 0.0,
          child: Center(
            child: FittedBox(
              fit: BoxFit.scaleDown,
              child: Row(
                mainAxisSize: MainAxisSize.min,
                mainAxisAlignment: MainAxisAlignment.center,
                children: <Widget>[
                  if (!isUnlocked) ...<Widget>[
                    const Icon(
                      Icons.lock,
                      size: PocketSpecConstants.lockIconSizeMedium,
                      color: PocketSpecConstants.uncaughtBg,
                    ),
                    const SizedBox(width: 4.0),
                  ],
                  Text(
                    !isUnlocked
                        ? PocketSpecConstants.lockedBossTooltip
                        : (isDefeated
                            ? '>REMATCH LV.${trainer.baseLevel} (0 BOUNTY / 0 SP)'
                            : '>CHALLENGE LEVEL ${trainer.baseLevel}'),
                    style: PocketRpgPalette.mono(
                      size: PocketSpecConstants.fontHeader,
                      color: isUnlocked
                          ? PocketSpecConstants.goldTag
                          : PocketSpecConstants.uncaughtBg,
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
