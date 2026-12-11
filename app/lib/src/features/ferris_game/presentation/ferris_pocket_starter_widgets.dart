import 'package:flutter/material.dart';

import 'ferris_multiverse_svg_painter.dart';
import 'ferris_pocket_journey_types.dart';
import 'ferris_pocket_rpg_widgets.dart';

/// Selectable mini-card in the 3-starter carousel strip.
class StarterMiniCard extends StatelessWidget {
  final MultiverseFerrisId species;
  final bool isSelected;
  final int index;
  final ValueChanged<int> onSelected;

  const StarterMiniCard({
    super.key,
    required this.species,
    required this.isSelected,
    required this.index,
    required this.onSelected,
  });

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      key: Key('pocket_starter_card_${species.wireName}'),
      behavior: HitTestBehavior.opaque,
      onTap: () => onSelected(index),
      child: PocketRpgCard(
        padding: const EdgeInsets.symmetric(horizontal: 6.0, vertical: 3.5),
        backgroundColor: isSelected
            ? StarterModalTokens.cardSelected
            : StarterModalTokens.cardIdle,
        borderWidth: isSelected
            ? StarterModalTokens.borderWidthThick
            : StarterModalTokens.borderWidthThin,
        shadowOffset: isSelected ? StarterModalTokens.shadowOffset : 0.0,
        child: Column(
          children: <Widget>[
            SizedBox(
              width: StarterModalTokens.miniSpriteSize,
              height: StarterModalTokens.miniSpriteSize,
              child: CustomPaint(
                painter: FerrisMultiverseSvgPainter(
                  species: species,
                  retroLcdTint: true,
                ),
              ),
            ),
            const SizedBox(height: 2.0),
            FittedBox(
              fit: BoxFit.scaleDown,
              child: Text(
                species.stageNameFor(1),
                style: PocketRpgPalette.mono(
                  size: StarterModalTokens.fontSubtitle,
                  color: isSelected
                      ? StarterModalTokens.warningRed
                      : StarterModalTokens.ink,
                  weight: FontWeight.w900,
                ),
              ),
            ),
            const SizedBox(height: 2.0),
            PocketRpgBadge(
              label: species.type.label,
              backgroundColor: species.type.badgeColor,
              textColor: species.type.badgeTextColor,
              fontSize: 8.0,
              padding: const EdgeInsets.symmetric(
                horizontal: 4.0,
                vertical: 1.0,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

/// Focused starter detail card with large SVG sprite, HP/ATK/DEF/SPD stat bars,
/// Strong vs / Weak vs hints, and 2 signature moves.
class StarterDetailCard extends StatelessWidget {
  final MultiverseFerrisId starter;
  final String description;

  const StarterDetailCard({
    super.key,
    required this.starter,
    required this.description,
  });

  static const double _maxStarterStat = 120.0;
  static const int _starterLevel = PocketJourneyConstants.starterLevel;

  @override
  Widget build(BuildContext context) {
    final int hp = starter.baseHp + (_starterLevel * 6);
    final int atk = starter.atkAt(_starterLevel, 1);
    final int def = starter.defAt(_starterLevel, 1);
    final int spd = starter.spdAt(_starterLevel, 1);
    final List<MultiverseMove> sigMoves =
        starter.movesForStage(1).take(2).toList();
    final String strongList = starter.type.strongAgainstAll.join(', ');
    final String weakList = starter.type.weakAgainstAll.join(', ');

    return PocketRpgCard(
      padding: const EdgeInsets.all(StarterModalTokens.cardPadding),
      backgroundColor: StarterModalTokens.cardSelected,
      borderWidth: StarterModalTokens.borderWidthThin,
      shadowOffset: 0.0,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              SizedBox(
                width: StarterModalTokens.spriteSize,
                height: StarterModalTokens.spriteSize,
                child: CustomPaint(
                  painter: FerrisMultiverseSvgPainter(
                    species: starter,
                    retroLcdTint: true,
                  ),
                ),
              ),
              const SizedBox(width: 8.0),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    Wrap(
                      spacing: 5.0,
                      runSpacing: 2.0,
                      crossAxisAlignment: WrapCrossAlignment.center,
                      children: <Widget>[
                        Text(
                          starter.displayName.toUpperCase(),
                          style: PocketRpgPalette.mono(
                            size: StarterModalTokens.fontTitle,
                            color: StarterModalTokens.ink,
                            weight: FontWeight.w900,
                          ),
                        ),
                        PocketRpgBadge(
                          label: starter.type.label,
                          backgroundColor: starter.type.badgeColor,
                          textColor: starter.type.badgeTextColor,
                          fontSize: StarterModalTokens.fontSubtitle,
                          padding: const EdgeInsets.symmetric(
                            horizontal: 5.0,
                            vertical: 1.0,
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 3.0),
                    Text(
                      description,
                      style: PocketRpgPalette.mono(
                        size: StarterModalTokens.fontBody,
                        color: PocketRpgPalette.darkGreenSubtext,
                        weight: FontWeight.w700,
                        height: 1.15,
                      ),
                    ),
                    const SizedBox(height: 4.0),
                    Wrap(
                      spacing: 6.0,
                      runSpacing: 2.0,
                      children: <Widget>[
                        Text(
                          'Strong vs: $strongList',
                          style: PocketRpgPalette.mono(
                            size: 8.5,
                            color: const Color(0xFF15803D),
                            weight: FontWeight.w900,
                          ),
                        ),
                        Text(
                          '· Weak vs: $weakList',
                          style: PocketRpgPalette.mono(
                            size: 8.5,
                            color: const Color(0xFFB91C1C),
                            weight: FontWeight.w900,
                          ),
                        ),
                      ],
                    ),
                  ],
                ),
              ),
            ],
          ),
          const SizedBox(height: 6.0),
          Row(
            children: <Widget>[
              Expanded(
                child: _StarterStatBar(
                  label: 'HP',
                  value: hp,
                  maxVal: 140.0,
                  color: const Color(0xFF16A34A),
                ),
              ),
              const SizedBox(width: 6.0),
              Expanded(
                child: _StarterStatBar(
                  label: 'ATK',
                  value: atk,
                  maxVal: _maxStarterStat,
                  color: const Color(0xFFEA580C),
                ),
              ),
            ],
          ),
          const SizedBox(height: 3.0),
          Row(
            children: <Widget>[
              Expanded(
                child: _StarterStatBar(
                  label: 'DEF',
                  value: def,
                  maxVal: _maxStarterStat,
                  color: const Color(0xFF0284C7),
                ),
              ),
              const SizedBox(width: 6.0),
              Expanded(
                child: _StarterStatBar(
                  label: 'SPD',
                  value: spd,
                  maxVal: _maxStarterStat,
                  color: const Color(0xFF9333EA),
                ),
              ),
            ],
          ),
          const SizedBox(height: 5.0),
          Row(
            children: <Widget>[
              for (int i = 0; i < sigMoves.length; i++) ...<Widget>[
                if (i > 0) const SizedBox(width: 4.0),
                Expanded(
                  child: Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 5.0,
                      vertical: 3.0,
                    ),
                    decoration: BoxDecoration(
                      color: const Color(0xFFF8FCEF),
                      border: Border.all(
                        color: StarterModalTokens.ink,
                        width: 1.2,
                      ),
                    ),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: <Widget>[
                        FittedBox(
                          fit: BoxFit.scaleDown,
                          alignment: Alignment.centerLeft,
                          child: Row(
                            mainAxisSize: MainAxisSize.min,
                            children: <Widget>[
                              Icon(
                                sigMoves[i].category.icon,
                                size: 9.5,
                                color: StarterModalTokens.ink,
                              ),
                              const SizedBox(width: 2.5),
                              Text(
                                sigMoves[i].name,
                                style: PocketRpgPalette.mono(
                                  size: 8.8,
                                  color: StarterModalTokens.ink,
                                  weight: FontWeight.w900,
                                ),
                              ),
                            ],
                          ),
                        ),
                        const SizedBox(height: 1.5),
                        Row(
                          children: <Widget>[
                            PocketRpgBadge(
                              label: sigMoves[i].type.label,
                              backgroundColor: sigMoves[i].type.badgeColor,
                              textColor: Colors.white,
                              fontSize: 7.5,
                              padding: const EdgeInsets.symmetric(
                                horizontal: 3.5,
                                vertical: 0.5,
                              ),
                            ),
                            const SizedBox(width: 4.0),
                            Flexible(
                              child: FittedBox(
                                fit: BoxFit.scaleDown,
                                alignment: Alignment.centerLeft,
                                child: Text(
                                  sigMoves[i].power > 0
                                      ? 'PWR ${sigMoves[i].power}'
                                      : sigMoves[i].effectTag,
                                  style: PocketRpgPalette.mono(
                                    size: 8.0,
                                    color: PocketRpgPalette.forestGreenText,
                                    weight: FontWeight.w800,
                                  ),
                                ),
                              ),
                            ),
                          ],
                        ),
                      ],
                    ),
                  ),
                ),
              ],
            ],
          ),
        ],
      ),
    );
  }
}

class _StarterStatBar extends StatelessWidget {
  final String label;
  final int value;
  final double maxVal;
  final Color color;

  const _StarterStatBar({
    required this.label,
    required this.value,
    required this.maxVal,
    required this.color,
  });

  @override
  Widget build(BuildContext context) {
    final double ratio = (value / maxVal).clamp(0.08, 1.0);
    return Row(
      children: <Widget>[
        SizedBox(
          width: 24.0,
          child: Text(
            label,
            style: PocketRpgPalette.mono(
              size: 8.5,
              color: StarterModalTokens.ink,
              weight: FontWeight.w900,
            ),
          ),
        ),
        Expanded(
          child: Container(
            height: 7.0,
            decoration: BoxDecoration(
              color: const Color(0xFFDCECC4),
              border: Border.all(color: StarterModalTokens.ink, width: 1.0),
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
          width: 22.0,
          child: Text(
            '$value',
            textAlign: TextAlign.right,
            style: PocketRpgPalette.mono(
              size: 8.5,
              color: StarterModalTokens.ink,
              weight: FontWeight.w900,
            ).copyWith(
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
        ),
      ],
    );
  }
}

/// Confirmation overlay protecting against accidental starter picks or journey resets.
class StarterConfirmOverlay extends StatelessWidget {
  final MultiverseFerrisId starter;
  final bool isRestart;
  final int confirmChoiceIndex;
  final ValueChanged<MultiverseFerrisId> onConfirm;
  final VoidCallback onCancel;

  const StarterConfirmOverlay({
    super.key,
    required this.starter,
    required this.isRestart,
    required this.confirmChoiceIndex,
    required this.onConfirm,
    required this.onCancel,
  });

  @override
  Widget build(BuildContext context) {
    return Positioned.fill(
      child: Container(
        key: const Key('pocket_starter_confirm_dialog'),
        color: StarterModalTokens.darkOverlay,
        padding: const EdgeInsets.all(8.0),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: <Widget>[
            Text(
              isRestart
                  ? 'RESTART POCKET CRABS JOURNEY?'
                  : 'BEGIN WITH ${starter.displayName.toUpperCase()}?',
              textAlign: TextAlign.center,
              style: PocketRpgPalette.mono(
                size: StarterModalTokens.fontTitle,
                color: StarterModalTokens.goldTag,
                weight: FontWeight.w900,
              ),
            ),
            const SizedBox(height: 4.0),
            Text(
              isRestart
                  ? 'WARNING: ALL PROGRESS, BADGES, AND TALENTS WILL RESET!'
                  : 'STARTS AT LV 5 • OTHER STARTERS APPEAR IN THE WILD!',
              textAlign: TextAlign.center,
              style: PocketRpgPalette.mono(
                size: StarterModalTokens.fontSubtitle,
                color: isRestart
                    ? StarterModalTokens.alertPink
                    : PocketRpgPalette.cream,
                weight: FontWeight.w700,
              ),
            ),
            const SizedBox(height: 8.0),
            Row(
              mainAxisAlignment: MainAxisAlignment.center,
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                GestureDetector(
                  key: const Key('pocket_starter_confirm_button'),
                  behavior: HitTestBehavior.opaque,
                  onTap: () => onConfirm(starter),
                  child: PocketRpgCard(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 6.0,
                      vertical: 3.5,
                    ),
                    backgroundColor: confirmChoiceIndex == 0
                        ? StarterModalTokens.confirmGreen
                        : StarterModalTokens.cardIdle,
                    borderWidth: StarterModalTokens.borderWidthThick,
                    shadowOffset: 0.0,
                    child: Text(
                      confirmChoiceIndex == 0 ? '> [A] CONFIRM' : '   CONFIRM',
                      style: PocketRpgPalette.mono(
                        size: StarterModalTokens.fontSubtitle,
                        color: confirmChoiceIndex == 0
                            ? Colors.white
                            : StarterModalTokens.ink,
                        weight: FontWeight.w900,
                      ),
                    ),
                  ),
                ),
                const SizedBox(width: 6.0),
                GestureDetector(
                  key: const Key('pocket_starter_cancel_button'),
                  behavior: HitTestBehavior.opaque,
                  onTap: onCancel,
                  child: PocketRpgCard(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 6.0,
                      vertical: 3.5,
                    ),
                    backgroundColor: confirmChoiceIndex == 1
                        ? StarterModalTokens.warningRed
                        : StarterModalTokens.cardIdle,
                    borderWidth: StarterModalTokens.borderWidthThick,
                    shadowOffset: 0.0,
                    child: Text(
                      confirmChoiceIndex == 1 ? '> [B] CANCEL' : '   CANCEL',
                      style: PocketRpgPalette.mono(
                        size: StarterModalTokens.fontSubtitle,
                        color: confirmChoiceIndex == 1
                            ? Colors.white
                            : StarterModalTokens.ink,
                        weight: FontWeight.w900,
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }
}

/// Accessible navigation button for PREV / NEXT cycling in starter picker.
class StarterNavButton extends StatelessWidget {
  final String label;
  final VoidCallback? onTap;

  const StarterNavButton({
    super.key,
    required this.label,
    this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      behavior: HitTestBehavior.opaque,
      onTap: onTap,
      child: ConstrainedBox(
        constraints: const BoxConstraints(minHeight: 44.0, minWidth: 44.0),
        child: PocketRpgCard(
          padding: const EdgeInsets.symmetric(horizontal: 6.0, vertical: 4.0),
          backgroundColor: StarterModalTokens.cardIdle,
          borderWidth: StarterModalTokens.borderWidthThin,
          shadowOffset: 0.0,
          child: Center(
            child: Text(
              label,
              style: PocketRpgPalette.mono(
                size: StarterModalTokens.fontPrompt,
                color: StarterModalTokens.ink,
                weight: FontWeight.w800,
              ),
            ),
          ),
        ),
      ),
    );
  }
}
