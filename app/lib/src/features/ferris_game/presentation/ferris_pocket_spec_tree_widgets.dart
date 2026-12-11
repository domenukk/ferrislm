import 'package:flutter/material.dart';

import '../../../core/constants/pocket_battle_constants.dart';
import '../../../core/constants/pocket_spec_constants.dart';
import 'ferris_multiverse_svg_painter.dart';
import 'ferris_pocket_postgame_models.dart';
import 'ferris_pocket_rpg_widgets.dart';

export 'ferris_pocket_boss_carousel_card.dart';

/// 16x16 Pixel-art custom painter for the Elemental Mastery octagonal prism.
class PocketElementalMasteryPrismPainter extends CustomPainter {
  const PocketElementalMasteryPrismPainter();

  static final Paint _sharedPaint = Paint()..isAntiAlias = false;

  @override
  void paint(Canvas canvas, Size size) {
    final Paint p = _sharedPaint;
    const Color ink = PocketSpecConstants.ink;
    final double s = size.width / 16.0;

    void px(int x, int y, int w, int h, Color c) {
      p.color = c;
      canvas.drawRect(
        Rect.fromLTWH(x * s, y * s, w * s + 0.2, h * s + 0.2),
        p,
      );
    }

    // Outer octagonal prism outline
    px(6, 1, 4, 1, ink);
    px(4, 2, 8, 1, ink);
    px(2, 3, 12, 10, ink);
    px(4, 13, 8, 1, ink);
    px(6, 14, 4, 1, ink);

    // Inner rainbow facet gems
    px(6, 2, 4, 3, const Color(0xFFFF6B35)); // Rust/Fire Top
    px(3, 4, 4, 3, const Color(0xFF38BDF8)); // Mecha/Ice Left
    px(9, 4, 4, 3, const Color(0xFFA855F7)); // Void/Astral Right
    px(4, 7, 8, 3, const Color(0xFFFACC15)); // Time Center Prism Core
    px(3, 10, 4, 3, const Color(0xFF2DD4BF)); // Cryo Bottom-Left
    px(9, 10, 4, 3, const Color(0xFFEF4444)); // Magma Bottom-Right
    px(6, 12, 4, 2, const Color(0xFF16A34A)); // Life/Aegis Base

    // Center crystalline sparkle star
    px(7, 7, 2, 2, Colors.white);
    px(6, 8, 4, 1, Colors.white);
  }

  @override
  bool shouldRepaint(
    covariant PocketElementalMasteryPrismPainter oldDelegate,
  ) =>
      false;
}

/// An interactive spec node tile displaying icon, tier, title, status, and effect.
class PocketSpecNodeTile extends StatelessWidget {
  final PocketSpecNodeId node;
  final bool isUnlocked;
  final bool prereqMet;
  final bool canAfford;
  final VoidCallback onTap;

  const PocketSpecNodeTile({
    super.key,
    required this.node,
    required this.isUnlocked,
    required this.prereqMet,
    required this.canAfford,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final bool readyToUnlock = !isUnlocked && prereqMet && canAfford;
    final Color bg = isUnlocked
        ? PocketSpecConstants.caughtMint
        : (readyToUnlock
            ? PocketSpecConstants.rowSelected
            : PocketSpecConstants.uncaughtBg);
    final String badgeText =
        isUnlocked ? '*ON' : (!prereqMet ? 'LOCK' : '${node.costSp}SP');

    return GestureDetector(
      key: Key(PocketSpecConstants.specNodeKey(node)),
      behavior: HitTestBehavior.opaque,
      onTap: onTap,
      child: PocketRpgCard(
        padding: const EdgeInsets.symmetric(horizontal: 5.0, vertical: 3.0),
        backgroundColor: bg,
        borderWidth: isUnlocked
            ? PocketSpecConstants.borderWidthStandard
            : PocketSpecConstants.borderWidthThin,
        shadowOffset: isUnlocked ? PocketSpecConstants.shadowOffsetActive : 0.0,
        child: FittedBox(
          fit: BoxFit.scaleDown,
          alignment: Alignment.centerLeft,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              CustomPaint(
                size: const Size(
                  PocketSpecConstants.nodeIconSize,
                  PocketSpecConstants.nodeIconSize,
                ),
                painter: PocketSpecNodeIconPainter(
                  node: node,
                  isUnlocked: isUnlocked || readyToUnlock,
                  branchColor: node.branch.color,
                ),
              ),
              const SizedBox(width: 4.5),
              Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  Row(
                    mainAxisSize: MainAxisSize.min,
                    children: <Widget>[
                      Text(
                        'T${node.tier} ${node.displayTitle}',
                        style: PocketRpgPalette.mono(
                          size: PocketSpecConstants.fontNodeTitle,
                          color: PocketSpecConstants.ink,
                          weight: FontWeight.w900,
                        ),
                      ),
                      const SizedBox(width: 3.0),
                      PocketRpgBadge(
                        label: badgeText,
                        backgroundColor: isUnlocked
                            ? PocketSpecConstants.activeGreen
                            : PocketSpecConstants.ink,
                        textColor: isUnlocked
                            ? Colors.white
                            : PocketSpecConstants.goldTag,
                        fontSize: PocketSpecConstants.fontBadgeSmall,
                        padding: const EdgeInsets.symmetric(
                          horizontal: 3.5,
                          vertical: 1.0,
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 1.5),
                  Text(
                    node.punchyEffect,
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: PocketRpgPalette.mono(
                      size: PocketSpecConstants.fontNodeDesc,
                      color: PocketSpecConstants.forestGreenText,
                      weight: FontWeight.w800,
                      height: 1.05,
                    ),
                  ),
                ],
              ),
            ],
          ),
        ),
      ),
    );
  }
}

/// A row showing a single spec branch with tier progress, conduits, and node tiles.
class PocketSpecBranchRow extends StatelessWidget {
  final PocketSpecBranch branch;
  final int specPoints;
  final Set<PocketSpecNodeId> unlockedSpecs;
  final ValueChanged<PocketSpecNodeId> onUnlockSpec;
  final bool isWide;

  const PocketSpecBranchRow({
    super.key,
    required this.branch,
    required this.specPoints,
    required this.unlockedSpecs,
    required this.onUnlockSpec,
    required this.isWide,
  });

  @override
  Widget build(BuildContext context) {
    final List<PocketSpecNodeId> nodes = PocketSpecNodeId.values
        .where((PocketSpecNodeId n) => n.branch == branch)
        .toList();
    final int branchUnlocked =
        nodes.where((PocketSpecNodeId n) => unlockedSpecs.contains(n)).length;

    return PocketRpgCard(
      padding: const EdgeInsets.symmetric(horizontal: 5.0, vertical: 3.5),
      backgroundColor: PocketSpecConstants.rowIdle,
      borderWidth: PocketSpecConstants.borderWidthThin,
      shadowOffset: 0.0,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: <Widget>[
              Expanded(
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: <Widget>[
                    PocketRpgBadge(
                      label: branch.label,
                      backgroundColor: branch.color,
                      textColor: Colors.white,
                      fontSize: PocketSpecConstants.fontBranchBadge,
                      padding: const EdgeInsets.symmetric(
                        horizontal: 4.0,
                        vertical: 2.0,
                      ),
                    ),
                    const SizedBox(width: 6.0),
                    Flexible(
                      child: PocketScaleDownText(
                        branch.subtitle.toUpperCase(),
                        fontSize: PocketSpecConstants.fontBadge,
                        color: PocketSpecConstants.darkGreenSubtext,
                        alignment: Alignment.centerLeft,
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(width: 4.0),
              PocketRpgBadge(
                label: 'TIER $branchUnlocked/${nodes.length}',
                backgroundColor: branchUnlocked > 0
                    ? PocketSpecConstants.activeGreen
                    : PocketSpecConstants.mutedSlate,
                textColor: Colors.white,
                fontSize: PocketSpecConstants.fontBadge,
                padding: const EdgeInsets.symmetric(
                  horizontal: 4.0,
                  vertical: 1.5,
                ),
              ),
            ],
          ),
          const SizedBox(height: 3.0),
          Expanded(
            child: Row(
              children: <Widget>[
                for (int i = 0; i < nodes.length; i++) ...<Widget>[
                  if (i > 0)
                    Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 4.0),
                      child: CustomPaint(
                        size: const Size(
                          PocketSpecConstants.conduitSize,
                          PocketSpecConstants.conduitSize,
                        ),
                        painter: PocketSpecConduitPainter(
                          isActive: unlockedSpecs.contains(nodes[i - 1]),
                          activeColor: branch.color,
                        ),
                      ),
                    ),
                  Expanded(
                    child: PocketSpecNodeTile(
                      node: nodes[i],
                      isUnlocked: unlockedSpecs.contains(nodes[i]),
                      prereqMet: nodes[i].prerequisite == null ||
                          unlockedSpecs.contains(nodes[i].prerequisite!),
                      canAfford: specPoints >= nodes[i].costSp,
                      onTap: () => onUnlockSpec(nodes[i]),
                    ),
                  ),
                ],
              ],
            ),
          ),
        ],
      ),
    );
  }
}

/// An interactive training card for Elemental Mastery leveling.
class PocketElementalMasteryCard extends StatelessWidget {
  final int masteryRank;
  final int specPoints;
  final bool canAfford;
  final VoidCallback onTrain;

  const PocketElementalMasteryCard({
    super.key,
    required this.masteryRank,
    required this.specPoints,
    required this.canAfford,
    required this.onTrain,
  });

  @override
  Widget build(BuildContext context) {
    final int clampedRank =
        masteryRank.clamp(0, PocketBattleConstants.maxElementalMasteryRank);
    final bool isMaxRank =
        clampedRank >= PocketBattleConstants.maxElementalMasteryRank;
    final bool canTrain = !isMaxRank && canAfford;
    final int bonusPct =
        clampedRank * PocketSpecConstants.elementalMasteryBonusPctPerRank;

    return GestureDetector(
      key: const Key(PocketSpecConstants.elementalMasteryCardKey),
      behavior: HitTestBehavior.opaque,
      onTap: canTrain ? onTrain : null,
      child: PocketRpgCard(
        key: const Key(PocketSpecConstants.elementalMasteryNodeKey),
        padding: const EdgeInsets.symmetric(horizontal: 5.5, vertical: 3.5),
        backgroundColor: clampedRank > 0
            ? PocketSpecConstants.caughtMint
            : (canTrain
                ? PocketSpecConstants.rowSelected
                : PocketSpecConstants.rowIdle),
        borderWidth: PocketSpecConstants.borderWidthStandard,
        shadowOffset: 0.0,
        child: FittedBox(
          fit: BoxFit.scaleDown,
          alignment: Alignment.centerLeft,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              const CustomPaint(
                size: Size(
                  PocketSpecConstants.prismPainterSize,
                  PocketSpecConstants.prismPainterSize,
                ),
                painter: PocketElementalMasteryPrismPainter(),
              ),
              const SizedBox(width: 5.5),
              Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisAlignment: MainAxisAlignment.center,
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  Row(
                    mainAxisSize: MainAxisSize.min,
                    children: <Widget>[
                      Text(
                        PocketSpecConstants.elementalMasteryTitle,
                        style: PocketRpgPalette.mono(
                          size: PocketSpecConstants.fontNodeTitle,
                          color: PocketSpecConstants.ink,
                          weight: FontWeight.w900,
                        ),
                      ),
                      const SizedBox(width: 4.0),
                      PocketRpgBadge(
                        label:
                            'RANK $clampedRank/${PocketBattleConstants.maxElementalMasteryRank} (+$bonusPct%)',
                        backgroundColor: clampedRank > 0
                            ? PocketSpecConstants.activeGreen
                            : PocketSpecConstants.ink,
                        textColor: Colors.white,
                        fontSize: PocketSpecConstants.fontBadgeSmall,
                        padding: const EdgeInsets.symmetric(
                          horizontal: 4.0,
                          vertical: 1.0,
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 1.5),
                  Text(
                    '+${PocketSpecConstants.elementalMasteryBonusPctPerRank}% PERM ELEM ATK & DEF ACROSS ALL 12 SPECIES',
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: PocketRpgPalette.mono(
                      size: PocketSpecConstants.fontNodeDesc,
                      color: PocketSpecConstants.forestGreenText,
                      weight: FontWeight.w800,
                    ),
                  ),
                ],
              ),
              const SizedBox(width: 4.0),
              PocketRpgBadge(
                label: isMaxRank
                    ? 'MAX (${PocketBattleConstants.maxElementalMasteryRank}/${PocketBattleConstants.maxElementalMasteryRank})'
                    : '>TRAIN (${PocketSpecConstants.elementalMasterySpCost} SP)',
                backgroundColor: isMaxRank
                    ? PocketSpecConstants.activeGreen
                    : (canTrain
                        ? PocketSpecConstants.goldTag
                        : PocketSpecConstants.mutedSlate),
                textColor: canTrain ? PocketSpecConstants.ink : Colors.white,
                fontSize: PocketSpecConstants.fontBadge,
                borderWidth: PocketSpecConstants.borderWidthThin,
                padding: const EdgeInsets.symmetric(
                  horizontal: 5.5,
                  vertical: 3.0,
                ),
                onTap: canTrain ? onTrain : null,
              ),
            ],
          ),
        ),
      ),
    );
  }
}
