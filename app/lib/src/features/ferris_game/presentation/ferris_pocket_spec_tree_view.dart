import 'package:flutter/material.dart';

import '../../../core/constants/pocket_battle_constants.dart';
import '../../../core/constants/pocket_spec_constants.dart';
import 'ferris_multiverse_svg_painter.dart';
import 'ferris_pocket_league_models.dart';
import 'ferris_pocket_postgame_models.dart';
import 'ferris_pocket_rpg_widgets.dart';
import 'ferris_pocket_spec_tree_widgets.dart';

// Re-exports for backward compatibility
export '../../../core/constants/pocket_spec_constants.dart';
export 'ferris_pocket_spec_tree_widgets.dart';

// Type aliases for seamless backwards compatibility
typedef SpecBranchRow = PocketSpecBranchRow;
typedef SpecNodeTile = PocketSpecNodeTile;
typedef ElementalMasteryTrainingCard = PocketElementalMasteryCard;
typedef FocusedBossCarouselCard = PocketFocusedBossCarouselCard;

/// 8-Bit SPEC TREE & SILICON LEAGUE Screen (`SPECS` mode):
/// - Talents Tab: Focused 3-Branch talent browser (`Borrow Aegis`, `SIMD Striker`, `Quant Field`)
///   where 1 branch is focused at a time with large 14px bold descriptions and clear T1 -> T2 flow.
/// - League Tab: Focused Gym Master / Top 4 boss carousel with 1 boss focused at a time
///   (Boss portrait, title, type weaknesses, reward bucks, badge status, >CHALLENGE button).
class PocketSpecAndLeagueView extends StatefulWidget {
  final int specPoints;
  final Set<PocketSpecNodeId> unlockedSpecs;
  final Set<String> defeatedTrainerIds;
  final int selectedTrainerIndex;
  final double permAtkBonus;
  final double permDefBonus;
  final double catchBonus;
  final ValueChanged<PocketSpecNodeId> onUnlockSpec;
  final ValueChanged<int> onChallengeTrainer;
  final ValueChanged<int>? onChallengeRematchTrainer;
  final int elementalMasteryRank;
  final VoidCallback? onTrainElementalMastery;
  final int initialSubTabIndex;

  const PocketSpecAndLeagueView({
    super.key,
    required this.specPoints,
    required this.unlockedSpecs,
    required this.defeatedTrainerIds,
    required this.selectedTrainerIndex,
    this.permAtkBonus = 0.0,
    this.permDefBonus = 0.0,
    this.catchBonus = 0.0,
    required this.onUnlockSpec,
    required this.onChallengeTrainer,
    this.onChallengeRematchTrainer,
    this.elementalMasteryRank = 0,
    this.onTrainElementalMastery,
    this.initialSubTabIndex = 0,
  });

  @override
  State<PocketSpecAndLeagueView> createState() =>
      _PocketSpecAndLeagueViewState();
}

class _PocketSpecAndLeagueViewState extends State<PocketSpecAndLeagueView> {
  late int _subTabIndex; // 0 = Spec Talents, 1 = Silicon League
  int _focusedBossIndex = 0; // 0 to 7
  int _localMasteryTrained = 0;
  int _localSpSpentOnMastery = 0;
  bool _isRematchLadder = false;

  int get _effectiveMasteryRank =>
      (widget.elementalMasteryRank + _localMasteryTrained)
          .clamp(0, PocketBattleConstants.maxElementalMasteryRank);

  bool get _isMasteryMaxed =>
      _effectiveMasteryRank >= PocketBattleConstants.maxElementalMasteryRank;

  int get _effectiveSp =>
      (widget.specPoints - _localSpSpentOnMastery).clamp(0, 999);

  void _trainElementalMastery() {
    if (_isMasteryMaxed ||
        _effectiveSp < PocketSpecConstants.elementalMasterySpCost) {
      return;
    }
    if (widget.onTrainElementalMastery != null) {
      widget.onTrainElementalMastery!();
      return;
    }
    setState(() {
      _localMasteryTrained++;
      _localSpSpentOnMastery += PocketSpecConstants.elementalMasterySpCost;
    });
  }

  List<RivalTrainerSpec> get _activeTrainerList {
    final bool rematchUnlocked =
        PocketRematchLeague.isUnlocked(widget.defeatedTrainerIds);
    return (rematchUnlocked && _isRematchLadder)
        ? PocketRematchLeague.rematchTrainers
        : RivalTrainerSpec.allTrainers;
  }

  @override
  void initState() {
    super.initState();
    _subTabIndex = widget.initialSubTabIndex.clamp(0, 1);
    _focusedBossIndex =
        widget.selectedTrainerIndex.clamp(0, _activeTrainerList.length - 1);
  }

  @override
  void didUpdateWidget(covariant PocketSpecAndLeagueView oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.initialSubTabIndex != oldWidget.initialSubTabIndex) {
      _subTabIndex = widget.initialSubTabIndex.clamp(0, 1);
    }
    if (widget.selectedTrainerIndex != oldWidget.selectedTrainerIndex) {
      _focusedBossIndex =
          widget.selectedTrainerIndex.clamp(0, _activeTrainerList.length - 1);
    }
  }

  void _cycleBoss(int delta) {
    setState(() {
      final int len = _activeTrainerList.length;
      _focusedBossIndex = (_focusedBossIndex + delta + len) % len;
    });
  }

  String _activeBonusSummary() {
    final List<String> parts = <String>[];
    final int totalAtk = (widget.permAtkBonus * 100).round() +
        (widget.unlockedSpecs.contains(PocketSpecNodeId.strikerFlashCrit)
            ? (PocketBattleConstants.strikerSpecCritBonus * 100).round()
            : 0);
    final int totalDef = (widget.permDefBonus * 100).round() +
        (widget.unlockedSpecs.contains(PocketSpecNodeId.aegisCarapace)
            ? 25
            : 0);
    final int totalCatch = (widget.catchBonus * 100).round() +
        (widget.unlockedSpecs.contains(PocketSpecNodeId.fieldMagnetPod)
            ? (PocketBattleConstants.specMagnetCatchBonus * 100).round()
            : 0);
    if (totalAtk > 0) parts.add('+$totalAtk% ATK');
    if (totalDef > 0) parts.add('+$totalDef% DEF');
    if (widget.unlockedSpecs.contains(PocketSpecNodeId.aegisDropGuard)) {
      parts.add('25% THORNS');
    }
    if (widget.unlockedSpecs.contains(PocketSpecNodeId.strikerFlashCrit)) {
      parts.add(
        '+${(PocketBattleConstants.strikerOverdriveStep * 100).round()}% OD/HIT',
      );
    }
    if (widget.unlockedSpecs.contains(PocketSpecNodeId.strikerUltimateAwaken)) {
      parts.add('+30% ULT');
    }
    if (totalCatch > 0) parts.add('+$totalCatch% CATCH');
    if (widget.unlockedSpecs.contains(PocketSpecNodeId.fieldSovereignEvolve)) {
      parts.add('EARLY EVO');
    }
    final int masteryRank = _effectiveMasteryRank;
    if (masteryRank > 0) {
      final int masteryPct =
          masteryRank * PocketSpecConstants.elementalMasteryBonusPctPerRank;
      parts.add('+$masteryPct% ELEM MASTER');
    }
    return parts.isEmpty
        ? PocketSpecConstants.investSpPrompt
        : '${PocketSpecConstants.activeBonusPrefix}${parts.join(' • ')}';
  }

  @override
  Widget build(BuildContext context) {
    return Container(
      key: const Key(PocketSpecConstants.screenKey),
      color: PocketSpecConstants.dotMatrixBg,
      padding: const EdgeInsets.symmetric(
        horizontal: PocketSpecConstants.mainPaddingH,
        vertical: PocketSpecConstants.mainPaddingV,
      ),
      child: LayoutBuilder(
        builder: (BuildContext context, BoxConstraints box) {
          final bool isWide = box.maxWidth >= PocketSpecConstants.minWideWidth;

          if (isWide) {
            return Row(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: <Widget>[
                Expanded(
                  flex: 48,
                  child: _buildSpecTalentsPanel(isWide: true),
                ),
                const SizedBox(width: PocketSpecConstants.sectionSpacing),
                Expanded(
                  flex: 52,
                  child: _buildLeaguePantheonPanel(isWide: true),
                ),
              ],
            );
          }

          return Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              _buildPortraitSubTabSwitcher(),
              const SizedBox(height: PocketSpecConstants.badgeSpacing),
              Expanded(
                child: _subTabIndex == 0
                    ? _buildSpecTalentsPanel(isWide: false)
                    : _buildLeaguePantheonPanel(isWide: false),
              ),
            ],
          );
        },
      ),
    );
  }

  Widget _buildPortraitSubTabSwitcher() {
    final int standardDefeated =
        RivalTrainerSpec.defeatedCount(widget.defeatedTrainerIds);
    return Row(
      children: <Widget>[
        Expanded(
          child: GestureDetector(
            key: const Key(PocketSpecConstants.subtabTalentsKey),
            behavior: HitTestBehavior.opaque,
            onTap: () => setState(() => _subTabIndex = 0),
            child: PocketRpgCard(
              padding: const EdgeInsets.symmetric(
                vertical: 4.5,
                horizontal: 6.0,
              ),
              backgroundColor: _subTabIndex == 0
                  ? PocketSpecConstants.ink
                  : PocketSpecConstants.rowIdle,
              borderWidth: PocketSpecConstants.borderWidthThin,
              shadowOffset: 0.0,
              child: Center(
                child: PocketScaleDownText(
                  _subTabIndex == 0
                      ? '>TALENTS (${widget.unlockedSpecs.length}/6)'
                      : 'TALENTS (${widget.unlockedSpecs.length}/6)',
                  fontSize: PocketSpecConstants.fontSub,
                  color: _subTabIndex == 0
                      ? PocketSpecConstants.goldTag
                      : PocketSpecConstants.ink,
                ),
              ),
            ),
          ),
        ),
        const SizedBox(width: 5.0),
        Expanded(
          child: GestureDetector(
            key: const Key(PocketSpecConstants.subtabLeagueKey),
            behavior: HitTestBehavior.opaque,
            onTap: () => setState(() => _subTabIndex = 1),
            child: PocketRpgCard(
              padding: const EdgeInsets.symmetric(
                vertical: 4.5,
                horizontal: 6.0,
              ),
              backgroundColor: _subTabIndex == 1
                  ? PocketSpecConstants.ink
                  : PocketSpecConstants.rowIdle,
              borderWidth: PocketSpecConstants.borderWidthThin,
              shadowOffset: 0.0,
              child: Center(
                child: PocketScaleDownText(
                  _subTabIndex == 1
                      ? (_isRematchLadder
                          ? '>REMATCH (+8)'
                          : '>LEAGUE ($standardDefeated/${RivalTrainerSpec.allTrainers.length})')
                      : 'LEAGUE ($standardDefeated/${RivalTrainerSpec.allTrainers.length})',
                  fontSize: PocketSpecConstants.fontSub,
                  color: _subTabIndex == 1
                      ? (_isRematchLadder
                          ? PocketPostgameConstants.rematchPurple
                          : PocketSpecConstants.goldTag)
                      : PocketSpecConstants.ink,
                ),
              ),
            ),
          ),
        ),
      ],
    );
  }

  /// Focused 3-Branch Talent Browser where 1 branch is focused at a time with
  /// large 14px bold descriptions and clear T1 -> T2 flow.
  Widget _buildSpecTalentsPanel({required bool isWide}) {
    return PocketRpgCard(
      padding: const EdgeInsets.all(PocketSpecConstants.sectionSpacing),
      backgroundColor: PocketSpecConstants.cardCream,
      borderWidth: PocketSpecConstants.borderWidthThick,
      shadowOffset: PocketSpecConstants.shadowOffsetStandard,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          // Header Bar with SP count
          Container(
            padding: const EdgeInsets.symmetric(
              horizontal: PocketSpecConstants.mainPaddingH,
              vertical: PocketSpecConstants.badgeSpacing,
            ),
            color: PocketSpecConstants.ink,
            child: Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: <Widget>[
                const Flexible(
                  child: PocketScaleDownText(
                    PocketSpecConstants.specTreeTalentsTitle,
                    fontSize: PocketSpecConstants.fontHeader,
                    color: PocketSpecConstants.goldTag,
                    alignment: Alignment.centerLeft,
                  ),
                ),
                PocketRpgBadge(
                  label: 'SP: $_effectiveSp (${widget.unlockedSpecs.length}/6)',
                  backgroundColor: _effectiveSp > 0
                      ? PocketSpecConstants.activeGreen
                      : PocketSpecConstants.mutedSlate,
                  textColor: Colors.white,
                  fontSize: PocketSpecConstants.fontSub,
                  padding: const EdgeInsets.symmetric(
                    horizontal: 6.0,
                    vertical: 2.0,
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(height: 3.5),

          // Active bonus summary banner
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 6.5, vertical: 3.0),
            color: PocketSpecConstants.meadowMint,
            child: PocketScaleDownText(
              _activeBonusSummary(),
              fontSize: PocketSpecConstants.fontSub,
              color: PocketSpecConstants.forestGreenText,
              alignment: Alignment.centerLeft,
            ),
          ),
          const SizedBox(height: 4.5),
          for (int i = 0; i < PocketSpecBranch.values.length; i++) ...<Widget>[
            if (i > 0) const SizedBox(height: 4.5),
            Expanded(
              flex: 10,
              child: PocketSpecBranchRow(
                branch: PocketSpecBranch.values[i],
                specPoints: _effectiveSp,
                unlockedSpecs: widget.unlockedSpecs,
                onUnlockSpec: widget.onUnlockSpec,
                isWide: isWide,
              ),
            ),
          ],
          const SizedBox(height: 4.0),
          Expanded(
            flex: 8,
            child: PocketElementalMasteryCard(
              masteryRank: _effectiveMasteryRank,
              specPoints: _effectiveSp,
              canAfford: !_isMasteryMaxed &&
                  _effectiveSp >= PocketSpecConstants.elementalMasterySpCost,
              onTrain: _trainElementalMastery,
            ),
          ),
        ],
      ),
    );
  }

  /// Focused Gym Master / Top 4 Boss Carousel with 1 boss focused at a time.
  Widget _buildLeaguePantheonPanel({required bool isWide}) {
    final bool rematchUnlocked =
        PocketRematchLeague.isUnlocked(widget.defeatedTrainerIds);
    final bool useRematch = rematchUnlocked && _isRematchLadder;
    final List<RivalTrainerSpec> trainers = useRematch
        ? PocketRematchLeague.rematchTrainers
        : RivalTrainerSpec.allTrainers;
    final int safeBossIndex = _focusedBossIndex.clamp(0, trainers.length - 1);
    final RivalTrainerSpec boss = trainers[safeBossIndex];
    final bool isDefeated = widget.defeatedTrainerIds.contains(boss.id);
    final bool isCurrentBossUnlocked = useRematch
        ? PocketRematchLeague.isTrainerUnlocked(
            safeBossIndex,
            widget.defeatedTrainerIds,
          )
        : RivalTrainerSpec.isTrainerUnlocked(
            safeBossIndex,
            widget.defeatedTrainerIds,
          );

    return PocketRpgCard(
      padding: const EdgeInsets.all(PocketSpecConstants.sectionSpacing),
      backgroundColor: PocketSpecConstants.cardCream,
      borderWidth: PocketSpecConstants.borderWidthThick,
      shadowOffset: PocketSpecConstants.shadowOffsetStandard,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          _buildLeagueHeaderBar(
            rematchUnlocked: rematchUnlocked,
            useRematch: useRematch,
            trainerCount: trainers.length,
          ),
          const SizedBox(height: 4.0),
          _buildBossLadderStrip(
            trainers: trainers,
            safeBossIndex: safeBossIndex,
            useRematch: useRematch,
          ),
          const SizedBox(height: 5.0),
          Expanded(
            child: PocketFocusedBossCarouselCard(
              index: safeBossIndex,
              trainer: boss,
              isDefeated: isDefeated,
              isUnlocked: isCurrentBossUnlocked,
              onPrev: () => _cycleBoss(-1),
              onNext: () => _cycleBoss(1),
              onChallenge: () {
                if (useRematch && widget.onChallengeRematchTrainer != null) {
                  widget.onChallengeRematchTrainer!(safeBossIndex);
                } else {
                  widget.onChallengeTrainer(safeBossIndex);
                }
              },
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildLeagueHeaderBar({
    required bool rematchUnlocked,
    required bool useRematch,
    required int trainerCount,
  }) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: PocketSpecConstants.mainPaddingH,
        vertical: PocketSpecConstants.badgeSpacing,
      ),
      color: PocketSpecConstants.ink,
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: <Widget>[
          Flexible(
            child: PocketScaleDownText(
              useRematch
                  ? PocketSpecConstants.rematchLeagueTitle
                  : PocketSpecConstants.gymLeagueTop4Title,
              fontSize: PocketSpecConstants.fontHeader,
              color: useRematch
                  ? PocketPostgameConstants.rematchPurple
                  : PocketSpecConstants.goldTag,
              alignment: Alignment.centerLeft,
            ),
          ),
          if (rematchUnlocked) ...<Widget>[
            const SizedBox(width: 4.0),
            GestureDetector(
              key: const Key(PocketSpecConstants.rematchToggleKey),
              behavior: HitTestBehavior.opaque,
              onTap: () => setState(() {
                _isRematchLadder = !_isRematchLadder;
                _focusedBossIndex = 0;
              }),
              child: PocketRpgBadge(
                label: _isRematchLadder ? 'REMATCH' : 'STANDARD',
                backgroundColor: _isRematchLadder
                    ? PocketPostgameConstants.rematchPurple
                    : PocketSpecConstants.top4Gold,
                textColor: Colors.white,
                fontSize: PocketSpecConstants.fontSub,
                padding: const EdgeInsets.symmetric(
                  horizontal: 4.5,
                  vertical: 1.5,
                ),
              ),
            ),
          ],
          const SizedBox(width: 4.0),
          PocketRpgBadge(
            label: useRematch
                ? 'R: ${PocketRematchLeague.defeatedCount(widget.defeatedTrainerIds)}/$trainerCount'
                : 'B: ${RivalTrainerSpec.defeatedCount(widget.defeatedTrainerIds)}/$trainerCount',
            backgroundColor: useRematch
                ? PocketPostgameConstants.rematchPurpleDark
                : PocketSpecConstants.top4Gold,
            textColor: Colors.white,
            fontSize: PocketSpecConstants.fontSub,
            padding: const EdgeInsets.symmetric(
              horizontal: 4.5,
              vertical: 1.5,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildBossLadderStrip({
    required List<RivalTrainerSpec> trainers,
    required int safeBossIndex,
    required bool useRematch,
  }) {
    return SizedBox(
      height: 36.0,
      child: ListView.separated(
        scrollDirection: Axis.horizontal,
        physics: const BouncingScrollPhysics(),
        itemCount: trainers.length,
        separatorBuilder: (_, __) => const SizedBox(width: 4.0),
        itemBuilder: (BuildContext context, int i) {
          return _buildBossLadderItem(
            trainers: trainers,
            index: i,
            safeBossIndex: safeBossIndex,
            useRematch: useRematch,
          );
        },
      ),
    );
  }

  Widget _buildBossLadderItem({
    required List<RivalTrainerSpec> trainers,
    required int index,
    required int safeBossIndex,
    required bool useRematch,
  }) {
    final RivalTrainerSpec t = trainers[index];
    final bool isCurrent = index == safeBossIndex;
    final bool won = widget.defeatedTrainerIds.contains(t.id);
    final bool isUnlocked = useRematch
        ? PocketRematchLeague.isTrainerUnlocked(
            index,
            widget.defeatedTrainerIds,
          )
        : RivalTrainerSpec.isTrainerUnlocked(
            index,
            widget.defeatedTrainerIds,
          );
    final String prefix = useRematch ? 'R-' : '';
    final String label = t.isTopFour
        ? (t.tier == TrainerLeagueTier.champion
            ? '${prefix}CHAMP'
            : '$prefix${'T4 #${index - 3}'}')
        : '$prefix${'G#${index + 1}'}';

    final Key challengeKey = Key(PocketSpecConstants.challengeTrainerKey(t.id));

    return GestureDetector(
      key: challengeKey,
      behavior: HitTestBehavior.opaque,
      onTap: () {
        if (!isCurrent) {
          setState(() => _focusedBossIndex = index);
          return;
        }
        if (isUnlocked) {
          if (useRematch && widget.onChallengeRematchTrainer != null) {
            widget.onChallengeRematchTrainer!(index);
          } else {
            widget.onChallengeTrainer(index);
          }
        }
      },
      child: ConstrainedBox(
        constraints: const BoxConstraints(minHeight: 34.0, minWidth: 46.0),
        child: PocketRpgCard(
          padding: const EdgeInsets.symmetric(
            horizontal: 8.0,
            vertical: 6.0,
          ),
          backgroundColor: isCurrent
              ? PocketSpecConstants.rowSelected
              : (won
                  ? PocketSpecConstants.caughtMint
                  : (!isUnlocked
                      ? PocketSpecConstants.uncaughtBg
                      : PocketSpecConstants.rowIdle)),
          borderWidth: isCurrent
              ? PocketSpecConstants.borderWidthStandard
              : PocketSpecConstants.borderWidthThin,
          shadowOffset: 0.0,
          child: Center(
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                if (!isUnlocked) ...<Widget>[
                  const Icon(
                    Icons.lock,
                    size: PocketSpecConstants.lockIconSize,
                    color: PocketSpecConstants.mutedSlate,
                  ),
                  const SizedBox(width: 2.0),
                ],
                Text(
                  label,
                  style: PocketRpgPalette.mono(
                    size: PocketSpecConstants.fontSub,
                    color: !isUnlocked
                        ? PocketSpecConstants.mutedSlate
                        : PocketSpecConstants.ink,
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
