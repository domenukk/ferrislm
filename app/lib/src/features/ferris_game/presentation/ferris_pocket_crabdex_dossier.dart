import 'package:flutter/material.dart';

import 'ferris_multiverse_svg_painter.dart';
import 'ferris_pocket_crabdex_evolution_card.dart';
import 'ferris_pocket_crabdex_stats_card.dart';
import 'ferris_pocket_crabdex_types.dart';
import 'ferris_pocket_postgame_models.dart';
import 'ferris_pocket_rpg_widgets.dart';

export 'ferris_pocket_crabdex_evolution_card.dart';
export 'ferris_pocket_crabdex_stats_card.dart';

/// Full-LCD Species Dossier Page with large bold stats, type affinities,
/// lore, evolution chain preview, and sub-page tabs.
class PocketCrabdexDossierView extends StatefulWidget {
  final MultiverseFerrisId species;
  final bool isCaught;
  final int stage;
  final int level;
  final bool isWide;
  final Set<MultiverseFerrisId> shinyCaughtSpecies;
  final Set<PocketSpecNodeId> unlockedSpecs;
  final double permAtkBonus;
  final double permDefBonus;
  final VoidCallback? onBack;
  final VoidCallback? onDeployAsLead;
  final ValueChanged<MultiverseFerrisId> onEvolveSpecies;
  final ValueChanged<MultiverseFerrisId> onSelectSpecies;
  final int initialSubTabIndex;

  const PocketCrabdexDossierView({
    super.key,
    required this.species,
    required this.isCaught,
    required this.stage,
    required this.level,
    required this.isWide,
    this.shinyCaughtSpecies = const <MultiverseFerrisId>{},
    this.unlockedSpecs = const <PocketSpecNodeId>{},
    this.permAtkBonus = 0.0,
    this.permDefBonus = 0.0,
    this.onBack,
    this.onDeployAsLead,
    required this.onEvolveSpecies,
    required this.onSelectSpecies,
    this.initialSubTabIndex = 0,
  });

  @override
  State<PocketCrabdexDossierView> createState() =>
      _PocketCrabdexDossierViewState();
}

class _PocketCrabdexDossierViewState extends State<PocketCrabdexDossierView> {
  late int _subPageIndex; // 0 = BIO & EVO, 1 = STATS & MOVES

  @override
  void initState() {
    super.initState();
    _subPageIndex = widget.initialSubTabIndex.clamp(0, 1);
  }

  @override
  void didUpdateWidget(covariant PocketCrabdexDossierView oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.initialSubTabIndex != oldWidget.initialSubTabIndex) {
      _subPageIndex = widget.initialSubTabIndex.clamp(0, 1);
    }
  }

  void _toggleSubPage() {
    setState(() {
      _subPageIndex = (_subPageIndex + 1) % 2;
    });
  }

  @override
  Widget build(BuildContext context) {
    final MultiverseFerrisId species = widget.species;
    final int stage = widget.stage;
    final int level = widget.level;
    final bool isCaught = widget.isCaught;
    final bool isWide = widget.isWide;
    final int nextEvoLv = stage == 1 ? species.evolveLv2 : species.evolveLv3;

    return PocketRpgCard(
      padding: const EdgeInsets.all(CrabdexUiConstants.sectionSpacing),
      backgroundColor: CrabdexUiConstants.cardCream,
      borderWidth: CrabdexUiConstants.borderWidthThick,
      shadowOffset: CrabdexUiConstants.shadowOffsetStandard,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          _buildTopNavBar(
            species: species,
            stage: stage,
            isCaught: isCaught,
            isWide: isWide,
          ),
          const SizedBox(height: CrabdexUiConstants.badgeSpacing),
          _buildHeroHeader(
            species: species,
            stage: stage,
            level: level,
            isCaught: isCaught,
          ),
          const SizedBox(height: CrabdexUiConstants.badgeSpacing),
          _buildSubTabRow(),
          const SizedBox(height: CrabdexUiConstants.badgeSpacing),
          Expanded(
            child: _subPageIndex == 0
                ? PocketCrabdexEvolutionCard(
                    species: species,
                    isCaught: isCaught,
                    stage: stage,
                    level: level,
                    nextEvoLv: nextEvoLv,
                    onEvolveSpecies: widget.onEvolveSpecies,
                  )
                : PocketCrabdexStatsCard(
                    species: species,
                    stage: stage,
                    level: level,
                    unlockedSpecs: widget.unlockedSpecs,
                    permAtkBonus: widget.permAtkBonus,
                    permDefBonus: widget.permDefBonus,
                  ),
          ),
          if (!isWide) ...<Widget>[
            const SizedBox(height: 4.0),
            _buildQuickSpeciesSwitcher(species),
          ],
        ],
      ),
    );
  }

  Widget _buildTopNavBar({
    required MultiverseFerrisId species,
    required int stage,
    required bool isCaught,
    required bool isWide,
  }) {
    return Row(
      children: <Widget>[
        if (!isWide) ...<Widget>[
          GestureDetector(
            key: const Key('pocket_crabdex_back_btn'),
            behavior: HitTestBehavior.opaque,
            onTap: widget.onBack,
            child: PocketRpgCard(
              padding: const EdgeInsets.symmetric(
                horizontal: 8.0,
                vertical: 3.5,
              ),
              backgroundColor: CrabdexUiConstants.ink,
              borderWidth: CrabdexUiConstants.borderWidthThin,
              shadowOffset: 0.0,
              child: Text(
                '< LIST (B)',
                style: PocketRpgPalette.mono(
                  size: CrabdexUiConstants.fontSub,
                  color: PocketRpgPalette.goldTag,
                ),
              ),
            ),
          ),
          const SizedBox(width: CrabdexUiConstants.badgeSpacing),
        ],
        Expanded(
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Flexible(
                child: PocketScaleDownText(
                  '#${(species.index + 1).toString().padLeft(2, '0')} ${species.stageNameFor(stage)}',
                  fontSize: CrabdexUiConstants.fontTitle,
                  alignment: Alignment.centerLeft,
                ),
              ),
              if (widget.shinyCaughtSpecies.contains(species)) ...<Widget>[
                const SizedBox(width: 4.0),
                const PocketRpgBadge(
                  key: Key('pocket_crabdex_dossier_shiny_badge'),
                  label: PocketShinyHelper.shinyBadgeLabel,
                  backgroundColor: PocketPostgameConstants.shinyGold,
                  textColor: CrabdexUiConstants.ink,
                  fontSize: CrabdexUiConstants.fontSub,
                ),
              ],
            ],
          ),
        ),
        if (widget.onDeployAsLead != null && isCaught)
          GestureDetector(
            key: const Key('pocket_crabdex_deploy_btn'),
            onTap: widget.onDeployAsLead,
            child: PocketRpgCard(
              padding: const EdgeInsets.symmetric(
                horizontal: 8.0,
                vertical: 3.5,
              ),
              backgroundColor: CrabdexUiConstants.activeGreen,
              borderWidth: CrabdexUiConstants.borderWidthThin,
              shadowOffset: 0.0,
              child: Text(
                '>LEAD',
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

  Widget _buildHeroHeader({
    required MultiverseFerrisId species,
    required int stage,
    required int level,
    required bool isCaught,
  }) {
    return PocketRpgCard(
      padding: const EdgeInsets.all(6.0),
      backgroundColor: CrabdexUiConstants.listRowIdle,
      borderWidth: CrabdexUiConstants.borderWidthStandard,
      shadowOffset: 0.0,
      child: Row(
        children: <Widget>[
          PocketRpgCard(
            padding: const EdgeInsets.all(4.0),
            backgroundColor: PocketRpgPalette.meadowMint,
            borderWidth: CrabdexUiConstants.borderWidthThin,
            shadowOffset: 0.0,
            child: SizedBox(
              width: CrabdexUiConstants.dossierHeroSpriteSize,
              height: CrabdexUiConstants.dossierHeroSpriteSize * 0.75,
              child: CustomPaint(
                painter: FerrisMultiverseSvgPainter(
                  species: species,
                  retroLcdTint: true,
                  evolutionStage: stage,
                ),
              ),
            ),
          ),
          const SizedBox(width: CrabdexUiConstants.sectionSpacing),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisAlignment: MainAxisAlignment.center,
              children: <Widget>[
                Row(
                  children: <Widget>[
                    PocketRpgBadge(
                      label: species.type.label,
                      backgroundColor: species.type.badgeColor,
                      textColor: species.type.badgeTextColor,
                      fontSize: CrabdexUiConstants.fontSub,
                      padding: const EdgeInsets.symmetric(
                        horizontal: 6.0,
                        vertical: 2.0,
                      ),
                    ),
                    const SizedBox(width: 4.0),
                    Flexible(
                      child: FittedBox(
                        fit: BoxFit.scaleDown,
                        alignment: Alignment.centerLeft,
                        child: Text(
                          'LV.$level • S$stage/3',
                          style: PocketRpgPalette.mono(
                            size: CrabdexUiConstants.fontSub,
                            color: CrabdexUiConstants.ink,
                          ),
                        ),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 3.0),
                PocketScaleDownText(
                  species.type.matchupSummary,
                  fontSize: CrabdexUiConstants.fontSub,
                  color: PocketRpgPalette.forestGreenText,
                  alignment: Alignment.centerLeft,
                ),
                const SizedBox(height: 2.0),
                Text(
                  'POD: ${isCaught ? "CAUGHT" : "NOT CAUGHT"}',
                  style: PocketRpgPalette.mono(
                    size: CrabdexUiConstants.fontSub,
                    color: CrabdexUiConstants.ink,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildSubTabRow() {
    return Row(
      children: <Widget>[
        _buildSubPageTab(
          label: 'BIO & EVO',
          index: 0,
          isSelected: _subPageIndex == 0,
        ),
        const SizedBox(width: 5.0),
        _buildSubPageTab(
          label: 'STATS & MOVES',
          index: 1,
          isSelected: _subPageIndex == 1,
        ),
        const SizedBox(width: 5.0),
        GestureDetector(
          key: const Key('pocket_crabdex_select_toggle_btn'),
          onTap: _toggleSubPage,
          child: PocketRpgCard(
            padding: const EdgeInsets.symmetric(
              horizontal: 7.0,
              vertical: 4.5,
            ),
            backgroundColor: CrabdexUiConstants.ink,
            borderWidth: CrabdexUiConstants.borderWidthThin,
            shadowOffset: 0.0,
            child: Text(
              'SELECT',
              style: PocketRpgPalette.mono(
                size: CrabdexUiConstants.fontSub,
                color: PocketRpgPalette.goldTag,
              ),
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildQuickSpeciesSwitcher(MultiverseFerrisId species) {
    return SizedBox(
      height: 36.0,
      child: ListView.separated(
        scrollDirection: Axis.horizontal,
        physics: const BouncingScrollPhysics(),
        itemCount: MultiverseFerrisId.values.length,
        separatorBuilder: (_, __) => const SizedBox(width: 4.0),
        itemBuilder: (BuildContext context, int idx) {
          final MultiverseFerrisId s = MultiverseFerrisId.values[idx];
          final bool isCurrent = s == species;
          return GestureDetector(
            key: Key('pocket_crabdex_slot_${s.wireName}'),
            behavior: HitTestBehavior.opaque,
            onTap: () => widget.onSelectSpecies(s),
            child: PocketRpgCard(
              padding: const EdgeInsets.symmetric(
                horizontal: 8.0,
                vertical: 4.0,
              ),
              backgroundColor: isCurrent
                  ? CrabdexUiConstants.listRowSelected
                  : CrabdexUiConstants.cardCream,
              borderWidth: isCurrent
                  ? CrabdexUiConstants.borderWidthStandard
                  : CrabdexUiConstants.borderWidthThin,
              shadowOffset: 0.0,
              child: Center(
                child: Text(
                  '#${(idx + 1).toString().padLeft(2, '0')}',
                  style: PocketRpgPalette.mono(
                    size: CrabdexUiConstants.fontSub,
                    color: CrabdexUiConstants.ink,
                  ).copyWith(
                    fontFeatures: const <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                  ),
                ),
              ),
            ),
          );
        },
      ),
    );
  }

  Widget _buildSubPageTab({
    required String label,
    required int index,
    required bool isSelected,
  }) {
    return Expanded(
      child: GestureDetector(
        key: Key('pocket_crabdex_subtab_$index'),
        behavior: HitTestBehavior.opaque,
        onTap: () => setState(() => _subPageIndex = index),
        child: PocketRpgCard(
          padding: const EdgeInsets.symmetric(vertical: 4.5, horizontal: 6.0),
          backgroundColor: isSelected
              ? CrabdexUiConstants.ink
              : CrabdexUiConstants.listRowIdle,
          borderWidth: CrabdexUiConstants.borderWidthThin,
          shadowOffset: 0.0,
          child: Center(
            child: PocketScaleDownText(
              isSelected ? '>$label' : label,
              fontSize: CrabdexUiConstants.fontSub,
              color: isSelected
                  ? PocketRpgPalette.goldTag
                  : CrabdexUiConstants.ink,
            ),
          ),
        ),
      ),
    );
  }
}
