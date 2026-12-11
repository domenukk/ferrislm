import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

import 'ferris_multiverse_svg_painter.dart';
import 'ferris_pocket_crabdex_dossier.dart';
import 'ferris_pocket_crabdex_row_tile.dart';
import 'ferris_pocket_crabdex_types.dart';
import 'ferris_pocket_postgame_models.dart';
import 'ferris_pocket_rpg_widgets.dart';

export 'ferris_pocket_crabdex_dossier.dart';
export 'ferris_pocket_crabdex_row_tile.dart';
export 'ferris_pocket_crabdex_types.dart';

/// Paginated Single-Focus 8-Bit CRABDEX Encyclopedia Screen (`DEX` mode):
/// - Scrollable monster list on main/left view (`#01 PRIME FERRIS`... with caught
///   Pokéball icons and bold >= 13px text) + live animated preview sprite.
/// - Selecting an entry / pressing A opens the dedicated full-LCD Species Dossier Page
///   with large bold stats, type affinities, lore, and evolution chain preview.
/// - In the dossier: `SELECT` toggles `BIO & EVO` <-> `STATS & MOVES`, `A` evolves, `B` returns.
class PocketCrabdexView extends StatefulWidget {
  final MultiverseFerrisId selectedSpecies;
  final Set<MultiverseFerrisId> seenSpecies;
  final Set<MultiverseFerrisId> caughtSpecies;
  final Set<MultiverseFerrisId> shinyCaughtSpecies;
  final Set<CrabdexMilestoneTier> claimedMilestones;
  final ValueChanged<CrabdexMilestoneTier>? onClaimMilestone;
  final Map<MultiverseFerrisId, int> evolutionStages;
  final Map<MultiverseFerrisId, int> creatureLevels;
  final double permAtkBonus;
  final double permDefBonus;
  final Set<PocketSpecNodeId> unlockedSpecs;
  final ValueChanged<MultiverseFerrisId> onSelectSpecies;
  final ValueChanged<MultiverseFerrisId> onEvolveSpecies;
  final VoidCallback? onDeployAsLead;
  final int initialSubTabIndex;

  const PocketCrabdexView({
    super.key,
    required this.selectedSpecies,
    required this.seenSpecies,
    required this.caughtSpecies,
    this.shinyCaughtSpecies = const <MultiverseFerrisId>{},
    this.claimedMilestones = const <CrabdexMilestoneTier>{},
    this.onClaimMilestone,
    required this.evolutionStages,
    required this.creatureLevels,
    this.permAtkBonus = 0.0,
    this.permDefBonus = 0.0,
    this.unlockedSpecs = const <PocketSpecNodeId>{},
    required this.onSelectSpecies,
    required this.onEvolveSpecies,
    this.onDeployAsLead,
    this.initialSubTabIndex = 0,
  });

  @override
  State<PocketCrabdexView> createState() => _PocketCrabdexViewState();
}

class _PocketCrabdexViewState extends State<PocketCrabdexView> {
  bool _showingDossier = false;
  late Set<CrabdexMilestoneTier> _claimedMilestones;

  @override
  void initState() {
    super.initState();
    _claimedMilestones =
        Set<CrabdexMilestoneTier>.from(widget.claimedMilestones);
  }

  @override
  void didUpdateWidget(PocketCrabdexView oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!setEquals(widget.claimedMilestones, oldWidget.claimedMilestones)) {
      _claimedMilestones =
          Set<CrabdexMilestoneTier>.from(widget.claimedMilestones);
    }
  }

  void _handleClaimMilestone(CrabdexMilestoneTier tier) {
    if (widget.caughtSpecies.length < tier.requiredCaught) return;
    if (_claimedMilestones.contains(tier)) return;
    setState(() {
      _claimedMilestones.add(tier);
    });
    widget.onClaimMilestone?.call(tier);
  }

  int _stageFor(MultiverseFerrisId s) =>
      (widget.evolutionStages[s] ?? 1).clamp(1, 3);
  int _levelFor(MultiverseFerrisId s) =>
      (widget.creatureLevels[s] ?? 5).clamp(1, 99);

  void _handleSelectSlot(MultiverseFerrisId s) {
    widget.onSelectSpecies(s);
    setState(() {
      _showingDossier = true;
    });
  }

  void _returnToList() {
    setState(() {
      _showingDossier = false;
    });
  }

  @override
  Widget build(BuildContext context) {
    final MultiverseFerrisId species = widget.selectedSpecies;
    final bool isCaught = widget.caughtSpecies.contains(species);
    final int stage = _stageFor(species);
    final int level = _levelFor(species);

    return Container(
      key: const Key('pocket_crabdex_screen'),
      color: CrabdexUiConstants.dotMatrixBg,
      padding: const EdgeInsets.symmetric(
        horizontal: CrabdexUiConstants.mainPaddingH,
        vertical: CrabdexUiConstants.mainPaddingV,
      ),
      child: LayoutBuilder(
        builder: (BuildContext context, BoxConstraints constraints) {
          final bool isWide =
              constraints.maxWidth >= CrabdexUiConstants.minWideWidth;

          if (isWide) {
            // Wide / Desktop layout: Scrollable monster list on left, Full Dossier on right
            return Row(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: <Widget>[
                Expanded(
                  flex: 44,
                  child: _buildMonsterListView(
                    isWide: true,
                    selectedSpecies: species,
                  ),
                ),
                const SizedBox(width: CrabdexUiConstants.sectionSpacing),
                Expanded(
                  flex: 56,
                  child: PocketCrabdexDossierView(
                    species: species,
                    isCaught: isCaught,
                    stage: stage,
                    level: level,
                    isWide: true,
                    initialSubTabIndex: widget.initialSubTabIndex,
                    shinyCaughtSpecies: widget.shinyCaughtSpecies,
                    unlockedSpecs: widget.unlockedSpecs,
                    permAtkBonus: widget.permAtkBonus,
                    permDefBonus: widget.permDefBonus,
                    onDeployAsLead: widget.onDeployAsLead,
                    onEvolveSpecies: widget.onEvolveSpecies,
                    onSelectSpecies: widget.onSelectSpecies,
                  ),
                ),
              ],
            );
          }

          // Portrait / Compact Game Boy layout:
          // Toggle between List with preview sprite and full-screen Dossier
          if (_showingDossier) {
            return PocketCrabdexDossierView(
              species: species,
              isCaught: isCaught,
              stage: stage,
              level: level,
              isWide: false,
              initialSubTabIndex: widget.initialSubTabIndex,
              shinyCaughtSpecies: widget.shinyCaughtSpecies,
              unlockedSpecs: widget.unlockedSpecs,
              permAtkBonus: widget.permAtkBonus,
              permDefBonus: widget.permDefBonus,
              onBack: _returnToList,
              onDeployAsLead: widget.onDeployAsLead,
              onEvolveSpecies: widget.onEvolveSpecies,
              onSelectSpecies: widget.onSelectSpecies,
            );
          }

          return _buildMonsterListView(
            isWide: false,
            selectedSpecies: species,
          );
        },
      ),
    );
  }

  /// Classic Game Boy scrollable monster list with live preview banner.
  Widget _buildMonsterListView({
    required bool isWide,
    required MultiverseFerrisId selectedSpecies,
  }) {
    return PocketRpgCard(
      padding: const EdgeInsets.all(CrabdexUiConstants.sectionSpacing),
      backgroundColor: CrabdexUiConstants.cardCream,
      borderWidth: CrabdexUiConstants.borderWidthThick,
      shadowOffset: CrabdexUiConstants.shadowOffsetStandard,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          _buildListHeaderBar(),
          const SizedBox(height: CrabdexUiConstants.badgeSpacing),
          PocketCrabdexMilestonesRow(
            caughtCount: widget.caughtSpecies.length,
            claimedMilestones: _claimedMilestones,
            onClaimMilestone: _handleClaimMilestone,
          ),
          const SizedBox(height: CrabdexUiConstants.badgeSpacing),
          _buildPreviewBanner(
            isWide: isWide,
            selectedSpecies: selectedSpecies,
          ),
          const SizedBox(height: CrabdexUiConstants.badgeSpacing),
          Expanded(child: _buildSpeciesList(selectedSpecies)),
        ],
      ),
    );
  }

  Widget _buildListHeaderBar() {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: CrabdexUiConstants.mainPaddingH,
        vertical: CrabdexUiConstants.badgeSpacing,
      ),
      color: CrabdexUiConstants.ink,
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: <Widget>[
          const Flexible(
            child: PocketScaleDownText(
              'CRABDEX • MULTIVERSE',
              fontSize: CrabdexUiConstants.fontHeader,
              color: PocketRpgPalette.goldTag,
              alignment: Alignment.centerLeft,
            ),
          ),
          PocketRpgBadge(
            label:
                'CAUGHT ${widget.caughtSpecies.length}/${MultiverseFerrisId.values.length}',
            backgroundColor: CrabdexUiConstants.activeGreen,
            textColor: Colors.white,
            fontSize: CrabdexUiConstants.fontSub,
            padding: const EdgeInsets.symmetric(
              horizontal: 6.0,
              vertical: 2.0,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildPreviewBanner({
    required bool isWide,
    required MultiverseFerrisId selectedSpecies,
  }) {
    final int stage = _stageFor(selectedSpecies);
    final int level = _levelFor(selectedSpecies);
    final bool isCaught = widget.caughtSpecies.contains(selectedSpecies);
    final bool isSeen = widget.seenSpecies.contains(selectedSpecies);

    return PocketRpgCard(
      padding: const EdgeInsets.symmetric(horizontal: 6.0, vertical: 4.0),
      backgroundColor: CrabdexUiConstants.listRowIdle,
      borderWidth: CrabdexUiConstants.borderWidthStandard,
      shadowOffset: 0.0,
      child: Row(
        children: <Widget>[
          SizedBox(
            width: CrabdexUiConstants.previewSpriteSize,
            height: CrabdexUiConstants.previewSpriteSize * 0.72,
            child: CustomPaint(
              painter: FerrisMultiverseSvgPainter(
                species: selectedSpecies,
                retroLcdTint: true,
                evolutionStage: stage,
              ),
            ),
          ),
          const SizedBox(width: CrabdexUiConstants.sectionSpacing),
          Expanded(
            child: _buildPreviewBannerDetails(
              selectedSpecies: selectedSpecies,
              stage: stage,
              level: level,
              isCaught: isCaught,
              isSeen: isSeen,
            ),
          ),
          if (!isWide) ...<Widget>[
            const SizedBox(width: 6.0),
            GestureDetector(
              key: const Key('pocket_crabdex_open_dossier_btn'),
              onTap: () => setState(() => _showingDossier = true),
              child: PocketRpgCard(
                padding: const EdgeInsets.symmetric(
                  horizontal: 8.0,
                  vertical: 5.0,
                ),
                backgroundColor: CrabdexUiConstants.ink,
                borderWidth: CrabdexUiConstants.borderWidthThin,
                shadowOffset: 0.0,
                child: Text(
                  '>INFO',
                  style: PocketRpgPalette.mono(
                    size: CrabdexUiConstants.fontSub,
                    color: PocketRpgPalette.goldTag,
                  ),
                ),
              ),
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildPreviewBannerDetails({
    required MultiverseFerrisId selectedSpecies,
    required int stage,
    required int level,
    required bool isCaught,
    required bool isSeen,
  }) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisAlignment: MainAxisAlignment.center,
      children: <Widget>[
        Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Flexible(
              child: PocketScaleDownText(
                '#${(selectedSpecies.index + 1).toString().padLeft(2, '0')} ${selectedSpecies.stageNameFor(stage)}',
                fontSize: CrabdexUiConstants.fontHeader,
                alignment: Alignment.centerLeft,
              ),
            ),
            if (widget.shinyCaughtSpecies
                .contains(selectedSpecies)) ...<Widget>[
              const SizedBox(width: 4.0),
              const Text(
                PocketShinyHelper.shinyStarMark,
                key: Key('pocket_crabdex_preview_shiny_mark'),
                style: TextStyle(
                  color: PocketPostgameConstants.shinyGoldDeep,
                  fontSize: CrabdexUiConstants.fontHeader,
                  fontWeight: FontWeight.w900,
                ),
              ),
            ],
          ],
        ),
        const SizedBox(height: 2.0),
        Row(
          children: <Widget>[
            PocketRpgBadge(
              label: selectedSpecies.type.label,
              backgroundColor: selectedSpecies.type.badgeColor,
              textColor: selectedSpecies.type.badgeTextColor,
              fontSize: CrabdexUiConstants.fontSub,
              padding: const EdgeInsets.symmetric(
                horizontal: 4.5,
                vertical: 1.0,
              ),
            ),
            const SizedBox(width: 4.0),
            Text(
              isCaught ? 'LV.$level' : (isSeen ? 'SEEN' : 'UNKNOWN'),
              style: PocketRpgPalette.mono(
                size: CrabdexUiConstants.fontSub,
                color: CrabdexUiConstants.ink,
              ),
            ),
          ],
        ),
      ],
    );
  }

  Widget _buildSpeciesList(MultiverseFerrisId selectedSpecies) {
    return ListView.separated(
      itemCount: MultiverseFerrisId.values.length,
      separatorBuilder: (_, __) => const SizedBox(height: 3.5),
      itemBuilder: (BuildContext context, int index) {
        final MultiverseFerrisId s = MultiverseFerrisId.values[index];
        final bool isSel = s == selectedSpecies;
        final bool caught = widget.caughtSpecies.contains(s);
        final bool seen = widget.seenSpecies.contains(s);
        final bool isShiny = widget.shinyCaughtSpecies.contains(s);
        final int st = _stageFor(s);

        return CrabdexListRowTile(
          index: index,
          species: s,
          isSelected: isSel,
          isCaught: caught,
          isSeen: seen,
          isShiny: isShiny,
          stage: st,
          onTap: () => _handleSelectSlot(s),
        );
      },
    );
  }
}
