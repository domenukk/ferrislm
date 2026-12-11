part of 'ferris_pocket_roster_view.dart';

class _PocketPartyLeadInspectorCard extends StatelessWidget {
  final MultiverseFerrisId leadFerris;
  final int stage;
  final int level;
  final int hp;
  final int maxHp;
  final List<MultiverseFerrisId> activeParty;
  final double sanctuaryMood;
  final VoidCallback? onHealParty;

  const _PocketPartyLeadInspectorCard({
    required this.leadFerris,
    required this.stage,
    required this.level,
    required this.hp,
    required this.maxHp,
    required this.activeParty,
    required this.sanctuaryMood,
    this.onHealParty,
  });

  @override
  Widget build(BuildContext context) {
    final String stageName = leadFerris.stageNameFor(stage);
    final double hpRatio = (hp / (maxHp > 0 ? maxHp : 1)).clamp(0.0, 1.0);

    return PocketRpgCard(
      padding: const EdgeInsets.all(7.0),
      backgroundColor: PocketRosterMartUiConstants.cardCream,
      borderWidth: PocketRosterMartUiConstants.borderWidthStandard,
      shadowOffset: PocketRosterMartUiConstants.shadowOffsetStandard,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          _buildHeaderRow(),
          const SizedBox(height: 6.0),
          Expanded(
            child: Row(
              children: <Widget>[
                Container(
                  width: 90.0,
                  decoration: BoxDecoration(
                    color: PocketRpgPalette.meadowMint,
                    border: Border.all(
                      color: PocketRosterMartUiConstants.ink,
                      width: 1.5,
                    ),
                  ),
                  child: Center(
                    child: CustomPaint(
                      size: const Size(64.0, 64.0),
                      painter: FerrisMultiverseSvgPainter(
                        species: leadFerris,
                        retroLcdTint: true,
                        evolutionStage: stage,
                      ),
                    ),
                  ),
                ),
                const SizedBox(width: 8.0),
                Expanded(child: _buildLeadStatsColumn(stageName, hpRatio)),
              ],
            ),
          ),
          const SizedBox(height: 6.0),
          _buildPartySlotsRow(),
        ],
      ),
    );
  }

  Widget _buildHeaderRow() {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 6.0, vertical: 2.5),
      color: PocketRosterMartUiConstants.ink,
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: <Widget>[
          const Text(
            'LEAD SENTINEL DOSSIER',
            style: TextStyle(
              color: PocketRosterMartUiConstants.goldTag,
              fontSize: PocketRosterMartUiConstants.fontSub,
              fontWeight: FontWeight.w800,
            ),
          ),
          Text(
            'STAGE $stage • LV.$level',
            style: PocketRpgPalette.mono(
              size: PocketRosterMartUiConstants.fontSub,
              color: Colors.white,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildLeadStatsColumn(String stageName, double hpRatio) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisAlignment: MainAxisAlignment.spaceEvenly,
      children: <Widget>[
        Text(
          stageName,
          style: const TextStyle(
            color: PocketRosterMartUiConstants.ink,
            fontSize: 14.0,
            fontWeight: FontWeight.w900,
          ),
        ),
        Row(
          children: <Widget>[
            Text(
              'HP: $hp/$maxHp',
              style: PocketRpgPalette.mono(
                size: 11.5,
                color: PocketRosterMartUiConstants.ink,
              ),
            ),
            const SizedBox(width: 6.0),
            Expanded(
              child: ClipRRect(
                borderRadius: BorderRadius.circular(2.0),
                child: LinearProgressIndicator(
                  value: hpRatio,
                  minHeight: 6.0,
                  backgroundColor: const Color(0xFFCBD5E1),
                  valueColor: AlwaysStoppedAnimation<Color>(
                    hpRatio > 0.5
                        ? PocketRosterMartUiConstants.activeGreen
                        : const Color(0xFFEF4444),
                  ),
                ),
              ),
            ),
          ],
        ),
        Text(
          hp > 0
              ? 'SANCTUARY MOOD: ${(sanctuaryMood * 100).toInt()}% • READY FOR BATTLE'
              : 'SANCTUARY MOOD: ${(sanctuaryMood * 100).toInt()}% • FAINTED (HEAL AT CENTER)',
          style: PocketRpgPalette.mono(
            size: 10.0,
            color: hp > 0 ? const Color(0xFF0284C7) : const Color(0xFFDC2626),
          ),
        ),
      ],
    );
  }

  Widget _buildPartySlotsRow() {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 6.0, vertical: 4.0),
      decoration: BoxDecoration(
        color: PocketRpgPalette.rowIdle,
        border: Border.all(color: PocketRosterMartUiConstants.ink, width: 1.0),
      ),
      child: FittedBox(
        fit: BoxFit.scaleDown,
        alignment: Alignment.centerLeft,
        child: Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: <Widget>[
            const Text(
              'ACTIVE PARTY:',
              style: TextStyle(
                color: PocketRosterMartUiConstants.ink,
                fontSize: 10.5,
                fontWeight: FontWeight.w800,
              ),
            ),
            const SizedBox(width: 6.0),
            for (int i = 0; i < 3; i++) ...<Widget>[
              if (i > 0) const SizedBox(width: 6.0),
              if (i < activeParty.length)
                PocketRpgBadge(
                  label:
                      '${i > 0 ? "• " : ""}P${i + 1}: ${activeParty[i].displayName}',
                  backgroundColor: activeParty[i] == leadFerris
                      ? PocketRosterMartUiConstants.leadOrange
                      : PocketRosterMartUiConstants.ink,
                  textColor: Colors.white,
                  fontSize: 9.5,
                  padding: const EdgeInsets.symmetric(
                      horizontal: 4.0, vertical: 1.5),
                )
              else
                PocketRpgBadge(
                  label: '• P${i + 1}: ---',
                  backgroundColor: PocketRpgPalette.mutedSlate,
                  textColor: Colors.white,
                  fontSize: 9.5,
                  padding: const EdgeInsets.symmetric(
                      horizontal: 4.0, vertical: 1.5),
                ),
            ],
          ],
        ),
      ),
    );
  }
}
