import 'package:flutter/material.dart';

import 'ferris_multiverse_svg_painter.dart';
import 'ferris_pocket_roster_mart_types.dart';
import 'ferris_pocket_rpg_widgets.dart';

part 'ferris_pocket_roster_lead_card.dart';

/// 8-Bit CRAB CENTER & PC STORAGE BOX (`CENTER` mode):
/// - Clean vertical party list showing each party member's sprite, level,
///   HP bar with clear fraction (e.g. `240/240 HP`), and `[LEAD]` indicator.
/// - Storage Box showing remaining species with encrypted PC habitat slots.
class PocketTeamRosterGrid extends StatelessWidget {
  final Set<MultiverseFerrisId> caughtRoster;
  final List<MultiverseFerrisId> activeParty;
  final MultiverseFerrisId leadFerris;
  final Map<MultiverseFerrisId, int> partyHp;
  final Map<MultiverseFerrisId, int> evolutionStages;
  final Map<MultiverseFerrisId, int> creatureLevels;
  final int Function(MultiverseFerrisId) maxHpFor;
  final ValueChanged<MultiverseFerrisId> onSelect;
  final VoidCallback? onHealParty;
  final double sanctuaryMood;

  const PocketTeamRosterGrid({
    super.key,
    required this.caughtRoster,
    required this.leadFerris,
    required this.onSelect,
    this.activeParty = const <MultiverseFerrisId>[
      MultiverseFerrisId.primeFerris,
      MultiverseFerrisId.mechaFerris,
      MultiverseFerrisId.chronoFerris,
    ],
    this.partyHp = const <MultiverseFerrisId, int>{},
    this.evolutionStages = const <MultiverseFerrisId, int>{},
    this.creatureLevels = const <MultiverseFerrisId, int>{},
    int Function(MultiverseFerrisId)? maxHpFor,
    this.onHealParty,
    this.sanctuaryMood = 0.85,
  }) : maxHpFor = maxHpFor ?? _defaultMaxHp;

  static int _defaultMaxHp(MultiverseFerrisId id) => id.baseHp + 30;

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool showInspector = constraints.maxHeight > 520.0;
        final int st = (evolutionStages[leadFerris] ?? 1).clamp(1, 3);
        final int lv = (creatureLevels[leadFerris] ?? 7).clamp(1, 99);
        final int hp = (partyHp[leadFerris] ?? maxHpFor(leadFerris))
            .clamp(0, maxHpFor(leadFerris));
        final int max = maxHpFor(leadFerris);

        return Container(
          color: PocketRosterMartUiConstants.dotMatrixBg,
          padding: const EdgeInsets.symmetric(
            horizontal: PocketRosterMartUiConstants.mainPaddingH,
            vertical: PocketRosterMartUiConstants.mainPaddingV,
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              _PocketCenterHeaderBar(
                activeParty: activeParty,
                caughtCount: caughtRoster.length,
                leadFerris: leadFerris,
                evolutionStages: evolutionStages,
                onHealParty: onHealParty,
                sanctuaryMood: sanctuaryMood,
              ),
              const SizedBox(height: 4.5),
              if (showInspector)
                SizedBox(
                  height: 320.0,
                  child: _buildGridCard(),
                )
              else
                Expanded(child: _buildGridCard()),
              if (showInspector) ...<Widget>[
                const SizedBox(height: 6.0),
                Expanded(
                  child: _PocketPartyLeadInspectorCard(
                    leadFerris: leadFerris,
                    stage: st,
                    level: lv,
                    hp: hp,
                    maxHp: max,
                    activeParty: activeParty,
                    sanctuaryMood: sanctuaryMood,
                    onHealParty: onHealParty,
                  ),
                ),
              ],
            ],
          ),
        );
      },
    );
  }

  Widget _buildGridCard() {
    return PocketRpgCard(
      padding: const EdgeInsets.all(5.0),
      backgroundColor: PocketRosterMartUiConstants.cardCream,
      borderWidth: PocketRosterMartUiConstants.borderWidthStandard,
      shadowOffset: PocketRosterMartUiConstants.shadowOffsetStandard,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          Container(
            padding: const EdgeInsets.symmetric(
              horizontal: 6.0,
              vertical: 2.5,
            ),
            color: PocketRosterMartUiConstants.ink,
            child: Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: <Widget>[
                const Flexible(
                  child: PocketScaleDownText(
                    'TEAM ROSTER & BOX 01 • [TAP TO LEAD]',
                    fontSize: PocketRosterMartUiConstants.fontSub,
                    color: PocketRosterMartUiConstants.goldTag,
                    alignment: Alignment.centerLeft,
                  ),
                ),
                const SizedBox(width: 8.0),
                Text(
                  '${caughtRoster.length}/12 CAUGHT',
                  style: PocketRpgPalette.mono(
                    size: PocketRosterMartUiConstants.fontSub,
                    color: Colors.white,
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(height: 4.0),
          for (int r = 0; r < 3; r++) ...<Widget>[
            if (r > 0) const SizedBox(height: 4.0),
            Expanded(
              child: Row(
                children: <Widget>[
                  for (int c = 0; c < 4; c++) ...<Widget>[
                    if (c > 0) const SizedBox(width: 4.0),
                    Expanded(child: _buildPcSlot(r * 4 + c)),
                  ],
                ],
              ),
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildPcSlot(int index) {
    final MultiverseFerrisId s = MultiverseFerrisId.values[index];
    final bool caught = caughtRoster.contains(s);
    final bool isLead = s == leadFerris;
    final int partyIdx = activeParty.indexOf(s);
    final int st = (evolutionStages[s] ?? 1).clamp(1, 3);
    final int lv = (creatureLevels[s] ?? 7).clamp(1, 99);
    final int hp = (partyHp[s] ?? maxHpFor(s)).clamp(0, maxHpFor(s));
    final int max = maxHpFor(s);

    return _PocketPcSlotCard(
      species: s,
      isCaught: caught,
      isLead: isLead,
      partyIndex: partyIdx,
      evolutionStage: st,
      level: lv,
      currentHp: hp,
      maxHp: max,
      onSelect: onSelect,
    );
  }
}

class _PocketCenterHeaderBar extends StatelessWidget {
  final List<MultiverseFerrisId> activeParty;
  final int caughtCount;
  final MultiverseFerrisId leadFerris;
  final Map<MultiverseFerrisId, int> evolutionStages;
  final VoidCallback? onHealParty;
  final double sanctuaryMood;

  const _PocketCenterHeaderBar({
    required this.activeParty,
    required this.caughtCount,
    required this.leadFerris,
    this.evolutionStages = const <MultiverseFerrisId, int>{},
    this.onHealParty,
    this.sanctuaryMood = 0.85,
  });

  @override
  Widget build(BuildContext context) {
    final String leadName = leadFerris.stageNameFor(
      (evolutionStages[leadFerris] ?? 1).clamp(1, 3),
    );
    final bool isBliss =
        sanctuaryMood >= PocketRosterMartUiConstants.highMoodThreshold;

    return PocketRpgCard(
      padding: const EdgeInsets.symmetric(horizontal: 7.0, vertical: 4.5),
      borderWidth: PocketRosterMartUiConstants.borderWidthThick,
      shadowOffset: PocketRosterMartUiConstants.shadowOffsetStandard,
      child: Row(
        children: <Widget>[
          const CustomPaint(
            size: Size(
              PocketRosterMartUiConstants.podTrayWidth,
              PocketRosterMartUiConstants.podTrayHeight,
            ),
            painter: _RetroCenterPodTrayPainter(),
          ),
          const SizedBox(width: 6.5),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                PocketScaleDownText(
                  'TIDEPOOL CLINIC • BOX ($caughtCount/12)',
                  fontSize: PocketRosterMartUiConstants.fontHeader,
                  color: PocketRosterMartUiConstants.ink,
                  alignment: Alignment.centerLeft,
                ),
                const SizedBox(height: 1.5),
                PocketScaleDownText(
                  'LEAD: *$leadName • TAP TO SWAP',
                  fontSize: PocketRosterMartUiConstants.fontSub,
                  color: PocketRpgPalette.forestGreenText,
                  alignment: Alignment.centerLeft,
                ),
                if (isBliss) ...<Widget>[
                  const SizedBox(height: 2.0),
                  const PocketRpgBadge(
                    label: 'BLISS +15% DMG',
                    backgroundColor: Color(0xFFF59E0B),
                    textColor: PocketRosterMartUiConstants.ink,
                    fontSize: 9.0,
                    padding:
                        EdgeInsets.symmetric(horizontal: 4.0, vertical: 1.5),
                  ),
                ],
              ],
            ),
          ),
          if (onHealParty != null) ...<Widget>[
            const SizedBox(width: 6.0),
            GestureDetector(
              key: const Key('pocket_center_heal_btn'),
              behavior: HitTestBehavior.opaque,
              onTap: onHealParty,
              child: ConstrainedBox(
                constraints: const BoxConstraints(
                  minHeight: 44.0,
                  minWidth: 44.0,
                ),
                child: Container(
                  alignment: Alignment.center,
                  padding: const EdgeInsets.symmetric(
                    horizontal: 10.0,
                    vertical: 8.0,
                  ),
                  decoration: BoxDecoration(
                    color: PocketRosterMartUiConstants.activeGreen,
                    border: Border.all(
                      color: PocketRosterMartUiConstants.ink,
                      width: 2.0,
                    ),
                    borderRadius: BorderRadius.circular(3.0),
                  ),
                  child: Text(
                    '>HEAL PARTY (FREE)',
                    style: PocketRpgPalette.mono(
                      size: PocketRosterMartUiConstants.fontSub,
                      color: Colors.white,
                    ),
                  ),
                ),
              ),
            ),
          ],
        ],
      ),
    );
  }
}

class _PocketPcSlotCard extends StatelessWidget {
  final MultiverseFerrisId species;
  final bool isCaught;
  final bool isLead;
  final int partyIndex;
  final int evolutionStage;
  final int level;
  final int currentHp;
  final int maxHp;
  final ValueChanged<MultiverseFerrisId> onSelect;

  const _PocketPcSlotCard({
    required this.species,
    required this.isCaught,
    required this.isLead,
    required this.partyIndex,
    this.evolutionStage = 1,
    this.level = 7,
    required this.currentHp,
    required this.maxHp,
    required this.onSelect,
  });

  @override
  Widget build(BuildContext context) {
    final bool inParty = partyIndex >= 0;
    final Color cardBg = isLead
        ? PocketRosterMartUiConstants.rowSelected
        : (inParty
            ? PocketRosterMartUiConstants.cardCream
            : (isCaught
                ? PocketRosterMartUiConstants.caughtMint
                : PocketRosterMartUiConstants.uncaughtBg));

    return GestureDetector(
      key: Key('pocket_roster_${species.wireName}'),
      onTap: isCaught ? () => onSelect(species) : null,
      child: SizedBox.expand(
        child: PocketRpgCard(
          padding: const EdgeInsets.symmetric(horizontal: 4.0, vertical: 3.0),
          backgroundColor: cardBg,
          borderWidth: isLead
              ? PocketRosterMartUiConstants.borderWidthStandard
              : PocketRosterMartUiConstants.borderWidthThin,
          shadowOffset: 0.0,
          child: LayoutBuilder(
            builder: (BuildContext context, BoxConstraints constraints) {
              if (constraints.maxHeight < 32.0) {
                return const SizedBox.shrink();
              }
              final bool isTall = constraints.maxHeight >= 80.0;
              return Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: <Widget>[
                  _buildSlotHeaderRow(inParty),
                  Expanded(
                    child: Padding(
                      padding: const EdgeInsets.symmetric(vertical: 2.0),
                      child: Opacity(
                        opacity: isCaught ? 1.0 : 0.35,
                        child: CustomPaint(
                          painter: FerrisMultiverseSvgPainter(
                            species: species,
                            retroLcdTint: true,
                            evolutionStage: evolutionStage,
                          ),
                        ),
                      ),
                    ),
                  ),
                  if (isTall && isCaught) ...<Widget>[
                    PocketScaleDownText(
                      'Lv.$level · $currentHp/$maxHp',
                      fontSize: 9.5,
                      color: PocketRosterMartUiConstants.ink,
                    ),
                    const SizedBox(height: 2.0),
                  ],
                  PocketScaleDownText(
                    isCaught ? species.displayName : 'WILD',
                    fontSize: PocketRosterMartUiConstants.fontSub,
                    color: isCaught
                        ? PocketRosterMartUiConstants.ink
                        : PocketRpgPalette.darkGreenSubtext,
                  ),
                ],
              );
            },
          ),
        ),
      ),
    );
  }

  Widget _buildSlotHeaderRow(bool inParty) {
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: <Widget>[
        // Flexible + scale-down so the dex number shrinks in very narrow
        // grid slots instead of pushing the party badge out of the row.
        Flexible(
          child: PocketScaleDownText(
            '#${(species.index + 1).toString().padLeft(2, '0')}',
            fontSize: PocketRosterMartUiConstants.fontSub,
            color: PocketRosterMartUiConstants.ink,
            alignment: Alignment.centerLeft,
          ),
        ),
        PocketRpgBadge(
          label: isLead ? '*' : (inParty ? 'P' : (isCaught ? 'PC' : '?')),
          backgroundColor: isLead
              ? PocketRosterMartUiConstants.leadOrange
              : (inParty
                  ? PocketRosterMartUiConstants.ink
                  : PocketRpgPalette.mutedSlate),
          textColor: Colors.white,
          fontSize: 10.0,
          padding: const EdgeInsets.symmetric(horizontal: 2.5, vertical: 0.5),
        ),
      ],
    );
  }
}

class _RetroCenterPodTrayPainter extends CustomPainter {
  const _RetroCenterPodTrayPainter();

  static final Paint _sharedPaint = Paint()..isAntiAlias = false;

  @override
  void paint(Canvas canvas, Size size) {
    final Paint p = _sharedPaint..style = PaintingStyle.fill;
    const Color ink = PocketRpgPalette.ink;
    p.color = const Color(0xFFCBD5E1);
    canvas.drawRect(Rect.fromLTWH(0, 1, size.width, size.height - 2), p);
    p.color = const Color(0xFF16A34A);
    canvas.drawRect(Rect.fromLTWH(2, 3, size.width - 4, 2.5), p);
    p
      ..color = ink
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.0;
    canvas.drawRect(Rect.fromLTWH(0, 1, size.width, size.height - 2), p);
    p.style = PaintingStyle.fill;

    for (int i = 0; i < 3; i++) {
      final double x = 4.5 + i * 11.5;
      p.color = const Color(0xFFDC2626);
      canvas.drawRect(Rect.fromLTWH(x, 7, 8, 5), p);
      p.color = Colors.white;
      canvas.drawRect(Rect.fromLTWH(x, 12, 8, 5), p);
      p.color = const Color(0xFFFACC15);
      canvas.drawRect(Rect.fromLTWH(x + 3, 10.5, 2, 2), p);
      p
        ..color = ink
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1.5;
      canvas.drawRect(Rect.fromLTWH(x, 7, 8, 10), p);
      p.style = PaintingStyle.fill;
    }
  }

  @override
  bool shouldRepaint(covariant _RetroCenterPodTrayPainter oldDelegate) => false;
}
